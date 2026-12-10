//! Load and run a compiled ML Program through CoreML.
//!
//! The compiler ships with the OS: `MLModel.compileModel(at:)` turns a `.mlpackage` into a
//! `.mlmodelc`, so nothing beyond the OS is needed on the machine that runs this.

use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_foundation::CFRetained;
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLPredictionOptions,
};
use objc2_core_video::CVPixelBuffer;
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};
use std::collections::HashMap;
use std::path::Path;

/// Where CoreML may run a model. The flow LM wants the Neural Engine; Mimi, which is f32, runs
/// on the CPU either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compute {
    CpuOnly,
    CpuAndNeuralEngine,
}

impl Compute {
    fn units(self) -> MLComputeUnits {
        match self {
            Compute::CpuOnly => MLComputeUnits::CPUOnly,
            Compute::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
        }
    }
}

pub struct Model {
    inner: Retained<MLModel>,
    /// Declared element type per input, so callers can hand us f32 and we convert. Getting this
    /// wrong is silent: CoreML reinterprets the bytes and you get fp16 patterns read as f32.
    input_dtypes: HashMap<String, MLMultiArrayDataType>,
    /// Declared element type per output, for pre-bound `outputBackings`.
    output_dtypes: HashMap<String, MLMultiArrayDataType>,
}

/// Apple documents `MLModel` prediction as thread-safe, and the fields beside it are read-only
/// after construction. That is what lets Mimi decode on one thread while the flow LM runs the
/// next frame on another.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

fn url(path: &Path) -> Retained<NSURL> {
    let s = NSString::from_str(path.to_str().expect("non-utf8 path"));
    NSURL::fileURLWithPath(&s)
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    if from.is_dir() {
        std::fs::create_dir_all(to)?;
        for e in std::fs::read_dir(from)? {
            let e = e?;
            copy_tree(&e.path(), &to.join(e.file_name()))?;
        }
    } else {
        if let Some(p) = to.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::copy(from, to)?;
    }
    Ok(())
}

fn as_object<T>(v: &T) -> &AnyObject {
    unsafe { &*(v as *const T as *const AnyObject) }
}

/// An fp16 tensor in an IOSurface-backed pixel buffer, which the Neural Engine reads and writes
/// in place. Used for the KV cache.
///
/// A malloc-backed array is copied into ANE-addressable memory on every call, on the CPU: for
/// the cache that was ~1.4 ms a step on the phone, and it competed with Mimi for the cores.
/// Byte access goes through the pixel buffer's lock and never `dataPointer`: that call locks the
/// array, and CoreML then refuses to use it.
pub struct Buf {
    arr: Retained<MLMultiArray>,
    pb: CFRetained<CVPixelBuffer>,
    byte_extent: usize,
}

/// Same reasoning as `Model`: only the predicting thread touches it.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    /// Zero-filled, as a one-component half-float pixel buffer whose width is the innermost
    /// dimension and whose height is everything else.
    pub fn new(shape: &[usize]) -> Result<Self, String> {
        use objc2_core_foundation::{CFDictionary, CFString};
        use objc2_core_video::{
            CVPixelBufferCreate, kCVPixelBufferIOSurfacePropertiesKey,
            kCVPixelFormatType_OneComponent16Half,
        };
        let width = *shape.last().ok_or("empty shape")?;
        let height: usize = shape[..shape.len() - 1].iter().product();
        // An empty IOSurface-properties dictionary is what asks for IOSurface backing.
        let inner = CFDictionary::<CFString, CFString>::from_slices(&[], &[]);
        let key = unsafe { kCVPixelBufferIOSurfacePropertiesKey };
        let attrs = CFDictionary::<CFString, CFDictionary<CFString, CFString>>::from_slices(
            &[key],
            &[&inner],
        );
        let mut pb: *mut CVPixelBuffer = std::ptr::null_mut();
        let rc = unsafe {
            CVPixelBufferCreate(
                None,
                width,
                height,
                kCVPixelFormatType_OneComponent16Half,
                Some(attrs.as_opaque()),
                std::ptr::NonNull::from(&mut pb),
            )
        };
        let pb = std::ptr::NonNull::new(pb)
            .filter(|_| rc == 0)
            .ok_or_else(|| format!("CVPixelBufferCreate failed: {rc}"))?;
        let pb = unsafe { CFRetained::from_raw(pb) };
        let arr = unsafe {
            MLMultiArray::initWithPixelBuffer_shape(MLMultiArray::alloc(), &pb, &ns_shape(shape))
        };
        let extent = byte_extent(&arr);
        let b = Buf { arr, pb, byte_extent: extent };
        b.with_bytes_mut(|p, n| unsafe { std::ptr::write_bytes(p, 0, n) });
        Ok(b)
    }

    /// Run `f` over the buffer's bytes under the pixel buffer's lock.
    pub fn with_bytes_mut(&self, f: impl FnOnce(*mut u8, usize)) {
        use objc2_core_video::{
            CVPixelBufferGetBaseAddress, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
            CVPixelBufferUnlockBaseAddress,
        };
        unsafe {
            CVPixelBufferLockBaseAddress(&self.pb, CVPixelBufferLockFlags(0));
            let p = CVPixelBufferGetBaseAddress(&self.pb) as *mut u8;
            if !p.is_null() {
                f(p, self.byte_extent);
            }
            CVPixelBufferUnlockBaseAddress(&self.pb, CVPixelBufferLockFlags(0));
        }
    }

    /// Copy the contents of another buffer of the same shape.
    pub fn copy_from(&self, other: &Buf) {
        other.with_bytes_mut(|src, ns| {
            self.with_bytes_mut(|dst, nd| unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst, ns.min(nd));
            });
        });
    }

    /// Copy only the first `rows` slots of each `[outer, ctx, hd]` slice from `other`.
    ///
    /// Used to restore a voice prompt snapshot without touching the unused tail of the ring.
    pub fn copy_prefix_rows(&self, other: &Buf, outer: usize, ctx: usize, rows: usize, hd: usize) {
        if rows >= ctx {
            self.copy_from(other);
            return;
        }
        let row_bytes = rows * hd * 2;
        let stride_bytes = ctx * hd * 2;
        other.with_bytes_mut(|src, ns| {
            self.with_bytes_mut(|dst, nd| {
                let need = outer * stride_bytes;
                assert!(ns >= need && nd >= need, "ring buffer is smaller than its shape");
                for lh in 0..outer {
                    let off = lh * stride_bytes;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.add(off) as *const u8,
                            dst.add(off),
                            row_bytes,
                        );
                    }
                }
            });
        });
    }
}

/// A preallocated, malloc-backed `MLMultiArray` with its layout and raw data pointer cached once
/// at creation time, so per-step writes and reads make zero Objective-C calls and zero heap
/// allocations.
pub struct Array {
    arr: Retained<MLMultiArray>,
    shape: Vec<usize>,
    runs: Vec<usize>,
    inner: usize,
    len: usize,
    byte_extent: usize,
    dt: MLMultiArrayDataType,
    ptr: *mut u8,
}

/// Only the predicting thread touches an `Array`, between predictions.
unsafe impl Send for Array {}
unsafe impl Sync for Array {}

impl Array {
    #[allow(deprecated)]
    pub fn new(shape: &[usize], dt: MLMultiArrayDataType) -> Result<Self, String> {
        let arr = unsafe {
            MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &ns_shape(shape), dt)
        }
        .map_err(|e| format!("MLMultiArray alloc: {e:?}"))?;
        let strides = strides_of(&arr);
        let runs = run_offsets(shape, &strides);
        let len: usize = shape.iter().product();
        let inner = if runs.len() == 1 { len } else { *shape.last().unwrap_or(&1) };
        let extent = byte_extent_of(shape, &strides, dt);
        let ptr = unsafe { arr.dataPointer().as_ptr() as *mut u8 };
        Ok(Self { arr, shape: shape.to_vec(), runs, inner, len, byte_extent: extent, dt, ptr })
    }

    pub fn is_fp16(&self) -> bool {
        self.dt == MLMultiArrayDataType::Float16
    }

    pub fn is_contiguous(&self) -> bool {
        self.runs.len() == 1 && self.runs[0] == 0
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn zero(&self) {
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.byte_extent) };
    }

    /// Run `f` over the backing f32 buffer when the array is contiguous Float32.
    pub fn with_f32_slice_mut(&self, f: impl FnOnce(&mut [f32])) -> bool {
        if !self.is_fp16() && self.is_contiguous() {
            f(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len) });
            true
        } else {
            false
        }
    }

    /// Read access to the backing f32 buffer when the array is contiguous Float32.
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        if !self.is_fp16() && self.is_contiguous() {
            Some(unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len) })
        } else {
            None
        }
    }

    /// Run `f` over the backing fp16 (`u16`) buffer when the array is contiguous Float16.
    pub fn with_f16_slice_mut(&self, f: impl FnOnce(&mut [u16])) -> bool {
        if self.is_fp16() && self.is_contiguous() {
            f(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u16, self.len) });
            true
        } else {
            false
        }
    }

    /// Read access to the backing fp16 (`u16`) buffer when the array is contiguous Float16.
    pub fn as_f16_slice(&self) -> Option<&[u16]> {
        if self.is_fp16() && self.is_contiguous() {
            Some(unsafe { std::slice::from_raw_parts(self.ptr as *const u16, self.len) })
        } else {
            None
        }
    }

    /// Write `data` into the array, converting f32 -> fp16 if needed and honouring strides.
    pub fn write_f32(&self, data: &[f32]) {
        if self.is_contiguous() {
            let n = data.len().min(self.len);
            if self.is_fp16() {
                let dst = self.ptr as *mut half::f16;
                for (i, &v) in data[..n].iter().enumerate() {
                    unsafe { *dst.add(i) = half::f16::from_f32(v) };
                }
            } else {
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr as *mut f32, n);
                }
            }
            return;
        }
        let inner = self.inner;
        for (r, &base) in self.runs.iter().enumerate() {
            let src = &data[(r * inner).min(data.len())..((r + 1) * inner).min(data.len())];
            if self.is_fp16() {
                let dst = unsafe { (self.ptr as *mut half::f16).add(base) };
                for (i, &v) in src.iter().enumerate() {
                    unsafe { *dst.add(i) = half::f16::from_f32(v) };
                }
            } else {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        (self.ptr as *mut f32).add(base),
                        src.len(),
                    );
                }
            }
        }
    }

    /// Write raw fp16 (`u16`) bits into an fp16 array, honouring strides.
    pub fn write_f16(&self, data: &[u16]) {
        debug_assert!(self.is_fp16());
        if self.is_contiguous() {
            let n = data.len().min(self.len);
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr as *mut u16, n);
            }
            return;
        }
        let inner = self.inner;
        for (r, &base) in self.runs.iter().enumerate() {
            let src = &data[(r * inner).min(data.len())..((r + 1) * inner).min(data.len())];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (self.ptr as *mut u16).add(base),
                    src.len(),
                );
            }
        }
    }

    /// Write one scalar `f16` value at flat logical index `idx` (when contiguous or via run table).
    pub fn set_f16(&self, idx: usize, bits: u16) {
        debug_assert!(self.is_fp16());
        let off = if self.is_contiguous() {
            idx
        } else {
            self.runs[idx / self.inner] + (idx % self.inner)
        };
        unsafe { *(self.ptr as *mut u16).add(off) = bits };
    }

    /// Read the array as f32 into `out`, clearing and reusing its allocation.
    pub fn read_f32_into(&self, out: &mut Vec<f32>) {
        out.clear();
        out.reserve(self.len);
        if self.is_contiguous() {
            if self.is_fp16() {
                let src =
                    unsafe { std::slice::from_raw_parts(self.ptr as *const half::f16, self.len) };
                out.extend(src.iter().map(|v| v.to_f32()));
            } else {
                let src = unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len) };
                out.extend_from_slice(src);
            }
            return;
        }
        let inner = self.inner;
        for &base in &self.runs {
            if self.is_fp16() {
                let src = unsafe {
                    std::slice::from_raw_parts((self.ptr as *const half::f16).add(base), inner)
                };
                out.extend(src.iter().map(|v| v.to_f32()));
            } else {
                let src = unsafe {
                    std::slice::from_raw_parts((self.ptr as *const f32).add(base), inner)
                };
                out.extend_from_slice(src);
            }
        }
    }

    /// Copy raw fp16 rows of shape `[outer, t, hd]` directly into a `[outer, ctx, hd]` fp16 `Buf`
    /// starting at ring slot `written`, skipping rows where `rows_valid[r]` is false.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_f16_rows_to_ring(
        &self,
        dst_buf: &Buf,
        outer: usize,
        t: usize,
        hd: usize,
        written: usize,
        ctx: usize,
        rows_valid: &[bool],
    ) {
        debug_assert!(self.is_fp16());
        let contiguous = self.is_contiguous();
        let inner = self.inner;
        let runs = &self.runs;
        let src_ptr = self.ptr as *const u16;
        dst_buf.with_bytes_mut(|p, n| {
            assert!(n >= outer * ctx * hd * 2, "ring buffer is smaller than its shape");
            let dst = p as *mut u16;
            for lh in 0..outer {
                let dst_lh = lh * ctx * hd;
                for (r, &ok) in rows_valid.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let slot = (written + r) % ctx;
                    let src_logical = (lh * t + r) * hd;
                    let dst_off = dst_lh + slot * hd;
                    if contiguous {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_ptr.add(src_logical),
                                dst.add(dst_off),
                                hd,
                            );
                        }
                    } else if inner == hd {
                        let src_off = runs[src_logical / inner];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_ptr.add(src_off),
                                dst.add(dst_off),
                                hd,
                            );
                        }
                    } else {
                        for k in 0..hd {
                            let idx = src_logical + k;
                            let src_off = runs[idx / inner] + (idx % inner);
                            unsafe { *dst.add(dst_off + k) = *src_ptr.add(src_off) };
                        }
                    }
                }
            }
        });
    }

    /// Read a single f32 scalar at index 0.
    pub fn read_first_f32(&self) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        let off = self.runs[0];
        if self.is_fp16() {
            unsafe { (*(self.ptr as *const half::f16).add(off)).to_f32() }
        } else {
            unsafe { *(self.ptr as *const f32).add(off) }
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// A prediction's fixed parts, built once: the feature provider over prebound buffers and
/// preallocated small-input arrays.
pub struct Session {
    provider: Retained<MLDictionaryFeatureProvider>,
    small: Vec<(String, Array)>,
}

/// Same grounds as `Model` and `Buf`: only the predicting thread touches it.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

/// A prediction's fixed input provider and pre-bound output backings, built once.
///
/// The caller owns the underlying `Array`s and `Buf`s (so ping-pong state buffers can be shared
/// across two `BoundSession`s without copying a byte) and guarantees they stay alive for as long
/// as the `BoundSession` is used. CoreML retains the `MLMultiArray` objects inside its
/// dictionaries, so even drop order is memory-safe.
pub struct BoundSession {
    provider: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
}

unsafe impl Send for BoundSession {}
unsafe impl Sync for BoundSession {}

impl Model {
    /// Compile a `.mlpackage` into `compiled`, unless that is already there. Returns whether it
    /// had to do any work.
    ///
    /// Compiling takes ~30 s for the flow LM, and CoreML puts the result in a temp directory it
    /// later reclaims, so the result is kept.
    pub fn precompile(package: &Path, compiled: &Path) -> Result<bool, String> {
        if compiled.exists() {
            return Ok(false);
        }
        let tmp = compile(package)?;
        let from =
            std::path::PathBuf::from(tmp.path().ok_or("compiled model has no path")?.to_string());
        copy_tree(&from, compiled).map_err(|e| format!("caching {}: {e}", compiled.display()))?;
        Ok(true)
    }

    /// Load a compiled `.mlmodelc`, compiling `package` into it first if it is missing.
    /// `function` picks one function of a program that has several; `None` is its default.
    pub fn load(
        package: &Path,
        compiled: &Path,
        compute: Compute,
        function: Option<&str>,
    ) -> Result<Self, String> {
        Self::precompile(package, compiled)?;
        let cfg = unsafe { MLModelConfiguration::new() };
        unsafe { cfg.setComputeUnits(compute.units()) };
        if let Some(f) = function {
            unsafe { cfg.setFunctionName(Some(&NSString::from_str(f))) };
        }
        let inner =
            unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url(compiled), &cfg) }
                .map_err(|e| format!("{}: {e:?}", compiled.display()))?;
        let mut input_dtypes = HashMap::new();
        let mut output_dtypes = HashMap::new();
        unsafe {
            let desc = inner.modelDescription();
            let idescs = desc.inputDescriptionsByName();
            for name in idescs.allKeys().iter() {
                if let Some(c) = idescs.objectForKey(&name).and_then(|d| d.multiArrayConstraint()) {
                    input_dtypes.insert(name.to_string(), c.dataType());
                }
            }
            let odescs = desc.outputDescriptionsByName();
            for name in odescs.allKeys().iter() {
                if let Some(c) = odescs.objectForKey(&name).and_then(|d| d.multiArrayConstraint()) {
                    output_dtypes.insert(name.to_string(), c.dataType());
                }
            }
        }
        Ok(Self { inner, input_dtypes, output_dtypes })
    }

    /// Allocate an `Array` matching the declared dtype of input `name`.
    pub fn alloc_input(&self, name: &str, shape: &[usize]) -> Result<Array, String> {
        let dt = self.input_dtypes.get(name).copied().unwrap_or(MLMultiArrayDataType::Float32);
        Array::new(shape, dt)
    }

    /// Allocate an `Array` matching the declared dtype of output `name`.
    pub fn alloc_output(&self, name: &str, shape: &[usize]) -> Result<Array, String> {
        let dt = self.output_dtypes.get(name).copied().unwrap_or(MLMultiArrayDataType::Float32);
        Array::new(shape, dt)
    }

    /// Bind preallocated input `Array`s, IOSurface `Buf`s, and output backing `Array`s into a
    /// zero-allocation `BoundSession`.
    pub fn bind(
        &self,
        inputs: &[(&str, &Array)],
        bufs: &[(&str, &Buf)],
        outputs: &[(&str, &Array)],
    ) -> Result<BoundSession, String> {
        let mut ikeys: Vec<Retained<NSString>> = Vec::with_capacity(inputs.len() + bufs.len());
        let mut ivals: Vec<Retained<MLFeatureValue>> =
            Vec::with_capacity(inputs.len() + bufs.len());
        for (name, a) in inputs {
            ikeys.push(NSString::from_str(name));
            ivals.push(unsafe { MLFeatureValue::featureValueWithMultiArray(&a.arr) });
        }
        for (name, b) in bufs {
            ikeys.push(NSString::from_str(name));
            ivals.push(unsafe { MLFeatureValue::featureValueWithMultiArray(&b.arr) });
        }
        let ikrefs: Vec<&NSString> = ikeys.iter().map(|k| &**k).collect();
        let ivrefs: Vec<&AnyObject> = ivals.iter().map(|v| as_object(&**v)).collect();
        let idict = NSDictionary::from_slices(&ikrefs, &ivrefs);
        let provider = unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &idict,
            )
        }
        .map_err(|e| format!("feature provider: {e:?}"))?;

        let okeys: Vec<Retained<NSString>> =
            outputs.iter().map(|(n, _)| NSString::from_str(n)).collect();
        let okrefs: Vec<&NSString> = okeys.iter().map(|k| &**k).collect();
        let ovrefs: Vec<&AnyObject> = outputs.iter().map(|(_, a)| as_object(&*a.arr)).collect();
        let odict = NSDictionary::from_slices(&okrefs, &ovrefs);
        let options = unsafe { MLPredictionOptions::new() };
        unsafe { options.setOutputBackings(&odict) };

        Ok(BoundSession { provider, options })
    }

    /// Execute a `BoundSession`: CoreML reads directly from its bound inputs and writes directly
    /// into its bound output backings.
    pub fn run(&self, s: &BoundSession) -> Result<(), String> {
        let fp = ProtocolObject::<dyn MLFeatureProvider>::from_ref(&*s.provider);
        let _out = unsafe { self.inner.predictionFromFeatures_options_error(fp, &s.options) }
            .map_err(|e| format!("predict: {e:?}"))?;
        Ok(())
    }

    /// Build a session: `small` are the inputs whose values change each call, given by shape,
    /// whose arrays are allocated once and rewritten in place; `bufs` are bound once for good.
    pub fn session(
        &self,
        small: &[(&str, &[usize])],
        bufs: &[(&str, &Buf)],
    ) -> Result<Session, String> {
        let mut keys: Vec<Retained<NSString>> = Vec::new();
        let mut vals: Vec<Retained<MLFeatureValue>> = Vec::new();
        let mut arrays = Vec::new();
        for (name, shape) in small {
            let arr = self.alloc_input(name, shape)?;
            keys.push(NSString::from_str(name));
            vals.push(unsafe { MLFeatureValue::featureValueWithMultiArray(&arr.arr) });
            arrays.push((name.to_string(), arr));
        }
        for (name, b) in bufs {
            keys.push(NSString::from_str(name));
            vals.push(unsafe { MLFeatureValue::featureValueWithMultiArray(&b.arr) });
        }
        let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
        let val_refs: Vec<&AnyObject> = vals.iter().map(|v| as_object(&**v)).collect();
        let dict = NSDictionary::from_slices(&key_refs, &val_refs);
        let provider = unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
        }
        .map_err(|e| format!("feature provider: {e:?}"))?;
        Ok(Session { provider, small: arrays })
    }

    /// Predict through a session, rewriting only the small inputs' values. Outputs come back as
    /// f32 by name.
    pub fn predict(
        &self,
        s: &Session,
        values: &[(&str, &[f32])],
    ) -> Result<HashMap<String, Vec<f32>>, String> {
        for (name, data) in values {
            let Some((_, arr)) = s.small.iter().find(|(n, _)| n == name) else {
                return Err(format!("session has no input named {name}"));
            };
            arr.write_f32(data);
        }
        let fp = ProtocolObject::<dyn MLFeatureProvider>::from_ref(&*s.provider);
        let out = unsafe { self.inner.predictionFromFeatures_error(fp) }
            .map_err(|e| format!("predict: {e:?}"))?;
        let mut res = HashMap::new();
        for n in unsafe { out.featureNames() }.iter() {
            let Some(fv) = (unsafe { out.featureValueForName(&n) }) else { continue };
            let Some(arr) = (unsafe { fv.multiArrayValue() }) else { continue };
            res.insert(n.to_string(), read_f32(&arr));
        }
        Ok(res)
    }
}

fn ns_shape(shape: &[usize]) -> Retained<NSArray<NSNumber>> {
    let dims: Vec<Retained<NSNumber>> =
        shape.iter().map(|&d| NSNumber::new_isize(d as isize)).collect();
    let refs: Vec<&NSNumber> = dims.iter().map(|d| &**d).collect();
    NSArray::from_slice(&refs)
}

/// Compile a `.mlpackage`, waiting for the asynchronous API to finish.
///
/// The synchronous `compileModelAtURL:error:` is deprecated, and using it leaves the process in
/// a state where every later prediction returns NaN -- reproducibly, and only in the process that
/// did the compiling, which makes it look like a model bug rather than an API one. The async
/// entry point does not do that.
fn compile(package: &Path) -> Result<Retained<NSURL>, String> {
    let src = url(package);
    let (tx, rx) = std::sync::mpsc::channel::<Result<Retained<NSURL>, String>>();
    let handler = block2::RcBlock::new(move |out: *mut NSURL, err: *mut NSError| {
        let msg = if out.is_null() {
            Err(if err.is_null() {
                "compileModelAtURL: failed with no error".to_string()
            } else {
                format!("compileModelAtURL: {:?}", unsafe { &*err })
            })
        } else {
            Ok(unsafe { Retained::retain(out) }.expect("non-null compiled URL"))
        };
        let _ = tx.send(msg);
    });
    unsafe { MLModel::compileModelAtURL_completionHandler(&src, &handler) };
    rx.recv().map_err(|_| "compileModelAtURL: completion handler never ran".to_string())?
}

fn elem_size(dt: MLMultiArrayDataType) -> usize {
    if dt == MLMultiArrayDataType::Float16 { 2 } else { 4 }
}

#[allow(deprecated)]
fn read_f32(arr: &MLMultiArray) -> Vec<f32> {
    let n = unsafe { arr.count() } as usize;
    let shape: Vec<usize> =
        unsafe { arr.shape() }.iter().map(|d| d.as_isize().max(0) as usize).collect();
    let runs = run_offsets(&shape, &strides_of(arr));
    let inner = if runs.len() == 1 { n } else { *shape.last().unwrap_or(&1) };
    let fp16 = unsafe { arr.dataType() } == MLMultiArrayDataType::Float16;
    let mut out = Vec::with_capacity(n);
    unsafe {
        let p = arr.dataPointer().as_ptr();
        for &base in &runs {
            if fp16 {
                let src = (p as *const half::f16).add(base);
                out.extend((0..inner).map(|i| (*src.add(i)).to_f32()));
            } else {
                out.extend_from_slice(std::slice::from_raw_parts(
                    (p as *const f32).add(base),
                    inner,
                ));
            }
        }
    }
    out
}

/// Element offsets of each contiguous run, in logical order: one run for a packed array, else
/// one per innermost row.
fn run_offsets(shape: &[usize], strides: &[usize]) -> Vec<usize> {
    if is_contiguous(shape, strides) {
        return vec![0];
    }
    let mut idx = vec![0usize; shape.len()];
    let mut v = Vec::new();
    loop {
        v.push(offset(&idx, strides));
        if !bump_outer(&mut idx, shape) {
            return v;
        }
    }
}

/// `MLMultiArray` pads the innermost dimension for alignment, so element `k` of a logically
/// contiguous buffer is not always at offset `k`. Anything that assumes packing has to check.
fn strides_of(arr: &MLMultiArray) -> Vec<usize> {
    unsafe { arr.strides() }.iter().map(|n| n.as_isize().max(0) as usize).collect()
}

/// True when the array is packed row-major, which is the common case and takes a bulk copy.
fn is_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut want = 1usize;
    for d in (0..shape.len()).rev() {
        if strides[d] != want {
            return false;
        }
        want *= shape[d];
    }
    true
}

/// Bytes actually spanned by an array, which is not `count * elem_size` when it is padded.
fn byte_extent(arr: &MLMultiArray) -> usize {
    let shape: Vec<usize> =
        unsafe { arr.shape() }.iter().map(|d| d.as_isize().max(0) as usize).collect();
    let strides = strides_of(arr);
    byte_extent_of(&shape, &strides, unsafe { arr.dataType() })
}

fn byte_extent_of(shape: &[usize], strides: &[usize], dt: MLMultiArrayDataType) -> usize {
    let last: usize = shape.iter().zip(strides).map(|(d, s)| d.saturating_sub(1) * s).sum();
    (last + 1) * elem_size(dt)
}

fn offset(idx: &[usize], strides: &[usize]) -> usize {
    idx.iter().zip(strides).map(|(i, s)| i * s).sum()
}

/// Advance every axis but the innermost, which the caller copies as one run.
fn bump_outer(idx: &mut [usize], shape: &[usize]) -> bool {
    if idx.len() < 2 {
        return false;
    }
    for d in (0..idx.len() - 1).rev() {
        idx[d] += 1;
        if idx[d] < shape[d] {
            return true;
        }
        idx[d] = 0;
    }
    false
}
