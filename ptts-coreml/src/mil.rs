//! A small builder for CoreML ML Program graphs.
//!
//! Covers the ops this model needs rather than all of MIL. Adding one is a few lines: give it a
//! type string, bind its inputs, declare the output shape. Every shape is concrete: the Neural
//! Engine will not take a graph with a symbolic dimension anywhere in it.

use crate::blob::{BlobDType, BlobWriter};
use crate::proto::core_ml::specification as spec;
use crate::proto::core_ml::specification::mil_spec as m;
use std::collections::HashMap;

pub const OPSET: &str = "CoreML8";
pub const SPEC_VERSION: i32 = 9;

/// A model and the weights blob it refers to.
pub type Built = (spec::Model, Option<Vec<u8>>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    Fp32,
    Fp16,
    Int32,
    Str,
    Bool,
    Uint8,
}

impl DType {
    /// MIL `DataType` enum value.
    fn mil(self) -> i32 {
        match self {
            DType::Fp16 => 10,
            DType::Fp32 => 11,
            DType::Int32 => 23,
            DType::Str => 2,
            DType::Bool => 1,
            DType::Uint8 => 31,
        }
    }
    /// `ArrayFeatureType.ArrayDataType`, which uses a different numbering to MIL's.
    fn array(self) -> i32 {
        match self {
            DType::Fp16 => 65552,
            DType::Fp32 => 65568,
            DType::Int32 => 131104,
            DType::Str | DType::Bool | DType::Uint8 => {
                panic!(
                    "strings, bools and table indices are op parameters, never model inputs or outputs"
                )
            }
        }
    }
}

/// The GELU a checkpoint was trained with: the exact one, or its tanh approximation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gelu {
    Tanh,
    #[default]
    Erf,
}

fn tensor_type(dt: DType, shape: &[usize]) -> m::ValueType {
    m::ValueType {
        r#type: Some(m::value_type::Type::TensorType(m::TensorType {
            data_type: dt.mil(),
            rank: shape.len() as i64,
            dimensions: shape
                .iter()
                .map(|&d| m::Dimension {
                    dimension: Some(m::dimension::Dimension::Constant(
                        m::dimension::ConstantDimension { size: d as u64 },
                    )),
                })
                .collect(),
            attributes: HashMap::new(),
        })),
    }
}

fn str_value(s: &str) -> m::Value {
    m::Value {
        doc_string: String::new(),
        // Every attribute Value needs a type or the compiler rejects the op with
        // "Cannot parse a null value type". STRING is MIL DataType 2, rank 0.
        r#type: Some(m::ValueType {
            r#type: Some(m::value_type::Type::TensorType(m::TensorType {
                data_type: 2,
                rank: 0,
                dimensions: Vec::new(),
                attributes: HashMap::new(),
            })),
        }),
        value: Some(m::value::Value::ImmediateValue(m::value::ImmediateValue {
            value: Some(m::value::immediate_value::Value::Tensor(m::TensorValue {
                value: Some(m::tensor_value::Value::Strings(m::tensor_value::RepeatedStrings {
                    values: vec![s.to_string()],
                })),
            })),
        })),
    }
}

/// A value in the graph: its name plus enough type information to declare consumers.
#[derive(Clone, Debug)]
pub struct Var {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

pub struct Builder {
    ops: Vec<m::Operation>,
    inputs: Vec<m::NamedValueType>,
    /// The same inputs as `(name, type, shape)`, for the model description.
    described: Vec<(String, DType, Vec<usize>)>,
    /// Element type every float constant is emitted in. CoreML requires an op's inputs and
    /// output to agree exactly, so this has to match whatever the graph's tensors are.
    float: DType,
    /// Weight payloads, referenced from the graph by offset.
    blob: BlobWriter,
    next: usize,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        Self::with_blob(BlobWriter::new())
    }

    /// Build a function against an existing `BlobWriter`, so multiple functions in one program
    /// share a single deduplicated `weight.bin` even when one uses only a subset of weights.
    pub fn with_blob(blob: BlobWriter) -> Self {
        Self {
            ops: Vec::new(),
            inputs: Vec::new(),
            described: Vec::new(),
            float: DType::Fp32,
            blob,
            next: 0,
        }
    }

    /// Emit float constants in `dt`. Set this before building anything.
    pub fn with_float(mut self, dt: DType) -> Self {
        self.float = dt;
        self
    }

    /// A weight: in the blob unless it is tiny, in the graph's float type.
    pub fn weight(&mut self, data: &[f32], shape: &[usize]) -> Var {
        if data.len() >= 4096 { self.const_blob(data, shape) } else { self.const_f32(data, shape) }
    }

    fn value_from_blob(
        &mut self,
        dt: DType,
        bdt: BlobDType,
        bytes: &[u8],
        shape: &[usize],
    ) -> m::Value {
        let off = self.blob.add(bdt, bytes);
        m::Value {
            doc_string: String::new(),
            r#type: Some(tensor_type(dt, shape)),
            value: Some(m::value::Value::BlobFileValue(m::value::BlobFileValue {
                file_name: "@model_path/weights/weight.bin".to_string(),
                offset: off,
            })),
        }
    }

    /// A `[rows, cols]` matrix palettized to 8 bits, one table per `group` rows, expanded in the
    /// graph by `constexpr_lut_to_dense`.
    pub fn const_lut8(&mut self, data: &[f32], shape: &[usize], group: usize) -> Var {
        let (rows, cols) = (shape[0], shape[1]);
        let (idx, tables) = crate::blob::palettize8(data, rows, cols, group);
        let dt = self.float;
        let idx_val = self.value_from_blob(DType::Uint8, BlobDType::Uint8, &idx, shape);
        let tb: Vec<u8> =
            tables.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
        let lut_val =
            self.value_from_blob(DType::Fp16, BlobDType::Fp16, &tb, &[rows / group, 1, 256, 1]);
        let name = self.fresh("p");
        let mut attributes = HashMap::new();
        attributes.insert("name".to_string(), str_value(&name));
        let arg = |v| m::Argument {
            arguments: vec![m::argument::Binding {
                binding: Some(m::argument::binding::Binding::Value(v)),
            }],
        };
        let inputs = HashMap::from([
            ("indices".to_string(), arg(idx_val)),
            ("lut".to_string(), arg(lut_val)),
        ]);
        self.ops.push(m::Operation {
            r#type: "constexpr_lut_to_dense".to_string(),
            inputs,
            outputs: vec![m::NamedValueType {
                name: name.clone(),
                r#type: Some(tensor_type(dt, shape)),
            }],
            blocks: Vec::new(),
            attributes,
        });
        Var { name, dtype: dt, shape: shape.to_vec() }
    }

    /// A float constant held in the weights blob.
    pub fn const_blob(&mut self, data: &[f32], shape: &[usize]) -> Var {
        let dt = self.float;
        let (bdt, bytes) = match dt {
            DType::Fp16 => (
                BlobDType::Fp16,
                data.iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            _ => (BlobDType::Fp32, data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
        };
        let val = self.value_from_blob(dt, bdt, &bytes, shape);
        let name = self.fresh("c");
        self.emit_const(&name, val, dt, shape)
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.next += 1;
        format!("{prefix}_{}", self.next)
    }

    /// Declare a model input.
    pub fn input(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Var {
        self.inputs.push(m::NamedValueType {
            name: name.to_string(),
            r#type: Some(tensor_type(dtype, shape)),
        });
        self.described.push((name.to_string(), dtype, shape.to_vec()));
        Var { name: name.to_string(), dtype, shape: shape.to_vec() }
    }

    /// An inline constant. Large tensors should go in the weights blob instead; this puts the
    /// bytes straight into the protobuf.
    pub fn const_f32(&mut self, data: &[f32], shape: &[usize]) -> Var {
        let name = self.fresh("c");
        let dt = self.float;
        // fp16 has no repeated field in TensorValue, so it travels as raw little-endian bytes.
        let payload = match dt {
            DType::Fp16 => {
                let mut bytes = Vec::with_capacity(data.len() * 2);
                for &v in data {
                    bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
                m::tensor_value::Value::Bytes(m::tensor_value::RepeatedBytes { values: bytes })
            }
            _ => m::tensor_value::Value::Floats(m::tensor_value::RepeatedFloats {
                values: data.to_vec(),
            }),
        };
        let val = m::Value {
            doc_string: String::new(),
            r#type: Some(tensor_type(dt, shape)),
            value: Some(m::value::Value::ImmediateValue(m::value::ImmediateValue {
                value: Some(m::value::immediate_value::Value::Tensor(m::TensorValue {
                    value: Some(payload),
                })),
            })),
        };
        self.emit_const(&name, val, dt, shape)
    }

    pub fn const_i32(&mut self, data: &[i32], shape: &[usize]) -> Var {
        let name = self.fresh("c");
        let val = m::Value {
            doc_string: String::new(),
            r#type: Some(tensor_type(DType::Int32, shape)),
            value: Some(m::value::Value::ImmediateValue(m::value::ImmediateValue {
                value: Some(m::value::immediate_value::Value::Tensor(m::TensorValue {
                    value: Some(m::tensor_value::Value::Ints(m::tensor_value::RepeatedInts {
                        values: data.to_vec(),
                    })),
                })),
            })),
        };
        self.emit_const(&name, val, DType::Int32, shape)
    }

    /// A string parameter, e.g. `gelu`'s `mode` or `conv`'s `pad_type`.
    pub fn const_str(&mut self, v: &str) -> Var {
        let name = self.fresh("s");
        let mut val = str_value(v);
        val.r#type = Some(tensor_type(DType::Str, &[]));
        self.emit_const(&name, val, DType::Str, &[])
    }

    pub fn scalar_f32(&mut self, v: f32) -> Var {
        self.const_f32(&[v], &[])
    }

    pub fn scalar_i32(&mut self, v: i32) -> Var {
        self.const_i32(&[v], &[])
    }

    fn emit_const(&mut self, name: &str, val: m::Value, dt: DType, shape: &[usize]) -> Var {
        // `const` takes no input bindings: coremltools puts the payload in attributes["val"].
        let mut attributes = HashMap::new();
        attributes.insert("name".to_string(), str_value(name));
        attributes.insert("val".to_string(), val);
        self.ops.push(m::Operation {
            r#type: "const".to_string(),
            inputs: HashMap::new(),
            outputs: vec![m::NamedValueType {
                name: name.to_string(),
                r#type: Some(tensor_type(dt, shape)),
            }],
            blocks: Vec::new(),
            attributes,
        });
        Var { name: name.to_string(), dtype: dt, shape: shape.to_vec() }
    }

    /// `concat`, whose `values` parameter takes several bindings under one key.
    pub fn concat(&mut self, values: &[&Var], axis: i32, out_shape: &[usize]) -> Var {
        let dtype = values[0].dtype;
        let ax = self.scalar_i32(axis);
        let no = self.const_bool(false);
        let name = self.fresh("v");
        let mut inputs = HashMap::new();
        inputs.insert(
            "values".to_string(),
            m::Argument {
                arguments: values
                    .iter()
                    .map(|v| m::argument::Binding {
                        binding: Some(m::argument::binding::Binding::Name(v.name.clone())),
                    })
                    .collect(),
            },
        );
        for (k, v) in [("axis", &ax), ("interleave", &no)] {
            inputs.insert(
                k.to_string(),
                m::Argument {
                    arguments: vec![m::argument::Binding {
                        binding: Some(m::argument::binding::Binding::Name(v.name.clone())),
                    }],
                },
            );
        }
        let mut attributes = HashMap::new();
        attributes.insert("name".to_string(), str_value(&name));
        self.ops.push(m::Operation {
            r#type: "concat".to_string(),
            inputs,
            outputs: vec![m::NamedValueType {
                name: name.clone(),
                r#type: Some(tensor_type(dtype, out_shape)),
            }],
            blocks: Vec::new(),
            attributes,
        });
        Var { name, dtype, shape: out_shape.to_vec() }
    }

    pub fn const_bool(&mut self, v: bool) -> Var {
        let name = self.fresh("b");
        let val = m::Value {
            doc_string: String::new(),
            r#type: Some(tensor_type(DType::Bool, &[])),
            value: Some(m::value::Value::ImmediateValue(m::value::ImmediateValue {
                value: Some(m::value::immediate_value::Value::Tensor(m::TensorValue {
                    value: Some(m::tensor_value::Value::Bools(m::tensor_value::RepeatedBools {
                        values: vec![v],
                    })),
                })),
            })),
        };
        self.emit_const(&name, val, DType::Bool, &[])
    }

    pub fn reshape(&mut self, x: &Var, shape: &[usize]) -> Var {
        let sv =
            self.const_i32(&shape.iter().map(|&d| d as i32).collect::<Vec<_>>(), &[shape.len()]);
        let dt = x.dtype;
        self.op("reshape", &[("x", x), ("shape", &sv)], dt, shape)
    }

    pub fn transpose(&mut self, x: &Var, perm: &[i32], out_shape: &[usize]) -> Var {
        let p = self.const_i32(perm, &[perm.len()]);
        let dt = x.dtype;
        self.op("transpose", &[("x", x), ("perm", &p)], dt, out_shape)
    }

    /// `matmul` with optional transposes, as MIL spells them.
    pub fn matmul(&mut self, a: &Var, b: &Var, tb: bool, out_shape: &[usize]) -> Var {
        let fa = self.const_bool(false);
        let fb = self.const_bool(tb);
        let dt = a.dtype;
        self.op(
            "matmul",
            &[("x", a), ("y", b), ("transpose_x", &fa), ("transpose_y", &fb)],
            dt,
            out_shape,
        )
    }

    pub fn add(&mut self, a: &Var, b: &Var, out_shape: &[usize]) -> Var {
        let dt = a.dtype;
        self.op("add", &[("x", a), ("y", b)], dt, out_shape)
    }

    pub fn sub(&mut self, a: &Var, b: &Var, out_shape: &[usize]) -> Var {
        let dt = a.dtype;
        self.op("sub", &[("x", a), ("y", b)], dt, out_shape)
    }

    pub fn mul(&mut self, a: &Var, b: &Var, out_shape: &[usize]) -> Var {
        let dt = a.dtype;
        self.op("mul", &[("x", a), ("y", b)], dt, out_shape)
    }

    pub fn div(&mut self, a: &Var, b: &Var, out_shape: &[usize]) -> Var {
        self.op("real_div", &[("x", a), ("y", b)], a.dtype, out_shape)
    }

    /// The larger of `a` and `b`, elementwise.
    pub fn maximum(&mut self, a: &Var, b: &Var, out_shape: &[usize]) -> Var {
        self.op("maximum", &[("x", a), ("y", b)], a.dtype, out_shape)
    }

    /// The smaller of `a` and `b`, elementwise.
    pub fn minimum(&mut self, a: &Var, b: &Var, out_shape: &[usize]) -> Var {
        self.op("minimum", &[("x", a), ("y", b)], a.dtype, out_shape)
    }

    /// An elementwise op whose only input is `x`: `abs`, `sqrt`, `tanh`.
    pub fn unary(&mut self, ty: &str, x: &Var) -> Var {
        self.op(ty, &[("x", x)], x.dtype, &x.shape)
    }

    pub fn neg(&mut self, x: &Var) -> Var {
        let m1 = match x.dtype {
            DType::Fp16 | DType::Fp32 => self.scalar_f32(-1.0),
            _ => self.scalar_i32(-1),
        };
        let sh = x.shape.clone();
        self.mul(x, &m1, &sh)
    }

    pub fn layer_norm(&mut self, x: &Var, gamma: &Var, beta: &Var, eps: f32) -> Var {
        let axes = self.const_i32(&[-1], &[1]);
        let e = self.scalar_f32(eps);
        let dt = x.dtype;
        let sh = x.shape.clone();
        self.op(
            "layer_norm",
            &[("x", x), ("axes", &axes), ("gamma", gamma), ("beta", beta), ("epsilon", &e)],
            dt,
            &sh,
        )
    }

    pub fn gelu(&mut self, x: &Var, kind: Gelu) -> Var {
        let mode = self.const_str(match kind {
            Gelu::Erf => "EXACT",
            Gelu::Tanh => "TANH_APPROXIMATION",
        });
        let dt = x.dtype;
        let sh = x.shape.clone();
        self.op("gelu", &[("x", x), ("mode", &mode)], dt, &sh)
    }

    pub fn silu(&mut self, x: &Var) -> Var {
        let dt = x.dtype;
        let sh = x.shape.clone();
        self.op("silu", &[("x", x)], dt, &sh)
    }

    pub fn elu(&mut self, x: &Var) -> Var {
        let a = self.scalar_f32(1.0);
        let dt = x.dtype;
        let sh = x.shape.clone();
        self.op("elu", &[("x", x), ("alpha", &a)], dt, &sh)
    }

    pub fn softmax(&mut self, x: &Var, axis: i32) -> Var {
        let ax = self.scalar_i32(axis);
        let dt = x.dtype;
        let sh = x.shape.clone();
        self.op("softmax", &[("x", x), ("axis", &ax)], dt, &sh)
    }

    pub fn reduce_sum(
        &mut self,
        x: &Var,
        axes: &[i32],
        keep_dims: bool,
        out_shape: &[usize],
    ) -> Var {
        self.reduce("reduce_sum", x, axes, keep_dims, out_shape)
    }

    /// `reduce_sum`, `reduce_mean` or `reduce_max` over `axes`.
    pub fn reduce(
        &mut self,
        ty: &str,
        x: &Var,
        axes: &[i32],
        keep_dims: bool,
        out_shape: &[usize],
    ) -> Var {
        let ax = self.const_i32(axes, &[axes.len()]);
        let kd = self.const_bool(keep_dims);
        let dt = x.dtype;
        self.op(ty, &[("x", x), ("axes", &ax), ("keep_dims", &kd)], dt, out_shape)
    }

    pub fn linear(&mut self, x: &Var, w: &Var, bias: Option<&Var>, out_shape: &[usize]) -> Var {
        let dt = x.dtype;
        match bias {
            Some(b) => self.op("linear", &[("x", x), ("weight", w), ("bias", b)], dt, out_shape),
            None => {
                // `linear` requires a bias; a zero vector is cheaper than a separate matmul path.
                let n = *out_shape.last().unwrap();
                let z = self.const_f32(&vec![0f32; n], &[n]);
                self.op("linear", &[("x", x), ("weight", w), ("bias", &z)], dt, out_shape)
            }
        }
    }

    /// 1-D convolution, no padding: streaming layers carry their left context in a buffer.
    pub fn conv1d(
        &mut self,
        x: &Var,
        w: &Var,
        bias: Option<&Var>,
        groups: usize,
        out_shape: &[usize],
    ) -> Var {
        self.conv1d_with(x, w, bias, (1, 1, groups), out_shape)
    }

    /// [`Self::conv1d`] with a `(stride, dilation, groups)`.
    pub fn conv1d_with(
        &mut self,
        x: &Var,
        w: &Var,
        bias: Option<&Var>,
        (stride, dilation, groups): (usize, usize, usize),
        out_shape: &[usize],
    ) -> Var {
        let strides = self.const_i32(&[stride as i32], &[1]);
        let dil = self.const_i32(&[dilation as i32], &[1]);
        let pad = self.const_i32(&[0, 0], &[2]);
        let pt = self.const_str("custom");
        let g = self.scalar_i32(groups as i32);
        let dt = x.dtype;
        let mut args: Vec<(&str, &Var)> = vec![
            ("x", x),
            ("weight", w),
            ("strides", &strides),
            ("dilations", &dil),
            ("pad", &pad),
            ("pad_type", &pt),
            ("groups", &g),
        ];
        if let Some(b) = bias {
            args.push(("bias", b));
        }
        self.op("conv", &args, dt, out_shape)
    }

    /// 1-D transposed convolution. `out_shape` is passed explicitly, as MIL wants.
    pub fn conv_transpose1d(
        &mut self,
        x: &Var,
        w: &Var,
        bias: Option<&Var>,
        stride: usize,
        groups: usize,
        out_shape: &[usize],
    ) -> Var {
        let strides = self.const_i32(&[stride as i32], &[1]);
        let dil = self.const_i32(&[1], &[1]);
        let pad = self.const_i32(&[0, 0], &[2]);
        let pt = self.const_str("custom");
        let g = self.scalar_i32(groups as i32);
        let os = self.const_i32(
            &out_shape.iter().map(|&d| d as i32).collect::<Vec<_>>(),
            &[out_shape.len()],
        );
        let dt = x.dtype;
        let mut args: Vec<(&str, &Var)> = vec![
            ("x", x),
            ("weight", w),
            ("strides", &strides),
            ("dilations", &dil),
            ("pad", &pad),
            ("pad_type", &pt),
            ("groups", &g),
            ("output_shape", &os),
        ];
        if let Some(b) = bias {
            args.push(("bias", b));
        }
        self.op("conv_transpose", &args, dt, out_shape)
    }

    /// `x[..., -n.., ...]` along `axis`: a tail whose start is measured from the end, so it
    /// does not depend on the (possibly symbolic) length of the axis.
    pub fn slice_tail(&mut self, x: &Var, axis: usize, n: usize, out_shape: &[usize]) -> Var {
        let rank = x.shape.len();
        let mut begin = vec![0i32; rank];
        begin[axis] = -(n as i32);
        let bmask: Vec<bool> = (0..rank).map(|i| i != axis).collect();
        let emask = vec![true; rank];
        self.slice_masked(x, &begin, &vec![0i32; rank], &bmask, &emask, out_shape)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn slice_masked(
        &mut self,
        x: &Var,
        begin: &[i32],
        end: &[i32],
        begin_mask: &[bool],
        end_mask: &[bool],
        out_shape: &[usize],
    ) -> Var {
        let b = self.const_i32(begin, &[begin.len()]);
        let e = self.const_i32(end, &[end.len()]);
        let bm = self.const_bools(begin_mask);
        let em = self.const_bools(end_mask);
        let dt = x.dtype;
        self.op(
            "slice_by_index",
            &[("x", x), ("begin", &b), ("end", &e), ("begin_mask", &bm), ("end_mask", &em)],
            dt,
            out_shape,
        )
    }

    pub fn const_bools(&mut self, vs: &[bool]) -> Var {
        let name = self.fresh("b");
        let val = m::Value {
            doc_string: String::new(),
            r#type: Some(tensor_type(DType::Bool, &[vs.len()])),
            value: Some(m::value::Value::ImmediateValue(m::value::ImmediateValue {
                value: Some(m::value::immediate_value::Value::Tensor(m::TensorValue {
                    value: Some(m::tensor_value::Value::Bools(m::tensor_value::RepeatedBools {
                        values: vs.to_vec(),
                    })),
                })),
            })),
        };
        self.emit_const(&name, val, DType::Bool, &[vs.len()])
    }

    /// A contiguous slice: `x[begin..end]` per axis, with masks selecting which bounds apply.
    pub fn slice(&mut self, x: &Var, begin: &[i32], end: &[i32], out_shape: &[usize]) -> Var {
        let b = self.const_i32(begin, &[begin.len()]);
        let e = self.const_i32(end, &[end.len()]);
        let dtype = x.dtype;
        self.op("slice_by_index", &[("x", x), ("begin", &b), ("end", &e)], dtype, out_shape)
    }

    /// Give a value a stable name, so callers can find it in the output map.
    ///
    /// CoreML returns outputs keyed by name and `featureNames()` is unordered, so anything
    /// positional -- carrying streaming state between calls -- needs the names pinned.
    pub fn alias(&mut self, v: &Var, name: &str) -> Var {
        let mut attributes = HashMap::new();
        attributes.insert("name".to_string(), str_value(name));
        let mut inputs = HashMap::new();
        inputs.insert(
            "x".to_string(),
            m::Argument {
                arguments: vec![m::argument::Binding {
                    binding: Some(m::argument::binding::Binding::Name(v.name.clone())),
                }],
            },
        );
        self.ops.push(m::Operation {
            r#type: "identity".to_string(),
            inputs,
            outputs: vec![m::NamedValueType {
                name: name.to_string(),
                r#type: Some(tensor_type(v.dtype, &v.shape)),
            }],
            blocks: Vec::new(),
            attributes,
        });
        Var { name: name.to_string(), dtype: v.dtype, shape: v.shape.clone() }
    }

    /// Emit an op whose inputs are all previously-defined values.
    pub fn op(
        &mut self,
        ty: &str,
        args: &[(&str, &Var)],
        out_dtype: DType,
        out_shape: &[usize],
    ) -> Var {
        let name = self.fresh("v");
        let inputs = args
            .iter()
            .map(|(k, v)| {
                (
                    k.to_string(),
                    m::Argument {
                        arguments: vec![m::argument::Binding {
                            binding: Some(m::argument::binding::Binding::Name(v.name.clone())),
                        }],
                    },
                )
            })
            .collect();
        let mut attributes = HashMap::new();
        attributes.insert("name".to_string(), str_value(&name));
        self.ops.push(m::Operation {
            r#type: ty.to_string(),
            inputs,
            outputs: vec![m::NamedValueType {
                name: name.clone(),
                r#type: Some(tensor_type(out_dtype, out_shape)),
            }],
            blocks: Vec::new(),
            attributes,
        });
        Var { name, dtype: out_dtype, shape: out_shape.to_vec() }
    }

    /// Finish one function of a multi-function program, handing back its description, MIL
    /// function, and the shared `BlobWriter` for subsequent functions.
    pub fn finish_function(
        self,
        name: &str,
        outputs: &[&Var],
    ) -> (spec::FunctionDescription, m::Function, BlobWriter) {
        let block = m::Block {
            inputs: Vec::new(),
            outputs: outputs.iter().map(|v| v.name.clone()).collect(),
            operations: self.ops,
            attributes: HashMap::new(),
        };
        let function = m::Function {
            inputs: self.inputs,
            opset: OPSET.to_string(),
            block_specializations: HashMap::from([(OPSET.to_string(), block)]),
            attributes: HashMap::new(),
        };
        let feature = |fname: &str, dt: DType, shape: &[usize]| spec::FeatureDescription {
            name: fname.to_string(),
            short_description: String::new(),
            r#type: Some(spec::FeatureType {
                is_optional: false,
                r#type: Some(spec::feature_type::Type::MultiArrayType(spec::ArrayFeatureType {
                    shape: shape.iter().map(|&d| d as i64).collect(),
                    data_type: dt.array(),
                })),
            }),
        };
        let desc = spec::FunctionDescription {
            name: name.to_string(),
            input: self
                .described
                .iter()
                .map(|(fname, dt, shape)| feature(fname, *dt, shape))
                .collect(),
            output: outputs.iter().map(|v| feature(&v.name, v.dtype, &v.shape)).collect(),
        };
        (desc, function, self.blob)
    }

    /// Finish, producing the model and the weights blob it refers to.
    pub fn finish_with_weights(self, outputs: &[&Var]) -> (spec::Model, Option<Vec<u8>>) {
        let (desc, function, blob) = self.finish_function("main", outputs);
        let weights = (!blob.is_empty()).then(|| blob.finish());
        let model = spec::Model {
            specification_version: SPEC_VERSION,
            description: Some(spec::ModelDescription {
                input: desc.input,
                output: desc.output,
                ..Default::default()
            }),
            is_updatable: false,
            r#type: Some(spec::model::Type::MlProgram(m::Program {
                version: 1,
                functions: HashMap::from([("main".to_string(), function)]),
                doc_string: String::new(),
                attributes: HashMap::new(),
            })),
        };
        (model, weights)
    }
}

/// Assemble a multi-function program whose functions were built over one shared `BlobWriter`.
/// The first function is the program's default.
pub fn program_with_blob(
    functions_in: Vec<(spec::FunctionDescription, m::Function)>,
    blob: BlobWriter,
) -> Result<Built, String> {
    let default_function_name =
        functions_in.first().map(|(d, _)| d.name.clone()).ok_or("a program needs a function")?;
    let mut described = Vec::with_capacity(functions_in.len());
    let mut functions = HashMap::with_capacity(functions_in.len());
    for (desc, func) in functions_in {
        functions.insert(desc.name.clone(), func);
        described.push(desc);
    }
    let weights = (!blob.is_empty()).then(|| blob.finish());
    let model = spec::Model {
        specification_version: SPEC_VERSION,
        description: Some(spec::ModelDescription {
            functions: described,
            default_function_name,
            ..Default::default()
        }),
        is_updatable: false,
        r#type: Some(spec::model::Type::MlProgram(m::Program {
            version: 1,
            functions,
            doc_string: String::new(),
            attributes: HashMap::new(),
        })),
    };
    Ok((model, weights))
}

/// One program from models built alone over identical weights: each model's `main` becomes the
/// function of the given name, all of them reading one copy of the weights, and the first is
/// the default. Load one with `MLModelConfiguration.functionName`.
pub fn program(models: Vec<(&str, Built)>) -> Result<Built, String> {
    let default_function_name =
        models.first().map(|(n, _)| n.to_string()).ok_or("a program needs a function")?;
    let (mut weights, mut functions, mut described) = (None, HashMap::new(), Vec::new());
    for (i, (name, (model, blob))) in models.into_iter().enumerate() {
        if i == 0 {
            weights = blob;
        } else if blob != weights {
            return Err(format!("`{name}`'s weights differ from `{default_function_name}`'s"));
        }
        let desc = model.description.unwrap_or_default();
        let input = desc.input;
        let output = desc.output;
        described.push(spec::FunctionDescription { name: name.to_string(), input, output });
        let Some(spec::model::Type::MlProgram(mut p)) = model.r#type else {
            return Err(format!("`{name}` is not an ML Program"));
        };
        let main = p.functions.remove("main").ok_or_else(|| format!("`{name}` has no main"))?;
        functions.insert(name.to_string(), main);
    }
    let model = spec::Model {
        specification_version: SPEC_VERSION,
        description: Some(spec::ModelDescription {
            functions: described,
            default_function_name,
            ..Default::default()
        }),
        is_updatable: false,
        r#type: Some(spec::model::Type::MlProgram(m::Program {
            version: 1,
            functions,
            doc_string: String::new(),
            attributes: HashMap::new(),
        })),
    };
    Ok((model, weights))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(w: f32, t: usize) -> Built {
        let mut b = Builder::new();
        let x = b.input("x", DType::Fp32, &[1, t, 64]);
        let w = b.const_blob(&[w; 64 * 64], &[64, 64]);
        let y = b.linear(&x, &w, None, &[1, t, 64]);
        b.finish_with_weights(&[&y])
    }

    #[test]
    fn functions_share_one_blob_and_the_first_is_the_default() {
        let (model, blob) =
            program(vec![("step", graph(1.0, 1)), ("prefill", graph(1.0, 8))]).unwrap();
        assert_eq!(blob, graph(1.0, 1).1);
        let desc = model.description.unwrap();
        assert_eq!(desc.default_function_name, "step");
        assert!(desc.input.is_empty() && desc.output.is_empty());
        let names: Vec<_> = desc.functions.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["step", "prefill"]);
        let Some(spec::model::Type::MlProgram(p)) = model.r#type else { panic!("not a program") };
        let mut functions: Vec<_> = p.functions.keys().map(String::as_str).collect();
        functions.sort();
        assert_eq!(functions, ["prefill", "step"]);
    }

    #[test]
    fn different_weights_or_no_function_are_refused() {
        assert!(program(vec![("a", graph(1.0, 1)), ("b", graph(2.0, 1))]).is_err());
        assert!(program(vec![]).is_err());
    }

    #[test]
    fn program_with_blob_deduplicates_shared_subset_weights() {
        let shared = [1.0f32; 64 * 64];
        let extra = [2.0f32; 64 * 64];

        let mut b1 = Builder::with_blob(BlobWriter::new());
        let x1 = b1.input("x", DType::Fp32, &[1, 1, 64]);
        let w1 = b1.const_blob(&shared, &[64, 64]);
        let w2 = b1.const_blob(&extra, &[64, 64]);
        let y1 = b1.linear(&x1, &w1, None, &[1, 1, 64]);
        let y1 = b1.linear(&y1, &w2, None, &[1, 1, 64]);
        let (d1, f1, blob) = b1.finish_function("step", &[&y1]);

        let mut b2 = Builder::with_blob(blob);
        let x2 = b2.input("x", DType::Fp32, &[1, 8, 64]);
        let w1_again = b2.const_blob(&shared, &[64, 64]);
        let y2 = b2.linear(&x2, &w1_again, None, &[1, 8, 64]);
        let (d2, f2, blob) = b2.finish_function("prefill", &[&y2]);

        let (model, weights) = program_with_blob(vec![(d1, f1), (d2, f2)], blob).unwrap();
        let bytes = weights.unwrap();
        // Only the two unique tensors (`shared` and `extra`) are stored in the blob.
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 2);
        let desc = model.description.unwrap();
        assert_eq!(desc.default_function_name, "step");
        assert_eq!(desc.functions.len(), 2);
    }
}
