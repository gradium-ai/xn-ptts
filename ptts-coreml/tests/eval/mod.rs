//! A slow reference evaluator for the packages this crate writes, so that a graph's arithmetic
//! can be checked without an Apple device. It reads the files Core ML reads, covers the ops
//! Graphon's graphs use, and refuses a graph whose declared shapes or types are not what its ops
//! give. It cannot tell where Core ML would place an op, or how fast it runs.

use prost::Message;
use ptts_coreml::graphon::stream::Graph;
use ptts_coreml::proto::core_ml::specification as spec;
use spec::mil_spec as m;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const FP16: i32 = 10;
const FP32: i32 = 11;

/// A tensor, whatever its type: every integer and bool the graphs hold is exact in f32.
#[derive(Clone, Debug)]
struct Value {
    dtype: i32,
    shape: Vec<usize>,
    data: Vec<f32>,
    text: String,
}

impl Value {
    fn ints(&self) -> Vec<i64> {
        self.data.iter().map(|&v| v as i64).collect()
    }
}

struct Op {
    kind: String,
    inputs: HashMap<String, Vec<String>>,
    output: String,
    dtype: i32,
    shape: Vec<usize>,
}

pub struct Program {
    inputs: Vec<(String, i32, Vec<usize>)>,
    outputs: Vec<String>,
    consts: HashMap<String, Arc<Value>>,
    ops: Vec<Op>,
    /// Round every fp16 result to fp16, as hardware does, and lose the products the Neural Engine
    /// does ([`LEAST`]). Off, a graph computes in f32.
    round: bool,
}

fn declared(t: &Option<m::ValueType>) -> (i32, Vec<usize>) {
    let Some(m::value_type::Type::TensorType(t)) = t.as_ref().and_then(|t| t.r#type.as_ref())
    else {
        panic!("a value without a tensor type")
    };
    let dim = |d: &m::Dimension| match d.dimension {
        Some(m::dimension::Dimension::Constant(ref c)) => c.size as usize,
        _ => panic!("a symbolic dimension"),
    };
    let shape: Vec<usize> = t.dimensions.iter().map(dim).collect();
    assert_eq!(shape.len(), t.rank as usize);
    (t.data_type, shape)
}

fn half_floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect()
}

fn constant(v: &m::Value, blob: &[u8]) -> Value {
    let (dtype, shape) = declared(&v.r#type);
    let mut text = String::new();
    let data = match v.value.as_ref().expect("an empty constant") {
        m::value::Value::BlobFileValue(f) => {
            let at = |o: usize, n: usize| &blob[f.offset as usize + o..][..n];
            assert_eq!(at(0, 4), 0xdead_beefu32.to_le_bytes());
            let long = |o| u64::from_le_bytes(at(o, 8).try_into().unwrap()) as usize;
            let bytes = &blob[long(16)..][..long(8)];
            match dtype {
                FP16 => half_floats(bytes),
                _ => bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            }
        }
        m::value::Value::ImmediateValue(v) => {
            let Some(m::value::immediate_value::Value::Tensor(t)) = &v.value else {
                panic!("an immediate that is not a tensor")
            };
            match t.value.as_ref().expect("an empty tensor") {
                m::tensor_value::Value::Floats(v) => v.values.clone(),
                m::tensor_value::Value::Ints(v) => v.values.iter().map(|&v| v as f32).collect(),
                m::tensor_value::Value::Bools(v) => {
                    v.values.iter().map(|&v| f32::from(u8::from(v))).collect()
                }
                m::tensor_value::Value::Bytes(v) => half_floats(&v.values),
                m::tensor_value::Value::Strings(v) => {
                    text = v.values[0].clone();
                    vec![0.0]
                }
            }
        }
    };
    assert_eq!(data.len(), shape.iter().product::<usize>());
    Value { dtype, shape, data, text }
}

impl Program {
    pub fn open(package: &Path, round: bool) -> Self {
        let dir = package.join("Data/com.apple.CoreML");
        let model = std::fs::read(dir.join("model.mlmodel")).unwrap();
        let model = spec::Model::decode(model.as_slice()).unwrap();
        // A graph whose weights are all tiny has no such file.
        let blob = std::fs::read(dir.join("weights/weight.bin")).unwrap_or_default();
        let Some(spec::model::Type::MlProgram(mut program)) = model.r#type else {
            panic!("not an ML Program")
        };
        let main = program.functions.remove("main").unwrap();
        let block = &main.block_specializations[&main.opset];
        let (mut consts, mut ops) = (HashMap::new(), Vec::new());
        for op in &block.operations {
            let [out] = &op.outputs[..] else { panic!("{} has several outputs", op.r#type) };
            let (dtype, shape) = declared(&out.r#type);
            if op.r#type == "const" {
                let value = constant(&op.attributes["val"], &blob);
                assert_eq!((value.dtype, &value.shape), (dtype, &shape));
                consts.insert(out.name.clone(), Arc::new(value));
                continue;
            }
            let names = |a: &m::Argument| {
                let name = |b: &m::argument::Binding| {
                    let Some(m::argument::binding::Binding::Name(n)) = &b.binding else {
                        panic!("an argument that is not a name")
                    };
                    n.clone()
                };
                a.arguments.iter().map(name).collect()
            };
            ops.push(Op {
                kind: op.r#type.clone(),
                inputs: op.inputs.iter().map(|(k, a)| (k.clone(), names(a))).collect(),
                output: out.name.clone(),
                dtype,
                shape,
            });
        }
        let inputs = main.inputs.iter().map(|i| {
            let (dtype, shape) = declared(&i.r#type);
            (i.name.clone(), dtype, shape)
        });
        Self { inputs: inputs.collect(), outputs: block.outputs.clone(), consts, ops, round }
    }

    fn run(&self, inputs: &HashMap<String, Arc<Value>>) -> HashMap<String, Arc<Value>> {
        let mut env = inputs.clone();
        let least = if self.round { LEAST } else { 0.0 };
        for op in &self.ops {
            let find = |n: &String| env.get(n).or_else(|| self.consts.get(n)).expect(n).as_ref();
            let args = Args(
                op.inputs.iter().map(|(k, v)| (k.as_str(), v.iter().map(find).collect())).collect(),
            );
            let (shape, mut data) = eval(&op.kind, &args, op.dtype, least);
            assert_eq!(shape, op.shape, "{} {}", op.kind, op.output);
            if self.round && op.dtype == FP16 {
                data.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
            }
            let value = Value { dtype: op.dtype, shape, data, text: String::new() };
            env.insert(op.output.clone(), Arc::new(value));
        }
        self.outputs.iter().map(|n| (n.clone(), env[n].clone())).collect()
    }
}

struct Args<'a>(HashMap<&'a str, Vec<&'a Value>>);

impl Args<'_> {
    fn get(&self, name: &str) -> &Value {
        self.0.get(name).unwrap_or_else(|| panic!("no argument {name}"))[0]
    }
    fn int(&self, name: &str) -> i64 {
        self.get(name).data[0] as i64
    }
}

/// The smallest product that counts in the Neural Engine's matrix products and convolutions, as
/// fitted to what an M5 Pro computes on a real model.
const LEAST: f32 = 1.0 / 32768.0;

/// `a` times `b`, or 0 if it is smaller than `least`.
fn product(a: f32, b: f32, least: f32) -> f32 {
    let p = a * b;
    if p.abs() < least { 0.0 } else { p }
}

fn dot(a: &[f32], b: &[f32], least: f32) -> f32 {
    let mut acc = [0f32; 16];
    for (a, b) in a.chunks(16).zip(b.chunks(16)) {
        for ((acc, a), b) in acc.iter_mut().zip(a).zip(b) {
            *acc += product(*a, *b, least);
        }
    }
    acc.iter().sum()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    (0..shape.len()).map(|i| shape[i + 1..].iter().product()).collect()
}

/// Every index of `shape`, in order, mapped through `f`.
fn indexed(shape: &[usize], mut f: impl FnMut(&[usize]) -> f32) -> Vec<f32> {
    let mut idx = vec![0; shape.len()];
    let mut out = Vec::with_capacity(shape.iter().product());
    for _ in 0..shape.iter().product() {
        out.push(f(&idx));
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

fn binary(a: &Value, b: &Value, f: impl Fn(f32, f32) -> f32) -> (Vec<usize>, Vec<f32>) {
    if a.shape == b.shape {
        return (a.shape.clone(), a.data.iter().zip(&b.data).map(|(x, y)| f(*x, *y)).collect());
    }
    let rank = a.shape.len().max(b.shape.len());
    let pad = |s: &[usize]| [vec![1; rank - s.len()], s.to_vec()].concat();
    let (sa, sb) = (pad(&a.shape), pad(&b.shape));
    let shape: Vec<usize> = sa.iter().zip(&sb).map(|(x, y)| *x.max(y)).collect();
    let steps = |s: &[usize]| -> Vec<usize> {
        let fits = |i: usize| s[i] == shape[i] || s[i] == 1;
        assert!((0..rank).all(fits), "{sa:?} against {sb:?}");
        strides(s).iter().zip(s).map(|(st, &n)| if n == 1 { 0 } else { *st }).collect()
    };
    let (ta, tb) = (steps(&sa), steps(&sb));
    let at = |i: &[usize], t: &[usize]| i.iter().zip(t).map(|(i, t)| i * t).sum::<usize>();
    let data = indexed(&shape, |i| f(a.data[at(i, &ta)], b.data[at(i, &tb)]));
    (shape, data)
}

/// `f` on each row of the last axis, which must be the only one of `axes`.
fn rows(x: &Value, axes: &Value, mut f: impl FnMut(&mut [f32])) -> (Vec<usize>, Vec<f32>) {
    let rank = x.shape.len() as i64;
    assert!(matches!(axes.ints()[..], [a] if a == -1 || a == rank - 1), "only the last axis");
    let mut data = x.data.clone();
    data.chunks_mut(*x.shape.last().unwrap()).for_each(&mut f);
    (x.shape.clone(), data)
}

fn eval(kind: &str, args: &Args, dtype: i32, least: f32) -> (Vec<usize>, Vec<f32>) {
    // Core ML refuses mixed types, so every float going in has the type coming out.
    for v in args.0.values().flatten().filter(|v| v.dtype == FP16 || v.dtype == FP32) {
        assert_eq!(v.dtype, dtype, "{kind} mixes types");
    }
    let x = || args.get("x");
    let map = |f: fn(f32) -> f32| (x().shape.clone(), x().data.iter().map(|&v| f(v)).collect());
    match kind {
        "add" => binary(x(), args.get("y"), |a, b| a + b),
        "sub" => binary(x(), args.get("y"), |a, b| a - b),
        "mul" => binary(x(), args.get("y"), |a, b| a * b),
        "real_div" => binary(x(), args.get("y"), |a, b| a / b),
        "maximum" => binary(x(), args.get("y"), f32::max),
        "minimum" => binary(x(), args.get("y"), f32::min),
        "identity" => map(|v| v),
        "abs" => map(f32::abs),
        "sqrt" => map(f32::sqrt),
        "tanh" => map(f32::tanh),
        "silu" => map(|v| v / (1.0 + (-v).exp())),
        "elu" => {
            assert_eq!(args.get("alpha").data, [1.0]);
            map(|v| if v > 0.0 { v } else { v.exp_m1() })
        }
        "gelu" => {
            assert_eq!(args.get("mode").text, "EXACT");
            map(|v| 0.5 * v * (1.0 + erf(v / std::f32::consts::SQRT_2)))
        }
        "softmax" => rows(x(), args.get("axis"), |r| {
            let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            r.iter_mut().for_each(|v| *v = (*v - max).exp());
            let sum: f32 = r.iter().sum();
            r.iter_mut().for_each(|v| *v /= sum);
        }),
        "layer_norm" => {
            let (gamma, beta) = (args.get("gamma"), args.get("beta"));
            let eps = args.get("epsilon").data[0];
            rows(x(), args.get("axes"), |r| {
                let n = r.len() as f32;
                let mean = r.iter().sum::<f32>() / n;
                let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
                let den = (var + eps).sqrt();
                for (i, v) in r.iter_mut().enumerate() {
                    *v = (*v - mean) / den * gamma.data[i] + beta.data[i];
                }
            })
        }
        "reduce_sum" | "reduce_mean" | "reduce_max" => {
            assert_eq!(args.int("keep_dims"), 1);
            let (mut shape, _) = rows(x(), args.get("axes"), |_| {});
            let n = std::mem::replace(shape.last_mut().unwrap(), 1);
            let reduce = |r: &[f32]| match kind {
                "reduce_sum" => r.iter().sum(),
                "reduce_mean" => r.iter().sum::<f32>() / n as f32,
                _ => r.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            };
            (shape, x().data.chunks(n).map(reduce).collect())
        }
        "reshape" => {
            let shape: Vec<usize> = args.get("shape").ints().iter().map(|&d| d as usize).collect();
            assert_eq!(shape.iter().product::<usize>(), x().data.len());
            (shape, x().data.clone())
        }
        "transpose" => {
            let perm: Vec<usize> = args.get("perm").ints().iter().map(|&d| d as usize).collect();
            let shape: Vec<usize> = perm.iter().map(|&d| x().shape[d]).collect();
            let from = strides(&x().shape);
            let at = |i: &[usize]| i.iter().zip(&perm).map(|(i, &d)| i * from[d]).sum::<usize>();
            let data = indexed(&shape, |i| x().data[at(i)]);
            (shape, data)
        }
        "concat" => {
            assert_eq!(args.int("interleave"), 0);
            let (values, axis) = (&args.0["values"], args.int("axis") as usize);
            let mut shape = values[0].shape.clone();
            shape[axis] = values.iter().map(|v| v.shape[axis]).sum();
            let outer = shape[..axis].iter().product::<usize>();
            let mut data = Vec::new();
            for o in 0..outer {
                for v in values {
                    let same = |d: usize| d == axis || v.shape[d] == shape[d];
                    assert!((0..shape.len()).all(same), "concat of unlike shapes");
                    let n = v.data.len() / outer;
                    data.extend_from_slice(&v.data[o * n..(o + 1) * n]);
                }
            }
            (shape, data)
        }
        "slice_by_index" => {
            let dims = &x().shape;
            let bound = |name: &str, mask: &str, open: &dyn Fn(usize) -> usize| -> Vec<usize> {
                let mask = args.0.get(mask).map(|m| m[0].ints());
                let resolve = |(d, v): (usize, i64)| match &mask {
                    Some(m) if m[d] == 1 => open(d),
                    _ if v < 0 => (v + dims[d] as i64) as usize,
                    _ => v as usize,
                };
                args.get(name).ints().into_iter().enumerate().map(resolve).collect()
            };
            let begin = bound("begin", "begin_mask", &|_| 0);
            let end = bound("end", "end_mask", &|d| dims[d]);
            assert!(end.iter().zip(dims).all(|(e, d)| e <= d), "a slice past the end");
            let shape: Vec<usize> = end.iter().zip(&begin).map(|(e, b)| e - b).collect();
            let from = strides(dims);
            // Whole runs of the last axis: the rings go through here at every layer.
            let (last, outer) = shape.split_last().unwrap();
            let mut data = Vec::with_capacity(shape.iter().product());
            indexed(outer, |i| {
                let at = |(d, i): (usize, &usize)| (i + begin[d]) * from[d];
                let start = i.iter().enumerate().map(at).sum::<usize>() + begin[outer.len()];
                data.extend_from_slice(&x().data[start..start + last]);
                0.0
            });
            (shape, data)
        }
        "linear" => {
            let (w, b) = (args.get("weight"), args.get("bias"));
            let (out, cols) = (w.shape[0], w.shape[1]);
            assert_eq!((x().shape.last(), b.data.len()), (Some(&cols), out));
            let mut shape = x().shape.clone();
            *shape.last_mut().unwrap() = out;
            let row = |r| w.data.chunks(cols).zip(&b.data).map(move |(w, b)| dot(r, w, least) + b);
            (shape, x().data.chunks(cols).flat_map(row).collect())
        }
        "matmul" => {
            let (a, b) = (x(), args.get("y"));
            assert_eq!(args.int("transpose_x"), 0);
            let r = a.shape.len();
            let (outer, n, k) = (&a.shape[..r - 2], a.shape[r - 2], a.shape[r - 1]);
            assert_eq!(outer, &b.shape[..r - 2]);
            let (b1, b2) = (b.shape[r - 2], b.shape[r - 1]);
            let transposed = args.int("transpose_y") == 1;
            let (inner, cols) = if transposed { (b2, b1) } else { (b1, b2) };
            assert_eq!(inner, k);
            let mut data = Vec::new();
            for o in 0..outer.iter().product() {
                let y = &b.data[o * b1 * b2..][..b1 * b2];
                for q in a.data[o * n * k..][..n * k].chunks(k) {
                    if transposed {
                        data.extend(y.chunks(k).map(|y| dot(q, y, least)));
                    } else {
                        let mut sum = vec![0f32; cols];
                        for (q, y) in q.iter().zip(y.chunks(cols)) {
                            sum.iter_mut().zip(y).for_each(|(s, y)| *s += product(*q, *y, least));
                        }
                        data.extend(sum);
                    }
                }
            }
            ([outer, &[n, cols]].concat(), data)
        }
        "conv" => {
            assert_eq!((args.int("groups"), args.get("pad").ints()), (1, vec![0, 0]));
            let (stride, dil) = (args.int("strides") as usize, args.int("dilations") as usize);
            let (w, b) = (args.get("weight"), args.get("bias"));
            let &[cout, cin, k] = &w.shape[..] else { panic!("a conv weight of rank 3") };
            let &[1, c, len] = &x().shape[..] else { panic!("a conv input of [1, c, t]") };
            assert_eq!(c, cin);
            let t = (len - (k - 1) * dil - 1) / stride + 1;
            let mut data = vec![0f32; cout * t];
            let mut window = vec![0f32; cin * k];
            for s in 0..t {
                for (j, v) in window.iter_mut().enumerate() {
                    *v = x().data[j / k * len + s * stride + j % k * dil];
                }
                for (o, w) in w.data.chunks(cin * k).enumerate() {
                    data[o * t + s] = dot(&window, w, least) + b.data[o];
                }
            }
            (vec![1, cout, t], data)
        }
        _ => panic!("no op {kind}"),
    }
}

/// erf by its series near zero and its continued fraction beyond, in f64.
fn erf(x: f32) -> f32 {
    let a = f64::from(x.abs());
    let y = if a > 4.0 {
        1.0
    } else if a < 2.5 {
        let (mut term, mut sum) = (a, a);
        for n in 1..40 {
            term *= -a * a / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        let tail = (1..40).rev().fold(a, |f, n| a + f64::from(n) / 2.0 / f);
        1.0 - (-a * a).exp() / (tail * std::f64::consts::PI.sqrt())
    };
    (y as f32).copysign(x)
}

/// A program with one stream's state.
pub struct Evaluated {
    program: Arc<Program>,
    inputs: HashMap<String, Arc<Value>>,
    outputs: HashMap<String, Arc<Value>>,
}

impl Evaluated {
    pub fn new(program: &Arc<Program>) -> Self {
        let zero = |(name, dtype, shape): &(String, i32, Vec<usize>)| {
            let data = vec![0.0; shape.iter().product()];
            let value = Value { dtype: *dtype, shape: shape.clone(), data, text: String::new() };
            (name.clone(), Arc::new(value))
        };
        let inputs = program.inputs.iter().map(zero).collect();
        Self { program: program.clone(), inputs, outputs: HashMap::new() }
    }
}

impl Graph for Evaluated {
    fn set(&mut self, name: &str, values: &[f32]) -> Result<(), String> {
        let input = self.inputs.get_mut(name).ok_or_else(|| format!("no input {name}"))?;
        assert_eq!(input.data.len(), values.len(), "{name}");
        let (input, round) = (Arc::make_mut(input), self.program.round);
        for (to, &v) in input.data.iter_mut().zip(values) {
            *to = if round { half::f16::from_f32(v).to_f32() } else { v };
        }
        Ok(())
    }

    fn run(&mut self, slot: usize) -> Result<(), String> {
        self.outputs = self.program.run(&self.inputs);
        for (name, value) in &self.outputs {
            if let Some(input) = name.strip_suffix("_out") {
                assert_eq!(self.inputs[input].shape, value.shape);
                self.inputs.insert(input.to_string(), value.clone());
            }
        }
        for (ring, new) in [("k_all_in", "k_new"), ("v_all_in", "v_new")] {
            let Some(new) = self.outputs.get(new) else { continue };
            let ring = Arc::make_mut(self.inputs.get_mut(ring).unwrap());
            let (slots, t, hd) = (ring.shape[2], new.shape[2], new.shape[3]);
            for (i, row) in new.data.chunks(hd).enumerate() {
                let at = (i / t * slots + (slot + i % t) % slots) * hd;
                ring.data[at..at + hd].copy_from_slice(row);
            }
        }
        Ok(())
    }

    fn get(&self, name: &str, out: &mut Vec<f32>) -> Result<(), String> {
        let value = self.outputs.get(name).ok_or_else(|| format!("no output {name}"))?;
        out.clone_from(&value.data);
        Ok(())
    }
}
