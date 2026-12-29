//! Graphon's graphs on Core ML.

use super::stream::{Graph, Host, Stream};
use super::{ENCODER, TRUNK};
use crate::run::{Array, BoundSession, Buf, Compute, Model};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// A loaded bundle, shared by any number of streams, which can run on different threads.
pub struct Graphon {
    host: Arc<Host>,
    encoder: Arc<Model>,
    trunk: Arc<Model>,
}

impl Graphon {
    /// Load the bundle in `dir`, compiling its graphs beside themselves if that was not done yet.
    pub fn load(dir: &Path, unit: Compute) -> Result<Self, String> {
        let host = Arc::new(Host::open(dir)?);
        let load = |name: &str| {
            let package = dir.join(format!("{name}.mlpackage"));
            Model::load(&package, &package.with_extension("mlmodelc"), unit, None).map(Arc::new)
        };
        let model = Self { host, encoder: load(ENCODER)?, trunk: load(TRUNK)? };
        // Core ML's first prediction on a model is slow, so pay it here.
        model.stream()?.step(&vec![0.0; model.config().frame_size()])?;
        Ok(model)
    }

    pub fn config(&self) -> &::graphon::config::Config {
        &self.host.config
    }

    /// A new stream, which holds on to the model.
    pub fn stream(&self) -> Result<Stream<Bound>, String> {
        let (encoder, trunk) = (Bound::new(&self.encoder)?, Bound::new(&self.trunk)?);
        Ok(Stream::new(self.host.clone(), encoder, trunk))
    }
}

/// A graph bound to one stream's arrays.
pub struct Bound {
    model: Arc<Model>,
    /// Two bindings that swap the convolutions' states, so that one run's outputs are the next
    /// one's inputs without a copy.
    sessions: [BoundSession; 2],
    runs: usize,
    inputs: HashMap<String, Array>,
    outputs: HashMap<String, Array>,
    /// The keys' and values' rings, with the outputs that hold their new rows.
    rings: [(Buf, Array); 2],
    /// The rings' `[layers * heads, slots, head_dim]`, and the rows of a run.
    ring_dims: [usize; 3],
    rows: usize,
    /// The states the sessions swap. Core ML retains their arrays too.
    _states: Vec<[Array; 2]>,
}

impl Bound {
    fn new(model: &Arc<Model>) -> Result<Self, String> {
        let ring = |of: &str| -> Result<(Buf, Array), String> {
            let shape = model.input_shape(&format!("{of}_all_in")).ok_or("a graph has no ring")?;
            let (new, buf) = (format!("{of}_new"), Buf::new(shape)?);
            let rows = model.output_shape(&new).ok_or("a graph returns no rows")?;
            Ok((buf, model.alloc_output(&new, rows)?))
        };
        let rings = [ring("k")?, ring("v")?];
        let &[layers, heads, slots, hd] = model.input_shape("k_all_in").unwrap_or_default() else {
            return Err("a ring is not [layers, heads, slots, head_dim]".into());
        };
        let rows = model.output_shape("k_new").and_then(|s| s.get(2).copied()).unwrap_or(1);

        let (mut inputs, mut names, mut states) = (HashMap::new(), Vec::new(), Vec::new());
        for (name, shape) in model.inputs().filter(|(n, _)| !n.ends_with("_all_in")) {
            let array = model.alloc_input(name, shape)?;
            array.zero();
            let out = format!("{name}_out");
            if model.has_output(&out) {
                let other = model.alloc_output(&out, shape)?;
                other.zero();
                names.push((name, out));
                states.push([array, other]);
            } else {
                inputs.insert(name.to_string(), array);
            }
        }
        let mut outputs = HashMap::new();
        for (name, shape) in model.outputs() {
            if !name.ends_with("_new") && !names.iter().any(|(_, out)| out == name) {
                outputs.insert(name.to_string(), model.alloc_output(name, shape)?);
            }
        }
        let bind = |from: usize| {
            let mut ins: Vec<(&str, &Array)> =
                inputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
            let mut outs: Vec<(&str, &Array)> =
                outputs.iter().map(|(n, a)| (n.as_str(), a)).collect();
            for ((name, out), state) in names.iter().zip(&states) {
                ins.push((name, &state[from]));
                outs.push((out, &state[1 - from]));
            }
            outs.extend([("k_new", &rings[0].1), ("v_new", &rings[1].1)]);
            model.bind(&ins, &[("k_all_in", &rings[0].0), ("v_all_in", &rings[1].0)], &outs)
        };
        let sessions = [bind(0)?, bind(1)?];
        Ok(Self {
            model: model.clone(),
            sessions,
            runs: 0,
            inputs,
            outputs,
            rings,
            ring_dims: [layers * heads, slots, hd],
            rows,
            _states: states,
        })
    }
}

impl Graph for Bound {
    fn set(&mut self, name: &str, values: &[f32]) -> Result<(), String> {
        let array = self.inputs.get(name).ok_or_else(|| format!("no input {name}"))?;
        array.write_f32(values);
        Ok(())
    }

    fn run(&mut self, slot: usize) -> Result<(), String> {
        self.model.run(&self.sessions[self.runs % 2])?;
        self.runs += 1;
        let ([outer, slots, hd], rows) = (self.ring_dims, self.rows);
        for (ring, new) in &self.rings {
            new.copy_f16_rows_to_ring(ring, outer, rows, hd, slot, slots, &vec![true; rows]);
        }
        Ok(())
    }

    fn get(&self, name: &str, out: &mut Vec<f32>) -> Result<(), String> {
        let array = self.outputs.get(name).ok_or_else(|| format!("no output {name}"))?;
        array.read_f32_into(out);
        Ok(())
    }
}
