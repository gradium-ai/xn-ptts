//! The host's side of a stream: what goes into the graphs at each step, and the token out of
//! them. It runs on anything that runs the graphs ([`Graph`]): Core ML in an app, and in the
//! tests an evaluator that needs no Apple device.

use super::{HOST, check, trunk};
use crate::weights::Weights;
use ::graphon::config::Config;
use std::path::Path;
use std::sync::Arc;

/// One graph and one stream's state for it: the ring of keys and values, `k_all_in` and
/// `v_all_in`, and every input `{name}` that has an output `{name}_out`. All start at zero.
pub trait Graph {
    /// Set an input that is not part of the state.
    fn set(&mut self, name: &str, values: &[f32]) -> Result<(), String>;

    /// Run the graph and keep its state for the next run. The new keys and values, `k_new` and
    /// `v_new`, go into the ring from `slot` on, wrapping at its end.
    fn run(&mut self, slot: usize) -> Result<(), String>;

    /// Read an output of the last run into `out`, replacing its contents.
    fn get(&self, name: &str, out: &mut Vec<f32>) -> Result<(), String>;
}

/// The tensors the host applies itself, and the config: shared by a model's streams.
pub struct Host {
    pub config: Config,
    text_emb: Vec<half::f16>,
    initial_audio: Vec<f32>,
    condition_sum: Vec<f32>,
}

impl Host {
    /// From a bundle's folder.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let config = Config::load(&dir.join("config.json")).map_err(|e| e.to_string())?;
        check(&config)?;
        let wt = Weights::open(&dir.join(HOST))?;
        let dim = config.trunk.layer.dim;
        let get = |name: &str, shape: &[usize]| super::checked(&wt, name, shape);
        let text_emb = get("text_emb", &[config.text.card + 1, dim])?;
        Ok(Self {
            text_emb: text_emb.iter().map(|&v| half::f16::from_f32(v)).collect(),
            initial_audio: get("initial_audio_embedding", &[dim])?.to_vec(),
            condition_sum: get("condition_sum", &[dim])?.to_vec(),
            config,
        })
    }

    /// The trunk's input at `step`: the previous token, the export's conditions and, at the
    /// first step, the initial audio token. `frame` is the encoder's output, and is added to.
    fn embed(&self, token: u32, step: usize, frame: &mut [f32]) {
        let dim = frame.len();
        let row = &self.text_emb[token as usize * dim..][..dim];
        for (i, x) in frame.iter_mut().enumerate() {
            *x += row[i].to_f32() + self.condition_sum[i];
            if step == 0 {
                *x += self.initial_audio[i];
            }
        }
    }
}

/// What a step gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub token: u32,
    /// The probability that no speech follows within each of the model's windows; empty for a
    /// model without voice activity heads.
    pub inactivity: Vec<f32>,
}

/// One stream of audio over a model's two graphs.
pub struct Stream<G> {
    encoder: G,
    trunk: G,
    host: Arc<Host>,
    step: usize,
    /// The token the next step reads: the initial token, then each step's own output.
    prev: u32,
    /// The encoder's output, then the trunk's input.
    frame: Vec<f32>,
    logits: Vec<f32>,
}

impl<G: Graph> Stream<G> {
    /// `encoder` and `trunk` must hold a new stream's state.
    pub fn new(host: Arc<Host>, encoder: G, trunk: G) -> Self {
        let prev = host.config.text.card as u32;
        Self { encoder, trunk, host, step: 0, prev, frame: Vec::new(), logits: Vec::new() }
    }

    /// One step: exactly one frame of samples in, one text token out. After an error the
    /// stream's state is undefined: start a new one.
    pub fn step(&mut self, pcm: &[f32]) -> Result<Step, String> {
        let host = self.host.clone();
        let cfg = &host.config;
        if pcm.len() != cfg.frame_size() {
            return Err(format!("{} samples is not a step of {}", pcm.len(), cfg.frame_size()));
        }
        let g = &cfg.gemimi;
        let hd = g.transformer_d_model / g.transformer_num_heads;
        self.encoder.set("pcm", pcm)?;
        let positions = (self.step * g.latent_stack, g.latent_stack);
        let sizes = (g.transformer_context, hd, g.transformer_max_period);
        attend(&mut self.encoder, positions, sizes)?;
        self.encoder.get("frame", &mut self.frame)?;

        let t = &cfg.trunk.layer;
        host.embed(self.prev, self.step, &mut self.frame);
        self.trunk.set("emb", &self.frame)?;
        attend(&mut self.trunk, (self.step, 1), (t.context, t.head_dim, t.max_period))?;

        let mut best = (0, f32::NEG_INFINITY);
        for part in 0..cfg.text.card.div_ceil(trunk::MAX_AXIS) {
            self.trunk.get(&format!("logits_{part}"), &mut self.logits)?;
            for (i, &x) in self.logits.iter().enumerate() {
                if x > best.1 {
                    best = (part * trunk::MAX_AXIS + i, x);
                }
            }
        }
        if best.1 == f32::NEG_INFINITY {
            return Err(format!("step {} gave no finite logits", self.step));
        }
        let mut inactivity = Vec::new();
        if cfg.vad.is_some() {
            self.trunk.get("inactivity", &mut inactivity)?;
        }
        self.prev = best.0 as u32;
        self.step += 1;
        Ok(Step { token: self.prev, inactivity })
    }
}

/// Run `graph` for the `t` positions from `start`, over a ring of `ctx`.
fn attend(
    graph: &mut impl Graph,
    (start, t): (usize, usize),
    (ctx, hd, max_period): (usize, usize, f32),
) -> Result<(), String> {
    let (cos, sin) = rope(start, t, hd, max_period);
    graph.set("cos", &cos)?;
    graph.set("sin", &sin)?;
    graph.set("mask", &mask(start, t, ctx))?;
    graph.run(start % ctx)
}

/// rope's cos and sin for `t` positions from `start`, computed as `graphon::attention` does.
fn rope(start: usize, t: usize, hd: usize, max_period: f32) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let angles = (start..start + t).flat_map(|pos| {
        (0..half).map(move |i| pos as f32 * (1f32 / max_period.powf(i as f32 / half as f32)))
    });
    angles.map(|a| (a.cos(), a.sin())).unzip()
}

/// The mask of `t` positions from `start`, `[t, ctx + t]`: the ring's slots, position `p` at slot
/// `p % ctx`, then the new positions themselves. Each sees the `ctx` positions ending at itself.
fn mask(start: usize, t: usize, ctx: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * (ctx + t));
    for query in start..start + t {
        let sees = |p: usize| p <= query && query - p < ctx;
        let slot = |s: usize| {
            // The last position before `start` written to this slot, if any was.
            let back = (start + ctx - 1 - s) % ctx + 1;
            start.checked_sub(back).is_some_and(sees)
        };
        let row = (0..ctx).map(slot).chain((start..start + t).map(sees));
        out.extend(row.map(|seen| if seen { 0.0 } else { -1e4 }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_shows_each_position_its_window() {
        for ctx in 1..6 {
            for t in 1..4 {
                // What the ring holds, by writing it as the graphs' rows are written.
                let mut ring = vec![None; ctx];
                for start in (0..20 * t).step_by(t) {
                    let mask = mask(start, t, ctx);
                    for (q, row) in mask.chunks(ctx + t).enumerate() {
                        let held = ring.iter().copied().chain((start..start + t).map(Some));
                        let mut seen: Vec<usize> = held
                            .zip(row)
                            .filter(|(_, m)| **m == 0.0)
                            .map(|(p, _)| p.unwrap())
                            .collect();
                        seen.sort();
                        let query = start + q;
                        let want: Vec<usize> = ((query + 1).saturating_sub(ctx)..=query).collect();
                        assert_eq!(seen, want, "ctx {ctx}, t {t}, position {query}");
                    }
                    (start..start + t).for_each(|p| ring[p % ctx] = Some(p));
                }
            }
        }
    }
}
