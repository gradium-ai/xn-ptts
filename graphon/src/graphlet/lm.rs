//! The text decoder (the LM): [`crate::decoder`]'s layers, a few of them run many times, joined
//! by static hyper-connections, one step per latent frame.

use super::{Hyper, LmConfig};
use crate::attention::{RingKv, rope_tables};
use crate::decoder::{Layer, TextIo};
use xn::nn::var_builder::Path;
use xn::{Backend, BackendQ, Result, Tensor, WithDTypeF};

pub(super) struct Lm<Q: BackendQ> {
    pub(super) io: TextIo<Q>,
    /// The layers the schedule runs, by index.
    blocks: Vec<Layer<Q>>,
    hyper: Hyper<Q::T, Q::B>,
    cfg: LmConfig,
}

#[derive(Debug, Clone)]
pub(super) struct LmState<T: WithDTypeF, B: Backend> {
    /// One cache per run.
    kv: Vec<RingKv<T, B>>,
    pub(super) step: usize,
    pub(super) prev_token: u32,
}

impl<Q: BackendQ> Lm<Q> {
    pub(super) fn load(
        vb: &Path<Q::B>,
        cfg: &LmConfig,
        card: usize,
        latent: usize,
    ) -> Result<Self> {
        let t = vb.pp("transformer");
        let blocks = super::blocks(&cfg.schedule)
            .map(|b| Layer::load(&t.pp("layers").pp(b), &cfg.layer))
            .collect::<Result<_>>()?;
        let names = ["hyper_am", "hyper_ar", "hyper_b"];
        let hyper = Hyper::load(&t, names, cfg.schedule.len(), cfg.hyper_streams)?;
        let io = TextIo::load(vb, &cfg.layer, card, latent, None)?;
        Ok(Self { io, blocks, hyper, cfg: cfg.clone() })
    }

    /// The state before the first step; its previous token is the initial token, `card`.
    pub(super) fn init_state(&self, card: usize, dev: &Q::B) -> Result<LmState<Q::T, Q::B>> {
        let cfg = &self.cfg;
        let (context, h, hd) = (cfg.layer.context, cfg.layer.num_heads, cfg.layer.head_dim);
        let kv = (0..cfg.schedule.len())
            .map(|_| RingKv::new(context, h, hd, dev))
            .collect::<Result<_>>()?;
        Ok(LmState { kv, step: 0, prev_token: card as u32 })
    }

    /// The transformer's runs, `[1, 1, dim]` to `[1, 1, dim]`; advances the state's step.
    pub(super) fn runs(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut LmState<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let cfg = &self.cfg.layer;
        let d = cfg.dim;
        let (cos, sin) = rope_tables(cfg.head_dim, cfg.max_period, state.step, x.device())?;
        let mut streams = self.hyper.start(x)?;
        for (r, (&b, kv)) in self.cfg.schedule.iter().zip(state.kv.iter_mut()).enumerate() {
            let h = self.hyper.read(r, &streams)?.reshape((1, 1, d))?;
            let y = self.blocks[b].forward(&h, kv, &cos, &sin)?;
            streams = self.hyper.write(r, &streams, &y)?;
        }
        state.step += 1;
        self.hyper.read(self.cfg.schedule.len(), &streams)?.reshape((1, 1, d))
    }
}
