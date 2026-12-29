//! The trunk: a decoder over text tokens (the layers of `decoder.rs`, each run once, in order).
//! Each step reads the previous text token plus one Gemimi latent frame and predicts the next
//! text token.

use crate::attention::{RingKv, rope_tables};
use crate::config::TrunkConfig;
use crate::decoder::{Layer, TextIo, argmax};
use xn::nn::var_builder::Path;
use xn::{Backend, BackendQ, Result, Tensor, WithDTypeF};

#[derive(Debug, Clone)]
pub struct TrunkState<T: WithDTypeF, B: Backend> {
    layers: Vec<RingKv<T, B>>,
    step: usize,
    /// The token the next step reads: the initial token, then each step's own output.
    prev_token: u32,
    /// The last step's outputs of the tapped layers ([`Trunk::set_taps`]), in their order.
    taps: Vec<Tensor<T, B>>,
}

impl<T: WithDTypeF, B: Backend> TrunkState<T, B> {
    pub fn taps(&self) -> &[Tensor<T, B>] {
        &self.taps
    }

    /// Take the text token of a step's logits, which the next step reads.
    pub(crate) fn choose(&mut self, logits: &[f32]) -> u32 {
        self.prev_token = argmax(logits) as u32;
        self.prev_token
    }
}

pub struct Trunk<Q: BackendQ> {
    io: TextIo<Q>,
    layers: Vec<Layer<Q>>,
    /// Layers whose outputs each step keeps in the state, increasing.
    taps: Vec<usize>,
    cfg: TrunkConfig,
    card: usize,
    device: Q::B,
}

impl<Q: BackendQ> Trunk<Q> {
    pub fn load(
        vb: &Path<Q::B>,
        cfg: &TrunkConfig,
        card: usize,
        latent_dim: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        Self::load_validated(vb, cfg, card, latent_dim)
    }

    pub(crate) fn load_validated(
        vb: &Path<Q::B>,
        cfg: &TrunkConfig,
        card: usize,
        latent_dim: usize,
    ) -> Result<Self> {
        let io = TextIo::load(vb, &cfg.layer, card, latent_dim, cfg.text_emb_low_rank)?;
        let layers = (0..cfg.num_layers)
            .map(|i| Layer::load(&vb.pp("transformer").pp("layers").pp(i), &cfg.layer))
            .collect::<Result<_>>()?;
        Ok(Self {
            io,
            layers,
            taps: Vec::new(),
            cfg: cfg.clone(),
            card,
            device: vb.device().clone(),
        })
    }

    pub fn init_state(&self, batch_size: usize) -> Result<TrunkState<Q::T, Q::B>> {
        if batch_size != 1 {
            xn::bail!("only one stream at a time is supported")
        }
        let (context, kv, hd) =
            (self.cfg.layer.context, self.cfg.num_kv_heads, self.cfg.layer.head_dim);
        let layers = (0..self.cfg.num_layers)
            .map(|_| RingKv::new(context, kv, hd, &self.device))
            .collect::<Result<Vec<_>>>()?;
        Ok(TrunkState { layers, step: 0, prev_token: self.card as u32, taps: Vec::new() })
    }

    /// Keep the outputs of these layers, counted from 0, at every step ([`TrunkState::taps`]).
    pub fn set_taps(&mut self, layers: &[usize]) -> Result<()> {
        if !layers.is_sorted_by(|a, b| a < b) || layers.last() >= Some(&self.cfg.num_layers) {
            xn::bail!("taps must be increasing layer indices below {}", self.cfg.num_layers)
        }
        self.taps = layers.to_vec();
        Ok(())
    }

    /// One step: a `[1, 1, latent_dim]` Gemimi frame in, the text token out.
    #[tracing::instrument(name = "trunk", skip_all)]
    pub fn step(
        &self,
        latent: &Tensor<Q::T, Q::B>,
        state: &mut TrunkState<Q::T, Q::B>,
    ) -> Result<u32> {
        let logits = self.logits(latent, state)?.to::<f32>()?.to_vec()?;
        Ok(state.choose(&logits))
    }

    /// A step up to its text logits, `[1, 1, card]`, left on the device. The step ends with
    /// [`TrunkState::choose`] on their values, before the next one.
    pub(crate) fn logits(
        &self,
        latent: &Tensor<Q::T, Q::B>,
        state: &mut TrunkState<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let cfg = &self.cfg.layer;
        let mut x = self.io.input(state.prev_token, state.step, latent)?;
        let (cos, sin) = rope_tables(cfg.head_dim, cfg.max_period, state.step, &self.device)?;
        state.taps.clear();
        for (i, (layer, kv)) in self.layers.iter().zip(state.layers.iter_mut()).enumerate() {
            x = layer.forward(&x, kv, &cos, &sin)?;
            if self.taps.contains(&i) {
                state.taps.push(x.clone());
            }
        }
        state.step += 1;
        self.io.head(&x)
    }
}
