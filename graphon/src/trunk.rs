//! The trunk: a decoder over text tokens ([`crate::decoder`]'s layers, each run once, in order).
//! Each step reads the previous text token plus one Gemimi latent frame and predicts the next
//! text token.

use crate::attention::{RingKv, rope_tables};
use crate::config::TrunkConfig;
use crate::decoder::{Layer, LayerConfig, TextIo, argmax};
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
    pub fn step(&self) -> usize {
        self.step
    }

    pub fn taps(&self) -> &[Tensor<T, B>] {
        &self.taps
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
        if cfg.num_kv_heads != cfg.num_heads {
            xn::bail!("grouped-query attention is not supported ({} kv heads)", cfg.num_kv_heads)
        }
        let low_rank = cfg.text_emb_low_rank;
        let io = TextIo::load(vb, cfg.dim, card, latent_dim, low_rank, cfg.norm_eps)?;
        let layer = LayerConfig {
            dim: cfg.dim,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            ffn_hidden: cfg.ffn_hidden,
            norm_eps: cfg.norm_eps,
            qk_norm_eps: cfg.qk_norm_eps,
        };
        let layers = (0..cfg.num_layers)
            .map(|i| Layer::load(&vb.pp("transformer").pp("layers").pp(i), &layer))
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
        let (context, kv, hd) = (self.cfg.context, self.cfg.num_kv_heads, self.cfg.head_dim);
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
        let logits = self.step_logits(latent, state)?;
        let logits = logits.to::<f32>()?.to_vec()?;
        let token = argmax(&logits) as u32;
        state.prev_token = token;
        Ok(token)
    }

    /// The text logits `[1, 1, card]` of one step. Advances the state but leaves the token the
    /// next step reads to the caller ([`Trunk::step`] picks the argmax).
    pub fn step_logits(
        &self,
        latent: &Tensor<Q::T, Q::B>,
        state: &mut TrunkState<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let mut x = self.io.input(state.prev_token, state.step, latent)?;
        let (cos, sin) =
            rope_tables(self.cfg.head_dim, self.cfg.max_period, state.step, &self.device)?;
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

    /// Feed the token the next step reads, for callers sampling from [`Trunk::step_logits`].
    pub fn set_token(&self, state: &mut TrunkState<Q::T, Q::B>, token: u32) {
        state.prev_token = token;
    }
}
