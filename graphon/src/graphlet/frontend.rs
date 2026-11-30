//! The front end: log-mel features, then two strided convolutions and a projection to the
//! encoder's width, all one frame at a time as the audio arrives.

use std::collections::VecDeque;

use super::{EncoderConfig, FrontendConfig, device, host};
use xn::nn::{LayerNorm, Linear, var_builder::Path};
use xn::{Backend, Result, Tensor, WithDTypeF};

/// A 3x3, stride 2, padding 1 convolution over (time, frequency), then a LayerNorm over the
/// channels and a ReLU, one output frame at a time.
struct SubLayer<T: WithDTypeF, B: Backend> {
    conv: Linear<T, B>,
    norm: LayerNorm<T, B>,
    cin: usize,
    cout: usize,
    /// Input frequencies; the output has half.
    freqs: usize,
}

/// A strided convolution's input frames: output `t` reads inputs `2t - 1`, `2t` and `2t + 1`.
#[derive(Debug, Clone, Default)]
struct SubState {
    /// Input frames from `first` on, each `[freqs][cin]`.
    rows: VecDeque<Vec<f32>>,
    first: usize,
    emitted: usize,
}

impl<T: WithDTypeF, B: Backend> SubLayer<T, B> {
    fn load(vb: &Path<B>, cin: usize, cout: usize, freqs: usize) -> Result<Self> {
        let w = vb.pp("conv").tensor::<T>("weight", (cout, cin, 3, 3))?.reshape((cout, cin * 9))?;
        let weight = vb.pp("norm").tensor::<T>("weight", (cout,))?;
        let norm = LayerNorm::new(weight, Tensor::zeros((cout,), vb.device())?, 1e-6)?;
        Ok(Self { conv: Linear::new(w), norm, cin, cout, freqs })
    }

    /// Push input frames (`[freqs][cin]` each); returns the output frames now complete, each
    /// `[freqs / 2][cout]`.
    fn push(&self, state: &mut SubState, frames: Vec<Vec<f32>>, dev: &B) -> Result<Vec<Vec<f32>>> {
        state.rows.extend(frames);
        let have = state.first + state.rows.len();
        // Output t needs input 2t + 1.
        let ready = have / 2;
        if ready <= state.emitted {
            return Ok(Vec::new());
        }
        let (fo, k) = (self.freqs / 2, self.cin * 9);
        let n = ready - state.emitted;
        let mut patches = vec![0f32; n * fo * k];
        for (o, t) in (state.emitted..ready).enumerate() {
            for dt in 0..3 {
                let input = 2 * t + dt;
                if input == 0 {
                    continue; // the padding row before the first input
                }
                let row = &state.rows[input - 1 - state.first];
                for f in 0..fo {
                    let patch = &mut patches[(o * fo + f) * k..(o * fo + f + 1) * k];
                    for df in 0..3 {
                        let fi = 2 * f + df;
                        if fi == 0 || fi > self.freqs {
                            continue;
                        }
                        let src = &row[(fi - 1) * self.cin..fi * self.cin];
                        for (ci, &v) in src.iter().enumerate() {
                            patch[ci * 9 + dt * 3 + df] = v;
                        }
                    }
                }
            }
        }
        let x: Tensor<T, B> = device(patches, (1, n * fo, k), dev)?;
        let y = self.norm.forward(&self.conv.forward(&x)?)?.relu()?;
        let y = host(&y)?;
        state.emitted = ready;
        // Keep inputs from 2 * emitted - 1, the first the next output reads.
        let keep = (2 * state.emitted).saturating_sub(1);
        while state.first < keep {
            state.rows.pop_front();
            state.first += 1;
        }
        Ok(y.chunks(fo * self.cout).map(|c| c.to_vec()).collect())
    }
}

pub(super) struct Frontend<T: WithDTypeF, B: Backend> {
    /// The windowed real DFT, `[frame_length, 2 * bins]`: cosines then sines.
    dft: Tensor<T, B>,
    mel: Tensor<T, B>,
    bins: usize,
    layers: [SubLayer<T, B>; 2],
    input_proj: Linear<T, B>,
    cfg: FrontendConfig,
}

#[derive(Debug, Clone)]
pub(super) struct FrontendState {
    /// Samples not yet framed, starting with half a window of zeros.
    pcm: Vec<f32>,
    sub: [SubState; 2],
}

impl<T: WithDTypeF, B: Backend> Frontend<T, B> {
    pub(super) fn load(
        vb: &Path<B>,
        enc: &Path<B>,
        cfg: &FrontendConfig,
        ecfg: &EncoderConfig,
    ) -> Result<Self> {
        let (n, bins) = (cfg.frame_length, cfg.fft_length / 2 + 1);
        let window = host(&vb.tensor::<T>("window", (n,))?)?;
        let mut dft = vec![0f32; n * 2 * bins];
        for (i, w) in window.iter().enumerate() {
            for k in 0..bins {
                let a = 2.0 * std::f64::consts::PI * (i * k) as f64 / cfg.fft_length as f64;
                dft[i * 2 * bins + k] = w * a.cos() as f32;
                dft[i * 2 * bins + bins + k] = -w * a.sin() as f32;
            }
        }
        let dft = device(dft, (n, 2 * bins), vb.device())?;
        let mel = vb.tensor::<T>("mel_filters", (bins, cfg.feature_size))?;
        let sub = enc.pp("subsample_conv_projection");
        let (c0, c1) = (ecfg.subsampling_channels[0], ecfg.subsampling_channels[1]);
        let f = cfg.feature_size;
        let layers = [
            SubLayer::load(&sub.pp("layer0"), 1, c0, f)?,
            SubLayer::load(&sub.pp("layer1"), c0, c1, f / 2)?,
        ];
        let input_proj = Linear::load(sub.pp("input_proj_linear"), f / 4 * c1, ecfg.hidden)?;
        Ok(Self { dft, mel, bins, layers, input_proj, cfg: cfg.clone() })
    }

    pub(super) fn init_state(&self) -> FrontendState {
        FrontendState { pcm: vec![0.0; self.cfg.frame_length / 2], sub: Default::default() }
    }

    /// Samples in; the encoder input frames now complete out, `[1, t, hidden]`, or `None` when
    /// none completed.
    pub(super) fn push(
        &self,
        state: &mut FrontendState,
        pcm: &[f32],
    ) -> Result<Option<Tensor<T, B>>> {
        let (n, hop) = (self.cfg.frame_length, self.cfg.hop_length);
        state.pcm.extend_from_slice(pcm);
        // A frame reads `frame_length + 1` samples (the last only feeds an unused pre-emphasis).
        let frames = if state.pcm.len() > n { (state.pcm.len() - n - 1) / hop + 1 } else { 0 };
        let dev = self.dft.device();
        let mut mel_rows = Vec::new();
        if frames > 0 {
            let mut x = Vec::with_capacity(frames * n);
            for f in 0..frames {
                x.extend_from_slice(&state.pcm[f * hop..f * hop + n]);
            }
            state.pcm.drain(..frames * hop);
            let spec = host(&device::<T, B>(x, (frames, n), dev)?.matmul(&self.dft)?)?;
            let bins = self.bins;
            let mag: Vec<f32> = spec
                .chunks(2 * bins)
                .flat_map(|r| {
                    (0..bins).map(move |k| (r[k] * r[k] + r[bins + k] * r[bins + k]).sqrt())
                })
                .collect();
            let mel = host(&device::<T, B>(mag, (frames, bins), dev)?.matmul(&self.mel)?)?;
            let floor = self.cfg.mel_floor;
            mel_rows = mel
                .chunks(self.cfg.feature_size)
                .map(|r| r.iter().map(|&m| (m + floor).ln()).collect())
                .collect();
        }
        let [s0, s1] = &mut state.sub;
        let x = self.layers[0].push(s0, mel_rows, dev)?;
        let x = self.layers[1].push(s1, x, dev)?;
        if x.is_empty() {
            return Ok(None);
        }
        let t = x.len();
        let x = device::<T, B>(x.concat(), (1, t, x[0].len()), dev)?;
        Ok(Some(self.input_proj.forward(&x)?))
    }
}
