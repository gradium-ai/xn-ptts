use crate::conv::{
    PadMode, StreamingConv1d, StreamingConv1dState, StreamingConvTr1dState,
    StreamingConvTranspose1d,
};
use crate::q8::Q8Linear;
use xn::nn::var_builder::Path;
use xn::{Backend, Result, Tensor, WithDTypeF};

// ---- SEANetResnetBlock ----

pub struct SEANetResnetBlock<T: WithDTypeF, B: Backend> {
    convs: Vec<StreamingConv1d<T, B>>,
}

#[derive(Debug, Clone)]
pub struct SEANetResnetBlockState<T: WithDTypeF, B: Backend> {
    conv_states: Vec<StreamingConv1dState<T, B>>,
}

impl<T: WithDTypeF, B: Backend> SEANetResnetBlock<T, B> {
    pub fn load(
        vb: &Path<B>,
        dim: usize,
        kernel_sizes: &[usize],
        dilations: &[usize],
        pad_mode: PadMode,
        compress: usize,
    ) -> Result<Self> {
        if compress == 0 || compress > dim {
            xn::bail!("the config's SEANet compress is {compress}; it must be from 1 to {dim}")
        }
        let hidden = dim / compress;
        let mut convs = Vec::new();
        for (i, (&ks, &dil)) in kernel_sizes.iter().zip(dilations.iter()).enumerate() {
            let in_c = if i == 0 { dim } else { hidden };
            let out_c = if i == kernel_sizes.len() - 1 { dim } else { hidden };
            // block.{2*i+1} in Python (ELU at even indices, Conv at odd)
            let conv = StreamingConv1d::load(
                &vb.pp("block").pp(2 * i + 1),
                in_c,
                out_c,
                ks,
                1,
                dil,
                pad_mode,
                1,
                true,
            )?;
            convs.push(conv);
        }
        Ok(Self { convs })
    }

    pub fn init_state(&self, batch_size: usize) -> Result<SEANetResnetBlockState<T, B>> {
        let conv_states =
            self.convs.iter().map(|c| c.init_state(batch_size)).collect::<Result<Vec<_>>>()?;
        Ok(SEANetResnetBlockState { conv_states })
    }

    pub fn forward(
        &self,
        x: &Tensor<T, B>,
        state: &mut SEANetResnetBlockState<T, B>,
    ) -> Result<Tensor<T, B>> {
        let mut v = x.clone();
        for (conv, cs) in self.convs.iter().zip(state.conv_states.iter_mut()) {
            v = v.elu(1.0)?;
            v = conv.forward(&v, cs)?;
        }
        x.add(&v)
    }
}

// ---- SEANetEncoder ----

struct EncoderLayer<T: WithDTypeF, B: Backend> {
    residuals: Vec<SEANetResnetBlock<T, B>>,
    downsample: StreamingConv1d<T, B>,
}

pub struct SEANetEncoder<T: WithDTypeF, B: Backend> {
    init_conv: StreamingConv1d<T, B>,
    layers: Vec<EncoderLayer<T, B>>,
    final_conv: StreamingConv1d<T, B>,
}

type EncoderLayerState<T, B> = (Vec<SEANetResnetBlockState<T, B>>, StreamingConv1dState<T, B>);

#[derive(Debug, Clone)]
pub struct SEANetEncoderState<T: WithDTypeF, B: Backend> {
    init_conv_state: StreamingConv1dState<T, B>,
    layer_states: Vec<EncoderLayerState<T, B>>,
    final_conv_state: StreamingConv1dState<T, B>,
}

impl<T: WithDTypeF, B: Backend> SEANetEncoder<T, B> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: &Path<B>,
        channels: usize,
        dimension: usize,
        n_filters: usize,
        n_residual_layers: usize,
        ratios: &[usize],
        kernel_size: usize,
        last_kernel_size: usize,
        residual_kernel_size: usize,
        dilation_base: usize,
        pad_mode: PadMode,
        compress: usize,
    ) -> Result<Self> {
        // Ratios are reversed for encoder
        let ratios: Vec<usize> = ratios.iter().rev().copied().collect();

        let mut mult = 1usize;
        let init_conv = StreamingConv1d::load(
            &vb.pp("model").pp(0),
            channels,
            mult * n_filters,
            kernel_size,
            1,
            1,
            pad_mode,
            1,
            true,
        )?;

        let mut layers = Vec::new();
        let mut layer_idx = 1usize;

        for &ratio in &ratios {
            let mut residuals = Vec::new();
            for j in 0..n_residual_layers {
                let dilation = dilation_base.pow(j as u32);
                let block = SEANetResnetBlock::load(
                    &vb.pp("model").pp(layer_idx),
                    mult * n_filters,
                    &[residual_kernel_size, 1],
                    &[dilation, 1],
                    pad_mode,
                    compress,
                )?;
                residuals.push(block);
                layer_idx += 1;
            }

            // ELU at layer_idx, downsample conv at layer_idx+1
            let downsample = StreamingConv1d::load(
                &vb.pp("model").pp(layer_idx + 1),
                mult * n_filters,
                mult * n_filters * 2,
                ratio * 2,
                ratio,
                1,
                pad_mode,
                1,
                true,
            )?;
            layer_idx += 2;
            layers.push(EncoderLayer { residuals, downsample });
            mult *= 2;
        }

        // ELU at layer_idx, final conv at layer_idx+1
        let final_conv = StreamingConv1d::load(
            &vb.pp("model").pp(layer_idx + 1),
            mult * n_filters,
            dimension,
            last_kernel_size,
            1,
            1,
            pad_mode,
            1,
            true,
        )?;

        Ok(Self { init_conv, layers, final_conv })
    }

    pub fn init_state(&self, batch_size: usize) -> Result<SEANetEncoderState<T, B>> {
        let init_conv_state = self.init_conv.init_state(batch_size)?;
        let layer_states = self
            .layers
            .iter()
            .map(|l| {
                let res = l
                    .residuals
                    .iter()
                    .map(|r| r.init_state(batch_size))
                    .collect::<Result<Vec<_>>>()?;
                let down = l.downsample.init_state(batch_size)?;
                Ok((res, down))
            })
            .collect::<Result<Vec<_>>>()?;
        let final_conv_state = self.final_conv.init_state(batch_size)?;
        Ok(SEANetEncoderState { init_conv_state, layer_states, final_conv_state })
    }

    pub fn forward(
        &self,
        x: &Tensor<T, B>,
        state: &mut SEANetEncoderState<T, B>,
    ) -> Result<Tensor<T, B>> {
        let mut x = self.init_conv.forward(x, &mut state.init_conv_state)?;
        for (layer, (res_states, down_state)) in
            self.layers.iter().zip(state.layer_states.iter_mut())
        {
            for (res, rs) in layer.residuals.iter().zip(res_states.iter_mut()) {
                x = res.forward(&x, rs)?;
            }
            x = x.elu(1.0)?;
            x = layer.downsample.forward(&x, down_state)?;
        }
        x = x.elu(1.0)?;
        self.final_conv.forward(&x, &mut state.final_conv_state)
    }
}

// ---- SEANetDecoder ----

struct DecoderLayer<T: WithDTypeF, B: Backend> {
    upsample: StreamingConvTranspose1d<T, B>,
    residuals: Vec<SEANetResnetBlock<T, B>>,
}

pub struct SEANetDecoder<T: WithDTypeF, B: Backend> {
    init_conv: StreamingConv1d<T, B>,
    layers: Vec<DecoderLayer<T, B>>,
    final_conv: StreamingConv1d<T, B>,
}

type DecoderLayerState<T, B> = (StreamingConvTr1dState<T, B>, Vec<SEANetResnetBlockState<T, B>>);

#[derive(Debug, Clone)]
pub struct SEANetDecoderState<T: WithDTypeF, B: Backend> {
    init_conv_state: StreamingConv1dState<T, B>,
    layer_states: Vec<DecoderLayerState<T, B>>,
    final_conv_state: StreamingConv1dState<T, B>,
}

impl<T: WithDTypeF, B: Backend> SEANetDecoder<T, B> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: &Path<B>,
        channels: usize,
        dimension: usize,
        n_filters: usize,
        n_residual_layers: usize,
        ratios: &[usize],
        kernel_size: usize,
        last_kernel_size: usize,
        residual_kernel_size: usize,
        dilation_base: usize,
        pad_mode: PadMode,
        compress: usize,
    ) -> Result<Self> {
        let mut mult = 1 << ratios.len();

        let init_conv = StreamingConv1d::load(
            &vb.pp("model").pp(0),
            dimension,
            mult * n_filters,
            kernel_size,
            1,
            1,
            pad_mode,
            1,
            true,
        )?;

        let mut layers = Vec::new();
        let mut layer_idx = 1usize;

        for &ratio in ratios {
            // ELU at layer_idx, upsample at layer_idx+1
            let upsample = StreamingConvTranspose1d::load(
                &vb.pp("model").pp(layer_idx + 1),
                mult * n_filters,
                mult * n_filters / 2,
                ratio * 2,
                ratio,
                1,
                true,
            )?;
            layer_idx += 2;

            let mut residuals = Vec::new();
            for j in 0..n_residual_layers {
                let dilation = dilation_base.pow(j as u32);
                let block = SEANetResnetBlock::load(
                    &vb.pp("model").pp(layer_idx),
                    mult * n_filters / 2,
                    &[residual_kernel_size, 1],
                    &[dilation, 1],
                    pad_mode,
                    compress,
                )?;
                residuals.push(block);
                layer_idx += 1;
            }

            layers.push(DecoderLayer { upsample, residuals });
            mult /= 2;
        }

        // ELU at layer_idx, final conv at layer_idx+1
        let final_conv = StreamingConv1d::load(
            &vb.pp("model").pp(layer_idx + 1),
            n_filters,
            channels,
            last_kernel_size,
            1,
            1,
            pad_mode,
            1,
            true,
        )?;

        Ok(Self { init_conv, layers, final_conv })
    }

    /// The q8_0 weights of the two widest convolutions, the first conv and the first
    /// upsampling, for [`Self::apply_q8`]. The later ones stay f32: they are narrow and run at
    /// high sample rates, where the int8 matmul is no faster, and the last residual block's 1x1
    /// conv adds audible noise when its input is quantized. CPU only.
    pub(crate) fn prepare_q8(&self) -> Result<(Q8Linear, Option<Q8Linear>)> {
        let upsample = self.layers.first().map(|l| l.upsample.convtr.prepare_q8()).transpose()?;
        Ok((self.init_conv.conv.prepare_q8()?, upsample))
    }

    pub(crate) fn apply_q8(&mut self, (init, upsample): (Q8Linear, Option<Q8Linear>)) {
        self.init_conv.conv.q8 = Some(init);
        if let Some(layer) = self.layers.first_mut() {
            layer.upsample.convtr.q8 = upsample;
        }
    }

    pub fn init_state(&self, batch_size: usize) -> Result<SEANetDecoderState<T, B>> {
        let init_conv_state = self.init_conv.init_state(batch_size)?;
        let layer_states = self
            .layers
            .iter()
            .map(|l| {
                let up = l.upsample.init_state(batch_size)?;
                let res = l
                    .residuals
                    .iter()
                    .map(|r| r.init_state(batch_size))
                    .collect::<Result<Vec<_>>>()?;
                Ok((up, res))
            })
            .collect::<Result<Vec<_>>>()?;
        let final_conv_state = self.final_conv.init_state(batch_size)?;
        Ok(SEANetDecoderState { init_conv_state, layer_states, final_conv_state })
    }

    pub fn forward(
        &self,
        z: &Tensor<T, B>,
        state: &mut SEANetDecoderState<T, B>,
    ) -> Result<Tensor<T, B>> {
        // Upsampling expands a single latent step into many samples. Bound the
        // temporary feature maps without changing the transformer batch. Each
        // causal convolution already carries its history across calls.
        const BLOCK: usize = 64;
        let steps = z.dim(2usize)?;
        if cfg!(all(
            target_arch = "aarch64",
            any(
                all(target_os = "macos", feature = "accelerate"),
                all(target_os = "linux", not(feature = "kai")),
            )
        )) && steps > BLOCK
            && steps.is_multiple_of(16)
            && self.init_conv.conv.q8.is_none()
            && (z as &dyn std::any::Any).is::<Tensor<f32, xn::CpuDevice>>()
        {
            let mut pcm = Vec::with_capacity(steps.div_ceil(BLOCK));
            for start in (0..steps).step_by(BLOCK) {
                let block = z.narrow(2, start..(start + BLOCK).min(steps))?.contiguous()?;
                pcm.push(self.forward_block(&block, state)?);
            }
            return Tensor::cat(&pcm.iter().collect::<Vec<_>>(), 2);
        }
        self.forward_block(z, state)
    }

    fn forward_block(
        &self,
        z: &Tensor<T, B>,
        state: &mut SEANetDecoderState<T, B>,
    ) -> Result<Tensor<T, B>> {
        let mut z = self.init_conv.forward(z, &mut state.init_conv_state)?;
        for (layer, (up_state, res_states)) in self.layers.iter().zip(state.layer_states.iter_mut())
        {
            z = z.elu(1.0)?;
            z = layer.upsample.forward(&z, up_state)?;
            for (res, rs) in layer.residuals.iter().zip(res_states.iter_mut()) {
                z = res.forward(&z, rs)?;
            }
        }
        z = z.elu(1.0)?;
        self.final_conv.forward(&z, &mut state.final_conv_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xn::CpuDevice;
    use xn::nn::VB;

    #[test]
    fn decoder_blocks_preserve_samples_and_the_next_call() -> Result<()> {
        // One upsampler with overlap, causal convolutions on either side.
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape) in [
            ("0.conv.weight", vec![16, 16, 3]),
            ("0.conv.bias", vec![16]),
            ("2.convtr.weight", vec![16, 8, 8]),
            ("2.convtr.bias", vec![8]),
            ("4.conv.weight", vec![1, 8, 3]),
            ("4.conv.bias", vec![1]),
        ] {
            let start = data.len();
            for i in 0..shape.iter().product::<usize>() {
                data.extend(((i as f32 * 0.31).sin() * 0.1).to_le_bytes());
            }
            header.insert(
                format!("model.{name}"),
                serde_json::json!({
                    "dtype":"F32","shape":shape,"data_offsets":[start,data.len()]
                }),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let bytes = [(header.len() as u64).to_le_bytes().as_slice(), &header, &data].concat();
        let vb = VB::from_bytes(vec![bytes], CpuDevice)?.root();
        let decoder = SEANetDecoder::<f32, CpuDevice>::load(
            &vb,
            1,
            16,
            8,
            0,
            &[4],
            3,
            3,
            3,
            2,
            PadMode::Replicate,
            2,
        )?;
        let mut state = decoder.init_state(1)?;
        let mut reference = decoder.init_state(1)?;
        for steps in [144, 16, 256, 32] {
            let samples = (0..16 * steps).map(|i| (i as f32 * 0.041).cos()).collect();
            let input = Tensor::from_vec(samples, (1, 16, steps), &CpuDevice)?;
            let want = decoder.forward_block(&input, &mut reference)?;
            let got = decoder.forward(&input, &mut state)?;
            assert_eq!(got.to_vec()?, want.to_vec()?);
        }
        Ok(())
    }

    #[test]
    fn a_compress_outside_1_to_the_width_is_an_error() {
        // An empty safetensors file: the check runs before any weight is read.
        let empty = [2u64.to_le_bytes().as_slice(), b"{}"].concat();
        let vb = VB::from_bytes(vec![empty], CpuDevice).unwrap().root();
        for compress in [0, 9] {
            let block = SEANetResnetBlock::<f32, CpuDevice>::load(
                &vb,
                8,
                &[3, 1],
                &[1, 1],
                PadMode::Constant,
                compress,
            );
            let err = block.err().unwrap_or_else(|| panic!("compress {compress} for a width of 8"));
            assert!(err.to_string().contains("compress"), "{err}");
        }
    }
}
