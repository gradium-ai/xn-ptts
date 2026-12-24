//! The `config.json` of an export, next to the weights.

use std::collections::HashMap;

/// Read and parse a JSON file, naming it in the error.
pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> xn::Result<T> {
    let json = std::fs::read(path)
        .map_err(|e| xn::Error::msg(format!("reading {}: {e}", path.display())))?;
    parse_json(&json, &path.display().to_string())
}

/// Parse JSON already read, naming its file `name` in the error.
pub(crate) fn parse_json<T: serde::de::DeserializeOwned>(json: &[u8], name: &str) -> xn::Result<T> {
    serde_json::from_slice(json).map_err(|e| xn::Error::msg(format!("parsing {name}: {e}")))
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub sample_rate: usize,
    pub frame_rate: f64,
    /// How many steps the text runs behind the audio.
    pub delay_steps: usize,
    pub text: TextConfig,
    pub trunk: TrunkConfig,
    pub gemimi: GemimiConfig,
    /// The voice activity heads, when the checkpoint has them.
    #[serde(default)]
    pub vad: Option<VadConfig>,
    /// The values `condition_sum` was computed for, as a record.
    #[serde(default)]
    pub conditions: HashMap<String, String>,
}

impl Config {
    pub(crate) fn validate(&self) -> xn::Result<usize> {
        self.trunk.validate()?;
        let frame = self.gemimi.checked_frame_size()?;
        validate_timing(self.sample_rate, self.frame_rate, self.delay_steps, frame)?;
        Ok(frame)
    }

    pub fn load(path: &std::path::Path) -> xn::Result<Self> {
        read_json(path)
    }

    /// The config of a `config.json` already read.
    pub(crate) fn from_bytes(json: &[u8]) -> xn::Result<Self> {
        parse_json(json, "config.json")
    }

    /// Steps of silence a stream needs at its end for its last words to come out: the text delay
    /// plus a second, since the model writes a word's last pieces a few steps after the delay.
    pub fn flush_steps(&self) -> usize {
        self.delay_steps + self.frame_rate.ceil() as usize
    }

    /// Audio samples per step.
    pub fn frame_size(&self) -> usize {
        samples_per_frame(self.sample_rate, self.frame_rate) as usize
    }
}

// Keep the rounded value as a float until validation has checked for overflow.
pub(crate) fn samples_per_frame(sample_rate: usize, frame_rate: f64) -> f64 {
    (sample_rate as f64 / frame_rate).round()
}

/// Sessions count time in whole frames and flush with a second of silence past the delay.
pub(crate) fn validate_timing(
    sample_rate: usize,
    frame_rate: f64,
    delay_steps: usize,
    encoder_frame: usize,
) -> xn::Result<()> {
    if sample_rate == 0 || !frame_rate.is_finite() || frame_rate <= 0.0 {
        xn::bail!("sample rate and frame_rate must be finite and positive")
    }
    let frame = samples_per_frame(sample_rate, frame_rate);
    if frame < 1.0 || frame >= usize::MAX as f64 || frame as usize != encoder_frame {
        xn::bail!(
            "the encoder makes one frame per {encoder_frame} samples, frame_rate implies {frame}"
        )
    }
    if delay_steps.checked_add(frame_rate.ceil() as usize).is_none() {
        xn::bail!("delay_steps plus frame_rate overflows the flush length")
    }
    Ok(())
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TextConfig {
    /// Output vocabulary; the input table has one more row, the initial token.
    pub card: usize,
    pub padding_id: u32,
    pub end_of_padding_id: u32,
}

impl TextConfig {
    /// Whether a token is text rather than one of the two control tokens.
    pub fn is_text(&self, token: u32) -> bool {
        token != self.padding_id && token != self.end_of_padding_id
    }
}

/// A decoder layer's sizes, the same keys in Graphon's `trunk` and Graphlet's `lm`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LayerConfig {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_hidden: usize,
    /// Attention window, in steps.
    pub context: usize,
    pub max_period: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
}

impl LayerConfig {
    pub(crate) fn validate(&self, name: &str) -> xn::Result<()> {
        if self.context == 0 {
            xn::bail!("{name}.context must be positive")
        }
        if self.dim == 0 || self.num_heads == 0 || self.ffn_hidden == 0 {
            xn::bail!("{name} needs positive dim, num_heads and ffn_hidden")
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            xn::bail!("{name}.head_dim must be positive and even for rotary embeddings")
        }
        Ok(())
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrunkConfig {
    #[serde(flatten)]
    pub layer: LayerConfig,
    pub num_kv_heads: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub text_emb_low_rank: Option<usize>,
}

impl TrunkConfig {
    pub(crate) fn validate(&self) -> xn::Result<()> {
        self.layer.validate("trunk")?;
        if self.num_kv_heads != self.layer.num_heads {
            xn::bail!("grouped-query attention is not supported ({} kv heads)", self.num_kv_heads)
        }
        Ok(())
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct VadConfig {
    /// One head per window, in seconds: the probability that no speech follows within it.
    pub windows: Vec<f32>,
    /// The trunk layers whose outputs the heads read, counted from 0.
    pub layers: Vec<usize>,
    pub residual_blocks: usize,
    pub hidden_dim: usize,
    /// Whether the mixer's LayerNorms have learnt weights and biases.
    pub mixer_affine: bool,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GemimiConfig {
    pub channels: usize,
    pub dimension: usize,
    pub n_filters: usize,
    pub n_residual_layers: usize,
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub last_kernel_size: usize,
    pub residual_kernel_size: usize,
    pub dilation_base: usize,
    pub compress: usize,
    pub transformer_d_model: usize,
    pub transformer_num_heads: usize,
    pub transformer_num_layers: usize,
    pub transformer_context: usize,
    pub transformer_max_period: f32,
    pub transformer_dim_feedforward: usize,
    /// Encoder-transformer frames concatenated into one latent frame.
    pub latent_stack: usize,
    pub latent_dim: usize,
}

impl GemimiConfig {
    pub(crate) fn checked_frame_size(&self) -> xn::Result<usize> {
        let (d, heads) = (self.transformer_d_model, self.transformer_num_heads);
        if d == 0 || heads == 0 || !d.is_multiple_of(heads) || !(d / heads).is_multiple_of(2) {
            xn::bail!(
                "gemimi.transformer_d_model must split into nonempty, even-width attention heads"
            )
        }
        if self.transformer_context == 0 {
            xn::bail!("gemimi.transformer_context must be positive")
        }
        if self.kernel_size == 0
            || self.last_kernel_size == 0
            || (self.n_residual_layers > 0 && self.residual_kernel_size == 0)
        {
            xn::bail!("gemimi convolution kernel sizes must be positive")
        }
        if self.latent_stack == 0 || self.ratios.contains(&0) {
            xn::bail!("gemimi.latent_stack and ratios must be positive")
        }
        self.ratios
            .iter()
            .try_fold(self.latent_stack, |n, &r| n.checked_mul(r))
            .ok_or_else(|| xn::Error::msg("gemimi ratios and latent_stack overflow the frame size"))
    }
}
