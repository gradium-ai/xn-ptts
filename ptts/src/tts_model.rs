//! [`TTSModel`], the flow LM and the Mimi decoder together, and [`TTSConfig`], a checkpoint's
//! `config.json`.
//!
//! It exposes generation one step at a time: prompt the state with a voice and text, step out
//! latents, decode them. [`crate::synth`] drives these steps on two threads. A caller with its
//! own event loop, such as the browser build, drives them directly.

pub use crate::conditioners::{
    ConditionerConfig, ContinuousConditionerConfig, FuserConfig, LutConditionerConfig,
};
use crate::flow_lm::{FlowLM, FlowLMConfig, FlowLMState};
use crate::mimi::{MimiConfig, MimiDecoder, MimiDecoderState, MimiEncoder, ValidatedMimi};
use std::collections::HashMap;
use xn::nn::{Linear, var_builder::Path};
use xn::{BackendQ, Result, Tensor, Unquantized};

fn default_audio_prompt_min_duration() -> f32 {
    10.0
}

fn default_audio_prompt_max_duration() -> f32 {
    10.0
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModelId {
    pub sig: String,
    pub epoch: usize,
}

/// Optional separate Mimi codec used only for speaker (voice-prompt) encoding.
/// When set, `MimiEnc` loads its encoder weights from `prefix` and uses
/// `mimi` as the codec config, instead of the main `TTSConfig.mimi`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SpeakerMimiConfig {
    /// Weight-name prefix for the speaker mimi (e.g. `"speaker_mimi"`).
    pub prefix: String,
    pub mimi: MimiConfig,
}

/// A voice built into a checkpoint: the values of the conditioners it is spoken with and, when
/// the checkpoint takes a voice prompt, the weights tensor holding its prompt.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct VoiceConfig {
    pub name: String,
    #[serde(default)]
    pub conditions: HashMap<String, String>,
    /// The voice prompt's tensor. `None` for a voice with no prompt, see
    /// [`TTSConfig::table_voices`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
}

/// The conditioner whose values name the voices of a checkpoint that takes no voice prompt.
pub const VOICE_CONDITIONER: &str = "voice_name";

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TTSConfig {
    pub flow_lm: FlowLMConfig,
    pub mimi: MimiConfig,
    pub lsd_decode_steps: usize,
    pub eos_threshold: f32,
    pub model_id: Option<ModelId>,
    #[serde(default = "default_audio_prompt_min_duration")]
    pub audio_prompt_min_duration: f32,
    #[serde(default = "default_audio_prompt_max_duration")]
    pub audio_prompt_max_duration: f32,
    #[serde(default)]
    pub cfg_null_audio_empty: bool,
    /// If true, the CFG null branch gets no text at all. That is what a dropped transcript gives
    /// in training with the fuser's packed prefix (`pad_prepend` false): its masked positions are
    /// removed, so nothing of it reaches the model. If false, the null text is the text
    /// conditioner's learnt padding row, which preserves the historical behavior.
    #[serde(default)]
    pub cfg_null_text_empty: bool,
    /// Learnt tokens in front of the `speaker_wavs` and `transcript_in_segment` conditionings.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub prefix_sinks: std::collections::BTreeMap<String, PrefixSinkConfig>,
    #[serde(default)]
    pub speaker_mimi: Option<SpeakerMimiConfig>,
    #[serde(default)]
    pub conditioners: Vec<ConditionerConfig>,
    #[serde(default)]
    pub fuser: Option<FuserConfig>,
    #[serde(default)]
    pub voices: Vec<VoiceConfig>,
    #[serde(default)]
    pub languages: Vec<String>,
    #[serde(default)]
    pub embeddings_ext: Option<Vec<String>>,
    #[serde(default)]
    pub audio_delay: usize,
}

/// Checked dimensions tied to the config so they cannot outlive an edit to it.
#[derive(Debug)]
pub struct ValidatedConfig<'a> {
    config: &'a TTSConfig,
    flow: crate::transformer::Attention,
    pub(crate) mimi: ValidatedMimi<'a>,
    pub(crate) speaker: ValidatedMimi<'a>,
}

impl TTSConfig {
    /// Check the dimensions and frame timing the model requires before opening its weights.
    pub fn validate(&self) -> Result<ValidatedConfig<'_>> {
        let flow = &self.flow_lm;
        let attention = flow.attention().map_err(|e| xn::Error::msg(format!("flow_lm: {e}")))?;
        if flow.ldim == 0 || flow.ldim != self.mimi.quantizer_dimension {
            xn::bail!("flow_lm.ldim must be positive and match mimi.quantizer_dimension")
        }
        if self.mimi.quantizer_output_dimension != self.mimi.dimension {
            xn::bail!("mimi.quantizer_output_dimension must match mimi.dimension")
        }
        let gelu = self.default_gelu();
        let mimi = self.mimi.validate(gelu).map_err(|e| xn::Error::msg(format!("mimi: {e}")))?;
        let speaker = match &self.speaker_mimi {
            Some(s) => {
                s.mimi.validate(gelu).map_err(|e| xn::Error::msg(format!("speaker_mimi: {e}")))?
            }
            None => mimi,
        };
        Ok(ValidatedConfig { config: self, flow: attention, mimi, speaker })
    }

    /// The FFN activation when the config names none: tanh for Pocket TTS checkpoints (no
    /// `model_id`), erf otherwise.
    pub fn default_gelu(&self) -> crate::transformer::Gelu {
        use crate::transformer::Gelu;
        if self.model_id.is_some() { Gelu::Erf } else { Gelu::Tanh }
    }

    pub fn model_ext(&self) -> Option<String> {
        self.model_id.as_ref().map(|id| format!("{}@{}", id.sig, id.epoch))
    }

    /// Returns the `MimiConfig` used to encode the voice prompt — the
    /// dedicated `speaker_mimi.mimi` if set, otherwise the main `mimi`.
    pub fn speaker_mimi_cfg(&self) -> &MimiConfig {
        match self.speaker_mimi.as_ref() {
            Some(s) => &s.mimi,
            None => &self.mimi,
        }
    }

    /// Whether the checkpoint is prompted with a voice (`speaker_wavs`). A config whose fuser
    /// does not say what goes in front of the frames is taken to be, as every older one is.
    pub fn takes_voice_prompt(&self) -> bool {
        match self.fuser.as_ref().and_then(|f| f.prepend.as_ref()) {
            Some(prepend) => prepend.iter().any(|p| p == "speaker_wavs"),
            None => true,
        }
    }

    /// The voices of a checkpoint that takes no voice prompt but is conditioned on a
    /// [`VOICE_CONDITIONER`] table: one for each of the table's values, named by the value, with
    /// no prompt. The default voice comes first: the table's `default_value` when it is one of
    /// its values, else the first value listed. Empty for any other checkpoint.
    pub fn table_voices(&self) -> Vec<VoiceConfig> {
        if self.takes_voice_prompt() {
            return vec![];
        }
        let lut = self.conditioners.iter().find_map(|c| match c {
            ConditionerConfig::Lut { name, lut } if name == VOICE_CONDITIONER => Some(lut),
            _ => None,
        });
        let Some(lut) = lut else { return vec![] };
        let mut values = lut.possible_values.clone().unwrap_or_default();
        let default = lut.default_value.as_ref().and_then(|d| values.iter().position(|v| v == d));
        if let Some(i) = default {
            let value = values.remove(i);
            values.insert(0, value);
        }
        values
            .into_iter()
            .map(|value| VoiceConfig {
                name: value.clone(),
                conditions: HashMap::from([(VOICE_CONDITIONER.to_string(), value)]),
                prefix: None,
            })
            .collect()
    }

    /// The config with [`Self::table_voices`] as its `voices`, when it lists none of its own.
    /// [`crate::checkpoint::read_config`] and [`crate::synth::SynthBuilder::new`] apply it.
    pub fn with_table_voices(mut self) -> Self {
        if self.voices.is_empty() {
            self.voices = self.table_voices();
        }
        self
    }

    /// Whether the checkpoint speaks only the voices its config lists, each with its own
    /// conditioning, and takes no voice file.
    pub fn closed_voices(&self) -> bool {
        self.voices.iter().any(|v| !v.conditions.is_empty())
    }

    /// Returns the weight-name prefix used to load the speaker encoder.
    pub fn speaker_mimi_prefix(&self) -> &str {
        match self.speaker_mimi.as_ref() {
            Some(s) => s.prefix.as_str(),
            None => "mimi",
        }
    }
}

pub struct TTSModel<Q: BackendQ> {
    pub flow_lm: FlowLM<Q>,
    pub mimi: MimiDecoder<Unquantized<f32, Q::B>>,
    speaker_proj: Option<Linear<f32, Q::B>>,
    lsd_decode_steps: usize,
    eos_threshold: f32,
    cfg_null_text_empty: bool,
    speaker_sink: Option<PrefixSink<Q>>,
    text_sink: Option<PrefixSink<Q>>,
    /// Set by [`Self::move_mimi_to`].
    mimi_on: Option<MimiOn<Q>>,
}

/// The device handle Mimi runs on, when not the flow LM's, with the latent denormalization on
/// it.
struct MimiOn<Q: BackendQ> {
    device: Q::B,
    emb_std: Tensor<Q::T, Q::B>,
    emb_mean: Tensor<Q::T, Q::B>,
}

/// A latent on its way from the flow LM to Mimi. With Mimi on a device handle of its own it
/// crosses through the host, and the decoding side uploads it: an upload from pageable memory
/// waits for the stream it goes to, and the flow LM must not wait for Mimi's.
pub enum MimiLatent<Q: BackendQ> {
    Device(Tensor<Q::T, Q::B>),
    Host(Vec<Q::T>, Vec<usize>),
}

/// A [`MimiLatent`] whose copy to the host may still be on its way.
pub enum PendingLatent<Q: BackendQ> {
    Device(Tensor<Q::T, Q::B>),
    Host(xn::tensor::PendingRead<Q::T, Q::B>, Vec<usize>),
}

impl<Q: BackendQ> PendingLatent<Q> {
    pub fn wait(self) -> Result<MimiLatent<Q>> {
        Ok(match self {
            Self::Device(latent) => MimiLatent::Device(latent),
            Self::Host(read, dims) => MimiLatent::Host(read.wait()?, dims),
        })
    }
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PrefixSinkConfig {
    /// Whether a `sink_dropped` token replaces the sink when the conditioning is empty.
    #[serde(default)]
    pub dropped_token: bool,
}

struct PrefixSink<Q: BackendQ> {
    sink: Tensor<Q::T, Q::B>,
    dropped: Option<Tensor<Q::T, Q::B>>,
}

impl<Q: BackendQ> PrefixSink<Q> {
    fn load(vb: &Path<Q::B>, prefix: &str, cfg: &PrefixSinkConfig, d_model: usize) -> Result<Self> {
        let sink = vb.tensor(&format!("{prefix}.sink"), (1, 1, d_model))?;
        let dropped = cfg
            .dropped_token
            .then(|| vb.tensor(&format!("{prefix}.sink_dropped"), (1, 1, d_model)))
            .transpose()?;
        Ok(Self { sink, dropped })
    }

    fn token(&self, present: bool) -> &Tensor<Q::T, Q::B> {
        match (&self.dropped, present) {
            (Some(dropped), false) => dropped,
            _ => &self.sink,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TTSState<Q: BackendQ> {
    pub flow_lm_state: FlowLMState<Q>,
}

impl<Q: BackendQ> TTSState<Q> {
    /// Start a session from a voice prefix with independent writable KV storage.
    pub(crate) fn fork_voice(&self, budget: usize) -> Result<Self> {
        let flow = &self.flow_lm_state;
        let cache = flow.transformer_state.with_seq_budget(budget)?;
        Ok(Self { flow_lm_state: FlowLMState::new(cache, flow.conditions.clone()) })
    }
}

impl<Q: BackendQ> TTSModel<Q> {
    pub fn load(
        vb: &Path<Q::B>,
        tokenizer: Box<dyn crate::Tokenizer + Send + Sync>,
        cfg: &TTSConfig,
        conditions: &HashMap<String, String>,
    ) -> Result<Self> {
        Self::load_validated(vb, tokenizer, &cfg.validate()?, conditions)
    }

    /// Load after checking the config before reading weights.
    pub fn load_validated(
        vb: &Path<Q::B>,
        tokenizer: Box<dyn crate::Tokenizer + Send + Sync>,
        checked: &ValidatedConfig<'_>,
        conditions: &HashMap<String, String>,
    ) -> Result<Self> {
        let sum = crate::loader::load_conditions(vb, checked.config, conditions)?;
        Self::load_with_sum(vb, tokenizer, checked, sum)
    }

    pub(crate) fn load_with_sum(
        vb: &Path<Q::B>,
        tokenizer: Box<dyn crate::Tokenizer + Send + Sync>,
        checked: &ValidatedConfig<'_>,
        conditions: Option<Tensor<Q::T, Q::B>>,
    ) -> Result<Self> {
        let cfg = checked.config;
        let flow_lm =
            FlowLM::load_validated(&vb.pp("flow_lm"), tokenizer, cfg, conditions, checked.flow)?;
        let mimi = MimiDecoder::load_validated(&vb.pp("mimi"), checked.mimi)?;
        let speaker_proj = crate::loader::load_speaker_proj(vb, cfg)?;
        let (mut speaker_sink, mut text_sink) = (None, None);
        for (name, sink) in cfg.prefix_sinks.iter() {
            let (prefix, slot) = match name.as_str() {
                "speaker_wavs" => {
                    ("flow_lm.condition_provider.conditioners.speaker_wavs", &mut speaker_sink)
                }
                "transcript_in_segment" => ("flow_lm.conditioner", &mut text_sink),
                other => xn::bail!("unsupported prefix sink {other:?}"),
            };
            *slot = Some(PrefixSink::load(vb, prefix, sink, cfg.flow_lm.d_model)?);
        }
        if !cfg.prefix_sinks.is_empty() && !cfg.cfg_null_audio_empty {
            xn::bail!("a checkpoint with prefix_sinks needs cfg_null_audio_empty: true")
        }

        Ok(Self {
            flow_lm,
            mimi,
            speaker_proj,
            lsd_decode_steps: cfg.lsd_decode_steps,
            eos_threshold: cfg.eos_threshold,
            cfg_null_text_empty: cfg.cfg_null_text_empty,
            speaker_sink,
            text_sink,
            mimi_on: None,
        })
    }

    /// Run the Mimi decoder's transformer and its two widest convolutions in q8_0, quantized
    /// in process from the loaded weights. The rest of the decoder stays f32. Faster on CPUs
    /// with fast int8 matmuls, at a small cost in audio fidelity, so it is opt-in. The f32
    /// weights stay loaded beside the q8_0 copies, so memory use grows. On error nothing is
    /// changed. CPU only.
    pub fn quantize_mimi(&mut self) -> Result<()> {
        self.mimi.quantize_q8()
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn lsd_decode_steps(&self) -> usize {
        self.lsd_decode_steps
    }

    /// Run Mimi from weights in `vb`, on its device rather than the flow LM's.
    pub fn move_mimi_to(&mut self, vb: &Path<Q::B>, cfg: &TTSConfig) -> Result<()> {
        self.move_mimi_validated(vb, cfg.mimi.validate(cfg.default_gelu())?, cfg.flow_lm.ldim)
    }

    pub(crate) fn move_mimi_validated(
        &mut self,
        vb: &Path<Q::B>,
        mimi: ValidatedMimi<'_>,
        ldim: usize,
    ) -> Result<()> {
        self.mimi = MimiDecoder::load_validated(&vb.pp("mimi"), mimi)?;
        let emb_std = vb.tensor("flow_lm.emb_std", (ldim,))?;
        let emb_mean = vb.tensor("flow_lm.emb_mean", (ldim,))?;
        self.mimi_on = Some(MimiOn { device: vb.device().clone(), emb_std, emb_mean });
        Ok(())
    }

    /// The device Mimi runs on.
    pub fn mimi_device(&self) -> &Q::B {
        match &self.mimi_on {
            Some(on) => &on.device,
            None => self.device(),
        }
    }

    /// A latent from [`Self::generate_step`], to hand to the thread that decodes it, which
    /// takes it with [`Self::mimi_latent`].
    pub fn latent_for_mimi(&self, latent: &Tensor<Q::T, Q::B>) -> Result<PendingLatent<Q>> {
        match &self.mimi_on {
            None => Ok(PendingLatent::Device(latent.clone())),
            Some(_) => Ok(PendingLatent::Host(latent.start_read()?, latent.dims().to_vec())),
        }
    }

    /// The latent, on the device [`Self::decode_latent`] wants it on.
    pub fn mimi_latent(&self, latent: MimiLatent<Q>) -> Result<Tensor<Q::T, Q::B>> {
        match latent {
            MimiLatent::Device(latent) => Ok(latent),
            MimiLatent::Host(data, dims) => Tensor::from_vec(data, dims, self.mimi_device()),
        }
    }

    pub fn with_eos_threshold(mut self, eos_threshold: f32) -> Self {
        self.eos_threshold = eos_threshold;
        self
    }

    pub fn sample_rate(&self) -> usize {
        self.mimi.sample_rate
    }

    /// The checkpoint's speaker projection, when it has one. Voice files holding stored
    /// speaker latents go through it in [`crate::loader::load_voice_emb`].
    pub fn speaker_proj(&self) -> Option<&Linear<f32, Q::B>> {
        self.speaker_proj.as_ref()
    }

    /// Initialize flow LM state with the given sequence length budget.
    pub fn init_flow_lm_state(
        &self,
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<TTSState<Q>> {
        Ok(TTSState { flow_lm_state: self.flow_lm.init_state(batch_size, sequence_length)? })
    }

    fn text_prompt(&self, tokens: &[u32]) -> Result<Tensor<Q::T, Q::B>> {
        let emb = self.flow_lm.conditioner.embed_tokens(tokens)?;
        match &self.text_sink {
            Some(sink) => Tensor::cat(&[sink.token(!tokens.is_empty()), &emb], 1),
            None => Ok(emb),
        }
    }

    /// Run flow LM step with text tokens. Increments state.
    pub fn prompt_text(&self, state: &mut TTSState<Q>, text_tokens: &[u32]) -> Result<()> {
        self.prefill(state, &self.text_prompt(text_tokens)?)
    }

    /// As [`Self::prompt_text`], folding the first frame's BOS position into the same batched
    /// prefill pass so the first [`Self::generate_step`] (`StepInput::Bos`) skips a full
    /// single-row pass over the transformer weights.
    pub fn prompt_text_and_bos(&self, state: &mut TTSState<Q>, text_tokens: &[u32]) -> Result<()> {
        self.flow_lm.prompt_text_and_bos(&self.text_prompt(text_tokens)?, &mut state.flow_lm_state)
    }

    /// A dropped transcript uses the sink, an empty prefix, or the learnt padding row.
    fn null_text(&self) -> Result<Option<&Tensor<Q::T, Q::B>>> {
        if let Some(sink) = &self.text_sink {
            return Ok(Some(sink.token(false)));
        }
        if self.cfg_null_text_empty {
            return Ok(None);
        }
        match self.flow_lm.conditioner.learnt_padding() {
            None => xn::bail!("Model does not support null text prompt"),
            Some(p) => Ok(Some(p)),
        }
    }

    /// The CFG null branch's text, without BOS.
    pub fn prompt_text_null(&self, state: &mut TTSState<Q>) -> Result<()> {
        if let Some(text) = self.null_text()? {
            self.prefill(state, text)?;
        }
        Ok(())
    }

    /// As [`Self::prompt_text_null`], folding the first frame's BOS position into the prefill.
    pub fn prompt_text_null_and_bos(&self, state: &mut TTSState<Q>) -> Result<()> {
        let text = match self.null_text()? {
            Some(text) => text,
            None => &self.empty_text()?,
        };
        self.flow_lm.prompt_text_and_bos(text, &mut state.flow_lm_state)
    }

    /// Prime a single voice in a cache sized for exactly its filled positions.
    pub fn voice_state(
        &self,
        emb: &Tensor<Q::T, Q::B>,
        conditions: Option<Tensor<Q::T, Q::B>>,
    ) -> Result<TTSState<Q>> {
        let mut state = self.init_flow_lm_state(1, self.voice_prompt_len(emb.dim(1usize)?))?;
        state.flow_lm_state.conditions = conditions;
        self.prompt_audio(&mut state, emb)?;
        Ok(state)
    }

    /// Positions [`Self::prompt_audio`] fills for a `frames`-long voice prompt.
    pub fn voice_prompt_len(&self, frames: usize) -> usize {
        frames + usize::from(self.speaker_sink.is_some())
    }

    /// Prompt with no voice, which only adds the voice sink's dropped token, if any.
    pub fn prompt_no_voice(&self, state: &mut TTSState<Q>) -> Result<()> {
        match self.speaker_sink {
            Some(_) => self.prompt_audio(state, &self.empty_text()?),
            None => Ok(()),
        }
    }

    /// Run flow LM step with audio conditioning. Increments state.
    pub fn prompt_audio(
        &self,
        state: &mut TTSState<Q>,
        audio_conditioning: &Tensor<Q::T, Q::B>,
    ) -> Result<()> {
        if let Some(sink) = &self.speaker_sink {
            let present = audio_conditioning.dims3()?.1 > 0;
            let input = Tensor::cat(&[sink.token(present), audio_conditioning], 1)?;
            self.prefill(state, &input)
        } else {
            self.prefill(state, audio_conditioning)
        }
    }

    /// One autoregressive step, returning the latent and the *raw* eos logit.
    /// Reads nothing back, so this is the entry point a browser can drive.
    #[allow(clippy::type_complexity)]
    pub fn generate_step_parts(
        &self,
        state: &mut TTSState<Q>,
        input: crate::flow_lm::StepInput<'_, Q>,
        rng: &mut impl crate::flow_lm::Rng,
    ) -> Result<(Tensor<Q::T, Q::B>, Tensor<Q::T, Q::B>)> {
        self.flow_lm.sample_next_latent_parts(
            input,
            &self.empty_text()?,
            &mut state.flow_lm_state,
            self.lsd_decode_steps,
            rng,
        )
    }

    /// Run one autoregressive generation step.
    /// Returns (next_latent [B, 1, ldim], is_eos).
    #[allow(clippy::type_complexity)]
    pub fn generate_step(
        &self,
        state: &mut TTSState<Q>,
        input: crate::flow_lm::StepInput<'_, Q>,
        rng: &mut impl crate::flow_lm::Rng,
    ) -> Result<(Tensor<Q::T, Q::B>, bool)> {
        let (latent, eos_logit) = self.generate_step_parts(state, input, rng)?;
        Ok((latent, self.eos_from_logit(&eos_logit.to_vec()?)))
    }

    /// Threshold an eos logit the caller has brought back to the host.
    pub fn eos_from_logit(&self, eos_val: &[Q::T]) -> bool {
        crate::flow_lm::FlowLM::<Q>::eos_from_logit(eos_val, self.eos_threshold)
    }

    /// As [`Self::generate_step`], with classifier-free guidance. Reads the eos
    /// logit back every step, so unlike [`Self::generate_step_parts`] it is not
    /// browser-safe.
    #[allow(clippy::type_complexity)]
    pub fn generate_step_cfg(
        &self,
        state: &mut TTSState<Q>,
        null_state: &mut TTSState<Q>,
        cfg_coef: f32,
        input: crate::flow_lm::StepInput<'_, Q>,
        rng: &mut impl crate::flow_lm::Rng,
    ) -> Result<(Tensor<Q::T, Q::B>, bool)> {
        let (latent, is_eos) = self.flow_lm.sample_next_latent_cfg(
            input,
            &self.empty_text()?,
            &mut state.flow_lm_state,
            &mut null_state.flow_lm_state,
            cfg_coef,
            self.lsd_decode_steps,
            rng,
            self.eos_threshold,
        )?;

        Ok((latent, is_eos))
    }

    /// Decode latent to audio using mimi (streaming).
    pub fn decode_latent(
        &self,
        latent: &Tensor<Q::T, Q::B>,
        mimi_state: &mut MimiDecoderState<f32, Q::B>,
    ) -> Result<Tensor<f32, Q::B>> {
        let (std, mean) = match &self.mimi_on {
            Some(on) => (&on.emb_std, &on.emb_mean),
            None => (&self.flow_lm.emb_std, &self.flow_lm.emb_mean),
        };
        let denorm = latent.broadcast_mul(std)?.broadcast_add(mean)?;

        // [B, T, C] -> [B, C, T]
        let transposed = denorm.transpose(1, 2)?.contiguous()?;
        // Convert from Q::T to f32 for mimi
        let f32_transposed = transposed.to()?;
        let quantized = self.mimi.quantizer.forward(&f32_transposed)?;
        self.mimi.decode_from_latent_step(&quantized, mimi_state)
    }

    /// Initialize mimi streaming state.
    ///
    /// The decoder transformer's context window is fixed at load time from
    /// `MimiConfig::transformer_context`; nothing about this state is sized per call, so unlike
    /// [`Self::init_flow_lm_state`] there is no budget to pass.
    pub fn init_mimi_state(&self, batch_size: usize) -> Result<MimiDecoderState<f32, Q::B>> {
        // `sequence_length` reaches only the flow-LM attention kind, which a Mimi decoder has
        // none of, so any value here is discarded.
        self.mimi.init_state(batch_size, 0)
    }

    fn prefill(&self, state: &mut TTSState<Q>, input: &Tensor<Q::T, Q::B>) -> Result<()> {
        state.flow_lm_state.pending_bos_out = None;
        self.flow_lm.transformer.prefill(input, &mut state.flow_lm_state.transformer_state)
    }

    pub fn device(&self) -> &Q::B {
        self.flow_lm.input_linear.device()
    }

    /// The empty text prefix a step with no new tokens is conditioned on.
    fn empty_text(&self) -> Result<Tensor<Q::T, Q::B>> {
        Tensor::zeros((1, 0, self.flow_lm.conditioner.output_dim), self.device())
    }
}

/// The speaker encoder: speaker-Mimi latents from audio, projected to the flow LM's width.
pub struct MimiEnc<Q: BackendQ> {
    speaker_proj: Linear<Q::T, Q::B>,
    mimi: MimiEncoder<Unquantized<f32, Q::B>>,
}

impl<Q: BackendQ> MimiEnc<Q> {
    /// Fails when the checkpoint has no speaker projection: the encoder's latents are not a
    /// voice embedding on their own, and conditioning on them makes the model babble or stop
    /// at once with no other symptom, so a missing weight is better caught here.
    pub fn load(vb: &Path<Q::B>, cfg: &TTSConfig) -> Result<Self> {
        Self::load_validated(vb, cfg, cfg.speaker_mimi_cfg().validate(cfg.default_gelu())?)
    }

    pub(crate) fn load_validated(
        vb: &Path<Q::B>,
        cfg: &TTSConfig,
        speaker: ValidatedMimi<'_>,
    ) -> Result<Self> {
        let mimi = MimiEncoder::load_validated(&vb.pp(cfg.speaker_mimi_prefix()), speaker)?;
        if !vb.contains(crate::loader::SPEAKER_PROJ_WEIGHT) {
            xn::bail!(
                "checkpoint has a speaker encoder under `{}` but no speaker projection \
                 (`{}`), which voice cloning needs. A GGUF written by an older `quantize \
                 --no-mimi-encoder` dropped it: regenerate the GGUF from the safetensors \
                 checkpoint.",
                cfg.speaker_mimi_prefix(),
                crate::loader::SPEAKER_PROJ_WEIGHT
            )
        }
        let weights = vb.tensor(
            crate::loader::SPEAKER_PROJ_WEIGHT,
            (cfg.flow_lm.d_model, cfg.speaker_mimi_cfg().encoder_latent_dim()),
        )?;
        Ok(Self { speaker_proj: Linear::new(weights), mimi })
    }

    /// Encode audio for voice conditioning. Returns [1, T', dim].
    pub fn encode_audio(&self, audio: &Tensor<Q::T, Q::B>) -> Result<Tensor<Q::T, Q::B>> {
        let f32_audio = audio.to::<f32>()?;
        let encoded = self.mimi.encode_to_latent(&f32_audio)?;
        // [B, C, T] -> [B, T, C]
        let latents = encoded.transpose(1, 2)?.contiguous()?.to::<Q::T>()?;
        self.speaker_proj.forward(&latents)
    }
}

pub const MAX_TOKENS_PER_CHUNK: usize = 50;

/// Split text into sentence-aligned chunks that fit within a token budget.
///
/// Prepares the text, cuts it into sentences (see `sentences`), then greedily groups them into
/// chunks of at most `max_tokens` tokens each, counted per sentence. A sentence longer than that
/// stays one chunk. Each chunk is a slice of the prepared text, so its sentences keep the
/// spacing they had there, none in unspaced Chinese or Japanese.
pub fn split_into_best_sentences(
    tokenizer: &dyn crate::Tokenizer,
    text: &str,
    max_tokens: Option<usize>,
) -> Result<Vec<String>> {
    let max_tokens = max_tokens.unwrap_or(MAX_TOKENS_PER_CHUNK);
    let (prepared, _) = prepare_text_prompt(text);
    // Each chunk as its start and end in `prepared`.
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut current_tokens = 0;
    for sentence in sentences(&prepared) {
        let nb_tokens = tokenizer.encode(sentence)?.len();
        let start = sentence.as_ptr() as usize - prepared.as_ptr() as usize;
        let end = start + sentence.len();
        match chunks.last_mut() {
            Some(chunk) if current_tokens + nb_tokens <= max_tokens => {
                chunk.1 = end;
                current_tokens += nb_tokens;
            }
            _ => {
                chunks.push((start, end));
                current_tokens = nb_tokens;
            }
        }
    }
    Ok(chunks.into_iter().map(|(start, end)| prepared[start..end].to_string()).collect())
}

/// Abbreviations whose point never ends a sentence: titles before a name ("Dr. Miller"), and
/// those that always lead on to more ("e.g.", "i.e."). Matched in any case.
const NEVER_ENDS: &[&str] = &["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e."];

/// `text` cut into sentences, in the text as written rather than in tokens, so a point inside a
/// word or a number ("a.m.", "U.S.A.", "3.14", "www.example.org") is never a cut and nothing is
/// put between the pieces. A sentence ends after a mark of [`SENTENCE_ENDS`] and any closing
/// quotes or brackets, when a space or the end of the text follows, unless the word is one of
/// [`NEVER_ENDS`], or a dotted abbreviation or "etc." before a lowercase word ("6 a.m.
/// tomorrow", "the U.S.A. had"); and
/// after `。`, `！` and `？` wherever they are, since the scripts that use them need no space.
fn sentences(text: &str) -> Vec<&str> {
    const CLOSERS: &[char] = &['"', '\'', '”', '’', ')', ']', '»', '」', '』'];
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if i < start {
            continue;
        }
        let mark_end = i + c.len_utf8();
        let rest = text[mark_end..].trim_start_matches(CLOSERS);
        let end = text.len() - rest.len();
        let cut = match c {
            '。' | '！' | '？' => true,
            '.' | '!' | '?' | '।' | '؟' => {
                // The word is only looked at when a space follows: looking at it after every mark
                // would take quadratic time on a long run of marks ("....", "1.2.3.4").
                rest.is_empty()
                    || (rest.starts_with(char::is_whitespace) && {
                        let next = rest.trim_start();
                        let word = text[start..mark_end].split_whitespace().next_back();
                        // "(Dr. Miller)": what opens the word is not part of it.
                        let word =
                            word.unwrap_or("").trim_start_matches(|c: char| !c.is_alphanumeric());
                        // "a.m.", "U.S.A." and "etc." can end a sentence, but go on into a
                        // lowercase word.
                        let goes_on = word.trim_end_matches('.').contains('.')
                            || word.eq_ignore_ascii_case("etc.");
                        !(goes_on && next.starts_with(char::is_lowercase))
                            && !NEVER_ENDS.iter().any(|a| a.eq_ignore_ascii_case(word))
                    })
                    || (rest.starts_with(char::is_uppercase) && glued(&text[start..i], rest))
            }
            _ => false,
        };
        if cut {
            let sentence = text[start..end].trim();
            if !sentence.is_empty() {
                out.push(sentence);
            }
            start = end;
        }
    }
    let last = text[start..].trim();
    if !last.is_empty() {
        out.push(last);
    }
    out
}

/// Whether a mark with no space after it still ends a sentence, as in "calm things...Raindrops on
/// roses": `before` and `after` are the text on either side of it. It does between two plain words
/// standing alone, the second capitalized. Not in "U.S.A", "3.14" or "www.Example.com". Only
/// called when `after` starts with an uppercase letter, which ends any run of marks, so each run
/// is looked at once.
fn glued(before: &str, after: &str) -> bool {
    // Characters that join a word to the next, as in a domain, a path or an email.
    let joins = |c: char| c.is_alphanumeric() || ".@/_-:".contains(c);
    // Two letters or more, all lowercase but the first.
    let plain_word = |word: &str| {
        let mut chars = word.chars();
        chars.next().is_some_and(char::is_alphabetic)
            && chars.clone().next().is_some()
            && chars.all(char::is_lowercase)
    };
    let before = before.trim_end_matches(['.', '!', '?']);
    let lower = before.trim_end_matches(char::is_lowercase);
    let start = lower.strip_suffix(char::is_uppercase).unwrap_or(lower).len();
    let letters = after.len() - after.trim_start_matches(char::is_alphabetic).len();
    let (word, rest) = after.split_at(letters);
    let rest_joins = rest.starts_with(|c: char| ".@/_-:".contains(c))
        && rest[1..].starts_with(char::is_alphanumeric);
    plain_word(&before[start..])
        && !before[..start].ends_with(joins)
        && plain_word(word)
        && !rest.starts_with(char::is_numeric)
        && !rest_joins
}

/// The marks a sentence ends with: `.`, `!`, `...` and `?`, then `。`, `！` and `？` in Japanese
/// and Chinese, the danda in Hindi and the question mark in Arabic.
pub const SENTENCE_ENDS: &[&str] = &[".", "!", "...", "?", "。", "！", "？", "।", "؟"];

/// The full stop of the script `c` is written in: `。` after kana and ideographs, the danda after
/// Devanagari, `.` otherwise.
fn full_stop(c: char) -> char {
    match c as u32 {
        0x0900..=0x097F => '।',
        0x3040..=0x30FF
        | 0x3400..=0x9FFF
        | 0xF900..=0xFAFF
        | 0xFF66..=0xFF9F
        | 0x20000..=0x2FA1F => '。',
        _ => '.',
    }
}

/// Prepare text for generation: collapse whitespace, capitalize and end with punctuation. Also
/// returns how many frames to generate after end of speech, more for short text.
pub fn prepare_text_prompt(text: &str) -> (String, usize) {
    let text = text.trim().to_string();
    if text.is_empty() {
        return (text, 3);
    }
    let text = text.replace(['\n', '\r'], " ");
    let mut text: String = text.split_whitespace().collect::<Vec<_>>().join(" ");

    let number_of_words = text.split_whitespace().count();
    let frames_after_eos = if number_of_words <= 4 { 3 } else { 1 };
    let mut chars = text.chars();
    if let Some(first) = chars.next() {
        text = first.to_uppercase().to_string() + chars.as_str();
    }
    if let Some(last) = text.chars().last().filter(|c| c.is_alphanumeric()) {
        let stop = full_stop(last);
        // Text spaced one character at a time, as Japanese is, keeps its `。` spaced too.
        if stop == '。' && text.chars().rev().nth(1) == Some(' ') {
            text.push(' ');
        }
        text.push(stop);
    }
    (text, frames_after_eos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_end_at_marks_in_the_text() {
        let cases: &[(&str, &[&str])] = &[
            ("One two. Three four! Five?", &["One two.", "Three four!", "Five?"]),
            // Points inside a word or a number, and dotted abbreviations before lowercase.
            ("See www.example.org. Pi is 3.14.", &["See www.example.org.", "Pi is 3.14."]),
            ("Leave at 6 a.m., then rest.", &["Leave at 6 a.m., then rest."]),
            ("At 6 a.m. tomorrow we go. Then home.", &["At 6 a.m. tomorrow we go.", "Then home."]),
            (
                "The U.S.A. had won. Visit the U.S.A. Next.",
                &["The U.S.A. had won.", "Visit the U.S.A.", "Next."],
            ),
            ("Ask Dr. Miller. He knows.", &["Ask Dr. Miller.", "He knows."]),
            ("(Dr. Miller) agrees. Fine.", &["(Dr. Miller) agrees.", "Fine."]),
            ("Fruit, e.g. Apples, i.e. Pears.", &["Fruit, e.g. Apples, i.e. Pears."]),
            ("E.g. apples work.", &["E.g. apples work."]),
            (
                "Pears, etc. are fruit. Pears, etc. Then go.",
                &["Pears, etc. are fruit.", "Pears, etc.", "Then go."],
            ),
            ("one two. three four.", &["one two.", "three four."]),
            // No space after the mark: a sentence ends only between two plain words.
            ("Calm things...Raindrops on roses.", &["Calm things...", "Raindrops on roses."]),
            ("Stop!Now go.", &["Stop!", "Now go."]),
            (
                "The U.S.A won. Visit www.Example.com now.",
                &["The U.S.A won.", "Visit www.Example.com now."],
            ),
            (
                "Pi is 3.14.Then x.Y and file.Exe.gz stay.",
                &["Pi is 3.14.Then x.Y and file.Exe.gz stay."],
            ),
            ("Wait... What?! \"Stop.\" Go.", &["Wait...", "What?!", "\"Stop.\"", "Go."]),
            // Marks that need no space after them, and spaced Japanese.
            ("一二。三四。", &["一二。", "三四。"]),
            ("一 二 。 三 四 。", &["一 二 。", "三 四 。"]),
            ("नमस्ते। आप कैसे हैं?", &["नमस्ते।", "आप कैसे हैं?"]),
            ("", &[]),
        ];
        for (text, expected) in cases {
            assert_eq!(sentences(text), *expected, "{text:?}");
        }
    }

    #[test]
    fn a_long_run_of_marks_is_cut_in_linear_time() {
        let text = ".".repeat(200_000);
        let start = std::time::Instant::now();
        assert_eq!(sentences(&text), [text.as_str()]);
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
    }

    #[test]
    fn grouped_sentences_keep_their_spacing() {
        /// One token per character.
        struct Chars;
        impl crate::Tokenizer for Chars {
            fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
                Ok(text.chars().map(|c| c as u32).collect())
            }
            fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
                Ok(tokens.iter().filter_map(|&t| char::from_u32(t)).collect())
            }
        }
        let chunks = split_into_best_sentences(&Chars, "一二。三四。", Some(50)).unwrap();
        assert_eq!(chunks, ["一二。三四。"]);
        let chunks = split_into_best_sentences(&Chars, "One two. Three four.", Some(50)).unwrap();
        assert_eq!(chunks, ["One two. Three four."]);
        let chunks = split_into_best_sentences(&Chars, "One two. Three four.", Some(10)).unwrap();
        assert_eq!(chunks, ["One two.", "Three four."]);
    }

    #[test]
    fn short_text_is_not_padded() {
        // pocket-tts prepended 8 spaces to texts of fewer than 5 words; Phonon models
        // never see those spaces, and short texts go wrong with them.
        assert_eq!(prepare_text_prompt("not a thing"), ("Not a thing.".to_string(), 3));
        assert_eq!(
            prepare_text_prompt("one two three four five"),
            ("One two three four five.".to_string(), 1)
        );
    }

    #[test]
    fn prepare_text_prompt_edge_cases() {
        let cases: &[(&str, &str, usize)] = &[
            ("", "", 3),
            ("  \n ", "", 3),
            // Only a trailing letter or digit gets a full stop; other punctuation is kept.
            ("is it?", "Is it?", 3),
            ("hello world!", "Hello world!", 3),
            ("call me at 5", "Call me at 5.", 3),
            // Line breaks, CRLF included, and runs of spaces become one space.
            ("one\r\ntwo   three\nfour five", "One two three four five.", 1),
            ("éclair au chocolat", "Éclair au chocolat.", 3),
            // The full stop of the script the text ends in.
            ("で す", "で す 。", 3),
            ("你好", "你好。", 3),
            ("ｶﾀｶﾅ", "ｶﾀｶﾅ。", 3),
            ("𠀋", "𠀋。", 3),
            ("नमस्ते", "नमस्ते।", 3),
            ("안녕하세요", "안녕하세요.", 3),
            ("です。", "です。", 3),
        ];
        for &(input, text, frames) in cases {
            assert_eq!(prepare_text_prompt(input), (text.to_string(), frames), "{input:?}");
        }
    }

    #[test]
    fn prefix_sinks_read_phonon_conditioner_names() {
        let mut json = serde_json::to_value(crate::test_config()).unwrap();
        assert!(json.get("prefix_sinks").is_none(), "no sinks, no key");
        json["prefix_sinks"] = serde_json::json!({
            "speaker_wavs": {"dropped_token": true},
            "transcript_in_segment": {},
        });
        let cfg: TTSConfig = serde_json::from_value(json).unwrap();
        assert!(cfg.prefix_sinks["speaker_wavs"].dropped_token);
        assert!(!cfg.prefix_sinks["transcript_in_segment"].dropped_token);
    }

    #[test]
    fn config_round_trips_and_fills_defaults() {
        let cfg = crate::test_config();
        let json = serde_json::to_value(&cfg).unwrap();
        let back: TTSConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(&back).unwrap(), json);

        // A config written before these fields existed still loads, with their defaults.
        let mut old = json;
        let fields = old.as_object_mut().unwrap();
        for key in [
            "audio_prompt_min_duration",
            "audio_prompt_max_duration",
            "cfg_null_audio_empty",
            "cfg_null_text_empty",
            "speaker_mimi",
            "conditioners",
            "fuser",
        ] {
            assert!(fields.remove(key).is_some(), "{key} is no longer in the config");
        }
        let old: TTSConfig = serde_json::from_value(old).unwrap();
        assert_eq!(old.audio_prompt_min_duration, default_audio_prompt_min_duration());
        assert_eq!(old.audio_prompt_max_duration, default_audio_prompt_max_duration());
        assert!(!old.cfg_null_audio_empty);
        assert!(!old.cfg_null_text_empty);
        assert!(old.speaker_mimi.is_none());
        assert!(old.conditioners.is_empty() && old.fuser.is_none());
    }

    #[test]
    fn gelu_defaults_to_erf_except_for_pocket_tts_checkpoints() {
        use crate::transformer::Gelu;
        // No `model_id`: a Pocket TTS checkpoint, trained with tanh.
        let pocket = crate::test_config();
        assert!(pocket.model_id.is_none() && pocket.flow_lm.gelu.is_none());
        assert_eq!(pocket.default_gelu(), Gelu::Tanh);
        assert_eq!(pocket.validate().unwrap().mimi.gelu, Gelu::Tanh);

        // A phonon export without the key (written before it existed) was trained with erf.
        let mut json = serde_json::to_value(crate::test_config()).unwrap();
        let id = serde_json::json!({"sig": "78217628", "epoch": 200});
        json.as_object_mut().unwrap().insert("model_id".into(), id);
        let phonon: TTSConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(phonon.default_gelu(), Gelu::Erf);
        assert_eq!(phonon.validate().unwrap().mimi.gelu, Gelu::Erf);

        // A key in the config wins either way, and round-trips.
        json["flow_lm"]["gelu"] = serde_json::json!("tanh");
        json["mimi"]["gelu"] = serde_json::json!("tanh");
        let named: TTSConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(named.flow_lm.gelu, Some(Gelu::Tanh));
        assert_eq!(named.validate().unwrap().mimi.gelu, Gelu::Tanh);
        assert_eq!(serde_json::to_value(&named).unwrap()["mimi"]["gelu"], "tanh");
        assert_eq!(Gelu::default(), Gelu::Erf);
    }

    #[test]
    fn invalid_model_dimensions_and_timing_fail_validation() {
        let check = |change: fn(&mut TTSConfig), field: &str| {
            let mut cfg = crate::test_config();
            change(&mut cfg);
            let err = cfg.validate().unwrap_err().to_string();
            assert!(err.contains(field), "{err}");
        };
        check(|c| c.flow_lm.d_model = 0, "d_model");
        check(|c| c.flow_lm.num_heads = 0, "flow_lm");
        check(|c| c.flow_lm.num_kv_heads = Some(3), "key/value heads");
        check(|c| c.flow_lm.attn_dim = Some(48), "even head");
        check(|c| c.flow_lm.ldim += 1, "quantizer_dimension");
        check(|c| c.mimi.quantizer_output_dimension += 1, "quantizer_output_dimension");
        check(|c| c.mimi.sample_rate = 0, "sample_rate");
        check(|c| c.mimi.frame_rate = f64::NAN, "frame_rate");
        check(|c| c.mimi.frame_rate = 0.0, "frame_rate");
        check(|c| c.mimi.frame_rate = 13.0, "frame_rate");
        check(|c| c.mimi.frame_rate = 400.0, "frame_rate");
        check(|c| c.mimi.ratios = vec![0], "ratios");
        check(|c| c.mimi.ratios = vec![usize::MAX, 2], "overflow");
        check(|c| c.mimi.ratios = vec![1; usize::BITS as usize], "channel width");
        check(|c| c.mimi.transformer_context = 0, "transformer_context");
        check(|c| c.mimi.transformer_num_heads = 3, "attention heads");
        check(
            |c| {
                let mut mimi = c.mimi.clone();
                mimi.frame_rate = -1.0;
                c.speaker_mimi = Some(SpeakerMimiConfig { prefix: "speaker".into(), mimi });
            },
            "speaker_mimi",
        );
    }

    #[test]
    fn architecture_keys_default_to_the_released_model() {
        use crate::flow_lm::FlowType;
        use serde_json::json;
        let cfg = crate::test_config();
        let f = &cfg.flow_lm;
        assert_eq!(
            (f.flow_type, f.z_dim, f.attn_dim, f.num_kv_heads),
            (FlowType::Lsd, None, None, None)
        );
        assert_eq!(cfg.mimi.encoder_latent_dim(), cfg.mimi.dimension);

        let mut json = serde_json::to_value(&cfg).unwrap();
        json["flow_lm"]["flow_type"] = json!("pointwise");
        json["flow_lm"]["z_dim"] = json!(64);
        json["flow_lm"]["attn_dim"] = json!(192);
        json["flow_lm"]["num_kv_heads"] = json!(1);
        json["mimi"]["inner_dim"] = json!(32);
        let small: TTSConfig = serde_json::from_value(json.clone()).unwrap();
        small.validate().unwrap();
        let f = &small.flow_lm;
        let keys = (f.flow_type, f.z_dim, f.attn_dim, f.num_kv_heads);
        assert_eq!(keys, (FlowType::Pointwise, Some(64), Some(192), Some(1)));
        assert_eq!(small.mimi.encoder_latent_dim(), 32);
        assert_eq!(serde_json::to_value(&small).unwrap(), json);
        assert_eq!(
            serde_json::from_value::<FlowType>(json!("drifting")).unwrap(),
            FlowType::Drifting
        );
    }

    #[test]
    fn a_voice_table_without_a_voice_prompt_gives_the_voices() {
        use serde_json::json;
        let mut json = serde_json::to_value(crate::test_config()).unwrap();
        let fields = json.as_object_mut().unwrap();
        fields.insert(
            "conditioners".into(),
            serde_json::json!([{"type": "lut", "name": "voice_name", "lut": {
                "n_bins": 3, "dim": 8, "tokenizer": "noop", "default_value": "",
                "possible_values": ["a.x", "b.x", "c.x"],
            }}]),
        );
        let fuser = |prepend: serde_json::Value| json!({"sum": ["voice_name"], "prepend": prepend});
        let with = |json: &serde_json::Value, key: &str, value: serde_json::Value| {
            let mut json = json.clone();
            json[key] = value;
            serde_json::from_value::<TTSConfig>(json).unwrap().with_table_voices()
        };
        let names = |cfg: &TTSConfig| cfg.voices.iter().map(|v| v.name.clone()).collect::<Vec<_>>();

        // A voice prompt, or a fuser that does not say, takes voice files as before.
        let prompted =
            with(&json, "fuser", fuser(json!(["transcript_in_segment", "speaker_wavs"])));
        assert!(prompted.voices.is_empty() && !prompted.closed_voices());
        assert!(with(&json, "fuser", json!({"sum": ["voice_name"]})).voices.is_empty());

        let cfg = with(&json, "fuser", fuser(json!(["transcript_in_segment"])));
        assert_eq!(names(&cfg), ["a.x", "b.x", "c.x"], "an empty default is the first value");
        assert!(cfg.closed_voices());
        assert_eq!(cfg.voices[1].conditions["voice_name"], "b.x");
        assert!(cfg.voices.iter().all(|v| v.prefix.is_none()));

        json["fuser"] = fuser(json!(["transcript_in_segment"]));
        json["conditioners"][0]["lut"]["default_value"] = json!("c.x");
        let cfg = serde_json::from_value::<TTSConfig>(json.clone()).unwrap().with_table_voices();
        assert_eq!(names(&cfg), ["c.x", "a.x", "b.x"], "a default it lists comes first");
        // A config that lists its voices keeps them.
        let listed = with(&json, "voices", json!([{"name": "v", "prefix": "voices.0"}]));
        assert_eq!(names(&listed), ["v"]);
        assert_eq!(listed.voices[0].prefix.as_deref(), Some("voices.0"));
    }

    #[test]
    fn config_ignores_keys_it_no_longer_reads() {
        // Published config.json files still carry these, and have to keep loading.
        let mut json = serde_json::to_value(crate::test_config()).unwrap();
        let fields = json.as_object_mut().unwrap();
        fields.insert("temp".into(), serde_json::json!(0.7));
        let fuser = serde_json::json!({"sum": [], "streaming_sum": [], "prepend": [], "cross": []});
        fields.insert("fuser".into(), fuser);
        let id = serde_json::json!({"sig": "abc", "epoch": 1, "mimi_sig": "def", "mimi_epoch": 2});
        fields.insert("model_id".into(), id);
        let cfg: TTSConfig = serde_json::from_value(json).unwrap();
        assert_eq!(cfg.model_ext().as_deref(), Some("abc@1"));
    }
}
