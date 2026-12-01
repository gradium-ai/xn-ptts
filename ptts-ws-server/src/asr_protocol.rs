//! The JSON messages of `/speech/asr`, Gradium's speech-to-text protocol.

/// Client messages.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SttRequest {
    Setup {
        /// Echoed in `ready`; the server has one model.
        #[serde(default)]
        model_name: String,
        /// Only `pcm`: s16le mono at the `sample_rate` of `ready`.
        #[serde(default = "default_input_format")]
        input_format: String,
        /// A JSON object, or the same as a string.
        #[serde(default)]
        json_config: Option<serde_json::Value>,
        /// The lowest level of `log` messages the client wants; none when absent.
        #[serde(default)]
        log_level: Option<String>,
    },
    Audio {
        /// Base64 of the audio bytes.
        #[serde(alias = "data")]
        audio: String,
    },
    /// Bring out the words the model still holds for the audio sent so far, then answer
    /// `flushed` with the same id. The stream carries on.
    Flush {
        flush_id: u64,
    },
    EndOfStream,
}

fn default_input_format() -> String {
    "pcm".to_string()
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VadPrediction {
    pub horizon_s: f64,
    pub inactivity_prob: f64,
}

/// Server messages.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SttReply {
    Ready {
        request_id: String,
        model_name: String,
        /// The export the server loaded.
        model_ext: String,
        sample_rate: u32,
        frame_size: u32,
        delay_in_frames: u64,
        text_stream_names: Vec<String>,
    },
    /// One per frame of the client's audio.
    Step {
        step_idx: u64,
        step_duration_s: f64,
        total_duration_s: f64,
        vad: Vec<VadPrediction>,
    },
    Text {
        text: String,
        start_s: f64,
        stream_id: u32,
    },
    EndText {
        stop_s: f64,
        stream_id: u32,
    },
    Flushed {
        flush_id: u64,
    },
    Log {
        level: String,
        message: String,
    },
    Error {
        message: String,
        code: u32,
    },
    EndOfStream,
}
