//! The JSON messages of both routes, Gradium's protocols: `/speech/tts` ([`TtsRequest`],
//! [`TtsReply`]) and `/speech/asr` ([`AsrRequest`], [`AsrReply`]).

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TtsRequest {
    Setup {
        #[serde(default)]
        json_config: String,
        #[serde(default)]
        model_name: String,
        output_format: String,
        voice: Option<String>,
        voice_id: Option<String>,
        voice_emb: Option<String>,
        /// Language this session's text is normalized as. Absent: the server's `--lang`.
        #[serde(default)]
        lang: Option<String>,
    },
    Text {
        text: String,
    },
    Flush {
        flush_id: u64,
    },
    EndOfStream,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TtsReply {
    Ready {
        model_name: String,
        sample_rate: u32,
        frame_size: u32,
        audio_stream_names: Vec<String>,
        text_stream_names: Vec<String>,
        request_id: String,
    },
    Audio {
        audio: String,
        start_s: f64,
        stop_s: f64,
        stream_id: u32,
    },
    Error {
        message: String,
        code: u32,
    },
    EndOfStream,
    Flushed {
        flush_id: u64,
    },
}

/// `/speech/asr` client messages.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AsrRequest {
    Setup {
        /// Echoed in `ready`; the server has one model.
        #[serde(default)]
        model_name: String,
        /// The audio `audio` messages carry, as in `crate::decoder::Decoder::new`.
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
        #[serde(deserialize_with = "flush_id")]
        flush_id: u64,
    },
    EndOfStream,
}

/// A flush's id, a number from 0 to 2^64 - 1, or a string of one, as the hosted API takes it:
/// Pipecat sends `"1"`.
fn flush_id<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Id {
        Number(u64),
        Text(String),
    }
    match <Id as serde::Deserialize>::deserialize(d) {
        Ok(Id::Number(id)) => Ok(id),
        Ok(Id::Text(id)) if id.trim().parse::<u64>().is_ok() => Ok(id.trim().parse().unwrap()),
        _ => Err(serde::de::Error::custom("flush_id must be a number from 0 to 2^64 - 1")),
    }
}

/// As the hosted API: a WAV stream, header first.
fn default_input_format() -> String {
    "wav".to_string()
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VadPrediction {
    pub horizon_s: f64,
    pub inactivity_prob: f64,
}

/// `/speech/asr` server messages.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AsrReply {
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

pub mod error_codes {
    pub const BAD_REQUEST: u32 = 400;
    pub const NOT_FOUND: u32 = 404;
    pub const TIMEOUT: u32 = 408;
    pub const INTERNAL: u32 = 500;
    pub const NOT_IMPLEMENTED: u32 = 501;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lang_of(json: &str) -> Result<Option<String>, serde_json::Error> {
        match serde_json::from_str::<TtsRequest>(json)? {
            TtsRequest::Setup { lang, .. } => Ok(lang),
            other => panic!("not a setup: {other:?}"),
        }
    }

    #[test]
    fn lang_in_setup_is_optional_and_a_string() {
        let setup = |lang: &str| format!(r#"{{"type":"setup","output_format":"pcm"{lang}}}"#);
        assert_eq!(lang_of(&setup("")).unwrap(), None);
        assert_eq!(lang_of(&setup(r#","lang":null"#)).unwrap(), None);
        assert_eq!(lang_of(&setup(r#","lang":"pt""#)).unwrap().as_deref(), Some("pt"));
        assert!(lang_of(&setup(r#","lang":5"#)).is_err());
    }
}
