use graphon::transcriber::Transcriber;
use std::sync::Arc;

/// What `/speech/asr` serves.
#[derive(Clone)]
pub struct AsrApp(Arc<Inner>);

pub struct Inner {
    pub transcriber: Transcriber,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The export that loaded: its repo id, or for a local export the name of its folder.
    pub model_name: String,
}

impl std::ops::Deref for AsrApp {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0
    }
}

impl AsrApp {
    pub fn new(
        transcriber: Transcriber,
        model_name: String,
        max_concurrent_requests: std::num::NonZeroUsize,
    ) -> Self {
        let requests = Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests.get()));
        Self(Arc::new(Inner { transcriber, requests, model_name }))
    }
}
