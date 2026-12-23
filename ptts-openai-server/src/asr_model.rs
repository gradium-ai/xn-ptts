use graphon::transcriber::Transcriber;
use std::sync::Arc;

/// The loaded model, shared by every request.
#[derive(Clone)]
pub struct AsrApp(Arc<Inner>);

pub struct Inner {
    pub transcriber: Transcriber,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The export that loaded: its repo id, or for a local export the name of its folder.
    pub model_name: String,
    /// Where the export is from: its Hub page, or this repository for a local folder.
    pub model_url: String,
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
        model_url: String,
        limit: usize,
    ) -> Self {
        let requests = Arc::new(tokio::sync::Semaphore::new(limit));
        Self(Arc::new(Inner { transcriber, requests, model_name, model_url }))
    }

    /// The languages the export was made for: its `lang` condition, which can list several.
    pub fn languages(&self) -> Vec<String> {
        self.transcriber.info().languages()
    }
}
