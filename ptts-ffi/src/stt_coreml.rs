//! Graphon on the Neural Engine, on Apple platforms: `ptts_coreml`'s driver as a model that
//! `graphon::transcriber` runs its sessions on, from a bundle `export_graphon` wrote.

use graphon::tokenizer::Pieces;
use graphon::transcriber::{Model, ModelInfo, ModelStream, StepOut, Transcriber};
use ptts::Tokenizer as _;
use ptts_coreml::graphon::driver::{Bound, Graphon};
use ptts_coreml::graphon::stream::Stream;
use ptts_coreml::run::Compute;
use std::path::Path;
use std::sync::Arc;

struct Bundle {
    graphon: Graphon,
    pieces: Pieces,
    info: ModelInfo,
}

pub fn open(dir: &Path) -> Result<Transcriber, String> {
    let pieces = Pieces::load(&dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let graphon = Graphon::load(dir, Compute::CpuAndNeuralEngine)?;
    let c = graphon.config();
    let info = ModelInfo {
        sample_rate: c.sample_rate,
        frame_size: c.frame_size(),
        delay_steps: c.delay_steps as u64,
        flush_steps: c.flush_steps() as u64,
        vad_windows: c.vad.as_ref().map(|v| v.windows.clone()).unwrap_or_default(),
        padding_id: c.text.padding_id,
        end_of_padding_id: c.text.end_of_padding_id,
        conditions: c.conditions.clone(),
    };
    Ok(Transcriber::from_model(Arc::new(Bundle { graphon, pieces, info })))
}

impl Model for Bundle {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn stream(&self) -> xn::Result<Box<dyn ModelStream>> {
        Ok(Box::new(Steps(self.graphon.stream().map_err(xn::Error::msg)?)))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        self.pieces.decode(tokens)
    }
}

struct Steps(Stream<Bound>);

impl ModelStream for Steps {
    fn push(&mut self, frame: &[f32]) -> xn::Result<Vec<StepOut>> {
        let step = self.0.step(frame).map_err(xn::Error::msg)?;
        Ok(vec![StepOut { token: step.token, inactivity: step.inactivity }])
    }
}
