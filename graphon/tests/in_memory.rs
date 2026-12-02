//! An export loaded from its files' contents, as the browser loads it, transcribes as the same
//! export loaded from its folder. Needs exports: `GRAPHON_MODEL=<export dir>` and
//! `GRAPHLET_MODEL=<export dir>` for `cargo test -r -p graphon`.

use graphon::checkpoint::{Checkpoint, InMemory, Weights};
use graphon::transcriber::{Event, SessionOptions, Transcriber};

/// A sweep and some noise, the model's rate, a few seconds.
fn audio(rate: usize) -> Vec<f32> {
    (0..3 * rate)
        .map(|n| {
            let t = n as f32 / rate as f32;
            0.2 * (2.0 * std::f32::consts::PI * (200.0 + 300.0 * t) * t).sin()
                + 0.05 * ((n * 7919 % 1000) as f32 / 500.0 - 1.0)
        })
        .collect()
}

/// Every token of the session's words and steps, as text, to compare.
fn events(transcriber: &Transcriber) -> xn::Result<Vec<String>> {
    let mut session = transcriber.session(&SessionOptions::default())?;
    let mut out = vec![];
    let mut emit = |event: Event| out.push(format!("{event:?}"));
    session.push(&audio(transcriber.info().sample_rate), &mut emit)?;
    session.flush(&mut emit)?;
    Ok(out)
}

#[test]
fn an_export_in_memory_transcribes_as_one_on_disk() -> xn::Result<()> {
    for var in ["GRAPHON_MODEL", "GRAPHLET_MODEL"] {
        let Ok(dir) = std::env::var(var) else {
            eprintln!("{var} is not set, skipping");
            continue;
        };
        for weights in [Weights::Float, Weights::Q8] {
            let checkpoint = Checkpoint::open(&dir, weights)?;
            let read = |path: &std::path::Path| std::fs::read(path).unwrap();
            let files = InMemory {
                config: read(&checkpoint.config),
                tokenizer: read(&checkpoint.tokenizer),
                weights: read(&checkpoint.weights),
                encoder: checkpoint.encoder.as_deref().map(read),
            };
            let on_disk = Transcriber::load(&checkpoint, weights, Default::default())?;
            let in_memory = Transcriber::load_in_memory(files, weights)?;
            assert_eq!(events(&in_memory)?, events(&on_disk)?, "{var} {weights:?}");
        }
    }
    Ok(())
}
