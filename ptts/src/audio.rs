//! Reading audio files and resampling, for voice cloning and for speech-to-text input.
//!
//! [`crate::synth::SynthApi::add_voice_from_pcm`] wants mono `f32` at the
//! speaker codec's sample rate, which means decoding a file and resampling it.
//! The `ptts` command and the `create_voice` example need exactly that, and so
//! does anything outside this repo, so it lives here rather than in a private
//! example module no dependent can reach. The servers' speech-to-text routes decode uploads
//! with [`decode_bytes`] and resample streams as they arrive with [`Resampler`].
//!
//! Decoding is behind the `audio` feature (`symphonia`), resampling behind `resample` (`rubato`),
//! which `audio` turns on too. Neither is on by default; the browser build takes `resample` alone,
//! for speech to text, as it reads no audio files.

use xn::Result;

/// Decode the first channel of an audio file to `f32`, returning the samples
/// and the file's own sample rate.
///
/// Format is detected from the stream, so anything `symphonia` supports works.
#[cfg(feature = "audio")]
pub fn decode_file(path: &std::path::Path) -> Result<(Vec<f32>, u32)> {
    let file = std::fs::File::open(path)
        .map_err(|e| xn::Error::msg(format!("cannot open {}: {e}", path.display())))?;
    decode(Box::new(file), &path.display().to_string())
}

/// [`decode_file`] for a file already in memory, such as an upload.
#[cfg(feature = "audio")]
pub fn decode_bytes(bytes: Vec<u8>) -> Result<(Vec<f32>, u32)> {
    decode(Box::new(std::io::Cursor::new(bytes)), "the audio")
}

/// Decode `source`, named `name` in errors.
#[cfg(feature = "audio")]
fn decode(
    source: Box<dyn symphonia::core::io::MediaSource>,
    name: &str,
) -> Result<(Vec<f32>, u32)> {
    use symphonia::core::audio::{AudioBufferRef, Signal};
    use symphonia::core::codecs::CODEC_TYPE_NULL;

    let path = name;
    let stream = symphonia::core::io::MediaSourceStream::new(source, Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &symphonia::core::probe::Hint::new(),
            stream,
            &Default::default(),
            &Default::default(),
        )
        .map_err(|e| xn::Error::msg(format!("cannot read {path}: {e}")))?;
    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| xn::Error::msg(format!("no audio track in {path}")))?;
    let track_id = track.id;
    if format.tracks().len() > 1 {
        let others: Vec<_> =
            format.tracks().iter().map(|t| t.id).filter(|id| *id != track_id).collect();
        tracing::info!(?path, chosen = track_id, ignored = ?others, "file has several tracks");
    }
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| xn::Error::msg(format!("{path} declares no sample rate")))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &Default::default())
        .map_err(|e| xn::Error::msg(format!("unsupported codec in {path}: {e}")))?;

    let mut pcm = Vec::new();
    loop {
        // Symphonia signals a clean end with an UnexpectedEof io error. Every
        // other failure -- a container corrupt halfway through, a read error on
        // a network mount -- would otherwise return Ok with a truncated prompt.
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => xn::bail!("cannot read {path}: {e}"),
        };
        while !format.metadata().is_latest() {
            format.metadata().pop();
        }
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder
            .decode(&packet)
            .map_err(|e| xn::Error::msg(format!("cannot decode {path}: {e}")))?;
        match decoded {
            AudioBufferRef::F32(buf) => pcm.extend(buf.chan(0)),
            AudioBufferRef::U8(b) => append(&mut pcm, b),
            AudioBufferRef::U16(b) => append(&mut pcm, b),
            AudioBufferRef::U24(b) => append(&mut pcm, b),
            AudioBufferRef::U32(b) => append(&mut pcm, b),
            AudioBufferRef::S8(b) => append(&mut pcm, b),
            AudioBufferRef::S16(b) => append(&mut pcm, b),
            AudioBufferRef::S24(b) => append(&mut pcm, b),
            AudioBufferRef::S32(b) => append(&mut pcm, b),
            AudioBufferRef::F64(b) => append(&mut pcm, b),
        }
    }
    if pcm.is_empty() {
        xn::bail!("{path} decoded to no samples")
    }
    Ok((pcm, sample_rate))
}

#[cfg(feature = "audio")]
fn append<T>(pcm: &mut Vec<f32>, buf: std::borrow::Cow<'_, symphonia::core::audio::AudioBuffer<T>>)
where
    T: symphonia::core::sample::Sample,
    f32: symphonia::core::conv::FromSample<T>,
{
    use symphonia::core::audio::Signal;
    use symphonia::core::conv::FromSample;
    pcm.extend(buf.chan(0).iter().map(|v| f32::from_sample(*v)))
}

/// Resample mono `f32` from `sr_in` to `sr_out`.
///
/// Takes the buffer by value so that matching rates — the common case for a
/// voice file already at the speaker codec's rate — hand it straight back
/// rather than copying it.
pub fn resample(pcm: Vec<f32>, sr_in: usize, sr_out: usize) -> Result<Vec<f32>> {
    use rubato::Resampler;

    if sr_in == sr_out {
        return Ok(pcm);
    }
    let mut out =
        Vec::with_capacity((pcm.len() as f64 * sr_out as f64 / sr_in as f64) as usize + 1024);
    let mut resampler =
        rubato::FftFixedInOut::<f32>::new(sr_in, sr_out, 1024, 1).map_err(xn::Error::wrap)?;
    let mut buf = resampler.output_buffer_allocate(true);

    let mut pos = 0;
    while pos + resampler.input_frames_next() < pcm.len() {
        let (used, made) = resampler
            .process_into_buffer(&[&pcm[pos..]], &mut buf, None)
            .map_err(xn::Error::wrap)?;
        pos += used;
        out.extend_from_slice(&buf[0][..made]);
    }
    if pos < pcm.len() {
        let (_, made) = resampler
            .process_partial_into_buffer(Some(&[&pcm[pos..]]), &mut buf, None)
            .map_err(xn::Error::wrap)?;
        out.extend_from_slice(&buf[0][..made]);
    }
    Ok(out)
}

/// A streaming resampler: audio in pieces of any length, out at the new rate as whole chunks
/// complete, the resampler's delay dropped so the output lines up with the input.
pub struct Resampler {
    from: usize,
    to: usize,
    chunk: usize,
    fft: rubato::FftFixedIn<f32>,
    /// Input waiting for a whole chunk.
    input: Vec<f32>,
    /// Output samples still to drop: the resampler's delay.
    skip: usize,
    pushed: u64,
    emitted: u64,
}

impl Resampler {
    /// From `from` to `to` Hz, in chunks of `chunk` input samples: the output comes a chunk at
    /// a time.
    pub fn new(from: usize, to: usize, chunk: usize) -> Result<Self> {
        use rubato::Resampler as _;
        let fft = rubato::FftFixedIn::<f32>::new(from, to, chunk, 1, 1).map_err(xn::Error::wrap)?;
        let skip = fft.output_delay();
        Ok(Self { from, to, chunk, fft, input: vec![], skip, pushed: 0, emitted: 0 })
    }

    /// The output of the whole chunks `pcm` completes.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        use rubato::Resampler as _;
        self.pushed += pcm.len() as u64;
        self.input.extend_from_slice(pcm);
        let mut out = vec![];
        while self.input.len() >= self.chunk {
            let chunk: Vec<f32> = self.input.drain(..self.chunk).collect();
            out.extend_from_slice(&self.fft.process(&[&chunk], None).map_err(xn::Error::wrap)?[0]);
        }
        let skip = self.skip.min(out.len());
        self.skip -= skip;
        let out = out.split_off(skip);
        self.emitted += out.len() as u64;
        Ok(out)
    }

    /// The rest of the output for everything pushed, then a fresh start: what follows lines up
    /// with the input from here.
    pub fn flush(&mut self) -> Result<Vec<f32>> {
        let expected = (self.pushed as u128 * self.to as u128 / self.from as u128) as u64;
        let mut out = vec![];
        let silence = vec![0f32; self.chunk];
        while self.emitted < expected {
            out.extend(self.push(&silence)?);
        }
        out.truncate(out.len() - (self.emitted - expected) as usize);
        *self = Self::new(self.from, self.to, self.chunk)?;
        Ok(out)
    }
}

/// Decode `path` to mono `f32` at `sample_rate` — [`decode_file`] then
/// [`resample`], which is what a voice prompt needs.
///
/// Pair with `voice_prompt_sample_rate`:
///
/// ```no_run
/// # fn main() -> ptts::Result<()> {
/// # let mut tts: ptts::synth::Synth = todo!();
/// let pcm = ptts::audio::load_mono_at("voice.wav".as_ref(), tts.voice_prompt_sample_rate())?;
/// tts.add_voice_from_pcm("mine", &pcm)?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "audio")]
pub fn load_mono_at(path: &std::path::Path, sample_rate: u32) -> Result<Vec<f32>> {
    let (pcm, file_rate) = decode_file(path)?;
    tracing::info!(?path, samples = pcm.len(), rate = file_rate, "decoded audio");
    resample(pcm, file_rate as usize, sample_rate as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "audio")]
    #[test]
    fn a_written_wav_decodes_to_the_same_samples() {
        let pcm: Vec<f32> =
            (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.8).chain([1.0, -1.0, 0.0]).collect();
        let path =
            std::env::temp_dir().join(format!("ptts-wav-round-trip-{}.wav", std::process::id()));
        crate::wav::write_wav_file(&path, &pcm, 24000).unwrap();
        let decoded = decode_file(&path);
        std::fs::remove_file(&path).unwrap();
        let (back, sample_rate) = decoded.unwrap();
        assert_eq!(sample_rate, 24000);
        assert_eq!(back.len(), pcm.len());
        // 16-bit samples, written scaled by 32767 and read back over 32768.
        for (i, (a, b)) in pcm.iter().zip(&back).enumerate() {
            assert!((a - b).abs() <= 2.0 / 32767.0, "sample {i}: wrote {a}, read {b}");
        }
    }

    #[test]
    fn resampling_to_the_same_rate_is_a_copy() {
        let pcm = vec![0.1, -0.2, 0.3];
        assert_eq!(resample(pcm.clone(), 24000, 24000).unwrap(), pcm);
    }

    #[test]
    fn resampling_scales_the_length() {
        // 2s at 16kHz to 24kHz should land near 2s again; the FFT resampler
        // works in blocks, so allow a block of slack.
        let pcm = vec![0f32; 32_000];
        let out = resample(pcm, 16_000, 24_000).unwrap();
        assert!(
            (out.len() as f64 - 48_000.0).abs() < 2048.0,
            "expected ~48000 samples, got {}",
            out.len()
        );
    }

    #[test]
    fn streamed_resampling_keeps_the_length_and_the_timing() {
        // 16 kHz in, in uneven pieces: a click at 0.25 s comes out at 0.25 s, 6000 samples at
        // 24 kHz, and the flush brings out exactly the rest.
        let mut pcm = vec![0f32; 16000];
        pcm[4000] = 1.0;
        let mut resampler = Resampler::new(16000, 24000, 160).unwrap();
        let mut out = resampler.push(&pcm[..10001]).unwrap();
        out.extend(resampler.push(&pcm[10001..]).unwrap());
        out.extend(resampler.flush().unwrap());
        assert_eq!(out.len(), 24000);
        let peak = out.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!((peak as i64 - 6000).abs() <= 2, "peak at {peak}");
    }

    #[cfg(feature = "audio")]
    #[test]
    fn bytes_decode_as_a_file_does() {
        let pcm: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let mut wav = vec![];
        crate::wav::write_header(&mut wav, 16000, 1, None).unwrap();
        crate::wav::write_samples(&mut wav, &pcm).unwrap();
        let (back, rate) = decode_bytes(wav).unwrap();
        assert_eq!((back.len(), rate), (pcm.len(), 16000));
        assert!(decode_bytes(b"not audio".to_vec()).unwrap_err().to_string().contains("the audio"));
    }

    #[cfg(feature = "audio")]
    #[test]
    fn a_missing_file_names_itself() {
        let err = decode_file("/nope/not-audio.wav".as_ref()).unwrap_err().to_string();
        assert!(err.contains("/nope/not-audio.wav"), "{err}");
    }
}
