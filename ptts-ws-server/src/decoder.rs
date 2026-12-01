//! Decoding the audio `/speech/asr` receives, the input side of what `crate::encoder` is for
//! `/speech/tts`: the same formats, read into float samples at the protocol's 24 kHz.
//!
//! `pcm` is s16le mono at 24 kHz and `pcm_<rate>` at that rate, `ulaw_8000` and `alaw_8000` are
//! G.711 at 8 kHz, `wav` is a WAV stream, header first (16-bit or float samples, any rate, the
//! channels averaged), and `opus` an Ogg Opus stream. Audio at another rate is resampled.

use crate::encoder::{Format, PcmFormat};
use anyhow::Result;

/// The rate of the audio the session runs on, whatever the client sends.
pub const SAMPLE_RATE: usize = 24000;

pub struct Decoder {
    kind: Kind,
    resample: Option<Resample>,
}

enum Kind {
    Pcm {
        format: PcmFormat,
        /// The first byte of a sample split across messages.
        odd_byte: Option<u8>,
    },
    Wav(Wav),
    OggOpus(Box<kaudio::ogg_opus::Decoder>),
}

impl Decoder {
    pub fn new(format: Format) -> Result<Self> {
        let (kind, rate) = match format {
            Format::Pcm { sample_rate, format } => {
                (Kind::Pcm { format, odd_byte: None }, sample_rate.unwrap_or(SAMPLE_RATE))
            }
            Format::Wav => (Kind::Wav(Wav::Header(vec![])), SAMPLE_RATE),
            // Opus decodes at any of its rates, 24 kHz among them.
            Format::OggOpus => {
                let decoder = kaudio::ogg_opus::Decoder::new(SAMPLE_RATE, 1)?;
                (Kind::OggOpus(Box::new(decoder)), SAMPLE_RATE)
            }
        };
        let resample = Resample::to_session(rate)?;
        Ok(Self { kind, resample })
    }

    /// The samples `bytes` complete, at [`SAMPLE_RATE`].
    pub fn decode(&mut self, bytes: &[u8]) -> Result<Vec<f32>> {
        let pcm = match &mut self.kind {
            Kind::Pcm { format: PcmFormat::Raw, odd_byte } => s16le(odd_byte, bytes),
            Kind::Pcm { format: PcmFormat::Ulaw, .. } => bytes.iter().map(|&b| ulaw(b)).collect(),
            Kind::Pcm { format: PcmFormat::Alaw, .. } => bytes.iter().map(|&b| alaw(b)).collect(),
            Kind::OggOpus(decoder) => {
                decoder.decode(bytes)?.map(|pcm| pcm.to_vec()).unwrap_or_default()
            }
            Kind::Wav(wav) => {
                let (pcm, rate) = wav.decode(bytes)?;
                if let Some(rate) = rate {
                    self.resample = Resample::to_session(rate)?;
                }
                pcm
            }
        };
        match &mut self.resample {
            None => Ok(pcm),
            Some(resample) => resample.push(&pcm),
        }
    }

    /// What the resampler still holds of the audio decoded so far: for a flush, which must run
    /// all of it.
    pub fn flush(&mut self) -> Result<Vec<f32>> {
        match &mut self.resample {
            None => Ok(vec![]),
            Some(resample) => resample.flush(),
        }
    }
}

/// Append s16le bytes as samples, carrying an odd trailing byte to the next message.
fn s16le(odd_byte: &mut Option<u8>, mut bytes: &[u8]) -> Vec<f32> {
    let mut pcm = Vec::with_capacity(bytes.len() / 2 + 1);
    if let Some(lo) = odd_byte.take() {
        let Some((&hi, rest)) = bytes.split_first() else {
            *odd_byte = Some(lo);
            return pcm;
        };
        pcm.push(i16::from_le_bytes([lo, hi]) as f32 / 32768.0);
        bytes = rest;
    }
    let (samples, rest) = bytes.as_chunks::<2>();
    pcm.extend(samples.iter().map(|&b| i16::from_le_bytes(b) as f32 / 32768.0));
    if let [last] = rest {
        *odd_byte = Some(*last);
    }
    pcm
}

/// G.711 μ-law.
fn ulaw(byte: u8) -> f32 {
    let b = !byte;
    let magnitude = ((((b & 0x0F) as i32) << 3) + 0x84) << ((b >> 4) & 0x07);
    let sample = if b & 0x80 != 0 { 0x84 - magnitude } else { magnitude - 0x84 };
    sample as f32 / 32768.0
}

/// G.711 A-law.
fn alaw(byte: u8) -> f32 {
    let b = byte ^ 0x55;
    let mantissa = ((b & 0x0F) as i32) << 4;
    let exponent = ((b >> 4) & 0x07) as i32;
    let magnitude = match exponent {
        0 => mantissa + 8,
        e => (mantissa + 0x108) << (e - 1),
    };
    let sample = if b & 0x80 != 0 { magnitude } else { -magnitude };
    sample as f32 / 32768.0
}

/// A WAV stream: its header, then its samples as they come.
enum Wav {
    /// The bytes before the `data` chunk, kept until they hold it.
    Header(Vec<u8>),
    Data {
        float: bool,
        channels: usize,
        /// The bytes of a sample frame split across messages.
        carry: Vec<u8>,
    },
}

impl Wav {
    /// The samples `bytes` complete, and the stream's rate once its header is read.
    fn decode(&mut self, bytes: &[u8]) -> Result<(Vec<f32>, Option<usize>)> {
        match self {
            Self::Header(header) => {
                header.extend_from_slice(bytes);
                let Some((float, channels, rate, start)) = parse_header(header)? else {
                    return Ok((vec![], None));
                };
                let data = header.split_off(start);
                *self = Self::Data { float, channels, carry: vec![] };
                let (pcm, _) = self.decode(&data)?;
                Ok((pcm, Some(rate)))
            }
            Self::Data { float, channels, carry } => {
                carry.extend_from_slice(bytes);
                let width = if *float { 4 } else { 2 };
                let frame = width * *channels;
                let whole = carry.len() / frame * frame;
                let pcm = carry[..whole]
                    .chunks_exact(frame)
                    .map(|f| {
                        let sum: f32 = f
                            .chunks_exact(width)
                            .map(|s| match s {
                                [a, b] => i16::from_le_bytes([*a, *b]) as f32 / 32768.0,
                                [a, b, c, d] => f32::from_le_bytes([*a, *b, *c, *d]),
                                _ => unreachable!(),
                            })
                            .sum();
                        sum / *channels as f32
                    })
                    .collect();
                carry.drain(..whole);
                Ok((pcm, None))
            }
        }
    }
}

/// `(float, channels, rate, where the samples start)` once `header` holds the `fmt ` chunk and
/// the start of the `data` chunk; `None` while it does not yet.
fn parse_header(header: &[u8]) -> Result<Option<(bool, usize, usize, usize)>> {
    if header.len() < 12 {
        return Ok(None);
    }
    anyhow::ensure!(&header[..4] == b"RIFF" && &header[8..12] == b"WAVE", "not a WAV stream");
    let u16_at = |i: usize| u16::from_le_bytes([header[i], header[i + 1]]);
    let u32_at =
        |i: usize| u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]);
    let mut fmt = None;
    let mut pos = 12;
    while pos + 8 <= header.len() {
        let (id, size) = (&header[pos..pos + 4], u32_at(pos + 4) as usize);
        let body = pos + 8;
        if id == b"data" {
            let Some((float, channels, rate)) = fmt else {
                anyhow::bail!("the WAV stream's data comes before its format")
            };
            return Ok(Some((float, channels, rate, body)));
        }
        if header.len() < body + size {
            return Ok(None);
        }
        if id == b"fmt " {
            anyhow::ensure!(size >= 16, "a WAV format chunk of {size} bytes");
            let (tag, channels, rate, bits) =
                (u16_at(body), u16_at(body + 2), u32_at(body + 4), u16_at(body + 14));
            // WAVE_FORMAT_EXTENSIBLE names the format in the first two bytes of its GUID.
            let tag = if tag == 0xFFFE && size >= 26 { u16_at(body + 24) } else { tag };
            let float = match (tag, bits) {
                (1, 16) => false,
                (3, 32) => true,
                _ => anyhow::bail!(
                    "WAV of format {tag} with {bits}-bit samples; send 16-bit PCM or 32-bit float"
                ),
            };
            anyhow::ensure!(channels > 0 && rate > 0, "a WAV of {channels} channels at {rate} Hz");
            fmt = Some((float, channels as usize, rate as usize));
        }
        // Chunks are padded to an even length.
        pos = body + size + size % 2;
    }
    Ok(None)
}

/// A streaming resampler: audio in any lengths, out at the new rate, its delay dropped so the
/// output lines up with the input.
pub struct Resample {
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

impl Resample {
    pub fn new(from: usize, to: usize, chunk: usize) -> Result<Self> {
        use rubato::Resampler as _;
        let fft = rubato::FftFixedIn::<f32>::new(from, to, chunk, 1, 1)?;
        let skip = fft.output_delay();
        Ok(Self { from, to, chunk, fft, input: vec![], skip, pushed: 0, emitted: 0 })
    }

    /// To the session's rate from `rate`, in 10 ms chunks; `None` when it is the session's.
    fn to_session(rate: usize) -> Result<Option<Self>> {
        if rate == SAMPLE_RATE {
            return Ok(None);
        }
        Ok(Some(Self::new(rate, SAMPLE_RATE, rate.div_ceil(100))?))
    }

    /// The output of the whole chunks `pcm` completes.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        use rubato::Resampler as _;
        self.pushed += pcm.len() as u64;
        self.input.extend_from_slice(pcm);
        let mut out = vec![];
        while self.input.len() >= self.chunk {
            let chunk: Vec<f32> = self.input.drain(..self.chunk).collect();
            out.extend_from_slice(&self.fft.process(&[&chunk], None)?[0]);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_all(format: &str, messages: &[&[u8]]) -> Vec<f32> {
        let mut decoder = Decoder::new(format.parse().unwrap()).unwrap();
        let mut pcm: Vec<f32> = messages.iter().flat_map(|m| decoder.decode(m).unwrap()).collect();
        pcm.extend(decoder.flush().unwrap());
        pcm
    }

    #[test]
    fn pcm_samples_split_across_messages() {
        let bytes: Vec<u8> =
            [0i16, 16384, -16384, 32767].iter().flat_map(|s| s.to_le_bytes()).collect();
        let pcm = decode_all("pcm", &[&bytes[..3], &bytes[3..5], &bytes[5..]]);
        assert_eq!(pcm, [0.0, 0.5, -0.5, 32767.0 / 32768.0]);
    }

    #[test]
    fn g711_reads_back_what_the_encoder_writes() {
        type Law = fn(u8) -> f32;
        for (format, law) in [("ulaw_8000", ulaw as Law), ("alaw_8000", alaw as Law)] {
            let samples: Vec<f32> = (0..800).map(|i| 0.5 * (i as f32 * 0.05).sin()).collect();
            let mut encoder =
                crate::encoder::Encoder::new(format.parse().unwrap(), 800, 8000).unwrap();
            let bytes = encoder.encode(&samples).unwrap().data;
            let decoded: Vec<f32> = bytes.iter().map(|&b| law(b)).collect();
            let worst =
                samples.iter().zip(&decoded).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 0.02, "{format}: {worst}");
            // Resampled to the session's 24 kHz.
            assert_eq!(decode_all(format, &[&bytes]).len(), 2400, "{format}");
        }
    }

    #[test]
    fn a_wav_stream_is_read_from_its_header_on() {
        let samples: Vec<f32> = (0..2400).map(|i| 0.25 * (i as f32 * 0.01).sin()).collect();
        let mut wav = vec![];
        ptts::wav::write_header(&mut wav, 24000, 1, None).unwrap();
        ptts::wav::write_samples(&mut wav, &samples).unwrap();
        // Byte by byte through the header, then the rest at once.
        let mut decoder = Decoder::new(Format::Wav).unwrap();
        let mut pcm = vec![];
        for b in &wav[..60] {
            pcm.extend(decoder.decode(std::slice::from_ref(b)).unwrap());
        }
        pcm.extend(decoder.decode(&wav[60..]).unwrap());
        assert_eq!(pcm.len(), samples.len());
        let worst = samples.iter().zip(&pcm).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-4, "{worst}");
        assert!(Decoder::new(Format::Wav).unwrap().decode(b"RIFX\0\0\0\0WAVE").is_err());
    }

    #[test]
    fn resampled_audio_keeps_its_length_and_timing() {
        // 16 kHz in: a click at 0.25 s should come out at 0.25 s, 6000 samples at 24 kHz.
        let mut pcm = vec![0f32; 16000];
        pcm[4000] = 1.0;
        let bytes: Vec<u8> =
            pcm.iter().flat_map(|&s| ((s * 32767.0) as i16).to_le_bytes()).collect();
        let out = decode_all("pcm_16000", &[&bytes[..10001], &bytes[10001..]]);
        assert_eq!(out.len(), 24000);
        let peak = out.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!((peak as i64 - 6000).abs() <= 2, "peak at {peak}");
    }
}
