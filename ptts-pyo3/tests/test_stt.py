"""Tests for speech to text in the `ptts` wheel.

As in `test_ptts.py`, what runs by default needs no weights. The tests marked `checkpoint`
load the export named by `PTTS_TEST_STT_MODEL`, a local folder or an `hf://` repo.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import ptts


# --- errors ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "exc", "needle"),
    [
        # The same classes as `TTS`: a bad argument is a `ValueError`, an export that is not
        # there a `LookupError`.
        ({"model": "./missing", "quant": "q4k"}, ValueError, "q4k"),
        ({"model": "./missing", "device": "tpu"}, ValueError, "tpu"),
        ({"model": "hf://owner"}, ValueError, "hf://owner"),
        ({"model": "/definitely/not/an/export"}, LookupError, "/definitely/not/an/export"),
        ({"model": "owner/name"}, LookupError, "hf://owner/name"),
    ],
)
def test_a_bad_argument_raises_its_class_and_names_itself(kwargs, exc, needle):
    with pytest.raises(exc) as e:
        ptts.STT(**kwargs)
    assert needle in str(e.value)


def test_a_model_has_to_be_named():
    # No released export is the default yet.
    with pytest.raises(TypeError):
        ptts.STT()


@pytest.mark.parametrize("name", ["CUDA", "Metal", "Vulkan"])
def test_a_gpu_is_refused_before_anything_is_downloaded(name):
    device = name.lower()
    if device in ptts.available_devices():
        with pytest.raises(NotImplementedError, match="f32"):
            ptts.STT("hf://owner/name", device=device, quant="q8_0")
    else:
        with pytest.raises(NotImplementedError, match=name):
            ptts.STT("hf://owner/name", device=device)


# --- needs an export -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stt() -> ptts.STT:
    model = os.environ.get("PTTS_TEST_STT_MODEL")
    if not model:
        pytest.skip("set PTTS_TEST_STT_MODEL for speech-to-text tests")
    return ptts.STT(model, device="cpu", quant="q8_0")


@pytest.mark.checkpoint
def test_the_model_describes_itself(stt):
    assert stt.sample_rate > 0
    assert (stt.device, stt.quant) == ("cpu", "q8_0")
    assert stt.delay > 0
    assert all(isinstance(lang, str) for lang in stt.languages)
    assert stt.inactivity_windows == sorted(stt.inactivity_windows)
    assert "q8_0" in repr(stt)


@pytest.mark.checkpoint
def test_silence_has_no_words(stt):
    silence = np.zeros(stt.sample_rate * 2, dtype=np.float32)
    assert stt.transcribe(silence) == ""
    session = stt.session()
    assert session.sample_rate == stt.sample_rate
    assert session.inactivity == []
    assert session.push(silence) == [] and session.flush() == []
    # One pair per window, once a step has run.
    assert [window for window, _ in session.inactivity] == stt.inactivity_windows
    assert all(0.0 <= p <= 1.0 for _, p in session.inactivity)


@pytest.mark.checkpoint
def test_audio_that_is_not_float32_mono_is_refused(stt, tmp_path):
    with pytest.raises(TypeError, match="float32"):
        stt.transcribe(np.zeros(100, dtype=np.float64))
    with pytest.raises(TypeError):
        stt.session().push(np.zeros((2, 100), dtype=np.float32))
    with pytest.raises(FileNotFoundError):
        stt.transcribe(tmp_path / "missing.wav")
    with pytest.raises(ValueError, match="sample_rate"):
        stt.transcribe(tmp_path / "missing.wav", sample_rate=16000)
    with pytest.raises(ValueError, match="sample_rate"):
        stt.session(sample_rate=0)


@pytest.mark.checkpoint
def test_speech_comes_back_as_its_text(stt, tmp_path):
    # Phonon speaks, Graphon reads it back: from an array, from a file, and live in pieces at
    # another rate.
    model = os.environ.get("PTTS_TEST_MODEL")
    if not model:
        pytest.skip("set PTTS_TEST_MODEL as well: the speech comes from Phonon")
    tts = ptts.TTS(model, lang="en", device="cpu", quant="q8")
    pcm = tts.synth("The weather is lovely today.")

    def letters(text: str) -> str:
        return "".join(c for c in text.lower() if c.isalpha() or c == " ")

    heard = stt.transcribe(pcm, sample_rate=tts.sample_rate)
    assert "weather" in letters(heard) and "today" in letters(heard), heard

    tts.save(tmp_path / "speech.wav", "The weather is lovely today.")
    assert letters(stt.transcribe(tmp_path / "speech.wav")) == letters(heard)

    # Each sample twice is the same speech at twice the rate, which neither model reads.
    rate, high = tts.sample_rate * 2, np.repeat(pcm, 2)
    assert rate != stt.sample_rate
    session = stt.session(sample_rate=rate)
    words = []
    for start in range(0, len(high), 4321):
        words += session.push(high[start : start + 4321])
    words += session.flush()
    assert all(0.0 <= w.start <= w.end <= len(high) / rate + 0.1 for w in words), words
    assert [w.start for w in words] == sorted(w.start for w in words)
    assert "weather" in letters(" ".join(w.text for w in words)), words
