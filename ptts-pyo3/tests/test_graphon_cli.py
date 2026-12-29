"""Tests for the `graphon` command in the `ptts` wheel, run as processes with real pipes.

A fake `STT` stands in for the weights, except in the test marked `checkpoint`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import wave

import numpy as np
import pytest

import ptts

# Hears a word per push, named after its samples, and the end of a turn in a negative sample.
FAKE = """
import sys
from types import SimpleNamespace
from ptts import graphon

def word(text, start=0.0):
    return SimpleNamespace(text=text, start=start, end=start + 0.5)

class Session:
    inactivity = []
    def __init__(self, sample_rate):
        self.heard = []
    def push(self, pcm):
        self.heard += [round(x * 32768) for x in pcm.tolist()]
        self.inactivity = [(0.5, 0.0), (3.0, float(min(self.heard, default=0) < 0))]
        return [word("héard")] if len(pcm) else []
    def flush(self):
        heard, self.heard = self.heard, []
        return [word(",".join(map(str, heard)), 1.0)] if heard else []

class STT:
    def __init__(self, model, device, quant):
        print(model, device, quant, file=sys.stderr)
    def session(self, *, sample_rate):
        return Session(sample_rate)
    def transcribe_words(self, path):
        return [word("héllo"), word("world", 1.0)]

graphon.STT = STT
sys.exit(graphon.main())
"""


def script() -> str:
    path = shutil.which("graphon", path=sysconfig.get_path("scripts"))
    assert path, "the wheel installed no `graphon` command"
    return path


def run(command: list[str], stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(command, input=stdin, capture_output=True, timeout=120)


def fake(*args: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    return run([sys.executable, "-c", FAKE, "--model", "m", *args], stdin)


def test_the_command_is_installed():
    for command in ([script()], [sys.executable, "-m", "ptts.graphon"]):
        version = run([*command, "--version"])
        assert version.returncode == 0
        assert version.stdout.decode().split() == ["graphon", ptts.__version__]
        assert b"--words" in run([*command, "--help"]).stdout


@pytest.mark.parametrize(
    ("args", "code", "needle"),
    [
        (["a.wav"], 2, "--model"),
        (["--model", "m"], 2, "FILE"),
        (["--model", "m", "-", "a.wav"], 2, "alone"),
        (["--model", "m", "-", "--rate", "0"], 2, "--rate"),
        (["--model", "m", "-", "--threads", "-1"], 2, "--threads must not be negative"),
        (["--model", "m", "-", "--quant", "q4k"], 2, "q4k"),
        (["--model", "m", "-", "--device", "metal"], 2, "metal"),
        (["--model", "m", "missing.wav"], 1, "no audio file at missing.wav"),
        (["--model", "owner/name", "-"], 1, "hf://owner/name"),
    ],
)
def test_a_bad_command_line_says_what_is_wrong(args, code, needle):
    done = run([script(), *args])
    assert (done.returncode, done.stdout) == (code, b"")
    assert needle in done.stderr.decode() and "Traceback" not in done.stderr.decode()


def test_files_print_as_the_native_command_does(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    for path in (a, b):
        open(path, "wb").close()
    # Bytes, so the encoding and the newlines count, on Windows most of all.
    one = fake(a, "--quant", "q8_0", "--device", "cpu")
    assert (one.returncode, one.stdout) == (0, "héllo world\n".encode())
    assert one.stderr.split() == [b"m", b"cpu", b"q8_0"]
    assert fake("--words", a).stdout == "0.00\t0.50\théllo\n1.00\t1.50\tworld\n".encode()
    assert fake(a, "--quant", "q8", b).stdout == f"{a}\théllo world\n{b}\théllo world\n".encode()


def test_standard_input_is_transcribed_as_it_arrives():
    command = [sys.executable, "-c", FAKE, "--model", "m", "-"]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    # Bytes text mode would change, and samples split between two writes. Each answer comes
    # while the input is still open.
    process.stdin.write(b"\x0d\x0a\x1a")
    first = "héard".encode()
    assert process.stdout.read(len(first)) == first
    process.stdin.write(b"\x00\xff\xff")
    turn = f" héard {0x0A0D},{0x1A},-1\n".encode()
    heard = b""
    while len(heard) < len(turn) and (piece := process.stdout.read(len(turn) - len(heard))):
        heard += piece
    assert heard == turn
    rest, _ = process.communicate(b"\x02\x00", timeout=120)
    assert (process.returncode, rest) == (0, "héard 2\n".encode())


def test_standard_input_with_times_and_without_audio():
    timed = fake("--words", "-", stdin=b"\x02\x00")
    assert timed.stdout == "0.00\t0.50\théard\n1.00\t1.50\t2\n".encode()
    silent = fake("-")
    assert (silent.returncode, silent.stdout) == (0, b"")


def test_a_reader_that_leaves_is_not_an_error():
    command = [sys.executable, "-c", FAKE, "--model", "m", "-"]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    process = subprocess.Popen(command, **pipes)
    process.stdout.close()
    process.stdin.write(b"\x02\x00")
    process.stdin.close()
    stderr = process.stderr.read()
    process.stderr.close()
    assert (process.wait(timeout=120), stderr.split()) == (0, [b"m", b"auto", b"f32"])


@pytest.mark.checkpoint
def test_silence_from_a_file_and_from_standard_input(tmp_path):
    model = os.environ.get("PTTS_TEST_STT_MODEL")
    if not model:
        pytest.skip("set PTTS_TEST_STT_MODEL for speech-to-text tests")
    pcm = np.zeros(32000, dtype="<i2").tobytes()
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(pcm)
    command = [script(), "--model", model, "--quant", "q8_0", "--device", "cpu"]
    from_file, live = run([*command, str(path)]), run([*command, "-"], pcm)
    assert (from_file.returncode, from_file.stdout) == (0, b"\n"), from_file.stderr
    assert (live.returncode, live.stdout) == (0, b""), live.stderr
