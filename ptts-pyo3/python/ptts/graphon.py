"""`graphon` -- transcribe from the command line.

    graphon --model /path/to/export speech.wav
    arecord -q -f S16_LE -r 16000 -c 1 -t raw | graphon --model /path/to/export -

The options and the output are those of the native `graphon` command, over `STT`.
"""

from __future__ import annotations

import argparse
import errno
import os
import sys

import numpy as np

from . import STT, STTSession, Word, __version__, get_num_threads, set_num_threads

# As in the native command: one stream gains nothing from more threads, and the probability of
# silence past which the speaker on standard input has finished a turn.
DEFAULT_THREADS = 4
END_OF_TURN = 0.5


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ptts.graphon" if sys.argv[0].endswith("graphon.py") else "graphon",
        description="Transcribe speech with Graphon.",
    )
    p.add_argument(
        "inputs",
        nargs="+",
        metavar="FILE",
        help="audio files to transcribe, or - alone for raw audio on standard input, transcribed"
        " as it arrives: 16-bit little-endian mono samples at --rate",
    )
    p.add_argument(
        "--model",
        required=True,
        help="a Graphon or Graphlet export: a local folder, or a Hugging Face repo as"
        " hf://owner/name or hf://owner/name@revision, downloaded and cached on first use",
    )
    p.add_argument(
        "--quant", default="f32", choices=["f32", "q8_0", "q8"], help="weight format (default: f32)"
    )
    p.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"], help="default: auto"
    )
    p.add_argument(
        "--threads", type=int, help=f"CPU threads for tensor ops (default: {DEFAULT_THREADS} at most)"
    )
    p.add_argument(
        "--words",
        action="store_true",
        help="print each word on its own line, after its start and end in seconds, tab-separated",
    )
    p.add_argument(
        "--rate",
        type=int,
        default=16000,
        help="sample rate of the raw audio on standard input, in Hz (default: 16000)",
    )
    p.add_argument("--version", action="version", version=f"graphon {__version__}")
    return p


def _write(text: str) -> None:
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError as e:
        # The reader has gone, as in `graphon ... | head`: nothing left to do. Windows says
        # EINVAL for it.
        if e.errno != errno.EPIPE and not (sys.platform == "win32" and e.errno == errno.EINVAL):
            raise
        # Python flushes standard output once more on its way out, which would fail again.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(0) from None


def _timed(word: Word) -> str:
    return f"{word.start:.2f}\t{word.end:.2f}\t{word.text}\n"


def _listen(session: STTSession, rate: int, timed: bool) -> None:
    """Transcribe standard input as it arrives, until it ends, with a line per turn."""
    in_turn = False

    def show(words: list[Word], end_turn: bool = False) -> None:
        nonlocal in_turn
        for word in words:
            _write(_timed(word) if timed else f"{' ' if in_turn else ''}{word.text}")
            in_turn = True
        if end_turn:
            if in_turn and not timed:
                _write("\n")
            in_turn = False

    odd = b""
    # The binary stream, which Windows does not translate. `read1` returns what has arrived, a
    # tenth of a second at most, where `read` would wait for all of it.
    while data := sys.stdin.buffer.read1(-(-rate // 10) * 2):
        data = odd + data
        whole = len(data) // 2 * 2
        data, odd = data[:whole], data[whole:]
        show(session.push(np.frombuffer(data, "<i2").astype(np.float32) / 32768))
        # The longest window comes last.
        if in_turn and session.inactivity and session.inactivity[-1][1] > END_OF_TURN:
            show(session.flush(), end_turn=True)
    show(session.flush(), end_turn=True)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    # Intermixed, so that options can stand between files.
    args = parser.parse_intermixed_args(argv)
    if "-" in args.inputs and len(args.inputs) > 1:
        parser.error("- reads standard input, alone")
    if args.rate <= 0:
        parser.error("--rate must be positive")
    if args.threads is not None and args.threads < 0:
        parser.error("--threads must not be negative")

    # UTF-8 with bare newlines everywhere, as the native command writes: a pipe on Windows would
    # otherwise get the ANSI code page, which most languages do not fit in.
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]
    try:
        for path in args.inputs:
            if path != "-" and not os.path.isfile(path):
                raise FileNotFoundError(f"no audio file at {path}")
        threads = args.threads
        # xn reads the configured count or available CPUs without starting the thread pool.
        set_num_threads(min(DEFAULT_THREADS, get_num_threads()) if threads is None else threads)
        stt = STT(args.model, device=args.device, quant=args.quant)
        if args.inputs == ["-"]:
            _listen(stt.session(sample_rate=args.rate), args.rate, args.words)
            return 0
        for path in args.inputs:
            words = stt.transcribe_words(path)
            name = f"{path}\t" if len(args.inputs) > 1 else ""
            if args.words:
                _write("".join(name + _timed(word) for word in words))
            else:
                _write(f"{name}{' '.join(word.text for word in words)}\n")
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 -- a CLI reports, it does not re-raise
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
