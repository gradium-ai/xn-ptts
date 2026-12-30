# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2,<3", "onnx==1.24.0"]
# ///
"""Check the exported graphs and the runner's streaming loop against the graphon crate.

    uv run test_export.py --reference target/release/graphon --runner BUILD/graphon_onnx [EXPORT_DIR FILE.wav]

`--reference` is the crate's command and `--runner` the runner's, built on ONNX Runtime
(qnn/runner/tests). Both must write the same words at the same times. Without an export it makes a
small one with random weights, which goes several times round both attention caches. `--keep` saves
the bundle, the audio and the reference's words, for the Android library's test.
"""

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

CARD, PADDING, END_OF_PADDING = 64, 3, 0
CONFIG = {
    "sample_rate": 1000, "frame_rate": 12.5, "delay_steps": 2,
    "text": {"card": CARD, "padding_id": PADDING, "end_of_padding_id": END_OF_PADDING},
    "trunk": {"dim": 24, "num_heads": 2, "num_kv_heads": 2, "head_dim": 8, "num_layers": 2, "ffn_hidden": 40,
              "context": 11, "max_period": 10000.0, "norm_eps": 1e-5, "qk_norm_eps": 1e-6, "text_emb_low_rank": 6},
    # An odd attention window under two positions per step, and dilated residual convs.
    "gemimi": {"channels": 1, "dimension": 12, "n_filters": 4, "n_residual_layers": 2, "ratios": [5, 4, 2],
               "kernel_size": 7, "last_kernel_size": 3, "residual_kernel_size": 3, "dilation_base": 2, "compress": 2,
               "transformer_d_model": 16, "transformer_num_heads": 2, "transformer_num_layers": 2,
               "transformer_context": 9, "transformer_max_period": 10000.0, "transformer_dim_feedforward": 32,
               "latent_stack": 2, "latent_dim": 20},
}


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], bf16: bool):
    header, blobs, offset = {}, [], 0
    for name, t in tensors.items():
        t = t.astype(np.float32)
        blob = (t.view(np.uint32) >> 16).astype(np.uint16).tobytes() if bf16 else t.tobytes()
        header[name] = {"dtype": "BF16" if bf16 else "F32", "shape": list(t.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def small_export(out: Path):
    rng = np.random.default_rng(2)

    def rand(*shape, gain=1.0):  # unit variance out of a linear or a conv
        return rng.standard_normal(shape) * gain / math.sqrt(math.prod(shape[1:]) or 1)

    def norm(n):
        return rng.uniform(0.5, 1.5, n)

    g, t, enc = CONFIG["gemimi"], CONFIG["trunk"], {}

    def conv(index, inputs, outputs, kernel):
        enc[f"encoder.model.{index}.conv.weight"] = rand(outputs, inputs, kernel, gain=1.5)
        enc[f"encoder.model.{index}.conv.bias"] = rand(outputs) * 0.1

    width, index = g["n_filters"], 1
    conv(0, g["channels"], width, g["kernel_size"])
    for ratio in reversed(g["ratios"]):
        for _ in range(g["n_residual_layers"]):
            conv(f"{index}.block.1", width, width // g["compress"], g["residual_kernel_size"])
            conv(f"{index}.block.3", width // g["compress"], width, 1)
            index += 1
        conv(index + 1, width, 2 * width, 2 * ratio)
        width, index = 2 * width, index + 2
    conv(index + 1, width, g["dimension"], g["last_kernel_size"])
    d, ff = g["transformer_d_model"], g["transformer_dim_feedforward"]
    enc["encoder_transformer.input_proj.weight"] = rand(d, g["dimension"])
    for i in range(g["transformer_num_layers"]):
        p = f"encoder_transformer.transformer.layers.{i}."
        for n in ("norm1", "norm2"):
            enc[f"{p}{n}.weight"], enc[f"{p}{n}.bias"] = norm(d), rand(d) * 0.1
        enc[p + "self_attn.in_proj.weight"] = rand(3 * d, d, gain=2)
        enc[p + "self_attn.out_proj.weight"] = rand(d, d)
        enc[p + "linear1.weight"], enc[p + "linear2.weight"] = rand(ff, d), rand(d, ff)
        enc[p + "layer_scale_1.scale"], enc[p + "layer_scale_2.scale"] = norm(d), norm(d)
    enc["downsample.norm.weight"], enc["downsample.norm.bias"] = norm(2 * d), rand(2 * d) * 0.1
    enc["downsample.proj.weight"] = rand(g["latent_dim"], 2 * d)

    dim, rank, inner, ffn = t["dim"], t["text_emb_low_rank"], t["num_heads"] * t["head_dim"], t["ffn_hidden"]
    dec = {
        "text_emb.weight": rng.standard_normal((CARD + 1, rank)), "text_emb.low_rank.weight": rand(dim, rank),
        "self_wav.output_proj.weight": rand(dim, g["latent_dim"]),
        "self_wav.output_norm.weight": norm(dim) * 3, "self_wav.output_norm.bias": rand(dim) * 0.1,
        "initial_audio_embedding": rand(dim, gain=10), "condition_sum": rand(dim),
        "out_norm.alpha": norm((1, 1, dim)), "text_linear.weight": rand(CARD, dim),
    }
    dec["text_linear.weight"][PADDING] *= 5  # some padding, to end words
    for i in range(t["num_layers"]):
        p = f"transformer.layers.{i}."
        dec[p + "norm1.alpha"], dec[p + "norm2.alpha"] = norm((1, 1, dim)), norm((1, 1, dim))
        dec[p + "self_attn.q_norm.alpha"], dec[p + "self_attn.k_norm.alpha"] = (norm((1, 1, 1, t["head_dim"])) for _ in "qk")
        dec[p + "self_attn.in_proj.weight"] = rand(3 * inner, dim)
        dec[p + "self_attn.out_proj.weight"] = rand(dim, inner)
        dec[p + "gating.linear_in.weight"], dec[p + "gating.linear_out.weight"] = rand(2 * ffn, dim), rand(dim, ffn)
    (out / "config.json").write_text(json.dumps(CONFIG))
    write_safetensors(out / "gemimi.safetensors", enc, bf16=False)
    write_safetensors(out / "model.safetensors", dec, bf16=True)
    kinds = {PADDING: "control", END_OF_PADDING: "control", 5: "byte"}
    pieces = [{"piece": "<0x2A>" if i == 5 else f"\u2581w{i}", "kind": kinds.get(i, "normal")} for i in range(CARD)]
    (out / "tokenizer.json").write_text(json.dumps({"pieces": pieces}))


def small_audio(path: Path, seconds: float):
    rate = CONFIG["sample_rate"]
    n = np.arange(int(rate * seconds))
    noise = np.random.default_rng(1).standard_normal(len(n))
    pcm = np.sin(n * 0.05 * (1 + np.sin(n / 1500))) * 0.4 + noise * 0.15 * (np.sin(n / 700) > 0)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--runner", required=True, type=Path)
    ap.add_argument("--keep", type=Path, help="a new folder")
    ap.add_argument("export", nargs="?", type=Path)
    ap.add_argument("wav", nargs="?", type=Path)
    args = ap.parse_args()
    if args.export and not args.wav:
        ap.error("an export needs a WAV file, mono 16-bit at the model's rate")

    def words(*command) -> list[str]:
        out = subprocess.run([str(c) for c in command], check=True, stdout=subprocess.PIPE, text=True).stdout
        return out.splitlines()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        export, wav = args.export, args.wav
        if not export:
            export, wav = tmp / "export", tmp / "audio.wav"
            export.mkdir()
            small_export(export)
            small_audio(wav, 6.03)
        exporter = [sys.executable, Path(__file__).with_name("export.py"), export]
        words(*exporter, tmp / "bundle")
        if not args.export:
            words(*exporter, tmp / "again")
            for f in sorted((tmp / "bundle").iterdir()):
                assert f.read_bytes() == (tmp / "again" / f.name).read_bytes(), f"{f.name} is not reproducible"
        expected = words(args.reference, "--model", export, "--words", wav)
        got = words(args.runner, "--bundle", tmp / "bundle", "--words", wav)
        if args.keep:
            shutil.copytree(tmp / "bundle", args.keep / "bundle")
            shutil.copy(wav, args.keep / "audio.wav")
            (args.keep / "words.txt").write_text("".join(f"{w}\n" for w in expected))
    for a, b in zip(expected, got):
        assert a == b, f"expected {a!r}, got {b!r}"
    assert len(expected) == len(got), f"expected {len(expected)} words, got {len(got)}"
    assert len({w.split("\t")[-1] for w in expected}) >= 10, f"too few different words to tell: {expected}"
    print(f"{len(got)} words, the same as the reference")


if __name__ == "__main__":
    main()
