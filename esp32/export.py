"""A Phonon checkpoint as the blob the ESP32-P4 port reads: python3 export.py MODEL_DIR OUT.bin

MODEL_DIR holds config.json, model.safetensors and default-voice.safetensors; the shapes must be the
ones phonon.c is written for (checked below). Needs numpy.

Linears and convs are stored as int8 with one scale per output channel, packed for the ESP32-P4
kernel: blocks of 16 outputs, each block k x 16 bytes. Everything small stays f32. Constant parts
are precomputed here: the summed conditioners (frame bias), the LSD time embedding, the BOS input,
the voice prompt, and the latent -> 200 Hz path (quantizer output_proj, depthwise upsample and the
decoder transformer's input_proj) folded into one transposed conv.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np


def read_st(path):
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        buf = raw[base + a : base + b]
        if v["dtype"] == "BF16":
            x = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F32":
            x = np.frombuffer(buf, np.float32)
        else:
            raise ValueError(v["dtype"])
        out[k] = x.reshape(v["shape"]).astype(np.float64)
    return out


T_F32, T_Q8, T_Q8ROWS = 0, 1, 2
# the SEANet convs whose inputs run at 16 bits (two int8 planes) on the board; the others take int8
A16 = ("sea.r0", "sea.t1", "sea.r1", "sea.t2", "sea.r2", "sea.out")
# what phonon.c is written for
SHAPES = {
    "flow_lm": {"d_model": 256, "num_heads": 4, "num_layers": 6, "dim_feedforward": 1024, "ldim": 32, "flow_dim": 256, "flow_depth": 5},
    "mimi": {"transformer_d_model": 128, "transformer_num_heads": 2, "transformer_num_layers": 12, "transformer_dim_feedforward": 384,
             "transformer_context": 250, "ratios": [6, 5, 4], "n_filters": 32, "decoder_dimension": 128, "kernel_size": 3,
             "last_kernel_size": 3, "residual_kernel_size": 3, "n_residual_layers": 1, "quantizer_dimension": 32},
}


class Blob:
    def __init__(self):
        self.entries, self.data = [], bytearray()

    def _put(self, arr, dtype):
        while len(self.data) % 128:
            self.data.append(0)
        off = len(self.data)
        self.data += np.ascontiguousarray(arr, dtype=dtype).tobytes()
        self.data += bytes(64)  # kernels may read a little past the end
        return off

    def f(self, name, x):
        x = np.asarray(x, np.float64)
        self.entries.append((name, T_F32, x.size, 1, self._put(x, np.float32), 0, 0))

    def lin(self, name, w, b=None):
        """w [n][k] (out, in); bias [n] or None."""
        n, k = w.shape
        boff = self._put(b, np.float32) if b is not None else 0xFFFFFFFF
        kp = k if k % 32 == 0 or k == 16 else (k + 31) // 32 * 32
        np_ = (n + 15) // 16 * 16
        s = np.abs(w).max(1) / 127.0
        s[s == 0] = 1.0
        q = np.zeros((np_, kp), np.int8)
        q[:n, :k] = np.clip(np.round(w / s[:, None]), -127, 127)
        packed = q.reshape(np_ // 16, 16, kp).transpose(0, 2, 1)  # [nb][kp][16]
        sp = np.ones(np_)
        sp[:n] = s
        soff = self._put(sp, np.float32)
        a16 = any(sub in name for sub in A16)
        self.entries.append((name, T_Q8, kp | (a16 << 15) | (k << 16), n, self._put(packed, np.int8), soff, boff))

    def rows(self, name, w):
        """A table read one row at a time (text embedding): int8 rows with a scale each."""
        s = np.abs(w).max(1) / 127.0
        s[s == 0] = 1.0
        q = np.clip(np.round(w / s[:, None]), -127, 127)
        soff = self._put(s, np.float32)
        self.entries.append((name, T_Q8ROWS, w.shape[1], w.shape[0], self._put(q, np.int8), soff, 0xFFFFFFFF))

    def write(self, path):
        hdr = bytearray(b"PHN1" + struct.pack("<I", len(self.entries)))
        for name, t, k, n, off, soff, boff in self.entries:
            nb = name.encode()
            assert len(nb) < 48, name
            hdr += nb + bytes(48 - len(nb)) + struct.pack("<6I", t, k, n, off, soff, boff)
        while len(hdr) % 128:
            hdr.append(0)
        # tensor offsets are relative to the data, which starts at the first 128-byte boundary
        Path(path).write_bytes(bytes(hdr) + bytes(self.data))


def silu(x):
    return x / (1 + np.exp(-x))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("\n\n")[0])
    mdir, out = Path(sys.argv[1]), sys.argv[2]
    cfg = json.loads((mdir / "config.json").read_text())
    for part, want in SHAPES.items():
        for key, v in want.items():
            if cfg[part].get(key) != v:
                sys.exit(f"{mdir}: {part}.{key} is {cfg[part].get(key)}, the port is written for {v}")
    if cfg["lsd_decode_steps"] != 1 or cfg["flow_lm"].get("flow_type", "lsd") != "lsd":
        sys.exit(f"{mdir}: the port runs one LSD step")
    W = read_st(mdir / "model.safetensors")
    V = read_st(mdir / "default-voice.safetensors")
    fl, mc = cfg["flow_lm"], cfg["mimi"]
    B = Blob()
    P = "flow_lm."

    # ---- flow LM inputs ----
    B.f("bos_in", W[P + "bos_emb"] @ W[P + "input_linear.weight"].T)
    B.f("input_linear", W[P + "input_linear.weight"])  # [256][32]
    bias = np.zeros(fl["d_model"])
    for c in cfg["conditioners"]:
        pre = P + "condition_provider.conditioners." + c["name"]
        if c["type"] == "lut":
            idx = c["lut"]["possible_values"].index({"num_speakers": "1"}.get(c["name"], "0"))
            e = W[pre + ".embed.weight"][idx]
        else:
            cc = c["continuous"]
            half = cc["dim"] // 2
            pos = cc["scale_factor"] * 0.0
            ph = np.array([pos / cc.get("max_period", 1e4) ** (i / (half - 1)) for i in range(half)])
            e = np.concatenate([np.cos(ph), np.sin(ph)])
        if pre + ".output_proj.weight" in W:
            e = e @ W[pre + ".output_proj.weight"].T + W.get(pre + ".output_proj.bias", 0)
        bias = bias + e
    B.f("frame_bias", bias)
    B.rows("text_emb", W[P + "condition_provider.conditioners.transcript_in_segment.embed.weight"])
    sw = V["speaker_wavs"].reshape(V["speaker_wavs"].shape[-2:])  # [512][T]
    B.f("voice", sw.T @ W[P + "condition_provider.conditioners.speaker_wavs.output_proj.weight"].T)  # [T][256]

    # ---- flow LM transformer ----
    for i in range(fl["num_layers"]):
        p = f"{P}transformer.layers.{i}."
        B.f(f"fl{i}.n1w", W[p + "norm1.weight"]); B.f(f"fl{i}.n1b", W[p + "norm1.bias"])
        B.f(f"fl{i}.n2w", W[p + "norm2.weight"]); B.f(f"fl{i}.n2b", W[p + "norm2.bias"])
        B.lin(f"fl{i}.in", W[p + "self_attn.in_proj.weight"])
        B.lin(f"fl{i}.out", W[p + "self_attn.out_proj.weight"])
        B.lin(f"fl{i}.ff1", W[p + "linear1.weight"])
        B.lin(f"fl{i}.ff2", W[p + "linear2.weight"])
    B.f("out_norm_w", W[P + "out_norm.weight"]); B.f("out_norm_b", W[P + "out_norm.bias"])
    B.f("eos_w", W[P + "out_eos.weight"].reshape(-1)); B.f("eos_b", W[P + "out_eos.bias"])
    B.f("eos_threshold", [cfg["eos_threshold"]])
    B.f("emb_std", W[P + "emb_std"]); B.f("emb_mean", W[P + "emb_mean"])

    # ---- flow net ----
    F = P + "flow_net."
    def temb(i, t):
        pre = f"{F}time_embed.{i}."
        args = t * W[pre + "freqs"]
        e = np.concatenate([np.cos(args), np.sin(args)])
        x = silu(e @ W[pre + "mlp.0.weight"].T + W[pre + "mlp.0.bias"])
        x = x @ W[pre + "mlp.2.weight"].T + W[pre + "mlp.2.bias"]
        assert fl.get("time_rms_norm") == "rms"
        return x / np.sqrt((x * x).mean() + 1e-5) * W[pre + "mlp.3.alpha"]
    B.f("time", (temb(0, 0.0) + temb(1, 1.0)) / 2)
    B.lin("fn.in", W[F + "input_proj.weight"], W[F + "input_proj.bias"])
    B.lin("fn.cond", W[F + "cond_embed.weight"], W[F + "cond_embed.bias"])
    for i in range(fl["flow_depth"]):
        p = f"{F}res_blocks.{i}."
        B.lin(f"fn{i}.ada", W[p + "adaLN_modulation.1.weight"], W[p + "adaLN_modulation.1.bias"])
        B.f(f"fn{i}.lnw", W[p + "in_ln.weight"]); B.f(f"fn{i}.lnb", W[p + "in_ln.bias"])
        B.lin(f"fn{i}.m0", W[p + "mlp.0.weight"], W[p + "mlp.0.bias"])
        B.lin(f"fn{i}.m2", W[p + "mlp.2.weight"], W[p + "mlp.2.bias"])
    B.lin("fn.fada", W[F + "final_layer.adaLN_modulation.1.weight"], W[F + "final_layer.adaLN_modulation.1.bias"])
    B.lin("fn.fout", W[F + "final_layer.linear.weight"], W[F + "final_layer.linear.bias"])

    # ---- Mimi: latent (after std/mean) -> [16][128] at 200 Hz, as one transposed conv ----
    O = W["mimi.quantizer.output_proj.weight"][:, :, 0]  # [512][32]
    U = W["mimi.upsample.convtr.convtr.weight"][:, 0, :]  # [512][32 taps]
    Pin = W["mimi.decoder_transformer.input_proj.weight"]  # [128][512]
    M = np.einsum("oc,ck,cl->kol", Pin, U, O)  # [tap][o][l]
    B.lin("mimi_up", M.reshape(-1, O.shape[1]))  # [32*128][32]
    for i in range(mc["transformer_num_layers"]):
        p = f"mimi.decoder_transformer.transformer.layers.{i}."
        B.f(f"mt{i}.n1w", W[p + "norm1.weight"]); B.f(f"mt{i}.n1b", W[p + "norm1.bias"])
        B.f(f"mt{i}.n2w", W[p + "norm2.weight"]); B.f(f"mt{i}.n2b", W[p + "norm2.bias"])
        B.f(f"mt{i}.ls1", W[p + "layer_scale_1.scale"]); B.f(f"mt{i}.ls2", W[p + "layer_scale_2.scale"])
        B.lin(f"mt{i}.in", W[p + "self_attn.in_proj.weight"])
        B.lin(f"mt{i}.out", W[p + "self_attn.out_proj.weight"])
        B.lin(f"mt{i}.ff1", W[p + "linear1.weight"])
        B.lin(f"mt{i}.ff2", W[p + "linear2.weight"])

    # ---- SEANet: convs as im2col gemms over channels-last windows ----
    D = "mimi.decoder.model."
    def conv(name, pre):
        w = W[pre + ".weight"]  # [cout][cin][k]
        co, ci, k = w.shape
        B.lin(name, w.transpose(0, 2, 1).reshape(co, k * ci), W[pre + ".bias"])  # row = tap * cin + c
    def convtr(name, pre):
        w = W[pre + ".weight"]  # [cin][cout][k], k = 2 S: output t S + i = tap i of input row t + tap S + i of row t - 1
        ci, co, k = w.shape
        S = k // 2  # as a kernel-2 conv over input rows: row i * co + o = [tap S + i (row t - 1), tap i (row t)]
        m = np.concatenate([w[:, :, S:].transpose(2, 1, 0), w[:, :, :S].transpose(2, 1, 0)], axis=2)  # [S][co][2 ci]
        B.lin(name, m.reshape(S * co, 2 * ci), np.tile(W[pre + ".bias"], S))
    conv("sea.c0", D + "0.conv")
    idx = 1
    for s in range(len(mc["ratios"])):
        convtr(f"sea.t{s}", f"{D}{idx + 1}.convtr")
        conv(f"sea.r{s}a", f"{D}{idx + 2}.block.1.conv")
        conv(f"sea.r{s}b", f"{D}{idx + 2}.block.3.conv")
        idx += 3
    conv("sea.out", f"{D}{idx + 1}.conv")

    B.write(out)
    print(f"{out}: {len(B.entries)} tensors, {len(B.data) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
