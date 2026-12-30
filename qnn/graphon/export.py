# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2,<3", "onnx==1.24.0"]
# ///
"""Export a Graphon checkpoint as two static ONNX graphs and the files qnn/runner needs beside them.

    uv run export.py EXPORT_DIR OUT_DIR

OUT_DIR gets encoder.onnx and trunk.onnx, which compile.sh turns into a QNN context binary, and
the start of the bundle: metadata.json, tokenizer.json and text_embedding.bin. The same checkpoint
gives the same bytes.

The graphs hold no state. The runner owns it and passes it in at every 80 ms step:

- encoder (`graphon/src/gemimi.rs`): one step of audio to one latent frame. In: the audio, each
  causal conv's past input, the attention cache. Out: the latent, the next past inputs, the new
  keys and values.
- trunk (`trunk.rs`, `decoder.rs`): the latent and the previous token's embedding to the text
  logits and the new keys and values.

Attention caches are [2 * layers, heads, context, head_dim], layer l's keys at 2l and its values
at 2l + 1, and are rings: position p lives in slot p % context, and the new entries go in after the
step. A stream has no last position, so the graphs take rope's cos and sin and the mask as inputs
rather than indexing tables by position. They have no lookup either: Qualcomm's converter has
compiled Phonon's token lookup wrongly, so the runner reads the previous token's row of
text_embedding.bin. A row is all of the step's input but the latent: the token's embedding
(projected, when the table is low rank) plus `condition_sum`, and in the last row, the initial
token's, also `initial_audio_embedding`.

Rope rotates halves in both graphs. The encoder's checkpoint rotates interleaved pairs, so its
query and key channels are reordered here, which leaves the attention scores as they were.
"""

import argparse
import json
import math
import mmap
import shutil
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# The first opset with Gelu; LayerNormalization is from 17.
OPSET = 20
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Every tensor as f32. By hand, since numpy has no bf16."""
    with open(path, "rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    size = struct.unpack("<Q", data[:8])[0]
    out = {}
    for name, info in json.loads(data[8 : 8 + size]).items():
        if name == "__metadata__":
            continue
        if info["dtype"] not in DTYPES:
            raise SystemExit(f"{path}: {name} is {info['dtype']}; export needs the float weights")
        count = math.prod(info["shape"])
        t = np.frombuffer(data, DTYPES[info["dtype"]], count, 8 + size + info["data_offsets"][0])
        if info["dtype"] == "BF16":
            t = (t.astype(np.uint32) << 16).view(np.float32)
        out[name] = t.astype(np.float32).reshape(info["shape"])
    return out


class Graph:
    """An ONNX graph under construction. Tensors are named by strings; weights are f32."""

    def __init__(self, name: str):
        self.name, self.nodes, self.weights, self.inputs, self.outputs = name, [], {}, {}, {}

    def input(self, name: str, *shape: int) -> str:
        self.inputs[name] = shape
        return name

    def output(self, name: str, value: str, *shape: int):
        self.outputs[name] = shape
        self.nodes.append(helper.make_node("Identity", [value], [name], name=name))

    def const(self, name: str, value) -> str:
        self.weights.setdefault(name, np.ascontiguousarray(value))
        return name

    def ints(self, *values: int) -> str:
        return self.const("i64_" + "_".join(map(str, values)), np.array(values, np.int64))

    def scalar(self, value: float) -> str:
        return self.const(f"f32_{value!r}", np.array(value, np.float32))

    def op(self, kind: str, *inputs: str, outputs: int = 1, **attributes):
        name = f"{kind.lower()}_{len(self.nodes)}"
        names = [name] if outputs == 1 else [f"{name}_{i}" for i in range(outputs)]
        self.nodes.append(helper.make_node(kind, inputs, names, name=name, **attributes))
        return names[0] if outputs == 1 else names

    def reshape(self, x: str, *shape: int) -> str:
        return self.op("Reshape", x, self.ints(*shape))

    def split(self, x: str, axis: int, parts: int, size: int) -> list[str]:
        if parts == 1:
            return [x]
        return self.op("Split", x, self.ints(*[size] * parts), outputs=parts, axis=axis)

    def linear(self, x: str, name: str, weight: np.ndarray) -> str:
        """`weight` is [out, in], as the checkpoint stores it."""
        return self.op("MatMul", x, self.const(name, weight.T))

    def save(self, path: Path):
        def info(tensors):
            return [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in tensors.items()]

        weights = [numpy_helper.from_array(w, n) for n, w in self.weights.items()]
        graph = helper.make_graph(self.nodes, self.name, info(self.inputs), info(self.outputs), weights)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=10)
        onnx.checker.check_model(model, full_check=True)
        path.write_bytes(model.SerializeToString(deterministic=True))

    def shapes(self) -> dict:
        return {"inputs": {n: list(s) for n, s in self.inputs.items()},
                "outputs": {n: list(s) for n, s in self.outputs.items()}}


class Attention:
    """The cache inputs of a stack of layers that runs `steps` positions per call."""

    def __init__(self, g: Graph, layers: int, heads: int, head_dim: int, context: int, steps: int):
        self.g, self.heads, self.head_dim, self.steps = g, heads, head_dim, steps
        self.cache_shape = (2 * layers, heads, context, head_dim)
        self.cache = g.split(g.input("kv", *self.cache_shape), 0, 2 * layers, 1)
        self.cos = g.input("cos", 1, 1, steps, head_dim // 2)
        self.sin = g.input("sin", 1, 1, steps, head_dim // 2)
        self.mask = g.input("mask", 1, 1, steps, context + steps)
        self.new = []

    def rope(self, x: str) -> str:
        g = self.g
        a, b = g.split(x, 3, 2, self.head_dim // 2)
        first = g.op("Sub", g.op("Mul", a, self.cos), g.op("Mul", b, self.sin))
        second = g.op("Add", g.op("Mul", a, self.sin), g.op("Mul", b, self.cos))
        return g.op("Concat", first, second, axis=3)

    def forward(self, qkv: str, norm=lambda x, which: x) -> str:
        """`qkv` [1, steps, 3 * heads * head_dim] to [1, steps, heads * head_dim]."""
        g, h, d, n = self.g, self.heads, self.head_dim, self.steps
        q, k, v = (g.op("Transpose", g.reshape(x, 1, n, h, d), perm=[0, 2, 1, 3])
                   for x in g.split(qkv, 2, 3, h * d))
        q, k = self.rope(norm(q, "q_norm")), self.rope(norm(k, "k_norm"))
        past_k, past_v = self.cache[len(self.new)], self.cache[len(self.new) + 1]
        self.new += [k, v]
        keys, values = g.op("Concat", past_k, k, axis=2), g.op("Concat", past_v, v, axis=2)
        scores = g.op("MatMul", q, g.op("Transpose", keys, perm=[0, 1, 3, 2]))
        scores = g.op("Add", g.op("Mul", scores, g.scalar(d**-0.5)), self.mask)
        y = g.op("MatMul", g.op("Softmax", scores, axis=-1), values)
        return g.reshape(g.op("Transpose", y, perm=[0, 2, 1, 3]), 1, n, h * d)

    def finish(self):
        layers2, h, _, d = self.cache_shape
        self.g.output("kv_new", self.g.op("Concat", *self.new, axis=0), layers2, h, self.steps, d)


def layer_norm(g: Graph, W: dict, x: str, name: str) -> str:
    scale, bias = g.const(f"{name}.weight", W[f"{name}.weight"]), g.const(f"{name}.bias", W[f"{name}.bias"])
    return g.op("LayerNormalization", x, scale, bias, axis=-1, epsilon=1e-5)


def rms_norm(g: Graph, W: dict, x: str, name: str, eps: float) -> str:
    # The HTP computes in fp16, which ends at 65504, and one channel of the trunk's activations
    # reaches about 450. Its square would overflow, so the norm runs on x / 16, eps with it: the
    # result is the same.
    x = g.op("Mul", x, g.scalar(1 / 16))
    mean = g.op("ReduceMean", g.op("Mul", x, x), g.ints(-1), keepdims=1)
    x = g.op("Div", x, g.op("Sqrt", g.op("Add", mean, g.scalar(eps / 256))))
    return g.op("Mul", x, g.const(f"{name}.alpha", W[f"{name}.alpha"].reshape(-1)))


class Convs:
    """SEANet's causal convs (`ptts/src/conv.rs`), each with its past input as a pair of tensors."""

    def __init__(self, g: Graph, W: dict):
        self.g, self.W, self.states = g, W, []

    def conv(self, x: str, length: int, name: str, stride: int = 1, dilation: int = 1) -> tuple[str, int]:
        """`x` [1, channels, length] to the output and its length."""
        g, weight = self.g, self.W[f"{name}.weight"]
        channels, kernel = weight.shape[1:]
        past = (kernel - 1) * dilation + 1 - stride
        assert past >= 0 and length % stride == 0, f"{name}: a step is not a whole number of strides"
        if past:
            state = f"conv{len(self.states)}"
            x = g.op("Concat", g.input(state, 1, channels, past), x, axis=2)
            last = g.op("Slice", x, g.ints(length), g.ints(length + past), g.ints(2))
            self.states.append((state, last, channels, past))
        y = g.op("Conv", x, g.const(f"{name}.weight", weight), g.const(f"{name}.bias", self.W[f"{name}.bias"]),
                 kernel_shape=[kernel], strides=[stride], dilations=[dilation])
        return y, length // stride

    def finish(self):
        for state, last, channels, past in self.states:
            self.g.output(f"{state}_new", last, 1, channels, past)


def encoder(W: dict, c: dict) -> Graph:
    g, frame = Graph("encoder"), math.prod(c["ratios"]) * c["latent_stack"]
    x, length = g.input("pcm", 1, c["channels"], frame), frame
    d, heads, stack = c["transformer_d_model"], c["transformer_num_heads"], c["latent_stack"]
    attention = Attention(g, c["transformer_num_layers"], heads, d // heads, c["transformer_context"], stack)

    convs, layer = Convs(g, W), 0
    x, length = convs.conv(x, length, "encoder.model.0.conv")
    for ratio in reversed(c["ratios"]):
        for j in range(c["n_residual_layers"]):
            block = f"encoder.model.{layer + 1}.block"
            y, _ = convs.conv(g.op("Elu", x), length, f"{block}.1.conv", dilation=c["dilation_base"] ** j)
            y, _ = convs.conv(g.op("Elu", y), length, f"{block}.3.conv")
            x = g.op("Add", x, y)
            layer += 1
        x, length = convs.conv(g.op("Elu", x), length, f"encoder.model.{layer + 2}.conv", stride=ratio)
        layer += 2
    x, length = convs.conv(g.op("Elu", x), length, f"encoder.model.{layer + 2}.conv")
    assert length == stack

    # Interleaved pairs to halves, for the queries' and keys' channels of every head.
    head = np.arange(d // heads)
    halves = (np.arange(heads)[:, None] * len(head) + np.concatenate([head[0::2], head[1::2]])).reshape(-1)
    x = g.op("Transpose", x, perm=[0, 2, 1])
    x = g.linear(x, "input_proj", W["encoder_transformer.input_proj.weight"])
    for i in range(c["transformer_num_layers"]):
        p = f"encoder_transformer.transformer.layers.{i}"
        in_proj = W[f"{p}.self_attn.in_proj.weight"].copy()
        in_proj[:d], in_proj[d : 2 * d] = in_proj[:d][halves], in_proj[d : 2 * d][halves]
        y = attention.forward(g.linear(layer_norm(g, W, x, f"{p}.norm1"), f"{p}.in_proj", in_proj))
        y = g.linear(y, f"{p}.out_proj", W[f"{p}.self_attn.out_proj.weight"])
        x = g.op("Add", x, g.op("Mul", y, g.const(f"{p}.scale1", W[f"{p}.layer_scale_1.scale"])))
        y = g.linear(layer_norm(g, W, x, f"{p}.norm2"), f"{p}.linear1", W[f"{p}.linear1.weight"])
        y = g.linear(g.op("Gelu", y), f"{p}.linear2", W[f"{p}.linear2.weight"])
        x = g.op("Add", x, g.op("Mul", y, g.const(f"{p}.scale2", W[f"{p}.layer_scale_2.scale"])))
    x = layer_norm(g, W, g.reshape(x, 1, 1, d * stack), "downsample.norm")
    g.output("latent", g.linear(x, "downsample.proj", W["downsample.proj.weight"]), 1, 1, c["latent_dim"])
    attention.finish()
    convs.finish()
    return g


def trunk(W: dict, c: dict, card: int, latent_dim: int) -> Graph:
    g, dim, eps = Graph("trunk"), c["dim"], c["norm_eps"]
    x, latent = g.input("emb", 1, 1, dim), g.input("latent", 1, 1, latent_dim)
    attention = Attention(g, c["num_layers"], c["num_heads"], c["head_dim"], c["context"], 1)
    latent = g.linear(latent, "self_wav.output_proj", W["self_wav.output_proj.weight"])
    x = g.op("Add", x, layer_norm(g, W, latent, "self_wav.output_norm"))
    for i in range(c["num_layers"]):
        p = f"transformer.layers.{i}"
        y = g.linear(rms_norm(g, W, x, f"{p}.norm1", eps), f"{p}.in_proj", W[f"{p}.self_attn.in_proj.weight"])
        y = attention.forward(y, lambda x, which: rms_norm(g, W, x, f"{p}.self_attn.{which}", c["qk_norm_eps"]))
        x = g.op("Add", x, g.linear(y, f"{p}.out_proj", W[f"{p}.self_attn.out_proj.weight"]))
        y = g.linear(rms_norm(g, W, x, f"{p}.norm2", eps), f"{p}.linear_in", W[f"{p}.gating.linear_in.weight"])
        gate, up = g.split(y, 2, 2, c["ffn_hidden"])
        y = g.op("Mul", g.op("Mul", gate, g.op("Sigmoid", gate)), up)
        x = g.op("Add", x, g.linear(y, f"{p}.linear_out", W[f"{p}.gating.linear_out.weight"]))
    logits = g.linear(rms_norm(g, W, x, "out_norm", eps), "text_linear", W["text_linear.weight"])
    g.output("logits", logits, 1, 1, card)
    attention.finish()
    return g


def text_embedding(W: dict) -> np.ndarray:
    table = W["text_emb.weight"]
    if "text_emb.low_rank.weight" in W:
        table = table @ W["text_emb.low_rank.weight"].T
    table = table + W["condition_sum"]
    table[-1] += W["initial_audio_embedding"]
    return table.astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description="Export Graphon for qnn/runner")
    ap.add_argument("export", type=Path, help="config.json, model.safetensors, gemimi.safetensors, tokenizer.json")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    config = json.loads((args.export / "config.json").read_text())
    if "trunk" not in config:
        raise SystemExit("not a Graphon export (Graphlet has no QNN graphs)")
    if config.get("vad"):
        print("note: the voice activity heads are left out; the text does not depend on them")
    gemimi, layers, text = config["gemimi"], config["trunk"], config["text"]
    if layers["num_kv_heads"] != layers["num_heads"]:
        raise SystemExit("grouped-query attention is not supported")

    args.out.mkdir(parents=True, exist_ok=True)
    enc = encoder(read_safetensors(args.export / "gemimi.safetensors"), gemimi)
    enc.save(args.out / "encoder.onnx")
    W = read_safetensors(args.export / "model.safetensors")
    dec = trunk(W, layers, text["card"], gemimi["latent_dim"])
    dec.save(args.out / "trunk.onnx")
    table = text_embedding(W)
    assert table.shape == (text["card"] + 1, layers["dim"])
    table.tofile(args.out / "text_embedding.bin")
    shutil.copyfile(args.export / "tokenizer.json", args.out / "tokenizer.json")

    metadata = {
        "model_type": "graphon",
        "sample_rate": config["sample_rate"],
        "frame_samples": enc.inputs["pcm"][-1],
        "delay_steps": config["delay_steps"],
        # `Config::flush_steps`.
        "flush_steps": config["delay_steps"] + math.ceil(config["frame_rate"]),
        "text": text,
        "tokenizer": "tokenizer.json",
        "text_embedding": {"file": "text_embedding.bin", "shape": list(table.shape), "dtype": "float16"},
        "max_period": {"encoder": gemimi["transformer_max_period"], "trunk": layers["max_period"]},
        "graphs": {"encoder": enc.shapes(), "trunk": dec.shapes()},
        "conditions": config.get("conditions", {}),
        "runtime": {"context_binaries": {}},
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{args.out}: encoder.onnx, trunk.onnx, text_embedding.bin, tokenizer.json, metadata.json")


if __name__ == "__main__":
    main()
