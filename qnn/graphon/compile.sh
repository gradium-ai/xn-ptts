#!/usr/bin/env bash
# Compile export.py's graphs for one SoC, on this machine, and add the result to its bundle.
#
#   QAIRT_ROOT=.../qairt/2.51.0.260929 ./compile.sh OUT_DIR SOC_MODEL HEXAGON SOC_ID [cpu]
#
#   ./compile.sh out SM8750 v79 69
#
# SOC_MODEL is Android's Build.SOC_MODEL, which `graphon --soc-model` matches; HEXAGON and SOC_ID
# are the compiler's dsp_arch and soc_model (QnnHtpDevice.h). `cpu` also writes the fp32 graphs
# QNN's CPU backend runs. Run again for another SoC. Needs Linux x86-64 and the SDK's Python
# environment. Nothing leaves the machine: the weights are not public.
set -euo pipefail
: "${QAIRT_ROOT:?set QAIRT_ROOT to the QAIRT SDK root}"
if [ $# -lt 4 ]; then
  sed -n '2,12p' "$0" >&2
  exit 2
fi
OUT=$(cd "$1" && pwd)
SOC=$(echo "$2" | tr '[:lower:]' '[:upper:]')
HEXAGON=$3
SOC_ID=$4
ARCH=x86_64-linux-clang
export PATH="$QAIRT_ROOT/bin/$ARCH:$PATH"
export LD_LIBRARY_PATH="$QAIRT_ROOT/lib/$ARCH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$QAIRT_ROOT/lib/python${PYTHONPATH:+:$PYTHONPATH}"
WORK="$OUT/work"
mkdir -p "$WORK"

for graph in encoder trunk; do
  # fp16 inside and at the edges, so that the runner shares its buffers with the NPU.
  [ "$WORK/$graph.dlc" -nt "$OUT/$graph.onnx" ] || qairt-converter --input_network "$OUT/$graph.onnx" \
    --output_path "$WORK/$graph.dlc" --float_bitwidth 16
  if [ "${5:-}" = cpu ]; then
    mkdir -p "$OUT/cpu"
    qairt-converter --input_network "$OUT/$graph.onnx" --output_path "$OUT/cpu/$graph.dlc"
  fi
done

cat > "$WORK/htp.json" <<JSON
{
  "graphs": [{ "graph_names": ["encoder", "trunk"], "fp16_relaxed_precision": 1, "O": 3 }],
  "devices": [{ "dsp_arch": "$HEXAGON", "soc_model": $SOC_ID }]
}
JSON
cat > "$WORK/config.json" <<JSON
{ "backend_extensions": { "shared_library_path": "libQnnHtpNetRunExtensions.so", "config_file_path": "$WORK/htp.json" } }
JSON
name=graphon-$(echo "$SOC" | tr '[:upper:]' '[:lower:]')
qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
  --dlc_path "$WORK/encoder.dlc,$WORK/trunk.dlc" --config_file "$WORK/config.json" \
  --binary_file "$name" --output_dir "$OUT"
test -s "$OUT/$name.bin"

python3 - "$OUT/metadata.json" "$SOC" "$name.bin" <<'PY'
import json, sys
path, soc, file = sys.argv[1:]
metadata = json.load(open(path))
metadata["runtime"]["context_binaries"][soc] = {"file": file, "soc_models": [soc]}
with open(path, "w") as f:
    f.write(json.dumps(metadata, indent=2) + "\n")
PY
echo "$OUT/$name.bin"
