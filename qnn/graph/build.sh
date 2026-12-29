#!/usr/bin/env bash
# Offline QAIRT 2.51 build for the Ventuno Q. Does not modify the input bundle.
set -eu
: "${QAIRT_ROOT:?Set QAIRT_ROOT to the unpacked 2.51.0.260929 directory}"
if [ "$#" -ne 3 ]; then
  echo "Usage: build.sh prefill.dlc step.dlc output-directory" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
arch=x86_64-linux-clang
export LD_LIBRARY_PATH="$QAIRT_ROOT/lib/$arch${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir "$3"
out=$(cd "$3" && pwd)
g++ -O2 -std=c++17 -Wall -Wextra -fPIC -shared -I "$QAIRT_ROOT/include/QNN" \
  "$here/elu.cpp" -ldl -o "$out/elu.so"
printf '{"backend_extensions":{"shared_library_path":"libQnnHtpNetRunExtensions.so","config_file_path":"%s/htp.json"}}\n' \
  "$here" > "$out/config.json"
for variant in control candidate; do
  backend=libQnnHtp.so
  if [ "$variant" = candidate ]; then backend="$out/elu.so"; fi
  "$QAIRT_ROOT/bin/$arch/qnn-context-binary-generator" \
    --backend "$backend" --model libQnnModelDlc.so --dlc_path "$1,$2" \
    --binary_file "$variant" --config_file "$out/config.json" --output_dir "$out" \
    > "$out/$variant.log" 2>&1 || { tail -20 "$out/$variant.log" >&2; exit 1; }
  test -s "$out/$variant.bin"
done
count=$(awk '/^Channel-last ELU / { n++ } END { print n+0 }' "$out/candidate.log")
echo "Moved $count ELU operations"
if [ "$count" -eq 0 ]; then
  echo "No matching layout. Keep the original bundle."
fi
