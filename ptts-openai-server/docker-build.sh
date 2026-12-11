#!/bin/sh
# Builds the server for the Dockerfile into /out, with the cargo features given as the first
# argument (none for the CPU image). TARGETARCH is the image's platform, as buildx sets it.
set -eu
features="${1:-}"
dir="target/docker-${features:-cpu}"
if [ "$TARGETARCH" = "amd64" ]; then
    for level in v3 v2; do
        RUSTFLAGS="-C target-cpu=x86-64-$level" cargo build --release --locked \
            -p ptts-openai-server --features "$features" --target-dir "$dir/x86-64-$level"
        install -D "$dir/x86-64-$level/release/ptts-openai-server" \
            "/out/libexec/ptts/ptts-openai-server-x86-64-$level"
    done
    install -D ptts-openai-server/select-cpu.sh /out/bin/ptts-openai-server
else
    cargo build --release --locked -p ptts-openai-server --features "$features" --target-dir "$dir"
    install -D "$dir/release/ptts-openai-server" /out/bin/ptts-openai-server
fi
