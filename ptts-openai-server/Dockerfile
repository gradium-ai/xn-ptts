# syntax=docker/dockerfile:1

# Build from the repository root. Serves the default model, or a model folder or hf:// repo set
# through PTTS_MODEL. Two images come out of this file: the CPU one, the default target, and one
# with the Vulkan backend for a host whose GPU is stronger than its CPU.
#   docker build -f ptts-openai-server/Dockerfile -t ptts-openai-server .
#   docker build -f ptts-openai-server/Dockerfile --target vulkan -t ptts-openai-server:vulkan .

FROM rust:1-bookworm AS build-base
# glslc compiles `xn`'s Vulkan shaders; only the Vulkan build uses it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopus-dev libmp3lame-dev pkg-config glslc \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .

# `.cargo/config.toml` is left out of the build context (see Dockerfile.dockerignore), so nothing
# pins `target-cpu=native`. x86_64 gets x86-64-v3, as the Python wheels do: `xn` picks its
# quantized kernels at compile time, and a lower baseline would cost q8 its AVX kernels. Many
# small home servers have no AVX2, so it also gets an x86-64-v2 build, and `select-cpu.sh`
# starts whichever one the CPU can run.
FROM build-base AS build-cpu
ARG TARGETARCH
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,sharing=locked \
    TARGETARCH="$TARGETARCH" sh ptts-openai-server/docker-build.sh

# The same with the `vulkan` feature. The CPU still runs text preparation, and the whole model
# when the GPU fails to start, so a weak CPU keeps its x86-64-v2 build here too.
FROM build-base AS build-vulkan
ARG TARGETARCH
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,sharing=locked \
    TARGETARCH="$TARGETARCH" sh ptts-openai-server/docker-build.sh vulkan

FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libmp3lame0 libopus0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 phonon \
    && install -d -o phonon -g phonon /home/phonon/.cache /home/phonon/.cache/huggingface
LABEL org.opencontainers.image.source="https://github.com/gradium-ai/xn-ptts"
# Every flag has an environment variable (`--help` lists them), so `docker run -e PTTS_LANG=fr`
# or a compose file's `environment:` configures the server. Speech-to-text is served when
# PTTS_ASR_MODEL names a model, on the CPU in both images.
ENV HF_HOME=/home/phonon/.cache/huggingface \
    PTTS_LANG=en \
    PTTS_ASR_QUANT=q8_0
# 10200 is the Wyoming protocol, served only when PTTS_WYOMING_ADDR is set.
EXPOSE 8880 10200
ENTRYPOINT ["ptts-openai-server"]

# The Vulkan image. `xn` loads libvulkan at run time, which finds the GPU's driver: Mesa's for
# AMD and Intel (with /dev/dri passed in), NVIDIA's from the NVIDIA Container Toolkit through
# CDI (`--device nvidia.com/gpu=all`); `--gpus all` leaves out the files NVIDIA's Vulkan driver
# needs. That driver also needs libEGL and libXext from the image, which it does not bring.
# Mesa's lavapipe, a Vulkan driver that runs on the CPU, is removed: with no GPU passed in, `xn`
# would pick it, and it is slower than the CPU build. `PTTS_DEVICE` stays `auto`, which then
# takes the CPU. f32 weights, since `auto` runs quantized ones on the CPU.
FROM runtime AS vulkan
RUN apt-get update \
    && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libegl1 libxext6 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /usr/share/vulkan/icd.d/lvp_icd.*.json
COPY --from=build-vulkan /out/ /usr/local/
LABEL org.opencontainers.image.description="OpenAI-compatible text-to-speech and speech-to-text server for Phonon and Graphon, with the Vulkan backend"
ENV NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility
USER phonon

# The CPU image, last so that it is the default target. q8 because it runs on the CPU, where
# it is faster than f32.
FROM runtime AS cpu
COPY --from=build-cpu /out/ /usr/local/
LABEL org.opencontainers.image.description="OpenAI-compatible text-to-speech and speech-to-text server for Phonon and Graphon"
ENV PTTS_QUANT=q8
USER phonon
