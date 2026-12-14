# syntax=docker/dockerfile:1
#
# Container image for Lapilli (Basalt on V100): the engine, the Python server and
# its venv on an NVIDIA CUDA 12.6 runtime.
#
# Build from the repository root:
#   docker build -t basalt .
#
# The host needs NVIDIA V100 GPUs (compute capability 7.0) and a driver that
# supports CUDA 12.6. The GPUs reach the container through the NVIDIA container
# runtime. Building needs no GPU: the engine is compiled for sm_70 with no
# device present, and nothing runs CUDA during the build.
#
# The tree inside the image is a release archive's, with the venv already
# installed: bin/, serve/, tools/, data/ and .venv/ under one top directory. A
# binary finds its install root as the directory above itself, and reads the
# expert profiles from <install root>/data/profiles, execs the python of
# <install root>/.venv for `basalt serve` and looks for the basalt-vision
# sidecar beside itself. The top directory is the same fixed path in both stages
# because the venv's own scripts name it absolutely.
#
# Mounts:
#   /data    basalt_config.json (v2; tools/migrations/config_v1_to_v2.py converts
#            an older file) and, since HOME is pinned there, the server's folder
#            per model under ~/.cache/basalt: its engine log and, when the
#            conversation disk tier is on, that tier; and the files the page's Voice card downloads (/data/voice)
#   /models  the .basalt model files

ARG CUDA_TAG=12.6.3

# ------------------------------------------------------------------ build stage
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder

# Models built into the image (cmake -DBASALT_MODELS): by default the seven model families of the ten models
# Lapilli serves, the release's list (DaisyRose-27B and Tinfield-1 are fine-tunes of the 27B and the Flash-Next);
# "all" would also build ERNIE-5.5-Flash and GLM-5.3-Flash, never built for V100 here. A semicolon list of
# architecture ids from BASALT_BUILTIN_MODELS (see cmake/models.cmake) builds only those.
ARG BASALT_MODELS="qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt
COPY . /opt/basalt/

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="${BASALT_MODELS}" \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    && cmake --build build -j"$(nproc)" \
    && python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt

# ------------------------------------------------------------ speech.cpp's stage
# (Lapilli, v0.14) speech.cpp (MIT), as its author publishes the source, built for sm_70: the voice's large ear and
# Qwen3-TTS's voices, on a card the chat model does not use (docs/voice.md). --build-arg SPEECH_CPP= leaves it out: the
# voice then listens and speaks on the processor.
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS speech

ARG SPEECH_CPP=v0.17.0
ARG SPEECH_CPP_COMMIT=f33ceceeea6c265e4cc820356c179bc43746be5c

RUN mkdir -p /out && if [ -n "${SPEECH_CPP}" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends ca-certificates cmake git \
        && rm -rf /var/lib/apt/lists/* \
        && git clone --depth 1 --recurse-submodules --shallow-submodules --branch "${SPEECH_CPP}" \
            https://github.com/nyosegawa/speech.cpp /speech.cpp \
        && test "$(git -C /speech.cpp rev-parse HEAD)" = "${SPEECH_CPP_COMMIT}" \
        && cmake -S /speech.cpp -B /speech.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_FA=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
        && cmake --build /speech.cpp/build --target speech-cli -j"$(nproc)" \
        && cp /speech.cpp/build/speech /out/; \
    fi

# ----------------------------------------------------------------- final stage
FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

# The base already carries the CUDA runtime and cuBLAS, the only CUDA libraries
# the engine links. python3 is what the venv's python points at; the FFmpeg
# libraries are loaded at run time for video input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libavcodec60 libavformat60 libavutil58 libgomp1 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt

# The runtime tree: the binaries, the server and the tools it imports, the data/
# the engine reads, the venv, and the licences.
COPY --from=builder /opt/basalt/.venv            /opt/basalt/.venv
COPY --from=builder /opt/basalt/bin              /opt/basalt/bin
COPY --from=speech  /out/                        /opt/basalt/bin/
COPY --from=builder /opt/basalt/serve            /opt/basalt/serve
COPY --from=builder /opt/basalt/tools            /opt/basalt/tools
COPY --from=builder /opt/basalt/data             /opt/basalt/data
COPY --from=builder /opt/basalt/requirements.txt \
                  /opt/basalt/requirements.txt
COPY --from=builder /opt/basalt/LICENSE \
                  /opt/basalt/THIRD_PARTY_LICENSES \
                  /opt/basalt/

ENV HOME=/data \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/basalt/bin:$PATH

# Serve the config from the /data mount, bound to 0.0.0.0 so a mapped port
# reaches the server (loopback is the built-in default). Arguments given after
# the image name follow the entrypoint, e.g. --api-key KEY. The served port is
# server.port (8080) and the host mapping has to match it. The voice's files go to the /data mount, so that they
# outlive the container.
EXPOSE 8080

ENTRYPOINT ["basalt", "serve", "--config", "/data/basalt_config.json", "--host", "0.0.0.0", "--voice-dir", "/data/voice"]
