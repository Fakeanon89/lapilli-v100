# Platforms

Lapilli is Basalt for NVIDIA V100 cards (compute capability 7.0, sm_70), on Windows x64 and Linux x64. Windows is where it is
built, tested and measured: every figure of the [benchmarks](benchmarks.md) and every quality gate comes from there. Under Linux
its users build it, or run the [container image](#container-image); their reports are in the README's
[Tested by the community](../README.md#tested-by-the-community).

The engine's code for other cards stays in the sources as Basalt wrote it and is not built: the CMakeLists refuses any other
compute capability. For a Blackwell card, or the Arm64 machines of [arm64](arm64.md), take
[Basalt](https://github.com/jesdga95/basalt).

| | Windows | Linux |
| --- | --- | --- |
| OS | Windows 10 (1903 or newer) or 11, x64 | x86-64 |
| CPU | AVX2 (AVX-512 used when present); the experts' CPU tier also runs on a CPU with AVX alone | the same |
| Cards, driver | V100, a driver that supports CUDA 12.6 (tested: 561.17) | V100, a driver that supports CUDA 12.6 |
| CUDA | 12.6 to 12.9 (CUDA 13 dropped the V100) | 12.6 to 12.9 |
| Compiler, build | MSVC 19.44 (VS 2022), CMake 3.24+, Ninja | GCC 13 (the newest CUDA 12.6 takes), CMake 3.24+ |
| Python | 3.10+ | 3.10+ |

## Release archives

Each release carries one archive, `lapilli-v100-vX.Y.Z-v100.N-windows-x64.zip`: `bin\` (`basalt`, `basalt-bench`, `basalt-probe` and
`basalt-vision`; `sd-server` and `sd-cli` for the [Images tab](images.md); `speech` for [the voice](voice.md)), `serve\`, `tools\`
(what the server and the converter import), `data\`, `docs\`, `requirements.txt` and the licences. It is built for the seven model
families of the [README](../README.md#build), and holds no CUDA libraries and no Python environment. Needs:

- An NVIDIA driver that supports CUDA 12.6.
- The CUDA 12 runtime libraries on the `PATH` (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`): the CUDA Toolkit 12.6 to
  12.9 installs them.
- The Microsoft Visual C++ 2015-2022 Redistributable (x64).
- Python 3.10+ with the requirements in a `.venv` at the archive's top directory, which `bin\basalt serve` uses when it is there:

```bat
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Then follow the README's quick start from the model download on. `bin\basalt-bench` starts the `basalt` beside it and reads the
archive's `data\bench`.

There is no Linux archive: build from source ([README](../README.md#build)) or use the container image. Ubuntu 22.04 ships GCC 11.4
and CMake 3.22, so a source build there needs a newer toolchain first.

## Container image

`Dockerfile` builds the engine, the server and the server's venv into one image on a CUDA 12.6 base, for the V100 (sm_70; CUDA 13
no longer builds for Volta): the release archive's tree, with the venv and the FFmpeg libraries of video input already installed. Building it needs no GPU.

```sh
docker build -t basalt .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" -p 8080:8080 basalt
```

`/data` holds `basalt_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and takes the server's
folder per model under `~/.cache/basalt`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. A pack is read where it lies, so the packs go on `/models` and the config names them by their mount path
(`/models/<pack>.basalt`); paths in the config are relative to the config file. The entrypoint is
`basalt serve --config /data/basalt_config.json --host 0.0.0.0` and arguments after the image name follow it (`--api-key KEY`).
The served port is `server.port` (8080) and the mapped host port has to match it; `--gpu` names the cards the container sees.

The image also holds [speech.cpp](https://github.com/nyosegawa/speech.cpp), built for sm_70, for [the voice](voice.md): its large ear and
Qwen3-TTS's voices run on a card the chat model does not use. `--build-arg SPEECH_CPP=` leaves it out. The files the page's Voice section
downloads go to `/data/voice`, so they outlive the container.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9;
the release archives do not include them). Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Windows: a shared FFmpeg build (`avformat-62.dll` for 8, `avformat-63.dll` for 9, and the rest, from gyan.dev or BtbN) beside
`basalt.exe` or in a `PATH` directory; the current directory is never searched. Without them video is off and the server says why.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages and the gyan.dev and BtbN builds have it); without it
frames decode on the CPU.

## WSL2

The Linux archive runs under WSL2 on the Windows driver's CUDA libraries (`/usr/lib/wsl/lib`, which forwards to the driver store
under `/usr/lib/wsl/drivers/`).

- A Linux NVIDIA driver package inside the distribution (Ubuntu's `libnvidia-compute-*`, which a CUDA meta-package or unattended
  upgrades can pull in) puts its own `libnvidia-ptxjitcompiler.so.1` in `/usr/lib/x86_64-linux-gnu`. `/usr/lib/wsl/lib` has none,
  so the Windows driver's `libcuda` loads that copy, whose version does not match it, and the engine dies at start with `SIGSEGV`
  inside `cudaGetDeviceCount` (`__cuda_CallJitEntryPoint` in the stack). Remove the package (NVIDIA's WSL guide says not to install
  a Linux driver inside WSL), or put the driver store folder, which holds the matching library, first on the library path:

```sh
export LD_LIBRARY_PATH="$(dirname "$(ls /usr/lib/wsl/drivers/nv_dispi.inf_amd64_*/libnvidia-ptxjitcompiler.so.1 | head -1)"):$LD_LIBRARY_PATH"
```

- WSL2 reports every disk as rotational (`lsblk -d -o NAME,ROTA` shows 1 for SSDs too), so the start-up warning that the n-gram
  table is on a rotational disk appears there whatever the drive is.

## Windows limitations

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Qwen and DeepSeek's resident RAM tiers share CUDA host VMM when supported, with ordinary registration as the fallback.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- The driver charges every GPU allocation and all page-locked RAM to the commit charge (RAM plus page file), so a model
  with experts in RAM can need more commit than it uses RAM. A load that cannot pin its memory says how much commit was
  free; when that is near zero, a larger page file lets it load.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `basalt serve` runs the Python server as a child.
- The driver gives a V100 no virtual memory (CUDA VMM) under Windows, so the KV pool stays off there; under Linux it has it.

## Building on Windows

From a Developer command prompt for the architecture being built (or after `vcvarsall.bat x64`, `vcvarsall.bat arm64` on an Arm64
machine):

```bat
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DBUILD_TESTING=ON ^
  "-DBASALT_MODELS=qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4"
cmake --build build70
ctest --test-dir build70 -L cpu -j 8 --output-on-failure
```

On Arm64 the CUDA architecture defaults to 121 and CUDA 13.4 or newer is needed, the first with Windows-on-Arm support
([arm64](arm64.md)). An x64 prompt on an Arm64 machine builds an x86-64 binary, which then refuses that GPU at start.

The executables land in `bin/` whatever the generator is (a Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`).

`-DBASALT_MODELS` is required here as everywhere: `all`, or the ids of the models you want ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree.

## Numerics across the two builds

The CPU expert kernels are compiled by MSVC on Windows and GCC on Linux, AVX2 and AVX-512 on x86-64 and NEON on Arm64. On one
commit, `expert_parity` and `pool_test` give 0 failures on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code.
