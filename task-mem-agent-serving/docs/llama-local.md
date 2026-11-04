# Local llama.cpp setup

Source: https://github.com/ggml-org/llama.cpp.git

Checkout: `/home/hal217/private/CSE291A/llama.cpp`

Commit: `2cbca389f515df455412dafa07e2b1359cc72a6d`

Hardware detected: NVIDIA A30, 24576 MiB VRAM, compute capability 8.0.
Container limits: 8 CPU cores and 16 GiB RAM (host totals are larger).
Toolchain: GCC 11.4.0, CMake 3.22.1, CUDA 12.0.76 from `/opt/conda`.

## Build

```bash
cd /home/hal217/private/CSE291A/llama.cpp
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/opt/conda/bin/nvcc \
  -DCUDAToolkit_ROOT=/opt/conda \
  -DCMAKE_BUILD_RPATH=/opt/conda/lib \
  -DOPENSSL_ROOT_DIR=/opt/conda \
  -DOPENSSL_INCLUDE_DIR=/opt/conda/include \
  -DOPENSSL_CRYPTO_LIBRARY=/opt/conda/lib/libcrypto.so \
  -DOPENSSL_SSL_LIBRARY=/opt/conda/lib/libssl.so \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON
cmake --build build --target llama-server -j 8
```

The initial build log is `../llama.cpp/build/build-server.log`. It records a final link failure because the linker could not find Conda CUDA runtime libraries. `CMAKE_BUILD_RPATH` fixes the library search path without requiring a shell-wide `LD_LIBRARY_PATH`. The subsequent build log is `../llama.cpp/build/build-server-rpath.log`. OpenSSL 3.4.0 is provided by Conda; its explicit paths enable HTTPS support.

## Start with the existing project script

```bash
cd /home/hal217/private/CSE291A/CSE291A-AgentServing-Phase1
source configs/llama.local.env
export MODEL_GGUF=/absolute/path/to/your/model.gguf
export BACKEND_SLOTS=8
export BACKEND_CTX=32768
./scripts/start_llama.sh
```

The model path is a placeholder. Slots and context above match the current project defaults and still require validation with the actual model. Keep these settings fixed across a K sweep. The script binds to `127.0.0.1:8080`, uses alias `edge-agent`, enables Jinja and metrics.

In another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/metrics
```

Building the server does not validate model loading, tool calling, or the real tau2 workload. These require an actual GGUF model and a pilot run.

## Verification performed

- CUDA Release build completed: `[100%] Built target llama-server`.
- `build/bin/llama-server --version`: `0.8.0-dev`, build `12063`, commit `2cbca389f`.
- `build/bin/llama-server --list-devices`: `CUDA0: NVIDIA A30`.
- `ldd build/bin/llama-server`: all dynamic library dependencies resolved, including CUDA and OpenSSL.
- Upstream source working tree remained clean (`git status --short` had no output).
- No model was downloaded or loaded, and no inference/API/task run was performed.
