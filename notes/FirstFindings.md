# llama.cpp Codebase: First Findings

## 1. Project Purpose and Architecture

llama.cpp is a self-contained C/C++ inference engine for large language models (LLMs). Its goal is to run LLM inference efficiently on consumer and server hardware — CPU-only or with GPU acceleration — without requiring Python runtimes like PyTorch at inference time.

**Stack:**
- Core library: C and C++ (C++17)
- Tensor math: bundled `ggml` library (C/C++) with GPU kernels in CUDA (.cu), Metal (.metal), GLSL/SPIR-V (Vulkan), SYCL, and others
- Python tooling: model conversion and the `gguf-py` package
- Build system: CMake (minimum 3.14), with an optional Makefile wrapper

**Layers:**
1. `ggml/` - low-level tensor operations and hardware backends
2. `src/` + `include/` - the `libllama` library (model loading, KV cache, sampling, etc.)
3. `common/` - higher-level utility library (`libllama-common`) shared by tools and examples
4. `tools/`, `examples/`, `app/` - end-user programs

---

## 2. Top-Level Directory Layout

| Directory | Contents |
|---|---|
| `src/` | Core llama library implementation (~50 .cpp/.h pairs) |
| `include/` | Public C API headers (`llama.h`, `llama-cpp.h`) |
| `common/` | Shared utility library: arg parsing, sampling, chat templates, speculative decoding, download, JSON-schema-to-grammar |
| `tools/` | Production tools: server, CLI, quantize, perplexity, benchmarks, TTS, mtmd (multimodal), RPC, imatrix, tokenize, etc. |
| `examples/` | Standalone code examples for library consumers |
| `ggml/` | The GGML tensor library, all backends, GGUF I/O |
| `gguf-py/` | Python library for reading/writing GGUF files |
| `app/` | Unified `llama` binary that dispatches to all sub-commands |
| `pocs/` | Proof-of-concept experiments |
| `benches/` | Benchmark result data for specific hardware configurations |
| `tests/` | CTest-integrated unit and integration tests |
| `ci/` | CI shell scripts and documentation |
| `cmake/` | CMake modules (cross-compilation toolchains, build-info, common flags) |
| `docs/` | Project documentation |
| `scripts/` | Developer scripts (unicode data generation, model fetching, etc.) |
| `conversion/` | Python model-conversion modules (~81 files, one per architecture) |
| `grammars/` | Example GBNF grammar files (JSON, C, arithmetic, chess, etc.) |
| `vendor/` | Vendored C/C++ dependencies: `cpp-httplib`, `nlohmann` JSON, `stb`, `miniaudio`, `sheredom` |
| `models/` | Model-specific helper files |
| `media/` | Project artwork and media assets |

---

## 3. Key Source Files: `src/` and `include/`

### Public API
**`include/llama.h`** - the primary public C API (~238 `LLAMA_API` functions):
- Lifecycle: `llama_backend_init/free`, `llama_model_load_from_file`, `llama_init_from_model`, `llama_free`
- Inference: `llama_encode`, `llama_decode`, `llama_batch_init/free`
- Memory/KV-cache: `llama_memory_seq_rm/cp/keep/add/div`, `llama_state_get/set_data`
- Sampling: `llama_sampler_chain_init`, `llama_sampler_sample`
- Tokenization: `llama_tokenize`, `llama_token_to_piece`
- Adapters: `llama_adapter_lora_init`, `llama_set_adapters_lora`, `llama_set_adapter_cvec`
- Quantization: `llama_model_quantize`

Key enums: `llama_ftype` (Q2_K through Q8_0, IQ1_S through IQ4_XS, TQ types, MXFP4, NVFP4, etc.), `llama_vocab_type` (SPM, BPE, WPM, UGM, RWKV, PLaMo-2), `llama_split_mode` (multi-GPU: none/layer/row/tensor).

**`include/llama-cpp.h`** - thin C++ convenience wrapper.

### Core Implementation Files

| File | Role |
|---|---|
| `src/llama.cpp` | Entry point wiring all submodules to the public API |
| `src/llama-arch.h/.cpp` | `enum llm_arch` with ~140 supported architectures (LLaMA, Falcon, GPT-2, BERT, Qwen 1-3.5, Gemma 1-4, DeepSeek V1-V4, Mamba, Mistral, Phi, RWKV 6/7, Granite, T5, GLM-4, and more) |
| `src/llama-model.h/.cpp` | `llama_model` struct (weights, hyperparams, vocab, arch); `enum llm_type` from 14M to 744B |
| `src/llama-hparams.h` | `llama_hparams`: `n_ctx_train`, `n_embd`, `n_layer`, `n_expert`, MLA params for DeepSeek, SWA type, FFN op type, etc. |
| `src/llama-graph.h/.cpp` | Builds GGML computation graph per architecture; defines `llm_ffn_op_type` (SiLU, GELU, ReLU, SWIGLU, GEGLU), `llm_norm_type` (LayerNorm, RMSNorm) |
| `src/llama-context.h` | `llama_context`: holds model ref, `llama_cparams`, memory, backend scheduler; exposes `decode()`, `encode()` |
| `src/llama-kv-cache.h/.cpp` | Standard transformer KV cache |
| `src/llama-kv-cache-iswa` | Interleaved Sliding Window Attention cache |
| `src/llama-kv-cache-dsa`, `dsv4` | DeepSeek-specific MLA cache variants |
| `src/llama-memory-recurrent`, `hybrid` | For Mamba/RWKV-style recurrent and hybrid models |
| `src/llama-vocab.h` | Tokenizer; `llama_vocab_pre_type` covers ~50 pre-tokenizers (LLaMA3, GPT-4o, DeepSeek3, Qwen35, Kimi-K2, etc.) |
| `src/llama-sampler.h` | Sampler chain machinery |
| `src/llama-grammar.h` | GBNF grammar engine (`llama_gretype` enum) for constrained generation |
| `src/llama-model-loader.h` | GGUF file parsing, multi-shard loading (`%05d-of-%05d.gguf`), tensor mmap |
| `src/llama-adapter.h` | LoRA (`llama_adapter_lora`) and control vector (`llama_adapter_cvec`) |
| `src/llama-quant.cpp` | Model quantization logic |
| `src/llama-mmap.h` | Cross-platform memory-mapped file support |
| `src/unicode.h/.cpp` | Unicode handling for tokenization |

---

## 4. Build System

The top-level `CMakeLists.txt` (250 lines) orchestrates the build:

**Key options:**
- `LLAMA_BUILD_COMMON/TESTS/TOOLS/EXAMPLES/SERVER/APP` - toggle build targets
- `LLAMA_BUILD_MTMD` - standalone multimodal library (for XCFramework/WASM packaging)
- `LLAMA_USE_SYSTEM_GGML` - link against system-installed libggml
- `LLAMA_OPENSSL` - HTTPS support for model downloading
- `LLAMA_LLGUIDANCE` - optional LLGuidance library for structured output
- `LLAMA_WASM_MEM64` - Emscripten 64-bit memory
- `LLAMA_USE_PREBUILT_UI` - download prebuilt web UI from HF
- Sanitizer options: thread, address, undefined
- Deprecated compat aliases: `LLAMA_CUBLAS` -> `GGML_CUDA`, `LLAMA_METAL` -> `GGML_METAL`, etc.

**Build targets:** `ggml` -> `llama` -> `llama-common` -> tools/examples/tests

**Install:** headers (`llama.h`, `llama-cpp.h`), library, binaries, CMake package config, pkg-config (`llama.pc.in`)

**Cross-compilation toolchains** in `cmake/`: ARM64-Apple, ARM64-Linux, x64/ARM64-Windows (LLVM), RISC-V SpacemiT

---

## 5. The GGML Library (`ggml/`)

GGML (Generic GPU Machine Learning Library) is llama.cpp's tensor computation foundation, also used by whisper.cpp and other projects.

**What it provides:**
- Up to 4D tensors with lazy computation graph construction (ops are deferred until `ggml_graph_compute()`)
- An allocator (`ggml-alloc.c`) for efficient memory layout
- A backend abstraction layer routing computation to any registered device
- The GGUF binary file format for model weights

**Key files in `ggml/src/`:**
| File | Role |
|---|---|
| `ggml.c` (~7800 lines) | Tensor struct, graph construction API, all standard math ops |
| `ggml-backend.cpp` | Backend buffer types, cross-backend tensor copy, synchronization |
| `ggml-backend-reg.cpp` | Backend registration, dynamic loading, device enumeration |
| `ggml-backend-dl.cpp` | Runtime loading of backends as shared libraries |
| `ggml-alloc.c` | Computation buffer allocator |
| `ggml-quants.c/.h` | All quantization formats: Q2_K, Q4_K, Q6_K, IQ types, TQ, MXFP4, NVFP4, etc. |
| `ggml-opt.cpp` | Optimization primitives (AdamW, etc.) for training |
| `gguf.cpp` | GGUF binary format reader/writer |
| `ggml-threading.cpp` | Thread pool primitives |

**GGUF format** (magic `"GGUF"`, version 3): key-value metadata (typed: uint8..uint64, float32/64, bool, string, array), then tensor descriptors (name, shape, dtype, data offset), then aligned tensor data.

---

## 6. Backend Support

All backends live under `ggml/src/` as subdirectories, compiled conditionally via `#ifdef GGML_USE_*`:

| Directory | Backend | Compute API |
|---|---|---|
| `ggml-cpu/` | CPU | C, SIMD (SSE/AVX/AVX512/AMX/NEON), llamafile kernels, KleidiAI, SpacemiT |
| `ggml-cuda/` | NVIDIA GPU | CUDA (~142 .cu/.cuh files, one per op) |
| `ggml-metal/` | Apple GPU | Metal Shading Language (.metal), Objective-C device management |
| `ggml-vulkan/` | Cross-platform GPU | GLSL compute shaders (.comp), SPIR-V |
| `ggml-sycl/` | Intel GPU / oneAPI | SYCL C++ |
| `ggml-hip/` | AMD GPU | HIP (ROCm) |
| `ggml-opencl/` | OpenCL GPU | OpenCL |
| `ggml-blas/` | CPU BLAS | OpenBLAS, Apple BLAS, MKL |
| `ggml-rpc/` | Remote compute | TCP socket RPC protocol |
| `ggml-webgpu/` | WebAssembly | WebGPU |
| `ggml-cann/` | Ascend NPU | Huawei CANN |
| `ggml-hexagon/` | Qualcomm DSP | Hexagon SDK |
| `ggml-musa/` | MooreThreads GPU | MUSA |
| `ggml-zdnn/` / `ggml-zendnn/` | IBM zDNN / AMD Zen | ZDNN / ZenDNN |
| `ggml-openvino/` | Intel CPUs/GPUs | OpenVINO |
| `ggml-virtgpu/` | Virtual GPU | VirtIO GPU |

The `ggml_backend_dev_t` abstraction provides a unified device API: `name`, `description`, `memory_free/total`, `type` (CPU/GPU/iGPU/ACCEL/META), and capabilities (async, pinned host buffer, events).

The CPU backend contains SIMD-optimized kernels, AMX and KleidiAI acceleration, architecture dispatch, and weight repacking for runtime kernel optimization.

---

## 7. The Server (`tools/server/`)

A production-grade HTTP inference server (~12 source files). Uses vendored `cpp-httplib` and `nlohmann::json`.

**Key files:**
| File | Role |
|---|---|
| `server.cpp` | Entry point, routing table, startup/shutdown |
| `server-context.h/.cpp` (~5400 lines) | Main inference engine: model, slots, KV cache; `server_state` enum |
| `server-task.h/.cpp` | Task types: COMPLETION, EMBEDDING, RERANK, INFILL, CANCEL, METRICS, SLOT_SAVE/RESTORE/ERASE, GET/SET_LORA |
| `server-queue.h/.cpp` | Deferred task queue with mutex/condvar, slot-priority scheduling |
| `server-http.h/.cpp` | HTTP server, streaming response via `next()` callback |
| `server-models.h/.cpp` | Router mode: manages multiple child server instances, proxies by model name |
| `server-stream.h/.cpp` | Resumable SSE streaming sessions (ring-buffer backed, survive client disconnect) |
| `server-tools.h/.cpp` | Experimental built-in MCP tools |
| `server-chat.h/.cpp` | Chat formatting |
| `server-schema.h/.cpp` | Request/response JSON schema validation |

**API surface (selected routes):**
- `GET /health`, `GET /metrics`, `GET/POST /props`
- `GET /models`, `GET /v1/models`
- `POST /completion`, `POST /completions`, `POST /v1/completions`
- `POST /chat/completions`, `POST /v1/chat/completions` (OpenAI-compatible)
- `POST /v1/responses` (OpenAI Responses API)
- `POST /v1/audio/transcriptions` (ASR)
- `POST /v1/messages` (Anthropic Messages API)
- `POST /v1/messages/count_tokens`
- `POST /infill` (FIM/fill-in-middle)
- `POST /embeddings`, `POST /v1/embeddings`
- `POST /rerank`, `POST /v1/rerank`
- `POST /tokenize`, `POST /detokenize`, `POST /apply-template`
- `GET/POST/DEL /lora-adapters`
- `GET/POST /slots/:id_slot`
- `GET/POST/DEL /v1/stream/:conv_id` (resumable streaming)
- GCP/Vertex AI compatibility via `register_gcp_compat()`
- Router mode: `POST /models/load`, `POST /models/unload`, `GET /models/sse`

---

## 8. Examples

Notable examples in `examples/`:
- `simple/`, `simple-chat/` - minimal inference
- `batched/` - batched parallel decoding
- `embedding/` - embedding extraction
- `speculative/`, `speculative-simple/` - speculative decoding
- `parallel/` - parallel sequence generation
- `retrieval/` - RAG-style document retrieval
- `lookahead/`, `lookup/` - alternative decoding strategies
- `diffusion/` - diffusion model inference
- `training/` - fine-tuning
- `gguf/`, `gguf-hash/` - GGUF file inspection/manipulation
- `llama.android/` - Android Java/Kotlin JNI
- `llama.swiftui/` - iOS/macOS SwiftUI application
- `llama.vim` - Vim plugin for LLM completion

---

## 9. Python Tooling

**`convert_hf_to_gguf.py`** - main conversion script:
- Accepts HuggingFace model directory or repo ID
- Output types: `f32`, `f16`, `bf16`, `q8_0`, `tq1_0`, `tq2_0`, `auto`
- Optional output sharding (K/M/G byte size)
- Lazy tensor evaluation to minimize RAM
- Dispatches to architecture-specific classes in `conversion/`

**`conversion/`** (~81 Python files, one per model family): `llama.py`, `qwen.py`, `gemma.py`, `deepseek.py`, `bert.py`, `gpt2.py`, `mamba.py`, `t5.py`, `mistral.py`, `phi.py`, `falcon.py`, etc. The `__init__.py` maps ~300+ HuggingFace class names to conversion modules.

Other root converters:
- `convert_lora_to_gguf.py` - HuggingFace LoRA adapters to GGUF
- `convert_hf_to_gguf_update.py` - updates tokenizer data in existing GGUF files
- `convert_llama_ggml_to_gguf.py` - legacy ggml binary format to GGUF

**`gguf-py/`** - standalone pip-installable Python package:
- `gguf_writer.py` - `GGUFWriter`: writes magic, version, KV metadata, tensor descriptors, aligned data; supports sharding
- `gguf_reader.py` - `GGUFReader`: reads and parses GGUF files
- `constants.py` - `GGUF_MAGIC = 0x46554747`, `GGUF_VERSION = 3`, `Keys` class with all standard metadata key strings, `GGMLQuantizationType` enum
- `tensor_mapping.py` - maps HuggingFace tensor names to GGUF names
- `vocab.py` - tokenizer vocabulary extraction (BPE, SPM, etc.)
- `lazy.py` - lazy tensor loading to avoid OOM during conversion

---

## 10. Testing

Tests in `tests/` are registered with CMake's CTest framework.

**C++ unit tests (~35 files) cover:**
- Tokenizer correctness (`test-tokenizer-0`, `test-tokenizer-1-bpe`, `test-tokenizer-1-spm`)
- GBNF grammar engine (`test-grammar-parser`, `test-grammar-integration`, `test-gbnf-validator`)
- Backend op equivalence across all backends (`test-backend-ops`)
- Quantization (`test-quantize-fns`, `test-quantize-perf`, `test-quantize-stats`)
- Chat template rendering (`test-chat-template`, `test-chat`, `test-jinja`)
- JSON Schema -> GBNF conversion (`test-json-schema-to-grammar`)
- KV state serialization (`test-save-load-state`, `test-state-restore-fragmented`)
- RoPE correctness (`test-rope`)
- Architecture completeness (`test-llama-archs` - verifies all enum entries are handled)
- GGUF format (`test-gguf`, `test-gguf-model-data`)
- Concurrency/memory (`test-thread-safety`, `test-barrier`, `test-alloc`)
- Multimodal C API (`test-mtmd-c-api.c`), C-only smoke test (`test-c.c`)

**Python/Shell tests:** tokenizer round-trip against HuggingFace, LoRA conversion/inference

**Server integration tests** in `tools/server/tests/` - HTTP-level tests against the REST API.

---

## Architecture Diagram

```
+-------------------------------------------------------------+
|                    app/ (unified binary)                    |
|  llama server | cli | completion | bench | quantize | ...  |
+----------+----------------------------+---------------------+
           |                            |
     +-----v------+           +---------v-------+
     |  tools/    |           |   examples/     |
     | server,cli |           | simple, embed.. |
     +-----+------+           +---------+-------+
           |                            |
     +-----v----------------------------v-------------------+
     |              common/ (libllama-common)               |
     |  args, sampling, speculative, chat, download         |
     +---------------------+--------------------------------+
                           |
     +---------------------v--------------------------------+
     |                 src/ (libllama)                     |
     |  model loading, KV cache, graph build,              |
     |  vocab, grammar, sampling chain, adapters           |
     +---------------------+--------------------------------+
                           |
     +---------------------v--------------------------------+
     |                  ggml/ library                      |
     |  Tensor ops, lazy graph, GGUF I/O, allocator        |
     |                                                     |
     |  CPU | CUDA | Metal | Vulkan | SYCL | HIP |        |
     |  OpenCL | BLAS | RPC | WebGPU | CANN | Hexagon     |
     +-----------------------------------------------------+
```
