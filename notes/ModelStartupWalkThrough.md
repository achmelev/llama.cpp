# Model Startup Walkthrough

This covers everything that happens from the moment the process starts until the first
inference call. The call chains for the two tools are:

- **llama-cli:** `llama_cli()` (`tools/cli/cli.cpp:413`) -> `ctx_server.load_model()`
- **llama-server:** `main()` (`tools/server/server.cpp:394`) -> `ctx_server.load_model()`

Both converge on `server_context::load_model()` (`tools/server/server-context.cpp:1162`),
which calls `common_init_from_params()` (`common/common.cpp:1212`), which in turn calls
the two main public API functions in sequence.

---

## Phase 1: Model load — `common_init_from_params()` -> `llama_model_load_from_file()`

### 1.1 GGUF parsing

A `llama_model_loader` is constructed:

- `gguf_init_from_file()` reads the GGUF header into memory (`no_alloc=true`).
  The entire KV metadata store lands in RAM. Empty `ggml_tensor` stubs are created
  for every tensor in the file — shape and type, but `data=nullptr`.
- `weights_map` is built: tensor name -> (file index, byte offset, stub).
- For split models (multiple `.gguf` shards), all shards are parsed and merged into
  the same `weights_map`.

### 1.2 Architecture class instantiation

`llama_model_load_from_file()` reads `"general.architecture"` from the KV store and
passes the resulting `llm_arch` enum value to `llama_model_create()`, which calls the
factory function `llama_model_mapping()` (`src/llama-model.cpp:39`). This is a
`switch` on the arch enum that `new`s the appropriate concrete subclass:

```cpp
switch (arch) {
    case LLM_ARCH_LLAMA:   return new llama_model_llama(params);
    case LLM_ARCH_QWEN2:   return new llama_model_qwen2(params);
    case LLM_ARCH_GEMMA3:  return new llama_model_gemma3(params);
    // ... one case per architecture
}
```

The resulting object is used for all subsequent steps. Its concrete type determines
which `load_arch_tensors()` and `load_arch_graph()` overrides are called later.

### 1.3 Device selection — `llama_prepare_model_devices()`

Called immediately after the architecture class is created (`src/llama.cpp:288`),
this function builds `model->devices` — the ordered list of backends that will hold
the model's tensors. It runs before any tensor is registered, so its result defines
what "try GPU first" means in `create_tensor()`.

Three scenarios:

**Explicit device list (`params.devices` non-null):**
The caller's list is used as-is. In `SPLIT_MODE_TENSOR` all listed devices are
wrapped into a single virtual Meta device for tensor parallelism.

**Default device discovery (`params.devices` is null):**
All registered backends are enumerated via `ggml_backend_dev_count()` and sorted
into buckets — RPC servers, discrete GPUs, integrated GPUs. The final order is:
RPC servers first (to minimise network transfers), then discrete GPUs, then iGPUs
(only if no discrete GPU was found). Duplicate devices (same `device_id`) are
de-duplicated. In `SPLIT_MODE_TENSOR` all GPUs are again merged into one Meta device.

**`SPLIT_MODE_NONE` (single GPU):**
All but `params.main_gpu` (default index 0) are dropped. If `main_gpu == -1` all
GPU devices are dropped and the model runs entirely on CPU.

### 1.4 Reading hparams

`llama_model_base::load_hparams()` (`src/llama-model.cpp:1030`) calls `ml.get_key()`
and `ml.get_arr()` to extract model hyperparameters from the KV store:
`n_layer`, `n_head`, `n_head_kv`, `n_embd`, `n_ctx_train`, `n_vocab`,
`rope_freq_base`, `n_embd_head_k/v`, and so on. All values come from the GGUF file.
This function is shared across all architectures.

### 1.5 Tensor registration — `create_tensor()` for every weight

Each architecture has its own class (`llama_model_llama`, `llama_model_qwen3`,
`llama_model_deepseek32`, ...) defined in a dedicated file under `src/models/`
(137 files in total). Each overrides the pure virtual method
`load_arch_tensors(llama_model_loader &)` declared in `llama_model_base`.

`llama_model_base::load_tensors()` handles all shared boilerplate (device assignment,
buffer lists, mmap setup, GPU allocation), then calls `load_arch_tensors()` at line
1322 as a virtual dispatch to the concrete subclass. The subclass calls
`ml.create_tensor()` once per weight tensor it owns. For each call:

1. **Buffer type selection:** The loader probes each candidate backend (GPU first,
   CPU as fallback) by building a dummy op graph and calling
   `ggml_backend_dev_supports_op()`. The first backend that supports the op the
   tensor will be used for (e.g. `MUL_MAT`) wins. User-supplied regex overrides
   are checked first.
2. **Context assignment:** One `ggml_context` per buffer type is kept in
   `ml.ctx_map`. The tensor stub is duplicated into the context for its chosen
   backend via `ggml_dup_tensor()`. Still `data=nullptr`.

### 1.6 GPU memory allocation for weights

After all `create_tensor()` calls, `llama-model.cpp` iterates `ml.ctx_map` and for
each (buffer type, context) pair calls:

```cpp
buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
```

This is a bump allocator that:
- Computes each tensor's size: `n_head_kv * n_embd_head * n_elements * bytes_per_element`
  rounded up to the backend's alignment.
- Calls `ggml_backend_buft_alloc_buffer(buft, total_size)` — the actual GPU memory
  allocation (e.g. `cudaMalloc` under the hood).
- Iterates the tensors in order, setting `tensor->data = base + offset` and
  advancing the offset. Each tensor now points into its slot in the buffer.

At this point GPU memory is reserved and the tensor pointers are wired up, but the
weights are still not on the GPU — the buffers are empty.

### 1.7 Weight data loading — `load_all_data()`

`ml.init_mappings()` memory-maps all shard files. Then `ml.load_all_data()` iterates
every tensor and fills its buffer:

- **mmap path (CPU, default):** `tensor->data` is pointed directly into the mapped
  file region. Zero copy.
- **sync read path (CPU, no mmap):** `file->read_raw(tensor->data, size)`.
- **async GPU upload path:** Data is read in 64 MB chunks into pinned host buffers,
  then uploaded to the GPU via `ggml_backend_tensor_set_async()` with 4 rotating
  staging buffers to pipeline I/O and transfer.

An optional progress callback is invoked after each tensor.

After this step the model weights are fully resident on the target devices.

---

## Phase 2: Context creation — `llama_init_from_model()`

The `llama_context` constructor runs immediately after model load.

### 2.1 Resolving context parameters

```cpp
cparams.n_ctx     = params.n_ctx == 0 ? hparams.n_ctx_train : params.n_ctx;
cparams.n_seq_max = std::max(1u, params.n_seq_max);  // from --parallel N
cparams.n_ctx_seq = cparams.kv_unified
                  ? cparams.n_ctx
                  : cparams.n_ctx / cparams.n_seq_max;
```

`n_ctx` is the user's `--ctx-size` flag or the model's trained context length.
`n_seq_max` is `--parallel` (default 1). `n_ctx_seq` is the per-sequence slot size.

### 2.2 KV cache allocation — `model.create_memory()`

Based on the architecture a memory object is instantiated:

- Standard transformers (LLaMA, Qwen, Gemma, ...): `llama_kv_cache_unified`
- Recurrent models (Mamba, RWKV): `llama_memory_recurrent`
- Hybrid models (Falcon-H1, Nemotron-H): composite of both
- Encoder-only (BERT): `nullptr` — no cache

For the standard KV cache, the constructor allocates K and V tensors for every layer:

```
K[layer] shape: [n_embd_k_gqa(layer), n_ctx_seq, n_stream]
V[layer] shape: [n_embd_v_gqa(layer), n_ctx_seq, n_stream]
```

where:
- `n_embd_k_gqa = n_head_kv * n_embd_head_k` (from GGUF hparams, may vary per layer)
- `n_ctx_seq` = per-sequence context slots (= `n_ctx` in unified mode, else divided)
- `n_stream` = 1 (unified) or `n_seq_max` (non-unified)

The same bump allocator (`ggml_backend_alloc_ctx_tensors_from_buft`) is called to
reserve the GPU buffer. The KV buffer is a separate allocation from the weights buffer.
The cells are zeroed after allocation to avoid NaNs.

### 2.3 Backend enumeration

The context enumerates the available backends (GPU, CPU) and selects the CPU's host
buffer type (pinned memory) for faster CPU-GPU intermediate state transfers when a
GPU is present.

Pipeline parallelism (for multi-GPU layer-split setups) is enabled here if all devices
support async compute and events.

### 2.4 Scheduler construction and compute buffer reservation — `sched_reserve()`

This is the most expensive step conceptually. The goal is to determine how large
the scratch/compute buffers need to be without ever running inference.

**Step 1 — Flash Attention auto-detect (if enabled):**
A minimal graph with batch size 1 is built and passed to `ggml_backend_sched_new`.
The scheduler assigns each op to a backend. If any Flash Attention op lands on a
different device than its KV cache, Flash Attention is disabled.

**Step 2 — Worst-case prompt-processing (PP) graph:**
A graph for the maximum batch size (`n_ubatch` tokens, `n_seq_max` sequences) is
built and handed to `ggml_backend_sched_reserve()`. The scheduler:
- Assigns every intermediate tensor to a backend.
- Runs its dynamic allocator to compute the minimum scratch buffer needed to execute
  the graph, reusing memory across ops whose lifetimes do not overlap.
- Allocates that scratch buffer on each device.

**Step 3 — Token-generation (TG) graph:**
The same is done for batch size 1 (decode step) to log node/split counts.

**Step 4 — PP graph again:**
Reserved a second time to ensure the already-allocated buffers are large enough for
the PP case (the TG reserve in step 3 might have changed internal state).

The result is one compute scratch buffer per backend (GPU + CPU), each sized to the
worst-case intermediate activation footprint of the forward pass. These buffers are
reused for every subsequent inference call with no further allocation.

### 2.5 Output buffer

A host-memory buffer `buf_output` is allocated for logits (and embeddings when
requested). It is sized for `n_vocab * n_outputs_max * sizeof(float)` where
`n_outputs_max` is the maximum number of tokens whose logits will be requested
in a single batch. This lives in CPU-accessible memory so the caller can read
logits without an explicit device-to-host copy.

### 2.6 Vocabulary sampler setup

`sampling.token_ids_full_vocab` is populated with `[0, 1, ..., n_vocab-1]`. This
is a pre-built array used by backend samplers so they don't need to construct it
on every token.

---

## Summary: what is on the GPU after startup

| Buffer | Content | Allocated in |
|---|---|---|
| Weights (GPU) | All model tensors for GPU layers | Phase 1.4 |
| Weights (CPU) | Model tensors that spilled to CPU | Phase 1.4 |
| KV cache (GPU) | K/V state pool for all sequence slots | Phase 2.2 |
| Compute scratch (GPU) | Worst-case intermediate activations | Phase 2.4 |
| Compute scratch (CPU) | CPU-side intermediates | Phase 2.4 |
| Output (CPU host) | Logits read-back buffer | Phase 2.5 |

All of these are allocated once at startup. No further GPU allocations occur during
normal inference.

---

## Function reference

| Function | File | Line |
|---|---|---|
| `llama_cli()` | `tools/cli/cli.cpp` | 367 |
| `llama_server()` | `tools/server/server.cpp` | 78 |
| `server_context::load_model()` | `tools/server/server-context.cpp` | 3965 |
| `common_init_from_params()` | `common/common.cpp` | 1326 |
| `llama_model_load_from_file()` | `src/llama.cpp` | 426 |
| `llama_model_loader::llama_model_loader()` | `src/llama-model-loader.cpp` | 515 |
| `llama_model_loader::create_tensor()` | `src/llama-model-loader.cpp` | 1050 |
| `llama_model_loader::init_mappings()` | `src/llama-model-loader.cpp` | 1338 |
| `llama_model_loader::load_all_data()` | `src/llama-model-loader.cpp` | 1411 |
| `ggml_backend_alloc_ctx_tensors_from_buft()` | `ggml/src/ggml-alloc.c` | 1238 |
| `llama_init_from_model()` | `src/llama-context.cpp` | 3494 |
| `llama_context::llama_context()` | `src/llama-context.cpp` | 33 |
| `llama_context::sched_reserve()` | `src/llama-context.cpp` | 439 |
| `llama_model::create_memory()` | `src/llama-model.cpp` | 2010 |
| `llama_kv_cache::llama_kv_cache()` | `src/llama-kv-cache.cpp` | 80 |
| `llama_model_mapping()` | `src/llama-model.cpp` | 39 |
| `llama_prepare_model_devices()` | `src/llama.cpp` | 125 |
| `llama_model_create()` | `src/llama-model.cpp` | (calls mapping) |
| `llama_model_base::load_hparams()` | `src/llama-model.cpp` | 1030 |
| `llama_model_base::load_tensors()` | `src/llama-model.cpp` | 1216 |
| `<arch>::load_arch_tensors()` | `src/models/<arch>.cpp` | varies |
| `gguf_init_from_file()` | `ggml/src/gguf.cpp` | 979 |

---

## Timeline from the user's perspective

```
llama-cli / server process starts
  |
  +-- llama_model_load_from_file()
  |     parse GGUF header + KV metadata         ~milliseconds
  |     read hparams
  |     register all tensors, select backends
  |     allocate weights buffer on GPU           <-- first GPU malloc
  |     load weight data (mmap / file read / async upload)
  |                                              ~seconds (depends on model size and storage speed)
  |
  +-- llama_init_from_model()
  |     resolve n_ctx, n_seq_max
  |     allocate KV cache on GPU                 <-- second GPU malloc
  |     build + reserve worst-case graphs
  |     allocate compute scratch buffers          <-- third+ GPU malloc
  |     allocate output (logits) buffer on CPU
  |                                              ~milliseconds
  |
  +-- ready to accept inference requests
```
