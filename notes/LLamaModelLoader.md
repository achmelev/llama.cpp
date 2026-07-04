# llama_model_loader

**Files:** `src/llama-model-loader.h`, `src/llama-model-loader.cpp` (1707 lines)

`llama_model_loader` is the bridge between GGUF files on disk and the ggml tensor
graph that the model runs on. It has two responsibilities: (1) parse GGUF metadata
and build an index of where every tensor lives on disk, and (2) later allocate those
tensors on the right device and load their weight data into them.

---

## Key data members

```cpp
struct llama_model_loader {
    // Files and their parsed GGUF metadata
    llama_files   files;        // one per shard (usually just one)
    llama_mmaps   mappings;     // mmap handles, one per file (if use_mmap)
    gguf_context* metadata;     // GGUF KV pairs + tensor descriptors of shard 0

    // Tensor index: name -> (file index, byte offset, ggml_tensor* stub)
    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;

    // KV metadata accessors
    LLM_KV  llm_kv;      // arch-aware key resolver, e.g. "llama.context_length"
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;

    // Per-buffer-type ggml_contexts for the destination tensors
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;

    // Per-tensor user-supplied buffer type overrides (regex pattern matching)
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    bool use_mmap;
    bool use_direct_io;
    bool check_tensors;  // if true, validate row data after loading
    bool no_alloc;
};
```

`llama_tensor_weight` (nested struct) holds everything needed to locate one tensor:
```cpp
struct llama_tensor_weight {
    uint16_t      idx;    // which shard file
    size_t        offs;   // byte offset = gguf_get_data_offset() + gguf_get_tensor_offset()
    ggml_tensor * tensor; // the empty stub from gguf_init_from_file (shape/type, data=null)
};
```

---

## Construction: parsing GGUF and building the tensor index

The constructor handles three different input modes:

### Mode 1: filename (normal case)

```cpp
gguf_init_params params = { /*.no_alloc=*/ true, /*.ctx=*/ &ctx };
metadata = gguf_init_from_file(fname.c_str(), params);
```

This reads the GGUF header into memory (`no_alloc=true` — no weight data yet) and
populates `ctx` with empty `ggml_tensor` stubs. The constructor then:

1. Reads `"general.architecture"` from the KV pairs and initialises `llm_kv` with the
   detected architecture so all subsequent key lookups use the right prefix.
2. Walks all tensor stubs in `ctx` and for each one computes its absolute file offset:
   ```cpp
   offs = gguf_get_data_offset(metadata) + gguf_get_tensor_offset(metadata, tensor_idx);
   ```
   This offset + the shard file index is stored in `weights_map` keyed by tensor name.

### Mode 2: multi-shard (split files)

If the KV key `split_count > 1`, the constructor repeats the above for each additional
shard file (named `model-00002-of-00004.gguf` etc.). All tensors from all shards go
into the same `weights_map` with their respective file index (`w.idx`) set correctly.
A sanity check verifies that the total number of tensors matches `split_tensors_count`.

### Mode 3: `FILE*` pointer

Uses `gguf_init_from_file_ptr` instead of `gguf_init_from_file`. Otherwise identical
to mode 1. Used when the caller already has an open file handle.

### Mode 4: externally provided metadata

If `metadata` is passed in directly (non-null) and no filename or FILE* is given, the
constructor skips parsing entirely and just sets up `llm_kv` from the existing context.
Used by the quantization tool.

### Post-construction state

After the constructor returns:
- `metadata` holds the complete KV store in memory
- `weights_map` is a complete name -> (file, offset, stub) index for all tensors
- No weight data has been read yet
- The file(s) remain open (`files` holds the handles)

The constructor also guesses the quantization type (`ftype`) by counting which
`ggml_type` appears most frequently across all tensors, then logs all KV pairs and
tensor type counts to the info log.

---

## KV metadata access

`llama_model_loader` provides template helpers that wrap the two-step GGUF lookup
pattern (`gguf_find_key` + typed getter) and add two features on top:

**`get_key<T>(llm_kv_enum, result, required)`**
- Checks `kv_overrides` first (user-supplied runtime overrides)
- Falls through to `GGUFMeta::GKV<T>::set()` which calls `gguf_find_key` + the
  matching `gguf_get_val_*` for type `T`
- If `required=true` and the key is absent, throws

**`get_arr<T>(key, vector<T>, required)`**
- Reads an array-typed KV entry into a `std::vector` or `std::array`
- Handles numeric arrays (raw memcpy from `gguf_get_arr_data`) and string arrays
  (iterates `gguf_get_arr_str`)

**`get_key_or_arr`**
- Reads either a scalar or an array of length `n`, broadcasting the scalar to all `n`
  positions if it is a scalar. Used for parameters that may be uniform or per-layer.

The `GGUFMeta::GKV<T>` template (defined at the top of the .cpp) maps C++ types to
the correct `gguf_get_val_*` at compile time, so the correct getter is always called
without any runtime type dispatch.

---

## `create_tensor`: allocating destination tensors

Called by architecture-specific graph builders in `llama-model.cpp` once for every
weight tensor. It performs three jobs:

**1. Select the buffer type**

Each tensor has a `llm_tensor_info` entry (from `LLM_TENSOR_INFOS` in
`llama-arch.cpp`) that specifies:
- Which layer category it belongs to: `INPUT`, `OUTPUT`, or `REPEATING`
- Which ggml op it will be used with: `MUL_MAT`, `GET_ROWS`, `ADD`, `ROPE`, etc.

The loader uses `weight_buft_supported()` to probe each candidate buffer type
(GPU first, CPU as fallback) by constructing a dummy op graph and calling
`ggml_backend_dev_supports_op()`. The first buffer type that supports the op wins.

User-supplied `tensor_buft_overrides` (regex patterns -> buffer type) are checked
first and bypass the automatic selection.

If the selected buffer type differs from the preferred one (e.g., a quantized type
not supported on GPU falls back to CPU), the tensor is counted as "moved" and a
debug message is logged after `done_getting_tensors()`.

**2. Get or create a ggml_context for that buffer type**

`ctx_map` keeps one `ggml_context` per buffer type. On first use for a given buffer
type, a new context is created with `no_alloc=true` (enough space for tensor
overhead only — no data allocation).

**3. Duplicate the stub tensor into the target context**

```cpp
struct ggml_tensor * tensor = ggml_dup_tensor(ctx, cur);
ggml_set_name(tensor, ggml_get_name(cur));
```

This creates a new `ggml_tensor` with the same shape and type in the right context,
still with `data=nullptr`. The actual buffer allocation happens later when
`ggml_backend_alloc_ctx_tensors` is called (outside the loader).

**Flags:**
- `TENSOR_NOT_REQUIRED` — return null instead of throwing if tensor is absent
- `TENSOR_DUPLICATED` — some models reuse the token embedding as output; this flag
  causes the tensor to be looked up in the output buffer type's context and reused
  if already present
- `TENSOR_SKIP` — tensor exists in the file but is unused; logged as a warning
- `TENSOR_SKIP_IF_VIRTUAL` — skip for virtual (no-file) mode

`create_tensor_as_view` is a variant that creates a `ggml_view_4d` into a base tensor
at a given offset, used when one GGUF tensor covers multiple logical tensors.

`done_getting_tensors()` is called after all tensors have been created. It verifies the
count matches `n_tensors` and logs any buffer type fallbacks that occurred.

---

## `init_mappings`: setting up mmap

If `use_mmap` is enabled, this method memory-maps all shard files via `llama_mmap`.
It optionally prefetches the entire file into the page cache (`prefetch=-1`), and
optionally wires up `llama_mlock` handles to prevent mapped pages from being swapped
out.

It also computes `size_data` (total bytes across all tensors) used for progress
reporting during `load_all_data`.

Must be called before `load_all_data`.

---

## `load_all_data`: loading weight bytes into device buffers

Iterates all `ggml_tensor` objects in the provided `ggml_context` and loads each
one's data. For each tensor it looks up the `llama_tensor_weight` entry in
`weights_map` to find the file and byte offset.

Three loading strategies are used depending on configuration:

### Strategy 1: mmap (zero-copy CPU)

```cpp
uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;
ggml_backend_tensor_alloc(buf_mmap, cur, data);
```

The tensor's data pointer is set directly into the mapped file region. No copying
occurs for CPU tensors. After all tensors are loaded, the header and unused
file regions are unmapped via `mapping->unmap_fragment()`.

### Strategy 2: read + sync copy (CPU buffer or no mmap)

```cpp
file->seek(weight->offs, SEEK_SET);
file->read_raw(cur->data, n_size);
```

For host-memory (CPU) buffers without mmap: reads directly into the allocated buffer.

### Strategy 3: read + async GPU upload

For GPU tensors without mmap: reads data in chunks into pinned host memory buffers
(allocated via `ggml_backend_dev_host_buffer_type`), then uploads to GPU asynchronously
using `ggml_backend_tensor_set_async` + `ggml_backend_event_record`. Uses 4 rotating
pinned buffers (each 64MB) to pipeline I/O and GPU transfer. Waits for each previous
upload to complete before reusing a buffer slot.

This path is only activated when the device supports async, host buffers, and events
(`props.caps.async && props.caps.host_buffer && props.caps.events`).

**Optional validation:** if `check_tensors=true`, each tensor's data is validated
with `ggml_validate_row_data` (checks for NaN/Inf in float types, valid quantized
block structure, etc.) using `std::async` for parallelism. All futures are joined
at the end and any failures throw.

**Progress callback:** the caller can supply a `llama_progress_callback` which is
invoked after each tensor with `size_done / size_data`. Returning `false` from the
callback cancels loading.

`load_data_for(tensor)` is a simpler single-tensor variant used by older code paths
that don't use the backend allocation system.

---

## Summary: the full loading sequence

```
Constructor
  gguf_init_from_file()       -- parse header, get KV + tensor stubs
  build weights_map           -- name -> (file_idx, byte_offset, stub)

llama-model.cpp reads hparams
  get_key(LLM_KV_CONTEXT_LENGTH, ...)  -- gguf_find_key + gguf_get_val_u32

llama-model.cpp calls create_tensor() for each weight
  select buffer type          -- probe ops on each backend candidate
  ggml_dup_tensor()           -- create destination tensor stub in ctx_map[buft]

ggml_backend_alloc_ctx_tensors()      -- actual GPU/CPU memory allocation (outside loader)

init_mappings()               -- mmap all shard files

load_all_data()
  for each tensor:
    mmap path:    point tensor->data into mapped file region (zero-copy)
    CPU path:     file->read_raw() into allocated buffer
    GPU path:     chunked read -> pinned host buffer -> async GPU upload
```
