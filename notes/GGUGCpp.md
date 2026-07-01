# GGUF Low-Level Format Parser: gguf.h / gguf.cpp

**Files:**
- `ggml/include/gguf.h` — public C API (210 lines)
- `ggml/src/gguf.cpp` — implementation (1688 lines, C++)
- **Maintainer:** Johannes Gaessler (@JohannesGaessler)

---

## Binary Format (as specified at the top of gguf.h)

```
1. Magic:        4 bytes "GGUF"
2. Version:      uint32_t  (current: 3; v1 no longer supported)
3. n_tensors:    int64_t   (number of tensors)
4. n_kv:         int64_t   (number of key-value pairs)
5. KV pairs:     for each:
     key:        uint64_t length + chars (no null terminator)
     value type: int32_t (gguf_type enum)
     if ARRAY:
       element type: int32_t (gguf_type)
       n elements:   uint64_t
       elements:     binary rep of each
     else:
       value:        binary rep
6. Tensor info:  for each:
     name:       uint64_t length + chars
     n_dims:     uint32_t
     dims:       int64_t per dimension
     data type:  int32_t (ggml_type enum)
     offset:     uint64_t (from start of data section)
7. Padding:      to alignment boundary
8. Tensor data:  binary blob (each tensor followed by padding)
```

**Key encoding rules:**
- All enums are `int32_t` on disk
- `bool` is `int8_t` on disk (always, on all platforms)
- Strings: `uint64_t` byte length + raw chars, no null terminator
- Alignment defaults to 32 bytes; overridden by `"general.alignment"` KV key (must be power of 2)
- Tensor data offsets within the blob are each a multiple of alignment
- Endianness: the version field is used to detect mismatches (v3 byte-swapped reads as 0x30000000)

---

## Constants and Types

```c
#define GGUF_MAGIC            "GGUF"
#define GGUF_VERSION          3
#define GGUF_DEFAULT_ALIGNMENT 32
#define GGUF_KEY_GENERAL_ALIGNMENT "general.alignment"
```

**`enum gguf_type`** — types that can appear as KV values:

| Enumerator | Value | C type |
|---|---|---|
| `GGUF_TYPE_UINT8` | 0 | `uint8_t` |
| `GGUF_TYPE_INT8` | 1 | `int8_t` |
| `GGUF_TYPE_UINT16` | 2 | `uint16_t` |
| `GGUF_TYPE_INT16` | 3 | `int16_t` |
| `GGUF_TYPE_UINT32` | 4 | `uint32_t` |
| `GGUF_TYPE_INT32` | 5 | `int32_t` |
| `GGUF_TYPE_FLOAT32` | 6 | `float` |
| `GGUF_TYPE_BOOL` | 7 | `int8_t` (on disk) |
| `GGUF_TYPE_STRING` | 8 | length-prefixed chars |
| `GGUF_TYPE_ARRAY` | 9 | container (not a leaf value) |
| `GGUF_TYPE_UINT64` | 10 | `uint64_t` |
| `GGUF_TYPE_INT64` | 11 | `int64_t` |
| `GGUF_TYPE_FLOAT64` | 12 | `double` |

`GGUF_TYPE_COUNT = 13` is enforced by `static_assert` in gguf.cpp.

---

## Public C API (gguf.h)

### Opaque context

```c
struct gguf_context;   // opaque, allocated on the heap
```

### Init params

```c
struct gguf_init_params {
    bool no_alloc;            // if true: parse metadata only, skip reading tensor data
    struct ggml_context **ctx; // if non-NULL: create a ggml_context and allocate tensors in it
};
```

### Reader callback

```c
typedef size_t (*gguf_reader_callback_t)(void *userdata, void *output, uint64_t offset, size_t len);
```

Used by `gguf_init_from_callback` to abstract arbitrary data sources (network streams, custom I/O, etc.).

### Construction / destruction

```c
struct gguf_context * gguf_init_empty(void);
struct gguf_context * gguf_init_from_file(const char *fname, struct gguf_init_params params);
struct gguf_context * gguf_init_from_file_ptr(FILE *file, struct gguf_init_params params);
struct gguf_context * gguf_init_from_buffer(const void *data, size_t size, struct gguf_init_params params);
struct gguf_context * gguf_init_from_callback(gguf_reader_callback_t cb, void *userdata,
                                               size_t max_chunk_read, uint64_t max_expected_size,
                                               struct gguf_init_params params);
void gguf_free(struct gguf_context *ctx);
```

All four init variants converge on the same internal `gguf_init_from_reader()` function after wrapping their I/O source in a `gguf_reader_callback_t`.

### File-level queries

```c
uint32_t gguf_get_version    (const struct gguf_context *ctx);
size_t   gguf_get_alignment  (const struct gguf_context *ctx);
size_t   gguf_get_data_offset(const struct gguf_context *ctx); // start of tensor blob
```

### KV metadata queries

```c
int64_t      gguf_get_n_kv   (const struct gguf_context *ctx);
int64_t      gguf_find_key   (const struct gguf_context *ctx, const char *key); // -1 if not found
const char * gguf_get_key    (const struct gguf_context *ctx, int64_t key_id);
enum gguf_type gguf_get_kv_type (const struct gguf_context *ctx, int64_t key_id); // GGUF_TYPE_ARRAY if array
enum gguf_type gguf_get_arr_type(const struct gguf_context *ctx, int64_t key_id); // element type
```

Typed scalar accessors (abort on type mismatch):
```c
uint8_t      gguf_get_val_u8  (ctx, key_id);
int8_t       gguf_get_val_i8  (ctx, key_id);
uint16_t     gguf_get_val_u16 (ctx, key_id);
int16_t      gguf_get_val_i16 (ctx, key_id);
uint32_t     gguf_get_val_u32 (ctx, key_id);
int32_t      gguf_get_val_i32 (ctx, key_id);
float        gguf_get_val_f32 (ctx, key_id);
uint64_t     gguf_get_val_u64 (ctx, key_id);
int64_t      gguf_get_val_i64 (ctx, key_id);
double       gguf_get_val_f64 (ctx, key_id);
bool         gguf_get_val_bool(ctx, key_id);
const char * gguf_get_val_str (ctx, key_id);
const void * gguf_get_val_data(ctx, key_id); // raw pointer for non-string scalars
```

Array accessors:
```c
size_t       gguf_get_arr_n   (ctx, key_id);          // number of elements
const void * gguf_get_arr_data(ctx, key_id);           // raw pointer to element array (non-string)
const char * gguf_get_arr_str (ctx, key_id, size_t i); // i-th string element
```

### Tensor metadata queries

```c
int64_t        gguf_get_n_tensors    (ctx);
int64_t        gguf_find_tensor      (ctx, const char *name); // -1 if not found
size_t         gguf_get_tensor_offset(ctx, int64_t tensor_id);
const char *   gguf_get_tensor_name  (ctx, int64_t tensor_id);
enum ggml_type gguf_get_tensor_type  (ctx, int64_t tensor_id);
size_t         gguf_get_tensor_size  (ctx, int64_t tensor_id);
```

### KV mutation

```c
int64_t gguf_remove_key(ctx, const char *key); // returns prior id, -1 if absent

// set or add (overwrites if key exists, new pair always goes to back)
void gguf_set_val_u8  (ctx, key, uint8_t);
void gguf_set_val_i8  (ctx, key, int8_t);
// ... (all types)
void gguf_set_val_str (ctx, key, const char *);
void gguf_set_arr_data(ctx, key, enum gguf_type, const void *data, size_t n);
void gguf_set_arr_str (ctx, key, const char **data, size_t n);
void gguf_set_kv      (ctx, const struct gguf_context *src); // copy all KV from src
```

The special key `"general.alignment"` is validated on write: must be `uint32_t` and a power of 2.

### Tensor mutation

```c
void gguf_add_tensor    (ctx, const struct ggml_tensor *); // name must be unique
void gguf_set_tensor_type(ctx, const char *name, enum ggml_type); // recalculates all subsequent offsets
void gguf_set_tensor_data(ctx, const char *name, const void *data);
```

### Writing

Three patterns are supported (documented in gguf.h):

1. **Single pass** — write everything at once:
   ```c
   gguf_write_to_file(ctx, fname, /*only_meta=*/false);
   ```

2. **Meta then append data** — write header first, then append tensor data:
   ```c
   gguf_write_to_file(ctx, fname, /*only_meta=*/true);
   // then fopen in "ab" mode and write tensor data manually
   ```

3. **Data first, meta second** — pre-allocate space for header, write data, then fill in header:
   ```c
   size_t size_meta = gguf_get_meta_size(ctx);
   // fseek past header, write data, then rewind and write header via gguf_get_meta_data()
   ```

API:
```c
bool   gguf_write_to_file    (ctx, const char *fname, bool only_meta);
bool   gguf_write_to_file_ptr(ctx, FILE *file,         bool only_meta);
size_t gguf_get_meta_size    (ctx);         // size of header + KV + tensor info + padding
void   gguf_get_meta_data    (ctx, void *); // write meta to caller-allocated buffer
```

---

## Internal Implementation (gguf.cpp)

### Internal data structures

**`struct gguf_kv`** (private) — one KV pair:
```cpp
struct gguf_kv {
    std::string key;
    bool is_array;
    enum gguf_type type;
    std::vector<int8_t> data;          // raw bytes for non-string types
    std::vector<std::string> data_string; // strings stored separately
};
```
Strings are stored separately from numeric types because they have variable size. Template constructors use `type_to_gguf_type<T>` to map C++ types to `gguf_type` at compile time.

**`struct gguf_tensor_info`** (private):
```cpp
struct gguf_tensor_info {
    struct ggml_tensor t;  // reuses the ggml_tensor struct to hold name, shape, type, strides
    uint64_t offset;       // byte offset from start of data blob, multiple of alignment
};
```

**`struct gguf_context`** (private):
```cpp
struct gguf_context {
    uint32_t version = GGUF_VERSION;
    std::vector<struct gguf_kv> kv;
    std::vector<struct gguf_tensor_info> info;
    size_t alignment = GGUF_DEFAULT_ALIGNMENT;
    size_t offset = 0;   // file offset where data blob begins
    size_t size   = 0;   // total size of data blob in bytes
    void * data   = nullptr; // pointer to tensor data (if loaded)
};
```

### The reader abstraction (`struct gguf_reader`)

All parsing goes through a single `gguf_reader` struct that wraps a `gguf_reader_callback_t`. It tracks the current offset and remaining bytes, and provides typed `read<T>()` helpers:

- `read(T &dst)` — reads `sizeof(T)` bytes
- `read(std::vector<T> &dst, size_t n)` — reads n elements with bounds checks
- `read(bool &dst)` — reads an `int8_t`, converts to bool
- `read(enum ggml_type &dst)` / `read(enum gguf_type &dst)` — reads `int32_t`, casts
- `read(std::string &dst)` — reads `uint64_t` length, then that many bytes; validates against `GGUF_MAX_STRING_LENGTH` (1 GB)
- `tell()` / `seek(absolute_offset)` — position tracking
- `read_raw()` (private) — the actual callback dispatch; handles chunked reads via `max_chunk_read`

Safety limits:
- `GGUF_MAX_STRING_LENGTH = 1 << 30` (1 GB)
- `GGUF_MAX_ARRAY_ELEMENTS = 1 << 30` (1 billion elements)

Three concrete callback wrappers are provided:
- `gguf_file_reader_callback` — wraps a `FILE *`, seeks with `fseeko`/`_fseeki64`
- `gguf_buffer_reader_callback` — wraps a `const void *` + size in memory
- `gguf_reader_callback_t` — user-supplied (for `gguf_init_from_callback`)

### Parsing sequence: `gguf_init_from_reader()`

This is the single internal function that all public init functions call. The parse is strictly sequential:

1. **Magic** — reads 4 chars, compares to `"GGUF"` byte by byte
2. **Version** — reads `uint32_t`; rejects 0, v1, versions > 3; detects endian mismatch via `(version & 0x0000FFFF) == 0`
3. **n_tensors / n_kv** — reads both as `int64_t`; bounds-checks against `SIZE_MAX`
4. **KV pairs** — for each:
   - Read key string; check for duplicates
   - Read type as `int32_t`
   - If `GGUF_TYPE_ARRAY`: read element type + count
   - Dispatch to `gguf_read_emplace_helper<T>()` via switch on type
   - After all pairs: look up `"general.alignment"`, validate it is power of 2
5. **Tensor info** — for each:
   - Read name; check length < `GGML_MAX_NAME`; check for duplicates
   - Read `n_dims` (uint32_t); validate <= `GGML_MAX_DIMS`
   - Read each dimension as `int64_t`; check non-negative; check total element count fits `int64_t`
   - Read type as `int32_t`; validate in range; check row size divisible by block size
   - Calculate byte strides (`nb[]`) from shape and type
   - Read data offset as `uint64_t`
6. **Alignment padding** — seek to `GGML_PAD(current_offset, alignment)`
7. **Record data section start** in `ctx->offset`
8. **Validate tensor offsets** — each tensor's offset must equal the running cumulative size (contiguity check)
9. **Optional tensor data loading** (if `params.ctx != nullptr`):
   - If `no_alloc`: create a `ggml_context` with only tensor overhead, create empty `ggml_tensor` objects (no data pointers)
   - If not `no_alloc`: allocate a single `GGML_TYPE_I8` tensor spanning the whole blob, read all data into it, then create individual tensors pointing into it via `cur->data = blob + info.offset`

### The writer abstraction (`struct gguf_writer_base`)

Writing mirrors reading via a polymorphic base class with two concrete subclasses:

- **`gguf_writer_buf`** — writes into a `std::vector<int8_t>`
- **`gguf_writer_file`** — writes directly to a `FILE *`

Both share the same `gguf_write_out()` template function which writes in order: magic, version, n_tensors, n_kv, all KV pairs, all tensor metadata, alignment padding, then (if `!only_meta`) all tensor data (fetched from GPU backend if needed via `ggml_backend_tensor_get`).

The `pad()` method writes zero bytes until `written_bytes % alignment == 0`.

`gguf_get_meta_size()` and `gguf_get_meta_data()` both work by running `gguf_writer_buf` with `only_meta=true` into a temporary buffer — there is no separate size-counting path.

### Error handling

- All parse errors are logged via `GGML_LOG_ERROR` and return `nullptr` after calling `gguf_free`
- Type mismatch on accessor calls triggers `GGML_ASSERT` (abort)
- Adding a duplicate tensor name triggers `GGML_ABORT`
- Write errors on the file writer throw `std::runtime_error`, caught in `gguf_write_to_file_ptr` which returns `false`
- `GGML_ASSERT` is used pervasively for internal consistency, not for user-input validation

---

## Usage

### Key principle: parse once, query in memory

After `gguf_init_from_file` returns, all KV metadata is fully parsed and held in memory inside the `gguf_context`. There is no further file I/O when querying KV pairs or tensor metadata — you are querying in-memory data structures. The file is only read again later when loading the actual tensor weight data (which is a separate step, handled by `llama_model_loader::load_all_data`).

### Reading a metadata value

The API is index-based. Every lookup is a two-step pattern:

```c
// Step 1: find the key by name, get an integer index (-1 if absent)
int64_t key_id = gguf_find_key(ctx, "general.architecture");

// Step 2: use the index with the typed getter
const char * arch = gguf_get_val_str(ctx, key_id);
```

The typed getters (`gguf_get_val_str`, `gguf_get_val_u32`, etc.) abort if the wrong type is used for a given key, so callers must know or check the type first via `gguf_get_kv_type(ctx, key_id)`.

### How llama_model_loader wraps this

`llama_model_loader` (in `src/llama-model-loader.cpp`) wraps the two-step pattern in a `get_key<T>()` template method:

```cpp
template<typename T>
bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
    // checks a user-supplied override map first, then falls through to GGUF
    const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);
    if (required && !found) {
        throw std::runtime_error(...);
    }
    return found;
}
```

The `GKV<T>` template (defined in the same file) maps each C++ type to the correct `gguf_get_val_*` function at compile time, so callers just write:

```cpp
uint32_t n_ctx;
ml.get_key(LLM_KV_CONTEXT_LENGTH, n_ctx);  // calls gguf_get_val_u32 internally
```

`LLM_KV_CONTEXT_LENGTH` is an enum value that converts to the string key `"llama.context_length"` via the `llm_kv()` helper in `src/llama-arch.cpp`.

### Two-phase model loading

The GGUF parser is used in two distinct phases:

**Phase 1 — parse metadata only** (`no_alloc = true`):

```c
struct ggml_context * ctx = NULL;
struct gguf_init_params params = {
    /*.no_alloc = */ true,  // do not read tensor weight data
    /*.ctx      = */ &ctx,  // create empty ggml_tensor stubs here
};
struct gguf_context * metadata = gguf_init_from_file(fname, params);
```

This reads the entire header section (KV pairs + tensor descriptors) and creates empty `ggml_tensor` stubs in `ctx` — structs with name, shape, type, and strides filled in, but `data = nullptr`. No weight bytes are read.

The loader immediately uses `metadata` to read model hyperparameters (architecture, n_layers, n_heads, vocab size, etc.) and builds a `weights_map` of tensor name -> file byte offset using:

```c
gguf_get_data_offset(metadata)   // where the data blob starts in the file
+ gguf_get_tensor_offset(metadata, tensor_id)  // offset of this tensor within the blob
```

**Phase 2 — load tensor data** (`load_all_data`):

This phase is **outside the GGUF parser interface entirely**. Using the pre-computed offsets from `weights_map`, `llama_model_loader` either:
- Memory-maps the file and sets `tensor->data` to point directly into the mapped region (zero-copy), or
- Reads each tensor's bytes from the file at the stored offset into a GPU/CPU backend buffer

This is done with standard file I/O and the ggml backend API directly. The GGUF parser is never called again.

The only case where the parser itself loads tensor data is when `no_alloc = false` is passed to `gguf_init_from_file`. Then the parser reads the entire data blob into a single allocation and wires `tensor->data` pointers into it. However, `llama_model_loader` never uses this mode — it always passes `no_alloc = true` because it needs to control which device (CPU, CUDA, Metal, etc.) each tensor is allocated on.

### When no_alloc = false is used

`no_alloc = false` is used by offline tools that need the raw weight bytes in CPU memory immediately, without going through the backend allocation system. Known uses in the codebase:

| File | Purpose |
|---|---|
| `examples/gguf-hash/gguf-hash.cpp` | Hashes GGUF file content (xxh64, sha256, etc.) — needs all tensor data in memory to compute the hash |
| `common/imatrix-loader.cpp` | Loads an importance matrix file (small GGUF with per-tensor statistics used during quantization) |
| `tools/imatrix/imatrix.cpp` | Importance matrix computation tool |
| `examples/gguf/gguf.cpp` | GGUF inspection/dump tool — needs data to display or copy tensor contents |
| `src/llama-quant.cpp` | Quantization tool — reads source model weights fully into CPU memory to requantize and write a new GGUF file |
| `tests/test-gguf.cpp` | Tests verifying round-trip write/read correctness of tensor data |

The common thread: these are all tools that process weight bytes on the CPU (hashing, quantizing, inspecting). None are doing inference, so they have no need for backend-aware allocation.
