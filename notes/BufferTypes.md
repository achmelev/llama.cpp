# Buffer Types

A `ggml_backend_buffer_type_t` (typedef for `ggml_backend_buffer_type *`) is a
singleton object that represents one specific kind of memory on one specific device.
It is the identity of a memory region: knowing the buffer type tells you exactly
where the memory lives and how to allocate more of it.

---

## Internal structure

Defined in `ggml/src/ggml-backend-impl.h:31`:

```c
struct ggml_backend_buffer_type {
    struct ggml_backend_buffer_type_i  iface;   // function pointer table
    ggml_backend_dev_t                 device;  // owning device
    void *                             context; // backend-specific data (e.g. CUDA device index)
};
```

The `iface` is a vtable with these slots:

| Function | Purpose |
|---|---|
| `alloc_buffer(buft, size)` | Allocate a contiguous buffer — e.g. `cudaMalloc`, `malloc` |
| `get_alignment(buft)` | Required byte alignment for tensor addresses in this memory |
| `get_max_size(buft)` | Maximum single allocation size (optional, defaults to `SIZE_MAX`) |
| `get_alloc_size(buft, tensor)` | Bytes needed for this tensor, may exceed `ggml_nbytes` for padding (optional) |
| `is_host(buft)` | Whether CPU code can dereference the data pointer directly (optional, defaults to false) |

---

## Concrete buffer types

Each backend registers its own singleton instances. The most important ones:

### CUDA device buffer — `ggml_backend_cuda_buffer_type(device_id)`
(`ggml/src/ggml-cuda/ggml-cuda.cu:831`)

Allocates in GPU VRAM via `cudaMalloc`. One singleton per physical GPU — for two
GPUs there are two distinct objects: `cuda_buffer_types[0]` and
`cuda_buffer_types[1]`. The `device_id` in the context field distinguishes them.
`is_host = false`.

### CUDA host (pinned) buffer — `ggml_backend_cuda_host_buffer_type()`

Allocates in CPU RAM via `cudaMallocHost` — memory that is pinned (non-swappable)
and DMA-accessible by the GPU. Used for the async upload staging buffers during
weight loading and for the CPU-side compute scratch buffers when a GPU is present.
`is_host = true`.

### Metal buffer — `ggml_backend_metal_buffer_type_*()`
(`ggml/src/ggml-metal/ggml-metal.cpp`)

Several variants exist (shared, private, mapped) for Apple Silicon's unified memory
architecture. `shared` memory is accessible by both CPU and GPU without copying.

### CPU buffer — `ggml_backend_cpu_buffer_type()`
(`ggml/src/ggml-backend.cpp:2328`)

Plain `malloc`. `is_host = true`. Used for tensors that stay on CPU and for the
fallback when a GPU buffer type does not support a given op.

---

## How buffer types are used in tensor placement

The `buft_list_t` passed to `create_tensor` is an ordered list of buffer type
singletons — preferred (GPU) first, CPU as fallback:

```
buft_list = [ cuda_buffer_type(0),   <-- try GPU first
              cpu_host_buffer_type,   <-- pinned CPU
              cpu_buffer_type ]       <-- plain CPU
```

`select_weight_buft()` walks this list and returns the first entry whose device
can execute the op the tensor will be used for (probed via
`ggml_backend_dev_supports_op()`). The winning buffer type determines:

1. Which `ggml_context` in `ctx_map` the tensor stub is placed in.
2. Which `ggml_backend_buft_alloc_buffer()` call allocates the physical memory.
3. Where `tensor->data` points after allocation.

Because each physical GPU has its own distinct buffer type singleton, the buffer
type pointer *is* the device identity — no separate device tracking is needed.

---

## Relationship to `ggml_backend_buffer`

A buffer type is a *factory*. Calling `ggml_backend_buft_alloc_buffer(buft, size)`
produces a `ggml_backend_buffer` — the actual allocated memory region. The buffer
holds a back-pointer to its type (`buffer->buft`) so the runtime always knows what
kind of memory it is dealing with.

```
ggml_backend_buffer_type  (singleton, describes how to allocate)
        |
        | alloc_buffer(size)
        v
ggml_backend_buffer       (one per allocation, holds the actual memory)
        |
        | get_base()
        v
void * base               (raw pointer into GPU VRAM / pinned RAM / heap)
```

---

## Key locations

| Symbol | File | Line |
|---|---|---|
| `struct ggml_backend_buffer_type` | `ggml/src/ggml-backend-impl.h` | 31 |
| `struct ggml_backend_buffer` | `ggml/src/ggml-backend-impl.h` | 64 |
| `ggml_backend_cuda_buffer_type()` | `ggml/src/ggml-cuda/ggml-cuda.cu` | 831 |
| `ggml_backend_cpu_buffer_type()` | `ggml/src/ggml-backend.cpp` | 2328 |
| `ggml_backend_dev_host_buffer_type()` | `ggml/src/ggml-backend.cpp` | 609 |
| `ggml_backend_metal_buffer_type_*()` | `ggml/src/ggml-metal/ggml-metal.cpp` | 281 |
