# Split Modes

llama.cpp can distribute a model across multiple devices. The distribution strategy
is controlled by `--split-mode` (`llama_model_params.split_mode`) and
`--n-gpu-layers` (`params.n_gpu_layers`).

---

## The four modes

Defined in `include/llama.h`:

```cpp
LLAMA_SPLIT_MODE_NONE   = 0  // single GPU
LLAMA_SPLIT_MODE_LAYER  = 1  // split layers across GPUs (default)
LLAMA_SPLIT_MODE_ROW    = 2  // split layers + row-wise tensor parallelism
LLAMA_SPLIT_MODE_TENSOR = 3  // full tensor parallelism via Meta device
```

### `SPLIT_MODE_NONE`

All layers go to one GPU. `model->devices` has exactly one entry — the device
selected by `--main-gpu` (default index 0). If `main_gpu == -1`, all GPUs are
dropped and the model runs entirely on CPU.

### `SPLIT_MODE_LAYER` (default)

Layers are distributed across GPUs proportionally by free memory. The logic in
`llama_model_base::load_tensors()` (`src/llama-model.cpp:1278`) works as follows:

1. The first `n_layer - n_gpu_layers` layers stay on CPU (`i_gpu_start` cutoff).
2. The remaining layers are assigned to GPUs. With multiple GPUs, each GPU's share
   is proportional to its free memory at load time (or to an explicit
   `--tensor-split` ratio). A binary search on the cumulative split array maps each
   layer index to a device.
3. Input embeddings always stay on CPU (`dev_input` is always CPU).
4. The output layer follows the same split as the last repeating layer.

Each layer's weights live entirely on one device. The KV cache follows the same
per-layer assignment.

The result is stored in `pimpl->dev_layer[il]` — a per-layer `{dev, buft_list}`
record that `create_tensor()` reads when registering each weight tensor.

### `SPLIT_MODE_ROW`

Same layer assignment as `SPLIT_MODE_LAYER`, but additionally enables row-wise
tensor parallelism for `MUL_MAT` ops where the backend supports it. A single
weight matrix can be split across devices row-by-row, with each device computing
its share and results being reduced. Used for architectures where a single layer
is too large for one GPU.

### `SPLIT_MODE_TENSOR`

All GPUs are wrapped into a single virtual Meta device via `ggml_backend_meta_device`.
From the rest of the code's perspective there is only one device; the Meta backend
handles sharding tensors across the physical GPUs transparently. Only supported by
some architectures (the constructor throws if not implemented).

---

## `--n-gpu-layers N`

Controls how many layers (counting from the output end) are offloaded to GPU at all.

| Value | Effect |
|---|---|
| `0` | All layers on CPU |
| `N` (partial) | Last N layers on GPU, rest on CPU |
| `n_layer + 1` or `-1` | Fully offloaded (output layer counts as +1) |

Computed in `load_tensors()` as:
```cpp
const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
```

Layers `[0, i_gpu_start)` go to CPU; layers `[i_gpu_start, n_layer_all]` go to GPU.

---

## Device list construction

`llama_prepare_model_devices()` (`src/llama.cpp:125`) builds `model->devices` before
any tensor is registered. See `notes/ModelStartupWalkThrough.md` section 1.3 for
details.

---

## Key data structures

| Symbol | Location | Purpose |
|---|---|---|
| `model->devices` | `src/llama-model.h` | Ordered list of active backends |
| `pimpl->dev_layer[il]` | `src/llama-model.cpp:1297` | Per-layer device + buffer type list |
| `pimpl->dev_input` | `src/llama-model.cpp:1294` | Device for input/embedding tensors (always CPU) |
| `pimpl->dev_output` | `src/llama-model.cpp:1303` | Device for output/logit tensors |
| `llama_split_mode` | `include/llama.h:195` | Enum for the four modes |
