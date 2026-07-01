# GGML Integration in llama.cpp

## How ggml is included

The `ggml/` directory is a **manually synced copy** of the upstream ggml library from
https://github.com/ggml-org/ggml. It is **not** a git submodule — there is no `.gitmodules`
file and `git submodule status` returns nothing. The source is vendored directly into the
llama.cpp repository and built in-tree via `add_subdirectory(ggml)` in the top-level
`CMakeLists.txt`.

The CMake option `LLAMA_USE_SYSTEM_GGML` allows linking against a separately installed
system libggml instead, but the default is always to build from the bundled source.

## Sync mechanism

Three files in `scripts/` manage keeping the local copy in sync with upstream:

| File | Purpose |
|---|---|
| `scripts/sync-ggml.sh` | Copies files from a local checkout of the ggml repo (`../ggml/`) into llama.cpp's `ggml/` folder |
| `scripts/sync-ggml-am.sh` | Applies patches in the reverse direction (llama.cpp -> ggml) |
| `scripts/sync-ggml.last` | Records the last synced upstream commit hash |

`sync-ggml.sh` copies CMakeLists, cmake modules, all `ggml/src/ggml*` sources, public
headers (`ggml*.h`, `gguf*.h`), and several test files (`test-opt.cpp`,
`test-quantize-fns.cpp`, `test-quantize-perf.cpp`, `test-backend-ops.cpp`).

The last synced upstream commit (as of 2026-07-01) is:
```
eced84c86f8b012c752c016f7fe789adea168e1e
```

## Git history

Periodic `sync : ggml` commits appear in the git log, made by the lead maintainer
(Georgi Gerganov). Only `scripts/sync-ggml.last` changes in these commits — the actual
file copies are done separately and appear as regular commits.

Both repos (`ggml-org/ggml` and `ggml-org/llama.cpp`) are under the same GitHub
organization and controlled by the same maintainer, which makes the manual sync workflow
practical. Changes can flow in both directions.

## Versioning

The bundled ggml has its own version tracked in `ggml/CMakeLists.txt`:
```
GGML_VERSION_MAJOR 0
GGML_VERSION_MINOR 15
GGML_VERSION_PATCH 3
```
