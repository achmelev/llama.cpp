# GGUF Metadata Keys

## At the format level: plain strings

GGUF metadata keys are plain strings at the binary level. The format has no concept of
namespacing, architecture prefixes, or key schemas — it is a flat key-value store where
both keys and values are just bytes. The GGUF parser treats all keys identically.

## The naming convention

Model converters (Python side) and the C++ loader share an implicit naming convention:
keys are prefixed with a short architecture name, separated by a dot:

```
"llama.context_length"
"qwen2.context_length"
"gemma3.attention.head_count"
```

Universal keys that apply to all architectures use the `general.*` prefix instead:

```
"general.architecture"
"general.name"
"general.quantization_version"
```

This convention is not enforced by the format. It is simply a shared agreement between
the writers (conversion scripts) and the readers (C++ model loader).

## How the C++ side handles the convention

In `src/llama-arch.cpp` there are two static lookup tables:

- **`LLM_ARCH_NAMES`** — maps each `llm_arch` enum value to its short string:
  `LLM_ARCH_LLAMA -> "llama"`, `LLM_ARCH_QWEN2 -> "qwen2"`, etc.

- **`LLM_KV_NAMES`** — maps each `llm_kv` enum value to a format string:
  - `LLM_KV_CONTEXT_LENGTH -> "%s.context_length"` (architecture-specific)
  - `LLM_KV_GENERAL_ARCHITECTURE -> "general.architecture"` (universal, no `%s`)

The `LLM_KV` struct combines them at runtime via `operator()`:

```cpp
std::string LLM_KV::operator()(llm_kv kv) const {
    return ::format(LLM_KV_NAMES.at(kv), LLM_ARCH_NAMES.at(arch));
}
```

So `llm_kv(LLM_KV_CONTEXT_LENGTH)` on a LLaMA model produces `"llama.context_length"`,
and on a Qwen2 model produces `"qwen2.context_length"`. The resulting string is what
gets passed to `gguf_find_key()`.

`llama_model_loader` stores an `LLM_KV` instance initialised with the detected
architecture so all `get_key(LLM_KV_CONTEXT_LENGTH, ...)` calls automatically resolve
to the right prefixed string.

## What the convention restricts

The architecture prefix convention implies that a key belongs to exactly one architecture
namespace. A LLaMA model file would never contain `"qwen2.context_length"`, and the
loader would never look for it when loading a LLaMA model.

That is the only restriction the convention imposes. It says nothing about:
- Value types (uint32, float, string, array, ...)
- Whether a key is required or optional
- What the value means semantically

All of that is implicit shared knowledge between the converter and the loader. There is
no schema validation in the GGUF format. If a converter writes `"llama.context_length"`
as a string instead of a uint32, the parser accepts it without complaint — only the
`gguf_get_val_u32` call in the loader will abort at runtime on type mismatch.
