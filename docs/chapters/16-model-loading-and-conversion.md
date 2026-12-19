# Chapter 16: Model loading and weight conversion

**Prerequisites:** chapters 9 (quantization), 11 (tokens, embedding, LM head), 12 (layer pieces).
**Blueprint coverage:** section 2 (memory and disk budgets), section 8 (loading pipeline, the `.tilexe` file, tokenizer), phase 8.

You have kernels and a compiler. Now you need the model's actual weights, in a form those kernels can read fast. (This phase needs only phase 1, so you can do it earlier for a change of pace.)

## Model source and files

**Hugging Face Hub** is a website that hosts models. Qwen3 is published there as a few files:

- `config.json`: the model's sizes (hidden size, layers, heads, `rope_theta`, …),
- tokenizer files,
- `*.safetensors`: the weights. **Safetensors** is a simple file format: a small header listing each tensor's name, shape and position, then the raw numbers.

`snapshot_download` fetches only the files you list:

```python
from huggingface_hub import snapshot_download
folder = snapshot_download("Qwen/Qwen3-0.6B",
                           allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
```

## Memory budget

The target laptop has 16 GB of RAM, shared with the GPU and the desktop. The 0.6B model is about 1.2 GB in bf16, so it fits easily, but the habit matters for bigger models (1.7B is 3.4 GB). The rule: **never hold two full copies**. So:

1. Open the safetensors file with **memory mapping**: the operating system lets you treat the file as if it were in memory, but only reads the parts you touch.
2. Process **one tensor at a time**: read it, convert it, write it out, let it go.

![Memory mapping: the file looks like it's in memory, but only touched parts are read](diagrams/16-memory-mapping.drawio.svg)

The safetensors library does the memory mapping for you:

```python
from safetensors import safe_open
with safe_open(path, framework="pt") as f:      # nothing is read yet
    for name in f.keys():
        w = f.get_tensor(name)                   # reads just this tensor
        ...                                      # convert, write out, then drop w
```

Keep peak memory under ~6 GB. If you try the 1.7B stretch goal, close the browser first.

## Tensor conversion

For each weight, by name (e.g. `model.layers.0.mlp.gate_proj.weight`):

1. Read the bf16 values.
2. Check the largest value fits in fp16 (chapter 9); warn if not.
3. Quantize to int8 with one fp16 scale per group of 128 (chapter 9), or keep fp16 in fp16 mode. Keep norm weights in fp32.
4. Quantize the tied embedding/LM head too.
5. Write it to the output file.

Then **verify**: re-read every tensor, dequantize, compare with the original. Write an error report: per-layer relative error, worst error, and a histogram of scales.

![Loading Qwen3: one tensor at a time, never two full copies](diagrams/16-loading-pipeline.drawio.svg)

## The .tilexe file format

Your own file format, written once and loaded fast every time after:

- a **JSON header**: where it came from, the config, quantization mode, group size, and a table of every tensor (name, shape, dtype, offset, size),
- the **tensor data**, each starting on a 4,096-byte boundary, so the file can be memory-mapped and handed straight to the GPU without copying.

Weights are stored as Hugging Face ships them: one row per output (N rows of K numbers each), with each row's K numbers side by side. That is chapter 2's `[K, N]` matrix turned on its side. GEMV then reads each row in order, and matmul reads K-slices with block reads (chapter 10).

![The .tilexe file: a JSON header, then each tensor on a 4,096-byte boundary](diagrams/16-tilexe-file.drawio.svg)

## The tokenizer and chat template

Load the tokenizer with `AutoTokenizer`. A chat model expects a specific text layout around your messages (who's speaking, where the reply starts). The **chat template** builds that for you: `apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)`. Turning thinking mode off keeps test answers short and comparable. Stop tokens come from `generation_config.json`.

## Build: phase 8

Download, read config (check it's `Qwen3ForCausalLM`), convert one tensor at a time, write the `.tilexe` file, verify, write the error report, and set up the tokenizer. Expose it as `tilexe convert Qwen/Qwen3-0.6B --dtype int8`, so other people convert the model on their own machine; never share the converted file.

**Done when (phase 8 gate):** packed 0.6B file, peak memory within budget, error report written.

## Review questions

- Why does memory mapping help you stay under the RAM budget?
- Why align each tensor to 4,096 bytes?
