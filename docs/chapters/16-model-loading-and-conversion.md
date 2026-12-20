# Chapter 16: Model loading and weight conversion

*You need: chapters 9, 11 and 12. Blueprint: sections 2 and 8, phase 8.*

You have kernels. Now you need the model's actual weights, in a form those kernels can read fast. (This phase needs only phase 1, so you can do it early for a change of pace.)

## Where the model lives

The **Hugging Face Hub** is a website that hosts models. Qwen3 is published there as a few files:

- `config.json`: the model's sizes (hidden size, layers, heads, `rope_theta`, …);
- the tokenizer files;
- `*.safetensors`: the weights, in **safetensors**, a simple format: a small header listing each tensor's name, shape and position, then the raw numbers.

`snapshot_download` fetches only the files you ask for:

```python
from huggingface_hub import snapshot_download
folder = snapshot_download("Qwen/Qwen3-0.6B",
                           allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt"])
```

## Never two copies at once

The laptop has 16 GB of RAM, shared with the GPU and the desktop. The 0.6B model is about 1.2 GB in bf16 and fits easily, but the habit matters for bigger models (1.7B is 3.4 GB). The rule: **never hold two full copies**.

1. Open the file with **memory mapping**: the operating system lets you treat the file as if it were in memory, but reads only the parts you touch.
2. Handle **one tensor at a time**: read it, convert it, write it, let it go.

![Memory mapping: the file looks like it's in memory, but only touched parts are read](diagrams/16-memory-mapping.drawio.svg)

The safetensors library does the mapping for you:

```python
from safetensors import safe_open
with safe_open(path, framework="pt") as f:      # nothing is read yet
    for name in f.keys():
        w = f.get_tensor(name)                   # reads just this tensor
        ...                                      # convert, write out, then drop w
```

Keep peak memory under about 6 GB. If you try 1.7B, close the browser first.

## Converting each tensor

For each weight, by name (for example `model.layers.0.mlp.gate_proj.weight`):

1. Read the bf16 values.
2. Check the largest fits in fp16 (chapter 9); warn if not.
3. Quantize to int8 with one fp16 scale per group of 128, or store fp16 in fp16 mode. Keep normalization weights in fp32.
4. Quantize the tied embedding and LM head too.
5. Write it out.

Then **verify**: read every tensor back, dequantize, compare with the original, and write an error report (per-layer relative error, worst error, and a histogram of scales).

![Loading Qwen3: one tensor at a time, never two full copies](diagrams/16-loading-pipeline.drawio.svg)

## The .tilexe file

Your own format, written once and loaded fast ever after:

- a **JSON header**: the source, the config, quantization mode, group size, and a table of every tensor (name, shape, dtype, offset, size);
- the **tensor data**, each tensor starting on a 4,096-byte boundary, so the file can be memory-mapped and handed straight to the GPU without copying.

Weights stay as Hugging Face ships them: one row per output, N rows of K numbers, each row's numbers side by side. That's chapter 2's `[K, N]` matrix turned on its side. GEMV then reads each row in order, and matmul reads slices of K with block reads.

![The .tilexe file: a JSON header, then each tensor on a 4,096-byte boundary](diagrams/16-tilexe-file.drawio.svg)

## Talking to a chat model

A chat model expects a particular text layout around your messages: who is speaking, and where the reply begins. The **chat template** builds it: `apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)`, using the tokenizer loaded with `AutoTokenizer`. Turning "thinking" off keeps test answers short and comparable. The tokens that end a reply come from `generation_config.json`.

## Build: phase 8

Download, read the config (check it says `Qwen3ForCausalLM`), convert one tensor at a time, write the `.tilexe` file, verify it, write the error report, and set up the tokenizer. Expose it as `tilexe convert Qwen/Qwen3-0.6B --dtype int8`, so people convert the model on their own machine; never share the converted file.

**Done when (phase 8 gate):** a packed 0.6B file, peak memory within budget, error report written.

## Before you go on

- How does memory mapping keep you under the RAM budget?
- Why align each tensor to 4,096 bytes?
