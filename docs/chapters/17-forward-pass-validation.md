# Chapter 17: The forward pass and numerical validation

*You need: chapters 12, 13 and 16. Blueprint: sections 8 and 10, phase 9.*

One full run of the model, from tokens to logits, is a **forward pass**. You know every piece already. The hard part is making the **whole chain** match the real model exactly, because one small slip (a wrong RoPE detail, a mixed-up head) silently spoils everything after it.

## Kernel backends

Write the model so it never launches a kernel itself. It calls named operations (`matmul`, `gemv`, `rmsnorm`, `rope`, `attention_decode`, …), and a **kernel backend** supplies them. The list of operations is the **ops interface** (`tilexe/ops/`), with the signatures from `docs/kernel_specs.md`.

| Backend | Who supplies the operations | Ready |
| --- | --- | --- |
| `torch` | plain PyTorch on the CPU | step 1 below |
| `opencl` | your hand-written kernels from chapters 10 and 13 | step 3 below |
| `tilexe` | kernels your compiler generates | chapter 22 (phase 12) |

You choose the backend per run (`--kernels opencl`) and can move single operations to another (`--override attention_decode=torch`). Two gifts follow. Debugging becomes easy: when the output goes wrong, move operations back to `torch` one at a time until it's right. And measuring becomes honest: the same model on `torch` and on `opencl` differs only in its kernels, so the gap is exactly what your kernels are worth.

## Getting it right, one step at a time

1. **Build the `torch` backend first**: every operation in plain PyTorch, reading your dequantized weights. Compare the model with Hugging Face's own. This settles the tricky details (RoPE, QK-norm, how 16 query heads share 8 KV heads) before any GPU code exists.
2. **Record the reference.** Run Hugging Face on five fixed prompts and capture every layer's hidden state with **forward hooks**, small callbacks that save a layer's output as it runs:

   ```python
   saved = {}
   def keep(i):
       def hook(module, inputs, output):
           out = output[0] if isinstance(output, tuple) else output
           saved[i] = out.detach().clone()
       return hook
   for i, layer in enumerate(model.model.layers):
       layer.register_forward_hook(keep(i))
   ```
3. **Build the `opencl` backend one operation at a time**, moving each from `torch` to your hand-written kernel with an override. After every move, run the **layer diff**: compare each layer's hidden state with the reference.
4. **Grow slowly:** 0.6B with one layer, then all 28. The same code later runs the 1.7B stretch goal.

When a diff gets worse after a move, you know exactly which kernel did it.

![Getting the forward pass right: change one thing, then compare](diagrams/17-swap-one-at-a-time.drawio.svg)

## How close is close

- **Max absolute error:** the largest single difference.
- **Cosine similarity:** whether two vectors point the same way, from −1 to 1: `dot(a, b) ÷ (length(a) × length(b))`. 1 means the same direction. Targets: ≥ 0.9999 in fp16, ≥ 0.999 with int8 weights.

## Two paths through the model

- **Prefill** takes the prompt in chunks of 128 or 512 tokens (fixed chunks keep temporary buffers small), using matmul and prefill attention. Only the last position's logits are needed.
- **Decode** takes one token per step, using GEMV and decode attention, with at most one wait per token, to read back the logits.

## The KV cache in memory

`[layer][kv_head][position][128]` in fp16, allocated once for 2,048 positions. With this order, decode attention reads one head's whole history as one unbroken run of memory, the cheapest kind of read (chapter 5).

![KV cache layout (layer)(kv_head)(position)(128), fp16, 2,048 positions](diagrams/17-kv-cache-layout.drawio.svg)

## Build: phase 9

Write the ops interface, then follow the four steps above. Keep prefill and decode as separate paths, and lay out the KV cache as shown. Nothing here needs the compiler.

**Done when (phase 9 gate):** logits match on both `torch` and `opencl`, and greedy output matches Hugging Face for 32 tokens.
**Gate G5:** if hidden states don't match, fix correctness first. No speed numbers until this passes.

## Before you go on

- Why build the `torch` backend before any GPU kernel?
- Why move kernels one at a time instead of all at once?
- Why does running the same model on `torch` and `opencl` measure your kernels fairly?
