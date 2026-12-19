# Chapter 17: The forward pass and numerical validation

**Prerequisites:** chapters 12 (the layer), 13 (the kernels), 16 (the `.tilexe` file).
**Blueprint coverage:** section 8 (forward pass, KV cache, prefill, decode), section 10 (layer-level checks), phase 9.

One full run of the model from tokens to logits is a **forward pass**. You know every piece. The hard part is getting the **whole chain** to match the real model exactly, because one small mistake (a wrong RoPE detail, a mixed-up head) quietly ruins everything after it.

## Incremental validation strategy

1. **Write it in plain PyTorch first**, using your dequantized weights. Compare with Hugging Face's own implementation. This settles the tricky details (RoPE, QK-norm, how 16 query heads share 8 KV heads) before any GPU code is involved.
2. **Record the reference.** Run Hugging Face on five fixed prompts and capture every layer's hidden state with **forward hooks** (small callbacks that save a layer's output as it runs):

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
3. **Swap in your kernels one operation at a time.** After each swap, run the **layer diff**: compare every layer's hidden state with the reference.
4. **Grow slowly:** 0.6B with one layer, then all 28 layers. The same code later runs 1.7B, a stretch goal.

If a diff gets worse after a swap, you know exactly which kernel caused it.

![Getting the forward pass right: change one thing, then compare](diagrams/17-swap-one-at-a-time.drawio.svg)

## Comparison metrics

- **Max absolute error:** the biggest single difference.
- **Cosine similarity:** whether two vectors point the same way, from −1 to 1: `dot(a, b) ÷ (length(a) × length(b))`. 1 means identical direction. Targets: ≥ 0.9999 in fp16 mode, ≥ 0.999 with int8 weights.

## Prefill and decode paths

- **Prefill:** the prompt in chunks of 128 or 512 tokens (chunks keep the temporary buffers a fixed, small size), using matmul and prefill attention. Only the last position's logits are needed.
- **Decode:** one token per step, using GEMV and decode attention. At most one wait per token, to read back the logits for sampling.

## KV cache layout

`[layer][kv_head][position][128]` in fp16, allocated once for 2,048 positions. Laid out this way, decode attention reads one head's history as one contiguous run of memory (chapter 5: neighbouring reads are cheap).

![KV cache layout (layer)(kv_head)(position)(128), fp16, 2,048 positions](diagrams/17-kv-cache-layout.drawio.svg)

## Build: phase 9

Follow the four validation steps at the top of this chapter. Keep prefill and decode as separate paths, and lay out the KV cache as shown above.

**Done when (phase 9 gate):** logits match, and greedy output matches Hugging Face for 32 tokens.
**Gate G5:** if hidden states don't match, fix correctness first. No speed numbers until this passes.

## Review questions

- Why write a plain PyTorch version before using GPU kernels?
- Why swap kernels one at a time instead of all at once?
