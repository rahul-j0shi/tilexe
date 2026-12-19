# Chapter 11: Transformer inference

**Prerequisites:** chapters 1, 2 (matmul, GEMV), 5 (bandwidth), 9 (dtypes).
**Blueprint coverage:** section 2 (model sizes, KV cache), section 3 (one decode step), section 8 (prefill, decode); concepts for phases 8–10.

You now know how to make matmul fast. This chapter shows where all those matmuls come from: what Qwen3 actually does with your text. Chapter 12 opens up one layer.

## Tokenization

The model doesn't see letters or words. A **tokenizer** chops text into pieces called **tokens** (often a word or part of a word) and gives each a number.

```text
"Hello there" → ["Hello", " there"] → [id₁, id₂]
```

(The real ids come from Qwen3's tokenizer; print them in phase 8 to see.)

Qwen3 knows 151,936 different tokens. That list is its **vocabulary**.

## Embedding

Each token number picks one row from a big table called the **embedding**. For Qwen3-0.6B each row has 1,024 numbers (2,048 in the 1.7B model). So a token becomes a vector of 1,024 numbers, the **hidden state**. This is just a lookup, no maths.

## Decoder layers

Both Qwen3 models have **28 layers**, stacked. Each layer takes the hidden states and refines them, mostly with matmuls. Two things happen in each layer:

1. **Attention:** each token looks at the earlier tokens and pulls in what's relevant.
2. **MLP** (feed-forward): each token is processed on its own through two big matmuls.

After each part, the result is **added back** to what came in. That running sum is the **residual stream**. Chapter 12 explains both parts.

## LM head and logits

After the last layer, one more matmul turns the final hidden state (1,024 numbers) into **151,936 scores**, one per token in the vocabulary. These scores are the **logits**. This matmul is the **LM head**.

In Qwen3 the LM head reuses the embedding table (they're **tied**). It's huge: 156 million weights, about a quarter of the whole 0.6B model, read for every generated token. That's why it must be quantized too.

## Sampling

- **Greedy:** pick the highest score. Same input always gives the same output, which is what tests need.
- **Temperature, top-k, top-p:** add controlled randomness for a more natural chat.

Add the chosen token to the text, and run the model again to get the one after it.

![From your text to the next token](diagrams/11-model-pipeline.drawio.svg)

## Prefill and decode

- **Prefill:** process the whole prompt at once. With a 512-token prompt, M = 512, so every projection is a real matmul. Compute-bound. Fast per token.
- **Decode:** generate one token at a time. M = 1, so every projection is a **GEMV**. Memory-bound: every weight is read once per token (chapter 5's ceiling).

This is why the blueprint expects big wins on prefill and modest ones on decode. Measured on similar laptops: Iris Xe read prompts 3.7–5.2× faster than the CPU but generated at only 0.77–1.18× CPU speed.

![Prefill reads the prompt at once; decode adds one token at a time](diagrams/11-prefill-vs-decode.drawio.svg)

## The KV cache

Attention needs information from every earlier token. Recomputing it each step would be wasteful, so each layer **stores** two vectors per past token, the **K** (key) and **V** (value), and reuses them. Chapter 12 explains what keys and values are; for now they're just numbers worth keeping. That store is the **KV cache**.

Size per token: 28 layers × 8 heads × 128 numbers × 2 bytes × 2 (K and V) = **112 KiB**. At the 2,048-token limit: ~235 MB. TileXe allocates it once at full size.

![The KV cache: keep each past token's K and V instead of recomputing them](diagrams/11-kv-cache.drawio.svg)

## Review questions

- Why is decode a GEMV while prefill is a matmul?
- What would happen to speed if you dropped the KV cache?
