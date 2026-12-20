# Chapter 11: Transformer inference

*You need: chapters 1, 2, 5 and 9. Blueprint: sections 2, 3 and 8; ideas for phases 8–10.*

You can make matmul fast. Now see where all those matmuls come from: what Qwen3 actually does with your text, from the first letter to the next word.

## Text becomes numbers

The model never sees letters. A **tokenizer** chops text into **tokens**, usually a word or part of one, and gives each a number:

```text
"Hello there" → ["Hello", " there"] → [id₁, id₂]
```

(Print the real ids in phase 8.) Qwen3 knows 151,936 tokens; that list is its **vocabulary**.

## Numbers become meaning

Each token number picks one row from a big table, the **embedding**. In Qwen3-0.6B a row has 1,024 numbers (2,048 in the 1.7B model). That vector is the token's **hidden state**: the model's working notes about it. This step is a lookup, not maths.

## Twenty-eight layers of refinement

Both Qwen3 models stack **28 layers**. Each layer refines the hidden states in two steps:

1. **Attention:** each token looks back at earlier tokens and pulls in what's relevant.
2. **MLP** (multi-layer perceptron): each token is transformed on its own, through big matmuls.

After each step the result is **added** to what came in. That running total is the **residual stream**. Chapter 12 opens both steps up.

## Choosing the next token

After the last layer, one more matmul turns the final hidden state (1,024 numbers) into **151,936 scores**, one per token in the vocabulary. The scores are **logits**, and this matmul is the **LM head** (language-model head).

In Qwen3 the LM head reuses the embedding table; the two are **tied**. It holds 156 million weights, about a quarter of the 0.6B model, and it's read for every token generated. That's why it must be quantized too.

To pick a token:

- **Greedy:** take the highest score. The same input always gives the same output, which is exactly what tests need.
- **Temperature, top-k, top-p:** add controlled randomness, for more natural chat.

Append the chosen token and run the model again.

![From your text to the next token](diagrams/11-model-pipeline.drawio.svg)

## Prefill and decode

- **Prefill** reads the whole prompt at once. With a 512-token prompt, M = 512, so every step is a real matmul: compute-bound, and fast per token.
- **Decode** writes the reply one token at a time. M = 1, so every step is a **GEMV**: memory-bound, every weight read once per token (chapter 5's ceiling).

That's why the plan expects big wins on prefill and modest ones on decode. On similar laptops, Iris Xe read prompts 3.7–5.2× faster than the CPU but wrote at only 0.77–1.18× CPU speed.

![Prefill reads the prompt at once; decode adds one token at a time](diagrams/11-prefill-vs-decode.drawio.svg)

## The KV cache

Attention needs something from every earlier token. Recomputing it at each step would waste work, so each layer **keeps** two vectors per past token, a **key** (K) and a **value** (V), and reuses them. Chapter 12 explains what they mean; for now they're numbers worth keeping. That store is the **KV cache**.

Per token: 28 layers × 8 heads × 128 numbers × 2 bytes × 2 (K and V) = **112 KiB**. At the 2,048-token limit, about 235 MB. TileXe allocates it once, at full size.

![The KV cache: keep each past token's K and V instead of recomputing them](diagrams/11-kv-cache.drawio.svg)

## Before you go on

- Why is decode a GEMV while prefill is a matmul?
- What would happen to speed without the KV cache?
