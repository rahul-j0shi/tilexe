# Chapter 7: Tiling

*You need: chapters 2, 3 and 5. Blueprint: sections 6, 7 and 13; ideas for phases 3, 4 and 6.*

Chapter 5's rule was: fetch once, use many times. A **tile** is how you make that happen.

## Cutting the matrix into tiles

A tile is a small rectangular block cut from a big matrix. A 1024 × 1024 matrix cut into 64 × 64 tiles gives 16 × 16 = 256 tiles.

![A big matrix cut into tiles; one work-group owns one output tile](diagrams/07-tiles.drawio.svg)

## The waste in a plain matmul

Computing `C[i][j]` reads a whole row of A and a whole column of B. The neighbour `C[i][j+1]` reads **the same row of A again**. In a 1024 × 1024 matmul, every number of A is fetched from slow memory 1,024 times.

## A tiled matmul

Give one work-group a 64 × 64 tile of C. Then:

1. Load a 64 × 16 tile of A and a 16 × 64 tile of B into SLM.
2. **Barrier**: wait until both tiles are fully loaded.
3. Each work-item does its multiply-adds from SLM, not global memory.
4. Barrier again, so nobody overwrites the tiles while someone is still reading.
5. Slide 16 along K and repeat. Write the C tile once, at the end.

Each number fetched from global memory is now used **64 times**. Same maths, a fraction of the slow fetches.

The tile sizes have standard names: **BM × BN** is the output tile and **BK** is the step along K.

```text
acc = BM × BN zeros                        # one running total per output
for k0 in 0, BK, 2·BK, ... up to K:
    copy A[tile_row·BM .. +BM, k0 .. k0+BK] into SLM     # a BM × BK tile
    copy B[k0 .. k0+BK, tile_col·BN .. +BN] into SLM     # a BK × BN tile
    barrier
    acc += (A tile) × (B tile)             # a small matmul, read from SLM
    barrier
write acc to C[tile_row·BM .. +BM, tile_col·BN .. +BN]
```

![Tiled matmul: one work-group's loop along K](diagrams/07-tiled-matmul-loop.drawio.svg)

## Thinking in tiles

Here's the shift that the rest of the project builds on. Instead of asking "what does work-item 37 do?", ask "what does the work for **one tile** do?" One run of that code is a **program instance**, and its **program id** says which tile it owns ("tile row 2, tile column 5").

A **tile-level language** lets you write exactly that, one program instance working on tiles, and leaves it to the compiler to divide the work among work-items. Triton (chapter 8) and TileXe (chapter 14) both work this way.

## Edges

A matrix 1,000 wide cut into 64-wide tiles leaves the last tile hanging off the edge. A **mask** skips the loads and stores that fall outside. Masked loads return 0, which doesn't change a sum.

![Masks: the last tile hangs off the edge, so skip those spots](diagrams/07-masks.drawio.svg)

## Reductions

Some work squeezes a whole row into one number, like a sum or a maximum. That's a **reduction**. On a tile, each work-item reduces its own part, the sub-group combines those cheaply, and then the sub-groups combine through SLM.

![A row reduction in two steps: inside each sub-group, then across sub-groups](diagrams/07-reduction.drawio.svg)

## Two more tricks for later

- **Epilogue fusion:** when a matmul tile is finished, do the next small step (an add, a scale, a function like chapter 12's SiLU) right there, before writing it out, instead of writing it and reading it back.
- **Software pipelining:** start fetching the next tile while computing on this one, so the GPU never sits waiting.

## Before you go on

- With 64 × 64 output tiles, how many times is each loaded number of A used?
- Why are there two barriers in each step?
