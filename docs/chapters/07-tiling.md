# Chapter 7: Tiling

**Prerequisites:** chapters 2 (matmul), 3 (work-groups), 5 (fetch once, use many times).
**Blueprint coverage:** section 6 (catalog, tile view), section 7 (language idea), section 13 (tile model); concepts for phases 3, 4, 6.

Chapter 5's rule was: fetch from slow memory once, use it many times. A **tile** is how you make that happen.

## Tiles

A **tile** is a small rectangular block cut out of a big matrix. A 1024×1024 matrix cut into 64×64 tiles gives 16 × 16 = 256 tiles.

![A big matrix cut into tiles; one work-group owns one output tile](diagrams/07-tiles.drawio.svg)

## Memory traffic in naive matmul

In chapter 2, each output `C[i][j]` reads a whole row of A and a whole column of B. The next output `C[i][j+1]` reads **the same row of A again**. With 1024×1024 matrices, every number in A is fetched from slow memory 1,024 times.

## Tiled matmul

Give one work-group a 64×64 tile of C to compute. Then:

1. Load a 64×16 tile of A and a 16×64 tile of B from global memory into SLM (the shared table).
2. **Barrier**: everyone waits until the tiles are fully loaded.
3. Each work-item does its multiply-adds reading from SLM, not global memory.
4. Barrier again, so nobody overwrites the table while someone's still reading.
5. Slide along K by 16 and repeat until done. Write the C tile once.

Now each number loaded from global memory is used **64 times** instead of once. Same maths, far fewer slow fetches.

The three tile sizes have standard names: **BM × BN** is the output tile, **BK** is the step along K.

The same loop as pseudocode, for the work-group that owns output tile (`tile_row`, `tile_col`):

```text
acc = BM × BN zeros                        # the running totals, one per output
for k0 in 0, BK, 2·BK, ... up to K:
    copy A[tile_row·BM .. +BM, k0 .. k0+BK] into SLM     # a BM × BK tile
    copy B[k0 .. k0+BK, tile_col·BN .. +BN] into SLM     # a BK × BN tile
    barrier
    acc += (A tile) × (B tile)             # a small matmul, read from SLM
    barrier
write acc to C[tile_row·BM .. +BM, tile_col·BN .. +BN]
```

![Tiled matmul: one work-group's loop along K](diagrams/07-tiled-matmul-loop.drawio.svg)

## Program instances

Here's the mental shift. Instead of writing "what does work-item 37 do?", you write "what does **one tile's worth of work** do?" One run of that code for one output tile is a **program instance**. Which tile it is comes from its **program id**, a number like "tile row 2, tile column 5".

This is what a **tile-level language** gives you: you describe one program instance working on tiles, and the compiler decides how the work-items inside it split the job. Triton (chapter 8) and TileXe (chapter 14) both work this way.

## Boundary handling with masks

If the matrix is 1000 wide and tiles are 64 wide, the last tile hangs off the edge. A **mask** (or bounds check) says "skip loads and stores outside the real matrix". Loads outside give 0, which doesn't change a sum.

![Masks: the last tile hangs off the edge, so skip those spots](diagrams/07-masks.drawio.svg)

## Tile reductions

Some work isn't a matmul, it's "combine a whole row into one number", like a sum or a maximum. That's a **reduction**. On a tile, each work-item sums its own part, then they combine partial sums: inside the sub-group first, which is cheap, then across sub-groups via SLM.

![A row reduction in two steps: inside each sub-group, then across sub-groups](diagrams/07-reduction.drawio.svg)

## Further tile techniques

Two more ideas you'll use later:

- **Epilogue fusion:** after a matmul tile is finished, do the next small step (add, scale, activation) right there, before writing it out, instead of writing and re-reading it.
- **Software pipelining:** while computing on this tile, start fetching the next one, so the GPU isn't idle waiting.

## Review questions

- With 64×64 output tiles, how many times is each loaded number of A reused?
- Why are there two barriers in each step of tiled matmul?
