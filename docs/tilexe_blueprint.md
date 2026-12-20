# TileXe project blueprint

Dec 16, 2026 @Rahul

## 1. Overview and success criteria

TileXe is a tile-level kernel compiler for Intel Iris Xe that runs Qwen3-0.6B on its own generated kernels. Matching Triton kernels, run in Triton's CPU interpreter, are the independent answer key. Everything runs on one laptop; Qwen3-1.7B is a stretch goal.

**Who it is for.** TileXe is an open-source tool for people with an ordinary Intel laptop like the one in section 2 (Iris Xe graphics, 16 GB of RAM, Ubuntu) who want to learn how GPU kernels, compilers and LLM inference work by building and using one, for fun, for learning or for their profile. Nothing in it needs a discrete GPU, a cloud account or a paid service. Someone else should be able to clone it, check their machine, convert the model and chat with it on their own laptop, or follow the chapters in `docs/chapters/` and build it themselves.

**Four deliverables**

1. **Kernel library:** the same kernels written in Triton (checked in its CPU interpreter) and in hand-tuned OpenCL for Iris Xe.
2. **Compiler:** a Python DSL with a tile IR, optimization passes and an OpenCL C backend, plus an optional autotuner.
3. **Inference engine:** loads Qwen3 from Hugging Face, quantizes it, and generates text through a kernel backend chosen at run time: PyTorch on the CPU (the reference), the hand-written OpenCL kernels, or the TileXe-generated ones.
4. **Benchmark and evaluation suite:** roofline, kernel, model and quality measurements with reproducible reports.

**Goals**

- Understand, by building, how tile-level programming maps to work-items, sub-groups and shared memory on a GPU without matrix hardware.
- Learn a real tile language (Triton) well enough to write reference kernels, then build your own.
- Produce measured, reproducible numbers that go on a roofline model.

**Non-goals**

- Beating llama.cpp or OpenVINO. The goal is to explain every gap with the roofline.
- Training, fine-tuning or serving many users.
- Running Triton on Iris Xe. Intel's backend does not list Iris Xe as supported, so Triton is used only in its CPU interpreter.
- NVIDIA GPUs, Tensor Cores and cloud notebooks. The project stays on one laptop.
- Models above 2B parameters.

**Success criteria (targets, to be revised after the phase 2 measurements)**

| # | Criterion | Target | Verified by |
| --- | --- | --- | --- |
| 1 | All kernels match a PyTorch fp32 reference | Within tolerance table in section 10 | Unit tests, CI-style script |
| 2 | Hand-written OpenCL matmul | ≥ 50% of measured fp32 peak (stretch 70%) | Roofline plot |
| 3 | TileXe-generated matmul | ≥ 80% of the hand-written kernel | Kernel benchmark |
| 4 | Qwen3-0.6B end to end | Logits match Hugging Face layer by layer | Layer-diff script |
| 5 | Qwen3-0.6B int8 | Generates coherent text within the RAM budget | Perplexity + manual check |
| 6 | Prefill throughput on Iris Xe | `opencl` backend faster than the `torch` backend (PyTorch CPU) on the same weights | Model benchmark |
| 7 | Qwen3-0.6B on generated kernels | `tilexe` backend passes the same model-level checks as `opencl` (section 10), at ≥ 80% of its prefill and decode tokens/s | Model benchmark |
| 8 | Reproducible and installable by others | A fresh clone on another Iris Xe laptop installs, passes `tilexe doctor`, converts the model, chats, and rebuilds the report with documented commands | Clean-account install test (section 12) |

**Name:** TileXe (tile programming on Intel Xe). The subtitle for the profile is: *a tile-based kernel compiler and LLM inference engine for Intel Iris Xe.*

## 2. Hardware reality check and resource budgets

This is the machine TileXe targets and was planned on, and it runs every stage. Other Iris Xe laptops follow the same steps; the phase 1 probe (later `tilexe doctor`) records what differs. Memory bandwidth, not compute, will limit decoding.

| Resource | Reference laptop | Implication |
| --- | --- | --- |
| CPU | i7-1355U, 2 performance + 8 efficiency cores, 12 threads, AVX2 + AVX-VNNI, no AVX-512 or AMX | CPU baseline uses AVX2; pin benchmark threads (`taskset`) so efficiency cores do not add noise |
| GPU | Iris Xe (Xe-LP, shared memory), expected 96 EUs; Intel lists Raptor Lake-U Iris Xe on [Ubuntu 24.04+ with kernel 6.7+](https://dgpu-docs.intel.com/overview/supported-hardware/i915-driver-gpus.html) | OpenCL works; no XMX matrix unit, so no hardware matmul instruction; DP4A (int8 dot product) is the closest feature |
| RAM | 16 GB shared with the GPU (about 8 GB free in everyday use) | GPU buffers live in system RAM; plan for ≤ 6 GB peak |
| Disk | 10 GB or more free | Budget below |
| OS | Ubuntu 24.04 LTS | Kernel 6.8 satisfies the driver requirement |

**Theoretical peaks to measure against.** Xe-LP does 16 fp32 FLOP per EU per clock. At about 1.3 GHz and 96 EUs that is roughly 2 TFLOPS; treat this as a guess until the phase 2 micro-benchmarks give the real figure. Bandwidth is unknown until measured, and depends on whether the RAM runs in dual-channel mode (check with `sudo dmidecode -t memory`).

**Expectation from similar laptops.** On three 13th-generation Intel laptops, [Iris Xe read prompts 3.7–5.2x faster than the CPU but generated tokens at only 0.77–1.18x CPU speed](https://www.neura.market/directories/midjourney/blog/devto-5170993). Plan the project around prefill wins and decode being bandwidth-bound.

### Model sizes and memory

Both models share 28 layers, 16 query heads, 8 KV heads and head dimension 128 (from their Hugging Face `config.json` files). The parameter counts below are computed from those configs.

|  | Qwen3-0.6B | Qwen3-1.7B |
| --- | --- | --- |
| Hidden size / MLP size | 1024 / 3072 | 2048 / 6144 |
| Parameters | \~0.60B | \~1.72B |
| of which tied embedding + LM head | 156M | 311M |
| fp16 weights | \~1.2 GB | \~3.4 GB |
| int8 weights (+ scales) | \~0.6 GB | \~1.8 GB |
| int4 weights (+ scales) | \~0.35 GB | \~1.0 GB |
| KV cache per token (fp16) | 112 KiB | 112 KiB |
| KV cache at 2,048 tokens | \~235 MB | \~235 MB |

The tied LM head is read on every generated token, so it is 26% of the 0.6B model's decode traffic (18% in 1.7B). Quantize it too.

**Decode ceiling.** Tokens per second ≤ memory bandwidth ÷ bytes read per token. At the 26.5 GB/s that the source above measured on a similar laptop, 0.6B gives about 22 tokens/s in fp16, 44 in int8 and 75 in int4 (1.7B: 8, 15 and 27). Replace 26.5 with your measured bandwidth.

### Memory budget (RAM)

| Item | Budget |
| --- | --- |
| Operating system + desktop | \~2.5 GB |
| Quantized weights (0.6B int8) | \~0.6 GB (\~1.8 GB for the 1.7B stretch goal) |
| KV cache + activations | \~0.5 GB |
| Python + libraries | \~0.8 GB |
| Weight conversion peak | Convert one tensor at a time; never hold two full copies |
| Headroom | ≥ 2 GB; close the browser if you try 1.7B |

### Disk budget (10 GB or more)

| Item | Estimate |
| --- | --- |
| Python venv with CPU-only PyTorch, transformers, pyopencl, triton | 2–3 GB |
| Qwen3-0.6B (bf16 safetensors) | \~1.2 GB |
| Qwen3-1.7B (bf16 safetensors, stretch goal only) | \~3.4 GB |
| Quantized weight caches | \~2 GB |
| Logs, plots, reports | < 0.5 GB |
| Slack | ≥ 3 GB |

Install CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`); the default wheel pulls several gigabytes of CUDA libraries. Skip full oneAPI; nothing here needs it. Keep one large model on disk at a time and clear `~/.cache/huggingface` between experiments.

### Hardware verification (do this first)

- `lscpu`, `free -h`, `df -h /`: confirm the specifications above.
- `clinfo`: record device name, compute units, max clock, global memory, local memory size, sub-group sizes and extensions. Confirm `cl_khr_integer_dot_product`, `cl_intel_subgroups`, `cl_khr_fp16`.
- `sudo dmidecode -t memory`: record RAM type, speed and channel count.
- `groups`: the user must be in the `render` group to open the GPU without root.
- Save all of this as `results/system_info.json`; every benchmark report embeds it.

## 3. System architecture

*Diagram: One harness measures the engine and the compiler, with Triton as the answer key (TileXe architecture · 3 paths, 1 harness)*

The model path feeds the engine, the compiler path produces the kernels the engine launches on Iris Xe, and the Triton path is a reference: its CPU interpreter checks that each kernel gives the right answer. All three write to one harness.

The seam between the engine and the kernels is the **ops interface**. The engine calls named operations (`matmul`, `gemv`, `rmsnorm`, `rope`, `attention_decode`, …) and never launches a kernel itself. Three kernel backends implement the same interface:

| Kernel backend | Implemented with | Ready after | Role |
| --- | --- | --- | --- |
| `torch` | PyTorch on the CPU, reading the dequantized weights | Phase 9 | Correctness reference, and the "no custom kernels" baseline |
| `opencl` | The hand-written kernels from `opencl_handwritten/` | Phase 9 | The tuned path, and the compiler's performance target |
| `tilexe` | Kernels generated by the TileXe compiler | Phase 12 | The compiler's end-to-end test |

The backend is chosen per run (`tilexe chat --kernels opencl`), and per operation for debugging (`--override attention_decode=torch`). Moving one operation at a time between backends is how phases 9 and 12 find which kernel broke the output, and running the same model on different backends is how the model benchmarks in section 9 isolate the kernels' contribution. Because the engine depends only on this interface, it does not wait for the compiler: it runs on `opencl` from phase 10, and generated kernels join it in phase 12.

### Module contracts

| Module | Responsibility | Interface | Location |
| --- | --- | --- | --- |
| Loader | Download from the Hub, read safetensors, convert and quantize one tensor at a time, write a packed file | `load_model(name, dtype) -> PackedWeights` | `tilexe/model/loader.py` |
| DSL | Python decorator and tile operations that build the IR from the function's AST | `@tilexe.kernel`, `tile_load`, `tile_dot`, `tile_reduce`, `tile_map`, `tile_store` | `tilexe/dsl/` |
| IR | Typed tile values (shape, dtype, layout, memory space), verifier, text printer | `Module`, `Op`, `Tile` | `tilexe/ir/` |
| Passes | Shape inference, folding, dead code removal, fusion, SLM placement, sub-group mapping, unrolling, DP4A selection | `run_passes(module, config)` | `tilexe/passes/` |
| Backend | Emit OpenCL C and hand it to the runtime | `compile(module) -> Kernel` | `tilexe/backend/opencl.py` |
| Runtime | Device, buffers, command queue, events, profiling, binary cache keyed by source hash, device and driver; used by hand-written and generated kernels alike (phase 1) | `Device`, `Buffer`, `Kernel.launch` | `tilexe/runtime/` |
| Ops interface | The operations the engine calls, the backend registry and per-operation overrides; `torch`, `opencl` and `tilexe` backends | `get_ops(name, overrides) -> Ops` | `tilexe/ops/` |
| Tuner (optional) | Enumerate and time configurations, store the best per shape | `tune(kernel, shapes) -> Config` | `tilexe/tune/` |
| Engine | Qwen3 graph, KV cache, sampler, generation loop | `Engine.generate(prompt)` | `tilexe/engine/` |
| Triton reference | The same kernels in Triton, run in the interpreter | `triton_ref/*.py` | `triton_ref/` |
| Harness | Benchmarks, reports, plots | `bench/*.py`, `eval/*.py` | `bench/`, `eval/` |

### Design decisions

- **OpenCL through pyopencl, not SYCL or Level Zero.** The OpenCL runtime is a small package (`intel-opencl-icd`), exposes sub-groups, shared local memory and Intel's block-read extensions, and needs no multi-gigabyte toolkit. SYCL `joint_matrix` [has no fallback without matrix hardware](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/programming-intel-xmx-using-sycl-joint-matrix.html), so it cannot run on Iris Xe.
- **Python host, generated device code.** Python should be fast enough to drive about 480 kernel launches per token (about 230 after fusion). Launch overhead is measured in phase 2, and the saving from fusion in phase 10.
- **Weight-only quantization first (int8 weights, fp16 activations).** The kernel dequantizes in registers, which cuts memory traffic, the decode bottleneck. Int8 activations with DP4A are a prefill stretch goal.
- **fp16 storage, fp32 accumulation** for every reduction and matmul by default.
- **Static maximum context** (2,048 tokens) so the KV cache is allocated once.
- **Triton kept separate from TileXe.** TileXe does not generate Triton; the Triton kernels are the independent reference for correctness.
- **Engine and compiler decoupled.** The engine reaches the kernels only through the ops interface, so it is built and validated on hand-written kernels while the compiler is still in progress. Any operation the compiler cannot yet produce stays on the `opencl` backend, and the report says which.

### One decode step

1. Look up the token embedding.
2. For each of the 28 layers: RMSNorm → Q, K, V projections → per-head RMSNorm on Q and K (Qwen3's QK-norm) → RoPE → write K and V to the cache → grouped-query attention over the cache → output projection plus residual → RMSNorm → gate and up projections → SiLU times up → down projection plus residual.
3. Final RMSNorm, then the LM head (the tied embedding matrix).
4. Sample the next token on the host and repeat.

## 4. Repository, environment and conventions

One repository holds the compiler, the Triton reference kernels, the engine and the harness, with a `Makefile` that reproduces every result from a fresh clone.

### Repository layout

```text
tilexe/
  README.md  LICENSE  CONTRIBUTING.md  Makefile  pyproject.toml  requirements.lock
  docs/                  install.md, troubleshooting.md, architecture.md, kernel_specs.md, benchmarks.md, lessons.md, chapters/
  tilexe/
    cli.py               the `tilexe` command: doctor, bench, convert, chat, compile
    runtime/             device, buffer, queue, events, profiling, binary cache (phase 1)
    dsl/                 decorators, tile ops, AST to IR
    ir/                  types, ops, verifier, printer
    passes/              infer_shapes, fold, dce, fuse, slm, subgroup_map, unroll, dp4a
    backend/             opencl.py (emit + JIT + cache)
    tune/                search spaces, timing loop, config cache
    kernels/             matmul, softmax, rmsnorm, rope, attention, swiglu (TileXe DSL)
    model/               loader.py, quantize.py, qwen3.py, kv_cache.py, sampler.py
    ops/                 interface.py, torch_ops.py, opencl_ops.py, tilexe_ops.py (kernel backends)
    engine/              generate.py, scheduler.py
  opencl_handwritten/    reference kernels: naive to tuned matmul (.cl files + Python drivers)
  triton_ref/            Triton versions of every kernel
  bench/                 probe, stream, peak_flops, roofline, kernels, model, compare
  eval/                  numerics, layer_diff, perplexity, generation_checks
  results/               <date>_<git-sha>/ system_info.json, raw/*.json, plots/*.png; community/ for other people's machines
  examples/              small DSL kernels to compile and inspect
  tests/                 unit tests per kernel and per pass
```

### Laptop setup (Ubuntu 24.04)

```bash
sudo apt update
sudo apt install -y intel-opencl-icd ocl-icd-libopencl1 opencl-headers clinfo \
  build-essential cmake git python3-venv python3-dev intel-gpu-tools
sudo usermod -aG render,video $USER        # log out and back in
clinfo | head -n 40                         # must list the Iris Xe device

python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy pandas matplotlib pytest pyopencl
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers safetensors huggingface_hub tokenizers
pip install triton                          # interpreter use only on the laptop
export HF_HOME=$HOME/hf_cache               # keep model downloads in one deletable folder
pip freeze > requirements.lock
```

Verify in phase 1 that `import triton` and `TRITON_INTERPRET=1` run on the laptop without a GPU. If they do not, check kernels against the PyTorch references alone; Triton is not on the critical path.

### Make targets

| Target | Action |
| --- | --- |
| `make env` | Create the venv and install pinned requirements |
| `make probe` | Write `results/<run>/system_info.json` |
| `make test` | Run all unit tests (kernels, passes, loader) |
| `make bench-hw` | STREAM, peak FLOPS, roofline |
| `make bench-kernels` | Every kernel at every benchmark shape |
| `make bench-model KERNELS=torch,opencl,tilexe` | Prefill and decode benchmarks for 0.6B (and 1.7B if you do the stretch goal), one run per listed kernel backend |
| `make eval` | Numerics, layer diff, perplexity |
| `make report` | Build plots and `report.md` from `results/` |

### Conventions

- **Git:** one commit per working step; tag each phase exit (`phase-4-done`). Each result folder is named with the commit hash that produced it.
- **Determinism:** fixed seeds (`numpy`, `torch`); inputs generated from a seeded generator, never from files.
- **Versioning:** `requirements.lock` pins every package version.
- **Result schema:** every raw measurement is JSON with `name`, `device`, `shape`, `dtype`, `config`, `samples_ms[]`, `median_ms`, `p95_ms`, `git_sha`, `timestamp`. Plots are generated only from these files.
- **Testing:** each kernel has a test that compares against a PyTorch fp32 reference on at least one tile-aligned shape, one non-aligned shape and one edge case (size 1).
- **Notes:** keep `docs/lessons.md` updated after each phase with what surprised you; it becomes the write-up later.

## 5. Phased execution plan

Twelve phases, each ending in a gate you can check. A phase starts when the phases it depends on have passed their gates. Phases 3, 6 and 8 do not need the OpenCL kernel work, so you can interleave them for a change of task. The compiler (phases 6 and 7) and the engine (phases 8 to 10) do not wait for each other: the engine runs on the hand-written kernels through the ops interface (section 3), and generated kernels join it in phase 12. If the compiler stalls, build the engine first. Phase 11 (autotuning) is optional: the engine runs on default configurations without it.

| # | Phase | Main deliverable | Exit gate | Depends on |
| --- | --- | --- | --- | --- |
| 1 | Probe and environment | `system_info.json`, working OpenCL vector add | Device listed, results correct, profiling events work | none |
| 2 | Hardware limits | Measured bandwidth, peak FLOPS, launch overhead, roofline plot | Ceilings recorded for fp32, fp16 and int8 | 1 |
| 3 | Triton reference kernels | Eight kernels in `triton_ref/` | All pass in the interpreter | 1 |
| 4 | OpenCL matmul and GEMV ladders | Eight matmul variants, four GEMV variants, GFLOPS chart | Best matmul ≥ 50% of measured fp32 peak | 2 |
| 5 | Remaining OpenCL kernels | Norm, softmax, RoPE, attention, SwiGLU, embedding | All pass tolerance tests | 4 |
| 6 | DSL, IR and lowering | End-to-end naive compile of three kernels | Vector add, softmax, matmul correct; IR prints | 1 |
| 7 | Passes and codegen | Optimizing compiler with ablation switches | Generated matmul ≥ 80% of best hand-written | 4, 6 |
| 8 | Loader and quantizer | Packed 0.6B file | Peak RSS within budget; error report written | 1 |
| 9 | Qwen3 forward pass | `torch` and `opencl` backends; layer-by-layer match with Hugging Face | Logits match on both backends; greedy output matches for 32 tokens | 5, 8 |
| 10 | Engine, fusion, scheduling | Chat CLI, fused kernels, hybrid test | 0.6B int8 chats coherently on `opencl`; launches per token reduced | 9 |
| 11 | Autotuner (optional) | Config cache and heatmaps | Tuned beats default on ≥ 3 shapes | 7, 10 |
| 12 | Final benchmarks and report | `tilexe` backend, `report.md`, plots, README, release tag | Model-level checks pass on `tilexe`; every claim traces to a result file | 7, 10 (and 11 if done) |

### Phase 1: Probe and environment

- [ ] Install the packages from section 4 and confirm `clinfo` lists the Iris Xe device.
- [ ] Write `bench/probe.py`: through pyopencl read device name, compute units, max clock, global and local memory, max work-group size, sub-group sizes and the extension list; add CPU model, RAM size, memory type and channels, kernel and driver versions.
- [ ] Run a vector-add kernel with profiling enabled and compare against NumPy.
- [ ] **Runtime:** wrap what the vector add did by hand into `Device`, `Buffer` (with a pool), `Kernel` and profiling through OpenCL events, plus an on-disk binary cache keyed by a hash of source, build options, device name and driver version. Every later kernel, hand-written or generated, launches through it.
- [ ] Confirm the Triton interpreter runs a vector add (`TRITON_INTERPRET=1`).
- [ ] Save everything to `results/<run>/system_info.json`.
- [ ] Start `tilexe/cli.py` with a `doctor` command that runs the probe and prints the fix for anything missing. Later phases add `bench` (phase 2), `compile` (phase 6), `convert` (phase 8) and `chat` (phase 10).

### Phase 2: Hardware limits

- [ ] **Bandwidth:** STREAM-style copy, scale, add and triad kernels on the GPU, buffer sizes from 1 MB to 512 MB; compare with NumPy copies on the CPU, single and multi-threaded.
- [ ] **Peak compute:** fused multiply-add loops with many independent accumulators (to avoid dependency stalls) for fp32, fp16 and int32; an int8 dot-product loop with `dot_acc_sat` if `cl_khr_integer_dot_product` is present. Sweep work-group size.
- [ ] **Launch overhead:** time 1,000 empty kernels, enqueue-and-wait versus back-to-back enqueue.
- [ ] **Shared local memory:** a kernel that only reads and writes SLM, to find its bandwidth.
- [ ] **Sustained behaviour:** run a 5-minute loop and log GPU clock and temperature (`intel_gpu_top`); set the benchmark protocol (warm-up length, power profile) from what you see.
- [ ] Write `bench/roofline.py`, which draws the roofline from the measured ceilings and accepts kernel points to place on it.

### Phase 3: Triton reference kernels

- [ ] Study: `tl.program_id`, `tl.arange`, `tl.load` and `tl.store` with masks, `tl.dot`, `tl.constexpr`, `@triton.autotune`.
- [ ] Write in this order: vector add, row sum, row softmax, RMSNorm, tiled matmul (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`), RoPE, decode attention, SwiGLU.
- [ ] Each has a PyTorch fp32 reference and a test with an aligned, a non-aligned and a size-1 shape.
- [ ] Keep interpreter test shapes small; the interpreter is slow.
- [ ] In `docs/lessons.md`, write a paragraph on how the launch grid maps to blocks of work.

### Phase 4: OpenCL matmul and GEMV ladders

Benchmark every variant on square sizes 256 to 2048 and on the model's real shapes (section 6).

- [ ] **Matmul v0:** naive, one work-item per output element.
- [ ] **v1:** work-group tiling with a 16×16 tile cached in SLM, with barriers.
- [ ] **v2:** register blocking, each work-item computing a small output block (for example 4×4).
- [ ] **v3:** sub-group mapping with `intel_reqd_sub_group_size` and sub-group block reads or shuffles.
- [ ] **v4:** vector loads, loop unrolling, software prefetch.
- [ ] **v5:** fp16 storage with fp32 accumulation.
- [ ] **v6:** int8 weights dequantized in registers (weight-only quantization).
- [ ] **v7 (stretch):** int8 activations and weights with `dot_acc_sat` (DP4A).
- [ ] **GEMV (decode, M = 1):** naive, coalesced row reads, sub-group reduction, fp16 and int8 versions; these are bandwidth-bound, so report GB/s against the STREAM ceiling.
- [ ] Plot GFLOPS (matmul) and GB/s (GEMV) per variant and place each on the roofline.

### Phase 5: Remaining OpenCL kernels

- [ ] RMSNorm: one work-group per row, sub-group reduction.
- [ ] Softmax: online (single-pass) version with running maximum.
- [ ] RoPE: rotate pairs per head; read `rope_theta` from the config.
- [ ] QK-norm: RMSNorm applied per head over the 128-wide head dimension.
- [ ] Decode attention with grouped-query sharing (16 query heads over 8 KV heads).
- [ ] Prefill attention: tiled, causal mask, SLM for K and V tiles.
- [ ] SwiGLU elementwise kernel, embedding gather, residual add.
- [ ] Each gets a test against PyTorch and a benchmark with achieved GB/s.

### Phase 6: DSL, IR and lowering

- [ ] **IR:** tile type = shape, dtype, layout and memory space (global, SLM, register); ops = `program_id`, `tile_load`, `tile_store`, `tile_dot`, `tile_reduce`, `tile_map`, `tile_broadcast`, `tile_cast`, constants, masks and counted loops.
- [ ] **DSL:** a decorator that reads the function source with `inspect` and `ast`, treats tile sizes as compile-time constants, and builds IR.
- [ ] **Verifier and printer:** shape and dtype checks, readable text form for golden-file tests.
- [ ] **Naive lowering:** one work-item per output element, so vector add, softmax and matmul run correctly before any optimization. Generated source goes through the phase 1 runtime.

### Phase 7: Passes and codegen

- [ ] Shape inference, constant folding, dead-code elimination.
- [ ] **Layout assignment:** map each tile to a work-group shape, sub-group arrangement and per-work-item register block.
- [ ] **SLM placement:** choose which tiles are staged in shared local memory and insert barriers.
- [ ] **Sub-group mapping:** use block reads for aligned global loads.
- [ ] **Unrolling and vectorization:** `float4` and `half8` loads where alignment allows.
- [ ] **Fusion:** fold elementwise epilogues (SiLU, multiply, residual add, scale) into the producing matmul or reduction.
- [ ] **Instruction selection:** use `dot_acc_sat` for int8 dot products when the device supports it.
- [ ] **Codegen:** deterministic, readable OpenCL C; build options toggle for fast-relaxed math; binaries cached by the runtime.
- [ ] A switch per pass, so benchmarks can show each pass's contribution.
- [ ] Golden-file tests: IR before and after each pass for the matmul kernel.

### Phase 8: Loader and quantizer

- [ ] Download with `snapshot_download`, allowing only `config.json`, tokenizer files and `*.safetensors`.
- [ ] Read the config; assert the architecture is Qwen3 and extract dimensions.
- [ ] Open safetensors with memory mapping and process **one tensor at a time**.
- [ ] **bf16 to fp16:** check each tensor's maximum absolute value against the fp16 range and warn on overflow.
- [ ] **Quantization:** symmetric per-group int8, group size 128 along the input dimension, fp16 scales; int4 packing as a stretch. Quantize the tied embedding and LM head too, and dequantize rows on lookup.
- [ ] **Packing:** rearrange weights into the layout the kernels read; write a `.tilexe` file (JSON header plus aligned binary blobs) that can be memory-mapped on reload.
- [ ] **Tokenizer:** `AutoTokenizer` with `apply_chat_template`, thinking mode off for the benchmark prompts.
- [ ] **Error report:** per-layer relative error, max error and a histogram of scales.

### Phase 9: Qwen3 forward pass

- [ ] **Ops interface:** one operation per kernel in section 6, with the signatures from `docs/kernel_specs.md`; a registry that returns a backend by name and accepts per-operation overrides.
- [ ] **`torch` backend first:** a plain PyTorch implementation of every operation that reads the dequantized weights. Run the model on it and compare with Hugging Face to settle RoPE, QK-norm and grouped-query details.
- [ ] Capture Hugging Face hidden states per layer on five fixed prompts with forward hooks.
- [ ] **`opencl` backend:** move operations from `torch` to the hand-written kernels one at a time with per-operation overrides; after each move run the layer diff (max absolute error and cosine similarity).
- [ ] Order: 0.6B with one layer, then all 28 layers. (The same code runs 1.7B, a stretch goal.)
- [ ] **KV cache:** layout `[layer][kv_head][position][head_dim]` so attention reads are contiguous; fixed maximum of 2,048 positions.
- [ ] Separate prefill and decode code paths.

### Phase 10: Engine, fusion and scheduling

- [ ] Generation loop with greedy, temperature, top-k and top-p sampling, stop tokens and streamed output.
- [ ] **Graph fusion:** merge Q, K, V projections into one matmul, gate and up into one, and fold SiLU, multiply and residual adds into epilogues. Write these as hand-written fused kernels and add them to the ops interface as fused operations; the `torch` backend implements them by composing its unfused ones. Record kernel launches per token before and after.
- [ ] **Host overhead:** pre-bind kernel arguments, reuse buffers, enqueue without waiting, one `finish` per token.
- [ ] **Hybrid test:** prefill on the GPU and decode on the CPU against decode on the GPU. The two share memory bandwidth, so the gain may be small; measure it and report the result either way.
- [ ] Chat CLI: `python -m tilexe.engine.chat --model Qwen/Qwen3-0.6B --dtype int8 --kernels opencl`.

### Phase 11: Autotuner (optional)

Do this once the engine works and the compiler can generate the kernels being tuned. Until then every kernel runs on a sensible default configuration; afterwards, the tuned configurations replace the defaults and the phase 10 benchmarks are rerun.

- [ ] **Search space:** tile sizes, work-group shape, sub-group size (only the sizes the device reports), unroll factor, SLM on or off, vector width.
- [ ] **Pruning:** discard configurations that exceed SLM size or maximum work-group size, or break divisibility rules.
- [ ] **Timing loop:** 3 warm-up runs, then at least 10 timed runs per configuration; random search with an early-stop budget, plus full grid for the matmul heatmap.
- [ ] **Cache:** JSON keyed by kernel, shape, dtype, device and driver version.
- [ ] **Plots:** a heatmap of GFLOPS over the two most influential parameters.

### Phase 12: Final benchmarks, evaluation and report

- [ ] **`tilexe` backend:** put the generated kernels behind the ops interface (`tilexe/ops/tilexe_ops.py`). Operations the compiler cannot yet produce delegate to `opencl`, and the report lists which.
- [ ] Run the differential check (`tilexe` against `opencl` against `torch`, per operation), then move operations from `opencl` to `tilexe` one at a time with the layer diff after each, and finish with the model-level checks in section 10 on `tilexe`.
- [ ] On a clean boot, plugged in, with the power profile fixed, run `make bench-hw bench-kernels bench-model eval` with `KERNELS=torch,opencl,tilexe`.
- [ ] Run the baselines in section 9 on the same prompts.
- [ ] Run `make report` to produce `report.md` and all plots.
- [ ] Package the release as section 12 describes: `pip install -e .`, the `tilexe` command, `docs/install.md` and `docs/troubleshooting.md`.
- [ ] Run the clean-account install test: a new Ubuntu user account on the laptop (or a second Iris Xe laptop) follows `docs/install.md` word for word, then runs `tilexe doctor`, `tilexe convert`, `tilexe chat` and `tilexe bench --quick`. Fix every step that needed knowledge not written down.
- [ ] Write the README, record a short terminal demo, and finish `docs/lessons.md`.
- [ ] Tag `v1.0` and archive the results folder.

### End-of-phase routine

Phases are ordered by dependency, not by calendar. At the end of every phase: run the tests, commit and tag, update `docs/lessons.md`, and add the phase's best chart to the README.

## 6. Kernel catalog

Every kernel is an operation in the ops interface (section 3) and exists in four forms: a PyTorch version (the `torch` backend), a Triton reference, a hand-written OpenCL version (the `opencl` backend) and a TileXe-generated version (the `tilexe` backend). Matmul and GEMV are the kernels that decide model speed; the rest are memory-bound and mostly about fusion.

### Shapes taken from the models

`M` is the number of tokens processed at once: 1 during decode, and 32, 128 or 512 during prefill. Every projection is `[M, K] × [K, N]`.

| Operation | Qwen3-0.6B (K → N) | Qwen3-1.7B (K → N) | Per layer |
| --- | --- | --- | --- |
| Q projection | 1024 → 2048 | 2048 → 2048 | 1 |
| K projection | 1024 → 1024 | 2048 → 1024 | 1 |
| V projection | 1024 → 1024 | 2048 → 1024 | 1 |
| Output projection | 2048 → 1024 | 2048 → 2048 | 1 |
| Gate projection | 1024 → 3072 | 2048 → 6144 | 1 |
| Up projection | 1024 → 3072 | 2048 → 6144 | 1 |
| Down projection | 3072 → 1024 | 6144 → 2048 | 1 |
| LM head (tied embedding) | 1024 → 151,936 | 2048 → 151,936 | once per token |

These follow from each model's `config.json` (16 query heads and 8 KV heads of dimension 128, so the query width is 2048 in both). The LM head alone moves 156M weights per token in the 0.6B model (311M in 1.7B).

**What bounds each regime.** With `M = 1`, a matmul does 2 FLOPs per weight read, which is 1 FLOP/byte for fp16 weights (2 bytes each) and 2 for int8 (1 byte each), far below any ridge point: decode is bandwidth-bound and the metric is GB/s. At `M = 512`, each weight is reused 512 times, so prefill is compute-bound and the metric is GFLOPS.

### Catalog

| # | Kernel | Computation | Parallel mapping (tile view) | Bound by |
| --- | --- | --- | --- | --- |
| K1 | Matmul | `C = A × B`, fp16 inputs, fp32 accumulate | One program or work-group per output tile `(BM, BN)`; loop over K in steps of `BK`: load A and B tiles, `dot`, accumulate; masks on edges | Compute (prefill) |
| K2 | GEMV | `y = W x`, `M = 1`, fp16 or int8 weights | One work-group per block of output rows; threads read contiguous K, then reduce across the sub-group | Bandwidth (decode) |
| K3 | RMSNorm | `x / sqrt(mean(x²) + eps) · w` | One program per row; fp32 reduction | Bandwidth |
| K4 | QK-norm | RMSNorm over each 128-wide head vector of Q and K | One program per (token, head) | Bandwidth |
| K5 | Softmax | `exp(x - max) / sum` along a row | One program per row; online maximum and sum in one pass | Bandwidth |
| K6 | RoPE | Rotate pairs of Q and K by position-dependent angles | Elementwise over (token, head, pair); cos and sin from a precomputed table | Bandwidth |
| K7 | Decode attention | One query token against the whole KV cache | Grid over (KV head, query group of 2); loop over cache positions in tiles with online softmax; 16 query heads share 8 KV heads | Bandwidth (KV cache reads) |
| K8 | Prefill attention | Causal attention over a block of tokens | Grid over (head, query tile); loop over key tiles up to the causal bound; online softmax (flash-attention style) | Compute |
| K9 | SwiGLU | `silu(gate) × up` | Elementwise; fused into the gate and up matmul epilogue when possible | Bandwidth |
| K10 | Embedding gather | Row lookup with on-the-fly dequantization | One work-group per token | Bandwidth |
| K11 | Residual add | `x + y` | Elementwise; fused into the preceding projection's epilogue | Bandwidth |
| K12 | Dequantize-on-load | int8 weight × group scale → fp16 in registers | Built into K1 and K2 load paths | Bandwidth |
| K13 | Argmax / sampling | Largest logit over 151,936 values | Two-stage reduction; host-side first, GPU as a stretch | Bandwidth |

### Kernel specification template

Write one entry in `docs/kernel_specs.md` per kernel, before coding it, with these fields:

- **Signature:** argument names, dtypes, shapes and strides; which are compile-time constants.
- **Layouts:** row-major or packed, alignment requirements, padding rules.
- **Algorithm:** the steps per tile, with the memory space of each tile (global, shared local, register).
- **Tunable parameters:** tile sizes, work-group shape, sub-group size, unroll factor, vector width.
- **Edge cases:** non-multiple sizes, size 1, empty input, maximum context.
- **Reference and tolerance:** the PyTorch function and the row from the tolerance table in section 10.
- **Metric:** GFLOPS or GB/s, and which roofline ceiling applies.
- **Tests:** aligned, non-aligned and size-1 cases.

### Fusion plan

Kernel launches cost host time, so the engine counts them. Unfused, one layer needs about 17 launches; fused, about 8.

| Fused kernel | Replaces | Launches saved per layer |
| --- | --- | --- |
| QKV projection | Separate Q, K and V matmuls (weights concatenated) | 2 |
| QK-norm + RoPE + cache write | Two norms, RoPE, cache write | 3 |
| Output projection + residual | Matmul, add | 1 |
| Gate and up + SwiGLU | Two matmuls and the elementwise kernel | 2 |
| Down projection + residual | Matmul, add | 1 |

Per token that is about 480 launches unfused (28 layers × 17, plus embedding, final norm and LM head) against about 230 fused. Measure the real counts in phase 10 and report the time saved, not only the count.

## 7. TileXe compiler specification

TileXe lets you write what one block of work does on tiles, and decides threads, sub-groups, shared local memory and instruction choice itself. It is deliberately small: correctness and clear structure first, then the optimizations that matter for matmul.

### Language surface

A kernel describes one program instance, like a Triton program. Tile sizes are compile-time constants, memory is touched only through `tile_load` and `tile_store`, and no thread index is exposed.

```python
@tilexe.kernel
def matmul(A: Tensor[f16], B: Tensor[f16], C: Tensor[f16],
           BM: Const, BN: Const, BK: Const):
    pm, pn = program_id(0), program_id(1)
    acc = tile_zeros((BM, BN), f32)
    for k in range(0, A.shape[1], BK):
        a = tile_load(A, (pm * BM, k), (BM, BK))   # out-of-bounds reads give 0
        b = tile_load(B, (k, pn * BN), (BK, BN))
        acc = tile_dot(a, b, acc)                              # fp32 accumulate
    tile_store(C, (pm * BM, pn * BN), tile_cast(acc, f16))     # out-of-bounds writes skipped
```

**Rules**

- A `Tensor` argument carries its pointer, shape and strides; `tile_load` and `tile_store` bounds-check against them, so users never write masks.
- Tile shapes are `Const` powers of two. A kernel is specialized per distinct set of constants and dtypes.
- Every tile operation is collective across the work-group.
- Broadcasting follows NumPy rules; `tile_dot` accumulates in fp32 unless the operands are int8.
- Python loops over `range` become counted loops; tiles may be carried across iterations.
- Unsupported Python (recursion, dynamic lists, exceptions) gives a compile error that points at the source line.

### Operations in the IR

| Op | Result | Lowering to Iris Xe |
| --- | --- | --- |
| `program_id(axis)` | scalar | `get_group_id(axis)` |
| `tile_zeros`, `tile_full`, constants | tile in registers | Per-work-item register initialization |
| `tile_load(tensor, origin, shape)` | tile | Global load with bounds predicate; optionally staged through SLM; block read when aligned |
| `tile_store(tensor, origin, tile)` | none | Global store with bounds predicate |
| `tile_map(fn, tiles...)` | tile | Per-element arithmetic (`add`, `mul`, `exp`, `silu`, casts) in registers |
| `tile_reduce(tile, axis, op)` | tile | Per-item partial, then sub-group reduction, then SLM across sub-groups |
| `tile_dot(a, b, acc)` | tile | Register-blocked FMA; `dot_acc_sat` for int8 |
| `tile_broadcast`, `tile_reshape`, `tile_transpose` | tile | Index remapping, no data movement where possible |
| `tile_cast(tile, dtype)` | tile | Conversion |
| `for_range(start, stop, step, carried)` | carried tiles | Counted loop, optionally unrolled |

Every tile has a **type** (shape, dtype), a **memory space** (global, SLM, register) and, after layout assignment, a **layout** that says how its elements map to work-items.

### How Triton and CUDA ideas map to Iris Xe

| Concept | CUDA / Triton | TileXe on Iris Xe |
| --- | --- | --- |
| Unit of work | Thread block / program | Work-group |
| Lockstep lanes | Warp, 32 lanes | Sub-group, 8, 16 or 32 lanes (device-reported) |
| Fast shared memory | Shared memory | SLM (`__local`) |
| Barrier | `__syncthreads` | `barrier(CLK_LOCAL_MEM_FENCE)` |
| Matrix instruction | Tensor Core `mma` | None; register-blocked FMA, DP4A for int8 |
| Async global-to-shared copy | `cp.async` | None; software pipelining with prefetch |
| Vector load | `ld.global.v4` | `float4`, `half8`, sub-group block read |

### Pass pipeline

Run in this order; each has a switch (`TILEXE_DISABLE_PASSES=fuse,slm`) so benchmarks can ablate it.

| # | Pass | What it does | Test |
| --- | --- | --- | --- |
| 1 | Verify | Check shapes, dtypes, memory spaces, constants | Invalid-program corpus gives expected errors |
| 2 | Infer shapes | Propagate tile shapes through broadcasts and reductions | Golden IR |
| 3 | Fold and clean | Constant folding, common-subexpression elimination, dead-code removal | Golden IR |
| 4 | Fuse | Merge elementwise ops into the producing `tile_dot` or `tile_reduce` epilogue; merge dequantization into `tile_load` | Fused kernel output equals unfused |
| 5 | Assign layout | Pick work-group shape, sub-group size and per-item register block for each tile | Layout never exceeds device limits |
| 6 | Place memory | Decide which tiles go through SLM; insert barriers; avoid bank conflicts by padding | Race-free (checked by repeated runs and a deliberately broken version) |
| 7 | Map sub-groups | Use block reads and shuffles for aligned accesses | Matches the hand-written v3 kernel's access pattern |
| 8 | Unroll and vectorize | Unroll inner loops, widen loads | Register use stays under the budget |
| 9 | Select instructions | Choose `dot_acc_sat` for int8 and fused multiply-add for floats | int8 results exact against reference |
| 10 | Emit OpenCL C | Print deterministic source | Same IR gives byte-identical source |

### Code generation and caching

- One OpenCL C source per specialization, named from the kernel and its constants (`matmul_f16_BM64_BN64_BK16`).
- Required attributes: `reqd_work_group_size` and, where used, `intel_reqd_sub_group_size`; `cl_khr_fp16` is enabled when fp16 appears.
- The source goes to the phase 1 runtime, which has the driver compile it at first use and caches binaries on disk under a hash of source, build options, device name and driver version. Hand-written and generated kernels share this cache.
- Debug switches: `TILEXE_DUMP_IR=1`, `TILEXE_DUMP_CL=1`, `TILEXE_NO_CACHE=1`, `TILEXE_DISABLE_PASSES=<list>`.

### Autotuner (optional, phase 11)

| Item | Specification |
| --- | --- |
| Configuration | `Config(BM, BN, BK, wg_shape, sg_size, unroll, use_slm, vec_width)` |
| Search space | Powers of two within device limits; sub-group sizes limited to those the device reports |
| Pruning | Reject configurations that need more SLM than the device has, exceed the maximum work-group size, or do not divide the tile evenly |
| Strategy | Start from a rule-based default; random search under a time budget; exhaustive grid only for the matmul heatmap |
| Measurement | 3 warm-up runs, then at least 10 timed runs using device profiling events; keep the median |
| Cache key | Kernel, shape, dtypes, device name, driver version |
| Reporting | Tuning time, default versus tuned speed, the winning configuration |

### Scope limits (stated up front)

- Single device, static tile shapes, no automatic differentiation, no dynamic parallelism.
- No matrix-hardware path, because Iris Xe has none.
- Only the operations needed for Qwen3 inference; the goal is a working, measurable compiler rather than a general one.

## 8. Model loading, quantization and the Qwen3 engine

The engine loads `Qwen/Qwen3-0.6B` (and `Qwen/Qwen3-1.7B` for the stretch goal) from the Hugging Face Hub, converts them once into a quantized `.tilexe` file, and then runs from that file. Batch size is 1 and the context is capped at 2,048 tokens.

### Loading pipeline

1. `snapshot_download(repo_id, allow_patterns=["config.json", "generation_config.json", "tokenizer*", "vocab.json", "merges.txt", "*.safetensors"])` into `$HF_HOME`.
2. Read `config.json`; assert the architecture is `Qwen3ForCausalLM`; record `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `rms_norm_eps`, `rope_theta`, `vocab_size` and `tie_word_embeddings`.
3. Open each safetensors shard with `safe_open`, which reads tensors on demand by name.
4. For each tensor in turn: convert to fp32, quantize or cast, write to the output file, release the tensor.
5. Verify the file by re-reading every tensor, dequantizing and comparing with the original.

Hugging Face tensor names to expect (weights are `[out, in]`): `model.embed_tokens.weight`; per layer `input_layernorm`, `self_attn.{q,k,v,o}_proj`, `self_attn.{q,k}_norm`, `post_attention_layernorm`, `mlp.{gate,up,down}_proj`; then `model.norm.weight`. With `tie_word_embeddings: true` there is no separate `lm_head`; check this against the file list rather than assuming it.

### Execution dtypes

| Tensor | Stored as | Computed in | Reason |
| --- | --- | --- | --- |
| Linear weights | int8 + fp16 scale per group of 128 (or fp16 for the fp16 mode) | fp16 after dequantization in registers | Cuts memory traffic, the decode bottleneck |
| Embedding and LM head (tied) | int8 + scales | Dequantized per row or tile | 156M weights in the 0.6B model, read every token |
| Norm weights, Q/K-norm weights | fp32 | fp32 | Tiny, and sensitive to rounding |
| Residual stream (hidden states) | fp32 | fp32 | Known risk: fp16 hidden states can overflow in some models; an fp16 residual is an experiment, not the default |
| Matmul inputs (normed activations) | fp16 | fp16 multiply, fp32 accumulate | Halves activation traffic |
| KV cache | fp16 | fp16 | 112 KiB per token |
| Logits | fp32 | fp32 | Sampling accuracy |

### Quantization

Symmetric, per group of 128 weights along the input dimension (`K`), one fp16 scale per group:

```latex
s_g = \frac{\max_{i \in g} |w_i|}{127}, \qquad q_i = \operatorname{clamp}\big(\operatorname{round}(w_i / s_g),\, -127,\, 127\big), \qquad \hat{w}_i = q_i \, s_g
```

Each reconstructed weight is within `s_g / 2` of the original. Report per-layer relative error `||W - Ŵ|| / ||W||`, the worst-case weight error and the distribution of scales. Int4 (two weights per byte, group size 64 or 128) is a stretch goal, evaluated by perplexity.

### The `.tilexe` file

| Part | Content |
| --- | --- |
| Header (JSON) | Source repo id and commit, copy of the config, quantization mode, group size, tensor table (name, shape, dtype, offset, bytes), conversion tool version |
| Tensor blobs | Aligned to 4,096 bytes so they can be memory-mapped and handed to the GPU without a copy (zero-copy host-pointer buffers are an experiment worth measuring on shared memory) |
| Layout (v1) | Weights stay `[N][K]` row-major with `K` contiguous: GEMV reads rows contiguously and matmul loads `K` slices with block reads. Tile-interleaved repacking is a measured experiment, not the default |

### Forward pass

```latex
h = x + \operatorname{Attn}\big(\operatorname{RMSNorm}(x)\big), \qquad y = h + W_{down}\big(\operatorname{silu}(W_{gate}\,\hat h) \odot W_{up}\,\hat h\big), \quad \hat h = \operatorname{RMSNorm}(h)
```

Inside `Attn`: project to Q, K, V; apply RMSNorm to every head vector of Q and K (Qwen3's QK-norm); apply RoPE; append K and V to the cache; compute causal grouped-query attention with scale `1/sqrt(128)`; project the result with `W_o`.

**KV cache.** Layout `[layer][kv_head][position][128]` in fp16, allocated once for 2,048 positions: 28 layers × 8 heads × 128 × 2 bytes × 2 (K and V) = 112 KiB per token, 235 MB at full context.

**Prefill.** Process the prompt in chunks (128 or 512 tokens) with the matmul and prefill-attention kernels; only the last position's logits are needed.

**Decode.** One token per step through the GEMV and decode-attention kernels; at most one host synchronization per token, to read the logits (about 0.6 MB in fp32) for sampling.

### Tokenizer, chat template and generation

- Tokenizer from `AutoTokenizer.from_pretrained`; build prompts with `apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)` so benchmark outputs are short and comparable.
- Stop token ids come from `generation_config.json`, not hard-coded.
- Sampling: greedy for all correctness and benchmark runs (deterministic); temperature, top-k and top-p for the chat demo.
- Fixed benchmark prompts: four prompts of about 32, 128, 512 and 1,024 tokens plus one short chat prompt, stored in `bench/prompts/` and decoded for 128 new tokens.

### Engine interface

```python
engine = Engine.from_file("qwen3-0.6b-int8.tilexe", kernels="opencl", max_context=2048)
for piece in engine.generate(messages, max_new_tokens=128, sampling=Greedy()):
    print(piece, end="", flush=True)
print(engine.stats)   # ttft_ms, prefill_tok_s, decode_tok_s, peak_rss_mb, launches_per_token
```

`kernels` is `"torch"`, `"opencl"` or (from phase 12) `"tilexe"`, and `overrides={"attention_decode": "torch"}` moves single operations to another backend. The engine code is the same for every backend, so a difference in speed or output between two runs comes from the kernels alone.

## 9. Benchmark methodology

Every number in the project comes from one protocol, one result schema and one set of definitions, so any two results can be compared. A result without its raw file, system information and commit hash is not reported.

### Metric definitions

| Metric | Definition | Used for |
| --- | --- | --- |
| Kernel time | Device time from OpenCL profiling events (`end - start`) | All kernel results |
| GFLOPS | `2·M·N·K / time` for matmul; analytic FLOP count per kernel otherwise | Compute-bound kernels |
| GB/s | Bytes read plus bytes written under a stated model, divided by time. Model written next to each kernel (for GEMV: weight bytes + scale bytes + vector bytes) | Bandwidth-bound kernels |
| Roofline fraction | Achieved GFLOPS or GB/s divided by the measured ceiling for that dtype | Every kernel |
| Arithmetic intensity | FLOPs divided by bytes moved | Placing a kernel on the roofline |
| TTFT | Wall time from `generate()` call to first token returned | Model latency |
| Prefill tokens/s | Prompt tokens divided by prefill wall time | Model throughput |
| Decode tokens/s | (New tokens − 1) divided by decode wall time | Model throughput |
| Inter-token latency | Per-token wall time; report median and p95 | Stalls and jitter |
| Peak RSS | Maximum resident memory of the process | Memory budget |
| Launches per token | Kernel enqueues per decoded token | Fusion effect |
| Compile time | IR build, pass pipeline, source emit and driver build, reported separately | Compiler cost |
| Energy per token (optional) | Package energy from `/sys/class/powercap/intel-rapl*` divided by tokens, only if readable | Efficiency |

### Measurement protocol

1. **Machine state.** Plugged in; power profile fixed with `powerprofilesctl set performance`; no other applications; Wi-Fi may stay on but no downloads. Record the profile, kernel and driver versions.
2. **Cool-down.** Wait for an idle period (60 s) between model runs and until the temperature is back near its idle value; log temperature and GPU clock (`/sys/class/drm/card0/gt_cur_freq_mhz`, `intel_gpu_top`) during every run.
3. **Warm-up.** At least 10 untimed iterations per kernel configuration; one full untimed generation per model configuration. JIT compilation and page-in are excluded from steady-state numbers and reported as cold-start cost.
4. **Repetitions.** Kernels: at least 30 timed iterations per process, in 3 separate process launches. Models: 5 timed generations per configuration, 128 new tokens each.
5. **Pinning.** Pin the CPU baseline to a fixed set of cores with `taskset`; report which. GPU runs keep the host thread on one performance core.
6. **Ordering.** Interleave variants in ABBA order, so thermal drift hits both equally, and randomize shape order.
7. **Synchronization.** Kernel results use device events; end-to-end results use `time.perf_counter_ns()` around the whole call, after the queue has finished.
8. **Correctness first.** A benchmark only records a result if the kernel passes its correctness check on the same inputs.
9. **Storage.** Raw samples go to JSON per the schema in section 4; summaries and plots are generated from those files only.

### Statistics

- Report median, 5th and 95th percentile, inter-quartile range and number of samples; never only a mean.
- Report the coefficient of variation per result; rerun anything above 5% after checking for background load.
- A speedup claim needs a ratio of medians with a bootstrap 95% confidence interval (`bench/stats.py`); an interval that includes 1.0 is reported as no difference.
- Outliers are kept in the raw file and marked; they are removed from summaries only by a documented rule (more than 3 median absolute deviations from the median) and the count removed is shown.

### Benchmark matrix

| Group | What is measured | Variants and shapes | Baselines |
| --- | --- | --- | --- |
| B1 Hardware limits | Bandwidth by buffer size; peak GFLOPS for fp32, fp16, int32, int8 dot; empty-kernel latency; SLM bandwidth; sustained clock and temperature | 1 MB to 512 MB buffers; work-group sizes sweep | Datasheet figures (Iris Xe) |
| B2 Matmul | GFLOPS and roofline fraction | Square 256 to 2048; model shapes from section 6 at `M` = 32, 128, 512; v0 to v7, TileXe default, TileXe tuned (if phase 11 is done) | PyTorch CPU (fp32), best hand-written kernel |
| B3 GEMV | GB/s and roofline fraction | Model shapes at `M` = 1; fp16 and int8; four GEMV variants, TileXe | PyTorch CPU, STREAM ceiling |
| B4 Other kernels | GB/s | RMSNorm, softmax, RoPE, SwiGLU, embedding at hidden sizes 1024 and 2048; attention at context 128, 512, 1024, 2048 | PyTorch CPU, hand-written |
| B5 Compiler | Compile time; pass ablation (each pass off in turn); fused versus unfused; tuned versus default (if phase 11 is done); cold versus cached start | Matmul and attention kernels | Hand-written OpenCL |
| B6 Model | TTFT, prefill and decode tokens/s, inter-token latency, peak RSS, launches per token | 0.6B (and 1.7B if the stretch goal is done); fp16 and int8; the engine on its `torch`, `opencl` and `tilexe` backends; prompts of 32, 128, 512, 1,024 tokens; 128 new tokens | The engine's `torch` backend, llama.cpp (see below), Hugging Face on the CPU |
| B7 Model ablations | Effect of fusion, autotuning (if done), int8 versus fp16, GPU versus CPU decode, `tilexe` versus `opencl` kernels | 0.6B, one factor at a time | Full configuration |

**Model baselines.** The engine on its own `torch` backend is the first baseline: same graph, same weights, same sampler, no custom kernels, so the gap to `opencl` and `tilexe` is the kernels' contribution alone. Run llama.cpp on the same machine with a GGUF of the same model at F16 and Q8\_0 (the closest match to int8 weights), using its CPU build and its Vulkan build. Use the same prompts and 128 new tokens, and measure with `llama-bench` plus one end-to-end run. State the quantization difference next to every comparison: Q8\_0 uses block size 32, TileXe uses group size 128. Add Hugging Face `transformers` on the CPU as the naive reference.

### Figures to produce

| Figure | Shows | Source |
| --- | --- | --- |
| F1 | Iris Xe roofline with measured ceilings | B1 |
| F2 | Matmul ladder: GFLOPS per variant, with roofline fraction | B2 |
| F3 | GEMV: GB/s per variant against the STREAM ceiling | B3 |
| F4 | Every kernel placed on the roofline | B2 to B4 |
| F5 | Pass ablation: matmul GFLOPS with each pass disabled | B5 |
| F6 | Autotuner heatmap over two parameters (if phase 11 is done) | B5 |
| F7 | Prefill and decode tokens/s per kernel backend, and against llama.cpp | B6 |
| F8 | Inter-token latency distribution | B6 |
| F9 | Launches per token and time per token, fused versus unfused | B7 |
| F10 | Model ablations as a waterfall from the `torch` backend to the full configuration | B7 |

### Reporting template (one per benchmark group)

Setup (machine state, versions, command) · raw file path · summary table (median, p5, p95, n, CV) · figure · one paragraph interpreting the result against the roofline · caveats.

### Threats to validity and how each is handled

| Threat | Handling |
| --- | --- |
| Thermal throttling or clock changes | Log clock and temperature; cool-down between runs; discard runs where the clock drops below a threshold set from B1 |
| Background load | Check `top` before each run; rerun if CV exceeds 5% |
| Shared memory bandwidth (CPU and GPU compete) | Never run CPU and GPU benchmarks at the same time, except the deliberate hybrid test |
| JIT and cache effects | Separate cold start from steady state; clear the kernel cache for compile-time tests only |
| Python overhead in small kernels | Report device time and wall time separately; B1 measures launch overhead |
| Unequal quantization in baselines | State the difference beside each comparison; also compare logit error |
| Selective reporting | All raw files are kept; the report lists every configuration run, including the ones that lost |

## 10. Evaluation: correctness, accuracy and quality

Speed is reported only for code that is correct, and correctness is checked at six levels, from a single kernel to model output quality. All thresholds below are starting targets; if you change one, record the reason in `docs/kernel_specs.md`.

### Verification levels

| Level | Checks | Tool | When |
| --- | --- | --- | --- |
| 1 Kernel | Output against a PyTorch fp32 reference | `pytest`, `tests/kernels/` | Every change |
| 2 Compiler pass | Golden IR before and after each pass; output equal with each pass disabled in turn | `pytest`, `tests/passes/` | Every change to a pass |
| 3 Differential | `tilexe` against `opencl` against `torch` backend, per operation, on the same inputs | `eval/differential.py` | Phase 12, and before each benchmark after it |
| 4 Layer | Hidden states per layer against Hugging Face fp32 | `eval/layer_diff.py` | Phases 9 and 12, and after any backend or kernel swap |
| 5 End to end | Logits, top-1 tokens, greedy generations against Hugging Face | `eval/generation_checks.py` | Phases 9, 10 and 12 |
| 6 Quality | Perplexity and a fixed prompt set | `eval/perplexity.py`, `eval/prompt_set.py` | Phase 12 and each new quantization mode |

### Numerical tolerances per kernel

Error metric: `max|a - b| / max|b|` over the whole output (normalized maximum error), computed against a PyTorch fp32 reference that uses the same fp16-rounded inputs.

| Kernel | Reference | Tolerance (fp16 mode) | Tolerance (int8 weights) |
| --- | --- | --- | --- |
| Matmul, GEMV | fp32 matmul of the same inputs | ≤ 2e-3 | ≤ 2e-3 against the dequantized weights; error against the original weights is reported, not gated |
| RMSNorm, QK-norm | fp32 `RMSNorm` | ≤ 1e-3 | not applicable |
| Softmax | fp32 softmax | ≤ 1e-3 absolute | not applicable |
| RoPE | fp32 rotation | ≤ 1e-3 | not applicable |
| Decode and prefill attention | fp32 scaled dot-product attention with causal mask | ≤ 3e-3 | not applicable |
| SwiGLU | fp32 `silu(g) * u` | ≤ 2e-3 | not applicable |
| Embedding gather | Table lookup | Exact | Within 1 fp16 unit in the last place of the dequantized value |
| Sampling argmax | `torch.argmax` | Exact (ties resolved to the lowest index) | Exact |

### Required test cases for every kernel

- Tile-aligned shapes, non-aligned shapes in each dimension, and size 1 in each dimension; `K` smaller than `BK`.
- Large-magnitude inputs (±1,000) for softmax and RMSNorm to test stability; all-equal rows; all-zero rows (RMSNorm epsilon).
- Context lengths 1, 2, 127, 128, 129 and 2,048 for attention.
- Offset and unaligned buffer views.
- A randomized sweep: 200 seeded random shapes per kernel (`make test-fuzz`); failures print the seed and shape.
- No `inf` or `NaN` in any output unless the input contains one.

### Model-level targets

Reference: Hugging Face `transformers` on the CPU in fp32, same tokenizer, same prompts. Every kernel backend must meet these targets: `torch` and `opencl` in phase 9, `tilexe` in phase 12.

| Check | fp16 weights | int8 weights |
| --- | --- | --- |
| Cosine similarity of hidden states, every layer | ≥ 0.9999 | ≥ 0.999 |
| Top-1 next-token agreement over the fixed prompts | 100% | ≥ 98% |
| Mean KL divergence of next-token distribution (reference to TileXe) | ≤ 0.005 | ≤ 0.02 |
| Greedy generation, first 32 tokens | Identical | Report the first divergence position |
| Largest hidden-state magnitude per layer | Logged; any `inf` or `NaN` fails the run | Same |

If the fp32-residual design in section 8 is changed to an fp16 residual stream, rerun all of these before keeping it.

### Quality evaluation

- **Perplexity.** WikiText-2 test split, windows of 512 tokens, the same first 64 windows (about 32,000 tokens) for every configuration so runs finish on an iGPU. Report Hugging Face fp32, TileXe fp16, TileXe int8 (and int4 if built). Target: int8 within 1% relative perplexity of fp16.
- **Prompt set.** Twenty fixed prompts with short checkable answers (facts, arithmetic, unit conversion, one translation, one short code task). Report the match rate of TileXe against Hugging Face fp32 outputs and keep all outputs in the results folder.
- **Generation health.** On five 128-token generations, record repetition rate (share of repeated 4-grams) and confirm the stop token is produced when expected.

### Compiler evaluation

| Question | Measurement |
| --- | --- |
| Is generated code competitive? | Generated matmul GFLOPS divided by the best hand-written kernel's, per shape |
| What did each optimization contribute? | Matmul and GEMV GFLOPS with each pass disabled in turn (figure F5) |
| Is tuning worth its cost? | Tuned versus default speed against tuning time |
| Is the DSL worth using? | Lines of code for each kernel in the DSL, in hand-written OpenCL and in Triton |
| What does compilation cost? | Time per stage; cold versus cached start |
| Is the compiler deterministic? | Same IR gives byte-identical OpenCL source across two runs |

### Regression and reproducibility checks

- `make bench-smoke` runs a small fixed set (one shape per kernel, one 0.6B generation) and compares medians with `bench/baselines.json`; a result more than 15% slower than baseline, outside the measured noise, fails.
- Before tagging `v1.0`, clone the repository fresh, build a new virtual environment and run `make env test bench-smoke`; it must pass with no manual steps.

### Understanding check (you can explain these without notes)

- Why is single-token decode limited by memory bandwidth, and how does that follow from the roofline?
- What is a sub-group, what does a sub-group reduction replace, and how does tile size change SLM use?
- What does a tile-level language hide from you, and what does it cost when the compiler guesses wrong?
- What takes the place of a matrix-multiply unit on hardware that has none, and what does that cost?
- Why does quantizing the LM head matter for the 0.6B model?
- What changed between your hand-written matmul variants, and which change gave the largest gain on your own roofline?

## 11. Risks, fallbacks and decision gates

The likeliest problems are thermal noise, the compiler growing past its scope, and decode on Iris Xe being no faster than the CPU; the first two have fixed responses, and the third is a finding to report, not a failure.

### Risk register

| # | Risk | Exposure | Early signal | Mitigation and fallback |
| --- | --- | --- | --- | --- |
| 1 | OpenCL does not list the Iris Xe | Medium | `clinfo` shows no GPU in phase 1 | Check the `render` group, kernel version and `intel-opencl-icd`; try Intel's graphics PPA; if still absent, use `pocl` (OpenCL on the CPU) so kernel, engine and compiler work continue, and mark GPU results as pending |
| 2 | Matmul far below the expected fraction of peak | Medium | Best hand-written variant under 30% of measured fp32 peak | Check sub-group size, SLM bank conflicts and register pressure one at a time; if the ceiling is real, lower the target and let the roofline explain it |
| 3 | Thermal throttling and noisy timings on a 15 W laptop chip | High | Coefficient of variation above 5%; GPU clock falling during runs | Cool-down between runs, shorter bursts, a hard surface or stand, report sustained and burst numbers separately |
| 4 | Out of memory while loading a model (most likely the 1.7B stretch goal) | Low | Peak RSS above 6 GB; swap in use | Convert one tensor at a time, memory-map files, use int8 or int4, close the browser; stay on 0.6B |
| 5 | Disk fills up | Medium | Under 3 GB free | Delete the Hugging Face cache after conversion, keep one large model at a time, skip full oneAPI |
| 6 | fp16 overflow or `NaN` in activations | Medium | `inf` or `NaN` in the layer diff or the per-layer maximum log | Keep the residual stream and norms in fp32 (the default); check bf16 to fp16 conversion range |
| 7 | `import triton` or the interpreter fails without a GPU | Low | Phase 1 check fails | Check kernels against the PyTorch references alone; Triton is not on the critical path |
| 8 | Compiler scope creep | High | Phase 7 running well past plan; passes not on the matmul critical path | Obey the scope limits in section 7; finish the vertical slice (matmul, softmax, RMSNorm) first; any operation the compiler cannot yet produce stays on the `opencl` backend, and the report says so |
| 9 | Decode on Iris Xe is no faster than the CPU | High | B6 results; similar laptops showed 0.77–1.18x CPU decode speed in an outside benchmark | Report it as the memory-bandwidth finding it is, explain it with the roofline, show the hybrid test, and put the emphasis on prefill |
| 10 | A baseline will not build (llama.cpp Vulkan) | Medium | Build errors in phase 12 | Use CPU and Vulkan builds only, or prebuilt releases; list baselines that were not run; never quote numbers that were not measured here |
| 11 | Driver or kernel update changes performance mid-project | Low | `system_info.json` differs between runs | Pin versions, avoid `apt upgrade` during benchmark phases, rerun affected results |
| 12 | GPU hang or driver reset on a long kernel | Medium | `dmesg` shows an `i915` hang message | Split large dispatches, keep each launch short, reduce register pressure, record the offending configuration in the tuner as invalid |
| 13 | Shared-memory race bugs in SLM code | Medium | Results change between runs | Run each kernel 100 times and compare; test with a barrier removed to confirm the test catches it; keep the hand-written version as an oracle |
| 14 | The ops interface does not fit generated kernels | Low | Phase 12 needs signature or layout changes to the interface | Write the signatures in `docs/kernel_specs.md` before phase 9, from the section 6 template; change them later only with every backend updated in the same commit |

### Decision gates

| Gate | After phase | Question | If yes | If no |
| --- | --- | --- | --- | --- |
| G1 | 1 | Does OpenCL see the Iris Xe and run a kernel? | Continue | Fix the driver, or continue on `pocl` and defer GPU numbers |
| G2 | 2 | Are bandwidth and compute ceilings measured with coefficient of variation under 5%? | Continue | Fix the noise sources in section 9 before measuring anything else |
| G3 | 4 | Is the best matmul at least 30% of measured fp32 peak? | Build the compiler (phases 6 and 7) | Investigate first; a compiler targeting a poorly understood kernel has nothing to match |
| G4 | 7 | Is the generated matmul at least 60% of hand-written? | Continue; generated kernels join the engine in phase 12 | Freeze the compiler as a prototype, limit the `tilexe` backend to the operations it produces correctly, keep the engine on `opencl` and report the measured gap |
| G5 | 9 | Do hidden states match Hugging Face within the section 10 targets? | Start performance work | Fix correctness first; no speed numbers until it passes |

## 12. Deliverables, open-source release and documentation

The project is done when a stranger with a similar laptop can clone the repository, install it, chat with the model on their own machine, reproduce the report, and see that every claim in the README traces to a raw result file.

### What someone else gets

| Command | What it does |
| --- | --- |
| `tilexe doctor` | Checks the machine: Iris Xe visible to OpenCL, the three extensions, the `render` group, RAM and disk; prints the fix for anything missing |
| `tilexe bench --quick` | A few minutes of measurements (bandwidth, peak compute, matmul, GEMV) written to `results/`, with the machine's details |
| `tilexe convert Qwen/Qwen3-0.6B --dtype int8` | Downloads the model from Hugging Face and writes the `.tilexe` file on the user's own machine; weights are never redistributed |
| `tilexe chat` | The chat CLI on Iris Xe, with the stats line; `--kernels opencl` or `tilexe` picks the kernels it runs on |
| `tilexe compile examples/matmul.py --dump-ir --dump-cl` | Shows one kernel going through the compiler, for learning |

**Supported hardware.** Tested: the laptop in section 2. Expected to work: other Intel laptops with Iris Xe graphics on Ubuntu 24.04 with at least 16 GB of RAM; `tilexe doctor` says what differs, and numbers will differ. Not supported: Windows, macOS, discrete or NVIDIA GPUs.

**Two ways to use it.** Users install it and run the commands above. Learners follow `docs/chapters/` from chapter 1; each `phase-N-done` tag is a checkpoint they can compare their own code with.

**Community results.** `tilexe bench --quick` writes one JSON file per machine. Other people can add theirs to `results/community/` by pull request, and the README keeps a small table of machines and their measured ceilings.

### Deliverables checklist

- [ ] **Repository** with the layout in section 4, a `Makefile` and every phase tagged.
- [x] **License:** MIT, in `LICENSE`.
- [ ] **Packaging:** `pyproject.toml` so `pip install -e .` gives the `tilexe` command; pinned `requirements.lock`.
- [ ] **`docs/install.md`:** every step from a fresh Ubuntu 24.04 install, tested by the clean-account test in phase 12.
- [ ] **`docs/troubleshooting.md`:** no GPU in `clinfo`, missing `render` group, missing extensions, out of memory, slow or noisy numbers.
- [ ] **`CONTRIBUTING.md`:** how to report a problem with the machine's `tilexe doctor` output, and how to add community results.
- [ ] **README** (outline below) with the best figures embedded.
- [ ] **`docs/architecture.md`:** the section 3 diagram, the ops interface and the module contracts, updated to what was built.
- [ ] **`docs/kernel_specs.md`:** one entry per kernel from the section 6 template.
- [ ] **`docs/compiler.md`:** DSL rules, IR reference, pass list with before-and-after IR for the matmul kernel.
- [ ] **`docs/benchmarks.md` and `report.md`:** all benchmark groups, figures F1 to F10, interpretation paragraphs, threats to validity.
- [ ] **`docs/lessons.md`:** what surprised you in each phase.
- [ ] **Results archive:** raw JSON, `system_info.json`, IR dumps and logs for the reported run.
- [ ] **Demo:** a short terminal recording of the chat CLI generating text on Iris Xe, with the stats line visible.
- [ ] **Write-up:** a blog-style article (about 1,500 to 2,500 words) built from `lessons.md` and the report.

### README outline

1. One-paragraph summary and a figure (roofline with kernels placed on it).
2. Who it is for, and the supported hardware.
3. What it is and what it is not (non-goals from section 1).
4. Quick start: install, `tilexe doctor`, convert, chat.
5. Architecture diagram and a table of modules.
6. Results: three headline figures (matmul ladder, model speed per kernel backend and versus llama.cpp, compiler pass ablation), each with one sentence of interpretation and a link to the raw files.
7. How to reproduce: the `make` targets and expected run times.
8. Compiler tour: one kernel from DSL to IR to OpenCL, side by side.
9. Learn by building it: link to `docs/chapters/`.
10. Community results, and how to add yours.
11. Limitations and honest comparisons (including where a baseline won).
12. References, acknowledgements and license.

### Honesty rules for claims

- Quote only numbers from your own result files, with the hardware and commit named.
- Name the laptop every time ("on an i7-1355U with Iris Xe"); never imply that other machines will get the same numbers.
- State quantization differences beside every baseline comparison.
- Credit Triton, the Qwen team, Hugging Face and llama.cpp, and check the model licenses on the Hub before redistributing weights; distribute conversion scripts, not converted files.

### Profile text (for anyone who builds it; fill the brackets from your own results only)

> **TileXe** — a tile-based kernel compiler and LLM inference engine for Intel Iris Xe. Designed a Python tile DSL with an IR, \[N\] optimization passes (fusion, SLM placement, sub-group mapping, DP4A selection) and an OpenCL backend; the generated matmul reaches \[X\]% of the hand-written kernel and \[Y\]% of the measured fp32 peak. Ran Qwen3-0.6B in int8 end to end on an integrated GPU (\[P\] tokens/s prefill, \[D\] tokens/s decode) and validated it against Hugging Face (top-1 agreement \[A\]%, perplexity within \[B\]%). Checked every kernel against independent Triton reference kernels.

One-line version: *Tile-level GPU kernel compiler for Intel integrated graphics, running Qwen3 end to end.*

### Stretch goals (only after the gate for phase 12 passes)

| Priority | Goal | Why it is worth doing |
| --- | --- | --- |
| 1 | Qwen3-1.7B | The same code on a model three times larger; it must convert and load under 6 GB peak RSS, otherwise try int4 |
| 2 | Int8 activations with `dot_acc_sat` for prefill | Uses the only matrix-like instruction Iris Xe has |
| 3 | Int4 weights | Raises the decode ceiling; adds an accuracy trade-off to evaluate |
| 4 | Tile-interleaved weight repacking | Tests whether layout, not tile size, limits matmul |
| 5 | GPU-side sampling | Removes the per-token logits read-back |

### Definition of done

All required phase gates passed (phase 11 is optional); success criteria 1 to 8 in section 1 each marked met, or not met with the measured reason; the clean-account install test passes; `make env test bench-smoke` passes on a fresh clone; the report builds from the archived results; the README is complete.

## 13. Glossary, assumptions and sources

### Keyword map

| Area | Term | Meaning in this project |
| --- | --- | --- |
| GPU model | Kernel | A function run in parallel over many data elements; here, a GPU function, not the Linux kernel |
| GPU model | Work-item / work-group | One thread of work / a group of work-items that share SLM and can synchronize (CUDA: thread / block) |
| GPU model | Sub-group | Work-items executing in lockstep, 8, 16 or 32 wide on Intel (CUDA: warp) |
| GPU model | SLM | Shared local memory, fast on-chip memory shared inside a work-group (CUDA: shared memory) |
| GPU model | EU | Execution unit, the Intel GPU's basic compute block |
| GPU model | Coalescing | Neighbouring work-items reading neighbouring addresses so one memory transaction serves many |
| GPU model | Bank conflict | Several work-items hitting the same SLM bank at once, serializing access |
| GPU model | Register pressure | Too many live values per work-item, reducing parallelism or spilling to memory |
| Tile model | Tile | A small block of a tensor handled by one program instance |
| Tile model | Program instance | One run of the kernel body for one tile of the output; Triton's `program_id` |
| Tile model | Masking / bounds predicate | Skipping loads and stores that fall outside the tensor |
| Tile model | Epilogue fusion | Folding elementwise work into the end of a matmul so results are not written and re-read |
| Tile model | Online softmax | Computing softmax in one pass with a running maximum and sum |
| Tile model | Software pipelining | Overlapping the next tile's loads with the current tile's compute |
| Compiler | AST, IR, SSA | Syntax tree of the Python source; the compiler's own program form; one-assignment-per-value form |
| Compiler | Pass / lowering | A transformation of the IR / translating high-level ops into lower-level ones |
| Compiler | Layout | The mapping from tile elements to work-items and registers |
| Compiler | JIT, autotuning | Compile at first use; search configurations by timing them |
| Compiler | Ablation | Switching one optimization off to measure its contribution |
| Hardware | Tensor Core | NVIDIA's matrix-multiply unit; Iris Xe has none, which is why TileXe uses register-blocked FMA |
| Hardware | XMX | Intel's matrix unit on Arc and data-centre GPUs; not present on Iris Xe |
| Hardware | DP4A | Four int8 multiplies accumulated into an int32 in one instruction |
| Hardware | AVX2, AVX-VNNI | Your CPU's vector and int8 dot-product instructions (used for the CPU baseline) |
| Performance | Roofline | A plot of achievable performance against arithmetic intensity, capped by peak compute and bandwidth |
| Performance | Arithmetic intensity | FLOPs per byte moved |
| Performance | Memory-bound / compute-bound | Limited by bandwidth / by arithmetic throughput |
| Performance | TTFT, prefill, decode | Time to first token; processing the prompt; generating tokens one at a time |
| LLM | RMSNorm, RoPE, GQA, QK-norm, SwiGLU | Normalization; rotary position encoding; grouped-query attention (16 query heads over 8 KV heads); per-head norm on Q and K; gated activation |
| LLM | KV cache | Stored keys and values of past tokens, reused at each decode step |
| LLM | Weight-only quantization | Storing weights as int8 or int4 with scales and computing in higher precision |
| LLM | Perplexity, KL divergence | Language-model quality score; distance between two next-token distributions |
| Tools | `pyopencl`, `clinfo`, `intel_gpu_top` | Python OpenCL bindings; device query; Intel GPU monitor |
| Tools | `TRITON_INTERPRET` | Run Triton kernels on the CPU in Python |

### Assumptions to verify in phase 1

These came from documentation, other laptops or general knowledge, not from the target machine. Check each before relying on it.

- The driver exposes OpenCL on the Iris Xe with `cl_khr_integer_dot_product`, `cl_intel_subgroups` and `cl_khr_fp16`, and the EU count and clock are what section 2 assumes (96 EUs, about 1.3 GHz).
- `pip install triton` imports and the interpreter runs on a machine without a GPU.
- `pyopencl` installs cleanly against the system OpenCL loader.
- The model file sizes in section 2 (estimates from parameter counts).
- The tensor names in section 8 and the `enable_thinking` option of the Qwen3 chat template (check the files and template you download).
- The RAM's channel configuration, which sets the decode ceiling.

### Sources opened while preparing this plan

- [Intel XPU backend for Triton](https://github.com/intel/intel-xpu-backend-for-triton): supported GPUs listed as Data Center Max and Flex, Arc A770, Arc B580 and Arc Pro B-Series; no Iris Xe.
- [Gemma 4 E2B on an Intel Iris Xe laptop: Vulkan, SYCL, OpenVINO or the CPU](https://www.neura.market/directories/midjourney/blog/devto-5170993): prefill and decode speeds on 13th-generation laptops (a similar i5-1335U, not the reference i7-1355U).
- [Qwen3-1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) and [Qwen3-0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json): all model dimensions used above.

### Further reading (found in search results; not read in full)

- [Debugging Triton and the interpreter](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)
- [Intel hardware support table for Raptor Lake graphics](https://dgpu-docs.intel.com/overview/supported-hardware/i915-driver-gpus.html)
- [Intel Xe GPU architecture guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html)
- [Programming Intel XMX with SYCL joint matrix](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/programming-intel-xmx-using-sycl-joint-matrix.html) (note that it requires matrix hardware)
- [OpenCL `cl_intel_subgroups` extension](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroups.html) and the [Intel SGEMM sample article](https://www.codeproject.com/Articles/994769/SGEMM-for-Intel-Processor-Graphics)
- [llama.cpp SYCL backend notes](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/SYCL.md)

As of 16 December 2026.
