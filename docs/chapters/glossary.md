# Glossary

Every technical word used in the chapters, in plain words, with the chapter that explains it properly. If a word in a chapter stops you, look here, then carry on reading.

| Word | Plain meaning | Chapter |
| --- | --- | --- |
| Ablation | Turn one compiler pass off and measure how much slower things get | 15 |
| Activations | The numbers flowing through the model while it runs, as opposed to the stored weights | 9 |
| Arithmetic intensity | FLOPs done for each byte moved to or from memory | 6 |
| AST (abstract syntax tree) | Python's own tree view of a function's source code | 14 |
| Attention | The step where each token looks back at earlier tokens and mixes in what's relevant | 12 |
| Autotuning | Trying many settings for a kernel, timing each, and keeping the fastest. Optional in TileXe | 19 |
| Bandwidth | How many bytes per second memory can deliver, in GB/s | 5 |
| Bank conflict | Several work-items hitting the same part of shared memory at once, so they wait in line | 5 |
| Barrier | A point where every work-item in a work-group waits until all have arrived | 3 |
| bf16 | A 2-byte number format with the same range as fp32 but fewer digits | 2, 9 |
| Buffer | A block of memory that a kernel can read or write | 4 |
| Coalescing | Neighbouring work-items reading neighbouring memory, so one memory fetch serves them all | 5 |
| Compiler | A program that turns code in an easy language into code the machine runs | 1, 14 |
| Compute-bound | Limited by how fast the chip can do maths | 6 |
| CV (coefficient of variation) | How much repeated timings spread out, as a share of the median. Over 5% means the run was disturbed | 6, 21 |
| Decode | Generating the answer one token at a time | 11 |
| Dequantize | Turn a small stored integer back into a real number by multiplying by its scale | 9 |
| Device | The GPU, as seen from your program | 4 |
| DP4A | One instruction that multiplies four pairs of int8 numbers and adds them up | 3, 10 |
| DSL (domain-specific language) | A small language for one job. TileXe's is decorated Python | 14 |
| dtype | The number format: fp32, fp16, bf16, int8 | 2 |
| Embedding | A table that turns each token number into a vector of numbers | 11 |
| EU (execution unit) | One of the 96 small processors inside Iris Xe | 3 |
| FLOP | One floating-point operation: one multiply or one add | 2 |
| FMA (fused multiply-add) | One instruction that does `a × b + c` | 10 |
| fp16, fp32 | Floating-point numbers (numbers with a decimal point) in 2 bytes and 4 bytes | 2 |
| Forward pass | One full run of the model, from tokens in to scores out | 17 |
| Fusion | Merging neighbouring kernels into one, so their data never goes back to memory in between | 7, 13 |
| Gate | A check at the end of a phase that must pass before you go on. G1 to G5 are the ones that can change the plan | Roadmap |
| GB/s, GFLOPS | Billions of bytes per second; billions of FLOPs per second | 2, 5 |
| GEMV | Matrix times a single vector. What the model does when generating one token | 2 |
| GQA (grouped-query attention) | Several attention heads sharing one set of keys and values, to save memory | 12 |
| Host | The CPU side: your Python program that sends work to the GPU | 4 |
| Hugging Face | The website that hosts Qwen3's files, and the Python libraries that run it | 16 |
| Inference | Running a trained model, as opposed to training it | 1 |
| IR (intermediate representation) | The compiler's own internal list of operations | 14 |
| JIT (just-in-time) | Compiling code while the program runs, the first time it's needed | 4 |
| Kernel | A small function the GPU runs many times at once, each copy on different data | 1, 3 |
| Kernel backend | One complete set of kernels behind the ops interface: `torch` (PyTorch on the CPU), `opencl` (hand-written) or `tilexe` (generated) | 17 |
| KV cache | Stored keys and values of earlier tokens, so attention doesn't recompute them | 11 |
| Layout | Which work-item holds which elements of a tile | 15 |
| Logits | The model's score for every possible next token | 11 |
| Lowering | Translating high-level operations into lower-level ones, ending in OpenCL C | 14 |
| Mask | A rule that skips the parts of a tile that hang off the edge of the matrix | 7 |
| Matmul | Matrix multiplication: `C = A × B` | 2 |
| Median | The middle value of a sorted list. Used instead of the average because one slow run can't drag it | 6 |
| Memory-bound | Limited by how fast memory delivers data | 6 |
| OpenCL | A standard way to run code on GPUs from many makers. TileXe's target | 4 |
| Ops interface | The list of named operations the engine calls instead of launching kernels itself, so any kernel backend can supply them | 17 |
| Pass | One step of the compiler that reads the IR and rewrites it into something better | 15 |
| Perplexity | How surprised the model is by real text. Lower is better | 20 |
| Prefill | Reading the whole prompt in one go, before generating | 11 |
| Program instance | One run of a tile kernel for one output tile | 7 |
| PyTorch | A Python maths library. Used here as the trusted answer to compare against | 4, 8 |
| Quantization | Storing numbers in fewer bits (int8 instead of fp16) with a scale per group | 9 |
| Qwen3 | A family of open AI chat models. TileXe runs the 0.6B size; 1.7B is a stretch goal | 1, 11 |
| Reduction | Combining many numbers into one, like a sum or a maximum | 7 |
| Register | The fastest memory, private to one work-item | 5 |
| Residual stream | The running total that each layer adds its result to | 11, 12 |
| RMSNorm | A step that rescales a vector so its typical size is about 1 | 12 |
| Roofline | A chart of the most speed a kernel can reach, given its arithmetic intensity | 6 |
| RoPE | A way of telling attention each token's position by rotating pairs of numbers | 12 |
| Safetensors | A simple file format for model weights | 16 |
| SLM (shared local memory) | Small fast memory shared by one work-group | 5 |
| Softmax | Turns a list of scores into weights that add up to 1 | 12 |
| SSA (static single assignment) | An IR rule: every value is assigned once and never changed | 14 |
| Sub-group | 8, 16 or 32 work-items that run the same instruction together | 3 |
| SwiGLU | The MLP's on/off-switch step: `SiLU(gate) × up` | 12 |
| Tensor | A grid of numbers with any number of dimensions | 2 |
| Tensor Core | NVIDIA's circuit that multiplies a small block of numbers in one instruction. Iris Xe has none | 3, 10 |
| Tile | A small rectangular block cut out of a big matrix | 7 |
| Token | A piece of text (a word or part of one) that the model sees as a number | 11 |
| Tolerance | How much two answers may differ and still count as the same | 4, 20 |
| Triton | A well-known Python tile language. TileXe runs it only in its CPU interpreter, as the answer key | 8 |
| Weights | The model's stored numbers, learned during training | 1 |
| Work-group | A team of work-items that can share SLM and wait at barriers | 3 |
| Work-item | One worker running one copy of a kernel | 3 |
