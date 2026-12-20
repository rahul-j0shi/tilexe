# TileXe

**Learn how AI models really run, by building the code that runs one on your own laptop's graphics chip.**

## What it is

An AI chat model is a huge list of numbers plus a recipe for combining them with your words. Running the recipe is almost all one tiny step, multiply two numbers and add the result to a total, repeated billions of times for every word it writes.

Most laptops already have a chip built for exactly that kind of repetitive maths: the graphics chip, or **GPU**. TileXe is a project to write the code that GPU runs. Each small piece of that code is called a **kernel**. You'll:

1. write kernels by hand and learn what makes them fast or slow;
2. build a small **compiler**, a program that writes those kernels for you from a few lines of Python;
3. use them to run a real, freely available chat model, **Qwen3-0.6B**, and chat with it;
4. measure everything carefully, so every speed claim can be checked and explained.

These four parts are one program. The chat engine can run on plain PyTorch, on your hand-written kernels, or on your compiler's kernels, chosen with a single switch, so you can see exactly what your own code is worth.

## Why it exists

Most guides to GPU programming assume an expensive NVIDIA graphics card or a paid cloud machine. Most people have neither. They have an ordinary laptop with Intel graphics, which is perfectly able to run a small model if someone writes the code for it.

TileXe was made by someone with exactly that laptop, to learn how custom kernels, compilers and AI inference work from the ground up, using only what's already on the desk. It's shared so that anyone in the same position can do the same.

## Who it's for

Anyone with an Intel laptop who wants to understand how AI runs on hardware: for curiosity, for study, or to show in a portfolio. You need basic Python. You don't need any background in GPUs, compilers or machine learning; the [chapters](docs/chapters/00-roadmap.md) start from zero and explain every idea where it first appears.

## What's included

- **22 chapters** that teach every idea from first principles, with diagrams, and say what to build after each one.
- **The project plan** ([blueprint](docs/tilexe_blueprint.md)): 12 phases, each with a check that says it's done.
- **When it's built:** the hand-written kernels, the compiler, the chat engine, the benchmarks, and one `tilexe` command that checks your laptop, converts the model, chats and measures.

## What it does not do

- It won't be faster than professional tools such as llama.cpp. It aims to explain *why* they're faster.
- It doesn't train or fine-tune models, or serve many users at once.
- It runs one small model (Qwen3-0.6B). The 1.7B version is an optional extra at the end; anything over 2B is out of scope.
- It needs no NVIDIA card, cloud account or paid service, and doesn't support them either.
- Windows and macOS aren't supported.

## What to expect, honestly

- **Reading your prompt** should be several times faster on the GPU than on the CPU.
- **Writing the reply** probably won't be much faster than the CPU, perhaps not faster at all. The limit there is how fast memory can deliver numbers, not how fast the chip can compute, and the CPU and GPU share the same memory. The chapters explain this, and the project reports it rather than hiding it.
- Every number is measured on one laptop and will differ on yours.

## Status

**Planning stage. No code is written yet.** The chapters and the blueprint are complete; the code will be built phase by phase, following them. The commands below are the plan, not something you can run today.

```bash
git clone https://github.com/rahul-j0shi/tilexe && cd tilexe
make env                                     # install the pinned Python packages
tilexe doctor                                # is the GPU visible, and is anything missing?
tilexe convert Qwen/Qwen3-0.6B --dtype int8  # download the model and convert it on your machine
tilexe chat                                  # chat with it on the GPU
tilexe bench --quick                         # measure your laptop in a few minutes
```

The model is always downloaded from its official source; converted model files are never shared.

## Hardware

| | |
| --- | --- |
| Graphics | Intel Iris Xe (built into 11th–13th generation Intel Core laptops) |
| Memory | 16 GB |
| Free disk | about 10 GB |
| System | Ubuntu 24.04 |
| Planned on | Intel Core i7-1355U, 16 GB, Ubuntu 24.04 |

Other Iris Xe laptops should work; `tilexe doctor` will say what's different about yours.

## The plan at a glance

Twelve phases, each ending with a check that must pass before moving on. An arrow means "waits for". The compiler and the chat engine are built side by side; the engine starts on hand-written kernels, and the compiler's kernels join it at the end. Phase 11 is optional.

![TileXe 12-phase plan](docs/tilexe-plan.drawio.svg)

## Start here

Read the [roadmap](docs/chapters/00-roadmap.md), then chapter 1.

## License

MIT. See [LICENSE](LICENSE). Once `tilexe bench --quick` exists, you'll be able to add your laptop's results to `results/community/` with a pull request.
