# TANDEM

**v0.2.0 · In development** · [What changed](#new-in-020)

TANDEM runs language models on a Windows laptop. It uses the graphics card (GPU) and the processor (CPU) together. It is one program written in Rust and CUDA, without external crates, and it includes a server for the OpenAI and Anthropic APIs.

![A laptop's circuit board seen up close: the bare graphics chip on the left in blue light, two processor chips and a memory chip on the right in orange light, glowing lanes between them, and five glass tiles that read: Light travels faster than sound](docs/images/hero.jpg)

[Quick start](#quick-start) · [New in 0.2.0](#new-in-020) · [Results](#results) · [How it works](#how-it-works) · [Models](#models) · [Limits](#limits) · [Roadmap](#roadmap) · [Documentation](#documentation) · [Licence](#licence)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/glance-dark.svg">
  <img src="docs/images/glance-light.svg" alt="Four results. Editing code with Qwen3-8B: 442 tokens per second against 359 for llama.cpp. On Qwen2.5-3B: 99.6 percent of the requests in time at 12 a second against 17 to 46, median longest pause 53 ms against 120, first token 1.1 s after a cold start against 1.9." width="880">
</picture>

On Qwen3-8B, TANDEM writes on average 6 to 23% faster than llama.cpp, depending on the task. Both engines use a drafter there, a small model that proposes the next tokens, and the GPU runs at full clock speed. llama.cpp is faster in some tests after idle time, and when an 8B model must hold a full 32,768 tokens. [Results](#results) has both sides.

> **This is an early version.** It was built for and tested on one laptop: an RTX 5050 with 8 GB, a Ryzen 9 8940HX and 16 GB of memory. Options may change before 1.0.

## Quick start

You need Windows 11, an NVIDIA RTX 50 card, Rust 1.93 or newer, the Visual Studio C++ Build Tools, the CUDA 13.0 toolkit and Windows SDK 10.0.26100. [Requirements](docs/GETTING_STARTED.md#requirements) has the details.

**1. Build.** The script checks most of the requirements.

```powershell
git clone https://github.com/AkCodes23/Tandem
cd Tandem
powershell -ExecutionPolicy Bypass -File .\scripts\check_env.ps1
cargo build --release
```

**2. Download** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF) (5.0 GB) and its [drafter](https://huggingface.co/oneiron-dev/Qwen3-8B-DFlash2-GGUF) (0.7 GB).

```powershell
$model = "models\qwen3-8b\Qwen3-8B-Q4_K_M.gguf"
$drafter = "models\qwen3-8b-dflash2\qwen3-8b-dflash2-Q4_K_M.gguf"
curl.exe -L --create-dirs -o $model https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
curl.exe -L --create-dirs -o $drafter https://huggingface.co/oneiron-dev/Qwen3-8B-DFlash2-GGUF/resolve/main/qwen3-8b-dflash2-Q4_K_M.gguf
```

**3. Start the server** in the same window.

```powershell
.\target\release\tandem.exe serve --model $model --draft-model $drafter --ctx 8192
```

**4. Ask** from a second window.

```powershell
$url = "http://127.0.0.1:8080/v1/chat/completions"
$body = '{"messages":[{"role":"user","content":"Name three rivers."}],"max_tokens":400}'
$reply = Invoke-RestMethod $url -Method Post -ContentType "application/json; charset=utf-8" -Body $body
$reply.choices[0].message.content
```

Programs that use the OpenAI API can connect to `http://127.0.0.1:8080/v1`, and those that use the Anthropic Messages API to `http://127.0.0.1:8080`. With this drafter and context, TANDEM stores the KV cache, the model's memory of the chat, in 8-bit numbers. This is less exact, but everything fits on the GPU.

## New in 0.2.0

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/since-first-dark.svg">
  <img src="docs/images/since-first-light.svg" alt="Charts of TANDEM 0.1.0, TANDEM 0.2.0 and llama.cpp. First token of the last user when several send the same long text: 1,468, 499 and 604 ms for 8 users on Qwen2.5-3B, 3,155, 1,165 and 1,381 ms for 4 users on Qwen3-8B. Qwen3-8B started with 32,768 tokens: 36, 69 and 62 tokens per second for one user, 110, 268 and 228 for four. Two users with a drafter: 0.2.0 is 13 to 42 percent faster than 0.1.0 and 24 to 68 percent faster than llama.cpp." width="880">
</picture>

- **Long contexts stay fast.** Version 0.1.0 moved layers to the CPU when the context did not fit. TANDEM now shortens the context to what fits on the GPU, here about 25,000 tokens, and says so when it starts.
- **A shared text is read once.** This helps when several people or agents send the same document or instructions.
- **Two users with a drafter** write 1.1 to 1.4 times as fast as before, counted together.
- **Agents can connect** through `/v1/responses` and `/v1/messages`. Claude Code and OpenCode each [fixed a small bug](docs/GETTING_STARTED.md#agents) with Qwen3-8B on this laptop.
- **Fewer empty answers.** Of 30 short questions to Qwen3-8B without a length limit, 0.1.0 answered 4 and 0.2.0 answers all 30.

The [changelog](CHANGELOG.md) lists everything, also what behaves differently now.

## Results

A token is a word or a part of a word. A drafter proposes several tokens, which the large model then checks in one pass. A warm GPU has reached its full clock speed.

TANDEM and llama.cpp b13581 ran on the same laptop with the same model files, between 22 and 24 December 2026. The numbers are from version 0.2.0 unless the text says otherwise. The charts show the best llama.cpp setting that was tried. The runs are short, so treat differences of a few percent as noise. [BENCHMARKS.md](docs/BENCHMARKS.md) has every table with its settings.

### One user

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/one-user-dark.svg">
  <img src="docs/images/one-user-light.svg" alt="Bar chart of tokens per second for one user on five tasks. TANDEM leads by 6 to 23 percent on Qwen3-8B and by 24 to 127 percent on Qwen2.5-3B." width="880">
</picture>

Both engines draft. The chart shows averages over six texts per task, with answers of up to 320 tokens on a warm GPU. With answers of up to 1,200 tokens, version 0.1.0 led on Qwen3-8B by 5% in chat, 11% in summaries and 20 to 30% in the other tasks. Without drafting, TANDEM was 2 to 12% faster in the tests of both versions, on a warm GPU and as long as the model fits on it.

![Film of two engines writing the same Python tool side by side. TANDEM finishes 848 tokens after 4.1 seconds at 212 tokens per second, llama.cpp 903 tokens after 4.7 seconds at 192.](docs/images/race.webp)

<sub>Version 0.1.0 in real time, one run each, Qwen3-8B with the same drafter in both engines. TANDEM is 10% faster here, and 0 to 15% faster over [the six prompts that were recorded](docs/BENCHMARKS.md#the-film-in-the-readme).</sub>

### Many users

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/many-users-dark.svg">
  <img src="docs/images/many-users-light.svg" alt="Column charts. Share of requests answered in time at 12, 16 and 20 requests a second: TANDEM 99.6, 74 and 27 percent, llama.cpp 17, 12 and 10 percent. Tokens per second with 1, 4 and 16 users: TANDEM 144, 553 and 1,819, llama.cpp 137, 449 and 1,236." width="880">
</picture>

On the left, requests arrive at random. A request is in time when its first token comes within 500 ms and the others take 50 ms or less on average. The chart shows one of three runs, and the results depend on the random load. At 12 requests a second TANDEM got 99.6 to 100% and llama.cpp 17 to 46%. At 16 it was 67 to 89% against 3 to 12%, and at 20 it was 27 to 50% against 9 to 10%. On the right, all users start together. All prompts are new, and neither engine drafts.

### Waiting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/waiting-dark.svg">
  <img src="docs/images/waiting-light.svg" alt="Bar charts. Median of the longest pauses for other users during a long prompt: 53 ms on Qwen2.5-3B and 128 ms on Qwen3-8B, against 120 and 285 ms for llama.cpp with small batches. First token of a follow-up question after 1, 5 and 15 seconds of typing: 46, 54 and 206 ms against 228, 403 and 348." width="880">
</picture>

On the left, other users wait while the engine reads one user's long prompt. TANDEM ran with its default drafting there, llama.cpp without. On the right, measured with version 0.1.0, one user types a follow-up question, and the GPU may slow down during the pause. TANDEM's ran at low clocks for 62 to 86% of its working time, llama.cpp's for 10 to 11%.

### Where llama.cpp is faster

| Case | TANDEM | llama.cpp |
|---|---:|---:|
| Qwen3-8B that must hold all of a 32,768-token context, one user | 35 tok/s | **62 tok/s** |
| One of seven edit texts on Qwen3-8B with a drafter | 400 tok/s | **466 tok/s** |
| First token for 16 users who repeat a prompt, Qwen2.5-3B | 42 ms | **40 ms** |
| Qwen2.5-3B without drafting, after 15 idle seconds (0.1.0) | 111 tok/s | **138 tok/s** |
| Reasoning on Qwen3-8B with a drafter, after 15 idle seconds (0.1.0) | 256 tok/s | **278 tok/s** |

[After idle time](docs/BENCHMARKS.md#after-idle-time) the driver often holds the GPU at half its clock speed for about 20 seconds. This affects TANDEM in most runs. llama.cpp is also faster in some [chats with several turns](docs/BENCHMARKS.md#chats-with-several-turns).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img src="docs/images/architecture-light.svg" alt="Diagram. A request passes the server and the scheduler and reaches one engine thread, which runs each pass on the GPU and, for layers that do not fit, on the CPU. Below are GPU memory, main memory and the drive." width="880">
</picture>

A pass is one run through the model. Each pass can hold tokens of up to 32 users, so requests join and leave at any time. A long prompt is read in pieces between the tokens of other users.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/drafting-dark.svg">
  <img src="docs/images/drafting-light.svg" alt="Diagram. A drafter proposes seven tokens, the model checks all of them in one pass, keeps the six right ones and adds one of its own." width="880">
</picture>

Checking several drafted tokens in one pass costs far less than running one pass for each. Drafts are copied from the chat, or come from a drafter given with `--draft-model`. On Qwen3-8B one round gives about 2.8 tokens in chat, 5.1 in code and 9.7 in edits.

- **[Models that do not fit](docs/ARCHITECTURE.md#models-that-do-not-fit).** The CPU computes the layers that do not fit on the GPU. For a long prompt these layers are copied to the GPU.
- **[Reading ahead](docs/ARCHITECTURE.md#reading-ahead).** TANDEM prepares the KV cache for the next question while nobody is waiting.
- **[Growing cache](docs/ARCHITECTURE.md#the-kv-cache).** The KV cache takes GPU memory only when chats need it.
- **[Server](docs/GETTING_STARTED.md#http-api).** It streams answers, supports tool calls and follows JSON schemas. It accepts connections from your own computer only, unless you change the address and set a key.

## Models

TANDEM loads GGUF files of the `llama`, `qwen2` and `qwen3` families. The four models below were tested for [accuracy](docs/BENCHMARKS.md#accuracy). The speed tables cover Qwen3-8B and Qwen2.5-3B.

| Model | Size | Notes |
|---|---:|---|
| Qwen3-8B Q4_K_M | 5.0 GB | Works with a trained drafter |
| Qwen2.5-3B Instruct Q4_K_M | 2.1 GB | Also tested split between GPU and CPU |
| MiniCPM5-2B Q4_K_M | 1.6 GB | No tool calls |
| Qwen2.5-0.5B Instruct Q4_K_M | 0.5 GB | Least exact with the 8-bit KV cache |

With the 16-bit KV cache, the token probabilities are close to the reference on all four. The 8-bit cache takes about half the memory and is less exact. On Qwen2.5-3B and Qwen3-8B it is about as close to the reference as llama.cpp's 8-bit cache.

## Limits

- Only one laptop was tested. Other RTX 50 cards may work.
- TANDEM does not support mixture-of-experts models, images, training or files with RoPE scaling.
- The GPU can also drop to low clocks during steady work. In the tests of 0.2.0 without a trained drafter this happened to 1 of 20 TANDEM servers and to none of 28 for llama.cpp. The cause is not known.
- At temperature 0 an answer can differ when other users are active, because the GPU rounds differently in larger passes.
- TANDEM ignores request fields it does not know, such as `logprobs` and `min_p`. It refuses a strict JSON schema that it cannot follow exactly.
- Three agent programs were tried, each with one small task. Longer work with agents was not tested.

## Roadmap

| Next | About | State |
|---|---|---|
| Longer contexts | Keep an 8B model whole on the GPU beyond about 25,000 tokens | Planned |
| Agents | Longer tasks with real agent programs | Next |
| Low clocks | Find out why the driver slows the GPU down | Open question |
| Drafting for more than two users | With four users it gains little so far | Planned |
| More models | Smaller models that suit 8 GB cards | Planned |

## Documentation

| Page | Contents |
|---|---|
| [Getting started](docs/GETTING_STARTED.md) | Requirements, building, every option, the HTTP API and common errors |
| [How TANDEM works](docs/ARCHITECTURE.md) | The path of a request, the KV cache, drafting, split models and memory rules |
| [Benchmarks](docs/BENCHMARKS.md) | All results against llama.cpp with their settings |
| [Changelog](CHANGELOG.md) | What each version contains |
| [Contributing](CONTRIBUTING.md) | Checks and rules for pull requests |

## Licence

You may use, change and share TANDEM for non-commercial purposes under the [PolyForm Noncommercial License 1.0.0](LICENSE). This covers the code, the documentation and the pictures. Commercial use needs written permission from AkCodes23.

Third-party material and the models keep [their own licences](THIRD_PARTY_LICENSES.md). To credit this work, use [CITATION.cff](CITATION.cff). TANDEM is not affiliated with NVIDIA, AMD, the Qwen team or the authors of llama.cpp.

---

By [AkCodes23](https://github.com/AkCodes23). Copyright © 2026 AkCodes23. No commercial use without permission ([licence](LICENSE)).
