# TANDEM

**v0.2.1** · [Release notes](docs/releases/0.2.1.md) · [Benchmarks](docs/BENCHMARKS.md) · [Getting started](docs/GETTING_STARTED.md)

TANDEM runs language models on a Windows laptop. It uses the graphics card (GPU) and the processor (CPU) together. It is one program written in Rust and CUDA, without third-party Rust libraries, and it includes a server for the OpenAI and Anthropic APIs. This page compares it with llama.cpp, a widely used program for the same job.

![A laptop's circuit board seen up close: the bare graphics chip on the left in blue light, two processor chips and a memory chip on the right in orange light, glowing lanes between them, and five glass tiles that read: Light travels faster than sound](docs/images/hero.jpg)

[Results](#results) · [New in 0.2.1](#new-in-021) · [New in 0.2.0](#new-in-020) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Models](#models) · [Limits](#limits) · [Roadmap](#roadmap) · [Documentation](#documentation) · [Licence](#licence)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/live-dark.svg">
  <img src="docs/images/live-light.svg" alt="Moving picture with two panels and digital counters. 16 people ask at the same moment, and each program writes the 16 answers line by line. TANDEM 0.2.0 finishes 5,988 tokens after 3.15 seconds, 1,900 tokens per second. llama.cpp finishes 5,939 tokens after 4.53 seconds, 1,312 tokens per second." width="880">
</picture>

The picture replays a recording at real speed. 16 people ask Qwen2.5-3B at the same moment, and nobody drafts. TANDEM is 45% faster here. Each program ran three times, and the picture shows its middle run. The benchmarks have [all runs](docs/BENCHMARKS.md#the-recording-in-the-readme). Many other cases have smaller leads, and llama.cpp wins some, as the [results](#results) show.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/glance-dark.svg">
  <img src="docs/images/glance-light.svg" alt="Four results of version 0.2.0. Code, 8B, 1 user: 246 tok/s, against 247 for version 0.1.0 and 206 for llama.cpp. Code, 8B, 2 users: 350 tok/s, against 251 for version 0.1.0 and 317 for llama.cpp. 8B asked for 32,768 tokens: 69 tok/s, against 36 for version 0.1.0 and 62 for llama.cpp. 4 users share a text, 8B: 1.2 s, against 3.2 s for version 0.1.0 and 1.4 s for llama.cpp." width="880">
</picture>

The large numbers in the chart above are from version 0.2.0. A token is a word or a part of a word, and "tok/s" means tokens per second. "8B" is the model Qwen3-8B. The first two cards use a drafter, a small model that proposes the next tokens. In the third card 0.2.0 keeps 25,056 of the 32,768 tokens, and llama.cpp keeps all 32,768. Verified clock-gated 0.2.1 results are in [Benchmarks](docs/BENCHMARKS.md#version-021) and [Release notes for 0.2.1](docs/releases/0.2.1.md).

> **This is an early version.** It was built for and tested on one laptop: an RTX 5050 with 8 GB, a Ryzen 9 8940HX and 16 GB of memory. Options may change before 1.0.

## Results

TANDEM 0.1.0, TANDEM 0.2.0 and llama.cpp b13581 ran on the same laptop on 24 December 2026. They took turns with the same prompts and model files. All numbers of a row come from the same run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.svg">
  <img src="docs/images/overview-light.svg" alt="Table with bars. TANDEM 0.2.0 compared with llama.cpp. One user: Chat, 8B with a drafter 15% faster, Reasoning, 8B with a drafter 17% faster, Code, 8B with a drafter 20% faster, Edit, 8B with a drafter 29% faster, Summary, 8B with a drafter 7% faster, One more edit text, 8B with a drafter 14% slower, 8B without a drafter 10% faster, 3B with default settings 13% faster, 3B split between GPU and CPU 9% faster. Several users, all together: 2 users, chat, 8B with a drafter level, 2 users, reasoning, 8B with a drafter 18% faster, 2 users, code, 8B with a drafter 10% faster, 2 users, edit, 8B with a drafter 24% faster, 2 users, summary, 8B with a drafter 7% faster, 4 users, chat, 8B with a drafter 7% slower, 4 users, reasoning, 8B with a drafter 9% slower, 4 users, code, 8B with a drafter 21% slower, 4 users, edit, 8B with a drafter 14% faster, 4 users, summary, 8B with a drafter 12% slower, 4 users, 8B without a drafter 13% faster, 8 users, 3B with default settings 27% faster, 8 users, 3B split between GPU and CPU 30% faster. Waiting time: 8 users send the same long text, 3B 21% faster, 4 users send the same long text, 8B 19% faster, First token of a new prompt, 3B 25% faster, First token of a new prompt, 8B 21% faster. Long context of 32,768 tokens, 8B: 1 user, 0.2.0 keeps 25,000 tokens 12% faster, 4 users, 0.2.0 keeps 25,000 tokens 18% faster, 1 user, all 32,768 tokens kept 43% slower, 4 users, all 32,768 tokens kept 49% slower." width="880">
</picture>

- **How to read it.** The three columns are the measured values. A blue bar shows how much faster 0.2.0 is than llama.cpp, and an orange bar how much slower. "Level" means a difference of up to 2%. For times, "21% faster" means that llama.cpp took 21% longer.
- **Models.** "8B" is Qwen3-8B and "3B" is Qwen2.5-3B, both at 4 bits. With default settings TANDEM copies drafts from the chat on the 3B, and llama.cpp does not draft.
- **Drafting.** In the rows with a drafter both programs draft. llama.cpp ran with up to 7 and with up to 15 drafted tokens, and each row shows its faster setting. "One more edit text" has only the limit of 15.
- **Long context.** In the rows with "0.2.0 keeps 25,000 tokens", TANDEM 0.2.0 keeps 25,056 tokens and llama.cpp and 0.1.0 keep all 32,768.
- **Reasoning.** On Qwen3-8B, reasoning rows ran with thinking disabled (`/no_think`).
- **Several users.** The speed is for all users together.
- **In total.** Version 0.2.0 is faster in 22 of 30 rows, level in 1 and slower in 7. For one user it is as fast as 0.1.0, except with a long context.

The rows with a drafter ran on a warm GPU with its clock speed recorded, except for "One more edit text". For one and two users they average six texts per task, and four users send the same text. The other rows are short, most have one text, and most have no record of the clock speed. Treat differences of a few percent as noise. [BENCHMARKS.md](docs/BENCHMARKS.md) has every table with its settings.

**Correction.** Until the evening of 24 December the rows with a drafter used only llama.cpp's limit of 15 and one text per task. With several users llama.cpp is mostly faster with 7 than with 15. With two users TANDEM 0.2.0 is 7 to 24% faster than llama.cpp in reasoning, code, edits and summaries, and the two are level in chat. With four users TANDEM 0.2.0 is 14% faster than llama.cpp in edits and 7 to 21% slower in chat, reasoning, code and summaries.

### One user

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/one-user-dark.svg">
  <img src="docs/images/one-user-light.svg" alt="Bar chart of tokens per second for one user on five tasks. TANDEM leads by 6 to 23 percent on Qwen3-8B and by 24 to 127 percent on Qwen2.5-3B." width="880">
</picture>

Both engines draft. The chart is from an earlier run than the table above, so the values differ a little. It shows averages of 0.2.0 and llama.cpp over six texts per task, with answers of up to 320 tokens on a GPU at full clock speed. With answers of up to 1,200 tokens, version 0.1.0 led on Qwen3-8B by 5% in chat, 11% in summaries and 20 to 30% in the other tasks. Without drafting, TANDEM was 2 to 12% faster for one user in the tests of both versions, on a warm GPU and as long as the model fits on it.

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
| Qwen3-8B that must keep all of a 32,768-token context, one user | 35 tok/s | **62 tok/s** |
| The same with four users | 112 tok/s | **221 tok/s** |
| One of seven edit texts on Qwen3-8B with a drafter, one user | 400 tok/s | **466 tok/s** |
| Summary on Qwen3-8B with a drafter, two users who send the same text | 205 tok/s | **243 tok/s** |
| Chat on Qwen3-8B with a drafter, four users | 239 tok/s | **258 tok/s** |
| Reasoning on Qwen3-8B with a drafter, four users | 496 tok/s | **544 tok/s** |
| Code on Qwen3-8B with a drafter, four users | 378 tok/s | **478 tok/s** |
| Summary on Qwen3-8B with a drafter, four users | 205 tok/s | **232 tok/s** |
| First token for 16 users who repeat a prompt, Qwen2.5-3B | 42 ms | **40 ms** |
| Qwen2.5-3B without drafting, after 15 idle seconds (0.1.0) | 111 tok/s | **138 tok/s** |
| Reasoning on Qwen3-8B with a drafter, after 15 idle seconds (0.1.0) | 256 tok/s | **278 tok/s** |

[After idle time](docs/BENCHMARKS.md#after-idle-time) the driver often holds the GPU at half its clock speed for about 20 seconds. This affects TANDEM in most runs. llama.cpp is also faster in some [chats with several turns](docs/BENCHMARKS.md#chats-with-several-turns).

## New in 0.2.1

Version 0.2.1 builds on 0.2.0 with shared multi-user drafting, kernel and scratch memory optimizations, prompt caching alongside a drafter, and chat history recovery. In clock-gated benchmarks on the RTX 5050 Laptop, 4-user Qwen3-8B plus DFlash2 leads llama.cpp by `+17%` to `+48%` across all five tasks, and 16-user Qwen2.5-3B reaches `1,908 tok/s` (`+51%` over llama.cpp). See [Benchmarks](docs/BENCHMARKS.md#version-021) and the [release notes for 0.2.1](docs/releases/0.2.1.md).

- **Shared drafter passes.** `src/speculative/together.rs` drafts for up to four users in one drafter pass, and for five to eight users in two shared passes. A user with a nearly sure copy from the chat keeps that copy.
- **Prompt-chunk draft room.** `src/scheduler/batcher/draft_room.rs` takes draft rows from the active prompt chunk, at most half of the chunk, so drafts do not push a pass past its normal size.
- **Drafter KV persistence.** `prefix_store` saves and restores draft model KV state alongside the main model when `--prompt-cache` is enabled, and reports saved files that cannot be used or restored.
- **Kernel, memory, and streaming optimizations.** Register-cached RMSNorm, multi-SM parallel `greedy_tokens_f32`, gated FFN scratch shrinking (`-22.90 MiB` on 8B plus DFlash2, `-35.20 MiB` on 3B), and coalesced SSE streaming.
- **Cut tool call recovery.** TANDEM now accepts unfinished tool call JSON in chat history as a JSON string and treats empty arguments as an empty object, so later turns do not fail with HTTP 400.

See the [release notes for 0.2.1](docs/releases/0.2.1.md) for details and verification results.

## New in 0.2.0

| Change | 0.1.0 | 0.2.0 |
|---|---|---|
| Qwen3-8B asked for 32,768 tokens | Six layers moved to the CPU, 36 tokens per second | Context shortened to 25,056 tokens, all layers on the GPU, 69 tokens per second |
| Four users send the same long text | Read four times, last answer after 3.2 s | Read once, last answer after 1.2 s |
| Two users with a drafter | The second user got drafts less often | Both get them equally often, 16 to 39% faster |
| 30 short questions without a length limit | 4 answered | All 30 answered |
| Agent programs | Chat API only | OpenAI Responses API and Anthropic Messages API as well |

Claude Code and OpenCode each [fixed a small bug](docs/GETTING_STARTED.md#agents) with Qwen3-8B on this laptop. The [release notes for 0.2.0](docs/releases/0.2.0.md) explain each change and what behaves differently now. The [release notes for 0.1.0](docs/releases/0.1.0.md) describe the first version.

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
| Longer contexts | Keep an 8B model whole on the GPU beyond 25,056 tokens | Planned |
| Agents | Longer tasks with real agent programs | Next |
| Low clocks | Find out why the driver slows the GPU down during idle pauses and steady work | Open question |
| Shared drafting benchmarks | `src/speculative/together.rs` now shares drafter passes for up to 8 users; multi-round and equal-cache reruns against llama.cpp are pending | Shipped in 0.2.1, benchmarks pending |
| More models | Smaller models that suit 8 GB cards | Planned |

## Documentation

| Page | Contents |
|---|---|
| [Getting started](docs/GETTING_STARTED.md) | Requirements, building, every option, the HTTP API and common errors |
| [How TANDEM works](docs/ARCHITECTURE.md) | The path of a request, the KV cache, drafting, split models and memory rules |
| [Benchmarks](docs/BENCHMARKS.md) | All results against llama.cpp with their settings |
| [Release notes 0.2.1](docs/releases/0.2.1.md) | Shared drafting, draft room, drafter KV persistence, cut tool call recovery, and pending benchmarks |
| [Release notes 0.2.0](docs/releases/0.2.0.md) | What is new, how it compares and how to update |
| [Release notes 0.1.0](docs/releases/0.1.0.md) | The first version and its results |
| [Changelog](CHANGELOG.md) | A short list of changes for each version |
| [Contributing](CONTRIBUTING.md) | Checks and rules for pull requests |

## Licence

You may use, change and share TANDEM for non-commercial purposes under the [PolyForm Noncommercial License 1.0.0](LICENSE). This covers the code, the documentation and the pictures. Commercial use needs written permission from AkCodes23.

Third-party material and the models keep [their own licences](THIRD_PARTY_LICENSES.md). To credit this work, use [CITATION.cff](CITATION.cff). TANDEM is not affiliated with NVIDIA, AMD, the Qwen team or the authors of llama.cpp.

---

By [AkCodes23](https://github.com/AkCodes23). Copyright © 2026 AkCodes23. No commercial use without permission ([licence](LICENSE)).
