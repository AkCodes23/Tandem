# TANDEM

**v0.1.0 · In development**

TANDEM runs language models on a Windows laptop. It uses the graphics card (GPU) and the processor (CPU) together. It is one program written in Rust and CUDA, without external crates, and it includes a server for the OpenAI chat API.

![A laptop's circuit board seen up close: the bare graphics chip on the left in blue light, two processor chips and a memory chip on the right in orange light, glowing lanes between them, and five glass tiles that read: Light travels faster than sound](docs/images/hero.jpg)

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Models](#models) · [Limits](#limits) · [Roadmap](#roadmap) · [Documentation](#documentation) · [Licence](#licence)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/glance-dark.svg">
  <img src="docs/images/glance-light.svg" alt="Four results. Editing code with Qwen3-8B: 422 tokens per second against 333 for llama.cpp. On Qwen2.5-3B: all requests in time at 12 a second against 31 percent, median longest pause 53 ms against 120, first token 1.1 s after a cold start against 2.5." width="880">
</picture>

On Qwen3-8B, TANDEM writes on average 5 to 30% faster than llama.cpp, depending on the task. Both engines use a drafter there, a small model that proposes the next tokens, and the GPU runs at full clock speed. llama.cpp is about twice as fast with a 32,768-token context if you tell it to keep all layers on the GPU. It is also faster in some tests after idle time. [Results](#results) has both sides.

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

**4. Ask** from a second window. `/no_think` tells Qwen3 to answer at once.

```powershell
$url = "http://127.0.0.1:8080/v1/chat/completions"
$body = '{"messages":[{"role":"user","content":"Name three rivers. /no_think"}],"max_tokens":400}'
$reply = Invoke-RestMethod $url -Method Post -ContentType "application/json; charset=utf-8" -Body $body
$reply.choices[0].message.content
```

Programs that use the OpenAI chat API can connect to `http://127.0.0.1:8080/v1`. The reply may start with an empty `<think></think>` pair. With this drafter and context, TANDEM stores the KV cache, the model's memory of the chat, in 8-bit numbers. This is less exact, but everything fits on the GPU.

## Results

A token is a word or a part of a word. A drafter proposes several tokens, which the large model then checks in one pass. A warm GPU has reached its full clock speed.

TANDEM and llama.cpp b13581 ran on the same laptop with the same model files, on 22 and 23 December 2026. The charts show the best llama.cpp setting that was tried. The runs are short, so treat differences of a few percent as noise. [BENCHMARKS.md](docs/BENCHMARKS.md) has every table with its settings.

### One user

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/one-user-dark.svg">
  <img src="docs/images/one-user-light.svg" alt="Bar chart of tokens per second for one user on five tasks. TANDEM leads by 9 to 27 percent on Qwen3-8B and by 16 to 108 percent on Qwen2.5-3B." width="880">
</picture>

Both engines draft. The chart shows averages over six texts per task, with answers of 320 tokens on a warm GPU. With answers of up to 1,200 tokens the lead on Qwen3-8B is 5% in chat, 11% in summaries and 20 to 30% in the other tasks. Without drafting, TANDEM is 2 to 11% faster on a warm GPU, as long as the model fits on it.

![Film of two engines writing the same Python tool side by side. TANDEM finishes 848 tokens after 4.1 seconds at 212 tokens per second, llama.cpp 903 tokens after 4.7 seconds at 192.](docs/images/race.webp)

<sub>Real time, one run each, Qwen3-8B with the same drafter in both engines. TANDEM is 10% faster here, and 0 to 15% faster over [the six prompts that were recorded](docs/BENCHMARKS.md#the-film-in-the-readme).</sub>

### Many users

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/many-users-dark.svg">
  <img src="docs/images/many-users-light.svg" alt="Column charts. Share of requests answered in time at 12, 16 and 20 requests a second: TANDEM 100, 65 and 30 percent, llama.cpp 31, 8 and 8 percent. Tokens per second with 1, 4 and 16 users: TANDEM 143, 538 and 1,802, llama.cpp 135, 447 and 1,200." width="880">
</picture>

On the left, requests arrive at random. A request is in time when its first token comes within 500 ms and the others take 50 ms or less on average. On the right, all users start together. All prompts are new, and neither engine drafts.

### Waiting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/waiting-dark.svg">
  <img src="docs/images/waiting-light.svg" alt="Bar charts. Median of the longest pauses for other users during a long prompt: 53 ms on Qwen2.5-3B and 123 ms on Qwen3-8B, against 120 and 257 ms for llama.cpp with small batches. First token of a follow-up question after 1, 5 and 15 seconds of typing: 46, 54 and 206 ms against 228, 403 and 348." width="880">
</picture>

On the left, other users wait while the engine reads one user's long prompt. TANDEM ran with its default drafting there, llama.cpp without. On the right, one user types a follow-up question, and the GPU may slow down during the pause. TANDEM's ran at low clocks for 62 to 86% of its working time, llama.cpp's for 10 to 11%.

### Where llama.cpp is faster

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/long-context-dark.svg">
  <img src="docs/images/long-context-light.svg" alt="Column charts for Qwen3-8B without drafting. With a 16,384-token context TANDEM writes 69 tokens per second for one user and 238 for four, llama.cpp 62 and 221. With 24,576 tokens TANDEM writes 65 and 246, llama.cpp 59 and 216. With 32,768 tokens TANDEM writes 33 and 100, llama.cpp 62 and 222." width="880">
</picture>

The KV cache grows with the context. With 32,768 tokens, Qwen3-8B and this cache no longer fit in the GPU memory that TANDEM allows itself. TANDEM then moves six layers to the CPU. llama.cpp keeps all layers on the GPU if you tell it to.

| Other cases | TANDEM | llama.cpp |
|---|---:|---:|
| Qwen2.5-3B without drafting, after 15 idle seconds | 111 tok/s | **138 tok/s** |
| Reasoning on Qwen3-8B with a drafter, after 15 idle seconds | 256 tok/s | **278 tok/s** |
| First token for 16 users who repeat a prompt, Qwen2.5-3B | 43 ms | **29 ms** |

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

Checking several drafted tokens in one pass costs far less than running one pass for each. Drafts are copied from the chat, or come from a drafter given with `--draft-model`. On Qwen3-8B one round gives about 2.7 tokens in chat, 4.9 in code and 9.2 in edits.

- **[Models that do not fit](docs/ARCHITECTURE.md#models-that-do-not-fit).** The CPU computes the layers that do not fit on the GPU. For a long prompt these layers are copied to the GPU.
- **[Reading ahead](docs/ARCHITECTURE.md#reading-ahead).** TANDEM prepares the KV cache for the next question while nobody is waiting.
- **[Server](docs/GETTING_STARTED.md#http-api).** It streams answers, supports tool calls and follows JSON schemas. It accepts connections from your own computer only, unless you change the address and set a key.

## Models

TANDEM loads GGUF files of the `llama`, `qwen2` and `qwen3` families. The four models below were tested for [accuracy](docs/BENCHMARKS.md#accuracy). The speed tables cover Qwen3-8B and Qwen2.5-3B.

| Model | Size | Notes |
|---|---:|---|
| Qwen3-8B Q4_K_M | 5.0 GB | Works with a trained drafter |
| Qwen2.5-3B Instruct Q4_K_M | 2.1 GB | Also tested split between GPU and CPU |
| MiniCPM5-2B Q4_K_M | 1.6 GB | No tool calls |
| Qwen2.5-0.5B Instruct Q4_K_M | 0.5 GB | Least exact with the 8-bit KV cache |

With the 16-bit KV cache, the token probabilities are close to the reference on all four. The 8-bit cache takes about half the memory and is less exact. On Qwen2.5-3B and Qwen3-8B, llama.cpp's 8-bit cache is closer to the reference, which is llama.cpp itself.

## Limits

- Only one laptop was tested. Other RTX 50 cards may work.
- TANDEM does not support mixture-of-experts models, images, training or files with RoPE scaling.
- The GPU can also drop to low clocks during steady work. Without a trained drafter this happened to 2 of 8 TANDEM servers and to none of 22 for llama.cpp. The cause is not known.
- At temperature 0 an answer can differ when other users are active, because the GPU rounds differently in larger passes.
- TANDEM ignores request fields it does not know, such as `stop` and `n`. It refuses a strict JSON schema that it cannot follow exactly.

## Roadmap

| Next | About | State |
|---|---|---|
| Longer contexts | Keep an 8B model whole on the GPU beyond 24,576 tokens | In progress |
| Low clocks | Find out why the driver slows the GPU down | Open question |
| Drafting for several users | It works, but the gain was not measured | Planned |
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
