# Benchmarks

This page compares TANDEM with llama.cpp on one laptop, with the same model files. All runs are from 22 and 23 December 2026. The samples are small, so treat differences of a few percent as noise. In most tables the better result is bold.

[Test machine](#test-machine) · [Rules](#rules) · [One user](#one-user) · [Many users](#many-users) · [Waiting](#waiting) · [Long prompts](#long-prompts) · [Models that do not fit](#models-that-do-not-fit) · [Accuracy](#accuracy) · [After idle time](#after-idle-time) · [What was not measured](#what-was-not-measured)

## Test machine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/machine-dark.svg">
  <img src="images/machine-light.svg" alt="Bar chart. The GPU reads its own memory at 344 GB/s, the CPU reads main memory at 48 GB/s, and the GPU reads main memory over PCIe at 14.2 GB/s. Reading the 5.0 GB of Qwen3-8B once takes 15, 105 and 354 ms." width="880">
</picture>

| Part | Value | Measured |
| --- | --- | --- |
| GPU | RTX 5050 Laptop, 8 GB GDDR7, CUDA driver 13.3 | 341 to 346 GB/s from its memory, about 1,000 GB/s from its 32 MB cache |
| CPU | Ryzen 9 8940HX, 16 cores, AVX-512 | 48 GB/s from memory with 16 threads |
| Link between them | PCIe 4.0 x8 | 14.2 GB/s each way |
| Main memory | 16 GB DDR5-5200 | |
| System | Windows 11, plugged in | |

For one user, speed is limited by how fast the weights can be read. Without drafting, every token needs one pass, and a pass reads nearly all weights once.

## Rules

- **llama.cpp** is release b13581 for CUDA 13.3. It ran as `llama-server` with these settings:

  | Setting | Meaning |
  | --- | --- |
  | `-ngl 99` | All layers on the GPU |
  | `-fa 1` | Flash attention |
  | `--kv-unified` | One KV cache for all users |
  | `-bs` | The GPU picks the token |
  | `--cache-ram 0` | No extra prompt cache in main memory |

  Where several settings were tried, the tables show each one or the best.
- **Order.** The engines take turns, with two servers per engine and case unless a table says otherwise.
- **Warm GPU.** Each run first generates text until the GPU memory has held full speed for 8 seconds. The clocks are recorded. A run that spent more than 2% of its busy time at low clocks is marked or left out. This helps TANDEM, because its GPU [drops to low clocks more often](#after-idle-time).
- **Temperature** is 0 unless stated.
- **Slots.** A slot is one user that the server works for at the same time.
- **Repeating the tests.** The scripts and texts of these tests are not in the repository, so you cannot repeat them exactly. The repository has [smaller test scripts](GETTING_STARTED.md#benchmarks).

## One user

### With drafting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/one-user-dark.svg">
  <img src="images/one-user-light.svg" alt="Bar chart of tokens per second for one user on five tasks. TANDEM leads by 9 to 27 percent on Qwen3-8B and by 16 to 108 percent on Qwen2.5-3B." width="880">
</picture>

The tables show tokens per second after the first token. Each task has six texts with answers of 320 tokens, run in two rounds with a context of 4,096 tokens. In an edit the model returns given code with a small change, so most of the answer repeats the prompt. Thinking was turned off on Qwen3-8B with `/no_think`, also for the reasoning texts.

**Qwen3-8B Q4_K_M with the DFlash2 drafter**

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM | **134.8** | **332.2** | **241.1** | **422.2** | **162.1** |
| llama.cpp, up to 15 drafted tokens | 109.6 | 278.5 | 196.0 | 333.2 | 145.1 |
| llama.cpp, up to 7 drafted tokens | 122.5 | 247.1 | 196.7 | 276.3 | 149.1 |
| Lead over the better one | 10% | 19% | 23% | 27% | 9% |

llama.cpp used `--spec-type draft-dflash2 --spec-draft-p-min 0`. TANDEM got 2.7, 6.8, 4.9, 9.2 and 3.5 tokens per round of drafting and checking on average. In an earlier run of the same 30 texts llama.cpp was faster on three of them.

**Qwen3-8B at temperature 0.7**, with `top_k` 40 and `top_p` 0.95

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM | **127.0** | **290.9** | **215.8** | **388.2** | **168.1** |
| llama.cpp, up to 15 drafted tokens | 101.9 | 253.3 | 186.1 | 334.0 | 136.5 |
| llama.cpp, up to 7 drafted tokens | 112.7 | 233.0 | 185.1 | 280.2 | 152.1 |
| Lead over the better one | 13% | 15% | 16% | 16% | 11% |

**Qwen3-8B with longer answers**, up to 1,200 tokens

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM | **132.4** | **307.4** | **254.5** | **459.9** | **171.0** |
| llama.cpp, up to 15 drafted tokens | 112.2 | 255.8 | 205.2 | 353.5 | 146.1 |
| llama.cpp, up to 7 drafted tokens | 125.9 | 231.3 | 201.1 | 287.4 | 153.7 |
| Lead over the better one | 5% | 20% | 24% | 30% | 11% |

This test has three texts per task at temperature 0. The values are averages over three TANDEM servers and two servers for each llama.cpp setting. Three more llama.cpp servers are left out. One of them ran at low clocks for 2.1% of the time, one was disturbed by another program on the GPU, and for one this could not be ruled out. Their results were all below those of the better setting in the table. The answers had 300 tokens on average in summaries and 530 to 700 in the other tasks.

**Qwen2.5-3B Q4_K_M, drafts copied from the chat**

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM | **164.0** | **223.3** | **178.4** | **472.5** | **199.2** |
| llama.cpp, `ngram-simple` | 140.9 | 140.1 | 137.5 | 227.2 | 135.7 |
| llama.cpp, `ngram-mod` | 139.1 | 137.8 | 138.9 | 195.0 | 136.9 |
| Lead over the better one | 16% | 59% | 28% | 108% | 46% |

Only two of llama.cpp's n-gram modes were run here. In an earlier test with one text per task, the best of five modes reached 615 tokens per second on the edit text and TANDEM 630. The lead in edits therefore depends on the text and the mode.

### The film in the README

Six coding prompts were recorded once each on a warm GPU, with thinking off and up to 15 drafted tokens in llama.cpp. The table shows tokens per second. The leads come from unrounded speeds. The film shows prompt 6, because its lead is near the middle. llama.cpp showed its first token sooner there, after 48 ms against 64. The two answers are the same for the first 2,600 characters and then differ, because the engines round differently.

| Prompt | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TANDEM | 284 | 279 | 207 | 206 | 199 | 212 |
| llama.cpp | 256 | 262 | 179 | 183 | 198 | 192 |
| Lead | 11% | 6% | 15% | 12% | 0% | 10% |

### Without drafting

On a warm GPU the lead is then only 2 to 11%, because both engines are close to the speed of the GPU memory. [Long prompts](#long-prompts) and [Models that do not fit](#models-that-do-not-fit) have the numbers.

## Many users

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/many-users-dark.svg">
  <img src="images/many-users-light.svg" alt="Column charts. Share of requests answered in time at 12, 16 and 20 requests a second: TANDEM 100, 65 and 30 percent, llama.cpp 31, 8 and 8 percent. Tokens per second with 1, 4 and 16 users: TANDEM 143, 538 and 1,802, llama.cpp 135, 447 and 1,200." width="880">
</picture>

### All users start together

Qwen2.5-3B without drafting, 96 tokens per request, 16 slots, four rounds on each of two servers. Tokens per second count all users together and include the wait for the first token. llama.cpp was also tried with 1 and 4 slots, 8 threads, its default threads and without `-bs`. None of these was clearly faster.

**New prompts**

| Users | First token, TANDEM | llama.cpp | Tokens per second, TANDEM | llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **15.4 ms** | 23.6 ms | **143** | 135 |
| 4 | **25.9 ms** | 36.7 ms | **538** | 447 |
| 16 | **90.7 ms** | 153.8 ms | **1,802** | 1,200 |

**Repeated prompts**

| Users | First token, TANDEM | llama.cpp | Tokens per second, TANDEM | llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **8.6 ms** | 11.2 ms | 143 | 140 |
| 4 | **15.5 ms** | 18.7 ms | **548** | 465 |
| 16 | 43.0 ms | **29.1 ms** | **1,963** | 1,349 |

### Requests that arrive at random

Qwen2.5-3B without drafting. A request is in time when its first token comes within 500 ms and the others take 50 ms or less on average. Every prompt is new. Each rate was tested with two loads of 10 seconds and a shared context of 24,576 tokens. TANDEM had 32 slots. llama.cpp was tried with 16 and 32 slots.

Requests answered in time:

| Requests per second | TANDEM | llama.cpp, 16 slots | llama.cpp, 32 slots |
| ---: | ---: | ---: | ---: |
| 12 | **100%** | 31.1% | 25.9% |
| 16 | **65.3%** | 7.7% | 2.4% |
| 20 | **29.5%** | 8.0% | 2.4% |

Median time to the first token:

| Requests per second | TANDEM | llama.cpp, 16 slots | llama.cpp, 32 slots |
| ---: | ---: | ---: | ---: |
| 12 | **73 ms** | 1,591 ms | 506 ms |
| 16 | **346 ms** | 6,112 ms | 4,444 ms |
| 20 | **1,243 ms** | 8,010 ms | 6,360 ms |

The result depends on the random load. At 16 requests a second TANDEM's two loads gave 85% and 46%. An earlier test gave 100, 47 and 24% for TANDEM and 20, 14 and 8% for llama.cpp, which smaller batches did not improve.

## Waiting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/waiting-dark.svg">
  <img src="images/waiting-light.svg" alt="Bar charts. Median of the longest pauses for other users during a long prompt: 53 ms on Qwen2.5-3B and 123 ms on Qwen3-8B, against 120 and 257 ms for llama.cpp with small batches. First token of a follow-up question after 1, 5 and 15 seconds of typing: 46, 54 and 206 ms against 228, 403 and 348." width="880">
</picture>

### Another user sends a long prompt

Three users are receiving answers when the long prompt arrives. It has about 2,700 tokens on Qwen2.5-3B. The test has six rounds, a context of 8,192 tokens and eight slots. TANDEM ran with its default settings, which copy drafts from the chat. llama.cpp ran without drafting. The small batches are `-b 512 -ub 256`. The table shows medians over the rounds.

| | TANDEM | llama.cpp, default | llama.cpp, small batches |
| --- | ---: | ---: | ---: |
| Qwen2.5-3B, longest pause for the three users | **53 ms** | 410 ms | 120 ms |
| Qwen2.5-3B, first token of the long prompt | **523 ms** | 583 ms | 646 ms |
| Qwen3-8B, longest pause for the three users | **123 ms** | 975 ms | 257 ms |
| Qwen3-8B, first token of the long prompt | **1,187 ms** | 1,383 ms | 1,369 ms |

One of the six TANDEM rounds on Qwen2.5-3B was slower, with a pause of 99 ms. The test on Qwen2.5-3B was repeated later. A TANDEM server at full clocks again had a median pause of 53 ms, against 418 and 122 ms for llama.cpp. A second TANDEM server fell to low clocks. Its pauses were 101 to 113 ms, and the first token of the long prompt took 1,005 to 1,105 ms.

### The next question in a chat

Qwen3-8B with its drafter, after an answer of 400 tokens and some time to type. The table shows the median time to the first token over four runs. The GPU may slow down while the user types, so these runs do not follow the warm GPU rule. TANDEM's GPU was at low clocks for 62 to 86% of its busy time, llama.cpp's for 10 to 11%.

| Time spent typing | TANDEM | llama.cpp |
| --- | ---: | ---: |
| 1 second | **46 ms** | 228 ms |
| 5 seconds | **54 ms** | 403 ms |
| 15 seconds | **206 ms** | 348 ms |

In a separate test the question came 0.3 seconds after an answer of about 600 tokens, and the client dropped the model's thinking. Reading ahead cut the median first token from 307 to 33 ms over five samples.

Reading ahead has a cost. Another user who asks right after an answer waited 97 ms instead of 32.

### Start and memory

Qwen2.5-3B, from the start of the program to the first token.

| | TANDEM | llama.cpp |
| --- | ---: | ---: |
| Model file not in the file cache | **1.09 s** | 2.46 s |
| Model file cached | **1.07 s** | 1.61 s |
| Private main memory while serving | **2,756 MiB** | 3,185 MiB |
| Peak GPU memory (22 December) | 2,475 MiB | **2,317 MiB** |

Start times vary. When the file was not cached, other runs took 1.1 to 1.6 s in TANDEM and 1.9 to 5.3 s in llama.cpp.

## Long prompts

One user, without drafting.

| Model, prompt tokens | First token, TANDEM | llama.cpp | Tokens per second, TANDEM | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-3B, 2,502 | **422 ms** | 511 ms | **135.1** | 125.0 |
| Qwen2.5-3B, 6,760 | **1,336 ms** | 1,528 ms | **115.0** | 113.0 |
| Qwen2.5-3B, 12,853 | **3,104 ms** | 3,344 ms | **105.6** | 102.9 |
| Qwen2.5-3B, 24,461 | 7,750 ms | **7,726 ms** | **93.8** | 90.3 |
| Qwen3-8B, 1,897 | **831 ms** | 908 ms | **59.6** | 57.3 |
| Qwen3-8B, 6,761 | **3,056 ms** | 3,496 ms | **52.3** | 50.0 |

### Chats with several turns

Qwen3-8B with its drafter, in two chats of four turns. The engines' answers differ in length.

**First token**

| Turn, prompt tokens | TANDEM | llama.cpp, up to 15 drafted tokens | llama.cpp, up to 7 drafted tokens |
| --- | ---: | ---: | ---: |
| Notes 1, 2,166 | **903 ms** | 1,226 ms | 1,079 ms |
| Notes 2, 2,330 | 123 ms | 122 ms | **108 ms** |
| Notes 3, 2,500 | 110 ms | 217 ms | **109 ms** |
| Notes 4, 2,710 | **107 ms** | 137 ms | 126 ms |
| Code 1 | 60 ms | **46 ms** | **46 ms** |
| Code 2 | 190 ms | 302 ms | **164 ms** |
| Code 3, 703 | **138 ms** | 303 ms | 164 ms |
| Code 4, 1,033 | **156 ms** | 304 ms | 167 ms |

**Tokens per second**

| Turn, prompt tokens | TANDEM | llama.cpp, up to 15 drafted tokens | llama.cpp, up to 7 drafted tokens |
| --- | ---: | ---: | ---: |
| Notes 1, 2,166 | **107** | 100 | 105 |
| Notes 2, 2,330 | 96 | 104 | **110** |
| Notes 3, 2,500 | 123 | 121 | **130** |
| Notes 4, 2,710 | **127** | 104 | 117 |
| Code 1 | **323** | 241 | 218 |
| Code 2 | **388** | 304 | 240 |
| Code 3, 703 | **463** | 302 | 198 |
| Code 4, 1,033 | **368** | 321 | 242 |

## Models that do not fit

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/long-context-dark.svg">
  <img src="images/long-context-light.svg" alt="Column charts for Qwen3-8B without drafting. With a 16,384-token context TANDEM writes 69 tokens per second for one user and 238 for four, llama.cpp 62 and 221. With 24,576 tokens TANDEM writes 65 and 246, llama.cpp 59 and 216. With 32,768 tokens TANDEM writes 33 and 100, llama.cpp 62 and 222." width="880">
</picture>

### Qwen3-8B with a context of 32,768 tokens

This is TANDEM's largest loss. The test ran without drafting. TANDEM leaves 512 MiB of GPU memory free by default. The weights and the KV cache do not fit in the rest, so TANDEM moves six layers to the CPU. With `--vram-reserve-mib 64` it moves only four, and is not faster. llama.cpp keeps all layers on the GPU if you tell it to. In the default row it ran without `-ngl` and chose the number of layers itself.

| | One user, tok/s | First token of a 1,347-token prompt | Four users, tok/s | GPU memory |
| --- | ---: | ---: | ---: | ---: |
| TANDEM, default | 33.0 | 620 ms | 99.8 | 6,560 MiB |
| llama.cpp, default | 18.7 | 1,170 ms | 68.9 | 6,104 MiB |
| llama.cpp, all layers on the GPU, 8-bit KV cache | **62.0** | 656 ms | **222.5** | 7,212 MiB |

TANDEM's row was measured a few hours after the other two, so the first tokens of TANDEM and of the last row count as level. One of its two servers and one of the default llama.cpp servers ran at low clocks, because the GPU waits for the CPU.

### Qwen3-8B with a context of 24,576 tokens

Without drafting, with the 8-bit KV cache in both engines. TANDEM keeps all layers on the GPU here and the [token table](ARCHITECTURE.md#models-that-do-not-fit) in main memory. This needs about 7,000 MiB of free GPU memory when TANDEM starts.

| | One user, tok/s | First token of a 1,347-token prompt | Four users, tok/s | GPU memory |
| --- | ---: | ---: | ---: | ---: |
| TANDEM | **65.0** | **540 ms** | **245.9** | 6,552 MiB |
| llama.cpp, all layers on the GPU | 58.9 | 709 ms | 215.9 | 6,559 MiB |

### Qwen3-8B with a context of 16,384 tokens

Tokens per second without drafting, on 22 December. A 16-bit KV cache does not fit here, so TANDEM's default picks the 8-bit one.

| | One user, TANDEM | llama.cpp | Four users, TANDEM | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| 8-bit KV cache | **69** | 62 | **238** | 221 |
| 16-bit KV cache | 28 | **33** | 82 | **110** |

### Qwen2.5-3B split by hand

With 28 of 36 layers on the GPU, llama.cpp writes 74 tokens per second for one user and TANDEM 71 to 72. TANDEM reads a 495-token prompt faster, at 4,949 tokens per second against 3,798. This test is from 22 December.

With 20 layers on the GPU, a pass with 512 prompt tokens takes 120 ms when the other layers are copied to the GPU, and 623 ms when the CPU computes them.

## Accuracy

KL divergence says how far the next-token probabilities are from a reference. 0 means identical. The table shows the mean over 1,020 tokens. The reference for Qwen2.5-0.5B is its full-precision weights. For the others it is llama.cpp on the GPU.

| Model | TANDEM | TANDEM, 8-bit KV cache | llama.cpp, 8-bit KV cache | llama.cpp on the CPU |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.0013 | 0.0336 | 0.0403 | 0.0018 |
| Qwen2.5-3B | 0.0008 | 0.0013 | 0.0009 | 0.0058 |
| Qwen3-8B | 0.0004 | 0.0011 | 0.0006 | |
| MiniCPM5-2B | 0.0014 | | | 0.0056 |

- On Qwen2.5-3B and Qwen3-8B, llama.cpp's 8-bit KV cache is closer. The reference there is llama.cpp itself, which favours it.
- On Qwen2.5-0.5B, llama.cpp on the GPU also scores 0.0013.
- On 30 graded questions with Qwen2.5-3B, both engines get 28 right and miss the same two.
- The tokenizer gives the same ids as `llama-tokenize` on every text tried: 54 texts for Qwen, 852 for MiniCPM5.

## After idle time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/after-idle-dark.svg">
  <img src="images/after-idle-light.svg" alt="Bar chart of tokens per second after 15 idle seconds. On Qwen3-8B llama.cpp is level in chat and 8 percent faster in reasoning, and TANDEM is faster in code and summary. In edit one TANDEM server was faster and one slightly slower. On Qwen2.5-3B TANDEM is faster in edit and summary and level in the rest." width="880">
</picture>

After about 15 seconds without work the driver often holds the GPU at half its clock speed for about 20 seconds. The driver reports no reason. This affects TANDEM in most runs. It affects llama.cpp when it drafts, and did not without drafting. On Qwen3-8B, TANDEM's averages for chat, reasoning and code were then 20 to 23% below those of the warm test, which used more texts.

The GPU can also drop to low clocks during steady work. In the last tests without a trained drafter this happened to 2 of 8 TANDEM servers and to none of 22 for llama.cpp. With 16 users such a TANDEM server wrote 1,186 tokens per second instead of 1,802, which is about the speed of llama.cpp.

The tables show tokens per second after 15 idle seconds before each text, with two texts per task and one server per row.

| Qwen3-8B with its drafter | Chat | Reasoning | Code | Edit | Summary | Time at low clocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TANDEM, first server | 107.5 | 252.2 | 190.0 | 484.3 | 155.7 | 69% |
| TANDEM, second server | 108.0 | 259.4 | 193.6 | 341.4 | 152.8 | 83% |
| llama.cpp, up to 15 drafted tokens | 109.2 | 277.5 | 161.5 | 350.3 | 131.5 | 20% |
| llama.cpp, up to 7 drafted tokens | 83.8 | 171.0 | 141.2 | 301.8 | 133.4 | 74% |

| Qwen2.5-3B, drafts from the chat | Chat | Reasoning | Code | Edit | Summary | Time at low clocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TANDEM, first server | 139.3 | 157.9 | 148.4 | 610.3 | 201.9 | 93% |
| TANDEM, second server | 151.2 | 128.5 | 112.9 | 740.2 | 174.2 | 89% |
| llama.cpp, `ngram-mod` | 139.2 | 136.7 | 132.2 | 237.7 | 133.9 | 6% |
| llama.cpp, `ngram-simple` | 138.3 | 137.0 | 128.8 | 311.3 | 122.3 | 12% |

The two TANDEM servers differ by up to 30% on the same texts. The clear leads are code and summary on Qwen3-8B, and edit and summary on Qwen2.5-3B.

Without drafting, TANDEM writes 111 tokens per second on Qwen2.5-3B after 15 idle seconds and llama.cpp 138.

## What was not measured

- Any other computer, GPU or driver.
- Running on battery.
- Drafting for several users at once.
- Other engines such as vLLM, TensorRT-LLM or ExLlama.
- Runs of many hours.

---

More: [Getting started](GETTING_STARTED.md) · [How TANDEM works](ARCHITECTURE.md) · [All pages](README.md)
