# Benchmarks

This page compares TANDEM with llama.cpp on one laptop, with the same model files. Version 0.2.1 adds clock-gated measurements below; historical tables are from 22 to 24 December 2026 for versions 0.1.0 and 0.2.0. Sections marked *0.1.0* were measured with that version and not repeated. The samples are small, so treat differences of a few percent as noise. In most tables the better result is bold.

[Test machine](#test-machine) · [Rules](#rules) · [Version 0.2.1](#version-021) · [Version 0.2.0](#version-020-against-010) · [One user](#one-user) · [Many users](#many-users) · [Waiting](#waiting) · [Long prompts](#long-prompts) · [Models that do not fit](#models-that-do-not-fit) · [Accuracy](#accuracy) · [After idle time](#after-idle-time) · [What was not measured](#what-was-not-measured)

## Test machine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/machine-dark.svg">
  <img src="images/machine-light.svg" alt="Bar chart. The GPU reads its own memory at 344 GB/s, the CPU reads main memory at 48 GB/s, and the GPU reads main memory over PCIe at 14.2 GB/s. Reading the 5.0 GB of Qwen3-8B once takes 15, 105 and 354 ms." width="880">
</picture>

| Part | Value | Measured |
| --- | --- | --- |
| GPU | RTX 5050 Laptop, 8 GB GDDR7, CUDA driver 13.3 | 341 to 346 GB/s from its memory, about 1,000 GB/s from its 32 MB L2 cache |
| CPU | Ryzen 9 8940HX, 16 cores, AVX-512 | 48 GB/s from DDR5 memory with 16 threads |
| Link between them | PCIe 4.0 x8 | 14.2 GB/s each way |
| Main memory | 16 GB DDR5-5200 | |
| System | Windows 11, plugged in | |

For one user, speed is limited by how fast weights are read. Without drafting, every token needs one pass, and a pass reads nearly all weights once. Results also depend on the laptop's shared CPU and GPU power limit, L2 cache residency, DDR5 memory bandwidth when layers spill to CPU, and PCIe 4.0 x8 transfer rate when moving layers or activations across the link.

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
- **Warm GPU.** Except in the [comparison of the three programs](#version-020-against-010), each run first generates text until the GPU memory has held full speed for 8 seconds. The clocks are recorded. A run that spent more than 2% of its busy time at low clocks is marked or left out. This helps TANDEM, because its GPU [drops to low clocks more often](#after-idle-time).
- **Temperature** is 0 unless stated.
- **Slots.** A slot is one user that the server works for at the same time.
- **Repeating the tests.** The scripts and texts of these tests are not in the repository, so you cannot repeat them exactly. The repository has [smaller test scripts](GETTING_STARTED.md#benchmarks).

## Version 0.2.1

Measured on 25 December 2026 with a 250 ms `nvidia-smi` clock monitor (`valid=True`, `0.0%` slow samples, `0` errors across every run). Qwen3-8B rows ran with `/no_think`, `temperature=0`, and a `Q8_0` KV cache beside DFlash2. `llama.cpp b13581` used `--spec-draft-n-max 15` for 1 user and `7` for 4 users. Cells show median tokens per second with min-max range.

**Side by side (`0.1.0`, `0.2.0`, `0.2.1`, `llama.cpp b13581`)**

`0.2.1 (direct)` and `llama.cpp` ran in the same 3-round alternating session, and the percentage column compares those two. `0.2.1 (final)` comes from the 2-round clock-gated A/B tuning pass that followed. `0.1.0` was not run on this prompt set.

| Workload | `0.1.0` | `0.2.0` | `0.2.1` (direct) | `0.2.1` (final) | `llama.cpp` | `0.2.1` (direct) vs `llama.cpp` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B + DFlash2, 1 user, chat | not run | 137.18 (136.09-137.67) | 137.51 (136.60-137.69) | **139.33** (139.13-139.54) | 107.21 (105.26-108.26) | +28.3% |
| 8B + DFlash2, 1 user, reason | not run | 349.53 (341.85-350.50) | 351.61 (350.56-352.46) | **355.12** (354.85-355.38) | 276.40 (268.18-278.85) | +27.2% |
| 8B + DFlash2, 1 user, code | not run | 213.33 (213.00-213.52) | 214.04 (213.96-214.06) | **216.63** (216.63-216.63) | 165.42 (165.04-169.14) | +29.4% |
| 8B + DFlash2, 1 user, edit | not run | 464.93 (417.54-489.29) | 498.32 (484.33-498.66) | **516.33** (505.33-527.32) | 338.84 (337.16-340.27) | +47.1% |
| 8B + DFlash2, 1 user, summary | not run | 181.56 (181.16-185.51) | 180.60 (179.93-184.64) | **184.46** (180.29-188.63) | 146.42 (146.28-148.32) | +23.3% |
| 8B + DFlash2, 4 users, chat | not run | 236.01 (231.09-241.06) | 350.80 (350.50-352.22) | **357.13** (356.75-357.52) | 237.13 (222.40-237.51) | +47.9% |
| 8B + DFlash2, 4 users, reason | not run | 357.27 (351.45-360.67) | 509.71 (508.68-528.52) | **533.74** (529.74-537.73) | 385.32 (378.12-388.83) | +32.3% |
| 8B + DFlash2, 4 users, code | not run | 283.31 (272.50-283.64) | 419.44 (418.23-421.16) | **432.63** (431.93-433.34) | 315.42 (302.80-318.58) | +33.0% |
| 8B + DFlash2, 4 users, edit | not run | 257.58 (256.85-270.05) | 291.55 (289.61-292.32) | **303.81** (301.64-305.99) | 243.31 (242.00-245.28) | +19.8% |
| 8B + DFlash2, 4 users, summary | not run | 158.73 (156.42-159.41) | 185.62 (184.10-188.33) | **194.14** (192.13-196.15) | 158.45 (158.43-158.85) | +17.1% |
| 3B plain, 16 users, agg tok/s | not run | 1,898.66 (1,888.06-1,906.74) | 1,891.91 (1,863.92-1,908.64) | **1,908.45** (1,878.75-1,938.15) | 1,260.92 (1,257.99-1,269.34) | +50.0% |

**Tuning A/B (before vs after tuning, `n=2`, `0.0%` slow, `0` errors)**

| Suite | Metric | Before tuning | After tuning | Delta | Parity |
| --- | --- | ---: | ---: | ---: | ---: |
| 8B + DFlash2, 1 user | chat | 137.72 (137.59-137.85) | **139.33** (139.13-139.54) | +1.17% | 16/16 |
| 8B + DFlash2, 1 user | reason | 350.74 (350.31-351.16) | **355.12** (354.85-355.38) | +1.25% | 16/16 |
| 8B + DFlash2, 1 user | code | 213.72 (213.66-213.79) | **216.63** (216.63-216.63) | +1.36% | 16/16 |
| 8B + DFlash2, 1 user | edit | 490.86 (481.11-500.61) | **516.33** (505.33-527.32) | +5.19% | 16/16 |
| 8B + DFlash2, 1 user | summary | 180.67 (180.51-180.83) | **184.46** (180.29-188.63) | +2.10% | 16/16 |
| 8B + DFlash2, 1 user | med_ctx (`inp=519`) | 162.29 (161.84-162.74) | **163.86** (163.80-163.92) | +0.97% | 16/16 |
| 8B + DFlash2, 4 users | chat | 354.96 (354.93-354.98) | **357.13** (356.75-357.52) | +0.61% | 18/20 |
| 8B + DFlash2, 4 users | reason | 533.40 (532.76-534.05) | **533.74** (529.74-537.73) | +0.06% | 18/20 |
| 8B + DFlash2, 4 users | code | **436.15** (430.96-441.35) | 432.63 (431.93-433.34) | -0.81% | 18/20 |
| 8B + DFlash2, 4 users | edit | 304.04 (303.10-304.98) | 303.81 (301.64-305.99) | -0.08% | 18/20 |
| 8B + DFlash2, 4 users | summary | 192.74 (190.54-194.93) | **194.14** (192.13-196.15) | +0.73% | 18/20 |
| 3B plain, 16 users | agg tok/s | 1,868.21 (1,836.23-1,900.19) | **1,908.45** (1,878.75-1,938.15) | +2.15% | 16/16 |

Notes on `0.2.1`.
- Arena VRAM dropped `22.90 MiB` on Qwen3-8B with DFlash2 (`5,338.24` to `5,315.34 MiB`) and `35.20 MiB` on Qwen2.5-3B (`2,217.09` to `2,181.89 MiB`).
- In 4-user shared drafting, `nvidia-smi` reports `SW_POWER_CAP (0x4)` at 103 to 110 W and shifts GDDR7 from `P2 (11,001 MHz)` to `P4 (9,001 MHz)` while holding SM clocks near 2,677 to 2,700 MHz.
- `18/20` parity on 4-user `summary` stems from `PagedGqaSplit::launch` using 5 splits for 1 active user and 1 split for 4 active users on a near-tie logit. Identical 4-user concurrent runs are `4/4` deterministic.

## Version 0.2.0 against 0.1.0

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/overview-dark.svg">
  <img src="images/overview-light.svg" alt="Table with bars. TANDEM 0.2.0 compared with llama.cpp. One user: Chat, 8B with a drafter 15% faster, Reasoning, 8B with a drafter 17% faster, Code, 8B with a drafter 20% faster, Edit, 8B with a drafter 29% faster, Summary, 8B with a drafter 7% faster, One more edit text, 8B with a drafter 14% slower, 8B without a drafter 10% faster, 3B with default settings 13% faster, 3B split between GPU and CPU 9% faster. Several users, all together: 2 users, chat, 8B with a drafter level, 2 users, reasoning, 8B with a drafter 18% faster, 2 users, code, 8B with a drafter 10% faster, 2 users, edit, 8B with a drafter 24% faster, 2 users, summary, 8B with a drafter 7% faster, 4 users, chat, 8B with a drafter 7% slower, 4 users, reasoning, 8B with a drafter 9% slower, 4 users, code, 8B with a drafter 21% slower, 4 users, edit, 8B with a drafter 14% faster, 4 users, summary, 8B with a drafter 12% slower, 4 users, 8B without a drafter 13% faster, 8 users, 3B with default settings 27% faster, 8 users, 3B split between GPU and CPU 30% faster. Waiting time: 8 users send the same long text, 3B 21% faster, 4 users send the same long text, 8B 19% faster, First token of a new prompt, 3B 25% faster, First token of a new prompt, 8B 21% faster. Long context of 32,768 tokens, 8B: 1 user, 0.2.0 keeps 25,000 tokens 12% faster, 4 users, 0.2.0 keeps 25,000 tokens 18% faster, 1 user, all 32,768 tokens kept 43% slower, 4 users, all 32,768 tokens kept 49% slower." width="880">
</picture>

The three programs took turns on 24 December with the same prompts. In the rows without a drafter there were three servers each, and each server got one short request first. The clocks were not recorded there, except for the two rows with all 32,768 tokens. Thinking was off. The tables without a drafter show medians. Values for several users are for all of them together.

**Without a drafter.** TANDEM copies drafts from the chat on Qwen2.5-3B, which is its default, and does not draft on Qwen3-8B. llama.cpp does not draft.

| | `0.1.0` | `0.2.0` | `0.2.1` | `llama.cpp` |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-3B, 1 user | 160.2 tok/s | **164.5 tok/s** | not run | 145.3 tok/s |
| 4 users | **598.1 tok/s** | **597.8 tok/s** | not run | 492.3 tok/s |
| 8 users | **1,153.9 tok/s** | **1,147.9 tok/s** | not run | 905.8 tok/s |
| New prompt of 6,000 characters, first token | **301 ms** | **303 ms** | not run | 379 ms |
| 8 users, shared text, first token of the last one | 1,468 ms | **499 ms** | not run | 604 ms |
| Qwen3-8B, 1 user | **69.1 tok/s** | **69.9 tok/s** | not run | 63.7 tok/s |
| 4 users | **270.7 tok/s** | **275.0 tok/s** | not run | 243.2 tok/s |
| New prompt of 6,000 characters, first token | **740 ms** | **739 ms** | not run | 897 ms |
| 4 users, shared text, first token of the last one | 3,155 ms | **1,165 ms** | not run | 1,381 ms |
| Qwen3-8B started with 32,768, 1 user | 35.7 tok/s | **69.5 tok/s** | not run | 62.3 tok/s |
| 4 users | 109.7 tok/s | **268.1 tok/s** | not run | 227.8 tok/s |
| New prompt of 6,000 characters, first token | 775 ms | **736 ms** | not run | 909 ms |
| 4 users, shared text, first token of the last one | 5,844 ms | **1,172 ms** | not run | 1,406 ms |

- *Shared text* means that all users send the same text of 9,000 characters, about 2,100 tokens, with a question of their own.
- *Started with 32,768* means `--ctx 32768`. 0.1.0 moves six layers to the CPU. 0.2.0 holds 25,056 tokens and keeps all layers on the GPU. llama.cpp holds all 32,768 and was told to keep all layers on the GPU, with an 8-bit KV cache.

### With a drafter, one to four users

Qwen3-8B with its drafter, tokens per second for all users together. The GPU was warm, and the clocks were recorded. Each program ran on two servers. Thinking was off (`/no_think`), including on reasoning texts. The tables show averages. Values within 2% of the best are bold.

**One user,** six texts per task, answers of up to 320 tokens

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM 0.1.0 | 135 | 339 | **247** | **457** | **168** |
| TANDEM 0.2.0 | **138** | **347** | **246** | **449** | **169** |
| TANDEM 0.2.1 (see [Version 0.2.1](#version-021)) | not run | not run | not run | not run | not run |
| llama.cpp, up to 15 drafted tokens | 113 | 295 | 206 | 348 | 148 |
| llama.cpp, up to 7 drafted tokens | 121 | 244 | 203 | 287 | 158 |

**Two users,** the same six texts in three pairs, answers of up to 256 tokens

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM 0.1.0 | 162 | 359 | 251 | 373 | 168 |
| TANDEM 0.2.0 | **196** | **470** | **350** | **433** | **206** |
| TANDEM 0.2.1 | not run | not run | not run | not run | not run |
| llama.cpp, up to 15 drafted tokens | 135 | 338 | 240 | 349 | 151 |
| llama.cpp, up to 7 drafted tokens | **196** | 399 | 317 | 337 | 193 |

**Two users who send the same text**

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM 0.1.0 | 159 | 399 | 277 | 312 | 180 |
| TANDEM 0.2.0 | **222** | **510** | **393** | **364** | 205 |
| TANDEM 0.2.1 | not run | not run | not run | not run | not run |
| llama.cpp, up to 15 drafted tokens | 136 | 375 | 283 | 287 | 178 |
| llama.cpp, up to 7 drafted tokens | 183 | 414 | 363 | 342 | **243** |

**Four users who send the same text**

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM 0.1.0 | 240 | 495 | 371 | **421** | 195 |
| TANDEM 0.2.0 | 239 | 496 | 378 | 387 | 205 |
| TANDEM 0.2.1 (see [Version 0.2.1](#version-021)) | not run | not run | not run | not run | not run |
| llama.cpp, up to 15 drafted tokens | 176 | 500 | 379 | 269 | 202 |
| llama.cpp, up to 7 drafted tokens | **258** | **544** | **478** | 340 | **232** |

With two different texts TANDEM 0.2.0 is 7 to 24% faster than llama.cpp in reasoning, code, edits and summaries, and the two are level in chat. With four users TANDEM 0.2.0 is 14% faster than llama.cpp in edits and 7 to 21% slower in chat, reasoning, code and summaries. In the 0.2.0 runs above, TANDEM ran its drafter for one user after another. Version 0.2.1 adds shared drafter passes for up to eight users (`src/speculative/together.rs`) and prompt-chunk draft room (`src/scheduler/batcher/draft_room.rs`), and leads `llama.cpp` on all five 4-user tasks with distinct texts in [Version 0.2.1](#version-021). In edits for four users 0.2.0 is 8% slower than 0.1.0.

The two rounds can differ. For two users who send the same chat text, llama.cpp with the limit of 7 got 220 and 146 tokens per second, and TANDEM 0.2.0 got 224 and 220. For two users with different texts, TANDEM's summaries were 14% faster in one round and level in the other, 216 against 189 and 196 against 198.

**Correction.** Until the evening of 24 December this section used only llama.cpp's limit of 15 and one text per task. With several users llama.cpp is mostly faster with 7 than with 15. An earlier test for one user stays in the list of cases where llama.cpp is faster. In it one edit text ran at 400 tokens per second in 0.2.0, 393 in 0.1.0 and 466 in llama.cpp, with the limit of 15 and without a record of the clocks.

### Without a drafter, split between GPU and CPU

**Qwen2.5-3B with 20 of 36 layers on the GPU,** without drafting

| | `0.1.0` | `0.2.0` | `0.2.1` | `llama.cpp` |
| --- | ---: | ---: | ---: | ---: |
| 1 user | **48.7 tok/s** | **48.5 tok/s** | not run | 44.7 tok/s |
| 8 users | 260.3 tok/s | **290.0 tok/s** | not run | 223.0 tok/s |
| 8 users, median first token | **125 ms** | 130 ms | not run | 159 ms |

The CPU part of a pass became faster, which helps when several users are active. llama.cpp ran with the same split and 16 threads.

## One user

### With drafting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/one-user-dark.svg">
  <img src="images/one-user-light.svg" alt="Bar chart of tokens per second for one user on five tasks. TANDEM leads by 6 to 23 percent on Qwen3-8B and by 24 to 127 percent on Qwen2.5-3B." width="880">
</picture>

The tables show tokens per second after the first token. Each task has six texts with answers of up to 320 tokens, run in two rounds with a context of 4,096 tokens. This run was earlier than the one [above](#with-a-drafter-one-to-four-users) and has no 0.1.0, so the values differ a little. In an edit the model returns given code with a small change, so most of the answer repeats the prompt. Thinking was turned off on Qwen3-8B (`/no_think`), including for the reasoning texts.

**Qwen3-8B Q4_K_M with the DFlash2 drafter**

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM | **138.4** | **348.2** | **250.9** | **441.6** | **167.5** |
| llama.cpp, up to 15 drafted tokens | 115.3 | 299.6 | 209.6 | 358.5 | 150.5 |
| llama.cpp, up to 7 drafted tokens | 124.8 | 255.1 | 207.4 | 287.0 | 158.3 |
| Lead over the better one | 11% | 16% | 20% | 23% | 6% |

llama.cpp used `--spec-type draft-dflash2 --spec-draft-p-min 0`. TANDEM got 2.8, 7.1, 5.1, 9.7 and 3.6 tokens per round of drafting and checking on average. llama.cpp was faster on one of the 30 texts, a summary. On one more edit text, described [above](#with-a-drafter-one-to-four-users), it was also faster.

**Qwen3-8B at temperature 0.7** (*0.1.0*), with `top_k` 40 and `top_p` 0.95

| | Chat | Reasoning | Code | Edit | Summary |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM | **127.0** | **290.9** | **215.8** | **388.2** | **168.1** |
| llama.cpp, up to 15 drafted tokens | 101.9 | 253.3 | 186.1 | 334.0 | 136.5 |
| llama.cpp, up to 7 drafted tokens | 112.7 | 233.0 | 185.1 | 280.2 | 152.1 |
| Lead over the better one | 13% | 15% | 16% | 16% | 11% |

**Qwen3-8B with longer answers** (*0.1.0*), up to 1,200 tokens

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
| TANDEM | **170.1** | **247.6** | **191.7** | **505.7** | **226.4** |
| llama.cpp, `ngram-simple` | 137.2 | 134.4 | 134.2 | 223.1 | 131.0 |
| llama.cpp, `ngram-mod` | 136.6 | 136.4 | 137.2 | 194.2 | 135.6 |
| Lead over the better one | 24% | 82% | 40% | 127% | 67% |

Only two of llama.cpp's n-gram modes were run here. In an earlier test of 0.1.0 with one text per task, the best of five modes reached 615 tokens per second on the edit text and TANDEM 630. The lead in edits therefore depends on the text and the mode.

### Six coding prompts recorded with 0.1.0

*0.1.0.* Six coding prompts were recorded once each on a warm GPU, with thinking off and up to 15 drafted tokens in llama.cpp. The table shows tokens per second. The leads come from unrounded speeds. In prompt 6 llama.cpp showed its first token sooner, after 48 ms against 64. The two answers are the same for the first 2,600 characters and then differ, because the engines round differently.

| Prompt | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TANDEM | 284 | 279 | 207 | 206 | 199 | 212 |
| llama.cpp | 256 | 262 | 179 | 183 | 198 | 192 |
| Lead | 11% | 6% | 15% | 12% | 0% | 10% |

### Without drafting

On a warm GPU the lead for one user was then only 2 to 12% in the tests of both versions, because both engines are close to the speed of the GPU memory. [Long prompts](#long-prompts) and [Models that do not fit](#models-that-do-not-fit) have the numbers.

## Many users

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/many-users-dark.svg">
  <img src="images/many-users-light.svg" alt="Column charts. Share of requests answered in time at 12, 16 and 20 requests a second: TANDEM 99.6, 74 and 27 percent, llama.cpp 17, 12 and 10 percent. Tokens per second with 1, 4 and 16 users: TANDEM 144, 553 and 1,819, llama.cpp 137, 449 and 1,236." width="880">
</picture>

### The recording in the README

16 people send a short question at the same moment. The model is Qwen2.5-3B at 4 bits without drafting, with 16 slots, a shared context of 8,192 tokens and temperature 0. Each answer has up to 384 tokens. The server was new for every run, and the GPU was warm. The table shows tokens per second for all 16 together, with the wait for the first token included.

| Program | Run 1 | Run 2 | Run 3 | Middle | Median first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM 0.2.1 (see [Version 0.2.1](#version-021)) | not run | not run | not run | not run | not run |
| TANDEM 0.2.0 | 1,895 | 1,916 | 1,900 | 1,900 | 54 ms |
| TANDEM 0.1.0 | 1,907 | 1,894 | 1,922 | 1,907 | 56 ms |
| llama.cpp | 1,334 | 1,312 | 1,312 | 1,312 | 67 ms |

The picture shows the middle run of 0.2.0 and of llama.cpp. Text appears when it arrived in the recording, rounded up to a thirtieth of a second. Markdown marks and empty lines are left out.

### All users start together

Qwen2.5-3B without drafting, 96 tokens per request, 16 slots, four rounds on each of two servers. Tokens per second count all users together and include the wait for the first token. llama.cpp was also tried with 1 and 4 slots, 8 threads, its default threads and without `-bs`. None of these was clearly faster.

**New prompts**

| Users | First token, TANDEM | llama.cpp | Tokens per second, TANDEM | llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **14.4 ms** | 22.8 ms | **144** | 137 |
| 4 | **33.9 ms** | 36.8 ms | **553** | 449 |
| 16 | **96.0 ms** | 140.4 ms | **1,819** | 1,236 |

**Repeated prompts**

| Users | First token, TANDEM | llama.cpp | Tokens per second, TANDEM | llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **7.9 ms** | 10.8 ms | **146** | 140 |
| 4 | **14.3 ms** | 20.1 ms | **570** | 467 |
| 16 | 42.2 ms | **39.5 ms** | **1,987** | 1,357 |

With 16 repeated prompts llama.cpp's first token came after 27 to 41 ms, depending on the round, and TANDEM's after 40 to 45 ms. An earlier test had 29 ms for llama.cpp and 43 ms for TANDEM.

### Requests that arrive at random

Qwen2.5-3B without drafting. A request is in time when its first token comes within 500 ms and the others take 50 ms or less on average. Every prompt is new. Each rate was tested with two loads of 10 seconds and a shared context of 24,576 tokens. TANDEM had 32 slots. llama.cpp was tried with 16 and 32 slots.

Requests answered in time:

| Requests per second | TANDEM | llama.cpp, 16 slots | llama.cpp, 32 slots |
| ---: | ---: | ---: | ---: |
| 12 | **99.6%** | 12.7% | 17.1% |
| 16 | **74.3%** | 11.8% | 5.1% |
| 20 | **27.2%** | 10.2% | 9.2% |

Median time to the first token:

| Requests per second | TANDEM | llama.cpp, 16 slots | llama.cpp, 32 slots |
| ---: | ---: | ---: | ---: |
| 12 | **92 ms** | 2,102 ms | 1,364 ms |
| 16 | **148 ms** | 4,409 ms | 3,404 ms |
| 20 | **1,363 ms** | 7,656 ms | 6,287 ms |

The result depends on the random load. Two more runs of the same test with other loads gave 100, 67 and 33% and 100, 89 and 50% for TANDEM. llama.cpp gave 46, 3 and 9% in the first, which had only 32 slots, and 28, 12 and 10% with its better setting in the second. In the second run one TANDEM server was at low clocks for 11% of the time before the test began.

## Waiting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/waiting-dark.svg">
  <img src="images/waiting-light.svg" alt="Bar charts. Median of the longest pauses for other users during a long prompt: 53 ms on Qwen2.5-3B and 128 ms on Qwen3-8B, against 120 and 285 ms for llama.cpp with small batches. First token of a follow-up question after 1, 5 and 15 seconds of typing: 46, 54 and 206 ms against 228, 403 and 348." width="880">
</picture>

### Another user sends a long prompt

Three users are receiving answers when the long prompt arrives. It has about 2,700 tokens on Qwen2.5-3B. The test has six rounds, a context of 8,192 tokens and eight slots. TANDEM ran with its default settings, which copy drafts from the chat. llama.cpp ran without drafting. The small batches are `-b 512 -ub 256`. The table shows medians over the rounds.

| | TANDEM | llama.cpp, default | llama.cpp, small batches |
| --- | ---: | ---: | ---: |
| Qwen2.5-3B, longest pause for the three users | **53 ms** | 409 ms | 120 ms |
| Qwen2.5-3B, first token of the long prompt | **525 ms** | 579 ms | 643 ms |
| Qwen3-8B, longest pause for the three users | **128 ms** | 992 ms | 285 ms |
| Qwen3-8B, first token of the long prompt | **1,264 ms** | 1,380 ms | 1,479 ms |

With 0.1.0, one TANDEM server fell to low clocks in this test. Its pauses were 101 to 113 ms, and the first token of the long prompt took 1,005 to 1,105 ms.

### The next question in a chat

*0.1.0.* Qwen3-8B with its drafter, after an answer of 400 tokens and some time to type. The table shows the median time to the first token over four runs. The GPU may slow down while the user types, so these runs do not follow the warm GPU rule. TANDEM's GPU was at low clocks for 62 to 86% of its busy time, llama.cpp's for 10 to 11%.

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
| Model file not in the file cache | **1.09 s** | 1.92 s |
| Model file cached | **0.54 s** | 1.46 s |
| Private main memory while serving | **2,770 MiB** | 3,191 MiB |
| Peak GPU memory (*0.1.0*) | 2,475 MiB | **2,317 MiB** |

Start times vary. In earlier tests, when the file was not cached, other runs took 1.1 to 1.6 s in TANDEM and 1.9 to 5.3 s in llama.cpp.

## Long prompts

*0.1.0.* One user, without drafting.

| Model, prompt tokens | First token, TANDEM | llama.cpp | Tokens per second, TANDEM | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-3B, 2,502 | **422 ms** | 511 ms | **135.1** | 125.0 |
| Qwen2.5-3B, 6,760 | **1,336 ms** | 1,528 ms | **115.0** | 113.0 |
| Qwen2.5-3B, 12,853 | **3,104 ms** | 3,344 ms | **105.6** | 102.9 |
| Qwen2.5-3B, 24,461 | 7,750 ms | **7,726 ms** | **93.8** | 90.3 |
| Qwen3-8B, 1,897 | **831 ms** | 908 ms | **59.6** | 57.3 |
| Qwen3-8B, 6,761 | **3,056 ms** | 3,496 ms | **52.3** | 50.0 |

### Chats with several turns

*0.1.0.* Qwen3-8B with its drafter, in two chats of four turns. The engines' answers differ in length.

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
  <img src="images/long-context-light.svg" alt="Column charts for Qwen3-8B without drafting. Started with 24,576 tokens, TANDEM writes 66 tokens per second for one user and 248 for four, llama.cpp 62 and 221. Started with 32,768 tokens, TANDEM writes 66 and 250, llama.cpp 62 and 221. When TANDEM must keep all 32,768 tokens it writes 35 and 112." width="880">
</picture>

### Qwen3-8B with a context of 32,768 tokens

The test ran without drafting. TANDEM leaves 512 MiB of GPU memory free by default, and the weights with a full KV cache do not fit in the rest. By default it now shortens the context to 25,056 tokens and keeps every layer on the GPU. With `--full-context` it keeps all 32,768 tokens and moves layers to the CPU. **That is TANDEM's largest loss.** llama.cpp holds all 32,768 tokens on the GPU if you tell it to. In its default row it ran without `-ngl` and chose the number of layers itself.

| | Context held | One user, tok/s | First token of a 1,347-token prompt | Four users, tok/s | GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| TANDEM, default | 25,056 | **65.6** | **545 ms** | **250.1** | 5,148 MiB |
| TANDEM, `--full-context` | 32,768 | 34.8 | 607 ms | 111.7 | 4,880 MiB |
| llama.cpp, all layers on the GPU, 8-bit KV cache | 32,768 | 61.5 | 670 ms | 220.8 | 7,212 MiB |
| llama.cpp, default (23 December) | 32,768 | 18.7 | 1,170 ms | 68.9 | 6,104 MiB |

TANDEM uses little GPU memory here because its KV cache [grows with the chats](ARCHITECTURE.md#the-kv-cache), and these chats are short. It would use more with long ones.

### Qwen3-8B with a context of 24,576 tokens

Without drafting, with the 8-bit KV cache in both engines. TANDEM keeps all layers on the GPU here and the [token table](ARCHITECTURE.md#models-that-do-not-fit) in main memory. This needs about 7,000 MiB of free GPU memory when TANDEM starts, even though short chats use less.

| | One user, tok/s | First token of a 1,347-token prompt | Four users, tok/s | GPU memory |
| --- | ---: | ---: | ---: | ---: |
| TANDEM | **65.7** | **562 ms** | **248.4** | 5,148 MiB |
| llama.cpp, all layers on the GPU | 61.9 | 659 ms | 221.3 | 6,560 MiB |

### Qwen3-8B with a context of 16,384 tokens

*0.1.0.* Tokens per second without drafting. A 16-bit KV cache does not fit here, so TANDEM's default picks the 8-bit one.

| | One user, TANDEM | llama.cpp | Four users, TANDEM | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| 8-bit KV cache | **69** | 62 | **238** | 221 |
| 16-bit KV cache | 28 | **33** | 82 | **110** |

### Qwen2.5-3B split by hand

*0.1.0.* With 28 of 36 layers on the GPU, llama.cpp writes 74 tokens per second for one user and TANDEM 71 to 72. TANDEM reads a 495-token prompt faster, at 4,949 tokens per second against 3,798. This test is from 22 December.

With 20 layers on the GPU, a pass with 512 prompt tokens takes 120 ms when the other layers are copied to the GPU, and 623 ms when the CPU computes them.

## Accuracy

This table is from *0.1.0*. The [8-bit KV cache](#the-8-bit-kv-cache-in-020) is more exact in 0.2.0.

KL divergence says how far the next-token probabilities are from a reference. 0 means identical. The table shows the mean over 1,020 tokens. The reference for Qwen2.5-0.5B is its full-precision weights. For the others it is llama.cpp on the GPU.

| Model | TANDEM | TANDEM, 8-bit KV cache | llama.cpp, 8-bit KV cache | llama.cpp on the CPU |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.0013 | 0.0336 | 0.0403 | 0.0018 |
| Qwen2.5-3B | 0.0008 | 0.0013 | 0.0009 | 0.0058 |
| Qwen3-8B | 0.0004 | 0.0011 | 0.0006 | |
| MiniCPM5-2B | 0.0014 | | | 0.0056 |

- On Qwen2.5-3B and Qwen3-8B, llama.cpp's 8-bit KV cache was closer. The reference there is llama.cpp itself, which favours it.
- On Qwen2.5-0.5B, llama.cpp on the GPU also scores 0.0013.
- On 30 graded questions with Qwen2.5-3B, both engines get 28 right and miss the same two.
- The tokenizer gives the same ids as `llama-tokenize` on every text tried: 54 texts for Qwen, 852 for MiniCPM5.

### The 8-bit KV cache in 0.2.0

TANDEM now rotates keys and queries [before it rounds them](ARCHITECTURE.md#the-kv-cache), as llama.cpp does. Here each program is compared with its own 16-bit cache, over 2,044 tokens from four texts. Lower is better.

| Model | TANDEM `0.1.0` | TANDEM `0.2.0` | TANDEM `0.2.1` | `llama.cpp` |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-3B | 0.0015 | **0.0011** | not run | **0.0011** |
| Qwen3-8B | 0.0028 | **0.0007** | not run | **0.0007** |

Rounding alone gives about 0.0006 on Qwen3-8B, so the 8-bit cache adds almost nothing there. In 0.2.0 the most likely token is the same as with the 16-bit cache in 98.0% and 98.1% of the cases, and in 98.4% and 98.7% with llama.cpp.

## After idle time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/after-idle-dark.svg">
  <img src="images/after-idle-light.svg" alt="Bar chart of tokens per second after 15 idle seconds. On Qwen3-8B llama.cpp is level in chat and 8 percent faster in reasoning, and TANDEM is faster in code and summary. In edit one TANDEM server was faster and one slightly slower. On Qwen2.5-3B TANDEM is faster in edit and summary and level in the rest." width="880">
</picture>

*0.1.0.* After about 15 seconds without work the driver often holds the GPU at half its clock speed for about 20 seconds. The driver reports no reason. This affects TANDEM in most runs. It affects llama.cpp when it drafts, and did not without drafting. On Qwen3-8B, TANDEM's averages for chat, reasoning and code were then 20 to 23% below those of the warm test, which used more texts.

The GPU can also drop to low clocks during steady work. In the tests of 0.2.0 without a trained drafter this happened to 1 of 20 TANDEM servers and to none of 28 for llama.cpp. With 0.1.0 it was 2 of 8 and none of 22. With 16 users such a TANDEM server wrote 1,186 tokens per second instead of 1,802, which is about the speed of llama.cpp.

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
- Version `0.2.1` on 2-user and 8-user shared drafter runs, split models, long contexts above 8,192 tokens, and waiting-time runs from 24 December.
- Equal-cache comparisons for drafter KV persistence (`prefix_store`) on multi-turn chats.
- Running on battery or under explicit power-limit sweeps.
- Version `0.2.0` and `0.2.1` at temperature 0.7, after idle time, in chats with several turns and with prompts over 2,500 tokens.
- Long tasks with agent programs.
- Other engines such as vLLM, TensorRT-LLM or ExLlama.
- Runs of many hours.

---

More: [Getting started](GETTING_STARTED.md) · [How TANDEM works](ARCHITECTURE.md) · [All pages](README.md)
