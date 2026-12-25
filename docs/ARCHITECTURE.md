# How TANDEM works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/architecture-dark.svg">
  <img src="images/architecture-light.svg" alt="Diagram. A request passes the server and the scheduler and reaches one engine thread, which runs each pass on the GPU and, for layers that do not fit, on the CPU. Below are GPU memory, main memory and the drive." width="880">
</picture>

TANDEM is one Windows program written in Rust, with its own CUDA kernels. It uses no external crates. It loads a GGUF model file and either answers one prompt (`tandem run`) or serves an HTTP API (`tandem serve`). When a model does not fit on the graphics card (GPU), the processor (CPU) computes the remaining layers.

To build and use it, read [GETTING_STARTED.md](GETTING_STARTED.md). For speed, read [BENCHMARKS.md](BENCHMARKS.md).

[Request](#the-path-of-a-request) · [Passes](#how-a-pass-runs) · [KV cache](#the-kv-cache) · [Drafting](#drafting) · [Split models](#models-that-do-not-fit) · [Reading ahead](#reading-ahead) · [Memory](#memory-rules) · [Saved prompts](#saved-prompts-on-disk) · [Structured output](#structured-output-and-tools) · [Source files](#source-files) · [Unsafe code](#unsafe-code-and-ownership) · [Tests](#tests)

## The path of a request

1. **HTTP.** `src/server/http.rs` accepts the connection. One connection carries one request. `wire.rs` checks the size, the source and the API key. `request.rs` checks every field it knows. `src/server/agents` translates the Responses and Messages APIs into the same request, so the engine treats them alike.
2. **Hand over.** The connection thread sends the request to the engine thread through a channel, then waits for events.
3. **Admission.** The engine thread turns the messages into tokens. For Qwen3 and MiniCPM5 it leaves out the thinking of earlier answers, and it switches thinking off when the output limit is under 3072 tokens. It refuses a prompt that leaves no room for an answer, and a request that finds the queue full. If the request sets its own `deadline_ms`, it must also be expected to finish in that time. This estimate counts the answers that hold every slot and assumes that each answer uses all of its `max_tokens`. Without `deadline_ms` only the first token must be expected within the server's limit.
4. **Schedule.** `src/scheduler/batcher.rs` decides which tokens go into the next pass.
5. **Pass.** The model computes all chosen tokens of all users in one run. This page calls such a run a pass.
6. **Sample.** The engine picks the next token of each user from the result. A greedy choice is made on the GPU, so the full list of scores does not have to be copied to main memory.
7. **Stream.** The text goes back through the channel. The connection thread writes it as server-sent events, or collects it for one JSON reply.

One thread, `tandem-cuda-engine`, owns the model, the KV cache and the CUDA context. It loads the model and runs every pass. The GPU state needs no lock, because no other thread can reach it.

The connection thread looks every 50 ms whether the client is still there. If the client has left, TANDEM cancels the request and frees its cache blocks.

### What goes into one pass

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/one-pass-dark.svg">
  <img src="images/one-pass-light.svg" alt="Diagram. While someone is receiving an answer, next tokens, drafted tokens and new prompts take up to 256 rows in a pass. When nobody is, a pass holds up to 640 prompt tokens." width="880">
</picture>

A row is one token of one user at one position. A pass holds at most 640 rows, 32 users and 32 rows that produce an output.

- Every user who is receiving an answer gets a row first.
- New prompts share the rest, first come, first served. A pass has up to 256 rows while someone is receiving an answer, and up to 640 when nobody is. A long prompt therefore stops the other answers only briefly.
- [Drafted tokens](#drafting) take rows from the prompts when the pass is full, but at most half of the prompt rows. Each needs one of the 32 output rows. Next tokens and prompts that end in this pass use these rows too. Drafts therefore get shorter as more users are active, and stop at 32 users.

If a pass fails, the requests in that pass get an error and the server goes on. If the GPU itself is lost, every client gets an error and the server ends.

## How a pass runs

**Rows from any user.** The kernels take a list of rows. Each row carries its token, its position and the number of its user. A table in GPU memory maps each user's positions to cache blocks. One pass can therefore mix a long prompt of one user with single tokens of others.

**Repacked weights.** Matrices in the Q4_K, Q5_0, Q6_K and Q8_0 formats are rearranged on the GPU while the model loads. The kernels can then read them in large steps. TANDEM stacks the query, key and value matrices when their formats match, and also the two input matrices of the feed-forward part. One launch then does the work of several.

**Recorded graphs.** A pass launches hundreds of kernels, and each launch costs CPU time on Windows. TANDEM records the launches of a pass once as a CUDA graph and replays the graph later. Tokens and positions are read from fixed addresses, so a replay works with new values.

- For a model that is whole on the GPU, the graphs for one row are recorded when the model loads.
- Graphs for larger passes are recorded when a new shape first appears. The shape consists of the number of rows, output rows, row groups and users with an output, and of whether the contexts are longer than 256 tokens. The number of users is rounded up to a power of two.
- The 16 most recently used shapes are kept. Each takes 1 to 3 MiB of GPU memory.

**When a pass is not replayed.** A pass with a new shape, or one whose graph was dropped, is recorded first and then launched. A pass that copies layers to the GPU launches its kernels one by one. A split model replays the GPU layers and the output stage as two graphs, with the CPU layers between them.

## The KV cache

The KV cache holds what the model computed for earlier tokens. It is cut into blocks of 16 tokens. All users share one pool, and `--ctx` sets the size of the whole pool.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/shared-blocks-dark.svg">
  <img src="images/shared-blocks-light.svg" alt="Diagram. Two prompts start with the same 48 tokens. The KV cache holds those three blocks once, and each user adds blocks of their own." width="880">
</picture>

**Prefix sharing.** Each full block gets a hash of its tokens and of the block before it. A new request looks for its prompt block by block and reuses what it finds. The tokens are compared as well, so two prompts with the same hash are not mixed up. Several users can share a block. Finished answers stay in the cache too, so a follow-up question can reuse them.

**Reading a shared prompt once.** When another request is still reading the same start of 64 tokens or more, the new one waits for those blocks instead of reading them again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/shared-reading-dark.svg">
  <img src="images/shared-reading-light.svg" alt="Diagram over time for four users who send the same long text. Version 0.1.0 reads the text four times, one user after another, and the last answer starts after 3.2 seconds. Version 0.2.0 reads it once while the others wait. Then each user's own question is read, and all answers start after 1.2 seconds." width="880">
</picture>

**A cache that grows.** TANDEM reserves the addresses of the whole cache when it starts, and memory for the first 4,096 tokens. The rest gets memory in pieces of 2 MiB when requests need it. Until then other programs can use it. If the driver refuses more memory, the requests share the blocks that exist, and TANDEM tries again at most once a second.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/growing-cache-dark.svg">
  <img src="images/growing-cache-light.svg" alt="Diagram of GPU memory with Qwen3-8B. At the start only the first 4,096 tokens of the KV cache have memory and 1.4 GiB stay free. The cache grows with the chats until it is full at about 25,000 tokens." width="880">
</picture>

**A context that does not fit.** If the whole context does not fit beside the model on the GPU, TANDEM shortens the context to what fits, down to half of `--ctx`. A layer on the CPU would slow down every token, and most chats never use the whole context. `--full-context` keeps the context and moves layers to the CPU instead.

**Formats.** `fp16` stores 16-bit numbers. `q8_0` stores 8-bit numbers and is less exact. Before rounding to 8 bits, TANDEM rotates the keys and queries of each head with a Hadamard matrix. This spreads large single values over many others, so rounding loses less. The rotation does not change the attention scores. With `auto`, TANDEM uses 16 bits and changes to 8 bits only when that puts more layers on the GPU or, for a shortened context, keeps more of it. The KV cache of the CPU layers always uses 16 bits.

**When the cache is full.** Blocks that no user needs are dropped first, the least recently used ones before the others. If that is not enough, one request stops and its tokens are computed again later. Its client waits and gets no error. A request that holds more than half of the cache stops first, otherwise the one that was admitted last. While others are active, a new request starts only when its prompt and the next 1024 tokens fit, so this is rare.

**Taking turns.** When a request waits for room and another one holds more than half of the cache, the large one pauses if the waiting one can then start. Before that it writes at least 128 new tokens, or 512 when the waiting one is large too, and at least one for each cache block it would lose. So reading its text again costs less time than the turn gave. It goes to the back of the queue and continues later with the same text.

## Drafting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/drafting-dark.svg">
  <img src="images/drafting-light.svg" alt="Diagram. A drafter proposes seven tokens, the model checks all of them in one pass, keeps the six right ones and adds one of its own." width="880">
</picture>

Checking several tokens in one pass costs less than running one pass for each. TANDEM drafts the next tokens and lets the model check them.

**Two sources of drafts.**

- *The chat.* `src/speculative.rs` looks for an earlier place where the last token also appeared, and proposes what came after it. Longer matches go first. It helps when an answer repeats text, as in edits and quotes.
- *A drafter.* `--draft-model` loads a DFlash2 model that was trained for one main model. It proposes a block of tokens in one pass. If the end of the block matches earlier text, a copy of that text can extend it.

**Several users.** One pass of the drafter serves up to four users, and up to eight users share two passes. The draft of a user is the same as in a pass of their own. The output rows of the next pass then go to the drafts with the best expected gain. A user whose text repeats keeps the copy from the chat if it is the surer draft. `src/speculative/together.rs` makes these choices.

**How many tokens are sent.** Drafts from the chat have 1, 3, 7 or 15 tokens. With a drafter and a single user, a copy can have 23. The engine tracks how often drafted tokens were right. With a drafter it also measures what passes cost. Without one it uses fixed estimates. It picks the length with the best expected gain, or drafts nothing. The drafter needs the whole main model on the GPU.

**Why the answer stays the same.** The engine samples every checked row with the settings of the request, as if the earlier drafted tokens had already been accepted. It keeps drafted tokens while they equal the sampled ones. At the first difference it keeps the sampled token and removes the rest from the cache. This also holds for sampled requests with a fixed seed, and for structured output.

There is one exception. Passes with different numbers of rows can use different kernels, and these round differently. When two tokens have almost the same score, the choice can change. This can also happen when other users share the pass.

## Models that do not fit

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/split-model-dark.svg">
  <img src="images/split-model-light.svg" alt="Diagram. For long prompts the layers kept in main memory are copied to the GPU one after another, each while the one before it is computed. For single tokens the CPU computes those layers itself." width="880">
</picture>

**Split by layer.** `src/memory/tiered.rs` puts as many layers on the GPU as the budget allows, starting with the first. The rest go to main memory. The CPU layers run after the GPU layers, and the result returns to the GPU for the output stage.

**The token table can stay in main memory.** This table turns each token into the input of the first layer. For Qwen3-8B it takes 334 MiB. TANDEM keeps it in main memory only when that puts more layers on the GPU. The CPU then looks up the tokens of each pass and copies the rows to the GPU. The answers stay the same. A model that also uses this table for its output keeps it on the GPU.

**Long prompts run on the GPU.** When a pass has 48 rows or more, TANDEM copies the weights of the CPU layers to the GPU and computes there. Two slots take turns, so one layer is copied while another is computed. Later layers overwrite earlier ones. With fewer rows, the CPU computes those layers. What counts is the number of rows in one pass, not the length of the prompt. If the slots do not fit in GPU memory, the CPU computes its layers for every pass.

**CPU kernels.** `src/cpu` picks the best level the processor offers: AVX-512 (F, BW, VL and VNNI), then AVX2 with FMA and F16C, then plain Rust. For passes with two or more rows the AVX-512 kernel reads the 4-bit weights as they are packed, without unpacking them for each row. The thread pool uses half of the logical processors, at most 16.

## Reading ahead

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/reading-ahead-dark.svg">
  <img src="images/reading-ahead-light.svg" alt="Timeline. After an answer ends, TANDEM reads it again in the form the next question will contain, so only the new text is left when the question arrives." width="880">
</picture>

The chat formats of Qwen3 and MiniCPM5 remove the model's thinking from earlier answers. The cached answer then does not match the next prompt. When nobody is waiting, TANDEM writes the finished answer in the form the next prompt will contain and reads it into free cache blocks. The next question then has less left to compute.

The engine keeps up to 8 finished chats for this and starts with the newest. The passes have at most 128 rows, so a new request waits for one short pass at most. TANDEM does not read ahead for split models or raw `prompt` requests.

## Memory rules

| Rule | Value |
|---|---|
| Free GPU memory left for Windows and other programs | 512 MiB, or `--vram-reserve-mib` |
| Upper limit for the model in GPU memory | `--vram-limit-mib`, or none |
| Pinned main memory used for loading | at most 128 MiB |
| Main memory that must stay free when layers or the token table go there | 1 GiB, plus 256 MiB for the program |

The engine reads the free memory when it loads the model. The weights and the working buffers of the main model live in one GPU allocation, the arena in `src/memory/vram_arena.rs`. The KV cache has its own range of addresses in `src/memory/growing_kv.rs`. It takes GPU memory in pieces of 2 MiB when requests need it, and the addresses never move. If the CPU layers do not fit under the main memory rule, loading stops with an error. Windows would otherwise move weights to the page file.

## Saved prompts on disk

With `--prefix-cache-dir`, `tandem serve` writes cache blocks to disk and can load them after a restart.

- A file holds up to 64 blocks and about 16 MiB. It has a checksum and the tokens of its blocks. Both are checked before use.
- The files belong to one model file, one build of TANDEM, one cache format and one layer split. If any of these changes, TANDEM does not use the old files.
- A prompt is loaded when that saves at least 8 blocks, which is 128 tokens.
- `--prefix-cache-mib` limits the size. TANDEM deletes the least recently used files first, and at the next start files that were not used for 30 days.
- One server can use a folder at a time. Only the current Windows user can read the files. TANDEM does not save on drives without file permissions.
- With a drafter, a file also holds the drafter's cache of the same tokens, which makes it about a quarter larger with a q8_0 cache. A server loads only files saved with the same drafter file, or without a drafter if it has none. At the start it says how many files of the same model and build it does not use because they were made with another drafter, cache format or layer split. A drafter can change the cache format, because it leaves less room for the cache.

The files contain your prompts as token numbers, without encryption. Protect the folder as you would protect the text.

## Structured output and tools

`src/grammar` compiles a JSON schema into a grammar. For each step it works out which tokens can continue a valid answer, and the sampler chooses only among those. Tool calls use the same method: the call format and the argument schema form one grammar.

A schema in `response_format`, and a tool marked `strict`, must be followed exactly. If the grammar cannot do that, TANDEM refuses the request and names the keyword. It follows other tools loosely, and the reply header `X-Tandem-Schema-Relaxed` says what was loosened. The work per step is limited, so a costly schema fails its own request and does not delay the others.

## Source files

| Folder or file | What it contains |
|---|---|
| `src/main.rs` | Command line, start of the server |
| `src/server` | HTTP, request checks, chat formats, tools, the engine loop, reading ahead |
| `src/server/agents` | The Responses and Messages APIs |
| `src/scheduler` | Admission, batching, preemption |
| `src/model` | Model settings, loading, the split between GPU and CPU, the pass, copying of layers to the GPU |
| `src/model/dflash` | The DFlash2 drafter |
| `src/ops` | One Rust wrapper for each group of GPU kernels |
| `kernels` | The CUDA kernels |
| `src/cuda` | Driver functions, contexts, buffers, streams, recorded graphs, the kernel compiler |
| `src/cpu` | Matrix kernels for the CPU and the thread pool |
| `src/kv_cache.rs` | Cache blocks, prefix sharing, eviction |
| `src/memory` | Memory budgets, the GPU arena, the growing KV cache, pinned memory, the layer split |
| `src/speculative`, `src/speculative.rs` | Drafts copied from the chat, choice of the draft length |
| `src/sampler.rs` | Temperature, top-k, top-p, repeat penalty |
| `src/grammar` | JSON schemas and the tokens they allow |
| `src/prefix_store` | Saved prompts on disk |
| `src/tokenizer`, `src/gguf.rs`, `src/json.rs` | Tokens, model files, JSON |
| `src/io` | Parallel file reads |
| `src/bench_hw.rs` | Hardware benchmarks |

`build.rs` compiles the kernels to PTX with NVRTC and puts the result inside the program. The NVIDIA driver translates the PTX for the GPU when the program starts.

## Unsafe code and ownership

Rust cannot check calls into the NVIDIA driver, so these calls are `unsafe`. Most sit behind small types in `src/cuda`.

- `CudaDriverApi` loads `nvcuda.dll` at run time and holds its functions.
- `CudaContext`, `DeviceBuffer`, `PinnedHostBuffer`, `CudaStream`, `CudaEvent`, `CudaModule` and `CapturedGraph` each own one driver object or share it by reference count. `Drop` frees it.
- Each of them keeps the context alive through an `Rc`, so the context is destroyed last. The types cannot move to another thread.
- Pinned memory and modules wait for running work before they are freed.
- Launching a kernel or a graph stays `unsafe`. The caller must keep the buffers alive until the stream has finished, and the comments marked `SAFETY` give the reason why that holds.
- Some driver errors make the context unusable. `src/cuda/failure.rs` keeps the first one, and the server then ends with that message.

There is also `unsafe` code for CPU vector instructions, which run only after a check of the processor, and for Windows calls.

## Tests

| Kind | Where | Needs |
|---|---|---|
| Unit tests | inside `src` | Most need nothing. Those in `src/cuda` and `src/memory`, and a few others, need the GPU. The vocabulary test in `src/grammar` needs a model file |
| Scheduler, cache and HTTP | `serve_loop`, `serving_stress`, `server_api`, `agent_endpoints`, `kv_truncate` | Nothing. They use a fake engine or no engine |
| CPU kernels | `cpu_batched_gemm`, `cpu_quantize` | Nothing |
| Chat formats and reading ahead | `chat_template`, `next_turn` | Model files, no GPU |
| GPU kernels against CPU references | `attention_ops`, `batched_ops`, `fused_heads` | The GPU |
| GPU memory that grows | `growing_kv` | The GPU and model files |
| GPU kernels against PyTorch | `numerical_ops` | The GPU, and reference files from `scripts/gen_torch_refs.py` |
| Whole engine | `batched_engine`, `cpu_gpu_parity`, `e2e_parity`, `draft_model`, `shared_draft`, `speculative_parity`, `prompt_store`, `serve_e2e_gpu`, `vram_limit`, `token_table`, `greedy_token`, `gguf_tokenizer_parity`, `wide_rows_faults` | The GPU and model files |
| Timing runs, marked `#[ignore]` | `cpu_gemm_bench`, `speculative_cost`, parts of others | An idle machine. Most need the GPU and model files |

The tests look for models in the `models` folder. If a file is missing, the test fails. Set `TANDEM_SKIP_MISSING_MODELS=1` to skip the engine tests that support it, including `serve_e2e_gpu`. `chat_template`, `next_turn`, `prompt_store` and the vocabulary test still fail without models.

---

More: [Getting started](GETTING_STARTED.md) · [Benchmarks](BENCHMARKS.md) · [All pages](README.md)
