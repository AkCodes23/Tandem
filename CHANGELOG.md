# Changelog

TANDEM is in development. Until 1.0, any version may change options and file formats.

## v0.2.1

Released on 25 December 2026. The [release notes](docs/releases/0.2.1.md) list the changes, verification, and clock-gated benchmark results.

### Faster

- **Shared drafter passes.** `src/speculative/together.rs` runs one drafter pass for up to four users, and two shared passes for five to eight users. A user with a nearly sure copy from the chat keeps that copy.
- **Prompt-chunk draft room.** `src/scheduler/batcher/draft_room.rs` reserves draft rows inside the prompt chunk, at most half of it, so drafts do not expand a pass beyond its normal size.
- **Dynamic CPU row claiming.** `src/cpu/thread_pool.rs` replaces static row partitions with atomic chunk claiming and replaces unbounded caller spin waiting with a short spin followed by a condvar wait.
- **Register-cached RMSNorm.** `kernels/fused_ops.cu` caches rows and preloads weights before barriers for `cols <= 4096` with identical FP32 reduction order.
- **Multi-SM parallel greedy argmax.** `kernels/ops.cu` and `src/ops/gpu.rs` split large-vocabulary greedy token selection (`rows <= 64`, `cols >= 16,384`) across SMs using `parts = 32` for `rows <= 32` and `16` for `33..=64` inside the same fixed `8 KiB` partials buffer.
- **Restored `multiply_gated` warp exit.** `kernels/packed.cu` and `src/ops/packed.rs` restore warp early-exit with a `gates % LAUNCH_WARPS == 0` guard in `can_gate()`, returning `packed_q4_k_gated` spills to `32/32/32` bytes.
- **Power-of-two `BlockConv`.** `kernels/dflash.cu` and `src/ops/dflash.rs` add `dflash_conv_acts_pow2` and `dflash_conv_add_pow2`, removing runtime `%` and `/`.
- **Zero-alloc unused-copy buffer.** `src/speculative/choice.rs` reuses one `Vec<u32>` buffer instead of cloning candidate tokens per round.
- **Smaller gated FFN scratch.** `src/model/scratch.rs` and `src/model/mod.rs` reclaim `22.90 MiB` arena VRAM on Qwen3-8B plus DFlash2 and `35.20 MiB` on Qwen2.5-3B with a runtime bounds guard before unfused `multiply_stack`.
- **Coalesced SSE streaming.** `src/server/response.rs` combines `format.start()` with the first streamed delta and reuses one connection buffer.

### New

- **Drafter KV persistence.** `prefix_store` saves and restores draft model KV state alongside the main model and reports saved prompt files that cannot be used or restored.
- **Benchmark GPU clock sampling.** `scripts/bench_serving.py` streams one persistent `nvidia-smi -lms 250` process when present, reports `clock_valid` based on a 2.0% slow-sample threshold, and includes `gpu_clocks` in `BENCH_JSON`.
- **Linux CI workflow.** `.github/workflows/ci.yml` runs non-GPU unit tests, non-GPU integration tests, `scripts/test_bench_serving.py`, and version checks on Ubuntu.

### Fixed

- **Cut tool call recovery.** TANDEM now passes unfinished tool call arguments from chat history as a JSON string and treats empty arguments as an empty object instead of failing later turns with HTTP 400.
- **4-user draft logits sizing.** `src/model/mod.rs` now sizes `draft_logits_bytes` for all `4` DFlash2 users instead of `1`.
- **Kernel and memory safety.** Propagates NaN/Inf across CUDA kernels, makes Q4_K rounding explicit, rolls back partial-OOM KV allocations, enforces Windows pagefile commit limits, and reports per-context CUDA failures.
- **Grammar and server hardening.** Supports `oneOf` JSON schemas, escapes `additionalProperties` keys, keeps deferred-grammar prefix commits safe, adds 32 MiB HTTP body limits and chunked transfer handling, and tracks counters lock-free in `/health`.
- **Serving benchmark error reporting.** `scripts/bench_serving.py` includes `deadline_expired` in `ALL_STATUSES` so `print_errors` does not raise `KeyError`.
- **Test skip guard.** `tests/serve_e2e_gpu.rs` skips cleanly when `TANDEM_SKIP_MISSING_MODELS=1` and the model file is absent.
- **Release packager checks.** `scripts/package_release.ps1` reads the version from `Cargo.toml`, checks that `README.md`, `docs/README.md`, and `CHANGELOG.md` match, and rejects dirty trees unless `-AllowDirty` is set.
- **Dead-code warnings.** Removed unused `NgramSpeculator::continued` and `CpuPass::max_rows` for a zero-warning release build.

## v0.2.0

Released on 24 December 2026. The [release notes](docs/releases/0.2.0.md) have the results and explain the changes.

### Faster

- **Long contexts.** An 8B model stays whole on the GPU when you ask for 32,768 tokens. TANDEM shortens the context to what fits, about 25,000 tokens on the test laptop, and says so when it starts.
- **Shared prompts.** When several users send the same long text at once, it is read once.
- **Two users with drafting.** The second user now gets drafts as often as the first.
- **Drafts from the chat** start after one matching token. Before, two had to match.
- **Split models.** The CPU layers take less time when several users are active.

### New

- **`/v1/responses` and `/v1/messages`.** Agents that use the OpenAI Responses API or the Anthropic Messages API can connect. `/v1/messages/count_tokens` counts tokens.
- **Stop texts.** `stop` now works, and `n` above 1 is refused. Before, both were ignored.
- **A KV cache that grows.** It takes GPU memory when chats need it. With Qwen3-8B and a large context, about 1.4 GiB stay free during short chats.
- **Fair turns.** A request that holds more than half of the KV cache pauses when a waiting one can then start.
- **Room for the answer.** TANDEM ends the thinking of a model in time to leave tokens for the answer.
- **`/health`** says `slow` when the GPU works much slower than usual.

### Fixed

- **Empty answers.** Qwen3-8B often used the whole limit for thinking and gave no answer. In a test of 30 short questions without a limit, 0.1.0 answered 4 and 0.2.0 answers all 30.
- After the laptop had slept, an idle server could refuse requests because it expected them to take too long.
- A client that went silent in the middle of a request kept its connection for up to 15 seconds. It now gets status 408 after 5.
- The check of `Host` and `Origin` accepted malformed values that only start like your own computer's name, such as `localhost:80@example.com`. Browsers do not send such values, so no attack from a web page is known. The check is now exact.
- `curl` and .NET programs no longer wait before they send a large request.
- Letters with separate accents gave the wrong tokens for the Qwen models.
- The 8-bit KV cache is more exact, and now as close to the reference as llama.cpp's.

### Changed

- A plain chat without `max_tokens` can have an answer of 1,024 tokens. It was 256. With `enable_thinking` set to true it is 3,072.
- Models that can think do so only when the limit is at least 3,072 tokens, or when the request asks for it.
- `--ctx` may be shortened. `--full-context` or `--gpu-layers` keeps it.
- Prompts saved by 0.1.0 are not used. TANDEM reads them again once.

## v0.1.0

Released on 23 December 2026. This is the first public version. The [release notes](docs/releases/0.1.0.md) have its results.

- **Engine.** One program for GGUF models of the `llama`, `qwen2` and `qwen3` families, in Rust and CUDA without external crates.
- **Many users.** Requests join and leave a running batch. Prompts that start the same way share that part of the KV cache. Requests wait in a queue when the cache is full.
- **Drafting.** Drafts are copied from the chat or come from a trained DFlash2 drafter. This works at every temperature.
- **Split models.** The CPU computes the layers that do not fit on the GPU. For long prompts these layers are copied to the GPU. The token table moves to main memory when that puts more layers on the GPU.
- **Reading ahead.** After an answer TANDEM prepares the KV cache for the next question while nobody is waiting.
- **Server.** OpenAI chat API with streaming, tool calls, JSON schemas and an optional key. Prompts can be saved to disk.
- **Limits.** Tested on one laptop with an RTX 5050. See [Limits](README.md#limits).
