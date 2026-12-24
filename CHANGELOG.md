# Changelog

TANDEM is in development. Until 1.0, any version may change options and file formats.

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
