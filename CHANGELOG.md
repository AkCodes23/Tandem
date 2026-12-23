# Changelog

TANDEM is in development. Until 1.0, any version may change options and file formats.

## v0.1.0

In development since December 2026. This is the first public version.

- **Engine.** One program for GGUF models of the `llama`, `qwen2` and `qwen3` families, in Rust and CUDA without external crates.
- **Many users.** Requests join and leave a running batch. Prompts that start the same way share that part of the KV cache. Requests wait in a queue when the cache is full.
- **Drafting.** Drafts are copied from the chat or come from a trained DFlash2 drafter. This works at every temperature.
- **Split models.** The CPU computes the layers that do not fit on the GPU. For long prompts these layers are copied to the GPU. The token table moves to main memory when that puts more layers on the GPU.
- **Reading ahead.** After an answer TANDEM prepares the KV cache for the next question while nobody is waiting.
- **Server.** OpenAI chat API with streaming, tool calls, JSON schemas and an optional key. Prompts can be saved to disk.
- **Limits.** Tested on one laptop with an RTX 5050. See [Limits](README.md#limits).
