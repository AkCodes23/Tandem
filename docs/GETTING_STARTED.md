# Getting started

This page explains how to build, run and call TANDEM `v0.2.1`. [ARCHITECTURE.md](ARCHITECTURE.md) explains how it works, and [BENCHMARKS.md](BENCHMARKS.md) has the measurements.

[Requirements](#requirements) · [Build](#build) · [Models](#models) · [Run and serve](#run-and-serve) · [Options](#options) · [HTTP API](#http-api) · [Benchmarks](#benchmarks) · [Troubleshooting](#troubleshooting)

## Requirements

| Need | Detail |
|---|---|
| Windows 11 | The program calls Windows functions directly and does not run on Linux or macOS |
| NVIDIA RTX 50 graphics card (GPU) | The kernels are compiled for `compute_120`. Only an RTX 5050 Laptop was tested |
| A 64-bit x86 processor (CPU) | TANDEM uses AVX-512 or AVX2 if the CPU has them, and plain Rust code if not. This matters mostly when layers run on the CPU |
| Rust 1.93 or newer | TANDEM was built with 1.94.1 |
| Visual Studio C++ Build Tools, Windows SDK 10.0.26100 | Rust needs their linker and libraries |
| NVIDIA driver and CUDA toolkit 13.0 | The build, `tandem info` and `tandem bench-hw` need the toolkit. `run` and `serve` need only the driver |

## Build

```powershell
git clone https://github.com/AkCodes23/Tandem
cd Tandem
powershell -ExecutionPolicy Bypass -File .\scripts\check_env.ps1
cargo build --release
.\target\release\tandem.exe info
.\target\release\tandem.exe smoke
```

- `check_env.ps1` checks Rust, the SDK, the driver, NVRTC and free disk space. It does not check the version of Rust or the C++ Build Tools. `compute-sanitizer` and `ncu` are optional.
- `tandem info` prints the GPU and its free memory.
- `tandem smoke` runs one small kernel and checks the result.

If the toolkit is not in its default folder, set `CUDA_PATH`. The build looks in `%CUDA_PATH%\bin\x64` first.

## Models

TANDEM reads GGUF files with the architecture `llama`, `qwen2` or `qwen3`. These files were tested:

| Model | Size | Tool calls |
|---|---|---|
| Qwen3-8B Q4_K_M | 5.0 GB | Yes |
| Qwen2.5-3B Instruct Q4_K_M | 2.1 GB | Yes |
| MiniCPM5-2B Q4_K_M | 1.6 GB | No |
| Qwen2.5-0.5B Instruct Q4_K_M | 0.5 GB | Yes |

TANDEM refuses files with RoPE scaling, or with head sizes or scale factors it does not support, and names the setting. It does not support mixture-of-experts models or images. `tandem inspect <model.gguf>` shows what a file contains without loading it.

These commands download Qwen3-8B and its drafter. A drafter is a small model that proposes the next tokens, which the large model then checks. This one is 0.7 GB.

```powershell
curl.exe -L --create-dirs -o models\qwen3-8b\Qwen3-8B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
curl.exe -L --create-dirs -o models\qwen3-8b-dflash2\qwen3-8b-dflash2-Q4_K_M.gguf https://huggingface.co/oneiron-dev/Qwen3-8B-DFlash2-GGUF/resolve/main/qwen3-8b-dflash2-Q4_K_M.gguf
```

## Run and serve

`run` continues one text as it is, without a chat format. The text goes to standard output and one line with timings to standard error:

```powershell
.\target\release\tandem.exe run --model .\models\qwen3-8b\Qwen3-8B-Q4_K_M.gguf --draft-model .\models\qwen3-8b-dflash2\qwen3-8b-dflash2-Q4_K_M.gguf --ctx 8192 --prompt "The three longest rivers in the world are" --max-tokens 60
```

`serve` starts the HTTP API. It is ready when it prints a line that starts with `[tandem] serving model=`:

```powershell
.\target\release\tandem.exe serve --model .\models\qwen3-8b\Qwen3-8B-Q4_K_M.gguf --draft-model .\models\qwen3-8b-dflash2\qwen3-8b-dflash2-Q4_K_M.gguf --ctx 8192 --port 8080
```

## Options

Write an option and its value as two words: `--ctx 8192`, not `--ctx=8192`.

| Option | Default for `run` | Default for `serve` | Meaning |
|---|---|---|---|
| `--model FILE` | required | required | The GGUF file |
| `--ctx N` | 2048 | 2048 | Context in tokens, above 0. TANDEM cuts it to the model's own limit. In `serve`, all users share it. If a context does not fit beside the whole model on the GPU, TANDEM shortens it to what fits, down to half of N, and says so when it starts. Qwen3-8B with the 8-bit KV cache keeps about 25,000 tokens if about 7,000 MiB of GPU memory are free. With its drafter this was tested up to 12,288 |
| `--full-context` | off | off | Keeps all of `--ctx` and runs layers on the CPU if they do not fit. `--gpu-layers` does the same |
| `--kv-dtype T` | `auto` | `auto` | Format of the KV cache: `auto`, `fp16` or `q8_0`. `auto` picks `q8_0` only when that puts more layers on the GPU |
| `--gpu-layers N` | as many as fit | as many as fit | Layers on the GPU, at most the number the model has |
| `--vram-limit-mib N` | no limit | no limit | Most GPU memory the model may use, above 0 |
| `--vram-reserve-mib N` | 512 | 512 | GPU memory to leave free for Windows and other programs, at least 64 |
| `--l2-window-mib N` | 0 (off) | 0 (off) | Asks the GPU to keep this much of the working memory in its L2 cache |
| `--draft-model FILE` | none | none | A DFlash2 drafter made for the main model, which must fit on the GPU |
| `--no-draft` | off | off | Turns all drafting off. Not together with `--draft-model` |
| `--device N` | 0 | 0 | Number of the GPU |

These options exist only for `run`:

| Option | Default | Meaning |
|---|---|---|
| `--prompt TEXT` | required | The text to continue |
| `--max-tokens N` | 32 | Longest answer in tokens, above 0 |
| `--temp F` | 0.0 | Temperature, 0 or more. At 0 TANDEM always takes the most likely token |
| `--top-k N` | 40 | Samples from the N most likely tokens. 0 turns this off |
| `--top-p F` | 0.95 | Samples from the most likely tokens that together reach this probability. Above 0 and at most 1 |
| `--repeat-penalty F` | 1.0 | Makes tokens that already appeared less likely. Above 0. 1.0 has no effect |
| `--seed N` | a fixed number | Seed for sampling |
| `--json` | off | Prints the result as JSON |

These options exist only for `serve`:

| Option | Default | Meaning |
|---|---|---|
| `--host ADDRESS` | `127.0.0.1` | Address to listen on. See the safety section |
| `--port N` | 8080 | Port |
| `--max-batch N` | 8 | Users served at the same time, above 0. Values over 32 count as 32 |
| `--deadline-ms N` | 600000 | Time limit of a request in milliseconds, above 0. A request can set its own |
| `--api-key KEY` | none | Requires this key. Without the option, TANDEM reads `TANDEM_API_KEY` |
| `--prefix-cache-dir DIR` | off | Saves prompts to this folder and loads them after a restart. They contain your text without encryption. A prompt saved with a `--draft-model` loads only with the same one |
| `--prefix-cache-mib N` | 4096 | Size limit of that folder, above 0 |

## HTTP API

- `POST /v1/chat/completions` answers a chat, or continues a raw `prompt`.
- `POST /v1/responses` is the OpenAI Responses API, for agents that use it. See [Agents](#agents).
- `POST /v1/messages` is the Anthropic Messages API, and `POST /v1/messages/count_tokens` counts the tokens of such a request.
- `GET /v1/models` names the loaded model.
- `GET /health` shows the state and counters. It needs no key. If a key is set, clients without it see only the state. The state is `ok`, or `slow` when passes take at least 3 times as long as usual. `slowdown` is the exact factor.

These are the fields of `/v1/chat/completions`:

| Request field | Default | Notes |
|---|---|---|
| `messages` or `prompt` | one is required | Roles `system`, `developer`, `user`, `assistant`, `tool`. Text only |
| `max_completion_tokens`, `max_tokens` | 1024 | The first wins. 3072 with `enable_thinking` set to true. A higher limit than the context has room for is lowered to that room |
| `temperature` | 0 | 0 to 2 |
| `top_p`, `top_k` | 1, 0 | `top_p` above 0 and at most 1. `top_k` 0 is off |
| `seed` | random | Whole number below 2^53 |
| `stream` | false | Server-sent events |
| `deadline_ms` | `--deadline-ms` | At most 600000, or `--deadline-ms` if that is higher |
| `response_format` | text | `text`, `json_object` or `json_schema` |
| `tools`, `tool_choice`, `parallel_tool_calls` | none, `auto`, true | Function tools, for Qwen2.5 and Qwen3 only, at most 256 |
| `chat_template_kwargs` | none | Only `enable_thinking`. Without it, a model that can think does so when the limit is at least 3072 tokens. TANDEM ends the thinking when 512 tokens are left for the answer, or a quarter of a limit under 2048 |
| `stop` | none | One text or up to 16. The answer ends before the first of them |
| `n` | 1 | Any other number is refused |
| `model` | `default` | Not checked, only repeated in the reply |

- **Fields without effect.** TANDEM ignores fields it does not know and gives no error. These include `logprobs`, `min_p`, `frequency_penalty`, `presence_penalty` and `stream_options`.
- **Streaming.** Each event is a `chat.completion.chunk`. The last one has the finish reason and `usage`, and `data: [DONE]` follows it. An error before the first token comes as a normal HTTP error. A later error comes as an event with an `error` object.
- **Finish reasons.** `stop`, `length`, `tool_calls`, or `deadline` when the time limit cut the answer.
- **Stop texts and tools.** With `stop`, the arguments of a tool call are held back and sent together when they are complete.
- **Schemas.** TANDEM supports `oneOf` schemas and refuses a schema in `response_format`, or in a tool with `strict: true`, that it cannot follow exactly. Unsupported keywords include `pattern`, `format` and number ranges on type `number`. TANDEM follows other tools loosely, and the header `X-Tandem-Schema-Relaxed` says what changed.

| Status | Code | Reason |
|---|---|---|
| 400 | `invalid_payload`, `invalid_request`, `invalid_utf8`, `bad_request` | The request is wrong |
| 400 | `context_length_exceeded` | The prompt leaves no room for an answer in the context |
| 401 | `invalid_api_key` | The key is missing or wrong |
| 403 | `forbidden_origin` | The request came from another web site or used an unexpected host name |
| 404, 405 | `not_found`, `method_not_allowed` | Wrong path or method |
| 408, 413, 431 | `bad_request` | The client was silent for 5 seconds or needed too long (5 seconds for the headers, 15 for the whole request), the body is over 32 MiB, or the headers are over 16 KiB |
| 429 | `rate_limit_exceeded` | Queue full, or the request would miss its time limit. See `Retry-After` |
| 500 | `generation_failed` | The engine failed while it computed the answer |
| 503 | `connection_limit`, `engine_unavailable` | Too many connections, or the engine has stopped |

### Agents

`/v1/responses` and `/v1/messages` read text, function tools and tool results. Both can stream. Three agent programs were tried once each with Qwen3-8B and `--ctx 32768`:

| Program | Address to set | What it did |
|---|---|---|
| Claude Code 2.1 | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` | Read a file, fixed a bug in it and answered, in 10 seconds. It ran with `--bare` and two tools, which keeps its prompt short |
| OpenCode | A provider of the kind `@ai-sdk/openai-compatible` with `http://127.0.0.1:8080/v1` | The same task in 15 seconds. It uses `/v1/chat/completions` |
| Codex 0.180 | A model provider with `base_url = "http://127.0.0.1:8080/v1"` and `wire_api = "responses"` | Answered a question. Its tools were not tried |

These were small tasks. An 8B model makes more mistakes in long ones.

| | `/v1/responses` | `/v1/messages` |
|---|---|---|
| Longest answer | `max_output_tokens`, or 8192 | `max_tokens`, or 1024 |
| Thinking | Off with `reasoning.effort` set to `none`, otherwise as in a chat | Only with `thinking.type` set to `enabled` or `adaptive` |
| Stop texts | `stop` | `stop_sequences` |
| JSON schema | `text.format` | `output_config.format` |
| Tools | `function`, and groups of them in a `namespace` | Tools with an `input_schema` |
| Refused | `previous_response_id`, `conversation`, `background`, `custom` tools | `mcp_servers`, `container`, tools that the server would run |

- **Nothing is stored.** Each request must carry the whole chat.
- **Web search** tools are left out, because the server cannot search.
- **Images and files** are refused with status 400.
- **Key.** Clients can also send it as `x-api-key: KEY`.

An agent sends long prompts with many tools, so start the server with a large context. If no key is set, any text works as the key.

### Safety

With the default host, only programs on your own computer can connect. With an address that other machines can reach, for example `0.0.0.0`, TANDEM does not start without an API key. Clients send the key as `Authorization: Bearer KEY` or `x-api-key: KEY`. `TANDEM_API_KEY` is safer than `--api-key`, because other programs can read a command line.

The server has no TLS, so the key and all text cross the network unencrypted. Use a trusted network or an encrypted tunnel, such as a VPN.

### Examples

In Python, with the `openai` package:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
messages = [{"role": "user", "content": "Name three rivers."}]
stream = client.chat.completions.create(model="default", messages=messages, max_tokens=400, stream=True)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

In PowerShell:

```powershell
$url = "http://127.0.0.1:8080/v1/chat/completions"
$body = '{"messages":[{"role":"user","content":"Name three rivers."}],"max_tokens":400}'
$reply = Invoke-RestMethod $url -Method Post -ContentType "application/json; charset=utf-8" -Body $body
$reply.choices[0].message.content
```

## Benchmarks

- `tandem bench-hw` measures GPU memory, L2 cache, PCIe, kernel launches, main memory and the drive. `--runs` is 7 by default. The drive test writes 256 MiB to `.cache` in the current folder and removes it. `--skip-nvme` leaves this test out.
- `tandem bench-graph` measures the replay of a recorded graph. `--iters` is 1000 by default.
- Both commands accept `--json` and `--device`.
- `python scripts/bench_serving.py --url http://127.0.0.1:8080/v1/chat/completions` tests a running server with many clients. By default it also cancels 4 of them and sends 8 requests that should be refused. `--cancel-clients 0 --overload-clients 0` turns this off.

Two scripts compare TANDEM with llama.cpp. They expect the files of a llama.cpp release for Windows with CUDA in `.cache\llama-cuda`.

- `scripts\bench_vs_llamacpp.ps1` runs short prompts on Qwen2.5-0.5B and Qwen2.5-3B, with one user and no drafting. The programs take turns. It expects `models\qwen2.5-0.5b-instruct-q4_k_m.gguf` and `models\qwen2.5-3b-instruct-q4_k_m.gguf`. If another llama.cpp is on your `PATH`, the script runs it too.
- `scripts\bench_baseline.ps1` runs `tandem bench-hw`. With `-ModelPath` it also runs `llama-bench` on that model.

## Troubleshooting

| Message | What to do |
|---|---|
| `Failed to load nvrtc64_130_0.dll` during the build | Install the CUDA 13.0 toolkit or set `CUDA_PATH` |
| `failed to load DLL 'nvcuda.dll'` | Install the NVIDIA driver |
| `out of VRAM: requested ... bytes, available ... bytes` | Close other GPU programs, or lower `--ctx` or `--gpu-layers` |
| `the cache holds ... tokens and cannot grow` | Another program took the GPU memory that the KV cache planned to use. Close it and ask again, or lower `--ctx` |
| `the main model needs ... MiB of GPU memory` | Lower `--ctx`, close other GPU programs, or leave out `--draft-model` |
| `Refusing unsafe Windows pagefile overflow` | Free main memory or use a smaller model |
| `prompt is too long: ... tokens > ... maximum` | Raise `--ctx`, or shorten the chat |
| `projected finish ... ms exceeds deadline ... ms` | Lower `max_tokens`, raise `deadline_ms`, or try again when fewer requests run |
| `projected first token ... ms exceeds deadline ... ms` | Try again when fewer prompts wait |
| `the GPU failed and the server must be restarted` | Start the server again |
| `prompts are not saved in this run` | The rest of the line gives the reason, such as another server using the folder |

---

More: [How TANDEM works](ARCHITECTURE.md) · [Benchmarks](BENCHMARKS.md) · [All pages](README.md)
