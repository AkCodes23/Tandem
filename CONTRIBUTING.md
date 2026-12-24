# Contributing

TANDEM was tested on one laptop, so reports from other RTX 50 cards are the most useful thing you can send. Say which GPU, CPU, driver and model you used, and paste the command and its output.

## Set up

Follow [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md), then build once:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\check_env.ps1
cargo build --release
```

## Checks before opening a pull request

```powershell
cargo test --release --lib --bins
```

```powershell
cargo test --release -- --test-threads=1
```

Both commands need the GPU. The second also runs the programs in `tests/`, and many of those need model files. Such a test fails when the file is not in `models/`. Setting `$env:TANDEM_SKIP_MISSING_MODELS = 1` skips most of them, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#tests) names the rest. Say in the pull request which ones ran.

## Project rules

- Write a failing test first, then the change.
- A speed change needs numbers from before and after. Use the same prompts, alternate the order and run at least two rounds. Record the clock speed of the GPU during the test. After 15 idle seconds a GPU can run at half its clock speed for a while.
- An answer must not depend on what other users send at the same time, apart from rounding.
- Drafting must not change an answer at temperature 0, apart from rounding.
- Keep new files under 800 lines and functions under 50. Wrap every CUDA handle in a type that frees it.
- Do not add crates without discussing it in an issue first.
- Do not commit model files, profiler output or your own paths.

## Pictures

| File in `docs/images` | Made by |
|---|---|
| `live-*.svg` | `scripts/readme_images/live.py`, from the recorded timings in `live.json`. It needs Pillow and Windows fonts |
| Other `*.svg` | `scripts/readme_images`. The charts take their numbers from `results.json`, and the diagrams have theirs in `diagrams.py` |
| `hero.jpg` | `node scripts/hero/render.mjs`, a small path tracer that runs in Edge. The result was saved as JPEG |

These commands draw the charts, the diagrams and the moving picture again:

```powershell
cd scripts; python -B -m readme_images; python -B -m readme_images.live
```

## Licence of contributions

The project is under the [PolyForm Noncommercial License 1.0.0](LICENSE), and AkCodes23 may also license it to others on other terms, commercial ones included. By opening a pull request you confirm that the work is yours, and you allow AkCodes23 to use and license it in both ways.
