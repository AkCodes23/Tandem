#!/usr/bin/env python3
"""Concurrent OpenAI SSE serving load generator for TANDEM.

Drives N concurrent SSE clients against /v1/chat/completions with a shared
~512-token system prompt, optionally cancels some clients mid-stream and
injects tight-deadline overload requests.

Reports aggregate decode throughput, TTFT percentiles, ITL percentiles and
errors broken out by class. Prints a human summary followed by one compact
machine-greppable line prefixed `BENCH_JSON `.

Pure-throughput run:
    bench_serving.py --clients 8 --cancel-clients 0 --overload-clients 0
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import http.client
import json
import math
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Callable

# A request ends in exactly one of these statuses.
STATUS_COMPLETED = "completed"
STATUS_CANCELLED = "cancelled"
STATUS_REJECTED_429 = "rejected_429"
STATUS_HTTP_ERROR = "http_error"
STATUS_MALFORMED_SSE = "malformed_sse"
STATUS_TRUNCATED = "truncated"
STATUS_SOCKET_ERROR = "socket_error"
STATUS_STREAM_ERROR = "stream_error"
STATUS_DEADLINE = "deadline_expired"

ALL_STATUSES = (
    STATUS_COMPLETED,
    STATUS_CANCELLED,
    STATUS_REJECTED_429,
    STATUS_HTTP_ERROR,
    STATUS_MALFORMED_SSE,
    STATUS_TRUNCATED,
    STATUS_SOCKET_ERROR,
    STATUS_STREAM_ERROR,
    STATUS_DEADLINE,
)

# Cancellations and 429 rejections are expected outcomes, not errors.
ERROR_STATUSES = (
    STATUS_DEADLINE,
    STATUS_HTTP_ERROR,
    STATUS_MALFORMED_SSE,
    STATUS_TRUNCATED,
    STATUS_SOCKET_ERROR,
    STATUS_STREAM_ERROR,
)

JSON_LINE_PREFIX = "BENCH_JSON "
PERCENTILE_METHOD = "nearest-rank"
GPU_CLOCK_SAMPLE_INTERVAL_MS = 250
GPU_CLOCK_SLOW_RATIO = 0.85
GPU_CLOCK_MAX_SLOW_PCT = 2.0
NVIDIA_SMI_QUERY = "clocks.gr,clocks.mem,power.draw,pstate"


@dataclass(frozen=True)
class GpuClockSample:
    """One nvidia-smi GPU telemetry sample."""

    graphics_mhz: float
    mem_mhz: float
    power_w: float
    pstate: str


def parse_nvidia_smi_line(line: str) -> GpuClockSample | None:
    """Parse one CSV line from nvidia-smi into a GpuClockSample, or None if invalid."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return None
    try:
        graphics_mhz = float(parts[0])
        mem_mhz = float(parts[1])
        power_w = float(parts[2])
    except ValueError:
        return None
    if not (math.isfinite(graphics_mhz) and math.isfinite(mem_mhz) and math.isfinite(power_w)):
        return None
    pstate = parts[3] or "unknown"
    return GpuClockSample(
        graphics_mhz=graphics_mhz,
        mem_mhz=mem_mhz,
        power_w=power_w,
        pstate=pstate,
    )


def _stats_block(values: list[float]) -> dict:
    return {
        "min": round(min(values), 3),
        "median": round(statistics.median(values), 3),
        "max": round(max(values), 3),
    }


def summarize_gpu_clock_samples(
    samples: list[GpuClockSample],
    *,
    interval_ms: int = GPU_CLOCK_SAMPLE_INTERVAL_MS,
    min_mem_mhz: float | None = None,
    unavailable_reason: str | None = None,
) -> dict:
    """Aggregate GPU clock samples and gate clock validity (slow_sample_pct <= 2.0)."""
    if not samples:
        return {
            "available": False,
            "sample_count": 0,
            "interval_ms": interval_ms,
            "reason": unavailable_reason or "no samples collected",
            "graphics_mhz": None,
            "mem_mhz": None,
            "power_w": None,
            "pstates": [],
            "slow_sample_pct": None,
            "clock_valid": None,
        }

    graphics = [s.graphics_mhz for s in samples]
    mem = [s.mem_mhz for s in samples]
    power = [s.power_w for s in samples]
    pstates = sorted({s.pstate for s in samples})

    ref_mem = min_mem_mhz if min_mem_mhz is not None else max(mem) * GPU_CLOCK_SLOW_RATIO
    slow_count = sum(1 for m in mem if m < ref_mem)
    slow_sample_pct = (slow_count / len(samples)) * 100.0

    return {
        "available": True,
        "sample_count": len(samples),
        "interval_ms": interval_ms,
        "graphics_mhz": _stats_block(graphics),
        "mem_mhz": _stats_block(mem),
        "power_w": _stats_block(power),
        "pstates": pstates,
        "slow_sample_pct": round(slow_sample_pct, 2),
        "clock_valid": slow_sample_pct <= GPU_CLOCK_MAX_SLOW_PCT,
    }


def query_nvidia_smi(nvidia_smi_path: str) -> GpuClockSample | None:
    """Query nvidia-smi once; return None on error or unparseable output."""
    try:
        proc = subprocess.run(
            [
                nvidia_smi_path,
                f"--query-gpu={NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    return parse_nvidia_smi_line(first_line)


class GpuClockSampler:
    """Background nvidia-smi sampler using one persistent -lms stream."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        interval_ms: int = GPU_CLOCK_SAMPLE_INTERVAL_MS,
        min_mem_mhz: float | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
        poll_fn: Callable[[str], GpuClockSample | None] | None = None,
        popen_fn: Callable[..., subprocess.Popen] = subprocess.Popen,
    ) -> None:
        self._enabled = enabled
        self._interval_ms = max(50, interval_ms)
        self._min_mem_mhz = min_mem_mhz
        self._which_fn = which_fn
        self._poll_fn = poll_fn
        self._popen_fn = popen_fn
        self._samples: list[GpuClockSample] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._unavailable_reason: str | None = None
        self._nvidia_smi_path: str | None = None

    def start(self) -> None:
        if not self._enabled:
            self._unavailable_reason = "disabled"
            return
        path = self._which_fn("nvidia-smi")
        if not path:
            self._unavailable_reason = "nvidia-smi not found"
            return
        self._nvidia_smi_path = path
        if self._poll_fn is None:
            try:
                self._proc = self._popen_fn(
                    [
                        path,
                        f"--query-gpu={NVIDIA_SMI_QUERY}",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        str(self._interval_ms),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            except OSError as exc:
                self._unavailable_reason = f"nvidia-smi start failed: {exc}"
                return
            self._thread = threading.Thread(target=self._run_stream, name="gpu-clock-sampler", daemon=True)
        else:
            self._thread = threading.Thread(target=self._run, name="gpu-clock-sampler", daemon=True)
        self._thread.start()

    def _run_stream(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            if self._stop_event.is_set():
                break
            sample = parse_nvidia_smi_line(line)
            if sample is not None:
                with self._lock:
                    self._samples.append(sample)

    def _run(self) -> None:
        assert self._nvidia_smi_path is not None
        assert self._poll_fn is not None
        interval_s = self._interval_ms / 1000.0
        while not self._stop_event.is_set():
            sample = self._poll_fn(self._nvidia_smi_path)
            if sample is not None:
                with self._lock:
                    self._samples.append(sample)
            self._stop_event.wait(interval_s)

    def stop(self) -> dict:
        self._stop_event.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            samples = list(self._samples)
        return summarize_gpu_clock_samples(
            samples,
            interval_ms=self._interval_ms,
            min_mem_mhz=self._min_mem_mhz,
            unavailable_reason=self._unavailable_reason,
        )


def build_shared_system_prompt(approx_tokens: int = 512) -> str:
    # Deterministic ~512-token system prompt shared across all 16 SSE clients
    # so the server's 16-token content-addressed prefix cache can hit repeatedly.
    unit = (
        "You are TANDEM, a precise local inference engine running on Windows. "
        "Answer concisely using verified facts and preserve exact technical terms. "
    )
    words_needed = approx_tokens
    parts: list[str] = []
    word_count = 0
    idx = 0
    while word_count < words_needed:
        chunk = f"[{idx}] {unit}"
        parts.append(chunk)
        word_count += len(chunk.split())
        idx += 1
    return " ".join(parts)


@dataclass(frozen=True)
class ClientOutcome:
    """One request's terminal result."""

    status: str
    tokens: int = 0
    token_source: str | None = None  # "usage" or "chunks"
    ttft_ms: float | None = None
    itl_ms: tuple[float, ...] = ()
    http_status: int | None = None
    error: str | None = None


@dataclass
class StreamState:
    """Accumulates timing and token counts while one SSE stream is read."""

    t_start: float
    arrivals: list[float] = field(default_factory=list)
    nonempty_chunks: int = 0
    usage_completion: int | None = None
    finish_reason: str | None = None

    def record_arrival(self, now: float) -> None:
        self.arrivals.append(now)

    def absorb_finish_reason(self, evt: dict) -> None:
        # The server reports why it stopped on the chunk that ends the choice.
        for choice in evt.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason"):
                self.finish_reason = str(choice["finish_reason"])

    def absorb_usage(self, evt: dict) -> None:
        # The final chunk may carry an OpenAI-style usage object.
        usage = evt.get("usage")
        if not isinstance(usage, dict):
            return
        value = usage.get("completion_tokens")
        if isinstance(value, int) and not isinstance(value, bool):
            self.usage_completion = value

    def ttft_ms(self) -> float | None:
        if not self.arrivals:
            return None
        return (self.arrivals[0] - self.t_start) * 1000.0

    def itl_ms(self) -> tuple[float, ...]:
        gaps = [
            (b - a) * 1000.0 for a, b in zip(self.arrivals, self.arrivals[1:])
        ]
        return tuple(gaps)

    def outcome(self, status: str, error: str | None = None) -> ClientOutcome:
        if self.usage_completion is not None:
            tokens, source = self.usage_completion, "usage"
        else:
            tokens, source = self.nonempty_chunks, "chunks"
        return ClientOutcome(
            status=status,
            tokens=tokens,
            token_source=source,
            ttft_ms=self.ttft_ms(),
            itl_ms=self.itl_ms(),
            http_status=200,
            error=error,
        )


def delta_content(evt: dict) -> str | None:
    """Return the chunk's content string, or None when it carries no content field."""
    choices = evt.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return None
    content = delta.get("content")
    return content if isinstance(content, str) else None


def consume_event(
    state: StreamState, data: str, now: float, cancel_after: int | None
) -> ClientOutcome | None:
    """Fold one SSE data payload into the state, or return a terminal outcome."""
    try:
        evt = json.loads(data)
    except json.JSONDecodeError as exc:
        return state.outcome(STATUS_MALFORMED_SSE, f"malformed SSE JSON: {exc}")
    if not isinstance(evt, dict):
        return state.outcome(STATUS_MALFORMED_SSE, "SSE data is not a JSON object")
    if evt.get("error") is not None:
        return state.outcome(STATUS_STREAM_ERROR, str(evt["error"]))

    state.absorb_usage(evt)
    state.absorb_finish_reason(evt)
    content = delta_content(evt)
    if content is None:
        return None

    # Every content chunk is an arrival for ITL, even when its text is empty.
    state.record_arrival(now)
    if content:
        state.nonempty_chunks += 1
    if cancel_after is not None and state.nonempty_chunks >= cancel_after:
        return state.outcome(STATUS_CANCELLED)
    return None


def read_sse_stream(
    resp: http.client.HTTPResponse, t_start: float, cancel_after: int | None
) -> ClientOutcome:
    """Read SSE lines until a terminal condition. A stream without [DONE] is truncated."""
    state = StreamState(t_start=t_start)
    while True:
        raw_line = resp.readline()
        now = time.perf_counter()
        if not raw_line:
            return state.outcome(
                STATUS_TRUNCATED, "stream ended without data: [DONE]"
            )
        if not raw_line.endswith(b"\n"):
            return state.outcome(STATUS_TRUNCATED, "stream cut mid-line")
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            # A request the server abandoned on its deadline did not do the work it was asked
            # for, so it is not a completion.
            if state.finish_reason == "deadline":
                return state.outcome(STATUS_DEADLINE, "stopped on its deadline")
            return state.outcome(STATUS_COMPLETED)
        terminal = consume_event(state, data, now, cancel_after)
        if terminal is not None:
            return terminal


def send_sse_request(
    host: str,
    port: int,
    path: str,
    use_tls: bool,
    payload: dict,
    timeout_s: float,
    cancel_after_tokens: int | None = None,
) -> ClientOutcome:
    conn_cls = http.client.HTTPSConnection if use_tls else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    resp: http.client.HTTPResponse | None = None
    try:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status == 429:
            resp.read()
            return ClientOutcome(status=STATUS_REJECTED_429, http_status=429)
        if resp.status != 200:
            detail = resp.read().decode("utf-8", errors="replace")[:200]
            return ClientOutcome(
                status=STATUS_HTTP_ERROR,
                http_status=resp.status,
                error=f"HTTP {resp.status}: {detail}",
            )
        return read_sse_stream(resp, t_start, cancel_after_tokens)
    except http.client.IncompleteRead as exc:
        return ClientOutcome(status=STATUS_TRUNCATED, error=f"incomplete read: {exc}")
    except OSError as exc:
        # RemoteDisconnected is both OSError and HTTPException, so OSError must come
        # first or a server closing before its status line looks like bad framing.
        return ClientOutcome(status=STATUS_SOCKET_ERROR, error=str(exc))
    except http.client.HTTPException as exc:
        return ClientOutcome(status=STATUS_MALFORMED_SSE, error=f"bad HTTP: {exc}")
    finally:
        # Closing the response first guarantees the socket drops on cancellation.
        for closeable in (resp, conn):
            try:
                if closeable is not None:
                    closeable.close()
            except OSError:
                pass


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile of an already-sorted list. q is in [0, 1]."""
    if not values:
        return None
    rank = max(1, math.ceil(q * len(values)))
    return values[min(rank, len(values)) - 1]


def percentile_block(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "method": PERCENTILE_METHOD,
        "p50": _round(percentile(ordered, 0.50)),
        "p90": _round(percentile(ordered, 0.90)),
        "p99": _round(percentile(ordered, 0.99)),
    }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def token_source_label(outcomes: list[ClientOutcome]) -> str:
    sources = {o.token_source for o in outcomes if o.token_source is not None}
    if not sources:
        return "none"
    if len(sources) == 1:
        return sources.pop()
    return "mixed"


def ascii_safe(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii")


def build_summary(
    args: argparse.Namespace,
    outcomes: list[ClientOutcome],
    elapsed_s: float,
    gpu_clocks: dict | None = None,
) -> dict:
    counts = collections.Counter(o.status for o in outcomes)
    done = [o for o in outcomes if o.status == STATUS_COMPLETED]
    decode_tokens = sum(o.tokens for o in done)
    ttfts = [o.ttft_ms for o in done if o.ttft_ms is not None]
    itls = [gap for o in done for gap in o.itl_ms]
    errors = [
        {"status": o.status, "http_status": o.http_status, "error": ascii_safe(o.error or "")}
        for o in outcomes
        if o.status in ERROR_STATUSES
    ]
    summary = {
        "url": args.url,
        "clients": args.clients,
        "cancel_clients": args.cancel_clients,
        "overload_clients": args.overload_clients,
        "requests_total": len(outcomes),
        "status_counts": {s: counts.get(s, 0) for s in ALL_STATUSES},
        "errors_total": sum(counts.get(s, 0) for s in ERROR_STATUSES),
        "decode": {
            "completed_clients": len(done),
            "completion_tokens": decode_tokens,
            "token_source": token_source_label(done),
            "window_s": round(elapsed_s, 3),
            "window": "wall clock, first request submitted to last client finished; includes queueing and prefill",
            "aggregate_decode_tps": round(decode_tokens / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        },
        "ttft_ms": percentile_block(ttfts),
        "itl_ms": percentile_block(itls),
        "sample_errors": errors[:5],
    }
    if gpu_clocks is not None:
        summary["gpu_clocks"] = gpu_clocks
    return summary


summarize_results = build_summary


def print_human(summary: dict) -> None:
    counts = summary["status_counts"]
    dec = summary["decode"]
    print("=== TANDEM serving benchmark ===")
    print(f"url                 {summary['url']}")
    print(f"requests            {summary['requests_total']} "
          f"(clients={summary['clients']}, cancel={summary['cancel_clients']}, "
          f"overload={summary['overload_clients']})")
    print(f"completed           {counts[STATUS_COMPLETED]} of {summary['requests_total']}")
    print(f"cancelled           {counts[STATUS_CANCELLED]} (expected, not an error)")
    print("")
    print("-- decode throughput (completed clients only) --")
    print(f"completion tokens   {dec['completion_tokens']} (source: {dec['token_source']})")
    print(f"window              {dec['window_s']} s -- {dec['window']}")
    print(f"aggregate tok/s     {dec['aggregate_decode_tps']}")
    print("")
    print_latency("TTFT (ms)", summary["ttft_ms"])
    print_latency("ITL (ms)", summary["itl_ms"])
    print("")
    if "gpu_clocks" in summary:
        print_gpu_clocks(summary["gpu_clocks"])
        print("")
    print_errors(summary)


def print_gpu_clocks(clocks: dict) -> None:
    print("-- GPU clocks (nvidia-smi) --")
    if not clocks.get("available"):
        print(f"unavailable         {clocks.get('reason', 'unknown')}")
        return
    g = clocks["graphics_mhz"]
    m = clocks["mem_mhz"]
    p = clocks["power_w"]
    print(f"samples             {clocks['sample_count']} (interval {clocks['interval_ms']} ms)")
    print(f"graphics (MHz)      {g['min']} / {g['median']} / {g['max']}")
    print(f"memory (MHz)        {m['min']} / {m['median']} / {m['max']}")
    print(f"power (W)           {p['min']} / {p['median']} / {p['max']}")
    print(f"pstates             {', '.join(clocks['pstates'])}")
    print(f"slow samples        {clocks['slow_sample_pct']}%")
    print(f"clock_valid         {clocks['clock_valid']} (<= {GPU_CLOCK_MAX_SLOW_PCT}%)")


def print_latency(label: str, block: dict) -> None:
    print(f"-- {label}, {block['method']}, n={block['n']} --")
    print(f"p50 {block['p50']}   p90 {block['p90']}   p99 {block['p99']}")


def print_errors(summary: dict) -> None:
    counts = summary["status_counts"]
    print(f"-- errors by class ({summary['errors_total']} total) --")
    print(f"HTTP non-200        {counts[STATUS_HTTP_ERROR]}")
    print(f"429 rejections      {counts[STATUS_REJECTED_429]} "
          f"(not counted in errors_total or the exit code)")
    print(f"malformed SSE       {counts[STATUS_MALFORMED_SSE]}")
    print(f"truncated streams   {counts[STATUS_TRUNCATED]}")
    print(f"deadline expired    {counts[STATUS_DEADLINE]}")
    print(f"socket errors       {counts[STATUS_SOCKET_ERROR]}")
    print(f"in-band stream err  {counts[STATUS_STREAM_ERROR]}")
    for err in summary["sample_errors"]:
        print(f"  [{err['status']}] {err['error'][:160]}")


def build_jobs(args: argparse.Namespace, shared_sys: str) -> list[tuple[dict, int | None]]:
    jobs: list[tuple[dict, int | None]] = []
    for i in range(args.clients):
        cancel_at = args.cancel_after if i < args.cancel_clients else None
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"Count upward from {i * 100 + 1}, one number per line. Do not stop before you have written 300 numbers."},
            ],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
        jobs.append((payload, cancel_at))

    for j in range(args.overload_clients):
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"Overload probe {j}"},
            ],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "deadline_ms": 1,
        }
        jobs.append((payload, None))
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TANDEM serving SSE load generator")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/v1/chat/completions",
        help="Target OpenAI chat completions endpoint URL",
    )
    parser.add_argument("--model", default="default", help="Model ID to send")
    parser.add_argument("--clients", type=int, default=16, help="Concurrent SSE clients")
    parser.add_argument("--cancel-clients", type=int, default=4, help="Clients cancelled mid-stream")
    parser.add_argument("--overload-clients", type=int, default=8, help="Tight-deadline requests")
    parser.add_argument("--max-tokens", type=int, default=64, help="max_tokens per normal request")
    parser.add_argument("--cancel-after", type=int, default=8, help="Tokens before mid-stream cancel")
    parser.add_argument("--timeout", type=float, default=60.0, help="Socket timeout in seconds")
    parser.add_argument(
        "--no-gpu-clocks",
        action="store_true",
        help="Disable background 250 ms nvidia-smi GPU clock sampling",
    )
    parser.add_argument(
        "--min-mem-mhz",
        type=float,
        default=None,
        help="Optional memory clock floor (MHz) below which a sample counts as slow",
    )
    parser.add_argument("--quiet", action="store_true", help="Print only the BENCH_JSON line")
    return parser.parse_args()


def run_jobs(
    jobs: list[tuple[dict, int | None]],
    host: str,
    port: int,
    path: str,
    use_tls: bool,
    timeout_s: float,
) -> tuple[list[ClientOutcome], float]:
    outcomes: list[ClientOutcome] = []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [
            pool.submit(
                send_sse_request, host, port, path, use_tls, payload, timeout_s, cancel_at
            )
            for payload, cancel_at in jobs
        ]
        for fut in concurrent.futures.as_completed(futures):
            outcomes.append(fut.result())
    return outcomes, time.perf_counter() - t0


def main() -> int:
    args = parse_args()
    parsed = urllib.parse.urlparse(args.url)
    use_tls = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if use_tls else 80)
    path = parsed.path or "/v1/chat/completions"

    jobs = build_jobs(args, build_shared_system_prompt(512))
    if not jobs:
        print("no requests configured; use --clients or --overload-clients", file=sys.stderr)
        return 2

    sampler = GpuClockSampler(
        enabled=not args.no_gpu_clocks,
        interval_ms=GPU_CLOCK_SAMPLE_INTERVAL_MS,
        min_mem_mhz=args.min_mem_mhz,
    )
    sampler.start()
    try:
        outcomes, elapsed_s = run_jobs(jobs, host, port, path, use_tls, args.timeout)
    finally:
        gpu_clocks = sampler.stop()
    summary = build_summary(args, outcomes, elapsed_s, gpu_clocks=gpu_clocks)
    if not args.quiet:
        print_human(summary)
    print(JSON_LINE_PREFIX + json.dumps(summary, separators=(",", ":")))
    return 0 if summary["errors_total"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
