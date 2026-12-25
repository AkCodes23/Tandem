#!/usr/bin/env python3
"""Unit tests for scripts/bench_serving.py (stdlib unittest, no GPU required)."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_serving  # noqa: E402


def _make_args(**overrides) -> argparse.Namespace:
    defaults = {
        "url": "http://127.0.0.1:8080/v1/chat/completions",
        "clients": 2,
        "cancel_clients": 0,
        "overload_clients": 0,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class BenchServingTests(unittest.TestCase):
    def test_status_deadline_in_all_statuses(self) -> None:
        self.assertIn(bench_serving.STATUS_DEADLINE, bench_serving.ALL_STATUSES)

    def test_summarize_results_and_print_errors_with_deadline_populated(self) -> None:
        outcomes = [
            bench_serving.ClientOutcome(
                status=bench_serving.STATUS_COMPLETED,
                tokens=10,
                token_source="usage",
                ttft_ms=50.0,
                itl_ms=(10.0, 12.0),
                http_status=200,
            ),
            bench_serving.ClientOutcome(
                status=bench_serving.STATUS_DEADLINE,
                tokens=2,
                token_source="chunks",
                ttft_ms=80.0,
                itl_ms=(20.0,),
                http_status=200,
                error="stopped on its deadline",
            ),
        ]
        clocks = bench_serving.summarize_gpu_clock_samples(
            [bench_serving.GpuClockSample(2400.0, 12000.0, 55.0, "P0")] * 10
        )
        summary = bench_serving.summarize_results(_make_args(), outcomes, 2.0, gpu_clocks=clocks)
        self.assertEqual(summary["status_counts"][bench_serving.STATUS_DEADLINE], 1)
        self.assertEqual(summary["status_counts"][bench_serving.STATUS_COMPLETED], 1)
        self.assertEqual(summary["errors_total"], 1)
        self.assertEqual(summary["decode"]["completion_tokens"], 10)
        self.assertEqual(summary["gpu_clocks"]["clock_valid"], True)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bench_serving.print_human(summary)
        output = buf.getvalue()
        self.assertIn("deadline expired    1", output)
        self.assertIn("clock_valid         True", output)

    def test_print_errors_with_zero_deadline_expired(self) -> None:
        outcomes = [
            bench_serving.ClientOutcome(
                status=bench_serving.STATUS_COMPLETED,
                tokens=5,
                token_source="usage",
                ttft_ms=25.0,
                itl_ms=(5.0,),
                http_status=200,
            )
        ]
        summary = bench_serving.summarize_results(_make_args(clients=1), outcomes, 1.0)
        self.assertEqual(summary["status_counts"][bench_serving.STATUS_DEADLINE], 0)
        self.assertEqual(summary["errors_total"], 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bench_serving.print_errors(summary)
        self.assertIn("deadline expired    0", buf.getvalue())

    def test_clock_validity_gate_at_2_percent_boundary(self) -> None:
        fast = bench_serving.GpuClockSample(2400.0, 12000.0, 55.0, "P0")
        slow = bench_serving.GpuClockSample(1200.0, 6000.0, 30.0, "P3")

        # Exactly 2.0% slow (1 of 50) -> valid
        at_threshold = bench_serving.summarize_gpu_clock_samples([fast] * 49 + [slow])
        self.assertTrue(at_threshold["available"])
        self.assertEqual(at_threshold["sample_count"], 50)
        self.assertEqual(at_threshold["slow_sample_pct"], 2.0)
        self.assertTrue(at_threshold["clock_valid"])
        self.assertEqual(at_threshold["pstates"], ["P0", "P3"])
        self.assertEqual(at_threshold["graphics_mhz"], {"min": 1200.0, "median": 2400.0, "max": 2400.0})
        self.assertEqual(at_threshold["mem_mhz"], {"min": 6000.0, "median": 12000.0, "max": 12000.0})
        self.assertEqual(at_threshold["power_w"], {"min": 30.0, "median": 55.0, "max": 55.0})

        # Above 2.0% slow (1 of 49 = 2.04%) -> invalid
        over_threshold = bench_serving.summarize_gpu_clock_samples([fast] * 48 + [slow])
        self.assertTrue(over_threshold["available"])
        self.assertGreater(over_threshold["slow_sample_pct"], 2.0)
        self.assertFalse(over_threshold["clock_valid"])

    def test_clock_validity_with_explicit_min_mem_mhz(self) -> None:
        stuck_half = [bench_serving.GpuClockSample(1200.0, 6000.0, 30.0, "P0")] * 10
        result = bench_serving.summarize_gpu_clock_samples(stuck_half, min_mem_mhz=10000.0)
        self.assertEqual(result["slow_sample_pct"], 100.0)
        self.assertFalse(result["clock_valid"])

    def test_empty_and_missing_nvidia_smi_handling(self) -> None:
        empty = bench_serving.summarize_gpu_clock_samples([])
        self.assertFalse(empty["available"])
        self.assertEqual(empty["sample_count"], 0)
        self.assertIsNone(empty["clock_valid"])
        self.assertIsNone(empty["slow_sample_pct"])

        missing_sampler = bench_serving.GpuClockSampler(
            enabled=True,
            which_fn=lambda _name: None,
        )
        missing_sampler.start()
        result = missing_sampler.stop()
        self.assertFalse(result["available"])
        self.assertEqual(result["sample_count"], 0)
        self.assertEqual(result["reason"], "nvidia-smi not found")

        disabled_sampler = bench_serving.GpuClockSampler(enabled=False)
        disabled_sampler.start()
        disabled = disabled_sampler.stop()
        self.assertFalse(disabled["available"])
        self.assertEqual(disabled["reason"], "disabled")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bench_serving.print_gpu_clocks(result)
        self.assertIn("unavailable", buf.getvalue())
        self.assertIn("nvidia-smi not found", buf.getvalue())

    def test_parse_nvidia_smi_line_rejects_malformed(self) -> None:
        good = bench_serving.parse_nvidia_smi_line("2415, 11801, 58.42, P0")
        self.assertEqual(
            good,
            bench_serving.GpuClockSample(2415.0, 11801.0, 58.42, "P0"),
        )
        self.assertIsNone(bench_serving.parse_nvidia_smi_line("[N/A], 11801, 58.42, P0"))
        self.assertIsNone(bench_serving.parse_nvidia_smi_line("2415, 11801"))
        self.assertIsNone(bench_serving.parse_nvidia_smi_line(""))
        self.assertIsNone(bench_serving.parse_nvidia_smi_line("nan, 11801, 58.42, P0"))

    def test_persistent_stream_sampler_parses_and_terminates_cleanly(self) -> None:
        class FakeProc:
            def __init__(self, lines: list[str]) -> None:
                self.stdout = io.StringIO("".join(lines))
                self.terminated = False

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return 0

        fake_proc = FakeProc([
            "2640, 11001, 88.5, P2\n",
            "bad, line\n",
            "2685, 11001, 92.1, P2\n",
        ])
        captured_cmd: list[str] = []

        def fake_popen(cmd, **_kwargs):
            captured_cmd.extend(cmd)
            return fake_proc

        sampler = bench_serving.GpuClockSampler(
            enabled=True,
            interval_ms=250,
            which_fn=lambda _name: "nvidia-smi",
            popen_fn=fake_popen,
        )
        sampler.start()
        if sampler._thread is not None:
            sampler._thread.join(timeout=2.0)
        result = sampler.stop()
        self.assertTrue(fake_proc.terminated)
        self.assertIn("-lms", captured_cmd)
        self.assertIn("250", captured_cmd)
        self.assertTrue(result["available"])
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["slow_sample_pct"], 0.0)
        self.assertTrue(result["clock_valid"])


if __name__ == "__main__":
    unittest.main()
