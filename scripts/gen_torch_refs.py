"""Deterministic PyTorch cu130 (sm_120) numerical reference fixture generator.

Generates binary `.bin` tensors and `manifest.json` under `.cache/refs/` covering:
  - rmsnorm (aligned, non-aligned, and FP16-overflow stress x ~ 1e3)
  - rope_neox (NeoX half-split and interleaved across multiple positions)
  - swiglu (aligned and non-aligned, FP32 and FP16)
  - softmax (aligned and non-aligned with extreme logit ranges)
  - gemm_f16 (aligned and non-aligned, trans_b=True and trans_b=False)
  - exact GGML block-packed Q8_0 (34B), Q4_K (144B), Q6_K (210B) weights + FP16 dequant
    + FP32 reference GEMV outputs + F16 GEMV reference
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REFS_DIR = REPO_ROOT / ".cache" / "refs"


def save_array(name: str, arr: np.ndarray) -> dict[str, Any]:
    path = REFS_DIR / name
    arr_c = np.ascontiguousarray(arr)
    arr_c.tofile(path)
    return {
        "file": name,
        "dtype": str(arr_c.dtype),
        "shape": list(arr_c.shape),
        "bytes": int(arr_c.nbytes),
    }


def save_bytes(name: str, data: bytes) -> dict[str, Any]:
    path = REFS_DIR / name
    path.write_bytes(data)
    return {
        "file": name,
        "dtype": "uint8",
        "shape": [len(data)],
        "bytes": len(data),
    }


def quantize_q8_1_exact(x_f32: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Packs 1D float32 array into GGML block_q8_1 (36 bytes/block) using round-ties-even."""
    k = x_f32.shape[0]
    num_blocks = (k + 31) // 32
    padded = np.zeros(num_blocks * 32, dtype=np.float32)
    padded[:k] = x_f32
    blocks = padded.reshape(num_blocks, 32)

    out = bytearray(num_blocks * 36)
    reconstructed = np.zeros_like(blocks, dtype=np.float32)
    for b in range(num_blocks):
        blk = blocks[b]
        amax = float(np.max(np.abs(blk)))
        d = np.float32(amax / 127.0)
        id_val = np.float32(1.0 / d) if d != 0.0 else np.float32(0.0)
        # np.rint implements IEEE-754 round-to-nearest-even matching CUDA __float2int_rn.
        q = np.clip(np.rint(blk * id_val), -127, 127).astype(np.int8)
        d_f16 = np.float16(d)
        sum_q = int(np.sum(q.astype(np.int32)))
        s_f16 = np.float16(np.float32(d_f16) * np.float32(sum_q))
        reconstructed[b] = np.float32(d_f16) * q.astype(np.float32)

        off = b * 36
        struct.pack_into("<HH", out, off, int(d_f16.view(np.uint16)), int(s_f16.view(np.uint16)))
        out[off + 4 : off + 36] = q.tobytes()

    return bytes(out), reconstructed.reshape(-1)[:k]


def pack_and_dequant_q8_0(rng: np.random.Generator, out_dim: int, in_dim: int) -> tuple[bytes, np.ndarray]:
    """Generates deterministic GGML block_q8_0 (34B) weights and exact FP32 dequantized matrix."""
    assert in_dim % 32 == 0
    blocks_per_row = in_dim // 32
    total_blocks = out_dim * blocks_per_row

    raw = bytearray(total_blocks * 34)
    w_f32 = np.zeros((out_dim, blocks_per_row, 32), dtype=np.float32)

    d_vals = rng.uniform(0.005, 0.08, size=(out_dim, blocks_per_row)).astype(np.float16)
    qs_vals = rng.integers(-127, 128, size=(out_dim, blocks_per_row, 32), dtype=np.int8)

    for r in range(out_dim):
        for b in range(blocks_per_row):
            d_h = d_vals[r, b]
            qs = qs_vals[r, b]
            w_f32[r, b] = np.float32(d_h) * qs.astype(np.float32)
            off = (r * blocks_per_row + b) * 34
            struct.pack_into("<H", raw, off, int(d_h.view(np.uint16)))
            raw[off + 2 : off + 34] = qs.tobytes()

    return bytes(raw), w_f32.reshape(out_dim, in_dim)


def get_scale_min_k4(j: int, q: np.ndarray) -> tuple[int, int]:
    if j < 4:
        d = int(q[j]) & 63
        m = int(q[j + 4]) & 63
    else:
        d = (int(q[j + 4]) & 0x0F) | ((int(q[j - 4]) >> 6) << 4)
        m = (int(q[j + 4]) >> 4) | ((int(q[j]) >> 6) << 4)
    return d, m


def pack_and_dequant_q4_k(rng: np.random.Generator, out_dim: int, in_dim: int) -> tuple[bytes, np.ndarray]:
    """Generates deterministic GGML block_q4_K (144B) weights and exact FP32 dequantized matrix."""
    assert in_dim % 256 == 0
    blocks_per_row = in_dim // 256
    total_blocks = out_dim * blocks_per_row

    raw = bytearray(total_blocks * 144)
    w_f32 = np.zeros((out_dim, blocks_per_row, 256), dtype=np.float32)

    d_vals = rng.uniform(0.002, 0.03, size=(out_dim, blocks_per_row)).astype(np.float16)
    dmin_vals = rng.uniform(0.002, 0.03, size=(out_dim, blocks_per_row)).astype(np.float16)
    scales_raw = rng.integers(0, 256, size=(out_dim, blocks_per_row, 12), dtype=np.uint8)
    qs_raw = rng.integers(0, 256, size=(out_dim, blocks_per_row, 128), dtype=np.uint8)

    for r in range(out_dim):
        for b in range(blocks_per_row):
            d_h = d_vals[r, b]
            dmin_h = dmin_vals[r, b]
            d_f = float(np.float32(d_h))
            dmin_f = float(np.float32(dmin_h))
            sc_bytes = scales_raw[r, b]
            qs = qs_raw[r, b]

            off = (r * blocks_per_row + b) * 144
            struct.pack_into(
                "<HH",
                raw,
                off,
                int(d_h.view(np.uint16)),
                int(dmin_h.view(np.uint16)),
            )
            raw[off + 4 : off + 16] = sc_bytes.tobytes()
            raw[off + 16 : off + 144] = qs.tobytes()

            for c in range(4):
                sc0, m0 = get_scale_min_k4(2 * c, sc_bytes)
                sc1, m1 = get_scale_min_k4(2 * c + 1, sc_bytes)
                q_chunk = qs[32 * c : 32 * (c + 1)]
                lo = (q_chunk & 0x0F).astype(np.float32)
                hi = (q_chunk >> 4).astype(np.float32)
                w_f32[r, b, 64 * c : 64 * c + 32] = d_f * sc0 * lo - dmin_f * m0
                w_f32[r, b, 64 * c + 32 : 64 * c + 64] = d_f * sc1 * hi - dmin_f * m1

    return bytes(raw), w_f32.reshape(out_dim, in_dim)


def pack_and_dequant_q6_k(rng: np.random.Generator, out_dim: int, in_dim: int) -> tuple[bytes, np.ndarray]:
    """Generates deterministic GGML block_q6_K (210B) weights and exact FP32 dequantized matrix."""
    assert in_dim % 256 == 0
    blocks_per_row = in_dim // 256
    total_blocks = out_dim * blocks_per_row

    raw = bytearray(total_blocks * 210)
    w_f32 = np.zeros((out_dim, blocks_per_row, 256), dtype=np.float32)

    ql_raw = rng.integers(0, 256, size=(out_dim, blocks_per_row, 128), dtype=np.uint8)
    qh_raw = rng.integers(0, 256, size=(out_dim, blocks_per_row, 64), dtype=np.uint8)
    scales_raw = rng.integers(-64, 64, size=(out_dim, blocks_per_row, 16), dtype=np.int8)
    d_vals = rng.uniform(0.001, 0.02, size=(out_dim, blocks_per_row)).astype(np.float16)

    for r in range(out_dim):
        for b in range(blocks_per_row):
            ql = ql_raw[r, b]
            qh = qh_raw[r, b]
            sc = scales_raw[r, b]
            d_h = d_vals[r, b]
            d_f = float(np.float32(d_h))

            off = (r * blocks_per_row + b) * 210
            raw[off : off + 128] = ql.tobytes()
            raw[off + 128 : off + 192] = qh.tobytes()
            raw[off + 192 : off + 208] = sc.tobytes()
            struct.pack_into("<H", raw, off + 208, int(d_h.view(np.uint16)))

            for h in range(2):
                ql_h = ql[64 * h : 64 * (h + 1)]
                qh_h = qh[32 * h : 32 * (h + 1)]
                sc_h = sc[8 * h : 8 * (h + 1)].astype(np.float32)
                for l in range(32):
                    is_idx = l // 16
                    q1 = int((int(ql_h[l]) & 0x0F) | (((int(qh_h[l]) >> 0) & 3) << 4)) - 32
                    q2 = int((int(ql_h[l + 32]) & 0x0F) | (((int(qh_h[l]) >> 2) & 3) << 4)) - 32
                    q3 = int((int(ql_h[l]) >> 4) | (((int(qh_h[l]) >> 4) & 3) << 4)) - 32
                    q4 = int((int(ql_h[l + 32]) >> 4) | (((int(qh_h[l]) >> 6) & 3) << 4)) - 32
                    base = 128 * h
                    w_f32[r, b, base + l + 0] = d_f * sc_h[is_idx + 0] * q1
                    w_f32[r, b, base + l + 32] = d_f * sc_h[is_idx + 2] * q2
                    w_f32[r, b, base + l + 64] = d_f * sc_h[is_idx + 4] * q3
                    w_f32[r, b, base + l + 96] = d_f * sc_h[is_idx + 6] * q4

    return bytes(raw), w_f32.reshape(out_dim, in_dim)


def torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    rms = torch.rsqrt(torch.mean(x_f32 * x_f32, dim=-1, keepdim=True) + eps)
    return x_f32 * rms * weight.to(torch.float32)


def torch_rope(
    x: torch.Tensor,
    pos_start: int,
    theta: float,
    interleaved: bool,
) -> torch.Tensor:
    """Applies RoPE to x of shape [num_tokens, num_heads, head_dim] in FP32."""
    num_tokens, _, head_dim = x.shape
    half = head_dim // 2
    device = x.device
    i = torch.arange(half, device=device, dtype=torch.float32)
    inv_freq = theta ** (-(2.0 * i) / float(head_dim))
    positions = torch.arange(pos_start, pos_start + num_tokens, device=device, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]  # [T, half]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]

    xf = x.to(torch.float32)
    if not interleaved:
        x0 = xf[..., :half]
        x1 = xf[..., half:]
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return torch.cat([out0, out1], dim=-1)
    else:
        x0 = xf[..., 0::2]
        x1 = xf[..., 1::2]
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        out = torch.empty_like(xf)
        out[..., 0::2] = out0
        out[..., 1::2] = out1
        return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to generate PyTorch cu130 reference fixtures")

    device = torch.device("cuda:0")
    torch.manual_seed(20261221)
    rng = np.random.default_rng(20261221)

    REFS_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "seed": 20261221,
        "fixtures": {},
    }

    # 1. RMSNorm: aligned, non-aligned, and FP16-overflow stress (x ~ 1e3).
    rmsnorm_cases = [
        ("rmsnorm_aligned", 8, 256, 1e-5, 1.0),
        ("rmsnorm_nonaligned", 5, 317, 1e-6, 1.5),
        ("rmsnorm_overflow_stress", 4, 256, 1e-5, 1000.0),
    ]
    for name, rows, cols, eps, scale in rmsnorm_cases:
        if scale >= 100.0:
            x_np_f32 = rng.uniform(0.5 * scale, 1.5 * scale, size=(rows, cols)).astype(np.float32)
            signs = rng.choice([-1.0, 1.0], size=(rows, cols)).astype(np.float32)
            x_np_f32 = x_np_f32 * signs
        else:
            x_np_f32 = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        x_np_f16 = x_np_f32.astype(np.float16)
        w_np_f32 = rng.uniform(0.5, 1.5, size=(cols,)).astype(np.float32)

        x_f32_t = torch.from_numpy(x_np_f32).to(device)
        x_f16_t = torch.from_numpy(x_np_f16).to(device)
        w_t = torch.from_numpy(w_np_f32).to(device)

        out_f32_t = torch_rmsnorm(x_f32_t, w_t, eps)
        out_f16_t = torch_rmsnorm(x_f16_t, w_t, eps).to(torch.float16)

        assert torch.isfinite(out_f32_t).all(), f"non-finite FP32 rmsnorm in {name}"
        assert torch.isfinite(out_f16_t).all(), f"non-finite FP16 rmsnorm in {name}"

        manifest["fixtures"][name] = {
            "op": "rmsnorm",
            "rows": rows,
            "cols": cols,
            "eps": eps,
            "scale": scale,
            "tensors": {
                "x_f32": save_array(f"{name}_x_f32.bin", x_np_f32),
                "x_f16": save_array(f"{name}_x_f16.bin", x_np_f16),
                "weight_f32": save_array(f"{name}_weight_f32.bin", w_np_f32),
                "out_f32": save_array(f"{name}_out_f32.bin", out_f32_t.cpu().numpy()),
                "out_f16": save_array(f"{name}_out_f16.bin", out_f16_t.cpu().numpy()),
            },
        }

    # 2. RoPE (NeoX half-split + interleaved, multiple positions and multi-token prefill).
    rope_cases = [
        ("rope_neox_pos0", 1, 0, 8, 2, 64, 10000.0, False),
        ("rope_neox_pos137", 1, 137, 8, 2, 64, 10000.0, False),
        ("rope_neox_prefill_pos11", 5, 11, 6, 2, 128, 500000.0, False),
        ("rope_interleaved_pos42", 1, 42, 4, 2, 128, 500000.0, True),
    ]
    for name, num_tokens, pos, nq, nkv, hd, theta, interleaved in rope_cases:
        q_np_f32 = rng.standard_normal((num_tokens, nq, hd)).astype(np.float32)
        k_np_f32 = rng.standard_normal((num_tokens, nkv, hd)).astype(np.float32)
        q_np_f16 = q_np_f32.astype(np.float16)
        k_np_f16 = k_np_f32.astype(np.float16)

        q_out_f32 = torch_rope(torch.from_numpy(q_np_f32).to(device), pos, theta, interleaved)
        k_out_f32 = torch_rope(torch.from_numpy(k_np_f32).to(device), pos, theta, interleaved)
        q_out_f16 = torch_rope(torch.from_numpy(q_np_f16).to(device), pos, theta, interleaved).to(
            torch.float16
        )
        k_out_f16 = torch_rope(torch.from_numpy(k_np_f16).to(device), pos, theta, interleaved).to(
            torch.float16
        )

        manifest["fixtures"][name] = {
            "op": "rope",
            "num_tokens": num_tokens,
            "pos": pos,
            "num_q_heads": nq,
            "num_kv_heads": nkv,
            "head_dim": hd,
            "theta": theta,
            "interleaved": interleaved,
            "tensors": {
                "q_in_f32": save_array(f"{name}_q_in_f32.bin", q_np_f32),
                "k_in_f32": save_array(f"{name}_k_in_f32.bin", k_np_f32),
                "q_out_f32": save_array(f"{name}_q_out_f32.bin", q_out_f32.cpu().numpy()),
                "k_out_f32": save_array(f"{name}_k_out_f32.bin", k_out_f32.cpu().numpy()),
                "q_in_f16": save_array(f"{name}_q_in_f16.bin", q_np_f16),
                "k_in_f16": save_array(f"{name}_k_in_f16.bin", k_np_f16),
                "q_out_f16": save_array(f"{name}_q_out_f16.bin", q_out_f16.cpu().numpy()),
                "k_out_f16": save_array(f"{name}_k_out_f16.bin", k_out_f16.cpu().numpy()),
            },
        }

    # 3. SwiGLU (aligned and non-aligned, FP32 and FP16).
    for name, n in [("swiglu_aligned", 1024), ("swiglu_nonaligned", 333)]:
        gate_f32 = rng.standard_normal((n,)).astype(np.float32) * 2.0
        up_f32 = rng.standard_normal((n,)).astype(np.float32) * 1.5
        gate_f16 = gate_f32.astype(np.float16)
        up_f16 = up_f32.astype(np.float16)

        out_f32 = F.silu(torch.from_numpy(gate_f32).to(device)) * torch.from_numpy(up_f32).to(device)
        out_f16 = (
            F.silu(torch.from_numpy(gate_f16).to(device).to(torch.float32))
            * torch.from_numpy(up_f16).to(device).to(torch.float32)
        ).to(torch.float16)

        manifest["fixtures"][name] = {
            "op": "swiglu",
            "n": n,
            "tensors": {
                "gate_f32": save_array(f"{name}_gate_f32.bin", gate_f32),
                "up_f32": save_array(f"{name}_up_f32.bin", up_f32),
                "out_f32": save_array(f"{name}_out_f32.bin", out_f32.cpu().numpy()),
                "gate_f16": save_array(f"{name}_gate_f16.bin", gate_f16),
                "up_f16": save_array(f"{name}_up_f16.bin", up_f16),
                "out_f16": save_array(f"{name}_out_f16.bin", out_f16.cpu().numpy()),
            },
        }

    # 4. Softmax (aligned and non-aligned with extreme logit spread).
    softmax_cases = [
        ("softmax_aligned", 8, 256, 3.0),
        ("softmax_nonaligned_extreme", 7, 311, 200.0),
    ]
    for name, rows, cols, spread in softmax_cases:
        x_f32 = (rng.standard_normal((rows, cols)) * spread).astype(np.float32)
        out_f32 = F.softmax(torch.from_numpy(x_f32).to(device), dim=-1)
        assert torch.isfinite(out_f32).all(), f"non-finite softmax in {name}"
        manifest["fixtures"][name] = {
            "op": "softmax",
            "rows": rows,
            "cols": cols,
            "tensors": {
                "x_f32": save_array(f"{name}_x_f32.bin", x_f32),
                "out_f32": save_array(f"{name}_out_f32.bin", out_f32.cpu().numpy()),
            },
        }

    # 5. cuBLASLt FP16 row-major GEMM (aligned and non-aligned, trans_b=False and trans_b=True).
    gemm_cases = [
        ("gemm_f16_aligned_nt", 64, 128, 256, True),
        ("gemm_f16_aligned_nn", 32, 64, 128, False),
        ("gemm_f16_nonaligned_nt", 13, 37, 91, True),
        ("gemm_f16_nonaligned_nn", 19, 29, 73, False),
    ]
    for name, m, n, k, trans_b in gemm_cases:
        a_f16 = (rng.standard_normal((m, k)) * 0.25).astype(np.float16)
        b_shape = (n, k) if trans_b else (k, n)
        b_f16 = (rng.standard_normal(b_shape) * 0.25).astype(np.float16)

        a_t = torch.from_numpy(a_f16).to(device).to(torch.float32)
        b_t = torch.from_numpy(b_f16).to(device).to(torch.float32)
        c_f32 = a_t @ (b_t.T if trans_b else b_t)
        c_f16 = c_f32.to(torch.float16)

        manifest["fixtures"][name] = {
            "op": "gemm_f16",
            "m": m,
            "n": n,
            "k": k,
            "trans_b": trans_b,
            "tensors": {
                "a_f16": save_array(f"{name}_a_f16.bin", a_f16),
                "b_f16": save_array(f"{name}_b_f16.bin", b_f16),
                "c_f16": save_array(f"{name}_c_f16.bin", c_f16.cpu().numpy()),
                "c_f32": save_array(f"{name}_c_f32.bin", c_f32.cpu().numpy()),
            },
        }

    # 6. F16 decode GEMV reference.
    for name, out_dim, in_dim in [("gemv_f16_aligned", 64, 256), ("gemv_f16_nonaligned", 37, 131)]:
        w_f16 = (rng.standard_normal((out_dim, in_dim)) * 0.2).astype(np.float16)
        x_f32 = (rng.standard_normal((in_dim,)) * 0.5).astype(np.float32)
        y_f32 = torch.from_numpy(w_f16).to(device).to(torch.float32) @ torch.from_numpy(x_f32).to(
            device
        )
        manifest["fixtures"][name] = {
            "op": "gemv_f16",
            "out_dim": out_dim,
            "in_dim": in_dim,
            "tensors": {
                "w_f16": save_array(f"{name}_w_f16.bin", w_f16),
                "x_f32": save_array(f"{name}_x_f32.bin", x_f32),
                "y_f32": save_array(f"{name}_y_f32.bin", y_f32.cpu().numpy()),
            },
        }

    # 7. Exact GGML Q8_0, Q4_K, Q6_K packed weights + FP16 dequant + FP32 GEMV references.
    quant_cases = [
        ("q8_0_aligned", "q8_0", 64, 256, pack_and_dequant_q8_0),
        ("q8_0_nonaligned", "q8_0", 37, 96, pack_and_dequant_q8_0),
        ("q4_k_aligned", "q4_k", 64, 512, pack_and_dequant_q4_k),
        ("q4_k_nonaligned", "q4_k", 37, 256, pack_and_dequant_q4_k),
        ("q6_k_aligned", "q6_k", 64, 512, pack_and_dequant_q6_k),
        ("q6_k_nonaligned", "q6_k", 37, 256, pack_and_dequant_q6_k),
    ]
    for name, qtype, out_dim, in_dim, packer in quant_cases:
        w_packed, w_dequant_f32 = packer(rng, out_dim, in_dim)
        x_f32 = (rng.standard_normal((in_dim,)) * 0.5).astype(np.float32)
        x_q8_1_bytes, x_q8_1_reconstructed = quantize_q8_1_exact(x_f32)

        w_t = torch.from_numpy(w_dequant_f32).to(device)
        y_exact_f32 = w_t @ torch.from_numpy(x_f32).to(device)
        y_q8_1_f32 = w_t @ torch.from_numpy(x_q8_1_reconstructed).to(device)
        w_dequant_f16 = w_t.to(torch.float16).cpu().numpy()

        manifest["fixtures"][name] = {
            "op": f"gemv_{qtype}",
            "quant_type": qtype,
            "out_dim": out_dim,
            "in_dim": in_dim,
            "tensors": {
                "w_packed": save_bytes(f"{name}_w_{qtype}.bin", w_packed),
                "w_dequant_f16": save_array(f"{name}_w_dequant_f16.bin", w_dequant_f16),
                "x_f32": save_array(f"{name}_x_f32.bin", x_f32),
                "x_q8_1": save_bytes(f"{name}_x_q8_1.bin", x_q8_1_bytes),
                "y_exact_f32": save_array(f"{name}_y_exact_f32.bin", y_exact_f32.cpu().numpy()),
                "y_q8_1_f32": save_array(f"{name}_y_q8_1_f32.bin", y_q8_1_f32.cpu().numpy()),
            },
        }

    manifest_path = REFS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + os.linesep, encoding="utf-8")
    print(
        f"Generated {len(manifest['fixtures'])} reference fixtures in {REFS_DIR} "
        f"(torch {manifest['torch_version']}, {manifest['device_name']})"
    )


if __name__ == "__main__":
    main()
