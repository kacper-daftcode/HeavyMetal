#!/usr/bin/env python3
"""Production Offline Calibrator for HeavyMetal Engine 7 Dory 2.0 4B (`QuantMode::Dory5b6b`).

Produces the frozen `hm_dory2_calib_v1` binary artifact pack (`calib_manifest.json` +
`calib_tensors.bin`) for `RHT_K3a_Rec5b_InOut6b` with ZERO double quantization (P0.5):
  - 125 Recurrent tensors (`L14..37`, excl. `down_proj`):
      1D `RHT-128` (`hm_rht_sign_v1` + `dory2_rht128_seed`) + LDLQ (`damp=0.01`, `g=128`,
      `lm5_v1` 32-entry Gaussian Lloyd-Max codebook, nonnegative finite IEEE FP16 scales).
      Directly captures rotated `uint8[N, K]` codes (`0..31`) + `uint16[N, K//128]` raw FP16 bits.
  - 114 Input (`L0..13`), Output (`L38..51`), and `lm_head` tensors (excl. `down_proj`):
      Clipped sequential GPTQ (`AFFINE6_G64`, `damp=0.01`, BF16 `{scale, bias}`).
      Directly captures `uint8[N, K]` codes (`0..63`) + `uint16[N, K//64, 2]` raw BF16 `{scale, bias}` bits.
  - 23 `mlp.down_proj` tensors (`L1..51`, logical `[3072, 12288]`):
      Unrotated Transposed Clipped GPTQ along `K=12288` with 48 output `g=64` groups (`AFFINE6_G64_T_INLINE`).
      Directly captures neuron-major `uint8[12288, 3072]` codes (`0..63`) + `uint16[12288, 48, 2]`
      raw BF16 `{scale, bias}` bits, 100% preserving ReLU^2 sparsity.

Total quantized source tensors = 125 + 114 + 23 = 262 exact.
Every tensor payload in `calib_tensors.bin` is 64-byte aligned and checksummed with real BLAKE3.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


# =============================================================================
# 1. Exact Frozen ABI Constants (Bit-Exact with HeavyMetal C++ Wave 2A)
# =============================================================================
CALIB_FORMAT_VERSION = "hm_dory2_calib_v1"
TARGET_MODE = "5b6b"
CALIB_SCHEDULE = "96@K4+32@K2"
SIGN_ALGO = "hm_rht_sign_v1"
CODEBOOK_ID = "lm5_v1"
ALIGN_BYTES = 64

DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "HM_DORY2_BF16_DIR",
        Path.home() / "Models" / "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
    )
)
REPO_ROOT = Path(__file__).resolve().parent.parent

SITE_ID_MAP: dict[str, int] = {
    "mixer_in": 1,
    "mixer_out": 2,
    "adapter_down": 3,
    "adapter_up": 4,
}

# Exact frozen 32-entry Gaussian N(0, 1) Lloyd-Max codebook (`lm5_v1`)
LM5_V1_CODEBOOK: list[float] = [
    -3.260731936, -2.691118956, -2.317738771, -2.028727770,
    -1.787232518, -1.576227427, -1.386339664, -1.211803675,
    -1.048782706, -0.894564569, -0.747135222, -0.604933202,
    -0.466699183, -0.331378073, -0.198051676, -0.065889612,
    +0.065889612, +0.198051676, +0.331378073, +0.466699183,
    +0.604933202, +0.747135222, +0.894564569, +1.048782706,
    +1.211803675, +1.386339664, +1.576227427, +1.787232518,
    +2.028727770, +2.317738771, +2.691118956, +3.260731936,
]


def hm_rht_sign_v1(seed: int, k: int) -> float:
    """Exact scalar reference matching `include/hm/quant_spec.hpp:504` (`hm::rht_sign`)."""
    h = ((seed ^ ((k * 0x9E3779B9) & 0xFFFFFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return 1.0 if ((h ^ (h >> 16)) & 1) else -1.0


def hm_rht_signs_vec(seed: int, K: int) -> np.ndarray:
    """Vectorized NumPy uint32 `hm_rht_sign_v1` returning float32 array of shape [K]."""
    ks = np.arange(K, dtype=np.uint32)
    s = np.uint32(seed & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (s ^ (ks * np.uint32(0x9E3779B9))) * np.uint32(0x85EBCA6B)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
        bits = (h ^ (h >> np.uint32(16))) & np.uint32(1)
    return np.where(bits != 0, 1.0, -1.0).astype(np.float32)


def dory2_rht128_seed(layer_idx: int, site: str) -> int:
    """Exact frozen deterministic RHT-128 seed for Dory 2.0 recurrent layer sites."""
    if site not in SITE_ID_MAP:
        raise ValueError(f"Unknown Dory2 RHT site: {site!r}")
    site_id = SITE_ID_MAP[site]
    seed = (
        0xD0720000
        ^ ((layer_idx * 0x9E3779B1) & 0xFFFFFFFF)
        ^ ((site_id * 0x85EBCA77) & 0xFFFFFFFF)
    ) & 0xFFFFFFFF
    if seed == 0:
        seed = 1
    return int(seed)


def verify_rht_sign_vectorization() -> None:
    """Assert vectorized `hm_rht_signs_vec` matches scalar `hm_rht_sign_v1` across 10,000+ pairs."""
    test_seeds = [
        1,
        0xD0720000,
        0xFFFFFFFF,
        0x12345678,
        dory2_rht128_seed(14, "mixer_in"),
        dory2_rht128_seed(14, "mixer_out"),
        dory2_rht128_seed(25, "adapter_down"),
        dory2_rht128_seed(37, "adapter_up"),
    ]
    checked = 0
    for sd in test_seeds:
        vec = hm_rht_signs_vec(sd, 1500)
        for k in range(1500):
            ref = hm_rht_sign_v1(sd, k)
            if float(vec[k]) != ref:
                raise AssertionError(
                    f"hm_rht_sign_v1 vector mismatch at seed=0x{sd:08x}, k={k}: vec={vec[k]} vs ref={ref}"
                )
        checked += 1500
    assert checked >= 10000, f"Expected >= 10,000 sign pairs verified, got {checked}"


# =============================================================================
# 2. Authentic BLAKE3 Engine (Python `blake3` -> Native HeavyMetal NEON C++ -> Pure-Python)
# =============================================================================
class _PurePythonBlake3:
    """Official-specification compliant pure-Python BLAKE3-256 fallback (never SHA-256)."""

    _IV = (
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
        0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
    )
    _MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
    _CHUNK_START = 1 << 0
    _CHUNK_END = 1 << 1
    _PARENT = 1 << 2
    _ROOT = 1 << 3

    @staticmethod
    def _rotr32(x: int, n: int) -> int:
        return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF

    @classmethod
    def _g(cls, state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
        state[a] = (state[a] + state[b] + mx) & 0xFFFFFFFF
        state[d] = cls._rotr32(state[d] ^ state[a], 16)
        state[c] = (state[c] + state[d]) & 0xFFFFFFFF
        state[b] = cls._rotr32(state[b] ^ state[c], 12)
        state[a] = (state[a] + state[b] + my) & 0xFFFFFFFF
        state[d] = cls._rotr32(state[d] ^ state[a], 8)
        state[c] = (state[c] + state[d]) & 0xFFFFFFFF
        state[b] = cls._rotr32(state[b] ^ state[c], 7)

    @classmethod
    def _round(cls, state: list[int], m: list[int]) -> None:
        g = cls._g
        g(state, 0, 4, 8, 12, m[0], m[1])
        g(state, 1, 5, 9, 13, m[2], m[3])
        g(state, 2, 6, 10, 14, m[4], m[5])
        g(state, 3, 7, 11, 15, m[6], m[7])
        g(state, 0, 5, 10, 15, m[8], m[9])
        g(state, 1, 6, 11, 12, m[10], m[11])
        g(state, 2, 7, 8, 13, m[12], m[13])
        g(state, 3, 4, 9, 14, m[14], m[15])

    @classmethod
    def _compress(
        cls,
        cv: list[int],
        block_words: list[int],
        counter: int,
        block_len: int,
        flags: int,
    ) -> list[int]:
        s = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            cls._IV[0], cls._IV[1], cls._IV[2], cls._IV[3],
            counter & 0xFFFFFFFF, (counter >> 32) & 0xFFFFFFFF, block_len, flags,
        ]
        m = list(block_words)
        for r in range(7):
            cls._round(s, m)
            if r < 6:
                m = [m[i] for i in cls._MSG_PERM]
        for i in range(8):
            s[i] ^= s[i + 8]
            s[i + 8] ^= cv[i]
        return s

    @classmethod
    def hash_bytes(cls, data: bytes | memoryview) -> str:
        mv = memoryview(data)
        n = len(mv)
        cv_stack: list[list[int]] = []
        chunk_counter = 0
        pos = 0

        def compress_chunk(chunk: memoryview, ctr: int) -> tuple[list[int], list[int], int, int, int]:
            cv = list(cls._IV)
            clen = len(chunk)
            if clen == 0:
                return cv, [0] * 16, ctr, 0, cls._CHUNK_START | cls._CHUNK_END
            off = 0
            blocks_done = 0
            while clen - off > 64:
                bw = list(struct.unpack_from("<16I", chunk, off))
                fl = cls._CHUNK_START if blocks_done == 0 else 0
                cv = cls._compress(cv, bw, ctr, 64, fl)[:8]
                off += 64
                blocks_done += 1
            rem = bytes(chunk[off:])
            padded = rem + b"\x00" * (64 - len(rem))
            bw = list(struct.unpack("<16I", padded))
            fl = (cls._CHUNK_START if blocks_done == 0 else 0) | cls._CHUNK_END
            return cv, bw, ctr, len(rem), fl

        while n - pos > 1024:
            cv, bw, ctr, blen, fl = compress_chunk(mv[pos : pos + 1024], chunk_counter)
            new_cv = cls._compress(cv, bw, ctr, blen, fl)[:8]
            total_chunks = chunk_counter + 1
            tc = total_chunks
            while (tc & 1) == 0:
                left = cv_stack.pop()
                new_cv = cls._compress(list(cls._IV), left + new_cv, 0, 64, cls._PARENT)[:8]
                tc >>= 1
            cv_stack.append(new_cv)
            chunk_counter = total_chunks
            pos += 1024

        cv, bw, ctr, blen, fl = compress_chunk(mv[pos:], chunk_counter)
        while cv_stack:
            right = cls._compress(cv, bw, ctr, blen, fl)[:8]
            left = cv_stack.pop()
            cv = list(cls._IV)
            bw = left + right
            ctr = 0
            blen = 64
            fl = cls._PARENT
        root_words = cls._compress(cv, bw, ctr, blen, fl | cls._ROOT)[:8]
        return struct.pack("<8I", *root_words).hex()


class Blake3Engine:
    """High-speed authentic BLAKE3-256 engine backed by HeavyMetal's NEON `blake3.cpp`."""

    def __init__(self) -> None:
        self._backend = "pure_python"
        self._py_blake3 = None
        self._lib = None

        # Backend 1: Official Python `blake3` wheel if installed
        try:
            import blake3 as _b3  # type: ignore

            self._py_blake3 = _b3
            self._backend = "python_blake3"
            self._self_test()
            return
        except Exception:
            pass

        # Backend 2: Compile/load HeavyMetal's own NEON-accelerated `src/core/blake3.cpp` via ctypes
        src_cpp = REPO_ROOT / "src" / "core" / "blake3.cpp"
        inc_dir = REPO_ROOT / "include"
        if src_cpp.exists() and (inc_dir / "hm" / "blake3.hpp").exists():
            try:
                lib = self._load_or_build_hm_blake3_dylib(src_cpp, inc_dir)
                if lib is not None:
                    self._lib = lib
                    self._backend = "heavymetal_neon_cpp"
                    self._self_test()
                    return
            except Exception as exc:
                print(f"[WARN] Could not load native HeavyMetal BLAKE3 dylib ({exc}); using pure Python.", flush=True)

        self._self_test()

    @property
    def backend(self) -> str:
        return self._backend

    @staticmethod
    def _load_or_build_hm_blake3_dylib(src_cpp: Path, inc_dir: Path) -> ctypes.CDLL | None:
        src_hash = hashlib.sha256(src_cpp.read_bytes()).hexdigest()[:16]
        cache_dir = Path.home() / ".cache" / "heavymetal"
        cache_dir.mkdir(parents=True, exist_ok=True)
        dylib_path = cache_dir / f"libhm_blake3_py_{src_hash}.dylib"

        if not dylib_path.exists():
            wrapper_code = r'''
#include "hm/blake3.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {

void hm_b3_hash_buf(const uint8_t* data, size_t len, uint8_t out32[32]) {
    hm::Hash256 h = hm::blake3(data, len);
    std::memcpy(out32, h.bytes.data(), 32);
}

int hm_b3_hash_file(const char* path, uint8_t out32[32]) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return -1;
    hm::Blake3Hasher hasher;
    std::vector<uint8_t> buf(4u * 1024u * 1024u);
    while (true) {
        size_t n = std::fread(buf.data(), 1, buf.size(), f);
        if (n > 0) hasher.update(buf.data(), n);
        if (n < buf.size()) {
            if (std::ferror(f)) {
                std::fclose(f);
                return -2;
            }
            break;
        }
    }
    std::fclose(f);
    hm::Hash256 h = hasher.finalize();
    std::memcpy(out32, h.bytes.data(), 32);
    return 0;
}

} // extern "C"
'''
            with tempfile.TemporaryDirectory(prefix="hm_b3_build_") as td:
                wrap_cpp = Path(td) / "wrap.cpp"
                wrap_cpp.write_text(wrapper_code, encoding="utf-8")
                tmp_dylib = cache_dir / f".tmp_libhm_blake3_{os.getpid()}.dylib"
                cmd = [
                    "clang++",
                    "-O3",
                    "-std=c++20",
                    "-shared",
                    "-fPIC",
                    f"-I{inc_dir}",
                    str(src_cpp),
                    str(wrap_cpp),
                    "-o",
                    str(tmp_dylib),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"clang++ failed: {res.stderr}")
                os.replace(tmp_dylib, dylib_path)

        lib = ctypes.CDLL(str(dylib_path))
        lib.hm_b3_hash_buf.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8)]
        lib.hm_b3_hash_buf.restype = None
        lib.hm_b3_hash_file.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8)]
        lib.hm_b3_hash_file.restype = ctypes.c_int
        return lib

    def hash_bytes(self, data: bytes | bytearray | memoryview | np.ndarray) -> str:
        if isinstance(data, np.ndarray):
            arr = np.ascontiguousarray(data)
            if self._backend == "python_blake3":
                return self._py_blake3.blake3(memoryview(arr).cast("B")).hexdigest()
            if self._backend == "heavymetal_neon_cpp":
                out = (ctypes.c_uint8 * 32)()
                ptr = ctypes.c_void_p(arr.ctypes.data) if arr.nbytes > 0 else ctypes.c_void_p(0)
                self._lib.hm_b3_hash_buf(ptr, ctypes.c_size_t(arr.nbytes), out)
                return bytes(out).hex()
            return _PurePythonBlake3.hash_bytes(memoryview(arr).cast("B"))

        if self._backend == "python_blake3":
            return self._py_blake3.blake3(data).hexdigest()
        if self._backend == "heavymetal_neon_cpp":
            b = bytes(data) if not isinstance(data, (bytes, bytearray)) else data
            out = (ctypes.c_uint8 * 32)()
            c_buf = (ctypes.c_uint8 * len(b)).from_buffer_copy(b) if len(b) > 0 else None
            ptr = ctypes.cast(c_buf, ctypes.c_void_p) if c_buf is not None else ctypes.c_void_p(0)
            self._lib.hm_b3_hash_buf(ptr, ctypes.c_size_t(len(b)), out)
            return bytes(out).hex()
        return _PurePythonBlake3.hash_bytes(data)

    def hash_file(self, path: Path) -> str:
        if self._backend == "python_blake3":
            h = self._py_blake3.blake3()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()
        if self._backend == "heavymetal_neon_cpp":
            out = (ctypes.c_uint8 * 32)()
            rc = self._lib.hm_b3_hash_file(os.fsencode(str(path)), out)
            if rc != 0:
                raise IOError(f"hm_b3_hash_file failed (rc={rc}) for {path}")
            return bytes(out).hex()
        return _PurePythonBlake3.hash_bytes(path.read_bytes())

    def _self_test(self) -> None:
        # Official BLAKE3 test vectors (empty, "abc", 1024B, 1025B, and 5000B NEON 4-chunk path)
        vectors = [
            (b"", "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
            (b"abc", "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"),
            (
                bytes(i % 251 for i in range(1024)),
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            ),
            (
                bytes(i % 251 for i in range(1025)),
                "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            ),
        ]
        for payload, exp in vectors:
            got = self.hash_bytes(payload)
            if got != exp:
                raise AssertionError(f"BLAKE3 ({self._backend}) self-test mismatch: got={got} != exp={exp}")
        # Cross-check 5000B (exercises NEON 4-chunk fast path) against pure Python spec
        p5000 = bytes(i % 251 for i in range(5000))
        if self.hash_bytes(p5000) != _PurePythonBlake3.hash_bytes(p5000):
            raise AssertionError(f"BLAKE3 ({self._backend}) 5000B mismatch vs pure-Python spec!")


# =============================================================================
# 3. Exact Dory 2.0 Tensor Classification & Site/Seed Mapping (262 Tensors)
# =============================================================================
def classify_dory2_5b6b_tensor(src_name: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Return frozen `Dory5b6b` (`RHT_K3a_Rec5b_InOut6b`) spec for a quantized source tensor,
    or None if the tensor is protected BF16 / constant-folded FiLM.
    """
    n_in = int(cfg["n_input_layers"])
    n_rec = int(cfg["n_recurrent_layers"])
    layer_types: list[str] = list(cfg["layer_types"])

    if src_name == "lm_head.weight":
        return {
            "src_name": src_name,
            "dtype": "affine6_g64",
            "group_size": 64,
            "site": "",
            "rht_seed": 0,
            "hess_key": "lm_head",
            "layer_idx": -1,
        }

    if not src_name.startswith("model.layers."):
        return None

    parts = src_name.split(".")
    l_idx = int(parts[2])
    ltype = layer_types[l_idx]
    rest = ".".join(parts[3:])
    is_rec = n_in <= l_idx < (n_in + n_rec)

    # 1. All 23 mlp.down_proj -> unrotated transposed affine6_g64_t_inline
    if ltype == "mlp" and rest == "mixer.down_proj.weight":
        return {
            "src_name": src_name,
            "dtype": "affine6_g64_t_inline",
            "group_size": 64,
            "site": "",
            "rht_seed": 0,
            "hess_key": f"L{l_idx}.mlp_down",
            "layer_idx": l_idx,
        }

    # 2. Identify non-down quantized projections & their exact input site / Hessian key
    site = ""
    hess_key = ""
    if rest == "loop_conditioning.down_proj.weight":
        site = "adapter_down"
        hess_key = f"L{l_idx}.ad_down"
    elif rest == "loop_conditioning.up_proj.weight":
        site = "adapter_up"
        hess_key = f"L{l_idx}.ad_up"
    elif ltype == "mlp" and rest == "mixer.up_proj.weight":
        site = "mixer_in"
        hess_key = f"L{l_idx}.mixer_in"
    elif ltype == "full_attention":
        if rest in ("mixer.q_proj.weight", "mixer.k_proj.weight", "mixer.v_proj.weight"):
            site = "mixer_in"
            hess_key = f"L{l_idx}.mixer_in"
        elif rest == "mixer.o_proj.weight":
            site = "mixer_out"
            hess_key = f"L{l_idx}.mixer_out"
        else:
            return None
    elif ltype == "linear_attention":
        if rest in (
            "mixer.v_proj.weight",
            "mixer.k_proj.weight",
            "mixer.q_proj.weight",
            "mixer.z_proj.weight",
        ):
            site = "mixer_in"
            hess_key = f"L{l_idx}.mixer_in"
        elif rest == "mixer.out_proj.weight":
            site = "mixer_out"
            hess_key = f"L{l_idx}.mixer_out"
        else:
            # a_proj, b_proj, conv1d, A_log, dt_bias, mixer.norm -> protected BF16!
            return None
    else:
        return None

    if is_rec:
        return {
            "src_name": src_name,
            "dtype": "rht128_lm5_g128",
            "group_size": 128,
            "site": site,
            "rht_seed": dory2_rht128_seed(l_idx, site),
            "hess_key": hess_key,
            "layer_idx": l_idx,
        }
    return {
        "src_name": src_name,
        "dtype": "affine6_g64",
        "group_size": 64,
        "site": "",
        "rht_seed": 0,
        "hess_key": hess_key,
        "layer_idx": l_idx,
    }


# =============================================================================
# 4. Exact Orthogonal RHT-128 & FP64 Cholesky Utilities
# =============================================================================
@lru_cache(maxsize=4)
def hadamard_matrix(n: int) -> torch.Tensor:
    """Exact normalized symmetric Walsh-Hadamard matrix H_n (H_n @ H_n = I) in float64."""
    assert n > 0 and (n & (n - 1)) == 0
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def apply_rht128_weights(W: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """W_rot = (W_f32 * d) @ block_diag(H_128) in float32."""
    n_out, K = W.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    H128 = hadamard_matrix(128).to(device=W.device, dtype=torch.float32)
    df = d.to(device=W.device, dtype=torch.float32)
    return ((W.float() * df).reshape(n_out, K // 128, 128) @ H128).reshape(n_out, K)


def apply_rht128_hessian(H: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Exact H_rot = Q^T H Q in CPU FP64 where Q = diag(d) @ block_diag(H_128)."""
    K = int(H.shape[0])
    assert K % 128 == 0
    nb = K // 128
    H64 = H.cpu().double()
    d64 = d.cpu().double()
    H128 = hadamard_matrix(128)  # [128, 128] FP64 symmetric
    Hd = H64 * d64.unsqueeze(1) * d64.unsqueeze(0)
    tmp = (H128 @ Hd.reshape(nb, 128, K)).reshape(K, nb, 128)
    out = (tmp @ H128).reshape(K, K)
    return 0.5 * (out + out.T)


def prepare_cholesky_U(H: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU FP64 damped Hessian inverse upper Cholesky: H_damped^{-1} = U^T U."""
    Hc = H.cpu().double().clone()
    Hc = 0.5 * (Hc + Hc.T)
    diag = torch.diagonal(Hc)
    dead = diag <= 0.0
    live = ~dead
    if bool(dead.any()):
        Hc[dead, :] = 0.0
        Hc[:, dead] = 0.0
    mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=torch.float64)
    Hc.diagonal().add_(damp * mean_live)
    if bool(dead.any()):
        Hc[dead, dead] = 1.0
    L = torch.linalg.cholesky(Hc)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True).float()
    h_diag = torch.diagonal(Hc).float()
    return dead, U, h_diag


_MIN_NORMAL_FP32 = 1.1754943508222875e-38  # exact 2^-126 (smallest normal FP32 & BF16)
_MAX_FINITE_BF16 = 3.38953139e38


def _sanitize_fp16_nonneg(s_f32: torch.Tensor) -> torch.Tensor:
    """Convert FP32 scale to strictly finite, nonnegative IEEE FP16 with zero `-0.0`."""
    s_clamped = torch.nan_to_num(s_f32, nan=0.0, posinf=65504.0, neginf=0.0).clamp(0.0, 65504.0)
    s_fp16 = s_clamped.to(torch.float16)
    return torch.where(s_fp16 > 0.0, s_fp16, torch.zeros_like(s_fp16))


def _sanitize_bf16_scale(s_f32: torch.Tensor) -> torch.Tensor:
    """Convert FP32 scale to strictly finite, nonnegative normal-or-zero BF16 (no -0.0, no FTZ subnormals)."""
    s_bf16 = s_f32.clamp(0.0, _MAX_FINITE_BF16).to(torch.bfloat16)
    return torch.where(s_bf16.float() >= _MIN_NORMAL_FP32, s_bf16, torch.zeros_like(s_bf16))


def _sanitize_bf16_bias(b_f32: torch.Tensor) -> torch.Tensor:
    """Convert FP32 bias to strictly finite normal-or-zero BF16 (no -0.0, no FTZ subnormals)."""
    b_bf16 = b_f32.clamp(-_MAX_FINITE_BF16, _MAX_FINITE_BF16).to(torch.bfloat16)
    return torch.where(b_bf16.float().abs() >= _MIN_NORMAL_FP32, b_bf16, torch.zeros_like(b_bf16))


# =============================================================================
# 5. Exact Lossless-Capture Quantizers (ZERO Double Quantization!)
# =============================================================================
@torch.no_grad()
def _fit_lm5_group_scale_fp16(
    Wg: torch.Tensor,
    levels: torch.Tensor,
    thresholds: torch.Tensor,
    h_diag_g: torch.Tensor | None = None,
    refit_iters: int = 3,
) -> torch.Tensor:
    """Fit optimal nonnegative finite IEEE FP16 scale [N_out, 1] per 128-weight group for `lm5_v1`."""
    wf = Wg.float()
    hw = (
        h_diag_g.to(device=wf.device, dtype=torch.float32).clamp_min(0.0).unsqueeze(0)
        if h_diag_g is not None
        else None
    )
    if hw is not None and float(hw.sum().item()) <= 0.0:
        hw = None

    # Exact zero-group detection: if max(|Wg|) == 0 -> exact 0x0000 scale!
    g_amax = wf.abs().amax(dim=-1, keepdim=True)
    is_zero = g_amax == 0.0

    if hw is not None:
        rms = ((wf * wf * hw).sum(dim=-1, keepdim=True) / hw.sum(dim=-1, keepdim=True)).sqrt()
    else:
        rms = wf.pow(2).mean(dim=-1, keepdim=True).sqrt()

    def eval_cand(sc_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc_fp16 = _sanitize_fp16_nonneg(torch.where(is_zero, torch.zeros_like(sc_raw), sc_raw))
        sc = sc_fp16.float()
        active = sc > 0.0
        safe_s = torch.where(active, sc, torch.ones_like(sc))
        idx = torch.where(active, torch.bucketize(wf / safe_s, thresholds), torch.zeros_like(wf, dtype=torch.long))
        rec = torch.where(active, levels[idx] * sc, torch.zeros_like(wf))
        d2 = (wf - rec).pow(2)
        err = (d2 * hw).sum(dim=-1, keepdim=True) if hw is not None else d2.sum(dim=-1, keepdim=True)
        return sc_fp16, err

    best_fp16, best_err = eval_cand(rms)
    for mult in (0.90, 0.95, 1.05, 1.12):
        sc_fp16, err = eval_cand(rms * mult)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_fp16 = torch.where(imp, sc_fp16, best_fp16)

    for _ in range(refit_iters):
        s_cur = best_fp16.float()
        active = s_cur > 0.0
        safe_s = torch.where(active, s_cur, torch.ones_like(s_cur))
        idx = torch.where(active, torch.bucketize(wf / safe_s, thresholds), torch.zeros_like(wf, dtype=torch.long))
        cv = levels[idx]
        if hw is not None:
            num = (wf * cv * hw).sum(dim=-1, keepdim=True)
            den = (cv * cv * hw).sum(dim=-1, keepdim=True)
        else:
            num = (wf * cv).sum(dim=-1, keepdim=True)
            den = (cv * cv).sum(dim=-1, keepdim=True)
        sc_raw = torch.where(active & (den > 1e-18), (num / den.clamp_min(1e-18)).clamp_min(0.0), s_cur)
        sc_fp16, err = eval_cand(sc_raw)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_fp16 = torch.where(imp, sc_fp16, best_fp16)

    return _sanitize_fp16_nonneg(torch.where(is_zero, torch.zeros_like(best_fp16.float()), best_fp16.float()))


@torch.no_grad()
def _fit_affine6_group_bf16(
    Wg: torch.Tensor,
    h_diag_g: torch.Tensor | None = None,
    refit_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit optimal BF16 `(scale, bias)` [N_out, 1] per 64-weight group for clipped AFFINE6_G64.

    Exact match with `quant_lib._fit_affine_group(bits=6, clip_mse=True, refit_iters=2)`,
    returning exact sanitized `torch.bfloat16` tensors.
    """
    qmax = 63.0
    wf = Wg.float()
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    mid = 0.5 * (w_min + w_max)
    half = 0.5 * (w_max - w_min)

    hw = (
        h_diag_g.to(device=wf.device, dtype=torch.float32).clamp_min(0.0).unsqueeze(0)
        if h_diag_g is not None
        else None
    )
    if hw is not None and float(hw.sum().item()) <= 0.0:
        hw = None

    ratios = torch.tensor([1.00, 0.96, 0.92, 0.88], device=wf.device, dtype=torch.float32).view(4, 1, 1)
    lo = mid.unsqueeze(0) - ratios * half.unsqueeze(0)
    hi = mid.unsqueeze(0) + ratios * half.unsqueeze(0)
    b_bf_all = _sanitize_bf16_bias(lo)
    s_bf_all = _sanitize_bf16_scale((hi - lo).clamp_min(0.0) / qmax)
    s_all = s_bf_all.float()
    b_all = b_bf_all.float()
    act_all = s_all > 0.0
    safe_s_all = torch.where(act_all, s_all, torch.ones_like(s_all))
    q_all = torch.where(
        act_all,
        torch.round((wf.unsqueeze(0) - b_all) / safe_s_all).clamp(0.0, qmax),
        torch.zeros((4, wf.shape[0], wf.shape[1]), device=wf.device, dtype=torch.float32),
    )
    diff2 = (wf.unsqueeze(0) - (q_all * s_all + b_all)).pow(2)
    err_all = (diff2 * hw.unsqueeze(0)).sum(dim=-1) if hw is not None else diff2.sum(dim=-1)
    best_idx = err_all.argmin(dim=0)
    row_arange = torch.arange(wf.shape[0], device=wf.device)
    best_err = err_all[best_idx, row_arange].unsqueeze(1)
    best_s_bf = s_bf_all[best_idx, row_arange]
    best_b_bf = b_bf_all[best_idx, row_arange]

    if refit_iters > 0:
        w_wt = hw if hw is not None else torch.ones((1, wf.shape[1]), device=wf.device, dtype=torch.float32)
        sw = w_wt.sum(dim=-1, keepdim=True)
        for _ in range(refit_iters):
            s = best_s_bf.float()
            b = best_b_bf.float()
            active = s > 0.0
            safe_s = torch.where(active, s, torch.ones_like(s))
            q = torch.where(active, torch.round((wf - b) / safe_s).clamp(0.0, qmax), torch.zeros_like(wf))
            sq = (w_wt * q).sum(dim=-1, keepdim=True)
            sq2 = (w_wt * q * q).sum(dim=-1, keepdim=True)
            sy = (w_wt * wf).sum(dim=-1, keepdim=True)
            sqy = (w_wt * q * wf).sum(dim=-1, keepdim=True)
            det = sw * sq2 - sq * sq
            valid = det > 1e-18
            s_new = torch.where(valid, (sw * sqy - sq * sy) / det.clamp_min(1e-18), s).clamp_min(0.0)
            b_new = torch.where(valid, (sq2 * sy - sq * sqy) / det.clamp_min(1e-18), b)
            s_cand_bf = _sanitize_bf16_scale(s_new)
            b_cand_bf = _sanitize_bf16_bias(b_new)
            sc = s_cand_bf.float()
            bc = b_cand_bf.float()
            act_c = sc > 0.0
            safe_sc = torch.where(act_c, sc, torch.ones_like(sc))
            q_cand = torch.where(act_c, torch.round((wf - bc) / safe_sc).clamp(0.0, qmax), torch.zeros_like(wf))
            err_cand = ((wf - (q_cand * sc + bc)).pow(2) * w_wt).sum(dim=-1, keepdim=True)
            imp = err_cand < best_err
            best_err = torch.where(imp, err_cand, best_err)
            best_s_bf = torch.where(imp, s_cand_bf, best_s_bf)
            best_b_bf = torch.where(imp, b_cand_bf, best_b_bf)

    return best_s_bf, best_b_bf


@torch.no_grad()
def quantize_rht128_lm5_g128_capture(
    W: torch.Tensor,
    rht_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    levels_dev: torch.Tensor,
    thresholds_dev: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run exact RHT-128 + LDLQ (`lm5_v1`, `g=128`, IEEE FP16 scales) and DIRECTLY capture
    lossless `(codes_u8 [N, K], scales_u16 [N, K//128], rel_h_proxy_err)`.
    """
    dev = W.device
    N, K = int(W.shape[0]), int(W.shape[1])
    assert K % 128 == 0
    ng = K // 128

    d_cpu, dead_cpu, U_cpu, h_diag_cpu = rht_chol
    U = U_cpu.to(dev)
    h_diag_dev = h_diag_cpu.to(dev)

    W_rot_orig = apply_rht128_weights(W, d_cpu)
    W_rot = W_rot_orig.clone()
    if bool(dead_cpu.any()):
        W_rot[:, dead_cpu.to(dev)] = 0.0

    codes_u8 = torch.zeros((N, K), device=dev, dtype=torch.uint8)
    scales_u16 = torch.zeros((N, ng), device=dev, dtype=torch.uint16)
    Q_rot = torch.empty_like(W_rot)

    # Lazy block size B = 128 == group_size (1 group per outer step!)
    for g in range(ng):
        i1 = g * 128
        i2 = i1 + 128
        W1 = W_rot[:, i1:i2].clone()
        E1 = torch.empty_like(W1)
        U1 = U[i1:i2, i1:i2]

        s_fp16 = _fit_lm5_group_scale_fp16(
            W1, levels_dev, thresholds_dev, h_diag_g=h_diag_dev[i1:i2], refit_iters=3
        )
        scales_u16[:, g] = s_fp16.squeeze(-1).view(torch.uint16)
        s_cur = s_fp16.squeeze(-1).float()
        active = s_cur > 0.0
        safe_s = torch.where(active, s_cur, torch.ones_like(s_cur))

        for j in range(128):
            w_col = W1[:, j]
            idx = torch.where(
                active,
                torch.bucketize(w_col / safe_s, thresholds_dev),
                torch.zeros_like(w_col, dtype=torch.long),
            )
            codes_u8[:, i1 + j] = idx.to(torch.uint8)
            q_col = torch.where(active, levels_dev[idx] * s_cur, torch.zeros_like(w_col))
            Q_rot[:, i1 + j] = q_col
            err = (w_col - q_col) / U1[j, j]
            if j + 1 < 128:
                W1[:, j + 1 :] -= err.unsqueeze(1) * U1[j, j + 1 :].unsqueeze(0)
            E1[:, j] = err

        if i2 < K:
            W_rot[:, i2:] -= E1 @ U[i1:i2, i2:]

    # Relative un-weighted MSE in rotated domain (H-weighted audited separately if needed)
    mse_rel = float((W_rot_orig - Q_rot).pow(2).sum().item() / max(W_rot_orig.pow(2).sum().item(), 1e-30))

    codes_np = codes_u8.cpu().numpy()
    scales_np = scales_u16.cpu().numpy()

    # Hard bit-exact invariants (P0.5)
    assert codes_np.shape == (N, K) and codes_np.dtype == np.uint8
    assert scales_np.shape == (N, ng) and scales_np.dtype == np.uint16
    assert int(codes_np.max()) <= 31, f"LM5 code out of range: max={codes_np.max()}"
    assert not np.any((scales_np & 0x7C00) == 0x7C00), "Non-finite FP16 scale detected!"
    assert not np.any((scales_np & 0x8000) != 0), "Negative or -0.0 FP16 scale detected!"
    zero_g = scales_np == 0
    if np.any(zero_g):
        assert np.all(codes_np.reshape(N, ng, 128)[zero_g] == 0), "Non-zero code in zero-scale LM5 group!"

    # Verify 0.0-diff exact lossless reconstruction from captured (codes, scales) vs LDLQ Q_rot
    # (accounting only for Apple GPU FP32 subnormal FTZ < 2^-126)
    lm5_np = np.asarray(LM5_V1_CODEBOOK, dtype=np.float32)
    sc_f32 = scales_np.view(np.float16).astype(np.float32)[:, :, None]
    rec_rot = (lm5_np[codes_np.reshape(N, ng, 128)] * sc_f32).reshape(N, K)
    q_rot_np = Q_rot.cpu().numpy()
    diff = np.abs(rec_rot - q_rot_np)
    non_ftz = (np.abs(rec_rot) >= _MIN_NORMAL_FP32) | (np.abs(q_rot_np) >= _MIN_NORMAL_FP32)
    assert not np.any(diff[non_ftz] != 0.0), (
        f"Lossless capture mismatch in rht128_lm5_g128: max_normal_diff={float(diff[non_ftz].max())}"
    )
    assert float(diff.max()) < _MIN_NORMAL_FP32, (
        f"Unexpected subnormal diff in rht128_lm5_g128: max_diff={float(diff.max())}"
    )

    return codes_np, scales_np, mse_rel


@torch.no_grad()
def quantize_affine6_g64_capture(
    W: torch.Tensor,
    unrot_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    max_rows: int = 16384,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run exact Clipped Sequential GPTQ (`AFFINE6_G64`) and DIRECTLY capture lossless
    `(codes_u8 [N, K], scales_u16 [N, K//64, 2], rel_mse)`.
    """
    dev = W.device
    N, K = int(W.shape[0]), int(W.shape[1])
    assert K % 64 == 0
    ng = K // 64
    qmax = 63.0

    dead_cpu, U_cpu, h_diag_cpu = unrot_chol
    U = U_cpu.to(dev)
    h_diag_dev = h_diag_cpu.to(dev)
    dead_dev = dead_cpu.to(dev) if bool(dead_cpu.any()) else None

    codes_np = np.empty((N, K), dtype=np.uint8)
    scales_np = np.empty((N, ng, 2), dtype=np.uint16)
    num_mse = 0.0
    den_mse = 0.0

    B = min(128, K)
    assert B % 64 == 0

    for r0 in range(0, N, max_rows):
        r1 = min(N, r0 + max_rows)
        rc = r1 - r0
        W_chunk_orig = W[r0:r1].float()
        Wf = W_chunk_orig.clone()
        if dead_dev is not None:
            Wf[:, dead_dev] = 0.0

        c_dev = torch.zeros((rc, K), device=dev, dtype=torch.uint8)
        sb_dev = torch.zeros((rc, ng, 2), device=dev, dtype=torch.uint16)
        Q_dev = torch.empty_like(Wf)

        s_cur = torch.zeros((rc,), device=dev, dtype=torch.float32)
        b_cur = torch.zeros((rc,), device=dev, dtype=torch.float32)
        active = torch.zeros((rc,), device=dev, dtype=torch.bool)
        safe_s = torch.ones((rc,), device=dev, dtype=torch.float32)

        for i1 in range(0, K, B):
            i2 = min(i1 + B, K)
            W1 = Wf[:, i1:i2].clone()
            E1 = torch.empty_like(W1)
            U1 = U[i1:i2, i1:i2]
            for j in range(i2 - i1):
                col = i1 + j
                if col % 64 == 0:
                    g = col // 64
                    s_bf, b_bf = _fit_affine6_group_bf16(
                        W1[:, j : j + 64], h_diag_g=h_diag_dev[col : col + 64], refit_iters=2
                    )
                    sb_dev[:, g, 0] = s_bf.squeeze(-1).view(torch.uint16)
                    sb_dev[:, g, 1] = b_bf.squeeze(-1).view(torch.uint16)
                    s_cur = s_bf.squeeze(-1).float()
                    b_cur = b_bf.squeeze(-1).float()
                    active = s_cur > 0.0
                    safe_s = torch.where(active, s_cur, torch.ones_like(s_cur))

                w_col = W1[:, j]
                q_int = torch.where(
                    active,
                    torch.round((w_col - b_cur) / safe_s).clamp(0.0, qmax),
                    torch.zeros_like(w_col),
                )
                c_dev[:, col] = q_int.to(torch.uint8)
                q_col = q_int * s_cur + b_cur
                Q_dev[:, col] = q_col
                err = (w_col - q_col) / U1[j, j]
                if j + 1 < (i2 - i1):
                    W1[:, j + 1 :] -= err.unsqueeze(1) * U1[j, j + 1 :].unsqueeze(0)
                E1[:, j] = err
            if i2 < K:
                Wf[:, i2:] -= E1 @ U[i1:i2, i2:]

        num_mse += float((W_chunk_orig - Q_dev).pow(2).sum().item())
        den_mse += float(W_chunk_orig.pow(2).sum().item())

        c_cpu = c_dev.cpu().numpy()
        sb_cpu = sb_dev.cpu().numpy()

        # Verify 0.0-diff exact lossless reconstruction on this chunk (accounting only for GPU FTZ < 2^-126)
        s_f32 = (sb_cpu[:, :, 0].astype(np.uint32) << 16).view(np.float32)[:, :, None]
        b_f32 = (sb_cpu[:, :, 1].astype(np.uint32) << 16).view(np.float32)[:, :, None]
        rec = (c_cpu.reshape(rc, ng, 64).astype(np.float32) * s_f32 + b_f32).reshape(rc, K)
        q_dev_np = Q_dev.cpu().numpy()
        diff = np.abs(rec - q_dev_np)
        non_ftz = (np.abs(rec) >= _MIN_NORMAL_FP32) | (np.abs(q_dev_np) >= _MIN_NORMAL_FP32)
        assert not np.any(diff[non_ftz] != 0.0), (
            f"Lossless capture mismatch in affine6_g64: max_normal_diff={float(diff[non_ftz].max())}"
        )
        assert float(diff.max()) < _MIN_NORMAL_FP32, (
            f"Unexpected subnormal diff in affine6_g64: max_diff={float(diff.max())}"
        )

        codes_np[r0:r1] = c_cpu
        scales_np[r0:r1] = sb_cpu

    # Hard bit-exact invariants (P0.5)
    assert codes_np.shape == (N, K) and codes_np.dtype == np.uint8
    assert scales_np.shape == (N, ng, 2) and scales_np.dtype == np.uint16
    assert int(codes_np.max()) <= 63, f"AFFINE6 code out of range: max={codes_np.max()}"
    s_bits = scales_np[:, :, 0]
    b_bits = scales_np[:, :, 1]
    assert not np.any((s_bits & 0x7F80) == 0x7F80), "Non-finite BF16 scale detected!"
    assert not np.any((s_bits & 0x8000) != 0), "Negative or -0.0 BF16 scale detected!"
    assert not np.any((b_bits & 0x7F80) == 0x7F80), "Non-finite BF16 bias detected!"
    zero_g = s_bits == 0
    if np.any(zero_g):
        assert np.all(codes_np.reshape(N, ng, 64)[zero_g] == 0), "Non-zero code in zero-scale AFFINE6 group!"

    return codes_np, scales_np, num_mse / max(den_mse, 1e-30)


@torch.no_grad()
def quantize_affine6_g64_t_inline_capture(
    W: torch.Tensor,
    H: torch.Tensor,
    damp: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run exact Transposed Clipped GPTQ along K=12288 (`N=3072`, 48 output `g=64` groups)
    and DIRECTLY capture neuron-major `(codes_t_u8 [K, N], scales_t_u16 [K, N//64, 2], rel_mse)`.
    """
    dev = W.device
    N, K = int(W.shape[0]), int(W.shape[1])
    assert N % 256 == 0 and N % 64 == 0
    ng_out = N // 64
    qmax = 63.0

    dead_cpu, U_cpu, _ = prepare_cholesky_U(H, damp=damp)
    U = U_cpu.to(dev)
    W_orig = W.float()
    Wf = W_orig.clone()
    if bool(dead_cpu.any()):
        Wf[:, dead_cpu.to(dev)] = 0.0

    codes_t_dev = torch.zeros((K, N), device=dev, dtype=torch.uint8)
    scales_t_dev = torch.zeros((K, ng_out, 2), device=dev, dtype=torch.uint16)
    Q_dev = torch.empty_like(Wf)

    B = min(128, K)
    for i1 in range(0, K, B):
        i2 = min(i1 + B, K)
        W1 = Wf[:, i1:i2].clone()
        E1 = torch.empty_like(W1)
        U1 = U[i1:i2, i1:i2]
        for j in range(i2 - i1):
            col = i1 + j
            w_col = W1[:, j].reshape(ng_out, 64)
            s_bf, b_bf = _fit_affine6_group_bf16(w_col, h_diag_g=None, refit_iters=2)
            scales_t_dev[col, :, 0] = s_bf.squeeze(-1).view(torch.uint16)
            scales_t_dev[col, :, 1] = b_bf.squeeze(-1).view(torch.uint16)
            s = s_bf.float()
            b = b_bf.float()
            active = s > 0.0
            safe_s = torch.where(active, s, torch.ones_like(s))
            q_int = torch.where(
                active,
                torch.round((w_col - b) / safe_s).clamp(0.0, qmax),
                torch.zeros_like(w_col),
            )
            codes_t_dev[col, :] = q_int.reshape(N).to(torch.uint8)
            q_col = (q_int * s + b).reshape(N)
            Q_dev[:, col] = q_col
            err = (W1[:, j] - q_col) / U1[j, j]
            if j + 1 < (i2 - i1):
                W1[:, j + 1 :] -= err.unsqueeze(1) * U1[j, j + 1 :].unsqueeze(0)
            E1[:, j] = err
        if i2 < K:
            Wf[:, i2:] -= E1 @ U[i1:i2, i2:]

    mse_rel = float((W_orig - Q_dev).pow(2).sum().item() / max(W_orig.pow(2).sum().item(), 1e-30))
    codes_t_np = codes_t_dev.cpu().numpy()
    scales_t_np = scales_t_dev.cpu().numpy()

    # Hard bit-exact invariants (P0.5)
    assert codes_t_np.shape == (K, N) and codes_t_np.dtype == np.uint8
    assert scales_t_np.shape == (K, ng_out, 2) and scales_t_np.dtype == np.uint16
    assert int(codes_t_np.max()) <= 63, f"AFFINE6_T code out of range: max={codes_t_np.max()}"
    s_bits = scales_t_np[:, :, 0]
    b_bits = scales_t_np[:, :, 1]
    assert not np.any((s_bits & 0x7F80) == 0x7F80), "Non-finite BF16 scale detected in down_proj!"
    assert not np.any((s_bits & 0x8000) != 0), "Negative or -0.0 BF16 scale detected in down_proj!"
    assert not np.any((b_bits & 0x7F80) == 0x7F80), "Non-finite BF16 bias detected in down_proj!"
    zero_g = s_bits == 0
    if np.any(zero_g):
        assert np.all(codes_t_np.reshape(K, ng_out, 64)[zero_g] == 0), "Non-zero code in zero-scale down_proj group!"

    # Verify 0.0-diff exact lossless reconstruction vs GPTQ Q_dev (accounting only for GPU FTZ < 2^-126)
    s_f32 = (s_bits.astype(np.uint32) << 16).view(np.float32)[:, :, None]
    b_f32 = (b_bits.astype(np.uint32) << 16).view(np.float32)[:, :, None]
    rec_t = (codes_t_np.reshape(K, ng_out, 64).astype(np.float32) * s_f32 + b_f32).reshape(K, N)
    q_dev_np = Q_dev.cpu().numpy()
    diff = np.abs(rec_t.T - q_dev_np)
    non_ftz = (np.abs(rec_t.T) >= _MIN_NORMAL_FP32) | (np.abs(q_dev_np) >= _MIN_NORMAL_FP32)
    assert not np.any(diff[non_ftz] != 0.0), (
        f"Lossless capture mismatch in affine6_g64_t_inline: max_normal_diff={float(diff[non_ftz].max())}"
    )
    assert float(diff.max()) < _MIN_NORMAL_FP32, (
        f"Unexpected subnormal diff in affine6_g64_t_inline: max_diff={float(diff.max())}"
    )

    return codes_t_np, scales_t_np, mse_rel


# =============================================================================
# 6. Hessian Validation & Optional From-Scratch Collection
# =============================================================================
def validate_hessians_dir(
    hessians_dir: Path,
    specs: list[dict[str, Any]],
    calib_tokens_dir: Path | None,
) -> tuple[dict[str, torch.Tensor], Path, str]:
    """Validate pre-collected Hessian metadata, shapes, symmetry, finiteness & anti-leakage."""
    meta_path = hessians_dir / "hessians_meta.json"
    main_path = hessians_dir / "hessians_main.pt"
    down_dir = hessians_dir / "down_proj"
    for p in (meta_path, main_path, down_dir):
        if not p.exists():
            raise FileNotFoundError(f"Required Hessian artifact missing: {p}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    calib_src = str(meta.get("calib_source", ""))
    if "default_eval" in calib_src or not calib_src.endswith("default_calib.jsonl.gz"):
        raise ValueError(f"Hessian calibration provenance failed anti-leakage check: calib_source={calib_src!r}")
    if int(meta.get("rows", -1)) != 128 or int(meta.get("seq_len", -1)) != 512:
        raise ValueError(f"Unexpected Hessian corpus shape: rows={meta.get('rows')}, seq_len={meta.get('seq_len')}")
    if int(meta.get("total_tokens_in_out", -1)) != 65536:
        raise ValueError(f"Unexpected total_tokens_in_out={meta.get('total_tokens_in_out')} (expected 65536)")
    if int(meta.get("total_visits_recurrent", -1)) != 229376:
        raise ValueError(f"Unexpected total_visits_recurrent={meta.get('total_visits_recurrent')} (expected 229376)")
    if "96" not in str(meta.get("schedule", "")) or "32" not in str(meta.get("schedule", "")):
        raise ValueError(f"Unexpected Hessian schedule={meta.get('schedule')!r} (expected 96@K4 + 32@K2)")

    # Resolve calibration corpus SHA-256
    calib_sha = str(meta.get("calib_corpus_sha256", ""))
    cand_tokens_dirs = []
    if calib_tokens_dir is not None:
        cand_tokens_dirs.append(calib_tokens_dir)
    cand_tokens_dirs.append(hessians_dir.parent / "calib_tokens")
    cand_tokens_dirs.append(hessians_dir / "calib_tokens")
    for td in cand_tokens_dirs:
        tok_pt = td / "tokens.pt"
        tok_mf = td / "manifest.json"
        if tok_pt.exists():
            toks = torch.load(tok_pt, map_location="cpu", weights_only=True)
            assert tuple(toks.shape) == (128, 512), f"Unexpected tokens.pt shape: {tuple(toks.shape)}"
            computed_sha = hashlib.sha256(toks.numpy().tobytes()).hexdigest()
            if tok_mf.exists():
                tmf = json.loads(tok_mf.read_text(encoding="utf-8"))
                exp_sha = tmf.get("files", {}).get("tokens.pt", {}).get("ids_sha256", "")
                if exp_sha and exp_sha != computed_sha:
                    raise ValueError(f"calib tokens.pt SHA-256 mismatch: {computed_sha} != {exp_sha}")
            if calib_sha and calib_sha != computed_sha:
                raise ValueError(f"hessians_meta calib_corpus_sha256 mismatch: {calib_sha} != {computed_sha}")
            calib_sha = computed_sha
            break

    if len(calib_sha) != 64:
        raise ValueError(
            "Could not verify 64-hex `calib_corpus_sha256` from hessians_meta.json or calib_tokens/tokens.pt! "
            "Pass --calib-tokens <dir>."
        )

    hess_main: dict[str, torch.Tensor] = torch.load(main_path, map_location="cpu", weights_only=True)
    needed_keys = sorted({sp["hess_key"] for sp in specs})
    per_site = meta.get("per_site", {})

    for hk in needed_keys:
        if hk not in per_site:
            raise KeyError(f"Missing Hessian metadata entry for site {hk!r}")
        if hk.endswith(".mlp_down"):
            dp = down_dir / f"{hk}.pt"
            if not dp.exists():
                raise FileNotFoundError(f"Missing down_proj Hessian file: {dp}")
            if int(per_site[hk]["dim"]) != 12288:
                raise ValueError(f"Unexpected dim for {hk}: {per_site[hk]['dim']}")
        else:
            if hk not in hess_main:
                raise KeyError(f"Missing main Hessian tensor for site {hk!r}")
            H = hess_main[hk]
            exp_dim = int(per_site[hk]["dim"])
            if tuple(H.shape) != (exp_dim, exp_dim):
                raise ValueError(f"Hessian shape mismatch for {hk}: {tuple(H.shape)} != ({exp_dim}, {exp_dim})")
            if not torch.isfinite(H).all():
                raise ValueError(f"Non-finite entry in Hessian {hk}")
            sym_err = float((H - H.T).abs().max().item())
            if sym_err > 1e-4:
                raise ValueError(f"Hessian {hk} is not symmetric (max|H-H^T|={sym_err})")

    print(
        f"[Hessians Verified] {len(needed_keys)} unique sites validated "
        f"(main={len(hess_main)}, down_proj={len(list(down_dir.glob('*.pt')))}, "
        f"calib_corpus_sha256={calib_sha[:16]}...)",
        flush=True,
    )
    return hess_main, down_dir, calib_sha


def collect_hessians_fresh(
    model_dir: Path,
    work_hess_dir: Path,
    device: str,
) -> tuple[dict[str, torch.Tensor], Path, str]:
    """Collect calibrated input Hessians from scratch strictly on `default_calib.jsonl.gz` (96@K4+32@K2)."""
    tests_dir = REPO_ROOT / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    from dory2_pytorch_ref import Dory2Config, Dory2ForCausalLM
    from fitq.text import ingest as text_ingest
    from transformers import PreTrainedTokenizerFast

    work_hess_dir.mkdir(parents=True, exist_ok=True)
    down_dir = work_hess_dir / "down_proj"
    down_dir.mkdir(parents=True, exist_ok=True)
    calib_tok_dir = work_hess_dir / "calib_tokens"

    calib_src, is_bundled = text_ingest.default_calib_source()
    eval_src = text_ingest.default_eval_source()
    assert is_bundled and calib_src.endswith("default_calib.jsonl.gz"), calib_src
    assert Path(calib_src).resolve() != Path(eval_src).resolve()

    tok = PreTrainedTokenizerFast.from_pretrained(str(model_dir))
    text_ingest.ingest_calibration_text(
        calib_src,
        model_dir,
        calib_tok_dir,
        rows=128,
        seq_len=512,
        domain_weights=text_ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS,
        seed=42,
        tokenizer=tok,
    )
    calib_tokens: torch.Tensor = torch.load(calib_tok_dir / "tokens.pt", map_location="cpu", weights_only=True)
    calib_sha = hashlib.sha256(calib_tokens.numpy().tobytes()).hexdigest()

    dev = torch.device(device)
    cfg = Dory2Config.from_json(model_dir / "config.json")
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = Dory2ForCausalLM.from_pretrained(model_dir, device=dev, dtype=torch.bfloat16, build_lut=True)

    # Capture one primary weight per unique input site
    key_capture_map: dict[str, str] = {}
    H_acc: dict[str, torch.Tensor] = {}
    N_acc: dict[str, int] = {}
    seen_sites: set[str] = set()
    for wkey, wt in model.weights.items():
        sp = classify_dory2_5b6b_tensor(wkey, raw_cfg)
        if sp is None or sp["hess_key"] == "lm_head":
            continue
        hk = sp["hess_key"]
        if hk not in seen_sites:
            seen_sites.add(hk)
            key_capture_map[wkey] = hk
            in_dim = int(wt.shape[1])
            H_acc[hk] = torch.zeros((in_dim, in_dim), dtype=torch.float64, device="cpu")
            N_acc[hk] = 0
    H_acc["lm_head"] = torch.zeros((cfg.hidden_size, cfg.hidden_size), dtype=torch.float64, device="cpu")
    N_acc["lm_head"] = 0

    @torch.no_grad()
    def _hook(x: torch.Tensor, weight_key: str) -> torch.Tensor:
        hk = key_capture_map.get(weight_key)
        if hk is not None:
            xf = x.reshape(-1, x.shape[-1]).float()
            H_acc[hk].add_((xf.T @ xf).cpu().double())
            N_acc[hk] += int(xf.shape[0])
        return x

    t0 = time.time()
    for r_start, r_end, K_run in ((0, 96, 4), (96, 128, 2)):
        for r0 in range(r_start, r_end, 4):
            r1 = min(r_end, r0 + 4)
            h_final = model.forward(
                calib_tokens[r0:r1].to(dev), num_loops=K_run, act_quant_fn=_hook, return_hidden_only=True
            )
            hf = h_final.reshape(-1, h_final.shape[-1]).float()
            H_acc["lm_head"].add_((hf.T @ hf).cpu().double())
            N_acc["lm_head"] += int(hf.shape[0])
            if device == "mps":
                torch.mps.empty_cache()

    hess_main: dict[str, torch.Tensor] = {}
    per_site: dict[str, Any] = {}
    for hk in sorted(H_acc.keys()):
        H = H_acc[hk] / float(N_acc[hk])
        H = 0.5 * (H + H.T)
        per_site[hk] = {"dim": int(H.shape[0]), "n_tokens": int(N_acc[hk])}
        Hf = H.float()
        if hk.endswith(".mlp_down"):
            torch.save(Hf, down_dir / f"{hk}.pt")
        else:
            hess_main[hk] = Hf
        H_acc[hk] = torch.empty(0)

    torch.save(hess_main, work_hess_dir / "hessians_main.pt")
    (work_hess_dir / "hessians_meta.json").write_text(
        json.dumps(
            {
                "calib_source": calib_src,
                "calib_corpus_sha256": calib_sha,
                "rows": 128,
                "seq_len": 512,
                "schedule": CALIB_SCHEDULE,
                "total_tokens_in_out": 65536,
                "total_visits_recurrent": 229376,
                "capture_elapsed_s": time.time() - t0,
                "per_site": per_site,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return hess_main, down_dir, calib_sha


# =============================================================================
# 7. Binary Pack Writer & Independent On-Disk Integrity Verifier
# =============================================================================
def align_up(v: int, align: int = ALIGN_BYTES) -> int:
    return (v + align - 1) & ~(align - 1)


def write_aligned_array(f: Any, cursor: int, arr: np.ndarray, b3: Blake3Engine) -> tuple[int, int, int, str]:
    """Write contiguous array at 64-byte aligned offset; return (offset, nbytes, new_cursor, blake3_hex)."""
    arr_c = np.ascontiguousarray(arr)
    aligned = align_up(cursor, ALIGN_BYTES)
    if aligned > cursor:
        f.write(b"\x00" * (aligned - cursor))
    raw_view = memoryview(arr_c).cast("B")
    nbytes = len(raw_view)
    f.write(raw_view)
    digest = b3.hash_bytes(arr_c)
    return aligned, nbytes, aligned + nbytes, digest


def compute_source_weights_blake3(model_dir: Path, b3: Blake3Engine) -> str:
    """Deterministic BLAKE3 digest over all sorted `*.safetensors` source shards."""
    shards = sorted(
        (p for p in model_dir.iterdir() if p.is_file() and p.name.endswith(".safetensors") and len(p.name) > 12),
        key=lambda p: p.name,
    )
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {model_dir}")
    lines = ["hm_source_weights_blake3_v1\n"]
    for p in shards:
        lines.append(f"{p.name}\t{p.stat().st_size}\t{b3.hash_file(p)}\n")
    return b3.hash_bytes("".join(lines).encode("utf-8"))


def verify_calib_pack_on_disk(out_dir: Path, model_dir: Path, b3: Blake3Engine) -> dict[str, Any]:
    """Independently re-read and verify every single invariant of `hm_dory2_calib_v1` on disk."""
    mf_path = out_dir / "calib_manifest.json"
    bin_path = out_dir / "calib_tensors.bin"
    assert mf_path.exists() and bin_path.exists(), f"Missing pack files in {out_dir}"

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    assert mf["format"] == CALIB_FORMAT_VERSION
    assert mf["target_mode"] == TARGET_MODE
    assert mf["calib_schedule"] == CALIB_SCHEDULE
    assert isinstance(mf["hessian_damp"], (int, float)) and math.isfinite(mf["hessian_damp"]) and mf["hessian_damp"] > 0.0
    assert mf["sign_algo"] == SIGN_ALGO
    assert mf["codebook_id"] == CODEBOOK_ID
    assert mf["source_config_blake3"] == b3.hash_file(model_dir / "config.json")
    assert mf["source_weights_blake3"] == compute_source_weights_blake3(model_dir, b3)
    assert mf["tokenizer_blake3"] == b3.hash_file(model_dir / "tokenizer.json")
    corpus_sha = str(mf["calib_corpus_sha256"])
    assert len(corpus_sha) == 64 and all(c in "0123456789abcdef" for c in corpus_sha)

    disk_bin_b3 = b3.hash_file(bin_path)
    assert mf["tensors_bin_blake3"] == disk_bin_b3, (
        f"tensors_bin_blake3 mismatch: manifest={mf['tensors_bin_blake3']} vs disk={disk_bin_b3}"
    )

    tensors = mf["tensors"]
    assert len(tensors) == 262, f"Expected 262 quantized tensors, got {len(tensors)}"
    counts = {"rht128_lm5_g128": 0, "affine6_g64": 0, "affine6_g64_t_inline": 0}
    bin_size = bin_path.stat().st_size
    assert bin_size % ALIGN_BYTES == 0

    with open(bin_path, "rb") as f:
        for e in tensors:
            dt = e["dtype"]
            counts[dt] += 1
            N, K = int(e["shape"][0]), int(e["shape"][1])
            c_off, c_len = int(e["codes_offset"]), int(e["codes_bytes"])
            s_off, s_len = int(e["scales_offset"]), int(e["scales_bytes"])
            assert c_off % ALIGN_BYTES == 0 and s_off % ALIGN_BYTES == 0
            assert c_off + c_len <= bin_size and s_off + s_len <= bin_size
            assert c_len == N * K

            f.seek(c_off)
            c_raw = np.frombuffer(f.read(c_len), dtype=np.uint8)
            assert b3.hash_bytes(c_raw) == e["codes_blake3"], f"codes_blake3 mismatch on {e['src_name']}"

            f.seek(s_off)
            s_raw = np.frombuffer(f.read(s_len), dtype=np.uint16)
            assert b3.hash_bytes(s_raw) == e["scales_blake3"], f"scales_blake3 mismatch on {e['src_name']}"

            if dt == "rht128_lm5_g128":
                assert int(e["group_size"]) == 128
                assert e["site"] in SITE_ID_MAP
                assert int(e["rht_seed"]) != 0
                assert s_len == N * (K // 128) * 2
                assert int(c_raw.max()) <= 31
                assert not np.any((s_raw & 0x7C00) == 0x7C00)
                assert not np.any((s_raw & 0x8000) != 0)
            elif dt == "affine6_g64":
                assert int(e["group_size"]) == 64
                assert e["site"] == "" and int(e["rht_seed"]) == 0
                assert s_len == N * (K // 64) * 4
                assert int(c_raw.max()) <= 63
                sb = s_raw.reshape(N, K // 64, 2)
                assert not np.any((sb[:, :, 0] & 0x7F80) == 0x7F80)
                assert not np.any((sb[:, :, 0] & 0x8000) != 0)
                assert not np.any((sb[:, :, 1] & 0x7F80) == 0x7F80)
            elif dt == "affine6_g64_t_inline":
                assert int(e["group_size"]) == 64
                assert e["site"] == "" and int(e["rht_seed"]) == 0
                assert s_len == K * (N // 64) * 4
                assert int(c_raw.max()) <= 63
                sb = s_raw.reshape(K, N // 64, 2)
                assert not np.any((sb[:, :, 0] & 0x7F80) == 0x7F80)
                assert not np.any((sb[:, :, 0] & 0x8000) != 0)
                assert not np.any((sb[:, :, 1] & 0x7F80) == 0x7F80)

    assert counts == {"rht128_lm5_g128": 125, "affine6_g64": 114, "affine6_g64_t_inline": 23}, counts
    return {
        "verified": True,
        "counts": counts,
        "tensors_bin_bytes": bin_size,
        "tensors_bin_blake3": disk_bin_b3,
        "source_config_blake3": mf["source_config_blake3"],
        "tokenizer_blake3": mf["tokenizer_blake3"],
        "calib_corpus_sha256": mf["calib_corpus_sha256"],
    }


# =============================================================================
# 8. Main Calibration Driver
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                    help="Source BF16 Dory 2.0 4B safetensors directory")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="Destination directory for `calib_manifest.json` + `calib_tensors.bin`")
    ap.add_argument("--hessians-dir", type=Path, default=None,
                    help="Optional pre-collected calibrated Hessians directory (validated before reuse)")
    ap.add_argument("--calib-tokens", type=Path, default=None,
                    help="Optional directory containing calibration `tokens.pt` & `manifest.json`")
    ap.add_argument("--collect-hessians", action="store_true",
                    help="Collect calibrated Hessians from scratch if --hessians-dir is omitted")
    ap.add_argument("--device", default="mps", help="Compute device for LDLQ/GPTQ (default: mps)")
    ap.add_argument("--damp", type=float, default=0.01, help="Relative Hessian damping (default: 0.01)")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write on-disk pack verification")
    args = ap.parse_args()

    t_start = time.time()
    verify_rht_sign_vectorization()
    b3 = Blake3Engine()
    print(
        f"[dory2_calibrate] Initialized {CALIB_FORMAT_VERSION} ({TARGET_MODE}) | "
        f"BLAKE3={b3.backend} | device={args.device} | damp={args.damp}",
        flush=True,
    )

    cfg_path = args.model_dir / "config.json"
    tok_path = args.model_dir / "tokenizer.json"
    idx_path = args.model_dir / "model.safetensors.index.json"
    for p in (cfg_path, tok_path, idx_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required model file: {p}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    # Build deterministic sorted list of all 262 quantized source tensors
    specs: list[dict[str, Any]] = []
    for name in sorted(weight_map.keys()):
        sp = classify_dory2_5b6b_tensor(name, cfg)
        if sp is not None:
            specs.append(sp)

    c_lm5 = sum(1 for s in specs if s["dtype"] == "rht128_lm5_g128")
    c_a6 = sum(1 for s in specs if s["dtype"] == "affine6_g64")
    c_dn = sum(1 for s in specs if s["dtype"] == "affine6_g64_t_inline")
    assert (c_lm5, c_a6, c_dn) == (125, 114, 23), f"Unexpected tensor counts: {(c_lm5, c_a6, c_dn)}"
    print(
        f"[Plan] {len(specs)} quantized source tensors: "
        f"rht128_lm5_g128={c_lm5}, affine6_g64={c_a6}, affine6_g64_t_inline={c_dn}",
        flush=True,
    )

    # Load or collect calibrated input Hessians
    if args.hessians_dir is not None:
        hess_main, down_dir, calib_sha = validate_hessians_dir(args.hessians_dir, specs, args.calib_tokens)
    elif args.collect_hessians:
        hess_main, down_dir, calib_sha = collect_hessians_fresh(
            args.model_dir, args.out_dir / "_hessians_work", args.device
        )
    else:
        raise ValueError("Provide --hessians-dir <path> (to reuse verified Hessians) or --collect-hessians.")

    # Load source BF16 weights grouped by shard for fast sequential disk reads
    t_ld = time.time()
    by_shard: dict[str, list[str]] = {}
    for sp in specs:
        by_shard.setdefault(weight_map[sp["src_name"]], []).append(sp["src_name"])
    src_weights: dict[str, torch.Tensor] = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(args.model_dir / shard), framework="pt", device="cpu") as sf:
            for nm in names:
                t = sf.get_tensor(nm)
                assert t.dtype == torch.bfloat16, f"Expected BF16 source weight for {nm}, got {t.dtype}"
                src_weights[nm] = t
    print(f"[Weights] Loaded {len(src_weights)} BF16 source weights in {time.time() - t_ld:.2f}s", flush=True)

    # Precompute frozen LM5 codebook & midpoints on compute device
    dev = torch.device(args.device)
    lm5_levels = torch.tensor(LM5_V1_CODEBOOK, dtype=torch.float32, device=dev)
    lm5_thresholds = 0.5 * (lm5_levels[:-1] + lm5_levels[1:])

    # Shared-input Cholesky caches (critical: vkqz shares 1 RHT-128 Cholesky; qkv shares 1!)
    chol_rht_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    chol_unrot_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get_rht_chol(hk: str, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ck = (hk, seed)
        if ck not in chol_rht_cache:
            H = hess_main[hk]
            K = int(H.shape[0])
            d_cpu = torch.from_numpy(hm_rht_signs_vec(seed, K))
            H_rot = apply_rht128_hessian(H, d_cpu)
            dead, U, h_diag = prepare_cholesky_U(H_rot, damp=args.damp)
            del H_rot
            chol_rht_cache[ck] = (d_cpu, dead, U, h_diag)
        return chol_rht_cache[ck]

    def get_unrot_chol(hk: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hk not in chol_unrot_cache:
            chol_unrot_cache[hk] = prepare_cholesky_U(hess_main[hk], damp=args.damp)
        return chol_unrot_cache[hk]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "calib_tensors.bin"
    mf_path = args.out_dir / "calib_manifest.json"
    tmp_bin_path = args.out_dir / ".calib_tensors.bin.tmp"

    manifest_entries: list[dict[str, Any]] = []
    mse_by_dtype: dict[str, list[float]] = {"rht128_lm5_g128": [], "affine6_g64": [], "affine6_g64_t_inline": []}
    cursor = 0
    t_q0 = time.time()

    with open(tmp_bin_path, "wb") as bf:
        for idx, sp in enumerate(specs):
            name = sp["src_name"]
            dt = sp["dtype"]
            hk = sp["hess_key"]
            W_cpu = src_weights[name]
            N, K = int(W_cpu.shape[0]), int(W_cpu.shape[1])
            W_dev = W_cpu.to(dev)

            if dt == "rht128_lm5_g128":
                rht_chol = get_rht_chol(hk, int(sp["rht_seed"]))
                codes_np, scales_np, mse_rel = quantize_rht128_lm5_g128_capture(
                    W_dev, rht_chol, lm5_levels, lm5_thresholds
                )
            elif dt == "affine6_g64":
                unrot_chol = get_unrot_chol(hk)
                codes_np, scales_np, mse_rel = quantize_affine6_g64_capture(W_dev, unrot_chol)
            elif dt == "affine6_g64_t_inline":
                H_dn = torch.load(down_dir / f"{hk}.pt", map_location="cpu", weights_only=True)
                codes_np, scales_np, mse_rel = quantize_affine6_g64_t_inline_capture(
                    W_dev, H_dn, damp=args.damp
                )
                del H_dn
            else:
                raise ValueError(f"Unsupported dtype: {dt}")

            mse_by_dtype[dt].append(mse_rel)
            c_off, c_len, cursor, c_b3 = write_aligned_array(bf, cursor, codes_np, b3)
            s_off, s_len, cursor, s_b3 = write_aligned_array(bf, cursor, scales_np, b3)

            manifest_entries.append({
                "src_name": name,
                "dtype": dt,
                "shape": [N, K],
                "group_size": int(sp["group_size"]),
                "site": sp["site"],
                "rht_seed": int(sp["rht_seed"]),
                "codes_offset": c_off,
                "codes_bytes": c_len,
                "scales_offset": s_off,
                "scales_bytes": s_len,
                "codes_blake3": c_b3,
                "scales_blake3": s_b3,
            })

            del W_dev, codes_np, scales_np
            src_weights[name] = torch.empty(0)
            if (idx + 1) % 16 == 0 or dt == "affine6_g64_t_inline" or (idx + 1) == len(specs):
                if args.device == "mps":
                    torch.mps.empty_cache()
                sqnr_db = -10.0 * math.log10(max(mse_rel, 1e-12))
                print(
                    f"  [{idx + 1:3d}/{len(specs)}] {dt:20s} {name:48s} "
                    f"[{N}x{K}] SQNR={sqnr_db:5.2f}dB ({time.time() - t_q0:6.1f}s)",
                    flush=True,
                )

        # Pad final file size to 64-byte alignment
        final_size = align_up(cursor, ALIGN_BYTES)
        if final_size > cursor:
            bf.write(b"\x00" * (final_size - cursor))

    os.replace(tmp_bin_path, bin_path)
    t_h0 = time.time()
    src_cfg_b3 = b3.hash_file(cfg_path)
    src_weights_b3 = compute_source_weights_blake3(args.model_dir, b3)
    tok_b3 = b3.hash_file(tok_path)
    bin_b3 = b3.hash_file(bin_path)

    manifest = {
        "format": CALIB_FORMAT_VERSION,
        "target_mode": TARGET_MODE,
        "source_config_blake3": src_cfg_b3,
        "source_weights_blake3": src_weights_b3,
        "tokenizer_blake3": tok_b3,
        "calib_corpus_sha256": calib_sha,
        "calib_schedule": CALIB_SCHEDULE,
        "hessian_damp": float(args.damp),
        "sign_algo": SIGN_ALGO,
        "codebook_id": CODEBOOK_ID,
        "tensors_bin_blake3": bin_b3,
        "tensors": manifest_entries,
    }
    tmp_mf_path = args.out_dir / ".calib_manifest.json.tmp"
    tmp_mf_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf_path, mf_path)

    print(
        f"\n[Written] {bin_path} ({bin_path.stat().st_size / (1024**3):.3f} GiB, "
        f"BLAKE3={bin_b3}, hash_time={time.time() - t_h0:.2f}s)",
        flush=True,
    )
    for dt, vals in mse_by_dtype.items():
        mean_sqnr = -10.0 * math.log10(max(sum(vals) / len(vals), 1e-12))
        print(f"  Mean unweighted SQNR [{dt:20s}] ({len(vals):3d} tensors): {mean_sqnr:.2f} dB", flush=True)

    if not args.no_verify:
        t_v0 = time.time()
        vrep = verify_calib_pack_on_disk(args.out_dir, args.model_dir, b3)
        print(
            f"[Verified On-Disk Pack] PASS in {time.time() - t_v0:.2f}s | "
            f"counts={vrep['counts']} | bin_blake3={vrep['tensors_bin_blake3'][:16]}...",
            flush=True,
        )

    print(f"[dory2_calibrate] COMPLETE in {time.time() - t_start:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
