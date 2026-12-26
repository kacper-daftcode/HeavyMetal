#!/usr/bin/env python3
"""Production Offline Hessian Calibrator & HMQ ABI v2 Converter for Mistral 5 Nano
(`NemoChonk-Nano-95B-A7B-Preview`, winning `Cand_C2_5b6b_Head6b` recipe).

Produces the exact HMQ ABI v2 `--mode 5b6b` checkpoint (`weights.hmq`, `vision.hmq`,
`embed.bin`, `params.json`, `tekken.json`, `manifest.json` with BLAKE3-256 checksums)
with ZERO double quantization:
  - 297 dense trunk + MTP non-w2 projections -> `RHT128_LM5_G128` LDLQ (`damp=0.01`, `g=128`,
    `lm5_v1` 32-entry Gaussian Lloyd-Max codebook, `hm_rht_sign_v1` + `nemochonk_rht128_seed`,
    nonnegative finite IEEE FP16 scales) — fused into 183 Shared-X HMQ tensors.
  - 33 sparse `clamped_relu2` `w2` projections (4 DenseFFN + 28 Shared MoE + 1 MTP Shared) ->
    unrotated Transposed Clipped GPTQ `AFFINE6_G64_T_INLINE` (`damp=0.01`, `g=64` along `N=3072`),
    preserving 100% of ~85% ReLU^2 sparsity.
  - 1 unembedding `lm_head` (`output.weight` [262144, 3072]) -> Clipped Sequential GPTQ
    `AFFINE6_G64` (`damp=0.01`, `g=64`, BF16 `{scale, bias}`), unless `--head-bf16`.
  - All 29 routed MoE layers (46.22 GiB native OCP MXFP4):
      * `experts_w1` `[512, 4096, 768]`: untouched native `MXFP4_G32`
      * `experts_w2` `[512, 768, 4096]`: bit-exact neuron-major transposed `MXFP4_G32_T` (0.0 diff)
  - Pixtral Vision Encoder (`vision.hmq`, 3.11 GiB): 100% lossless BF16.
  - Token Embeddings (`embed.bin`, 1.50 GiB): 100% lossless BF16 CPU-mmap (0 B GPU RAM).

Total calibrated dense source tensors = 297 + 33 + 1 = 331 (330 with `--head-bf16`).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import shutil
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


REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from nemochonk_pytorch_ref import (
    NemoChonkConfig,
    NemoChonkModel,
    tokenize_with_mistral_common,
)
from eval_nemochonk_quant_gate import (
    CALIB_CORPUS_RAW,
    EVAL_CORPUS_RAW,
)


# =============================================================================
# 1. Frozen HMQ ABI v2 Constants (Bit-Exact with include/hm/quant_spec.hpp)
# =============================================================================
CALIB_FORMAT_VERSION = "hm_nemochonk_calib_v1"
TARGET_MODE = "5b6b"
CALIB_SCHEDULE = "16x256_6domain_trunk+mtp"
SIGN_ALGO = "hm_rht_sign_v1"
CODEBOOK_ID = "lm5_v1"
ALIGN_BYTES = 64
MTP_BLOCK_IDX = 40

DEFAULT_SRC_DIR = Path(
    os.environ.get(
        "HM_NEMOCHONK_DIR",
        Path.home() / "dev" / "models" / "NemoChonk-Nano-95B-A7B-Preview",
    )
)
DEFAULT_HM_BIN = Path(os.environ.get("HM_BIN", REPO_ROOT / "build" / "hm"))

SITE_ID_MAP: dict[str, int] = {
    "mixer_in": 1,
    "mixer_out": 2,
    "idx_qin": 3,
    "ffn_in": 4,
    "shortcut_in": 5,
    "latent_up_in": 6,
    "mtp_linear_in": 7,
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

_MIN_NORMAL_FP32 = 1.1754943508222875e-38  # exact 2^-126
_MAX_FINITE_BF16 = 3.38953139e38


def hm_rht_sign_v1(seed: int, k: int) -> float:
    """Exact scalar reference matching `include/hm/quant_spec.hpp` (`hm::rht_sign`)."""
    h = ((seed ^ ((k * 0x9E3779B9) & 0xFFFFFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return 1.0 if ((h ^ (h >> 16)) & 1) else -1.0


def hm_rht_signs_vec(seed: int, K: int) -> np.ndarray:
    """Vectorized NumPy uint32 `hm_rht_sign_v1` returning float32 array [K]."""
    ks = np.arange(K, dtype=np.uint32)
    s = np.uint32(seed & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (s ^ (ks * np.uint32(0x9E3779B9))) * np.uint32(0x85EBCA6B)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
        bits = (h ^ (h >> np.uint32(16))) & np.uint32(1)
    return np.where(bits != 0, 1.0, -1.0).astype(np.float32)


def nemochonk_rht128_seed(block_idx: int, site: str) -> int:
    """Exact frozen deterministic RHT-128 seed matching `hm::nemochonk_rht128_seed`."""
    if site not in SITE_ID_MAP:
        raise ValueError(f"Unknown NemoChonk RHT site: {site!r}")
    site_id = SITE_ID_MAP[site]
    seed = (
        0x4E430000
        ^ ((block_idx * 0x9E3779B1) & 0xFFFFFFFF)
        ^ ((site_id * 0x85EBCA77) & 0xFFFFFFFF)
    ) & 0xFFFFFFFF
    return int(seed if seed != 0 else 1)


def verify_rht_sign_vectorization() -> None:
    test_seeds = [
        1,
        0x4E430000,
        nemochonk_rht128_seed(0, "mixer_in"),
        nemochonk_rht128_seed(3, "idx_qin"),
        nemochonk_rht128_seed(17, "shortcut_in"),
        nemochonk_rht128_seed(40, "mtp_linear_in"),
    ]
    for sd in test_seeds:
        vec = hm_rht_signs_vec(sd, 1800)
        for k in range(1800):
            if float(vec[k]) != hm_rht_sign_v1(sd, k):
                raise AssertionError(f"hm_rht_sign_v1 mismatch at seed=0x{sd:08x}, k={k}")


# =============================================================================
# 2. Authentic BLAKE3-256 Engine (HeavyMetal NEON C++ / python blake3 / pure-Py)
# =============================================================================
class _PurePythonBlake3:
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
        cls, cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int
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
    def __init__(self) -> None:
        self._backend = "pure_python"
        self._py_blake3 = None
        self._lib = None

        try:
            import blake3 as _b3  # type: ignore

            self._py_blake3 = _b3
            self._backend = "python_blake3"
            self._self_test()
            return
        except Exception:
            pass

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
            if (std::ferror(f)) { std::fclose(f); return -2; }
            break;
        }
    }
    std::fclose(f);
    hm::Hash256 h = hasher.finalize();
    std::memcpy(out32, h.bytes.data(), 32);
    return 0;
}
}
'''
            with tempfile.TemporaryDirectory(prefix="hm_b3_build_") as td:
                wrap_cpp = Path(td) / "wrap.cpp"
                wrap_cpp.write_text(wrapper_code, encoding="utf-8")
                tmp_dylib = cache_dir / f".tmp_libhm_blake3_{os.getpid()}.dylib"
                cmd = [
                    "clang++", "-O3", "-std=c++20", "-shared", "-fPIC",
                    f"-I{inc_dir}", str(src_cpp), str(wrap_cpp), "-o", str(tmp_dylib),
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
        assert self.hash_bytes(b"") == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        assert self.hash_bytes(b"abc") == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"


# =============================================================================
# 3. Exact 331-Tensor NemoChonk 5b6b Classification (Matches model_spec.cpp)
# =============================================================================
def build_nemochonk_5b6b_specs(
    cfg: NemoChonkConfig,
    weights: dict[str, torch.Tensor],
    *,
    head_bf16: bool = False,
    include_mtp: bool = True,
) -> list[dict[str, Any]]:
    """Return exact ordered specs for all calibrated NemoChonk 5b6b dense source tensors."""
    specs: list[dict[str, Any]] = []

    def add(src_name: str, dtype: str, group_size: int, site: str, rht_seed: int, hess_key: str) -> None:
        w = weights[src_name]
        specs.append({
            "src_name": src_name,
            "dtype": dtype,
            "shape": [int(w.shape[0]), int(w.shape[1])],
            "group_size": group_size,
            "site": site,
            "rht_seed": rht_seed,
            "hess_key": hess_key,
        })

    for block in cfg.blocks:
        b = block.block_idx
        mp = f"layers.{block.mixer_sublayer_idx}"
        if block.is_gdp:
            s_in = nemochonk_rht128_seed(b, "mixer_in")
            s_out = nemochonk_rht128_seed(b, "mixer_out")
            for proj in ("wq", "wk", "wv", "wo_gate"):
                add(f"{mp}.attention.{proj}.weight", "rht128_lm5_g128", 128, "mixer_in", s_in, f"B{b}.gdp_in")
            add(f"{mp}.attention.wo.weight", "rht128_lm5_g128", 128, "mixer_out", s_out, f"B{b}.gdp_out")
        else:
            s_in = nemochonk_rht128_seed(b, "mixer_in")
            s_out = nemochonk_rht128_seed(b, "mixer_out")
            s_idx = nemochonk_rht128_seed(b, "idx_qin")
            for proj in ("wq", "wk", "wv"):
                add(f"{mp}.attention.{proj}.weight", "rht128_lm5_g128", 128, "mixer_in", s_in, f"B{b}.dsa_in")
            add(f"{mp}.attention.wo.weight", "rht128_lm5_g128", 128, "mixer_out", s_out, f"B{b}.dsa_out")
            add(f"{mp}.attention.indexer.wq_b.weight", "rht128_lm5_g128", 128, "idx_qin", s_idx, f"B{b}.idx_qin")

        if block.is_dense_ffn:
            assert block.ffn_sublayer_idx is not None
            fp = f"layers.{block.ffn_sublayer_idx}"
            s_ffn = nemochonk_rht128_seed(b, "ffn_in")
            add(f"{fp}.ffn.ffn.w1.weight", "rht128_lm5_g128", 128, "ffn_in", s_ffn, f"B{b}.dense_w1")
            add(f"{fp}.ffn.ffn.w2.weight", "affine6_g64_t_inline", 64, "", 0, f"B{b}.dense_w2")
        elif block.is_moe:
            s_ffn = nemochonk_rht128_seed(b, "ffn_in")
            s_sc = nemochonk_rht128_seed(b, "shortcut_in")
            s_up = nemochonk_rht128_seed(b, "latent_up_in")
            add(f"{mp}.shared_experts.w1.weight", "rht128_lm5_g128", 128, "ffn_in", s_ffn, f"B{b}.sh_w1")
            add(f"{mp}.shared_experts.w2.weight", "affine6_g64_t_inline", 64, "", 0, f"B{b}.sh_w2")
            add(f"{mp}.routed_expert_down_proj.weight", "rht128_lm5_g128", 128, "shortcut_in", s_sc, f"B{b}.moe_down")
            add(f"{mp}.routed_expert_up_proj.weight", "rht128_lm5_g128", 128, "latent_up_in", s_up, f"B{b}.moe_up")

    if not head_bf16:
        add("output.weight", "affine6_g64", 64, "", 0, "lm_head")

    if include_mtp and cfg.mtp_n_layers > 0:
        mb = MTP_BLOCK_IDX
        mp = "mtp_layers.0"
        add("mtp_linear.weight", "rht128_lm5_g128", 128, "mtp_linear_in",
            nemochonk_rht128_seed(mb, "mtp_linear_in"), "MTP.mtp_linear")
        s_in = nemochonk_rht128_seed(mb, "mixer_in")
        for proj in ("wq", "wk", "wv"):
            add(f"{mp}.attention.{proj}.weight", "rht128_lm5_g128", 128, "mixer_in", s_in, "MTP.dsa_in")
        add(f"{mp}.attention.wo.weight", "rht128_lm5_g128", 128, "mixer_out",
            nemochonk_rht128_seed(mb, "mixer_out"), "MTP.dsa_out")
        add(f"{mp}.attention.indexer.wq_b.weight", "rht128_lm5_g128", 128, "idx_qin",
            nemochonk_rht128_seed(mb, "idx_qin"), "MTP.idx_qin")
        add(f"{mp}.shared_experts.w1.weight", "rht128_lm5_g128", 128, "ffn_in",
            nemochonk_rht128_seed(mb, "ffn_in"), "MTP.sh_w1")
        add(f"{mp}.shared_experts.w2.weight", "affine6_g64_t_inline", 64, "", 0, "MTP.sh_w2")
        add(f"{mp}.routed_expert_down_proj.weight", "rht128_lm5_g128", 128, "shortcut_in",
            nemochonk_rht128_seed(mb, "shortcut_in"), "MTP.moe_down")
        add(f"{mp}.routed_expert_up_proj.weight", "rht128_lm5_g128", 128, "latent_up_in",
            nemochonk_rht128_seed(mb, "latent_up_in"), "MTP.moe_up")

    return specs


# =============================================================================
# 4. Exact Orthogonal RHT-128 & FP64 Cholesky Utilities
# =============================================================================
@lru_cache(maxsize=4)
def hadamard_matrix(n: int) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def apply_rht128_weights(W: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    n_out, K = W.shape
    assert K % 128 == 0
    H128 = hadamard_matrix(128).to(device=W.device, dtype=torch.float32)
    df = d.to(device=W.device, dtype=torch.float32)
    return ((W.float() * df).reshape(n_out, K // 128, 128) @ H128).reshape(n_out, K)


def apply_rht128_hessian(H: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    K = int(H.shape[0])
    assert K % 128 == 0
    nb = K // 128
    H64 = H.cpu().double()
    d64 = d.cpu().double()
    H128 = hadamard_matrix(128)
    Hd = H64 * d64.unsqueeze(1) * d64.unsqueeze(0)
    tmp = (H128 @ Hd.reshape(nb, 128, K)).reshape(K, nb, 128)
    out = (tmp @ H128).reshape(K, K)
    return 0.5 * (out + out.T)


def prepare_cholesky_U(H: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Hc = H.cpu().double().clone()
    Hc = 0.5 * (Hc + Hc.T)
    diag = torch.diagonal(Hc)
    dead = diag <= 0.0
    live = ~dead
    if bool(dead.any()):
        Hc[dead, :] = 0.0
        Hc[:, dead] = 0.0
    mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=torch.float64)
    for mult in (1.0, 3.0, 10.0, 50.0):
        Ht = Hc.clone()
        Ht.diagonal().add_(damp * mult * mean_live)
        if bool(dead.any()):
            Ht[dead, dead] = 1.0
        try:
            L = torch.linalg.cholesky(Ht)
            Hinv = torch.cholesky_inverse(L)
            U = torch.linalg.cholesky(Hinv, upper=True).float()
            h_diag = torch.diagonal(Ht).float()
            return dead, U, h_diag
        except RuntimeError:
            continue
    raise RuntimeError("Cholesky failed even with 50x damping")


def _sanitize_fp16_nonneg(s_f32: torch.Tensor) -> torch.Tensor:
    s_clamped = torch.nan_to_num(s_f32, nan=0.0, posinf=65504.0, neginf=0.0).clamp(0.0, 65504.0)
    s_fp16 = s_clamped.to(torch.float16)
    return torch.where(s_fp16 > 0.0, s_fp16, torch.zeros_like(s_fp16))


def _sanitize_bf16_scale(s_f32: torch.Tensor) -> torch.Tensor:
    s_bf16 = s_f32.clamp(0.0, _MAX_FINITE_BF16).to(torch.bfloat16)
    return torch.where(s_bf16.float() >= _MIN_NORMAL_FP32, s_bf16, torch.zeros_like(s_bf16))


def _sanitize_bf16_bias(b_f32: torch.Tensor) -> torch.Tensor:
    b_bf16 = b_f32.clamp(-_MAX_FINITE_BF16, _MAX_FINITE_BF16).to(torch.bfloat16)
    return torch.where(b_bf16.float().abs() >= _MIN_NORMAL_FP32, b_bf16, torch.zeros_like(b_bf16))


# =============================================================================
# 5. Exact Lossless-Capture Quantizers (Bit-Exact with eval_nemochonk_quant_gate)
# =============================================================================
@torch.no_grad()
def _fit_lm5_group_scale_fp16(
    Wg: torch.Tensor,
    levels: torch.Tensor,
    thresholds: torch.Tensor,
    h_diag_g: torch.Tensor | None = None,
    refit_iters: int = 3,
) -> torch.Tensor:
    wf = Wg.float()
    hw = (
        h_diag_g.to(device=wf.device, dtype=torch.float32).clamp_min(0.0).unsqueeze(0)
        if h_diag_g is not None
        else None
    )
    if hw is not None and float(hw.sum().item()) <= 0.0:
        hw = None
    is_zero = wf.abs().amax(dim=-1, keepdim=True) == 0.0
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

    mse_rel = float((W_rot_orig - Q_rot).pow(2).sum().item() / max(W_rot_orig.pow(2).sum().item(), 1e-30))
    codes_np = codes_u8.cpu().numpy()
    scales_np = scales_u16.cpu().numpy()

    assert codes_np.shape == (N, K) and codes_np.dtype == np.uint8
    assert scales_np.shape == (N, ng) and scales_np.dtype == np.uint16
    assert int(codes_np.max()) <= 31
    assert not np.any((scales_np & 0x7C00) == 0x7C00)
    assert not np.any((scales_np & 0x8000) != 0)
    zero_g = scales_np == 0
    if np.any(zero_g):
        assert np.all(codes_np.reshape(N, ng, 128)[zero_g] == 0)

    # Zero-double-quantization exactness verification
    lm5_np = np.asarray(LM5_V1_CODEBOOK, dtype=np.float32)
    sc_f32 = scales_np.view(np.float16).astype(np.float32)[:, :, None]
    rec_rot = (lm5_np[codes_np.reshape(N, ng, 128)] * sc_f32).reshape(N, K)
    q_rot_np = Q_rot.cpu().numpy()
    diff = np.abs(rec_rot - q_rot_np)
    non_ftz = (np.abs(rec_rot) >= _MIN_NORMAL_FP32) | (np.abs(q_rot_np) >= _MIN_NORMAL_FP32)
    assert not np.any(diff[non_ftz] != 0.0), f"Lossless capture mismatch in LM5: {float(diff[non_ftz].max())}"
    assert float(diff.max()) < _MIN_NORMAL_FP32
    return codes_np, scales_np, mse_rel


@torch.no_grad()
def quantize_affine6_g64_capture(
    W: torch.Tensor,
    unrot_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    max_rows: int = 16384,
) -> tuple[np.ndarray, np.ndarray, float]:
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
        s_f32 = (sb_cpu[:, :, 0].astype(np.uint32) << 16).view(np.float32)[:, :, None]
        b_f32 = (sb_cpu[:, :, 1].astype(np.uint32) << 16).view(np.float32)[:, :, None]
        rec = (c_cpu.reshape(rc, ng, 64).astype(np.float32) * s_f32 + b_f32).reshape(rc, K)
        q_dev_np = Q_dev.cpu().numpy()
        diff = np.abs(rec - q_dev_np)
        non_ftz = (np.abs(rec) >= _MIN_NORMAL_FP32) | (np.abs(q_dev_np) >= _MIN_NORMAL_FP32)
        assert not np.any(diff[non_ftz] != 0.0)
        assert float(diff.max()) < _MIN_NORMAL_FP32
        codes_np[r0:r1] = c_cpu
        scales_np[r0:r1] = sb_cpu

    assert int(codes_np.max()) <= 63
    s_bits = scales_np[:, :, 0]
    b_bits = scales_np[:, :, 1]
    assert not np.any((s_bits & 0x7F80) == 0x7F80)
    assert not np.any((s_bits & 0x8000) != 0)
    assert not np.any((b_bits & 0x7F80) == 0x7F80)
    return codes_np, scales_np, num_mse / max(den_mse, 1e-30)


@torch.no_grad()
def quantize_affine6_g64_t_inline_capture(
    W: torch.Tensor,
    unrot_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, float]:
    dev = W.device
    N, K = int(W.shape[0]), int(W.shape[1])
    assert N % 256 == 0 and N % 64 == 0
    ng_out = N // 64
    qmax = 63.0

    dead_cpu, U_cpu, _ = unrot_chol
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

    assert codes_t_np.shape == (K, N) and codes_t_np.dtype == np.uint8
    assert scales_t_np.shape == (K, ng_out, 2) and scales_t_np.dtype == np.uint16
    assert int(codes_t_np.max()) <= 63
    s_bits = scales_t_np[:, :, 0]
    b_bits = scales_t_np[:, :, 1]
    assert not np.any((s_bits & 0x7F80) == 0x7F80)
    assert not np.any((s_bits & 0x8000) != 0)
    assert not np.any((b_bits & 0x7F80) == 0x7F80)

    # Zero-double-quantization exactness check
    s_f32 = (s_bits.astype(np.uint32) << 16).view(np.float32)[:, :, None]
    b_f32 = (b_bits.astype(np.uint32) << 16).view(np.float32)[:, :, None]
    rec_t = (codes_t_np.reshape(K, ng_out, 64).astype(np.float32) * s_f32 + b_f32).reshape(K, N)
    q_t_np = Q_dev.T.cpu().numpy()
    diff = np.abs(rec_t - q_t_np)
    non_ftz = (np.abs(rec_t) >= _MIN_NORMAL_FP32) | (np.abs(q_t_np) >= _MIN_NORMAL_FP32)
    assert not np.any(diff[non_ftz] != 0.0)
    assert float(diff.max()) < _MIN_NORMAL_FP32
    return codes_t_np, scales_t_np, mse_rel


# =============================================================================
# 6. Calibration Corpus Tokenization & Trunk+MTP Hessian Collection
# =============================================================================
def build_calib_token_batch(src_dir: Path, calib_seq_len: int = 256) -> tuple[torch.Tensor, str]:
    reqs = [{"mode": "raw_encode", "text": txt, "bos": True} for _, txt in EVAL_CORPUS_RAW]
    reqs += [{"mode": "raw_encode", "text": txt, "bos": True} for txt in CALIB_CORPUS_RAW]
    res = tokenize_with_mistral_common(src_dir, reqs)

    n_eval = len(EVAL_CORPUS_RAW)
    eval_rows = []
    for i in range(n_eval):
        toks = res[i]["tokens"]
        if len(toks) < calib_seq_len:
            toks = (toks * ((calib_seq_len // len(toks)) + 2))[:calib_seq_len]
        else:
            toks = toks[:calib_seq_len]
        eval_rows.append(toks)

    calib_rows = []
    for i in range(n_eval, len(res)):
        toks = res[i]["tokens"]
        if len(toks) < calib_seq_len:
            toks = (toks * ((calib_seq_len // len(toks)) + 2))[:calib_seq_len]
        else:
            toks = toks[:calib_seq_len]
        calib_rows.append(toks)

    # Strict anti-leakage check: zero overlapping 16-grams with eval!
    eval_ng = {tuple(row[j : j + 16]) for row in eval_rows for j in range(0, len(row) - 16, 4)}
    calib_ng = {tuple(row[j : j + 16]) for row in calib_rows for j in range(0, len(row) - 16, 4)}
    assert len(eval_ng & calib_ng) == 0, "Calibration/eval 16-gram overlap detected!"

    calib_t = torch.tensor(calib_rows, dtype=torch.long)
    corpus_sha256 = hashlib.sha256(calib_t.numpy().astype(np.int64).tobytes()).hexdigest()
    return calib_t, corpus_sha256


@torch.no_grad()
def collect_trunk_and_mtp_hessians(
    model: NemoChonkModel,
    calib_ids: torch.Tensor,
    *,
    batch_size: int = 8,
    include_mtp: bool = True,
) -> dict[str, torch.Tensor]:
    dev = model.device
    R, S = calib_ids.shape
    H_acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    def hook(site_key: str, x: torch.Tensor) -> None:
        xf = x.reshape(-1, x.shape[-1]).float()
        n = int(xf.shape[0])
        xtx = (xf.T @ xf).cpu().double()
        if site_key not in H_acc:
            H_acc[site_key] = xtx
            counts[site_key] = n
        else:
            H_acc[site_key].add_(xtx)
            counts[site_key] += n

    t0 = time.time()
    for b0 in range(0, R, batch_size):
        b1 = min(R, b0 + batch_size)
        batch = calib_ids[b0:b1].to(dev)
        h_trunk = model.forward(
            batch,
            kv_mode="bf16",
            indexer_fp8=False,
            return_hidden_only=True,
            hess_hook=hook,
        )
        if include_mtp and model.cfg.mtp_n_layers > 0:
            _ = model.forward_mtp(
                batch[:, 1:],
                h_trunk[:, :-1, :],
                kv_mode="bf16",
                indexer_fp8=False,
                hess_hook=hook,
            )
        del h_trunk, batch
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(f"[calib] Hessian batch {b0}:{b1} / {R} ({time.time() - t0:.1f}s)", flush=True)

    H_out: dict[str, torch.Tensor] = {}
    for k, mat in H_acc.items():
        mat.div_(max(counts[k], 1))
        H_out[k] = (0.5 * (mat + mat.T)).float()
    del H_acc
    gc.collect()
    print(f"[calib] Collected {len(H_out)} site Hessians ({R * S} tokens) in {time.time() - t0:.1f}s", flush=True)
    return H_out


# =============================================================================
# 7. Main Calibration + HMQ ABI v2 Emission Pipeline
# =============================================================================
def write_aligned_array(f: Any, arr: np.ndarray, b3: Blake3Engine) -> tuple[int, int, str]:
    raw = np.ascontiguousarray(arr)
    pos = f.tell()
    pad = (-pos) % ALIGN_BYTES
    if pad:
        f.write(b"\x00" * pad)
    offset = f.tell()
    f.write(memoryview(raw).cast("B"))
    nbytes = int(raw.nbytes)
    digest = b3.hash_bytes(raw)
    return offset, nbytes, digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HeavyMetal Mistral 5 Nano (NemoChonk) Hessian Calibrator & HMQ ABI v2 Converter (5b6b)"
    )
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC_DIR, help="Source NemoChonk checkpoint directory")
    parser.add_argument("--dst", type=Path, default=None, help="Output HMQ ABI v2 checkpoint directory")
    parser.add_argument("--calib-out", type=Path, default=None, help="Optional directory to persist hm_nemochonk_calib_v1 pack")
    parser.add_argument("--calib-only", action="store_true", help="Only write calib pack without running hm convert")
    parser.add_argument("--hm-bin", type=Path, default=DEFAULT_HM_BIN, help="Path to HeavyMetal `hm` binary")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--expert-device", default="cpu")
    parser.add_argument("--calib-seq-len", type=int, default=256)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--head-bf16", action="store_true")
    parser.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if not args.calib_only and args.dst is None:
        parser.error("--dst is required unless --calib-only is set")
    if args.calib_only and args.calib_out is None:
        parser.error("--calib-out is required with --calib-only")

    t_global0 = time.time()
    verify_rht_sign_vectorization()
    b3 = Blake3Engine()
    print(f"[calib] BLAKE3 engine: {b3.backend} | src={args.src}", flush=True)

    # 1. Tokenize strictly disjoint 16-sequence 6-domain calibration corpus
    print("[calib] Step 1/5: Tokenizing strictly disjoint calibration corpus (Tekken v15)...", flush=True)
    calib_ids, corpus_sha256 = build_calib_token_batch(args.src, calib_seq_len=args.calib_seq_len)
    print(f"[calib] Calibration batch: {tuple(calib_ids.shape)} | sha256={corpus_sha256[:16]}...", flush=True)

    # 2. Load NemoChonk text+MTP model (MXFP4 experts packed uint8 on CPU, dense on MPS)
    print("[calib] Step 2/5: Loading NemoChonk-Nano-95B (packed MXFP4 on CPU, dense on MPS)...", flush=True)
    model = NemoChonkModel.from_pretrained(
        args.src,
        device=args.device,
        expert_device=args.expert_device,
        load_vision=False,
        load_mtp=not args.no_mtp,
        load_experts=True,
        verbose=True,
    )

    specs = build_nemochonk_5b6b_specs(
        model.cfg,
        model.weights,
        head_bf16=args.head_bf16,
        include_mtp=not args.no_mtp,
    )
    print(f"[calib] Built exact 5b6b catalog: {len(specs)} calibrated dense source tensors", flush=True)

    # 3. Collect exact FP64 Hessians for all trunk + MTP sites
    print("[calib] Step 3/5: Collecting exact per-site activation Hessians H = (1/N) X^T X...", flush=True)
    hessians = collect_trunk_and_mtp_hessians(
        model, calib_ids, batch_size=8, include_mtp=not args.no_mtp
    )

    # Immediately free 46.22 GiB packed MXFP4 experts + unused weights to keep RAM low!
    keep_names = {sp["src_name"] for sp in specs}
    quant_weights: dict[str, torch.Tensor] = {
        k: model.weights[k].detach().cpu() for k in keep_names
    }
    del model
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    print(f"[calib] Released 46.22 GiB MXFP4 experts; holding only {len(quant_weights)} dense weights on CPU.", flush=True)

    # 4. Run lossless-capture LDLQ / GPTQ grouped by Hessian site -> calib_tensors.bin
    temp_calib_dir: tempfile.TemporaryDirectory[str] | None = None
    if args.calib_out is not None:
        calib_dir = args.calib_out
        calib_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_calib_dir = tempfile.TemporaryDirectory(prefix="hm_nemochonk_calib_")
        calib_dir = Path(temp_calib_dir.name)

    try:
        print(f"[calib] Step 4/5: Running LDLQ/GPTQ lossless capture -> {calib_dir} ...", flush=True)
        t_q0 = time.time()
        dev = torch.device(args.device)
        levels_dev = torch.tensor(LM5_V1_CODEBOOK, device=dev, dtype=torch.float32)
        thresholds_dev = 0.5 * (levels_dev[:-1] + levels_dev[1:])

        # Group specs by (hess_key, dtype, rht_seed) so Cholesky is computed ONCE per site and immediately freed!
        by_site: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        hkey_remaining: dict[str, int] = {}
        for sp in specs:
            gkey = (sp["hess_key"], sp["dtype"], int(sp["rht_seed"]))
            if gkey not in by_site:
                by_site[gkey] = []
                hkey_remaining[sp["hess_key"]] = hkey_remaining.get(sp["hess_key"], 0) + 1
            by_site[gkey].append(sp)

        bin_path = calib_dir / "calib_tensors.bin"
        manifest_records: list[dict[str, Any]] = []
        done_cnt = 0
        total_cnt = len(specs)
        mse_by_dtype: dict[str, list[float]] = {}

        with open(bin_path, "wb") as bf:
            for (hkey, dtype, seed), group_specs in by_site.items():
                H = hessians[hkey]
                if dtype == "rht128_lm5_g128":
                    K = int(H.shape[0])
                    d_cpu = torch.from_numpy(hm_rht_signs_vec(seed, K))
                    H_rot = apply_rht128_hessian(H, d_cpu)
                    dead, U, h_diag = prepare_cholesky_U(H_rot, damp=args.damp)
                    rht_chol = (d_cpu, dead, U, h_diag)
                    del H_rot
                    for sp in group_specs:
                        sname = sp["src_name"]
                        w_dev = quant_weights.pop(sname).to(dev)
                        codes_np, scales_np, mse_rel = quantize_rht128_lm5_g128_capture(
                            w_dev, rht_chol, levels_dev, thresholds_dev
                        )
                        del w_dev
                        c_off, c_bytes, c_b3 = write_aligned_array(bf, codes_np, b3)
                        s_off, s_bytes, s_b3 = write_aligned_array(bf, scales_np, b3)
                        manifest_records.append({
                            "src_name": sname,
                            "dtype": dtype,
                            "shape": sp["shape"],
                            "group_size": 128,
                            "site": sp["site"],
                            "rht_seed": seed,
                            "codes_offset": c_off,
                            "codes_bytes": c_bytes,
                            "codes_blake3": c_b3,
                            "scales_offset": s_off,
                            "scales_bytes": s_bytes,
                            "scales_blake3": s_b3,
                            "rel_mse": round(mse_rel, 8),
                        })
                        mse_by_dtype.setdefault(dtype, []).append(mse_rel)
                        done_cnt += 1
                    del rht_chol
                elif dtype == "affine6_g64_t_inline":
                    unrot_chol = prepare_cholesky_U(H, damp=args.damp)
                    for sp in group_specs:
                        sname = sp["src_name"]
                        w_dev = quant_weights.pop(sname).to(dev)
                        codes_np, scales_np, mse_rel = quantize_affine6_g64_t_inline_capture(w_dev, unrot_chol)
                        del w_dev
                        c_off, c_bytes, c_b3 = write_aligned_array(bf, codes_np, b3)
                        s_off, s_bytes, s_b3 = write_aligned_array(bf, scales_np, b3)
                        manifest_records.append({
                            "src_name": sname,
                            "dtype": dtype,
                            "shape": sp["shape"],
                            "group_size": 64,
                            "site": "",
                            "rht_seed": 0,
                            "codes_offset": c_off,
                            "codes_bytes": c_bytes,
                            "codes_blake3": c_b3,
                            "scales_offset": s_off,
                            "scales_bytes": s_bytes,
                            "scales_blake3": s_b3,
                            "rel_mse": round(mse_rel, 8),
                        })
                        mse_by_dtype.setdefault(dtype, []).append(mse_rel)
                        done_cnt += 1
                    del unrot_chol
                elif dtype == "affine6_g64":
                    unrot_chol = prepare_cholesky_U(H, damp=args.damp)
                    for sp in group_specs:
                        sname = sp["src_name"]
                        w_dev = quant_weights.pop(sname).to(dev)
                        codes_np, scales_np, mse_rel = quantize_affine6_g64_capture(w_dev, unrot_chol, max_rows=16384)
                        del w_dev
                        c_off, c_bytes, c_b3 = write_aligned_array(bf, codes_np, b3)
                        s_off, s_bytes, s_b3 = write_aligned_array(bf, scales_np, b3)
                        manifest_records.append({
                            "src_name": sname,
                            "dtype": dtype,
                            "shape": sp["shape"],
                            "group_size": 64,
                            "site": "",
                            "rht_seed": 0,
                            "codes_offset": c_off,
                            "codes_bytes": c_bytes,
                            "codes_blake3": c_b3,
                            "scales_offset": s_off,
                            "scales_bytes": s_bytes,
                            "scales_blake3": s_b3,
                            "rel_mse": round(mse_rel, 8),
                        })
                        mse_by_dtype.setdefault(dtype, []).append(mse_rel)
                        done_cnt += 1
                    del unrot_chol
                else:
                    raise ValueError(f"Unsupported dtype: {dtype}")

                # Free Hessian immediately once all sites referencing hkey have been quantized
                hkey_remaining[hkey] -= 1
                if hkey_remaining[hkey] == 0:
                    del hessians[hkey]
                print(
                    f"\r[calib] Quantized {done_cnt:3d} / {total_cnt} tensors ({hkey:16s}, {time.time() - t_q0:5.1f}s)   ",
                    end="",
                    flush=True,
                )
            print("", flush=True)

        del hessians, quant_weights, levels_dev, thresholds_dev
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()

        # Hash calib_tensors.bin & source provenance files with authentic BLAKE3-256
        print("[calib] Computing BLAKE3-256 provenance digests for calib package...", flush=True)
        tensors_bin_b3 = b3.hash_file(bin_path)
        params_b3 = b3.hash_file(args.src / "params.json")
        idx_path = args.src / "consolidated.safetensors.index.json"
        idx_b3 = b3.hash_file(idx_path) if idx_path.exists() else ""
        tek_path = args.src / "tekken.json"
        tek_b3 = b3.hash_file(tek_path) if tek_path.exists() else ""

        manifest_obj = {
            "format": CALIB_FORMAT_VERSION,
            "target_mode": TARGET_MODE,
            "sign_algo": SIGN_ALGO,
            "codebook_id": CODEBOOK_ID,
            "calib_corpus_sha256": corpus_sha256,
            "calib_schedule": CALIB_SCHEDULE,
            "hessian_damp": float(args.damp),
            "source_params_blake3": params_b3,
            "source_weights_index_blake3": idx_b3,
            "tekken_blake3": tek_b3,
            "tensors_bin_blake3": tensors_bin_b3,
            "tensors": manifest_records,
        }
        manifest_path = calib_dir / "calib_manifest.json"
        manifest_path.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

        t_q1 = time.time()
        print(
            f"[calib] Wrote {len(manifest_records)} lossless-captured tensors "
            f"({bin_path.stat().st_size / (1024 ** 3):.3f} GiB) in {t_q1 - t_q0:.1f}s",
            flush=True,
        )
        for dt_name, mses in sorted(mse_by_dtype.items()):
            print(f"  mean rel MSE [{dt_name:20s}] ({len(mses):3d} tensors): {float(np.mean(mses)):.6f}", flush=True)

        if args.calib_only:
            print(f"[calib] --calib-only finished in {time.time() - t_global0:.1f}s -> {calib_dir}", flush=True)
            return

        # 5. Invoke C++20 HeavyMetal converter to pack calibrated dense + stream 46.22 GiB MXFP4 + vision + embed + BLAKE3!
        print(f"[calib] Step 5/5: Packing final HMQ ABI v2 checkpoint via {args.hm_bin} convert ...", flush=True)
        cmd = [
            str(args.hm_bin),
            "convert",
            "--src", str(args.src),
            "--dst", str(args.dst),
            "--mode", "5b6b",
            "--calib-dir", str(calib_dir),
        ]
        if args.head_bf16:
            cmd.append("--head-bf16")
        if args.no_mtp:
            cmd.append("--no-mtp")
        if args.no_vision:
            cmd.append("--no-vision")
        if args.threads > 0:
            cmd.extend(["--threads", str(args.threads)])

        subprocess.run(cmd, check=True)
        print(
            f"[calib] COMPLETE! Calibrated NemoChonk 5b6b checkpoint ready in {time.time() - t_global0:.1f}s -> {args.dst}",
            flush=True,
        )
    finally:
        if temp_calib_dir is not None:
            temp_calib_dir.cleanup()


if __name__ == "__main__":
    main()
