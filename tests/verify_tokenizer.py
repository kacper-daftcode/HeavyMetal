#!/usr/bin/env python3
"""Verify 100% exact token-ID parity between HeavyMetal C++20 Qwen4Tokenizer
and official HuggingFace/tiktoken Qwen4Tokenizer across diverse text, code, Unicode & specials.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer


def escape_line(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    model_dir = os.environ.get("HM_TEST_QWEN4_SRC_DIR", sys.argv[1] if len(sys.argv) > 1 else "")
    hm_dir = os.environ.get("HM_TEST_QWEN4_DIR", sys.argv[2] if len(sys.argv) > 2 else model_dir)
    bin_path = os.environ.get("HM_TEST_TOKENIZER_BIN", str(repo_root / "build" / "test_tokenizer"))
    if not model_dir:
        print("Usage: verify_tokenizer.py <qwen4_hf_dir> [qwen4_hmq_dir] (or set HM_TEST_QWEN4_SRC_DIR)", file=sys.stderr)
        return 2

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    cases = [
        "Hello, world!",
        "Zażółć gęślą jaźń! ZAŻÓŁĆ GĘŚLĄ JAŹŃ — sprawdzamy polskie znaki ąęćłńóśźż.",
        "It's DON'T we're I'VE they'll he'd SHE'S wouldn't've 's 'T 'Re 'vE 'M 'LL 'D",
        "Numbers: 0 1 42 1234567890 3.1415926535 -0xFF 1e-6 ½ ² ٩٨٧",
        "Whitespace edge:   trailing   \n\n  \r\n\r\n\t\t  abc   def\t\t  ",
        "   ",
        " ",
        "\n\n\r\n",
        "a   \n   b",
        "a  b",
        "a   b",
        "Punctuation: !!!???... --- === !== <= >= -> => :: /* comment */\n// line",
        "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this.<|im_end|>\n<|im_start|>assistant\n<think>\nLet's check.\n</think>\n<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls -la\"}}\n</tool_call><|im_end|>",
        "日本語のテキストと中文测试以及한국어 테스트 🚀🔥👨‍👩‍👧‍👦",
        "Combining marks: e\u0301 a\u0308 o\u0302 café naïve résumé",
        "Long unspaced: " + "A" * 180 + " " + "x" * 120 + "1234567890" * 10,
        "Mixed C++:\n```cpp\nfor (size_t i = 0; i < N; ++i) { y[i] += fma(a[i], b[i], c); }\n```\n",
        "Non-breaking space:\u00A0word\u2003em-space\u3000ideographic",
        "Quoted: 'hello' \"world\" `code` (a+b) [0..63] {k: v}",
        "<|endoftext|>middle<|im_end|>end",
    ]

    # Also test real chunks of HeavyMetal source files!
    for fpath in [
        repo_root / "include" / "hm" / "quant_spec.hpp",
        repo_root / "docs" / "ARCHITECTURE.md",
    ]:
        txt = Path(fpath).read_text()
        for off in range(0, min(len(txt), 8000), 1000):
            cases.append(txt[off : off + 1000])

    # Run HeavyMetal C++ tokenizer
    stdin_payload = "\n".join(escape_line(c) for c in cases) + "\n"
    proc = subprocess.run(
        [bin_path, "--model", hm_dir, "--encode-lines"],
        input=stdin_payload,
        text=True,
        capture_output=True,
        check=True,
    )
    hm_lines = proc.stdout.splitlines()
    assert len(hm_lines) == len(cases), f"Line count mismatch: {len(hm_lines)} vs {len(cases)}"

    mismatches = 0
    total_tokens = 0
    for idx, (text, hm_line) in enumerate(zip(cases, hm_lines)):
        hm_ids = [int(x) for x in hm_line.split(",")] if hm_line else []
        ref_ids = tok.model.encode(text, allowed_special="all")
        total_tokens += len(ref_ids)
        if hm_ids != ref_ids:
            mismatches += 1
            print(f"MISMATCH on case #{idx}: {text[:80]!r}")
            print(f"  ref ({len(ref_ids)}): {ref_ids[:30]}")
            print(f"  hm  ({len(hm_ids)}): {hm_ids[:30]}")
            # Show first differing token
            for j in range(min(len(ref_ids), len(hm_ids))):
                if ref_ids[j] != hm_ids[j]:
                    print(f"  first diff at pos {j}: ref={ref_ids[j]} ({tok.model.decode_single_token_bytes(ref_ids[j])!r}) vs hm={hm_ids[j]} ({tok.model.decode_single_token_bytes(hm_ids[j])!r})")
                    break

    if mismatches == 0:
        print(f"[verify_tokenizer] 100% EXACT PARITY across {len(cases)} cases ({total_tokens} tokens, 0 mismatches)!")
        return 0
    print(f"[verify_tokenizer] FAILED: {mismatches}/{len(cases)} cases mismatched")
    return 1


if __name__ == "__main__":
    sys.exit(main())
