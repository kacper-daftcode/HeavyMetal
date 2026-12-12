# HeavyMetal kernel and runtime review

The comparison uses commit `66fe76c` and the working tree on one Apple M5 Max with 128 GiB of unified memory, macOS 27.2.1, a Release build and Metal 4.1. The Qwen4 model is the 35B-A3B HMQ v2 6b8b checkpoint. Full and Lite use the same checkpoint. Edge0 uses 8B-A1B 4b.

## Correctness findings

| Impact | Reproduction and diagnosis | Change |
| --- | --- | --- |
| Wrong output after prefix reuse | Two 1,682/1,681-token prompts share a prefix. A cold second turn and its L1 replay diverged at 17 of 24 generated positions. Replaying with identical chunk boundaries also failed. The recurrent snapshot matched at token 1,664, but logical page 24 differed in nine out of ten KV layers. The token hash alone allowed the earlier page to replace the recomputed one. | Preflight the whole commit before changing ownership. Compare duplicate L1 payloads byte for byte and use the persisted CRC32C for L2-only overlap. Keep conflicting pages private until the request ends. Skip subsequent anchor publication on this branch. Version the default Qwen namespace to exclude old mixed snapshots. |
| Requests could stall with a full pool | Competing slots can each hold pages required by another. Drafted rows can also exceed the backend slot limit when more decoders join. | Limit speculative verification until outstanding drafts drain. Retry transient external holds, advance a slot that fits, and fail the lowest-priority request with `Error` on a provable permanent shortage. Break ties by most recent admission. |
| Out-of-bounds or overlapping KV | Cache-disabled Edge0 slots could write the same pages. A small single-sequence pool wrapped its mapping, and short page tables implicitly pointed at page zero. | Use disjoint physical ranges on both servers without prefix caching. The uncached per-slot limit is the smaller of the configured context and `64 * floor(pool_pages / max_slots)`. Validate Edge0 forward, restore, table and generation budgets before submitting work. |
| Scratch overflow | Edge0 could expand a large output projection to BF16 past the available buffer. | Check remaining capacity after the offset and select the direct path on a short buffer. Cover exact and undersized allocations. |
| Invalid samples or reads | An overfull Top-K candidate buffer discarded candidates according to atomic insertion order. Invalid Lite row IDs could address another tensor. | Select exact ranks on overflow with a deterministic original-ID tie break. Match Full row-zero fallback in the indexed Lite path. |
| Invalid HMQ conversion | Progressive 8-bit routed experts lack a matching MoE kernel. Unsplit tensors could lose scales and CPU embeddings were read using offsets into the wrong file. | Keep 8-bit routed weights contiguous, retain scale/bias data and preserve `embed.bin`. Reject unsupported expert layouts at load time and before Metal dispatch. Repack affected progressive 8-bit expert checkpoints from the original v1 source. |

An L2 checksum comparison has the collision limits of CRC32C. The check avoids a synchronous NVMe read. Cache entries from the old default Qwen namespace are left on disk. A caller overriding the namespace should also change it when migrating.

## Changes in the GPU path

* **MoE** uses one SIMD group to route a single token and dispatches GEMV directly by rank. Compact work entries carry expert, start and count. Larger offsets or counts fall back to the offset table. Packed byte operations reconstruct 16 progressive weights while retaining dot-product order. The RHT-64 butterfly uses two values per lane in one SIMD group.
* **GDN** specializes the WY prefill loop for complete 32-token tiles. The general path handles remainders. The recurrent kernel relies on the next iteration's normalization barrier before recycling the output scratch.
* **Trellis-KV** stores Viterbi costs transposed and uses vector loads. The two store paths are checked against each other byte for byte, including zero vectors, outliers and a remapped page table.
* **QSA and sampling** keep the initial Top-K sorting network in SIMD registers except for cross-group strides. Small candidate sets sort in one SIMD group. Dense attention still updates compressed keys for a later sparse transition and skips unused scoring. The server skips draft prefill for requests with MTP disabled.
* **Edge0** stops each non-writing SIMD group once its assigned expert has been identified. Only the writer needs all routing weights.

## Measurement method

The GPU ran one workload at a time. Three rounds used A/B, B/A, A/B order. The table reports the median of the three run-level values. Small changes and unstable timings should be treated as observations on this host. GPU milliseconds measure the specified layer group. Decode rates exclude time to first token. C is simultaneous requests and M is the number of input rows.

The old microbenchmark passed split v2 weights to v1 paths and omitted refinement bytes. Both builds were measured with the corrected driver against their respective runtime libraries. Reported weight traffic is logical data volume, including scales and refinements. GPU hardware counters were not collected. The Top-K and Trellis tests used the same executable with each version's Metal library. The baseline end-to-end harness recorded the new cold-replay mismatch as a diagnostic so subsequent tests could run. The updated harness fails on that mismatch.

### GPU latency

| Workload | Baseline | Updated | Change |
| --- | ---: | ---: | ---: |
| MoE + shared, 40 layers, M=1 (ms) | 2.697 | 2.332 | -13.5% |
| MoE + shared, 40 layers, M=4 (ms) | 6.864 | 6.581 | -4.1% |
| MoE + shared, 40 layers, M=16 (ms) | 20.98 | 20.434 | -2.6% |
| MoE + shared, 40 layers, M=32 (ms) | 36.547 | 36.006 | -1.5% |
| GDN WY, 30 layers, M=512 (ms) | 26.853 | 23.738 | -11.6% |
| GDN recurrent, 30 layers, M=512 (ms) | 21.437 | 20.71 | -3.4% |
| Trellis-KV store, 10 layers, M=4 (ms) | 0.493 | 0.455 | -7.7% |
| Trellis-KV store, 10 layers, M=2048 (ms) | 26.785 | 24.859 | -7.2% |
| Top-K, V=248320, K=20, M=1 (µs) | 41.9 | 38.05 | -9.2% |
| Top-K, V=248320, K=20, M=4 (µs) | 42.78 | 39.01 | -8.8% |
| Top-K, V=248320, K=64, M=1 (µs) | 44.26 | 41.87 | -5.4% |
| Top-K, V=248320, K=64, M=4 (µs) | 44.83 | 42.47 | -5.3% |
| Dense QKVZ, 30 layers, M=2048, default (ms) | 52.947 | 59.234 | +11.9% |
| Dense QKVZ, 30 layers, M=2048, fast-i8 (ms) | 223.241 | 227.89 | +2.1% |

There was substantial run-to-run variation. For example, the unchanged dense QKVZ path ranged from 51.45 to 66.33 ms across the two builds. MoE M=1 ranged from 2.43 to 2.81 ms at baseline and 2.30 to 2.72 ms after tuning. Its median difference overstates the improvement seen in the best runs. Top-K at K=20, M=1 was much more stable at 41.88–41.95 µs and 38.04–38.27 µs.

The opt-in fast-i8 path took roughly four times the default latency on progressive QKVZ. The recurrent GDN reference also outperformed WY at M=512. Both comparisons involve different numerical paths. Retain the current production defaults until longer-context numerical validation and more hardware measurements are available.

### Qwen4 end to end

| Workload | Baseline | Updated | Change |
| --- | ---: | ---: | ---: |
| Full, M=1 (tok/s) | 95.4 | 96.5 | +1.2% |
| Full, MTP3 (tok/s) | 156.5 | 157.2 | +0.4% |
| Lite, M=1 (tok/s) | 130.5 | 131.5 | +0.8% |
| Lite, MTP3 (tok/s) | 168.5 | 176 | +4.5% |
| Full, C=4 aggregate (tok/s) | 224.7 | 237.4 | +5.7% |
| Full, C=8 aggregate (tok/s) | 211.4 | 224.7 | +6.3% |
| Lite, C=4 aggregate (tok/s) | 225.3 | 224.9 | -0.2% |
| Full, 2048-token TTFT (ms) | 1088 | 1090.1 | +0.2% |
| Lite, 2048-token TTFT (ms) | 1027.8 | 1008.5 | -1.9% |
| Second turn, L1 TTFT (ms) | 218.8 | 215 | -1.7% |
| Second turn, L2 TTFT (ms) | 71 | 224.3 | +215.9% |

C=8 varied from 202.2 to 241.0 tok/s before tuning and 222.7 to 247.1 tok/s after tuning. Full MTP3 was nearly unchanged. The cache replay is a correctness trade-off. The second turn reused 1,536 validated tokens from L2 instead of 1,664 with mixed KV. Its 24 output tokens matched both cold references and L1 in all three updated runs. The baseline had 17 differences from the unconstrained cold reference in each run, even though its L1 and L2 outputs agreed.

A separate prefill check kept both processes loaded. After a warmup pair it ran six alternating pairs of Full then Lite requests using the same 2,048-token prompt. Median Full TTFT was 1,214.8 ms at baseline and 1,217.3 ms after tuning. Each version was faster in three of the six pairs. In each pair the first Full request was faster, independent of version. Lite TTFT was 978.9 and 982.5 ms. This test does not demonstrate a repeatable prefill speedup.

The Edge0 smoke run matched synchronous greedy decoding in all four 128-token comparisons at contexts 64 and 2,048. L1 and L2 each restored 2,048 of 2,064 tokens and reproduced the cold result. The n-gram and hybrid runs matched the 128-token code-edit reference.

## Checks and limitations

* All 18 CTest targets passed with the Qwen4 and Edge0 model paths configured. New cases cover GPU and CPU reference agreement, invalid indices, overfull candidate sets, conflicting duplicate pages across both tiers, scratch bounds, page exhaustion, scheduler progress and HMQ repacking.
* For Full M=1, both 96-token greedy outputs matched the baseline. Greedy MTP3 matched 96/96 on the C++ prompt and 95/96 on the Polish prompt in both versions. The harness compares token IDs. It cannot infer an error in ULPs from them.
* Edge0 runs use a fresh temporary cache directory. The L2 check closes the first engine before reopening the cache and requires a real hit. Each concurrency level starts with freshly populated KV at the same context length. Historical multi-slot figures using the previous harness are not comparable.
* A separate Lite-only download still needs investigation. The pull path sets the manifest's global delta size to zero while individual progressive tensors can retain non-zero delta sizes. `HmqModelLoader::get_tensor` then requires the missing backing file. The tested Lite results use the complete v2 distribution. An end-to-end Lite-only fix needs profile enforcement in loading, warmup and draft-head creation.
* The study covers local inference, kernels and selected scheduler scenarios. It does not establish a hardware ceiling, accuracy across a corpus, or production tail latency under sustained traffic.

## Repeating the checks

Set `HM_TEST_QWEN4_DIR` and `HM_TEST_EDGE0_DIR` to the corresponding checkpoint directories. Keep the two builds separate. For a baseline token reference, run the baseline end-to-end benchmark with `--dump-tokens ref.txt` before using `--check-tokens`.

```sh
cmake -S . -B build/tuned -DCMAKE_BUILD_TYPE=Release
cmake --build build/tuned -j10
ctest --test-dir build/tuned --output-on-failure
build/tuned/test_m1_kernels --bench
build/tuned/test_qsa_ple --bench-topk
build/tuned/test_trellis_kv
build/tuned/bench_e2e_heavymetal --bench-lite --bench-prefill --check-tokens ref.txt
build/tuned/bench_edge0_bailing "$HM_TEST_EDGE0_DIR"
```
