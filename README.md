# Qwen4 on QEngine 2.7.3 and RTX 3090

Independent, default-off experiments for [#226](https://github.com/bpx03/QEngine/issues/226). Apply each patch to [QEngine 2.7.3](https://github.com/bpx03/QEngine/tree/f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd) with `git apply`. Keep the patches and measurements together until superseded by a release or a new comparison. The previous [2.7.1 series](https://github.com/liqlos/QEngine/tree/bench/qwen4-sm86-271) used a different baseline.

| Patch | Opt-in | Scope |
|---|---|---|
| [Prefill](patches/prefill.patch) | `FLASH_Q35_SM86_PREFILL=1` | Keep FP8 K/V for paired prompt rows and quantize rounded expert activations before the global store. |
| [Single-row decode](patches/decode.patch) | `FLASH_Q35_SM86_DECODE=1` | Kernels for steps with one row. The joined residual and projection path needs a one-slot K=0 batch step. |
| [Grouped down](patches/down.patch) | `FLASH_MOE_DN_COMPACT=1` | Reuse the first valid activation for unused columns. Grouped decode at 9–16 rows only. |
| [Archive prefault](patches/prefault.patch) | `FLASH_ARCHIVE_PREFAULT=1` | Linux, one slot, K=0, DFlash off. Touch pageable destinations of at least 16 MiB before the copy. |

All four keep the release block selection and grouped expert gate/up. Tested on one RTX 3090 24 GB, PCIe 4.0 ×16, 300 W, Linux driver 615.71.09, CUDA 13.3.73. Other SM86 cards still need validation.

The builds are stock `f5d940a`, prefill `cd4fd49`, decode `3b8bc4b`, down `4d63e28` and prefault `841896a`. "Combined" is 2.7.3 with the four source diffs together.

Each standalone branch passed the native Linux CTests (81 passed, 1 skipped, `vmm_range_unit` and `d8_unit` excluded as in the release CPU lane) and the 24 model-free Python scripts, with optional skips. Flash-Next builds on Linux. Flash-Next inference and Windows builds were not tested.

## Results

* [public.csv](results/public.csv): one row per process and case for the public prompts, three rotations per comparison. `qpfq` is prefill, `qswait` the one-slot and scalar K=0 steps, `qstepm` the fixed one-draft control for decode, `qdnwait` grouped down.
* [history.csv](results/history.csv): three 32-turn windows of a private session starting at 145K, 259K and 410K tokens, stock against combined. [history-stock-repeat.csv](results/history-stock-repeat.csv) is a second stock pass in both modes.
* [cli.csv](results/cli.csv): all runs emit the same 601 IDs as stock at K=2, run with `FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 FLASH_MAX_SEQS=1`. With the default slot count the model did not fit on the 24 GB card here.
* [logits.csv](results/logits.csv): prefill, decode and combined match the stock token IDs and FP32 vocabulary row hashes, 1,336 rows over ten public K=0 cases. A separate private pass matched all 30,885 rows of the replay.
* [down-probe.csv](results/down-probe.csv): grouped down on synthetic inputs, all 48 configurations match. It gets slower when the rows pick very few experts.
* [sanitizer.csv](results/sanitizer.csv): memcheck and synccheck on selected launches, no errors.

### 96-turn replay

| Drafts | Output tokens | Prefill (tok/s) | Decode (tok/s) | Engine time (s) |
|---|---:|---:|---:|---:|
| Off, one-slot batch step | 30,885 | 7,089 → 8,292 | 151.5 → 181.3 | 332.35 → 280.27 |
| Default | 31,352 | 6,515 → 7,144 | 364.6 → 375.2 | 226.23 → 211.45 |

One pass per build and mode. The second stock pass took 327.94 s with drafts off and 234.80 s at 347.6 tok/s with default drafting, so the decode difference there is within the spread between two stock runs. The private prompts and replies are not included.

In a separate run of the first eight 145K turns with `FLASH_ARCHIVE_CHECK=1`, prefault ran for 15 writes (2.61 GB) and skipped 31 pinned ones, with no checker warnings.

A first prefill series was dropped because of CPU contention on the host. It pointed the same way (1.112 to 1.017 s).

## Reproduce the public comparison

Use the checkpoint `bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine-mtp1207` and one visible GPU. Build stock and each patched tree separately with `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86`, targets `qflash_q35` and `flash_run_q35`. Run from this directory without other `FLASH_*` settings, with `QE` set to the stock source, `MODEL` to the checkpoint and `FLASH_DFLASH_MODEL` to the Qwen4 drafter pinned by the release.

```bash
export PYTHONPATH="$QE/server" QE_GEMM_TUNE=0 FLASH_PAR=tp
export QE_LIB="$STOCK/libqflash_q35.so"
python3 replay/upstream.py run before.jsonl --default-drafts long-1-2
export QE_LIB="$PREFILL/libqflash_q35.so"
python3 replay/upstream.py run off.jsonl --default-drafts long-1-2
FLASH_Q35_SM86_PREFILL=1 python3 replay/upstream.py run on.jsonl --default-drafts long-1-2
python3 replay/upstream.py report before.jsonl off.jsonl on.jsonl
```

Alternate the three settings and use fresh file names. `--one-slot batch-1-0 solo-1-0` measures the drafts-off steps, `solo-1-1 batch-4-1 batch-8-1 long-1-1` the fixed one-draft points. Add `--audit-logits` to check vocabulary rows in an untimed pass.

## Kernel probes

```bash
nvcc -arch=sm_86 -std=c++20 --use_fast_math --expt-relaxed-constexpr -O3 -DNDEBUG \
  -DQE_Q35=1 -DQE_CUDA_ARCHS='"86"' -DTEST_Q35_COMPACT \
  -I"$SOURCE/src" -I"$BUILD/gen" bench/moe_rows_bench.cu -o "$BUILD/down"
"$BUILD/down"
```

For the paired tiles use `bench/qwen4_rowp_bench.cu` with `-DTEST_Q35_RETAIN -DTEST_Q35_RETAIN_272`, and for single-row attention `bench/qwen4_qsa_bench.cu`. The sanitizer filters in the CSV go to `--kernel-name kns=<filter>`, with `skip` and `limit` as `--launch-skip` and `--launch-count`.
