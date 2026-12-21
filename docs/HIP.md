# HIP / ROCm port (fork)

> **Handoff: finished experiment, not maintained.** This fork adapts Seppia to **AMD
> HIP/ROCm**. It is published as-is: take it, fork it, or read it. Unsupported features
> fail loud rather than silently producing wrong output.

This fork adds an AMD HIP/ROCm backend. Upstream Seppia is CUDA-only; the HIP code lives
behind the same seams. CUDA sources were reorganized and seamed during the port; CUDA
behaviour is intended to be unchanged but was **not re-verified** in this fork.

## Hardware support

- **Tested:** RDNA3 `gfx1100` (e.g. Radeon RX 7900 XTX, 24 GiB), ROCm 7.2.4, Linux.
  Built and run end to end.
- **Expected to work, untested:** RDNA4 `gfx1200`/`gfx1201`, and other RDNA3 SKUs
  (`gfx1101`/`gfx1102`). The kernels use the same wave32 WMMA intrinsics
  (`src/kernels/common_hip/mma.cuh`), but the WMMA oracle was not re-run on gfx12,
  `src/gpu/hip/hip_facts.h` and the SMEM sizing are calibrated for gfx1100, and no such
  hardware was available here. Build with the matching preset (the installed ROCm must
  list the architecture in `rocminfo`):

  ```bash
  cmake --preset gfx1200 && cmake --build --preset gfx1200 -j
  cmake --preset gfx1201 && cmake --build --preset gfx1201 -j
  ```

  For other RDNA3 SKUs (`gfx1101`/`gfx1102`), copy a preset and change
  `CMAKE_HIP_ARCHITECTURES` (and `binaryDir`).

- **Not supported:** RDNA2 and older AMD (no WMMA), CDNA, and the NVIDIA/CUDA path
  (upstream; intended unchanged, not re-verified in this fork).

## What is ported

| Area | State |
|---|---|
| CMake backend (`SEPPIA_ENABLE_HIP`), `gfx1100` preset, ROCm discovery | working |
| `core/hip`, `gpu/hip` (device facts probe), `blas_hip` (hipBLASLt) | working (some hipBLASLt fp8/pinned-algo paths marked `TODO(verify)`) |
| Kernel mirrors: `common`, `norm`, `rope`, `head`, `control` | working |
| `dense_hip` | mirror; multi-token (m>=2) uses a software/vec fallback (TC bodies not ported) |
| `attn_hip` | GQA prefill (dense + sparse QSA) on AMD wave32 WMMA; **GQA decode is scalar m=1..8** |
| `moe_hip` | WMMA wgemm (generic body), sparse experts, VRAM/host expert cache |
| `gdn_hip` | chunked prefill on AMD WMMA (head_dim 128), recurrent step with per-token snapshots |
| `loop_hip` | looped-adapter loader, LoRA-apply, CrossPassMixer, sticky gate; **T=2** on decode/prefill/verify |
| Qwen4 model host layer + kernels + `nn` layer + engine glue | working |
| Native **MTP** drafter (top-k helpers ported) and speculative decode | working |
| MTP for **>32K contexts** (upstream `#102` `MtpWindow`) | ported and verified |
| KV | `fp8` (and `bf16`); `--kv-grow`, `--kv-disk` parking |
| **512k context**, loop **T=2** | working on `gfx1100` |
| L0 kernel tests (moe cache/experts, dense, attention, bitlock, pruned unembed, gdn, WMMA) | registered and runnable on the GPU box |

### Speculative decode on HIP

At `temperature=0` the narrow verify uses the decode batch path; Qwen4 full attention runs
through `attn::gqa_decode` (a scalar kernel that handles m=1..8), so the decode path is
both correct and faster than routing narrow verify through the prefill path. Spec decode
also works at `temperature>0` and with presence/frequency penalties.

The drafter keeps a **sliding 32K position window** (`MtpWindow`): without it, acceptance
collapses to zero past 32K prompt tokens (measured: 0 accepted tokens over 299 rounds at a
36k prompt before the port; 169/130 rounds after).

## Known limitations (fail loud)

- **Only the `qwen4` family** is registered on HIP; `inkling2` is not.
- **No tensor-core `attn::decode` (m>=2)** — that path is used by the legacy/inkling2
  decode and is not needed by Qwen4; HIP uses software/scalar fallbacks instead.
- **SealKV (`seal2/3/4`) is not ported** on HIP; use `kv=bf16` or `kv=fp8`.
- **Drafters:** only native **MTP** works. `suffix`, `dflash2`, `dspark` and the GPU
  `hybrid` drafter fail loud (their GPU libraries are not ported).
- **Vision:** the GPU vision tower is not ported; use `--no-vision` (the host/CPU path
  is available).
- **Quantization:** the HIP loader supports `f32/f16/bf16`, `q4_0/q5_0/q8_0`,
  `q4_k/q5_k/q6_k`, `iq4_nl/iq4_xs`, `mxfp4/nvfp4`, plus the dense formats it maps.
  **IQ1/IQ2/IQ3 (`iq1_m`, `iq2_xxs/xs/s`, `iq3_xxs/s`) are not supported** — a model that
  uses them (e.g. a mixed "IQ3_XXS" quant) is rejected at load time with
  `unsupported ggml_type`. `q3_k` is not supported either.
- **CI:** intentionally none. Build and test by hand with the commands below.

## Build

```bash
export ROCM_PATH=/opt/rocm                  # or your ROCm install root

cmake --preset gfx1100                      # verified: RDNA3 gfx1100
cmake --build --preset gfx1100 -j           # -> build/gfx1100/seppia

cmake --preset gfx1200                      # untested: RDNA4 gfx1200
cmake --build --preset gfx1200 -j           # -> build/gfx1200/seppia

cmake --preset gfx1201                      # untested: RDNA4 gfx1201
cmake --build --preset gfx1201 -j           # -> build/gfx1201/seppia
```

The HIP build needs the ROCm HIP runtime and `hipBLASLt`. Do not build the HIP target
with the CUDA toolkit. The CUDA target is not re-verified here.

## Tests

- CPU tests: `cmake --workflow --preset cpu-tests`.
- MTP window unit test: `ctest --test-dir build/gfx1100 -R qwen4_mtp_window`.
- L0 GPU tests are registered for the HIP build; run them **on the GPU box**, e.g.
  `ctest --test-dir build/gfx1100 -L l0` (the `gfx1100` test preset only drives `cpu`).
- The authoritative compile/run gate lives on the AMD box; clangd on a machine without
  ROCm reports false errors for the `*_hip` sources (see `.clangd`).

Not covered: CUDA re-verification, RDNA4, bit-exact spec-invariance at temperature 0,
long-running soak.

## Benchmarks (gfx1100, verified)

Qwen4-35B-A3B `UD-Q4_K_M` (dense `int8`, experts `iq4_xs/q5_k`), loop `T=2`,
`kv=fp8`, greedy (`temperature=0`), 300 generated tokens, one fixed prompt:

| Context / VRAM | Baseline (`--drafter none`) | Native MTP (`--drafter mtp --draft-tokens 3`) |
|---|---:|---:|
| 16k, all experts resident (`--vram-budget auto`) | 60.8 tok/s | 92.7 tok/s |
| 36k prompt, 232/256 experts (`--vram-budget 21gb`) | 52.1 tok/s | 74.6 tok/s |
| 512k cap, short prompt, 232/256 experts | 57.8 tok/s | 88.0 tok/s |

Spec acceptance is content-dependent. Beyond 32k prompt tokens the MTP window is what
keeps acceptance from collapsing.

**Prefill** is the weak side: about **1.4–1.6k tok/s** here. Strata reports roughly
2.8–3.5k tok/s on the same card, but that is a different quant (`IQ3_XXS`) and config, so
treat it as an order-of-magnitude reference only (roughly 2–3× gap). Decode is close to
the reference in day-to-day chat.

These are single-machine numbers on one RX 7900 XTX; treat them as directional.

## Architecture notes

- The AMD matrix path is a wave32 WMMA layer (`mma.cuh`), used by MoE, GDN and GQA
  prefill. Code that was CUDA-layout `mma.sync` (m16n8k16) is either re-laid out for the
  AMD 16x16x16 WMMA or routed to a software/scalar fallback.
- Backend-specific code is gated with `SEPPIA_HIP_BACKEND`; CUDA sources were reorganized
  into `core/cuda`, `engine/cuda`, etc. CUDA behaviour is intended unchanged but was not
  re-verified.
- `--vram-budget` controls how many experts stay in VRAM; the remainder park in pinned
  host RAM. Spec decode benefits strongly from keeping experts resident.

**Provenance of the loop implementation.** The looped-attention support
(`src/kernels/loop_hip/`, `src/models/qwen4/loop_adapter.*`,
`src/kernels/loop/loop_cuda_stub.*` and the matching L0 tests) does not exist upstream — it
was written for this fork. If you want to carry it over, please take it together with the
commits from this branch (merge or cherry-pick) rather than copying the files: the history
carries the review context and the order of the changes. This is a courtesy request, not an
additional license term; the code remains under BUSL-1.1.

## License & authorship

The HIP port is a fork of [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) and
inherits its **BUSL-1.1** license (see [LICENSE](../LICENSE)). It is **not affiliated with
or endorsed by Sfumato AI**; the upstream CLA and commercial-license contacts apply to
the upstream project only.
