# HIP / ROCm port (fork)

This fork adds an **AMD HIP/ROCm** backend to Seppia. Upstream Seppia is CUDA-only;
this backend lives behind the same seams and keeps the CUDA path unchanged.

> **Status: experimental.** Only the pieces listed below were ported and exercised.
> Unsupported features fail loud rather than silently producing wrong output.

## Verified hardware

- **RDNA3 `gfx1100`** (e.g. Radeon RX 7900 XTX, 24 GiB): built and run end to end.
- ROCm 7.2.4 (`ROCM_PATH=/opt/rocm`), `hipBLASLt` for the dense GEMMs.
- **RDNA4** (`gfx1200`/`gfx1201`): planned, **not validated**. The AMD WMMA helpers in
  `src/kernels/common_hip/mma.cuh` must be re-verified there before being trusted; there
  is no `gfx1200` CMake preset yet.

## What is ported

| Area | State |
|---|---|
| CMake backend (`SEPPIA_ENABLE_HIP`), `gfx1100` preset, ROCm discovery | working |
| `core/hip`, `gpu/hip` (device facts probe), `blas_hip` (hipBLASLt) | working |
| Kernel mirrors: `common`, `norm`, `rope`, `head`, `control` | working |
| `dense_hip` | mirror; multi-token (m>=2) uses a software/vec fallback (TC bodies not ported) |
| `attn_hip` | GQA prefill (dense + sparse QSA) on AMD wave32 WMMA; **GQA decode is scalar m=1..8** |
| `moe_hip` | WMMA wgemm (generic body), sparse experts, VRAM/host expert cache |
| `gdn_hip` | chunked prefill on AMD WMMA (head_dim 128), recurrent step with per-token snapshots |
| `loop_hip` | looped-adapter loader, LoRA-apply, CrossPassMixer, sticky gate; **T=2** on decode/prefill/verify |
| Qwen4 model host layer + kernels + `nn` layer + engine glue | working |
| Native **MTP** drafter (top-k helpers ported) and speculative decode | working |
| KV | `fp8` (and `bf16`); `--kv-grow`, `--kv-disk` parking |
| **512k context**, loop **T=2** | working on `gfx1100` |
| L0 kernel tests (moe cache/experts, dense, attention, bitlock, pruned unembed, gdn, WMMA) | registered and runnable on the GPU box |

### Speculative decode on HIP

At `temperature=0` the narrow verify uses the decode batch path; on HIP Qwen4 full
attention runs through `attn::gqa_decode` (a scalar kernel that handles m=1..8), so the
decode path is both correct and faster than routing narrow verify through the prefill
path. A previously added HIP-only reroute is now opt-in via
`SEPPIA_HIP_A1_REROUTE=1`. Spec decode also works at `temperature>0` and with
presence/frequency penalties.

## Known limitations (fail loud)

- **Only the `qwen4` family** is registered on HIP; `inkling2` is not.
- **No tensor-core `attn::decode` (m>=2)** — that path is used by the legacy/inkling2
  decode and is not needed by Qwen4.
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

## Build

```bash
export ROCM_PATH=/opt/rocm          # or your ROCm install root
cmake --preset gfx1100              # RDNA3 (gfx1100)
cmake --build --preset gfx1100 -j   # -> build/gfx1100/seppia
```

The HIP build needs the ROCm HIP runtime and `hipBLASLt`. Do not build the HIP target
with the CUDA toolkit. The CUDA build is unaffected.

## Tests

- CPU tests: `cmake --workflow --preset cpu-tests`.
- L0 GPU tests are registered for the HIP build; run them **on the GPU box**, e.g.
  `ctest --test-dir build/gfx1100 -L l0` (the `gfx1100` test preset only drives `cpu`).
- The authoritative compile/run gate lives on the AMD box; clangd on a machine without
  ROCm reports false errors for the `*_hip` sources (see `.clangd`).

## Benchmarks (gfx1100, verified)

Qwen4-35B-A3B `UD-Q4_K_M` (dense `int8`, experts `iq4_xs/q5_k`), loop `T=2`,
`kv=fp8`, greedy (`temperature=0`), 300 generated tokens, one fixed prompt:

| Config | Context / VRAM | Baseline (`--drafter none`) | Native MTP (`--drafter mtp --draft-tokens 3`) |
|---|---|---:|---:|
| All experts resident | 16k / `--vram-budget auto` | 60.8 tok/s | **92.7 tok/s** |
| 232/256 experts resident | 512k / `--vram-budget 21gb` | 57.8 tok/s | **88.0 tok/s** |

Spec acceptance is content-dependent (about 1.6-1.75 accepted drafts per round with three
draft tokens in these runs). `temperature>0` spec decode measured 91.9 tok/s in the
all-resident configuration.

These are single-machine numbers on one RX 7900 XTX; treat them as directional.

## Architecture notes

- The AMD matrix path is a wave32 WMMA layer (`mma.cuh`), used by MoE, GDN and GQA
  prefill. Code that was CUDA-layout `mma.sync` (m16n8k16) is either re-laid out for the
  AMD 16x16x16 WMMA or routed to a software/scalar fallback.
- Backend-specific code is gated with `SEPPIA_HIP_BACKEND`; the CUDA path is unchanged.
- `--vram-budget` controls how many experts stay in VRAM; the remainder park in pinned
  host RAM. Spec decode benefits strongly from keeping experts resident.

## License & authorship

The HIP port is a fork of [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) and
inherits its **BUSL-1.1** license (see [LICENSE](../LICENSE)). It is **not affiliated with
or endorsed by Sfumato AI**; the upstream CLA and commercial-license contacts apply to
the upstream project only.
