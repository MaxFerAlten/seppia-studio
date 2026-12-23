// HIP shim for kernels/moe/nvfp4_decode.h (SSOT). The whole nvfp4 decode
// family (constexpr scratch sizers, HcWrite, launchers, routing predicate)
// lives in kernels/moe_hip/moe.h so every moe_hip TU and nn/moe.cpp see one
// declaration set. The gfx1151 kernels behind the launchers are not ported:
// supports_nvfp4_bf16tc_decode answers false inline and the launchers qwen4
// calls are fail-loud stubs in moe_hip/unported.hip (see docs/HIP.md
// "Known limitations"). down_nvfp4_bf16tc_slots / _residual / _sigmoid_gate
// have no HIP caller yet: declared for API fidelity, deliberately undefined.
#pragma once

#include "kernels/moe_hip/moe.h"