#pragma once

// HIP: kernels/attn/gqa_qsa.h is backend-neutral (POD descriptors + declarations
// only), so the mirror re-exports it verbatim and model code compiles against a
// single GQA/QSA API on both backends. Kernels with no gfx1151 port yet fail
// loud in attn_hip/unported.hip; see docs/HIP.md "Known limitations".
#include "kernels/attn/gqa_qsa.h"