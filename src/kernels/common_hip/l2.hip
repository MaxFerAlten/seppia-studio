#include "kernels/common_hip/l2.h"
#include "kernels/common_hip/l2.cuh"

namespace seppia::kernels::l2 {

bool hints_enabled() noexcept {
    return SEPPIA_L2_HINTS != 0;
}

int cuda_toolkit_version() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
    return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
    // HIP backend: there is no CUDA toolkit, and L2 hints are CUDA-only
    // (structurally disabled here — hints_enabled() == false). Returning the
    // HIP version in the CUDA encoding made doctor print "built with CUDA
    // 7.16, needs 13.4+"; 0 yields the honest "needs CUDA 13.4+ toolkit".
    return 0;
#endif
}

}
