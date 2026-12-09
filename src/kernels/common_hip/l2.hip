#include "kernels/common_hip/l2.h"
#include "kernels/common_hip/l2.cuh"

namespace seppia::kernels::l2 {

bool hints_enabled() noexcept {
    return SEPPIA_L2_HINTS != 0;
}

int cuda_toolkit_version() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
    return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#elif defined(HIP_VERSION_MAJOR) && defined(HIP_VERSION_MINOR)
    // HIP toolkit in the same major*1000+minor*10 encoding the CUDA fields use.
    return HIP_VERSION_MAJOR * 1000 + HIP_VERSION_MINOR * 10;
#else
    return 0;
#endif
}

}
