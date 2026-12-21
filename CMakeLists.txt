cmake_minimum_required(VERSION 3.28)

project(seppia LANGUAGES C CXX)

option(SEPPIA_ENABLE_CUDA "Build CUDA backend, kernels, and GPU tests" ON)
option(SEPPIA_ENABLE_HIP "Build HIP backend skeleton for AMD ROCm (fork: RDNA3/RDNA4 port)" OFF)
option(SEPPIA_BUILD_TESTS "Build Seppia test targets" ON)
option(SEPPIA_BUILD_CLI "Build Seppia CLI binary" ON)
option(SEPPIA_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on Seppia targets" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(SEPPIA_HAS_SM120A_ENABLED OFF)
if(SEPPIA_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
  endif()
  find_package(CUDAToolkit REQUIRED)

  set(_seppia_120a_archs)
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_arch MATCHES "^(12[01])(a|f)?(-(real|virtual))?$")
      list(APPEND _seppia_120a_archs ${CMAKE_MATCH_1})
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _seppia_120a_archs)
  if(_seppia_120a_archs AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(SEPPIA_HAS_SM120A_ENABLED ON)
  endif()
endif()

if(SEPPIA_ENABLE_HIP)
  # ROCm layout discovery — no hardcoded toolchain paths in presets/CI:
  #  - standard env var ROCM_PATH (set by ROCm packages / setenv.sh; /opt/rocm);
  #  - ROCm 7.2+ moved compiler + runtime libs into a versioned "core"
  #    component ($ROCM_PATH/core-X.Y, alternatives-managed via
  #    $ROCM_PATH/core); classic layouts (<= 7.1) keep everything under
  #    $ROCM_PATH directly. Both are covered below.
  # An explicit -DCMAKE_PREFIX_PATH / -DCMAKE_HIP_COMPILER always wins.
  if(NOT DEFINED CMAKE_PREFIX_PATH AND DEFINED ENV{ROCM_PATH})
    if(EXISTS "$ENV{ROCM_PATH}/core/lib/cmake/hip")
      list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}/core")
    else()
      list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
    endif()
  endif()
  if(NOT DEFINED CMAKE_PROGRAM_PATH AND DEFINED ENV{ROCM_PATH})
    # HIP compiler search paths (hipcc / amdclang++) for both layouts.
    if(EXISTS "$ENV{ROCM_PATH}/core/bin")
      list(APPEND CMAKE_PROGRAM_PATH "$ENV{ROCM_PATH}/core/bin")
    endif()
    if(EXISTS "$ENV{ROCM_PATH}/bin")
      list(APPEND CMAKE_PROGRAM_PATH "$ENV{ROCM_PATH}/bin")
    endif()
  endif()
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx1100)
  endif()
  find_package(hip REQUIRED)
  # blas_hip needs hipBLASLt — the ROCm mirror of CUDA's cublasLt (which the
  # CUDA seppia_kernels_blas links as CUDA::cublasLt). The package ships the
  # roc::hipblaslt imported target; $ROCM_PATH/core is already on
  # CMAKE_PREFIX_PATH via the discovery block above.
  find_package(hipblaslt REQUIRED)
  # ROCm's hip-config-amd.cmake appends SHELL:-x hip and
  # --offload-arch=<gfx> to hip::device's INTERFACE_COMPILE_OPTIONS, gated on
  # COMPILE_LANGUAGE:CXX. The *_hip libraries carry no HIP-device CXX sources
  # (their .hip units get -x hip and the arch from CMake's HIP rules, not from
  # the interface — verified in build.make), so nothing hit this before;
  # host-only CXX TUs that link the HIP stack (L0 tests, P3.1, loop_hip host
  # helpers) receive the flags and fail on compilers that don't know them (the
  # project CXX compiler is g++). Strip them from the imported target's
  # interface options: host TUs compile as plain C++.
  get_property(_hip_device_opts TARGET hip::device PROPERTY INTERFACE_COMPILE_OPTIONS)
  if(_hip_device_opts)
    # hip-config quoted-expands its ARGN list, so the values store as
    # 2-element lists for "-x hip" and single genexes for --offload-arch.
    # Drop only the genex fragments that target CXX host compilation.
    list(FILTER _hip_device_opts EXCLUDE REGEX "COMPILE_LANGUAGE:CXX>:SHELL:-x( hip)?$|^hip>$|COMPILE_LANGUAGE:CXX>:SHELL:--offload-arch=")
    set_property(TARGET hip::device PROPERTY INTERFACE_COMPILE_OPTIONS "${_hip_device_opts}")
  endif()
  set(SEPPIA_HIP_PRESET "rdna3_24gb" CACHE STRING
      "Serving preset name for the HIP backend (P1.1 placeholder; runtime profile lands later)")
endif()

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(Threads REQUIRED)
add_subdirectory(third_party)

function(seppia_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324)
    if(SEPPIA_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
  else()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
    endif()
    if(SEPPIA_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
  endif()
  if(SEPPIA_ENABLE_CUDA)
    target_compile_options(${target} PRIVATE
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
    )
    if(MSVC)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj>"
      )
    endif()
  endif()
endfunction()

function(seppia_link target vis)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries(${target} INTERFACE ${ARGN})
  else()
    target_link_libraries(${target} ${vis} ${ARGN})
  endif()
endfunction()

macro(seppia_static_library name)
  set(_seppia_sources ${ARGN})
  set(_seppia_120a_sources ${_seppia_sources})
  list(FILTER _seppia_sources EXCLUDE REGEX "_120a\\.cu$")
  list(FILTER _seppia_120a_sources INCLUDE REGEX "_120a\\.cu$")

  add_library(${name} STATIC ${_seppia_sources})
  target_include_directories(${name} PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )
  seppia_apply_warnings(${name})
  if(_seppia_120a_sources AND SEPPIA_HAS_SM120A_ENABLED)
    add_library(${name}_120a OBJECT ${_seppia_120a_sources})
    target_include_directories(${name}_120a PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    set_target_properties(${name}_120a PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      if((CMAKE_VERSION VERSION_GREATER_EQUAL "3.31.8" AND CMAKE_VERSION VERSION_LESS "4.0") OR
         CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.2")
        set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES "120f-real")
      else()
        set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES OFF)
        target_compile_options(${name}_120a PRIVATE
          "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120f,code=sm_120f>"
        )
      endif()
    elseif(CMAKE_VERSION VERSION_LESS "3.31")
      set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES OFF)
      foreach(_a IN LISTS _seppia_120a_archs)
        target_compile_options(${name}_120a PRIVATE
          "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
        )
      endforeach()
    else()
      set(_seppia_120_real_archs)
      foreach(_a IN LISTS _seppia_120a_archs)
        list(APPEND _seppia_120_real_archs "${_a}a-real")
      endforeach()
      set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES "${_seppia_120_real_archs}")
    endif()
    if(TARGET seppia_core_cuda)
      target_link_libraries(${name}_120a PRIVATE seppia_core_cuda)
    endif()
    seppia_apply_warnings(${name}_120a)
    target_sources(${name} PRIVATE $<TARGET_OBJECTS:${name}_120a>)
  endif()
endmacro()

macro(seppia_library name dir)
  set(_seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cpp")
  if(SEPPIA_ENABLE_CUDA)
    list(APPEND _seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cu")
  endif()
  if(SEPPIA_ENABLE_HIP)
    list(APPEND _seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.hip")
  endif()
  file(GLOB _seppia_glob_sources CONFIGURE_DEPENDS ${_seppia_patterns})
  if(_seppia_glob_sources)
    seppia_static_library(${name} ${_seppia_glob_sources})
  else()
    add_library(${name} INTERFACE)
    target_include_directories(${name} INTERFACE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
  endif()
endmacro()

seppia_library(seppia_core_host src/core/host)
seppia_link(seppia_core_host PUBLIC Threads::Threads)
seppia_link(seppia_core_host PRIVATE spdlog::spdlog nlohmann_json::nlohmann_json)
if(UNIX AND NOT APPLE)
  seppia_link(seppia_core_host PRIVATE ${CMAKE_DL_LIBS})
endif()

seppia_library(seppia_weights src/weights)
seppia_link(seppia_weights PUBLIC seppia_core_host)

seppia_library(seppia_gpu_host src/gpu/host)
seppia_link(seppia_gpu_host PUBLIC seppia_core_host)

seppia_library(seppia_tier_host src/tier/host)
seppia_link(seppia_tier_host PUBLIC seppia_core_host)

seppia_library(seppia_text src/text)
seppia_link(seppia_text PUBLIC seppia_core_host nlohmann_json::nlohmann_json)
seppia_link(seppia_text PRIVATE seppia_utf8proc seppia_jinja seppia_xgrammar)

seppia_static_library(seppia_model_inkling2_host
  src/models/inkling2/edit.cpp
  src/models/inkling2/name_map.cpp
  src/models/inkling2/probe.cpp
  src/models/inkling2/prompt_format.cpp
)
target_link_libraries(seppia_model_inkling2_host PUBLIC seppia_core_host seppia_text)
target_link_libraries(seppia_model_inkling2_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_qwen4_host
  src/models/qwen4/moe_host.cpp
  src/models/qwen4/ple.cpp
  src/models/qwen4/probe.cpp
  src/models/qwen4/prompt_format.cpp
)
target_link_libraries(seppia_model_qwen4_host PUBLIC seppia_core_host seppia_text)
target_link_libraries(seppia_model_qwen4_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_mistral5_host
  src/models/mistral5/arch.cpp
  src/models/mistral5/probe.cpp
  src/models/mistral5/prompt_format.cpp
)
target_link_libraries(seppia_model_mistral5_host PUBLIC seppia_core_host seppia_text)
target_link_libraries(seppia_model_mistral5_host PRIVATE nlohmann_json::nlohmann_json)

# Qwen4 loop adapter loader (strata_dual_coda_loop_v1): host-only FP32 pre-fold,
# built from the existing core/host safetensors reader. Device upload lands with the
# forward-graph wiring phase, so this target stays backend-neutral.
seppia_static_library(seppia_loop_adapter_host
  src/models/qwen4/loop_adapter.cpp
)
target_link_libraries(seppia_loop_adapter_host PUBLIC seppia_core_host)

seppia_static_library(seppia_models_common_host
  src/models/common/dflash2_host.cpp
  src/models/common/nvfp4_reorder.cpp
  src/models/common/qcache.cpp
  src/models/common/registry.cpp
  src/models/common/suffix.cpp
)
target_link_libraries(seppia_models_common_host PUBLIC seppia_core_host seppia_weights seppia_text)
target_link_libraries(seppia_models_common_host PRIVATE seppia_model_inkling2_host seppia_model_qwen4_host seppia_model_mistral5_host nlohmann_json::nlohmann_json)

seppia_library(seppia_image src/image)
seppia_link(seppia_image PUBLIC seppia_core_host)
seppia_link(seppia_image PRIVATE seppia_stb seppia_webp)

seppia_library(seppia_engine_host src/engine/host)
seppia_link(seppia_engine_host PUBLIC
  seppia_core_host
  seppia_gpu_host
  seppia_tier_host
  seppia_models_common_host
  seppia_model_inkling2_host
  seppia_model_qwen4_host
  seppia_model_mistral5_host
  seppia_weights
)

seppia_library(seppia_serve src/serve)
seppia_link(seppia_serve PUBLIC seppia_engine_host seppia_text seppia_image nlohmann_json::nlohmann_json)
seppia_link(seppia_serve PRIVATE httplib::httplib)

set(WEB_UI_H "${CMAKE_BINARY_DIR}/generated/serve/web_ui.h")
get_target_property(_seppia_serve_type seppia_serve TYPE)
if(EXISTS "${CMAKE_SOURCE_DIR}/web/index.html" AND NOT _seppia_serve_type STREQUAL "INTERFACE_LIBRARY")
  add_custom_command(
    OUTPUT "${WEB_UI_H}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/web/index.html
      -DOUTPUT=${WEB_UI_H}
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/web/index.html"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/web_ui.h from web/index.html"
    VERBATIM
  )
  target_sources(seppia_serve PRIVATE "${WEB_UI_H}")
  target_include_directories(seppia_serve PRIVATE "${CMAKE_BINARY_DIR}/generated")
endif()

if(SEPPIA_ENABLE_HIP)
  seppia_library(seppia_core_hip src/core/hip)
  seppia_link(seppia_core_hip PUBLIC seppia_core_host hip::device)
  target_compile_definitions(seppia_core_hip PRIVATE SEPPIA_HIP_PRESET="${SEPPIA_HIP_PRESET}")
  seppia_library(seppia_gpu_hip src/gpu/hip)
  seppia_link(seppia_gpu_hip PUBLIC seppia_gpu_host seppia_core_hip hip::device)
  seppia_library(seppia_kernels_blas_hip src/kernels/blas_hip)
  # roc::hipblaslt mirrors the CUDA block's CUDA::cublasLt on seppia_kernels_blas:
  # blas.hip run_gemm calls the hipBLASLt API (symbols stay undefined in the
  # static lib until an executable links them).
  seppia_link(seppia_kernels_blas_hip PUBLIC seppia_core_hip hip::device roc::hipblaslt)
  # Same seam define as the other kernel libs: blas.h/blas.hip use seppia::Stream;
  # without it this TU would mangle CUstream_st* while every other HIP TU sees
  # hipStream_t (undefined reference at the phase-3 engine link).
  target_compile_definitions(seppia_kernels_blas_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  # P1.2 test gate: facts probe executable (attribute queries only, no allocations).
  if(NOT WIN32)
    add_executable(hip_facts_probe tools/hip_facts_probe.hip)
    target_include_directories(hip_facts_probe PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    target_link_libraries(hip_facts_probe PRIVATE seppia_gpu_hip)
    seppia_apply_warnings(hip_facts_probe)
  endif()

  # Phase-2 kernel mirrors (hipify-perl output + fix-ups; see tools/hipify_bulk.sh).
  # SEPPIA_HIP_BACKEND makes the shared seam (include/seppia/types.h) resolve
  # seppia::Stream to hipStream_t in HIP builds (CUDA builds keep CUstream_st*).
  seppia_library(seppia_kernels_common_hip src/kernels/common_hip)
  seppia_link(seppia_kernels_common_hip PUBLIC seppia_core_hip)
  target_compile_definitions(seppia_kernels_common_hip PUBLIC SEPPIA_HIP_BACKEND=1)
  foreach(_klib dense_hip moe_hip control_hip attn_hip head_hip norm_hip rope_hip gdn_hip
                 loop_hip)
    seppia_library(seppia_kernels_${_klib} src/kernels/${_klib})
    seppia_link(seppia_kernels_${_klib} PUBLIC seppia_kernels_common_hip seppia_core_hip)
    target_compile_definitions(seppia_kernels_${_klib} PUBLIC SEPPIA_HIP_BACKEND=1)
  endforeach()
  # Phase-3 gdn WMMA port: enable the chunked-prefill tensor-core path
  # (head_dim==128) for the gdn kernel library only. Other kernels keep their
  # TC paths gated off (SEPPIA_HIP_ENABLE_TC undefined there).
  target_compile_definitions(seppia_kernels_gdn_hip PRIVATE SEPPIA_HIP_ENABLE_TC=1)

  # --- P3.2: HIP application layer (engine / model / CLI) ------------------
  # Mirrors the CUDA block below; added incrementally as each layer is ported so
  # configure stays green at every step. P3.2a = engine glue, P3.2b = nn, P3.2c =
  # qwen4 model (stage 1: host seams; stage 2: qwen4_kernels hip port). The CLI
  # executable + tier_hip + dflash2 land in P3.2d. SEPPIA_BUILD_CLI stays OFF
  # until the seppia target links.

  # P3.2a: engine HIP glue (static library). P3.2d completes the link closure:
  # tier_hip + models_common_hip + model_qwen4_hip (mirrors the CUDA
  # seppia_engine_cuda block; inkling2 stays gated — engine_host already
  # carries inkling2_host, which provides edit::parse for the edit_hip.cpp
  # shim living in this directory (globbed; moved from models/common at the
  # lint fix — common stays model-agnostic). SEPPIA_HIP_BACKEND=1 makes the
  # shared seam (include/seppia/types.h)
  # resolve seppia::Stream to hipStream_t for these TUs, matching the kernel libs.
  seppia_library(seppia_engine_hip src/engine/hip)
  seppia_link(seppia_engine_hip PUBLIC
    seppia_engine_host
    seppia_gpu_hip
    seppia_core_hip
    seppia_tier_hip
    seppia_models_common_hip
    seppia_model_qwen4_hip
    seppia_model_mistral5_hip
  )
  target_compile_definitions(seppia_engine_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  # P3.2b: nn layer HIP mirror. Same src/nn/*.cpp sources as the CUDA seppia_nn,
  # compiled with SEPPIA_HIP_BACKEND=1 against the *_hip kernel libs. The seams
  # inside src/nn (seppia/bf16.h, seppia::Stream, kernels/X -> kernels/X_hip,
  # #ifdef-gated runtime APIs) let these shared sources build on both backends;
  # the CUDA path is untouched (#else branches). Link list mirrors the CUDA
  # seppia_nn block. model_qwen4_hip (P3.2c) links this.
  seppia_library(seppia_nn_hip src/nn)
  seppia_link(seppia_nn_hip PUBLIC
    seppia_kernels_norm_hip
    seppia_kernels_rope_hip
    seppia_kernels_dense_hip
    seppia_kernels_blas_hip
    seppia_kernels_attn_hip
    seppia_kernels_moe_hip
    seppia_kernels_head_hip
    seppia_core_hip
  )
  target_compile_definitions(seppia_nn_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  # P3.2d: models/common HIP mirror. Stands in for the unported CUDA
  # seppia_models_common: vision_host.cpp (streamed vision-tower weight
  # staging, #ifdef-seamed for both backends). The edit::load HIP shim moved
  # to src/engine/hip/edit_hip.cpp (lint: common stays model-agnostic; only
  # engine/hip consumes edit::load). dflash2 stays out: its only closure
  # entry was draft::make, gated in engine/hip/live.cpp.
  seppia_static_library(seppia_models_common_hip
    src/models/common/vision_host.cpp
    src/models/common/dflash2_topk_hip.hip
  )
  seppia_link(seppia_models_common_hip PUBLIC seppia_core_hip seppia_models_common_host)
  target_compile_definitions(seppia_models_common_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  # P3.2d: tier HIP mirror (KV parking). Port of tier/cuda (make.cpp /
  # host_ram.cpp / internal.h): the CudaDisk wrapper becomes HipDisk over the
  # portable tier/host disk store; the cuda:: helpers resolve via core/hip.
  seppia_library(seppia_tier_hip src/tier/hip)
  seppia_link(seppia_tier_hip PUBLIC seppia_tier_host seppia_core_hip)
  target_compile_definitions(seppia_tier_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  # P3.2c: qwen4 model HIP mirror. Same shared sources as the CUDA
  # seppia_model_qwen4 (mtp/qwen4/qwen4_forward/qwen4_load/qwen4_spec/vision),
  # with qwen4_kernels.hip as the HIP port of qwen4_kernels.cu (the .cu stays
  # untouched for the CUDA build). kernels/vision/vision.cu has no HIP
  # counterpart: vision.cpp is a fail-loud stub on HIP and the engine/model
  # gates keep text-only paths off the vision tower.
  # The seams inside the sources (seppia/bf16.h, seppia::Stream, kernels/X ->
  # kernels/X_hip, the cuda::->hip:: namespace alias, #ifdef-gated runtime APIs)
  # let these shared sources build on both backends; the CUDA path is untouched
  # (#else branches). Link list mirrors the CUDA block: gdn + control kernels
  # are listed explicitly because nn does not carry them (same as CUDA
  # seppia_nn); models_common_host (registry/qcache/suffix/nvfp4_reorder/
  # dflash2_host) + models_common_hip (vision_host for the vision.cpp vh::
  # symbols) stand in for the unported seppia_models_common GPU lib.
  # Static-lib stage: the final executable link lands with the CLI (P3.2d).
  seppia_static_library(seppia_model_qwen4_hip
    src/models/qwen4/mtp.cpp
    src/models/qwen4/qwen4.cpp
    src/models/qwen4/qwen4_forward.cpp
    src/models/qwen4/qwen4_kernels.hip
    src/models/qwen4/qwen4_load.cpp
    src/models/qwen4/qwen4_spec.cpp
    src/models/qwen4/vision.cpp
  )
  seppia_link(seppia_model_qwen4_hip PUBLIC
    seppia_model_qwen4_host
    seppia_models_common_host
    seppia_models_common_hip
    seppia_nn_hip
    seppia_kernels_gdn_hip
    seppia_kernels_control_hip
    seppia_kernels_loop_hip
    seppia_loop_adapter_host
  )
  target_compile_definitions(seppia_model_qwen4_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  seppia_static_library(seppia_model_mistral5_hip
    src/models/mistral5/forward.cpp
    src/models/mistral5/load.cpp
    src/models/mistral5/mistral5.cpp
    src/models/mistral5/kernels/m5.hip
  )
  seppia_link(seppia_model_mistral5_hip PUBLIC
    seppia_model_mistral5_host
    seppia_models_common_host
    seppia_nn_hip
  )
  target_compile_definitions(seppia_model_mistral5_hip PUBLIC SEPPIA_HIP_BACKEND=1)

  # P3.2d: CLI executable mirror of the CUDA block below. The cli/*.cpp sources
  # are backend-neutral (they compiled unmodified on the HIP link probe); the
  # link closure rides on seppia_engine_hip (which now carries tier_hip +
  # models_common_hip + model_qwen4_hip).
  if(SEPPIA_BUILD_CLI)
    file(GLOB _seppia_cli_sources CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/cli/*.cpp")
    if(_seppia_cli_sources)
      add_executable(seppia ${_seppia_cli_sources})
      target_include_directories(seppia PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
      )
      target_link_libraries(seppia PRIVATE
        seppia_serve
        seppia_text
        seppia_image
        seppia_engine_hip
      )
      if(WIN32)
        target_link_libraries(seppia PRIVATE ws2_32)
      elseif(UNIX AND NOT APPLE)
        set_target_properties(seppia PROPERTIES
          BUILD_RPATH "$ORIGIN"
          INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN"
        )
      endif()
      seppia_apply_warnings(seppia)
      install(TARGETS seppia RUNTIME DESTINATION bin)
    endif()
  endif()
endif()

if(SEPPIA_ENABLE_CUDA)
  seppia_library(seppia_core_cuda src/core/cuda)
  seppia_link(seppia_core_cuda PUBLIC seppia_core_host CUDA::cudart)
  if(SEPPIA_HAS_SM120A_ENABLED)
    set(_seppia_120_defs SEPPIA_HAS_SM120A=1)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      list(APPEND _seppia_120_defs SEPPIA_HAS_SM120F=1)
    else()
      foreach(_a IN LISTS _seppia_120a_archs)
        list(APPEND _seppia_120_defs SEPPIA_HAS_SM${_a}A_ARCH=1)
      endforeach()
    endif()
    get_target_property(_core_cuda_type seppia_core_cuda TYPE)
    if(_core_cuda_type STREQUAL "INTERFACE_LIBRARY")
      target_compile_definitions(seppia_core_cuda INTERFACE ${_seppia_120_defs})
    else()
      target_compile_definitions(seppia_core_cuda PUBLIC ${_seppia_120_defs})
    endif()
  endif()

  seppia_static_library(seppia_kernels_common
    src/kernels/common/l2.cu
  )
  target_link_libraries(seppia_kernels_common PUBLIC seppia_core_cuda)

  seppia_library(seppia_kernels_blas src/kernels/blas)
  seppia_link(seppia_kernels_blas PUBLIC seppia_core_cuda CUDA::cublasLt)

  foreach(_klib dense moe control)
    seppia_library(seppia_kernels_${_klib} src/kernels/${_klib})
    seppia_link(seppia_kernels_${_klib} PUBLIC seppia_kernels_common seppia_core_cuda)
  endforeach()

  seppia_static_library(seppia_kernels_head
    src/kernels/head/bitmask.cu
    src/kernels/head/penalties.cu
    src/kernels/head/pruned_unembed.cu
    src/kernels/head/radix.cu
    src/kernels/head/select.cu
  )
  target_link_libraries(seppia_kernels_head PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_attn
    src/kernels/attn/decode_lb.cu
    src/kernels/attn/decode_m1.cu
    src/kernels/attn/decode_seal.cu
    src/kernels/attn/decode_seal_low.cu
    src/kernels/attn/decode_tc.cu
    src/kernels/attn/dispatch.cpp
    src/kernels/attn/gqa_decode.cu
    src/kernels/attn/gqa_prefill.cu
    src/kernels/attn/prefill.cu
    src/kernels/attn/prefill_lb.cu
    src/kernels/attn/prefill_seal.cu
    src/kernels/attn/qsa_indexer.cu
    src/kernels/attn/seal_pack.cu
  )
  target_link_libraries(seppia_kernels_attn PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_norm
    src/kernels/norm/norm.cu
  )
  target_link_libraries(seppia_kernels_norm PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_rope
    src/kernels/rope/rope.cu
  )
  target_link_libraries(seppia_kernels_rope PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_gdn
    src/kernels/gdn/conv1d.cu
    src/kernels/gdn/norm_gated.cu
    src/kernels/gdn/prefill.cu
    src/kernels/gdn/recurrent.cu
  )
  target_link_libraries(seppia_kernels_gdn PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_nn
    src/nn/attn.cpp
    src/nn/embedding.cpp
    src/nn/head.cpp
    src/nn/linear.cpp
    src/nn/mlp.cpp
    src/nn/moe.cpp
    src/nn/norm.cpp
  )
  target_link_libraries(seppia_nn PUBLIC
    seppia_kernels_norm
    seppia_kernels_rope
    seppia_kernels_dense
    seppia_kernels_blas
    seppia_kernels_attn
    seppia_kernels_moe
    seppia_kernels_head
    seppia_core_cuda
  )

  seppia_static_library(seppia_models_common
    src/models/common/dflash2.cpp
    src/models/common/dflash2_kernels.cu
    src/models/common/vision_host.cpp
  )
  target_compile_definitions(seppia_models_common PUBLIC SEPPIA_HAS_CUDA=1)
  target_link_libraries(seppia_models_common PUBLIC
    seppia_models_common_host
    seppia_nn
  )

  seppia_static_library(seppia_model_inkling2
    src/models/inkling2/decode.cpp
    src/models/inkling2/dspark.cpp
    src/models/inkling2/inkling2.cpp
    src/models/inkling2/prefill.cpp
    src/models/inkling2/spec.cpp
    src/models/inkling2/state.cpp
    src/models/inkling2/vision.cpp
    src/models/inkling2/weights.cpp
    src/models/inkling2/kernels/draft/accept.cu
    src/models/inkling2/kernels/draft/attention.cu
    src/models/inkling2/kernels/draft/block.cu
    src/models/inkling2/kernels/draft/fold.cu
    src/models/inkling2/kernels/draft/markov.cu
    src/models/inkling2/kernels/draft/shortlist.cpp
    src/models/inkling2/kernels/vision/vision.cu
  )
  target_link_libraries(seppia_model_inkling2 PUBLIC
    seppia_model_inkling2_host
    seppia_models_common
    seppia_kernels_control
  )

  set(DRAFT_SHORTLIST_INC "${CMAKE_BINARY_DIR}/generated/models/inkling2/kernels/draft/draft_shortlist.inc")
  add_custom_command(
    OUTPUT "${DRAFT_SHORTLIST_INC}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/src/models/inkling2/kernels/draft/draft_shortlist.bin
      -DOUTPUT=${DRAFT_SHORTLIST_INC}
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateShortlist.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/src/models/inkling2/kernels/draft/draft_shortlist.bin"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateShortlist.cmake"
    COMMENT "Generating draft_shortlist.inc from draft_shortlist.bin"
    VERBATIM
  )
  target_sources(seppia_model_inkling2 PRIVATE "${DRAFT_SHORTLIST_INC}")
  target_include_directories(seppia_model_inkling2 PRIVATE "${CMAKE_BINARY_DIR}/generated")

  seppia_library(seppia_gpu_cuda src/gpu/cuda)
  seppia_link(seppia_gpu_cuda PUBLIC seppia_gpu_host seppia_core_cuda)
  seppia_link(seppia_gpu_cuda PRIVATE seppia_kernels_common)

  seppia_library(seppia_tier_cuda src/tier/cuda)
  seppia_link(seppia_tier_cuda PUBLIC seppia_tier_host seppia_core_cuda)

  seppia_static_library(seppia_model_qwen4
    src/models/qwen4/mtp.cpp
    src/models/qwen4/qwen4.cpp
    src/models/qwen4/qwen4_forward.cpp
    src/models/qwen4/qwen4_kernels.cu
    src/models/qwen4/qwen4_load.cpp
    src/models/qwen4/qwen4_spec.cpp
    src/models/qwen4/vision.cpp
    src/models/qwen4/kernels/vision/vision.cu
    src/kernels/loop/loop_cuda_stub.cpp
  )
  target_link_libraries(seppia_model_qwen4 PUBLIC
    seppia_model_qwen4_host
    seppia_models_common
    seppia_kernels_gdn
    seppia_kernels_control
    seppia_loop_adapter_host
  )

  seppia_library(seppia_engine_cuda src/engine/cuda)
  seppia_link(seppia_engine_cuda PUBLIC
    seppia_engine_host
    seppia_tier_cuda
    seppia_gpu_cuda
    seppia_models_common
    seppia_model_inkling2
    seppia_model_qwen4
  )

  if(SEPPIA_BUILD_CLI)
    file(GLOB _seppia_cli_sources CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/cli/*.cpp")
    if(_seppia_cli_sources)
      add_executable(seppia ${_seppia_cli_sources})
      target_include_directories(seppia PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
      )
      target_link_libraries(seppia PRIVATE
        seppia_serve
        seppia_text
        seppia_image
        seppia_engine_cuda
      )
      if(WIN32)
        target_link_libraries(seppia PRIVATE ws2_32)
      elseif(UNIX AND NOT APPLE)
        set_target_properties(seppia PROPERTIES
          BUILD_RPATH "$ORIGIN"
          INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN"
        )
      endif()
      seppia_apply_warnings(seppia)
      install(TARGETS seppia RUNTIME DESTINATION bin)
    endif()
  endif()
endif()

install(FILES LICENSE THIRD_PARTY_NOTICES.txt DESTINATION .)

if(SEPPIA_BUILD_TESTS)
  enable_testing()

  add_library(seppia_test_support INTERFACE)
  target_include_directories(seppia_test_support INTERFACE
    ${PROJECT_SOURCE_DIR}/tests/common
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )

  function(seppia_add_test label name rel_src)
    set(_full_src "${PROJECT_SOURCE_DIR}/${rel_src}")
    if(NOT EXISTS "${_full_src}")
      message(FATAL_ERROR "Missing test source: ${_full_src}")
    endif()
    add_executable(test_${name} "${_full_src}")
    target_link_libraries(test_${name} PRIVATE seppia_test_support ${ARGN})
    seppia_apply_warnings(test_${name})
    if(label STREQUAL "l0" AND NOT MSVC)
      target_compile_options(test_${name} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
      )
    endif()
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS "${label}")
    if(label STREQUAL "l0" OR label STREQUAL "l1")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
    endif()
  endfunction()

  seppia_add_test(cpu design_headers tests/cpu/design_headers.cpp seppia_core_host)
  seppia_add_test(cpu core_parse_math tests/cpu/core_parse_math.cpp seppia_core_host)
  seppia_add_test(cpu core_safetensors tests/cpu/core_safetensors.cpp seppia_core_host)
  seppia_add_test(cpu core_gguf tests/cpu/core_gguf.cpp seppia_core_host)
  seppia_add_test(cpu core_layout_pack tests/cpu/core_layout_pack.cpp seppia_core_host)
  seppia_add_test(cpu core_os_memory tests/cpu/core_os_memory.cpp seppia_core_host)
  seppia_add_test(cpu os_cgroup_mem_info tests/cpu/os_cgroup_mem_info.cpp seppia_core_host)
  seppia_add_test(cpu weights_policy tests/cpu/weights_policy.cpp seppia_weights)
  seppia_add_test(cpu gpu_profile tests/cpu/gpu_profile.cpp seppia_gpu_host)
  seppia_add_test(cpu kv_math tests/cpu/kv_math.cpp seppia_core_host)
  seppia_add_test(cpu kv_sealkv tests/cpu/kv_sealkv.cpp seppia_gpu_host)
  seppia_add_test(cpu tier_host tests/cpu/tier_host.cpp seppia_tier_host)
  seppia_add_test(cpu serve_auth tests/cpu/serve_auth.cpp seppia_core_host)
  seppia_add_test(cpu draft_suffix tests/cpu/draft_suffix.cpp seppia_models_common_host seppia_core_host nlohmann_json::nlohmann_json)
  target_sources(test_draft_suffix PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/history.cpp")
  seppia_add_test(cpu disk_tier tests/cpu/tier_disk.cpp seppia_tier_host)
  seppia_add_test(cpu edit_parser tests/cpu/edit_parser.cpp seppia_model_inkling2_host)
  seppia_add_test(cpu model_name_map tests/cpu/model_name_map.cpp seppia_model_inkling2_host)
  seppia_add_test(cpu model_nvfp4_reorder tests/cpu/model_nvfp4_reorder.cpp seppia_models_common_host)
  seppia_add_test(cpu qcache tests/cpu/models_qcache.cpp seppia_model_inkling2_host seppia_models_common_host)
  seppia_add_test(cpu models_registry tests/cpu/models_registry.cpp seppia_models_common_host)
  # Loop adapter loader (L1 phase): host-only, path from argv, see tests/l0/loop_adapter_load.cpp.
  seppia_add_test(l0 loop_adapter_load tests/l0/loop_adapter_load.cpp seppia_loop_adapter_host)
  seppia_add_test(cpu models_qwen4 tests/cpu/models_qwen4.cpp seppia_model_qwen4_host seppia_models_common_host seppia_gpu_host)
  seppia_add_test(cpu qwen4_mtp_window tests/cpu/qwen4_mtp_window.cpp seppia_core_host)
  if(SEPPIA_ENABLE_CUDA)
    seppia_add_test(cpu models_dflash2 tests/cpu/models_dflash2.cpp seppia_models_common)
  else()
    seppia_add_test(cpu models_dflash2 tests/cpu/models_dflash2.cpp seppia_models_common_host)
  endif()
  seppia_add_test(cpu text_pyjson tests/cpu/text_pyjson.cpp seppia_text)
  seppia_add_test(cpu text_tokenizer tests/cpu/text_tokenizer.cpp seppia_text seppia_model_inkling2_host)
  seppia_add_test(cpu text_stream tests/cpu/text_stream.cpp seppia_text seppia_model_inkling2_host seppia_model_qwen4_host)
  seppia_add_test(cpu text_grammar tests/cpu/text_grammar.cpp seppia_text seppia_model_inkling2_host seppia_model_qwen4_host)
  seppia_add_test(cpu image_decode tests/cpu/image_decode.cpp seppia_image)
  seppia_add_test(cpu engine_options tests/cpu/engine_options.cpp seppia_engine_host seppia_model_qwen4_host seppia_models_common_host seppia_text nlohmann_json::nlohmann_json)
  target_sources(test_engine_options PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/args.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/warm.cpp" "${PROJECT_SOURCE_DIR}/src/cli/opencode.cpp")
  seppia_add_test(cpu engine_scheduler tests/cpu/engine_scheduler.cpp seppia_engine_host)
  seppia_add_test(cpu serve_stats_http tests/cpu/serve_stats_http.cpp seppia_serve httplib::httplib nlohmann_json::nlohmann_json)
  seppia_add_test(cpu serve_openai_spec tests/cpu/serve_openai_spec.cpp seppia_serve seppia_models_common_host httplib::httplib nlohmann_json::nlohmann_json)
  seppia_add_test(cpu concurrency tests/cpu/concurrency.cpp seppia_serve seppia_tier_host seppia_models_common_host seppia_model_inkling2_host seppia_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json)
  seppia_add_test(cpu bench_suite tests/cpu/cli_bench_suite.cpp seppia_engine_host seppia_text nlohmann_json::nlohmann_json)
  target_sources(test_bench_suite PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/bench_suite.cpp")
  seppia_add_test(cpu cli_ppl tests/cpu/cli_ppl.cpp seppia_core_host nlohmann_json::nlohmann_json)
  seppia_add_test(cpu cli_hud tests/cpu/cli_hud.cpp seppia_core_host seppia_serve)
  target_sources(test_cli_hud PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/hud.cpp"
  )
  target_sources(test_cli_ppl PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/ppl_eval.cpp")

  if(SEPPIA_ENABLE_CUDA)
    if(NOT WIN32)
      add_executable(vram_balloon tools/vram_balloon.cu)
      target_link_libraries(vram_balloon PRIVATE CUDA::cudart)
      seppia_apply_warnings(vram_balloon)
    endif()

    seppia_add_test(cpu core_cuda_memory tests/cpu/core_cuda_memory.cpp seppia_core_cuda)
    seppia_add_test(cpu nn_ctx tests/cpu/nn_ctx.cpp seppia_nn)
    seppia_add_test(l0 nn_primitives tests/l0/nn_primitives.cpp seppia_models_common seppia_gpu_cuda)
    seppia_add_test(l0 kernels_dense_gemv tests/l0/kernels_dense_gemv.cpp seppia_kernels_dense seppia_gpu_cuda seppia_models_common_host)
    seppia_add_test(l0 kernels_moe_experts tests/l0/kernels_moe_experts.cpp seppia_kernels_moe seppia_gpu_cuda seppia_models_common_host)
    seppia_add_test(l0 kernels_moe_cache tests/l0/kernels_moe_cache.cpp seppia_kernels_moe seppia_gpu_cuda)
    seppia_add_test(l0 kernels_attn_decode tests/l0/kernels_attn_decode.cpp seppia_kernels_attn seppia_gpu_cuda)
    seppia_add_test(l0 kernels_attn_lb tests/l0/kernels_attn_lb.cpp seppia_kernels_attn seppia_gpu_cuda)
    seppia_add_test(l0 kernels_attn_seal tests/l0/kernels_attn_seal.cpp seppia_kernels_attn seppia_gpu_cuda)
    target_sources(test_kernels_attn_seal PRIVATE tests/l0/seal_b2_l0.cu)
    seppia_add_test(l0 kernels_attn_prefill tests/l0/kernels_attn_prefill.cpp seppia_kernels_attn seppia_gpu_cuda)
    seppia_add_test(l0 kernels_gqa_qsa tests/l0/kernels_gqa_qsa.cpp seppia_kernels_attn seppia_gpu_cuda)
    seppia_add_test(l0 kernels_head_sample tests/l0/kernels_head_sample.cpp seppia_kernels_head seppia_gpu_cuda)
    seppia_add_test(l0 kernels_pruned_unembed tests/l0/kernels_pruned_unembed.cpp seppia_kernels_head seppia_kernels_dense seppia_gpu_cuda)
    seppia_add_test(l0 dflash2_kernels tests/l0/dflash2_kernels.cpp seppia_models_common seppia_gpu_cuda)
    seppia_add_test(l0 kernels_draft_block tests/l0/kernels_draft_block.cpp seppia_model_inkling2 seppia_gpu_cuda)
    seppia_add_test(l0 kernels_vision_vit tests/l0/kernels_vision_vit.cpp seppia_model_inkling2 seppia_gpu_cuda)
    seppia_add_test(l0 kernels_qwen4_vision tests/l0/kernels_qwen4_vision.cpp seppia_model_qwen4 seppia_gpu_cuda)
    seppia_add_test(l0 kernels_bitlock tests/l0/kernels_bitlock.cpp seppia_kernels_dense seppia_kernels_moe seppia_kernels_attn seppia_gpu_cuda seppia_models_common_host)
    seppia_add_test(l0 kernels_gdn tests/l0/kernels_gdn.cpp seppia_kernels_gdn seppia_gpu_cuda)
    seppia_add_test(l0 kernels_exl3 tests/l0/kernels_exl3.cpp seppia_kernels_dense seppia_kernels_moe seppia_model_qwen4 seppia_gpu_cuda)

    seppia_add_test(l1 model_layer tests/l1/model_layer.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_reuse tests/l1/model_reuse.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_decode_graph tests/l1/model_decode_graph.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_prefill tests/l1/model_prefill.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_drafter tests/l1/model_drafter.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_vision tests/l1/model_vision.cpp seppia_engine_cuda seppia_image)
  endif()

  if(SEPPIA_ENABLE_HIP)
    # HIP L0 smokes (P3.1): first wave — moe experts + moe cache. Same test
    # names as the CUDA registrations above (only one backend is active per
    # config, so no collisions). SEPPIA_HIP_BACKEND=1 reaches the test TU via
    # the PUBLIC compile definition on seppia_kernels_moe_hip (types.h seam);
    # tests/l0/hip_compat stands in for the transitive <cuda_*.h> includes in
    # the production nn/ headers. graph_avg_us (CUDA graphs) is excluded on
    # HIP builds — not needed by this wave.
    seppia_add_test(l0 kernels_moe_experts tests/l0/kernels_moe_experts.cpp
                    seppia_kernels_moe_hip seppia_gpu_hip seppia_models_common_host)
    # Phase 3B: generic wgemm body (AMD WMMA port) — small hand-routed shapes
    # that fit alongside a live engine (the moe_experts prefill section needs
    # several hundred MB -> strata window).
    seppia_add_test(l0 kernels_wgemm tests/l0/kernels_wgemm.cpp
                    seppia_kernels_moe_hip seppia_gpu_hip seppia_models_common_host)
    # Phase 3C: QSA score TC kernels (AMD WMMA port) — small contexts, runs
    # alongside a live engine.
    seppia_add_test(l0 kernels_qsa_tc tests/l0/kernels_qsa_tc.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    # Phase 3C: GQA prefill dense TC kernel (AMD WMMA port) — dense schedule
    # only (sparse/seal fail loud until phase 4), bf16+fp8 KV.
    seppia_add_test(l0 kernels_gqa_pf tests/l0/kernels_gqa_pf.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    # Phase 3C (D0a): GQA decode scalar kernel (Qwen4 GQA family) — the path
    # the HIP interim routing (D0b) funnels every decode through until the AMD
    # WMMA TC ports land; dense/sparse/splits/fp8/empty-set edges, small
    # contexts, runs alongside a live engine.
    seppia_add_test(l0 kernels_gqa_dec tests/l0/kernels_gqa_dec.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_moe_cache tests/l0/kernels_moe_cache.cpp
                    seppia_kernels_moe_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_gdn tests/l0/kernels_gdn.cpp
                    seppia_kernels_gdn_hip seppia_gpu_hip)
    # L4: CrossPassMixer (full-width RMSNorm 8192 + rank-56 low-rank delta).
    seppia_add_test(l0 kernels_loop_mixer tests/l0/kernels_loop_mixer.cpp
                    seppia_kernels_loop_hip seppia_gpu_hip)
    # L3: LoRA apply (x -> rank -> y) + coda cd_omega sticky-flag scale.
    seppia_add_test(l0 kernels_loop_lora tests/l0/kernels_loop_lora.cpp
                    seppia_kernels_loop_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_dense_gemv tests/l0/kernels_dense_gemv.cpp
                    seppia_kernels_dense_hip seppia_gpu_hip seppia_models_common_host)
    seppia_add_test(l0 kernels_attn_decode tests/l0/kernels_attn_decode.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_attn_lb tests/l0/kernels_attn_lb.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_attn_prefill tests/l0/kernels_attn_prefill.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_gqa_qsa tests/l0/kernels_gqa_qsa.cpp
                    seppia_kernels_attn_hip seppia_gpu_hip)
    seppia_add_test(l0 kernels_bitlock tests/l0/kernels_bitlock.cpp
                    seppia_kernels_dense_hip seppia_kernels_moe_hip seppia_kernels_attn_hip
                    seppia_gpu_hip seppia_models_common_host)
    seppia_add_test(l0 kernels_pruned_unembed tests/l0/kernels_pruned_unembed.cpp
                    seppia_kernels_head_hip seppia_kernels_dense_hip seppia_gpu_hip)
    # Part A step 2: dflash2 topk_merge HIP port (MTP gemv_topk fold stage).
    seppia_add_test(l0 dflash2_topk tests/l0/dflash2_topk.cpp
                    seppia_models_common_hip seppia_gpu_hip)
    foreach(_t kernels_moe_experts kernels_wgemm kernels_qsa_tc kernels_gqa_pf kernels_gqa_dec
               kernels_moe_cache kernels_gdn kernels_loop_mixer kernels_loop_lora kernels_dense_gemv
               kernels_attn_decode kernels_attn_lb
               kernels_attn_prefill kernels_gqa_qsa kernels_bitlock kernels_pruned_unembed
               dflash2_topk)
      target_include_directories(test_${_t} PRIVATE
                                 "${PROJECT_SOURCE_DIR}/tests/l0/hip_compat")
    endforeach()
  endif()
endif()
