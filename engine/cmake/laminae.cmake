# cmake/laminae.cmake - the Laminae layer (src/laminae): this fork's opt-in kernels and paths.
#
# Everything this fork adds to the engine lives under src/laminae / include/strata/laminae and is compiled only
# when STRATA_LAMINAE is ON.  The upstream sources carry nothing but short `#if STRATA_LAMINAE` hook calls, so
# -DSTRATA_LAMINAE=OFF produces the upstream translation units character for character (the hooks preprocess
# away) and the layer's objects are never built.  That is what makes a rebase a hook-sized merge instead of a
# file-sized one, and it is checkable: preprocess an upstream source in both trees and diff the output.
#
# The layer is for the CUDA / HIP engine.  The Metal and SYCL builds are separate CMake projects that never
# define STRATA_LAMINAE, so they compile the upstream sources as they are and need no stubs for its entry
# points.
option(STRATA_LAMINAE "Build the Laminae layer (src/laminae): this fork's opt-in kernels and paths" ON)

# The option's compile definition, set before any target is created so every translation unit of this project
# sees the same value: the hooks sit in upstream sources that belong to several targets (strata_engine,
# strata_kernels, strata_kernels_cpu).
macro(strata_laminae_options)
  if(STRATA_LAMINAE)
    add_compile_definitions(STRATA_LAMINAE=1)
    message(STATUS "Strata: Laminae layer ON (src/laminae)")
  else()
    message(STATUS "Strata: Laminae layer OFF - upstream sources only")
  endif()
endmacro()

# The layer's sources and their per-file flags.  A macro, not a function: it runs in the caller's scope, where
# the targets and the GPU section's variables are.
macro(strata_laminae_attach)
if(STRATA_LAMINAE)
  # the one-token CPU expert kernels and the opt-in STRATA_IQ_FAST rows (src/laminae/cpu/iq_fast.cpp).  Part of
  # strata_kernels_cpu: the hooks that call them sit in that target's native_expert.cpp, and the third_party/ggml
  # include they need is already PRIVATE on it (strata_cpu_native_experts).
  if(TARGET strata_kernels_cpu AND STRATA_CPU_X86 AND STRATA_NATIVE_EXPERTS)
    target_sources(strata_kernels_cpu PRIVATE src/laminae/cpu/iq_fast.cpp)
    if(MSVC)
      set_source_files_properties(src/laminae/cpu/iq_fast.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      # the flags of src/kernels/cpu/iq_avx512.cpp plus -mavx512bitalg: the IQ3_XXS sign parity of the IQ_FAST rows
      # uses vpopcntb.  Only this file needs it, so the upstream unit keeps upstream's flags.
      set_source_files_properties(src/laminae/cpu/iq_fast.cpp PROPERTIES COMPILE_OPTIONS
                                  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mavx512bitalg;-mbmi2;-mf16c;-mfma")
    endif()
  endif()

  # The GPU kernels, called from the hooks in src/core/verify.cpp and src/kernels/cuda/native_mmvq.cu.  They join
  # strata_kernels, the target those files belong to, so the hooks resolve without a stub on any backend.  The HIP
  # backend's glob over src/**/*.cu (cmake/hip_backend.cmake) has already given them LANGUAGE HIP; a CUDA build
  # compiles them as CUDA.
  if(TARGET strata_kernels)
    target_sources(strata_kernels PRIVATE
                   src/laminae/cuda/route_publish.cu
                   src/laminae/cuda/combine_cpu.cu
                   src/laminae/cuda/wave_mmvq.cu)
  endif()

  # ---- the engine-side paths and the gates that pick them ----
  if(TARGET strata_engine)
    target_sources(strata_engine PRIVATE src/laminae/verify_hooks.cpp)
  endif()
endif()
endmacro()

# The layer's tests.  Separate from the sources because they have to follow the GPU section's own tests (ctest
# fixtures, and the _strata_gpu_* variables that section sets).
macro(strata_laminae_tests)
if(STRATA_LAMINAE AND STRATA_BUILD_TESTS)
endif()
endmacro()
