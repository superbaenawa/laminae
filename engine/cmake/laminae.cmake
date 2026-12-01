# Copyright (C) 2026 BaeNAWA
# SPDX-License-Identifier: GPL-3.0-or-later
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
  # the one-token CPU expert kernels and the opt-in STRATA_IQ_REGGRID rows (src/laminae/cpu/iq_rows.cpp).  Part of
  # strata_kernels_cpu: the hooks that call them sit in that target's native_expert.cpp, and the third_party/ggml
  # include they need is already PRIVATE on it (strata_cpu_native_experts).
  if(TARGET strata_kernels_cpu AND STRATA_CPU_X86 AND STRATA_NATIVE_EXPERTS)
    target_sources(strata_kernels_cpu PRIVATE src/laminae/cpu/iq_rows.cpp)
    if(MSVC)
      set_source_files_properties(src/laminae/cpu/iq_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      # the flags of src/kernels/cpu/iq_avx512.cpp plus -mavx512bitalg: the IQ3_XXS sign parity of the IQ_REGGRID rows
      # uses vpopcntb.  Only this file needs it, so the upstream unit keeps upstream's flags.
      set_source_files_properties(src/laminae/cpu/iq_rows.cpp PROPERTIES COMPILE_OPTIONS
                                  "-mavx512bitalg;-mavx512vpopcntdq;-mavx512vbmi;-mavx512vnni;-mavx512dq;-mavx512vl;-mavx512bw;-mavx512f;-mf16c;-mfma;-mbmi2")
    endif()
  endif()

  # The GPU kernels, called from the hooks in src/core/verify.cpp and src/kernels/cuda/native_mmvq.cu.  They join
  # strata_kernels, the target those files belong to, so the hooks resolve without a stub on any backend.  The HIP
  # backend's glob over src/**/*.cu (cmake/hip_backend.cmake) has already given them LANGUAGE HIP; a CUDA build
  # compiles them as CUDA.
  if(TARGET strata_kernels)
    target_sources(strata_kernels PRIVATE src/laminae/cuda/route_publish.cu
                   src/laminae/cuda/combine_cpu.cu
                   src/laminae/cuda/wave_mmvq.cu
                   src/laminae/wave_supply.cpp)
  endif()

  # ---- the engine-side paths and the gates that pick them ----
  if(TARGET strata_engine)
    # map_fence.cpp joins strata_engine because src/core/vmm.cpp, which carries its hook, belongs to that
    # target (cmake/strata_gpu_engine.cmake).  It compiles to an empty translation unit off HIP/Linux.
    target_sources(strata_engine PRIVATE src/laminae/verify_hooks.cpp src/laminae/df2_fork.cpp
                   src/laminae/df2_pack.cpp src/laminae/map_fence.cpp)
  endif()
endif()
endmacro()

# The layer's tests.  Separate from the sources because they have to follow the GPU section's own tests (ctest
# fixtures, and the _strata_gpu_* variables that section sets).
macro(strata_laminae_tests)
if(STRATA_LAMINAE AND STRATA_BUILD_TESTS)
  # STRATA_RDNA_MMVQ_WAVE=3 (src/laminae/cuda/wave_mmvq.cu's wave_exact_kernel), bitwise against the layout the switch-off
  # engine runs (synthetic, GPU, no model).  mmvq_multi_parity cannot check this: with the wave arm on, BOTH of its
  # arms run the wave kernel, so its comparison has no power there - the same structural hole its gfx906 branch
  # names.  RDNA only; the kernel exists in no other arm.
  #
  # That layer's mode() reads the switch once per process (a function-local static), so the arms are separate:
  # the dump test is a ctest FIXTURE that writes every output of the switch-off arm, and the three tests that require
  # it read that dump back and compare in their own address space.  The dump goes in the BUILD directory; the source
  # tree is not touched.  Every other environment variable that steers this path is fixed by the binary itself (see
  # the file header), so nothing here needs an ENVIRONMENT property.
  if(STRATA_ENABLE_HIP AND TARGET strata_kernels)
    set_source_files_properties(src/laminae/tests/wave_mmvq_parity.cpp PROPERTIES LANGUAGE HIP)
    add_executable(mmvq_wave_parity src/laminae/tests/wave_mmvq_parity.cpp)
    target_include_directories(mmvq_wave_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(mmvq_wave_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    set(_wave_ref "${CMAKE_CURRENT_BINARY_DIR}/mmvq_wave_ref.bin")
    add_test(NAME mmvq_wave_parity_dump COMMAND mmvq_wave_parity --mode 0 --dump ${_wave_ref})
    set_tests_properties(mmvq_wave_parity_dump PROPERTIES FIXTURES_SETUP mmvq_wave_ref TIMEOUT 900)
    # the adoption gate: every output of the exact kernel is the generic exact layout's, bit for bit
    add_test(NAME mmvq_wave_parity COMMAND mmvq_wave_parity --mode 3 --ref ${_wave_ref} --expect same)
    # the controls that keep that pass from being vacuous: the non-exact wavefront kernel must differ exactly where
    # small_mmvq's shape screen admits it (mode 2), and everywhere once the screen is lifted (mode 1)
    add_test(NAME mmvq_wave_parity_screen COMMAND mmvq_wave_parity --mode 2 --ref ${_wave_ref} --expect screen)
    add_test(NAME mmvq_wave_parity_noscreen COMMAND mmvq_wave_parity --mode 1 --ref ${_wave_ref} --expect differ)
    set_tests_properties(mmvq_wave_parity mmvq_wave_parity_screen mmvq_wave_parity_noscreen
                         PROPERTIES FIXTURES_REQUIRED mmvq_wave_ref TIMEOUT 900)
    # the same gate with the generic tail reduced by warp_sum rather than s26ts::tsum, which the exact kernel uses
    # unconditionally: STRATA_TSUM=1 is a gfx1100 default, so the pair above checks the operational configuration and
    # this pair checks the tsum-vs-butterfly equality the port leans on.  Its own dump: the arms of a comparison may
    # differ in STRATA_RDNA_MMVQ_WAVE and in nothing else, and the binary refuses a dump made with other settings.
    set(_wave_ref_ws "${CMAKE_CURRENT_BINARY_DIR}/mmvq_wave_ref_warpsum.bin")
    add_test(NAME mmvq_wave_parity_warpsum_dump
             COMMAND mmvq_wave_parity --mode 0 --tsum 0 --rows1 --dump ${_wave_ref_ws})
    set_tests_properties(mmvq_wave_parity_warpsum_dump PROPERTIES FIXTURES_SETUP mmvq_wave_ref_warpsum TIMEOUT 900)
    add_test(NAME mmvq_wave_parity_warpsum
             COMMAND mmvq_wave_parity --mode 3 --tsum 0 --rows1 --ref ${_wave_ref_ws} --expect same)
    set_tests_properties(mmvq_wave_parity_warpsum PROPERTIES FIXTURES_REQUIRED mmvq_wave_ref_warpsum TIMEOUT 900)
  endif()

  # STRATA_ROUTE_PUBLISH (src/laminae/cuda/route_publish.cu): the ten ids and ten weights its fused launch
  # publishes, against the engine's own batched router, in ONE process - the test names each of the two
  # publish kernels by argument (STRATA_ROUTE_DPP is not read), so no dump file and no fixture are needed here
  # (the file header says why).  The same
  # run checks the half that has no second implementation against its contract: ids_out, the doorbell, and
  # which activation rows reach x_out.
  if(TARGET strata_kernels)
    if(STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA)
      set_source_files_properties(src/laminae/tests/route_publish_parity.cpp PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(route_publish_parity src/laminae/tests/route_publish_parity.cpp)
    target_include_directories(route_publish_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(route_publish_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME route_publish_parity COMMAND route_publish_parity)
    set_tests_properties(route_publish_parity PROPERTIES TIMEOUT 900)
  endif()

  # STRATA_COMBINE_WAVE (src/laminae/cuda/combine_cpu.cu): the cpu-row combine's two kernels, fused_combine and
  # fused_combine_wave, on the same inputs in ONE process - the test names each by argument (STRATA_COMBINE_WAVE is
  # not read), compares their outputs bit for bit, and checks both against a host computation in the kernels' order.
  if(TARGET strata_kernels)
    if(STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA)
      set_source_files_properties(src/laminae/tests/combine_cpu_parity.cpp PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(combine_cpu_parity src/laminae/tests/combine_cpu_parity.cpp)
    target_include_directories(combine_cpu_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(combine_cpu_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME combine_cpu_parity COMMAND combine_cpu_parity)
    set_tests_properties(combine_cpu_parity PROPERTIES TIMEOUT 900)
  endif()
endif()
endmacro()
