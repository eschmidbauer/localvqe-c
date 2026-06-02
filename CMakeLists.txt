cmake_minimum_required(VERSION 3.16)
project(localvqe_c C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O3")

# Zero external dependencies by default: the matmuls are small matrix-vector
# products (the 512x512 DCT heads), so the built-in matmul is as fast as BLAS
# here — the heavy compute is the hand-rolled conv2d. Opt into CBLAS only if you
# later route conv through GEMM and want a tuned kernel.
option(LOCALVQE_USE_BLAS "Link a CBLAS library (Accelerate/OpenBLAS) for matmul" OFF)

# ── BLAS detection ─────────────────────────────────────────────────────────
set(LV_BLAS_LIBS "")
set(LV_BLAS_DEFS "")
set(LV_BLAS_INCLUDES "")
if(LOCALVQE_USE_BLAS)
  if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if(ACCELERATE_FRAMEWORK)
      message(STATUS "BLAS: Apple Accelerate")
      set(LV_BLAS_LIBS ${ACCELERATE_FRAMEWORK})
      set(LV_BLAS_DEFS LV_USE_CBLAS LV_CBLAS_ACCELERATE)
    endif()
  endif()
  if(NOT LV_BLAS_LIBS)
    # OpenBLAS (Linux and others). Try pkg-config, then plain library.
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
      pkg_check_modules(OPENBLAS QUIET openblas)
    endif()
    if(OPENBLAS_FOUND)
      message(STATUS "BLAS: OpenBLAS (pkg-config)")
      set(LV_BLAS_LIBS ${OPENBLAS_LIBRARIES})
      set(LV_BLAS_INCLUDES ${OPENBLAS_INCLUDE_DIRS})
      set(LV_BLAS_DEFS LV_USE_CBLAS)
      link_directories(${OPENBLAS_LIBRARY_DIRS})
    else()
      find_library(OPENBLAS_LIB NAMES openblas)
      find_path(CBLAS_INCLUDE_DIR NAMES cblas.h
                PATHS /usr/include /usr/local/include /usr/include/openblas)
      if(OPENBLAS_LIB AND CBLAS_INCLUDE_DIR)
        message(STATUS "BLAS: OpenBLAS (${OPENBLAS_LIB})")
        set(LV_BLAS_LIBS ${OPENBLAS_LIB})
        set(LV_BLAS_INCLUDES ${CBLAS_INCLUDE_DIR})
        set(LV_BLAS_DEFS LV_USE_CBLAS)
      endif()
    endif()
  endif()
endif()
if(NOT LV_BLAS_DEFS)
  message(STATUS "BLAS: disabled — using built-in matmul (no external deps; only libm)")
endif()

# ── Core library ───────────────────────────────────────────────────────────
add_library(localvqe
  src/lv_tensor.c
  src/gguf.c
  src/wav.c
  src/npy.c
  src/model.c
  src/graph.c
  src/api.c
)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

target_include_directories(localvqe PUBLIC src ${LV_BLAS_INCLUDES})
target_compile_definitions(localvqe PRIVATE ${LV_BLAS_DEFS})
target_link_libraries(localvqe PUBLIC ${LV_BLAS_LIBS} m Threads::Threads)

# ── CLI ────────────────────────────────────────────────────────────────────
add_executable(localvqe-cli src/cli.c)
set_target_properties(localvqe-cli PROPERTIES OUTPUT_NAME localvqe)
target_link_libraries(localvqe-cli PRIVATE localvqe)

# ── Tests ──────────────────────────────────────────────────────────────────
enable_testing()
add_executable(test_load test/test_load.c)
target_link_libraries(test_load PRIVATE localvqe)

add_executable(compare_npy test/compare_npy.c)
target_link_libraries(compare_npy PRIVATE localvqe)

add_executable(bench test/bench.c)
target_link_libraries(bench PRIVATE localvqe)

add_executable(test_regression test/test_regression.c)
target_link_libraries(test_regression PRIVATE localvqe)

# Regression test against the reference engine's committed fixture. Skips
# (exit 77) if the model/fixtures aren't present. Override paths with
# -DLOCALVQE_MODEL=, -DLOCALVQE_REG_INPUT=, -DLOCALVQE_REG_EXPECTED=.
set(LOCALVQE_REF_DIR "${CMAKE_SOURCE_DIR}/../../localai-org/LocalVQE/ggml" CACHE PATH "reference repo ggml dir")
set(LOCALVQE_MODEL "${LOCALVQE_REF_DIR}/build/bench_assets/localvqe-v1.2-1.3M-f32.gguf" CACHE FILEPATH "model gguf")
set(LOCALVQE_REG_INPUT "${LOCALVQE_REF_DIR}/tests/fixtures/regression_input.f32" CACHE FILEPATH "regression input")
set(LOCALVQE_REG_EXPECTED "${LOCALVQE_REF_DIR}/tests/fixtures/localvqe-v1.2-1.3M-f32.out.f32" CACHE FILEPATH "regression expected")
add_test(NAME load COMMAND test_load "${LOCALVQE_MODEL}")
add_test(NAME regression COMMAND test_regression
         "${LOCALVQE_MODEL}" "${LOCALVQE_REG_INPUT}" "${LOCALVQE_REG_EXPECTED}")
set_tests_properties(load regression PROPERTIES SKIP_RETURN_CODE 77)
