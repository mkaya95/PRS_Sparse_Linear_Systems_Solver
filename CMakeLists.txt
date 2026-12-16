cmake_minimum_required(VERSION 3.21)
project(ssolve LANGUAGES CXX)

if(MSVC)
  message(FATAL_ERROR "Use GCC or Clang on Linux, WSL2 or macOS. MSVC is not supported.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SSOLVE_NATIVE "Compile for this machine's CPU with -march=native" ON)
option(SSOLVE_OPENMP "Build the OpenMP backends with threads; OFF runs them on one thread" ON)
set(SSOLVE_EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen" CACHE PATH "Eigen checkout to benchmark against")

# Same flags for our code and Eigen, so comparisons are fair.
# -fopenmp-simd enables `omp simd` without threads or the OpenMP runtime.
add_compile_options(-Wall -Wextra -Wpedantic -fopenmp-simd)
if(SSOLVE_NATIVE)
  add_compile_options(-march=native)
endif()

include_directories(include)

# Build information for the benchmark manifest, refreshed on every build.
string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type_upper)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${build_type_upper}} -fopenmp-simd" build_flags)
if(SSOLVE_NATIVE)
  string(APPEND build_flags " -march=native")
endif()
if(SSOLVE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  string(APPEND build_flags " -fopenmp")
endif()
set(build_info_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(build_info_header "${build_info_dir}/ssolve_build_info.h")
add_custom_target(ssolve_build_info
  BYPRODUCTS "${build_info_header}"
  COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUTPUT=${build_info_header}"
          "-DFLAGS=${build_flags}" "-DEIGEN_DIR=${SSOLVE_EIGEN_DIR}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_build_info.cmake"
  VERBATIM)

add_library(ssolve STATIC
  src/bench/compare.cpp
  src/bench/csv.cpp
  src/bench/manifest.cpp
  src/backends/omp/omp_backend.cpp
  src/backends/omp/omp_sell_backend.cpp
  src/backends/seq/seq_backend.cpp
  src/backends/seq/sell_backend.cpp
  src/cholesky/amd_order.cpp
  src/cholesky/graph.cpp
  src/cholesky/nested_dissection.cpp
  src/cholesky/cholesky.cpp
  src/cholesky/lower_csc.cpp
  src/cholesky/symbolic.cpp
  src/formats/csr.cpp
  src/formats/reorder.cpp
  src/formats/sell.cpp
  src/io/generators.cpp
  src/io/hpd_input.cpp
  src/io/mtx_reader.cpp
  src/io/matrix_spec.cpp
  src/precond/basic.cpp
  src/precond/block_jacobi.cpp
  src/precond/ic0.cpp
  src/precond/incomplete_cholesky.cpp
  src/precond/sgs.cpp
  src/precond/triangular.cpp
  src/solvers/cg.cpp
  src/solvers/cg_history.cpp
  src/solvers/jacobi_scaled.cpp
  src/threads.cpp
  src/verify.cpp
)
# PUBLIC: every program sets its thread count (ssolve/threads.hpp), and Eigen's OpenMP baselines need it too.
if(SSOLVE_OPENMP)
  target_link_libraries(ssolve PUBLIC OpenMP::OpenMP_CXX)
endif()
add_dependencies(ssolve ssolve_build_info)
set_source_files_properties(src/bench/manifest.cpp PROPERTIES INCLUDE_DIRECTORIES "${build_info_dir}")

# Compiler remarks showing which solver kernel loops were vectorized, and why others were not.
option(SSOLVE_VEC_REPORT "Print vectorization remarks while compiling the solver kernels" OFF)
if(SSOLVE_VEC_REPORT)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(vec_report_flags -fopt-info-vec-optimized -fopt-info-vec-missed)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(vec_report_flags -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize)
  endif()
  set_source_files_properties(src/backends/seq/seq_backend.cpp src/backends/seq/sell_backend.cpp
                              PROPERTIES COMPILE_OPTIONS "${vec_report_flags}")
endif()

# STREAM measures the machine's memory bandwidth, the roof every parallel result is compared to.
add_executable(stream apps/stream.cpp)
target_link_libraries(stream PRIVATE ssolve)
# Each CG kernel's bytes and rate against the memory's read and copy rates (apps/roofline.cpp).
add_executable(roofline apps/roofline.cpp)
target_link_libraries(roofline PRIVATE ssolve)

# Benchmark fixtures: the Eigen baselines and the optimization ladder.
add_library(ssolve_bench STATIC
  bench/direct_cg.cpp
  bench/eigen_cholmod.cpp
  bench/eigen_direct.cpp
  bench/eigen_kernels.cpp
  bench/eigen_pardiso.cpp
  bench/eigen_solvers.cpp
  bench/ladder.cpp
  bench/our_direct.cpp
  bench/registry.cpp
  bench/variants.cpp
)
target_include_directories(ssolve_bench PUBLIC bench)
target_include_directories(ssolve_bench SYSTEM PRIVATE "${SSOLVE_EIGEN_DIR}")
# No EIGEN_DONT_PARALLELIZE here: with OpenMP, Eigen's thread count is set per solver at run time
# (bench/eigen_solvers.cpp), 1 for eigen-E0 to E4, which then run Eigen's sequential loop. Defining it for
# some files of one program and not others would compile Eigen's inline templates two ways.
target_link_libraries(ssolve_bench PUBLIC ssolve)

# Eigen::PardisoLLT, the parallel direct solver we compare with, is an interface to Intel MKL. Only the
# benchmarks use it. Without it they still build, and eigen-pardiso says how to enable it.
set(SSOLVE_MKL_DIR "" CACHE PATH "Folder with MKL's include and lib, for the eigen-pardiso baseline (optional)")
if(SSOLVE_MKL_DIR)
  # pip's packages carry only the versioned library name.
  file(GLOB mkl_rt "${SSOLVE_MKL_DIR}/lib/libmkl_rt.so*" "${SSOLVE_MKL_DIR}/lib/intel64/libmkl_rt.so*")
  if(NOT mkl_rt OR NOT EXISTS "${SSOLVE_MKL_DIR}/include/mkl_pardiso.h")
    message(FATAL_ERROR "SSOLVE_MKL_DIR=${SSOLVE_MKL_DIR} has no lib/libmkl_rt.so or no include/mkl_pardiso.h")
  endif()
  list(GET mkl_rt 0 mkl_rt)
  set_property(SOURCE bench/eigen_pardiso.cpp bench/eigen_cholmod.cpp apps/check_against_eigen.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS SSOLVE_HAVE_MKL)
  target_include_directories(ssolve_bench SYSTEM PRIVATE "${SSOLVE_MKL_DIR}/include")
  target_link_libraries(ssolve_bench PRIVATE "${mkl_rt}")
endif()

# Eigen::CholmodDecomposition is an interface to CHOLMOD. The folder holds cholmod.h and SuiteSparse_config.h in
# include, and in lib the library with those it needs, among them the BLAS it will use (libblas.so.3 and
# liblapack.so.3). run.sh makes one whose BLAS is MKL, so CHOLMOD and PARDISO share the same kernels.
set(SSOLVE_CHOLMOD_DIR "" CACHE PATH "Folder with CHOLMOD's include and lib, for the eigen-cholmod baseline (optional)")
if(SSOLVE_CHOLMOD_DIR)
  file(GLOB cholmod_lib "${SSOLVE_CHOLMOD_DIR}/lib/libcholmod.so")
  if(NOT cholmod_lib OR NOT EXISTS "${SSOLVE_CHOLMOD_DIR}/include/cholmod.h")
    message(FATAL_ERROR "SSOLVE_CHOLMOD_DIR=${SSOLVE_CHOLMOD_DIR} has no lib/libcholmod.so or no include/cholmod.h")
  endif()
  set_property(SOURCE bench/eigen_cholmod.cpp apps/check_against_eigen.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS SSOLVE_HAVE_CHOLMOD)
  target_include_directories(ssolve_bench SYSTEM PRIVATE "${SSOLVE_CHOLMOD_DIR}/include")
  # The old kind of run path also applies to the libraries CHOLMOD itself loads from that folder.
  target_link_libraries(ssolve_bench PRIVATE "${cholmod_lib}" "-Wl,--disable-new-dtags"
    "-Wl,-rpath-link,${SSOLVE_CHOLMOD_DIR}/lib" "-Wl,-rpath,${SSOLVE_CHOLMOD_DIR}/lib")
  # The BLAS that comes with Eigen, with the part of LAPACK that CHOLMOD needs. scripts/compare.py preloads it on
  # processors that are not Intel's, so that CHOLMOD does not depend on how fast MKL is there.
  if(EXISTS "${SSOLVE_EIGEN_DIR}/blas/double.cpp" AND EXISTS "${SSOLVE_EIGEN_DIR}/lapack/double.cpp")
    set(eigen_blas_sources "")
    foreach(part IN ITEMS blas/double blas/complex_double blas/single blas/complex_single blas/xerbla lapack/double
                          lapack/complex_double)
      list(APPEND eigen_blas_sources "${SSOLVE_EIGEN_DIR}/${part}.cpp")
    endforeach()
    add_library(eigen_blas SHARED ${eigen_blas_sources})
    target_include_directories(eigen_blas SYSTEM PRIVATE "${SSOLVE_EIGEN_DIR}" "${SSOLVE_EIGEN_DIR}/blas"
      "${SSOLVE_EIGEN_DIR}/lapack")
    target_compile_options(eigen_blas PRIVATE -w)
    if(SSOLVE_OPENMP)
      target_link_libraries(eigen_blas PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()
endif()

add_executable(bench_cg apps/bench_cg.cpp)
target_link_libraries(bench_cg PRIVATE ssolve_bench)
add_executable(bench_direct apps/bench_direct.cpp)
target_link_libraries(bench_direct PRIVATE ssolve_bench)
# The same comparison in one file that uses none of the benchmark's code.
add_executable(check_against_eigen apps/check_against_eigen.cpp)
target_include_directories(check_against_eigen SYSTEM PRIVATE "${SSOLVE_EIGEN_DIR}")
foreach(library_dir IN ITEMS "${SSOLVE_MKL_DIR}" "${SSOLVE_CHOLMOD_DIR}")
  if(library_dir)
    target_include_directories(check_against_eigen SYSTEM PRIVATE "${library_dir}/include")
  endif()
endforeach()
target_link_libraries(check_against_eigen PRIVATE ssolve_bench)
add_executable(bench_kernels apps/bench_kernels.cpp)
target_link_libraries(bench_kernels PRIVATE ssolve_bench)
add_executable(solve apps/solve.cpp)
target_link_libraries(solve PRIVATE ssolve)
# What the browser page draws. It looks inside the solver, so it uses the internal headers.
add_executable(cholesky_view apps/cholesky_view.cpp)
target_include_directories(cholesky_view PRIVATE src/cholesky)
target_link_libraries(cholesky_view PRIVATE ssolve)
# The flat that the page heats with our solver.
add_executable(heat apps/heat.cpp)
target_link_libraries(heat PRIVATE ssolve)

# One executable per method, each with its own main, so VTune can profile one method at a time
# (apps/methods/method_main.hpp). They land in <build>/methods.
# With VTune's ITT library found, each one tells VTune to collect only during its iterations.
find_path(SSOLVE_ITT_INCLUDE ittnotify.h
  HINTS "$ENV{VTUNE_PROFILER_DIR}/include" /opt/intel/oneapi/vtune/latest/include)
find_library(SSOLVE_ITT_LIBRARY NAMES libittnotify.a ittnotify
  HINTS "$ENV{VTUNE_PROFILER_DIR}/lib64" /opt/intel/oneapi/vtune/latest/lib64)
# The *_bj methods are the block-Jacobi forms of the triangular preconditioners (ssolve/block_jacobi.hpp);
# eigen_*_omp are Eigen with its OpenMP SpMV. --threads N runs our methods on the OpenMP backends.
set(ssolve_methods cg_jacobi cg_sell_jacobi cg_sgs cg_ic cg_ic_fixed cg_ic0 cg_ic0_rcm eigen_e1 eigen_e4
                   cg_sgs_bj cg_ic_fixed_bj cg_ic0_bj cg_ic0_rcm_bj eigen_e1_omp eigen_e4_omp)
foreach(method IN LISTS ssolve_methods)
  add_executable(${method} apps/methods/${method}.cpp)
  target_link_libraries(${method} PRIVATE ssolve)
  set_target_properties(${method} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/methods")
  if(SSOLVE_ITT_INCLUDE AND SSOLVE_ITT_LIBRARY)
    target_compile_definitions(${method} PRIVATE SSOLVE_ITT)
    target_include_directories(${method} SYSTEM PRIVATE "${SSOLVE_ITT_INCLUDE}")
    target_link_libraries(${method} PRIVATE "${SSOLVE_ITT_LIBRARY}" ${CMAKE_DL_LIBS})
  endif()
endforeach()
foreach(method eigen_e1 eigen_e4 eigen_e1_omp eigen_e4_omp)
  target_include_directories(${method} SYSTEM PRIVATE "${SSOLVE_EIGEN_DIR}")
endforeach()
target_compile_definitions(eigen_e1 PRIVATE EIGEN_DONT_PARALLELIZE)
target_compile_definitions(eigen_e4 PRIVATE EIGEN_DONT_PARALLELIZE)
add_custom_target(methods DEPENDS ${ssolve_methods})

enable_testing()

function(ssolve_test name)
  add_executable(${name} tests/${name}.cpp)
  target_include_directories(${name} PRIVATE tests)
  target_link_libraries(${name} PRIVATE ssolve)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

ssolve_test(test_aligned_array)
ssolve_test(test_matrix)
ssolve_test(test_mtx_reader)
ssolve_test(test_generators)
ssolve_test(test_csv)
ssolve_test(test_backend)
ssolve_test(test_compare)
ssolve_test(test_sell)
ssolve_test(test_reorder)
ssolve_test(test_precond)
ssolve_test(test_triangular)
ssolve_test(test_jacobi_scaled)
ssolve_test(test_omp)
ssolve_test(test_block_jacobi)
ssolve_test(test_hpd_input)
ssolve_test(test_cholesky_symbolic)
ssolve_test(test_dense_kernels)
ssolve_test(test_cholesky)
ssolve_test(test_cholesky_omp)
ssolve_test(test_heat)
target_include_directories(test_heat PRIVATE apps)

add_executable(test_solvers tests/test_solvers.cpp)
target_include_directories(test_solvers PRIVATE tests)
target_link_libraries(test_solvers PRIVATE ssolve_bench)
add_test(NAME test_solvers COMMAND test_solvers)
add_executable(test_direct_solvers tests/test_direct_solvers.cpp)
target_include_directories(test_direct_solvers PRIVATE tests)
target_link_libraries(test_direct_solvers PRIVATE ssolve_bench)
add_test(NAME test_direct_solvers COMMAND test_direct_solvers)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME test_scripts
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_scripts.py" "$<TARGET_FILE_DIR:bench_cg>")
  add_test(NAME test_ui
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ui.py" "$<TARGET_FILE_DIR:bench_cg>")
endif()
