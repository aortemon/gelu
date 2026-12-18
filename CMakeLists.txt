# ---------------------------------------------------------------------------
# Laboratory Work 3 — GELU on Ascend C (CANN 9.2.0, Ascend910B1 / dav-c220)
#
# Build modes:
#   cmake -S . -B build -DRUN_MODE=cpu      (default, no NPU required)
#       CPU-debug / PV simulator build: kernels are compiled as host C++ with
#       the CANN CPU-debug definitions and launched via ICPU_RUN_KF.  The ACL
#       calls are serviced by the CPU-debug ACL stub.  This is the mode used
#       to generate results/ on the current machine (no NPU installed).
#
#   cmake -S . -B build -DRUN_MODE=npu -DSOC_VERSION=Ascend910B1
#       Real NPU build using CANN's ascendc_library()/bisheng toolchain.  The
#       host driver launches kernels through the generated ACLRT_LAUNCH_KERNEL
#       stubs.  Run scripts/run_benchmarks.sh on an Ascend910B machine to
#       produce native hardware measurements (warmup 5, iters 50 by default).
#
# Useful cache variables:
#   CANN_ROOT      CANN installation root (default: $ASCEND_HOME_PATH or
#                  /usr/local/Ascend/cann-9.2.0)
#   RUN_MODE       cpu | npu
#   SOC_VERSION    Ascend910B1 (npu mode)
#   SIM_*          simulator benchmark defaults passed by scripts/run_benchmarks.sh
# ---------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(lab3_gelu_ascendc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Locate CANN
# ---------------------------------------------------------------------------
if(NOT DEFINED CANN_ROOT OR CANN_ROOT STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
    else()
        set(CANN_ROOT "/usr/local/Ascend/cann-9.2.0")
    endif()
endif()
# Resolve symlinks (e.g. /usr/local/Ascend/ascend-toolkit/latest) for stable
# include / library paths in compile commands and RPATHs.
get_filename_component(CANN_ROOT "${CANN_ROOT}" REALPATH)

if(NOT EXISTS "${CANN_ROOT}/include/acl/acl.h")
    message(FATAL_ERROR "CANN_ROOT='${CANN_ROOT}' does not look like a CANN installation "
                        "(missing include/acl/acl.h). Set -DCANN_ROOT=...")
endif()

set(RUN_MODE "cpu" CACHE STRING "Build mode: cpu (CPU-debug/PV simulator) or npu (real hardware)")
set_property(CACHE RUN_MODE PROPERTY STRINGS cpu npu)
set(SOC_VERSION "Ascend910B1" CACHE STRING "Target SoC for npu mode / metadata")

set(GELU_KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/gelu_naive.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/gelu_ub_tiling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/gelu_ref.cpp
)

# ===========================================================================
# CPU-debug / PV simulator mode (validated with g++ 13 + CANN 9.2.0)
# ===========================================================================
if(RUN_MODE STREQUAL "cpu")
    message(STATUS "[lab3] Configuring CPU-debug simulator build (CANN_ROOT=${CANN_ROOT})")

    add_executable(gelu_bench
        ${GELU_KERNEL_SOURCES}
        ${CMAKE_CURRENT_SOURCE_DIR}/host/main.cpp
    )

    target_include_directories(gelu_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/host
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels
        ${CANN_ROOT}/tools/cpudebug/lib/include
        ${CANN_ROOT}/include
        ${CANN_ROOT}/compiler/tikcpp/tikcfw
        ${CANN_ROOT}/compiler/tikcpp/tikcfw/impl
        ${CANN_ROOT}/compiler/tikcpp/tikcfw/interface
        ${CANN_ROOT}/compiler/ascendc/include/highlevel_api/lib
        ${CANN_ROOT}/compiler/ascendc/include/highlevel_api/impl
        ${CANN_ROOT}/compiler/ascendc/include/highlevel_api/lib/matmul
    )

    target_compile_definitions(gelu_bench PRIVATE
        __CCE_AICORE__=220
        __DAV_C220__
        __NPU_ARCH__=2201
        _GLIBCXX_USE_CXX11_ABI=0
        __CCE_KT_TEST__=1
        ASCENDC_CPU_DEBUG=1
    )

    target_compile_options(gelu_bench PRIVATE
        -O2
        -fno-strict-aliasing
        -Wall
        -Wextra
        -Wno-unused-parameter
    )

    # The CANN CPU-debug libraries live in several directories and one of the
    # transitive dependencies (libascend_protobuf.so.3.13.0.0) is not found
    # through RUNPATH, hence --disable-new-dtags so DT_RPATH is emitted.
    set(GELU_SIM_LIB_DIRS
        ${CANN_ROOT}/tools/cpudebug/lib64
        ${CANN_ROOT}/tools/cpudebug/lib64/Ascend910B1
        ${CANN_ROOT}/x86_64-linux/simulator/dav_2201/lib
        ${CANN_ROOT}/x86_64-linux/lib64
        ${CANN_ROOT}/lib64
    )
    set(GELU_SIM_RPATH "")
    foreach(dir IN LISTS GELU_SIM_LIB_DIRS)
        if(GELU_SIM_RPATH STREQUAL "")
            set(GELU_SIM_RPATH "${dir}")
        else()
            set(GELU_SIM_RPATH "${GELU_SIM_RPATH}:${dir}")
        endif()
        target_link_directories(gelu_bench PRIVATE ${dir})
        target_link_options(gelu_bench PRIVATE "-Wl,-rpath-link,${dir}")
    endforeach()

    target_link_libraries(gelu_bench PRIVATE
        -Wl,-Bdynamic,--no-as-needed
        ascendc_acl_stub
        tiling_api
        platform
        unified_dlog
        mmpa
        c_sec
        pem_davinci
        cpudebug
        cpudebug_stubreg
        cpudebug_cceprint
        cpudebug_npuchk
        dl
        pthread
    )

    target_link_options(gelu_bench PRIVATE
        -Wl,--disable-new-dtags
        "-Wl,-rpath,${GELU_SIM_RPATH}"
    )

    set_target_properties(gelu_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    # scripts/run_benchmarks.sh expects build/gelu_bench or build/bin/gelu_bench;
    # provide a convenience copy/symlink in the build root.
    add_custom_command(TARGET gelu_bench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink
                $<TARGET_FILE:gelu_bench> ${CMAKE_BINARY_DIR}/gelu_bench
        COMMENT "Linking build/gelu_bench -> $<TARGET_FILE_NAME:gelu_bench>"
    )
    message(STATUS "[lab3] Simulator build: ${CMAKE_BINARY_DIR}/gelu_bench")
    message(STATUS "[lab3] Run: scripts/run_benchmarks.sh  (or ./build/gelu_bench --help)")

# ===========================================================================
# Real NPU mode (Ascend C kernel library + ACL host driver)
# ===========================================================================
elseif(RUN_MODE STREQUAL "npu")
    message(STATUS "[lab3] Configuring NPU build for SOC_VERSION=${SOC_VERSION}")
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()

    set(ASCEND_CANN_PACKAGE_PATH "${CANN_ROOT}")
    set(ASCENDC_KERNEL_CMAKE_DIR_P "${CANN_ROOT}/compiler/tikcpp/ascendc_kernel_cmake")
    if(NOT EXISTS "${ASCENDC_KERNEL_CMAKE_DIR_P}/ascendc.cmake")
        message(FATAL_ERROR "CANN Ascend C CMake module not found under ${ASCENDC_KERNEL_CMAKE_DIR_P}")
    endif()

    # Host compile flags for CANN's kernel-launch runtime.
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)

    include("${ASCENDC_KERNEL_CMAKE_DIR_P}/ascendc.cmake")

    ascendc_library(gelu_kernels SHARED ${GELU_KERNEL_SOURCES})
    ascendc_include_directories(gelu_kernels PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/host
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    )

    add_executable(gelu_bench ${CMAKE_CURRENT_SOURCE_DIR}/host/main.cpp)
    target_include_directories(gelu_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/host
    )
    target_compile_definitions(gelu_bench PRIVATE
        LAB3_NPU_BUILD=1
    )
    target_link_directories(gelu_bench PRIVATE
        ${CANN_ROOT}/lib64
        ${CANN_ROOT}/x86_64-linux/lib64
    )
    # On a machine with the Ascend driver installed, the runtime libraries
    # resolve the HAL driver symbols from /usr/local/Ascend/driver/lib64.
    set(GELU_NPU_RPATH "${CANN_ROOT}/lib64:${CANN_ROOT}/x86_64-linux/lib64:${CMAKE_BINARY_DIR}/lib")
    if(EXISTS "/usr/local/Ascend/driver/lib64")
        foreach(dir common driver)
            if(EXISTS "/usr/local/Ascend/driver/lib64/${dir}")
                target_link_directories(gelu_bench PRIVATE "/usr/local/Ascend/driver/lib64/${dir}")
                target_link_options(gelu_bench PRIVATE
                    "-Wl,-rpath-link,/usr/local/Ascend/driver/lib64/${dir}"
                )
                set(GELU_NPU_RPATH "${GELU_NPU_RPATH}:/usr/local/Ascend/driver/lib64/${dir}")
            endif()
        endforeach()
    endif()
    target_link_libraries(gelu_bench PRIVATE
        gelu_kernels
        ascendc_runtime
        ascendcl
        runtime
        register
        platform
        error_manager
        profapi
        ge_common_base
        unified_dlog
        mmpa
        ascend_dump
        c_sec
        dl
        pthread
    )
    target_link_options(gelu_bench PRIVATE
        -Wl,--disable-new-dtags
        "-Wl,-rpath,${GELU_NPU_RPATH}"
    )

    set_target_properties(gelu_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_custom_command(TARGET gelu_bench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink
                $<TARGET_FILE:gelu_bench> ${CMAKE_BINARY_DIR}/gelu_bench
        COMMENT "Linking build/gelu_bench -> $<TARGET_FILE_NAME:gelu_bench>"
    )
    message(STATUS "[lab3] NPU build: ${CMAKE_BINARY_DIR}/gelu_bench")
else()
    message(FATAL_ERROR "Unknown RUN_MODE='${RUN_MODE}' (expected 'cpu' or 'npu')")
endif()
