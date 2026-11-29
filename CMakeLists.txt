# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cuda-ba LANGUAGES CXX CUDA)
    include(CTest)
else()
    enable_language(CUDA)
endif()

include(GNUInstallDirs)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

option(CBA_BUILD_BENCHMARK "Build the BA benchmarks" ON)
option(CBA_ENABLE_CLASSIC_PBA "Build the GPLv3 Classic PBA library" ON)
option(CBA_ENABLE_LEGACY_CUDA "Build the original PBA CUDA solver for comparison" OFF)
option(CBA_ENABLE_CERES "Build the optional Ceres/cuDSS comparison" ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(cba STATIC src/BrownBundle.cu)
add_library(cba::cba ALIAS cba)
set_target_properties(cba PROPERTIES OUTPUT_NAME cba POSITION_INDEPENDENT_CODE ON)
target_compile_features(cba PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_include_directories(cba PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(cba PUBLIC CUDA::cublas CUDA::cudart CUDA::cusolver)

if(CBA_ENABLE_CLASSIC_PBA)
    set(pba_classic_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pba/src")
    add_library(pba_classic STATIC
        "${pba_classic_dir}/pba/ConfigBA.cpp"
        "${pba_classic_dir}/pba/SparseBundleCPU.cpp"
        "${pba_classic_dir}/pba/pba.cpp"
    )
    add_library(PBA::Classic ALIAS pba_classic)
    set_target_properties(pba_classic PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_features(pba_classic PUBLIC cxx_std_11)
    target_include_directories(pba_classic PUBLIC
        "$<BUILD_INTERFACE:${pba_classic_dir}>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )
    target_link_libraries(pba_classic PRIVATE Threads::Threads)

    if(CBA_ENABLE_LEGACY_CUDA)
        target_sources(pba_classic PRIVATE
            "${pba_classic_dir}/pba/CuTexImage.cpp"
            "${pba_classic_dir}/pba/ProgramCU.cu"
            "${pba_classic_dir}/pba/SparseBundleCU.cpp"
        )
        target_compile_features(pba_classic PRIVATE cuda_std_17)
        target_link_libraries(pba_classic PRIVATE CUDA::cudart)
    else()
        target_compile_definitions(pba_classic PRIVATE PBA_NO_GPU)
    endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    include(CMakePackageConfigHelpers)

    set(cba_install_targets cba)
    if(CBA_ENABLE_CLASSIC_PBA)
        list(APPEND cba_install_targets pba_classic)
    endif()

    set(cba_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/CBA")
    configure_package_config_file(
        cmake/CBAConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/CBAConfig.cmake"
        INSTALL_DESTINATION "${cba_config_dir}"
    )
    install(TARGETS ${cba_install_targets} EXPORT cbaTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
    install(EXPORT cbaTargets
        NAMESPACE cba::
        DESTINATION "${cba_config_dir}"
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/CBAConfig.cmake"
        DESTINATION "${cba_config_dir}"
    )
    install(FILES src/BrownBundle.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    if(CBA_ENABLE_CLASSIC_PBA)
        install(FILES
            third_party/pba/src/pba/ConfigBA.h
            third_party/pba/src/pba/DataInterface.h
            third_party/pba/src/pba/interface.h
            third_party/pba/src/pba/pba.h
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/pba"
        )
        install(FILES
            third_party/pba/COPYING
            DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/cba/pba"
        )
    endif()
    install(FILES LICENSE THIRD_PARTY_NOTICES.md
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/cba"
    )
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND BUILD_TESTING)
    add_executable(cba_test tests/BrownBundleTest.cpp)
    target_link_libraries(cba_test PRIVATE cba)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.4)
        target_compile_definitions(cba_test PRIVATE CBA_TEST_CUDA_GRAPH)
    endif()
    add_test(NAME brown_projection_and_jacobians COMMAND cba_test)

    if(CBA_ENABLE_CLASSIC_PBA)
        add_executable(pba_classic_test tests/ClassicTest.cpp)
        target_link_libraries(pba_classic_test PRIVATE PBA::Classic)
        add_test(NAME classic_structure_bundle COMMAND pba_classic_test)
    endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND CBA_BUILD_BENCHMARK)
    find_package(nlohmann_json 3.7 QUIET)
    if(nlohmann_json_FOUND)
        add_library(cba_insight_snapshot STATIC benchmarks/InsightSnapshot.cpp)
        target_include_directories(cba_insight_snapshot PUBLIC benchmarks)
        target_link_libraries(cba_insight_snapshot PUBLIC cba::cba PRIVATE nlohmann_json::nlohmann_json)
        add_executable(cba_snapshot_benchmark benchmarks/SnapshotBenchmark.cpp)
        target_link_libraries(cba_snapshot_benchmark PRIVATE cba_insight_snapshot nlohmann_json::nlohmann_json)
        if(BUILD_TESTING)
            add_executable(cba_snapshot_test tests/InsightSnapshotTest.cpp)
            target_link_libraries(cba_snapshot_test PRIVATE cba_insight_snapshot nlohmann_json::nlohmann_json)
            if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.4)
                target_compile_definitions(cba_snapshot_test PRIVATE CBA_TEST_CUDA_GRAPH)
            endif()
            add_test(NAME insightat_snapshot_and_objective COMMAND cba_snapshot_test)
        endif()
    else()
        message(STATUS "nlohmann_json was not found; the InsightAT snapshot benchmark is disabled")
    endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND
   CBA_BUILD_BENCHMARK AND CBA_ENABLE_CLASSIC_PBA)
    add_executable(cba_benchmark
        benchmarks/Benchmark.cpp
        benchmarks/Dataset.cpp
    )
    target_compile_features(cba_benchmark PRIVATE cxx_std_17)
    target_include_directories(cba_benchmark PRIVATE src)
    target_link_libraries(cba_benchmark PRIVATE PBA::Classic cba::cba)
    target_compile_definitions(cba_benchmark PRIVATE PBA_BENCH_CUDA)

    if(CBA_ENABLE_LEGACY_CUDA)
        target_compile_definitions(cba_benchmark PRIVATE PBA_BENCH_LEGACY_CUDA)
    endif()

    if(CBA_ENABLE_CERES)
        if(DEFINED CUDAToolkit_VERSION_MAJOR)
            set(_cba_cudss_major "${CUDAToolkit_VERSION_MAJOR}")
            set(_cba_cudss_candidates
                "/usr/lib/x86_64-linux-gnu/libcudss/${_cba_cudss_major}/cmake/cudss"
                "/usr/lib64/libcudss/${_cba_cudss_major}/cmake/cudss"
                "/usr/local/libcudss/${_cba_cudss_major}/cmake/cudss"
            )
            if(DEFINED ENV{CUDSS_ROOT} AND NOT "$ENV{CUDSS_ROOT}" STREQUAL "")
                list(APPEND _cba_cudss_candidates
                    "$ENV{CUDSS_ROOT}/lib/cmake/cudss"
                    "$ENV{CUDSS_ROOT}/lib64/cmake/cudss"
                )
            endif()
            foreach(_cba_cudss_candidate IN LISTS _cba_cudss_candidates)
                if(EXISTS "${_cba_cudss_candidate}/cudss-config.cmake")
                    set(cudss_DIR "${_cba_cudss_candidate}" CACHE PATH
                        "cuDSS CMake dir for CUDA ${_cba_cudss_major}" FORCE)
                    break()
                endif()
            endforeach()
            if(DEFINED cudss_LIBRARY_DIR AND
               NOT cudss_LIBRARY_DIR MATCHES "libcudss/${_cba_cudss_major}(/|$)")
                unset(cudss_LIBRARY_DIR CACHE)
                unset(cudss_INCLUDE_DIR CACHE)
            endif()
            unset(_cba_cudss_major)
            unset(_cba_cudss_candidates)
            unset(_cba_cudss_candidate)
        endif()
        if(NOT Ceres_DIR AND EXISTS "$ENV{HOME}/.local/ceres-cuda128/lib/cmake/Ceres/CeresConfig.cmake")
            set(Ceres_DIR "$ENV{HOME}/.local/ceres-cuda128/lib/cmake/Ceres" CACHE PATH
                "Ceres configuration for CUDA" FORCE)
        endif()
        find_package(Ceres QUIET)
        if(Ceres_FOUND AND TARGET cudss)
            target_sources(cba_benchmark PRIVATE benchmarks/CeresBundle.cpp)
            target_compile_definitions(cba_benchmark PRIVATE PBA_BENCH_CERES)
            target_link_libraries(cba_benchmark PRIVATE Ceres::ceres)
            cmake_path(GET cudss_DIR PARENT_PATH _cba_cudss_cmake)
            cmake_path(GET _cba_cudss_cmake PARENT_PATH _cba_cudss_lib)
            set_property(TARGET cba_benchmark APPEND PROPERTY BUILD_RPATH "${_cba_cudss_lib}")
            message(STATUS "Ceres comparison enabled with cuDSS")
            unset(_cba_cudss_cmake)
            unset(_cba_cudss_lib)
        else()
            message(STATUS "Ceres with cuDSS was not found; Ceres comparison is disabled")
        endif()
    endif()
endif()
