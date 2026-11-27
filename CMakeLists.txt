cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(cuda-ba LANGUAGES CXX CUDA)
    include(CTest)
else()
    enable_language(CUDA)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(cba STATIC src/BrownBundle.cu)
add_library(cba::cba ALIAS cba)
set_target_properties(cba PROPERTIES OUTPUT_NAME cba POSITION_INDEPENDENT_CODE ON)
target_compile_features(cba PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_include_directories(cba PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_link_libraries(cba PUBLIC CUDA::cublas CUDA::cudart CUDA::cusolver)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND BUILD_TESTING)
    add_executable(cba_test tests/BrownBundleTest.cpp)
    target_link_libraries(cba_test PRIVATE cba)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.4)
        target_compile_definitions(cba_test PRIVATE PBA_TEST_CUDA_GRAPH)
    endif()
    add_test(NAME brown_projection_and_jacobians COMMAND cba_test)
endif()
