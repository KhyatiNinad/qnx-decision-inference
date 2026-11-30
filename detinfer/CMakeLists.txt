cmake_minimum_required(VERSION 3.20)
project(detinfer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_library(detinfer_core STATIC
    arena.cpp
    channel_server.cpp
)
target_include_directories(detinfer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(detinfer_core PUBLIC Threads::Threads)
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(detinfer_core PUBLIC _QNX_SOURCE)
endif()

add_executable(detinfer
    main.cpp
)
target_link_libraries(detinfer PRIVATE detinfer_core Threads::Threads)
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(detinfer PRIVATE _QNX_SOURCE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../harness/bench_client.cpp")
    add_executable(bench_client
        ../harness/bench_client.cpp
    )
    target_link_libraries(bench_client PRIVATE detinfer_core Threads::Threads)
    if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
        target_compile_definitions(bench_client PRIVATE _QNX_SOURCE)
    endif()
endif()

# Optional pure-C ONNX Runtime worker (built for QNX when QNX_ORT_SYSROOT is provided, or on host with HOST_ORT_SYSROOT)
set(QNX_ORT_SYSROOT "" CACHE PATH "Path to QNX sysroot containing include/onnxruntime and lib/libonnxruntime.so")
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    if(NOT QNX_ORT_SYSROOT AND DEFINED ENV{QNX_ORT_SYSROOT})
        set(QNX_ORT_SYSROOT "$ENV{QNX_ORT_SYSROOT}")
    endif()
    if(NOT QNX_ORT_SYSROOT AND EXISTS "$ENV{HOME}/qnx-ort-sysroot/include/onnxruntime/onnxruntime_c_api.h")
        set(QNX_ORT_SYSROOT "$ENV{HOME}/qnx-ort-sysroot")
    endif()
    set(_ACTIVE_ORT_SYSROOT "${QNX_ORT_SYSROOT}")
else()
    set(HOST_ORT_SYSROOT "" CACHE PATH "Optional host Linux ORT sysroot for ort_c_worker")
    set(_ACTIVE_ORT_SYSROOT "${HOST_ORT_SYSROOT}")
endif()

if(_ACTIVE_ORT_SYSROOT AND EXISTS "${_ACTIVE_ORT_SYSROOT}/include/onnxruntime/onnxruntime_c_api.h")
    add_executable(ort_c_worker ort_c_worker.c)
    target_include_directories(ort_c_worker PRIVATE "${_ACTIVE_ORT_SYSROOT}/include/onnxruntime")
    find_library(ORT_LIB NAMES onnxruntime PATHS "${_ACTIVE_ORT_SYSROOT}/lib" NO_DEFAULT_PATH)
    if(ORT_LIB)
        target_link_libraries(ort_c_worker PRIVATE "${ORT_LIB}" m)
    else()
        target_link_directories(ort_c_worker PRIVATE "${_ACTIVE_ORT_SYSROOT}/lib")
        target_link_libraries(ort_c_worker PRIVATE onnxruntime m)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
        target_link_options(ort_c_worker PRIVATE "-Wl,--allow-shlib-undefined")
    endif()
endif()
