cmake_minimum_required(VERSION 3.20)
project(libladecide LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_library(ladecide STATIC
    src/scorer.cpp
    src/calibration.cpp
    src/json_util.cpp
    src/tokenizer.cpp
    src/model_registry.cpp
    src/http_client.cpp
    src/decision_adapters.cpp
    src/decision_runtime.cpp
    src/laya_engine.cpp
)
target_include_directories(ladecide PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../detinfer/ort_bin_proto.h")
    target_include_directories(ladecide PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../detinfer
    )
    target_compile_definitions(ladecide PRIVATE LADECIDE_HAS_BIN_PROTO=1)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../onnxruntime/detinfer/ort_bin_proto.h")
    target_include_directories(ladecide PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../onnxruntime/detinfer
    )
    target_compile_definitions(ladecide PRIVATE LADECIDE_HAS_BIN_PROTO=1)
endif()
target_link_libraries(ladecide PUBLIC Threads::Threads)
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(ladecide PRIVATE _QNX_SOURCE)
    target_link_libraries(ladecide PUBLIC socket)
endif()
