cmake_minimum_required(VERSION 3.20)
project(laya_service LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_library(ladecide_http STATIC
    http_server.cpp
)
target_link_libraries(ladecide_http PUBLIC ladecide Threads::Threads)
target_include_directories(ladecide_http PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(ladecide_http PUBLIC _QNX_SOURCE)
    target_link_libraries(ladecide_http PUBLIC socket)
endif()

add_executable(ladecided
    main.cpp
)
target_link_libraries(ladecided PRIVATE ladecide_http ladecide Threads::Threads)
target_include_directories(ladecided PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../detinfer
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../detinfer/ort_bin_proto.h")
    target_compile_definitions(ladecided PRIVATE LADECIDE_HAS_BIN_PROTO=1)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(ladecided PRIVATE _QNX_SOURCE)
    target_link_libraries(ladecided PRIVATE socket)
endif()
