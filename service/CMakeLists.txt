cmake_minimum_required(VERSION 3.20)
project(laya_service LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_executable(ladecided
    main.cpp
)
target_link_libraries(ladecided PRIVATE ladecide Threads::Threads)
target_include_directories(ladecided PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(ladecided PRIVATE _QNX_SOURCE)
endif()
