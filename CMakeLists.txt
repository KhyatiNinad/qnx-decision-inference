cmake_minimum_required(VERSION 3.20)
project(qnx_decision_inference VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

include(GNUInstallDirs)
enable_testing()
find_package(Threads REQUIRED)

add_subdirectory(detinfer)
add_subdirectory(libladecide)
add_subdirectory(service)

add_executable(test_detinfer tests/test_detinfer.cpp)
target_link_libraries(test_detinfer PRIVATE detinfer_core Threads::Threads)
target_include_directories(test_detinfer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/detinfer)
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(test_detinfer PRIVATE _QNX_SOURCE)
endif()
add_test(NAME detinfer_unit_tests COMMAND test_detinfer)

add_executable(test_ladecide tests/test_ladecide.cpp)
target_link_libraries(test_ladecide PRIVATE ladecide_http ladecide Threads::Threads)
target_include_directories(test_ladecide PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/libladecide/include
    ${CMAKE_CURRENT_SOURCE_DIR}/service
)
if(CMAKE_SYSTEM_NAME STREQUAL "QNX")
    target_compile_definitions(test_ladecide PRIVATE _QNX_SOURCE)
    target_link_libraries(test_ladecide PRIVATE socket)
endif()
add_test(NAME ladecide_unit_tests COMMAND test_ladecide)

configure_file(cmake/ladecide.pc.in "${CMAKE_CURRENT_BINARY_DIR}/ladecide.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ladecide.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
install(DIRECTORY libladecide/include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS detinfer_core detinfer ladecide ladecided
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
