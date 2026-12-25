cmake_minimum_required(VERSION 3.22)
project(PhysiCellProtobuf NONE)
include(ExternalProject)
include(versions.cmake)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(PROTOBUF_PREFIX "$ENV{PROTOBUF_PREFIX}" CACHE PATH "Static dependency installation")
set(PROTOBUF_CACHE "$ENV{PROTOBUF_CACHE}" CACHE PATH "Directory of cached release archives")
if(NOT PROTOBUF_PREFIX)
    message(FATAL_ERROR "Set PROTOBUF_PREFIX to the desired install directory")
endif()

function(pinned_project name)
    get_filename_component(archive "${${name}_URL}" NAME)
    if(PROTOBUF_CACHE)
        set(url "${PROTOBUF_CACHE}/${archive}")
    else()
        set(url "${${name}_URL}")
    endif()
    ExternalProject_Add(${name}
        URL "${url}"
        URL_HASH SHA256=${${name}_SHA256}
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${PROTOBUF_PREFIX}
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_CXX_STANDARD=17
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            -DBUILD_SHARED_LIBS=OFF
            -DBUILD_TESTING=OFF
            ${ARGN})
endfunction()

pinned_project(ABSEIL -DABSL_ENABLE_INSTALL=ON -DABSL_PROPAGATE_CXX_STD=ON)
pinned_project(PROTOBUF
    -Dabsl_DIR=${PROTOBUF_PREFIX}/lib/cmake/absl
    -Dprotobuf_LOCAL_DEPENDENCIES_ONLY=ON
    -Dprotobuf_BUILD_SHARED_LIBS=OFF
    -Dprotobuf_WITH_ZLIB=OFF
    -Dprotobuf_BUILD_TESTS=OFF
    DEPENDS ABSEIL)
