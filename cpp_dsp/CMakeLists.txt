cmake_minimum_required(VERSION 3.15)
project(sdr_dsp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimization flags
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    if(MSVC)
        add_compile_options(/O2 /arch:AVX2)
    else()
        add_compile_options(-O3 -march=native -ffast-math)
    endif()
endif()

# Find pybind11
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

# Core library sources
set(SDR_DSP_SOURCES
    src/poly_ddc.cpp
    src/ldpc_decoder.cpp
    src/tetra_demod.cpp
    src/adsb_decoder.cpp
    src/ais_decoder.cpp
    src/packet_decoder.cpp
    src/acars_decoder.cpp
    src/wspr_decoder.cpp
    src/audio_fx.cpp
    src/wmbus.cpp
    src/hfdl.cpp
    src/ft8.cpp
    src/pictures.cpp
    src/cascade.cpp
    src/spectrum.cpp
    src/lora.cpp
    src/wmbus_decoder.cpp
    src/hfdl_decoder.cpp
    src/ft8_decoder.cpp
)

set(SDR_DSP_HEADERS
    include/poly_ddc.h
    include/ldpc_decoder.h
    include/tetra_demod.h
    include/adsb_decoder.h
    include/ais_decoder.h
    include/packet_decoder.h
    include/acars_decoder.h
    include/wspr_decoder.h
    include/audio_fx.h
    include/wmbus.h
    include/hfdl.h
    include/ft8.h
    include/pictures.h
    include/cascade.h
    include/spectrum.h
    include/lora.h
    include/wmbus_decoder.h
    include/hfdl_decoder.h
    include/ft8_decoder.h
)

# Create the C++ core library
add_library(sdr_dsp_core STATIC ${SDR_DSP_SOURCES} ${SDR_DSP_HEADERS})
target_include_directories(sdr_dsp_core PUBLIC include)
target_link_libraries(sdr_dsp_core PUBLIC Threads::Threads)

# Python bindings - one module per component for flexible loading
pybind11_add_module(sdr_dsp_poly bindings/poly_ddc_bindings.cpp)
target_link_libraries(sdr_dsp_poly PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_ldpc bindings/ldpc_bindings.cpp)
target_link_libraries(sdr_dsp_ldpc PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_tetra bindings/tetra_bindings.cpp src/tetra_demod.cpp src/tetra_channel.cpp src/tetra_control.cpp)
target_include_directories(sdr_dsp_tetra PRIVATE include)

pybind11_add_module(sdr_dsp_adsb bindings/adsb_bindings.cpp)
target_link_libraries(sdr_dsp_adsb PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_ais bindings/ais_bindings.cpp)
target_link_libraries(sdr_dsp_ais PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_packet bindings/packet_bindings.cpp)
target_link_libraries(sdr_dsp_packet PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_acars bindings/acars_bindings.cpp)
target_link_libraries(sdr_dsp_acars PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_wspr bindings/wspr_bindings.cpp)
target_link_libraries(sdr_dsp_wspr PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_audiofx bindings/audio_fx_bindings.cpp)
target_link_libraries(sdr_dsp_audiofx PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_wmbus bindings/wmbus_bindings.cpp)
target_link_libraries(sdr_dsp_wmbus PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_hfdl bindings/hfdl_bindings.cpp)
target_link_libraries(sdr_dsp_hfdl PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_ft8 bindings/ft8_bindings.cpp)
target_link_libraries(sdr_dsp_ft8 PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_pictures bindings/pictures_bindings.cpp)
target_link_libraries(sdr_dsp_pictures PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_cascade bindings/cascade_bindings.cpp)
target_link_libraries(sdr_dsp_cascade PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_spectrum bindings/spectrum_bindings.cpp)
target_link_libraries(sdr_dsp_spectrum PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_lora bindings/lora_bindings.cpp)
target_link_libraries(sdr_dsp_lora PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_wmbus_decoder bindings/wmbus_decoder_bindings.cpp)
target_link_libraries(sdr_dsp_wmbus_decoder PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_hfdl_decoder bindings/hfdl_decoder_bindings.cpp)
target_link_libraries(sdr_dsp_hfdl_decoder PRIVATE sdr_dsp_core)

pybind11_add_module(sdr_dsp_ft8_decoder bindings/ft8_decoder_bindings.cpp)
target_link_libraries(sdr_dsp_ft8_decoder PRIVATE sdr_dsp_core)

option(OPENACELP_ENABLE "Build the optional OpenACELP voice adapter" OFF)
set(OPENACELP_ROOT "" CACHE PATH "Path to an OpenACELP source checkout")

if(OPENACELP_ENABLE)
    if(NOT OPENACELP_ROOT)
        message(FATAL_ERROR "OPENACELP_ROOT must point to an OpenACELP source checkout")
    endif()
    if(NOT EXISTS "${OPENACELP_ROOT}/include/openacelp.h")
        message(FATAL_ERROR "OpenACELP header not found under OPENACELP_ROOT")
    endif()
    enable_language(C)
    add_library(openacelp_adapter SHARED
        src/openacelp_adapter.cpp
        ${OPENACELP_ROOT}/src/oa_dsp.c
        ${OPENACELP_ROOT}/src/oa_bits.c
        ${OPENACELP_ROOT}/src/oa_dec.c
        ${OPENACELP_ROOT}/src/oa_tables_tetra.c
    )
    target_include_directories(openacelp_adapter PRIVATE
        include
        ${OPENACELP_ROOT}/include
        ${OPENACELP_ROOT}/src
    )
    set_target_properties(openacelp_adapter PROPERTIES
        C_STANDARD 17
        C_STANDARD_REQUIRED ON
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    install(TARGETS openacelp_adapter
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
    )
endif()

# Installation
install(TARGETS sdr_dsp_poly sdr_dsp_ldpc sdr_dsp_tetra sdr_dsp_adsb sdr_dsp_ais sdr_dsp_packet sdr_dsp_acars sdr_dsp_wspr sdr_dsp_audiofx sdr_dsp_wmbus sdr_dsp_hfdl sdr_dsp_ft8 sdr_dsp_pictures sdr_dsp_cascade sdr_dsp_spectrum sdr_dsp_lora sdr_dsp_wmbus_decoder sdr_dsp_hfdl_decoder sdr_dsp_ft8_decoder sdr_dsp_core
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(DIRECTORY include/ DESTINATION include)
