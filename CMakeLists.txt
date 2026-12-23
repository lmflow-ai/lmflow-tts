cmake_minimum_required(VERSION 3.18)
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()
project(lmflow_tts VERSION 0.1.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LMFLOW_TTS_BUILD_SHARED_PLUGIN "Build relocatable Plugin ABI v3 shared library" ON)
option(LMFLOW_TTS_BUILD_STATIC_LIB "Build static registration library (e.g. Android/iOS)" ON)
option(LMFLOW_TTS_BUILD_TESTS "Build KernelRunner C++ tests and CLI smoke tests" ON)
option(LMFLOW_TTS_WITH_SHERPA_ONNX "Enable sherpa-onnx neural TTS backend (Kokoro/Piper VITS/Matcha/Kitten)" ON)

set(SHERPA_ONNX_ROOT "" CACHE PATH "Path to unpacked sherpa-onnx C-API distribution (include/ and lib/)")

if(DEFINED LMFLOW_ROOT AND NOT LMFLOW_ROOT STREQUAL "")
  list(PREPEND CMAKE_PREFIX_PATH "${LMFLOW_ROOT}")
endif()
find_package(lmflow CONFIG REQUIRED)

set(LMFLOW_TTS_HAS_SHERPA_ONNX 0)
unset(SHERPA_ONNX_INCLUDE_DIR)
unset(SHERPA_ONNX_C_API_LIB)

if(LMFLOW_TTS_WITH_SHERPA_ONNX)
  if(NOT SHERPA_ONNX_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.cache/sherpa-onnx/include/sherpa-onnx/c-api/c-api.h")
    set(SHERPA_ONNX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.cache/sherpa-onnx")
  endif()

  if(SHERPA_ONNX_ROOT)
    find_path(SHERPA_ONNX_INCLUDE_DIR
      NAMES sherpa-onnx/c-api/c-api.h
      PATHS "${SHERPA_ONNX_ROOT}/include"
      NO_DEFAULT_PATH
    )
    find_library(SHERPA_ONNX_C_API_LIB
      NAMES sherpa-onnx-c-api
      PATHS "${SHERPA_ONNX_ROOT}/lib"
      NO_DEFAULT_PATH
    )
    if(SHERPA_ONNX_INCLUDE_DIR AND SHERPA_ONNX_C_API_LIB)
      set(LMFLOW_TTS_HAS_SHERPA_ONNX 1)
      message(STATUS "lmflow-tts: sherpa-onnx C API enabled (${SHERPA_ONNX_C_API_LIB})")
    else()
      message(FATAL_ERROR "SHERPA_ONNX_ROOT=${SHERPA_ONNX_ROOT} missing include/sherpa-onnx/c-api/c-api.h or lib/libsherpa-onnx-c-api.*")
    endif()
  else()
    message(STATUS "lmflow-tts: SHERPA_ONNX_ROOT not set; building with built-in synth backend only")
  endif()
endif()

function(lmflow_tts_configure_target tgt)
  target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_definitions(${tgt} PRIVATE LMFLOW_TTS_HAS_SHERPA_ONNX=${LMFLOW_TTS_HAS_SHERPA_ONNX})
  if(MSVC)
    target_compile_options(${tgt} PRIVATE /W4)
    target_compile_definitions(${tgt} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${tgt} PRIVATE -Wall -Wextra -Werror)
  endif()
  if(LMFLOW_TTS_HAS_SHERPA_ONNX)
    target_include_directories(${tgt} PRIVATE "${SHERPA_ONNX_INCLUDE_DIR}")
    target_link_libraries(${tgt} PRIVATE "${SHERPA_ONNX_C_API_LIB}")
    if(APPLE)
      set_target_properties(${tgt} PROPERTIES
        BUILD_RPATH "${SHERPA_ONNX_ROOT}/lib"
        INSTALL_RPATH "@loader_path/deps;@loader_path"
      )
    elseif(UNIX AND NOT ANDROID)
      set_target_properties(${tgt} PROPERTIES
        BUILD_RPATH "$ORIGIN/deps;$ORIGIN;${SHERPA_ONNX_ROOT}/lib"
        INSTALL_RPATH "$ORIGIN/deps;$ORIGIN"
      )
    elseif(WIN32)
      get_target_property(_tts_tgt_type ${tgt} TYPE)
      if(NOT _tts_tgt_type STREQUAL "STATIC_LIBRARY")
        file(GLOB _sherpa_all_dlls "${SHERPA_ONNX_ROOT}/lib/*.dll" "${SHERPA_ONNX_ROOT}/bin/*.dll")
        set(_sherpa_runtime_dlls "")
        foreach(_dll IN LISTS _sherpa_all_dlls)
          get_filename_component(_dll_name "${_dll}" NAME)
          if(NOT _dll_name MATCHES "cxx-api")
            list(APPEND _sherpa_runtime_dlls "${_dll}")
          endif()
        endforeach()
        if(_sherpa_runtime_dlls)
          add_custom_command(TARGET ${tgt} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_sherpa_runtime_dlls} "$<TARGET_FILE_DIR:${tgt}>"
            COMMENT "Copying sherpa-onnx/ORT DLLs next to ${tgt}"
          )
        endif()
      endif()
    endif()
  endif()
endfunction()

if(LMFLOW_TTS_BUILD_SHARED_PLUGIN)
  lmflow_add_plugin(lmflow_tts src/plugin.cc)
  lmflow_tts_configure_target(lmflow_tts)
  set_target_properties(lmflow_tts PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
  if(APPLE)
    target_link_options(lmflow_tts PRIVATE
      "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports_macos.txt"
    )
  elseif(UNIX AND NOT ANDROID)
    target_link_options(lmflow_tts PRIVATE
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/exports.map"
      "-Wl,--exclude-libs,ALL"
    )
  endif()
endif()

if(LMFLOW_TTS_BUILD_STATIC_LIB)
  add_library(lmflow_tts_static STATIC src/static_register.cc)
  target_link_libraries(lmflow_tts_static PUBLIC lmflow::core_static)
  target_include_directories(lmflow_tts_static PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  lmflow_tts_configure_target(lmflow_tts_static)
endif()

include(CTest)
if(LMFLOW_TTS_BUILD_TESTS AND BUILD_TESTING)
  find_package(Threads REQUIRED)
  add_executable(tts_kernel_test tests/tts_kernel_test.cc)
  target_link_libraries(tts_kernel_test PRIVATE lmflow::core_static Threads::Threads)
  lmflow_tts_configure_target(tts_kernel_test)
  add_test(NAME tts_kernel_test COMMAND tts_kernel_test)

  if(LMFLOW_TTS_BUILD_SHARED_PLUGIN AND TARGET lmflow::cli)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(
        NAME tts_cli_smoke
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_pipeline.py"
                "$<TARGET_FILE:lmflow::cli>"
                "$<TARGET_FILE_DIR:lmflow_tts>"
                "${CMAKE_CURRENT_SOURCE_DIR}/pipelines/streaming_tts_demo.yaml"
      )
    endif()
  endif()
endif()
