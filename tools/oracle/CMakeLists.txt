cmake_minimum_required(VERSION 3.20)
project(botpsy_llama_oracle LANGUAGES C CXX)

if(NOT IS_DIRECTORY "${LLAMA_SOURCE}")
    message(FATAL_ERROR "Set LLAMA_SOURCE to the verified llama.cpp checkout")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
# The wrapper links only libllama, not the app or the common utilities
# (which also bring in HTTP/TLS and gate the upstream tools and tests).
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_APP OFF)
add_subdirectory("${LLAMA_SOURCE}" llama)

add_executable(llama-oracle llama-oracle.cpp)
target_compile_features(llama-oracle PRIVATE cxx_std_17)
target_link_libraries(llama-oracle PRIVATE llama)
