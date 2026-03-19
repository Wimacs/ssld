cmake_minimum_required(VERSION 3.25)
project(ssld_sdturbo_raylib LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SSLD_SD_CUDA "Enable CUDA backend for stable-diffusion.cpp" OFF)
option(SSLD_SD_VULKAN "Enable Vulkan backend for stable-diffusion.cpp" OFF)
option(SSLD_SD_METAL "Enable Metal backend for stable-diffusion.cpp" OFF)
option(SSLD_SD_OPENCL "Enable OpenCL backend for stable-diffusion.cpp" OFF)
option(SSLD_SD_SYCL "Enable SYCL backend for stable-diffusion.cpp" OFF)
option(SSLD_SD_MUSA "Enable MUSA backend for stable-diffusion.cpp" OFF)
option(SSLD_SD_HIPBLAS "Enable HIPBLAS backend for stable-diffusion.cpp" OFF)
option(SSLD_RAYLIB_SOFTWARE_RENDERER "Build raylib with software rendering backend" OFF)

set(BUILD_EXAMPLES OFF CACHE BOOL "raylib: build examples" FORCE)
set(BUILD_GAMES OFF CACHE BOOL "raylib: build games" FORCE)
if (SSLD_RAYLIB_SOFTWARE_RENDERER)
    set(OPENGL_VERSION "Software" CACHE STRING "raylib: force software renderer" FORCE)
endif()

set(SD_BUILD_EXAMPLES OFF CACHE BOOL "stable-diffusion.cpp: build examples" FORCE)
set(SD_CUDA ${SSLD_SD_CUDA} CACHE BOOL "stable-diffusion.cpp: cuda backend" FORCE)
set(SD_VULKAN ${SSLD_SD_VULKAN} CACHE BOOL "stable-diffusion.cpp: vulkan backend" FORCE)
set(SD_METAL ${SSLD_SD_METAL} CACHE BOOL "stable-diffusion.cpp: metal backend" FORCE)
set(SD_OPENCL ${SSLD_SD_OPENCL} CACHE BOOL "stable-diffusion.cpp: opencl backend" FORCE)
set(SD_SYCL ${SSLD_SD_SYCL} CACHE BOOL "stable-diffusion.cpp: sycl backend" FORCE)
set(SD_MUSA ${SSLD_SD_MUSA} CACHE BOOL "stable-diffusion.cpp: musa backend" FORCE)
set(SD_HIPBLAS ${SSLD_SD_HIPBLAS} CACHE BOOL "stable-diffusion.cpp: hipblas backend" FORCE)

add_subdirectory(raylib)
add_subdirectory(stable-diffusion.cpp)

add_executable(sd_turbo_raylib
    src/main.cpp
)

target_link_libraries(sd_turbo_raylib PRIVATE raylib stable-diffusion)
target_compile_features(sd_turbo_raylib PRIVATE cxx_std_17)

add_executable(sd_ctx_repro
    src/repro_ctx_reuse.cpp
)

target_link_libraries(sd_ctx_repro PRIVATE stable-diffusion)
target_compile_features(sd_ctx_repro PRIVATE cxx_std_17)

if (WIN32)
    target_compile_definitions(sd_turbo_raylib PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(sd_ctx_repro PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

set_target_properties(sd_turbo_raylib PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

set_target_properties(sd_ctx_repro PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
