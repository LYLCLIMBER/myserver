cmake_minimum_required(VERSION 3.23)

project(
  myserver
  VERSION 0.1.0
  LANGUAGES CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MYSERVER_ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(MYSERVER_ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer" OFF)

find_package(llama REQUIRED)

# 本项目所有 Target 共用的编译设置：警告、关闭编译器扩展、sanitizer
# 用函数集中管理，新增 Target 时调用一次即可，避免漏配
function(myserver_set_common_options target)
  target_compile_options(${target}
    PRIVATE # 警告设置不传播给其他 Target
      -Wall
      -Wextra
      -Wpedantic
      -Wconversion
      -Wsign-conversion
      -Wmissing-declarations
  )

  # 避免输出只有 GCC 认识的代码
  set_target_properties(${target}
    PROPERTIES
      CXX_EXTENSIONS OFF
  )

  if(MYSERVER_ENABLE_ASAN)
    target_compile_options(${target}
      PRIVATE
        -fsanitize=address
        -fno-omit-frame-pointer
    )
    target_link_options(${target}
      PRIVATE
        -fsanitize=address
    )
  endif()

  if(MYSERVER_ENABLE_UBSAN)
    target_compile_options(${target}
      PRIVATE
        -fsanitize=undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=all
    )
    target_link_options(${target}
      PRIVATE
        -fsanitize=undefined
    )
  endif()
endfunction()

# ---------- 库：推理相关代码 ----------
add_library(myserver_core STATIC)

target_sources(myserver_core
  PRIVATE
    src/llama_wrapper.cpp
)

# 使用者 include "llama_wrapper.h" 时能找到它
target_include_directories(myserver_core
  PUBLIC
    src
)

# llama_wrapper.h 中 include 了 llama.h，使用者也需要 llama
target_link_libraries(myserver_core
  PUBLIC
    llama
)

# llama_wrapper.h 中使用了 std::span，使用者也需要 C++20
target_compile_features(myserver_core
  PUBLIC
    cxx_std_20
)

myserver_set_common_options(myserver_core)

# ---------- 可执行文件：命令行程序 ----------
add_executable(myserver)

target_sources(myserver
  PRIVATE
    src/main.cpp
)

# main.cpp 目前还直接调用 llama API，所以也直接声明依赖 llama，不只靠 myserver_core 传递
target_link_libraries(myserver
  PRIVATE
    myserver_core
    llama
)

target_compile_features(myserver
  PRIVATE
    cxx_std_20
)

myserver_set_common_options(myserver)
