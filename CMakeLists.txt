cmake_minimum_required(VERSION 3.18)

project(CudaLearning LANGUAGES CXX CUDA)

# C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA C++ 标准
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 3060 GPU 架构
set(CMAKE_CUDA_ARCHITECTURES 86)

# 生成编译命令数据库
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 统一可执行文件输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# 查找 CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# 添加子项目
add_subdirectory(00-test)
add_subdirectory(01-hello)
add_subdirectory(02-reduce)
