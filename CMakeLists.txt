cmake_minimum_required(VERSION 3.24)

# 在 project 之前设置编译器（必须）
set(CMAKE_C_COMPILER /usr/bin/gcc-11)
set(CMAKE_CXX_COMPILER /usr/bin/g++-11)
# 同时指定 CUDA 编译器路径（可选，CMake 也能自动找到）
set(CMAKE_CUDA_COMPILER /usr/local/cuda-11.8/bin/nvcc)

project(cuda LANGUAGES CXX CUDA)

# 手动指定 CUDA 架构（放在 project 之后，立刻设置）
set(CMAKE_CUDA_ARCHITECTURES "52")

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)
# CUDA 编译器设置
#set(CMAKE_CUDA_COMPILER /usr/local/cuda-11.8/bin/nvcc)

# CUDA 编译标志（解决 noexcept 不匹配问题）
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g -G")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler -D__CUDA_NO_EXCEPTION_SPEC -D__NO_MATH_INLINES --expt-relaxed-constexpr")

# C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 可执行文件
add_executable(square day1-2/square.cu)
add_executable(reduce day1-2/reduce.cu)
add_executable(scan day3/scan.cu)
add_executable(homework_scan day3/homework_scan.cu)
add_executable(histo day4/histo.cu)
add_executable(rgb2grey day5/case1/rgb2grey.cu)
target_include_directories(rgb2grey PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(rgb2grey ${OpenCV_LIBS})

add_executable(blur day5/case2/blur.cu )
target_include_directories(blur PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(blur ${OpenCV_LIBS})


add_executable(transpose day7/transpose.cu)
# 在 add_executable(deviceQuery_simplified ...) 之后
add_executable(deviceQuery_simplified day7/deviceQuery_simplified.cpp)
# 使用从 CUDAToolkit 找到的包含目录
target_include_directories(deviceQuery_simplified PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(deviceQuery_simplified PRIVATE CUDA::cudart)
#add_executable(myapp day8/myapp.c)

# 如果需要调试符号，可以取消下面的注释
# target_compile_options(square PRIVATE -g -G)
# target_compile_options(reduce PRIVATE -g -G)
# target_compile_options(scan PRIVATE -g -G)%
