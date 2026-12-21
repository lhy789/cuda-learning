# CUDA Learning

CUDA C++ 学习示例。每个示例都可以单独编译和运行。

| 目录 | 可执行文件 | 内容 |
| --- | --- | --- |
| `00-test` | `test` | Warp 内广播、相邻线程取值和规约求和 |
| `01-hello` | `hello` | GPU 线程打印示例 |
| `01-hello` | `add` | 向量加法及 CPU 结果校验 |
| [02-reduce](02-reduce/README.md) | `run_reduce` | 规约求和、逐版优化原理与有效带宽对比 |

## 编译与运行

需要 CMake 3.18 或更高版本、CUDA Toolkit 和支持 C++17 的编译器。项目默认使用 RTX 3060 的架构值 `86`。使用其他 GPU 时，请按需修改根目录 `CMakeLists.txt` 中的 `CMAKE_CUDA_ARCHITECTURES`。

在项目根目录运行以下命令。

```bash
cmake -S . -B build
cmake --build build
./build/bin/test
./build/bin/hello
./build/bin/add
```
