#include <cstdio>
#include <unistd.h>

int main() {
    // 直接继承汇总脚本的输出和退出状态。
    execl(CMAKE_BIN, CMAKE_BIN, "-P", REDUCE_DRIVER, static_cast<char *>(nullptr));
    std::perror("Failed to launch CMake");
    return 1;
}
