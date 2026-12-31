# 纯库构建与安装验证

以 `fe92ed0d2c761035c37fa4d28cd65285b14220cb` 的 CMake 文件、头文件、库源码和三项 C++ 测试独立构建。使用 Ubuntu 22.04 x86-64、GCC 11.4、CMake 3.22.1、OpenCV 4.5.4 和 TBB 2020.3。全部命令限定在 CPU 12、13，构建与 CTest 使用 `-j2`。两种构建均关闭 `RM27_NATIVE`、`RM27_LTO` 和 `RM27_TOOLS`。

|验证|实测结果|
|---|---|
|Release 静态库，关闭 BUILD_TESTING|安装到独立 prefix，含 librm27.a、两个公开头文件及四个 CMake 包文件|
|外部 CMake 应用|通过 `CMAKE_PREFIX_PATH` 和 `find_package(RM27 1 CONFIG REQUIRED)` 找到 1.0.0。仅链接 `RM27::rm27` 即可编译，空白 1280×720 BGR8、BayerRG8 均输出零板，退出码 0|
|Debug，ASan + UBSan，启用泄漏检查|2/3 通过。scan 完成 4752 次比对，hik 通过。detector 进程退出时 LeakSanitizer 报告 12 笔共 3168 B|
|同一 Debug 二进制，仅排除 TBB 初始化栈|3/3 通过。仅匹配 `tbb::interface7::internal::task_arena_base::internal_initialize` 的 12 笔 3168 B 被排除，无其他报告|

Debug 编译使用 `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie`，链接使用 `-no-pie`。不链接 RM27 的 OpenCV 小程序，重复两次高斯模糊、切换线程数及并行循环后出现相同的 3168 B 报告。完整分配栈指向 OpenCV 调用的 TBB 线程池初始化。仅在独立诊断中排除该栈，原始泄漏检查仍未通过。去掉测试中的显式线程数切换后仍报告 792 B。

本次验证范围为本机非 native 指令构建、接口与包安装。未验证其他 CPU 架构、真实海康设备或跨版本 ABI。
