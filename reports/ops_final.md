# E20 纯库部署复核

冻结版本 `rm27-frozen-release` 对应 `eba064c3c9ddc1661f7b356dd44ccf0d84c2fb92`。独立提取该版本的库源码、头文件、CMake 文件与三项 C++ 测试。Ubuntu 22.04 x86-64，GCC 11.4，CMake 3.22.1，OpenCV 4.5.4，TBB 2020.3。限定 CPU 18、19，构建与 CTest 用 `-j2`，关闭 `RM27_NATIVE`、`RM27_LTO`、`RM27_TOOLS`。

|检查|实测结果|
|---|---|
|Release 静态库，关闭 BUILD_TESTING|编译与独立前缀安装成功。生成 librm27.a、两个公开头文件、CMake 包及版本文件|
|独立 C++ 应用|使用 `CMAKE_PREFIX_PATH`、`find_package(RM27 1 CONFIG REQUIRED)`、`target_link_libraries(consumer PRIVATE RM27::rm27)`。找到版本 1.0.0。包含 detector.hpp 和 hik.hpp，调用 720p BGR8、模拟 BayerRG8 两个空白帧均无输出，退出码 0|
|Debug，ASan + UBSan，泄漏检测开启|2/3 通过。scan 完成 4752 次比对，hik 通过。detector 在退出时报告 TBB 初始化分配共 12 笔 3168 B|
|同一二进制，仅排除 TBB 初始化栈|3/3 通过。仅匹配 `tbb::interface7::internal::task_arena_base::internal_initialize` 分配栈的 12 笔 3168 B 被排除，无其他报告|

Debug 编译选项为 `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie`，链接选项为 `-no-pie`。泄漏检查开启时使用 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:fast_unwind_on_malloc=0` 和 `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`。栈来自 OpenCV 的线程池切换和并行调用。单独运行不链接 RM27 的 OpenCV 小程序也能触发同一 TBB 分配栈，本轮为 3 笔 792 B。原始泄漏检查仍未通过，排除该栈仅用于定位问题。此项验证不涉及实拍数据、海康硬件或跨架构部署。
