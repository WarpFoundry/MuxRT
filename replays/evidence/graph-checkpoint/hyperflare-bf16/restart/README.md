# Hyperflare 重启与图选择

2026-12-22，MuxRT 688cf474，AxonMill 4484f21，RTX 5060 Ti。沿用[装包验收](../bundle-check/)的 BF16 同权重、单并发贪心、关闭投机与前缀缓存。Hyperflare 0.7.8，00a856a 本地贪心配置，可执行文件与装包轮摘要相同。本轮 MuxRT 用 6e373a04 开发宿主，重新构建 SM120 测试工作者，沿用 [row-plans](../row-plans/) 的输入。见[本轮摘要](workers.sha256)。两轮宿主和客户端二进制不同。本轮不作性能结论。

## 独立进程

每次启动单独对照服务，先跑 loopback.go 标准计时面板，再跑正逆序 384 题。默认启动的 [clean](clean-quality.json) 和 [repeated](repeated-quality.json) 均恢复四项调度代价。后者改变了 HOME，但本机服务仍按 Unix 用户目录读取代价缓存。另起服务使用 --no-scheduler-cost-cache [关闭持久化代价](nocost-quality.json)，另一次[打开 CUPTI](quality.json)。四次对照选择相同。关闭调度代价持久化仍允许进程内自适应。不能据此认定差异由磁盘缓存造成。

|记录|对照正确|测试版正确|测试版漏对照|
|---|---:|---:|---|
|装包轮|105|108|7324|
|本轮|106|108|7677、11275|

[默认启动两次与装包轮的联合复核](restart.json)显示，MuxRT 384 个选择和对数概率相同，对照 16 个选择、320 个对数概率不同。源模型及对照正确题并集 109，漏 3 题。执行 `bash recheck.sh 题集文件` 复现。成功表示重现了不通过结论。AxonMill retention 以装包轮、clean 和 nocost 作为三个独立对照，[结果](retention.json)也拒绝该方案。

## 定位差异

用 CUDA 13.0 的 CUPTI 头文件和动态库，按[显存探针](../../../../benchmarks/decoder_panel/README.md#cuda-memory-diagnostics)方式改为编译 [launch.cpp](launch.cpp)。只对 Hyperflare 进程设置 CUDA_INJECTION64_PATH。确认正常退出并出现 flushed，无记录丢失。以 peer-chunks.sh 去掉长度过滤只跑一轮得到 [384 个请求](requests.json)。另用上述配对顺序记录 30 次生成和 768 次答题。按启动时间排序后提取每次预填充的短卷积网格。

```sh
grep '^launch ' server.log | sort -nk2 |
    awk '$8=="_short_conv_tiled_kernel"{print $4,$3,$6}' |
    uniq -c | awk '{print $1,$2,$3,$4}'
```

[单独运行](standalone.txt)和[配对运行](paired.txt)每行依次为内核次数、关联 ID、图 ID、网格。单独运行 389 次预填充，配对运行 808 次。单独运行中，315 个单次预填充且网格为 8×48 的请求全部与装包轮对照分数不同，包含全部 16 个选项变化。64 个单次预填充且网格为 16×48 的请求分数均相同。另 5 个长请求各两次预填充，分数变化但选择相同。旧轮没有记录内核轨迹，此处只能建立相关性。

## 计算路径验证

本轮两个网格分别伴随 256 和 512 行的归一化启动，47 次带残差的归一化分别使用 32 和 64 线程。按每线程 16 元素、每组 8 个连续列及两级归约验证[残差路径](new-residual/experiment.diff)和[两种路径](new-all/experiment.diff)。在干净源码上分别应用一个补丁并以 --trial-prefill 构建。两版均为 104/384，漏并集 5 题。没有启用。最初的临时拷贝实现未通过残差检查，已丢弃。归档版显式索引，512、1024、2048 三种宽度共 7340032 个元素的独立检查中残差一致，归一化结果与 FP64 计算再舍入相比有 60 个元素不同。
