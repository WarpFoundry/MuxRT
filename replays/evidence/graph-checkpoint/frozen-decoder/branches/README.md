# 非整块分支的投影计划

2026-12-22，RTX 5060 Ti，CUDA 13，sm_120，cuBLAS。基于 bd688f42 的独立源码及随本记录提交的变更。用 `bash recheck.sh` 核对原图选择、附加前缀和新拓扑的差异。**未达发布标准。**

## 计算计划

当同一次投影含宽度不能被 16 整除的分支时，合并权重后的输出宽度可能改变投影算法。执行器先检查原分支，保留完整矩阵块，在不足一块的行和列上沿用 BF16 矩阵乘及 FP32 累加。投影组之外的计算不变。对照实验 maskedTrial 把相同方法用于所有投影的尾行，包含分类头，已排除。临时构建均使用同一开发宿主 6e373a04，只有最后的打包复核使用新宿主。

[设备测试](checks.txt)经 trials/build.sh 运行。与补齐到完整块的原生 WMMA 矩阵核比较，180 组输出逐字节相同且写入边界正确。另用 compute_80 编译 PTX，未在 SM80 实机测试。

## 真实模型

沿用[同权重 BF16 题集与对照历史](../../hyperflare-bf16/history/)，使用 quality.sh 正逆序评估。对照目录 history/paired/pt2，按 history/history.sha256 传入全部 36 份历史，运行 AxonMill ef1c8a9 graph_trial --screen-only。ctrl 为改动前实验版，odd 为新默认版，oddTrial 为新实验版。实验版编译时加 --trial-prefill。

[筛选结果](screening.json)显示 109 题必保。odd 答对 105 题漏 5 题，oddTrial 答对 108 题漏 3 题，均与各自原版逐题相同。maskedTrial 答对 107 题漏 4 题。device.sh 分别测量 ctrl、maskedTrial 和 oddTrial 的首 ID 设备流时间，512 行中位数依次为 15.345、15.800、15.342 毫秒。未重新测量服务时延。

## 冻结拓扑回归

复用[已有拓扑](../)的权重和输入，不计作新拓扑首次接入。默认版重新运行 package-release.sh --decoder-only，在解包目录旁置同一源码的 verify_generation，按 verify-topology.sh 比较两个入口的 SDK、共享服务和固定前缀，前缀匹配由 85 增至 86 个。提示下标 6 的第 6 个选择恢复为 208。另两处仍不一致。两入口记录相同，只留一份。

另在评估前用独立 CPU 随机数生成器和种子 20261222，按原来的 11 个长度和区间 [0,317) 连续生成四组提示，使用同一 Torch Export 逐步重算。对每一位置固定此前的源图 ID，分别请求原默认和新默认工作者。[352 个位置](holdout.jsonl)每行依次为前缀长度、源图 ID、改动前后 ID。两版各匹配 345 个，匹配集合相同。未对这些输入调整策略。
