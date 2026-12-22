# 运行模型

已有部署目录时，在目标机器执行以下命令。提示词直接交给分词器，最后一个参数限制新增 token 数。

```sh
decoder/bin/muxrt generate decoder "The capital of France is" 12
decoder/bin/muxrt generate --stream decoder "The capital of France is" 12
```

准备原始权重或导出图时，参见[离线构建说明](graph-runtime.md)。CLI 和 Rust SDK 使用相同的原生制品。多应用共享执行器时，参见[本机服务](interfaces.md)。
