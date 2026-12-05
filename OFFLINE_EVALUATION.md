# Agent4EEG 离线模型评测

## 推荐配置

本机使用 Qwen3-8B Q4_K_M，由 llama.cpp b12977 在回环地址提供推理。本机默认选型写在 `runs/offline-models/preferred-model.txt`。当前已安装 `--size 8` 和 `--size 2` 两档，其余权重清理后保留历史对照结果。迁移到硬件未知的院内设备时，便携版默认 Qwen3.5-2B。启动器优先 Vulkan，本机默认配置在 GPU 初始化失败时使用现有的 2B 权重走 CPU。模型不可用时，工作台仍可盘点、查询和执行明确的分析指令。[Qwen3-8B 官方 GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) · [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [9B GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

## 本机容量与质量复评

在相同的 15 个工具选择用例之外，增加 15 个易混淆的脑电分析请求和 5 个应保持无分析计划的请求。全组通过要求选中预期工具或保持无计划，事件计划还须保留缺参阻断。四个模型使用 Q4_K_M、Vulkan、2048 token 上下文和单并发，按同一工作台 API 评测。

| 模型 | 原有用例 | 新增用例 | 合计 | 新增用例规划 P95 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 13/15 | 15/20 | 28/35 | 0.39 秒 |
| Qwen3.5-4B | 13/15 | 15/20 | 28/35 | 0.34 秒 |
| **Qwen3-8B** | **13/15** | **17/20** | **30/35** | **1.73 秒** |
| Qwen3.5-9B | 12/15 | 14/20 | 26/35 | 1.15 秒 |

8B 的权重约 5.03 GB，36/37 层在 GPU，测得整卡峰值 5,223 MiB，首次加载约 18 秒。9B 权重约 5.68 GB，30/33 层在 GPU，测得整卡峰值 4,763 MiB。自动分配为 9B 留了更多层在 CPU。两者均完成本机启动和规划评测，8B 在本套用例准确率最高。8B 在原有用例中有一次规划花了 7.79 秒。新增用例的 P95 在正式启动器复跑时为 0.57 秒，首次为 1.73 秒，两次均通过 17/20。四个模型的用例均未自动执行，8B 对五条应停止或澄清的请求均未建立计划。它仍有把诱发电位、任务节律和静息偏侧需求误判为频段功率的例子。

正式启动后的 8B 连续两轮通过 29 项多轮与权限测试。另使用不可用的 Vulkan 设备验证自动降级到 2B CPU，回环服务成功生成答复。

逐条结果为 `runs/offline-models/eval/profile-*.json`。这些数据来自小样本合成对话，具体延迟受当前显存和后台负载影响。

## 小模型初测

开发机装有 Intel Core i7-12700H、约 16 GB 内存和 RTX 3060 Laptop GPU（6 GB 显存）。GPU 使用 Vulkan，CPU 路径限四线程，模型上下文 2048，单并发。用合成 EEG 走同一个工作台对话接口，包含 5 个明确指令、5 个自然改写，以及另一组 5 个改写。工具必须精确匹配，事件类计划必须保留缺参阻断。答复评测覆盖目录、访视和结果追问，检查是否有经过校验的模型措辞。纯规则仍返回本地事实。

| 路径 | 工具选择 | 另一组改写 | 合格模型措辞（第一轮） | 工具请求 P95（秒） |
| --- | ---: | ---: | ---: | ---: |
| 纯规则 | 5/15 | 0/5 | — | 0.04 |
| Qwen3.5-0.8B · GPU | 12/15 | 4/5 | 1/3 | 13.02 |
| Qwen3.5-2B · GPU | 13/15 | 4/5 | 2/3 | 0.39 |
| Qwen3.5-4B · GPU | 13/15 | 4/5 | 3/3 | 0.48 |
| Qwen3.5-2B · CPU 四线程 | 13/15 | 4/5 | 2/3 | 1.35 |

工具选择合计包含两组题。延迟取两组中较高的 P95，两组各只有 10 和 5 次请求，因此这个分位数实际对应组内最大值。计时从服务加载后的对话请求开始，到计划或答复返回为止。所有用例均保持未启动状态，已生成的事件类计划均保留基准窗阻断。2B 的两次错选都把含糊的任务节律抑制请求解释为频段功率，具体计划仍需人工核对。2B 的访视措辞未通过字段验证时，界面回退到结构化访视明细。2B 接入工作台后，多轮状态、缺参、权限和执行等 29 项用例连续两轮通过。数据为合成用例，院内终端的驱动、性能和隔离环境尚待现场验收。

## 复现

从项目根目录运行，使用 `--held-out` 可以复跑额外的改写。可分别启动 CPU 或 GPU 推理，保持权重、用例和上下文一致。逐条输出包含预期与实际工具、阻断状态、执行状态和响应耗时。

```powershell
$env:PYTHONPATH='src'
python -m benchmarks.offline_models --output runs/offline-models/eval/rules.json
python -m benchmarks.offline_models --endpoint http://127.0.0.1:8781/v1 --model qwen3.5-2b
python -m benchmarks.offline_models --endpoint http://127.0.0.1:8781/v1 --model qwen3.5-2b --held-out
python -m benchmarks.offline_models --endpoint http://127.0.0.1:8781/v1 --model qwen3-8b --challenge
python -m benchmarks.dialogue --local-endpoint http://127.0.0.1:8781/v1 --model qwen3.5-2b
```

本次逐条结果位于 `runs/offline-models/eval/scoped-*.json`。部署目录和启动参数见 [工作台手册](CLINICAL_WORKBENCH.md)。
