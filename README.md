# Agent4EEG

Agent4EEG 是面向脑电分析与科研复核的本地工作台。可以按患者、采集日期和访视查找 EEG 记录，用自然语言发起分析，并查看信号质控、指标图表和可追溯的报告。

## 快速开始

需要 Python 3.10+ 和 Node.js 22.15+。在仓库根目录执行以下命令，然后打开 [本地工作台](http://127.0.0.1:8765/)。

```bash
python -m pip install -e ".[web]"
npm run build
python -m eeg_agent.web
```

打开「患者清单」可绑定 EEG 文件夹，也可选择内置的「合成演示」体验流程。支持 BDF、EDF、BrainVision，以及 HS Stroke 分试次 MAT 和 Wang EEGLAB v7.3 MAT。HS 支持直接索引来源 ZIP 中的单份记录。分析结果写入工作区的 `EEGAGENT` 目录，源记录按只读方式打开。

## 功能

- **资料盘点**：按患者、日期、访视和条件浏览记录，支持同日多份记录以及单患者和多患者范围。
- **预处理与质控**：带通、工频陷波、重参考和伪迹剔除，可对照原始与处理后波形并查看剔除原因。
- **EEG 分析**：支持频段功率、ERP、时频 ERD/ERS、功能连接和侧化指标。工具根据通道、事件、基准窗和有效时长检查能否执行。
- **随访与报告**：支持个体纵向、群体横向和群体纵向比较。比较以受试者为统计单位，复核报告记录纳入范围、有效分母和排除原因，可导出 Word。

## 模型与执行

简单查询可直接由本地规则处理。需要理解任务的请求可在「设置」中配置百度千帆 DeepSeek 4.1 或兼容模型。模型根据提取后的意图提出结构化建议，后端校验任务范围和工具参数。复杂分析在参数补齐、用户确认后执行。原始波形、身份信息和统计结果由本地程序处理。

可接入本机运行的 Qwen3-8B 服务作为离线选项，例如：

```bash
python -m eeg_agent.web --offline --planner-url http://127.0.0.1:8781/v1 --planner-model qwen3-8b
```

## 验证

```bash
npm test
python -m unittest discover -s tests -v
```

## 许可证与第三方来源

本项目采用 [MIT 许可证](LICENSE)。信号质控中的 RMS、平直度和观测极值占比计算改编自 [EEGAgentBenchmark](https://github.com/528why/EEGAgentBenchmark/blob/279601a3b689437f2484f50b025ea0fefcbb83ef/eeg_agent_bench/tools/implementations/compute_signal_quality.py)，按 [Apache 2.0](src/eeg_agent/third_party_licenses/EEGAgentBenchmark-LICENSE.txt) 分发。ERP 多导联 RMS 峰值计算改编自 [CogEEGAgent](https://github.com/dengzhe-hou/CogEEGAgent/blob/e26c029e2f48cab7ea92af66b01a95aa0ecc7166/src/tools/erp.py)，按 [MIT](src/eeg_agent/third_party_licenses/CogEEGAgent-LICENSE.txt) 分发。
