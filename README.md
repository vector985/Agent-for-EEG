# Agent4EEG · 可验证的脑电分析 Agent

当前本地入口是 [临床与科研脑电工作台](CLINICAL_WORKBENCH.md)。首页以对话组织病例选择、计划确认和分析结果。新对话可绑定本地目录，预设卒中工作区指向 `D:\AAResearch\Stroke`。本地启动后打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。分析参数在「设置」中编辑，原有研究演示位于 `/classic`。

项目的设计依据、开发约定和验收入口见 [AGENTS.md](AGENTS.md)，日常变更、验证证据和待办见 [WORKLOG.md](WORKLOG.md)。当前工程交付范围为本地工作台。

## 旧版工作台与公开演示

Agent4EEG 将自然语言分析需求转成多步工具调用，在本地读取 BDF/EDF，生成 EEG 频段功率、时频图和事件相关电位（ERP）。项目接入兼容 OpenAI Chat Completions 的工具调用模型，提供 14 个类型化工具，由执行器校验任务约束、记录产物依赖，并从中断点恢复。

`Python` · `TypeScript` · `Flask` · `Function Calling` · `Pydantic` · `SQLite` · `MNE-Python` · `SciPy`

**[打开在线工作台](https://vector985.github.io/Agent-for-EEG/)**。打开即可查看合成样本的 Welch 功率谱、频段功率表、ERP 波形和断点恢复回放。也可以从「模型设置」连接自己的模型，让它读取示例结果并给出说明。

| 入口 | 数据 | 模型分析 |
| --- | --- | --- |
| GitHub Pages | 合成样本、预生成图谱和回放 | 连接模型后，模型调用只读示例工具，结果链接到所用图表和记录 |
| 本地工作台 | 自己的 BDF / EDF 或内置合成样本 | Python 引擎执行模型选择的工具，支持出错检查和断点续跑 |

### 旧版网页工作台

需要 Python 3.10+ 和 Node.js 22.15+。在项目根目录安装 Python 依赖、构建前端，然后启动本地工作台。

```powershell
python -m pip install -e ".[web]"
npm run build
python -m eeg_agent.web
```

Windows 用户安装依赖后，也可双击 `start-web.cmd`。终端显示 `Running on http://127.0.0.1:8765` 后，打开 [本地工作台](http://127.0.0.1:8765)。使用期间保持终端打开。浏览器提示连接被拒绝时，先启动本地服务并核对端口。

打开 `/classic` 后，页面先载入合成示例。可拖入自己的 BDF / EDF，从「任务模板」选择分析流程，查看交互图、执行步骤和耗时，并下载方法报告、CSV 或图表。该界面和 CLI 使用同一个 Python 执行器。记录和产物存放在 `runs/web`，可通过 `--port` 和 `--run-dir` 修改端口与运行目录。本地服务恢复后，之前未完成的分析可以从「执行记录」继续。模型任务如需重新登录服务商，请先重新填写 Key。

如需重建公开页，安装项目后运行 `npm run build:demo`。命令用分析引擎生成合成数据的结果、图表和报告，站点输出到 `dist/demo`。GitHub Actions 使用同一命令构建和发布。

### 旧版与公开演示的模型连接

频域和 ERP 可离线使用。模型分析支持自定义 OpenAI 兼容接口和 DeepSeek、百度千帆预设。

1. 打开「模型设置」，选择服务商或填写 **API 地址**。可输入 Base URL（例如 `https://api.example.com/v1`）或完整的 `/chat/completions` 地址。
2. 填写 **API Key** 并点击「读取模型」。如果服务未提供 `/models`，可直接填写 **模型 ID**。
3. 保存后选择「模型分析」，输入任务并运行。模型需支持工具调用。

网页直接连接模型服务，服务商需允许该网页来源的跨域请求。API Key 只在当前页面内存中使用，刷新后需重新填写。本地工作台支持无密钥的本机 HTTP 模型服务，例如 `http://127.0.0.1:11434/v1`。原始记录始终由本机 Python 处理。模型可以收到分析指令和工具所需的结构化结果。

### 主要任务

| 任务 | 输出与用途 | 网页入口 |
| --- | --- | --- |
| 记录检查 | 通道、采样率、时长和注释数量 | Agent |
| 信号预处理 | 选通道、裁剪、工频陷波、带通、重参考、重采样 | 频域入口可选通道和陷波，其他可由 Agent 组合 |
| 频域分析 | Welch 功率谱、指定频段的绝对或相对功率、功率表和柱状图 | 频域 / Agent |
| 波形和时频分析 | 指定通道的波形、STFT 时频图，或有电极位置时的地形图 | Agent |
| 事件相关电位 | 根据事件标签分段，做基线校正、条件平均和差异波 | ERP |
| 运行追踪 | 记录处理步骤、参数、产物和耗时，导出方法报告 | 所有分析模式 |

## 先跑一个故障恢复案例

在项目根目录使用 Python 3.10 或更新版本。演示自动生成合成 BDF，以预设模型响应驱动同一套 Agent 执行器，无需 API Key。

```powershell
python -m pip install -e .
python -m benchmarks.run --split holdout --task holdout-medium-15 --strategies react verified --output runs/agent-demo
```

该任务要求选通道、做 50 Hz 陷波、计算 Welch 功率谱并生成频段功率表和柱状图。评测在 Welch 文件发布后、产物索引提交前注入一次中断。

```text
holdout-medium-15 1 react interrupted
holdout-medium-15 1 verified PASS
```

打开 `runs/agent-demo/benchmark_report.md` 查看对照结果。`runs/agent-demo/executions/holdout-medium-15/1/verified/` 下的 `events.jsonl` 可依次看到 `fault`、`resume` 和 Welch 重新提交，`report.md` 链接到最终 CSV、PNG 和中间产物。

## 实现

```mermaid
flowchart TD
  A[自然语言与任务约束] --> B[DeepSeek 策略编排]
  B -->|Function Calling 或 JSON 计划| C[类型化工具执行器]
  C --> D[本地 EEG 分析]
  C -->|校验与提交| E[SQLite 检查点与产物索引]
  C -->|结构化错误反馈| B
  E -->|恢复会话与产物| C
```

| 模块 | 实现 |
| --- | --- |
| [Agent 编排](src/eeg_agent/model.py) | 对接 DeepSeek 和百度千帆的兼容接口，从 Pydantic 工具定义生成 Function Calling schema。支持 ReAct、Plan-and-Execute、带执行验证的 ReAct，以及可选的带出处参考条目和工具依赖图。 |
| [任务约束](src/eeg_agent/workflow.py) | 校验通道、频段、单位、禁用操作和输出。结束时沿产物依赖链核对必需的预处理。相对功率缺少分母或 ERP 缺少关键参数时，CLI 会先请求澄清。 |
| [执行与恢复](src/eeg_agent/engine.py) | 将助手消息、工具回执、参数和事件写入 SQLite。产物通过校验后发布，索引与提交事件在同一事务写入。恢复时校验 SHA-256 和依赖，复用完整产物并重做未提交步骤。 |
| [评测](benchmarks/run.py) | 用同一任务集对照固定流程、三种 Agent 策略及三个消融版本，自动评分任务完成、预期终止、注入故障恢复和静默错误。支持离线回放和在线实验。 |

## 评测证据

留出集包含 **54 道合成 EEG 任务**，按参考流程长度分为 3–4、5–7、8–10 步。7 种策略各运行一次，共 **378 次离线回放**。其中 48 道任务可完成，含 12 道故障注入任务，另有 6 道预期终止任务。

| 策略 | 可完成任务通过 | 故障恢复 | 静默错误 |
| --- | ---: | ---: | ---: |
| 固定参数参考流程 | 48/48 | 12/12 | 0/48 |
| ReAct | 39/48 | 3/12 | 3/42 |
| Plan-and-Execute | 36/48 | 0/12 | 3/39 |
| 带执行验证的 ReAct (`verified`) | **48/48** | **12/12** | **0/48** |
| 关闭产物验证 | 45/48 | 9/12 | 3/48 |
| 关闭断点恢复 | 42/48 | 6/12 | 0/42 |
| 关闭反馈重规划 | 42/48 | 6/12 | 0/42 |

所有策略均正确终止 6/6 道预期终止任务。静默错误指流程报告成功但自动评分失败，分母为该策略报告成功的次数。回放使用标注步骤及预设响应，数字衡量预设故障下的执行机制。在线模型效果、成本和检索收益仍待实验验证。[验收记录](results/ACCEPTANCE.md) · [留出集明细](results/benchmark-holdout/benchmark_report.md) · [逐次评分](results/benchmark-holdout/scores.jsonl)

```powershell
python -m benchmarks.run --split holdout --output runs/holdout-replay --strategies reference react plan verified no-validation no-checkpoint no-replanning
python -m unittest discover -s tests -v
```

## 分析自己的数据

### 自然语言

将对应密钥放在环境变量或 `.env` 文件中，替换示例文件路径。指令、必要的通道与采样率元数据、产物 ID 和工具回执随请求发送。原始 EEG、源文件路径和中间产物保存在本地。

```powershell
python -m eeg_agent ask fixtures/alpha256.bdf '仅用 Cz，计算 8–13 Hz 相对功率，以 1–45 Hz 为分母，画柱状图。' --provider deepseek --env-file .env --run-dir runs/ask-example
```

| `--provider` | 配置中的默认模型 | 密钥变量 |
| --- | --- | --- |
| `deepseek` | `deepseek-flash` | `DEEPSEEK_API_KEY` 或 `author_api_key` |
| `qianfan` | `deepseek-v4.1-flash` | `QIANFAN_API_KEY` 或 `baidu_api_key` |
| `qianfan-token-plan` | `deepseek-v4.1-flash` | `QIANFAN_API_KEY` 或 `baidu_api_key` |

可用 `--model`、`--base-url` 和 `--key-var` 覆盖配置，`--strategy` 选择 `react`、`plan` 或默认的 `verified`。`--knowledge references` 加入带出处的条目，`--knowledge graph` 同时加入工具依赖关系。复杂任务可传入 `--constraints task.json`，例如以下 ERP 约束。

```json
{
  "outputs": ["erp", "erp_waveform"],
  "required_processing": ["epoch"],
  "parameters": {
    "epoch": {
      "annotations": ["target", "standard"],
      "tmin": -0.2,
      "tmax": 0.5,
      "baseline": [-0.2, 0]
    },
    "erp": {"conditions": ["target", "standard"]}
  }
}
```

### 固定流程与手动恢复

以下命令生成示例文件，并运行频域分析和事件锁定分析。换用真实记录时，将 `synthetic marker` 改为文件里的精确注释标签。

```powershell
python -m eeg_agent synth fixtures/alpha256.bdf
python -m eeg_agent analyze fixtures/alpha256.bdf --run-dir runs/example
python -m eeg_agent erp fixtures/alpha256.bdf --condition 'synthetic marker' --window -0.2 0.5 --baseline -0.2 0 --channel Cz --run-dir runs/erp-example
python -m eeg_agent status runs/example
```

默认频域流程为导入、检查、50 Hz 陷波、Welch 功率谱、8–13 Hz 绝对功率和柱状图。绝对功率以 µV² 输出，相对功率输出 0–1 的比例。`--no-notch` 保留原频谱，`--channels Cz Oz` 选择通道，`--band 8 12` 修改频段。`erp` 支持一个条件平均或两个条件平均及按输入顺序的差异波，按记录边界和 `BAD` 注释剔除试次，输出分段 FIF、数值 NPZ 和波形 PNG。

![合成 BDF 的 8–13 Hz 绝对频段功率](results/demo/bandpower.png)

硬中断演示会在绘图发布后、索引提交前以退出码 86 停止。恢复时复用已经校验的 PSD 和功率表，重新绘图。输出目录已存在时，可用 `resume` 或选择新目录。在线任务恢复时可再次传入 `--env-file`。

```powershell
python -m eeg_agent analyze fixtures/alpha256.bdf --run-dir runs/interrupted --interrupt after_publish
python -m eeg_agent resume runs/interrupted
```

### 在线评测

先验证单题连通性。正式对照使用 `--split holdout --live --repeats N`，固定模型、知识配置、任务版本和调用预算。`tasks.jsonl` 记录任务与合成文件 SHA-256，`scores.jsonl` 和 `summary.json` 记录完成情况、时延和 token 用量。可用 `--cost-per-million CACHED UNCACHED OUTPUT` 配置费用统计，并在相同输出目录和配置下续跑。

```powershell
python -m benchmarks.run --split dev --limit 1 --live --strategies verified --provider deepseek --env-file .env --output runs/live-smoke
```

## 参考

ERP 工具和任务约束参考 CogEEGAgent 的事件锁定流程与分析契约。项目使用 MNE-Python 和 SciPy，并参考 EEGAgent 与 EEGAgentBench。 [CogEEGAgent 论文](https://arxiv.org/abs/2607.25045) · [CogEEGAgent 代码](https://github.com/dengzhe-hou/CogEEGAgent) · [EEGAgent](https://github.com/rebootingLine/EEGAgent) · [EEGAgentBench](https://github.com/528why/EEGAgentBenchmark) · [MNE-Python](https://mne.tools/) · [SciPy](https://docs.scipy.org/)

[实施计划](IMPLEMENTATION_PLAN.md) · [MIT 许可证](LICENSE)
