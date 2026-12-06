# Agent4EEG 工程说明

## 项目定位与交付边界

Agent4EEG 是面向康复科医生和脑电科研人员的本地工作台。医生可从同一入口盘点工作区、核对患者或访视、检查信号质量、查看多维 EEG 指标并生成待复核报告。科研人员可按明确的纳入条件比较多个受试者。首页从新对话开始，保持对话可用，图表、质控、报告和轨迹按需在右侧展开。

当前工程交付范围是本地调试和离线验收。`/` 是临床对话入口，患者和记录在同一入口管理，分析参数在本对话设置中编辑。`/classic` 和命令行保留原有研究及演示用途。临床工作台和旧版有各自的执行与持久化实现。旧版 SQLite 检查点恢复的说明适用于旧版网页与 CLI。临床工作台通过记录和计划快照保留执行依据，必要时按快照重新执行。

## 设计思想

1. **按医生的工作目标组织交互。** 每段对话绑定一个工作区，目录查询和分析都从服务端保存的绑定取范围。新对话等待用户指定目录。同一对话可以查询目录、切换患者或提出科研问题，并沿用已选范围、已明确的参数和结果引用。切换工作区时清理当前范围、配置、计划和上次结果引用。答复先给可以采取的下一步或可用结果，再给有效分母、待复核项及其证据。单个患者的访视变化以描述性结果呈现，由医生结合随访资料复核。[FDA 临床决策支持可独立复核原则](https://www.fda.gov/medical-devices/digital-health-center-excellence/step-6-software-function-intended-provide-clinical-decision-support)
2. **按操作和风险决定是否列计划。** 问候、日期、术语、目录盘点、范围切换和已有结果查询直接处理。记录唯一、参数齐全、用户明确要求时，单份连续或静息频段功率可以直接执行。多记录、多指标、事件分析、统计、参数变更及模型推断形成的分析走计划确认。遇到歧义先追问，明确缺项和可用选项。确认后逐条读取波形和分析，每步标记核对结果，实际读取前重查冻结的输入文件版本。[EEGAgent 的分技能设计](https://arxiv.org/abs/2511.09947) · [BFCL V3 的无关工具与多轮用例](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) · [τ-bench 的最终状态与重复成功率](https://arxiv.org/abs/2406.12045)
3. **小模型理解意图，本地工具计算。** 开发机主用 Qwen3-8B Q4_K_M，经本机对照选择，GPU 使用 llama.cpp Vulkan。弱设备保留 Qwen3.5-2B CPU 路径，模型不可用时仍可查阅本地事实和执行明确的指令。`--offline` 只允许回环模型地址。临床工作台可选的开发 API 只接收抽取后的任务意图或用于答复的字段占位符。病例文件、原始对话、身份和访视标识、波形、实际指标及报告由本机保管。模型建议须经过同一套前置条件校验。[离线模型对照](OFFLINE_EVALUATION.md) · [Qwen3-8B 官方 GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) · [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
4. **适配器隔离数据差异，工具契约明确边界。** BDF、EDF 和 BrainVision 适配到 Canonical EEG，保留采样率、µV 单位、导联、参考、事件及来源。患者、访视、分组和事件语义使用经过核验的登记或映射。各工具声明结构化输入、前置条件和产物。静息记录如缺事件和基准窗，记录 ERD/ERS 跳过原因，按契约提供频段功率、连接或侧化选项，并保留替代指标各自的含义。[工作台工具契约与目录映射](CLINICAL_WORKBENCH.md#工具与分析契约) · [BIDS 扫描日期表](https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/data-summary-files.html)
5. **质控依据必须能回到波形。** 先量化并标记原始工频污染，陷波后量化残余噪声，再按规则决定是否标记坏道。工频、异常幅值、坏段和缺失导联分别记录。质控面板用同一时间和振幅尺度对照原始与处理后的波形，标记被剔除的区间。预览压缩用于定位，计算使用原采样数据。保留率低或窗不足时说明缺项，调整参数要保留原结果和变更依据。[MNE-Python 滤波说明](https://mne.tools/stable/auto_tutorials/preprocessing/30_filtering_resampling.html) · [临床数据评测](CLINICAL_BENCHMARK.md)
6. **统计独立单元是受试者。** 先对可比较的记录、导联、指标和协议做核对，再按受试者与比较水平聚合。支持被试内条件、前后访视配对及独立组比较。报告写明分母、纳入与排除、比较方向、效应量及 95% CI。单患者复核和样本不足用描述性结果，保留不能比较的原因。每次运行记录实际配置、输入哈希、库版本和轨迹，可按产物回查。[统计契约与复现产物](CLINICAL_WORKBENCH.md#工具与分析契约)
7. **应用记忆与推理缓存各有用途。** 结构化会话文件保存工作区、选择、参数、计划和结果引用，重启后可恢复。调用模型时读取本轮所需的意图或占位符，保持提示前缀稳定。离线模型使用 llama.cpp 的内存 KV 缓存复用公共前缀，重启模型后按请求重新建立。用量、缓存命中和生成速度以实际服务响应为准，累计用量随会话保存。[llama.cpp 服务端文档](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/README.md)
8. **固定写入边界，分开输入和产物。** 真实工作区打开原始文件和伴随表时使用读取路径。报告、运行状态和副本只写入该根目录下的 `EEGAGENT/runs` 与 `EEGAGENT/copies`。输入索引跳过 `EEGAGENT`，受管目录和产物路径拒绝链接或目录联接重定向。会话与模型设置保存在独立的应用运行目录。此边界由应用的文件操作实现，保留操作系统原有 ACL。[工作台文件布局](CLINICAL_WORKBENCH.md#工作区与文件边界)
9. **把执行过程按事件流给界面。** 浏览器立即显示已提交的消息，后端以 NDJSON 发送实际路由、读取、模型调用和规划事件。分析执行复用工具轨迹，在对话正文显示阶段和审查结果。回复落盘后，同一会话里的相同消息编号重放已保存的结果。[工作台对话流程](CLINICAL_WORKBENCH.md#对话分析)
10. **先看患者，再进入分析。** 患者栏按登记编号或本地目录归并记录，支持先查看采集详情，再把一位或多位患者加入对话。患者范围由服务端存入会话，目录和分析中的「全部」受该范围约束。姓名属于本地展示字段，模型仍只接收允许的意图或占位符。[患者栏与目录约定](CLINICAL_WORKBENCH.md#病例目录与映射)

## 代码入口与模块

原始导联幅值与平直度使用 EEGAgentBenchmark 的噪声工具算法，选定导联的 ERP 均方根波形使用 CogEEGAgent 的计算方法。前者对输入的 µV 信号做描述性测量，后者只处理已通过现有试次和基准窗检查的 ERP。固定上游版本、改动和附带许可证见 [第三方来源](src/eeg_agent/third_party_licenses/SOURCES.txt)。

| 范围 | 入口 | 责任 |
| --- | --- | --- |
| 对话、计划与工作区 | `src/eeg_agent/clinical/` 下的 `api.py`、`conversations.py`、`skills.py`、`model_planner.py`、`model_usage.py`、`workflow.py`、`planning.py`、`workspaces.py` | 意图提取、事件流、记录范围、写入边界、快照、逐项审查与模型用量 |
| 数据接入 | `ingest.py`、`contracts.py` | 文件适配与 Canonical EEG、参数 Schema、输入契约 |
| 患者导航 | `patients.py`、`conversations.py` | 本地姓名与采集记录归并、会话患者范围 |
| 协议切窗 | `protocol.py` | 事件对齐、起止事件区间、连续滑窗与静息分段 |
| 预处理和质控 | `qc.py`、`waveform.py` | 滤波、参考、坏道和伪迹规则、原始及处理后波形对照 |
| 指标计算 | `features.py` | PSD、ERP、时频 ERD/ERS、Coherence/PLV/wPLI、BSI/LI |
| 统计、执行与报告 | `statistics.py`、`pipeline.py` | 受试者级聚合、分步执行与核查、配置快照、结果和报告 |
| Word 模板与资料盘点 | `report_profiles.py`、`word_report.py`、`conversations.py` | 从患者、日期和统计设计确定候选模板；本地结构化渲染和资料统计下载 |
| 页面 | `web/clinical-chat.ts`、`web/analysis-settings.ts`、`web/clinical.ts`、`src/eeg_agent/web_assets/` | 对话、分析设置与按需打开的结果侧栏 |
| 评测 | `benchmarks/dialogue.py`、`benchmarks/offline_models.py`、`benchmarks/clinical_datasets.py` | 多轮任务与权限、模型对照、公开和合成 EEG 端到端评测 |

表中未带完整路径的 Python 文件均位于 `src/eeg_agent/clinical/`。工具 Schema 可通过 `GET /api/clinical/contracts` 查看。临床运行写入工作区的 `EEGAGENT/runs/<run-id>`，保存 `pipeline-config.json`、`qc-rules.json`、`trace.json`、`results.json` 和 `report.md`。旧版的 `src/eeg_agent/engine.py` 与 `benchmarks/run.py` 用于验证工具调用和故障恢复。

## 开发与验收

医院端基准 v3 使用 `benchmarks.stroke_suite` 冻结本地任务清单，`hospital_browser.mjs` 采集真实交互，`benchmarks.stroke_review` 输出分任务、分流程及逐题结果。复跑保留独立证据目录。临床测试工作流使用合成工作区运行 Python、Web 和浏览器验收。[卒中工作区评测](CLINICAL_BENCHMARK.md#本地开发基准-v3)

卒中医院任务的浏览器证据用 `benchmarks.stroke_review` 评分。新场景先固定预期，再核对实际记录、执行或跳过的工具、配对分母及下载的 Word。采用 EEGAgentBench 的分任务评测思路，按本院数据和业务设置任务。分析计划采用已登记的工具契约，指标、分母与报告证据由本地程序校验。[医院验收](CLINICAL_BENCHMARK.md#卒中康复科工作区验收) · [CogEEGAgent](https://arxiv.org/html/2607.25045v1)

Windows 开发环境使用 Python 3.10+、Node.js 22.15+。在项目根目录运行以下命令。GPU 设备由本机实际枚举结果确定，`Vulkan1` 已用于当前开发机。应用默认端口为 8765，模型默认端口为 8781。

```powershell
python -m pip install -e ".[web]"
npm run build
.\start-offline.cmd --size 8 --device Vulkan1
```

修改后根据受影响路径执行验证。对话套件覆盖缺参、范围继承、权限、运行及结果追问。临床数据套件保留逐项证据，区分结果偏离预期、功能缺口和环境缺失。要比较模型、预处理或数据适配变更时，给新一轮指定独立输出目录，并记录参考基线与配置。前端与 Python 测试可独立运行。

```powershell
npm test
python -m unittest discover -s tests -v
python -m benchmarks.dialogue --local-endpoint http://127.0.0.1:8781/v1 --model qwen3-8b --repeat 2
python -m benchmarks.clinical_datasets --endpoint http://127.0.0.1:8781/v1 --model qwen3-8b --output runs/clinical-dataset-regression
```

- 改路由或文件边界时，覆盖直接任务、缺参追问、计划确认、原始记录逐字节核对、越范围阻断和多轮状态。验收工作区时，用两个目录检查会话级目录接口、工作区切换和上下文恢复。对话评分以实际工具、参数和最终状态为准。
- 改数据、质控或指标时，核对输入来源、单位、分母、逐项排除和产物。用无有效窗、通道配对缺失、样本不足等情形复查降级路径。
- 改页面时，验证对话仍可在图表、质控、报告和轨迹侧栏展开时继续使用。保持仿宋与 Times New Roman、克制字号及临床科研排版。
- 用 [浏览器工作流评测](benchmarks/doctor_ui.mjs) 验证页面、消息与执行状态。先在 8780 启动使用独立运行目录的本地实例，再运行 `node benchmarks/doctor_ui.mjs http://127.0.0.1:8780/`。套件只绑定合成工作区。使用已安装的 Playwright，也可通过 `AGENT4EEG_PLAYWRIGHT_PATH` 指向本机包并通过 `AGENT4EEG_BROWSER_PATH` 指定浏览器。
- 报告、测试日志与工程文档使用测试编号、公开或合成样本。API Key、原始患者记录和可识别的患者产物留在本地受控目录。
- 每次完成有实质变更的工作后更新日志，记录日期、变更、验证命令与结果、产物位置及剩余事项。使用实测状态交接，并标明沿用的历史基线。[每日工作](WORKLOG.md)

## 相关文档

- 启动、配置、工作区和分析契约见 [工作台手册](CLINICAL_WORKBENCH.md)。
- 模型选型、性能和降级验证见 [离线模型评测](OFFLINE_EVALUATION.md)。
- 数据来源、用例与复跑见 [临床数据评测](CLINICAL_BENCHMARK.md)。
