# Agent4EEG 本地科研工作台

## 启动

开发机准备 Python 依赖和前端资源。

```powershell
python -m pip install -e ".[web]"
npm run build
```

在 Windows 双击 `start-offline.cmd`，或在项目根目录运行以下命令。便携启动器默认加载 Qwen3.5-2B Q4_K_M。本机通过 `runs/offline-models/preferred-model.txt` 选择已实测的 Qwen3-8B。默认启动先试 Vulkan，有 2B 权重时可回退到 2B CPU。缺少模型文件时仍可用本地规则和 EEG 分析。离线设置无需填 Key。

```powershell
.\start-offline.cmd
.\start-offline.cmd --size 8 --device Vulkan1
.\start-offline.cmd --size 2
.\start-offline.cmd --cpu --threads 4 --model-port 8783
```

便携推理包默认位于 `runs/offline-models`。部署到隔离主机时，先在联网的准备机安装依赖、构建前端并准备同版本的 `runtime`（llama.cpp Windows x64 Vulkan）、`runtime-cpu`（llama.cpp Windows x64 CPU）及 `models/Qwen3.5-2B-Q4_K_M.gguf`。连同 Python 运行环境和前端产物一并通过院内允许的方式迁移。启动器也接受 `--bundle` 指定推理包目录。Vulkan 设备可用 `llama-server.exe --list-devices` 查询并用 `--device` 指定。

打开 [本地工作台](http://127.0.0.1:8765/)。Qwen3-8B 是日常开发模型。设有本地 OpenAI 兼容服务的环境，可直接运行 `python -m eeg_agent.web --offline --planner-url http://127.0.0.1:8781/v1 --planner-model qwen3-8b`。开发环境也可通过 `start-web.cmd` 启动，在设置中填写兼容 API 地址、模型和 Key。病例文件、原始对话、计算与实际结果留在本机，仅已抽取的任务意图或措辞占位符进入接口请求。
默认数据目录为 `D:\AAResearch\Stroke`，临床运行产物位于所选工作区的 `EEGAGENT/runs/<run-id>`。旧运行仍可从原会话和原输出目录读取。分析参数在「设置 → 本对话分析」编辑，旧版工作台位于 `/classic`，命令行和基准评测仍可独立运行。

## 对话分析

绑定工作区后，从聊天右上角的「患者」进入患者栏。名单可按姓名或编号搜索。点患者姓名查看下方的采集日期、访视、条件和记录格式。勾选一位或多位患者再点「加入对话」，输入框上方会显示对话的患者范围。患者栏内的「选择记录」可进一步限定记录。输入框上方的「清除」恢复工作区范围。

1. 「选择患者 P001」直接选中该编号在当前工作区的记录。盘点、访视覆盖、采集信息及已有质控和报告可以直接查阅。新对话的「数据范围」也可按记录调整纳入范围。
2. 「患者随访复核」支持单患者和多患者。未指定指标时，可比较频段功率、功能连接和侧化。「相比入院」使用登记的入院基线。「近一个月」按北京时间最近 30 个日历日（含当天）限制随访采集日，允许使用更早的基线。对照缺失、记录日期不足或同次访视有多份记录时，会列明需核对的资料。功能恢复需结合临床随访及功能量表复核。[NICE 卒中康复评估建议](https://www.nice.org.uk/guidance/ng236/chapter/Recommendations#assessment-and-planning)
3. 用「计算」明确要求运行时，范围唯一、参数齐全的连续或静息 PSD 可直接执行。批量、多指标、事件对齐、统计、参数调整、模型推断或缺参的分析走计划表。确认后逐份加载波形、运行分析并核对结果。进入队列后，读取前还会检查确认时的文件版本。
4. 从结果消息打开右侧图表、质控、报告或轨迹。也可直接说「能给我看看刚才那份报告吗」打开本对话最近完成的报告。结果先汇报可用内容，再列出缺失指标或待复核条件。采集日期仍需由操作者选择正确记录后再发起分析。

发送后，用户消息立即进入对话记录。读取范围、模型调用、前置条件检查及计算按实际发生顺序显示在 Agent 一侧。问候、身份、连接测试、日期和时间等简单问答直接回复。旧对话显示时也将已有步骤归到对应的 Agent 回复。`POST /api/clinical/conversations/<id>/messages?stream=1` 使用 NDJSON 返回阶段和最终状态。浏览器用消息编号识别已完成的请求。普通 JSON 请求继续供脚本调用。

右侧「质控」中的波形对照可选导联和起始秒数。原始与处理后波形共用振幅和时间尺度，阴影表示剔除窗。点击试次明细中的时间，可跳到对应波形。预览按峰值范围压缩，供定位与对照，指标计算使用原采样数据。旧报告可通过重新运行生成波形预览。

同一对话会保留当前工作区、病例、配置、待确认计划和上次结果引用。关闭网页或重启工作台后，重新打开这段对话仍可补参数、查看已有结果，或用「按刚才的配置再跑一次」生成待确认计划。每次运行使用已确认的计划快照，历史结果可从原消息打开。默认对话历史与结构化状态保存在 `runs/web/clinical/conversations/<id>/conversation.json`。

## 工作区与文件边界

新对话从未绑定状态开始，日期、算式和基本概念仍可直接询问。通过输入框下方的工作区入口绑定目录后，本对话的目录查询、病例选择、规划和分析均以该目录为范围。「数据范围」在其内部筛选记录。目录列表预设卒中工作区和合成演示，若存在 `F:\EEG\Public Data` 也提供公开 EEG 目录。切换工作区会重置当前记录范围、参数、待确认操作和上次结果引用，历史结果仍可从原消息手动查阅。

- 首次添加或绑定时创建 `EEGAGENT`。临床报告、图表、波形预览、运行状态和快照写入 `EEGAGENT/runs/<run-id>`。「数据范围」选中记录后可复制到 `EEGAGENT/copies/<batch-id>`，随记录复制 BrainVision 依赖与事件表，保留相对路径。
- 原始记录和元数据按只读方式打开。扫描跳过 `EEGAGENT` 内的报告与副本。工作区的写入边界由后端文件操作实施，系统 ACL 维持原样。应用的会话、目录登记和模型设置存放在独立运行目录。

## 病例目录与映射

目录扫描支持 BDF、EDF 和 BrainVision。BrainVision 以 `.vhdr` 为索引入口，按文件头引用读取同目录的 `.eeg` 和 `.vmrk`。以录入时的研究编号浏览记录，读取过程不复制源文件。卒中目录包含三份治疗前的 BDF，均为 256 Hz、16 通道。用合成演示可验证两次访视与两个独立组的工作流。

姓名优先读取 `clinical_manifest.json` 或 `participants.tsv` 的 `patient_name`，也识别 `编号_姓名` 文件夹，以及工作区直属的 `姓名/年-月-日/记录` 布局。无姓名时显示已识别的患者编号。同名患者按编号或各自目录关联。患者卡片从 `acq_date` 或合法日期目录读取采集日，缺失时显示「日期未登记」。姓名只用于本地患者栏和对话范围提示。

支持 BIDS 的 `sub-*/ses-*` 命名及同名 `*_events.tsv`，支持根目录 `participants.tsv` 的 `participant_id, group` 列，以及 BIDS EEG JSON 的 `EEGReference`。当前数据的 `编号 + before/after` 约定用于识别受试者和访视，不能提供分组、条件语义和患侧。规范事件表接受 `onset`（秒）或 `sample`，以及 `trial_type`（也可用 `label`）、可选 `duration` 和 `condition`。

为非 BIDS 数据添加经确认的映射时，可在数据目录放置 `clinical_manifest.json` 并在页面刷新目录。路径必须是数据目录内的相对路径，以下是格式示例：

```json
{
  "recordings": [
    {
      "path": "raw/sub-S01_pre.bdf",
      "subject_id": "S01",
      "patient_name": "样例患者",
      "acq_date": "2026-11-01",
      "visit_role": "admission",
      "session_id": "pre",
      "condition": "motor_imagery",
      "group": "cohort-A",
      "reference": "设备登记参考",
      "side": "left",
      "events_file": "metadata/sub-S01_pre_events.tsv",
      "event_roles": {
        "stimulus_onset": ["left-imagery", "right-imagery"],
        "movement_end": ["trial-end"]
      }
    }
  ],
  "group_tables": [
    {
      "path": "metadata/groups.tsv",
      "subject_column": "subject_id",
      "group_column": "group"
    }
  ]
}
```

显式分组表接受 CSV、TSV、XLSX（活动工作表），按映射中登记的 `subject_id` 等值关联。映射表或记录间的分组冲突会提示复核。事件角色也支持 `button_response` 和 `bci_last_detection`。同一采样点和标签的伴随表事件覆盖内嵌事件，以保留明确的条件标注。没有审核通过的映射时，统计只使用已确认的可用字段。

## 工具与分析契约

| 模块 | 主要文件 | 输入与产物 |
| --- | --- | --- |
| 接入与标准化 | `ingest.py` | BDF、EDF 和 BrainVision 适配到 Canonical EEG，内部信号为 µV，保留采样率、参考信息、通道、事件和试验元数据。 |
| 协议与切窗 | `protocol.py` | 通过 `ProtocolConfig` 支持事件对齐、事件起止区间、连续滑窗和无事件静息分段。边界使用整数采样点，基准与分析窗单独记录。 |
| 预处理与质控 | `qc.py` | 先量化和标记工频污染，陷波后复核残余工频。启用阈值时依据实际测得的残余值判断工频坏道。随后执行配置的带通、插值和重参考。平直道、非有限值、坏段与 EEG/EOG 峰峰值分别记录，保留率按分析区间并集计算。 |
| 声明式指标 | `features.py` | Welch PSD、相对频段功率、ERP、STFT/Morlet ERD/ERS、Coherence/PLV/wPLI、BSI/LI。 |
| 统计与报告 | `statistics.py`、`pipeline.py` | 每名受试者在每个水平只贡献一个观测。支持配对条件、配对访视、独立组 Welch 比较，输出分母、排除、效应量、95% CI、受试者点图及复现配置。 |

`GET /api/clinical/contracts` 可查看每个工具的 JSON Schema、依赖和产物。「轨迹」逐步展示实际参数、有效试次数和跳过原因。对话首页会在计划确认前列出缺项，并在适用时提供切换至频段功率的操作。「设置 → 本对话分析」包含切窗、质控、指标、统计、替代分析与配置 JSON。保存用于后续计划，已完成的报告仍可从对话打开。

- Welch 相对功率的固定分母是 1–45 Hz。ERP 按事件条件汇总基线校正波形，峰值搜索限制在配置分析窗。
- ERD/ERS 以试次功率的平均相对基准归一化，负值表示 ERD，正值表示 ERS。仅用时频核完整落在对应基准窗或分析窗的时间点。
- 功能连接使用不重叠区块，逐频点估计后取频带均值。BSI 是无符号不对称性，LI 用左减右。患侧未登记时，保留解剖左右方向。
- 统计先限定同一指标、频段、可比较通道和切窗协议，再按受试者与比较水平聚合。配对使用 Cohen’s dz，独立组使用 Hedges’ g。均值差用 t 分布区间，效应量用受试者重抽样区间。多频段计划同时报告原始与 Holm 校正 p 值；置信区间为各频段的边际区间。
- 样本不足时给出有效分母、排除原因和可用的描述性结果。先核对事件字典、患侧映射、参考方式及质控阈值，再解释研究结果。

## 路由与复现

对话页的「设置」可填写模型地址和模型 ID。离线模式只允许回环地址，设置写入 `clinical/planner-offline.json`。用启动器指定了权重时，重启后按本次启动端口与模型 ID 连接。标准 `start-web.cmd` 仍可在开发机调试 OpenAI 兼容接口，使用独立的 `clinical/planner.json` 保存设置。

离线模式下，明确的指标和参数直接由本地规则解析。语义改写交给模型，模型只能在本地提取的意图支持范围内建议一个工具，模型建议形成的计划需要确认。回答目录、访视、质控和结果追问时，模型接收字段名并组织措辞，本机校验后填入实际值。对话原文、病例和访视标识、事件标记、波形、质控、统计及报告均由本机处理。模型关闭或连接失败时，工作台可继续显示结构化事实并执行明确的分析指令。显式事件标签、基准窗 `[-0.5, 0]`、分析窗 `[0, 2]`、频段和受试者编号均可在对话中提交。

应用从会话状态读取当前指令需要的字段，模型仍只收到固定的意图词条或字段占位符。离线推理请求启用 llama.cpp 的 `cache_prompt`，在模型进程内复用相同的提示前缀。模型进程重启后缓存会重新建立，会话状态可从本地文件恢复。[llama.cpp 服务端文档](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/README.md)

输入框下方显示本轮输入和输出 token、模型生成速度、KV 命中的输入 token，以及该会话累计用量。累计值以服务返回的用量为准。仅使用本地规则时会标记「本轮未调用模型」，接口缺少用量或耗时字段时按实际可用字段显示。生成速度以服务报告的生成时间为准。

每次分析生成 `report.md`、`pipeline-config.json`、`qc-rules.json`、`trace.json` 和 `results.json`。配置记录实际协议、库版本和 EEG/事件文件哈希，运行日志保留检测依据以及受试者级纳入分母。网页可导入上一批质控规则或整套 JSON 配置后重新运行。

## 验证

```powershell
npm test
python -m unittest discover -s tests -v
python -m benchmarks.dialogue --repeat 2 --public-dir "F:\EEG\Public Data"
```

医院离线版的本机结果与复现命令见 [离线评测](OFFLINE_EVALUATION.md)。

测试覆盖四种切窗、QC 理由、STFT 和 Morlet、功能连接算法、三种受试者级统计、跨频段修正、事件缺参替代和 Flask 执行入口。对话测试覆盖缺参补齐、计划确认、配置继承和结果关联。真实记录验收覆盖谱功率、功能连接、侧化和原生事件读取。真实访视配对与组间比较仍需对应记录与经核验的映射。

「技能」面板声明能力所需输入、时间和空间粒度。日常问答和脑电概念直接回答，记录感知读取文件头和标注，时段探索可将「第 5 到 6 分钟」转换成记录内的秒数。质控对超过峰峰值阈值的分析窗，在对应导联定位峰峰值最大的约 1 秒片段，保留原排除依据。技术质控细查使用合成伪迹测试，独立于疾病检测。

对话评测参考 EEGAgent 的分技能和时间定位、BFCL 的无关工具回避、τ-bench 的多轮最终状态及重复成功率。它检查实际计划参数、权限、执行结果与状态变化。定位任务使用已知导联及区间，验证同导联且时间交并比大于 0.7。默认评测使用本地规则，`--live-model` 开启百度模型参与受支持的对话任务。[EEGAgent](https://arxiv.org/abs/2511.09947) · [BFCL V3](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) · [τ-bench](https://arxiv.org/abs/2406.12045) · [EEGAgentBench](https://arxiv.org/abs/2609.31632)
