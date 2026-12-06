# Agent4EEG 真实数据评测

## 卒中康复科工作区验收

### 本地开发基准 v3

主评测使用三个本地卒中工作区、22 项临床场景和 4 项质控规则对照。每次执行从新的浏览器会话开始。任务清单冻结输入、医生指令、可用的患者选择、追问答复和独立预期。浏览器将清单 SHA-256 写入每个用例，评分时拒绝清单版本不匹配的证据。两个质控设置重复使用相同的原始文件。样本数按评测用例统计。

| 任务 | 用例数 | 核验对象 |
| --- | ---: | --- |
| T1 资料与日期 | 3 | 患者登记表、空日期查询、非法日期提示 |
| T2 质控 | 5 | 逐记录 QC、有效窗、规则对照；4 项专项按文件哈希与试次编号计算剔除窗 F1 |
| T3 个体指标与事件 | 4 | C3 Alpha 相对功率、C3/C4 PLV 和 LI 结果、ERP 的事件和基线以及低试次阻断 |
| T4 同日分析 | 2 | 同一或多个患者的文件集合、完整记录数、日期和 Word 模板 |
| T5 纵向随访 | 6 | 指定日期与日期区间、早于区间的基线、全部重复记录、登记配对及参考方式阻断 |
| T6 缺参与不可比 | 6 | 缺事件、缺对照或基线、访视歧义、缺日期时的具体反馈及执行状态 |

主分数先按题评分，再取各任务族的平均分，最后六族等权。一般题按临床终点是否完整计 0 或 1。四项质控专项以剔除窗为阳性，在请求范围、报告等终点成立时按 F1 计分，换错文件计 0。严格通过另要求全部审计项通过，包括计划工具、窗数与浏览器断言。缺题或产物损坏计 0 并列出原因。报告另列短、长流程的成绩，用例耗时包含浏览器操作、分析和下载。长流程标签覆盖跨记录整合、事件补参及成组的质控对照。

C3 Alpha 参考值由独立脚本对指定 BDF 校验哈希后读取，按已复核的保留窗进行 50 Hz 陷波、2 秒 Welch 和 8–13 Hz / 1–45 Hz 积分。比较容差为相对 1e-5、绝对 1e-8。PLV 等有界指标须落在方法定义的区间内，应产出指标的任务必须交付实际数值。下载的分析 Word 须包含对应运行编号。当前随访工作区缺少源参考登记，因此质控保留窗照常核验，统计有效配对应为 0 并写明原因。各题分别记录模型调用和规划是否实际采用，模型对比需固定清单、预算和临床设置。[EEGAgentBench 评测设计](https://arxiv.org/html/2609.31632v1#S4.SS1)

```powershell
$env:PYTHONPATH='src'
$d='<本地卒中评测工作区>'
$manifest=Join-Path $d 'stroke-reference-v3.json'
$evidence=Join-Path $d ('browser-evidence\stroke-' + (Get-Date -Format yyyyMMdd-HHmmss))
python -m benchmarks.stroke_suite $d $manifest
# 指向已启动的本地测试实例。Edge 和 Playwright 路径设置见 AGENTS.md。
node benchmarks/hospital_browser.mjs $manifest $evidence http://127.0.0.1:8780/
python -m benchmarks.stroke_review $manifest "$evidence\results.json" --output "$evidence\scores.json"
```

### 既有场景与历史复评

医院任务使用固定工作区、医生指令、预选患者、事件补充步骤和独立预期。同一套题适用于本地规则、离线模型和已配置的 API。每轮单独存放浏览器证据，保留模型版本、日期、工具与 QC 配置后再做模型间比较。借鉴 EEGAgentBench 的固定工具、按任务评分和轨迹复查，医院评分采用各任务族通过率的等权平均。[EEGAgentBench](https://arxiv.org/html/2609.31632v1)

| 医生任务 | 验收依据 |
| --- | --- |
| 资料盘点、单日查找 | 选中患者与下载的资料表一致，未登记基线、日期冲突或无记录时答复具体原因 |
| 单次 EEG 与预处理 | 逐记录核对实际执行的工具、跳过原因和质控结果。固定文件的专项用例另核对源哈希和保留窗数 |
| 单患者同日多份、跨日随访 | 核对记录数、采集日和报告类型，区分两个指定日期与连续日期区间 |
| 多患者同日横向、跨日纵向 | 核对患者集合、记录总数、登记配对人数、Word 表内有效人数。在已人工复核的质控对照中额外断言实际有效配对 |
| 事件分析与缺参 | ERP 缺事件进入指定追问。补充事件和基准窗后仍需满足最低试次，低于阈值应留下跳过原因 |

先用 `benchmarks/hospital_browser.mjs` 收集 UI 运行及下载的 Word，再用以下命令独立评分。每个证据文件旁须保留浏览器下载的各用例子目录。缺项按失败计，同一任务的多轮结果分别评分。

```powershell
$env:PYTHONPATH='src'
$d='<本地卒中评测工作区>'
python -m benchmarks.stroke_review "$d\browser-scenarios.json" "$d\browser-evidence\final-analysis\results.json" "$d\browser-evidence\final-scope\results.json"
python -m benchmarks.stroke_review "$d\qc-browser-scenarios.json" "$d\browser-evidence\qc-comparison\results.json"
```

这批题用于开发回归。验证跨患者泛化时应先按患者封存留出集，同一患者的全部日期和重复记录进入同一个集合。比较模型时使用相同输入、工具、确认步骤与计算预算，单列模型实际参与的任务。增加新患者批次前，由复核者先登记目标文件、日期、预期处理方式及可验证的分母。

这套基准从 `F:\EEG\Public Data` 读取现有文件，在 `runs/clinical-dataset-benchmark` 写入片段、用例结果和报告。实际处理由 EEG 工具执行。纯规则与本机模型使用同一套任务，以便比较自然语言选工具和执行确认。

## 数据与工作区

| 来源 | 使用方式 |
| --- | --- |
| PardoGarcia2026 | 工作区「评测 · 公开 EEG 波形」，同一公开受试者两个 120 秒 EDF 片段，六导联保留原数字样本和校准，事件按裁剪起点重对齐。依据公开 `scans.tsv`，两个访视相隔 118 天，作为 28 天窗排除案例。 |
| HS Stroke | 直接读取本地 ZIP 索引，确认 14 名受试者、278 次访视，并读一份 MAT 的形状确认试次与标注一一对应。 |
| Wang2026 | 局部数据已具备同一受试者的治疗前、治疗后和随访文件。基准通过 HDF5 核验连续 EEG 的通道和采样率。 |
| 合成日期数据 | 工作区「评测 · 日期边界」，两名虚拟患者、四份记录。两人同日基线，随访分别在首个 28 天范围最后一天和范围外第一天。 |

数据出处见 [PardoGarcia2026](https://www.nemar.org/dataset/nm000309) · [HS Stroke 数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13737117/) · [Wang2026 数据论文](https://www.nature.com/articles/s41597-026-07787-y)。

## 首次基线与改进顺序

两套基线各 20 项。Qwen3-8B 通过 15 项，纯规则通过 11 项，两套均识别出 3 项功能缺口。4 条自然语言改写在 Qwen3-8B 下均选中预期工具并停在待确认计划，纯规则在这 4 条均未生成预期计划。两套共同出现 2 项默认预处理下的结果缺失。单患者对话完成了参数追问、确认和报告导出，报告写出 ERP 被跳过的原因。

1. **预处理与人工复核。** 这组 EDF 的 6 个导联在默认规则下分别只保留 1 个和 2 个。先记录工频污染再陷波，建议增加残余工频检查、相同时间窗的原始与滤波后波形、伪迹标注和手工审核。敏感性分析仅在基准中关闭了陷波前的工频剔除规则，前访视 7 个窗可用并恢复了频谱、功能连接和侧化，后访视仍有 0 个有效窗。两次运行均应保留，供复验核对。[MNE 滤波说明](https://mne.tools/stable/auto_tutorials/preprocessing/30_filtering_resampling.html) · [ACNS 数字 EEG 记录与显示](https://pubmed.ncbi.nlm.nih.gov/28436799/)
2. **患者和采集日期。** 医院目录可用 `患者稳定编号_显示名/采集日期/记录`。姓名只作本地显示，患者归并用稳定编号。索引增加 `acq_date`、来源和核验状态，优先读登记表或经核验的采集头，BIDS 使用 `scans.tsv`。日期冲突展示待确认，查询范围进入计划快照。同日批量预期纳入两名患者，28 天窗口包含基线和第 27 天，排除第 28 天。真实公开病例的后访视须排除出该窗口。[BIDS 采集日期表](https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/data-summary-files.html)
3. **患者与批量报告。** 用结构化结果生成单次记录、按日批量和纵向三种草稿。报告包含有效时长、实际导联、伪迹排除、指标与单位、基线与比较、算法和配置来源。单个患者的多窗口与多访视只对应一人，展示描述性变化和可比性，组级推断另用足量的独立患者。质量不合格的访视保留原因、波形入口与待复核状态。
4. **MAT 适配。** HS 的原始分试次格式保留试次边界和标签，Wang 按 MATLAB v7.3/EEGLAB 读取采样率、通道和事件。完成后复跑 `hs-adapter` 与 `wang-adapter`，验证传给指标工具的不是拼接的伪连续信号。优化 Agent 路由时用同一批用例对照规则、8B 和后续版本，优先观察错选、缺参和越范围三类问题。

## 工频流程复跑

更新后的结果位于 `runs/clinical-qc-retest`。22 项中 18 项通过、3 项仍是功能缺口、1 项未达预期。公开 EDF 的治疗前记录恢复 ERP（6/6 个指定试次）、频段功率、功能连接和侧化（滑窗 7/30）。治疗后记录 6/6 个导联通过工频残余复核，仍因幅值伪迹保留 0/6 个 ERP 试次和 0/30 个滑窗，报告保留剔除原因。日期边界工作区四份记录全部产出 ERP、功能连接和侧化。

## 复跑

```powershell
$env:PYTHONPATH='src'
python -m benchmarks.clinical_datasets --endpoint http://127.0.0.1:8781/v1 --model qwen3-8b
python -m benchmarks.clinical_datasets --output runs/clinical-dataset-benchmark-rules
```

`--public-dir` 可指向同结构的公开数据目录。主环境的 `h5py` 用于 Wang 校验，缺少时该项显示 `SKIP`。`PASS` 表示符合预期，`FAIL` 表示观测结果偏离预期，`GAP` 表示检查确认当前入口缺少能力，`SKIP` 表示缺数据或读取依赖。命令在出现 `FAIL` 时退出码为 1，逐项结果仍写入 `benchmark-results.json` 和 `benchmark-report.md`。`notch-first-sensitivity` 是隔离的参数对照，仅用于评测。
