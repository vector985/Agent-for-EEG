# Agent4EEG 真实数据评测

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
