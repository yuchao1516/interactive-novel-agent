# 实验与开发索引

## 已合并的开发阶段

| 阶段 | 主要改动 | 记录 |
| --- | --- | --- |
| 原型与验收 | 三个原创世界、网页、存档、接口与复现 | [#1](https://github.com/yuchao1516/interactive-novel-agent/pull/1) · [#2](https://github.com/yuchao1516/interactive-novel-agent/pull/2) · [阶段交接](stage-handoff-20261202.md) |
| 小说记忆与独立测试 | 小说记忆评测、星舰移动回归、剧情一致性套件 | [#3](https://github.com/yuchao1516/interactive-novel-agent/pull/3) · [#4](https://github.com/yuchao1516/interactive-novel-agent/pull/4) · [#5](https://github.com/yuchao1516/interactive-novel-agent/pull/5) |
| 关系支线与真实模型 | 平行时间线、南航模型接入、长期记忆、阶段评测归档 | [#6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) · [#7](https://github.com/yuchao1516/interactive-novel-agent/pull/7) · [#8](https://github.com/yuchao1516/interactive-novel-agent/pull/8) · [#9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) · [#10](https://github.com/yuchao1516/interactive-novel-agent/pull/10) |
| 鲁棒性与结题 | 16 例鲁棒性、台词核验、QLoRA、完整报告与实机录屏 | [#12](https://github.com/yuchao1516/interactive-novel-agent/pull/12) · [#13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) · [#14](https://github.com/yuchao1516/interactive-novel-agent/pull/14) |

## 按实验查找

| 实验方向 | 方法和证据 |
| --- | --- |
| 基础评估与检索 | [指标定义](evaluation.md) · [小说记忆实验](lwh-contributions-and-report-20261202.md) |
| 剧情一致性与南航接口 | [独立剧情套件](story-consistency-zxl.md) · [真实模型基线](story-zxl-real-evaluation-20261216.md) · [模型接入与关系状态](nuaa-evaluation-20261216.md) |
| 角色长期记忆 | [支线设计](eileen-memory.md) · [14 题延迟追问](verification/eileen-memory-comparison/qwen-report.md) · [早期双 Agent 评分](verification/relationship-verified-recap-20261212/main-review.md) |
| 鲁棒性与自由台词 | [16 例鲁棒性套件](robustness-zxl.md) · [南航阶段评测](robustness-zxl-real-evaluation-20261221.md) · [qwen-plus 台词实验](grounded-dialogue-final-20261226.md) · [结题定向回归与原始记录](../deliverables/20261226/evaluation/nuaa-targeted-20261226/summary.json) |
| QLoRA | [Notebook、数据和复现](../experiments/qlora_eileen/README.md) · [40 题结果及退步案例](../experiments/qlora_eileen/results/20261226/report.md) |
| 张兴磊结题后补充 | [12 月 16 日 650／2048 基线、12 月 21 日真实对照、AI 辅助单评及离线核验](verification/zxl-final-evidence-20261228/README.md) · [课程材料交接](verification/zxl-final-evidence-20261228/handoff.md) |

交接和阶段报告见[团队周交接](week-20261221.md)、[陈煜超](sx2616021-陈煜超-08-Other-InteractiveNovelAgent.md)、[刘文惠阶段汇总](SX2616048-刘文惠-08-Other-InteractiveNovelAgent.md)、[刘文惠早期进度](team-progress-lwh-20261202.md)、[张兴磊阶段进度](team-progress-zxl-20261209.md)。正式结题文件见[团队交付目录](../deliverables/20261226/README.md)。

## 基准命令

按[仓库首页](../README.md)创建环境。在项目根目录执行命令，远程实验需配置模型服务并消耗 API 额度。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -X utf8 evaluate.py --backend mock --methods M0 M1 M2 M3 M4 M5 no-long no-isolation no-state no-feedback keyword --repeats 2
.\.venv\Scripts\python.exe -X utf8 scripts/plot_results.py
```

正式实验先对一类小样本确认接口和预算，再运行完整对比。

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluate.py --backend remote --methods M0 M2 M4 M5 --filter early-signal --limit 3
.\.venv\Scripts\python.exe -X utf8 evaluate.py --backend remote --methods M0 M2 M4 M5 --repeats 3
```

`evaluate.py` 在远程模式默认使用 BGE，在 Mock 模式默认使用字符 n-gram。每次运行把配置、原始结果、错误记录和汇总保存到 `experiments/results/` 的独立目录。绘图脚本默认读取最新汇总，也可在命令末尾传入指定运行目录。
