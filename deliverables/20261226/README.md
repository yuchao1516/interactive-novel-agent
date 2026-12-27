# 团队结题交付

《大模型原理与技术》08-Other · 幻境互动小说智能体。结题代码与实验固定在 [ae18d34](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd)。课程材料汇总见 [PR #115](https://github.com/CAI-testbooks/LLM-Course/pull/115)。

| 阅读顺序 | 材料 |
| --- | --- |
| 先读报告 | [正式 PDF](SX2616048-刘文惠-08-Other-InteractiveNovelAgent.pdf) · [Markdown 源文](report.md) · [Word 文档](团队结题报告-互动小说Agent.docx) |
| 看系统演示 | [Mock 实机录屏](demo/interactive-novel-demo.mp4) · [操作路线](../../docs/final-demo-20261226.md) · [图表与界面截图](figures/) · [录屏记录](demo/demo-evidence.json) |
| 查真实模型结果 | [自由台词配对](../../docs/grounded-dialogue-final-20261226.md) · [南航定向复测与逐轮文件](evaluation/nuaa-targeted-20261226/) · [角色评分材料及口径](evaluation/role-review/README.md) |
| 查微调材料 | [Notebook、数据和适配器](../../experiments/qlora_eileen/README.md) · [训练日志和 40 题对照](../../experiments/qlora_eileen/results/20261226/) |
| 本地复现 | [安装和启动](../../README.md#在-windows-上运行) · [离线验证](../../README.md#离线验证) · [实验与开发索引](../../docs/project-history.md) |

| 成员 | 主要贡献 |
| --- | --- |
| 陈煜超（SX2616021） | 完成项目原型、南航模型接入、关系状态实验与结题复测，整理完整报告、图表与实机录屏。[PR #1](https://github.com/yuchao1516/interactive-novel-agent/pull/1) · [PR #7](https://github.com/yuchao1516/interactive-novel-agent/pull/7) · [PR #14](https://github.com/yuchao1516/interactive-novel-agent/pull/14) |
| 刘文惠（SX2616048） | 实现艾琳支线、长期记忆与自由台词证据核验，完成延迟追问和知识边界对照、QLoRA 训练及课程报告整理。[PR #6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) · [PR #9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) · [PR #13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) |
| 张兴磊（SX2616022） | 设计星舰回归与剧情一致性测试，扩充到长期记忆、角色一致性、知识边界和时间线隔离，并完成南航模型对照。[PR #5](https://github.com/yuchao1516/interactive-novel-agent/pull/5) · [PR #8](https://github.com/yuchao1516/interactive-novel-agent/pull/8) · [PR #12](https://github.com/yuchao1516/interactive-novel-agent/pull/12) |

角色评分、实验边界及后续工作见[完整报告第 11、12 章](report.md)。开发和材料整理有 Codex 辅助。
