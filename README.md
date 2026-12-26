# 幻境 · 交互式小说智能体

《大模型原理与技术》08-Other 课程项目。选择迷雾古堡、星舰危机或江湖秘闻，扮演两位主角之一，用自然语言或推荐行动调查线索。系统结合角色可见性过滤、分层记忆和剧情状态校验，记录重要行动及其来源。

## 在 Windows 上运行

使用 Python 3.11，在项目目录打开 PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 app.py --backend mock
```

访问 <http://127.0.0.1:8000>。选择「迷雾古堡」和「沈砚」后，依次前往钟楼、搜查钟楼、返回大厅、解锁并进入档案室、搜查档案室，再回大厅提交证据和封存副本。可以提前尝试直接进入档案室，或在拿到钥匙后输入「回忆一下钥匙的线索」。展开「记忆与一致性」可查看检索来源、分数和校验提示。

每轮自动记录进度。「保存」可覆盖所选的三个独立存档位之一，「读取」恢复当时的剧情状态、记忆和历史。站点通过同一浏览器的 Cookie 识别进度。SQLite 文件默认保存在 `runtime/story.sqlite3`，可用 `--database <路径>` 指定其他位置。

《迷雾古堡》新局可以开启「艾琳的见证约定」。分别体验遵守与打破约定，然后让艾琳回顾，并点击对白下方的证据链接。通过「平行时间线」可从约定刚成立的回合分叉和切换。支线存档读取会从存档点打开一条回放线。见[设计、演示路线和对照评测](docs/relationship-timelines.md)。

## 配置真实模型

校勘支线「缺失的一行」的玩法、记忆策略及 16 条离线对照见[艾琳的长期记忆](docs/eileen-memory.md)。[真实模型实验](docs/verification/eileen-memory-comparison/qwen-report.md)记录了 14 个延迟追问的对照、失败案例与优化前后用量。

自由台词的证据约束、K01／T02 真实模型对照及误拒分析见[实验报告](docs/grounded-dialogue-final-20261226.md)。远程语义核验为实验功能，需设置环境变量 `NOVEL_SEMANTIC_REVIEW=1`，默认采用逐字核验。

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt
```

用编辑器在本地 `.env` 设置 `NOVEL_BASE_URL`、`NOVEL_API_KEY` 和 `NOVEL_MODEL`。示例使用 Qwen 的 OpenAI 兼容接口。具体区域地址和模型能力以服务文档为准。 [阿里云百炼接口文档](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/qwen-api-via-openai-chat-completions)

```powershell
.\.venv\Scripts\python.exe -X utf8 app.py --backend remote --embedding bge
```

首次使用 BGE 会在 `runtime/hf-cache` 下载权重，后续复用模型缓存。若只需检查模型 API，使用 `--embedding char` 跳过权重下载。若接口不支持 `response_format`，配置 `NOVEL_JSON_MODE=0`，客户端仍校验响应 JSON。自备的本地 OpenAI 兼容服务也用 `remote`，只有环回地址可以配置 `NOVEL_ALLOW_NO_KEY=1`。 [BGE 中文模型说明](https://huggingface.co/BAAI/bge-small-zh-v1.5)

本地演示由 Waitress 提供服务。需要独立部署时，用 `--host 0.0.0.0 --port 8000` 监听部署环境的网络，给 `--database` 配置持久目录。通过 HTTPS 反向代理访问时，加上 `--secure-cookie`。调用付费模型的服务应在私有网络中演示，或由部署环境限制访问。

## 结题材料

[团队结题交付目录](deliverables/20261226/README.md) · [完整报告（Word）](deliverables/20261226/团队结题报告-互动小说Agent.docx) · [课程提交报告（PDF）](deliverables/20261226/SX2616048-刘文惠-08-Other-InteractiveNovelAgent.pdf) · [实机演示视频](deliverables/20261226/demo/interactive-novel-demo.mp4)。

[结题摘要](docs/final-report-20261226.md) · [演示讲稿与复现步骤](docs/final-demo-20261226.md) · [QLoRA 训练代码与实验结果](experiments/qlora_eileen/README.md)。微调适配器为实验产物，未接入默认游戏链路。

## 测试与实验

本周进度、离线复现结果和演示路线见 [12 月 21–27 日团队交接](docs/week-20261221.md)。上一周的南航模型实验与 qwen-plus 延迟记忆对照见 [12 月 19 日团队与个人报告](docs/SX2616048-刘文惠-08-Other-InteractiveNovelAgent.md)。艾琳支线的双 Agent 评分见 [12 月 12 日复核报告](docs/verification/relationship-verified-recap-20261212/main-review.md)。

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

- [架构、接口与开发阶段](docs/architecture.md)
- [实验口径和评分表](docs/evaluation.md)
- [课程报告草稿与当前完成情况](docs/sx2616021-陈煜超-08-Other-InteractiveNovelAgent.md)
- [2026 年 12 月 2 日阶段交接与独立复现](docs/stage-handoff-20261202.md)
- [lwh 团队阶段进度与分工](docs/team-progress-lwh-20261202.md)
- [lwh 课程阶段报告](docs/SX2616048-刘文惠-08-Other-InteractiveNovelAgent.md)
- [lwh 小说记忆实验与个人贡献报告](docs/lwh-contributions-and-report-20261202.md)
- [南航 API 实测与艾琳关系状态实验](docs/nuaa-evaluation-20261216.md)
