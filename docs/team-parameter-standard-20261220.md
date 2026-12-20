# 团队共享参数基线

本基线根据《互动小说 Agent 团队参数统一清单》整理，用于三位成员的联调和正式对照实验。API Key 由每位成员自行申请并保存在本地 `.env`，不进入共享文件或 Git。

## 共享配置

| 项目 | 统一值 | 配置位置 |
| --- | --- | --- |
| 平台地址 | `https://token.nuaa.edu.cn/v1` | `.env` 中的 `NOVEL_BASE_URL` |
| 模型 ID | `deepseek-v4.1-flash` | `.env` 中的 `NOVEL_MODEL` |
| temperature | `0` | `config.json` |
| top_p | `1` | `config.json` |
| 单次输出上限 | `2048` Token | `config.json` |
| Thinking | 开启 | `config.json`，由 OpenAI 兼容客户端转换为服务商参数 |
| JSON 输出模式 | 开启 | `.env` 中的 `NOVEL_JSON_MODE=1` |
| 单次请求超时 | `45` 秒 | `config.json` |
| 网络重试 | `1` 次 | `config.json` |
| 请求最小间隔 | `2.2` 秒 | `config.json`，约束 30 RPM 平台限流 |
| 反馈修正 | 最多 `2` 次 | `config.json` |
| 近期记忆 | `4` 条 | `config.json` |
| 检索 top_k | `5` | `config.json` |
| 时间半衰期 | `12` | `config.json` |
| 检索权重 | `[0.6, 0.2, 0.2]` | `config.json` |
| 向量检索模型 | `BAAI/bge-small-zh-v1.5`，固定 revision | `config.json` |
| 正式故事套件 | `story-zxl`，M0/M4/M5，seed `42`，1 次重复 | 运行命令和参数记录 |

复制 `.env.example` 后只填写个人 API Key。共同评测使用相同模型 ID、套件版本和配置提交号。`parameters.json` 会记录有效配置和用例集哈希，正式结果应连同提交号保存。

```powershell
Copy-Item .env.example .env
# 在本地编辑 .env，仅填入自己的 NOVEL_API_KEY
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 evaluate.py --suite story-zxl --backend remote --embedding char --methods M0 M4 M5 --seed 42 --repeats 1 --output experiments/results/team-standard
```

## 实验覆盖项

历史结果不会被回填成新标准。若预算、平台限制或测试目的要求改变参数，运行命令和生成的 `parameters.json` 必须记录覆盖值。12 月 16 日的关系、回忆和故事评测是历史对照，部分使用 400 或 650 Token、关闭思考、关闭网络重试或缩减修正次数。它们仍按原始运行设置解释。

实验套件可通过 CLI 临时覆盖请求间隔、思考模式和网络重试；其他工具也可能为固定请求预算显式覆盖网络重试或修正次数。这些覆盖只适用于对应的一次实验，不应直接修改共享基线。平台未开放清单中的模型 ID 时，应在团队确认后统一更新 `.env.example` 和本文件，并从新提交开始记录。
