# 系统架构与开发记录

## 初始检查

仓库的 `dev-yuchao` 分支在开发前只有 README 和 Python 的忽略规则，工作区干净。Python 3.11.5 由 Anaconda 提供。项目使用仓库内独立虚拟环境，避免修改现有 Anaconda 环境。Flask 提供页面与 JSON API，Waitress 兼容 Windows，SQLite 保存通过校验的进度快照。前端使用原生 HTML、CSS 和 JavaScript，安装 Python 依赖即可运行。

## 模块边界

| 模块 | 主要接口 | 职责 |
| --- | --- | --- |
| `novel.state` | `load_worlds`、`World.actions`、`violations`、`project` | 加载世界资料，检查前置条件，计算候选状态 |
| `novel.memory` | `Memory`、`Vectorizer`、`retrieve`、`build_summary` | 执行可见性过滤，排序并返回来源，抽取早期事实 |
| `novel.llm` | `Model.complete` | 统一返回文本、推理耗时及可用 Token |
| `novel.consistency` | `parse`、`privacy_errors`、`text_errors` | 验证 JSON、事实主张、对话位置和已知叙事模板 |
| `novel.agent` | `Agent.play` | 组装上下文，反馈纠错，提交合法候选并记录来源 |
| `novel.storage` | `Storage.current`、`commit`、`save`、`saved` | 隔离会话，检查快照版本，保存和恢复 |
| `app.py` | `GET /api/story`、`POST /api/start`、`POST /api/turn`、`POST /api/slots/<slot>/{save,load}` | 校验输入、返回剧情视图和可用操作 |
| `evaluate.py` | `score`、`summarize` | 重置条件、评估多组方法、导出逐条结果 |

## 单轮控制流程

```mermaid
flowchart LR
  A[读取角色、状态和历史] --> B[按可见性检索记忆]
  B --> C[模型提出行动与剧情]
  C --> D[解析 JSON 并计算候选状态]
  D --> E[检查行动和叙述]
  E -->|通过| F[记录事件并提交进度]
  E -->|可重试| C
  E -->|失败| G[保留剧情状态并记录失败]
```

规则为每个行动声明目标、前置事实与效果。移动额外检查地图邻接。唯一物品和任务有显式的发生标记。关系分数由规则在 40、75 和 90 等合法值之间更新。模型输出的主张字段用于审计，直接写入的数据来自规则声明。程序可补写玩家实际发现的世界设定和现场 NPC 的默认对白。

校验在内存中的候选副本上进行。SQLite 通过短事务同时保存状态、历史和记忆，版本冲突时返回 409。等待远程模型期间不持有数据库写锁。活动会话和存档使用同一个随机浏览器标识，读档也按版本提交。

## 实现阶段与建议提交

| 阶段 | 文件及验证 | 建议提交信息 |
| --- | --- | --- |
| 项目骨架与玩法 | 配置、世界数据、Agent、模型接口。验证三种场景可以完成主线和支线 | `feat: implement playable story worlds and model interface` |
| 记忆、约束与持久化 | 记忆引擎、一致性检查、网页、SQLite。验证私有记忆、回滚、并发版本和读档 | `feat: add memory ranking, story validation and saved games` |
| 实验和复现 | 独立标注案例、对照与消融实验、绘图和报告。运行离线基准及本地模拟接口测试 | `feat: add reproducible benchmark and course report draft` |

上述提交信息用于团队审查后的实际开发记录。建议成员审查自己负责的模块，补充未用于当前规则设计的测试数据，并在真实模型上共同完成实验和复核。团队贡献需要注明具体 PR、测试或人工评分记录。
