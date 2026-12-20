# 艾琳支线 · 主任务复核

2026 年 12 月 12 日。子任务由 GPT-6 Luna Max 执行，主任务检查了代码、原六题、逐题结果和真实模型请求记录。评测题文件与基线提交 `e10ed3a` 一致。

## 盲评和基线暴露的问题

上一轮真实模型的 `verified` 有答案题引用正确 4/5，违约题误引立约事件。两名 Agent 均给 17 条可评输出中的 16 条事实忠实度 0 分。正确引用伴随编造钟楼位置和签押等细节，因此本轮约束了旁白和台词，并将叙事事实限定在当前时间线选中的共同记录内。[原模型逐题记录](../relationship-qwen-20261211/cases.jsonl) · [双 Agent 盲评](../relationship-agent-blind-20261212/summary.md)

## 主任务发现并修正的边界

| 独立检查 | 子任务交付时 | 修正后 |
|---|---|---|
| 违约后输入“请回顾最初的约定” | 引用违约事件 | 引用 `turn:1:pact_make` |
| 同一时间线点击“请艾琳回顾约定” | 引用违约事件 | 引用 `turn:2:pact_break` |
| 输入“后来发生了什么？”，模型提议普通观察 | 被当作支线回顾 | 保留 `observe` |
| 正确引用加上虚构位置和签押 | 安全回退 | 安全回退 |
| 玩家离开艾琳所在地点后自由输入回顾问题 | 校验拒绝后，程序回退仍让艾琳发言并引用 | 回顾被拒绝，无引用，剧情事实保持不变 |

本轮把明确追问最初约定的问法放在通用回顾之前，要求后续结果问题提到支线线索，并让回退沿用原有的动作合法性检查。[独立核验输出](main-review-checks.json)

## 最终回归

- 现有测试套件 39/39 通过。
- 原六题的离线核验退出码为 0。有答案题引用正确 5/5，无记录题明确说明无记录且无引用 1/1，六题剧情事实均未改变。Mock 的六个最终展示均来自程序回退。[最终逐题记录](main-offline/cases.jsonl) · [评测汇总](main-offline/verified-report.json)
- qwen-plus 原定六题运行尝试了 6 次请求，全部连接失败或超时，收到 0 个模型响应，退出码为 1。该运行早于主任务补丁。程序回退和此次离线成绩只能证明展示规则在已测样本上生效，真实模型输出质量及角色口吻仍待验证。[请求记录](qwen-plus/cases.jsonl) · [实际命令](commands.md)

在仓库根目录运行以下命令可复查。评测输出目录需要使用尚不存在的路径。

```powershell
$python = '..\interactive-novel-agent-af9a035\.venv\Scripts\python.exe'
& $python -X utf8 -m pytest -q
& $python -X utf8 -m scripts.evaluate_relationships --backend mock --modes verified --output docs/verification/relationship-verified-recap-20261212/recheck
git diff --check
```
