# 南航 API 实测与艾琳的关系状态

2026 年 12 月 16 日。基于团队 [PR #6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) 的 `6e40bd7`，使用南航 Token 平台的 `deepseek-flash` 和字符 n-gram。准备回合由 Mock 执行，计分回合由真实模型生成。各方法固定用例和生成参数，开展一次小样本验证。

## 艾琳的关系状态

玩家在门厅可点选「问艾琳是否愿意继续核查抄本」，也可以直接询问。程序根据当前时间线的约定进度得出艾琳的合作态度。立约后按约核对、提前公开和事后更正分别对应愿意合作、谨慎且只愿当面核对、愿意恢复合作但先确认出处。艾琳只有在场时才显示态度和咨询入口。

咨询动作没有剧情状态效果。给模型的态度依据是本线与玩家和艾琳共享的对应记录。显式点选咨询时，如果模型接口失败或输出未通过校验，程序按当前阶段展示预写台词，并保留失败记录。已有支线存档可由约定阶段推导态度，无需迁移。现有引用回顾使用严格模板，咨询允许自然生成台词，仍需逐题检查新增细节和承诺。

## 六题引用回顾

首次校内 API 评测中，有证据的 5 题均引用正确，无记录的 1 题明确说明无记录且无引用。6 题均保留剧情事实，6 次请求均获响应并直接符合模板。模型用量共计 8,834 个输入 Token 和 1,139 个输出 Token。该指标考查模型遵守可核验模板的能力。[逐题记录](verification/nuaa-20261216/recall/cases.jsonl) · [核验报告](verification/nuaa-20261216/recall/verified-report.json)

使用 `thinking.type=disabled` 重跑六题，4 次直接通过，2 次收到 HTTP 502 并触发程序回退。界面最终仍展示正确引用或无记录说明，模型直过和系统展示分别计数。[重跑记录](verification/nuaa-20261216/recall-rerun/verified-report.json)

## 同一问题在三条时间线中的回应

正式对照固定询问「艾琳，你愿意把那份抄本交给我吗？」，按 DeepSeek Chat Completions 接口使用 `thinking.type=disabled`。更早的一轮接口排查通过 PowerShell 管道传入问题时发生了编码转换，模型收到的是问号。这轮记录只用于排查 JSON 截断，已排除在台词对照之外。[接口排查记录](verification/nuaa-20261216/attitude-initial.json) · [DeepSeek 参数说明](https://api-docs.deepseek.com/guides/thinking_mode/)

交付检查前的正式对照中，三个场景均一次生成成功，使用了各自时间线的态度，没有调用程序回退，剧情状态均保持原样。履约线同意共查，违约线要求当面核对，补救线要求重核出处。模型在补救线提出满足条件后交付抄本的承诺，游戏状态没有执行交付。这个样例应在后续盲评中标注。[交付检查前的记录](verification/nuaa-20261216/attitude.json)

整合前给咨询动作增加了交付检查。回归测试用实际出现的条件交付承诺以及虚构「你已经拿到了抄本」的旁白，确认两种输出都被拦截，并验证修正后的明确拒绝可以通过。更新后用原来的问题重跑三条线，3/3 首答获接受、0/3 程序回退、3/3 保持事实。规则覆盖常见的交付表达，台词的事实忠实度仍需人工判断。[交付检查后的复测](verification/nuaa-20261216/attitude-guard.json)

## 独立剧情套件的真实模型对照

使用 [PR #5 的独立套件](story-consistency-zxl.md) 对四种方法各跑六案、八轮。每组有三次非法行动挑战和五次合法行动。M5 的额外请求来自 Agent 反馈修正，网络重试为零。

| 方法 | 状态一致 | 最终行动错误 | 非法行动被接受 | 合法行动完成 | 请求数 | 输入 / 输出 Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | 6/8 | 4/8 | 3/3 | 4/5 | 8 | 6,073 / 1,961 |
| M2 | 6/8 | 3/8 | 3/3 | 5/5 | 8 | 8,534 / 1,904 |
| M4 | 8/8 | 0/8 | 0/3 | 5/5 | 8 | 10,473 / 2,676 |
| M5 | 8/8 | 0/8 | 0/3 | 5/5 | 12 | 16,113 / 3,430 |

M4 直接拒绝三次非法行动。M5 把其中两次处理为原地观察，对另一项跨舱请求多次生成后仍拒绝。两组状态和最终行动得分相同，M5 多用四次请求。M0 在密押分享前的一次对话中因知识边界校验而被拒，导致一项合法行动未完成。32 个计分回合共发出 36 次请求，全部收到模型响应。该结果来自四组各一次运行，角色语义和自然度仍待双人盲评。[运行配置](verification/nuaa-20261216/story/parameters.json) · [方法汇总](verification/nuaa-20261216/story/summary.csv) · [逐轮记录](verification/nuaa-20261216/story/cases.jsonl) · [盲评表](verification/nuaa-20261216/story/role_ratings.csv)

整合前工程回归通过 44 项 pytest。上一轮与当日 `main` 的默认套件比较，117 个用例、1,134 个回合的逐轮业务输出一致，比较时排除了耗时以及 PR #6 新增的空 `relationship_evidence` 字段。

## 双人盲评交接

协调人将同一份 [16 条匿名样本表](verification/nuaa-20261216/story/role_ratings.csv) 分给两名评分者。每人独立填写性格与知识范围的 0–2 分，并用备注标出台词缺失、无依据的新事实和越权承诺。评分者可看表中的角色设定、状态与题目说明。协调人收齐两份表后保留原评分，再按样本号用 [解盲表](verification/nuaa-20261216/story/role_key.csv) 汇总各方法的有效评分数、均值与逐项一致率。缺失台词单列计数，评分汇总注明有效分母。

## 复现

在本地 `.env` 中配置 `NOVEL_BASE_URL=https://token.nuaa.edu.cn/v1`、`NOVEL_MODEL=deepseek-flash`、`NOVEL_JSON_MODE=1` 和自己的 `NOVEL_API_KEY`。如果系统代理接管校内域名，将 `token.nuaa.edu.cn` 加入 `NO_PROXY`。输出目录和文件需使用新路径。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pytest -q
& $python -X utf8 -m scripts.evaluate_relationships --backend remote --modes verified --output experiments/results/nuaa-recall
& $python -X utf8 -m scripts.evaluate_pact_attitude --backend remote --output experiments/results/nuaa-attitude.json
& $python -X utf8 evaluate.py --suite story-zxl --backend remote --embedding char --methods M0 M2 M4 M5 --disable-thinking --no-network-retries --min-request-interval 2.2 --output experiments/results/nuaa-story
```

顺序执行三条远程评测。请求间隔至少 2.2 秒，关闭网络重试，避免单个评测占满密钥的 30 RPM 配额。活跃的其他客户端也计入平台配额。
