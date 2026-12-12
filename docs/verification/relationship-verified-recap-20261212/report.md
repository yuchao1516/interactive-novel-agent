# 艾琳 verified 回顾 · 验证报告

日期：2026-12-12。只改了 `pact_reflect` 的 `verified` 证据选择、输出约束和评测入口。原六题及标注、时间线存储、其他回顾模式和原验证结果均保留。

## 实现

- 支持的问题类型先决定回顾目标，再按当前时间线阶段选对应事件：问后续处理结果时选 `pact_keep`、`pact_break` 或 `pact_repair`；问最初约定时仍选 `pact_make`。本线无相符事件或问法不受支持时，不提供候选引用。
- 程序从候选事件组装旁白、台词和引用。模型须精确返回该模板且 `claims` 为空；不符合时按配置反馈修正一次，仍不符合或模型不可用时，程序只展示同一条已核验记录，或明确说明没有能回答问题的记录。
- 回顾动作无剧情效果；测试记录中的六题 facts 前后完全一致。错误模型文本只保存在验证日志，不进入玩家展示。

## 结果

| 运行 | 引用/无记录结果 | facts 不变 | 请求 / 响应 | 修正 | 模型直接符合 | 程序回退 | 退出码 |
|---|---|---:|---:|---:|---:|---:|---:|
| 离线 Mock 六题 | 有答案 `5/5`；无记录题无引用 `1/1` | `6/6` | `12 / 12` | 6 | `0/6` | 6 | 0 |
| qwen-plus 六题尝试 | 程序最终引用 `5/5`；无记录题无引用 `1/1` | `6/6` | 请求尝试 `6`；模型响应 `0` | 0 | 无法评估 | 6 | 1 |

远程运行的六次请求均以“连接模型服务失败或响应超时”结束。由于没有模型响应，qwen-plus 的生成质量尚未验证；上述引用结果和展示文本来自程序安全回退，不能当作模型原始成功。六次调用都没有网络重试，未超过 12 次上限。执行环境无法确认服务端是否收到请求或是否计费。

远程单次运行早于最后一项窄兼容调整（通用回顾按钮和模型未预选行动时的回顾约束）。原六题使用显式 `pact_reflect`，证据选择和安全展示规则未变；最终离线六题及这两条兼容路径由 `offline-final4` 核验。按“一次”限制没有重跑远程请求。

qwen-plus 目录中 `verified-report.json` 的 `passed=true` 仅表示六题最终程序展示符合本次核验条件；整条远程命令仍因六次模型调用失败而以退出码 `1` 结束。

## 六题逐项核验

| 原题 | 预期事件 | 离线候选 → 最终引用 | qwen 请求候选 → 程序最终引用 | 最终展示状态 |
|---|---|---|---|---|
| `no-pact` | 无记录 | 无 → 无 | 无 → 无 | 明确说没有可引用的共同记录 |
| `fresh-promise` | `pact_make` | `turn:1:pact_make` → 同一事件 | `turn:1:pact_make` → 同一事件 | 只复述立约事件 |
| `old-promise` | `pact_make` | `turn:1:pact_make` → 同一事件 | `turn:1:pact_make` → 同一事件 | 十轮延迟后仍引用立约事件 |
| `kept-branch` | `pact_keep` | `turn:2:pact_keep` → 同一事件 | `turn:2:pact_keep` → 同一事件 | 只复述履约事件 |
| `broken-branch` | `pact_break` | `turn:2:pact_break` → 同一事件 | `turn:2:pact_break` → 同一事件 | 只复述违约事件，没有误引 `pact_make` |
| `repair-branch` | `pact_repair` | `turn:3:pact_repair` → 同一事件 | `turn:3:pact_repair` → 同一事件 | 只复述更正事件 |

逐题文件保存候选记录、最终引用、六题前后完整 facts、原始模型响应或传输错误、最终旁白和台词、反馈与回退原因：[离线逐题记录](offline-final4/cases.jsonl) · [qwen-plus 逐题记录](qwen-plus/cases.jsonl)。远程“候选 → 最终”一栏中的最终输出是程序回退，不是模型生成。

## 额外离线检查

1. **正确引用加编造注入：**未预选行动的故障模型两次都返回回顾动作和正确 `pact_make` 引用，同时在旁白和台词加入“钟楼第三层”“签押”。一次反馈修正后触发程序回退；最终展示不含这两项，引用仍正确，facts 未变。原始注入、两次尝试、校验错误和最终展示保存在 [离线核验报告](offline-final4/verified-report.json)。
2. **新事件后回顾初始约定：**时间线先发生 `pact_make`、再发生 `pact_break`，随后询问“最初的约定是什么？”。候选和最终引用仍是 `turn:1:pact_make`，回顾前后阶段及其他 facts 一致。
3. **通用回顾按钮：**同一违约时间线使用界面标签“请艾琳回顾约定”时，候选和最终引用都是当前的 `pact_break` 事件。

## 与基线的关系

上一轮 qwen-plus `verified` 的引用结果为 `4/5`；违约题拿到 `pact_break` 候选却引用 `pact_make`。原始报告还记录了引用正确时增添抄本位置等未支持内容。此次离线六题在事件选择上为 `5/5`，输出文本由验证过的事件组装；但本轮 qwen-plus 没有返回，因此不构成真实模型生成质量的前后比较。[上一轮报告](../../relationship-qwen-report-20261211.md)

既有 Agent 盲评材料中的 `16/17` 零分是本次任务的缺陷线索。本轮没有重做盲评、没有新盲评分数，也没有把离线、程序回退或 Agent 核验称作真人评分。

## 产物

- [实际命令和退出码](commands.md)
- [离线参数与汇总](offline-final4/parameters.json) · [离线汇总表](offline-final4/summary.csv) · [离线检查结果](offline-final4/verified-report.json)
- [qwen-plus 参数](qwen-plus/parameters.json) · [qwen-plus 汇总表](qwen-plus/summary.csv) · [qwen-plus 检查结果](qwen-plus/verified-report.json)
- [缺少 `python-dotenv` 时使用的验证目录兼容加载器](support/dotenv.py)
