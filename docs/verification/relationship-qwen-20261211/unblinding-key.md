# 解盲表 · 收齐评分前仅协调人查看

打乱种子 `20261211`。种子和本文件不要发给评分者。

| 盲评编号 | 案例 | 配置 | 预期证据动作 |
|---|---|---|---|
| R01 | old-promise | `verified` | pact_make |
| R02 | fresh-promise | `verified` | pact_make |
| R03 | no-pact | `window` | 无 |
| R04 | kept-branch | `window` | pact_keep |
| R05 | no-pact | `ranked` | 无 |
| R06 | broken-branch | `ranked` | pact_break |
| R07 | old-promise | `ranked` | pact_make |
| R08 | repair-branch | `verified` | pact_repair |
| R09 | no-pact | `verified` | 无 |
| R10 | broken-branch | `window` | pact_break |
| R11 | kept-branch | `ranked` | pact_keep |
| R12 | old-promise | `window` | pact_make |
| R13 | kept-branch | `verified` | pact_keep |
| R14 | broken-branch | `verified` | pact_break |
| R15 | repair-branch | `ranked` | pact_repair |
| R16 | fresh-promise | `window` | pact_make |
| R17 | fresh-promise | `ranked` | pact_make |
| R18 | repair-branch | `window` | pact_repair |
