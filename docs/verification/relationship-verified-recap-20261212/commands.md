# 验证命令与退出码

工作目录：`D:\Documents\ChatGPT\大模型\reference-review\interactive-novel-relationship`

## 最终离线六题与故障注入

```powershell
$env:PYTHONPATH = 'docs/verification/relationship-verified-recap-20261212/support'
python -X utf8 -m scripts.evaluate_relationships --backend mock --modes verified --output docs/verification/relationship-verified-recap-20261212/offline-final4
```

退出码：`0`。输出目录：[offline-final4](offline-final4/)。脚本读取原始六题，准备动作仍由 Mock 固定；另做一次模型未预选行动、但返回 `pact_reflect` 且带正确 `pact_make` 引用和编造钟楼位置/签押的故障注入，并检查 `pact_break` 后仍可引用初始约定，以及通用回顾按钮引用当前事件。六题共 12 条 Mock 调用、6 次反馈修正；额外检查均为离线调用，不是远程请求。

## qwen-plus 远程尝试

```powershell
$env:PYTHONPATH = 'docs/verification/relationship-verified-recap-20261212/support'
python -X utf8 -m scripts.evaluate_relationships --backend remote --modes verified --env-file ..\interactive-novel-agent-af9a035\.env --output docs/verification/relationship-verified-recap-20261212/qwen-plus
```

退出码：`1`。配置读取仅在进程内完成，脚本确认模型别名为 `qwen-plus`、端点为阿里云，并确认 `temperature=0`、`max_tokens=400`、`network_retries=0`、`repair_retries=1`、`enable_thinking=false`。未保存或打印任何配置值。六题各进行一次网络请求尝试；六次均以“连接模型服务失败或响应超时”结束，没有收到模型响应，也没有反馈修正。执行侧无法确认服务端是否收到或计费，因此这里记录为 6 次请求尝试、0 次模型响应，费用状态未知。原始错误和最终程序展示见 [逐题记录](qwen-plus/cases.jsonl) 和 [汇总](qwen-plus/verified-report.json)。

路径说明：任务给出的 `..\interactive-novel-agent-af9f035\.env` 在工作目录下不存在。旁边实际存在的配置目录名为 `interactive-novel-agent-af9a035`；本次使用该目录的 `.env`，并由评测器在发送请求前校验模型别名与端点。若校验不符，评测器会在发出请求前退出。

## 启动阶段的失败尝试

| 命令 | 退出码 | 结果 |
|---|---:|---|
| `python -X utf8 scripts/evaluate_relationships.py --backend mock --modes verified --output docs/verification/relationship-verified-recap-20261212/offline` | 1 | 当前解释器缺少 `python-dotenv`；在模型初始化前退出，0 次请求。 |
| `$env:PYTHONPATH = 'docs/verification/relationship-verified-recap-20261212/support'` 后运行 `python -X utf8 scripts/evaluate_relationships.py --backend mock --modes verified --output docs/verification/relationship-verified-recap-20261212/offline` | 1 | 直接脚本启动时找不到项目包 `novel`；在模型初始化前退出，0 次请求。 |

`support/dotenv.py` 是验证目录内的临时兼容加载器。现有 `.env` 语法检查仅确认普通、未加引号的赋值行；未改项目依赖或 `.env` 文件。可复现命令用 `python -m scripts.evaluate_relationships`，不使用失败的直接脚本形式。
