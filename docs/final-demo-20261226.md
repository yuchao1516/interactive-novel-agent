# 结题演示讲稿与复现步骤

## 演示前准备

Windows PowerShell，Python 3.11，在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 app.py --backend mock
```

浏览器打开 http://127.0.0.1:8000 。Mock 无需 API Key；它展示系统流程，不是大模型能力评测。演示时选择「迷雾古堡」并开启「艾琳的见证约定」。

## 5 分钟讲解顺序

1. 演示立约和履约，在当前进度创建平行时间线。一条线选择留空、另一条线选择猜补，两条线均保留批注；具体界面动作参见[支线说明](eileen-memory.md)。
2. 询问艾琳此前如何处理缺行、现在是否信任玩家。展开来源：说明旧事件和当前态度可以分别引用，并强调态度由剧情规则更新。
3. 展示重校、存档与回到原时间线。说明不同线的经历隔离；演示结果以实际屏幕显示为准。
4. 展示[自由台词报告](grounded-dialogue-final-20261226.md)中 K01/T02 的失败与兜底记录。强调默认逐字核验，语义核验需显式开启且存在漏检、误拒。
5. 展示[QLoRA 结果](../experiments/qlora_eileen/results/20261226/report.md)：无证据拒答 0/20 → 20/20，但有证据题整体正确 9/20 → 8/20，不能声称全面提升。适配器并未接入应用。

无需联网的复现：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_eileen
python -X utf8 experiments/qlora_eileen/audit_result.py experiments/qlora_eileen/results/20261226
```

分别验证自动测试、16 条 Mock HTTP 路线、微调数据与 40 题的已存结果。第三条不重新训练或推理。真实模型需按 README 配置环境变量，运行报告中的命令会实际调用 API 并产生费用。训练复现需要有 GPU 和联网的 Kaggle 或兼容环境。结题版本另有[实机演示视频](../deliverables/20261226/demo/interactive-novel-demo.mp4)，展示实际 Mock 浏览器操作。
