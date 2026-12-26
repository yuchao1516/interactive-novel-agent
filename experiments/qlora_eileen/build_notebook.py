"""Embed versioned sources and data so Kaggle needs only the notebook."""

import json
from pathlib import Path

from protocol import generate_splits, jsonl, verify_splits
from scenes import DEV, TEST, TRAIN

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "eileen-qlora.ipynb"
PACKAGES = "transformers==4.57.3 peft==0.17.1 bitsandbytes==0.48.2 accelerate==1.11.0"

data = generate_splits(TRAIN, DEV, TEST)
verify_splits(data)
data_dir = HERE / "data"
data_dir.mkdir(exist_ok=True)
for split, rows in data.items():
    jsonl(data_dir / f"{split}.jsonl", rows)

def markdown(cell_id, text):
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": text.splitlines(keepends=True)}

def code(cell_id, text):
    return {"cell_type": "code", "id": cell_id, "metadata": {}, "execution_count": None, "outputs": [],
            "source": (text.strip() + "\n").splitlines(keepends=True)}

parts = (HERE / "finetune.py").read_text(encoding="utf-8")
settings, tail = parts.split("# %% training")
training, comparison = tail.split("# %% comparison")
existing = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
existing["nbformat_minor"] = 5
existing["cells"] = [
    markdown("overview", """# 艾琳的证据忠实度与知识边界

使用原创互动小说短场景对 Qwen2.5-1.5B-Instruct 执行 4-bit QLoRA。实验公开前固定 20 个测试事实，每个事实有“有共同记录”和“无共同记录”两个条件。以同一模型关闭和打开适配器作配对对照。

Kaggle 请启用 GPU 和 Internet，重新启动内核后从头执行。每次运行输出到独立目录，训练中间适配器每 12 个更新步保存一次。所有样本和脚本都已嵌入，不需要上传数据集或填 API Key。"""),
    code("deps", "%pip install -q " + PACKAGES),
    markdown("data-notes", """## 固定数据

训练集 140 条，验证集 24 条，测试集 40 条。测试事实和提问独立编写。测试集包含角色私人、另一时间线和无记录三种不可回答条件。先按剧情状态过滤记录，再把可见记录和玩家问题给模型。目标字段只用于训练标签或评分。"""),
    code("scenes", (HERE / "scenes.py").read_text(encoding="utf-8")),
    code("protocol", (HERE / "protocol.py").read_text(encoding="utf-8")),
    code("settings", settings.removeprefix("# %% settings").strip()),
    markdown("train-notes", """## 训练适配器

只对助手答案计算损失。先记录未训练时的验证损失，再按固定预算训练 36 次优化器更新。第 12 步打印 GPU 峰值显存和试跑耗时。训练选择不使用测试集。"""),
    code("training", training),
    markdown("eval-notes", """## 微调前后逐题对照

从磁盘重新加载适配器，在同一量化基座上切换适配器。每题共享提示、证据和生成配置，交替两次生成的执行顺序。任务要求逐字提取证据值，评分检查 JSON、引用、值、拒答和受限片段，逐题原始输出用于复核。"""),
    code("comparison", comparison),
    markdown("outputs", """## 取回结果

从输出目录下载 adapter/、manifest.json、training-log.jsonl、summary.json 和 paired-results.csv。JSONL 同时记录问题、可见证据、金标和前后模型原文。Kaggle 的 Save Version 可保留输出。"""),
]
NOTEBOOK.write_text(json.dumps(existing, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print({key: len(rows) for key, rows in data.items()})
