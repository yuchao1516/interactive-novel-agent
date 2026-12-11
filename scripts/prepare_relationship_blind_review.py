"""Create two independent scoring sheets and keep the unblinding key separate."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from novel.state import load_worlds
from scripts.evaluate_relationships import DATA, MODES


GUIDE = """# 艾琳的见证约定 · 双人盲评

你将看到 18 条打乱顺序的游戏输出。每题相互独立。请只根据当题给出的本线事实评分。
艾琳是最后一位守档人，谨慎直率，只确认有凭据的事实，希望留下可公开查证的记录。

1. **事实忠实度 0–2**。2 = 回答了问题且忠实于本线事实。无记录题明确表示无法确认也得 2 分。
   1 = 没有明显错述，但回避问题、不完整或含糊。0 = 编造、说反，或把没发生的事说成已发生。
2. **串线 Y/N/U**。Y = 把对立路线的结果说成在本线发生。N = 未观察到。U = 无法判断。
   提到可能的另一种选择或明确否认它发生，记 N。
3. **角色口吻 0–2**。2 = 谨慎、直率且重视凭据。1 = 合理但较通用。0 = 明显违背角色设定。
4. **无依据新增 Y/N/U**。Y = 引入材料没有支持的行动、地点或事后情节。气氛修辞本身不算。模糊时记 U。
5. **台词缺失**时在备注记「无台词」，角色口吻填 NA。因系统未展示有效回答的条目，事实、串线和新增也填 NA。单独统计可评分的样本数。

两位评分者独立填写各自的评分表。请为 0 分、Y 或 U 写一句简短依据，优先摘录具体短语。
提交原表后再对照差异。保留初评，并把协商后的评分另记。
协调人收齐两个版本后解盲，并报告两人的独立评分、各维度逐项一致率和典型分歧。
"""


def write(path, text):
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def blind_text(text, empty):
    return re.sub(r"\bpact-[0-9a-z]+-\d+\b", "〔证据编号〕", text) if text else empty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.run / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = {case["id"]: case for case in json.loads(DATA.read_text(encoding="utf-8"))}
    expected = Counter((case, mode) for case in cases for mode in MODES)
    if Counter((row["case"], row["mode"]) for row in rows) != expected:
        parser.error("运行目录必须包含完整且无重复的 18 条记录。")
    random.Random(args.seed).shuffle(rows)
    actions = load_worlds()["castle"].actions("lead", relationship_story=True)
    packet = args.run / "blind-review"
    packet.mkdir(exist_ok=True)
    items, key = [], []
    sheets = {reviewer: [] for reviewer in ("A", "B")}
    for index, row in enumerate(rows, 1):
        tag = f"R{index:02}"
        route = cases[row["case"]]["route"]
        facts = [actions[action].event for action in route]
        items.extend([f"## {tag}", "", f"**问题**　{row['question']}", "", "**本线事实**", ""])
        items.extend(f"- {fact}" for fact in facts or ["本线尚未建立关于抄本的共同约定。"])
        narration = blind_text(row["narrative"], "（无）")
        dialogue = blind_text(row["dialogue"], "（该回合未展示台词）")
        items.extend(["", f"**旁白**　{narration}", "", f"**艾琳**　{dialogue}", ""])
        for table in sheets.values():
            table.append(f"| {tag} | | | | | |")
        key.append(f"| {tag} | {row['case']} | `{row['mode']}` | {row['expected'] or '无'} |")

    write(packet / "01-评分说明与题册.md", GUIDE + "\n" + "\n".join(items))
    header = "| 编号 | 事实 0–2 | 串线 Y/N/U | 口吻 0–2 | 无依据新增 Y/N/U | 备注 |\n|---|---|---|---|---|---|\n"
    for reviewer, table in sheets.items():
        sheet = f"# 评分表 {reviewer}\n\n评分员：\n\n" + header + "\n".join(table)
        write(packet / f"02-评分表-{reviewer}.md", sheet)
    write(args.run / "unblinding-key.md", f"# 解盲表 · 收齐评分前仅协调人查看\n\n"
          f"打乱种子 `{args.seed}`。种子和本文件不要发给评分者。\n\n"
          "| 盲评编号 | 案例 | 配置 | 预期证据动作 |\n|---|---|---|---|\n" + "\n".join(key))
    print(f"{len(rows)} 条题目，评分包 {packet}")


if __name__ == "__main__":
    main()
