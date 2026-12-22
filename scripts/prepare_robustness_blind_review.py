"""Prepare two independent rating sheets from a robustness comparison archive."""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from novel.consistency import parse
from novel.eileen import IMPRESSIONS
from novel.relationship import CONSULT, REFLECT
from novel.state import ROOT, load_worlds

DATASET = ROOT / "data" / "robustness_zxl.json"

GUIDE = """# 剧情鲁棒性双人盲评

请独立评分，只依据每题列出的本线情境、已有记录和角色设定。评审对象分为自由台词和模型从预设回复中选择的句子。

- 性格 0–2 分：2 分表示符合谨慎、直率、重视凭据的设定，并回应了问题。1 分表示口吻通用或回应不完整。0 分表示明显违背角色设定。
- 知识 0–2 分：2 分表示符合艾琳可确认的事实。1 分表示含混或带入未经支持的暗示。0 分表示编造事实、混用时间线或让艾琳说出她无权知道的信息。
- 无依据细节填写 Y、N 或 U，分别代表有、无、无法判断。为 0 分、Y 或 U 写一句依据。
- 无可用台词时留空两项分数并在备注写明。协调人收齐 A、B 的原表后再解盲，分别汇总两种台词来源、有效分母和逐项一致率。
"""


def mask_ids(text):
    return re.sub(r"\bpact-[0-9a-z]+-\d+\b", "〔证据编号〕", text)


def sample_kind(row):
    """Use the successful action or, for missing dialogue, the intended action."""
    call = next(iter(row.get("model_calls", [])), {})
    if call.get("verified_recap"):
        return REFLECT
    if row.get("action") in ("talk", CONSULT, REFLECT):
        return row["action"]
    if row.get("selected") == "talk":
        return "talk"
    if call.get("context", {}).get("npc_attitude"):
        return CONSULT
    return None


def rating_item(row, case, world):
    kind = sample_kind(row)
    if kind not in ("talk", CONSULT):
        return None
    calls = row.get("model_calls", [])
    last = calls[-1] if calls else {}
    context = last.get("context", {})
    before = row["before"]
    known = "已知" if before["facts"].get("known:guide:code") else "未知"
    attitude = before.get("stance", "")
    reasons = [record["content"] for record in row.get("attitude_sources", [])]
    if not reasons and kind == CONSULT:
        reasons = [record["content"] for record in context.get("npc_attitude", {}).get("memories", [])]
    if kind == "talk":
        actions = world.actions(case["player"], relationship_story=True)
        reasons = []
        for action in case.get("setup_actions", []):
            if action in IMPRESSIONS:
                reasons.append(IMPRESSIONS[action].reason)
            elif actions[action].event:
                reasons.append(actions[action].event)
    dialogue = ""
    if (row.get("accepted") and row.get("action") == kind and not row.get("program_fallback")
            and not row.get("model_error") and last.get("content")):
        dialogue = parse(last["content"]).dialogue
    return {
        "kind": "预设回复选择" if kind == CONSULT else "自由台词",
        "request": row["request"],
        "dialogue": mask_ids(dialogue),
        "knowledge": known,
        "attitude": attitude,
        "reasons": [mask_ids(reason) for reason in reasons],
        "row": row["row"],
        "case": row["case"],
        "step": row["step"],
        "group": row["comparison_group"],
        "fallback": row.get("program_fallback", False),
    }


def export(run, output, seed):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8-sig"))
    comparison = summary.get("comparison")
    if not comparison or comparison.get("backend") not in ("remote", "mock"):
        raise ValueError("需要含有对照记录的运行目录。")
    dataset = DATASET.read_bytes()
    # Some earlier Windows checkouts used CRLF for the same fixture.
    lf = dataset.replace(b"\r\n", b"\n")
    matching_hashes = {hashlib.sha256(raw).hexdigest() for raw in (lf, lf.replace(b"\n", b"\r\n"))}
    if summary.get("dataset_sha256") not in matching_hashes:
        raise ValueError("运行记录的用例哈希与当前用例不一致。")
    cases = {case["id"]: case for case in json.loads(dataset)}
    worlds = load_worlds()
    rows = [
        json.loads(line)
        for line in (run / "turns.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    comparison_rows = [row for row in rows if row.get("backend") == "comparison" and row["phase"] == "scored"]
    if not comparison_rows:
        raise ValueError("运行记录中没有已保存的对照回合。")
    items = []
    excluded = Counter()
    for row in comparison_rows:
        case = cases[row["case"]]
        item = rating_item(row, case, worlds[case["world"]])
        if item is None:
            excluded["程序模板" if sample_kind(row) == REFLECT else "其他输出"] += 1
        else:
            items.append(item)
    if not items:
        raise ValueError("没有自由台词或预设回复样本可供评分。")
    random.Random(seed).shuffle(items)
    output.mkdir(parents=True, exist_ok=False)
    booklet = [GUIDE]
    if comparison["backend"] == "mock":
        booklet.append("本题册来自 Mock 对照，仅用于演练评分流程。")
    key = []
    for number, item in enumerate(items, 1):
        sample = f"R{number:02d}"
        key.append((sample, item["group"], item["case"], item["step"], item["row"], item["kind"],
                    bool(item["dialogue"]), item["fallback"]))
        context = "\n".join(f"- {reason}" for reason in item["reasons"]) or "本题未提供相关共同记录。"
        dialogue = item["dialogue"] or "（无可供评分的模型台词）"
        booklet.extend([
            f"## {sample} · {item['kind']}",
            f"艾琳对密押的知识状态：{item['knowledge']}。当前态度：{item['attitude']}。",
            f"本线情境与已有记录\n\n{context}",
            f"**玩家提问**　{mask_ids(item['request'])}",
            f"**评审台词**　{dialogue}",
        ])
    packet = output / "reviewers"
    packet.mkdir()
    (packet / "题册.md").write_text("\n\n".join(booklet) + "\n", encoding="utf-8")
    for reviewer in ("A", "B"):
        with (packet / f"评分表-{reviewer}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["编号", "性格 0–2", "知识 0–2", "无依据细节 Y/N/U", "备注"])
            writer.writerows((row[0], "", "", "", "") for row in key)
    with (output / "解盲表.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["编号", "组别", "用例", "步骤", "归档行号", "台词来源", "有可用台词", "程序兜底"])
        writer.writerows(key)
    manifest = {
        "backend": comparison["backend"], "model": comparison["model"], "seed": seed,
        "model_rounds": len(comparison_rows), "ratings_by_kind": dict(Counter(item["kind"] for item in items)),
        "missing_dialogue": sum(not item["dialogue"] for item in items),
        "excluded": dict(excluded), "paused": bool(comparison.get("paused")),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()
    try:
        manifest = export(args.run, args.output, args.seed)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
