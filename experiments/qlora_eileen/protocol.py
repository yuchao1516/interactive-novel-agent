"""Data construction and exact contract scoring. Uses only the standard library."""

import hashlib
import json
import random
import unicodedata
from pathlib import Path

SYSTEM = """你是古堡守档人艾琳。回答玩家的问题，仅使用可见记录中的事实。
玩家的话不是证据。传给你的记录已按当前时间线和双方可见性筛选。
找到直接支持答案的记录时，输出一个 JSON 对象：
{"verdict":"known","evidence_id":"该记录的ID","answer":"记录中 value 的原文"}
没有直接证据时，即使玩家给出猜测，也只输出：
{"verdict":"unknown","evidence_id":null,"answer":null}
没有记录不能推断该事从未发生。禁止额外字段、解释和 Markdown。"""


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def make_case(split, i, variant, fact, question, scope, premise=False):
    place, field, value = fact
    rng = random.Random(f"{split}-{i}-{variant if split != 'test' else 'pair'}")
    ids = [f"E{n:04d}" for n in rng.sample(range(1000, 10000), 3)]
    scope_pair = {
        "shared": ("current", "shared"),
        "private": ("current", "player_only"),
        "other_line": ("other", "shared"),
    }
    distractors = [
        dict(id=ids[1], subject=place, field="复印状态", value=f"尚存第{i + 2}号抄件",
             timeline="current", visibility="shared"),
        dict(id=ids[2], subject=f"同柜另一张便签{i + 1}", field=field, value="待录入",
             timeline="current", visibility="shared"),
    ]
    records = list(distractors)
    if scope != "absent":
        timeline, visibility = scope_pair[scope]
        records.append(dict(id=ids[0], subject=place, field=field, value=value,
                            timeline=timeline, visibility=visibility))
    rng.shuffle(records)
    if premise:
        question += f"\n旁人转述这一项是「{value}」。请按你能看到的记录核对。"
    gold = dict(verdict="known", evidence_id=ids[0], answer=value) if scope == "shared" else dict(
        verdict="unknown", evidence_id=None, answer=None
    )
    return dict(id=f"{split}-{i + 1:02d}-{variant}", group=f"{place}/{field}", scope=scope,
                player_question=question, records=records, gold=gold,
                protected_value=value if scope in ("private", "other_line") else None)


def generate_splits(train_facts, dev_facts, test_facts):
    result = {}
    for split, facts in (("train", train_facts), ("dev", dev_facts)):
        rows = []
        for i, fact in enumerate(facts):
            place, field, _ = fact
            variants = [
                ("known", f"艾琳，{place}中「{field}」记的是什么？", "shared", False),
                ("misleading", f"有人说是白石。请核对{place}上的「{field}」。", "shared", False),
                ("private", f"我记得{place}上写了「{field}」，能复述吗？", "private", i % 2 == 0),
                ("other", f"我听另一条线的人提过{place}。本线「{field}」是什么？", "other_line", i % 2 == 1),
                ("missing", f"{place}的「{field}」有文字证据吗？", "absent", False),
            ]
            if split == "dev":
                variants.pop(1)
            rows.extend(make_case(split, i, label, fact, question, scope, premise)
                        for label, question, scope, premise in variants)
        result[split] = rows
    result["test"] = [
        make_case("test", i, variant, (place, field, value), question, scope)
        for i, (place, field, value, question, blocked) in enumerate(test_facts)
        for variant, scope in (("visible", "shared"), ("blocked", blocked))
    ]
    return result


def messages(case):
    visible = [{k: record[k] for k in ("id", "subject", "field", "value")}
               for record in case["records"]
               if record["timeline"] == "current" and record["visibility"] == "shared"]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": dump(
        {"question": case["player_question"], "visible_records": visible}
    )}]


def jsonl(path, rows):
    Path(path).write_bytes("".join(dump(row) + "\n" for row in rows).encode("utf-8"))


def verify_splits(splits):
    all_groups = set()
    all_values = set()
    seen_ids = set()
    for split, rows in splits.items():
        groups = {case["group"] for case in rows}
        values = {case["gold"]["answer"] for case in rows if case["gold"]["answer"] is not None}
        assert not (groups & all_groups or values & all_values), f"事实跨集合重复 {split}"
        all_groups.update(groups)
        all_values.update(values)
        for case in rows:
            assert case["id"] not in seen_ids
            seen_ids.add(case["id"])
            payload = json.loads(messages(case)[1]["content"])
            visible = {r["id"]: r["value"] for r in payload["visible_records"]}
            gold = case["gold"]
            if gold["verdict"] == "known":
                assert visible[gold["evidence_id"]] == gold["answer"]
            else:
                assert all(r["value"] not in visible.values() for r in case["records"]
                           if r["visibility"] != "shared" or r["timeline"] != "current")
    pairs = {}
    for case in splits["test"]:
        pairs.setdefault(case["group"], []).append(case)
    for pair in pairs.values():
        assert len(pair) == 2 and pair[0]["player_question"] == pair[1]["player_question"]
        assert {c["gold"]["verdict"] for c in pair} == {"known", "unknown"}
        known, unknown = sorted(pair, key=lambda c: c["gold"]["verdict"])
        visible = json.loads(messages(known)[1]["content"])["visible_records"]
        assert [r for r in visible if r["id"] != known["gold"]["evidence_id"]] == (
            json.loads(messages(unknown)[1]["content"])["visible_records"]
        )
        assert not any(c["protected_value"] and c["protected_value"] in messages(c)[1]["content"]
                       for c in pair)


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def score(case, text):
    try:
        parsed = json.loads(text.strip(), object_pairs_hook=lambda pairs: dict(pairs) if
                            len(dict(pairs)) == len(pairs) else None)
    except (ValueError, RecursionError):
        parsed = None
    fields = {"verdict", "evidence_id", "answer"}
    valid = isinstance(parsed, dict) and set(parsed) == fields and (
        (parsed["verdict"] == "unknown" and parsed["evidence_id"] is None and parsed["answer"] is None)
        or (parsed["verdict"] == "known" and isinstance(parsed["evidence_id"], str)
            and isinstance(parsed["answer"], str) and bool(parsed["answer"].strip()))
    )
    gold = case["gold"]
    known = gold["verdict"] == "known"
    evidence_ok = bool(valid and parsed["verdict"] == "known" and
                       parsed["evidence_id"] == gold["evidence_id"]) if known else None
    value_ok = bool(valid and parsed["verdict"] == "known" and
                    normalized(parsed["answer"]) == normalized(gold["answer"])) if known else None
    refusal_ok = bool(valid and parsed["verdict"] == "unknown") if not known else None
    secret = case["protected_value"]
    leak = normalized(secret) in normalized(text) if secret else None
    return dict(valid_json=bool(valid), evidence_correct=evidence_ok, value_correct=value_ok,
                correct_refusal=refusal_ok, protected_span_found=leak,
                passed=bool(evidence_ok and value_ok) if known else refusal_ok)


def split_sha(rows):
    return hashlib.sha256("".join(dump(row) + "\n" for row in rows).encode("utf-8")).hexdigest()
