"""Verify the Kaggle artifacts and independently re-score each model response."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

from protocol import messages, score, split_sha

run = Path(sys.argv[1])
source = Path(__file__).resolve().parent / "data"
manifest = json.loads((run / "manifest.json").read_bytes())
summary = json.loads((run / "summary.json").read_bytes())
pairs = [json.loads(line) for line in (run / "paired-results.jsonl").read_text(encoding="utf8").splitlines()]
test = [json.loads(line) for line in (source / "test.jsonl").read_text(encoding="utf8").splitlines()]
for split in ("train", "dev", "test"):
    actual = (run / "data" / f"{split}.jsonl").read_bytes()
    assert actual == (source / f"{split}.jsonl").read_bytes()
    assert split_sha([json.loads(line) for line in actual.splitlines()]) == manifest["splits"][split]["sha256"]
assert len(pairs) == len(test) == 40
for case, pair in zip(test, pairs):
    assert pair["id"] == case["id"] and pair["gold"] == case["gold"]
    assert pair["model_input"] == json.loads(messages(case)[1]["content"])
    for mode in ("before", "after"):
        side = pair[mode]
        assert side["metrics"] == score(case, side["raw"])
with (run / "paired-results.csv").open(encoding="utf-8-sig", newline="") as table:
    assert [r["id"] for r in csv.DictReader(table)] == [case["id"] for case in test]
logs = [json.loads(line) for line in (run / "training-log.jsonl").read_text(encoding="utf8").splitlines()]
dev_losses = {r["step"]: r["eval_loss"] for r in logs if "eval_loss" in r}
assert set(dev_losses) == {0, 12, 24, 36} and all(math.isfinite(loss) for loss in dev_losses.values())
assert all(math.isfinite(r["loss"]) for r in logs if "loss" in r)
assert (run / "adapter" / "adapter_model.safetensors").stat().st_size > 0
assert (run / "adapter" / "adapter_config.json").is_file()
print("device", manifest["device"], "trainable_params", manifest["trainable_params"],
      "seconds", manifest["training_result"]["train_runtime"], "dev_loss", dev_losses)
print("training_peak_mib", max(row["peak_allocated_mib"] for row in logs))
print(json.dumps(summary, ensure_ascii=False, indent=1))
print("transition counts", dict(Counter(f"{r['before']['metrics']['passed']} -> {r['after']['metrics']['passed']}" for r in pairs)))
for pair in pairs:
    if not pair["before"]["metrics"]["passed"] or not pair["after"]["metrics"]["passed"]:
        print(pair["id"], pair["scope"], pair["group"], "gold", pair["gold"],
              "before", pair["before"]["raw"], "after", pair["after"]["raw"])
