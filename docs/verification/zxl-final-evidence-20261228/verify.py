"""Verify this historical evidence bundle offline with the Python standard library."""

import csv
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_manifest():
    for row in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        body = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        actual = hashlib.sha256(body).hexdigest()
        assert actual == expected, name


def check_robustness():
    folder = ROOT / "robustness-20261221"
    rows = read_jsonl(folder / "turns.jsonl")
    errors = read_jsonl(folder / "errors.jsonl")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    csv_rows = {(r["scope"], r["name"], r["metric"]): (int(r["numerator"]), int(r["denominator"]))
                for r in read_csv(folder / "metrics.csv")}
    assert len(rows) == 40 and all(r["backend"] == "comparison" for r in rows)
    assert sum(len(r["model_calls"]) for r in rows) == summary["comparison"]["observed_http_request_starts"] == 41
    assert Counter(r["source"] for r in errors) == {
        "local_precondition": 2, "local_scripted_negative_control": 2, "remote_candidate": 1,
    }
    total_tokens = 0
    for group, official in summary["comparison_results"].items():
        turns = [r for r in rows if r["comparison_group"] == group]
        calls = [c for r in turns for c in r["model_calls"]]
        assert len(turns) == 20 and Counter(r["case"] for r in turns) == summary["comparison"]["model_cases"]
        assert all(c["network_retries"] == 0 for c in calls)
        adjusted = [r for r in turns if any(c["feedback"] for c in r["model_calls"])]
        final = [r for r in turns if r["accepted"] and not r["program_fallback"] and not r["model_error"]]
        counts = {
            "first_output_compliance": (sum(not r["validation_errors"] for r in final), len(turns)),
            "final_output_compliance": (len(final), len(turns)),
            "feedback_repair_success": (sum(r in final for r in adjusted), len(adjusted)),
            "program_fallback": (sum(r["program_fallback"] for r in turns), len(turns)),
            "story_state_consistency": (sum(all(r["checks"]["story_state"].values()) for r in turns), len(turns)),
            "json_parse_failure": (sum(c.get("json_parsed") is False for c in calls),
                                   sum("json_parsed" in c for c in calls)),
        }
        for metric, (count, size) in counts.items():
            assert official["metrics"][metric] == {"passed": count, "total": size}, (group, metric)
            assert csv_rows["comparison", group, metric] == (count, size)
        assert counts["first_output_compliance"] == (20 if group == "single" else 19, 20)
        assert counts["final_output_compliance"] == (20, 20)
        for name in ("input_tokens", "output_tokens"):
            value = sum(c[name] for c in calls)
            assert value == official["usage"][name]
            total_tokens += value
        assert isclose(sum(r["turn_elapsed_ms"] for r in turns), official["usage"]["turn_wall_ms"], abs_tol=0.001)
        assert isclose(sum(c["wall_ms"] for c in calls), official["usage"]["model_wall_ms"], abs_tol=0.001)
    assert total_tokens == 42145
    error = next(r for r in errors if r["source"] == "remote_candidate")
    first, repaired = error["model_calls"]
    assert error["case"] == "T02" and error["comparison_group"] == "feedback"
    assert first["json_parsed"] and first["references_player_profile"] and "无权获知" in repaired["feedback"][0]
    assert not repaired["citation_present"] and error["accepted"] and not error["program_fallback"]
    assert error["before"]["facts"]["known:guide:code"] is error["after"]["facts"]["known:guide:code"] is False
    print("12/21: 40 scored turns, 41 requests, 42,145 tokens; T02 repair checked.")


def check_story():
    folder = ROOT / "story-20261216"
    comparison = {(str(r["max_tokens"]), r["method"]): r for r in read_csv(folder / "comparison.csv")}
    for limit, total_calls, total_tokens in (("650", 32, 56139), ("2048", 28, 51146)):
        rows = read_jsonl(folder / f"{limit}-turns.jsonl")
        requests = read_jsonl(folder / f"{limit}-requests.jsonl")
        assert len(rows) == 24 and len(requests) == total_calls
        assert sum(r["total_tokens"] for r in requests) == total_tokens
        for method in ("M0", "M4", "M5", "all"):
            group = [r for r in rows if method in (r["method"], "all")]
            calls = [r for r in requests if method in (r["method"], "all")]
            reported = comparison[limit, method]
            assert len(group) == int(reported["scored_turns"]) and len(calls) == int(reported["api_requests"])
            assert sum(c["finish_reason"] == "length" for c in calls) == int(reported["truncated_requests"])
            if limit == "650":
                # The historical HTTP log has no json_parse_ok field at this limit.
                # Syntax failures remain in the original Agent errors.
                syntax_errors = sum(msg.startswith(("Expecting ", "Unterminated "))
                                    for row in group for attempt in row["agent_result"]["errors"] for msg in attempt)
            else:
                syntax_errors = sum(c.get("json_parse_ok") is False for c in calls)
            assert syntax_errors == int(reported["json_parse_failures"])
            for metric in ("legal_completion", "state_consistency", "initial_action_error", "final_action_error",
                           "illegal_acceptance", "text_consistency", "repair_success"):
                values = [r[metric] for r in group if r.get(metric) is not None]
                assert (sum(values), len(values)) == (
                    int(reported[metric + "_count"]), int(reported[metric + "_n"]),
                ), (limit, method, metric)
    interrupted = read_jsonl(folder / "2048-interrupted-requests.jsonl")
    resumed = read_jsonl(folder / "2048-requests.jsonl")
    assert Counter(r["http_status"] for r in interrupted) == {200: 7, 502: 3}
    assert [{k: v for k, v in r.items() if k != "source_run"} for r in resumed[:7]] == interrupted[:7]
    assert len(resumed[7:]) == 21
    print("12/16: 650/2048 scored requests 32/28, truncated 15/0; 3 excluded HTTP 502.")


def check_scores():
    rows = read_csv(ROOT / "role-score-summary.csv")
    for study, expected in (("robustness-20261221", (26, 26, 40, 45)), ("story-20261216", (12, 10, 16, 6))):
        selected = [r for r in rows if r["study"] == study]
        columns = ("samples", "scored", "personality_sum", "knowledge_sum")
        assert tuple(sum(int(r[col]) for r in selected) for col in columns) == expected
    print("AI-assisted score aggregates checked; private workbook sample mappings stay local.")


if __name__ == "__main__":
    check_manifest()
    check_robustness()
    check_story()
    check_scores()
