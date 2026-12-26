import io
import json
from urllib.error import HTTPError

import pytest

import novel.llm
from novel.config import load_config
from scripts.evaluate_robustness_zxl import DATA, SAMPLE_COUNTS, failed_checks, main, run_case, write_archive

CASES = json.loads(DATA.read_bytes())


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_story_robustness_case(case, tmp_path):
    rows = run_case(case, load_config(), tmp_path / "story.sqlite3")
    assert any(row["phase"] == "scored" for row in rows)
    assert not [(row["step"], row.get("replay_error"), failed_checks(row)) for row in rows if failed_checks(row)]


def test_archive_keeps_rejected_output_separate_from_failed_checks(tmp_path):
    dataset = DATA.read_bytes()
    config = load_config()
    rows = [row for case in CASES for row in run_case(case, config, tmp_path / f"{case['id']}.sqlite3")]
    summary = write_archive(tmp_path / "archive", rows, dataset, config)
    evidence = [json.loads(line) for line in (tmp_path / "archive" / "errors.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]
    assert not summary["failed_rows"]
    injected = {row["case"]: row for row in evidence if row.get("fault_injection")}
    assert set(injected) == {"P03", "K04", "T02"}
    assert injected["P03"]["accepted"] and not injected["P03"]["program_fallback"]
    assert all(injected[case]["model_calls"] and not injected[case]["accepted"] for case in ("K04", "T02"))
    assert {rows[number - 1]["case"] for number in summary["precondition_rejection_rows"]} == {"K03"}
    assert len(summary["role_review_pending_rows"]) == 4
    metrics = summary["metrics_by_group"]
    assert metrics["injected_fault"]["feedback_repair_success"] == {"passed": 1, "total": 3}
    assert metrics["mock"]["program_fallback"]["passed"] > 0
    assert metrics["mock"]["final_output_compliance"] == metrics["mock"]["first_output_compliance"]
    assert metrics["no_model"]["first_output_compliance"]["total"] == 0


def test_mock_comparison_preserves_local_controls(tmp_path, monkeypatch):
    def unexpected_remote(*args, **kwargs):
        pytest.fail("Mock comparison constructed the remote client")

    monkeypatch.setattr("scripts.evaluate_robustness_zxl.RemoteLLM", unexpected_remote)
    output = tmp_path / "comparison"
    assert main(["--backend", "mock", "--output", str(output)]) is False
    rows = [json.loads(line) for line in (output / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for group, calls in (("single", 20), ("feedback", 40)):
        sampled = [row for row in rows if row.get("backend") == "comparison" and row["comparison_group"] == group]
        assert len(sampled) == sum(SAMPLE_COUNTS.values()) == 20
        assert all(row["phase"] == "scored" and row["sample_eligible"] and not row["fault_injection"] for row in sampled)
        assert {row["case"] for row in sampled} == set(SAMPLE_COUNTS)
        group_result = summary["comparison_results"][group]
        assert group_result["usage"]["model_calls"] == calls
        assert group_result["usage"]["input_tokens"] is None
        assert group_result["metrics"]["program_fallback"] == {"passed": 10, "total": 20}
    injections = [row for row in rows if row.get("fault_injection")]
    assert len(injections) == 6
    assert all(row["backend"] == "scripted" for row in injections)


def test_remote_comparison_uses_client_contract_without_network(tmp_path, monkeypatch):
    captured = []

    class LocalResponseOpener:
        def open(self, request, timeout):
            body = json.loads(request.data)
            payload = json.loads(body["messages"][1]["content"])
            captured.append((body, payload, timeout))
            text = json.dumps(payload["verified_recap"]) if payload.get("feedback") else "{"
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            }).encode())

    monkeypatch.setattr(novel.llm, "load_dotenv", lambda path: None)
    monkeypatch.setattr(novel.llm, "build_opener", lambda *handlers: LocalResponseOpener())
    monkeypatch.setenv("NOVEL_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("NOVEL_MODEL", "deepseek-contract-model")
    monkeypatch.setenv("NOVEL_API_KEY", "synthetic-test-fixture")
    monkeypatch.setenv("NOVEL_JSON_MODE", "1")
    out = tmp_path / "contract"
    assert main(["--backend", "remote", "--cases", "M04", "P03", "T03", "--min-request-interval", "0",
                 "--top-p", "1", "--thinking", "enabled", "--expected-model", "deepseek-contract-model",
                 "--expected-host", "example.invalid", "--output", str(out)]) is False
    assert len(captured) == 6
    assert sum(bool(payload.get("feedback")) for _, payload, _ in captured) == 2
    assert all(body["max_tokens"] == 2048 and body["temperature"] == 0 and body["top_p"] == 1
               and body["thinking"] == {"type": "enabled"} and timeout == 45
               and body["response_format"] == {"type": "json_object"} for body, _, timeout in captured)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["comparison"]["local_only_cases"] == ["P03", "T03"]
    assert summary["comparison"]["thinking"] == "enabled" and summary["comparison"]["top_p"] == 1
    assert all(group["config"]["network_retries"] == 0 for group in summary["comparison"]["groups"].values())
    for group, calls, counts in (("single", 2, {"passed": 0, "total": 0}),
                                 ("feedback", 4, {"passed": 2, "total": 2})):
        results = summary["comparison_results"][group]
        assert results["metrics"]["feedback_repair_success"] == counts
        assert results["metrics"]["first_output_compliance"] == {"passed": 0, "total": 2}
        assert results["usage"]["model_calls"] == results["usage"]["calls_with_reported_usage"] == calls
        assert results["usage"]["input_tokens"] == 11 * calls
        assert results["usage"]["output_tokens"] == 7 * calls
        assert results["usage"]["model_wall_ms"] >= 0
        assert results["metrics"]["json_parse_failure"] == {"passed": 2, "total": calls}


def test_remote_run_pauses_after_consecutive_interface_errors(tmp_path, monkeypatch):
    request_count = 0

    class FailingOpener:
        def open(self, request, timeout):
            nonlocal request_count
            request_count += 1
            if request_count > 1:
                raise HTTPError(request.full_url, 502, "test bad gateway", {}, io.BytesIO())
            payload = json.loads(json.loads(request.data)["messages"][1]["content"])
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": json.dumps(payload["verified_recap"])}}],
            }).encode())

    monkeypatch.setattr(novel.llm, "load_dotenv", lambda path: None)
    monkeypatch.setattr(novel.llm, "build_opener", lambda *handlers: FailingOpener())
    monkeypatch.setenv("NOVEL_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("NOVEL_MODEL", "deepseek-contract-model")
    monkeypatch.setenv("NOVEL_API_KEY", "synthetic-test-fixture")
    monkeypatch.setenv("NOVEL_JSON_MODE", "1")
    out = tmp_path / "partial"
    assert main(["--backend", "remote", "--cases", "M01", "M02", "M04",
                 "--min-request-interval", "0", "--output", str(out)]) is True
    assert request_count == 3
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["comparison"]["paused"] == {
        "reason": "two_consecutive_interface_errors", "group": "single", "case": "M04", "requests": 3,
    }
    assert summary["comparison_results"]["single"]["observed_sample_turns"] == 3
    assert summary["comparison_results"]["single"]["metrics"]["json_parse_failure"] == {"passed": 0, "total": 1}
    assert summary["comparison_results"]["feedback"]["observed_sample_turns"] == 0
    errors = [json.loads(line) for line in (out / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["case"] for row in errors if row.get("model_error")] == ["M02", "M04"]
