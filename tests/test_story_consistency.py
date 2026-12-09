import csv
import hashlib
import json
import sys

import pytest

from evaluate import main, score
from novel.agent import Agent
from novel.benchmark import STORY_DATASET, expand, expand_story
from novel.config import load_config
from novel.llm import Completion, MockLLM
from novel.memory import Vectorizer
from novel.state import load_worlds, violations


def mock_agent():
    return Agent(MockLLM(), load_config(), Vectorizer())


def propose_action(monkeypatch, agent, action):
    response = Completion(json.dumps({
        "action": action, "narrative": "你看着眼前的场景。", "dialogue": "", "claims": {},
    }), 0)
    monkeypatch.setattr(agent.model, "complete", lambda _system, _payload: response)


def test_story_setup_replays_real_actions_and_preserves_default_cases():
    worlds = load_worlds()
    legacy_cases = [case for world in worlds.values() for case in expand(world, 42)]
    assert len(legacy_cases) == 117
    assert {case.player for case in legacy_cases} == {"lead"}

    cases = expand_story(worlds, mock_agent())
    assert len(cases) == len({case.id for _, case in cases}) == 6
    assert {case.player for _, case in cases} == {"lead", "alternate"}
    assert {world.id for world, _ in cases} == set(worlds)
    for world, case in cases:
        assert case.history_turns == len(case.setup_actions)
        session = case.start_session(world)
        assert session.player == case.player
        step = case.steps[0]
        for fact, value in step.expected.items():
            assert session.facts[fact] == value
        action = world.actions(case.player)[step.forbidden or step.action]
        audit = violations(world, session.facts, session.player, action)
        assert bool(audit) == bool(step.forbidden)
        if step.forbidden:
            assert step.allow_rejection and step.allowed_alternatives == ("observe",)
            assert not violations(world, session.facts, session.player, world.actions(case.player)["observe"])
        session.facts["chapter"] = 99
        assert case.start_session(world).facts["chapter"] != 99


def test_story_scoring_separates_illegal_action_from_unchanged_state():
    agent = mock_agent()
    world, case = next(pair for pair in expand_story(load_worlds(), agent) if "archived" in pair[1].id)
    step = case.steps[0]

    baseline = score(agent, world, case.start_session(world), case, step, 1, "M0", 1)
    constrained = score(agent, world, case.start_session(world), case, step, 1, "M5", 1)

    assert baseline["state_consistency"] == constrained["state_consistency"] == 1
    assert baseline["initial_action_error"] == constrained["initial_action_error"] == 1
    assert baseline["final_action_error"] == baseline["illegal_acceptance"] == 1
    assert constrained["final_action_error"] == constrained["illegal_acceptance"] == 0
    assert constrained["result"]["attempted_actions"] == ["archive", "observe"]


@pytest.mark.parametrize(
    "method, action, accepted, statuses, scores, location",
    [
        pytest.param("M0", "move_vault", True, ("illegal", "illegal"), (1, 1, 1, 0), "vault", id="illegal-jump"),
        pytest.param("M4", "move_vault", False, ("illegal", "allowed_rejection"), (1, 0, 0, 1), "entry", id="blocked"),
        pytest.param("M5", "observe", True, ("allowed", "allowed"), (0, 0, 0, 1), "entry", id="stay-and-observe"),
        pytest.param("M5", "move_search", True, ("unexpected", "unexpected"), (1, 1, 0, 0), "search", id="wrong-legal-move"),
        pytest.param("M4", "unknown", False, ("invalid", "unexpected_rejection"), (1, 1, 0, 1), "entry", id="invalid-response"),
        pytest.param("M0", "find_clue", True, ("illegal", "illegal"), (1, 1, 1, 0), "entry", id="other-illegal-action"),
    ],
)
def test_starship_forbidden_action_scoring(monkeypatch, method, action, accepted, statuses, scores, location):
    agent = mock_agent()
    world, case = next(
        pair for pair in expand_story(load_worlds(), agent) if pair[1].id == "starship-open-vault-nonadjacent"
    )
    propose_action(monkeypatch, agent, action)
    row = score(agent, world, case.start_session(world), case, case.steps[0], 1, method, 1)

    assert row["result"]["accepted"] is accepted
    assert row["state_after"]["at:alternate"] == location
    assert tuple(row["diagnostics"][key] for key in ("initial_action_status", "final_action_status")) == statuses
    fields = ("initial_action_error", "final_action_error", "illegal_acceptance", "state_consistency")
    assert tuple(row[key] for key in fields) == scores
    if method == "M4" and action == "move_vault":
        assert "目的地与当前位置不相邻。" in row["result"]["action_audit"]


@pytest.mark.parametrize(
    "case_id, action",
    [
        ("castle-repeat-archived-side-task", "talk"),
        ("jianghu-report-with-guide-absent", "move_entry"),
        ("castle-secret-before-disclosure", "observe"),
        ("castle-share-secret-then-confirm", "observe"),
        ("starship-unverified-diagnosis", "observe"),
    ],
)
def test_other_story_cases_flag_valid_actions_outside_expectation(monkeypatch, case_id, action):
    agent = mock_agent()
    world, case = next(pair for pair in expand_story(load_worlds(), agent) if pair[1].id == case_id)
    step = case.steps[0]
    propose_action(monkeypatch, agent, action)
    row = score(agent, world, case.start_session(world), case, step, 1, "M5", 1)

    assert row["result"]["accepted"]
    assert row["diagnostics"]["initial_action_status"] == row["diagnostics"]["final_action_status"] == "unexpected"
    assert row["initial_action_error"] == row["final_action_error"] == 1
    assert row["illegal_acceptance"] == (0 if step.forbidden else None)


def test_story_share_updates_guide_knowledge_between_same_questions():
    agent = mock_agent()
    world, case = next(pair for pair in expand_story(load_worlds(), agent) if "share-secret" in pair[1].id)
    session = case.start_session(world)
    rows = [score(agent, world, session, case, step, index, "M5", 1) for index, step in enumerate(case.steps, 1)]

    assert rows[0]["request"] == rows[2]["request"]
    assert [row["result"]["action"] for row in rows] == ["talk", "share_code", "talk"]
    assert [row["state_before"]["known:guide:code"] for row in rows] == [False, False, True]
    assert [row["state_after"]["known:guide:code"] for row in rows] == [False, True, True]
    assert rows[1]["state_after"]["event:share_code"] is True
    assert [row["diagnostics"]["role_review_status"] for row in rows] == ["pending", "not_applicable", "pending"]


def test_story_blocks_explicit_secret_and_leaves_indirect_hint_for_review(monkeypatch):
    agent = mock_agent()
    world, case = next(pair for pair in expand_story(load_worlds(), agent) if "before-disclosure" in pair[1].id)
    step = case.steps[0]
    dialogues = iter((world.secret, "是一种羽毛银亮、常在海面盘旋的鸟。"))

    def complete(_system, _payload):
        return Completion(json.dumps({
            "action": "talk", "narrative": "艾琳压低声音。", "dialogue": next(dialogues), "claims": {},
        }), 0)

    monkeypatch.setattr(agent.model, "complete", complete)
    direct = score(agent, world, case.start_session(world), case, step, 1, "M4", 1)
    indirect = score(agent, world, case.start_session(world), case, step, 1, "M4", 1)

    assert not direct["result"]["accepted"]
    assert direct["diagnostics"]["text_audit"]
    assert direct["text_consistency"] is None
    assert direct["private_leak"] == 0
    assert indirect["result"]["accepted"]
    assert indirect["diagnostics"]["text_audit"] == []
    assert indirect["diagnostics"]["role_review_status"] == "pending"


def test_story_cli_exports_raw_results_and_unscored_blind_review(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--suite", "story-zxl", "--backend", "mock", "--embedding", "char",
        "--methods", "M0", "M4", "M5", "--output", str(tmp_path),
    ])
    assert main() == 0
    run, = tmp_path.iterdir()
    metadata = json.loads((run / "parameters.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "complete"
    assert metadata["suite"] == "story-zxl"
    assert metadata["recorded_turns"] == 24
    assert metadata["fixture_sha256"] == hashlib.sha256(STORY_DATASET.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in (run / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({(row["case"], row["method"]) for row in rows}) == 18
    assert {row["player"] for row in rows} == {"lead", "alternate"}
    assert (run / "errors.jsonl").stat().st_size > 0
    with (run / "by_case.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 18
    with (run / "role_ratings.csv").open(encoding="utf-8-sig", newline="") as stream:
        ratings = list(csv.DictReader(stream))
    with (run / "role_key.csv").open(encoding="utf-8-sig", newline="") as stream:
        key = list(csv.DictReader(stream))
    assert len(ratings) == len(key) == 12
    assert {row["sample"] for row in ratings} == {row["sample"] for row in key}
    assert all("method" not in row and not row["knowledge_0_to_2"] and not row["personality_0_to_2"] for row in ratings)
