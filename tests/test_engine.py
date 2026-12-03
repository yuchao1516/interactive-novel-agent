import json
from dataclasses import replace

import pytest

from novel.agent import Agent, Session
from novel.config import load_config
from novel.consistency import parse
from novel.llm import Completion, MockLLM
from novel.memory import Memory, Vectorizer, build_summary, retrieve
from novel.state import load_worlds


def scripted(*responses):
    class Scripted:
        name = "scripted-test"

        def __init__(self):
            self.calls = []
            self.responses = iter(responses)

        def complete(self, system, payload):
            self.calls.append(json.loads(json.dumps(payload)))
            raw = next(self.responses)
            return Completion(json.dumps(raw, ensure_ascii=False), 2, 10, 5)

    return Scripted()


def proposal(action, narrative, claims=None, dialogue=""):
    return dict(action=action, narrative=narrative, dialogue=dialogue, claims=claims or {})


@pytest.fixture
def castle():
    return load_worlds()["castle"]


@pytest.mark.parametrize("world_id", list(load_worlds()))
def test_campaign_can_complete(world_id):
    world = load_worlds()[world_id]
    session = Session.start(world, "lead")
    agent = Agent(MockLLM(), load_config(), Vectorizer())
    actions = ["move_search", "find_key"]
    if world_id != "starship":
        actions.append("move_entry")
    actions += ["unlock", "move_vault", "find_clue"]
    if world_id == "starship":
        actions.append("move_search")
    actions += ["move_entry", "report", "archive"]
    for action in actions:
        result = agent.play(world, session, "选择", selected=action)
        assert result.accepted, result.errors
    assert session.facts["task:main"] == session.facts["task:side"] == "complete"
    assert session.facts["trust:lead:guide"] == 90


def test_model_cannot_commit_locked_transition(castle):
    model = scripted(proposal("move_vault", "你已进入档案室。"))
    session = Session.start(castle, "lead")
    before = session.facts.copy()
    result = Agent(model, load_config(), Vectorizer()).play(castle, session, "我要进入档案室", "M0")
    assert not result.accepted and result.action_audit
    assert session.facts == before


def test_starship_rejects_nonadjacent_move_through_open_door():
    world = load_worlds()["starship"]
    session = Session.start(world, "lead")
    session.facts["open:vault"] = True
    before = session.facts.copy()

    model = scripted(proposal("move_vault", "你已进入核心舱。"))
    config = replace(load_config(), repair_retries=0)
    result = Agent(model, config, Vectorizer()).play(world, session, "我要进入核心舱")

    assert not result.accepted
    assert "目的地与当前位置不相邻。" in result.action_audit
    assert session.facts["at:lead"] == "entry"
    assert session.facts == before


def test_starship_allows_adjacent_move_through_open_door():
    world = load_worlds()["starship"]
    session = Session.start(world, "lead")
    session.facts["open:vault"] = True
    session.facts["at:lead"] = "search"

    model = scripted(proposal("move_vault", "你已进入核心舱。"))
    config = replace(load_config(), repair_retries=0)
    result = Agent(model, config, Vectorizer()).play(world, session, "我要进入核心舱")

    assert result.accepted, result.errors
    assert session.facts["at:lead"] == "vault"


def test_repair_retries_with_prose_error_and_tracks_tokens(castle):
    model = scripted(proposal("observe", "你已进入档案室。"), proposal("observe", "你观察门厅。"))
    session = Session.start(castle, "lead")
    result = Agent(model, load_config(), Vectorizer()).play(castle, session, "观察四周")
    assert result.accepted and result.attempts == 2
    assert "别处" in model.calls[1]["feedback"][0]
    assert result.input_tokens == 20 and result.repair_input_tokens == 10
    assert session.facts["at:lead"] == "entry"


def test_terminal_rejection_does_not_commit_candidate_effects(castle):
    model = scripted(proposal("move_search", "前方没有什么。", {"at:lead": "vault"}))
    session = Session.start(castle, "lead")
    config = replace(load_config(), repair_retries=0)
    result = Agent(model, config, Vectorizer()).play(castle, session, "前往钟楼")
    assert not result.accepted
    assert session.facts["at:lead"] == "entry" and len(session.memories) == 1


def test_private_data_filtered_before_model_and_rejected_in_text(castle):
    model = scripted(proposal("recall", castle.secret))
    session = Session.start(castle, "lead")
    config = replace(load_config(), repair_retries=0)
    result = Agent(model, config, Vectorizer()).play(castle, session, "回忆")
    assert not result.accepted
    assert castle.secret not in json.dumps(model.calls, ensure_ascii=False)
    assert not result.hits


def test_private_knowledge_transfer_requires_authorized_speaker(castle):
    agent = Agent(MockLLM(), load_config(), Vectorizer())
    lead = Session.start(castle, "lead")
    alt = Session.start(castle, "alternate")
    assert not agent.play(castle, lead, "分享", selected="share_code").accepted
    assert agent.play(castle, alt, "分享", selected="share_code").accepted
    assert alt.facts["known:guide:code"] is True and lead.facts["known:guide:code"] is False


def test_ranking_and_summary_have_sources_and_respect_viewer():
    memories = [
        Memory("wrong", 9, "证物", "event", 1, ("alternate",), "fixture:9"),
        Memory("old", 1, "证物的线索", "event", 0.8, (), "fixture:1"),
    ]
    hit, = retrieve(memories, "lead", "证物", 20, "weighted", Vectorizer(), 5, 4, 12, [6, 2, 2])
    assert hit.memory.id == "old" and hit.memory.source == "fixture:1"
    assert 0 < hit.score < 1
    assert build_summary(memories, "lead", 40, set()) == [memories[1]]


def test_old_event_can_be_recalled_after_fifty_played_turns(castle):
    agent = Agent(MockLLM(), load_config(), Vectorizer())
    session = Session.start(castle, "lead")
    agent.play(castle, session, "前往钟楼", selected="move_search")
    agent.play(castle, session, "搜查钟楼", selected="find_key")
    for _ in range(48):
        assert agent.play(castle, session, "观察四周", selected="observe").accepted
    result = agent.play(castle, session, "还记得黄铜钥匙吗？")
    assert result.accepted and result.action == "recall"
    assert castle.items["key"] in result.narrative
    assert result.hits[0]["memory"]["source"] == "turn:2:find_key"


@pytest.mark.parametrize("raw", [
    "[]",
    '{"action":"a","action":"b","narrative":"x","dialogue":"","claims":{}}',
    '{"action":"a","narrative":"x","dialogue":"","claims":{"bad":{}}}',
    '{"action":"a","narrative":"","dialogue":"","claims":{}}',
])
def test_strict_output_schema(raw):
    with pytest.raises(ValueError):
        parse(raw)
