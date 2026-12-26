import json
from dataclasses import replace

import pytest

from novel.agent import Agent, Session
from novel.config import load_config
from novel.consistency import unsupported_absence_errors
from novel.llm import Completion
from novel.memory import Vectorizer
from novel.state import load_worlds


@pytest.mark.parametrize(("dialogue", "fallback"), [
    ("海湾尽头的格林堡在暴风雨之夜关闭了吊桥。", False),
    ("吊桥是在暴风雨期间关闭的。", True),
    ("账册烧了三本。", True),
    ("我不知道。我们可以一起核查。", False),
])
def test_free_input_checks_dialogue_before_delivery(dialogue, fallback):
    class Scripted:
        name = "fixture"

        def complete(self, system, payload):
            assert "talk_evidence" in payload
            assert not any(m["id"] == "profile-code" for m in payload["profile_memory"])
            return Completion(json.dumps({"action": "talk", "narrative": "杜撰旁白。",
                                          "dialogue": dialogue, "claims": {}}, ensure_ascii=False), 0)

    world = load_worlds()["castle"]
    session = Session.start(world, "alternate", relationship_story=True)
    before = session.facts.copy()
    config = replace(load_config(), repair_retries=0)
    result = Agent(Scripted(), config, Vectorizer()).play(world, session, "请与艾琳交谈")
    assert result.accepted and result.action == "talk"
    assert result.grounding_fallback is fallback
    assert result.dialogue == ("我不能确认。我们可以一起核查。" if fallback else dialogue)
    assert result.narrative == "艾琳听完你的问题。"
    assert session.facts == before
    if fallback:
        assert any("台词缺少可逐字核对的依据" in reason for batch in result.errors for reason in batch)


@pytest.mark.parametrize(("dialogue", "verdict", "fallback"), [
    ("吊桥在风雨之夜关闭了。", {"supported": True, "responsive": True, "answerable": True, "evidence_quote": "暴风雨之夜关闭了吊桥", "reason": "同义改写"}, False),
    ("海湾尽头的格林堡在暴风雨之夜关闭了吊桥。", {"supported": True, "responsive": False, "answerable": False, "evidence_quote": "", "reason": "未回答签名问题"}, True),
    ("钟声提前了十分钟。", {"supported": False, "responsive": True, "answerable": False, "evidence_quote": "", "reason": "没有具体分钟数"}, True),
    ("吊桥在风雨之夜关闭了。", {"supported": "true", "responsive": True, "answerable": True, "evidence_quote": "暴风雨之夜关闭了吊桥", "reason": "格式错误"}, True),
    ("吊桥在风雨之夜关闭了。", {"supported": True, "responsive": True, "answerable": True, "evidence_quote": "不存在的引用", "reason": "错误原文"}, True),
    ("我从不记录不存在的密码。", {"supported": True, "responsive": True, "answerable": False, "evidence_quote": "", "reason": "错误放行"}, True),
    ("我不能确认。", {"supported": False, "responsive": True, "answerable": False, "evidence_quote": "", "reason": "没有答案"}, False),
])
def test_semantic_review_controls_visible_output(dialogue, verdict, fallback):
    class Candidate:
        name = "candidate"
        def complete(self, system, payload):
            return Completion(json.dumps({"action": "talk", "narrative": "无关旁白",
                                          "dialogue": dialogue, "claims": {}}, ensure_ascii=False), 0)

    class Judge:
        name = "judge"
        def complete(self, system, payload):
            assert payload["candidate_dialogue"] == dialogue
            assert "银鸥" not in json.dumps(payload, ensure_ascii=False)
            return Completion(json.dumps(verdict, ensure_ascii=False), 0)

    world = load_worlds()["castle"]
    session = Session.start(world, "alternate", relationship_story=True)
    config = replace(load_config(), repair_retries=0)
    result = Agent(Candidate(), config, Vectorizer(), dialogue_verifier=Judge()).play(
        world, session, "请与艾琳交谈，桥怎么样了？")
    assert result.accepted and result.grounding_fallback is fallback
    assert result.dialogue == ("我不能确认。我们可以一起核查。" if fallback else dialogue)
    assert len(result.grounding_reviews) == 1
    if fallback:
        assert any("台词证据核验" in reason for batch in result.errors for reason in batch)


def test_absence_of_evidence_is_not_evidence_of_absence():
    class Candidate:
        name = "candidate"
        def complete(self, system, payload):
            return Completion(json.dumps({"action": "talk", "narrative": "艾琳回答。",
                                          "dialogue": "档案室没有登记过绿伞。", "claims": {}}, ensure_ascii=False), 0)

    class MisleadingJudge:
        name = "judge"
        def complete(self, system, payload):
            pytest.fail("无依据的不存在声明应在模型核验之前被拦截")

    world = load_worlds()["castle"]
    session = Session.start(world, "alternate", relationship_story=True)
    config = replace(load_config(), repair_retries=0)
    result = Agent(Candidate(), config, Vectorizer(), dialogue_verifier=MisleadingJudge()).play(
        world, session, "请与艾琳交谈，是否登记了绿伞？")
    assert result.accepted and result.grounding_fallback
    assert "不能确认" in result.dialogue
    assert any("缺少支持不存在的依据" in reason for batch in result.errors for reason in batch)


def test_feedback_cannot_change_selected_talk_to_observe():
    class Candidate:
        name = "candidate"
        def __init__(self):
            self.calls = 0
        def complete(self, system, payload):
            self.calls += 1
            if self.calls == 1:
                response = {"action": "talk", "narrative": "艾琳回答。", "dialogue": "账册烧了十本。", "claims": {}}
            else:
                assert payload["selected_action"] == "talk"
                response = {"action": "observe", "narrative": "观察。", "dialogue": "", "claims": {}}
            return Completion(json.dumps(response, ensure_ascii=False), 0)

    world = load_worlds()["castle"]
    session = Session.start(world, "alternate", relationship_story=True)
    before = session.facts.copy()
    config = replace(load_config(), repair_retries=1)
    result = Agent(Candidate(), config, Vectorizer()).play(world, session, "请与艾琳交谈")
    assert not result.accepted
    assert result.attempted_actions == ["talk", "observe"]
    assert session.facts == before


@pytest.mark.parametrize("dialogue", [
    "账本未在现存记录中载明。",
    "抽屉里的信没有署名，也未标注发信城。",
    "我从未听你提过密押。",
    "我从未在现存档案中见过相关记录。",
])
def test_absence_claims_require_direct_support(dialogue):
    assert unsupported_absence_errors(dialogue, ["家族正在销毁潮汐税账。"])
