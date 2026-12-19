"""Project Eileen's working relationship from witnessed events in one snapshot."""

from dataclasses import dataclass

from .memory import Memory
from .relationship import ATTITUDES, STAGE
from .state import Action, Facts


@dataclass(frozen=True)
class Impression:
    care: int
    voice: int
    reason: str


# These are authored narrative weights, not learned probabilities. A correction
# repairs part of a breach. Later choices can still earn back cooperation.
IMPRESSIONS = {
    "pact_keep": Impression(2, 0, "你守了先核对再公开的约定。"),
    "pact_break": Impression(-2, 0, "上回你没等我核对就公开了抄本。"),
    "pact_repair": Impression(1, 0, "你肯公开更正，我记着。"),
    "edition_blank": Impression(1, 0, "那一行没看清，你就让它空着。"),
    "edition_guess": Impression(-2, 0, "那行字还没查实，你却凭印象补了上去。"),
    "edition_listen": Impression(0, 1, "你把我的不同意见留在了页边。"),
    "edition_silence": Impression(0, -2, "你划去了我的批注。"),
    "edition_sign": Impression(0, 0, "这份校记上有我们两个人的名字。"),
    "edition_recheck": Impression(4, 2, "我们重新标明了缺行和各自的意见。"),
}


def event_key(memory: Memory) -> str:
    return memory.source.rsplit(":", 1)[-1]


def shared_memories(memories: list[Memory], player: str) -> list[Memory]:
    return [m for m in memories if m.kind == "relationship"
            and m.visible_to(player) and m.visible_to("guide")]


@dataclass(frozen=True)
class Portrait:
    care: int
    voice: int
    stance: str
    response: str
    moments: tuple[Memory, ...]

    @property
    def can_sign(self) -> bool:
        return self.care >= 1 and self.voice >= 0

    @property
    def replies(self) -> list[str]:
        alternative = {
            "坚持保留异议": "一起校勘可以。先答应我，容得下两种读法。",
            "要求逐行复核": "先别急着落款，陪我把原文再对一遍，好吗？",
            "愿意共同署名": "我愿意。让我们的名字一起留在校记上吧。",
            "愿意并肩校勘": "我想听听你的读法，也请你听听我的。",
            "愿意继续合作": "下次有了新线索，还一起查吗？",
        }
        return [self.response, alternative[self.stance]]

    def focus(self, query: str) -> Memory | None:
        """Match the topic of the question, never the player's claimed outcome."""
        topics = (
            (("更正前", "更正之前", "违约", "失约", "提前公开"), ("pact_break", "pact_keep")),
            (("更正", "纠错", "补救"), ("pact_repair",)),
            (("重校前", "重校之前"), ("edition_listen", "edition_silence")),
            (("重校", "重新校对"), ("edition_recheck",)),
            (("批注", "异议", "意见", "发言", "页边"), ("edition_listen", "edition_silence")),
            (("缺行", "缺字", "空白", "补写", "留空", "那一行"), ("edition_blank", "edition_guess")),
            (("履约", "守约", "兑现", "先核对"), ("pact_keep", "pact_break")),
            (("落款", "已经署名", "署过名"), ("edition_sign",)),
        )
        for terms, keys in topics:
            if any(term in query for term in terms):
                return next((m for m in reversed(self.moments) if event_key(m) in keys), None)
        return None

    def reasons(self, query: str) -> list[Memory]:
        """Explain a choice in chronological order without dropping the queried event."""
        if not self.moments:
            return []
        focus = self.focus(query)
        latest = self.moments[-1]
        selected = {latest.id}
        if focus:
            selected.add(focus.id)
        # Include the decisive setback and the repair associated with it.
        for moment in reversed(self.moments):
            impact = IMPRESSIONS[event_key(moment)]
            if impact.care < 0 or impact.voice < 0:
                selected.add(moment.id)
                break
        if event_key(latest) == "edition_sign":
            selected.update(m.id for m in self.moments if event_key(m) == "edition_recheck")
        elif event_key(latest) == "edition_listen" and self.can_sign:
            selected.update(m.id for m in self.moments if event_key(m) in ("pact_keep", "edition_blank"))
        if any(m.id in selected and event_key(m) == "pact_break" for m in self.moments):
            selected.update(m.id for m in self.moments if event_key(m) == "pact_repair")
        if len(selected) == 1 and len(self.moments) > 1:
            selected.add(self.moments[-2].id)
        return [m for m in self.moments if m.id in selected]


def portrait(stage: str, shared: list[Memory]) -> Portrait:
    moments = tuple(m for m in shared if event_key(m) in IMPRESSIONS)
    care = sum(IMPRESSIONS[event_key(m)].care for m in moments)
    voice = sum(IMPRESSIONS[event_key(m)].voice for m in moments)
    stance, response = ATTITUDES[stage]
    if any(event_key(m).startswith("edition_") for m in moments):
        if event_key(moments[-1]) == "edition_sign":
            stance, response = "愿意继续合作", "下次校勘，我还想和你一起。"
        elif voice < 0:
            stance, response = "坚持保留异议", "我愿意当面核对，但我的批注得留下。"
        elif care < 1:
            stance, response = "要求逐行复核", "我还不放心。先陪我把缺的那一行重新核过。"
        elif voice > 0 or any(event_key(m) == "edition_recheck" for m in moments):
            stance, response = "愿意共同署名", "我愿意和你一起署名。各自有疑问的地方，也一并写下吧。"
        else:
            stance, response = "愿意并肩校勘", "我愿意继续。我们把各自的看法都写在页边吧。"
    return Portrait(care, voice, stance, response, moments)


def edition_choices(facts: Facts, player: str, view: Portrait) -> tuple[str, list[Action]]:
    """Expose a single decision at a time. Its alternatives expire together."""
    if facts[STAGE] not in ("kept", "repaired") or "edition:signed" in facts:
        return "", []
    together = {f"at:{player}": "entry", "alive:guide": True, "at:guide": "entry"}

    def choice(key: str, label: str, field: str, event: str, reply: str) -> Action:
        return Action("edition_" + key, "talk", "guide", label, (), together,
                      {"edition:" + field: key}, event, reply)

    if "edition:gap" not in facts:
        return "钟声抄本有一行被水洇开了。艾琳问你，校本上该怎么写？", [
            choice("blank", "留空，标注待考", "gap", "你把看不清的一行留空，标为待考。", "空着也好，别让猜测变成原文。"),
            choice("guess", "凭印象补写缺行", "gap", "你凭印象补写了尚未核实的缺行。", "那行字，你真的看清了吗？"),
        ]
    if "edition:margin" not in facts:
        return "艾琳在页边写下了另一种读法。定稿时，你会怎样处理这条异议？", [
            choice("listen", "保留艾琳的批注", "margin", "你保留了艾琳写在页边的异议。", "谢谢你肯让两种读法并排留着。"),
            choice("silence", "划去页边的异议", "margin", "你划去了艾琳的批注。", "你可以不同意我。可那句话，是我写的。"),
        ]
    if not view.can_sign and "edition:checked" not in facts:
        return "艾琳还不愿署名。你们可以重校这一页，保留疑点和分歧。", [
            choice("recheck", "与艾琳重校并恢复异议", "checked", "你和艾琳重校了缺行，标明待考，并列保留各自的意见。",
                   "这一次，读者能分清原文和我们的判断了。"),
        ]
    return "艾琳愿意与你在校记上共同署名。", [
        choice("sign", "与艾琳共同署名", "signed", "你和艾琳在校记上共同署名。", "往后要是查到新证据，我们再一起改。"),
    ]
