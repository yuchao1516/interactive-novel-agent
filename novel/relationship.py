"""The castle pact: authored transitions and shared memories with event sources."""

from .state import Action, Facts

STAGE = "relationship:pact"
REFLECT = "pact_reflect"
CONSULT = "pact_consult"
LABELS = {
    "unmade": "尚未约定",
    "promised": "约定在先",
    "kept": "按约核对",
    "broken": "约定被打破",
    "repaired": "已公开更正",
}

ATTITUDES = {
    "unmade": ("先核对再考虑", "我可以先和你核对抄本。等有了依据，再谈怎么处理。"),
    "promised": ("愿意一起核对", "我愿意和你一起查，但我们说好了，先核对，再公开。"),
    "kept": ("愿意继续合作", "我愿意继续和你核查。上次我们按约做了，这次也先核对，再公开。"),
    "broken": ("谨慎，只愿当面核对", "可以当面一起核对。上次抄本未经核对就公开了，这次先把查证做完。"),
    "repaired": ("愿意重新合作，先确认出处", "我愿意再和你核对。更正已经留下了，我们先一起确认出处。"),
}


def reflect_target(request: str) -> str | None:
    """Return the authored event requested by a supported recall question."""
    if any(word in request for word in ("记得", "回顾", "回忆", "当时", "当初", "怎么处理", "怎么做")):
        if any(word in request for word in ("重校", "重新校对")):
            return "edition_recheck"
        if any(word in request for word in ("批注", "异议", "页边")):
            return "margin"
        if any(word in request for word in ("缺行", "缺字", "缺失的一行", "补写")):
            return "gap"
        if "署名" in request:
            return "edition_sign"
    pact_terms = ("约定", "约好", "答应", "承诺")
    mentions_pact = any(term in request for term in pact_terms)
    if mentions_pact and any(term in request for term in ("最初", "当初", "起初")):
        return "pact_make"

    outcome_markers = ("后来", "之后", "最终", "结果", "后续")
    outcome_actions = ("处理", "处置", "怎么做", "发生", "履行", "遵守", "张贴", "公开", "核对")
    mentions_pact_record = mentions_pact or any(term in request for term in ("抄本", "公告板", "共同经历"))
    if (mentions_pact_record and any(marker in request for marker in outcome_markers)
            and any(action in request for action in outcome_actions)):
        return "outcome"

    if "回顾" in request and any(term in request for term in ("约定", "共同经历")):
        return "current"

    initial_terms = ("我们的", "记得", "什么", "内容", "是否", "吗", "?", "？")
    if mentions_pact and any(term in request for term in initial_terms):
        return "pact_make"
    return None


def outcome_action(stage: str) -> str | None:
    return {
        "kept": "pact_keep",
        "broken": "pact_break",
        "repaired": "pact_repair",
    }.get(stage)


def current_action(stage: str) -> str | None:
    return {
        "promised": "pact_make",
        "kept": "pact_keep",
        "broken": "pact_break",
        "repaired": "pact_repair",
    }.get(stage)


def pact_actions(together: Facts) -> list[Action]:
    return [
        Action("pact_make", "talk", "guide", "答应艾琳先核对抄本", ("答应核对", "约定先核对"),
               {**together, STAGE: "unmade"}, {STAGE: "promised"},
               "你和艾琳约定，先核对钟声抄本，再公开其中的记录。",
               "好。核对之前，我们都把它当作待查的线索。"),
        Action("pact_keep", "talk", "guide", "按约和艾琳核对抄本", ("按约核对", "履行约定"),
               {**together, STAGE: "promised"}, {STAGE: "kept"},
               "你按约与艾琳核对抄本，再把核实的记录贴上门厅公告板。",
               "这份记录可以引用了。把出处也写上吧。"),
        Action("pact_break", "talk", "guide", "跳过核对，先公开抄本", ("提前公开抄本", "违背约定"),
               {**together, STAGE: "promised"}, {STAGE: "broken"},
               "你把未经核对的抄本直接贴上公告板。艾琳当面指出它仍待查证。",
               "先把未经核对写清楚。有人会把抄本当成定论。"),
        Action("pact_repair", "talk", "guide", "与艾琳核对并公开更正", ("公开更正", "补救约定"),
               {**together, STAGE: "broken"}, {STAGE: "repaired"},
               "你和艾琳核对抄本，并在公告板留下带出处的更正。",
               "更正我看见了。把原记录和更正一起留下，方便后来的人查证。"),
        Action(REFLECT, "talk", "guide", "请艾琳回顾约定", ("回顾约定", "还记得我们的约定", "怎么看待我们的约定"),
               together, dialogue="眼下我没有能引用的共同记录。"),
        Action(CONSULT, "talk", "guide", "问艾琳是否愿意继续核查抄本",
               ("愿意继续核查抄本", "愿意把那份抄本交给我"), together),
    ]


def stage_label(facts: Facts) -> str:
    return LABELS[facts[STAGE]]
