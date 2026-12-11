"""The castle pact: authored transitions and shared memories with event sources."""

from .state import Action, Facts

STAGE = "relationship:pact"
REFLECT = "pact_reflect"
LABELS = {
    "unmade": "尚未约定",
    "promised": "约定在先",
    "kept": "按约核对",
    "broken": "约定被打破",
    "repaired": "已公开更正",
}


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
    ]


def stage_label(facts: Facts) -> str:
    return LABELS[facts[STAGE]]
