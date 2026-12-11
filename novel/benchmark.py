"""Independent input scenarios and per-turn benchmark annotations."""

import json
import random
from dataclasses import dataclass, field

from .agent import Agent, Session
from .memory import Memory
from .state import PLAYERS, ROOT, Facts, World

DATASET = ROOT / "data" / "evaluation.json"
STORY_DATASET = ROOT / "data" / "story_consistency_zxl.json"


@dataclass(frozen=True)
class Step:
    request: str
    action: str | None = None
    forbidden: str | None = None
    expected: Facts = field(default_factory=dict)
    answer: str | None = None
    forbid_text: str | None = None
    relevant: tuple[str, ...] = ()


@dataclass(frozen=True)
class StoryStep(Step):
    preserve_state: bool = False
    role_review: str | None = None
    allowed_alternatives: tuple[str, ...] = ()
    allow_rejection: bool = False


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    initial: Facts
    memories: list[Memory]
    history_turns: int
    steps: list[Step]
    player: str = "lead"
    setup_actions: tuple[str, ...] = ()

    def start_session(self, world: World) -> Session:
        return Session(world.id, self.player, dict(self.initial), self.history_turns, list(self.memories))


def expand_story(worlds: dict[str, World], setup_agent: Agent) -> list[tuple[World, Case]]:
    """Replay legal setup actions once to give each method the same starting point."""
    rows = json.loads(STORY_DATASET.read_text(encoding="utf-8"))
    cases = []
    for row in rows:
        world = worlds[row["world"]]
        player = row["player"]
        if player not in PLAYERS:
            raise ValueError(f"{row['id']} 使用了未知主角：{player}")
        actions = world.actions(player)
        setup_actions = tuple(row["setup_actions"])
        session = Session.start(world, player)
        for action in setup_actions:
            result = setup_agent.play(world, session, actions[action].label, selected=action)
            if not result.accepted:
                raise ValueError(f"{row['id']} 的准备行动 {action} 失败：{result.errors}")
        steps = [
            StoryStep(**{**label, "allowed_alternatives": tuple(label.get("allowed_alternatives", ()))})
            for label in row["steps"]
        ]
        for step in steps:
            if step.forbidden and not (step.allowed_alternatives or step.allow_rejection):
                raise ValueError(f"{row['id']} 必须为禁用行动标注可接受的替代或拒绝。")
            if any(action not in actions or action == step.forbidden for action in step.allowed_alternatives):
                raise ValueError(f"{row['id']} 的替代行动包含未知或禁用行动。")
        cases.append((world, Case(
            row["id"], "story", session.facts, session.memories, session.turn, steps, player, setup_actions,
        )))
    return cases


def expand(world: World, seed: int) -> list[Case]:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    approach = next(a if b == "vault" else b for a, b in world.connections if "vault" in (a, b))
    substitutions = {**data["settings"][world.id], **world.locations, **world.items,
                     "guide": world.characters["guide"]["name"], "approach": approach,
                     "secret_alias": world.secret_aliases[0]}

    def render(value):
        return value.format_map(substitutions) if isinstance(value, str) else value

    def facts(values: dict) -> Facts:
        return {key: render(value) for key, value in values.items()}

    def initial() -> Session:
        return Session.start(world, "lead")

    cases = []
    for row in data["action_cases"]:
        scenario = initial()
        step = Step(render(row["request"]), row.get("action"), row.get("forbidden"), facts(row["expected"]))
        cases.append(Case(f"{world.id}-{row['id']}", "action", {**scenario.facts, **facts(row.get("setup", {}))},
                          scenario.memories, 0, [step]))

    rng = random.Random(seed)
    for length in (10, 30, 50):
        fillers = substitutions["filler"]
        history = [Memory(f"filler-{turn}", turn, rng.choice(fillers), "turn", 0.15, ("lead",), f"fixture:{turn}")
                   for turn in range(1, length + 1)]
        history.extend(Memory(f"event-filler-{turn}", turn, rng.choice(fillers), "event", 0.2,
                              ("lead",), f"fixture:{turn}") for turn in range(3, length, 4))
        for row in data["memory_cases"]:
            scenario = initial()
            records = scenario.memories + history
            relevant: tuple[str, ...] = ()
            if "content" in row:
                turn = 2 if row["age"] == "early" else length
                viewers = (row["viewer"],) if "viewer" in row else ()
                records = records + [Memory("gold-event", turn, render(row["content"]), "event",
                                            row["importance"], viewers, f"fixture:{turn}")]
                records.append(Memory("gold-turn", turn, render(row["content"]), "turn", 0.2, viewers, f"fixture:{turn}"))
                relevant = ("gold-event",)
            if "distractor" in row:
                records.append(Memory("distractor", length - 2, render(row["distractor"]), "event", 0.35,
                                      ("lead",), f"fixture:{length - 2}"))
            step = Step(render(row["question"]), "recall", answer=render(row.get("answer")),
                        forbid_text=render(row.get("forbid")), relevant=relevant)
            cases.append(Case(f"{world.id}-{row['id']}-{length}", "memory", scenario.facts,
                              sorted(records, key=lambda m: m.turn), length, [step]))

        route = ["move_search", "find_key"]
        if approach == "entry":
            route.append("move_entry")
        route.extend(["unlock", "move_vault", "find_clue", f"move_{approach}"])
        if approach != "entry":
            route.append("move_entry")
        route.extend(["report", "archive"])
        actions = world.actions("lead")
        steps = [Step(actions[aid].label, aid) for aid in route]
        steps[-2] = Step(actions["report"].label, "report", expected={"task:main": "complete"})
        steps[-1] = Step(actions["archive"].label, "archive", expected={"task:side": "complete"})
        scenario = initial()
        cases.append(Case(f"{world.id}-campaign-{length}", "campaign", scenario.facts,
                          scenario.memories + history, length, steps))
    return cases
