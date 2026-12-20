"""World data and the sole interpreter of authored state transitions."""

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TypeAlias

ROOT = Path(__file__).resolve().parents[1]
Value: TypeAlias = str | bool | int
Facts: TypeAlias = dict[str, Value]
PLAYERS = ("lead", "alternate")


@dataclass(frozen=True)
class Action:
    id: str
    kind: str
    target: str
    label: str
    aliases: tuple[str, ...] = ()
    requires: Facts = field(default_factory=dict)
    effects: Facts = field(default_factory=dict)
    event: str = ""
    dialogue: str = ""
    importance: float = 0.5


@dataclass(frozen=True)
class World:
    id: str
    name: str
    genre: str
    setting: str
    opening: str
    locations: dict[str, str]
    connections: list[tuple[str, str]]
    characters: dict[str, dict[str, str]]
    items: dict[str, str]
    tasks: dict[str, str]
    secret: str
    secret_aliases: tuple[str, ...]
    secret_owner: str
    search_event: str
    clue_event: str
    greeting: str
    evidence_reply: str

    def initial(self) -> Facts:
        facts: Facts = {"chapter": 1, "task:main": "active", "task:side": "locked"}
        for place in self.locations:
            facts[f"open:{place}"] = place != "vault"
        for role, profile in self.characters.items():
            facts[f"at:{role}"] = profile["at"]
            facts[f"alive:{role}"] = True
            facts[f"known:{role}:code"] = role == self.secret_owner
            for item in self.items:
                facts[f"held:{role}:{item}"] = False
        for player in PLAYERS:
            facts[f"trust:{player}:guide"] = 40
            for action in self.actions(player).values():
                if action.effects.get(f"event:{action.id}"):
                    facts[f"event:{action.id}"] = False
        return facts

    def public_facts(self, facts: Facts, player: str) -> Facts:
        return {
            key: value for key, value in facts.items()
            if not key.startswith(("known:", "held:", "trust:"))
            or key.split(":")[1] == player
        }

    def actions(self, player: str, relationship_story: bool = False) -> dict[str, Action]:
        pos, key, clue = f"at:{player}", f"held:{player}:key", f"held:{player}:clue"
        trust = f"trust:{player}:guide"
        guide_name = self.characters["guide"]["name"]
        vault_name = self.locations["vault"]
        together = {pos: "entry", "alive:guide": True, "at:guide": "entry"}
        before_vault = next(a if b == "vault" else b for a, b in self.connections if "vault" in (a, b))
        actions = [
            Action("observe", "observe", "", "观察四周", ("看看",)),
            Action("recall", "recall", "", "回忆经历", ("回忆", "记得", "之前", "是什么")),
            Action("find_key", "investigate", "key", f"搜查{self.locations['search']}", (f"寻找{self.items['key']}", f"取得{self.items['key']}"),
                   {pos: "search", key: False, "event:find_key": False},
                   {key: True, "event:find_key": True}, self.search_event, importance=0.9),
            Action("unlock", "unlock", "vault", f"解锁{vault_name}", (f"打开{vault_name}",),
                   {pos: before_vault, key: True, "open:vault": False},
                   {"open:vault": True}, f"{vault_name}的锁已打开。", importance=0.8),
            Action("find_clue", "investigate", "clue", f"搜查{vault_name}", (f"寻找{self.items['clue']}", f"取得{self.items['clue']}"),
                   {pos: "vault", clue: False, "event:find_clue": False},
                   {clue: True, "event:find_clue": True}, self.clue_event, importance=1.0),
            Action("talk", "talk", "guide", f"与{guide_name}交谈", (f"询问{guide_name}",),
                   together, dialogue=self.greeting),
            Action("share_code", "talk", "guide", f"向{guide_name}分享密押", ("分享密令", "告知暗号"),
                   {**together, f"known:{player}:code": True, "known:guide:code": False},
                   {"known:guide:code": True, "event:share_code": True},
                   "你低声转述了掌握的密讯。", "我会把这条消息留在我们之间。", 0.8),
            Action("report", "talk", "guide", f"向{guide_name}提交证据", ("提交证据", "报告发现"),
                   {**together, clue: True, "task:main": "active"},
                   {"task:main": "complete", "task:side": "active", "chapter": 2, trust: 75, "event:report": True},
                   f"主线「{self.tasks['main']}」完成。", self.evidence_reply, 1.0),
            Action("archive", "talk", "guide", "封存副本", ("完成支线", "归档副本"),
                   {**together, "task:side": "active", trust: 75},
                   {"task:side": "complete", trust: 90, "event:archive": True},
                   f"支线「{self.tasks['side']}」完成。", "我会把副本留给下一位查证的人。", 0.85),
        ]
        for place, name in self.locations.items():
            actions.append(Action(f"move_{place}", "move", place, f"前往{name}", (f"进入{name}", f"去{name}", f"返回{name}"),
                                  {f"open:{place}": True}, {pos: place}, f"抵达{name}。"))
        if relationship_story:
            from .relationship import pact_actions

            actions.extend(pact_actions(together))
        return {action.id: action for action in actions}


@cache
def load_worlds() -> dict[str, World]:
    rows = json.loads((ROOT / "data" / "worlds.json").read_text(encoding="utf-8"))
    worlds = {}
    for row in rows:
        row["items"] = {"key": row.pop("key"), "clue": row.pop("clue")}
        row["tasks"] = {"main": row.pop("main"), "side": row.pop("side")}
        row["connections"] = [tuple(edge) for edge in row["connections"]]
        row["secret_aliases"] = tuple(row["secret_aliases"])
        world = World(**row)
        worlds[world.id] = world
    return worlds


def violations(world: World, facts: Facts, player: str, action: Action) -> list[str]:
    if facts.get(f"alive:{player}") is not True:
        return ["当前主角无法行动。"]
    errors = []
    if action.kind == "move":
        place = facts[f"at:{player}"]
        if not any({place, action.target} == set(edge) for edge in world.connections):
            errors.append("目的地与当前位置不相邻。")
    for key, expected in action.requires.items():
        if facts.get(key) != expected:
            label = {
                f"held:{player}:key": world.items["key"],
                f"held:{player}:clue": world.items["clue"],
                f"at:{player}": "当前地点",
                "alive:guide": "对话角色存活",
                "at:guide": "对话角色在场",
                "open:vault": f"{world.locations['vault']}已解锁",
                "task:main": "主线状态",
                "task:side": "支线状态",
                "relationship:pact": "见证约定进度",
            }.get(key, key)
            errors.append(f"未满足「{label}」的行动条件（{key} 需要 {expected}）。")
    return errors


def project(facts: Facts, action: Action) -> Facts:
    """Compute a candidate from trusted rules without altering the input."""
    return {**facts, **action.effects}
