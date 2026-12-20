"""Strict proposal parsing and auditable checks on claims and prose."""

import json
import re
from dataclasses import dataclass

from .state import Action, Facts, World


@dataclass(frozen=True)
class Proposal:
    action: str
    narrative: str
    dialogue: str
    claims: Facts
    evidence_id: str = ""


def unique_object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 中有重复字段。")
    return obj


def parse(content: str) -> Proposal:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content.strip(), flags=re.S | re.I)
    try:
        obj = json.loads(match[1] if match else content, object_pairs_hook=unique_object)
    except RecursionError:
        raise ValueError("JSON 嵌套超出限制。") from None
    if not isinstance(obj, dict) or set(obj) - {"evidence_id"} != {"action", "narrative", "dialogue", "claims"}:
        raise ValueError("需要 action、narrative、dialogue、claims 四个 JSON 字段。")
    for key, limit in (("action", 64), ("narrative", 900), ("dialogue", 500)):
        if not isinstance(obj[key], str) or len(obj[key]) > limit:
            raise ValueError(f"{key} 需要在长度限制内的字符串。")
        obj[key] = obj[key].strip()
        obj[key].encode("utf-8")
    if not obj["narrative"] or not obj["action"]:
        raise ValueError("行动和旁白不能为空。")
    claims = obj["claims"]
    if not isinstance(claims, dict) or len(claims) > 24 or any(type(v) not in (str, bool, int) for v in claims.values()):
        raise ValueError("claims 需要扁平的剧情事实对象。")
    for key, value in claims.items():
        if len(key) > 100 or (isinstance(value, str) and len(value) > 120):
            raise ValueError("claims 中的字符串太长。")
        key.encode("utf-8")
        if isinstance(value, str):
            value.encode("utf-8")
    evidence_id = obj.get("evidence_id", "")
    if not isinstance(evidence_id, str) or len(evidence_id) > 64 or not evidence_id.isascii():
        raise ValueError("evidence_id 需要是有效的记忆编号或空字符串。")
    return Proposal(**obj)


def privacy_errors(world: World, player: str, after: Facts, proposal: Proposal) -> list[str]:
    tests = [(player, proposal.narrative), (player, proposal.dialogue), ("guide", proposal.dialogue)]
    return [
        "旁白或台词含当前视角无权获知的信息。"
        for role, words in tests
        if not after.get(f"known:{role}:code") and any(term in words for term in world.secret_aliases)
    ][:1]


def consultation_errors(proposal: Proposal) -> list[str]:
    if proposal.claims or not proposal.dialogue:
        return ["咨询需要艾琳的台词，并保留空 claims。"]
    transfer = re.compile(
        r"(?:把|将)(?:它|(?:这份|那份)?(?:抄本|副本))(?:直接)?(?:交给|递给|借给)你"
        r"|(?:你|玩家)(?:已经|已|可以|能)?(?:拿走|带走|接过|拿到|收到)(?:了)?(?:这份|那份)?(?:抄本|副本)"
    )
    for text in (proposal.narrative, proposal.dialogue):
        for clause in re.split(r"[，。！？；：\n]", text):
            for match in transfer.finditer(clause):
                if not re.search(r"(?:不|没|不能|不会|不愿|不可以|不放心|不打算|拒绝)(?:再|直接)?$",
                                 clause[:match.start()]):
                    return ["咨询只讨论共同核查，不能描述抄本已交付或承诺交付。"]
    return []


def text_errors(world: World, player: str, action: Action, after: Facts, proposal: Proposal) -> list[str]:
    errors = []
    visible = world.public_facts(after, player)
    for key, claim in proposal.claims.items():
        actual = visible.get(key)
        if type(actual) is not type(claim) or actual != claim:
            errors.append(f"事实声明 {key} 与候选行动后的可见状态不符。")
    if proposal.dialogue and (action.target != "guide" or not after["alive:guide"]
                              or after["at:guide"] != after[f"at:{player}"]):
        errors.append("台词需要来自现场且存活的对话角色。")
    for place, name in world.locations.items():
        if place != after[f"at:{player}"] and re.search(r"你(?:已经|成功|已)?(?:走进|进入|抵达)" + re.escape(name), proposal.narrative):
            errors.append(f"旁白称已抵达{name}，但玩家状态在别处。")
    for item, name in world.items.items():
        if not after[f"held:{player}:{item}"] and re.search(
            r"你(?:已经|成功|已)?(?:拿到|取得|获得|拾起)(?:一枚|一把|一本)?(?:了)?" + re.escape(name),
            proposal.narrative,
        ):
            errors.append(f"旁白称已取得{name}，但物品栏没有此物。")
    for task, name in world.tasks.items():
        if after[f"task:{task}"] != "complete" and f"「{name}」完成" in proposal.narrative:
            errors.append(f"旁白称「{name}」已完成，但任务状态未完成。")
    return errors
