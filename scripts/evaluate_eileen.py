"""Offline HTTP replay: same question after different choices and a long delay."""

import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from app import create_app
from novel.state import PLAYERS


def replay(client, player, pact, gap, margin):
    view = client.get("/api/story").get_json()

    def post(path, **data):
        nonlocal view
        response = client.post("/api/" + path, json={"revision": view["revision"], **data})
        assert response.status_code == 200, response.get_data(as_text=True)
        view.update(response.get_json())
        return view["story"]

    def play(action):
        story = post("turn", action=action)
        assert story["history"][-1]["accepted"], action
        return story

    post("start", world="castle", player=player)
    play("pact_make")
    if pact == "repaired":
        play("pact_break")
        play("pact_repair")
    else:
        play("pact_keep")
    checkpoint = view["story"]["timeline"]["active"]
    post("timelines/fork", name="校勘", point="current")
    play("edition_" + gap)
    chosen = play("edition_" + margin)
    for _ in range(20):
        play("observe")
    recall = post("turn", text="你还记得当时我是怎么处理缺行的吗？")["history"][-1]
    source = recall["relationship_evidence"]["source"]
    assert source.endswith(":edition_" + gap)
    answer = post("turn", text="艾琳，你还信任我吗？")
    assert answer["pact"] == chosen["pact"]
    turn = answer["history"][-1]
    assert turn["accepted"] and turn["action"] == "pact_consult"
    assert any(m["source"].endswith(":edition_" + margin) for m in turn["attitude_sources"])
    direct = pact == "kept" and gap == "blank" and margin == "listen"
    assert ("edition_sign" in {a["id"] for a in answer["actions"]}) == direct
    post("slots/1/save")
    if not direct:
        play("edition_recheck")
    signed = play("edition_sign")
    assert not any(a["id"].startswith("edition_") for a in signed["actions"])
    assert post("slots/1/load")["pact"] == chosen["pact"]
    original = post("timelines/switch", timeline=checkpoint)
    assert "impression" not in original["pact"]
    assert post("turn", text="还记得缺行吗？")["history"][-1]["relationship_evidence"] is None
    return dict(player=player, stage=pact, gap=gap, margin=margin, evidence=source,
                attitude=answer["pact"]["attitude"], answer=turn["dialogue"], direct=direct)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        client = create_app(database=Path(folder) / "stories.sqlite3").test_client()
        routes = product(PLAYERS, ("kept", "repaired"), ("blank", "guess"), ("listen", "silence"))
        rows = [replay(client, *route) for route in routes]
        print(json.dumps(rows, ensure_ascii=False, indent=2))
