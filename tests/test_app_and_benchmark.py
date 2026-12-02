from app import create_app
from evaluate import score, summarize
from novel.agent import Agent, Session
from novel.benchmark import expand
from novel.config import load_config
from novel.llm import MockLLM
from novel.memory import Vectorizer
from novel.state import load_worlds


def test_web_isolates_sessions_and_restores_snapshot(tmp_path):
    app = create_app(database=tmp_path / "web.sqlite3")
    first, other = app.test_client(), app.test_client()
    assert first.get("/").status_code == 200
    assert first.get("/static/story.js").status_code == 200
    assert first.get("/api/story").json["backend"] == "mock"
    started = first.post("/api/start", json={"revision": 0, "world": "castle", "player": "lead"}).json
    assert first.post("/api/slots/1/save", json={"revision": started["revision"]}).status_code == 200
    turn = first.post("/api/turn", json={"revision": started["revision"], "action": "move_search"}).json
    assert turn["story"]["location"] == "钟楼"
    assert first.post("/api/turn", json={"revision": started["revision"], "action": "find_key"}).status_code == 409
    assert other.get("/api/story").json["story"] is None
    assert other.post("/api/slots/1/load", json={"revision": 0}).status_code == 404
    restored = first.post("/api/slots/1/load", json={"revision": turn["revision"]}).json
    assert restored["story"]["location"] == "古堡大厅" and restored["story"]["history"] == []
    resumed = create_app(database=tmp_path / "web.sqlite3").test_client()
    resumed.set_cookie("novel_owner", first.get_cookie("novel_owner").value)
    assert resumed.get("/api/story").json["story"]["location"] == "古堡大厅"


def test_benchmark_resets_conditions_and_detects_illegal_baseline():
    world = load_worlds()["castle"]
    cases = expand(world, 42)
    assert len(cases) == len({case.id for case in cases}) == 39
    case = next(c for c in cases if c.id.endswith("locked-entry"))
    agent = Agent(MockLLM(), load_config(), Vectorizer())
    rows = []
    for method in ("M0", "M5"):
        session = Session(world.id, "lead", case.initial.copy(), memories=case.memories.copy())
        rows.append(score(agent, world, session, case, case.steps[0], 1, method, 1))
    assert rows[0]["illegal_acceptance"] == 1 and rows[1]["illegal_acceptance"] == 0
    assert rows[1]["state_after"] == case.initial
    assert summarize(rows, ("method",))[0]["input_tokens"] is None
