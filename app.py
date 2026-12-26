"""Serve the novel UI and isolate progress by an anonymous browser cookie."""

import argparse
import os
import re
import secrets
from pathlib import Path

from flask import Flask, abort, g, jsonify, render_template, request
from waitress import serve

from novel.agent import METHODS, Agent, Session
from novel.config import load_config
from novel.llm import MockLLM, ModelError, RemoteLLM
from novel.memory import Vectorizer
from novel.eileen import edition_choices, portrait, shared_memories
from novel.relationship import CONSULT, LABELS, STAGE, stage_label
from novel.state import PLAYERS, ROOT, load_worlds, violations
from novel.storage import Conflict, Storage


def create_app(backend: str = "mock", embedding: str = "char", database: Path = ROOT / "runtime" / "story.sqlite3",
               secure_cookie: bool = False) -> Flask:
    app = Flask(__name__, static_folder="web/static", template_folder="web/templates")
    app.config["MAX_CONTENT_LENGTH"] = 24_000
    config = load_config()
    model = MockLLM() if backend == "mock" else RemoteLLM(config)
    vectorizer = Vectorizer(config.embedding_model, config.embedding_revision) if embedding == "bge" else Vectorizer()
    semantic_review = backend == "remote" and os.getenv("NOVEL_SEMANTIC_REVIEW") == "1"
    agent = Agent(model, config, vectorizer, dialogue_verifier=model if semantic_review else None)
    store = Storage(database)
    worlds = load_worlds()

    @app.before_request
    def identify():
        if not request.path.startswith("/api/"):
            return
        raw = request.cookies.get("novel_owner", "")
        g.fresh = not re.fullmatch(r"[A-Za-z0-9_-]{43}", raw)
        g.owner = secrets.token_urlsafe(32) if g.fresh else raw
        if request.method == "POST" and not request.is_json:
            abort(415, "请求须使用 application/json。")

    @app.after_request
    def remember(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            if getattr(g, "fresh", False):
                response.set_cookie("novel_owner", g.owner, max_age=60 * 60 * 24 * 30,
                                    httponly=True, samesite="Strict", secure=secure_cookie)
        return response

    @app.errorhandler(Conflict)
    def stale(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(415)
    def bad_request(error):
        return jsonify(error=error.description), error.code

    def payload() -> dict:
        data = request.get_json()
        if not isinstance(data, dict) or type(data.get("revision")) is not int or data["revision"] < 0:
            abort(400, "请求缺少有效的进度版本。")
        return data

    def status(session: Session | None, revision: int) -> dict:
        response = {"revision": revision, "slots": store.slots(g.owner), "story": None}
        if session is None:
            return response
        world = worlds[session.world_id]
        player, facts = session.player, session.facts
        relationship_story = STAGE in facts
        actions = session.actions(world)
        display = {
            "world": world.id, "player": player, "chapter": facts["chapter"], "turn": session.turn,
            "location": world.locations[facts[f"at:{player}"]],
            "items": [name for key, name in world.items.items() if facts[f"held:{player}:{key}"]],
            "tasks": [{"name": name, "state": facts[f"task:{task}"]} for task, name in world.tasks.items()],
            "relationship": {"name": world.characters["guide"]["name"], "trust": facts[f"trust:{player}:guide"]},
            "opening": world.opening, "history": session.history,
            "actions": [{"id": a.id, "label": a.label} for a in actions.values()
                        if a.id != "recall" and not violations(world, facts, player, a)],
        }
        if relationship_story:
            lines, checkpoint = store.timelines(g.owner, session.timeline_id)
            for line in lines:
                line["stage"] = LABELS[line["stage"]]
            display["timeline"] = {"active": session.timeline_id, "lines": lines, "checkpoint": checkpoint}
            shared = shared_memories(session.memories, player)
            display["pact"] = {
                "stage": stage_label(facts),
                "events": [{"turn": mem.turn, "text": mem.content} for mem in shared],
            }
            if not violations(world, facts, player, actions[CONSULT]):
                profile = portrait(facts[STAGE], shared)
                scene, _ = edition_choices(facts, player, profile)
                display["pact"]["attitude"] = profile.stance
                display["pact"]["scene"] = scene
                if "edition:gap" in facts:
                    display["pact"]["impression"] = {
                        "care": "认可你的考据" if profile.care >= 1 else "对校本仍有疑虑",
                        "voice": "愿意直言" if profile.voice > 0 else "有所保留" if profile.voice < 0 else "谨慎交流",
                    }
        response["story"] = display
        return response

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/api/story")
    def get_story():
        revision, session = store.current(g.owner)
        return jsonify(**status(session, revision), backend=backend, model=model.name, embedding=vectorizer.label,
                       worlds=[{"id": w.id, "name": w.name, "genre": w.genre,
                                "players": {p: w.characters[p] for p in PLAYERS}} for w in worlds.values()])

    @app.post("/api/start")
    def start():
        data = payload()
        world_id, player = data.get("world"), data.get("player")
        if not isinstance(world_id, str) or world_id not in worlds or player not in PLAYERS:
            abort(400, "请选择有效的场景和角色。")
        session = Session.start(worlds[world_id], player, relationship_story=world_id == "castle")
        return jsonify(status(session, store.commit(g.owner, data["revision"], session)))

    @app.post("/api/turn")
    def play():
        data = payload()
        revision, session = store.current(g.owner)
        if revision != data["revision"]:
            raise Conflict("进度已更新，请查看最新章节后再操作。")
        if session is None:
            abort(400, "请先开启故事。")
        world = worlds[session.world_id]
        method, selected = data.get("method", "M5"), data.get("action")
        if not isinstance(method, str) or method not in METHODS or not method.startswith("M"):
            abort(400, "未知的实验模式。")
        actions = session.actions(world)
        if selected is not None and (not isinstance(selected, str) or selected not in actions):
            abort(400, "未知的推荐行动。")
        query = data.get("text", "")
        if not isinstance(query, str) or len(query) > 500:
            abort(400, "行动描述最多 500 字。")
        query = actions[selected].label if selected else query.strip()
        if not query or any(0xD800 <= ord(char) <= 0xDFFF for char in query):
            abort(400, "请输入行动。")
        agent.play(world, session, query, method, selected)
        return jsonify(status(session, store.commit(g.owner, revision, session)))

    @app.post("/api/timelines/fork")
    def fork_timeline():
        data = payload()
        name, point = data.get("name"), data.get("point")
        if (not isinstance(name, str) or not re.fullmatch(r"[^\x00-\x1f\ud800-\udfff]{1,24}", name.strip())
                or point not in ("current", "pact")):
            abort(400, "请输入 1–24 个字符的时间线名称，并选择分叉点。")
        update = store.fork(g.owner, data["revision"], name.strip(), point)
        if update is None:
            abort(404, "当前找不到这个分叉点。")
        revision, session = update
        return jsonify(status(session, revision))

    @app.post("/api/timelines/switch")
    def switch_timeline():
        data = payload()
        timeline_id = data.get("timeline")
        if not isinstance(timeline_id, str) or not re.fullmatch(r"[a-f0-9]{32}", timeline_id):
            abort(400, "请选择有效的时间线。")
        update = store.switch(g.owner, data["revision"], timeline_id)
        if update is None:
            abort(404, "当前故事没有这条时间线。")
        revision, session = update
        return jsonify(status(session, revision))

    @app.post("/api/slots/<int:slot>/<operation>")
    def slots(slot, operation):
        data = payload()
        if not 1 <= slot <= 3 or operation not in {"save", "load"}:
            abort(404, "存档位不存在。")
        if operation == "save":
            if not store.save(g.owner, slot, data["revision"]):
                abort(400, "需要先开启故事。")
            return jsonify(slots=store.slots(g.owner))
        session = store.saved(g.owner, slot)
        if session is None:
            abort(404, "该存档位为空。")
        return jsonify(status(session, store.commit(g.owner, data["revision"], session, restored_slot=slot)))

    return app


def main():
    parser = argparse.ArgumentParser(description="启动幻境小说网页")
    parser.add_argument("--backend", choices=("mock", "remote"), default="mock")
    parser.add_argument("--embedding", choices=("char", "bge"), default="char")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--database", type=Path, default=ROOT / "runtime" / "story.sqlite3")
    parser.add_argument("--secure-cookie", action="store_true", help="启用 HTTPS Cookie")
    args = parser.parse_args()
    try:
        app = create_app(args.backend, args.embedding, args.database, args.secure_cookie)
    except (ModelError, OSError, ImportError, ValueError) as error:
        parser.exit(2, f"启动失败：{error}\n")
    print(f"幻境 · {args.backend.upper()} · http://{args.host}:{args.port}", flush=True)
    serve(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
