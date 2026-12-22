"""Offline simulator and an OpenAI-compatible Chat Completions client."""

import json
import os
import time
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import load_dotenv

from .config import Config
from .relationship import ATTITUDES, CONSULT
from .state import ROOT


class ModelError(Exception):
    pass


@dataclass(frozen=True)
class Completion:
    content: str
    elapsed_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    network_retries: int = 0


class Model(Protocol):
    name: str

    def complete(self, system: str, payload: dict) -> Completion: ...


class MockLLM:
    name = "mock-rules-v1"

    def complete(self, system: str, payload: dict) -> Completion:
        started = time.perf_counter()
        query = payload["request"]
        catalog = payload["catalog"]
        action = payload["selected_action"]
        if action is None:
            matches = [
                (len(word), entry["id"]) for entry in catalog for word in entry["words"] if word in query
            ]
            action = max(matches, default=(0, "observe"))[1]
            if action not in ("pact_reflect", CONSULT) and any(
                word in query for word in ("回忆", "记得", "之前", "是什么")
            ):
                action = "recall"
        if payload.get("feedback") and payload["selected_action"] is None:
            action = "observe"
        entry = next(item for item in catalog if item["id"] == action)
        consequence = payload.get("legal_consequences", {}).get(action, {})
        claims: dict = {}
        if action == "recall":
            hits = payload["retrieved"] or payload["profile_memory"] or payload["recent"][::-1]
            narrative = hits[0]["content"][:900] if hits else "我暂时想不起有凭据的记录。"
        elif action == "observe":
            narrative = "你停下来观察四周，留意附近还能调查的线索。"
        else:
            narrative = f"你尝试{entry['words'][0]}。"
            claims = consequence.get("facts", {})
        dialogue = "先看看手头有哪些凭据，再决定下一步。" if action == "talk" else ""
        response = {"action": action, "narrative": narrative, "dialogue": dialogue, "claims": claims}
        if action == CONSULT and (attitude := payload.get("npc_attitude")):
            response.update(narrative="艾琳斟酌片刻，回答了你。", dialogue=ATTITUDES[attitude["stage"]][1])
            if attitude.get("memories"):
                response.update(dialogue=attitude["replies"][0],
                                evidence_id=attitude.get("focus_id", attitude["memories"][0]["id"]))
        if action == "pact_reflect":
            records = payload["relationship_evidence"]
            if records:
                record = records[0] if "最初" in query else max(records, key=lambda row: row["turn"])
                response.update(dialogue=f"我能确认这段记录：{record['content']}", evidence_id=record["id"])
            else:
                response["dialogue"] = "眼下我没有能引用的共同记录。"
        raw = json.dumps(response, ensure_ascii=False)
        return Completion(raw, (time.perf_counter() - started) * 1000)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RemoteLLM:
    def __init__(self, config: Config, *, enable_thinking: bool | None = None,
                 min_request_interval: float = 0, top_p: float | None = None):
        load_dotenv(ROOT / ".env")
        self.config = config
        self.name = os.getenv("NOVEL_MODEL", "").strip()
        base = os.getenv("NOVEL_BASE_URL", "").strip().rstrip("/")
        self.key = os.getenv("NOVEL_API_KEY", "").strip()
        self.json_mode = os.getenv("NOVEL_JSON_MODE", "1") == "1"
        self.enable_thinking = enable_thinking
        self.top_p = top_p
        model_id = self.name.rsplit("/", 1)[-1]
        self.thinking_parameter = "thinking" if model_id.startswith("deepseek-") else "enable_thinking"
        self.min_request_interval = min_request_interval
        self.last_request_started: float | None = None
        url = urlparse(base)
        hostname = url.hostname
        local = hostname in {"localhost", "127.0.0.1", "::1"}
        if not self.name or not hostname or url.scheme not in {"http", "https"} or url.query or url.fragment:
            raise ModelError("请配置 NOVEL_MODEL 和 OpenAI 兼容的 NOVEL_BASE_URL。")
        if url.username or url.password or (url.scheme != "https" and not local):
            raise ModelError("远程模型地址须使用 HTTPS，并通过 NOVEL_API_KEY 配置认证。")
        if not self.key and not (local and os.getenv("NOVEL_ALLOW_NO_KEY") == "1"):
            raise ModelError("缺少 NOVEL_API_KEY，请先配置 .env。")
        self.url = f"{base}/chat/completions"
        self.opener = build_opener(NoRedirect())

    def complete(self, system: str, payload: dict) -> Completion:
        started = time.perf_counter()
        body = {
            "model": self.name, "temperature": self.config.temperature, "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.enable_thinking is not None:
            if self.thinking_parameter == "thinking":
                body["thinking"] = {"type": "enabled" if self.enable_thinking else "disabled"}
            else:
                body["enable_thinking"] = self.enable_thinking
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        for attempt in range(self.config.network_retries + 1):
            if self.min_request_interval and self.last_request_started is not None:
                remaining = self.min_request_interval - (time.monotonic() - self.last_request_started)
                if remaining > 0:
                    time.sleep(remaining)
            self.last_request_started = time.monotonic()
            try:
                with self.opener.open(request, timeout=self.config.timeout) as response:
                    data = json.loads(response.read(2_000_001))
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise TypeError
                usage = data.get("usage") or {}
                return Completion(content, (time.perf_counter() - started) * 1000,
                                  usage.get("prompt_tokens"), usage.get("completion_tokens"), attempt)
            except HTTPError as error:
                code = error.code
                error.close()
                if code not in {408, 429, 500, 502, 503, 504} or attempt == self.config.network_retries:
                    raise ModelError(f"模型服务返回 HTTP {code}。") from None
            except (TimeoutError, URLError, OSError):
                if attempt == self.config.network_retries:
                    raise ModelError("连接模型服务失败或响应超时。") from None
            except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                raise ModelError("模型接口响应格式有误。") from None
            time.sleep(min(2 ** attempt, 4))
        raise AssertionError("Unreachable")
