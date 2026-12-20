import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from novel.config import load_config
from novel.llm import ModelError, RemoteLLM


@pytest.mark.parametrize(("model_id", "thinking_fields"), [
    ("contract-fixture", {"enable_thinking": False}),
    ("deepseek/deepseek-flash", {"thinking": {"type": "disabled"}}),
])
def test_remote_http_contract_and_retry(monkeypatch, model_id, thinking_fields):
    requests = []

    class FakeProvider(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            if len(requests) == 1:
                self.send_response(429)
                self.end_headers()
                return
            answer = {
                "choices": [{"message": {"content": '{"action":"observe","narrative":"停留","dialogue":"","claims":{}}'}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 13},
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode("utf-8"))

    monkeypatch.setenv("NOVEL_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("NOVEL_API_KEY", "local-test-fixture")
    monkeypatch.setenv("NOVEL_MODEL", model_id)
    monkeypatch.setenv("NOVEL_JSON_MODE", "1")
    monkeypatch.setattr("novel.llm.time.sleep", lambda _seconds: None)
    with ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider) as server:
        monkeypatch.setenv("NOVEL_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            completion = RemoteLLM(load_config(), enable_thinking=False).complete("JSON", {"request": "观察"})
        finally:
            server.shutdown()
            worker.join()
    assert completion.input_tokens == 32 and completion.output_tokens == 13
    assert completion.network_retries == 1
    path, auth, body = requests[1]
    assert path == "/v1/chat/completions" and auth == "Bearer local-test-fixture"
    assert body["temperature"] == 0 and body["top_p"] == 1 and body["max_tokens"] == 2048
    assert body["response_format"] == {"type": "json_object"}
    assert {key: value for key, value in body.items() if key in ("thinking", "enable_thinking")} == thinking_fields
    assert json.loads(body["messages"][1]["content"])["request"] == "观察"


def test_remote_uses_shared_thinking_default(monkeypatch):
    monkeypatch.setattr("novel.llm.load_dotenv", lambda _path: None)
    monkeypatch.setenv("NOVEL_BASE_URL", "https://token.nuaa.edu.cn/v1")
    monkeypatch.setenv("NOVEL_API_KEY", "local-test-fixture")
    monkeypatch.setenv("NOVEL_MODEL", "deepseek-v4.1-flash")
    model = RemoteLLM(load_config())
    assert model.enable_thinking is True
    assert model.thinking_parameter == "thinking"


def test_missing_remote_key_has_clear_error(monkeypatch):
    monkeypatch.setattr("novel.llm.load_dotenv", lambda _path: None)
    monkeypatch.setenv("NOVEL_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("NOVEL_MODEL", "fixture")
    monkeypatch.delenv("NOVEL_API_KEY", raising=False)
    with pytest.raises(ModelError, match="NOVEL_API_KEY"):
        RemoteLLM(load_config())
