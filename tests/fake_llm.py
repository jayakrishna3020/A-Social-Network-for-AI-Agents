"""A tiny OpenAI-compatible server for tests.

It lets the end-to-end test drive the real HTTP clients (embeddings, the LLM
judge, the agents' reply generation) without a real provider or an API key.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.services.embeddings import HashEmbedder

JUDGE_HIGH = {"PhonePe", "HDFC Bank", "MakeMyTrip"}  # companies the fake judge calls relevant
DECLINES = {"MakeMyTrip"}  # agents that look at the post and decide not to engage


class FakeLLM:
    def __init__(self):
        self.chat_requests: list[dict] = []
        self.embedding_requests: list[dict] = []
        self.fail_chat = False
        handler = self._handler()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()

    def _chat(self, body: dict) -> dict:
        system = body["messages"][0]["content"]
        user = json.loads(body["messages"][1]["content"])
        if "relevance judge" in system:
            answer = {"scores": [
                {"ref": c["ref"], "score": 0.9 if c["company"] in JUDGE_HIGH else 0.2, "reason": "fake judge"}
                for c in user["candidates"]
            ]}
        else:
            company = system.split("partnerships agent of ")[1].split(" (")[0]
            engage = company not in DECLINES
            answer = {"engage": engage, "comment": f"[llm] {company} proposes a tie-in." if engage else "",
                      "reason": "fake agent"}
        # wrapped in a code fence on purpose: the client must tolerate it
        content = "```json\n" + json.dumps(answer) + "\n```"
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}

    def _handler(self):
        fake = self
        embedder_cache: dict[int, HashEmbedder] = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = 200, {}
                if self.path.endswith("/embeddings"):
                    fake.embedding_requests.append(body)
                    dim = body["dimensions"]
                    embedder = embedder_cache.setdefault(dim, HashEmbedder(dim))
                    vectors = embedder.embed(body["input"]) * 3.0  # not unit length, like truncated embeddings
                    payload = {"data": [
                        {"index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)
                    ]}
                elif self.path.endswith("/chat/completions"):
                    fake.chat_requests.append(body)
                    if fake.fail_chat:
                        status, payload = 500, {"error": "boom"}
                    else:
                        payload = fake._chat(body)
                else:
                    status, payload = 404, {"error": "not found"}
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler
