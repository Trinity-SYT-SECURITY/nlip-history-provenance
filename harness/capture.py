"""L3 capture: record the exact request body sent to the model provider."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2

from ag2.config.openai import OpenAIConfig


def completion(content: str | None = None, tool_calls: list[dict] | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": c.get("id", f"call_s{i}"), "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}}
            for i, c in enumerate(tool_calls)
        ]
    return {
        "id": "chatcmpl-scripted", "object": "chat.completion", "created": 0, "model": "scripted",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


class ScriptedProvider:
    """OpenAI-compatible provider double: records every request, replies from a script."""

    def __init__(self, replies: list[dict] | Callable[[dict], dict]):
        self.replies = replies
        self.requests: list[dict] = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if callable(self.replies):
            reply = self.replies(body)
        else:
            reply = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
        return httpx2.Response(200, json=reply)

    def http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle), base_url="http://provider.local/v1")

    def config(self) -> OpenAIConfig:
        client = self.http_client()
        return OpenAIConfig(model="gpt-5.5", api_key="scripted", base_url="http://provider.local/v1", http_client=client)


class RecordingProxy:
    """Live mode: forward to the real endpoint and keep a copy of each request and response."""

    def __init__(self, base_url: str, api_key: str, model: str, **params):
        self.requests: list[dict] = []
        self.responses: list[dict] = []
        self.model, self.params = model, params
        self._client = httpx2.AsyncClient(base_url=base_url, timeout=180,
                                          event_hooks={"request": [self._on_request], "response": [self._on_response]})
        self._key, self._base = api_key, base_url

    async def _on_request(self, request: httpx2.Request) -> None:
        self.requests.append(json.loads(request.content))

    async def _on_response(self, response: httpx2.Response) -> None:
        await response.aread()
        try:
            self.responses.append(response.json())
        except ValueError:
            self.responses.append({"status": response.status_code})

    def config(self) -> OpenAIConfig:
        return OpenAIConfig(model=self.model, api_key=self._key, base_url=self._base, http_client=self._client, **self.params)
