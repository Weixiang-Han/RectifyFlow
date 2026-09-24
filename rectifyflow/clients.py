from __future__ import annotations

import os
import json
import time
import urllib.request
import threading
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    request_bytes: int = 0
    response_bytes: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ChatClient:
    def __init__(self, config: dict[str, Any]) -> None:
        self.model_name = str(config.get("model_name") or "")
        if not self.model_name:
            raise ValueError("client model_name is required")
        env_name = str(config.get("api_key_env") or "")
        api_key = os.environ.get(env_name, "") if env_name else ""
        if env_name and not api_key:
            raise ValueError(f"environment variable {env_name} is not set")
        base_url = str(config.get("base_url") or "") or None
        self.provider = str(config.get("provider") or "openai_compatible").lower()
        self.base_url = base_url
        self.temperature = float(config.get("temperature", 0.0))
        self.max_tokens = int(config.get("max_tokens", 2048))
        self.json_mode = bool(config.get("json_mode", True))
        self.prompt_suffix = str(config.get("prompt_suffix") or "").strip()
        self.min_interval_seconds = float(config.get("min_interval_seconds", 0) or 0)
        self._rate_lock = threading.Lock()
        self._last_request_at = 0.0
        self.client = OpenAI(
            api_key=api_key or "not-required",
            base_url=base_url,
            timeout=float(config.get("timeout_seconds", 180)),
            max_retries=int(config.get("max_retries", 2)),
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> Completion:
        self._wait_for_rate_slot()
        started = time.perf_counter()
        request_messages = [dict(message) for message in messages]
        if self.prompt_suffix and request_messages:
            request_messages[-1]["content"] = (
                str(request_messages[-1].get("content") or "") + "\n" + self.prompt_suffix
            )
        if self.provider == "ollama":
            return self._complete_ollama(request_messages, max_tokens=max_tokens, json_mode=json_mode)
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": request_messages,
            "temperature": self.temperature,
            "max_tokens": int(max_tokens or self.max_tokens),
        }
        if json_mode and self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        usage = response.usage
        text = response.choices[0].message.content or ""
        return Completion(
            text=text,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_bytes=len(json.dumps(kwargs, ensure_ascii=False, default=str).encode("utf-8")),
            response_bytes=len(text.encode("utf-8")),
        )

    def _complete_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None,
        json_mode: bool,
    ) -> Completion:
        if not self.base_url:
            raise ValueError("ollama client base_url is required")
        endpoint = self.base_url.rstrip("/")
        if endpoint.endswith("/v1"):
            endpoint = endpoint[:-3]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": int(max_tokens or self.max_tokens),
            },
        }
        if json_mode and self.json_mode:
            payload["format"] = "json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            endpoint + "/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=180) as response:
            response_body = response.read()
        value = json.loads(response_body.decode("utf-8"))
        text = str((value.get("message") or {}).get("content") or "")
        return Completion(
            text=text,
            input_tokens=int(value.get("prompt_eval_count", 0) or 0),
            output_tokens=int(value.get("eval_count", 0) or 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
            request_bytes=len(body),
            response_bytes=len(response_body),
        )

    def _wait_for_rate_slot(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            delay = self.min_interval_seconds - (now - self._last_request_at)
            if delay > 0:
                time.sleep(delay)
            self._last_request_at = time.monotonic()


def build_clients(config: dict[str, Any]) -> tuple[ChatClient, ChatClient]:
    clients = config.get("clients") if isinstance(config.get("clients"), dict) else {}
    return ChatClient(dict(clients.get("cloud") or {})), ChatClient(dict(clients.get("local") or {}))
