from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class LocalModelError(RuntimeError):
    pass


@dataclass(slots=True)
class LocalModelClient:
    chat_url: str = "http://127.0.0.1:8080"
    embedding_url: str = "http://127.0.0.1:8081"
    chat_model: str = "local-legal-model"
    embedding_model: str = "local-multilingual-embedding"
    timeout_seconds: int = 900
    extra_payload: dict[str, Any] = field(default_factory=dict)  # e.g. {"reasoning_effort": "high"}

    def _request(
        self,
        base_url: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        method: str = "POST",
        timeout: int | None = None,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout or self.timeout_seconds
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LocalModelError(f"Local model HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise LocalModelError(
                f"Cannot reach local model server at {base_url}: {exc.reason}"
            ) from exc

    def wait_until_ready(self, base_url: str, *, timeout_seconds: int = 180) -> None:
        deadline = time.monotonic() + timeout_seconds
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                response = self._request(base_url, "/health", method="GET", timeout=5)
                if response.get("status") == "ok":
                    return
            except (LocalModelError, TimeoutError) as exc:
                last_error = exc
            time.sleep(1)
        raise LocalModelError(f"Model server did not become ready: {last_error}")

    def embed(self, texts: list[str], *, batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            response = self._request(
                self.embedding_url,
                "/v1/embeddings",
                {"model": self.embedding_model, "input": batch},
            )
            records = sorted(response.get("data", []), key=lambda item: item["index"])
            if len(records) != len(batch):
                raise LocalModelError(
                    f"Embedding server returned {len(records)} vectors for {len(batch)} inputs"
                )
            vectors.extend([[float(value) for value in item["embedding"]] for item in records])
        return vectors

    def chat(
        self,
        *,
        system: str,
        user: str,
        thinking: bool = True,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        schema: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Return (answer, reasoning). Works with llama.cpp and vLLM reasoning parsers."""
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "top_p": 0.95 if thinking else 0.8,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        payload.update(self.extra_payload)
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        response = self._request(self.chat_url, "/v1/chat/completions", payload)
        choices = response.get("choices") or []
        if not choices:
            raise LocalModelError(f"Model returned no choices: {response}")
        message = choices[0].get("message", {})
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if "<think>" in content or "</think>" in content:
            head, _, tail = content.rpartition("</think>")
            reasoning = reasoning or head.replace("<think>", "")
            content = tail
        return content.strip(), reasoning.strip()

    def structured_chat(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        schema_name: str = "legal_audit",
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        response = self._request(
            self.chat_url,
            "/v1/chat/completions",
            {
                "model": self.chat_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    },
                },
            },
        )
        choices = response.get("choices") or []
        if not choices:
            raise LocalModelError(f"Local model returned no choices: {response}")
        content = choices[0].get("message", {}).get("content", "").strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise LocalModelError(f"Local model did not return valid JSON: {content[:1000]}") from exc

