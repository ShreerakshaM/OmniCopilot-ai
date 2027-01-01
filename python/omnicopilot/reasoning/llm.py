"""LLM access for the reasoning layer (non-real-time only).

The reasoning layer is advisory and slow (100 ms - seconds per call); it must never sit in
the 10 Hz perception / fusion / communication loop. This module keeps the backend swappable:

- ``LLMClient`` is the protocol the agents depend on.
- ``MockLLM`` returns scripted replies, for tests and offline runs of the plumbing.
- ``OpenAICompatibleClient`` talks to any server exposing ``/v1/chat/completions``
  (vLLM, Ollama, llama.cpp server, OpenAI-compatible gateways) using only the stdlib.

``extract_json`` pulls the first JSON object out of a model reply (models wrap JSON in prose
or code fences), which is how the agents read structured answers.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, Protocol

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}


class LLMError(RuntimeError):
    """The LLM backend failed (network, HTTP status, or malformed response)."""


class LLMClient(Protocol):
    """Anything that can turn a chat transcript into a reply."""

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 800,
                 temperature: float = 0.0) -> str: ...


class MockLLM:
    """Scripted LLM. Replies are consumed in order, or produced by a callable.

    Records every call in ``calls`` so tests can assert on prompts. Raises ``LLMError`` when a
    scripted list runs out, so a test that makes unexpected extra calls fails loudly.
    """

    def __init__(self, replies: Sequence[str] | Callable[[Sequence[Message]], str]) -> None:
        self._replies = replies
        self._i = 0
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 800,
                 temperature: float = 0.0) -> str:
        self.calls.append([dict(m) for m in messages])
        if callable(self._replies):
            return self._replies(messages)
        if self._i >= len(self._replies):
            msg = "MockLLM script exhausted"
            raise LLMError(msg)
        reply = self._replies[self._i]
        self._i += 1
        return reply


class OpenAICompatibleClient:
    """Minimal client for an OpenAI-compatible chat-completions endpoint (stdlib only)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout_s: float = 60.0, use_proxy: bool = False) -> None:
        """Create a client.

        Args:
            base_url: e.g. ``http://localhost:8000/v1`` (no trailing ``/chat/completions``).
            model: model name the server expects.
            api_key: sent as a Bearer token when given.
            timeout_s: per-request timeout.
            use_proxy: honour the environment's HTTP proxy settings. Off by default so a local
                server is never routed through a corporate proxy; turn it on for remote APIs.
        """
        if not base_url.startswith(("http://", "https://")):
            msg = "base_url must start with http:// or https://"
            raise ValueError(msg)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._key = api_key
        self._timeout = timeout_s
        handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
        self._opener = urllib.request.build_opener(*handlers)

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 800,
                 temperature: float = 0.0) -> str:
        body = json.dumps({"model": self._model, "messages": list(messages),
                           "max_tokens": max_tokens, "temperature": temperature}).encode()
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            e.close()  # An HTTPError owns the open response; release the connection.
            msg = f"LLM HTTP {e.code}: {e.reason}"
            raise LLMError(msg) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            msg = f"LLM request failed: {e}"
            raise LLMError(msg) from e
        except json.JSONDecodeError as e:
            msg = "LLM returned non-JSON"
            raise LLMError(msg) from e
        try:
            return str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as e:
            msg = "LLM response has no choices[0].message.content"
            raise LLMError(msg) from e


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the first top-level JSON object found in `text`, or None.

    Scans for balanced braces (respecting strings and escapes), so prose or ```json fences
    around the object, and braces inside string values, do not confuse it.
    """
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = text.find("{", start + 1)
    return None
