"""Local Ollama LLM client and health checker (runs 100% locally on port 11434)."""

from typing import Any, AsyncIterator, Dict, List

import httpx

from app.core.config import settings


class OllamaServiceError(Exception):
    """Structured error raised when local Ollama is unreachable or misconfigured."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _model_matches(requested: str, installed_names: List[str]) -> bool:
    req = requested.strip().lower()
    for name in installed_names:
        cand = name.strip().lower()
        if cand == req or cand.split(":")[0] == req or cand == f"{req}:latest":
            return True
    return False


def _build_ollama_payload(
    *,
    system_prompt: str,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
    temperature: float,
    max_tokens: int,
    model_name: str,
    stream: bool,
) -> Dict[str, Any]:
    """Assemble standardized Ollama /api/chat payload for sync or streaming calls."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if context_text:
        messages.append(
            {
                "role": "system",
                "content": f"Retrieved Knowledge Base Context:\n{context_text}",
            }
        )
    else:
        messages.append(
            {
                "role": "system",
                "content": "Retrieved Knowledge Base Context: [No matching document chunks found in Knowledge Base.]",
            }
        )

    for turn in history:
        role = "assistant" if turn.get("role") == "ai" else "user"
        content = (turn.get("content") or "").strip()
        if content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": query})

    return {
        "model": model_name,
        "messages": messages,
        "stream": stream,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }


async def check_ollama_health() -> Dict[str, Any]:
    """Check whether local Ollama server is running and the configured model is pulled."""
    base_url = settings.OLLAMA_BASE_URL.rstrip("/")
    target_model = settings.OLLAMA_MODEL

    try:
        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            res = await client.get(f"{base_url}/api/tags")
            res.raise_for_status()
            models_data = res.json().get("models") or []
            installed = [m.get("name", "") for m in models_data if m.get("name")]
            available = _model_matches(target_model, installed)
            return {
                "provider": "ollama",
                "model": target_model,
                "reachable": True,
                "model_available": available,
                "installed_models": installed,
                "detail": (
                    f"Ollama running with model '{target_model}' ready."
                    if available
                    else f"Ollama is running, but model '{target_model}' is not pulled yet. Run: ollama pull {target_model}"
                ),
            }
    except httpx.TimeoutException:
        return {
            "provider": "ollama",
            "model": target_model,
            "reachable": False,
            "model_available": False,
            "installed_models": [],
            "detail": "Local Ollama server timed out.",
        }
    except Exception:
        return {
            "provider": "ollama",
            "model": target_model,
            "reachable": False,
            "model_available": False,
            "installed_models": [],
            "detail": "Local Ollama server is not running. Start it with: ollama serve",
        }


async def generate_ollama_chat(
    *,
    system_prompt: str,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
    temperature: float = 0.4,
    max_tokens: int = 512,
    model_override: str | None = None,
) -> str:
    """Generate a chat completion from local Ollama /api/chat."""
    base_url = settings.OLLAMA_BASE_URL.rstrip("/")
    model_name = (model_override or settings.OLLAMA_MODEL or "qwen2.5:3b").strip()
    payload = _build_ollama_payload(
        system_prompt=system_prompt,
        context_text=context_text,
        history=history,
        query=query,
        temperature=temperature,
        max_tokens=max_tokens,
        model_name=model_name,
        stream=False,
    )

    try:
        async with httpx.AsyncClient(
            timeout=settings.OLLAMA_TIMEOUT_SECONDS, trust_env=False
        ) as client:
            response = await client.post(f"{base_url}/api/chat", json=payload)
    except httpx.TimeoutException as exc:
        raise OllamaServiceError(
            code="OLLAMA_TIMEOUT",
            message=f"Local model '{model_name}' timed out while generating a response.",
        ) from exc
    except httpx.RequestError as exc:
        raise OllamaServiceError(
            code="OLLAMA_UNAVAILABLE",
            message="Local Ollama AI service is unavailable. Ensure Ollama is running on this machine.",
        ) from exc

    if response.status_code == 404:
        raise OllamaServiceError(
            code="OLLAMA_MODEL_NOT_FOUND",
            message=f"Model '{model_name}' is not installed in Ollama. Run: ollama pull {model_name}",
        )

    if response.status_code >= 400:
        raise OllamaServiceError(
            code="OLLAMA_ERROR",
            message=f"Ollama returned an error (HTTP {response.status_code}).",
        )

    data = response.json()
    answer = (data.get("message", {}).get("content") or "").strip()
    if not answer:
        raise OllamaServiceError(
            code="OLLAMA_EMPTY_RESPONSE",
            message="Local Ollama model returned an empty response.",
        )
    return answer


async def stream_ollama_chat(
    *,
    system_prompt: str,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
    temperature: float = 0.4,
    max_tokens: int = 512,
    model_override: str | None = None,
) -> AsyncIterator[str]:
    """Stream incremental text tokens from local Ollama /api/chat (NDJSON)."""
    import json

    base_url = settings.OLLAMA_BASE_URL.rstrip("/")
    model_name = (model_override or settings.OLLAMA_MODEL or "qwen2.5:3b").strip()
    payload = _build_ollama_payload(
        system_prompt=system_prompt,
        context_text=context_text,
        history=history,
        query=query,
        temperature=temperature,
        max_tokens=max_tokens,
        model_name=model_name,
        stream=True,
    )

    emitted_any = False
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.OLLAMA_TIMEOUT_SECONDS, connect=5.0),
            trust_env=False,
        ) as client:
            async with client.stream("POST", f"{base_url}/api/chat", json=payload) as response:
                if response.status_code == 404:
                    raise OllamaServiceError(
                        code="OLLAMA_MODEL_NOT_FOUND",
                        message=f"Model '{model_name}' is not installed in Ollama. Run: ollama pull {model_name}",
                    )
                if response.status_code >= 400:
                    raise OllamaServiceError(
                        code="OLLAMA_ERROR",
                        message=f"Ollama returned an error (HTTP {response.status_code}).",
                    )

                async for raw_line in response.aiter_lines():
                    line = (raw_line or "").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if chunk.get("error"):
                        raise OllamaServiceError(
                            code="OLLAMA_ERROR",
                            message=str(chunk["error"]),
                        )

                    token = chunk.get("message", {}).get("content") or ""
                    if token:
                        emitted_any = True
                        yield token

                    if chunk.get("done"):
                        break
    except httpx.TimeoutException as exc:
        raise OllamaServiceError(
            code="OLLAMA_TIMEOUT",
            message=f"Local model '{model_name}' timed out while streaming a response.",
        ) from exc
    except httpx.RequestError as exc:
        raise OllamaServiceError(
            code="OLLAMA_UNAVAILABLE",
            message="Local Ollama AI service is unavailable. Ensure Ollama is running on this machine.",
        ) from exc

    if not emitted_any:
        raise OllamaServiceError(
            code="OLLAMA_EMPTY_RESPONSE",
            message="Local Ollama model returned an empty response.",
        )
