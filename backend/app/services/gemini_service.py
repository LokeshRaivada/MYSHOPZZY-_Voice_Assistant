"""Google Gemini 2.5 Flash (async streaming LLM) & gemini-embedding-2 service using google-genai SDK."""

import asyncio
from collections import OrderedDict
from datetime import datetime, timezone
import logging
import random
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
import uuid

import numpy as np
from google import genai
from google.genai import types

from app.core.config import settings

logger = logging.getLogger("heits.gemini")
_SECRET_REDACT_RE = re.compile(
    r"(AIza[0-9A-Za-z_-]{10,}|AQ\.[0-9A-Za-z_-]{10,}|Bearer\s+[A-Za-z0-9._-]+|sk_[0-9A-Za-z_-]{8,})"
)
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_RETRYABLE_ERROR_CODES = {
    "GEMINI_RATE_LIMITED",
    "GEMINI_TIMEOUT",
    "GEMINI_SERVER_ERROR",
    "GEMINI_EMPTY_RESPONSE",
}
_QUOTA_EXHAUSTION_MARKERS = (
    "exceeded your current quota",
    "insufficient quota",
    "quota_limit_value",
    "billing",
    "check your plan",
    "free_tier",
    "limit: 0",
    "quota exceeded",
)
MAX_CONTROLLED_RETRIES = 2


class GeminiServiceError(Exception):
    """Structured error raised when Google Gemini API fails or is misconfigured."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: Optional[int] = None,
        request_id: Optional[str] = None,
        model: Optional[str] = None,
        failure_reason: Optional[str] = None,
        latency_ms: Optional[float] = None,
        retryable: Optional[bool] = None,
    ) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        self.request_id = request_id
        self.model = model
        self.failure_reason = failure_reason or code.lower()
        self.latency_ms = round(float(latency_ms), 1) if latency_ms is not None else None
        self.retryable = (
            retryable
            if retryable is not None
            else (code in _RETRYABLE_ERROR_CODES)
        )
        super().__init__(message)


_CLIENT_CACHE: Dict[Tuple[int, str, int], genai.Client] = {}
_QUERY_EMBED_CACHE: "OrderedDict[Tuple[str, int, str], Tuple[float, List[float]]]" = OrderedDict()
_QUERY_EMBED_TTL_SECONDS = 600.0
_QUERY_EMBED_MAX_ENTRIES = 256


def _get_client() -> genai.Client:
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key or "your_" in api_key.lower() or "replace" in api_key.lower():
        raise GeminiServiceError(
            "GEMINI_API_KEY_MISSING",
            "GEMINI_API_KEY is not configured. Set a regenerated key in backend/.env.",
        )
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    cache_key = (loop_id, api_key, id(genai.Client))
    cached = _CLIENT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    client = genai.Client(api_key=api_key)
    if len(_CLIENT_CACHE) > 8:
        _CLIENT_CACHE.clear()
    _CLIENT_CACHE[cache_key] = client
    return client


async def warm_gemini_llm_and_embeddings() -> None:
    """Pre-open Gemini HTTP/TLS connections for both chat streaming and query embeddings."""
    if not (settings.GEMINI_API_KEY or "").strip():
        return
    try:
        await asyncio.gather(
            embed_texts_gemini(["MyShopzzy pricing and features"], task_type="RETRIEVAL_QUERY"),
            _warm_chat_stream(),
            return_exceptions=True,
        )
    except Exception:
        pass


async def _warm_chat_stream() -> None:
    client = _get_client()
    model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
    cfg = _build_generate_config(
        system_prompt="Reply OK.",
        temperature=0.0,
        max_tokens=1,
    )
    stream = await asyncio.wait_for(
        client.aio.models.generate_content_stream(
            model=model_name,
            contents="hi",
            config=cfg,
        ),
        timeout=5.0,
    )
    async for _ in stream:
        break


def _build_generate_config(
    *,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    model_name: Optional[str] = None,
    response_mime_type: Optional[str] = None,
) -> types.GenerateContentConfig:
    kwargs: Dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if response_mime_type:
        kwargs["response_mime_type"] = response_mime_type
    resolved_m = (model_name or settings.GEMINI_MODEL or "gemini-2.5-flash").lower()
    thinking_cls = getattr(types, "ThinkingConfig", None)
    budget = getattr(settings, "GEMINI_VOICE_THINKING_BUDGET", None)
    if (
        thinking_cls is not None
        and budget is not None
        and budget >= 0
        and resolved_m.startswith("gemini-2.5")
    ):
        eff_budget = max(128, int(budget)) if resolved_m.startswith("gemini-2.5-pro") else int(budget)
        kwargs["thinking_config"] = thinking_cls(thinking_budget=eff_budget)
    return types.GenerateContentConfig(**kwargs)


def _build_gemini_contents(
    *,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
) -> List[types.Content]:
    contents: List[types.Content] = []
    for turn in history:
        role = "model" if turn.get("role") == "ai" else "user"
        text = (turn.get("content") or "").strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    if context_text:
        user_payload = (
            f"Retrieved Knowledge Base Context:\n{context_text}\n\n"
            f"Customer Question: {query}"
        )
    else:
        user_payload = query
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_payload)]))
    return contents


def _normalize_embedding(values: List[float]) -> Optional[List[float]]:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return [float(x) for x in (arr / norm).tolist()]


def _redact_error_text(raw: Any) -> str:
    text = str(raw or "")
    active_key = (settings.GEMINI_API_KEY or "").strip()
    if active_key and len(active_key) >= 8 and active_key in text:
        text = text.replace(active_key, "[REDACTED]")
    text = _SECRET_REDACT_RE.sub("[REDACTED]", text)
    return " ".join(text.split())[:280]


def _new_request_id(prefix: str = "gem") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _extract_provider_request_id(exc: Exception, fallback_id: str) -> str:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        for h_key in ("x-request-id", "x-goog-request-id", "x-cloud-trace-context"):
            val = headers.get(h_key) or headers.get(h_key.title())
            if val:
                return f"{fallback_id}/{str(val)[:32]}"
    return fallback_id


def _extract_status_code(exc: Exception) -> Optional[int]:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
        if isinstance(val, str) and val.isdigit():
            code_num = int(val)
            if 100 <= code_num <= 599:
                return code_num
    match = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", str(exc or ""))
    return int(match.group(1)) if match else None


def _effective_max_retries() -> int:
    try:
        configured = int(getattr(settings, "GEMINI_MAX_RETRIES", MAX_CONTROLLED_RETRIES))
    except (TypeError, ValueError):
        configured = MAX_CONTROLLED_RETRIES
    return max(0, min(MAX_CONTROLLED_RETRIES, configured))


def _backoff_seconds(attempt: int) -> float:
    return 0.3 if attempt == 0 else round(0.55 + random.uniform(0.02, 0.08), 3)


def _map_gemini_exception(
    exc: Exception,
    *,
    operation: str = "chat",
    model: Optional[str] = None,
    attempt: int = 0,
    elapsed_ms: Optional[float] = None,
    request_id: Optional[str] = None,
) -> Tuple[GeminiServiceError, bool]:
    resolved_model = model or settings.GEMINI_MODEL or "gemini-2.5-flash"
    req_id = request_id or _new_request_id()
    latency = round(elapsed_ms, 1) if elapsed_ms is not None else None

    if isinstance(exc, GeminiServiceError):
        if not exc.request_id:
            exc.request_id = req_id
        if not exc.model:
            exc.model = resolved_model
        if exc.latency_ms is None and latency is not None:
            exc.latency_ms = latency
        logger.warning(
            "GEMINI_CALL_FAILED ts=%s request_id=%s operation=%s model=%s status=%s reason=%s attempt=%s latency_ms=%s detail=%s",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            exc.request_id,
            operation,
            exc.model,
            exc.status_code,
            exc.failure_reason,
            attempt + 1,
            exc.latency_ms,
            _redact_error_text(exc.message),
        )
        return exc, bool(exc.retryable)

    req_id = _extract_provider_request_id(exc, req_id)
    status_code = _extract_status_code(exc)
    detail = _redact_error_text(exc)
    msg_lower = detail.lower()
    err_name = exc.__class__.__name__

    # 1. Authentication & Permission errors (401 / 403 / explicit API key rejection) — NEVER retry
    if status_code == 401 or any(
        tok in msg_lower for tok in ("api_key_invalid", "api key not valid", "api key expired", "unauthenticated", "invalid api key")
    ):
        mapped = GeminiServiceError(
            "INVALID_GEMINI_API_KEY",
            "Google Gemini authentication failed (401/Invalid Key). Verify GEMINI_API_KEY in backend/.env.",
            status_code=status_code or 401,
            request_id=req_id,
            model=resolved_model,
            failure_reason="authentication_failed",
            latency_ms=latency,
            retryable=False,
        )
    elif status_code == 403 or "permission_denied" in msg_lower or "permission denied" in msg_lower:
        mapped = GeminiServiceError(
            "GEMINI_PERMISSION_DENIED",
            "Google Gemini rejected permissions (403 Forbidden). Check API enablement and billing permissions for this key.",
            status_code=403,
            request_id=req_id,
            model=resolved_model,
            failure_reason="permission_denied",
            latency_ms=latency,
            retryable=False,
        )
    # 2. 429 Quota exhaustion vs transient Rate Limit
    elif status_code == 429 or any(
        tok in msg_lower for tok in ("429", "quota", "rate limit", "rate_limit", "ratelimit", "resource_exhausted", "too many requests")
    ):
        is_quota = any(marker in msg_lower for marker in _QUOTA_EXHAUSTION_MARKERS)
        if is_quota:
            mapped = GeminiServiceError(
                "GEMINI_QUOTA_EXCEEDED",
                "Google Gemini API quota is exhausted (429 Quota Exceeded). Check billing plan or quota limits.",
                status_code=429,
                request_id=req_id,
                model=resolved_model,
                failure_reason="quota_exceeded",
                latency_ms=latency,
                retryable=False,
            )
        else:
            mapped = GeminiServiceError(
                "GEMINI_RATE_LIMITED",
                "Google Gemini rate limit reached (429 Too Many Requests). Please wait a moment and try again.",
                status_code=429,
                request_id=req_id,
                model=resolved_model,
                failure_reason="rate_limited",
                latency_ms=latency,
                retryable=True,
            )
    # 3. Request Timeout (504 / 408 / Deadline Exceeded / asyncio.TimeoutError)
    elif isinstance(exc, asyncio.TimeoutError) or status_code in (408, 504) or "timeout" in msg_lower or "deadline_exceeded" in msg_lower:
        mapped = GeminiServiceError(
            "GEMINI_TIMEOUT",
            f"Google Gemini timed out ({status_code or 504}) while generating a response. Please try again.",
            status_code=status_code or 504,
            request_id=req_id,
            model=resolved_model,
            failure_reason="request_timeout",
            latency_ms=latency,
            retryable=True,
        )
    # 4. 400 Invalid Request (bad parameter / schema / payload) — NEVER retry
    elif status_code == 400 or "invalid_argument" in msg_lower or "bad request" in msg_lower:
        mapped = GeminiServiceError(
            "GEMINI_INVALID_REQUEST",
            f"Google Gemini rejected the request payload (400 Invalid Request) for model {resolved_model}.",
            status_code=400,
            request_id=req_id,
            model=resolved_model,
            failure_reason="invalid_request",
            latency_ms=latency,
            retryable=False,
        )
    # 5. 503 Service Unavailable (high demand / overload) vs 500/502 Server Error
    elif status_code == 503 or "unavailable" in msg_lower or "high demand" in msg_lower or "overloaded" in msg_lower:
        mapped = GeminiServiceError(
            "GEMINI_SERVER_ERROR",
            f"Google Gemini ({resolved_model}) is temporarily overloaded (503 Service Unavailable). Please retry in a moment.",
            status_code=503,
            request_id=req_id,
            model=resolved_model,
            failure_reason="service_unavailable",
            latency_ms=latency,
            retryable=True,
        )
    elif status_code in _RETRYABLE_STATUS_CODES or err_name == "ServerError" or any(tok in msg_lower for tok in ("internal", "500", "502")):
        mapped = GeminiServiceError(
            "GEMINI_SERVER_ERROR",
            f"Google Gemini encountered a temporary server error ({status_code or 500}). Please retry shortly.",
            status_code=status_code or 500,
            request_id=req_id,
            model=resolved_model,
            failure_reason="server_error",
            latency_ms=latency,
            retryable=True,
        )
    else:
        mapped = GeminiServiceError(
            "GEMINI_API_ERROR",
            f"Google Gemini API error ({status_code or err_name}).",
            status_code=status_code,
            request_id=req_id,
            model=resolved_model,
            failure_reason=err_name.lower(),
            latency_ms=latency,
            retryable=False,
        )

    logger.warning(
        "GEMINI_CALL_FAILED request_id=%s operation=%s model=%s status=%s reason=%s attempt=%s latency_ms=%s detail=%s",
        mapped.request_id,
        operation,
        mapped.model,
        mapped.status_code,
        mapped.failure_reason,
        attempt + 1,
        mapped.latency_ms,
        detail,
    )
    return mapped, bool(mapped.retryable)


async def generate_gemini_chat(
    *,
    system_prompt: str,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
    temperature: float = 0.2,
    max_tokens: int = 512,
    model_override: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    request_id: Optional[str] = None,
) -> str:
    """Call Gemini 2.5 Flash asynchronously with timeout and up to 2 controlled exponential-backoff retries."""
    client = _get_client()
    model_name = model_override or settings.GEMINI_MODEL or "gemini-2.5-flash"
    req_id = request_id or _new_request_id("gem-chat")
    eff_timeout = float(timeout_seconds or settings.GEMINI_TIMEOUT_SECONDS)
    max_retries = _effective_max_retries()
    contents = _build_gemini_contents(context_text=context_text, history=history, query=query)
    config = _build_generate_config(
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        model_name=model_name,
    )

    last_err: Optional[GeminiServiceError] = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                ),
                timeout=eff_timeout,
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise GeminiServiceError(
                    "GEMINI_EMPTY_RESPONSE",
                    "Gemini returned an empty response.",
                    request_id=req_id,
                    model=model_name,
                    failure_reason="empty_response",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    retryable=True,
                )
            return text
        except Exception as exc:
            mapped, retryable = _map_gemini_exception(
                exc,
                operation="generate_content",
                model=model_name,
                attempt=attempt,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                request_id=req_id,
            )
            last_err = mapped
            if retryable and attempt < max_retries:
                await asyncio.sleep(_backoff_seconds(attempt))
                continue
            raise mapped from exc

    raise last_err or GeminiServiceError(
        "GEMINI_API_ERROR",
        "Gemini generation failed.",
        request_id=req_id,
        model=model_name,
    )


async def extract_json_gemini(
    *,
    system_prompt: str,
    user_payload: str,
    model_override: Optional[str] = None,
    timeout_seconds: float = 1.6,
    max_tokens: int = 240,
) -> Dict[str, Any]:
    """Fast structured JSON extraction using Gemini 2.5 Flash with thinking_budget=0."""
    import json

    client = _get_client()
    model_name = model_override or settings.GEMINI_MODEL or "gemini-2.5-flash"
    kwargs: Dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": 0.0,
        "max_output_tokens": max_tokens,
        "response_mime_type": "application/json",
    }
    thinking_cls = getattr(types, "ThinkingConfig", None)
    if thinking_cls is not None and str(model_name or "").lower().startswith("gemini-2.5"):
        kwargs["thinking_config"] = thinking_cls(thinking_budget=0)
    cfg = types.GenerateContentConfig(**kwargs)
    response = await asyncio.wait_for(
        client.aio.models.generate_content(
            model=model_name,
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=user_payload)])],
            config=cfg,
        ),
        timeout=float(timeout_seconds),
    )
    raw = (getattr(response, "text", None) or "").strip()
    if not raw:
        return {}
    if raw.startswith("```"):
        raw = raw.strip("`").lstrip("json").strip()
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


async def _stream_single_model_to_queue(
    *,
    client: Any,
    model_name: str,
    contents: Any,
    config: Any,
    eff_timeout: float,
    max_retries: int,
    req_id: str,
    out_q: asyncio.Queue,
) -> None:
    """Stream chunks from a single Gemini model with controlled retries into `out_q`."""
    try:
        for attempt in range(max_retries + 1):
            emitted = False
            t0 = time.perf_counter()
            try:
                stream = await asyncio.wait_for(
                    client.aio.models.generate_content_stream(
                        model=model_name,
                        contents=contents,
                        config=config,
                    ),
                    timeout=eff_timeout,
                )
                aiter = stream.__aiter__()
                while True:
                    chunk = await asyncio.wait_for(
                        aiter.__anext__(),
                        timeout=eff_timeout,
                    )
                    delta = getattr(chunk, "text", None) or ""
                    if delta:
                        emitted = True
                        await out_q.put(("chunk", delta))
            except StopAsyncIteration:
                if emitted:
                    await out_q.put(("done", None))
                    return
                empty_err = GeminiServiceError(
                    "GEMINI_EMPTY_RESPONSE",
                    "Gemini returned an empty response stream.",
                    request_id=req_id,
                    model=model_name,
                    failure_reason="empty_response",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    retryable=True,
                )
                logger.warning(
                    "GEMINI_CALL_FAILED request_id=%s operation=stream_chat model=%s status=%s reason=empty_response attempt=%s latency_ms=%s detail=empty_stream",
                    req_id,
                    model_name,
                    None,
                    attempt + 1,
                    empty_err.latency_ms,
                )
                if attempt < max_retries:
                    await asyncio.sleep(_backoff_seconds(attempt))
                    continue
                await out_q.put(("err", empty_err))
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                mapped, retryable = _map_gemini_exception(
                    exc,
                    operation="stream_chat",
                    model=model_name,
                    attempt=attempt,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    request_id=req_id,
                )
                if not emitted and retryable and attempt < max_retries:
                    await asyncio.sleep(_backoff_seconds(attempt))
                    continue
                if not emitted and retryable:
                    logger.warning(
                        "Gemini stream_chat exhausted retries; attempting unary generate_content fallback request_id=%s model=%s",
                        req_id,
                        model_name,
                    )
                    try:
                        fallback_res = await asyncio.wait_for(
                            client.aio.models.generate_content(
                                model=model_name,
                                contents=contents,
                                config=config,
                            ),
                            timeout=min(eff_timeout, 8.0),
                        )
                        fb_text = (getattr(fallback_res, "text", None) or "").strip()
                        if fb_text:
                            await out_q.put(("chunk", fb_text))
                            await out_q.put(("done", None))
                            return
                    except Exception as fb_exc:
                        _map_gemini_exception(
                            fb_exc,
                            operation="stream_unary_fallback",
                            model=model_name,
                            attempt=attempt,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            request_id=req_id,
                        )
                await out_q.put(("err", mapped))
                return
    except asyncio.CancelledError:
        return


async def stream_gemini_chat(
    *,
    system_prompt: str,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
    temperature: float = 0.2,
    max_tokens: int = 512,
    model_override: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    request_id: Optional[str] = None,
    response_mime_type: Optional[str] = None,
    parallel_fallback_model: Optional[str] = None,
    parallel_fallback_seconds: float = 2.0,
    overall_first_token_timeout_seconds: Optional[float] = None,
) -> AsyncIterator[str]:
    """Stream chunks from Gemini, launching FALLBACK_GEMINI_MODEL in parallel if no first token arrives in 2s."""
    client = _get_client()
    model_name = model_override or settings.GEMINI_MODEL or "gemini-2.5-flash"
    req_id = request_id or _new_request_id("gem-stream")
    eff_timeout = float(timeout_seconds or settings.GEMINI_TIMEOUT_SECONDS)
    max_retries = _effective_max_retries()
    contents = _build_gemini_contents(context_text=context_text, history=history, query=query)
    config = _build_generate_config(
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        model_name=model_name,
        response_mime_type=response_mime_type,
    )

    fb_model = (
        parallel_fallback_model
        if parallel_fallback_model is not None
        else (getattr(settings, "FALLBACK_GEMINI_MODEL", None) or "")
    ).strip()
    can_parallel = bool(fb_model and fb_model != model_name and float(parallel_fallback_seconds or 0.0) > 0.0)
    total_deadline_s = (
        float(overall_first_token_timeout_seconds)
        if overall_first_token_timeout_seconds is not None and float(overall_first_token_timeout_seconds) > 0.0
        else None
    )

    q_primary: asyncio.Queue = asyncio.Queue()
    t_primary = asyncio.create_task(
        _stream_single_model_to_queue(
            client=client,
            model_name=model_name,
            contents=contents,
            config=config,
            eff_timeout=eff_timeout,
            max_retries=max_retries,
            req_id=req_id,
            out_q=q_primary,
        )
    )
    t_fb: Optional[asyncio.Task] = None
    t_race_start = time.perf_counter()

    def _remaining_total_s() -> Optional[float]:
        if total_deadline_s is None:
            return None
        return total_deadline_s - (time.perf_counter() - t_race_start)

    try:
        # Wait up to 2.0s for primary model's first item before spawning parallel fallback
        first_kind = None
        first_payload: Any = None
        primary_timed_out = False

        if can_parallel:
            wait_cap = float(parallel_fallback_seconds)
            rem = _remaining_total_s()
            if rem is not None:
                wait_cap = min(wait_cap, max(0.05, rem))
            try:
                first_kind, first_payload = await asyncio.wait_for(
                    q_primary.get(),
                    timeout=wait_cap,
                )
            except asyncio.TimeoutError:
                primary_timed_out = True
        else:
            rem = _remaining_total_s()
            if rem is not None:
                try:
                    first_kind, first_payload = await asyncio.wait_for(
                        q_primary.get(),
                        timeout=max(0.05, rem),
                    )
                except asyncio.TimeoutError as dl_exc:
                    raise GeminiServiceError(
                        "GEMINI_TIMEOUT",
                        f"Gemini did not produce a first token within {total_deadline_s:.1f}s.",
                        status_code=504,
                        request_id=req_id,
                        model=model_name,
                        failure_reason="first_token_deadline",
                        latency_ms=(time.perf_counter() - t_race_start) * 1000.0,
                        retryable=True,
                    ) from dl_exc
            else:
                first_kind, first_payload = await q_primary.get()

        if not primary_timed_out:
            if first_kind == "chunk":
                yield str(first_payload)
                while True:
                    kind, payload = await q_primary.get()
                    if kind == "chunk":
                        yield str(payload)
                    elif kind == "done":
                        return
                    elif kind == "err":
                        raise payload
            elif first_kind == "done":
                return
            elif first_kind == "err":
                raise first_payload

        # No first token within 2.0s -> launch FALLBACK_GEMINI_MODEL in parallel and race both
        q_fb: asyncio.Queue = asyncio.Queue()
        fb_config = _build_generate_config(
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            model_name=fb_model,
            response_mime_type=response_mime_type,
        )
        logger.warning(
            "GEMINI_PARALLEL_FALLBACK_START request_id=%s primary=%s fallback=%s after_ms=%.1f",
            req_id,
            model_name,
            fb_model,
            (time.perf_counter() - t_race_start) * 1000.0,
        )
        t_fb = asyncio.create_task(
            _stream_single_model_to_queue(
                client=client,
                model_name=fb_model,
                contents=contents,
                config=fb_config,
                eff_timeout=eff_timeout,
                max_retries=max_retries,
                req_id=f"{req_id}-fb",
                out_q=q_fb,
            )
        )

        active: Dict[str, Tuple[asyncio.Queue, asyncio.Task, Optional[asyncio.Task]]] = {
            "primary": (q_primary, t_primary, asyncio.create_task(q_primary.get())),
            "fallback": (q_fb, t_fb, asyncio.create_task(q_fb.get())),
        }
        winner_name: Optional[str] = None
        last_err: Optional[Exception] = None

        while active and winner_name is None:
            rem = _remaining_total_s()
            if rem is not None and rem <= 0.0:
                logger.warning(
                    "GEMINI_FIRST_TOKEN_DEADLINE request_id=%s primary=%s fallback=%s elapsed_ms=%.1f",
                    req_id,
                    model_name,
                    fb_model,
                    (time.perf_counter() - t_race_start) * 1000.0,
                )
                last_err = GeminiServiceError(
                    "GEMINI_TIMEOUT",
                    f"Gemini primary and fallback did not respond within {total_deadline_s:.1f}s.",
                    status_code=504,
                    request_id=req_id,
                    model=model_name,
                    failure_reason="first_token_deadline",
                    latency_ms=(time.perf_counter() - t_race_start) * 1000.0,
                    retryable=True,
                )
                break
            pending_gets = [entry[2] for entry in active.values() if entry[2] is not None]
            if not pending_gets:
                break
            done_gets, _ = await asyncio.wait(
                pending_gets,
                timeout=rem if rem is not None else None,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done_gets:
                logger.warning(
                    "GEMINI_FIRST_TOKEN_DEADLINE request_id=%s primary=%s fallback=%s elapsed_ms=%.1f",
                    req_id,
                    model_name,
                    fb_model,
                    (time.perf_counter() - t_race_start) * 1000.0,
                )
                last_err = GeminiServiceError(
                    "GEMINI_TIMEOUT",
                    f"Gemini primary and fallback did not respond within {total_deadline_s:.1f}s.",
                    status_code=504,
                    request_id=req_id,
                    model=model_name,
                    failure_reason="first_token_deadline",
                    latency_ms=(time.perf_counter() - t_race_start) * 1000.0,
                    retryable=True,
                )
                break
            for label in list(active.keys()):
                q_obj, prod_t, get_t = active[label]
                if get_t not in done_gets:
                    continue
                kind, payload = get_t.result()
                if kind == "chunk":
                    winner_name = label
                    active[label] = (q_obj, prod_t, None)
                    first_payload = payload
                    break
                if kind == "err":
                    last_err = payload
                active.pop(label, None)
                if not prod_t.done():
                    prod_t.cancel()

        # Cancel any pending get tasks for non-winning branch
        for label, (_q, prod_t, get_t) in list(active.items()):
            if label != winner_name:
                if get_t is not None and not get_t.done():
                    get_t.cancel()
                if prod_t is not None and not prod_t.done():
                    prod_t.cancel()

        if winner_name is None:
            if last_err is not None:
                raise last_err
            return

        win_model = model_name if winner_name == "primary" else fb_model
        logger.info(
            "GEMINI_PARALLEL_FALLBACK_RESULT request_id=%s winner=%s model=%s first_token_ms=%.1f",
            req_id,
            winner_name,
            win_model,
            (time.perf_counter() - t_race_start) * 1000.0,
        )
        yield str(first_payload)
        win_q = q_primary if winner_name == "primary" else q_fb
        while True:
            kind, payload = await win_q.get()
            if kind == "chunk":
                yield str(payload)
            elif kind == "done":
                return
            elif kind == "err":
                raise payload
    finally:
        for task_ref in (t_primary, t_fb):
            if task_ref is not None and not task_ref.done():
                task_ref.cancel()
                try:
                    await task_ref
                except (asyncio.CancelledError, Exception):
                    pass


async def embed_texts_gemini(
    texts: List[str],
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
    dimensions: Optional[int] = None,
) -> List[List[float]]:
    """Generate L2-normalized dense embeddings with consistent dimensionality via gemini-embedding-2."""
    if not texts:
        return []
    model_name = settings.GEMINI_EMBEDDING_MODEL or "gemini-embedding-2"
    target_dim = dimensions or settings.GEMINI_EMBEDDING_DIMENSIONS or 1536

    cache_key: Optional[Tuple[str, int, str]] = None
    if task_type == "RETRIEVAL_QUERY" and len(texts) == 1:
        norm_query = " ".join((texts[0] or "").strip().lower().split())
        if norm_query:
            cache_key = (model_name, int(target_dim), norm_query)
            cached_entry = _QUERY_EMBED_CACHE.get(cache_key)
            if cached_entry is not None:
                cached_at, cached_vec = cached_entry
                if (time.monotonic() - cached_at) <= _QUERY_EMBED_TTL_SECONDS and len(cached_vec) == target_dim:
                    _QUERY_EMBED_CACHE.move_to_end(cache_key)
                    return [list(cached_vec)]
                _QUERY_EMBED_CACHE.pop(cache_key, None)

    client = _get_client()
    req_id = _new_request_id("gem-emb")
    max_retries = _effective_max_retries()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=target_dim,
    )

    vectors: List[List[float]] = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        batch_contents = [
            types.Content(parts=[types.Part.from_text(text=t)]) for t in batch
        ]
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                res = await asyncio.wait_for(
                    client.aio.models.embed_content(
                        model=model_name,
                        contents=batch_contents,
                        config=config,
                    ),
                    timeout=settings.GEMINI_TIMEOUT_SECONDS,
                )
                embeddings = res.embeddings or []
                if len(embeddings) != len(batch):
                    raise GeminiServiceError(
                        "EMBEDDING_COUNT_MISMATCH",
                        f"Expected {len(batch)} embeddings from {model_name}, got {len(embeddings)}.",
                        request_id=req_id,
                        model=model_name,
                        failure_reason="embedding_count_mismatch",
                        retryable=False,
                    )
                for emb in embeddings:
                    normed = _normalize_embedding(list(emb.values))
                    if normed is None or len(normed) != target_dim:
                        raise GeminiServiceError(
                            "EMBEDDING_DIMENSION_MISMATCH",
                            f"Expected {target_dim}-dim embedding from {model_name}.",
                            request_id=req_id,
                            model=model_name,
                            failure_reason="embedding_dimension_mismatch",
                            retryable=False,
                        )
                    vectors.append(normed)
                break
            except Exception as exc:
                mapped, retryable = _map_gemini_exception(
                    exc,
                    operation="embed_content",
                    model=model_name,
                    attempt=attempt,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    request_id=req_id,
                )
                if retryable and attempt < max_retries:
                    await asyncio.sleep(_backoff_seconds(attempt))
                    continue
                raise mapped from exc
        if i + batch_size < len(texts):
            await asyncio.sleep(0.5)

    if cache_key is not None and len(vectors) == 1:
        _QUERY_EMBED_CACHE[cache_key] = (time.monotonic(), list(vectors[0]))
        _QUERY_EMBED_CACHE.move_to_end(cache_key)
        while len(_QUERY_EMBED_CACHE) > _QUERY_EMBED_MAX_ENTRIES:
            _QUERY_EMBED_CACHE.popitem(last=False)

    return vectors


async def check_gemini_health() -> Dict[str, Any]:
    """Check Gemini configuration status cleanly without exposing API keys."""
    configured = bool((settings.GEMINI_API_KEY or "").strip())
    return {
        "provider": "gemini",
        "display_name": "Google Gemini API",
        "model": settings.GEMINI_MODEL,
        "embedding_model": settings.GEMINI_EMBEDDING_MODEL,
        "embedding_dimensions": settings.GEMINI_EMBEDDING_DIMENSIONS,
        "configured": configured,
        "reachable": configured,
        "status": "Configured" if configured else "Missing GEMINI_API_KEY",
    }
