"""Voice AI response orchestration combining RAG retrieval, session memory, and local Ollama LLM."""

import time
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.knowledge_service import KnowledgeService
from app.services.ollama_service import (
    OllamaServiceError,
    generate_ollama_chat,
    stream_ollama_chat,
)
from app.services.settings_service import SettingsService

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "English": {
        "bcp47": "en-IN",
        "tts_voice": "en-IN-NeerjaNeural",
        "instruction": "Respond clearly, naturally, and concisely in English.",
    },
    "Telugu": {
        "bcp47": "te-IN",
        "tts_voice": "te-IN-ShrutiNeural",
        "instruction": "Respond clearly, naturally, and concisely in Telugu (తెలుగు script).",
    },
    "Hindi": {
        "bcp47": "hi-IN",
        "tts_voice": "hi-IN-SwaraNeural",
        "instruction": "Respond clearly, naturally, and concisely in Hindi (हिन्दी Devanagari script).",
    },
}

_CODE_TO_LANGUAGE: Dict[str, str] = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
}


class VoiceOrchestratorError(Exception):
    """Structured error raised for unsupported languages or LLM API failures."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def detect_script_language(text: Optional[str], default: str = "English") -> str:
    """Detect Telugu, Devanagari (Hindi), or Latin (English) script from Unicode ranges."""
    sample = text or ""
    te_count = sum(1 for ch in sample if 0x0C00 <= ord(ch) <= 0x0C7F)
    hi_count = sum(1 for ch in sample if 0x0900 <= ord(ch) <= 0x097F)
    if te_count > 0 and te_count >= hi_count:
        return "Telugu"
    if hi_count > 0:
        return "Hindi"
    if any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in sample):
        return "English"
    return default


def validate_language(language: Optional[str], *, allow_auto: bool = False) -> str:
    """Ensure requested language is English, Telugu, Hindi (or Auto when allowed)."""
    target = (language or "English").strip()
    if allow_auto and target.lower() == "auto":
        return "Auto"
    if target not in SUPPORTED_LANGUAGES:
        supported_list = ", ".join(SUPPORTED_LANGUAGES.keys())
        extra = ", or Auto" if allow_auto else ""
        raise VoiceOrchestratorError(
            code="UNSUPPORTED_LANGUAGE",
            message=f"Unsupported language '{target}'. Supported languages: {supported_list}{extra}.",
        )
    return target


def resolve_effective_language(
    requested_language: Optional[str],
    *,
    text_sample: Optional[str] = None,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
) -> str:
    """Resolve concrete English/Telugu/Hindi language from manual choice or Auto detection."""
    validated = validate_language(requested_language, allow_auto=True)
    if validated != "Auto":
        return validated

    if text_sample:
        script_lang = detect_script_language(text_sample, default="")
        if script_lang in {"Telugu", "Hindi"}:
            return script_lang

    if detected_code:
        short = detected_code.strip().lower().split("-")[0].split("_")[0]
        if short in _CODE_TO_LANGUAGE:
            return _CODE_TO_LANGUAGE[short]

    if text_sample:
        script_lang = detect_script_language(text_sample, default="")
        if script_lang == "English":
            return "English"

    if fallback_language in SUPPORTED_LANGUAGES:
        return fallback_language
    return "English"


def get_llm_status() -> Dict[str, Any]:
    """Report the configured LLM provider without exposing internal URLs or secrets."""
    provider = (settings.LLM_PROVIDER or "ollama").strip().lower()
    if provider == "ollama":
        return {
            "configured": True,
            "provider": "ollama",
            "model": settings.OLLAMA_MODEL,
            "local": True,
        }
    if provider == "gemini" and settings.GEMINI_API_KEY:
        return {
            "configured": True,
            "provider": "gemini",
            "model": settings.GEMINI_MODEL,
            "local": False,
        }
    if settings.OPENAI_API_KEY and provider == "openai":
        return {"configured": True, "provider": "openai", "local": False}
    if settings.GROQ_API_KEY and provider == "groq":
        return {"configured": True, "provider": "groq", "local": False}
    return {"configured": False, "provider": "rag_grounded_local", "local": True}


async def _call_gemini(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    context_text: str,
    history: List[Dict[str, str]],
    query: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Call Google Gemini generateContent API using x-goog-api-key header (never in URL)."""
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    contents: List[Dict[str, Any]] = []
    for turn in history:
        role = "model" if turn.get("role") == "ai" else "user"
        text = (turn.get("content") or "").strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})

    user_prompt = (
        f"Retrieved Knowledge Base Context:\n{context_text}\n\nCustomer Question: {query}"
        if context_text
        else (
            "Retrieved Knowledge Base Context: [No matching document chunks found in Knowledge Base.]\n\n"
            f"Customer Question: {query}"
        )
    )
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            **({"thinkingConfig": {"thinkingBudget": 0}} if "2.5" in model else {}),
        },
    }

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.post(
                endpoint,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
            )
    except httpx.TimeoutException as exc:
        raise VoiceOrchestratorError(
            code="GEMINI_TIMEOUT",
            message="Google Gemini API timed out. Please try your question again.",
        ) from exc
    except httpx.RequestError as exc:
        raise VoiceOrchestratorError(
            code="GEMINI_CONNECTION_ERROR",
            message="Unable to reach Google Gemini API. Check internet connection.",
        ) from exc

    if response.status_code in (400, 401, 403):
        err_text = response.text.lower()
        if "api_key_invalid" in err_text or "api key" in err_text or response.status_code in (401, 403):
            raise VoiceOrchestratorError(
                code="INVALID_GEMINI_API_KEY",
                message="Invalid or unauthorized Gemini API key. Check GEMINI_API_KEY in backend/.env.",
            )
        raise VoiceOrchestratorError(
            code="GEMINI_BAD_REQUEST",
            message=f"Gemini rejected the request (HTTP {response.status_code}).",
        )

    if response.status_code == 429:
        raise VoiceOrchestratorError(
            code="GEMINI_RATE_LIMITED",
            message="Gemini API quota or rate limit exceeded. Please wait briefly and try again.",
        )

    if response.status_code >= 500:
        raise VoiceOrchestratorError(
            code="GEMINI_SERVER_ERROR",
            message=f"Google Gemini service error (HTTP {response.status_code}).",
        )

    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise VoiceOrchestratorError(
            code="GEMINI_EMPTY_RESPONSE",
            message="Gemini returned no candidate response.",
        )

    parts = candidates[0].get("content", {}).get("parts") or []
    text_out = " ".join(p.get("text", "") for p in parts if p.get("text")).strip()
    if not text_out:
        raise VoiceOrchestratorError(
            code="GEMINI_EMPTY_RESPONSE",
            message="Gemini returned an empty response.",
        )
    return text_out


async def _prepare_turn_context(
    db: Session,
    *,
    query: str,
    language_override: Optional[str] = None,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
) -> Dict[str, Any]:
    """Resolve effective language, query PostgreSQL Hybrid Vector + BM25 RAG, and construct prompts."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise VoiceOrchestratorError(
            code="EMPTY_QUERY",
            message="No speech or text was detected. Please speak clearly or type a question.",
        )

    app_settings = SettingsService(db).get_or_create_default()
    requested_lang = language_override or app_settings.language
    effective_language = resolve_effective_language(
        requested_lang,
        text_sample=clean_query,
        detected_code=detected_code,
        fallback_language=fallback_language,
    )
    lang_meta = SUPPORTED_LANGUAGES[effective_language]
    top_k = max(1, min(20, app_settings.rag_top_k))

    t_rag = time.perf_counter()
    total_chunks, matches, retrieval_mode = await KnowledgeService(
        db
    ).search_knowledge_hybrid(clean_query, top_k=top_k)
    rag_ms = round((time.perf_counter() - t_rag) * 1000.0, 1)

    context_blocks = [
        f"[Source: {m['document_name']} | Chunk #{m['chunk_index']}]\n{m['content']}"
        for m in matches
    ]
    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        "You are the HEITS AI Voice Assistant for customer support. "
        f"{lang_meta['instruction']} "
        "Answer directly with ONLY the exact requested facts in 1-2 short sentences. "
        "Do NOT add greetings, filler phrases, background theory, or extra unrequested explanations unless explicitly asked. "
        "STRICT GROUNDING RULE: Use the Retrieved Knowledge Base Context and Conversation History to answer. "
        "If the retrieved context does not contain the answer, respond concisely stating that you couldn't find that information in the uploaded documents—do NOT invent or guess facts."
    )

    return {
        "clean_query": clean_query,
        "app_settings": app_settings,
        "language": effective_language,
        "bcp47": lang_meta["bcp47"],
        "total_chunks": total_chunks,
        "matches": matches,
        "retrieval_mode": retrieval_mode,
        "context_text": context_text,
        "system_prompt": system_prompt,
        "rag_ms": rag_ms,
        "llm_info": get_llm_status(),
    }


def _build_local_rag_fallback(
    *, clean_query: str, matches: List[Dict[str, Any]], total_chunks: int
) -> str:
    if matches:
        top = matches[0]
        return (
            f"Based on {top['document_name']} (Chunk #{top['chunk_index']}): "
            f"{top['content']}"
        )
    if total_chunks == 0:
        return (
            "No documents are currently indexed in the Knowledge Base, and no local LLM is configured. "
            "Upload a PDF/DOCX and ensure Ollama is running."
        )
    return (
        f"I searched {total_chunks} indexed knowledge chunk(s), but none matched your query "
        f'"{clean_query}". Please try a question related to your uploaded documents.'
    )


async def generate_assistant_response(
    db: Session,
    *,
    query: str,
    history: List[Dict[str, str]],
    language_override: Optional[str] = None,
    detected_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve RAG context from PostgreSQL and generate a grounded conversational reply."""
    ctx = await _prepare_turn_context(
        db,
        query=query,
        language_override=language_override,
        detected_code=detected_code,
    )
    app_settings = ctx["app_settings"]
    llm_info = ctx["llm_info"]
    t_llm = time.perf_counter()

    # 1. Local Ollama (Primary Free Local LLM: qwen2.5:3b)
    if llm_info["provider"] == "ollama":
        model_name = settings.OLLAMA_MODEL or "qwen2.5:3b"
        try:
            answer = await generate_ollama_chat(
                system_prompt=ctx["system_prompt"],
                context_text=ctx["context_text"],
                history=history,
                query=ctx["clean_query"],
                temperature=app_settings.temperature,
                max_tokens=app_settings.max_tokens,
                model_override=model_name,
            )
        except OllamaServiceError as exc:
            raise VoiceOrchestratorError(code=exc.code, message=exc.message) from exc

        return {
            "text": answer,
            "mode": "ollama",
            "model": model_name,
            "sources": ctx["matches"],
            "grounded": len(ctx["matches"]) > 0,
            "total_chunks_searched": ctx["total_chunks"],
            "language": ctx["language"],
            "bcp47": ctx["bcp47"],
            "rag_ms": ctx["rag_ms"],
            "llm_ms": round((time.perf_counter() - t_llm) * 1000.0, 1),
        }

    # 2. Optional Google Gemini API (only when LLM_PROVIDER=gemini)
    if llm_info["provider"] == "gemini" and settings.GEMINI_API_KEY:
        model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
        answer = await _call_gemini(
            api_key=settings.GEMINI_API_KEY,
            model=model_name,
            system_prompt=ctx["system_prompt"],
            context_text=ctx["context_text"],
            history=history,
            query=ctx["clean_query"],
            temperature=app_settings.temperature,
            max_tokens=app_settings.max_tokens,
        )
        return {
            "text": answer,
            "mode": "gemini",
            "model": model_name,
            "sources": ctx["matches"],
            "grounded": len(ctx["matches"]) > 0,
            "total_chunks_searched": ctx["total_chunks"],
            "language": ctx["language"],
            "bcp47": ctx["bcp47"],
            "rag_ms": ctx["rag_ms"],
            "llm_ms": round((time.perf_counter() - t_llm) * 1000.0, 1),
        }

    # 3. Optional OpenAI / Groq fallback if configured instead of Ollama
    if llm_info["provider"] in ("openai", "groq"):
        api_url = (
            "https://api.openai.com/v1/chat/completions"
            if llm_info["provider"] == "openai"
            else "https://api.groq.com/openai/v1/chat/completions"
        )
        api_key = (
            settings.OPENAI_API_KEY
            if llm_info["provider"] == "openai"
            else settings.GROQ_API_KEY
        )
        model_name = (
            app_settings.ai_model
            if llm_info["provider"] == "openai"
            else "llama-3.1-8b-instant"
        )

        messages = [{"role": "system", "content": ctx["system_prompt"]}]
        if ctx["context_text"]:
            messages.append(
                {
                    "role": "system",
                    "content": f"Knowledge Base Context:\n{ctx['context_text']}",
                }
            )
        for turn in history:
            messages.append(
                {
                    "role": "assistant" if turn["role"] == "ai" else "user",
                    "content": turn["content"],
                }
            )
        messages.append({"role": "user", "content": ctx["clean_query"]})

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                res = await client.post(
                    api_url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model_name,
                        "messages": messages,
                        "temperature": app_settings.temperature,
                        "max_tokens": app_settings.max_tokens,
                    },
                )
                res.raise_for_status()
                answer = res.json()["choices"][0]["message"]["content"].strip()
                return {
                    "text": answer,
                    "mode": llm_info["provider"],
                    "model": model_name,
                    "sources": ctx["matches"],
                    "grounded": len(ctx["matches"]) > 0,
                    "total_chunks_searched": ctx["total_chunks"],
                    "language": ctx["language"],
                    "bcp47": ctx["bcp47"],
                    "rag_ms": ctx["rag_ms"],
                    "llm_ms": round((time.perf_counter() - t_llm) * 1000.0, 1),
                }
        except Exception as exc:
            raise VoiceOrchestratorError(
                code="LLM_API_ERROR",
                message=f"LLM provider request failed ({exc.__class__.__name__}).",
            ) from exc

    reply = _build_local_rag_fallback(
        clean_query=ctx["clean_query"],
        matches=ctx["matches"],
        total_chunks=ctx["total_chunks"],
    )
    return {
        "text": reply,
        "mode": "rag_grounded_local",
        "model": "bm25-rag",
        "sources": ctx["matches"],
        "grounded": len(ctx["matches"]) > 0,
        "total_chunks_searched": ctx["total_chunks"],
        "language": ctx["language"],
        "bcp47": ctx["bcp47"],
        "rag_ms": ctx["rag_ms"],
        "llm_ms": round((time.perf_counter() - t_llm) * 1000.0, 1),
    }


async def stream_assistant_response(
    db: Session,
    *,
    query: str,
    history: List[Dict[str, str]],
    language_override: Optional[str] = None,
    detected_code: Optional[str] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Yield incremental LLM response tokens (live Ollama streaming) + final grounded metadata."""
    ctx = await _prepare_turn_context(
        db,
        query=query,
        language_override=language_override,
        detected_code=detected_code,
    )
    app_settings = ctx["app_settings"]
    llm_info = ctx["llm_info"]
    model_name = (
        (settings.OLLAMA_MODEL or "qwen2.5:3b")
        if llm_info["provider"] == "ollama"
        else llm_info.get("model") or "bm25-rag"
    )

    yield {
        "event": "rag_ready",
        "mode": llm_info["provider"],
        "model": model_name,
        "sources": ctx["matches"],
        "grounded": len(ctx["matches"]) > 0,
        "total_chunks_searched": ctx["total_chunks"],
        "language": ctx["language"],
        "bcp47": ctx["bcp47"],
        "rag_ms": ctx["rag_ms"],
    }

    if llm_info["provider"] == "ollama":
        t_llm = time.perf_counter()
        first_token_ms: Optional[float] = None
        chunks: List[str] = []
        try:
            async for token in stream_ollama_chat(
                system_prompt=ctx["system_prompt"],
                context_text=ctx["context_text"],
                history=history,
                query=ctx["clean_query"],
                temperature=app_settings.temperature,
                max_tokens=app_settings.max_tokens,
                model_override=model_name,
            ):
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
                chunks.append(token)
                yield {"event": "delta", "text": token}
        except OllamaServiceError as exc:
            raise VoiceOrchestratorError(code=exc.code, message=exc.message) from exc

        full_text = "".join(chunks).strip()
        if not full_text:
            raise VoiceOrchestratorError(
                code="OLLAMA_EMPTY_RESPONSE",
                message="Local Ollama model returned an empty response.",
            )

        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
        yield {
            "event": "complete",
            "text": full_text,
            "mode": "ollama",
            "model": model_name,
            "sources": ctx["matches"],
            "grounded": len(ctx["matches"]) > 0,
            "total_chunks_searched": ctx["total_chunks"],
            "language": ctx["language"],
            "bcp47": ctx["bcp47"],
            "rag_ms": ctx["rag_ms"],
            "llm_first_token_ms": first_token_ms or llm_ms,
            "llm_ms": llm_ms,
        }
        return

    result = await generate_assistant_response(
        db,
        query=ctx["clean_query"],
        history=history,
        language_override=ctx["language"],
        detected_code=detected_code,
    )
    yield {"event": "delta", "text": result["text"]}
    yield {
        "event": "complete",
        **result,
        "llm_first_token_ms": result.get("llm_ms"),
    }


async def generate_conversation_summary(
    messages: List[Dict[str, str]],
    *,
    duration_seconds: int = 0,
    language: str = "English",
) -> str:
    """Summarize a conversation using local Ollama (or Gemini if configured), with fallback."""
    if not messages:
        return f"Voice session ended ({duration_seconds}s) with no recorded turns."

    transcript_text = "\n".join(
        f"{'Customer' if m.get('speaker') == 'customer' else 'HEITS AI'}: {m.get('content', '')}"
        for m in messages[-16:]
    )
    resolved_lang = resolve_effective_language(language, text_sample=transcript_text)
    summary_prompt = (
        f"Summarize this HEITS customer support voice conversation concisely in 1-2 sentences in {resolved_lang}. "
        "Mention the customer's main enquiry and whether it was answered."
    )

    provider = (settings.LLM_PROVIDER or "ollama").strip().lower()
    if provider == "ollama":
        try:
            summary = await generate_ollama_chat(
                system_prompt=summary_prompt,
                context_text="",
                history=[],
                query=transcript_text,
                temperature=0.2,
                max_tokens=160,
                model_override=settings.OLLAMA_MODEL or "qwen2.5:3b",
            )
            if summary:
                return summary
        except OllamaServiceError:
            pass
    elif provider == "gemini" and settings.GEMINI_API_KEY:
        try:
            summary = await _call_gemini(
                api_key=settings.GEMINI_API_KEY,
                model=settings.GEMINI_MODEL or "gemini-2.5-flash",
                system_prompt=summary_prompt,
                context_text="",
                history=[],
                query=transcript_text,
                temperature=0.2,
                max_tokens=160,
            )
            if summary:
                return summary
        except VoiceOrchestratorError:
            pass

    customer_msgs = [m["content"] for m in messages if m.get("speaker") == "customer"]
    first_q = customer_msgs[0][:110] if customer_msgs else "General enquiry"
    return (
        f"Voice session ({duration_seconds}s, {len(messages)} turns). "
        f"Primary topic: {first_q}"
    )
