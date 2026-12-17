"""
MyTravelHelper — Standalone Translation Module (Lab 09)
=======================================================
Provides a decoupled, synchronous interface for language detection and machine
translation powered by the free `googletrans` 4.x library.

Design goals:
  - Completely independent of `nlp_engine.py`, `app.py`, and Streamlit so the
    underlying translation provider can be swapped with zero impact elsewhere.
  - Safely wraps `googletrans` 4.x `async/await` coroutines with `asyncio`
    (works in plain scripts, unittest, Streamlit, and Jupyter notebooks).
  - Gracefully handles network/timeout/provider failures via `try/except`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
from typing import Any, Coroutine, TypeVar

from googletrans import Translator
import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 15.0
# Prefer 'dict-chrome-ex' with fallback to 'gtx' to avoid HTTP 429 rate-limits on shared IPs
GOOGLETRANS_CLIENTS = ("dict-chrome-ex", "gtx")
T = TypeVar("T")


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """
    Execute an async coroutine safely from synchronous code.

    If called inside a thread that already has a running event loop (e.g.,
    Jupyter Notebook or certain ASGI/Streamlit contexts), runs the coroutine
    inside a dedicated worker thread with its own event loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def _normalize_lang_code(raw_lang: Any) -> str:
    """Normalize language code returned by googletrans (handles str or list)."""
    if isinstance(raw_lang, list):
        raw_lang = raw_lang[0] if raw_lang else ""
    code = str(raw_lang or "").strip().lower()
    return code if code else "unknown"


async def _detect_language_async(text: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> str:
    """Internal async helper for language detection using googletrans Translator."""
    last_exc: Exception | None = None
    async with Translator(timeout=httpx.Timeout(timeout), raise_exception=True) as translator:
        for client_type in GOOGLETRANS_CLIENTS:
            try:
                detected = await translator.detect(text, client=client_type)
                return _normalize_lang_code(getattr(detected, "lang", ""))
            except Exception as exc:
                last_exc = exc
                logger.debug("googletrans detect failed with client=%s: %s", client_type, exc)

    if last_exc is not None:
        raise last_exc
    return "unknown"


async def _translate_text_async(
    text: str,
    src: str = "auto",
    dest: str = "en",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Internal async helper for text translation using googletrans Translator."""
    last_exc: Exception | None = None
    async with Translator(timeout=httpx.Timeout(timeout), raise_exception=True) as translator:
        for client_type in GOOGLETRANS_CLIENTS:
            try:
                result = await translator.translate(
                    text,
                    src=src,
                    dest=dest,
                    client=client_type,
                )
                return {
                    "original_text": text,
                    "src_lang": _normalize_lang_code(getattr(result, "src", src)),
                    "dest_lang": _normalize_lang_code(getattr(result, "dest", dest)),
                    "translated_text": str(getattr(result, "text", "") or ""),
                    "success": True,
                    "error": None,
                }
            except Exception as exc:
                last_exc = exc
                logger.debug("googletrans translate failed with client=%s: %s", client_type, exc)

    assert last_exc is not None
    raise last_exc


def detect_language(text: str) -> str:
    """
    Detect the ISO language code of the given text (e.g., 'vi', 'en', 'fr').

    Args:
        text: Input text to inspect.

    Returns:
        Lowercase language code string, or 'unknown' if text is empty or a
        network/translation error occurs.
    """
    if not text or not text.strip():
        return "unknown"

    try:
        return _run_async(_detect_language_async(text.strip()))
    except (httpx.HTTPError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        logger.warning("Language detection failed: %s", exc)
        return "unknown"
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Unexpected error during language detection: %s", exc)
        return "unknown"


def translate_text(text: str, src: str = "auto", dest: str = "en") -> dict[str, Any]:
    """
    Translate text from `src` language to `dest` language synchronously.

    Args:
        text: Source text to translate.
        src: Source language code or 'auto' for automatic language detection.
        dest: Target language code (default: 'en').

    Returns:
        A dictionary containing:
          - `original_text` (str): Original input text.
          - `src_lang` (str): Detected (or specified) source language code.
          - `dest_lang` (str): Destination language code.
          - `translated_text` (str): Translated text (falls back to original on error).
          - `success` (bool): True if translation succeeded, False otherwise.
          - `error` (str | None): Error description if `success` is False.
    """
    dest_clean = (dest or "en").strip().lower()
    src_clean = (src or "auto").strip().lower()

    if not text or not text.strip():
        return {
            "original_text": text,
            "src_lang": src_clean if src_clean != "auto" else "unknown",
            "dest_lang": dest_clean,
            "translated_text": text,
            "success": True,
            "error": None,
        }

    if src_clean != "auto" and src_clean == dest_clean:
        return {
            "original_text": text,
            "src_lang": src_clean,
            "dest_lang": dest_clean,
            "translated_text": text,
            "success": True,
            "error": None,
        }

    try:
        return _run_async(_translate_text_async(text, src=src_clean, dest=dest_clean))
    except (httpx.HTTPError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        logger.warning("Translation failed (%s -> %s): %s", src_clean, dest_clean, exc)
        return {
            "original_text": text,
            "src_lang": src_clean if src_clean != "auto" else "unknown",
            "dest_lang": dest_clean,
            "translated_text": text,
            "success": False,
            "error": str(exc),
        }
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Unexpected error during translation: %s", exc)
        return {
            "original_text": text,
            "src_lang": src_clean if src_clean != "auto" else "unknown",
            "dest_lang": dest_clean,
            "translated_text": text,
            "success": False,
            "error": str(exc),
        }
