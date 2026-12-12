"""
Dual Gemini Connector (Mode C: Isolated Edge/Chrome App Browser + Official Gemini API SSE)
----------------------------------------------------------------------------------------
1. BrowserGeminiBackend (Mode B - Default zero-API-key option):
   - Launches Microsoft Edge or Google Chrome in chromeless app mode (--app=https://gemini.google.com/app)
     with user data isolated strictly under %LOCALAPPDATA%\\VoiceCompanionData\\BrowserProfile.
   - Two-phase Google login: if unauthenticated, closes CDP and opens a normal un-debugged window
     so Google does NOT block sign-in ("This browser or app may not be secure"); once signed in,
     relaunches with local CDP and automatically hides the window into the background (with show/hide toggle).
   - Loads DOM selectors dynamically from selectors.json (no hardcoded fragile selectors).
   - Injects text safely without innerHTML (TrustedHTML CSP compliant) and uses a DOM MutationObserver
     for real-time incremental sentence streaming into Fish Audio 2-worker parallel TTS!

2. OfficialGeminiApiBackend (Mode A - Optional ultra-low-latency SSE):
   - Streams Gemini REST generateContent SSE with multi-turn history & system_instruction.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from src.controller.jp_conversation_coach import (
    build_jp_coach_bilingual_addon,
    build_jp_coach_turn_reminder,
)
from src.controller.persona_enhancer import (
    CHARACTER_DNA_HEADER_PREFIX,
    CHARACTER_DNA_HEADER_PREFIX_KO,
    build_variant_opening_instruction,
    get_llm_temperature_for_variant,
    has_character_dna_header,
)
from src.controller.register_drift_guard import (
    build_register_repair_cues,
    detect_register_drift,
)
from src.utils import app_paths as _app_paths
from src.utils.app_paths import get_browser_profile_dir, get_selectors_path

from src.controller.llm_stream_parsers import (
    AI_PROVIDERS,
    AI_PROVIDER_LABELS,
    AI_PROVIDER_SHORT_NAMES,
    BILINGUAL_STREAM_OUTPUT_RULE,
    BilingualSentenceStreamParser,
    CHATGPT_API_MODELS,
    CHATGPT_API_MODEL_LABELS,
    CHATGPT_BROWSER_MODELS,
    CHATGPT_BROWSER_MODEL_LABELS,
    CLAUDE_API_MODELS,
    CLAUDE_API_MODEL_LABELS,
    CLAUDE_BROWSER_MODELS,
    CLAUDE_BROWSER_MODEL_LABELS,
    DEFAULT_CHATGPT_URL,
    DEFAULT_CLAUDE_URL,
    DEFAULT_GEMINI_URL,
    DEFAULT_PROVIDER_URLS,
    GEMINI_API_MODELS,
    GEMINI_API_MODEL_LABELS,
    GEMINI_BROWSER_MODELS,
    GEMINI_BROWSER_MODEL_LABELS,
    GEMINI_FREE_FALLBACK_MODELS,
    GEMINI_THINKING_LEVELS,
    GEMINI_THINKING_LEVEL_LABELS,
    IDLE_PING_COACH_SYSTEM_RULE,
    IDLE_PING_SYSTEM_RULE,
    IDLE_PING_TOKEN,
    IncrementalSentenceSplitter,
    JAPANESE_VOICE_OUTPUT_LOCK,
    KOREAN_VOICE_OUTPUT_LOCK,
    PERSONA_REFRESH_INTERVAL_TURNS,
    SCREEN_CHANGE_REACT_TOKEN,
    STUDY_STUCK_CHECKIN_TOKEN,
    _ALLOWED_CHATGPT_LOGIN_HOSTS,
    _ALLOWED_CHATGPT_WEB_HOSTS,
    _ALLOWED_CLAUDE_API_HOSTS,
    _ALLOWED_CLAUDE_LOGIN_HOSTS,
    _ALLOWED_CLAUDE_WEB_HOSTS,
    _ALLOWED_GEMINI_API_HOSTS,
    _ALLOWED_GEMINI_LOGIN_HOSTS,
    _ALLOWED_GEMINI_WEB_HOSTS,
    _ALLOWED_IMAGE_MIMES,
    _ALLOWED_OPENAI_API_HOSTS,
    _ALLOWED_PROVIDER_LOGIN_HOSTS,
    _ALLOWED_PROVIDER_WEB_HOSTS,
    _BILINGUAL_SEP_RE,
    _DEFAULT_MAX_CDP_FRAME_BYTES,
    _DEFAULT_MAX_CDP_MESSAGE_BYTES,
    _GEMINI_NON_CHAT_TOKENS,
    _IDLE_PING_SILENCE_CUE,
    _LEGACY_BROWSER_MODEL_MAP,
    _MAX_CDP_CONTROL_FRAME_BYTES,
    _MAX_CDP_FRAGMENTS,
    _MAX_CDP_HANDSHAKE_BYTES,
    _MAX_CDP_HTTP_JSON_BYTES,
    _MAX_CDP_SEND_BYTES,
    _MAX_GEMINI_API_ERROR_BYTES,
    _MAX_GEMINI_API_JSON_BYTES,
    _MAX_GEMINI_SSE_LINE_CHARS,
    _MAX_GEMINI_SSE_TOTAL_CHARS,
    _MAX_SELECTORS_FILE_BYTES,
    _MAX_SELECTOR_COUNT,
    _MAX_SELECTOR_LEN,
    _MAX_VISION_IMAGE_BYTES,
    _REFRESH_HEADER_MARKERS,
    _RE_API_KEY_CTRL,
    _RE_CITATIONS,
    _RE_CODE_FENCE,
    _RE_CTRL_NON_SPACE,
    _RE_CTRL_OR_WS,
    _RE_GEMINI_CHROME_PREFIX,
    _RE_HANGUL_ALL,
    _RE_HANGUL_TTS_STRIP,
    _RE_IDLE_ECHO,
    _RE_INLINE_CODE,
    _RE_INLINE_MD_DRIFT,
    _RE_JP_AND_KANJI_TTS_STRIP,
    _RE_JP_KANA_TTS_STRIP,
    _RE_JP_SCRIPT,
    _RE_KO_DUP_PUNCT,
    _RE_KO_LEADING_PUNCT,
    _RE_KO_SPACE_BEFORE_PUNCT,
    _RE_KO_TO_JP_BOUNDARY,
    _RE_MD_BOLD,
    _RE_MD_HEADING,
    _RE_MD_LINK,
    _RE_MD_LIST,
    _RE_MULTI_SPACE,
    _RE_PIPE_SEPS,
    _RE_PROVIDER_MODEL_TOKENS,
    _RE_REDACT_AIZA,
    _RE_REDACT_BEARER,
    _RE_REDACT_DPAPI,
    _RE_REDACT_HEADER_SECRET,
    _RE_REDACT_JSON_SECRET,
    _RE_REDACT_QUERY_SECRET,
    _RE_REDACT_SK,
    _RE_SAFE_GEMINI_MODEL,
    _RE_SPECIAL_MD,
    _RE_STAGE_PARENS,
    _RE_STUDY_VISUAL_FALLBACK,
    _RE_UNSAFE_MODEL_CHARS,
    _RE_URL,
    _RE_VOICE_TAG,
    _SENTENCE_SPLIT_RE,
    _TRANSIENT_PREFIX_HEADERS,
    _TRIGGER_TOKENS,
    _WS_GUID,
    _build_compact_memory_delta,
    _build_effective_refresh_block,
    _build_japanese_repair_prompt,
    _build_korean_repair_prompt,
    _build_next_turn_drift_correction_note,
    _build_register_repair_prompt,
    _coerce_finite_float,
    _create_study_visual_filter,
    _dispatch_study_visuals,
    _extract_bilingual_jp_side,
    _extract_cumulative_dom_delta,
    _has_persona_refresh_header,
    _is_character_dna_already_embedded,
    _is_trusted_page_url,
    _js_literal,
    _needs_japanese_repair_retry,
    _needs_korean_repair_retry,
    _normalize_vision_image,
    _redact_secrets_fallback,
    _resolve_drift_reply_lang,
    _sanitize_assistant_reply_for_history,
    _sanitize_opening_for_banmal,
    _scrub_secrets,
    _strip_bilingual_ko_side_for_history,
    _strip_leading_transient_blocks,
    _strip_study_visual_for_storage,
    _strip_turn_wrapper_for_history,
    _validate_api_key_header,
    _validate_api_model_id,
    _validate_gemini_model_id,
    _validate_https_url,
    build_api_thinking_config,
    build_first_message_prompt,
    coerce_safe_api_model_id,
    extract_safe_api_model_id,
    extract_voice_tag_prefix,
    get_provider_api_models,
    get_provider_browser_models,
    get_provider_default_api_model,
    get_provider_default_browser_model,
    has_japanese_script,
    has_korean_script,
    is_hangul_dominant,
    is_japanese_dominant,
    is_valid_gemini_url,
    is_valid_provider_url,
    normalize_ai_provider,
    pick_best_gemini_free_model,
    sanitize_gemini_spoken_text,
    sanitize_japanese_tts_text,
    sanitize_korean_subtitle_out,
    sanitize_korean_tts_text,
    split_legacy_browser_model,
    strip_voice_persona_tags,
    validate_gemini_url,
    validate_provider_url,
    wrap_user_turn_for_japanese_lock,
)
from src.controller.llm_api_backends import (
    BaseOfficialApiBackend,
    OfficialClaudeApiBackend,
    OfficialGeminiApiBackend,
    OfficialOpenAIApiBackend,
)


_DEFAULT_SELECTORS: dict[str, Any] = {
    "url": DEFAULT_GEMINI_URL,
    "input_selectors": [
        "div.ql-editor[aria-label*='Gemini']",
        "rich-textarea div.ql-editor[contenteditable='true']",
        "rich-textarea div[contenteditable='true']",
        "div[role='textbox'][contenteditable='true']",
        "div[contenteditable='true']",
        "textarea",
    ],
    "send_button_selectors": [
        "button[aria-label*='메시지 보내기']:not([disabled]):not([aria-disabled='true'])",
        "button.send-button:not([disabled]):not([aria-disabled='true'])",
        "button[aria-label*='전송']:not([disabled]):not([aria-disabled='true'])",
        "button[aria-label*='보내기']:not([disabled]):not([aria-disabled='true'])",
        "button[aria-label*='Send']:not([disabled]):not([aria-disabled='true'])",
        "button[aria-label*='送信']:not([disabled]):not([aria-disabled='true'])",
        "send-button button:not([disabled])",
    ],
    "stop_button_selectors": [
        "button[aria-label*='대답 생성 중지']",
        "button[aria-label*='대답 중지']",
        "button[aria-label*='응답 중지']",
        "button[aria-label*='생성 중지']",
        "button[aria-label*='생성 중단']",
        "button[aria-label*='Stop response']",
        "button[aria-label*='Stop generating']",
        "button.stop",
        "button:has(mat-icon[fonticon='stop'])",
        "input-area-v2 button[aria-label*='중지']",
        "input-area-v2 button[aria-label*='Stop']",
        "input-area-v2 button[aria-label*='停止']",
        "form button[aria-label*='중지']",
        "form button[aria-label*='Stop']",
        "form button[aria-label*='停止']",
        ".input-area button[aria-label*='중지']",
        ".input-area button[aria-label*='Stop']",
    ],
    "response_selectors": [
        "model-response message-content .markdown",
        "model-response .model-response-text",
        "model-response message-content",
        "message-content .markdown",
        "model-response structured-content-container",
        "model-response .response-content",
    ],
    "new_chat_selectors": [
        "a[aria-label*='새 채팅']",
        "button[aria-label*='새 채팅']",
        "a[aria-label*='New chat']",
        "button[aria-label*='New chat']",
        "a[href='/app']",
    ],
    "login_required_selectors": [
        "a[href*='accounts.google.com/ServiceLogin']",
        "a[href*='#signed_out']",
        "a[href*='while-signed-out']",
        "a[aria-label*='로그인']",
        "a[aria-label*='Sign in']",
        "button[aria-label*='로그인']",
        "button[aria-label*='Sign in']",
    ],
}

_DEFAULT_CLAUDE_SELECTORS: dict[str, Any] = {
    "url": DEFAULT_CLAUDE_URL,
    "input_selectors": [
        "div[data-testid='chat-input'][contenteditable='true']",
        "div.ProseMirror[contenteditable='true'][role='textbox']",
        "div.ProseMirror[contenteditable='true']",
        "fieldset div[contenteditable='true']",
        "div[role='textbox'][contenteditable='true']",
        "textarea",
    ],
    "send_button_selectors": [
        "button[aria-label='Send message']:not([disabled]):not([aria-disabled='true'])",
        "button[aria-label='메시지 보내기']:not([disabled]):not([aria-disabled='true'])",
        "button[data-testid='send-button']:not([disabled]):not([aria-disabled='true'])",
        "fieldset button[aria-label*='Send']:not([aria-label*='feedback' i]):not([disabled]):not([aria-disabled='true'])",
        "form button[aria-label*='Send']:not([aria-label*='feedback' i]):not([disabled]):not([aria-disabled='true'])",
        "fieldset button[aria-label*='보내기']:not([aria-label*='피드백']):not([disabled]):not([aria-disabled='true'])",
        "fieldset button[aria-label*='전송']:not([aria-label*='피드백']):not([disabled]):not([aria-disabled='true'])",
        "button[aria-label*='메시지 보내기']:not([disabled]):not([aria-disabled='true'])",
        "button[aria-label*='送信']:not([disabled]):not([aria-disabled='true'])",
    ],
    "stop_button_selectors": [
        "button[data-testid='stop-button']",
        "button[aria-label='Stop response']",
        "button[aria-label='Stop generating']",
        "button[aria-label='응답 중지']",
        "button[aria-label='생성 중지']",
        "fieldset button[aria-label*='Stop']",
        "form button[aria-label*='Stop']",
        "div[role='button'][aria-label*='Stop response']",
        "fieldset button[aria-label*='중지']",
        "fieldset button[aria-label*='停止']",
    ],
    "response_selectors": [
        ".font-claude-response",
        ".font-claude-message",
        "[data-testid='assistant-message']",
        "div[data-test-render-count] .font-claude-response",
    ],
    "new_chat_selectors": [
        "a[href='/new']",
        "a[aria-label*='New chat']",
        "button[aria-label*='New chat']",
        "a[aria-label*='새 채팅']",
        "button[aria-label*='새 채팅']",
    ],
    "login_required_selectors": [
        "input[type='email']",
        "input[name='email']",
        "button[data-testid='login-button']",
        "button[data-testid*='login']",
        "a[href*='/login']",
        "a[href*='/signup']",
        "button[aria-label*='Continue with Google']",
        "button[aria-label*='Log in']",
        "button[aria-label*='Sign in']",
    ],
}

_DEFAULT_CHATGPT_SELECTORS: dict[str, Any] = {
    "url": DEFAULT_CHATGPT_URL,
    "input_selectors": [
        "div.ProseMirror[data-composer-markdown][contenteditable='true']",
        "div[data-composer-markdown][contenteditable='true']",
        "#prompt-textarea",
        "div#prompt-textarea[contenteditable='true']",
        "div.ProseMirror#prompt-textarea",
        "#mobile-composer-prompt",
        "textarea[name='prompt']",
        "div[role='textbox'][contenteditable='true']",
        "textarea[data-id='root']",
        "textarea",
    ],
    "send_button_selectors": [
        "button[data-testid='send-button']:not([disabled]):not([aria-disabled='true']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "#composer-submit-button:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[data-testid='composer-submit-button']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[data-composer-submit]:not([disabled]):not([aria-disabled='true']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[aria-label*='Send prompt']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[aria-label*='프롬프트 보내기']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[aria-label*='메시지 보내기']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[aria-label*='보내기']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[aria-label*='Send']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "button[aria-label*='送信']:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
        "form button[type='submit'][aria-label]:not([disabled]):not([aria-disabled='true']):not([data-testid='stop-button']):not([data-testid='composer-speech-button']):not([data-stop-generating]):not([data-visually-disabled]):not([data-composer-voice-start])",
    ],
    "stop_button_selectors": [
        "button[data-testid='stop-button']",
        "button[data-stop-generating]",
        "button[aria-label*='Stop streaming']",
        "button[aria-label*='Stop generating']",
        "button[aria-label*='스트리밍 중지']",
        "button[aria-label*='생성 중단']",
        "button[aria-label*='생성 중지']",
        "form button[aria-label*='중단']",
        "form button[aria-label*='중지']",
        "form button[aria-label*='Stop']",
        "form button[aria-label*='停止']",
        "[data-composer-footer-responsive] button[aria-label*='중단']",
        "[data-composer-footer-responsive] button[aria-label*='중지']",
        "[data-composer-footer-responsive] button[aria-label*='Stop']",
        "[data-composer-footer-responsive] button[aria-label*='停止']",
        "[data-testid='composer-background'] button[aria-label*='중단']",
        "[data-testid='composer-background'] button[aria-label*='중지']",
        "[data-testid='composer-background'] button[aria-label*='Stop']",
    ],
    "response_selectors": [
        "[data-content-search-unit-key$=':assistant'] [data-markdown-text-style='assistant-message']",
        "[data-chatgpt-search-unit-key$=':assistant'] [data-markdown-text-style='assistant-message']",
        "[data-markdown-text-style='assistant-message']",
        "[data-response-body] [data-dil-response]",
        "[data-dil-response]",
        "[data-message-author-role='assistant'] .markdown",
        "[data-message-role='assistant'] [data-assistant-markdown]",
        "[data-message-author-role='assistant'] .prose",
        "article[data-turn='assistant'] .markdown",
        "[data-message-role='assistant'] [data-assistant-markdown-root]",
        "[data-content-search-unit-key$=':assistant']",
        "[data-chatgpt-search-unit-key$=':assistant']",
        "[data-response-body]",
        "[data-message-author-role='assistant']",
        "[data-message-role='assistant']",
        "article[data-turn='assistant']",
    ],
    "new_chat_selectors": [
        "a[data-testid='create-new-chat-button']",
        "button[data-testid='create-new-chat-button']",
        "button[aria-label='새 채팅']",
        "button[aria-label='New chat']",
        "a[aria-label*='New chat']:not([href*='/c/']):not([data-interactive-row-link])",
        "button[aria-label*='New chat']:not([aria-label*=' in ' i])",
        "a[aria-label*='새 채팅']:not([href*='/c/']):not([data-interactive-row-link])",
        "button[aria-label*='새 채팅']:not([aria-label*='에서 새 채팅'])",
    ],
    "login_required_selectors": [
        "form[data-logged-out]",
        "form[action*='/unauth-']",
        "[data-header-auth-actions]",
        "button[data-mobile-auth-entry-action='login']",
        "form[action*='/auth/login']",
        "a[href*='/auth/login']",
        "button[data-testid*='login']",
        "a[data-testid*='login']",
        "button[data-testid='signup-button']",
        "a[href*='auth.openai.com']",
    ],
}

_DEFAULT_PROVIDER_SELECTORS: dict[str, dict[str, Any]] = {
    "gemini": _DEFAULT_SELECTORS,
    "claude": _DEFAULT_CLAUDE_SELECTORS,
    "chatgpt": _DEFAULT_CHATGPT_SELECTORS,
}

_SELECTOR_LIST_KEYS: tuple[str, ...] = (
    "input_selectors",
    "send_button_selectors",
    "stop_button_selectors",
    "response_selectors",
    "new_chat_selectors",
    "login_required_selectors",
)


def _sanitize_selector_list(raw: Any, fallback: list[str]) -> list[str]:
    if not isinstance(raw, list):
        return list(fallback)
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        clean = item.strip()
        if not clean or len(clean) > _MAX_SELECTOR_LEN or _RE_CTRL_NON_SPACE.search(clean):
            continue
        out.append(clean)
        if len(out) >= _MAX_SELECTOR_COUNT:
            break
    return out if out else list(fallback)


_UNSCOPED_GENERIC_STOP_SELS = frozenset(
    {
        "button[aria-label*='stop']",
        'button[aria-label*="stop"]',
        "button[aria-label*='중지']",
        'button[aria-label*="중지"]',
        "button[aria-label*='중단']",
        'button[aria-label*="중단"]',
        "button[aria-label*='停止']",
        'button[aria-label*="停止"]',
    }
)


def _merge_default_selectors(provider: str, key: str, user_list: list[str], default_list: list[str]) -> list[str]:
    """
    Deep-merge critical default selectors into a user-overridden selector list while
    stripping legacy/hazardous overrides that break 2026 ChatGPT Octane or Claude DOM.
    """
    filtered: list[str] = []
    seen: set[str] = set()
    for sel in user_list:
        low = sel.lower()
        # Drop legacy Claude streaming-attr or bare markdown-block selectors that break Turn 2+ baseCount tracking
        if provider == "claude" and key == "response_selectors":
            if "data-is-streaming" in low:
                continue
            if low in (
                ".standard-markdown",
                "div.standard-markdown",
                ".progressive-markdown",
                "div.progressive-markdown",
            ) or (".standard-markdown" in low and ".font-claude-response" not in low):
                continue
        # Drop legacy unscoped Claude Send/보내기/전송 selectors that can click "Send feedback" / "피드백 보내기"
        if provider == "claude" and key == "send_button_selectors":
            if low.startswith("button[aria-label*='send']") and "feedback" not in low:
                continue
            if (
                low.startswith(("button[aria-label*='보내기']", 'button[aria-label*="보내기"]', "button[aria-label*='전송']", 'button[aria-label*="전송"]'))
                and "피드백" not in low
            ):
                continue
        # Drop bare submit / unguarded ChatGPT send selectors that click cookie banners or Voice/Stop
        if provider == "chatgpt" and key == "send_button_selectors":
            if low in ("button[type='submit']", 'button[type="submit"]'):
                continue
            if "data-testid='send-button'" in low or 'data-testid="send-button"' in low:
                if "data-stop-generating" not in low or "data-visually-disabled" not in low:
                    continue
            if ("composer-submit-button" in low or "aria-label*=" in low) and "data-visually-disabled" not in low:
                continue
        # Drop unscoped generic Stop/중지/중단/停止 selectors on ChatGPT & Gemini that can false-match unrelated buttons
        if provider in ("chatgpt", "gemini") and key == "stop_button_selectors":
            if low in _UNSCOPED_GENERIC_STOP_SELS:
                continue
        if sel not in seen:
            seen.add(sel)
            filtered.append(sel)

    missing_defaults = [s for s in default_list if s not in seen]
    if not missing_defaults:
        return filtered[:_MAX_SELECTOR_COUNT] if filtered else list(default_list)[:_MAX_SELECTOR_COUNT]

    if not filtered:
        return list(default_list)[:_MAX_SELECTOR_COUNT]

    if key == "input_selectors" and "textarea" in filtered:
        # Insert specific missing defaults (e.g. #mobile-composer-prompt) BEFORE bare `textarea`
        ta_idx = filtered.index("textarea")
        merged = filtered[:ta_idx] + [s for s in missing_defaults if s != "textarea"] + filtered[ta_idx:]
    elif provider == "claude" and key == "response_selectors":
        # Ensure `.font-claude-response` always sits at the front ahead of custom/catch-all selectors
        if ".font-claude-response" in missing_defaults:
            merged = [".font-claude-response"] + filtered + [s for s in missing_defaults if s != ".font-claude-response"]
        else:
            merged = filtered + missing_defaults
    elif provider == "chatgpt" and key == "response_selectors":
        # Keep specific markdown selectors before broad assistant container catch-alls
        broad_set = {
            "[data-content-search-unit-key$=':assistant']",
            "[data-chatgpt-search-unit-key$=':assistant']",
            "[data-response-body]",
            "[data-message-author-role='assistant']",
            "[data-message-role='assistant']",
            "article[data-turn='assistant']",
        }
        insert_idx = next((i for i, s in enumerate(filtered) if s in broad_set), len(filtered))
        specific_missing = [s for s in missing_defaults if s not in broad_set]
        broad_missing = [s for s in missing_defaults if s in broad_set]
        merged = filtered[:insert_idx] + specific_missing + filtered[insert_idx:] + broad_missing
    else:
        merged = filtered + missing_defaults

    dedup: list[str] = []
    seen_final: set[str] = set()
    for s in merged:
        if s not in seen_final:
            seen_final.add(s)
            dedup.append(s)
            if len(dedup) >= _MAX_SELECTOR_COUNT:
                break
    return dedup


def _try_read_selectors_dict(path: Path) -> dict[str, Any] | None:
    try:
        if path.exists() and path.is_file() and path.stat().st_size <= _MAX_SELECTORS_FILE_BYTES:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


def load_selectors_config(app_root: Path | None = None, provider: str = "gemini") -> dict[str, Any]:
    """Load, strictly validate, and deep-merge CSS selectors and provider URL from selectors.json."""
    p = normalize_ai_provider(provider)
    defaults = _DEFAULT_PROVIDER_SELECTORS[p]
    sel_path = get_selectors_path(app_root)
    loaded = _try_read_selectors_dict(sel_path)
    if loaded is None:
        # User selectors.json missing/corrupt/oversized -> fall back to bundled config/selectors.json before hardcoded defaults
        bundled_root = app_root if app_root is not None else Path(__file__).resolve().parents[2]
        bundled_path = bundled_root / "config" / "selectors.json"
        try:
            same_file = bundled_path.resolve() == sel_path.resolve()
        except Exception:
            same_file = False
        if not same_file:
            loaded = _try_read_selectors_dict(bundled_path)
    if loaded is None:
        loaded = {}

    if p == "gemini":
        section = loaded
    else:
        providers_map = loaded.get("providers")
        section = providers_map.get(p, {}) if isinstance(providers_map, dict) else {}
        if not isinstance(section, dict):
            section = {}

    sanitized: dict[str, Any] = {
        "url": validate_provider_url(section.get("url"), provider=p, fallback=DEFAULT_PROVIDER_URLS[p]),
    }
    for key in _SELECTOR_LIST_KEYS:
        user_list = _sanitize_selector_list(section.get(key), defaults[key])
        sanitized[key] = _merge_default_selectors(p, key, user_list, defaults[key])
    return sanitized



class LocalCDPClient:
    """
    Minimal zero-dependency RFC 6455 WebSocket client for localhost Chrome DevTools Protocol (CDP).
    Connects strictly to loopback without an Origin header and enforces strict frame/message bounds.
    """

    MAX_HANDSHAKE_BYTES = _MAX_CDP_HANDSHAKE_BYTES
    MAX_CONTROL_FRAME_BYTES = _MAX_CDP_CONTROL_FRAME_BYTES
    DEFAULT_MAX_FRAME_BYTES = _DEFAULT_MAX_CDP_FRAME_BYTES
    DEFAULT_MAX_MESSAGE_BYTES = _DEFAULT_MAX_CDP_MESSAGE_BYTES
    MAX_FRAGMENTS = _MAX_CDP_FRAGMENTS
    MAX_SEND_BYTES = _MAX_CDP_SEND_BYTES

    def __init__(
        self,
        ws_url: str,
        timeout: float = 10.0,
        max_frame_bytes: int | None = None,
        max_message_bytes: int | None = None,
    ) -> None:
        if not isinstance(ws_url, str) or len(ws_url) > 2048 or _RE_CTRL_OR_WS.search(ws_url):
            raise ValueError("Invalid CDP WebSocket URL")
        try:
            parsed = urlsplit(ws_url)
            parsed_port = parsed.port
        except ValueError as exc:
            raise ValueError("Invalid CDP WebSocket URL") from exc
        if parsed.scheme != "ws":
            raise ValueError(f"Only local ws:// CDP URLs are supported: {parsed.scheme!r}")
        if parsed.username is not None or parsed.password is not None or parsed.fragment:
            raise ValueError("Refusing credentials or fragment in CDP WebSocket URL")
        host = (parsed.hostname or "").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"Refusing non-local CDP host: {host}")
        port = parsed_port if parsed_port is not None else 80
        if not (1 <= port <= 65535):
            raise ValueError(f"Invalid CDP port: {port}")

        req_path = parsed.path or "/"
        if parsed.query:
            req_path = f"{req_path}?{parsed.query}"
        if not req_path.startswith("/") or not all(0x21 <= ord(ch) <= 0x7E for ch in req_path):
            raise ValueError("Invalid CDP WebSocket request path")

        self.max_message_bytes = max(1024, int(max_message_bytes or self.DEFAULT_MAX_MESSAGE_BYTES))
        self.max_frame_bytes = min(self.max_message_bytes, max(1024, int(max_frame_bytes or self.DEFAULT_MAX_FRAME_BYTES)))

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._recv_buf = bytearray()
        self._lock = threading.Lock()
        self._closed = False
        self._next_id = 1

        try:
            sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
            host_header = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            # Deliberately omit Origin header so Chromium/Edge CDP accepts local non-browser
            # clients without enabling wildcard remote-allow-origins.
            req = (
                f"GET {req_path} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {sec_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            )
            self._sock.sendall(req.encode("ascii"))

            while b"\r\n\r\n" not in self._recv_buf:
                if len(self._recv_buf) >= self.MAX_HANDSHAKE_BYTES:
                    raise ConnectionError("CDP WebSocket handshake header exceeds safety limit")
                chunk = self._sock.recv(min(4096, self.MAX_HANDSHAKE_BYTES - len(self._recv_buf)))
                if not chunk:
                    raise ConnectionError("CDP WebSocket handshake closed unexpectedly")
                self._recv_buf.extend(chunk)

            hdr_end = bytes(self._recv_buf).index(b"\r\n\r\n") + 4
            if hdr_end > self.MAX_HANDSHAKE_BYTES:
                raise ConnectionError("CDP WebSocket handshake header exceeds safety limit")
            hdr_bytes = bytes(self._recv_buf[:hdr_end])
            del self._recv_buf[:hdr_end]

            hdr_lines = hdr_bytes.decode("latin-1", errors="replace").splitlines()
            if not hdr_lines:
                raise ConnectionError("Empty CDP WebSocket handshake response")
            status_parts = hdr_lines[0].split(" ", 2)
            if len(status_parts) < 2 or not status_parts[0].upper().startswith("HTTP/1.") or status_parts[1] != "101":
                raise ConnectionError(f"CDP WebSocket handshake rejected: {hdr_lines[0][:120]}")

            resp_headers: dict[str, str] = {}
            for line in hdr_lines[1:]:
                if ":" in line:
                    hk, hv = line.split(":", 1)
                    resp_headers[hk.strip().lower()] = hv.strip()

            expected_accept = base64.b64encode(
                hashlib.sha1((sec_key + _WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            actual_accept = resp_headers.get("sec-websocket-accept", "")
            if not hmac.compare_digest(actual_accept, expected_accept):
                raise ConnectionError("CDP WebSocket Sec-WebSocket-Accept mismatch")
        except Exception:
            try:
                self._sock.close()
            except Exception:
                pass
            raise

    def _read_exact(self, n: int) -> bytes:
        if n < 0 or n > self.max_frame_bytes:
            self.close()
            raise ValueError(f"CDP WebSocket frame length {n} exceeds limit {self.max_frame_bytes}")
        while len(self._recv_buf) < n:
            needed = n - len(self._recv_buf)
            try:
                chunk = self._sock.recv(min(65536, max(4096, needed)))
            except (TimeoutError, socket.timeout):
                # Mid-frame timeout desynchronizes WebSocket framing; close so callers reconnect cleanly.
                self.close()
                raise
            if not chunk:
                self.close()
                raise ConnectionError("CDP WebSocket connection closed")
            self._recv_buf.extend(chunk)
        out = bytes(self._recv_buf[:n])
        del self._recv_buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        length = len(payload)
        if opcode >= 0x8 and length > self.MAX_CONTROL_FRAME_BYTES:
            raise ValueError(f"CDP WebSocket control frame too large: {length}")
        if length > self.MAX_SEND_BYTES:
            raise ValueError(f"CDP WebSocket outbound payload exceeds limit: {length}")
        mask_key = os.urandom(4)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> tuple[int, bytes]:
        fragments: list[bytes] = []
        total_bytes = 0
        msg_opcode = 0
        while True:
            b1, b2 = self._read_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]

            if opcode >= 0x8:
                if (not fin) or length > self.MAX_CONTROL_FRAME_BYTES:
                    self.close()
                    raise ValueError(f"Invalid CDP WebSocket control frame (fin={fin}, len={length})")
            else:
                if length > self.max_frame_bytes:
                    self.close()
                    raise ValueError(f"CDP WebSocket frame exceeds max size ({length} > {self.max_frame_bytes})")
                if total_bytes + length > self.max_message_bytes:
                    self.close()
                    raise ValueError(
                        f"CDP WebSocket message exceeds max size ({total_bytes + length} > {self.max_message_bytes})"
                    )
                if len(fragments) >= self.MAX_FRAGMENTS:
                    self.close()
                    raise ValueError("CDP WebSocket message exceeds maximum fragment count")

            mask_key = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                self.close()
                raise ConnectionError("CDP WebSocket closed by browser")
            if opcode == 0x9:  # Ping -> reply Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue

            if opcode == 0x0:
                if not fragments:
                    self.close()
                    raise ValueError("Unexpected CDP WebSocket continuation frame")
            else:
                if fragments:
                    self.close()
                    raise ValueError("Interleaved CDP WebSocket data frame during fragmentation")
                msg_opcode = opcode

            fragments.append(payload)
            total_bytes += length
            if fin:
                return msg_opcode, b"".join(fragments)

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise ConnectionError(f"CDP WebSocket is closed ({method})")
            msg_id = self._next_id
            self._next_id += 1
            body = json.dumps({"id": msg_id, "method": method, "params": params or {}}, ensure_ascii=False).encode(
                "utf-8"
            )
            self._sock.settimeout(timeout)
            try:
                self._send_frame(0x1, body)
            except Exception:
                self.close()
                raise
            deadline = time.monotonic() + timeout
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self.close()
                    raise TimeoutError(f"CDP call timed out ({method})")
                self._sock.settimeout(rem)
                opcode, raw = self._recv_message()
                if opcode != 0x1:
                    continue
                try:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("id") == msg_id:
                    if "error" in data:
                        raise RuntimeError(_scrub_secrets(f"CDP error ({method}): {data['error']}"))
                    return data.get("result") or {}

    def evaluate(self, expression: str, timeout: float = 15.0) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            desc = (res["exceptionDetails"].get("exception") or {}).get("description") or str(res["exceptionDetails"])
            raise RuntimeError(_scrub_secrets(f"JS error: {desc}"))
        return (res.get("result") or {}).get("value")

    def close(self) -> None:
        self._closed = True
        acquired = False
        try:
            acquired = self._lock.acquire(blocking=False)
            if acquired:
                try:
                    self._sock.settimeout(0.5)
                    self._send_frame(0x8, b"")
                except Exception:
                    pass
        finally:
            if acquired:
                self._lock.release()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


def _profile_has_active_edge_session(profile_dir: Path | None) -> bool:
    """Return True if `profile_dir` already holds an existing logged-in Edge profile from v1.x."""
    if profile_dir is None or not profile_dir.is_dir() or profile_dir.is_symlink():
        return False
    if _detect_profile_browser_family(profile_dir) != "edge":
        return False
    default_dir = profile_dir / "Default"
    return (default_dir / "Network" / "Cookies").is_file() or (default_dir / "Cookies").is_file()


def find_system_browser_exe(profile_dir: Path | None = None) -> Path | None:
    """
    Locate system-installed Google Chrome (preferred for fresh installs) or Microsoft Edge
    executable (resistant to CWD planting).

    Upgrade continuity: if `profile_dir` already contains an active legacy Edge session
    from v1.0-v1.3, Microsoft Edge is kept first so existing Gemini/Claude/ChatGPT web
    logins carry over seamlessly without forcing re-login (resetting the browser profile
    or installing fresh immediately uses Chrome #1).
    """
    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    chrome_candidates = [
        Path(prog_files) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(prog_x86) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    edge_candidates = [
        Path(prog_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(prog_files) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
    ]
    keep_legacy_edge = _profile_has_active_edge_session(profile_dir)
    candidates = (edge_candidates + chrome_candidates) if keep_legacy_edge else (chrome_candidates + edge_candidates)
    for c in candidates:
        if c.is_file():
            return c.resolve()

    cwd_resolved = Path.cwd().resolve()
    safe_path_entries: list[str] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip()
        if not entry or entry in (".", ".."):
            continue
        try:
            if Path(entry).resolve() == cwd_resolved:
                continue
        except OSError:
            continue
        safe_path_entries.append(entry)
    sanitized_path = os.pathsep.join(safe_path_entries)
    if not sanitized_path:
        return None
    chrome_name = "chrome.exe" if os.name == "nt" else "chrome"
    edge_name = "msedge.exe" if os.name == "nt" else "msedge"
    names = (edge_name, chrome_name) if keep_legacy_edge else (chrome_name, edge_name)
    for name in names:
        found = shutil.which(name, path=sanitized_path)
        if found:
            fp = Path(found).resolve()
            if fp.is_file() and (os.name != "nt" or fp.suffix.lower() == ".exe"):
                return fp
    return None


def _browser_family_from_exe(exe: Path | None) -> str:
    """Return `'chrome'`, `'edge'`, or `''` based on the browser executable name."""
    if exe is None:
        return ""
    low = exe.name.lower()
    if "chrome" in low:
        return "chrome"
    if "edge" in low:
        return "edge"
    return ""


def _detect_profile_browser_family(profile_dir: Path) -> str:
    """Detect whether an existing Chromium user-data-dir belongs to `'edge'` or `'chrome'`."""
    if not profile_dir.is_dir():
        return ""
    last_browser = profile_dir / "Last Browser"
    if last_browser.is_file() and not last_browser.is_symlink():
        try:
            raw = last_browser.read_bytes()[:4096]
            decoded = ""
            if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
                decoded = raw.decode("utf-16-le", errors="ignore")
            else:
                decoded = raw.decode("utf-8", errors="ignore")
            low = decoded.lower()
            if "msedge" in low or "\\microsoft\\edge\\" in low or "/microsoft/edge/" in low:
                return "edge"
            if "chrome.exe" in low or "\\google\\chrome\\" in low or "/google/chrome/" in low:
                return "chrome"
        except Exception:
            pass
    if (profile_dir / "edge_task_manager_close.txt").exists() or (profile_dir / "Edge Wallet").is_dir():
        return "edge"
    return ""


def _ensure_profile_compatible_with_browser(profile_dir: Path, exe: Path | None) -> None:
    """
    Prevent Chromium profile/App-Bound-Encryption corruption when switching engines
    (e.g. legacy Edge `BrowserProfile` -> Chrome). Archives the previous engine's
    profile under `<user_data_dir>/backups/` and recreates a clean directory.
    """
    target_family = _browser_family_from_exe(exe)
    if not target_family or not profile_dir.is_dir() or profile_dir.is_symlink():
        return
    prev_family = _detect_profile_browser_family(profile_dir)
    if not prev_family or prev_family == target_family:
        return
    try:
        backups_root = profile_dir.parent / "backups"
        backups_root.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        dest = backups_root / f"{profile_dir.name}_{prev_family}_backup_{ts}"
        idx = 1
        while dest.exists():
            dest = backups_root / f"{profile_dir.name}_{prev_family}_backup_{ts}_{idx}"
            idx += 1
        shutil.move(str(profile_dir), str(dest))
        profile_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_USER32_LOCK = threading.Lock()
_USER32_DLL: Any = None
_WNDENUMPROC: Any = None


class _WIN32_POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _WIN32_RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _WIN32_WINDOWPLACEMENT(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("showCmd", ctypes.c_uint32),
        ("ptMinPosition", _WIN32_POINT),
        ("ptMaxPosition", _WIN32_POINT),
        ("rcNormalPosition", _WIN32_RECT),
    ]


def _get_private_user32() -> tuple[Any, Any]:
    """Return a lazily initialized private WinDLL('user32') instance without mutating global ctypes.windll.user32."""
    global _USER32_DLL, _WNDENUMPROC
    if _USER32_DLL is not None and _WNDENUMPROC is not None:
        return _USER32_DLL, _WNDENUMPROC
    with _USER32_LOCK:
        if _USER32_DLL is None or _WNDENUMPROC is None:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            enum_proc = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
            u32.EnumWindows.argtypes = [enum_proc, ctypes.c_void_p]
            u32.EnumWindows.restype = ctypes.c_int
            u32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            u32.GetWindowThreadProcessId.restype = ctypes.c_uint32
            u32.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
            u32.GetClassNameW.restype = ctypes.c_int
            u32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
            u32.GetWindowTextLengthW.restype = ctypes.c_int
            get_long = getattr(u32, "GetWindowLongPtrW", u32.GetWindowLongW)
            set_long = getattr(u32, "SetWindowLongPtrW", u32.SetWindowLongW)
            get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_long.restype = ctypes.c_ssize_t
            set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            set_long.restype = ctypes.c_ssize_t
            u32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            u32.ShowWindow.restype = ctypes.c_int
            u32.IsIconic.argtypes = [ctypes.c_void_p]
            u32.IsIconic.restype = ctypes.c_int
            u32.IsZoomed.argtypes = [ctypes.c_void_p]
            u32.IsZoomed.restype = ctypes.c_int
            u32.IsWindowVisible.argtypes = [ctypes.c_void_p]
            u32.IsWindowVisible.restype = ctypes.c_int
            u32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WIN32_RECT)]
            u32.GetWindowRect.restype = ctypes.c_int
            u32.GetWindowPlacement.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WIN32_WINDOWPLACEMENT)]
            u32.GetWindowPlacement.restype = ctypes.c_int
            u32.SetWindowPlacement.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WIN32_WINDOWPLACEMENT)]
            u32.SetWindowPlacement.restype = ctypes.c_int
            u32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
            u32.SetForegroundWindow.restype = ctypes.c_int
            u32.SetWindowPos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            u32.SetWindowPos.restype = ctypes.c_int
            u32.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
            u32.PostMessageW.restype = ctypes.c_int
            _USER32_DLL = u32
            _WNDENUMPROC = enum_proc
        return _USER32_DLL, _WNDENUMPROC


def _get_windows_for_pids(target_pids: set[int]) -> list[int]:
    if os.name != "nt" or not target_pids:
        return []
    user32, wnd_enum_proc = _get_private_user32()
    found: list[int] = []

    def _cb(hwnd: int, _lparam: int) -> int:
        pid = ctypes.c_uint32(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in target_pids:
            cls_buf = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, cls_buf, 64)
            if "Chrome_WidgetWin" in cls_buf.value and user32.GetWindowTextLengthW(hwnd) > 0:
                found.append(hwnd)
        return 1

    user32.EnumWindows(wnd_enum_proc(_cb), 0)
    return found


def _request_graceful_browser_close(proc: Any, timeout_sec: float = 1.8) -> bool:
    """
    Send WM_CLOSE to browser top-level windows on Windows so Chromium flushes
    BrowserProfile SQLite cookies/session WAL cleanly before process exit.
    Returns True if the process exited cleanly before `timeout_sec`.
    """
    if os.name != "nt" or proc is None:
        return False
    try:
        if proc.poll() is not None:
            return True
        pid = getattr(proc, "pid", None)
        if not isinstance(pid, int) or pid <= 0:
            return False
        hwnds = _get_windows_for_pids(_get_child_pids(pid))
        if not hwnds:
            return False
        user32, _ = _get_private_user32()
        WM_CLOSE = 0x0010
        for hwnd in hwnds:
            try:
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        try:
            proc.wait(timeout=max(0.2, float(timeout_sec)))
            return proc.poll() is not None
        except subprocess.TimeoutExpired:
            return False
    except Exception:
        return False


def _get_child_pids(root_pid: int) -> set[int]:
    """Return `root_pid` and all descendant Windows process IDs using native Toolhelp32 API (no shell spawn)."""
    pids = {root_pid}
    if os.name != "nt":
        return pids
    try:
        TH32CS_SNAPPROCESS = 0x00000002
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", ctypes.c_uint32),
                ("cntUsage", ctypes.c_uint32),
                ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_void_p),
                ("th32ModuleID", ctypes.c_uint32),
                ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32),
                ("pcPriClassBase", ctypes.c_int32),
                ("dwFlags", ctypes.c_uint32),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        k32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32FirstW.restype = ctypes.c_int
        k32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return pids
        try:
            children_by_parent: dict[int, list[int]] = {}
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                children_by_parent.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
                ok = k32.Process32NextW(snap, ctypes.byref(entry))
            stack = [root_pid]
            while stack:
                cur = stack.pop()
                for ch in children_by_parent.get(cur, ()):
                    if ch not in pids:
                        pids.add(ch)
                        stack.append(ch)
        finally:
            k32.CloseHandle(snap)
    except Exception:
        pass
    return pids


class _BgPoolSlot:
    """One isolated hidden Chromium window slot in the Gemini background worker pool."""

    __slots__ = (
        "slot_id",
        "target_id",
        "cdp",
        "hwnd",
        "hwnds",
        "window_id",
        "busy",
        "fresh_ready",
        "spa_turns",
        "last_used_mono",
    )

    def __init__(
        self,
        slot_id: int,
        target_id: str = "",
        cdp: LocalCDPClient | None = None,
        hwnd: int | None = None,
        hwnds: list[int] | None = None,
        window_id: int | None = None,
        busy: bool = True,
        fresh_ready: bool = True,
    ) -> None:
        self.slot_id = int(slot_id)
        self.target_id = str(target_id or "")
        self.cdp = cdp
        self.hwnd = hwnd
        self.hwnds: list[int] = [int(h) for h in (hwnds if hwnds is not None else ([hwnd] if hwnd else [])) if h]
        self.window_id = window_id
        self.busy = bool(busy)
        self.fresh_ready = bool(fresh_ready)
        self.spa_turns = 0
        self.last_used_mono = time.monotonic()


class BrowserGeminiBackend:
    """
    Controls gemini.google.com inside an isolated Edge/Chrome app window using
    %LOCALAPPDATA%\\VoiceCompanionData\\BrowserProfile and selectors.json.
    """

    def __init__(
        self,
        app_root: Path | None = None,
        log_cb: Callable[[str], None] | None = None,
        provider: str = "gemini",
    ) -> None:
        self.app_root = app_root
        self.log_cb = log_cb or (lambda _m: None)
        self.provider = normalize_ai_provider(provider)
        self._active_browser_provider = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._cdp: LocalCDPClient | None = None
        self._cdp_port: int | None = None
        self.selected_model_code = get_provider_default_browser_model(self.provider)
        self.selected_thinking_level = "low"
        self._upsell_warned: set[str] = set()
        self._trans_cdp: LocalCDPClient | None = None
        self._trans_target_id: str | None = None
        self._trans_hwnd: int | None = None
        self._trans_hwnds: list[int] = []
        self._trans_turn_count = 0
        self._trans_fresh_ready = False
        self._trans_spa_turns = 0
        self._trans_lock = threading.RLock()
        self._bg_hwnds: set[int] = set()
        self._bg_hwnds_lock = threading.Lock()
        self._bg_rate_limited_until: float = 0.0
        env_pw = os.environ.get("VC_STUDIO_PARALLEL_WORKERS", "").strip()
        self._bg_pool_max_workers: int = max(1, min(3, int(env_pw))) if env_pw.isdigit() else 2
        self._bg_pool_slots: list[_BgPoolSlot] = []
        self._bg_spawning_count: int = 0
        self._bg_pool_slot_seq: int = 0
        self._bg_pool_gen: int = 0
        self._bg_spawning_cdps: set[LocalCDPClient] = set()
        self._bg_pool_lock = threading.Lock()
        self._bg_pool_cond = threading.Condition(self._bg_pool_lock)
        self._bg_spawn_lock = threading.Lock()
        self._bg_shutdown_event = threading.Event()
        self._bg_last_launch_mono: float = 0.0
        self.window_visible = False
        self.login_mode_active = False
        self._conversation_primed = False
        self._thread_notebook_name = ""
        self._thread_turn_count = 0
        self._last_cdp_submitted = False
        self._pending_refresh_carryover = False
        self._reprimed_on_reconnect = False
        self._last_turn_register_drift: dict[str, Any] | None = None
        self._main_stream_active = False
        self._abort_event = threading.Event()
        self._lock = threading.RLock()
        self._io_lock = threading.RLock()

    def get_thread_turn_count(self) -> int:
        return int(self._thread_turn_count)

    def reset_thread_turn_count(self) -> None:
        self._thread_turn_count = 0
        self._pending_refresh_carryover = False
        self._reprimed_on_reconnect = False

    def get_last_turn_register_drift(self) -> dict[str, Any] | None:
        return dict(self._last_turn_register_drift) if isinstance(self._last_turn_register_drift, dict) else None

    def consume_reprimed_on_reconnect(self) -> bool:
        val = bool(self._reprimed_on_reconnect)
        self._reprimed_on_reconnect = False
        return val

    def _provider_name_kr(self) -> str:
        return AI_PROVIDER_SHORT_NAMES.get(self.provider, "AI")

    def _load_active_selectors(self) -> dict[str, Any]:
        if self.provider == "gemini":
            return load_selectors_config(self.app_root)
        return load_selectors_config(self.app_root, provider=self.provider)

    def reload_selectors(self) -> dict[str, Any]:
        """Reload selectors from `app_paths.get_selectors_path()` without touching BrowserProfile."""
        with self._io_lock:
            self._upsell_warned.clear()
            return self._load_active_selectors()

    def _is_in_existing_thread(self, pathname: str) -> bool:
        p = str(pathname or "").strip()
        if self.provider == "claude":
            return p.startswith("/chat/")
        if self.provider == "chatgpt":
            return p.startswith(("/c/", "/uc/")) or "/c/" in p
        return bool(re.match(r"^/(?:u/\d+/)?app/.+", p.rstrip("/"), re.IGNORECASE))

    def abort_active_prompt(self) -> None:
        """Cooperatively signal any in-flight browser prompt, boot, navigation, or model sync to abort promptly."""
        self._abort_event.set()

    def _is_aborted(
        self,
        cancel_event: threading.Event | None = None,
        *,
        check_main_abort: bool = True,
    ) -> bool:
        return (check_main_abort and self._abort_event.is_set()) or (
            cancel_event is not None and cancel_event.is_set()
        )

    def is_provider_active(self, provider: str) -> bool:
        """Lock-free check whether the isolated browser is currently running for `provider`."""
        return self.provider == normalize_ai_provider(provider) and self.is_running()

    def set_provider(self, provider: str, model_code: str | None = None) -> bool:
        """Switch active web provider (`gemini` | `claude` | `chatgpt`), fast-pathing without `_io_lock` when unchanged."""
        new_p = normalize_ai_provider(provider)
        if new_p == self.provider:
            if model_code:
                self.selected_model_code = str(model_code).strip()
            return False
        self.abort_active_prompt()
        with self._io_lock:
            changed = new_p != self.provider
            if changed:
                if self.is_running() or self._cdp is not None:
                    self._terminate_proc(graceful=True)
                self.provider = new_p
                self._active_browser_provider = ""
                self.login_mode_active = False
                self._conversation_primed = False
                self._thread_turn_count = 0
                self._upsell_warned.clear()
                self.selected_model_code = (
                    str(model_code).strip() if model_code else get_provider_default_browser_model(new_p)
                )
            elif model_code:
                self.selected_model_code = str(model_code).strip()
            self._abort_event.clear()
            self._bg_shutdown_event.clear()
            return changed

    def _log(self, msg: str) -> None:
        try:
            self.log_cb(_scrub_secrets(msg))
        except Exception:
            pass

    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _close_translator_target(self) -> None:
        """Close the hidden 2nd CDP tab via `Target.closeTarget` and tear down its WebSocket without leaking HWNDs."""
        with self._trans_lock:
            trans_cdp = self._trans_cdp
            target_id = self._trans_target_id
            port = self._cdp_port
            self._trans_cdp = None
            self._trans_target_id = None
            old_hwnd = self._trans_hwnd
            old_hwnds = list(self._trans_hwnds)
            self._trans_hwnd = None
            self._trans_hwnds.clear()
            if old_hwnd or old_hwnds:
                with self._bg_hwnds_lock:
                    if old_hwnd:
                        self._bg_hwnds.discard(old_hwnd)
                    for h in old_hwnds:
                        self._bg_hwnds.discard(h)
            self._trans_turn_count = 0
            self._trans_fresh_ready = False
            self._trans_spa_turns = 0
            if trans_cdp is not None:
                try:
                    trans_cdp.close()
                except Exception:
                    pass
            if target_id and port and self.is_running():
                try:
                    ver = self._cdp_http_get_json(port, "/json/version", timeout_sec=1.5)
                    browser_ws_raw = str((ver if isinstance(ver, dict) else {}).get("webSocketDebuggerUrl") or "")
                    if browser_ws_raw:
                        browser_ws = self._validate_cdp_ws_for_port(browser_ws_raw, port)
                        tmp = LocalCDPClient(browser_ws, timeout=3.0)
                        try:
                            tmp.call("Target.closeTarget", {"targetId": target_id}, timeout=3.0)
                        finally:
                            tmp.close()
                except Exception:
                    pass

    def get_background_pool_concurrency(self) -> int:
        """
        Return current safe concurrency (`1..3`) for Studio background script workers:
          - Gemini only (`Claude`/`ChatGPT` always clamped to `1`)
          - Clamped to `1` while live voice call streaming (`_main_stream_active`) is active
          - Auto-throttled to `1` for 5 minutes after any Gemini rate-limit error
        """
        if self.provider != "gemini":
            return 1
        if self._main_stream_active:
            return 1
        if time.monotonic() < self._bg_rate_limited_until:
            return 1
        return max(1, min(3, int(self._bg_pool_max_workers)))

    def set_background_pool_max_workers(self, workers: int) -> int:
        """Configure max hidden browser worker windows (`1..3`) for Gemini background tasks."""
        clamped = max(1, min(3, int(workers)))
        self._bg_pool_max_workers = clamped
        return clamped

    def _close_pool_slot_resources(self, slot: _BgPoolSlot) -> None:
        """Close a pool slot's WebSocket and CDP target safely outside `_bg_pool_lock`."""
        cdp = slot.cdp
        target_id = slot.target_id
        hwnd = slot.hwnd
        hwnds = list(slot.hwnds)
        slot.cdp = None
        slot.target_id = ""
        slot.hwnd = None
        slot.hwnds.clear()
        if hwnd or hwnds:
            with self._bg_hwnds_lock:
                if hwnd:
                    self._bg_hwnds.discard(hwnd)
                for h in hwnds:
                    self._bg_hwnds.discard(h)
        if cdp is not None:
            try:
                cdp.close()
            except Exception:
                pass
        port = self._cdp_port
        if target_id and port and self.is_running():
            try:
                ver = self._cdp_http_get_json(port, "/json/version", timeout_sec=1.5)
                browser_ws_raw = str((ver if isinstance(ver, dict) else {}).get("webSocketDebuggerUrl") or "")
                if browser_ws_raw:
                    browser_ws = self._validate_cdp_ws_for_port(browser_ws_raw, port)
                    tmp = LocalCDPClient(browser_ws, timeout=3.0)
                    try:
                        tmp.call("Target.closeTarget", {"targetId": target_id}, timeout=3.0)
                    finally:
                        tmp.close()
            except Exception:
                pass

    def _close_all_pool_targets(self) -> None:
        """Signal shutdown, close ALL background worker sockets immediately without deadlock, and clear pool."""
        self._bg_shutdown_event.set()
        with self._bg_pool_lock:
            self._bg_pool_gen += 1
            slots = list(self._bg_pool_slots)
            self._bg_pool_slots.clear()
            spawning_cdps = list(self._bg_spawning_cdps)
            self._bg_spawning_cdps.clear()
            self._bg_pool_cond.notify_all()
        # Step 1: Close all WebSockets first (including in-flight spawning sockets) so blocked recv() wakes immediately
        for scdp in spawning_cdps:
            try:
                scdp.close()
            except Exception:
                pass
        target_ids: list[str] = []
        hwnds_to_discard: list[int] = []
        for slot in slots:
            if slot.cdp is not None:
                try:
                    slot.cdp.close()
                except Exception:
                    pass
                slot.cdp = None
            if slot.target_id:
                target_ids.append(slot.target_id)
                slot.target_id = ""
            if slot.hwnd:
                hwnds_to_discard.append(slot.hwnd)
                slot.hwnd = None
            if slot.hwnds:
                hwnds_to_discard.extend(slot.hwnds)
                slot.hwnds.clear()
        if hwnds_to_discard:
            with self._bg_hwnds_lock:
                for h in hwnds_to_discard:
                    self._bg_hwnds.discard(h)
        # Step 2: Best-effort close Chromium targets
        port = self._cdp_port
        if target_ids and port and self.is_running():
            try:
                ver = self._cdp_http_get_json(port, "/json/version", timeout_sec=1.5)
                browser_ws_raw = str((ver if isinstance(ver, dict) else {}).get("webSocketDebuggerUrl") or "")
                if browser_ws_raw:
                    browser_ws = self._validate_cdp_ws_for_port(browser_ws_raw, port)
                    tmp = LocalCDPClient(browser_ws, timeout=3.0)
                    try:
                        for tid in target_ids:
                            try:
                                tmp.call("Target.closeTarget", {"targetId": tid}, timeout=2.0)
                            except Exception:
                                pass
                    finally:
                        tmp.close()
            except Exception:
                pass

    def _terminate_proc(self, *, graceful: bool = False) -> None:
        self._close_all_pool_targets()
        # Close translator socket BEFORE acquiring `_trans_lock` so any blocked recv() wakes immediately
        trans_cdp_snap = self._trans_cdp
        if trans_cdp_snap is not None:
            try:
                trans_cdp_snap.close()
            except Exception:
                pass
        with self._trans_lock:
            self._close_translator_target()
        with self._bg_hwnds_lock:
            self._bg_hwnds.clear()
        if self._cdp is not None:
            try:
                self._cdp.close()
            except Exception:
                pass
            self._cdp = None
        self._cdp_port = None
        if self._proc is not None:
            proc = self._proc
            try:
                if proc.poll() is None:
                    exited = _request_graceful_browser_close(proc, timeout_sec=1.8) if graceful else False
                    if (not exited) and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            try:
                                proc.wait(timeout=2.0)
                            except Exception:
                                pass
            except Exception:
                pass
            self._proc = None

    @staticmethod
    def _apply_hwnd_visibility(hwnd: int, visible: bool) -> None:
        if os.name != "nt" or not hwnd:
            return
        user32, _ = _get_private_user32()
        get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)

        GWL_EXSTYLE = -20
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_APPWINDOW = 0x00040000
        SWP_NOSIZE = 0x0001
        SWP_NOZORDER = 0x0004
        SWP_NOACTIVATE = 0x0010
        SWP_FRAMECHANGED = 0x0020
        SWP_SHOWWINDOW = 0x0040

        ex_style = int(get_long(hwnd, GWL_EXSTYLE))
        if visible:
            new_style = (ex_style & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW
            set_long(hwnd, GWL_EXSTYLE, new_style)
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetWindowPos(
                hwnd,
                None,
                140,
                90,
                980,
                760,
                SWP_NOZORDER | SWP_SHOWWINDOW | SWP_FRAMECHANGED,
            )
            user32.SetForegroundWindow(hwnd)
        else:
            SW_HIDE = 0
            SW_SHOWNOACTIVATE = 4
            if (
                (ex_style & WS_EX_TOOLWINDOW)
                and not (ex_style & WS_EX_APPWINDOW)
                and user32.IsWindowVisible(hwnd)
                and not user32.IsIconic(hwnd)
                and not user32.IsZoomed(hwnd)
            ):
                cur_rect = _WIN32_RECT()
                if user32.GetWindowRect(hwnd, ctypes.byref(cur_rect)) and int(cur_rect.left) <= -20000:
                    return
            new_style = (ex_style | WS_EX_TOOLWINDOW) & ~WS_EX_APPWINDOW
            user32.ShowWindow(hwnd, SW_HIDE)
            set_long(hwnd, GWL_EXSTYLE, new_style)
            wp = _WIN32_WINDOWPLACEMENT()
            wp.length = ctypes.sizeof(_WIN32_WINDOWPLACEMENT)
            got_wp = bool(user32.GetWindowPlacement(hwnd, ctypes.byref(wp)))
            if got_wp:
                orig_w = int(wp.rcNormalPosition.right) - int(wp.rcNormalPosition.left)
                orig_h = int(wp.rcNormalPosition.bottom) - int(wp.rcNormalPosition.top)
                w = max(320, orig_w) if orig_w > 0 else 1280
                h = max(240, orig_h) if orig_h > 0 else 800
            else:
                w, h = 1280, 800
            wp.flags = 0
            wp.showCmd = SW_SHOWNOACTIVATE
            wp.rcNormalPosition.left = -32000
            wp.rcNormalPosition.top = -32000
            wp.rcNormalPosition.right = -32000 + w
            wp.rcNormalPosition.bottom = -32000 + h
            placed = bool(user32.SetWindowPlacement(hwnd, ctypes.byref(wp)))
            user32.SetWindowPos(
                hwnd,
                None,
                -32000,
                -32000,
                0,
                0,
                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
            if not placed:
                user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)

    def set_window_visible(self, visible: bool) -> bool:
        """
        Show or hide ONLY our isolated main chat window without SW_HIDE (keeps background translator HWND hidden).
        Moving off-screen as a tool window keeps Chromium's rAF compositor running at 60fps
        while keeping the desktop and Alt+Tab completely clutter-free.
        """
        self.window_visible = bool(visible)
        proc = self._proc
        if os.name != "nt" or proc is None:
            return False
        pids = _get_child_pids(proc.pid)
        with self._bg_hwnds_lock:
            hidden_bg = set(self._bg_hwnds)
        if self._trans_hwnd:
            hidden_bg.add(self._trans_hwnd)
        for th in list(self._trans_hwnds):
            if th:
                hidden_bg.add(th)
        hwnds = [h for h in _get_windows_for_pids(pids) if h not in hidden_bg]
        if not hwnds:
            return False

        for hwnd in hwnds:
            try:
                self._apply_hwnd_visibility(hwnd, visible)
            except Exception:
                pass
        for bg_h in list(hidden_bg):
            try:
                self._apply_hwnd_visibility(bg_h, False)
            except Exception:
                pass
        return True

    @staticmethod
    def _cdp_http_get_json(port: int, endpoint: str, timeout_sec: float = 3.0) -> Any:
        """Query local 127.0.0.1 CDP JSON endpoint with proxy bypass, no redirects, and bounded size."""
        port_i = int(port)
        if not (1 <= port_i <= 65535):
            raise ValueError(f"Invalid CDP port: {port_i}")
        if endpoint not in ("/json", "/json/version"):
            raise ValueError(f"Unexpected CDP endpoint: {endpoint!r}")
        url = f"http://127.0.0.1:{port_i}{endpoint}"
        with httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_sec, connect=min(timeout_sec, 2.0)),
        ) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"CDP HTTP {resp.status_code}")
                cl_raw = resp.headers.get("content-length")
                if cl_raw is not None:
                    try:
                        if int(cl_raw) > _MAX_CDP_HTTP_JSON_BYTES:
                            raise RuntimeError("CDP HTTP JSON response exceeds safety limit")
                    except ValueError:
                        pass
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > _MAX_CDP_HTTP_JSON_BYTES:
                        raise RuntimeError("CDP HTTP JSON response exceeds safety limit")
                return json.loads(buf.decode("utf-8", errors="replace"))

    @staticmethod
    def _validate_cdp_ws_for_port(ws_url: Any, expected_port: int) -> str:
        if not isinstance(ws_url, str) or _RE_CTRL_OR_WS.search(ws_url):
            raise ValueError("Invalid CDP WebSocket URL from browser")
        try:
            parsed = urlsplit(ws_url)
            parsed_port = parsed.port
        except ValueError as exc:
            raise ValueError("Invalid CDP WebSocket URL from browser") from exc
        if parsed.scheme != "ws" or (parsed.hostname or "").lower() not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Refusing non-local CDP WebSocket target")
        if parsed_port != int(expected_port):
            raise ValueError("Refusing CDP WebSocket port mismatch")
        return ws_url

    def _connect_cdp(
        self,
        port: int,
        timeout_sec: float = 10.0,
        cancel_event: threading.Event | None = None,
    ) -> LocalCDPClient:
        deadline = time.monotonic() + timeout_sec
        last_err: Exception | None = None
        allowed_login_hosts = _ALLOWED_PROVIDER_LOGIN_HOSTS.get(self.provider, _ALLOWED_GEMINI_LOGIN_HOSTS)
        while time.monotonic() < deadline:
            if self._is_aborted(cancel_event):
                raise InterruptedError("CDP_CONNECT_CANCELLED")
            proc = self._proc
            if proc is not None:
                exit_code = proc.poll()
                if exit_code is not None:
                    raise RuntimeError(
                        f"[BROWSER_PROFILE_LOCKED] 전용 브라우저가 시작 직후 종료되었습니다 (code={exit_code}). "
                        "이미 열린 AI 전용 브라우저 창이 프로필(BrowserProfile)을 잠그고 있을 수 있습니다. "
                        "열린 AI 브라우저 창을 모두 닫거나 ⚙️ 설정 → 🌐 브라우저 초기화를 실행해 주세요."
                    )
            try:
                targets = self._cdp_http_get_json(port, "/json", timeout_sec=1.5)
                if isinstance(targets, list):
                    page = next(
                        (
                            t
                            for t in targets
                            if isinstance(t, dict)
                            and t.get("type") == "page"
                            and _is_trusted_page_url(t.get("url", ""), allowed_login_hosts)
                        ),
                        None,
                    ) or next((t for t in targets if isinstance(t, dict) and t.get("type") == "page"), None)
                    if page and page.get("webSocketDebuggerUrl"):
                        ws_url = self._validate_cdp_ws_for_port(page["webSocketDebuggerUrl"], port)
                        return LocalCDPClient(ws_url, timeout=12.0)
            except Exception as exc:
                last_err = exc
            time.sleep(0.2)
        raise RuntimeError(_scrub_secrets(f"브라우저 CDP 연결 시간 초과: {last_err}"))

    def _check_dom_login_state(self, cdp: LocalCDPClient, selectors: dict[str, Any]) -> str:
        """Return 'READY', 'LOGIN_REQUIRED', 'CHALLENGE_REQUIRED', or 'LOADING' for the active AI provider."""
        provider = self.provider
        allowed_web = list(_ALLOWED_PROVIDER_WEB_HOSTS.get(provider, _ALLOWED_GEMINI_WEB_HOSTS))
        login_hosts = [
            h
            for h in _ALLOWED_PROVIDER_LOGIN_HOSTS.get(provider, _ALLOWED_GEMINI_LOGIN_HOSTS)
            if h not in allowed_web and h != "challenges.cloudflare.com"
        ]
        is_gemini = provider == "gemini"
        is_claude = provider == "claude"
        is_chatgpt = provider == "chatgpt"
        check_login_first = provider in ("claude", "chatgpt")
        login_paths = (
            ["/login", "/onboarding", "/signup", "/oauth", "/magic-link", "/verify"]
            if provider == "claude"
            else (["/auth", "/login"] if provider == "chatgpt" else [])
        )
        account_avatar_sels = [
            "a[aria-label*='Google 계정']",
            "a[aria-label*='Google Account']",
            "button[aria-label*='Google 계정']",
            "button[aria-label*='Google Account']",
            "img.gb_O",
            "a[href*='SignOutOptions']",
        ]
        js = f"""
        (() => {{
            const proto = (location.protocol || "").toLowerCase();
            const host = (location.hostname || "").toLowerCase();
            const pathname = (location.pathname || "").toLowerCase();
            const allowedWeb = {_js_literal(allowed_web)};
            const loginHosts = {_js_literal(login_hosts)};
            const loginPaths = {_js_literal(login_paths)};
            const isGemini = {_js_literal(is_gemini)};
            const isClaude = {_js_literal(is_claude)};
            const isChatGpt = {_js_literal(is_chatgpt)};
            const checkLoginFirst = {_js_literal(check_login_first)};
            const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const titleLow = (document.title || "").toLowerCase();
            const hasCfChallenge = () => {{
                if (host === "challenges.cloudflare.com") return true;
                if (
                    titleLow.includes("just a moment") ||
                    titleLow.includes("attention required") ||
                    titleLow.includes("잠시만 기다려") ||
                    titleLow.includes("잠시만 기다리십시오") ||
                    titleLow.includes("사람인지 확인")
                ) {{
                    return true;
                }}
                const cfSels = [
                    "#challenge-running",
                    "#challenge-stage",
                    "#turnstile-wrapper",
                    "iframe[src*='challenges.cloudflare.com']",
                    "form#challenge-form",
                    "div.cf-browser-verification"
                ];
                for (const s of cfSels) {{
                    try {{
                        const el = document.querySelector(s);
                        if (el && (isVisible(el) || s === "#challenge-running" || s === "#challenge-stage")) return true;
                    }} catch (e) {{}}
                }}
                return false;
            }};
            if (hasCfChallenge()) return "CHALLENGE_REQUIRED";
            if (loginHosts.includes(host)) return "LOGIN_REQUIRED";
            if (proto !== "https:" || !allowedWeb.includes(host)) return "LOADING";
            for (const lp of loginPaths) {{
                if (pathname === lp || pathname.startsWith(lp.endsWith("/") ? lp : (lp + "/"))) return "LOGIN_REQUIRED";
            }}
            if ((checkLoginFirst || isGemini) && document.readyState === "loading") {{
                return "LOADING";
            }}
            const inputSels = {_js_literal(selectors.get("input_selectors", []))};
            const loginSels = {_js_literal(selectors.get("login_required_selectors", []))};
            const avatarSels = {_js_literal(account_avatar_sels)};
            const hasBlockingAuthModal = () => {{
                if (!checkLoginFirst) return false;
                try {{
                    if (isChatGpt) {{
                        const mobAuth = document.querySelector("#mobile-auth-dialog");
                        if (isVisible(mobAuth)) return true;
                    }}
                    const dialogs = Array.from(document.querySelectorAll("[role='dialog'][aria-modal='true'], [role='alertdialog']")).filter(isVisible);
                    const authModalRe = /log\\s*in|sign\\s*in|sign\\s*up|continue with google|continue with email|terms of service|privacy policy|age verification|verify your phone|18 years|로그인|회원가입|계정으로 계속|이용약관|개인정보|전화번호 인증|연령 확인/i;
                    for (const dlg of dialogs) {{
                        if (dlg.querySelector("input[type='email'], input[name='email'], input[type='password']")) return true;
                        const dtxt = (dlg.innerText || "").replace(/\\s+/g, " ").trim();
                        if (dtxt && authModalRe.test(dtxt)) return true;
                    }}
                }} catch (e) {{}}
                return false;
            }};
            const hasLogin = () => {{
                for (const s of loginSels) {{
                    try {{
                        const els = document.querySelectorAll(s);
                        for (const el of els) {{
                            if (isVisible(el)) return true;
                        }}
                    }} catch (e) {{}}
                }}
                if (isChatGpt) {{
                    try {{
                        const ctaRe = /^(?:로그인|무료로\\s*회원가입|회원가입|log\\s*in|sign\\s*in|sign\\s*up(?:\\s*for\\s*free)?)$/i;
                        const nodes = Array.from(document.querySelectorAll("button, a")).filter(isVisible);
                        for (const n of nodes) {{
                            const t = (n.innerText || n.textContent || "").replace(/\\s+/g, " ").trim();
                            if (t && t.length <= 36 && ctaRe.test(t)) return true;
                        }}
                    }} catch (e) {{}}
                }} else if (isClaude) {{
                    try {{
                        const ctaRe = /^(?:log\\s*in|sign\\s*in|sign\\s*up|continue\\s+with\\s+google|continue\\s+with\\s+email|continue\\s+with\\s+apple|로그인|회원가입|google로\\s*계속|이메일로\\s*계속)$/i;
                        const nodes = Array.from(document.querySelectorAll("button, a")).filter(isVisible);
                        for (const n of nodes) {{
                            const t = (n.innerText || n.textContent || "").replace(/\\s+/g, " ").trim();
                            if (t && t.length <= 44 && ctaRe.test(t)) return true;
                        }}
                    }} catch (e) {{}}
                }} else if (isGemini) {{
                    try {{
                        const signedOutLinks = document.querySelectorAll("a[href*='#signed_out'], a[href*='while-signed-out'], a[href*='accounts.google.com/ServiceLogin']");
                        for (const sl of signedOutLinks) {{
                            if (isVisible(sl)) return true;
                        }}
                        const ctaRe = /^(?:로그인|sign\\s*in|log\\s*in|google\\s*계정으로\\s*로그인|로그인하세요)$/i;
                        const nodes = Array.from(document.querySelectorAll("button, a, [role='button']")).filter(isVisible);
                        for (const n of nodes) {{
                            const t = (n.innerText || n.textContent || "").replace(/\\s+/g, " ").trim();
                            if (t && t.length <= 32 && ctaRe.test(t)) return true;
                        }}
                    }} catch (e) {{}}
                }}
                if (hasBlockingAuthModal()) return true;
                return false;
            }};
            const hasAccountAvatar = () => {{
                for (const s of avatarSels) {{
                    try {{
                        const els = document.querySelectorAll(s);
                        for (const el of els) {{
                            if (isVisible(el)) return true;
                        }}
                    }} catch (e) {{}}
                }}
                return false;
            }};
            const hasInput = () => {{
                for (const s of inputSels) {{
                    try {{
                        const el = document.querySelector(s);
                        if (isVisible(el)) return true;
                    }} catch (e) {{}}
                }}
                return false;
            }};
            if (checkLoginFirst) {{
                if (hasLogin()) return "LOGIN_REQUIRED";
                if (hasInput()) return "READY";
            }} else {{
                if (isGemini && hasLogin() && !hasAccountAvatar()) return "LOGIN_REQUIRED";
                if (isGemini && !hasAccountAvatar()) {{
                    if (document.readyState !== "complete") return "LOADING";
                    if (document.querySelector("a[href*='accounts.google.com/ServiceLogin'], a[href*='#signed_out'], a[href*='while-signed-out']")) {{
                        return "LOGIN_REQUIRED";
                    }}
                }}
                if (hasInput()) return "READY";
                if (hasLogin()) return "LOGIN_REQUIRED";
            }}
            return "LOADING";
        }})()
        """
        return str(cdp.evaluate(js, timeout=8.0) or "LOADING")

    _WEB_BASE_MODEL_PATTERNS: dict[str, str] = {
        "auto": r"(?:^|\s)자동(?:\s*모드)?|\bAuto\b|사용자의\s*요구에\s*맞게|요청에\s*맞게|Adapts to your needs|Flash-Lite|Flash|빠른\s*모드|빠른 답변|Fast",
        "hydrogen": r"Hydrogen|하이드로젠|일상생활 지원|Everyday help",
        "neon_4": r"Neon|네온|심층 분석|더 깊은 분석|Deeper analysis|Argon|아르곤|3\.1 Pro|상세한 조사",
        "carbon_4": r"카본|Carbon|코드 및 복잡한|가장 복잡한|Code\s*&\s*complex",
    }
    _CLAUDE_WEB_MODEL_PATTERNS: dict[str, str] = {
        "haiku": r"Haiku|하이쿠",
        "sonnet": r"Sonnet|소넷",
        "opus": r"Opus|오퍼스",
        "fable": r"Fable|페이블",
    }
    _CHATGPT_WEB_MODEL_PATTERNS: dict[str, str] = {
        "auto": r"(?:^|\b)(?:Auto|Instant|자동)\b|빠른",
        "mini": r"Mini|Fast|Nano|Luna",
        "thinking": r"Thinking|사고|추론|Sol",
        "pro": r"\bPro\b|Astra",
    }
    _WEB_THINKING_PATTERNS: dict[str, str] = {
        "low": r"낮음|Low|속도",
        "medium": r"보통|Medium|균형",
        "high": r"^(?!.*(?:최고|매우 높|Extra|xhigh)).*(?:높음|High|철저)",
        "xhigh": r"최고|매우 높|Extra\s*High|xhigh",
    }

    @staticmethod
    def _provider_picker_config(provider: str) -> tuple[list[str], str, str]:
        """Return `(picker_selectors, fallback_include_re, fallback_exclude_re)` for Claude or ChatGPT."""
        if provider == "claude":
            return (
                [
                    "button[data-testid='model-selector-dropdown']",
                    "fieldset button[aria-haspopup='menu']",
                    "form button[aria-haspopup='menu']",
                    "button[aria-label*='Select model']",
                    "button[aria-label*='모델 선택']",
                ],
                r"\b(?:Sonnet|Opus|Haiku|Fable|Claude\s*\d)\b",
                r"upgrade|업그레이드|\bpro\b|\bmax\b|plan|구독|logo|home|새\s*채팅|new\s*chat|로그인|log\s*in|sign\s*in",
            )
        # ChatGPT: NEVER include broad `button[aria-label*='ChatGPT']` (matches prompt suggestion chips!)
        return (
            [
                "button[data-testid='model-switcher-dropdown-button']",
                "button[aria-label*='Model selector']",
                "button[aria-label*='모델 선택']",
                "header button[aria-haspopup='menu']",
                "header button[aria-haspopup='listbox']",
                "nav button[aria-haspopup='menu']",
            ],
            r"^(?:ChatGPT|GPT|o[1-9]|Auto|Instant|Mini|Thinking)\b",
            r"upgrade|업그레이드|plus|로그인|회원가입|log\s*in|sign\s*in|sign\s*up|뭘\s*할\s*수|what\s+can|help|도움말",
        )

    @staticmethod
    def _cdp_trusted_click(cdp: LocalCDPClient, x: float, y: float) -> None:
        """Dispatch a trusted CDP mouse click at `(x, y)` (required when Radix UI ignores synthetic JS clicks)."""
        px, py = float(x), float(y)
        cdp.call(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": px, "y": py, "button": "none", "buttons": 0},
            timeout=4.0,
        )
        cdp.call(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": px, "y": py, "button": "left", "buttons": 1, "clickCount": 1},
            timeout=4.0,
        )
        cdp.call(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": px, "y": py, "button": "left", "buttons": 0, "clickCount": 1},
            timeout=4.0,
        )

    def _select_provider_web_model_on_cdp(
        self,
        cdp: LocalCDPClient,
        model_code: str,
        thinking_level: str = "low",
    ) -> str:
        """Best-effort web model selector for Claude (`claude.ai`, Radix UI) and ChatGPT (`chatgpt.com`)."""
        code = (model_code or "default").strip()
        p = self.provider
        want_claude_think_off = (p == "claude") and (thinking_level == "low")
        want_claude_think_on = (p == "claude") and (thinking_level in ("medium", "high", "xhigh"))
        if not code or code == "default":
            if p == "claude" and (want_claude_think_off or want_claude_think_on):
                target_pressed = "true" if want_claude_think_off else "false"
                res_tag = "THINKING_OFF" if want_claude_think_off else "THINKING_ON"
                try:
                    cdp.evaluate(
                        f"""(() => {{
                            const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                            const pressed = {_js_literal(target_pressed)};
                            const sels = [
                                `fieldset button[aria-label*='Extended thinking'][aria-pressed='${{pressed}}']`,
                                `form button[aria-label*='Extended thinking'][aria-pressed='${{pressed}}']`,
                                `fieldset button[aria-label*='확장 사고'][aria-pressed='${{pressed}}']`,
                                `form button[aria-label*='확장 사고'][aria-pressed='${{pressed}}']`,
                                `button[data-testid*='extended-thinking'][aria-pressed='${{pressed}}']`
                            ];
                            for (const s of sels) {{
                                try {{
                                    const b = document.querySelector(s);
                                    if (isVis(b)) {{ b.click(); return {_js_literal(res_tag)}; }}
                                }} catch (e) {{}}
                            }}
                            return "NOOP";
                        }})()""",
                        timeout=4.0,
                    )
                except Exception:
                    pass
            return "DEFAULT_KEPT"
        pats = self._CLAUDE_WEB_MODEL_PATTERNS if p == "claude" else self._CHATGPT_WEB_MODEL_PATTERNS
        dyn_text = _RE_CTRL_NON_SPACE.sub("", code[8:]).strip()[:128] if code.startswith("web_dyn:") else ""
        model_pat = pats.get(code, "")
        if not dyn_text and not model_pat:
            return "DEFAULT_KEPT"
        spec_key = f"{p}:{code}:{thinking_level}"
        picker_sels, fallback_btn_re, fallback_excl_re = self._provider_picker_config(p)
        is_claude = p == "claude"

        def _build_js(skip_open: bool = False) -> str:
            return f"""
            (async () => {{
                const wantedSpec = {_js_literal(spec_key)};
                if (window.__vcModelSpec === wantedSpec) return {{status: "ALREADY_CACHED"}};
                const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                const wait = (ms) => new Promise(r => setTimeout(r, ms));
                const isClaude = {_js_literal(is_claude)};
                const skipOpen = {_js_literal(skip_open)};
                const pickerSels = {_js_literal(picker_sels)};
                const fbRe = new RegExp({_js_literal(fallback_btn_re)}, "i");
                const fbExclRe = new RegExp({_js_literal(fallback_excl_re)}, "i");
                const upsellRe = /upgrade|업그레이드|구독|subscribe|pro\\s*전용|max\\s*전용/i;
                const moreRe = /more\\s*models|더\\s*많은\\s*모델|모델\\s*더보기/i;
                const normText = (el) => ((el && (el.innerText || el.textContent)) || "").replace(/\\s+/g, " ").trim();
                const isDisabledItem = (el) => !!(
                    !el ||
                    el.getAttribute("aria-disabled") === "true" ||
                    el.hasAttribute("data-disabled") ||
                    el.disabled === true ||
                    el.hasAttribute("disabled") ||
                    upsellRe.test(normText(el))
                );
                const openTrigger = (el) => {{
                    const r = el.getBoundingClientRect();
                    const cx = r.left + r.width / 2;
                    const cy = r.top + r.height / 2;
                    const pOpts = {{ bubbles: true, cancelable: true, view: window, clientX: cx, clientY: cy, button: 0, buttons: 1, pointerId: 1, pointerType: "mouse", isPrimary: true }};
                    const mOpts = {{ bubbles: true, cancelable: true, view: window, clientX: cx, clientY: cy, button: 0, buttons: 1 }};
                    try {{ el.focus(); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new PointerEvent("pointerdown", pOpts)); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new MouseEvent("mousedown", mOpts)); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new PointerEvent("pointerup", {{ ...pOpts, buttons: 0 }})); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new MouseEvent("mouseup", {{ ...mOpts, buttons: 0 }})); }} catch (e) {{}}
                    try {{ el.click(); }} catch (e) {{}}
                }};
                const closeMenu = async () => {{
                    try {{
                        const evInit = {{ key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true }};
                        if (document.activeElement) document.activeElement.dispatchEvent(new KeyboardEvent("keydown", evInit));
                        document.dispatchEvent(new KeyboardEvent("keydown", evInit));
                    }} catch (e) {{}}
                    await wait(120);
                }};
                const findBtn = () => {{
                    for (const s of pickerSels) {{
                        try {{
                            const els = Array.from(document.querySelectorAll(s)).filter(isVis);
                            for (const el of els) {{
                                const t = normText(el);
                                if (t && fbExclRe.test(t) && !el.matches("button[data-testid='model-selector-dropdown'], button[data-testid='model-switcher-dropdown-button']")) {{
                                    continue;
                                }}
                                return el;
                            }}
                        }} catch (e) {{}}
                    }}
                    // Scoped fallback ONLY (header/composer with aria-haspopup) — never unconstrained body buttons
                    const scopeSel = isClaude
                        ? "fieldset button[aria-haspopup], form button[aria-haspopup], [data-testid*='composer'] button[aria-haspopup]"
                        : "header button[aria-haspopup='menu'], header button[aria-haspopup='listbox']";
                    const btns = Array.from(document.querySelectorAll(scopeSel)).filter(isVis);
                    return btns.find(b => {{
                        const t = normText(b);
                        return t.length > 0 && t.length <= 36 && fbRe.test(t) && !fbExclRe.test(t);
                    }}) || null;
                }};
                let btn = null;
                for (let i = 0; i < 8; i++) {{
                    btn = findBtn();
                    if (btn) break;
                    await wait(200);
                }}
                if (!btn) return {{status: "NO_BTN"}};
                const getItems = () => {{
                    const menuSel = "[role='menu'] [role='menuitem'], [role='menu'] [role='menuitemradio'], [role='listbox'] [role='option'], [data-radix-popper-content-wrapper] [role='menuitem'], [data-radix-popper-content-wrapper] [role='menuitemradio'], [data-radix-popper-content-wrapper] [role='option'], [role='menuitem'], [role='menuitemradio'], [role='option']";
                    const raw = Array.from(document.querySelectorAll(menuSel));
                    const uniq = [];
                    const seen = new Set();
                    for (const el of raw) {{
                        if (seen.has(el)) continue;
                        seen.add(el);
                        if (!isVis(el) || el === btn || el.contains(btn) || btn.contains(el)) continue;
                        uniq.push(el);
                    }}
                    return uniq;
                }};
                if (!skipOpen) {{
                    openTrigger(btn);
                    await wait(320);
                }}
                let items = getItems();
                if (items.length === 0 && !skipOpen) {{
                    const r = btn.getBoundingClientRect();
                    return {{status: "NEED_TRUSTED_CLICK", x: r.left + r.width / 2, y: r.top + r.height / 2}};
                }}
                const dynText = {_js_literal(dyn_text)};
                const modelPat = {_js_literal(model_pat)};
                const modelRe = modelPat ? new RegExp(modelPat, "i") : null;
                const matchTarget = (list) => list.find(el => {{
                    const txt = normText(el);
                    if (!txt || moreRe.test(txt)) return false;
                    if (dynText) return txt.toLowerCase().includes(dynText.toLowerCase());
                    return modelRe ? modelRe.test(txt) : false;
                }});
                let target = matchTarget(items);
                if (!target && isClaude) {{
                    const moreItem = items.find(el => moreRe.test(normText(el)));
                    if (moreItem) {{
                        try {{
                            moreItem.dispatchEvent(new PointerEvent("pointerenter", {{ bubbles: true, pointerType: "mouse" }}));
                            moreItem.dispatchEvent(new PointerEvent("pointermove", {{ bubbles: true, pointerType: "mouse" }}));
                            openTrigger(moreItem);
                        }} catch (e) {{}}
                        await wait(260);
                        items = getItems();
                        target = matchTarget(items);
                    }}
                }}
                if (!target) {{
                    await closeMenu();
                    return {{status: "NO_MODEL_ITEM"}};
                }}
                if (isDisabledItem(target)) {{
                    await closeMenu();
                    return {{status: "UPSELL_LOCKED:" + {_js_literal(code)}}};
                }}
                openTrigger(target);
                await wait(240);
                if ({_js_literal(want_claude_think_off)}) {{
                    try {{
                        const tBtns = document.querySelectorAll(
                            "fieldset button[aria-label*='Extended thinking'][aria-pressed='true'], form button[aria-label*='Extended thinking'][aria-pressed='true'], fieldset button[aria-label*='확장 사고'][aria-pressed='true'], form button[aria-label*='확장 사고'][aria-pressed='true'], button[data-testid*='extended-thinking'][aria-pressed='true']"
                        );
                        for (const tb of tBtns) {{
                            if (isVis(tb)) {{ tb.click(); break; }}
                        }}
                    }} catch (e) {{}}
                }} else if ({_js_literal(want_claude_think_on)}) {{
                    try {{
                        const tBtns = document.querySelectorAll(
                            "fieldset button[aria-label*='Extended thinking'][aria-pressed='false'], form button[aria-label*='Extended thinking'][aria-pressed='false'], fieldset button[aria-label*='확장 사고'][aria-pressed='false'], form button[aria-label*='확장 사고'][aria-pressed='false'], button[data-testid*='extended-thinking'][aria-pressed='false']"
                        );
                        for (const tb of tBtns) {{
                            if (isVis(tb)) {{ tb.click(); break; }}
                        }}
                    }} catch (e) {{}}
                }}
                await closeMenu();
                window.__vcModelSpec = wantedSpec;
                return {{status: "SWITCHED:" + wantedSpec}};
            }})()
            """

        try:
            res = cdp.evaluate(_build_js(skip_open=False), timeout=10.0)
            if isinstance(res, dict) and res.get("status") == "NEED_TRUSTED_CLICK":
                self._cdp_trusted_click(cdp, float(res.get("x", 0)), float(res.get("y", 0)))
                time.sleep(0.32)
                res = cdp.evaluate(_build_js(skip_open=True), timeout=10.0)
            if isinstance(res, dict):
                return str(res.get("status") or "UNKNOWN")
            return str(res or "UNKNOWN")
        except Exception as exc:
            self._log(f"⚠️ {self._provider_name_kr()} 웹 모델 선택 중 예외 ({code}): {_scrub_secrets(exc)}")
            return "ERROR"

    def _select_web_model_on_cdp(
        self,
        cdp: LocalCDPClient,
        model_code: str = "hydrogen",
        thinking_level: str = "low",
    ) -> str:
        """Select web model (and thinking level on Gemini) in the active provider's DOM picker."""
        if self.provider != "gemini":
            return self._select_provider_web_model_on_cdp(cdp, model_code, thinking_level)
        code, lvl = split_legacy_browser_model(model_code, thinking_level)
        if not code.startswith("web_dyn:") and code not in self._WEB_BASE_MODEL_PATTERNS:
            code = "hydrogen"
        model_pat = self._WEB_BASE_MODEL_PATTERNS.get(code, "")
        dyn_mode_id = _RE_CTRL_NON_SPACE.sub("", code[8:]).strip()[:128] if code.startswith("web_dyn:") else ""
        if code.startswith("web_dyn:") and not dyn_mode_id:
            code = "hydrogen"
            model_pat = self._WEB_BASE_MODEL_PATTERNS["hydrogen"]
        think_pat = self._WEB_THINKING_PATTERNS.get(lvl, self._WEB_THINKING_PATTERNS["low"])
        think_fallback_pat = self._WEB_THINKING_PATTERNS["high"] if lvl == "xhigh" else ""
        spec_key = f"{code}:{lvl}"

        js = f"""
        (async () => {{
            const wantedSpec = {_js_literal(spec_key)};
            if (window.__vcModelSpec === wantedSpec) return "ALREADY_CACHED";
            const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const wait = (ms) => new Promise(r => setTimeout(r, ms));
            const waitUntil = async (fn, maxMs = 900, stepMs = 30) => {{
                const dl = Date.now() + maxMs;
                while (Date.now() < dl) {{
                    const v = fn();
                    if (v) return v;
                    await wait(stepMs);
                }}
                return fn();
            }};
            const normText = (el) => ((el && (el.innerText || el.textContent)) || "").replace(/\\s+/g, " ").trim();
            const findBtn = () => {{
                const cands = Array.from(document.querySelectorAll(
                    "button[aria-label*='모드 선택'], button[aria-label*='mode picker'], button[aria-label*='Mode'], bard-mode-switcher button"
                ));
                return cands.find(isVis) || null;
            }};

            let btn = await waitUntil(findBtn, 3200, 60);
            if (!btn) {{
                return "NO_BTN";
            }}

            const dynModeId = {_js_literal(dyn_mode_id)};
            const modelPat = {_js_literal(model_pat)};
            const modelRe = modelPat ? new RegExp(modelPat, "i") : null;
            const autoRe = new RegExp({_js_literal(self._WEB_BASE_MODEL_PATTERNS["auto"])}, "i");
            const hydrogenRe = new RegExp({_js_literal(self._WEB_BASE_MODEL_PATTERNS["hydrogen"])}, "i");
            const thinkRe = new RegExp({_js_literal(think_pat)}, "i");
            const thinkFallbackRe = {_js_literal(think_fallback_pat)} ? new RegExp({_js_literal(think_fallback_pat)}, "i") : null;
            const upsellTextRe = /업그레이드|Upgrade|구독하기|Subscribe|무료 체험|Start trial/i;
            const menuSel = ".cdk-overlay-pane [role='menuitem'], .cdk-overlay-pane [role='menuitemradio'], .cdk-overlay-pane [role='option'], .cdk-overlay-pane button.mat-mdc-menu-item, [role='menu'] [role='menuitem'], [role='menu'] [role='menuitemradio'], [role='menu'] [role='option'], .mat-mdc-menu-panel button.mat-mdc-menu-item";
            const getItems = () => Array.from(document.querySelectorAll(menuSel)).filter(el => {{
                if (!isVis(el)) return false;
                const tid = ((el.getAttribute("data-test-id") || el.getAttribute("data-testid") || "")).toLowerCase();
                if (tid.includes("uploader")) return false;
                return true;
            }});
            const isModeOrThinkItem = (el) => !!(
                el && (
                    (el.getAttribute("data-mode-id") || "").trim() ||
                    el.getAttribute("role") === "menuitemradio" ||
                    isThinkSubmenu(el)
                )
            );
            const isSelected = (el) => !!(
                el && (
                    el.classList.contains("selected") ||
                    el.getAttribute("aria-checked") === "true" ||
                    el.getAttribute("aria-selected") === "true"
                )
            );
            const isItemUpsell = (el) => {{
                if (!el) return true;
                const mid = (el.getAttribute("data-mode-id") || "").trim().toLowerCase();
                if (mid.startsWith("upsell")) return true;
                if (el.getAttribute("aria-disabled") === "true") return true;
                if (el.disabled === true || el.hasAttribute("disabled")) return true;
                const tid = ((el.getAttribute("data-test-id") || el.getAttribute("data-testid") || "")).toLowerCase();
                if (tid.includes("upsell")) return true;
                try {{
                    if (el.matches && el.matches("a[href*='one.google.com']")) return true;
                    if (el.closest && el.closest("a[href*='one.google.com']")) return true;
                    if (el.querySelector("a[href*='one.google.com'], [data-test-id*='upsell'], [data-testid*='upsell']")) return true;
                    const icons = el.querySelectorAll("mat-icon, .material-icons, .google-symbols");
                    for (const ic of icons) {{
                        const fontIcon = (ic.getAttribute("fonticon") || ic.getAttribute("data-mat-icon-name") || "").trim().toLowerCase();
                        const icTxt = (ic.textContent || "").trim().toLowerCase();
                        const icLbl = (ic.getAttribute("aria-label") || "").toLowerCase();
                        if (
                            fontIcon === "lock" || fontIcon.startsWith("lock_") ||
                            icTxt === "lock" || icTxt === "lock_outline" || icTxt === "lock_person" ||
                            icLbl.includes("lock") || icLbl.includes("잠금")
                        ) {{
                            return true;
                        }}
                    }}
                }} catch (e) {{}}
                if (upsellTextRe.test(normText(el))) return true;
                return false;
            }};
            const isThinkSubmenu = (el) => {{
                const t = normText(el);
                const mid = (el.getAttribute("data-mode-id") || "").trim().toLowerCase();
                if (mid && !mid.includes("think")) return false;
                if (/사고 수준|Thinking\\s*level/i.test(t)) return true;
                return /^Thinking\\b/i.test(t) && !/Flash|Pro|Hydrogen|Neon|Carbon|Auto/i.test(t);
            }};
            const isNonModelItem = (el) => {{
                if (isThinkSubmenu(el)) return true;
                return /설정|Settings|도움말|Help|로그아웃|Sign out|의견 보내기|Send feedback/i.test(normText(el));
            }};
            const closeOverlays = async () => {{
                const dispatchEsc = () => {{
                    try {{
                        const evInit = {{ key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true }};
                        if (document.activeElement) document.activeElement.dispatchEvent(new KeyboardEvent("keydown", evInit));
                        document.dispatchEvent(new KeyboardEvent("keydown", evInit));
                    }} catch (e) {{}}
                }};
                const curBtn0 = findBtn();
                const hasGhost0 = !!(curBtn0 && curBtn0.getAttribute("aria-expanded") === "true");
                if (!hasGhost0 && getItems().length === 0 && Array.from(document.querySelectorAll(".cdk-overlay-backdrop")).filter(isVis).length === 0) {{
                    return;
                }}
                dispatchEsc();
                await waitUntil(() => getItems().length === 0, 220, 30);
                try {{
                    const backdrops = Array.from(document.querySelectorAll(".cdk-overlay-backdrop")).filter(isVis);
                    for (const bd of backdrops) {{
                        try {{ bd.click(); }} catch (e) {{}}
                    }}
                }} catch (e) {{}}
                if (getItems().length > 0) {{
                    await waitUntil(() => getItems().length === 0, 220, 30);
                    if (getItems().length > 0) {{
                        dispatchEsc();
                        try {{ if (document.body) document.body.click(); }} catch (e) {{}}
                        await waitUntil(() => getItems().length === 0, 180, 30);
                    }}
                }}
                const curBtn1 = findBtn();
                if (curBtn1 && curBtn1.getAttribute("aria-expanded") === "true" && getItems().length === 0) {{
                    try {{ curBtn1.click(); }} catch (e) {{}}
                    await waitUntil(() => {{
                        const b = findBtn();
                        return !b || b.getAttribute("aria-expanded") !== "true";
                    }}, 300, 30);
                }}
            }};
            const openMenu = async () => {{
                for (let attempt = 0; attempt < 3; attempt++) {{
                    btn = findBtn();
                    if (!btn) return [];
                    const existing = getItems();
                    if (existing.some(isModeOrThinkItem)) return existing;
                    if (btn.getAttribute("aria-expanded") === "true") {{
                        try {{ btn.click(); }} catch (e) {{}}
                        await waitUntil(() => {{
                            const b = findBtn();
                            return !b || b.getAttribute("aria-expanded") !== "true";
                        }}, 450, 30);
                        await wait(80);
                        btn = findBtn();
                        if (!btn) return [];
                    }}
                    btn.click();
                    const opened = await waitUntil(() => {{
                        const arr = getItems();
                        return arr.some(isModeOrThinkItem) ? arr : null;
                    }}, 900, 30);
                    if (opened && opened.length > 0) return opened;
                    await closeOverlays();
                    await wait(80);
                }}
                return [];
            }};

            await closeOverlays();
            const items = await openMenu();
            if (items.length === 0) {{
                await closeOverlays();
                return "NO_MODEL_ITEM";
            }}
            const hadThinkInInitial = items.some(el => isThinkSubmenu(el) && isVis(el) && !isItemUpsell(el));
            const targetItem = items.find(el => {{
                if (isThinkSubmenu(el)) return false;
                if (dynModeId) {{
                    return (el.getAttribute("data-mode-id") || "") === dynModeId || normText(el).includes(dynModeId);
                }}
                return modelRe ? modelRe.test(normText(el)) : false;
            }});

            let usedFallbackFree = false;
            let upsellLocked = false;
            if (!targetItem || isItemUpsell(targetItem)) {{
                upsellLocked = !!(targetItem && isItemUpsell(targetItem));
                const unlockedItems = items.filter(el => !isItemUpsell(el) && !isNonModelItem(el));
                const fallbackItem =
                    unlockedItems.find(isSelected)
                    || unlockedItems.find(el => autoRe.test(normText(el)))
                    || unlockedItems.find(el => hydrogenRe.test(normText(el)))
                    || unlockedItems[0]
                    || null;
                if (fallbackItem) {{
                    usedFallbackFree = true;
                    if (!isSelected(fallbackItem)) {{
                        fallbackItem.click();
                        await waitUntil(() => getItems().length === 0, 550, 30);
                        await wait(80);
                    }}
                }} else {{
                    await closeOverlays();
                    if (upsellLocked) window.__vcModelSpec = wantedSpec;
                    return upsellLocked ? ("UPSELL_LOCKED:" + {_js_literal(code)}) : "NO_MODEL_ITEM";
                }}
            }} else if (!isSelected(targetItem)) {{
                targetItem.click();
                await waitUntil(() => getItems().length === 0, 550, 30);
                await wait(80);
            }}

            const wantThinkSwitch = ({_js_literal(code)} !== "auto") || usedFallbackFree;
            let subItems = getItems();
            if (wantThinkSwitch && !subItems.some(el => isThinkSubmenu(el) && isVis(el))) {{
                subItems = await openMenu();
            }}
            const thinkParent = wantThinkSwitch
                ? subItems.find(el => isThinkSubmenu(el) && isVis(el) && !isItemUpsell(el))
                : null;
            if (thinkParent) {{
                const isThinkOption = (el) => !isItemUpsell(el) && !isThinkSubmenu(el) && !(el.getAttribute("data-mode-id") || "").trim();
                const prevSignature = subItems.map(normText).join("|");
                thinkParent.click();
                subItems = (await waitUntil(() => {{
                    const arr = getItems();
                    const sig = arr.map(normText).join("|");
                    return (
                        arr.some(el => isThinkOption(el) && (thinkRe.test(normText(el)) || (thinkFallbackRe && thinkFallbackRe.test(normText(el)))))
                        || (arr.length > 0 && sig !== prevSignature)
                    ) ? arr : null;
                }}, 900, 30)) || getItems();
                const levelItem = subItems.find(el => isThinkOption(el) && thinkRe.test(normText(el)))
                    || (thinkFallbackRe ? subItems.find(el => isThinkOption(el) && thinkFallbackRe.test(normText(el))) : null);
                if (levelItem && !isSelected(levelItem)) {{
                    levelItem.click();
                    await waitUntil(() => getItems().length === 0, 550, 30);
                    await wait(80);
                }}
            }}

            await closeOverlays();
            window.__vcModelSpec = wantedSpec;
            if (usedFallbackFree) {{
                return "FALLBACK_FREE:" + wantedSpec;
            }}
            return "SWITCHED:" + wantedSpec;
        }})()
        """
        try:
            res = str(cdp.evaluate(js, timeout=11.0) or "UNKNOWN")
            if res in ("NO_BTN", "NO_MODEL_ITEM"):
                self._log(f"⚠️ 제미니 웹 모델 선택 미확인 ({code}:{lvl} -> {res})")
            if (res.startswith("FALLBACK_FREE:") or res.startswith("UPSELL_LOCKED:")) and code not in self._upsell_warned:
                self._upsell_warned.add(code)
                self._log(
                    f"ℹ️ 선택한 웹 제미니 모델({code})은 현재 Google 계정에서 잠겨 있거나 사용할 수 없어 "
                    "무료/기본 사용 가능 모델로 자동 전환해 대화를 이어갑니다."
                )
            return res
        except Exception as exc:
            self._log(f"⚠️ 제미니 웹 모델 선택 중 예외 ({code}:{lvl}): {_scrub_secrets(exc)}")
            return "ERROR"

    def _ensure_fast_response_mode(self, cdp: LocalCDPClient) -> None:
        """Select the currently configured Gemini web model and thinking level on `cdp`."""
        self._select_web_model_on_cdp(cdp, self.selected_model_code, self.selected_thinking_level)

    def _sync_provider_web_models(self) -> tuple[list[tuple[str, str]], str]:
        """Inspect Claude (`claude.ai`, Radix UI) or ChatGPT (`chatgpt.com`) model picker for unlocked models."""
        assert self._cdp is not None
        p = self.provider
        is_claude = p == "claude"
        picker_sels, fallback_btn_re, fallback_excl_re = self._provider_picker_config(p)

        def _build_sync_js(skip_open: bool = False) -> str:
            return f"""
            (async () => {{
                const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                const wait = (ms) => new Promise(r => setTimeout(r, ms));
                const isClaude = {_js_literal(is_claude)};
                const skipOpen = {_js_literal(skip_open)};
                const pickerSels = {_js_literal(picker_sels)};
                const fbRe = new RegExp({_js_literal(fallback_btn_re)}, "i");
                const fbExclRe = new RegExp({_js_literal(fallback_excl_re)}, "i");
                const upsellRe = /upgrade|업그레이드|구독|subscribe|pro\\s*전용|max\\s*전용/i;
                const moreRe = /more\\s*models|더\\s*많은\\s*모델|모델\\s*더보기/i;
                const normText = (el) => ((el && (el.innerText || el.textContent)) || "").replace(/\\s+/g, " ").trim();
                const openTrigger = (el) => {{
                    const r = el.getBoundingClientRect();
                    const cx = r.left + r.width / 2;
                    const cy = r.top + r.height / 2;
                    const pOpts = {{ bubbles: true, cancelable: true, view: window, clientX: cx, clientY: cy, button: 0, buttons: 1, pointerId: 1, pointerType: "mouse", isPrimary: true }};
                    const mOpts = {{ bubbles: true, cancelable: true, view: window, clientX: cx, clientY: cy, button: 0, buttons: 1 }};
                    try {{ el.focus(); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new PointerEvent("pointerdown", pOpts)); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new MouseEvent("mousedown", mOpts)); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new PointerEvent("pointerup", {{ ...pOpts, buttons: 0 }})); }} catch (e) {{}}
                    try {{ el.dispatchEvent(new MouseEvent("mouseup", {{ ...mOpts, buttons: 0 }})); }} catch (e) {{}}
                    try {{ el.click(); }} catch (e) {{}}
                }};
                const closeMenu = async () => {{
                    try {{
                        const evInit = {{ key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true }};
                        if (document.activeElement) document.activeElement.dispatchEvent(new KeyboardEvent("keydown", evInit));
                        document.dispatchEvent(new KeyboardEvent("keydown", evInit));
                    }} catch (e) {{}}
                    await wait(120);
                }};
                const findBtn = () => {{
                    for (const s of pickerSels) {{
                        try {{
                            const els = Array.from(document.querySelectorAll(s)).filter(isVis);
                            for (const el of els) {{
                                const t = normText(el);
                                if (t && fbExclRe.test(t) && !el.matches("button[data-testid='model-selector-dropdown'], button[data-testid='model-switcher-dropdown-button']")) {{
                                    continue;
                                }}
                                return el;
                            }}
                        }} catch (e) {{}}
                    }}
                    const scopeSel = isClaude
                        ? "fieldset button[aria-haspopup], form button[aria-haspopup], [data-testid*='composer'] button[aria-haspopup]"
                        : "header button[aria-haspopup='menu'], header button[aria-haspopup='listbox']";
                    const btns = Array.from(document.querySelectorAll(scopeSel)).filter(isVis);
                    return btns.find(b => {{
                        const t = normText(b);
                        return t.length > 0 && t.length <= 36 && fbRe.test(t) && !fbExclRe.test(t);
                    }}) || null;
                }};
                let btn = null;
                for (let i = 0; i < 8; i++) {{
                    btn = findBtn();
                    if (btn) break;
                    await wait(200);
                }}
                if (!btn) return {{ok: false, reason: "NO_PICKER", rows: []}};
                const getItems = () => {{
                    const menuSel = "[role='menu'] [role='menuitem'], [role='menu'] [role='menuitemradio'], [role='listbox'] [role='option'], [data-radix-popper-content-wrapper] [role='menuitem'], [data-radix-popper-content-wrapper] [role='menuitemradio'], [data-radix-popper-content-wrapper] [role='option'], [role='menuitem'], [role='menuitemradio'], [role='option']";
                    const raw = Array.from(document.querySelectorAll(menuSel));
                    const uniq = [];
                    const seen = new Set();
                    for (const el of raw) {{
                        if (seen.has(el)) continue;
                        seen.add(el);
                        if (!isVis(el) || el === btn || el.contains(btn) || btn.contains(el)) continue;
                        uniq.push(el);
                    }}
                    return uniq;
                }};
                if (!skipOpen) {{
                    openTrigger(btn);
                    await wait(340);
                }}
                let items = getItems();
                if (items.length === 0 && !skipOpen) {{
                    const r = btn.getBoundingClientRect();
                    return {{ok: false, reason: "NEED_TRUSTED_CLICK", x: r.left + r.width / 2, y: r.top + r.height / 2, rows: []}};
                }}
                const collected = [];
                const seenTxt = new Set();
                const pushRows = (list) => {{
                    for (const el of list) {{
                        const txt = normText(el);
                        if (!txt || seenTxt.has(txt) || moreRe.test(txt)) continue;
                        seenTxt.add(txt);
                        const disabled = (
                            el.getAttribute("aria-disabled") === "true" ||
                            el.hasAttribute("data-disabled") ||
                            el.disabled === true ||
                            el.hasAttribute("disabled") ||
                            upsellRe.test(txt)
                        );
                        collected.push({{disabled, text: txt}});
                    }}
                }};
                pushRows(items);
                if (isClaude) {{
                    const moreItem = items.find(el => moreRe.test(normText(el)));
                    if (moreItem) {{
                        try {{
                            moreItem.dispatchEvent(new PointerEvent("pointerenter", {{ bubbles: true, pointerType: "mouse" }}));
                            moreItem.dispatchEvent(new PointerEvent("pointermove", {{ bubbles: true, pointerType: "mouse" }}));
                            openTrigger(moreItem);
                        }} catch (e) {{}}
                        await wait(260);
                        pushRows(getItems());
                    }}
                }}
                await closeMenu();
                return {{ok: true, reason: "OK", rows: collected}};
            }})()
            """

        try:
            res = self._cdp.evaluate(_build_sync_js(skip_open=False), timeout=10.0) or {}
            if isinstance(res, dict) and res.get("reason") == "NEED_TRUSTED_CLICK":
                self._cdp_trusted_click(self._cdp, float(res.get("x", 0)), float(res.get("y", 0)))
                time.sleep(0.34)
                res = self._cdp.evaluate(_build_sync_js(skip_open=True), timeout=10.0) or {}
        except Exception as exc:
            return [], f"PROBE_ERR:{_scrub_secrets(exc)}"
        if not isinstance(res, dict) or not res.get("ok"):
            return [], str(res.get("reason", "NO_PICKER") if isinstance(res, dict) else "NO_PICKER")

        rows = res.get("rows") or []
        defaults = get_provider_browser_models(p)
        found_models: list[tuple[str, str]] = []
        seen_codes: set[str] = {defaults[0][0]}
        pats = self._CLAUDE_WEB_MODEL_PATTERNS if p == "claude" else self._CHATGPT_WEB_MODEL_PATTERNS
        lbl_map = CLAUDE_BROWSER_MODEL_LABELS if p == "claude" else CHATGPT_BROWSER_MODEL_LABELS
        compiled = [(c, re.compile(pat, re.I)) for c, pat in pats.items()]
        for row in rows:
            if not isinstance(row, dict) or row.get("disabled"):
                continue
            txt = _RE_MULTI_SPACE.sub(" ", str(row.get("text") or "")).strip()[:120]
            if not txt or len(txt) < 2:
                continue
            low = txt.lower()
            if any(
                skip in low
                for skip in (
                    "upgrade",
                    "업그레이드",
                    "log out",
                    "로그아웃",
                    "settings",
                    "설정",
                    "help",
                    "도움말",
                    "more models",
                    "더 많은 모델",
                )
            ):
                continue
            matched = ""
            for canon, pat in compiled:
                if pat.search(txt):
                    matched = canon
                    break
            if matched:
                if matched not in seen_codes:
                    seen_codes.add(matched)
                    found_models.append((matched, lbl_map.get(matched, f"🌐 {txt}")))
            else:
                first_tok = txt.split("\n", 1)[0].strip()[:48]
                dyn_code = f"web_dyn:{first_tok}"
                if dyn_code not in seen_codes:
                    seen_codes.add(dyn_code)
                    found_models.append((dyn_code, f"🌐 {first_tok}"))
        # Never wipe cached models with `[defaults[0]]` alone when the menu yielded zero real models!
        if not found_models:
            return [], "EMPTY_MENU"
        return [defaults[0]] + found_models, ""

    def sync_account_web_models(
        self,
        allow_connect: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[tuple[str, str]], str]:
        """
        Inspect the logged-in AI Web mode switcher to return all unlocked models
        for the user's account tier plus the detected tier string.
        """
        if self._is_aborted(cancel_event):
            return [], "CANCELLED"
        with self._io_lock:
            self._abort_event.clear()
            if self._is_aborted(cancel_event):
                return [], "CANCELLED"
            if self._cdp is None or not self.is_running() or self.login_mode_active:
                if not allow_connect:
                    return [], ""
                ok, reason = self.ensure_ready_and_check_login(
                    show_if_ready=False,
                    allow_interactive_login=False,
                    cancel_event=cancel_event,
                    _clear_abort=False,
                )
                if not ok or self._cdp is None or self.login_mode_active:
                    return [], reason

            if self._is_aborted(cancel_event):
                return [], "CANCELLED"
            if self.provider != "gemini":
                return self._sync_provider_web_models()

            js = """
            (async () => {
                const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                const wait = (ms) => new Promise(r => setTimeout(r, ms));
                const normText = (el) => ((el && (el.innerText || el.textContent)) || "").replace(/\\s+/g, " ").trim();
                const menuSel = ".cdk-overlay-pane [role='menuitemradio'], .cdk-overlay-pane [role='menuitem'], .cdk-overlay-pane [role='option'], .cdk-overlay-pane button.mat-mdc-menu-item, [role='menu'] [role='menuitemradio'], [role='menu'] [role='menuitem'], [role='menu'] [role='option'], .mat-mdc-menu-panel button.mat-mdc-menu-item";
                const getItems = () => Array.from(document.querySelectorAll(menuSel)).filter(el => {
                    if (!isVis(el)) return false;
                    const tid = ((el.getAttribute("data-test-id") || el.getAttribute("data-testid") || "")).toLowerCase();
                    if (tid.includes("uploader")) return false;
                    return true;
                });
                const upsellTextRe = /업그레이드|Upgrade|구독하기|Subscribe|무료 체험|Start trial/i;
                const isItemUpsell = (el) => {
                    if (!el) return true;
                    const mid = (el.getAttribute("data-mode-id") || "").trim().toLowerCase();
                    if (mid.startsWith("upsell")) return true;
                    if (el.getAttribute("aria-disabled") === "true") return true;
                    if (el.disabled === true || el.hasAttribute("disabled")) return true;
                    const tid = ((el.getAttribute("data-test-id") || el.getAttribute("data-testid") || "")).toLowerCase();
                    if (tid.includes("upsell")) return true;
                    try {
                        if (el.matches && el.matches("a[href*='one.google.com']")) return true;
                        if (el.closest && el.closest("a[href*='one.google.com']")) return true;
                        if (el.querySelector("a[href*='one.google.com'], [data-test-id*='upsell'], [data-testid*='upsell']")) return true;
                        const icons = el.querySelectorAll("mat-icon, .material-icons, .google-symbols");
                        for (const ic of icons) {
                            const fontIcon = (ic.getAttribute("fonticon") || ic.getAttribute("data-mat-icon-name") || "").trim().toLowerCase();
                            const icTxt = (ic.textContent || "").trim().toLowerCase();
                            const icLbl = (ic.getAttribute("aria-label") || "").toLowerCase();
                            if (
                                fontIcon === "lock" || fontIcon.startsWith("lock_") ||
                                icTxt === "lock" || icTxt === "lock_outline" || icTxt === "lock_person" ||
                                icLbl.includes("lock") || icLbl.includes("잠금")
                            ) {
                                return true;
                            }
                        }
                    } catch (e) {}
                    if (upsellTextRe.test(normText(el))) return true;
                    return false;
                };
                const closeOverlays = async () => {
                    const dispatchEsc = () => {
                        try {
                            const evInit = { key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true };
                            if (document.activeElement) document.activeElement.dispatchEvent(new KeyboardEvent("keydown", evInit));
                            document.dispatchEvent(new KeyboardEvent("keydown", evInit));
                        } catch (e) {}
                    };
                    dispatchEsc();
                    await wait(100);
                    try {
                        const backdrops = Array.from(document.querySelectorAll(".cdk-overlay-backdrop")).filter(isVis);
                        for (const bd of backdrops) {
                            try { bd.click(); } catch (e) {}
                        }
                    } catch (e) {}
                    await wait(120);
                    if (getItems().length > 0) {
                        dispatchEsc();
                        try { if (document.body) document.body.click(); } catch (e) {}
                        await wait(120);
                    }
                };
                let btn = null;
                for (let i = 0; i < 12; i++) {
                    btn = Array.from(document.querySelectorAll(
                        "button[aria-label*='모드 선택'], button[aria-label*='mode picker'], button[aria-label*='Mode'], bard-mode-switcher button"
                    )).find(isVis);
                    if (btn) break;
                    await wait(200);
                }
                if (!btn) return {ok: false, reason: "NO_PICKER", rows: []};
                btn.click();
                await wait(380);
                const items = getItems();
                const rows = items.map(el => ({
                    modeId: el.getAttribute("data-mode-id") || "",
                    disabled: el.getAttribute("aria-disabled") === "true" || el.disabled === true || el.hasAttribute("disabled"),
                    upsell: isItemUpsell(el),
                    text: normText(el),
                }));
                await closeOverlays();
                return {ok: true, reason: "OK", rows};
            })()
            """
            try:
                res = self._cdp.evaluate(js, timeout=10.0) or {}
            except Exception as exc:
                return [], f"PROBE_ERR:{_scrub_secrets(exc)}"

            if not isinstance(res, dict) or not res.get("ok"):
                return [], str(res.get("reason", "NO_PICKER") if isinstance(res, dict) else "NO_PICKER")

            rows = res.get("rows") or []
            if not rows:
                return [], ""

            has_pro_upsell = False
            has_ultra_upsell = False
            unlocked: list[tuple[str, str]] = []
            seen_codes: set[str] = set()
            compiled_pats = [(c, re.compile(pat, re.I)) for c, pat in self._WEB_BASE_MODEL_PATTERNS.items()]
            skip_non_model_re = re.compile(
                r"사고 수준|Thinking\s*level|설정|Settings|도움말|Help|로그아웃|Sign out|의견 보내기|Send feedback",
                re.I,
            )
            think_prefix_re = re.compile(r"^Thinking\b", re.I)
            model_word_re = re.compile(r"Flash|Pro|Hydrogen|Neon|Carbon|Auto", re.I)
            upgrade_cta_re = re.compile(r"업그레이드|Upgrade|구독하기|Subscribe|무료 체험|Start trial", re.I)

            for row in rows:
                if not isinstance(row, dict):
                    continue
                mid = _RE_CTRL_NON_SPACE.sub("", str(row.get("modeId") or "")).strip()[:128]
                txt = _RE_MULTI_SPACE.sub(" ", str(row.get("text") or "")).strip()[:160]
                is_disabled = bool(row.get("disabled"))
                mid_low = mid.lower()
                is_upsell = bool(row.get("upsell")) or mid_low.startswith("upsell") or bool(upgrade_cta_re.search(txt))

                # Skip non-model submenu/chrome items (thinking level, settings, help, sign out)
                is_non_model_txt = bool(skip_non_model_re.search(txt)) or (
                    bool(think_prefix_re.search(txt)) and not bool(model_word_re.search(txt))
                )
                if (not mid_low or "think" in mid_low) and is_non_model_txt:
                    continue

                if is_upsell or is_disabled:
                    up_blob = f"{mid} {txt}".upper()
                    if "ULTRA" in up_blob or "CARBON" in up_blob or "카본" in txt:
                        has_ultra_upsell = True
                    elif any(tok in up_blob for tok in ("PRO", "ADVANCED", "NEON", "PLUS", "UPGRADE", "TRIAL")) or any(
                        tok in txt for tok in ("업그레이드", "구독", "무료 체험", "네온")
                    ):
                        has_pro_upsell = True
                    else:
                        has_pro_upsell = True
                    continue

                if not txt:
                    continue

                matched_code = ""
                for canon_code, pat in compiled_pats:
                    if pat.search(txt):
                        matched_code = canon_code
                        break

                if matched_code:
                    if matched_code not in seen_codes:
                        seen_codes.add(matched_code)
                        unlocked.append((matched_code, GEMINI_BROWSER_MODEL_LABELS.get(matched_code, f"🌐 {txt}")))
                elif mid:
                    dyn_code = f"web_dyn:{mid}"
                    if dyn_code not in seen_codes:
                        seen_codes.add(dyn_code)
                        unlocked.append((dyn_code, f"🌐 {txt}"))

            tier = ""
            if has_pro_upsell:
                tier = "Free"
            elif has_ultra_upsell:
                tier = "Pro"
            elif unlocked:
                if seen_codes.issubset({"auto", "hydrogen"}):
                    tier = "Free"
                elif "carbon_4" in seen_codes:
                    tier = "Ultra"
                elif "neon_4" in seen_codes:
                    tier = "Pro"
                else:
                    tier = "Ultra"
            return unlocked, tier

    def discover_web_models(self) -> list[tuple[str, str]]:
        """Discover any additional unlocked web models from the active DOM mode switcher."""
        models, _ = self.sync_account_web_models(allow_connect=False)
        base_labels = dict(get_provider_browser_models(self.provider))
        return [
            (code, lbl)
            for code, lbl in models
            if code not in base_labels
        ]

    def set_chat_model_async(self, model_code: str, thinking_level: str | None = None) -> None:
        """Persist preferred browser chat model + thinking level and apply on active chat tab."""
        expected_provider = self.provider
        if expected_provider == "gemini":
            code, lvl = split_legacy_browser_model(model_code, thinking_level or self.selected_thinking_level)
            if not code.startswith("web_dyn:") and code not in self._WEB_BASE_MODEL_PATTERNS:
                code = "hydrogen"
        else:
            lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else self.selected_thinking_level
            code = (model_code or get_provider_default_browser_model(expected_provider)).strip()
        self.selected_model_code = code
        self.selected_thinking_level = lvl

        def _worker() -> None:
            with self._io_lock:
                if self.provider != expected_provider:
                    return
                if self._cdp is not None and self.is_running() and not self.login_mode_active:
                    self._select_web_model_on_cdp(
                        self._cdp,
                        self.selected_model_code,
                        self.selected_thinking_level,
                    )

        threading.Thread(target=_worker, daemon=True, name="gemini-model-switch").start()

    def ensure_ready_and_check_login(
        self,
        show_if_ready: bool = False,
        allow_interactive_login: bool = True,
        cancel_event: threading.Event | None = None,
        *,
        _clear_abort: bool = True,
    ) -> tuple[bool, str]:
        """
        Launch isolated Edge/Chrome app window with %LOCALAPPDATA%\\VoiceCompanionData\\BrowserProfile.
        If web sign-in or Cloudflare verification is needed, switches to a normal un-debugged window
        so the user can complete sign-in / verification directly.
        """
        if cancel_event is not None and cancel_event.is_set():
            return False, "CANCELLED"
        with self._io_lock:
            if _clear_abort:
                self._abort_event.clear()
            if self._is_aborted(cancel_event):
                return False, "CANCELLED"
            selectors = self._load_active_selectors()
            target_url = validate_provider_url(selectors.get("url"), provider=self.provider)
            profile_dir = get_browser_profile_dir().resolve()
            exe = find_system_browser_exe(profile_dir=profile_dir)
            if exe is None:
                return False, "NO_BROWSER_FOUND"

            _ensure_profile_compatible_with_browser(profile_dir, exe)

            if (
                self._cdp is not None
                and self.is_running()
                and not self.login_mode_active
                and self._active_browser_provider in ("", self.provider)
            ):
                try:
                    st = self._check_dom_login_state(self._cdp, selectors)
                    if st == "READY":
                        self._active_browser_provider = self.provider
                        self.set_window_visible(show_if_ready)
                        self._bg_shutdown_event.clear()
                        return True, "OK"
                except Exception:
                    pass

            if self._is_aborted(cancel_event):
                return False, "CANCELLED"

            self._terminate_proc(graceful=True)
            port = _pick_free_port()
            win_pos = "--window-position=140,90" if show_if_ready else "--window-position=-32000,-32000"
            cmd = [
                str(exe),
                f"--user-data-dir={profile_dir}",
                "--remote-debugging-address=127.0.0.1",
                f"--remote-debugging-port={port}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--disable-features=CalculateNativeWindowOcclusion,IntensiveWakeUpThrottling,ThrottleDisplayNoneAndVisibilityHiddenCrossOriginIframes",
                "--autoplay-policy=no-user-gesture-required",
                win_pos,
                "--window-size=980,760",
                f"--app={target_url}",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._cdp_port = port
            self._active_browser_provider = self.provider
            self.login_mode_active = False
            self._conversation_primed = False
            self._thread_turn_count = 0

            try:
                self._cdp = self._connect_cdp(port, timeout_sec=12.0, cancel_event=cancel_event)
                try:
                    self._cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, timeout=5.0)
                except Exception:
                    pass
            except InterruptedError:
                self._terminate_proc()
                return False, "CANCELLED"
            except Exception as exc:
                self._terminate_proc()
                return False, f"CDP_CONNECT_FAILED: {_scrub_secrets(exc)}"

            deadline = time.monotonic() + 14.0
            state = "LOADING"
            while time.monotonic() < deadline:
                if self._is_aborted(cancel_event):
                    self._terminate_proc()
                    return False, "CANCELLED"
                try:
                    state = self._check_dom_login_state(self._cdp, selectors)
                    if state in ("READY", "LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                        break
                except Exception:
                    pass
                time.sleep(0.3)

            if self._is_aborted(cancel_event):
                self._terminate_proc()
                return False, "CANCELLED"

            if state == "READY":
                self.login_mode_active = False
                if not show_if_ready:
                    # Brief settle so Chrome_WidgetWin_1 exists before styling off-screen
                    time.sleep(0.25)
                    self.set_window_visible(False)
                else:
                    self.set_window_visible(True)
                self._select_web_model_on_cdp(self._cdp, self.selected_model_code, self.selected_thinking_level)
                self._bg_shutdown_event.clear()
                return True, "OK"

            reason_out = "CHALLENGE_REQUIRED" if state == "CHALLENGE_REQUIRED" else "LOGIN_REQUIRED"
            # Reopen clean non-CDP window so Google / Claude / ChatGPT login or Cloudflare human verification works smoothly!
            if not allow_interactive_login:
                self._terminate_proc(graceful=True)
                return False, reason_out
            self._launch_clean_login_window(exe=exe, profile_dir=profile_dir, target_url=target_url)
            return False, reason_out

    def _launch_clean_login_window(
        self,
        *,
        exe: Path | None = None,
        profile_dir: Path | None = None,
        target_url: str | None = None,
    ) -> bool:
        """Close CDP browser gracefully and launch a clean non-CDP window for Google OAuth / Cloudflare Turnstile."""
        self._terminate_proc(graceful=True)
        eff_profile = (profile_dir or get_browser_profile_dir()).resolve()
        eff_exe = exe or find_system_browser_exe(profile_dir=eff_profile)
        _ensure_profile_compatible_with_browser(eff_profile, eff_exe)
        eff_url = validate_provider_url(
            target_url if target_url else self._load_active_selectors().get("url"),
            provider=self.provider,
        )
        self._active_browser_provider = self.provider
        self.login_mode_active = True
        self._conversation_primed = False
        self._thread_notebook_name = ""
        self._thread_turn_count = 0
        if eff_exe is None:
            self.window_visible = False
            return False
        login_cmd = [
            str(eff_exe),
            f"--user-data-dir={eff_profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-position=140,90",
            "--window-size=1000,780",
            f"--app={eff_url}",
        ]
        self._proc = subprocess.Popen(
            login_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.window_visible = True
        return True

    def complete_interactive_login(self, cancel_event: threading.Event | None = None) -> tuple[bool, str]:
        """Close the non-CDP login window (saving session cookies) and reattach in off-screen CDP mode."""
        if cancel_event is not None and cancel_event.is_set():
            return False, "CANCELLED"
        self.abort_active_prompt()
        with self._io_lock:
            self._abort_event.clear()
            if self._is_aborted(cancel_event):
                return False, "CANCELLED"
            self._terminate_proc(graceful=True)
            for _ in range(6):
                if self._is_aborted(cancel_event):
                    return False, "CANCELLED"
                time.sleep(0.1)
            return self.ensure_ready_and_check_login(
                show_if_ready=False,
                cancel_event=cancel_event,
                _clear_abort=False,
            )

    def start_new_chat(
        self,
        force: bool = False,
        cancel_event: threading.Event | None = None,
        *,
        _clear_abort: bool = True,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            return
        with self._io_lock:
            self._bg_shutdown_event.clear()
            if _clear_abort:
                self._abort_event.clear()
            if self._is_aborted(cancel_event):
                return
            selectors = self._load_active_selectors()
            target_url = validate_provider_url(selectors.get("url"), provider=self.provider)
            if self._cdp is None or not self.is_running() or self.login_mode_active:
                self._conversation_primed = False
                self._thread_notebook_name = ""
                self._thread_turn_count = 0
                return

            resp_sels = selectors.get("response_selectors", [])
            new_sels = selectors.get("new_chat_selectors", [])
            inspect_js = f"""
            (() => {{
                const respSels = {_js_literal(resp_sels)};
                let respCount = 0;
                for (const s of respSels) {{
                    try {{
                        const nodes = document.querySelectorAll(s);
                        if (nodes.length > 0) {{
                            respCount = nodes.length;
                            break;
                        }}
                    }} catch (e) {{}}
                }}
                return {{
                    respCount,
                    pathname: location.pathname || "",
                    href: location.href || ""
                }};
            }})()
            """
            try:
                info = self._cdp.evaluate(inspect_js, timeout=6.0) or {}
            except Exception:
                info = {}
            resp_count = int(info.get("respCount") or 0)
            pathname = str(info.get("pathname") or "")
            in_existing_thread = self._is_in_existing_thread(pathname)
            has_chat_state = bool(force) or self._conversation_primed or resp_count > 0 or in_existing_thread

            if not has_chat_state:
                self._conversation_primed = False
                self._thread_notebook_name = ""
                self._thread_turn_count = 0
                return

            # Try SPA "New chat" button first for instant zero-reload reset when sidebar/header button is visible.
            clicked_spa = False
            click_new_js = f"""
            (() => {{
                const newSels = {_js_literal(new_sels)};
                const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                for (const s of newSels) {{
                    try {{
                        const el = document.querySelector(s);
                        if (isVisible(el)) {{
                            el.click();
                            return "CLICKED";
                        }}
                    }} catch (e) {{}}
                }}
                return "NONE";
            }})()
            """
            try:
                clicked_spa = str(self._cdp.evaluate(click_new_js, timeout=5.0) or "") == "CLICKED"
            except Exception:
                clicked_spa = False

            cleared_via_spa = False
            if clicked_spa:
                spa_deadline = time.monotonic() + 2.2
                while time.monotonic() < spa_deadline:
                    if self._is_aborted(cancel_event):
                        return
                    try:
                        cur = self._cdp.evaluate(inspect_js, timeout=4.0) or {}
                        cur_cnt = int(cur.get("respCount") or 0)
                        cur_path = str(cur.get("pathname") or "")
                        cur_in_thread = self._is_in_existing_thread(cur_path)
                        if cur_cnt == 0 and not cur_in_thread and self._check_dom_login_state(self._cdp, selectors) == "READY":
                            cleared_via_spa = True
                            try:
                                self._cdp.evaluate("window.__vcModelSpec = '';", timeout=3.0)
                            except Exception:
                                pass
                            break
                    except Exception:
                        pass
                    time.sleep(0.18)

            if not cleared_via_spa:
                if self._is_aborted(cancel_event):
                    return
                nav_js = (
                    "window.__vcStalePage = true; "
                    "window.__vcModelSpec = ''; "
                    f"window.location.href = {_js_literal(target_url)};"
                )
                try:
                    self._cdp.evaluate(nav_js, timeout=8.0)
                except Exception:
                    pass
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if self._is_aborted(cancel_event):
                        return
                    try:
                        not_stale = self._cdp.evaluate("window.__vcStalePage !== true", timeout=4.0)
                        if not_stale:
                            dom_st = self._check_dom_login_state(self._cdp, selectors)
                            if dom_st in ("READY", "LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                                break
                    except Exception:
                        pass
                    time.sleep(0.22)

            if not self._is_aborted(cancel_event):
                self._select_web_model_on_cdp(self._cdp, self.selected_model_code, self.selected_thinking_level)
            self._conversation_primed = False
            self._thread_notebook_name = ""
            self._thread_turn_count = 0

    def _has_active_thread_locked(self) -> bool:
        """Internal DOM check (caller holds `_io_lock`). Returns False on any CDP error so stale tabs re-prime."""
        if not self._conversation_primed or self._cdp is None or not self.is_running() or self.login_mode_active:
            return False
        selectors = self._load_active_selectors()
        resp_sels = selectors.get("response_selectors", [])
        inspect_js = f"""
        (() => {{
            const respSels = {_js_literal(resp_sels)};
            let respCount = 0;
            for (const s of respSels) {{
                try {{
                    const nodes = document.querySelectorAll(s);
                    if (nodes.length > 0) {{
                        respCount = nodes.length;
                        break;
                    }}
                }} catch (e) {{}}
            }}
            return {{
                respCount,
                pathname: location.pathname || ""
            }};
        }})()
        """
        try:
            info = self._cdp.evaluate(inspect_js, timeout=4.0)
        except Exception as exc:
            self._log(f"[{self._provider_name_kr()} Web] 활성 스레드 확인 실패 (재프라이밍 필요): {exc}")
            return False
        if not isinstance(info, dict):
            return False
        try:
            resp_count = int(info.get("respCount") or 0)
        except (TypeError, ValueError):
            resp_count = 0
        pathname = str(info.get("pathname") or "")
        return bool(resp_count > 0 or self._is_in_existing_thread(pathname))

    def has_active_thread(self) -> bool:
        """Return True if the browser tab currently holds an active primed chat thread with responses."""
        with self._io_lock:
            return self._has_active_thread_locked()

    def _attach_image_via_cdp(
        self,
        cdp: LocalCDPClient,
        input_sels: list[str],
        image_bytes: bytes,
        image_mime: str = "image/jpeg",
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Attach an in-RAM screen image to Gemini Web via synthetic Clipboard paste / Drag&Drop (zero disk I/O)."""
        if self._is_aborted(cancel_event):
            return False, "CANCELLED"
        norm_bytes, norm_mime = _normalize_vision_image(image_bytes, image_mime)
        if not norm_bytes:
            self._log("⚠️ [Gemini Web] 화면 이미지가 유효하지 않아 텍스트만으로 대화를 진행합니다.")
            return False, "INVALID_IMAGE"

        b64_data = base64.b64encode(norm_bytes).decode("ascii")
        if len(b64_data) > (LocalCDPClient.MAX_SEND_BYTES - 128 * 1024):
            self._log("⚠️ [Gemini Web] 화면 이미지 크기가 CDP 전송 상한을 초과하여 텍스트만으로 대화를 진행합니다.")
            return False, "IMAGE_TOO_LARGE"

        ext = {"image/png": "png", "image/webp": "webp"}.get(norm_mime, "jpg")
        filename = f"screen_capture.{ext}"
        attach_js = f"""
        (async () => {{
            const allowedHosts = {_js_literal(list(_ALLOWED_GEMINI_WEB_HOSTS))};
            if ((location.protocol || "").toLowerCase() !== "https:" || !allowedHosts.includes((location.hostname || "").toLowerCase())) {{
                return "UNTRUSTED_ORIGIN";
            }}
            const inputSels = {_js_literal(list(input_sels or []))};
            const b64Data = {_js_literal(b64_data)};
            const filename = {_js_literal(filename)};
            const mime = {_js_literal(norm_mime)};
            const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const wait = (ms) => new Promise(r => setTimeout(r, ms));
            let inputEl = null;
            for (const s of inputSels) {{
                try {{
                    const el = document.querySelector(s);
                    if (isVisible(el)) {{ inputEl = el; break; }}
                }} catch (e) {{}}
            }}
            if (!inputEl) return "NO_INPUT";
            let file = null;
            try {{
                const binStr = atob(b64Data);
                const bytes = new Uint8Array(binStr.length);
                for (let i = 0; i < binStr.length; i++) {{
                    bytes[i] = binStr.charCodeAt(i);
                }}
                file = new File([bytes], filename, {{ type: mime }});
            }} catch (e) {{
                return "FILE_BUILD_FAILED";
            }}
            const makeDT = () => {{
                const dt = new DataTransfer();
                dt.items.add(file);
                return dt;
            }};
            const previewSel = "img[src^='blob:'], img[src^='data:'], uploader-file-preview, [class*='image-preview'], [class*='file-preview'], [data-test-id*='image-preview'], [aria-label*='첨부파일 삭제'], [aria-label*='Remove']";
            const busySel = "mat-progress-bar, [role='progressbar'], .uploading, [aria-busy='true']";
            const countPreviews = () => {{
                try {{
                    return Array.from(document.querySelectorAll(previewSel)).filter(isVisible).length;
                }} catch (e) {{
                    return 0;
                }}
            }};
            const isUploading = () => {{
                try {{
                    const scope = inputEl.closest("input-area-v2, .input-area, form") || document;
                    return Array.from(scope.querySelectorAll(busySel)).some(isVisible);
                }} catch (e) {{
                    return false;
                }}
            }};
            const waitUploadSettle = async (maxMs) => {{
                const dl = Date.now() + maxMs;
                while (Date.now() < dl) {{
                    if (!isUploading()) return true;
                    await wait(100);
                }}
                return !isUploading();
            }};
            const basePreviewCount = countPreviews();
            inputEl.focus();
            try {{
                const pasteEv = new ClipboardEvent("paste", {{
                    bubbles: true,
                    cancelable: true,
                    clipboardData: makeDT()
                }});
                inputEl.dispatchEvent(pasteEv);
            }} catch (e) {{}}
            for (let i = 0; i < 15; i++) {{
                await wait(100);
                if (countPreviews() > basePreviewCount) {{
                    await waitUploadSettle(2000);
                    return "ATTACHED_PASTE";
                }}
            }}
            const dropTarget = inputEl.closest("input-area-v2, .input-area, form") || inputEl;
            try {{
                const dt = makeDT();
                for (const evType of ["dragenter", "dragover", "drop"]) {{
                    const de = new DragEvent(evType, {{
                        bubbles: true,
                        cancelable: true,
                        dataTransfer: dt
                    }});
                    dropTarget.dispatchEvent(de);
                }}
            }} catch (e) {{}}
            for (let i = 0; i < 25; i++) {{
                await wait(100);
                if (countPreviews() > basePreviewCount) {{
                    await waitUploadSettle(2500);
                    return "ATTACHED_DROP";
                }}
            }}
            return "NO_PREVIEW";
        }})()
        """
        try:
            res = str(cdp.evaluate(attach_js, timeout=10.0) or "")
        except Exception as exc:
            reason = f"CDP_ERR:{type(exc).__name__}"
            self._log(f"⚠️ [Gemini Web] 화면 이미지 첨부 실패({reason}) — 텍스트만으로 대화를 진행합니다.")
            return False, reason
        if res in ("ATTACHED_PASTE", "ATTACHED_DROP"):
            return True, res
        reason = res or "UNKNOWN"
        self._log(f"⚠️ [Gemini Web] 화면 이미지 첨부 미확인({reason}) — 텍스트만으로 대화를 진행합니다.")
        return False, reason

    def list_available_notebooks(
        self,
        *,
        allow_connect: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, str]]:
        """
        Discover available NotebookLM / Gemini Notebooks from the logged-in Gemini Web
        `업로드 및 도구 -> 업로드 더보기 -> 노트북` picker modal (read-only, closes modal cleanly).
        Returns `[{"title": "경제학", "meta": "소스 105개 ..."}, ...]`.
        """
        if self.provider != "gemini" or self._is_aborted(cancel_event):
            return []
        with self._io_lock:
            cdp_open = bool(self._cdp is not None and not getattr(self._cdp, "_closed", False))
            if (not cdp_open) or self.login_mode_active:
                if not allow_connect:
                    return []
                ok, _reason = self.ensure_ready_and_check_login(
                    show_if_ready=self.window_visible,
                    cancel_event=cancel_event,
                    _clear_abort=False,
                )
                if not ok or self._cdp is None or getattr(self._cdp, "_closed", False):
                    return []
            cdp = self._cdp
            list_js = r"""
            (async () => {
                const allowedHosts = ["gemini.google.com"];
                if ((location.protocol || "").toLowerCase() !== "https:" || !allowedHosts.includes((location.hostname || "").toLowerCase())) {
                    return {error: "UNTRUSTED_ORIGIN", notebooks: []};
                }
                const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                const wait = (ms) => new Promise(r => setTimeout(r, ms));
                const closeOverlays = async () => {
                    try {
                        const cancelBtn = document.querySelector(".notebooks-dialog button[data-test-id='cancel-button'], mat-dialog-container button[data-test-id='cancel-button']");
                        if (isVis(cancelBtn)) { cancelBtn.click(); await wait(160); }
                    } catch (e) {}
                    try {
                        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true }));
                        await wait(120);
                        document.querySelectorAll(".cdk-overlay-backdrop").forEach(b => { if (isVis(b)) { try { b.click(); } catch (e) {} } });
                    } catch (e) {}
                };
                const scope = document.querySelector("input-area-v2, .input-area, form") || document;
                const addBtn = Array.from(scope.querySelectorAll("button")).filter(isVis).find(b => {
                    const aria = (b.getAttribute("aria-label") || "").toLowerCase();
                    const icEl = b.querySelector("mat-icon");
                    const ic = (icEl && (icEl.getAttribute("fonticon") || icEl.getAttribute("data-mat-icon-name") || icEl.textContent || "")).trim().toLowerCase();
                    return aria.includes("업로드 및 도구") || aria.includes("파일 추가") || aria.includes("upload") || aria.includes("add files") || ic === "plus" || ic === "add" || ic === "add_2";
                });
                if (!addBtn) return {error: "NO_ADD_BTN", notebooks: []};
                addBtn.click();
                await wait(450);

                const findNbMenuItem = () => Array.from(document.querySelectorAll("gem-menu-item, [role='menuitem'], .cdk-overlay-pane button")).filter(isVis).find(el => {
                    const t = ((el.innerText || "") + " " + (el.getAttribute("aria-label") || "")).replace(/\s+/g, " ").trim().toLowerCase();
                    return t === "노트북" || t === "notebooklm" || t === "notebooks" || t.includes("notebooklm") || (t.includes("노트북") && !t.includes("더보기"));
                });
                let nbBtn = findNbMenuItem();
                if (!nbBtn) {
                    const moreBtn = Array.from(document.querySelectorAll("gem-menu-item, [role='menuitem'], .cdk-overlay-pane button")).filter(isVis).find(el => {
                        const t = ((el.innerText || "") + " " + (el.getAttribute("aria-label") || "")).replace(/\s+/g, " ").trim().toLowerCase();
                        return t.includes("업로드 더보기") || t.includes("more upload") || t.includes("more");
                    });
                    if (moreBtn) {
                        moreBtn.click();
                        await wait(500);
                        nbBtn = findNbMenuItem();
                    }
                }
                if (!nbBtn) {
                    await closeOverlays();
                    return {error: "NO_NB_MENU", notebooks: []};
                }
                nbBtn.click();
                for (let i = 0; i < 32; i++) {
                    await wait(150);
                    if (document.querySelector("[data-test-id='notebook-item-title']")) break;
                }
                await wait(150);
                const opts = Array.from(document.querySelectorAll("mat-list-option")).filter(isVis);
                const notebooks = [];
                const seen = new Set();
                for (const opt of opts) {
                    const tEl = opt.querySelector("[data-test-id='notebook-item-title'], .notebook-item-title");
                    const mEl = opt.querySelector(".notebook-item-metadata");
                    const title = ((tEl && tEl.innerText) || "").replace(/\s+/g, " ").trim();
                    const meta = ((mEl && mEl.innerText) || "").replace(/\s+/g, " ").trim();
                    if (title && !seen.has(title)) {
                        seen.add(title);
                        notebooks.push({title, meta});
                    }
                }
                await closeOverlays();
                return {error: "", notebooks};
            })()
            """
            try:
                res = cdp.evaluate(list_js, timeout=18.0) or {}
                nbs = res.get("notebooks") if isinstance(res, dict) else []
                out: list[dict[str, str]] = []
                for it in nbs or []:
                    if isinstance(it, dict) and str(it.get("title") or "").strip():
                        out.append({
                            "title": str(it.get("title") or "").strip(),
                            "meta": str(it.get("meta") or "").strip(),
                        })
                return out
            except Exception as exc:
                self._log(f"⚠️ [NotebookLM 목록 조회 실패] {exc}")
                return []

    def _attach_notebook_via_cdp(
        self,
        cdp: LocalCDPClient,
        notebook_name: str,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Attach a named NotebookLM / Gemini Notebook to the active Gemini Web composer via CDP."""
        clean_nb = str(notebook_name or "").strip()
        if not clean_nb:
            return False, "EMPTY_NAME"
        if self._is_aborted(cancel_event):
            return False, "CANCELLED"
        attach_nb_js = f"""
        (async () => {{
            const allowedHosts = {_js_literal(list(_ALLOWED_GEMINI_WEB_HOSTS))};
            if ((location.protocol || "").toLowerCase() !== "https:" || !allowedHosts.includes((location.hostname || "").toLowerCase())) {{
                return "UNTRUSTED_ORIGIN";
            }}
            const targetName = {_js_literal(clean_nb)};
            const targetLow = targetName.toLowerCase();
            const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const wait = (ms) => new Promise(r => setTimeout(r, ms));
            const closeOverlays = async () => {{
                try {{
                    const cancelBtn = document.querySelector(".notebooks-dialog button[data-test-id='cancel-button'], mat-dialog-container button[data-test-id='cancel-button']");
                    if (isVis(cancelBtn)) {{ cancelBtn.click(); await wait(140); }}
                }} catch (e) {{}}
                try {{
                    document.dispatchEvent(new KeyboardEvent("keydown", {{ key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true }}));
                    await wait(100);
                    document.querySelectorAll(".cdk-overlay-backdrop").forEach(b => {{ if (isVis(b)) {{ try {{ b.click(); }} catch (e) {{}} }} }});
                }} catch (e) {{}}
            }};
            const hasAttachedChip = () => {{
                try {{
                    const scope = document.querySelector("input-area-v2, .input-area, form") || document;
                    const chips = Array.from(scope.querySelectorAll("uploader-file-preview, mat-basic-chip, [class*='file-preview']")).filter(isVis);
                    return chips.some(c => (c.innerText || "").replace(/\\s+/g, " ").trim().toLowerCase().includes(targetLow));
                }} catch (e) {{
                    return false;
                }}
            }};
            if (hasAttachedChip()) return "ALREADY_ATTACHED";

            const scope = document.querySelector("input-area-v2, .input-area, form") || document;
            const addBtn = Array.from(scope.querySelectorAll("button")).filter(isVis).find(b => {{
                const aria = (b.getAttribute("aria-label") || "").toLowerCase();
                const icEl = b.querySelector("mat-icon");
                const ic = (icEl && (icEl.getAttribute("fonticon") || icEl.getAttribute("data-mat-icon-name") || icEl.textContent || "")).trim().toLowerCase();
                return aria.includes("업로드 및 도구") || aria.includes("파일 추가") || aria.includes("upload") || aria.includes("add files") || ic === "plus" || ic === "add" || ic === "add_2";
            }});
            if (!addBtn) return "NO_ADD_BTN";
            addBtn.click();
            await wait(450);

            const findNbMenuItem = () => Array.from(document.querySelectorAll("gem-menu-item, [role='menuitem'], .cdk-overlay-pane button")).filter(isVis).find(el => {{
                const t = ((el.innerText || "") + " " + (el.getAttribute("aria-label") || "")).replace(/\\s+/g, " ").trim().toLowerCase();
                return t === "노트북" || t === "notebooklm" || t === "notebooks" || t.includes("notebooklm") || (t.includes("노트북") && !t.includes("더보기"));
            }});
            let nbBtn = findNbMenuItem();
            if (!nbBtn) {{
                const moreBtn = Array.from(document.querySelectorAll("gem-menu-item, [role='menuitem'], .cdk-overlay-pane button")).filter(isVis).find(el => {{
                    const t = ((el.innerText || "") + " " + (el.getAttribute("aria-label") || "")).replace(/\\s+/g, " ").trim().toLowerCase();
                    return t.includes("업로드 더보기") || t.includes("more upload") || t.includes("more");
                }});
                if (moreBtn) {{
                    moreBtn.click();
                    await wait(500);
                    nbBtn = findNbMenuItem();
                }}
            }}
            if (!nbBtn) {{
                await closeOverlays();
                return "NO_NB_MENU";
            }}
            nbBtn.click();
            for (let i = 0; i < 35; i++) {{
                await wait(150);
                if (document.querySelector("[data-test-id='notebook-item-title']")) break;
            }}
            await wait(120);
            const opts = Array.from(document.querySelectorAll("mat-list-option")).filter(isVis);
            const getTitle = (o) => {{
                const tEl = o.querySelector("[data-test-id='notebook-item-title'], .notebook-item-title");
                return ((tEl && tEl.innerText) || "").replace(/\\s+/g, " ").trim();
            }};
            let targetOpt = opts.find(o => getTitle(o) === targetName);
            if (!targetOpt) targetOpt = opts.find(o => getTitle(o).toLowerCase() === targetLow);
            if (!targetOpt) targetOpt = opts.find(o => getTitle(o).toLowerCase().includes(targetLow));
            if (!targetOpt) {{
                await closeOverlays();
                return "NOTEBOOK_NOT_FOUND";
            }}
            targetOpt.click();
            await wait(280);
            let confirmBtn = null;
            for (let i = 0; i < 12; i++) {{
                confirmBtn = document.querySelector("button[data-test-id='add-button']");
                if (confirmBtn && isVis(confirmBtn) && !confirmBtn.disabled && confirmBtn.getAttribute("aria-disabled") !== "true") break;
                await wait(100);
            }}
            if (!confirmBtn || confirmBtn.disabled) {{
                await closeOverlays();
                return "CONFIRM_DISABLED";
            }}
            confirmBtn.click();
            for (let i = 0; i < 25; i++) {{
                await wait(120);
                if (hasAttachedChip()) return "ATTACHED";
            }}
            return "NO_CHIP_AFTER_CONFIRM";
        }})()
        """
        try:
            res = str(cdp.evaluate(attach_nb_js, timeout=20.0) or "")
        except Exception as exc:
            reason = f"CDP_ERR:{type(exc).__name__}"
            self._log(f"⚠️ [NotebookLM 연결 실패] '{clean_nb}' ({reason}) — 노트북 없이 대화를 계속합니다.")
            return False, reason
        if res in ("ATTACHED", "ALREADY_ATTACHED"):
            self._log(f"📓 [NotebookLM 연결 완료] '{clean_nb}' 노트북이 이번 제미니 대화방에 통합 지식 베이스로 연결되었습니다.")
            return True, res
        self._log(f"⚠️ [NotebookLM 연결 미확인] '{clean_nb}' ({res or 'UNKNOWN'}) — 일반 대화로 진행합니다.")
        return False, res or "UNKNOWN"

    def _run_cdp_prompt(
        self,
        cdp: LocalCDPClient,
        selectors: dict[str, Any],
        text: str,
        timeout_sec: float = 95.0,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[str], None] | None = None,
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        notebook_name: str = "",
        notebook_active_in_thread: bool = False,
        settle_idle_ms: int = 650,
        min_stable_polls: int = 2,
        raise_on_partial_timeout: bool = False,
        thinking_level: str = "",
        early_end_sentinel: dict[str, Any] | None = None,
        check_main_abort: bool = True,
    ) -> str:
        """Install MutationObserver, insert prompt safely, submit, and poll with fail-fast diagnostics."""
        input_sels = selectors.get("input_selectors", [])
        send_sels = selectors.get("send_button_selectors", [])
        stop_sels = selectors.get("stop_button_selectors", [])
        resp_sels = selectors.get("response_selectors", [])
        allowed_web_hosts = list(_ALLOWED_PROVIDER_WEB_HOSTS.get(self.provider, _ALLOWED_GEMINI_WEB_HOSTS))
        login_hosts = [
            h
            for h in _ALLOWED_PROVIDER_LOGIN_HOSTS.get(self.provider, _ALLOWED_GEMINI_LOGIN_HOSTS)
            if h not in allowed_web_hosts and h != "challenges.cloudflare.com"
        ]
        is_claude = self.provider == "claude"
        is_chatgpt = self.provider == "chatgpt"
        is_gemini = not (is_claude or is_chatgpt)
        is_main_cdp = cdp is self._cdp
        eff_check_main_abort = bool(check_main_abort)
        prov_kr = self._provider_name_kr()
        eff_think_lvl = str(thinking_level or "").strip().lower()
        include_full_text_in_poll = on_progress is not None
        sentinel_start_re = str((early_end_sentinel or {}).get("start_re") or "")
        sentinel_end_re = str((early_end_sentinel or {}).get("end_re") or "")
        sentinel_min_chars = max(0, int((early_end_sentinel or {}).get("min_chars") or 0))

        def _is_prompt_aborted() -> bool:
            return self._is_aborted(cancel_event, check_main_abort=eff_check_main_abort) or (
                (not eff_check_main_abort) and self._bg_shutdown_event.is_set()
            )

        if _is_prompt_aborted():
            return ""

        def _enter_clean_midcall_auth_gate() -> None:
            if cdp is self._cdp:
                try:
                    self._launch_clean_login_window(
                        target_url=validate_provider_url(selectors.get("url"), provider=self.provider)
                    )
                except Exception:
                    self.login_mode_active = True

        def _raise_for_dom_gate(fallback_msg: str, is_timeout: bool = False) -> None:
            dom_st = ""
            try:
                dom_st = self._check_dom_login_state(cdp, selectors)
            except Exception:
                dom_st = ""
            if dom_st == "CHALLENGE_REQUIRED":
                _enter_clean_midcall_auth_gate()
                raise RuntimeError(
                    _scrub_secrets(
                        f"[CHALLENGE_REQUIRED] {prov_kr} 보안 확인(Cloudflare)이 필요합니다. 브라우저 창에서 확인을 완료해 주세요."
                    )
                )
            if dom_st == "LOGIN_REQUIRED":
                _enter_clean_midcall_auth_gate()
                raise RuntimeError(
                    _scrub_secrets(
                        f"[LOGIN_REQUIRED] {prov_kr} 로그인이 필요하거나 세션이 만료되었습니다. 브라우저 창에서 로그인을 완료해 주세요."
                    )
                )
            if is_timeout:
                raise TimeoutError(_scrub_secrets(fallback_msg))
            raise RuntimeError(_scrub_secrets(fallback_msg))

        setup_js = f"""
        (async () => {{
            const allowedHosts = {_js_literal(allowed_web_hosts)};
            if ((location.protocol || "").toLowerCase() !== "https:" || !allowedHosts.includes((location.hostname || "").toLowerCase())) {{
                return "UNTRUSTED_ORIGIN";
            }}
            const respSels = {_js_literal(resp_sels)};
            const stopSels = {_js_literal(stop_sels)};
            const inputSels = {_js_literal(input_sels)};
            const isClaude = {_js_literal(is_claude)};
            const isChatGpt = {_js_literal(is_chatgpt)};
            const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const wait = (ms) => new Promise(r => setTimeout(r, ms));
            const stripChromeSel = "button, details, summary, nav, header, footer, style, script, mat-icon, annotation, .katex-mathml, .cdk-visually-hidden, [hidden], [aria-hidden='true']:not(.katex-html), .sr-only, h4[data-conversation-role], [data-testid*='copy'], [data-testid*='thought'], [data-testid*='reasoning'], [data-test-id*='thought'], [data-test-id*='reasoning'], [data-testid*='action-bar'], [data-testid*='artifact'], [data-testid*='suggestion'], [data-testid*='follow-up'], .code-block-header, [class*='code-header'], [class*='CodeHeader'], model-thoughts, thoughts-container, thinking-overlay, .thoughts-wrapper, .thoughts-content, .thoughts-header, .thought-container, .thoughts-panel, .thought-block, elicitations, .elicitations-container, message-actions, response-footer, .response-footer, related-prompts, suggested-prompts, follow-up-suggestions, [class*='follow-up-suggestion'], [class*='suggested-prompt'], source-footnote, sources-carousel, sources-carousel-inline, inline-source-chip, response-citations, [data-test-id*='citation'], [data-test-id*='source-chip'], [class*='citation-chip'], [class*='source-chip'], [class*='sources-container'], sup.citation";
            const extractCleanText = (rootEl) => {{
                if (!rootEl) return "";
                try {{
                    if (!rootEl.querySelector || !rootEl.querySelector(stripChromeSel)) {{
                        return (rootEl.innerText || "").trim();
                    }}
                    const clone = rootEl.cloneNode(true);
                    clone.querySelectorAll(stripChromeSel).forEach(n => n.remove());
                    clone.querySelectorAll("br").forEach(br => br.replaceWith(document.createTextNode("\\n")));
                    clone.querySelectorAll("p, li, pre, blockquote, h1, h2, h3, h4, h5, h6, tr").forEach(blk => {{
                        blk.appendChild(document.createTextNode("\\n"));
                    }});
                    return (clone.textContent || "").replace(/[ \\t]+\\n/g, "\\n").replace(/\\n{{3,}}/g, "\\n\\n").trim();
                }} catch (e) {{
                    return (rootEl.innerText || "").trim();
                }}
            }};
            const getResponses = () => {{
                if (isChatGpt) {{
                    const turnSels = [
                        "[data-content-search-unit-key$=':assistant']",
                        "[data-chatgpt-search-unit-key$=':assistant']",
                        "[data-message-author-role='assistant']",
                        "[data-message-role='assistant']",
                        "article[data-turn='assistant']",
                        "[data-markdown-text-style='assistant-message']",
                        "[data-response-body]",
                        "[data-dil-response]"
                    ];
                    for (const ts of turnSels) {{
                        try {{
                            let tNodes = Array.from(document.querySelectorAll(ts));
                            if (tNodes.length > 1) {{
                                tNodes = tNodes.filter(el => !(el.parentElement && el.parentElement.closest(ts)));
                            }}
                            if (tNodes.length > 0) return tNodes;
                        }} catch (e) {{}}
                    }}
                }}
                if (!isClaude && !isChatGpt) {{
                    try {{
                        let mNodes = Array.from(document.querySelectorAll("model-response"));
                        if (mNodes.length > 1) {{
                            mNodes = mNodes.filter(el => !(el.parentElement && el.parentElement.closest("model-response")));
                        }}
                        if (mNodes.length > 0) return mNodes;
                    }} catch (e) {{}}
                }}
                for (const s of respSels) {{
                    try {{
                        let nodes = Array.from(document.querySelectorAll(s));
                        if ((isClaude || isChatGpt) && nodes.length > 1) {{
                            // Keep one outer root per assistant turn so nested elements never double-count
                            nodes = nodes.filter(el => !(el.parentElement && el.parentElement.closest(s)));
                        }}
                        if (nodes.length > 0) return nodes;
                    }} catch (e) {{}}
                }}
                return [];
            }};
            const isClaudeThinkingNode = (el, root) => {{
                let cur = el;
                while (cur && cur !== root) {{
                    const tag = (cur.tagName || "").toLowerCase();
                    if (tag === "details" || tag === "summary" || tag === "button" || tag === "nav" || tag === "header" || tag === "footer") {{
                        return true;
                    }}
                    const tid = ((cur.getAttribute && (cur.getAttribute("data-testid") || cur.getAttribute("data-test-id"))) || "").toLowerCase();
                    if (tid.includes("thinking") || tid.includes("reasoning") || tid.includes("thought") || tid.includes("action-bar") || tid.includes("artifact")) {{
                        return true;
                    }}
                    const cls = (typeof cur.className === "string" ? cur.className : "").toLowerCase();
                    if (cls.includes("thinking") || cls.includes("thought") || cls.includes("reasoning")) {{
                        return true;
                    }}
                    const aria = ((cur.getAttribute && cur.getAttribute("aria-label")) || "").toLowerCase();
                    if (aria.includes("thinking") || aria.includes("thought") || aria.includes("생각")) {{
                        return true;
                    }}
                    try {{
                        const cs = window.getComputedStyle(cur);
                        if (cs) {{
                            if (cs.display === "none" || cs.visibility === "hidden" || cs.opacity === "0") return true;
                            if (cs.maxHeight === "0px" || cs.height === "0px" || cs.gridTemplateRows === "0px") return true;
                        }}
                    }} catch (e) {{}}
                    const inAnswerRow = !!(cur.closest && cur.closest(".row-start-2"));
                    const prev = cur.previousElementSibling;
                    if (prev && !inAnswerRow) {{
                        const prevIsDirectToggle = !!(prev.matches && prev.matches("button[aria-expanded]"));
                        const prevToggleBtn = prevIsDirectToggle
                            ? prev
                            : (prev.querySelector ? prev.querySelector("button[aria-expanded]") : null);
                        if (prevToggleBtn) {{
                            const prevHasBodyContent = !prevIsDirectToggle && !!(
                                prev.querySelector && prev.querySelector(".standard-markdown, .progressive-markdown, .font-claude-response-body, .prose, p")
                            );
                            const isExpanded = prevToggleBtn.getAttribute("aria-expanded") === "true";
                            const curCollapsedAttr = (
                                cur.getAttribute("aria-hidden") === "true" ||
                                /grid-rows-\\[0fr\\]/.test(typeof cur.className === "string" ? cur.className : "")
                            );
                            if (!prevHasBodyContent && (prevIsDirectToggle || isExpanded || curCollapsedAttr)) {{
                                return true;
                            }}
                        }}
                    }}
                    if (cur.classList && cur.classList.contains("row-start-1") && root.querySelector(".row-start-2")) {{
                        if (cur.querySelector("button[aria-expanded]") || /thought|thinking|생각|사고/i.test((cur.innerText || "").slice(0, 80))) {{
                            return true;
                        }}
                    }}
                    cur = cur.parentElement;
                }}
                return false;
            }};
            const extractClaudeText = (turnEl) => {{
                if (!turnEl) return "";
                const mdSel = ".standard-markdown, .progressive-markdown, .font-claude-response-body, .prose";
                const rawBlocks = Array.from(turnEl.querySelectorAll(mdSel));
                const cleanBlocks = rawBlocks.filter(b => {{
                    if (b.parentElement && b.parentElement.closest(mdSel) && b.parentElement.closest(mdSel) !== turnEl) {{
                        // Avoid duplicating text from nested markdown wrappers
                        const outer = b.parentElement.closest(mdSel);
                        if (outer && turnEl.contains(outer)) return false;
                    }}
                    return !isClaudeThinkingNode(b, turnEl);
                }});
                if (cleanBlocks.length > 0) {{
                    return cleanBlocks
                        .map(b => extractCleanText(b))
                        .filter(Boolean)
                        .join("\\n")
                        .trim();
                }}
                // If only a thinking accordion has mounted so far, wait cleanly instead of leaking thinking text!
                if (turnEl.querySelector("button[aria-expanded], [data-testid*='thinking'], [data-testid*='reasoning'], details")) {{
                    return "";
                }}
                const leafBlocks = Array.from(turnEl.querySelectorAll("p, li, blockquote, pre"))
                    .filter(el => !isClaudeThinkingNode(el, turnEl));
                if (leafBlocks.length > 0) {{
                    return leafBlocks.map(el => extractCleanText(el)).filter(Boolean).join("\\n").trim();
                }}
                return "";
            }};
            const extractChatGptText = (el) => {{
                if (!el) return "";
                const mdSel = "[data-markdown-text-style='assistant-message'], [data-dil-response], .markdown, [data-assistant-markdown], [data-assistant-markdown-root], .prose";
                if (el.matches && el.matches(mdSel)) {{
                    return extractCleanText(el);
                }}
                const mdNodes = Array.from(el.querySelectorAll(mdSel)).filter(n => {{
                    if (n.closest("details, [data-testid*='thought'], [data-testid*='reasoning']")) return false;
                    const outer = n.parentElement && n.parentElement.closest(mdSel);
                    if (outer && el.contains(outer)) return false;
                    return true;
                }});
                if (mdNodes.length > 0) {{
                    return mdNodes.map(n => extractCleanText(n)).filter(Boolean).join("\\n").trim();
                }}
                // Classic reasoning turn before .markdown mounts: never scrape "Thought for..." / "생각 중..." chrome!
                const raw = extractCleanText(el);
                if (!raw || /^(?:Thought for [^\\n]{{1,60}}|Thinking\\.{{0,3}}|생각\\s*중\\.{{0,3}}|\\d+\\s*초\\s*동안\\s*생각함?|ChatGPT\\s*(?:답변|의\\s*말)\\s*:?)$/i.test(raw)) {{
                    return "";
                }}
                return raw;
            }};
            const thoughtWrapSel = "model-thoughts, thoughts-container, thinking-overlay, [data-test-id*='thought'], [data-test-id*='reasoning'], [data-testid*='thought'], [data-testid*='reasoning'], .thoughts-wrapper, .thoughts-content, .thoughts-header, .thought-container, .thoughts-panel, .thought-block";
            const extractGeminiText = (node) => {{
                if (!node) return "";
                try {{
                    if (node.closest && node.closest(thoughtWrapSel)) return "";
                    const mdSel = "message-content .markdown, .model-response-text .markdown, .markdown";
                    const mdNodes = Array.from(node.querySelectorAll(mdSel)).filter(n => {{
                        if (n.closest && n.closest(thoughtWrapSel)) return false;
                        const outer = n.parentElement && n.parentElement.closest(mdSel);
                        if (outer && node.contains(outer)) return false;
                        return true;
                    }});
                    if (mdNodes.length > 0) {{
                        const rawMd = mdNodes.map(n => extractCleanText(n)).filter(Boolean).join("\\n").trim();
                        return rawMd
                            .split("\\n")
                            .filter(ln => !/^[^\\n]{{1,220}}\\.(?:pdf|md|txt|docx)$/i.test(ln.trim()))
                            .join("\\n")
                            .replace(/\\s+\\./g, ".")
                            .trim();
                    }}
                    const msgBody = node.querySelectorAll
                        ? Array.from(node.querySelectorAll("message-content, .model-response-text")).find(
                              el => !(el.closest && el.closest(thoughtWrapSel))
                          )
                        : null;
                    if (msgBody) {{
                        const bodyTxt = extractCleanText(msgBody);
                        if (bodyTxt) return bodyTxt;
                        if ((node.tagName || "").toUpperCase() === "MODEL-RESPONSE") return "";
                    }} else if ((node.tagName || "").toUpperCase() === "MODEL-RESPONSE") {{
                        return "";
                    }}
                    // While XHigh/High reasoning is thinking before answer markdown mounts, NEVER leak thought text!
                    if (node.querySelector && node.querySelector(thoughtWrapSel)) {{
                        return "";
                    }}
                }} catch (e) {{}}
                return extractCleanText(node);
            }};
            const getThoughtLen = (node) => {{
                if (!node) return 0;
                try {{
                    const scope = (node.closest && node.closest("model-response")) || node;
                    if (!scope || !scope.querySelectorAll) return 0;
                    let n = 0;
                    scope.querySelectorAll(thoughtWrapSel).forEach(el => {{
                        if (el.querySelector && el.querySelector("message-content, .markdown-main-panel")) return;
                        n += ((el.textContent || "").length);
                    }});
                    return n;
                }} catch (e) {{
                    return 0;
                }}
            }};
            const extractResponseText = (node) => {{
                if (!node) return "";
                if (isClaude) return extractClaudeText(node);
                if (isChatGpt) return extractChatGptText(node);
                return extractGeminiText(node);
            }};
            const getUserMsgCount = () => {{
                try {{
                    if (isClaude) return document.querySelectorAll("[data-testid='user-message']").length;
                    if (isChatGpt) {{
                        for (const us of [
                            "[data-user-message-bubble='true']",
                            "[data-content-search-unit-key$=':user']",
                            "[data-chatgpt-search-unit-key$=':user']",
                            "[data-message-author-role='user'], [data-message-role='user']"
                        ]) {{
                            const cnt = document.querySelectorAll(us).length;
                            if (cnt > 0) return cnt;
                        }}
                        return 0;
                    }}
                    return document.querySelectorAll("user-query").length;
                }} catch (e) {{
                    return 0;
                }}
            }};
            const isGenerating = () => {{
                if (isClaude) {{
                    try {{
                        const sEls = Array.from(document.querySelectorAll("[data-is-streaming='true']"));
                        if (sEls.some(isVisible)) return true;
                    }} catch (e) {{}}
                }} else if (isChatGpt) {{
                    try {{
                        const sEls = Array.from(document.querySelectorAll(
                            "[data-talvt-turn-state='in_progress'], [data-markdown-text-style='assistant-message'][data-markdown-animated], [data-message-role='assistant'][data-message-streaming]:not([data-message-streaming='false'])"
                        ));
                        if (sEls.some(isVisible)) return true;
                    }} catch (e) {{}}
                }} else {{
                    try {{
                        const gEls = Array.from(document.querySelectorAll(
                            "button[aria-label*='대답 생성 중지'], button[aria-label*='대답 중지'], button[aria-label*='응답 중지'], button[aria-label*='생성 중지'], button[aria-label*='생성 중단'], button[aria-label*='Stop response'], button[aria-label*='Stop generating'], button.stop, .stop-icon, mat-icon[fonticon='stop'], mat-icon[data-mat-icon-name='stop'], model-response [aria-busy='true'], model-response .response-streaming, model-response mat-progress-bar, model-response mat-spinner, bard-avatar[class*='thinking'], .avatar-spinner"
                        ));
                        if (gEls.some(isVisible)) return true;
                    }} catch (e) {{}}
                }}
                for (const s of stopSels) {{
                    try {{
                        if (isVisible(document.querySelector(s))) return true;
                    }} catch (e) {{}}
                }}
                return false;
            }};

            if (isGenerating()) {{
                const clickStopNow = () => {{
                    for (const s of stopSels) {{
                        try {{
                            const sb = document.querySelector(s);
                            if (isVisible(sb)) {{
                                try {{ sb.click(); }} catch (e) {{}}
                                return true;
                            }}
                        }} catch (e) {{}}
                    }}
                    return false;
                }};
                clickStopNow();
                for (let i = 0; i < 38 && isGenerating(); i++) {{
                    if (i === 12 || i === 24) clickStopNow();
                    await wait(80);
                }}
                await wait(140);
            }}

            // Clear stale leftover file/image previews in Gemini composer from a previously aborted turn
            if (!isClaude && !isChatGpt) {{
                try {{
                    const rmBtns = Array.from(document.querySelectorAll(
                        "uploader-file-preview button, [class*='file-preview'] button, [class*='image-preview'] button, button[aria-label*='첨부파일 삭제'], button[aria-label*='Remove']"
                    )).filter(isVisible);
                    if (rmBtns.length > 0) {{
                        for (const rb of rmBtns) {{
                            try {{ rb.click(); }} catch (e) {{}}
                        }}
                        await wait(120);
                    }}
                }} catch (e) {{}}
            }}

            if (window.__vcObserver) {{
                try {{ window.__vcObserver.disconnect(); }} catch (e) {{}}
            }}
            if (window.__vcMutTimer) {{
                try {{ clearTimeout(window.__vcMutTimer); }} catch (e) {{}}
                window.__vcMutTimer = 0;
            }}
            const baseNodes = getResponses();
            const baseCount = baseNodes.length;
            const baseLastText = baseCount > 0 ? extractResponseText(baseNodes[baseCount - 1]) : "";
            const baseThoughtLen = baseCount > 0 ? getThoughtLen(baseNodes[baseCount - 1]) : 0;
            const baseUserMsgCount = getUserMsgCount();

            window.__vcStream = {{
                baseCount,
                baseLastText,
                baseUserMsgCount,
                started: false,
                generating: false,
                wasGenerating: false,
                text: "",
                textMutSeq: 0,
                thoughtLen: baseThoughtLen,
                newTurnMounted: false,
                lastThoughtMutAt: 0,
                lastMutAt: Date.now()
            }};
            window.__vcPollTick = 0;

            const refresh = () => {{
                const nodes = getResponses();
                const gen = isGenerating();
                const st = window.__vcStream;
                if (st.wasGenerating && !gen) {{
                    st.lastMutAt = Date.now();
                }}
                st.wasGenerating = gen;
                st.generating = gen;
                if (nodes.length > st.baseCount) {{
                    st.started = true;
                    if (!st.newTurnMounted) {{
                        st.newTurnMounted = true;
                        st.thoughtLen = 0;
                    }}
                    const latest = nodes[nodes.length - 1];
                    const tLen = getThoughtLen(latest);
                    if (tLen !== st.thoughtLen) {{
                        if (tLen > 0) {{
                            st.lastThoughtMutAt = Date.now();
                        }}
                        st.thoughtLen = tLen;
                    }}
                    const txt = extractResponseText(latest);
                    if (txt && txt !== st.text) {{
                        st.text = txt;
                        st.textMutSeq = (st.textMutSeq || 0) + 1;
                        st.lastMutAt = Date.now();
                    }}
                }} else if (nodes.length === st.baseCount && st.baseCount > 0) {{
                    const latest = nodes[nodes.length - 1];
                    const tLen = getThoughtLen(latest);
                    if (tLen !== st.thoughtLen) {{
                        if (tLen > 0) {{
                            st.lastThoughtMutAt = Date.now();
                        }}
                        st.thoughtLen = tLen;
                    }}
                    const cur = extractResponseText(latest);
                    if (cur && cur !== st.baseLastText.trim()) {{
                        st.started = true;
                        if (cur !== st.text) {{
                            st.text = cur;
                            st.textMutSeq = (st.textMutSeq || 0) + 1;
                            st.lastMutAt = Date.now();
                        }}
                    }}
                }}
                if (gen) {{
                    st.started = true;
                }}
            }};

            window.__vcRefresh = refresh;
            window.__vcReanchorBase = () => {{
                const bNodes = getResponses();
                const bCnt = bNodes.length;
                const st = window.__vcStream;
                if (!st) return;
                st.baseCount = bCnt;
                st.baseLastText = bCnt > 0 ? extractResponseText(bNodes[bCnt - 1]) : "";
                st.baseUserMsgCount = getUserMsgCount();
                st.started = false;
                st.generating = false;
                st.wasGenerating = false;
                st.newTurnMounted = false;
                st.text = "";
                st.textMutSeq = 0;
                st.thoughtLen = bCnt > 0 ? getThoughtLen(bNodes[bCnt - 1]) : 0;
                st.lastThoughtMutAt = 0;
                st.lastMutAt = Date.now();
            }};
            window.__vcStartObserver = () => {{
                if (window.__vcObserver) {{
                    try {{ window.__vcObserver.disconnect(); }} catch (e) {{}}
                }}
                window.__vcObserver = new MutationObserver(() => {{
                    if (!window.__vcMutTimer) {{
                        window.__vcMutTimer = setTimeout(() => {{
                            window.__vcMutTimer = 0;
                            try {{ refresh(); }} catch (e) {{}}
                        }}, 120);
                    }}
                }});
                window.__vcObserver.observe(document.body, {{
                    childList: true,
                    subtree: true,
                    characterData: true,
                    attributes: true,
                    attributeFilter: [
                        "data-is-streaming",
                        "aria-label",
                        "disabled",
                        "data-message-streaming",
                        "data-stop-generating",
                        "data-talvt-turn-state",
                        "data-markdown-animated"
                    ]
                }});
            }};

            // Safely dismiss stale CDK overlay backdrops or benign modal dialogs before focusing input
            try {{
                const backdrops = Array.from(document.querySelectorAll(".cdk-overlay-backdrop")).filter(isVisible);
                if (backdrops.length > 0) {{
                    document.dispatchEvent(new KeyboardEvent("keydown", {{ key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true, cancelable: true }}));
                    for (const bd of backdrops) {{
                        try {{ bd.click(); }} catch (e) {{}}
                    }}
                    await wait(120);
                }}
            }} catch (e) {{}}
            try {{
                const benignCloseRe = /닫기|Close|나중에|Not now|No thanks|건너뛰기|Skip|괜찮습니다/i;
                const dialogs = Array.from(document.querySelectorAll("[role='dialog'], mat-dialog-container")).filter(isVisible);
                for (const dlg of dialogs) {{
                    const btns = Array.from(dlg.querySelectorAll("button, [role='button']")).filter(isVisible);
                    const closeBtn = btns.find(b => {{
                        const lbl = ((b.innerText || "") + " " + (b.getAttribute("aria-label") || "")).replace(/\\s+/g, " ").trim();
                        return benignCloseRe.test(lbl);
                    }});
                    if (closeBtn) {{
                        try {{ closeBtn.click(); }} catch (e) {{}}
                        await wait(120);
                    }}
                }}
            }} catch (e) {{}}

            let inputEl = null;
            for (const s of inputSels) {{
                try {{
                    const el = document.querySelector(s);
                    if (isVisible(el)) {{ inputEl = el; break; }}
                }} catch (e) {{}}
            }}
            if (!inputEl) return "NO_INPUT";
            const isProseMirror = !!(
                (isClaude || isChatGpt) &&
                inputEl.tagName !== "TEXTAREA" &&
                inputEl.tagName !== "INPUT" &&
                (
                    inputEl.classList.contains("ProseMirror") ||
                    inputEl.getAttribute("data-testid") === "chat-input" ||
                    inputEl.id === "prompt-textarea" ||
                    inputEl.hasAttribute("data-composer-markdown") ||
                    inputEl.getAttribute("contenteditable") === "true"
                )
            );
            inputEl.focus();
            if (inputEl.tagName === "TEXTAREA" || inputEl.tagName === "INPUT") {{
                if (inputEl.value) {{
                    inputEl.value = "";
                    inputEl.dispatchEvent(new Event("input", {{ bubbles: true }}));
                }}
            }} else if (isProseMirror) {{
                const curTxt = (inputEl.innerText || "").replace(/\\u200b/g, "").trim();
                if (curTxt.length > 0) {{
                    try {{
                        const sel = window.getSelection();
                        const range = document.createRange();
                        range.selectNodeContents(inputEl);
                        sel.removeAllRanges();
                        sel.addRange(range);
                        document.execCommand("delete", false, null);
                    }} catch (e) {{}}
                }}
                try {{
                    const pEl = inputEl.querySelector("p") || inputEl;
                    try {{ pEl.click(); }} catch (e) {{}}
                    inputEl.focus();
                    const sel = window.getSelection();
                    const range = document.createRange();
                    range.selectNodeContents(pEl);
                    range.collapse(false);
                    sel.removeAllRanges();
                    sel.addRange(range);
                }} catch (e) {{}}
            }} else {{
                const sel = window.getSelection();
                const range = document.createRange();
                range.selectNodeContents(inputEl);
                sel.removeAllRanges();
                sel.addRange(range);
                document.execCommand("delete", false, null);
            }}
            return isProseMirror ? "READY_PROSEMIRROR" : "READY";
        }})()
        """
        prep = cdp.evaluate(setup_js, timeout=10.0)
        if prep not in ("READY", "READY_PROSEMIRROR"):
            _raise_for_dom_gate(
                f"{prov_kr} 입력창을 찾지 못했습니다 (selectors.json 확인 필요: {prep})",
                is_timeout=False,
            )

        notebook_attached = False
        clean_req_notebook = str(notebook_name or "").strip()
        if self.provider == "gemini" and clean_req_notebook:
            ok_nb, _nb_reason = self._attach_notebook_via_cdp(
                cdp,
                clean_req_notebook,
                cancel_event=cancel_event,
            )
            notebook_attached = bool(ok_nb)
            if _is_prompt_aborted():
                try:
                    cdp.evaluate(
                        "if (window.__vcObserver) { try { window.__vcObserver.disconnect(); } catch(e) {} }",
                        timeout=2.0,
                    )
                except Exception:
                    pass
                return ""
            if notebook_attached:
                time.sleep(0.15)
                try:
                    cdp.evaluate(
                        f"""(() => {{
                            const inputSels = {_js_literal(input_sels)};
                            const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                            for (const s of inputSels) {{
                                const el = document.querySelector(s);
                                if (isVisible(el)) {{ el.focus(); return "FOCUSED"; }}
                            }}
                            return "NO_INPUT";
                        }})()""",
                        timeout=4.0,
                    )
                except Exception:
                    pass

        image_attached = False
        if self.provider == "gemini" and image_bytes:
            norm_img, norm_mime = _normalize_vision_image(image_bytes, image_mime)
            if norm_img:
                ok_img, _img_reason = self._attach_image_via_cdp(
                    cdp,
                    input_sels,
                    norm_img,
                    image_mime=norm_mime,
                    cancel_event=cancel_event,
                )
                image_attached = bool(ok_img)
                if _is_prompt_aborted():
                    try:
                        cdp.evaluate(
                            "if (window.__vcObserver) { try { window.__vcObserver.disconnect(); } catch(e) {} }",
                            timeout=2.0,
                        )
                    except Exception:
                        pass
                    return ""
                if image_attached:
                    time.sleep(0.15)
                refocus_js = f"""
                (() => {{
                    const inputSels = {_js_literal(input_sels)};
                    const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                    for (const s of inputSels) {{
                        try {{
                            const el = document.querySelector(s);
                            if (isVisible(el)) {{
                                el.focus();
                                try {{
                                    const sel = window.getSelection();
                                    const range = document.createRange();
                                    range.selectNodeContents(el);
                                    range.collapse(false);
                                    sel.removeAllRanges();
                                    sel.addRange(range);
                                }} catch (e) {{}}
                                return "FOCUSED";
                            }}
                        }} catch (e) {{}}
                    }}
                    return "NO_INPUT";
                }})()
                """
                try:
                    cdp.evaluate(refocus_js, timeout=4.0)
                except Exception:
                    pass

        is_prosemirror = prep == "READY_PROSEMIRROR"
        fast_paste_verified = False
        expected_no_ws_len = len(re.sub(r"\s+", "", text or ""))
        if is_gemini and (not is_prosemirror) and len(text) > 1500:
            # Fast atomic ClipboardEvent("paste") for long Gemini prompts (<50ms vs slow Input.insertText!)
            fast_paste_js = f"""
            (async () => {{
                const inputSels = {_js_literal(input_sels)};
                const promptText = {_js_literal(text)};
                const expectedLen = {expected_no_ws_len};
                const minGoodLen = expectedLen <= 0 ? 0 : Math.max(1, Math.floor(expectedLen * 0.7));
                const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                const wait = (ms) => new Promise(r => setTimeout(r, ms));
                const getVal = (el) => (el.tagName === "TEXTAREA" || el.tagName === "INPUT")
                    ? (el.value || "")
                    : (el.innerText || el.textContent || "");
                const noWsLen = (s) => (s || "").replace(/\\s+/g, "").length;
                let inputEl = null;
                for (const s of inputSels) {{
                    try {{
                        const el = document.querySelector(s);
                        if (isVisible(el)) {{ inputEl = el; break; }}
                    }} catch (e) {{}}
                }}
                if (!inputEl) return "NO_INPUT";
                inputEl.focus();
                try {{
                    const dt = new DataTransfer();
                    dt.setData("text/plain", promptText);
                    const ev = new ClipboardEvent("paste", {{ bubbles: true, cancelable: true, clipboardData: dt }});
                    inputEl.dispatchEvent(ev);
                }} catch (e) {{}}
                await wait(40);
                if (expectedLen === 0 || noWsLen(getVal(inputEl)) >= minGoodLen) {{
                    return "PASTED_OK";
                }}
                // Clear any partial paste before falling back so prompts are NEVER duplicated!
                try {{
                    if (inputEl.tagName === "TEXTAREA" || inputEl.tagName === "INPUT") {{
                        inputEl.value = "";
                        inputEl.dispatchEvent(new Event("input", {{ bubbles: true }}));
                    }} else {{
                        const sel = window.getSelection();
                        const range = document.createRange();
                        range.selectNodeContents(inputEl);
                        sel.removeAllRanges();
                        sel.addRange(range);
                        document.execCommand("delete", false, null);
                    }}
                }} catch (e) {{}}
                return "NEED_FALLBACK";
            }})()
            """
            try:
                paste_res = str(cdp.evaluate(fast_paste_js, timeout=8.0) or "")
                if paste_res == "PASTED_OK":
                    fast_paste_verified = True
                    time.sleep(0.05)
                elif paste_res == "NO_INPUT":
                    _raise_for_dom_gate(
                        f"{prov_kr} 입력창을 찾지 못했습니다 (NO_INPUT). 브라우저 창 상태를 확인해 주세요.",
                        is_timeout=False,
                    )
            except RuntimeError:
                raise
            except Exception:
                fast_paste_verified = False

        if not fast_paste_verified:
            if is_prosemirror and ("\n" in text or len(text) > 1400):
                # Insert multi-line / long ProseMirror prompts safely via line chunks + Shift+Enter
                # (prevents ProseMirror newline flattening & avoids Claude >2.5KB [Pasted Text] chip conversion).
                lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
                for idx, ln in enumerate(lines):
                    if idx % 12 == 0 and _is_prompt_aborted():
                        return ""
                    if ln:
                        for off in range(0, len(ln), 1200):
                            cdp.call("Input.insertText", {"text": ln[off : off + 1200]}, timeout=10.0)
                    if idx < len(lines) - 1:
                        cdp.call(
                            "Input.dispatchKeyEvent",
                            {
                                "type": "keyDown",
                                "key": "Enter",
                                "code": "Enter",
                                "text": "\r",
                                "unmodifiedText": "\r",
                                "modifiers": 8,
                                "windowsVirtualKeyCode": 13,
                                "nativeVirtualKeyCode": 13,
                            },
                            timeout=5.0,
                        )
                        cdp.call(
                            "Input.dispatchKeyEvent",
                            {
                                "type": "keyUp",
                                "key": "Enter",
                                "code": "Enter",
                                "modifiers": 8,
                                "windowsVirtualKeyCode": 13,
                                "nativeVirtualKeyCode": 13,
                            },
                            timeout=5.0,
                        )
            else:
                cdp.call("Input.insertText", {"text": text}, timeout=12.0)
            time.sleep(0.06)

            verify_insert_js = f"""
            (() => {{
                const inputSels = {_js_literal(input_sels)};
                const promptText = {_js_literal(text)};
                const isClaude = {_js_literal(is_claude)};
                const isChatGpt = {_js_literal(is_chatgpt)};
                const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                let inputEl = null;
                for (const s of inputSels) {{
                    try {{
                        const el = document.querySelector(s);
                        if (isVisible(el)) {{ inputEl = el; break; }}
                    }} catch (e) {{}}
                }}
                if (!inputEl) return "NO_INPUT";
                const getVal = (el) => (el.tagName === "TEXTAREA" || el.tagName === "INPUT")
                    ? (el.value || "")
                    : (el.innerText || el.textContent || "");
                const noWsLen = (s) => (s || "").replace(/\\s+/g, "").length;
                const expectedLen = {expected_no_ws_len};
                const minGoodLen = expectedLen <= 0 ? 0 : Math.max(1, Math.floor(expectedLen * 0.7));
                const hasPastedChip = () => {{
                    if (!isClaude) return false;
                    try {{
                        const scope = inputEl.closest("fieldset, form") || document;
                        const chip = scope.querySelector("[data-testid*='file-thumbnail'], [data-testid*='pasted'], [data-testid*='attachment']");
                        return isVisible(chip);
                    }} catch (e) {{
                        return false;
                    }}
                }};
                if (expectedLen === 0 || noWsLen(getVal(inputEl)) >= minGoodLen || hasPastedChip()) {{
                    return "OK";
                }}
                const isProseMirror = !!(
                    (isClaude || isChatGpt) &&
                    inputEl.tagName !== "TEXTAREA" &&
                    inputEl.tagName !== "INPUT" &&
                    (
                        inputEl.classList.contains("ProseMirror") ||
                        inputEl.getAttribute("data-testid") === "chat-input" ||
                        inputEl.id === "prompt-textarea" ||
                        inputEl.hasAttribute("data-composer-markdown") ||
                        inputEl.getAttribute("contenteditable") === "true"
                    )
                );
                inputEl.focus();
                if (inputEl.tagName === "TEXTAREA" || inputEl.tagName === "INPUT") {{
                    const proto = inputEl.tagName === "TEXTAREA"
                        ? (window.HTMLTextAreaElement && window.HTMLTextAreaElement.prototype)
                        : (window.HTMLInputElement && window.HTMLInputElement.prototype);
                    const desc = proto ? Object.getOwnPropertyDescriptor(proto, "value") : null;
                    if (desc && typeof desc.set === "function") {{
                        desc.set.call(inputEl, promptText);
                    }} else {{
                        inputEl.value = promptText;
                    }}
                    inputEl.dispatchEvent(new Event("input", {{ bubbles: true }}));
                    inputEl.dispatchEvent(new Event("change", {{ bubbles: true }}));
                }} else if (isProseMirror) {{
                    // Clear any partial insertion safely, then place caret inside <p> (NEVER raw textContent =!)
                    if (noWsLen(getVal(inputEl)) > 0) {{
                        try {{
                            const sel = window.getSelection();
                            const range = document.createRange();
                            range.selectNodeContents(inputEl);
                            sel.removeAllRanges();
                            sel.addRange(range);
                            document.execCommand("delete", false, null);
                        }} catch (e) {{}}
                    }}
                    try {{
                        const pEl = inputEl.querySelector("p") || inputEl;
                        try {{ pEl.click(); }} catch (e) {{}}
                        inputEl.focus();
                        const sel = window.getSelection();
                        const range = document.createRange();
                        range.selectNodeContents(pEl);
                        range.collapse(false);
                        sel.removeAllRanges();
                        sel.addRange(range);
                    }} catch (e) {{}}
                    const trySyntheticPaste = () => {{
                        try {{
                            const dt = new DataTransfer();
                            dt.setData("text/plain", promptText);
                            const ev = new ClipboardEvent("paste", {{ bubbles: true, cancelable: true, clipboardData: dt }});
                            inputEl.dispatchEvent(ev);
                        }} catch (e) {{}}
                    }};
                    const tryChunkedExec = () => {{
                        const lines = promptText.replace(/\\r\\n/g, "\\n").replace(/\\r/g, "\\n").split("\\n");
                        for (let i = 0; i < lines.length; i++) {{
                            const ln = lines[i];
                            for (let off = 0; off < ln.length; off += 1200) {{
                                document.execCommand("insertText", false, ln.slice(off, off + 1200));
                            }}
                            if (i < lines.length - 1) {{
                                document.execCommand("insertLineBreak", false, null);
                            }}
                        }}
                    }};
                    if (isChatGpt) {{
                        trySyntheticPaste();
                        if (noWsLen(getVal(inputEl)) < minGoodLen) {{
                            tryChunkedExec();
                        }}
                    }} else {{
                        // Claude: prefer chunked execCommand under attachment threshold before paste fallback
                        tryChunkedExec();
                        if (noWsLen(getVal(inputEl)) < minGoodLen && !hasPastedChip()) {{
                            trySyntheticPaste();
                        }}
                    }}
                }} else {{
                    // Always clear partial text before re-inserting so prompts are NEVER duplicated!
                    try {{
                        const sel = window.getSelection();
                        const range = document.createRange();
                        range.selectNodeContents(inputEl);
                        sel.removeAllRanges();
                        sel.addRange(range);
                        document.execCommand("delete", false, null);
                    }} catch (e) {{}}
                    const inserted = document.execCommand("insertText", false, promptText);
                    if (!inserted && getVal(inputEl).trim().length === 0) {{
                        inputEl.textContent = promptText;
                        inputEl.dispatchEvent(new InputEvent("input", {{ bubbles: true, data: promptText, inputType: "insertText" }}));
                    }}
                }}
                return (noWsLen(getVal(inputEl)) >= minGoodLen || hasPastedChip() || getVal(inputEl).trim().length > 0)
                    ? "FALLBACK_INSERTED"
                    : "EMPTY";
            }})()
            """
            insert_state = ""
            try:
                insert_state = str(cdp.evaluate(verify_insert_js, timeout=8.0) or "")
                if insert_state == "FALLBACK_INSERTED":
                    time.sleep(0.06)
            except Exception:
                pass
            if insert_state in ("EMPTY", "NO_INPUT"):
                _raise_for_dom_gate(
                    f"{prov_kr} 입력창에 텍스트를 입력하지 못했습니다 ({insert_state}). 브라우저 창 상태를 확인해 주세요.",
                    is_timeout=False,
                )

        click_max_attempts = 45 if image_attached else 28
        click_last_attempt = click_max_attempts - 1
        click_timeout = 12.0 if image_attached else 9.0
        click_js = f"""
        (async () => {{
            const sendSels = {_js_literal(send_sels)};
            const inputSels = {_js_literal(input_sels)};
            const isClaude = {_js_literal(is_claude)};
            const isChatGpt = {_js_literal(is_chatgpt)};
            const isVisible = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const wait = (ms) => new Promise(r => setTimeout(r, ms));
            const stopLblRe = /중지|중단|stop|停止/i;
            const isSafeSendBtn = (btn) => {{
                if (!isVisible(btn) || btn.disabled || btn.getAttribute("aria-disabled") === "true") return false;
                if (btn.hasAttribute("data-visually-disabled") || btn.hasAttribute("data-stop-generating")) return false;
                if (btn.classList && btn.classList.contains("stop")) return false;
                const lbl = (btn.getAttribute("aria-label") || "").trim();
                if (lbl && stopLblRe.test(lbl)) return false;
                if (btn.querySelector && btn.querySelector("mat-icon[fonticon='stop'], mat-icon[data-mat-icon-name='stop'], .stop-icon")) return false;
                const tid = (btn.getAttribute("data-testid") || "").toLowerCase();
                if (isChatGpt && (tid === "stop-button" || tid === "composer-speech-button" || btn.hasAttribute("data-composer-voice-start"))) return false;
                if (isClaude) {{
                    const lblLow = lbl.toLowerCase();
                    if (lblLow.includes("feedback") || lblLow.includes("피드백")) return false;
                }}
                return true;
            }};
            if (typeof window.__vcStartObserver === "function") {{
                try {{ window.__vcStartObserver(); }} catch (e) {{}}
            }}
            for (let attempt = 0; attempt < {click_max_attempts}; attempt++) {{
                for (const s of sendSels) {{
                    try {{
                        const btn = document.querySelector(s);
                        if (isSafeSendBtn(btn)) {{
                            btn.click();
                            return "CLICKED";
                        }}
                    }} catch (e) {{}}
                }}
                if (attempt < {click_last_attempt}) await wait(75);
            }}
            for (const s of inputSels) {{
                try {{
                    const el = document.querySelector(s);
                    if (isVisible(el)) {{ el.focus(); break; }}
                }} catch (e) {{}}
            }}
            return "NO_BUTTON";
        }})()
        """

        def _dispatch_enter() -> None:
            cdp.call(
                "Input.dispatchKeyEvent",
                {
                    "type": "keyDown",
                    "key": "Enter",
                    "code": "Enter",
                    "text": "\r",
                    "unmodifiedText": "\r",
                    "windowsVirtualKeyCode": 13,
                    "nativeVirtualKeyCode": 13,
                },
                timeout=5.0,
            )
            cdp.call(
                "Input.dispatchKeyEvent",
                {
                    "type": "keyUp",
                    "key": "Enter",
                    "code": "Enter",
                    "windowsVirtualKeyCode": 13,
                    "nativeVirtualKeyCode": 13,
                },
                timeout=5.0,
            )

        if _is_prompt_aborted():
            return ""
        if is_main_cdp:
            self._last_cdp_submitted = False
        clicked = cdp.evaluate(click_js, timeout=click_timeout)
        if clicked != "CLICKED":
            _dispatch_enter()
        if is_main_cdp:
            self._last_cdp_submitted = True

        start_time = time.monotonic()
        deadline = start_time + float(timeout_sec)
        grace_used = 0.0
        max_grace_sec = 90.0
        if eff_think_lvl in ("xhigh", "high"):
            start_timeout_sec = 45.0
            post_gen_empty_timeout_sec = 35.0
        else:
            start_timeout_sec = min(25.0, max(15.0, float(timeout_sec) * 0.4))
            post_gen_empty_timeout_sec = min(18.0, max(8.0, float(timeout_sec) * 0.25))
        if image_attached:
            # Multimodal PDF/screen turns need extra upload + vision reasoning headroom before first token
            start_timeout_sec = max(start_timeout_sec, 35.0)
            post_gen_empty_timeout_sec = max(post_gen_empty_timeout_sec, 35.0)
        if notebook_attached or notebook_active_in_thread:
            # NotebookLM multi-source tool queries routinely take 20-45s before emitting first token
            start_timeout_sec = max(start_timeout_sec, 55.0)
            post_gen_empty_timeout_sec = max(post_gen_empty_timeout_sec, 55.0)
            deadline = max(deadline, start_time + 135.0)
        post_gen_empty_since: float | None = None
        sentinel_first_seen: float | None = None
        retried_submit = False
        prev_mut_seq = -1
        prev_text_len = -1
        stable_polls = 0
        last_cur_text = ""
        aborted = False
        poll_sleep_sec = 0.045 if include_full_text_in_poll else 0.25
        poll_js = f"""
        (() => {{
            if (typeof window.__vcRefresh === "function") {{
                try {{ window.__vcRefresh(); }} catch (e) {{}}
            }}
            const st = window.__vcStream || {{}};
            const now = Date.now();
            window.__vcPollTick = (window.__vcPollTick || 0) + 1;
            const shouldInspect = (!st.started) || (window.__vcPollTick % 8 === 0);
            let gate = "";
            let providerError = "";
            let submitted = !!(st.started || st.generating);
            let userMsgIncreased = false;
            let inputHasText = false;
            if (shouldInspect) {{
                const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                const host = (location.hostname || "").toLowerCase();
                const pathname = (location.pathname || "").toLowerCase();
                const titleLow = (document.title || "").toLowerCase();
                const loginHosts = {_js_literal(login_hosts)};
                const isClaude = {_js_literal(is_claude)};
                const isChatGpt = {_js_literal(is_chatgpt)};
                if (
                    host === "challenges.cloudflare.com" ||
                    titleLow.includes("just a moment") ||
                    titleLow.includes("attention required") ||
                    titleLow.includes("잠시만 기다려") ||
                    titleLow.includes("잠시만 기다리십시오") ||
                    document.querySelector("#challenge-running, #challenge-stage, #turnstile-wrapper, iframe[src*='challenges.cloudflare.com']")
                ) {{
                    gate = "CHALLENGE_REQUIRED";
                }} else if (
                    loginHosts.includes(host) ||
                    (isChatGpt && (pathname === "/auth" || pathname.startsWith("/auth/") || pathname.startsWith("/login") || isVis(document.querySelector("#mobile-auth-dialog, form[data-logged-out]")))) ||
                    (isClaude && (pathname.startsWith("/login") || pathname.startsWith("/signup") || pathname.startsWith("/oauth")))
                ) {{
                    gate = "LOGIN_REQUIRED";
                }} else if (isClaude || isChatGpt) {{
                    try {{
                        const dlgs = Array.from(document.querySelectorAll("[role='dialog'][aria-modal='true'], [role='alertdialog']")).filter(isVis);
                        const authRe = /log\\s*in|sign\\s*in|sign\\s*up|continue with google|로그인|회원가입|계속하려면 로그인/i;
                        for (const d of dlgs) {{
                            const dt = (d.innerText || "").replace(/\\s+/g, " ").trim();
                            if (d.querySelector("input[type='email'], input[type='password']") || authRe.test(dt)) {{
                                gate = "LOGIN_REQUIRED";
                                break;
                            }}
                        }}
                    }} catch (e) {{}}
                }}
                if (!gate) {{
                    try {{
                        let uCnt = 0;
                        if (isClaude) uCnt = document.querySelectorAll("[data-testid='user-message']").length;
                        else if (isChatGpt) {{
                            for (const us of [
                                "[data-user-message-bubble='true']",
                                "[data-content-search-unit-key$=':user']",
                                "[data-chatgpt-search-unit-key$=':user']",
                                "[data-message-author-role='user'], [data-message-role='user']"
                            ]) {{
                                const c = document.querySelectorAll(us).length;
                                if (c > 0) {{ uCnt = c; break; }}
                            }}
                        }}
                        else uCnt = document.querySelectorAll("user-query").length;
                        if (uCnt > (st.baseUserMsgCount || 0)) {{
                            userMsgIncreased = true;
                            submitted = true;
                        }}
                        const inputSels = {_js_literal(input_sels)};
                        for (const s of inputSels) {{
                            const el = document.querySelector(s);
                            if (isVis(el)) {{
                                const v = (el.tagName === "TEXTAREA" || el.tagName === "INPUT") ? (el.value || "") : (el.innerText || "");
                                const trimmedV = v.replace(/\\u200b/g, "").trim();
                                inputHasText = trimmedV.length > 0;
                                if (!submitted && !inputHasText) submitted = true;
                                break;
                            }}
                        }}
                    }} catch (e) {{}}
                }}
                if (!gate && (!st.generating) && !(st.text || "").trim()) {{
                    try {{
                        const alertSel = (isClaude || isChatGpt)
                            ? "[role='alert'], [data-testid*='error'], [data-testid*='toast'], .text-danger, .bg-danger-100"
                            : "mat-snack-bar-container, snack-bar-container, [role='alert'], .error-message";
                        const alertNodes = Array.from(document.querySelectorAll(alertSel)).filter(isVis);
                        const errRe = /reached your limit|usage limit|rate limit|exceed the length limit|message is too long|already have a request in progress|something went wrong|too many requests|unable to load|overloaded|capacity|try again later|한도에 도달|요청 한도|길이 제한|진행 중인 요청|요청이 너무 많|메시지가 너무 깁니다|문제가 발생|오류가 발생|잠시 후 다시/i;
                        const loginBannerRe = /sign in to continue|log in to continue|계속하려면 로그인|세션이 만료/i;
                        for (const an of alertNodes) {{
                            const at = (an.innerText || "").replace(/\\s+/g, " ").trim();
                            if (!at || at.length > 360) continue;
                            if (loginBannerRe.test(at)) {{
                                gate = "LOGIN_REQUIRED";
                                break;
                            }}
                            if (errRe.test(at)) {{
                                providerError = at.slice(0, 220);
                                break;
                            }}
                        }}
                    }} catch (e) {{}}
                }}
            }}
            const txt = st.text || "";
            const trimmedTxt = txt.trim();
            let sentinelMatched = false;
            const endPat = {_js_literal(sentinel_end_re)};
            if (endPat && trimmedTxt.length > 0) {{
                try {{
                    const startPat = {_js_literal(sentinel_start_re)};
                    const minBodyChars = {sentinel_min_chars};
                    const endRe = new RegExp(endPat, "m");
                    const em = endRe.exec(trimmedTxt);
                    if (em) {{
                        if (startPat) {{
                            const startRe = new RegExp(startPat, "m");
                            const sm = startRe.exec(trimmedTxt);
                            if (sm && em.index > sm.index) {{
                                const bodyLen = em.index - (sm.index + sm[0].length);
                                if (bodyLen >= minBodyChars) sentinelMatched = true;
                            }}
                        }} else if (em.index >= minBodyChars) {{
                            sentinelMatched = true;
                        }}
                    }}
                }} catch (e) {{}}
            }}
            const thoughtActive = !!(st.lastThoughtMutAt && (now - st.lastThoughtMutAt) < 8000);
            return {{
                started: !!st.started,
                generating: !!st.generating,
                text: {_js_literal(include_full_text_in_poll)} ? txt : "",
                textLen: trimmedTxt.length,
                textTail: trimmedTxt.slice(-120),
                textMutSeq: st.textMutSeq || 0,
                sentinelMatched,
                thoughtActive,
                idleMs: now - (st.lastMutAt || now),
                submitted,
                userMsgIncreased,
                inputHasText,
                gate,
                providerError
            }};
        }})()
        """
        def _click_browser_stop_button() -> None:
            try:
                stop_js = f"""(() => {{
                    const sels = {_js_literal(stop_sels)};
                    const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
                    for (const s of sels) {{
                        try {{
                            const b = document.querySelector(s);
                            if (isVis(b)) {{ try {{ b.click(); }} catch (e) {{}} return "STOPPED"; }}
                        }} catch (e) {{}}
                    }}
                    return "NONE";
                }})()"""
                cdp.evaluate(stop_js, timeout=2.0)
            except Exception:
                pass

        def _fetch_full_stream_text() -> str:
            try:
                return str(
                    cdp.evaluate(
                        "(() => { if (typeof window.__vcRefresh === 'function') { try { window.__vcRefresh(); } catch(e) {} } return (window.__vcStream && window.__vcStream.text) || ''; })()",
                        timeout=10.0,
                    )
                    or ""
                )
            except Exception:
                return last_cur_text

        completed_cleanly = False
        try:
            while True:
                now_mono = time.monotonic()
                if now_mono >= deadline:
                    break
                if _is_prompt_aborted():
                    aborted = True
                    _click_browser_stop_button()
                    break
                st = cdp.evaluate(poll_js, timeout=12.0) or {}
                gate = str(st.get("gate") or "")
                if gate == "CHALLENGE_REQUIRED":
                    _enter_clean_midcall_auth_gate()
                    raise RuntimeError(
                        _scrub_secrets(
                            f"[CHALLENGE_REQUIRED] {prov_kr} 보안 확인(Cloudflare)이 필요합니다. 브라우저 창에서 확인을 완료해 주세요."
                        )
                    )
                if gate == "LOGIN_REQUIRED":
                    _enter_clean_midcall_auth_gate()
                    raise RuntimeError(
                        _scrub_secrets(
                            f"[LOGIN_REQUIRED] {prov_kr} 로그인이 필요하거나 세션이 만료되었습니다. 브라우저 창에서 로그인을 완료해 주세요."
                        )
                    )

                raw_st_text = str(st.get("text") or "")
                if raw_st_text:
                    last_cur_text = raw_st_text
                text_len = int(st.get("textLen") or 0) or len(raw_st_text.strip())
                text_tail = str(st.get("textTail") or "") or raw_st_text.strip()[-120:]
                mut_seq = int(st.get("textMutSeq") or 0) if "textMutSeq" in st else hash(raw_st_text)
                if include_full_text_in_poll:
                    if raw_st_text and on_progress is not None:
                        on_progress(raw_st_text)
                if st.get("submitted") or st.get("started") or text_len > 0:
                    if is_main_cdp:
                        self._last_cdp_submitted = True

                prov_err = str(st.get("providerError") or "").strip()
                if prov_err and (not st.get("generating")) and text_len == 0:
                    if re.search(
                        r"limit|too many|quota|overloaded|capacity|try again later|한도|너무 많|잠시 후 다시",
                        prov_err,
                        re.IGNORECASE,
                    ):
                        self._bg_rate_limited_until = time.monotonic() + 300.0
                    raise RuntimeError(_scrub_secrets(f"[PROVIDER_ERROR] {prov_kr} 오류: {prov_err}"))

                elapsed = time.monotonic() - start_time
                unsent_after_abort = (
                    (not retried_submit)
                    and elapsed >= 2.2
                    and (not st.get("generating"))
                    and text_len == 0
                    and (st.get("userMsgIncreased") is False)
                    and bool(st.get("inputHasText"))
                )
                if (
                    (
                        (not retried_submit)
                        and elapsed >= 3.5
                        and (not st.get("started"))
                        and (not st.get("generating"))
                        and (st.get("submitted") is False)
                    )
                    or unsent_after_abort
                ):
                    retried_submit = True
                    try:
                        if unsent_after_abort:
                            # Prior aborted turn tripped `st.started` before stopping; re-anchor baseline via getResponses() and submit cleanly!
                            cdp.evaluate(
                                "(() => { if (typeof window.__vcReanchorBase === 'function') window.__vcReanchorBase(); })()",
                                timeout=3.0,
                            )
                        re_click = cdp.evaluate(click_js, timeout=4.0)
                        if re_click != "CLICKED":
                            _dispatch_enter()
                        post_gen_empty_since = None
                    except Exception:
                        pass

                if (
                    (not st.get("started"))
                    and (not st.get("generating"))
                    and text_len == 0
                    and (not st.get("thoughtActive"))
                    and elapsed >= start_timeout_sec
                ):
                    _raise_for_dom_gate(
                        f"[RESPONSE_TIMEOUT] {prov_kr} 응답이 {int(start_timeout_sec)}초 내에 시작되지 않았습니다. 브라우저 창에서 로그인·팝업·오류 여부를 확인해 주세요.",
                        is_timeout=True,
                    )

                if st.get("started") and (not st.get("generating")) and text_len == 0 and (not st.get("thoughtActive")):
                    now_empty = time.monotonic()
                    if post_gen_empty_since is None:
                        post_gen_empty_since = now_empty
                    elif (now_empty - post_gen_empty_since) >= post_gen_empty_timeout_sec:
                        _raise_for_dom_gate(
                            f"[RESPONSE_TIMEOUT] {prov_kr} 응답 생성은 끝났지만 본문 텍스트를 읽지 못했습니다 ({int(post_gen_empty_timeout_sec)}초). 브라우저 창 또는 selectors.json을 확인해 주세요.",
                            is_timeout=True,
                        )
                else:
                    post_gen_empty_since = None

                # Guarded early finish when structured end sentinel is present and steady for >=300ms
                if st.get("sentinelMatched") and text_len > 0:
                    if sentinel_first_seen is None:
                        sentinel_first_seen = time.monotonic()
                    elif (time.monotonic() - sentinel_first_seen) >= 0.30:
                        if st.get("generating"):
                            _click_browser_stop_button()
                            stop_dl = time.monotonic() + 0.60
                            while time.monotonic() < stop_dl:
                                if _is_prompt_aborted():
                                    aborted = True
                                    break
                                time.sleep(0.10)
                                try:
                                    chk = cdp.evaluate(
                                        "(() => { if (typeof window.__vcRefresh === 'function') window.__vcRefresh(); return !!(window.__vcStream && window.__vcStream.generating); })()",
                                        timeout=2.0,
                                    )
                                    if not chk:
                                        break
                                except Exception:
                                    break
                        if not aborted:
                            if (not include_full_text_in_poll) and (not last_cur_text) and text_len > 0:
                                last_cur_text = _fetch_full_stream_text()
                            completed_cleanly = True
                        break
                else:
                    sentinel_first_seen = None

                eff_settle_ms = max(400, int(settle_idle_ms))
                eff_stable_polls = max(2, int(min_stable_polls))
                # In long-document background mode (`settle_idle_ms >= 900`), extend quiet settle window
                # when the visible tail looks cut off mid-sentence so Gemini Web streaming pauses never truncate!
                if eff_settle_ms >= 900 and text_tail:
                    tail_ch = text_tail[-1]
                    looks_complete_tail = (
                        tail_ch in ".!?。！？…~\"'”’」』)]=`>"
                        or tail_ch in "요다야네어아지까군걸래줘해돼셔죠오소라나냐니세게자렴마なよねわぞさかるういたすんの"
                    )
                    if (not looks_complete_tail) and (deadline - time.monotonic()) >= 10.0:
                        eff_settle_ms = max(eff_settle_ms, 4200)

                if (
                    st.get("started")
                    and (not st.get("generating"))
                    and text_len > 0
                    and int(st.get("idleMs", 0)) >= eff_settle_ms
                ):
                    if mut_seq == prev_mut_seq and text_len == prev_text_len:
                        stable_polls += 1
                    else:
                        stable_polls = 0
                    if stable_polls >= eff_stable_polls:
                        if (not include_full_text_in_poll) and (not last_cur_text) and text_len > 0:
                            last_cur_text = _fetch_full_stream_text()
                        completed_cleanly = True
                        break
                else:
                    stable_polls = 0
                prev_mut_seq = mut_seq
                prev_text_len = text_len

                # Streaming-progress grace: if actively streaming tokens near deadline, grant +10s slices up to +90s
                now_grace = time.monotonic()
                if (
                    (deadline - now_grace) <= (poll_sleep_sec + 0.5)
                    and st.get("generating")
                    and int(st.get("idleMs", 999999)) < 5000
                    and grace_used < max_grace_sec
                    and not _is_prompt_aborted()
                ):
                    deadline = max(deadline, now_grace) + 10.0
                    grace_used += 10.0

                time.sleep(poll_sleep_sec)
        finally:
            try:
                cdp.evaluate(
                    "if (window.__vcMutTimer) { try { clearTimeout(window.__vcMutTimer); } catch(e) {} window.__vcMutTimer = 0; } "
                    "if (window.__vcObserver) { try { window.__vcObserver.disconnect(); } catch(e) {} }",
                    timeout=3.0,
                )
            except Exception:
                pass

        if aborted:
            return ""
        if (not completed_cleanly) and time.monotonic() >= deadline:
            _click_browser_stop_button()
            if (not include_full_text_in_poll) and (not last_cur_text) and prev_text_len > 0:
                last_cur_text = _fetch_full_stream_text()
            eff_timeout_disp = int(timeout_sec + grace_used) if grace_used > 0 else int(timeout_sec)
            if (not last_cur_text.strip()) or raise_on_partial_timeout:
                _raise_for_dom_gate(
                    f"[RESPONSE_TIMEOUT] {prov_kr} 응답 대기 시간({eff_timeout_disp}초)이 초과되어 응답이 도중에 끊겼습니다.",
                    is_timeout=True,
                )
            self._log(
                f"[{prov_kr} Web] 응답 대기 시간({eff_timeout_disp}초) 초과로 생성 중지 클릭 후 부분 응답 반환"
            )
        return last_cur_text

    def _ensure_translator_cdp(
        self,
        cancel_event: threading.Event | None = None,
    ) -> LocalCDPClient:
        """Open/reuse a hidden 2nd CDP tab sharing BrowserProfile for background subtitle translation."""
        if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
            raise RuntimeError("TRANSLATOR_CANCELLED")
        if self.provider in ("claude", "chatgpt") and self._main_stream_active:
            raise RuntimeError("TRANSLATOR_MAIN_STREAM_BUSY")
        # Enforce strict lock ordering (`_io_lock -> _trans_lock -> _bg_spawn_lock -> _bg_hwnds_lock`):
        # never call ensure_ready_and_check_login inside `_trans_lock`
        if self._cdp is None or not self.is_running() or self.login_mode_active or self._cdp_port is None:
            try:
                ok, reason = self.ensure_ready_and_check_login(
                    show_if_ready=False,
                    allow_interactive_login=False,
                    cancel_event=cancel_event,
                    _clear_abort=False,
                )
            except TypeError:
                ok, reason = self.ensure_ready_and_check_login(
                    show_if_ready=False,
                    allow_interactive_login=False,
                    _clear_abort=False,
                )
            if not ok:
                if "CANCEL" in str(reason or "").upper():
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                raise RuntimeError(f"TRANSLATOR_LOGIN_REQUIRED:{reason}")

        with self._trans_lock:
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                raise RuntimeError("TRANSLATOR_CANCELLED")
            if self.provider in ("claude", "chatgpt") and self._main_stream_active:
                raise RuntimeError("TRANSLATOR_MAIN_STREAM_BUSY")
            selectors = self._load_active_selectors()
            target_url = validate_provider_url(selectors.get("url"), provider=self.provider)

            if self._trans_cdp is not None and self.is_running() and not self.login_mode_active:
                try:
                    self._trans_cdp.evaluate("location.href", timeout=3.0)
                    return self._trans_cdp
                except Exception:
                    self._close_translator_target()

            port = self._cdp_port
            if port is None or not self.is_running() or self.login_mode_active:
                raise RuntimeError("TRANSLATOR_LOGIN_REQUIRED:NOT_RUNNING")

            with self._bg_spawn_lock:
                if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                before_hwnds: set[int] = set()
                proc = self._proc
                if os.name == "nt" and proc is not None:
                    before_hwnds = set(_get_windows_for_pids(_get_child_pids(proc.pid)))

                ver = self._cdp_http_get_json(port, "/json/version", timeout_sec=3.0)
                browser_ws_raw = str((ver if isinstance(ver, dict) else {}).get("webSocketDebuggerUrl") or "")
                if not browser_ws_raw:
                    raise RuntimeError("브라우저 CDP Version WebSocket을 찾지 못했습니다.")
                browser_ws = self._validate_cdp_ws_for_port(browser_ws_raw, port)

                tmp_browser = LocalCDPClient(browser_ws, timeout=8.0)
                try:
                    created = tmp_browser.call(
                        "Target.createTarget",
                        {"url": target_url, "background": True},
                        timeout=8.0,
                    )
                    target_id = str(created.get("targetId") or "")
                finally:
                    tmp_browser.close()

                if not target_id:
                    raise RuntimeError("번역 백그라운드 탭 생성에 실패했습니다.")

                targets = self._cdp_http_get_json(port, "/json", timeout_sec=3.0)
                page = next((t for t in (targets if isinstance(targets, list) else []) if isinstance(t, dict) and t.get("id") == target_id), None)
                if not page or not page.get("webSocketDebuggerUrl"):
                    self._trans_target_id = target_id
                    self._close_translator_target()
                    raise RuntimeError("번역 탭 WebSocket URL을 찾지 못했습니다.")

                trans_ws = self._validate_cdp_ws_for_port(page["webSocketDebuggerUrl"], port)
                self._trans_target_id = target_id
                self._trans_cdp = LocalCDPClient(trans_ws, timeout=12.0)
                self._trans_turn_count = 0
                self._trans_fresh_ready = False
                self._trans_spa_turns = 0
                try:
                    self._trans_cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, timeout=4.0)
                except Exception:
                    pass

                # Chrome in --app mode spawns a second HWND for Target.createTarget: hide it immediately!
                if os.name == "nt" and proc is not None:
                    hide_deadline = time.monotonic() + 0.85
                    while time.monotonic() < hide_deadline:
                        cur_proc = self._proc
                        if cur_proc is None or cur_proc is not proc:
                            break
                        after_hwnds = set(_get_windows_for_pids(_get_child_pids(cur_proc.pid)))
                        new_hwnds = [h for h in (after_hwnds - before_hwnds)]
                        if new_hwnds:
                            self._trans_hwnd = new_hwnds[0]
                            self._trans_hwnds = list(new_hwnds)
                            with self._bg_hwnds_lock:
                                for nh in new_hwnds:
                                    self._bg_hwnds.add(nh)
                            for nh in new_hwnds:
                                try:
                                    self._apply_hwnd_visibility(nh, visible=False)
                                except Exception:
                                    pass
                            break
                        time.sleep(0.08)

            ready_deadline = time.monotonic() + 12.0
            while time.monotonic() < ready_deadline:
                if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                    self._close_translator_target()
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                st = self._check_dom_login_state(self._trans_cdp, selectors)
                if st == "READY":
                    self._trans_fresh_ready = True
                    return self._trans_cdp
                if st in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                    self._close_translator_target()
                    raise RuntimeError(f"TRANSLATOR_LOGIN_REQUIRED:{st}")
                time.sleep(0.25)

            self._close_translator_target()
            raise RuntimeError(f"번역용 백그라운드 {self._provider_name_kr()} 탭 로딩 시간 초과")

    def _try_spa_new_chat_on_cdp(
        self,
        cdp: LocalCDPClient,
        selectors: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """
        Attempt a fast in-SPA New Chat reset on Gemini (`<0.6s`) instead of a 4-6s hard page reload.
        Verifies 4 strict DOM invariants (Gemini host + home path, 0 responses, 0 user queries, visible input)
        and ALWAYS clears `window.__vcModelSpec` so the next call verifies model/thinking cleanly.
        """
        if self.provider != "gemini":
            return False
        if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
            return False
        input_sels = selectors.get("input_selectors", [])
        allowed_web = list(_ALLOWED_PROVIDER_WEB_HOSTS.get("gemini", _ALLOWED_GEMINI_WEB_HOSTS))
        check_js = f"""
        (() => {{
            const inputSels = {_js_literal(input_sels)};
            const allowedWeb = {_js_literal(allowed_web)};
            const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const host = (location.hostname || "").toLowerCase();
            const isGeminiHost = allowedWeb.includes(host);
            const p = (location.pathname || "").replace(/\\/+$/, "");
            const onHome = /^\\/(?:u\\/\\d+\\/)?app$/i.test(p);
            const inThread = (!isGeminiHost) || (!onHome);
            const respCnt = document.querySelectorAll("model-response").length;
            const userCnt = document.querySelectorAll("user-query").length;
            let hasInput = false;
            for (const s of inputSels) {{
                try {{ if (isVis(document.querySelector(s))) {{ hasInput = true; break; }} }} catch (e) {{}}
            }}
            return {{ inThread, isGeminiHost, onHome, respCnt, userCnt, hasInput }};
        }})()
        """
        try:
            st0 = cdp.evaluate(check_js, timeout=4.0) or {}
            cdp.evaluate("window.__vcModelSpec = '';", timeout=2.0)
            if (
                (not st0.get("inThread"))
                and st0.get("isGeminiHost", True)
                and st0.get("onHome", True)
                and int(st0.get("respCnt") or 0) == 0
                and int(st0.get("userCnt") or 0) == 0
                and st0.get("hasInput")
            ):
                return True
        except Exception:
            return False

        if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
            return False

        trigger_js = """
        (() => {
            window.__vcModelSpec = "";
            const isVis = (el) => !!(el && (el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0));
            const sels = [
                "[data-test-id='new-chat-button'] button",
                "[data-test-id='new-chat-button'] a",
                "[data-test-id='new-chat-button']",
                "button[aria-label*='새 채팅']",
                "a[aria-label*='새 채팅']",
                "button[aria-label*='New chat']",
                "a[aria-label*='New chat']",
                "a[href='/app']"
            ];
            for (const s of sels) {
                try {
                    const el = document.querySelector(s);
                    if (isVis(el) && !el.disabled && el.getAttribute("aria-disabled") !== "true") {
                        el.click();
                        return "CLICKED";
                    }
                } catch (e) {}
            }
            return "NO_BTN";
        })()
        """
        try:
            trig = str(cdp.evaluate(trigger_js, timeout=4.0) or "")
            if trig != "CLICKED":
                # Avoid Ctrl+Shift+O fallback (collides with Chrome Bookmarks / Edge Favorites in non-app windows);
                # let caller perform a clean hard reload instead.
                return False
        except Exception:
            return False

        dl = time.monotonic() + 2.5
        while time.monotonic() < dl:
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                return False
            try:
                st = cdp.evaluate(check_js, timeout=3.0) or {}
                if (
                    (not st.get("inThread"))
                    and st.get("isGeminiHost", True)
                    and st.get("onHome", True)
                    and int(st.get("respCnt") or 0) == 0
                    and int(st.get("userCnt") or 0) == 0
                    and st.get("hasInput")
                ):
                    cdp.evaluate("window.__vcModelSpec = '';", timeout=2.0)
                    return True
            except Exception:
                return False
            time.sleep(0.06)
        return False

    def _hard_reload_tab_on_cdp(
        self,
        cdp: LocalCDPClient,
        selectors: dict[str, Any],
        target_url: str,
        cancel_event: threading.Event | None = None,
        timeout_sec: float = 12.0,
    ) -> str:
        """Hard-reload a CDP tab to `target_url` and wait until READY (or LOGIN_REQUIRED / CANCELLED)."""
        cdp.evaluate(
            "window.__vcStalePage = true; window.__vcModelSpec = ''; "
            f"window.location.href = {_js_literal(target_url)};",
            timeout=8.0,
        )
        wait_dl = time.monotonic() + max(5.0, float(timeout_sec))
        while time.monotonic() < wait_dl:
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                return "CANCELLED"
            try:
                not_stale = cdp.evaluate("window.__vcStalePage !== true", timeout=4.0)
                if not_stale:
                    dom_st = self._check_dom_login_state(cdp, selectors)
                    if dom_st in ("READY", "LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                        return dom_st
            except Exception:
                pass
            time.sleep(0.20)
        return "TIMEOUT"

    def translate_via_browser_tab(
        self,
        jp_text: str,
        style_guide: str = "",
        context_lines: list[str] | None = None,
        model_code: str = "hydrogen",
        thinking_level: str = "low",
        timeout_sec: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Translate a single Japanese line into natural Korean on the hidden 2nd CDP tab."""
        clean_jp = (jp_text or "").strip()
        if not clean_jp:
            return ""
        if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
            return ""
        if self.provider in ("claude", "chatgpt") and self._main_stream_active:
            return ""
        if self.provider == "gemini":
            eff_model, eff_level = split_legacy_browser_model(model_code, thinking_level)
        else:
            eff_model = (model_code or get_provider_default_browser_model(self.provider)).strip()
            eff_level = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        eff_timeout = (
            float(timeout_sec)
            if timeout_sec is not None
            else {"low": 28.0, "medium": 38.0, "high": 60.0, "xhigh": 75.0}.get(eff_level, 28.0)
        )

        selectors = self._load_active_selectors()
        target_url = validate_provider_url(selectors.get("url"), provider=self.provider)
        for attempt in range(2):
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                return ""
            try:
                # Obtain/boot helper tab BEFORE holding `_trans_lock` across the prompt so `_io_lock -> _trans_lock` never inverts
                try:
                    cdp = self._ensure_translator_cdp(cancel_event=cancel_event)
                except TypeError:
                    cdp = self._ensure_translator_cdp()
                with self._trans_lock:
                    if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                        return ""
                    if self.provider in ("claude", "chatgpt") and self._main_stream_active:
                        return ""
                    if self._trans_turn_count >= 24:
                        cdp.evaluate(
                            "window.__vcStalePage = true; window.__vcModelSpec = ''; "
                            f"window.location.href = {_js_literal(target_url)};",
                            timeout=8.0,
                        )
                        wait_dl = time.monotonic() + 10.0
                        while time.monotonic() < wait_dl:
                            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                                return ""
                            try:
                                not_stale = cdp.evaluate("window.__vcStalePage !== true", timeout=4.0)
                                if not_stale:
                                    dom_st = self._check_dom_login_state(cdp, selectors)
                                    if dom_st == "READY":
                                        break
                                    if dom_st in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                                        self._close_translator_target()
                                        return ""
                            except Exception:
                                pass
                            time.sleep(0.25)
                        self._trans_turn_count = 0

                    self._select_web_model_on_cdp(cdp, eff_model, eff_level)

                    ctx_block = ""
                    if context_lines:
                        joined_ctx = "\n".join(f"- {ln}" for ln in context_lines[-3:])
                        ctx_block = f"\n[직전 대화 흐름]\n{joined_ctx}\n"
                    style_block = f"{style_guide.strip()}\n" if style_guide and style_guide.strip() else ""
                    prompt = (
                        f"{style_block}{ctx_block}"
                        "아래 일본어 캐릭터 대사 한 줄을 위 말투에 맞는 자연스러운 한국어 구어체 자막 1줄로 번역해줘. "
                        "설명·따옴표·마크다운·괄호 지문 없이 번역된 한국어 문장만 출력해:\n"
                        f"{clean_jp}"
                    )
                    self._trans_fresh_ready = False
                    raw_out = self._run_cdp_prompt(
                        cdp,
                        selectors,
                        prompt,
                        timeout_sec=eff_timeout,
                        cancel_event=cancel_event,
                        thinking_level=eff_level,
                        check_main_abort=False,
                    )
                    if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                        return ""
                    self._trans_turn_count += 1
                    return sanitize_korean_subtitle_out(raw_out)
            except RuntimeError as exc:
                if any(
                    tok in str(exc)
                    for tok in (
                        "TRANSLATOR_LOGIN_REQUIRED",
                        "TRANSLATOR_CANCELLED",
                        "TRANSLATOR_MAIN_STREAM_BUSY",
                        "[LOGIN_REQUIRED]",
                        "[CHALLENGE_REQUIRED]",
                    )
                ):
                    if "TRANSLATOR_MAIN_STREAM_BUSY" not in str(exc):
                        self._close_translator_target()
                    return ""
                if (
                    attempt == 0
                    and (self._trans_cdp is not None or self._trans_target_id)
                    and not (self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set())
                ):
                    self._close_translator_target()
                    continue
                return ""
            except Exception:
                if (
                    attempt == 0
                    and (self._trans_cdp is not None or self._trans_target_id)
                    and not (self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set())
                ):
                    self._close_translator_target()
                    continue
                return ""
        return ""

    def _spawn_pool_slot(
        self,
        selectors: dict[str, Any],
        target_url: str,
        cancel_event: threading.Event | None = None,
        expected_gen: int | None = None,
    ) -> _BgPoolSlot:
        """
        Serially spawn one hidden off-screen `1280x800` Chromium worker window with ZERO desktop flash:
          1. Under `_bg_spawn_lock`: `Target.createTarget({"url": "about:blank", "newWindow": True, "background": True})`,
             `Browser.getWindowForTarget` + `Browser.setWindowBounds(-3200, -3200, 1280, 800)` + `WS_EX_TOOLWINDOW`.
          2. Release `_bg_spawn_lock` immediately BEFORE `Page.navigate` & the 14s READY wait so subtitles and
             shutdown never stall behind slow page loads.
          3. Register `slot.cdp` in `_bg_spawning_cdps`, `Emulation.setFocusEmulationEnabled(True)` + `Page.navigate(target_url)` + wait READY.
        """
        with self._bg_pool_lock:
            eff_expected_gen = self._bg_pool_gen if expected_gen is None else int(expected_gen)

        def _is_spawn_invalidated() -> bool:
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                return True
            with self._bg_pool_lock:
                return self._bg_pool_gen != eff_expected_gen

        before_hwnds: set[int] = set()
        proc: subprocess.Popen[bytes] | None = None
        port: int | None = None
        target_id = ""
        slot: _BgPoolSlot

        with self._bg_spawn_lock:
            if _is_spawn_invalidated():
                raise RuntimeError("TRANSLATOR_CANCELLED")
            # Stagger consecutive worker spawns by 1.5s to avoid burst rate-limiting on Gemini
            elapsed_since = time.monotonic() - self._bg_last_launch_mono
            if self._bg_last_launch_mono > 0.0 and elapsed_since < 1.5:
                wait_rem = 1.5 - elapsed_since
                stagger_dl = time.monotonic() + wait_rem
                while time.monotonic() < stagger_dl:
                    if _is_spawn_invalidated():
                        raise RuntimeError("TRANSLATOR_CANCELLED")
                    time.sleep(min(0.1, max(0.01, stagger_dl - time.monotonic())))

            port = self._cdp_port
            if port is None or not self.is_running() or self.login_mode_active:
                raise RuntimeError("TRANSLATOR_LOGIN_REQUIRED:NOT_RUNNING")

            proc = self._proc
            if os.name == "nt" and proc is not None:
                before_hwnds = set(_get_windows_for_pids(_get_child_pids(proc.pid)))

            ver = self._cdp_http_get_json(port, "/json/version", timeout_sec=3.0)
            browser_ws_raw = str((ver if isinstance(ver, dict) else {}).get("webSocketDebuggerUrl") or "")
            if not browser_ws_raw:
                raise RuntimeError("브라우저 CDP Version WebSocket을 찾지 못했습니다.")
            browser_ws = self._validate_cdp_ws_for_port(browser_ws_raw, port)

            window_id: int | None = None
            tmp_browser = LocalCDPClient(browser_ws, timeout=8.0)
            tmp_registered = False
            try:
                with self._bg_pool_lock:
                    if self._bg_shutdown_event.is_set() or self._bg_pool_gen != eff_expected_gen:
                        invalidated_tmp = True
                    else:
                        self._bg_spawning_cdps.add(tmp_browser)
                        tmp_registered = True
                        invalidated_tmp = False
                if invalidated_tmp or self._is_aborted(cancel_event, check_main_abort=False):
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                try:
                    created = tmp_browser.call(
                        "Target.createTarget",
                        {"url": "about:blank", "newWindow": True, "background": True},
                        timeout=8.0,
                    )
                except Exception:
                    if _is_spawn_invalidated():
                        raise RuntimeError("TRANSLATOR_CANCELLED")
                    raise
                target_id = str(created.get("targetId") or "")
                if target_id:
                    try:
                        win_info = tmp_browser.call(
                            "Browser.getWindowForTarget",
                            {"targetId": target_id},
                            timeout=4.0,
                        )
                        if isinstance(win_info, dict) and win_info.get("windowId") is not None:
                            window_id = int(win_info["windowId"])
                            tmp_browser.call(
                                "Browser.setWindowBounds",
                                {
                                    "windowId": window_id,
                                    "bounds": {
                                        "left": -3200,
                                        "top": -3200,
                                        "width": 1280,
                                        "height": 800,
                                        "windowState": "normal",
                                    },
                                },
                                timeout=4.0,
                            )
                    except Exception:
                        pass
            finally:
                if tmp_registered:
                    with self._bg_pool_lock:
                        self._bg_spawning_cdps.discard(tmp_browser)
                tmp_browser.close()

            if not target_id:
                if _is_spawn_invalidated():
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                raise RuntimeError("백그라운드 작업 창 생성에 실패했습니다.")

            # Hide newly created HWND as off-screen WS_EX_TOOLWINDOW immediately BEFORE navigating!
            slot_hwnd: int | None = None
            slot_hwnds: list[int] = []
            if os.name == "nt" and proc is not None:
                hide_dl = time.monotonic() + 0.70
                while time.monotonic() < hide_dl:
                    if _is_spawn_invalidated():
                        break
                    cur_proc = self._proc
                    if cur_proc is None or cur_proc is not proc:
                        break
                    after_hwnds = set(_get_windows_for_pids(_get_child_pids(cur_proc.pid)))
                    new_hwnds = [h for h in (after_hwnds - before_hwnds)]
                    if new_hwnds:
                        slot_hwnd = new_hwnds[0]
                        slot_hwnds = list(new_hwnds)
                        with self._bg_hwnds_lock:
                            for nh in new_hwnds:
                                self._bg_hwnds.add(nh)
                        for nh in new_hwnds:
                            try:
                                self._apply_hwnd_visibility(nh, visible=False)
                            except Exception:
                                pass
                        break
                    time.sleep(0.05)

            self._bg_pool_slot_seq += 1
            slot = _BgPoolSlot(
                slot_id=self._bg_pool_slot_seq,
                target_id=target_id,
                cdp=None,
                hwnd=slot_hwnd,
                hwnds=slot_hwnds,
                window_id=window_id,
                busy=True,
                fresh_ready=False,
            )
            self._bg_last_launch_mono = time.monotonic()

        # Release `_bg_spawn_lock` BEFORE `Page.navigate` and the 14s READY wait
        spawning_cdp: LocalCDPClient | None = None
        try:
            if _is_spawn_invalidated():
                raise RuntimeError("TRANSLATOR_CANCELLED")
            targets = self._cdp_http_get_json(port, "/json", timeout_sec=3.0)
            page = next(
                (t for t in (targets if isinstance(targets, list) else []) if isinstance(t, dict) and t.get("id") == target_id),
                None,
            )
            if not page or not page.get("webSocketDebuggerUrl"):
                raise RuntimeError("백그라운드 작업 창 WebSocket URL을 찾지 못했습니다.")

            page_ws = self._validate_cdp_ws_for_port(page["webSocketDebuggerUrl"], port)
            cdp_client = LocalCDPClient(page_ws, timeout=12.0)
            with self._bg_pool_lock:
                if self._bg_shutdown_event.is_set() or self._bg_pool_gen != eff_expected_gen:
                    invalidated_page = True
                else:
                    self._bg_spawning_cdps.add(cdp_client)
                    spawning_cdp = cdp_client
                    invalidated_page = False
            slot.cdp = cdp_client
            if invalidated_page or self._is_aborted(cancel_event, check_main_abort=False):
                raise RuntimeError("TRANSLATOR_CANCELLED")
            try:
                slot.cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, timeout=4.0)
            except Exception:
                pass
            if _is_spawn_invalidated():
                raise RuntimeError("TRANSLATOR_CANCELLED")
            slot.cdp.call("Page.navigate", {"url": target_url}, timeout=10.0)

            ready_dl = time.monotonic() + 14.0
            while time.monotonic() < ready_dl:
                if _is_spawn_invalidated():
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                st = self._check_dom_login_state(slot.cdp, selectors)
                if st == "READY":
                    if _is_spawn_invalidated():
                        raise RuntimeError("TRANSLATOR_CANCELLED")
                    # Fallback HWND capture if `about:blank` had empty title during initial 0.70s window
                    if slot.hwnd is None and os.name == "nt" and proc is not None and self._proc is proc:
                        try:
                            with self._bg_spawn_lock:
                                if self._proc is proc and not _is_spawn_invalidated():
                                    after_hwnds = set(_get_windows_for_pids(_get_child_pids(proc.pid)))
                                    with self._bg_hwnds_lock:
                                        known_bg = set(self._bg_hwnds)
                                    if self._trans_hwnd:
                                        known_bg.add(self._trans_hwnd)
                                    for th in list(self._trans_hwnds):
                                        if th:
                                            known_bg.add(th)
                                    new_hwnds = [h for h in (after_hwnds - before_hwnds - known_bg)]
                                    if new_hwnds:
                                        slot.hwnd = new_hwnds[0]
                                        slot.hwnds = list(new_hwnds)
                                        with self._bg_hwnds_lock:
                                            for nh in new_hwnds:
                                                self._bg_hwnds.add(nh)
                                        for nh in new_hwnds:
                                            try:
                                                self._apply_hwnd_visibility(nh, visible=False)
                                            except Exception:
                                                pass
                        except Exception:
                            pass
                    slot.fresh_ready = True
                    return slot
                if st in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                    raise RuntimeError(f"TRANSLATOR_LOGIN_REQUIRED:{st}")
                time.sleep(0.25)

            raise RuntimeError(f"백그라운드 {self._provider_name_kr()} 작업 창 로딩 시간 초과")
        except Exception:
            self._close_pool_slot_resources(slot)
            if _is_spawn_invalidated():
                raise RuntimeError("TRANSLATOR_CANCELLED")
            raise
        finally:
            if spawning_cdp is not None:
                with self._bg_pool_lock:
                    self._bg_spawning_cdps.discard(spawning_cdp)

    def _acquire_pool_slot(
        self,
        selectors: dict[str, Any],
        target_url: str,
        cancel_event: threading.Event | None = None,
    ) -> _BgPoolSlot:
        """Acquire an idle worker window from `_bg_pool_slots` or spawn a new one up to safe concurrency."""
        while True:
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                raise RuntimeError("TRANSLATOR_CANCELLED")
            if (not self.is_running()) or self.login_mode_active:
                raise RuntimeError("TRANSLATOR_LOGIN_REQUIRED:NOT_RUNNING")

            need_spawn = False
            spawn_gen = 0
            with self._bg_pool_cond:
                if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                cap = self.get_background_pool_concurrency()
                busy_count = sum(1 for s in self._bg_pool_slots if s.busy)
                if busy_count < cap:
                    for slot in self._bg_pool_slots:
                        if (not slot.busy) and slot.cdp is not None:
                            slot.busy = True
                            slot.last_used_mono = time.monotonic()
                            return slot
                active_total = len(self._bg_pool_slots) + self._bg_spawning_count
                if active_total < cap and (busy_count + self._bg_spawning_count) < cap:
                    self._bg_spawning_count += 1
                    spawn_gen = self._bg_pool_gen
                    need_spawn = True
                else:
                    self._bg_pool_cond.wait(timeout=0.25)

            if need_spawn:
                try:
                    new_slot = self._spawn_pool_slot(
                        selectors,
                        target_url,
                        cancel_event=cancel_event,
                        expected_gen=spawn_gen,
                    )
                except Exception:
                    with self._bg_pool_cond:
                        self._bg_spawning_count = max(0, self._bg_spawning_count - 1)
                        self._bg_pool_cond.notify_all()
                    raise
                with self._bg_pool_cond:
                    self._bg_spawning_count = max(0, self._bg_spawning_count - 1)
                    if self._bg_shutdown_event.is_set() or spawn_gen != self._bg_pool_gen:
                        self._bg_pool_cond.notify_all()
                    else:
                        self._bg_pool_slots.append(new_slot)
                        return new_slot
                # Shutdown or pool generation invalidated mid-spawn: close slot cleanly and abort
                self._close_pool_slot_resources(new_slot)
                raise RuntimeError("TRANSLATOR_CANCELLED")

    def _release_pool_slot(self, slot: _BgPoolSlot, *, destroy: bool = False) -> None:
        if destroy:
            with self._bg_pool_cond:
                try:
                    self._bg_pool_slots.remove(slot)
                except ValueError:
                    pass
                self._bg_pool_cond.notify_all()
            self._close_pool_slot_resources(slot)
            return
        with self._bg_pool_cond:
            slot.busy = False
            slot.last_used_mono = time.monotonic()
            self._bg_pool_cond.notify_all()

    def _run_background_prompt_via_pool(
        self,
        *,
        prompt: str,
        model_code: str,
        thinking_level: str,
        timeout_sec: float,
        fresh_chat: bool,
        settle_idle_ms: int,
        min_stable_polls: int,
        raise_on_partial_timeout: bool,
        cancel_event: threading.Event | None,
        early_end_sentinel: dict[str, Any] | None,
        raise_on_error: bool,
    ) -> str:
        """Execute a heavy Studio adapt/verify prompt on a dedicated hidden worker window from the pool."""
        if self._cdp is None or not self.is_running() or self.login_mode_active or self._cdp_port is None:
            try:
                ok, reason = self.ensure_ready_and_check_login(
                    show_if_ready=False,
                    allow_interactive_login=False,
                    cancel_event=cancel_event,
                    _clear_abort=False,
                )
            except TypeError:
                ok, reason = self.ensure_ready_and_check_login(
                    show_if_ready=False,
                    allow_interactive_login=False,
                    _clear_abort=False,
                )
            if not ok:
                err_tok = "TRANSLATOR_CANCELLED" if "CANCEL" in str(reason or "").upper() else f"TRANSLATOR_LOGIN_REQUIRED:{reason}"
                if raise_on_error:
                    raise RuntimeError(err_tok)
                return ""

        selectors = self._load_active_selectors()
        target_url = validate_provider_url(selectors.get("url"), provider=self.provider)
        for attempt in range(2):
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                if raise_on_error:
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                return ""

            slot: _BgPoolSlot | None = None
            destroy_slot = False
            submitted_this_attempt = False
            try:
                slot = self._acquire_pool_slot(selectors, target_url, cancel_event=cancel_event)
                cdp = slot.cdp
                if cdp is None:
                    destroy_slot = True
                    continue
                # Quick health check on reused slots BEFORE submitting
                if not slot.fresh_ready:
                    try:
                        cdp.evaluate("location.href", timeout=3.0)
                    except Exception:
                        destroy_slot = True
                        if attempt == 0:
                            continue
                        raise

                if slot.fresh_ready:
                    slot.fresh_ready = False
                elif fresh_chat:
                    used_spa = False
                    if self.provider == "gemini" and slot.spa_turns < 8:
                        used_spa = self._try_spa_new_chat_on_cdp(cdp, selectors, cancel_event=cancel_event)
                        if used_spa:
                            slot.spa_turns += 1
                    if not used_spa:
                        reload_st = self._hard_reload_tab_on_cdp(
                            cdp, selectors, target_url, cancel_event=cancel_event
                        )
                        if reload_st == "CANCELLED":
                            slot.spa_turns = 99
                            if raise_on_error:
                                raise RuntimeError("TRANSLATOR_CANCELLED")
                            return ""
                        if reload_st in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                            destroy_slot = True
                            if raise_on_error:
                                raise RuntimeError(f"[{reload_st}] {self._provider_name_kr()} 로그인 또는 보안 확인이 필요합니다.")
                            return ""
                        if reload_st == "TIMEOUT":
                            destroy_slot = True
                            if attempt == 0 and not (
                                self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set()
                            ):
                                continue
                            if raise_on_error:
                                raise TimeoutError(f"[RESPONSE_TIMEOUT] 백그라운드 {self._provider_name_kr()} 작업 창 새로고침 시간 초과")
                            return ""
                        slot.spa_turns = 0

                if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                    slot.spa_turns = 99
                    if raise_on_error:
                        raise RuntimeError("TRANSLATOR_CANCELLED")
                    return ""

                self._select_web_model_on_cdp(cdp, model_code, thinking_level)
                submitted_this_attempt = True
                raw_out = self._run_cdp_prompt(
                    cdp,
                    selectors,
                    prompt,
                    timeout_sec=timeout_sec,
                    cancel_event=cancel_event,
                    settle_idle_ms=settle_idle_ms,
                    min_stable_polls=min_stable_polls,
                    raise_on_partial_timeout=raise_on_partial_timeout,
                    thinking_level=thinking_level,
                    early_end_sentinel=early_end_sentinel,
                    check_main_abort=False,
                )
                if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                    slot.spa_turns = 99
                    if raise_on_error:
                        raise RuntimeError("TRANSLATOR_CANCELLED")
                    return ""
                return (raw_out or "").strip()
            except TimeoutError:
                if slot is not None:
                    slot.spa_turns = 99  # Force clean hard reload next turn
                if raise_on_error:
                    raise
                return ""
            except RuntimeError as exc:
                err_s = str(exc)
                if any(
                    tok in err_s
                    for tok in (
                        "TRANSLATOR_LOGIN_REQUIRED",
                        "TRANSLATOR_CANCELLED",
                        "[LOGIN_REQUIRED]",
                        "[CHALLENGE_REQUIRED]",
                        "[PROVIDER_ERROR]",
                    )
                ):
                    if "TRANSLATOR_CANCELLED" in err_s and (not self._bg_shutdown_event.is_set()):
                        if slot is not None:
                            slot.spa_turns = 99  # Force clean hard reload on next turn without window churn
                    elif "[PROVIDER_ERROR]" not in err_s:
                        destroy_slot = True
                    if raise_on_error:
                        raise
                    return ""
                destroy_slot = True
                if (
                    attempt == 0
                    and (not submitted_this_attempt)
                    and not (self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set())
                ):
                    continue
                if raise_on_error:
                    raise
                return ""
            except Exception as exc:
                destroy_slot = True
                if (
                    attempt == 0
                    and (not submitted_this_attempt)
                    and not (self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set())
                ):
                    continue
                if raise_on_error:
                    raise RuntimeError(_scrub_secrets(str(exc))) from exc
                return ""
            finally:
                if slot is not None:
                    self._release_pool_slot(slot, destroy=destroy_slot)
        return ""

    def run_background_prompt(
        self,
        prompt: str,
        model_code: str = "hydrogen",
        thinking_level: str = "low",
        timeout_sec: float = 45.0,
        fresh_chat: bool = True,
        settle_idle_ms: int = 2200,
        min_stable_polls: int = 4,
        raise_on_partial_timeout: bool = True,
        cancel_event: threading.Event | None = None,
        early_end_sentinel: dict[str, Any] | None = None,
        raise_on_error: bool = False,
        use_worker_pool: bool = False,
    ) -> str:
        """
        Execute a stateless background prompt (e.g., script adaptation/verification or memory
        summarization) on a hidden CDP helper tab without interrupting the live call or popping up
        browser windows. Honors `cancel_event` end-to-end and uses fast SPA New Chat on Gemini.
        """
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return ""
        if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
            if raise_on_error:
                raise RuntimeError("TRANSLATOR_CANCELLED")
            return ""
        if (not self.is_running()) or self.login_mode_active:
            if raise_on_error:
                raise RuntimeError(
                    "[LOGIN_REQUIRED] 전용 브라우저 세션이 준비되지 않았거나 로그인 대기 중입니다."
                )
            return ""
        if self.provider in ("claude", "chatgpt") and self._main_stream_active:
            self._log(f"ℹ️ [{self._provider_name_kr()} Web] 메인 대화 스트리밍 중이어서 보조 탭 작업을 건너뜁니다.")
            if raise_on_error:
                raise RuntimeError("TRANSLATOR_MAIN_STREAM_BUSY")
            return ""

        if self.provider == "gemini":
            eff_model, eff_level = split_legacy_browser_model(model_code, thinking_level)
        else:
            eff_model = (model_code or get_provider_default_browser_model(self.provider)).strip()
            eff_level = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        eff_timeout = max(20.0, float(timeout_sec or 45.0))

        # Route heavy Studio tasks through dedicated multi-window worker pool when available (Step 6)
        pool_runner = getattr(self, "_run_background_prompt_via_pool", None)
        if use_worker_pool and self.provider == "gemini" and callable(pool_runner):
            return pool_runner(
                prompt=clean_prompt,
                model_code=eff_model,
                thinking_level=eff_level,
                timeout_sec=eff_timeout,
                fresh_chat=fresh_chat,
                settle_idle_ms=settle_idle_ms,
                min_stable_polls=min_stable_polls,
                raise_on_partial_timeout=raise_on_partial_timeout,
                cancel_event=cancel_event,
                early_end_sentinel=early_end_sentinel,
                raise_on_error=raise_on_error,
            )

        selectors = self._load_active_selectors()
        target_url = validate_provider_url(selectors.get("url"), provider=self.provider)
        for attempt in range(2):
            if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                if raise_on_error:
                    raise RuntimeError("TRANSLATOR_CANCELLED")
                return ""
            submitted_this_attempt = False
            try:
                cdp = self._ensure_translator_cdp(cancel_event=cancel_event)
                with self._trans_lock:
                    if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                        if raise_on_error:
                            raise RuntimeError("TRANSLATOR_CANCELLED")
                        return ""
                    if self.provider in ("claude", "chatgpt") and self._main_stream_active:
                        if raise_on_error:
                            raise RuntimeError("TRANSLATOR_MAIN_STREAM_BUSY")
                        return ""
                    if self._trans_fresh_ready:
                        # Brand-new tab is already cleanly loaded on Gemini home: skip redundant 4-6s reload!
                        self._trans_fresh_ready = False
                    elif fresh_chat or self._trans_turn_count >= 12:
                        used_spa = False
                        if self.provider == "gemini" and self._trans_spa_turns < 8:
                            used_spa = self._try_spa_new_chat_on_cdp(cdp, selectors, cancel_event=cancel_event)
                            if used_spa:
                                self._trans_spa_turns += 1
                        if not used_spa:
                            reload_st = self._hard_reload_tab_on_cdp(
                                cdp, selectors, target_url, cancel_event=cancel_event
                            )
                            if reload_st == "CANCELLED":
                                self._trans_spa_turns = 99
                                if raise_on_error:
                                    raise RuntimeError("TRANSLATOR_CANCELLED")
                                return ""
                            if reload_st in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                                self._close_translator_target()
                                if raise_on_error:
                                    raise RuntimeError(f"[{reload_st}] {self._provider_name_kr()} 로그인 또는 보안 확인이 필요합니다.")
                                return ""
                            if reload_st == "TIMEOUT":
                                self._close_translator_target()
                                if attempt == 0 and not (
                                    self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set()
                                ):
                                    continue
                                if raise_on_error:
                                    raise TimeoutError(
                                        f"[RESPONSE_TIMEOUT] 백그라운드 {self._provider_name_kr()} 보조 탭 새로고침 시간 초과"
                                    )
                                return ""
                            self._trans_spa_turns = 0
                        self._trans_turn_count = 0

                    if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                        self._trans_spa_turns = 99
                        if raise_on_error:
                            raise RuntimeError("TRANSLATOR_CANCELLED")
                        return ""

                    self._select_web_model_on_cdp(cdp, eff_model, eff_level)
                    submitted_this_attempt = True
                    raw_out = self._run_cdp_prompt(
                        cdp,
                        selectors,
                        clean_prompt,
                        timeout_sec=eff_timeout,
                        cancel_event=cancel_event,
                        settle_idle_ms=settle_idle_ms,
                        min_stable_polls=min_stable_polls,
                        raise_on_partial_timeout=raise_on_partial_timeout,
                        thinking_level=eff_level,
                        early_end_sentinel=early_end_sentinel,
                        check_main_abort=False,
                    )
                    if self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set():
                        self._trans_spa_turns = 99
                        if raise_on_error:
                            raise RuntimeError("TRANSLATOR_CANCELLED")
                        return ""
                    # Mark helper tab dirty so subsequent subtitle translation starts fresh
                    self._trans_turn_count = 24
                    return (raw_out or "").strip()
            except TimeoutError as exc:
                # NEVER silently double-retry a 300s timeout (prevents 300s -> 615s hang)!
                self._trans_spa_turns = 99  # Force clean hard reload next turn
                if raise_on_error:
                    raise
                self._log(f"⚠️ [{self._provider_name_kr()} Web] 백그라운드 프롬프트 시간 초과: {_scrub_secrets(exc)}")
                return ""
            except RuntimeError as exc:
                err_s = str(exc)
                if any(
                    tok in err_s
                    for tok in (
                        "TRANSLATOR_LOGIN_REQUIRED",
                        "TRANSLATOR_CANCELLED",
                        "TRANSLATOR_MAIN_STREAM_BUSY",
                        "[LOGIN_REQUIRED]",
                        "[CHALLENGE_REQUIRED]",
                        "[PROVIDER_ERROR]",
                    )
                ):
                    if "TRANSLATOR_MAIN_STREAM_BUSY" not in err_s and "[PROVIDER_ERROR]" not in err_s:
                        self._close_translator_target()
                    if raise_on_error:
                        raise
                    return ""
                if (
                    attempt == 0
                    and (not submitted_this_attempt)
                    and not (self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set())
                    and (self._trans_cdp is not None or self._trans_target_id)
                ):
                    self._close_translator_target()
                    continue
                if raise_on_error:
                    raise
                return ""
            except Exception as exc:
                if (
                    attempt == 0
                    and (not submitted_this_attempt)
                    and not (self._is_aborted(cancel_event, check_main_abort=False) or self._bg_shutdown_event.is_set())
                    and (self._trans_cdp is not None or self._trans_target_id)
                ):
                    self._close_translator_target()
                    continue
                if raise_on_error:
                    raise RuntimeError(_scrub_secrets(str(exc))) from exc
                return ""
        return ""

    def send_and_stream(
        self,
        text: str,
        on_sentence: Callable[[str, bool], None],
        cancel_event: threading.Event | None = None,
        browser_model: str | None = None,
        thinking_level: str | None = None,
        bilingual_inline: bool = False,
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None = None,
        use_japanese_lock: bool = False,
        use_korean_lock: bool = False,
        persona_refresh_block: str = "",
        persona_anchor_fallback: str = "",
        is_prime_turn: bool = False,
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        study_visual_cb: Callable[[dict[str, Any]], None] | None = None,
        enable_study_visual_filter: bool = False,
        persona_anchor: str = "",
        char_data: dict[str, Any] | None = None,
        force_refresh: bool = False,
        drift_correction_note: str = "",
        prime_full_sys: str = "",
        memory_delta: str = "",
        notebook_name: str = "",
    ) -> str:
        """
        Inject `text` via CDP Input.insertText (no innerHTML / TrustedHTML violation),
        submit via selectors.json, and stream newly added sentences via DOM MutationObserver.
        """
        if cancel_event is not None and cancel_event.is_set():
            return ""
        with self._io_lock:
            self._abort_event.clear()
            self._last_turn_register_drift = None
            self._reprimed_on_reconnect = False
            self._last_cdp_submitted = False
            if self._is_aborted(cancel_event):
                return ""
            if browser_model is not None or thinking_level is not None:
                m_in = browser_model if browser_model is not None else self.selected_model_code
                l_in = thinking_level if thinking_level is not None else self.selected_thinking_level
                if self.provider == "gemini":
                    self.selected_model_code, self.selected_thinking_level = split_legacy_browser_model(m_in, l_in)
                else:
                    self.selected_model_code = (m_in or get_provider_default_browser_model(self.provider)).strip()
                    self.selected_thinking_level = l_in if l_in in ("low", "medium", "high", "xhigh") else "low"
            if self._cdp is None or not self.is_running() or self.login_mode_active:
                ok, reason = self.ensure_ready_and_check_login(
                    show_if_ready=self.window_visible,
                    cancel_event=cancel_event,
                    _clear_abort=False,
                )
                if not ok:
                    if reason == "CANCELLED":
                        return ""
                    if reason == "CHALLENGE_REQUIRED":
                        raise RuntimeError(
                            f"[CHALLENGE_REQUIRED] {self._provider_name_kr()} 보안 확인(Cloudflare)이 필요합니다. 열린 브라우저 창에서 확인을 완료해 주세요."
                        )
                    if reason == "LOGIN_REQUIRED":
                        raise RuntimeError(
                            f"[LOGIN_REQUIRED] {self._provider_name_kr()} 로그인이 필요합니다. 열린 브라우저 창에서 로그인을 완료해 주세요."
                        )
                    raise RuntimeError(f"{self._provider_name_kr()} 브라우저가 준비되지 않았습니다 ({reason})")

            assert self._cdp is not None
            selectors = self._load_active_selectors()
            self._select_web_model_on_cdp(self._cdp, self.selected_model_code, self.selected_thinking_level)
            prompt_timeout = 120.0 if self.selected_thinking_level in ("high", "xhigh") else 95.0
            clean_nb_req = str(notebook_name or "").strip() if self.provider == "gemini" else ""
            if clean_nb_req or self._thread_notebook_name:
                prompt_timeout = max(prompt_timeout, 135.0)

            was_primed_before = bool(self._conversation_primed)
            is_prime_turn_eff = bool(is_prime_turn)
            eff_anchor = (persona_anchor or persona_anchor_fallback or "").strip()
            next_turn = 1 if is_prime_turn_eff else (self._thread_turn_count + 1)
            effective_text = text
            clean_drift_note = (drift_correction_note or "").strip()
            if clean_drift_note and clean_drift_note not in effective_text:
                effective_text = f"{clean_drift_note}\n\n{effective_text}"

            scheduled_refresh = (
                (not is_prime_turn_eff)
                and next_turn >= PERSONA_REFRESH_INTERVAL_TURNS
                and (next_turn % PERSONA_REFRESH_INTERVAL_TURNS == 0)
            )
            should_refresh = (not is_prime_turn_eff) and (
                scheduled_refresh or bool(force_refresh) or self._pending_refresh_carryover
            )
            if should_refresh:
                refresh_txt = _build_effective_refresh_block(
                    persona_refresh_block,
                    eff_anchor,
                    next_turn,
                )
                if refresh_txt and (not _has_persona_refresh_header(effective_text)) and (refresh_txt not in effective_text):
                    effective_text = f"{refresh_txt}\n\n{effective_text}"
                clean_mem_delta = (memory_delta or "").strip()
                if clean_mem_delta and clean_mem_delta not in effective_text:
                    effective_text = f"{clean_mem_delta}\n\n{effective_text}"
                self._pending_refresh_carryover = True

            eff_img_bytes, eff_img_mime = (
                _normalize_vision_image(image_bytes, image_mime)
                if self.provider == "gemini"
                else (None, "image/jpeg")
            )
            cdp_img_kwargs: dict[str, Any] = {}
            if eff_img_bytes is not None:
                cdp_img_kwargs["image_bytes"] = eff_img_bytes
                cdp_img_kwargs["image_mime"] = eff_img_mime

            bilingual_active = bool(bilingual_inline and on_sentence_pair is not None)
            ko_lock_eff = bool(use_korean_lock and not use_japanese_lock)
            splitter = (
                BilingualSentenceStreamParser()
                if bilingual_active
                else IncrementalSentenceSplitter(
                    japanese_only=bool(use_japanese_lock),
                    korean_only=ko_lock_eff,
                )
            )
            visual_filter = _create_study_visual_filter(bool(enable_study_visual_filter))
            emitted_parts: list[str] = []
            parsed_visuals: list[dict[str, Any]] = []
            is_first = True
            last_raw_text = ""

            def _feed_splitter_delta(chunk: str) -> None:
                nonlocal is_first
                if not chunk:
                    return
                if bilingual_active:
                    assert isinstance(splitter, BilingualSentenceStreamParser)
                    assert on_sentence_pair is not None
                    for jp_sent, kr_fut in splitter.feed_delta(chunk):
                        on_sentence_pair(jp_sent, kr_fut, is_first)
                        emitted_parts.append(jp_sent)
                        is_first = False
                else:
                    assert isinstance(splitter, IncrementalSentenceSplitter)
                    for sent in splitter.feed_delta(chunk):
                        on_sentence(sent, is_first)
                        emitted_parts.append(sent)
                        is_first = False

            def _handle_progress(cur_text: str) -> None:
                nonlocal is_first, last_raw_text
                if cur_text:
                    last_raw_text = cur_text
                visible_text = (
                    visual_filter.feed_full(cur_text)
                    if (visual_filter is not None and cur_text)
                    else cur_text
                )
                if not visible_text:
                    return
                if bilingual_active:
                    assert isinstance(splitter, BilingualSentenceStreamParser)
                    assert on_sentence_pair is not None
                    for jp_sent, kr_fut in splitter.feed(visible_text):
                        on_sentence_pair(jp_sent, kr_fut, is_first)
                        emitted_parts.append(jp_sent)
                        is_first = False
                else:
                    assert isinstance(splitter, IncrementalSentenceSplitter)
                    for sent in splitter.feed(visible_text):
                        on_sentence(sent, is_first)
                        emitted_parts.append(sent)
                        is_first = False

            def _finalize_visual_filter(raw_final_text: str) -> list[dict[str, Any]]:
                if visual_filter is None:
                    return []
                if raw_final_text and raw_final_text != last_raw_text:
                    _handle_progress(raw_final_text)
                try:
                    tail_safe, visuals = visual_filter.finalize()
                except Exception:
                    tail_safe, visuals = "", []
                if tail_safe:
                    if splitter._last_seen_full and tail_safe.startswith(splitter._last_seen_full):
                        extra_delta = tail_safe[len(splitter._last_seen_full) :]
                        splitter._last_seen_full = tail_safe
                    else:
                        extra_delta = tail_safe
                    if extra_delta:
                        _feed_splitter_delta(extra_delta)
                if (not visuals) and raw_final_text and "[study_visual]" in raw_final_text.lower():
                    try:
                        from src.screen_vision.prompts import strip_study_visual_blocks

                        _, fallback_visuals = strip_study_visual_blocks(raw_final_text)
                        if fallback_visuals:
                            visuals = list(fallback_visuals)
                    except Exception:
                        pass
                return list(visuals or [])

            def _flush_splitter() -> None:
                nonlocal is_first
                if bilingual_active:
                    assert isinstance(splitter, BilingualSentenceStreamParser)
                    assert on_sentence_pair is not None
                    for jp_sent, kr_fut in splitter.flush():
                        on_sentence_pair(jp_sent, kr_fut, is_first)
                        emitted_parts.append(jp_sent)
                        is_first = False
                else:
                    assert isinstance(splitter, IncrementalSentenceSplitter)
                    for tail in splitter.flush():
                        on_sentence(tail, is_first)
                        emitted_parts.append(tail)
                        is_first = False

            def _is_non_reconnectable_browser_error(exc: Exception) -> bool:
                msg = str(exc or "")
                if "UNTRUSTED_ORIGIN" in msg and not emitted_parts:
                    return False
                if any(
                    tok in msg
                    for tok in (
                        "[CHALLENGE_REQUIRED]",
                        "[LOGIN_REQUIRED]",
                        "[PROVIDER_ERROR]",
                        "[RESPONSE_TIMEOUT]",
                        "[BROWSER_PROFILE_LOCKED]",
                        "입력창을 찾지 못했습니다",
                    )
                ):
                    return True
                return bool(emitted_parts)

            lost_thread_unprimed = False
            self._main_stream_active = True
            try:
                attach_nb_this_turn = (
                    clean_nb_req
                    if (clean_nb_req and (is_prime_turn_eff or clean_nb_req != self._thread_notebook_name))
                    else ""
                )
                nb_active_flag = bool(clean_nb_req or self._thread_notebook_name)
                try:
                    raw_out = self._run_cdp_prompt(
                        self._cdp,
                        selectors,
                        effective_text,
                        timeout_sec=prompt_timeout,
                        cancel_event=cancel_event,
                        on_progress=_handle_progress,
                        thinking_level=self.selected_thinking_level,
                        notebook_name=attach_nb_this_turn,
                        notebook_active_in_thread=nb_active_flag,
                        **cdp_img_kwargs,
                    )
                    if clean_nb_req and (not self._is_aborted(cancel_event)) and (self._last_cdp_submitted or raw_out):
                        self._thread_notebook_name = clean_nb_req
                except Exception as first_exc:
                    if isinstance(first_exc, (RuntimeError, TimeoutError)) and _is_non_reconnectable_browser_error(
                        first_exc
                    ):
                        raise
                    if self._is_aborted(cancel_event):
                        if self._last_cdp_submitted or emitted_parts or last_raw_text:
                            self._thread_turn_count = next_turn
                        return ""
                    ok, reason = self.ensure_ready_and_check_login(
                        show_if_ready=self.window_visible,
                        cancel_event=cancel_event,
                        _clear_abort=False,
                    )
                    if not ok:
                        if reason == "CANCELLED":
                            return ""
                        if reason == "CHALLENGE_REQUIRED":
                            raise RuntimeError(
                                f"[CHALLENGE_REQUIRED] {self._provider_name_kr()} 보안 확인(Cloudflare)이 필요합니다. 열린 브라우저 창에서 확인을 완료해 주세요."
                            )
                        if reason == "LOGIN_REQUIRED":
                            raise RuntimeError(
                                f"[LOGIN_REQUIRED] {self._provider_name_kr()} 로그인이 필요합니다. 열린 브라우저 창에서 로그인을 완료해 주세요."
                            )
                        raise RuntimeError(f"{self._provider_name_kr()} 브라우저 재연결 실패 ({reason})")
                    assert self._cdp is not None
                    splitter.reset()
                    if visual_filter is not None:
                        visual_filter.reset()
                    emitted_parts.clear()
                    parsed_visuals.clear()
                    is_first = True
                    last_raw_text = ""
                    self._last_cdp_submitted = False
                    self._select_web_model_on_cdp(self._cdp, self.selected_model_code, self.selected_thinking_level)

                    retry_text = effective_text
                    if not is_prime_turn_eff:
                        lost_thread = (not self._conversation_primed) or (not self._has_active_thread_locked())
                        if lost_thread:
                            clean_prime_sys = (prime_full_sys or "").strip()
                            if clean_prime_sys:
                                retry_text = (
                                    f"{clean_prime_sys}\n\n{text}"
                                    if clean_prime_sys not in text
                                    else text
                                )
                                next_turn = 1
                                is_prime_turn_eff = True
                                self._reprimed_on_reconnect = True
                                self._log(
                                    f"[{self._provider_name_kr()} Web] 재연결 후 새 대화창 감지 → 전체 페르소나+최신 기억 자동 재프라이밍"
                                )
                            else:
                                lost_thread_unprimed = True
                    else:
                        self._reprimed_on_reconnect = True

                    retry_nb = clean_nb_req if (clean_nb_req and (is_prime_turn_eff or clean_nb_req != self._thread_notebook_name)) else ""
                    raw_out = self._run_cdp_prompt(
                        self._cdp,
                        selectors,
                        retry_text,
                        timeout_sec=prompt_timeout,
                        cancel_event=cancel_event,
                        on_progress=_handle_progress,
                        thinking_level=self.selected_thinking_level,
                        notebook_name=retry_nb,
                        notebook_active_in_thread=nb_active_flag,
                        **cdp_img_kwargs,
                    )
                    if clean_nb_req and (not self._is_aborted(cancel_event)) and (self._last_cdp_submitted or raw_out):
                        self._thread_notebook_name = clean_nb_req

                if self._is_aborted(cancel_event):
                    if self._last_cdp_submitted or emitted_parts or last_raw_text:
                        self._thread_turn_count = next_turn
                    splitter.reset()
                    if visual_filter is not None:
                        visual_filter.reset()
                    return ""

                raw_unstripped = raw_out or last_raw_text or ""
                raw_text = raw_unstripped.strip()
                parsed_visuals = _finalize_visual_filter(raw_unstripped)
                clean_raw_text = _strip_study_visual_for_storage(raw_text)

                defer_bilingual = (
                    bilingual_active
                    and (not emitted_parts)
                    and bool(clean_raw_text)
                    and (not _BILINGUAL_SEP_RE.search(clean_raw_text))
                )
                reply_lang_eff = _resolve_drift_reply_lang(
                    clean_raw_text,
                    use_japanese_lock=use_japanese_lock,
                    use_korean_lock=ko_lock_eff,
                )
                pre_emit_drift_res: dict[str, Any] | None = None
                if (
                    (not emitted_parts)
                    and (not defer_bilingual)
                    and bool(char_data)
                    and bool(clean_raw_text)
                    and (
                        not _needs_japanese_repair_retry(
                            clean_raw_text,
                            "",
                            use_japanese_lock=use_japanese_lock,
                            bilingual_active=bilingual_active,
                        )
                    )
                    and (
                        not _needs_korean_repair_retry(
                            clean_raw_text,
                            "",
                            use_korean_lock=ko_lock_eff,
                        )
                    )
                ):
                    cand_drift = detect_register_drift(
                        clean_raw_text,
                        char_data,
                        reply_lang_eff,
                        bilingual=bilingual_active,
                    )
                    if cand_drift.get("drifted"):
                        pre_emit_drift_res = cand_drift

                if not defer_bilingual and not (pre_emit_drift_res and pre_emit_drift_res.get("drifted")):
                    _flush_splitter()
                emitted_text = " ".join(emitted_parts).strip()

                did_repair = False
                # 1-shot self-healing retry (max 1 retry total per turn: language/format lock OR pre-emit register drift)
                if (
                    (not self._is_aborted(cancel_event))
                    and _needs_japanese_repair_retry(
                        clean_raw_text,
                        emitted_text,
                        use_japanese_lock=use_japanese_lock,
                        bilingual_active=bilingual_active,
                    )
                ):
                    did_repair = True
                    self._log(
                        f"[{self._provider_name_kr()} Web] 일본어 출력 이탈 감지 → 1회 자동 교정 재전송 (raw={clean_raw_text[:60]!r})"
                    )
                    splitter.reset()
                    if visual_filter is not None:
                        visual_filter.reset()
                    emitted_parts.clear()
                    parsed_visuals.clear()
                    is_first = True
                    last_raw_text = ""
                    repair_prompt = _build_japanese_repair_prompt(
                        bad_reply=clean_raw_text,
                        bilingual_inline=bilingual_active,
                        persona_anchor=eff_anchor,
                        char_data=char_data,
                    )
                    repair_raw = self._run_cdp_prompt(
                        self._cdp,
                        selectors,
                        repair_prompt,
                        timeout_sec=prompt_timeout,
                        cancel_event=cancel_event,
                        on_progress=_handle_progress,
                        thinking_level=self.selected_thinking_level,
                    )
                    if self._is_aborted(cancel_event):
                        self._thread_turn_count = next_turn + 1
                        splitter.reset()
                        if visual_filter is not None:
                            visual_filter.reset()
                        return ""
                    raw_unstripped = repair_raw or last_raw_text or ""
                    raw_text = raw_unstripped.strip()
                    parsed_visuals = _finalize_visual_filter(raw_unstripped)
                    _flush_splitter()
                    emitted_text = " ".join(emitted_parts).strip()
                    clean_raw_text = _strip_study_visual_for_storage(raw_text)
                elif (
                    (not self._is_aborted(cancel_event))
                    and _needs_korean_repair_retry(
                        clean_raw_text,
                        emitted_text,
                        use_korean_lock=ko_lock_eff,
                    )
                ):
                    did_repair = True
                    self._log(
                        f"[{self._provider_name_kr()} Web] 한국어 출력 이탈 감지 → 1회 자동 교정 재전송 (raw={clean_raw_text[:60]!r})"
                    )
                    splitter.reset()
                    if visual_filter is not None:
                        visual_filter.reset()
                    emitted_parts.clear()
                    parsed_visuals.clear()
                    is_first = True
                    last_raw_text = ""
                    repair_prompt = _build_korean_repair_prompt(
                        bad_reply=clean_raw_text,
                        persona_anchor=eff_anchor,
                        char_data=char_data,
                    )
                    repair_raw = self._run_cdp_prompt(
                        self._cdp,
                        selectors,
                        repair_prompt,
                        timeout_sec=prompt_timeout,
                        cancel_event=cancel_event,
                        on_progress=_handle_progress,
                        thinking_level=self.selected_thinking_level,
                    )
                    if self._is_aborted(cancel_event):
                        self._thread_turn_count = next_turn + 1
                        splitter.reset()
                        if visual_filter is not None:
                            visual_filter.reset()
                        return ""
                    raw_unstripped = repair_raw or last_raw_text or ""
                    raw_text = raw_unstripped.strip()
                    parsed_visuals = _finalize_visual_filter(raw_unstripped)
                    _flush_splitter()
                    emitted_text = " ".join(emitted_parts).strip()
                    clean_raw_text = _strip_study_visual_for_storage(raw_text)
                elif (
                    (not self._is_aborted(cancel_event))
                    and pre_emit_drift_res is not None
                    and pre_emit_drift_res.get("drifted")
                    and (not emitted_parts)
                ):
                    did_repair = True
                    self._log(
                        f"[{self._provider_name_kr()} Web] 송출 전 화법 이탈 감지 → 1회 자동 교정 재전송 "
                        f"({pre_emit_drift_res.get('expected')} vs {pre_emit_drift_res.get('observed')})"
                    )
                    splitter.reset()
                    if visual_filter is not None:
                        visual_filter.reset()
                    emitted_parts.clear()
                    parsed_visuals.clear()
                    is_first = True
                    last_raw_text = ""
                    repair_prompt = _build_register_repair_prompt(
                        clean_raw_text,
                        pre_emit_drift_res,
                        reply_lang=reply_lang_eff,
                        bilingual_inline=bilingual_active,
                        persona_anchor=eff_anchor,
                        char_data=char_data,
                    )
                    repair_raw = self._run_cdp_prompt(
                        self._cdp,
                        selectors,
                        repair_prompt,
                        timeout_sec=prompt_timeout,
                        cancel_event=cancel_event,
                        on_progress=_handle_progress,
                        thinking_level=self.selected_thinking_level,
                    )
                    if self._is_aborted(cancel_event):
                        self._thread_turn_count = next_turn + 1
                        splitter.reset()
                        if visual_filter is not None:
                            visual_filter.reset()
                        return ""
                    raw_unstripped = repair_raw or last_raw_text or ""
                    raw_text = raw_unstripped.strip()
                    parsed_visuals = _finalize_visual_filter(raw_unstripped)
                    _flush_splitter()
                    emitted_text = " ".join(emitted_parts).strip()
                    clean_raw_text = _strip_study_visual_for_storage(raw_text)

                failed_lang_lock = (
                    use_japanese_lock
                    and _needs_japanese_repair_retry(
                        clean_raw_text,
                        emitted_text,
                        use_japanese_lock=True,
                        bilingual_active=bilingual_active,
                    )
                ) or (
                    ko_lock_eff
                    and _needs_korean_repair_retry(
                        clean_raw_text,
                        emitted_text,
                        use_korean_lock=True,
                    )
                )

                if (not self._is_aborted(cancel_event)) and (not failed_lang_lock) and char_data and clean_raw_text:
                    final_lang = _resolve_drift_reply_lang(
                        clean_raw_text,
                        use_japanese_lock=use_japanese_lock,
                        use_korean_lock=ko_lock_eff,
                    )
                    drift_final = detect_register_drift(
                        clean_raw_text,
                        char_data,
                        final_lang,
                        bilingual=bilingual_active,
                    )
                    if pre_emit_drift_res and pre_emit_drift_res.get("drifted") and did_repair:
                        if not drift_final.get("drifted"):
                            self._last_turn_register_drift = {
                                **drift_final,
                                "drifted": False,
                                "repaired": True,
                                "initial_drift": pre_emit_drift_res,
                            }
                        else:
                            self._last_turn_register_drift = {
                                **drift_final,
                                "drifted": True,
                                "repaired": False,
                                "retry_failed": True,
                            }
                    elif drift_final.get("drifted"):
                        self._last_turn_register_drift = {
                            **drift_final,
                            "drifted": True,
                            "repaired": False,
                            "already_streamed": bool(emitted_parts),
                        }
                        self._log(
                            f"[{self._provider_name_kr()} Web] 화법 이탈 감지(다음 턴 교정 예약): "
                            f"expected={drift_final.get('expected')} observed={drift_final.get('observed')}"
                        )
                    else:
                        self._last_turn_register_drift = drift_final

                succeeded = (not failed_lang_lock) and bool(clean_raw_text or emitted_text or parsed_visuals)
                if succeeded:
                    if not lost_thread_unprimed:
                        self._conversation_primed = True
                    elif not was_primed_before:
                        self._conversation_primed = False
                    self._thread_turn_count = (next_turn + 1) if did_repair else next_turn
                    if should_refresh:
                        self._pending_refresh_carryover = False
                else:
                    if did_repair:
                        self._thread_turn_count = next_turn + 1
                    elif self._last_cdp_submitted or clean_raw_text:
                        self._thread_turn_count = next_turn

                if (not self._is_aborted(cancel_event)) and (not failed_lang_lock) and parsed_visuals:
                    _dispatch_study_visuals(study_visual_cb, parsed_visuals, log_fn=self._log)

                return " ".join(emitted_parts).strip()
            finally:
                self._main_stream_active = False
                # Guarantee any open BilingualSentenceStreamParser Future is resolved on error/abort
                splitter.reset()
                if visual_filter is not None:
                    visual_filter.reset()

    def close(self) -> None:
        self.abort_active_prompt()
        with self._io_lock:
            self._terminate_proc(graceful=True)
            self._abort_event.clear()
            self._bg_shutdown_event.clear()



class GeminiSessionManager:
    """Unified multi-provider (Gemini / Claude / ChatGPT) facade switching between Browser and Official API."""

    def __init__(
        self,
        app_root: Path | None = None,
        http_client: httpx.Client | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        self.browser = BrowserGeminiBackend(app_root=app_root, log_cb=log_cb)
        self.api = OfficialGeminiApiBackend(http_client=http_client, log_cb=log_cb)
        self.claude_api = OfficialClaudeApiBackend(http_client=http_client, log_cb=log_cb)
        self.openai_api = OfficialOpenAIApiBackend(http_client=http_client, log_cb=log_cb)
        self._primed_signature = ""
        self._primed_bilingual = False
        self._memory_context_override: str | None = None
        self._memory_context_sent_browser = ""
        self._pending_memory_delta_browser = ""
        self._study_toc_sent_browser = ""
        self._active_memory_sig = ""
        self._force_refresh_next_turn = False
        self._pending_drift_correction_note = ""
        self._last_turn_register_drift: dict[str, Any] | None = None

    @property
    def last_turn_register_drift(self) -> dict[str, Any] | None:
        return dict(self._last_turn_register_drift) if isinstance(self._last_turn_register_drift, dict) else None

    def update_memory_context(self, text: str) -> None:
        """Update mid-call memory context live (API uses on next turn; Browser attaches <=600-char delta on refresh & uses latest on re-prime)."""
        clean = (text or "").strip()
        self._memory_context_override = clean
        if not clean:
            self._pending_memory_delta_browser = ""
            return
        self._pending_memory_delta_browser = _build_compact_memory_delta(
            clean,
            self._memory_context_sent_browser,
            max_chars=600,
        )

    def _resolve_memory_context_for_sig(self, sig: str, fallback_memory: str) -> str:
        """Resolve effective memory context for `sig`, clearing stale overrides when switching to a different persona signature."""
        clean_fallback = (fallback_memory or "").strip()
        if self._active_memory_sig and self._active_memory_sig != sig:
            self._memory_context_override = None
            self._memory_context_sent_browser = ""
            self._pending_memory_delta_browser = ""
            self._study_toc_sent_browser = ""
            self._force_refresh_next_turn = False
            self._pending_drift_correction_note = ""
        self._active_memory_sig = sig
        if self._memory_context_override is not None:
            return self._memory_context_override
        return clean_fallback

    def get_api_backend(self, provider: str = "gemini") -> Any:
        p = normalize_ai_provider(provider)
        if p == "claude":
            return self.claude_api
        if p == "chatgpt":
            return self.openai_api
        return self.api

    def abort_active_prompt(self) -> None:
        """Cooperatively abort any in-flight browser prompt, boot, navigation, or model sync."""
        self.browser.abort_active_prompt()

    def is_provider_active(self, provider: str) -> bool:
        """Lock-free check whether the isolated browser is already running for `provider`."""
        return self.browser.is_provider_active(provider)

    def ensure_ready_and_check_login(
        self,
        show_if_ready: bool = False,
        allow_interactive_login: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        if cancel_event is not None:
            try:
                return self.browser.ensure_ready_and_check_login(
                    show_if_ready=show_if_ready,
                    allow_interactive_login=allow_interactive_login,
                    cancel_event=cancel_event,
                )
            except TypeError:
                pass
        return self.browser.ensure_ready_and_check_login(
            show_if_ready=show_if_ready,
            allow_interactive_login=allow_interactive_login,
        )

    def complete_interactive_login(self, cancel_event: threading.Event | None = None) -> tuple[bool, str]:
        if cancel_event is not None:
            try:
                return self.browser.complete_interactive_login(cancel_event=cancel_event)
            except TypeError:
                pass
        return self.browser.complete_interactive_login()

    def start_new_chat(self, force: bool = False, cancel_event: threading.Event | None = None) -> None:
        if cancel_event is not None:
            try:
                if force:
                    self.browser.start_new_chat(force=True, cancel_event=cancel_event)
                else:
                    self.browser.start_new_chat(cancel_event=cancel_event)
                return
            except TypeError:
                pass
        if force:
            try:
                self.browser.start_new_chat(force=True)
                return
            except TypeError:
                pass
        self.browser.start_new_chat()

    def set_provider(self, provider: str, browser_model: str | None = None) -> bool:
        """Switch active AI provider across browser session and invalidate primed state if changed."""
        changed = self.browser.set_provider(provider, model_code=browser_model)
        if changed:
            self.invalidate_session()
        return changed

    def reload_selectors(self) -> dict[str, Any]:
        """Reload selectors from `app_paths.get_selectors_path()` without touching BrowserProfile."""
        return self.browser.reload_selectors()

    def invalidate_session(self) -> None:
        """Mark any primed chat session as stale so the next turn opens a fresh conversation (preserves mid-call memory override for same-character login recovery)."""
        self._primed_signature = ""
        self._primed_bilingual = False
        self._memory_context_sent_browser = ""
        self._pending_memory_delta_browser = ""
        self._study_toc_sent_browser = ""
        self.browser.reset_thread_turn_count()

    def reset_conversation(self, backend_mode: str, system_prompt: str = "", provider: str = "gemini") -> None:
        p = normalize_ai_provider(provider)
        self.invalidate_session()
        self._memory_context_override = None
        self._active_memory_sig = ""
        self._force_refresh_next_turn = False
        self._pending_drift_correction_note = ""
        self._last_turn_register_drift = None
        if backend_mode == "api":
            self.get_api_backend(p).start_new_chat(system_prompt)
        else:
            self.browser.set_provider(p)
            self.browser.start_new_chat()

    def _persona_signature(
        self,
        backend_mode: str,
        persona_prompt: str,
        use_japanese_lock: bool,
        ko_style_guide: str,
        jp_beginner_coach: bool = False,
        use_korean_lock: bool = False,
        provider: str = "gemini",
        persona_variant: str = "official",
        variant_directive: str = "",
        character_dna_block: str = "",
        notebook_name: str = "",
    ) -> str:
        p = normalize_ai_provider(provider)
        pv = str(persona_variant or "official").strip().lower()
        clean_dna = (character_dna_block or "").strip()
        clean_nb = (notebook_name or "").strip() if (p == "gemini" and backend_mode != "api") else ""
        nb_part = f"|nb:{clean_nb}" if clean_nb else ""
        raw = (
            f"{p}|{backend_mode}|{pv}|{int(bool(use_japanese_lock))}|{int(bool(use_korean_lock))}|"
            f"{int(bool(jp_beginner_coach))}|{persona_prompt.strip()}|{clean_dna}|{variant_directive.strip()}|{ko_style_guide.strip()}{nb_part}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def prime_and_greet(
        self,
        backend_mode: str,
        api_key: str,
        api_model: str,
        persona_prompt: str,
        use_japanese_lock: bool,
        on_sentence: Callable[[str, bool], None],
        cancel_event: threading.Event | None = None,
        browser_model: str = "hydrogen",
        thinking_level: str = "low",
        bilingual_inline: bool = False,
        ko_style_guide: str = "",
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None = None,
        jp_beginner_coach: bool = False,
        use_korean_lock: bool = False,
        memory_context: str = "",
        provider: str = "gemini",
        persona_variant: str = "official",
        variant_directive: str = "",
        opening_instruction: str = "",
        temperature: float | None = None,
        character_dna_block: str = "",
        char_data: dict[str, Any] | None = None,
        study_library_toc: str = "",
        notebook_name: str = "",
    ) -> str:
        p = normalize_ai_provider(provider)
        eff_ko_lock = bool(use_korean_lock and not use_japanese_lock)
        eff_coach = bool(jp_beginner_coach and not eff_ko_lock)
        clean_study_toc = (study_library_toc or "").strip()
        clean_nb = (notebook_name or "").strip() if (p == "gemini" and backend_mode != "api") else ""
        sig = self._persona_signature(
            backend_mode,
            persona_prompt,
            use_japanese_lock,
            ko_style_guide,
            jp_beginner_coach=eff_coach,
            use_korean_lock=eff_ko_lock,
            provider=p,
            persona_variant=persona_variant,
            variant_directive=variant_directive,
            character_dna_block=character_dna_block,
            notebook_name=clean_nb,
        )
        clean_memory = self._resolve_memory_context_for_sig(sig, memory_context)
        default_temp = get_llm_temperature_for_variant(persona_variant)
        eff_temp = (
            _coerce_finite_float(temperature, default_temp, low=0.1, high=1.25)
            if temperature is not None
            else default_temp
        )
        full_sys = build_first_message_prompt(
            persona_prompt,
            use_japanese_lock=use_japanese_lock,
            bilingual_inline=bilingual_inline,
            ko_style_guide=ko_style_guide,
            jp_beginner_coach=eff_coach,
            use_korean_lock=eff_ko_lock,
            memory_context=clean_memory,
            variant_directive=variant_directive,
            character_dna_block=character_dna_block,
            study_library_toc=clean_study_toc,
            notebook_name=clean_nb,
        )
        # Invalidate prior signature until the new greeting succeeds so a failed/cancelled prime never skips persona setup
        self._primed_signature = ""
        self._primed_bilingual = False
        self._force_refresh_next_turn = False
        self._pending_drift_correction_note = ""
        self._last_turn_register_drift = None

        if use_japanese_lock:
            lang_hint = (
                " 반드시 모든 문장을 `일본어 대사 || 한국어 번역` 형식으로만 출력하라(왼쪽은 일본어 원작 화법, 오른쪽은 한국어 자막 가이드 화법 독립 적용)."
                if bilingual_inline
                else " 반드시 한국어 없이 100% 자연스러운 일본어 구어체 대사로만 말하라."
            )
        elif eff_ko_lock:
            lang_hint = " 반드시 일본어나 `||` 없이 캐릭터의 한국어 화법 DNA가 살아있는 100% 자연스러운 한국어 구어체 대사로만 말하라."
        else:
            lang_hint = ""

        reunion_hint = (
            " 위의 시간 맥락과 이전 기억이 있다면 억지로 나열하지 말고 자연스러울 때만 은은하게 한 가지 정도 녹여내거나 새로운 일상 화제로 반갑게 시작하라."
            if clean_memory
            else ""
        )

        opening_user = (opening_instruction or "").strip() or build_variant_opening_instruction(
            persona_variant,
            reunion_hint=reunion_hint,
            lang_hint=lang_hint,
            jp_coach=eff_coach,
        )
        if char_data and (not use_japanese_lock):
            cues = build_register_repair_cues(char_data, "ko")
            if cues.get("is_banmal_ko"):
                opening_user = _sanitize_opening_for_banmal(opening_user)

        if backend_mode == "api":
            api_backend = self.get_api_backend(p)
            api_backend.start_new_chat(full_sys)
            out = api_backend.send_and_stream(
                api_key=api_key,
                model=api_model,
                system_prompt=full_sys,
                text=opening_user,
                on_sentence=on_sentence,
                cancel_event=cancel_event,
                thinking_level=thinking_level,
                bilingual_inline=bilingual_inline,
                on_sentence_pair=on_sentence_pair,
                use_japanese_lock=use_japanese_lock,
                use_korean_lock=eff_ko_lock,
                temperature=eff_temp,
                char_data=char_data,
                is_prime_turn=True,
            )
            self._record_post_turn_state(
                api_backend,
                use_japanese_lock=use_japanese_lock,
                use_korean_lock=eff_ko_lock,
                bilingual_inline=bilingual_inline,
                char_data=char_data,
                is_api=True,
            )
            if out and (cancel_event is None or not cancel_event.is_set()):
                self._primed_signature = sig
                self._primed_bilingual = bool(bilingual_inline)
            return out

        self.browser.set_provider(p, model_code=browser_model)
        self.start_new_chat(cancel_event=cancel_event)
        first_msg = f"{full_sys}\n\n{opening_user}"
        out = self.browser.send_and_stream(
            first_msg,
            on_sentence=on_sentence,
            cancel_event=cancel_event,
            browser_model=browser_model,
            thinking_level=thinking_level,
            bilingual_inline=bilingual_inline,
            on_sentence_pair=on_sentence_pair,
            use_japanese_lock=use_japanese_lock,
            use_korean_lock=eff_ko_lock,
            is_prime_turn=True,
            char_data=char_data,
            prime_full_sys=full_sys,
            notebook_name=clean_nb,
        )
        self._record_post_turn_state(
            self.browser,
            use_japanese_lock=use_japanese_lock,
            use_korean_lock=eff_ko_lock,
            bilingual_inline=bilingual_inline,
            char_data=char_data,
            is_api=False,
        )
        if out and (cancel_event is None or not cancel_event.is_set()):
            self._primed_signature = sig
            self._primed_bilingual = bool(bilingual_inline)
            self._memory_context_sent_browser = clean_memory
            self._pending_memory_delta_browser = ""
            self._study_toc_sent_browser = clean_study_toc
        return out

    def _record_post_turn_state(
        self,
        backend: Any,
        *,
        use_japanese_lock: bool,
        use_korean_lock: bool,
        bilingual_inline: bool,
        char_data: dict[str, Any] | None,
        is_api: bool,
    ) -> None:
        """Read drift/fallback/re-prime telemetry from `backend` and schedule next-turn correction/refresh."""
        get_drift = getattr(backend, "get_last_turn_register_drift", None)
        drift_res = get_drift() if callable(get_drift) else None
        self._last_turn_register_drift = dict(drift_res) if isinstance(drift_res, dict) else None
        if isinstance(drift_res, dict) and drift_res.get("drifted"):
            rlang = "ko" if (use_korean_lock and not use_japanese_lock) else ("ja" if use_japanese_lock else ("ko" if drift_res.get("side") == "ko" else "ja"))
            self._pending_drift_correction_note = _build_next_turn_drift_correction_note(
                drift_res,
                reply_lang=rlang,
                bilingual_inline=bool(bilingual_inline and use_japanese_lock),
                char_data=char_data,
            )
            self._force_refresh_next_turn = True
        if is_api:
            consume_fb = getattr(backend, "consume_fallback_triggered", None)
            if callable(consume_fb) and consume_fb():
                self._force_refresh_next_turn = True
        else:
            consume_rp = getattr(backend, "consume_reprimed_on_reconnect", None)
            if callable(consume_rp) and consume_rp():
                self._force_refresh_next_turn = True

    def send_message(
        self,
        backend_mode: str,
        api_key: str,
        api_model: str,
        persona_prompt: str,
        use_japanese_lock: bool,
        user_text: str,
        on_sentence: Callable[[str, bool], None],
        cancel_event: threading.Event | None = None,
        browser_model: str = "hydrogen",
        thinking_level: str = "low",
        bilingual_inline: bool = False,
        ko_style_guide: str = "",
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None = None,
        jp_beginner_coach: bool = False,
        use_korean_lock: bool = False,
        memory_context: str = "",
        provider: str = "gemini",
        persona_variant: str = "official",
        variant_directive: str = "",
        persona_anchor: str = "",
        temperature: float | None = None,
        character_dna_block: str = "",
        persona_refresh_block: str = "",
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        study_visual_cb: Callable[[dict[str, Any]], None] | None = None,
        enable_study_visual_filter: bool = False,
        turn_prefix_addon: str = "",
        char_data: dict[str, Any] | None = None,
        study_library_toc: str = "",
        notebook_name: str = "",
    ) -> str:
        p = normalize_ai_provider(provider)
        eff_ko_lock = bool(use_korean_lock and not use_japanese_lock)
        eff_coach = bool(jp_beginner_coach and not eff_ko_lock)
        clean_study_toc = (study_library_toc or "").strip()
        clean_nb = (notebook_name or "").strip() if (p == "gemini" and backend_mode != "api") else ""
        eff_image_bytes = image_bytes if p == "gemini" else None
        eff_image_mime = image_mime if p == "gemini" else "image/jpeg"
        default_temp = get_llm_temperature_for_variant(persona_variant)
        eff_temp = (
            _coerce_finite_float(temperature, default_temp, low=0.1, high=1.25)
            if temperature is not None
            else default_temp
        )
        sig = self._persona_signature(
            backend_mode,
            persona_prompt,
            use_japanese_lock,
            ko_style_guide,
            jp_beginner_coach=eff_coach,
            use_korean_lock=eff_ko_lock,
            provider=p,
            persona_variant=persona_variant,
            variant_directive=variant_directive,
            character_dna_block=character_dna_block,
            notebook_name=clean_nb,
        )
        eff_memory = self._resolve_memory_context_for_sig(sig, memory_context)
        full_sys = build_first_message_prompt(
            persona_prompt,
            use_japanese_lock=use_japanese_lock,
            bilingual_inline=bilingual_inline,
            ko_style_guide=ko_style_guide,
            jp_beginner_coach=eff_coach,
            use_korean_lock=eff_ko_lock,
            memory_context=eff_memory,
            variant_directive=variant_directive,
            character_dna_block=character_dna_block,
            study_library_toc=clean_study_toc,
            notebook_name=clean_nb,
        )
        wrapped_user = wrap_user_turn_for_japanese_lock(
            user_text,
            use_japanese_lock=use_japanese_lock,
            bilingual_inline=bilingual_inline,
            jp_beginner_coach=eff_coach,
            use_korean_lock=eff_ko_lock,
            persona_anchor=persona_anchor,
            turn_prefix_addon=turn_prefix_addon,
        )
        clean_history_user = (user_text or "").strip() or _strip_turn_wrapper_for_history(wrapped_user)

        pending_drift_note = self._pending_drift_correction_note
        pending_force_refresh = bool(self._force_refresh_next_turn)

        if backend_mode == "api":
            api_backend = self.get_api_backend(p)
            needs_prime = self._primed_signature != sig
            bilingual_switched = (not needs_prime) and (self._primed_bilingual != bool(bilingual_inline))
            if needs_prime:
                api_backend.start_new_chat(full_sys)
                pending_drift_note = ""
                pending_force_refresh = False
            elif bilingual_switched:
                sanitize_fn = getattr(api_backend, "sanitize_history_for_bilingual_toggle", None)
                if callable(sanitize_fn):
                    sanitize_fn(bool(bilingual_inline))
                api_backend.update_system_prompt(full_sys)
            force_refresh_this_turn = (not needs_prime) and (pending_force_refresh or bilingual_switched)
            api_kwargs: dict[str, Any] = {
                "api_key": api_key,
                "model": api_model,
                "system_prompt": full_sys,
                "text": wrapped_user,
                "on_sentence": on_sentence,
                "cancel_event": cancel_event,
                "thinking_level": thinking_level,
                "bilingual_inline": bilingual_inline,
                "on_sentence_pair": on_sentence_pair,
                "use_japanese_lock": use_japanese_lock,
                "use_korean_lock": eff_ko_lock,
                "temperature": eff_temp,
                "history_user_text": clean_history_user,
                "persona_refresh_block": persona_refresh_block,
                "persona_anchor_fallback": persona_anchor,
                "persona_anchor": persona_anchor,
                "char_data": char_data,
                "force_refresh": force_refresh_this_turn,
                "drift_correction_note": pending_drift_note,
                "is_prime_turn": needs_prime,
            }
            if p == "gemini":
                api_kwargs["image_bytes"] = eff_image_bytes
                api_kwargs["image_mime"] = eff_image_mime
                api_kwargs["study_visual_cb"] = study_visual_cb
                api_kwargs["enable_study_visual_filter"] = enable_study_visual_filter
            out = api_backend.send_and_stream(**api_kwargs)
            cancelled = cancel_event is not None and cancel_event.is_set()
            if not cancelled:
                self._force_refresh_next_turn = False
                self._pending_drift_correction_note = ""
                self._record_post_turn_state(
                    api_backend,
                    use_japanese_lock=use_japanese_lock,
                    use_korean_lock=eff_ko_lock,
                    bilingual_inline=bilingual_inline,
                    char_data=char_data,
                    is_api=True,
                )
            if out and not cancelled:
                self._primed_signature = sig
                self._primed_bilingual = bool(bilingual_inline)
            return out

        self.browser.set_provider(p, model_code=browser_model)
        payload = wrapped_user
        thread_lost = (self._primed_signature == sig) and (not self.browser.has_active_thread())
        needs_prime = (self._primed_signature != sig) or thread_lost
        bilingual_switched = (not needs_prime) and (self._primed_bilingual != bool(bilingual_inline))
        if needs_prime:
            if not thread_lost:
                self.start_new_chat(cancel_event=cancel_event)
            payload = f"{full_sys}\n\n{wrapped_user}"
            pending_drift_note = ""
            pending_force_refresh = False
        elif bilingual_switched:
            if bilingual_inline:
                clean_guide = (ko_style_guide or "").strip()
                bilingual_rule = (
                    f"{BILINGUAL_STREAM_OUTPUT_RULE}\n\n{build_jp_coach_bilingual_addon()}"
                    if eff_coach
                    else BILINGUAL_STREAM_OUTPUT_RULE
                )
                switch_rule = (
                    f"{bilingual_rule}\n\n"
                    f"[`||` 오른쪽 한국어 번역 자막 전용 말투 가이드 — 왼쪽 일본어 원작 말투에는 절대 적용 금지(일본어·한국어 경어/반말 층위가 다른 캐릭터는 각 언어 원작 기준을 독립 유지)]\n"
                    f"{clean_guide}"
                    if clean_guide
                    else bilingual_rule
                )
            elif eff_ko_lock:
                switch_rule = KOREAN_VOICE_OUTPUT_LOCK
            elif use_japanese_lock:
                switch_rule = JAPANESE_VOICE_OUTPUT_LOCK
            else:
                switch_rule = ""
            payload = f"{switch_rule}\n\n{wrapped_user}" if switch_rule else wrapped_user

        if (not needs_prime) and (clean_study_toc != self._study_toc_sent_browser):
            if clean_study_toc:
                payload = f"{clean_study_toc}\n\n{payload}"
            else:
                self._study_toc_sent_browser = ""

        force_refresh_this_turn = (not needs_prime) and (pending_force_refresh or bilingual_switched)
        browser_mem_delta = "" if needs_prime else self._pending_memory_delta_browser
        next_browser_turn = 1 if needs_prime else (self.browser.get_thread_turn_count() + 1)
        will_refresh_browser = (not needs_prime) and (
            force_refresh_this_turn
            or (next_browser_turn >= PERSONA_REFRESH_INTERVAL_TURNS and next_browser_turn % PERSONA_REFRESH_INTERVAL_TURNS == 0)
            or bool(getattr(self.browser, "_pending_refresh_carryover", False))
        )
        out = self.browser.send_and_stream(
            payload,
            on_sentence=on_sentence,
            cancel_event=cancel_event,
            browser_model=browser_model,
            thinking_level=thinking_level,
            bilingual_inline=bilingual_inline,
            on_sentence_pair=on_sentence_pair,
            use_japanese_lock=use_japanese_lock,
            use_korean_lock=eff_ko_lock,
            persona_refresh_block=persona_refresh_block,
            persona_anchor_fallback=persona_anchor,
            is_prime_turn=needs_prime,
            image_bytes=eff_image_bytes,
            image_mime=eff_image_mime,
            study_visual_cb=study_visual_cb,
            enable_study_visual_filter=enable_study_visual_filter,
            persona_anchor=persona_anchor,
            char_data=char_data,
            force_refresh=force_refresh_this_turn,
            drift_correction_note=pending_drift_note,
            prime_full_sys=full_sys,
            memory_delta=browser_mem_delta,
            notebook_name=clean_nb,
        )
        cancelled = cancel_event is not None and cancel_event.is_set()
        if not cancelled:
            self._force_refresh_next_turn = False
            self._pending_drift_correction_note = ""
            reprimed_now = False
            consume_rp = getattr(self.browser, "consume_reprimed_on_reconnect", None)
            if callable(consume_rp) and consume_rp():
                reprimed_now = True
            self._record_post_turn_state(
                self.browser,
                use_japanese_lock=use_japanese_lock,
                use_korean_lock=eff_ko_lock,
                bilingual_inline=bilingual_inline,
                char_data=char_data,
                is_api=False,
            )
            if thread_lost or reprimed_now:
                self._force_refresh_next_turn = True
            if out and (needs_prime or reprimed_now or (will_refresh_browser and browser_mem_delta)):
                self._memory_context_sent_browser = eff_memory
                self._pending_memory_delta_browser = ""
        if out and not cancelled:
            self._primed_signature = sig
            self._primed_bilingual = bool(bilingual_inline)
            self._study_toc_sent_browser = clean_study_toc
        return out

    def run_background_task(
        self,
        backend_mode: str,
        api_key: str,
        api_model: str,
        prompt: str,
        browser_model: str = "hydrogen",
        thinking_level: str = "low",
        timeout_sec: float = 45.0,
        provider: str = "gemini",
    ) -> str:
        """
        Run a stateless background task (e.g., 3-stage memory summarization) using whichever
        AI provider/backend is active — official API or hidden 2nd browser CDP tab ($0 extra cost).
        """
        p = normalize_ai_provider(provider)
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return ""
        clean_key = (api_key or "").strip()
        if backend_mode == "api" or (clean_key and not self.browser.is_running()):
            if not clean_key:
                return ""
            return self.get_api_backend(p).generate_background_text(
                api_key=clean_key,
                model=api_model,
                prompt=clean_prompt,
                thinking_level=thinking_level,
                timeout_sec=timeout_sec,
            )
        if self.browser.provider != p:
            return ""
        return self.browser.run_background_prompt(
            prompt=clean_prompt,
            model_code=browser_model,
            thinking_level=thinking_level,
            timeout_sec=timeout_sec,
            fresh_chat=True,
        )

    def list_available_notebooks(
        self,
        *,
        allow_connect: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, str]]:
        return self.browser.list_available_notebooks(allow_connect=allow_connect, cancel_event=cancel_event)

    def close(self) -> None:
        self.abort_active_prompt()
        self.browser.close()
        self.api.close()
        self.claude_api.close()
        self.openai_api.close()
