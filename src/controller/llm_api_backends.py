"""
Official LLM REST/SSE API Backends (Gemini · Claude · ChatGPT/OpenAI)
---------------------------------------------------------------------
Extracted from `gemini_connector.py` (Phase 3 modularization). Contains
`BaseOfficialApiBackend` and its three HTTPS-only streaming provider implementations.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable

import httpx

from src.controller.llm_stream_parsers import (
    BilingualSentenceStreamParser,
    GEMINI_FREE_FALLBACK_MODELS,
    IncrementalSentenceSplitter,
    PERSONA_REFRESH_INTERVAL_TURNS,
    _ALLOWED_CLAUDE_API_HOSTS,
    _ALLOWED_GEMINI_API_HOSTS,
    _ALLOWED_OPENAI_API_HOSTS,
    _BILINGUAL_SEP_RE,
    _GEMINI_NON_CHAT_TOKENS,
    _MAX_GEMINI_API_ERROR_BYTES,
    _MAX_GEMINI_API_JSON_BYTES,
    _MAX_GEMINI_SSE_LINE_CHARS,
    _MAX_GEMINI_SSE_TOTAL_CHARS,
    _RE_SAFE_GEMINI_MODEL,
    _build_effective_refresh_block,
    _build_japanese_repair_prompt,
    _build_korean_repair_prompt,
    _build_register_repair_prompt,
    _coerce_finite_float,
    _create_study_visual_filter,
    _dispatch_study_visuals,
    _has_persona_refresh_header,
    _needs_japanese_repair_retry,
    _needs_korean_repair_retry,
    _normalize_vision_image,
    _resolve_drift_reply_lang,
    _sanitize_assistant_reply_for_history,
    _scrub_secrets,
    _strip_bilingual_ko_side_for_history,
    _strip_study_visual_for_storage,
    _strip_turn_wrapper_for_history,
    _validate_api_key_header,
    _validate_api_model_id,
    _validate_gemini_model_id,
    _validate_https_url,
    build_api_thinking_config,
    detect_register_drift,
    pick_best_gemini_free_model,
    sanitize_korean_subtitle_out,
)

class BaseOfficialApiBackend:
    """
    Shared HTTPS-only REST/SSE base backend for official LLM API providers
    (`OfficialGeminiApiBackend`, `OfficialClaudeApiBackend`, `OfficialOpenAIApiBackend`).
    Unifies client lifecycle, bounded JSON/error reading, multi-turn history & bilingual
    sanitization, persona-refresh turn prep, pre-emit register-drift guards, and repair retries.
    """

    _PROVIDER_NAME: str = "API"
    _ALLOWED_HOSTS: frozenset[str] = frozenset()
    _CLIENT_TIMEOUT_TOTAL: float = 75.0
    _CLIENT_TIMEOUT_READ: float = 65.0

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        self._own_client = http_client is None
        self._client_obj: httpx.Client | None = http_client
        self._client_lock = threading.Lock()
        self.log_cb = log_cb or (lambda _m: None)
        self._history: list[dict[str, Any]] = []
        self._system_prompt = ""
        self._chat_epoch = 0
        self._turn_count = 0
        self._pending_refresh_carryover = False
        self._last_turn_used_fallback = False
        self._last_turn_register_drift: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._model_fallback_map: dict[tuple[str, str], str] = {}
        self._compat_tier_cache: dict[tuple[str, str, str, bool], int] = {}

    def _log(self, msg: str, extra_secrets: tuple[str, ...] = ()) -> None:
        try:
            self.log_cb(_scrub_secrets(msg, extra_secrets=extra_secrets))
        except Exception:
            pass

    @staticmethod
    def _key_hash(api_key: str) -> str:
        """Compute non-reversible 16-hex key fingerprint (never stores raw API keys in caches)."""
        return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]

    def _ordered_compat_payloads(
        self,
        key_hash: str,
        model: str,
        lvl: str,
        stream: bool,
        payloads: list[dict[str, Any]],
    ) -> list[tuple[int, dict[str, Any]]]:
        indexed = list(enumerate(payloads))
        with self._cache_lock:
            cached_idx = self._compat_tier_cache.get((key_hash, model, lvl, bool(stream)))
        if cached_idx is not None and 0 <= cached_idx < len(indexed):
            return [indexed[cached_idx]] + [p for p in indexed if p[0] != cached_idx]
        return indexed

    @staticmethod
    def _read_bounded_err_body(resp: Any, secret_to_scrub: str = "") -> str:
        raw_bytes = b""
        iter_bytes = getattr(resp, "iter_bytes", None)
        if callable(iter_bytes):
            buf = bytearray()
            try:
                for chunk in iter_bytes():
                    if not chunk:
                        continue
                    need = _MAX_GEMINI_API_ERROR_BYTES - len(buf)
                    if need <= 0:
                        break
                    buf.extend(chunk[:need])
                    if len(buf) >= _MAX_GEMINI_API_ERROR_BYTES:
                        break
                raw_bytes = bytes(buf)
            except Exception:
                raw_bytes = b""
        if not raw_bytes:
            raw_content = getattr(resp, "content", None)
            if isinstance(raw_content, (bytes, bytearray)):
                raw_bytes = bytes(raw_content[:_MAX_GEMINI_API_ERROR_BYTES])
            else:
                read_fn = getattr(resp, "read", None)
                if callable(read_fn):
                    try:
                        raw_bytes = bytes(read_fn() or b"")[:_MAX_GEMINI_API_ERROR_BYTES]
                    except Exception:
                        raw_bytes = b""
        if not raw_bytes:
            raw_text = getattr(resp, "text", None)
            if isinstance(raw_text, str) and raw_text:
                raw_bytes = raw_text.encode("utf-8", errors="replace")[:_MAX_GEMINI_API_ERROR_BYTES]
            else:
                json_fn = getattr(resp, "json", None)
                if callable(json_fn):
                    try:
                        obj = json_fn()
                        if obj is not None:
                            raw_bytes = json.dumps(obj, ensure_ascii=False).encode("utf-8", errors="replace")[
                                :_MAX_GEMINI_API_ERROR_BYTES
                            ]
                    except Exception:
                        raw_bytes = b""
        return _scrub_secrets(raw_bytes.decode("utf-8", errors="replace"), extra_secrets=(secret_to_scrub,))

    @staticmethod
    def _sleep_cancellable(seconds: float, cancel_event: threading.Event | None = None) -> bool:
        """Sleep up to `seconds`, returning True if interrupted by `cancel_event`."""
        if cancel_event is None:
            time.sleep(seconds)
            return False
        return cancel_event.wait(timeout=max(0.0, seconds))

    @property
    def _client(self) -> httpx.Client:
        if self._client_obj is not None:
            return self._client_obj
        with self._client_lock:
            if self._client_obj is None:
                self._client_obj = httpx.Client(
                    verify=True,
                    follow_redirects=False,
                    timeout=httpx.Timeout(
                        self._CLIENT_TIMEOUT_TOTAL,
                        connect=8.0,
                        read=self._CLIENT_TIMEOUT_READ,
                        write=10.0,
                        pool=5.0,
                    ),
                    limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=60.0),
                )
            return self._client_obj

    @_client.setter
    def _client(self, client: httpx.Client | None) -> None:
        self._client_obj = client

    def _request_json_with_error(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 15.0,
        max_bytes: int = _MAX_GEMINI_API_JSON_BYTES,
        secret_to_scrub: str = "",
    ) -> tuple[int, Any, str]:
        """Execute an HTTPS-only API JSON request returning `(status_code, data, scrubbed_error_body)`."""
        safe_url = _validate_https_url(url, self._ALLOWED_HOSTS)
        client = self._client
        pname = self._PROVIDER_NAME
        try:
            if isinstance(client, httpx.Client):
                with client.stream(
                    method,
                    safe_url,
                    headers=headers,
                    params=params,
                    json=json_body,
                    timeout=timeout,
                ) as resp:
                    if resp.status_code != 200:
                        return resp.status_code, None, self._read_bounded_err_body(resp, secret_to_scrub=secret_to_scrub)
                    cl_raw = resp.headers.get("content-length")
                    if cl_raw is not None:
                        try:
                            if int(cl_raw) > max_bytes:
                                raise RuntimeError(f"{pname} API response exceeds safety size limit")
                        except ValueError:
                            pass
                    buf = bytearray()
                    for chunk in resp.iter_bytes():
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            raise RuntimeError(f"{pname} API response exceeds safety size limit")
                    try:
                        return 200, json.loads(buf.decode("utf-8", errors="replace")), ""
                    except (json.JSONDecodeError, ValueError):
                        raise RuntimeError(f"{pname} API 응답 JSON 파싱 오류") from None

            if method.upper() == "GET":
                resp = client.get(safe_url, params=params, headers=headers, timeout=timeout)
            else:
                resp = client.post(safe_url, headers=headers, json=json_body, timeout=timeout)
            if resp.status_code != 200:
                return resp.status_code, None, self._read_bounded_err_body(resp, secret_to_scrub=secret_to_scrub)
            raw_content = getattr(resp, "content", None)
            if isinstance(raw_content, (bytes, bytearray)) and len(raw_content) > max_bytes:
                raise RuntimeError(f"{pname} API response exceeds safety size limit")
            try:
                return 200, resp.json(), ""
            except (json.JSONDecodeError, ValueError):
                raise RuntimeError(f"{pname} API 응답 JSON 파싱 오류") from None
        except httpx.HTTPError as exc:
            raise RuntimeError(_scrub_secrets(f"{pname} API 네트워크 오류: {exc}", extra_secrets=(secret_to_scrub,))) from None

    def _request_json_bounded(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 15.0,
        max_bytes: int = _MAX_GEMINI_API_JSON_BYTES,
        secret_to_scrub: str = "",
    ) -> tuple[int, Any]:
        """Execute an HTTPS-only API JSON request with bounded response size and scrubbed errors."""
        status_code, data, _ = self._request_json_with_error(
            method,
            url,
            headers=headers,
            params=params,
            json_body=json_body,
            timeout=timeout,
            max_bytes=max_bytes,
            secret_to_scrub=secret_to_scrub,
        )
        return status_code, data

    def start_new_chat(self, system_prompt: str = "") -> None:
        with self._lock:
            self._history = []
            self._system_prompt = system_prompt
            self._chat_epoch += 1
            self._turn_count = 0
            self._pending_refresh_carryover = False
            self._last_turn_used_fallback = False
            self._last_turn_register_drift = None

    def get_turn_count(self) -> int:
        with self._lock:
            return int(self._turn_count)

    def reset_turn_count(self) -> None:
        with self._lock:
            self._turn_count = 0
            self._pending_refresh_carryover = False

    def get_last_turn_register_drift(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_turn_register_drift) if isinstance(self._last_turn_register_drift, dict) else None

    def consume_fallback_triggered(self) -> bool:
        with self._lock:
            val = bool(self._last_turn_used_fallback)
            self._last_turn_used_fallback = False
            return val

    def sanitize_history_for_bilingual_toggle(self, bilingual_inline: bool) -> None:
        """Trim or normalize old-format assistant turns in `_history` when toggling bilingual mode mid-session."""
        with self._lock:
            if not self._history:
                return
            if not bilingual_inline:
                new_hist: list[dict[str, Any]] = []
                for msg in self._history:
                    role = str(msg.get("role") or "").lower()
                    if role == "model" and isinstance(msg.get("parts"), list):
                        new_parts = []
                        for part in msg["parts"]:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                new_parts.append({**part, "text": _strip_bilingual_ko_side_for_history(part["text"])})
                            else:
                                new_parts.append(part)
                        new_hist.append({**msg, "parts": new_parts})
                    elif role == "assistant" and isinstance(msg.get("content"), str):
                        new_hist.append({**msg, "content": _strip_bilingual_ko_side_for_history(msg["content"])})
                    else:
                        new_hist.append(msg)
                self._history = new_hist
            else:
                kept: list[dict[str, Any]] = []
                i = 0
                hist = self._history
                while i + 1 < len(hist):
                    u_msg, m_msg = hist[i], hist[i + 1]
                    u_role = str(u_msg.get("role") or "").lower()
                    m_role = str(m_msg.get("role") or "").lower()
                    if u_role == "user" and m_role in ("model", "assistant"):
                        if isinstance(m_msg.get("parts"), list):
                            m_text = " ".join(
                                str(p.get("text") or "")
                                for p in (m_msg.get("parts") or [])
                                if isinstance(p, dict)
                            )
                        else:
                            m_text = str(m_msg.get("content") or "")
                        if _BILINGUAL_SEP_RE.search(m_text):
                            kept.extend([u_msg, m_msg])
                        i += 2
                    else:
                        i += 1
                self._history = kept

    def update_system_prompt(self, system_prompt: str) -> None:
        """Update system instruction cleanly without resetting multi-turn conversation history."""
        with self._lock:
            self._system_prompt = system_prompt

    @staticmethod
    def _build_subtitle_translation_prompt(
        clean_jp: str,
        style_guide: str = "",
        context_lines: list[str] | None = None,
    ) -> str:
        ctx_block = ""
        if context_lines:
            joined_ctx = "\n".join(f"- {ln}" for ln in context_lines[-3:])
            ctx_block = f"\n[직전 대화 흐름]\n{joined_ctx}\n"
        style_block = f"{style_guide.strip()}\n" if style_guide and style_guide.strip() else ""
        return (
            f"{style_block}{ctx_block}"
            "아래 일본어 캐릭터 대사 한 줄을 위 말투에 맞는 자연스러운 한국어 구어체 자막 1줄로 번역하라. "
            "설명·따옴표·마크다운·괄호 지문 없이 번역된 한국어 문장만 출력하라:\n"
            f"{clean_jp}"
        )

    def _prepare_stream_turn(
        self,
        *,
        system_prompt: str,
        text: str,
        persona_refresh_block: str,
        persona_anchor_fallback: str,
        persona_anchor: str,
        force_refresh: bool,
        drift_correction_note: str,
        is_prime_turn: bool,
    ) -> tuple[list[dict[str, Any]], str, int, int, str, str, bool]:
        with self._lock:
            if system_prompt:
                self._system_prompt = system_prompt
            prev_history = list(self._history)
            sys_instr = self._system_prompt
            chat_epoch = self._chat_epoch
            cur_turn_count = self._turn_count
            carryover_refresh = self._pending_refresh_carryover
            self._last_turn_register_drift = None
            self._last_turn_used_fallback = False

        next_turn = 1 if is_prime_turn else (cur_turn_count + 1)
        eff_anchor = (persona_anchor or persona_anchor_fallback or "").strip()
        effective_req_text = text
        clean_drift_note = (drift_correction_note or "").strip()
        if clean_drift_note and clean_drift_note not in effective_req_text:
            effective_req_text = f"{clean_drift_note}\n\n{effective_req_text}"

        scheduled_refresh = (
            (not is_prime_turn)
            and next_turn >= PERSONA_REFRESH_INTERVAL_TURNS
            and (next_turn % PERSONA_REFRESH_INTERVAL_TURNS == 0)
        )
        should_refresh = (not is_prime_turn) and (scheduled_refresh or bool(force_refresh) or carryover_refresh)
        if should_refresh:
            refresh_txt = _build_effective_refresh_block(persona_refresh_block, eff_anchor, next_turn)
            if refresh_txt and (not _has_persona_refresh_header(effective_req_text)) and (refresh_txt not in effective_req_text):
                effective_req_text = f"{refresh_txt}\n\n{effective_req_text}"
            with self._lock:
                if self._chat_epoch == chat_epoch:
                    self._pending_refresh_carryover = True

        return prev_history, sys_instr, chat_epoch, next_turn, eff_anchor, effective_req_text, should_refresh

    @staticmethod
    def _create_stream_splitter(
        *,
        bilingual_active: bool,
        use_japanese_lock: bool,
        ko_lock_eff: bool,
    ) -> BilingualSentenceStreamParser | IncrementalSentenceSplitter:
        if bilingual_active:
            return BilingualSentenceStreamParser()
        return IncrementalSentenceSplitter(
            japanese_only=bool(use_japanese_lock),
            korean_only=ko_lock_eff,
        )

    @staticmethod
    def _evaluate_pre_emit_drift_and_flush(
        *,
        spoken_text: str,
        allow_defer_flush: bool,
        bilingual_active: bool,
        use_japanese_lock: bool,
        ko_lock_eff: bool,
        char_data: dict[str, Any] | None,
        splitter: BilingualSentenceStreamParser | IncrementalSentenceSplitter,
        emitted_parts: list[str],
        is_first: bool,
        on_sentence: Callable[[str, bool], None],
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None,
    ) -> tuple[dict[str, Any] | None, bool]:
        defer_bilingual = (
            allow_defer_flush
            and bilingual_active
            and (not emitted_parts)
            and bool(spoken_text)
            and (not _BILINGUAL_SEP_RE.search(spoken_text))
        )
        pre_emit_drift: dict[str, Any] | None = None
        if (
            allow_defer_flush
            and (not emitted_parts)
            and (not defer_bilingual)
            and bool(char_data)
            and bool(spoken_text)
            and (
                not _needs_japanese_repair_retry(
                    spoken_text,
                    "",
                    use_japanese_lock=use_japanese_lock,
                    bilingual_active=bilingual_active,
                )
            )
            and (
                not _needs_korean_repair_retry(
                    spoken_text,
                    "",
                    use_korean_lock=ko_lock_eff,
                )
            )
        ):
            rlang_pre = _resolve_drift_reply_lang(
                spoken_text,
                use_japanese_lock=use_japanese_lock,
                use_korean_lock=ko_lock_eff,
            )
            cand_d = detect_register_drift(
                spoken_text,
                char_data,
                rlang_pre,
                bilingual=bilingual_active,
            )
            if cand_d.get("drifted"):
                pre_emit_drift = cand_d

        if not defer_bilingual and not (pre_emit_drift and pre_emit_drift.get("drifted")):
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

        return pre_emit_drift, is_first

    def _build_history_pair(self, user_text: str, assistant_text: str) -> list[dict[str, Any]]:
        return [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]

    def _execute_and_finalize_stream_turn(
        self,
        *,
        run_attempt: Callable[[str, bool], tuple[str, str, list[dict[str, Any]], dict[str, Any] | None]],
        effective_req_text: str,
        text: str,
        history_user_text: str | None,
        prev_history: list[dict[str, Any]],
        chat_epoch: int,
        next_turn: int,
        should_refresh: bool,
        eff_anchor: str,
        char_data: dict[str, Any] | None,
        use_japanese_lock: bool,
        ko_lock_eff: bool,
        bilingual_active: bool,
        cancel_event: threading.Event | None,
        study_visual_cb: Callable[[dict[str, Any]], None] | None = None,
        strip_study_visuals: bool = False,
    ) -> str:
        full_model_text, emitted_text, parsed_visuals, pre_emit_drift = run_attempt(
            effective_req_text,
            True,
        )
        did_repair = False
        if (
            (cancel_event is None or not cancel_event.is_set())
            and _needs_japanese_repair_retry(
                full_model_text,
                emitted_text,
                use_japanese_lock=use_japanese_lock,
                bilingual_active=bilingual_active,
            )
        ):
            did_repair = True
            repair_note = _build_japanese_repair_prompt(
                bad_reply=full_model_text,
                bilingual_inline=bilingual_active,
                persona_anchor=eff_anchor,
                char_data=char_data,
            )
            full_model_text, emitted_text, parsed_visuals, _ = run_attempt(
                f"{effective_req_text}\n\n{repair_note}",
                False,
            )
        elif (
            (cancel_event is None or not cancel_event.is_set())
            and _needs_korean_repair_retry(
                full_model_text,
                emitted_text,
                use_korean_lock=ko_lock_eff,
            )
        ):
            did_repair = True
            repair_note = _build_korean_repair_prompt(
                bad_reply=full_model_text,
                persona_anchor=eff_anchor,
                char_data=char_data,
            )
            full_model_text, emitted_text, parsed_visuals, _ = run_attempt(
                f"{effective_req_text}\n\n{repair_note}",
                False,
            )
        elif (
            (cancel_event is None or not cancel_event.is_set())
            and pre_emit_drift is not None
            and pre_emit_drift.get("drifted")
            and (not emitted_text)
        ):
            did_repair = True
            rlang_rep = _resolve_drift_reply_lang(
                full_model_text,
                use_japanese_lock=use_japanese_lock,
                use_korean_lock=ko_lock_eff,
            )
            repair_note = _build_register_repair_prompt(
                full_model_text,
                pre_emit_drift,
                reply_lang=rlang_rep,
                bilingual_inline=bilingual_active,
                persona_anchor=eff_anchor,
                char_data=char_data,
            )
            full_model_text, emitted_text, parsed_visuals, _ = run_attempt(
                f"{effective_req_text}\n\n{repair_note}",
                False,
            )

        cancelled = cancel_event is not None and cancel_event.is_set()
        failed_lang_lock = (
            use_japanese_lock
            and _needs_japanese_repair_retry(
                full_model_text,
                emitted_text,
                use_japanese_lock=True,
                bilingual_active=bilingual_active,
            )
        ) or (
            ko_lock_eff
            and _needs_korean_repair_retry(
                full_model_text,
                emitted_text,
                use_korean_lock=True,
            )
        )
        drift_record: dict[str, Any] | None = None
        if (not failed_lang_lock) and (not cancelled) and char_data and full_model_text:
            rlang_fin = _resolve_drift_reply_lang(
                full_model_text,
                use_japanese_lock=use_japanese_lock,
                use_korean_lock=ko_lock_eff,
            )
            drift_fin = detect_register_drift(
                full_model_text,
                char_data,
                rlang_fin,
                bilingual=bilingual_active,
            )
            if pre_emit_drift and pre_emit_drift.get("drifted") and did_repair:
                if not drift_fin.get("drifted"):
                    drift_record = {**drift_fin, "drifted": False, "repaired": True, "initial_drift": pre_emit_drift}
                else:
                    drift_record = {**drift_fin, "drifted": True, "repaired": False, "retry_failed": True}
            elif drift_fin.get("drifted"):
                drift_record = {**drift_fin, "drifted": True, "repaired": False, "already_streamed": bool(emitted_text)}
                self._log(
                    f"[{self._PROVIDER_NAME} API] 화법 이탈 감지(이력 저장 제외 + 다음 턴 교정 예약): "
                    f"expected={drift_fin.get('expected')} observed={drift_fin.get('observed')}"
                )
            else:
                drift_record = drift_fin
        with self._lock:
            self._last_turn_register_drift = drift_record

        register_drifted = bool(drift_record and drift_record.get("drifted"))
        if (not failed_lang_lock) and (not cancelled):
            if parsed_visuals:
                _dispatch_study_visuals(study_visual_cb, parsed_visuals, log_fn=self._log)
            clean_spoken_model_text = (
                _strip_study_visual_for_storage(full_model_text) if strip_study_visuals else full_model_text
            )
            if clean_spoken_model_text:
                with self._lock:
                    if self._chat_epoch == chat_epoch:
                        self._turn_count = next_turn
                        if should_refresh:
                            self._pending_refresh_carryover = False
                if not register_drifted:
                    sanitized_model_text = _sanitize_assistant_reply_for_history(
                        clean_spoken_model_text,
                        emitted_text,
                        use_japanese_lock=use_japanese_lock,
                        use_korean_lock=ko_lock_eff,
                        bilingual_active=bilingual_active,
                    )
                    hist_user = (
                        history_user_text
                        if history_user_text is not None
                        else _strip_turn_wrapper_for_history(text)
                    ).strip() or text
                    clean_hist_user = (
                        (_strip_study_visual_for_storage(hist_user) or hist_user) if strip_study_visuals else hist_user
                    )
                    if sanitized_model_text:
                        with self._lock:
                            if self._chat_epoch == chat_epoch:
                                self._history = (
                                    prev_history[-22:] + self._build_history_pair(clean_hist_user, sanitized_model_text)
                                )[-24:]
        return "" if cancelled else emitted_text

    def close(self) -> None:
        with self._client_lock:
            client = self._client_obj
            if self._own_client and client is not None:
                self._client_obj = None
                try:
                    client.close()
                except Exception:
                    pass


class OfficialGeminiApiBackend(BaseOfficialApiBackend):
    """
    Mode A: Official Google Gemini REST SSE streaming (ultra-low ~0.6s TTFA, zero browser RAM).
    """

    _PROVIDER_NAME = "Gemini"
    _ALLOWED_HOSTS = _ALLOWED_GEMINI_API_HOSTS
    _CLIENT_TIMEOUT_TOTAL = 75.0
    _CLIENT_TIMEOUT_READ = 65.0
    _AVAILABLE_MODELS_TTL_SEC = 600.0
    _MAX_FALLBACK_TRIES = 4
    _BAD_KEY_TOKENS: tuple[str, ...] = (
        "api_key_invalid",
        "api key not valid",
        "invalid api key",
        "api_key_expired",
        "api key expired",
        "api_key_revoked",
        "api key revoked",
        "api_key_not_found",
        "api key not found",
    )

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(http_client=http_client, log_cb=log_cb)
        self._available_models_cache: dict[str, tuple[float, list[str]]] = {}

    def _build_history_pair(self, user_text: str, assistant_text: str) -> list[dict[str, Any]]:
        return [
            {"role": "user", "parts": [{"text": user_text}]},
            {"role": "model", "parts": [{"text": assistant_text}]},
        ]

    @classmethod
    def _is_bad_api_key_error(cls, err_body: str = "") -> bool:
        low = (err_body or "").lower()
        return any(tok in low for tok in cls._BAD_KEY_TOKENS)

    @classmethod
    def _is_model_recoverable_error(cls, status_code: int, err_body: str = "") -> bool:
        """
        Return True when an API error indicates a model-specific unavailability/tier/quota problem
        that can safely fall back to another free-tier text model, while NEVER masking bad API keys.
        """
        if cls._is_bad_api_key_error(err_body):
            return False
        if status_code == 401:
            return False
        if status_code in (404, 429, 403):
            return True
        if status_code == 400:
            body_low = (err_body or "").lower()
            model_err_hints = (
                "not supported for generatecontent",
                "model is not supported",
                "unsupported model",
                "invalid model",
                "unknown model",
                "model not found",
                "deprecated model",
                "no longer available",
            )
            if any(tok in body_low for tok in model_err_hints):
                return True
            if "model" in body_low and any(
                tok in body_low
                for tok in (
                    "not found",
                    "not supported",
                    "unsupported",
                    "invalid",
                    "unknown",
                    "deprecated",
                    "unavailable",
                    "does not exist",
                    "not available",
                    "not enabled",
                    "billing",
                    "paid",
                )
            ):
                return True
        return False

    @staticmethod
    def _extract_non_thought_text(parts: list[Any]) -> str:
        """Join visible answer text while stripping hidden thinking (`thought=True`) parts."""
        if not isinstance(parts, list):
            return ""
        return "".join(
            str(p.get("text") or "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        )

    @staticmethod
    def _build_gen_config_with_thinking(
        base_config: dict[str, Any],
        model: str,
        thinking_level: str,
        extra_level_budget: int = 1280,
    ) -> dict[str, Any]:
        gen_cfg = dict(base_config)
        t_cfg = build_api_thinking_config(model, thinking_level)
        if t_cfg is not None:
            gen_cfg["thinkingConfig"] = t_cfg
            base_max = int(gen_cfg.get("maxOutputTokens", 950))
            if "thinkingBudget" in t_cfg:
                gen_cfg["maxOutputTokens"] = base_max + int(t_cfg["thinkingBudget"])
            elif t_cfg.get("thinkingLevel") == "XHIGH":
                gen_cfg["maxOutputTokens"] = max(base_max, base_max + max(extra_level_budget * 2, 2560))
            elif t_cfg.get("thinkingLevel") in ("MEDIUM", "HIGH"):
                gen_cfg["maxOutputTokens"] = max(base_max, base_max + extra_level_budget)
            elif t_cfg.get("thinkingLevel") == "LOW":
                gen_cfg["maxOutputTokens"] = max(base_max, base_max + 512)
        return gen_cfg

    @staticmethod
    def _filter_chat_gemini_models(models: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for raw in models or []:
            name = str(raw or "").strip()
            if name.lower().startswith("models/"):
                name = name[7:].strip()
            low = name.lower()
            if not name or name in seen or not low.startswith("gemini-"):
                continue
            if any(tok in low for tok in _GEMINI_NON_CHAT_TOKENS):
                continue
            if not _RE_SAFE_GEMINI_MODEL.fullmatch(name) or ".." in name:
                continue
            seen.add(name)
            out.append(name)
        return sorted(out)

    def list_generate_models(self, api_key: str, timeout_sec: float = 10.0) -> list[str]:
        """Fetch all `generateContent`-capable Gemini text model IDs from the official API."""
        if not str(api_key or "").strip():
            return []
        clean_key = _validate_api_key_header(api_key, "Gemini")
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        status_code, data, err_body = self._request_json_with_error(
            "GET",
            url,
            headers={"x-goog-api-key": clean_key},
            params={"pageSize": 200},
            timeout=timeout_sec,
            secret_to_scrub=clean_key,
        )
        if status_code != 200:
            err = RuntimeError(f"Gemini 모델 목록 조회 실패 HTTP {status_code}")
            setattr(err, "http_status", status_code)
            setattr(err, "is_auth_error", status_code in (401, 403) or self._is_bad_api_key_error(err_body))
            raise err
        raw_models = (data if isinstance(data, dict) else {}).get("models")
        models = raw_models if isinstance(raw_models, list) else []
        raw_names: list[str] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            methods = m.get("supportedGenerationMethods")
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
            raw_names.append(str(m.get("name") or ""))
        result = self._filter_chat_gemini_models(raw_names)
        with self._cache_lock:
            self._available_models_cache[self._key_hash(clean_key)] = (time.monotonic(), list(result))
        return result

    def _build_free_fallback_candidates(
        self,
        api_key: str,
        failed_model: str,
        exclude: set[str] | None = None,
        max_candidates: int = _MAX_FALLBACK_TRIES,
    ) -> list[str]:
        """
        Build prioritized free-tier-friendly fallback candidates for `api_key`,
        using cached `list_generate_models()` (10-min TTL) and falling back to static
        `GEMINI_FREE_FALLBACK_MODELS` only on transient network errors (never on 401/403).
        """
        clean_key = (api_key or "").strip()
        if not clean_key:
            return []
        cap = max(1, int(max_candidates or self._MAX_FALLBACK_TRIES))
        failed_clean = (failed_model or "").strip()
        if failed_clean.lower().startswith("models/"):
            failed_clean = failed_clean[7:].strip()
        excluded: set[str] = set()
        if failed_clean:
            excluded.add(failed_clean)
        for item in exclude or ():
            c = str(item or "").strip()
            if c.lower().startswith("models/"):
                c = c[7:].strip()
            if c:
                excluded.add(c)

        key_hash = self._key_hash(clean_key)
        now = time.monotonic()
        available: list[str] | None = None
        with self._cache_lock:
            cached = self._available_models_cache.get(key_hash)
            if cached is not None and (now - cached[0]) < self._AVAILABLE_MODELS_TTL_SEC:
                available = list(cached[1])

        if available is None:
            try:
                fetched = self.list_generate_models(clean_key, timeout_sec=8.0)
                available = self._filter_chat_gemini_models(fetched)
                with self._cache_lock:
                    self._available_models_cache[key_hash] = (time.monotonic(), list(available))
            except Exception as exc:
                err_txt = str(exc or "")
                if (
                    getattr(exc, "is_auth_error", False)
                    or getattr(exc, "http_status", 0) in (401, 403)
                    or re.search(r"\b(?:401|403)\b", err_txt)
                    or self._is_bad_api_key_error(err_txt)
                ):
                    return []
                return [m for m in GEMINI_FREE_FALLBACK_MODELS if m not in excluded][:cap]

        clean_avail = [m for m in self._filter_chat_gemini_models(available) if m not in excluded]
        if not clean_avail:
            return []
        avail_set = set(clean_avail)
        ordered: list[str] = []
        added: set[str] = set()

        for cand in GEMINI_FREE_FALLBACK_MODELS:
            if cand in avail_set and cand not in added:
                ordered.append(cand)
                added.add(cand)
        for cand in sorted([m for m in clean_avail if "flash-lite" in m.lower() and m not in added], reverse=True):
            ordered.append(cand)
            added.add(cand)
        for cand in sorted([m for m in clean_avail if "flash" in m.lower() and m not in added], reverse=True):
            ordered.append(cand)
            added.add(cand)
        for cand in sorted([m for m in clean_avail if m not in added], reverse=True):
            ordered.append(cand)
            added.add(cand)
        return ordered[:cap]

    def _post_generate_content_with_fallback(
        self,
        *,
        clean_key: str,
        requested_model: str,
        prompt_text: str,
        base_gen: dict[str, Any],
        thinking_level: str,
        extra_level_budget: int,
        timeout_sec: float,
    ) -> dict[str, Any] | None:
        """Execute a one-shot Gemini generateContent POST with per-key fallback caching."""
        key_hash = self._key_hash(clean_key)
        with self._cache_lock:
            primary_model = self._model_fallback_map.get((key_hash, requested_model), requested_model)

        def _try_one(cand_model: str) -> tuple[int, Any, str]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
            gen_cfg = self._build_gen_config_with_thinking(
                base_gen,
                cand_model,
                thinking_level,
                extra_level_budget=extra_level_budget,
            )
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                "generationConfig": gen_cfg,
            }
            status_code, data, err_body = self._request_json_with_error(
                "POST",
                url,
                headers={"x-goog-api-key": clean_key, "Content-Type": "application/json"},
                json_body=payload,
                timeout=timeout_sec,
                secret_to_scrub=clean_key,
            )
            if status_code == 400 and "thinkingConfig" in gen_cfg and not self._is_bad_api_key_error(err_body):
                payload["generationConfig"] = dict(base_gen)
                status_code, data, err_body = self._request_json_with_error(
                    "POST",
                    url,
                    headers={"x-goog-api-key": clean_key, "Content-Type": "application/json"},
                    json_body=payload,
                    timeout=timeout_sec,
                    secret_to_scrub=clean_key,
                )
            return status_code, data, err_body

        status_code, data, err_body = _try_one(primary_model)
        if status_code == 200 and isinstance(data, dict):
            return data

        if self._is_model_recoverable_error(status_code, err_body):
            if primary_model != requested_model:
                with self._cache_lock:
                    if self._model_fallback_map.get((key_hash, requested_model)) == primary_model:
                        self._model_fallback_map.pop((key_hash, requested_model), None)
            exclude_set = (
                {primary_model} if requested_model in GEMINI_FREE_FALLBACK_MODELS else {primary_model, requested_model}
            )
            cands = self._build_free_fallback_candidates(
                clean_key,
                primary_model,
                exclude=exclude_set,
                max_candidates=self._MAX_FALLBACK_TRIES,
            )
            for cand_model in cands[: self._MAX_FALLBACK_TRIES]:
                c_status, c_data, c_err = _try_one(cand_model)
                if c_status == 200 and isinstance(c_data, dict):
                    with self._cache_lock:
                        self._model_fallback_map[(key_hash, requested_model)] = cand_model
                    self._log(
                        f"🔄 Gemini API 모델 자동 전환: {primary_model} → {cand_model} "
                        f"(HTTP {status_code}, 무료/계정 호환 자동 폴백)",
                        extra_secrets=(clean_key,),
                    )
                    return c_data
                if not self._is_model_recoverable_error(c_status, c_err):
                    break
        return None

    def translate_short_line(
        self,
        api_key: str,
        model: str,
        jp_text: str,
        style_guide: str = "",
        context_lines: list[str] | None = None,
        thinking_level: str = "low",
        timeout_sec: float | None = None,
    ) -> str:
        """Stateless one-shot Gemini API translation for subtitle refinement (never alters chat history)."""
        clean_jp = str(jp_text or "").strip()
        if not clean_jp:
            return ""
        try:
            clean_key = _validate_api_key_header(api_key, "Gemini")
            clean_model = _validate_gemini_model_id(model)
        except (RuntimeError, ValueError):
            return ""
        eff_timeout = float(timeout_sec) if timeout_sec is not None else {"low": 15.0, "medium": 24.0, "high": 40.0, "xhigh": 55.0}.get(thinking_level, 18.0)
        prompt = self._build_subtitle_translation_prompt(clean_jp, style_guide=style_guide, context_lines=context_lines)
        base_gen = {"temperature": 0.25, "maxOutputTokens": 240}
        try:
            data = self._post_generate_content_with_fallback(
                clean_key=clean_key,
                requested_model=clean_model,
                prompt_text=prompt,
                base_gen=base_gen,
                thinking_level=thinking_level,
                extra_level_budget=800,
                timeout_sec=eff_timeout,
            )
            if not isinstance(data, dict):
                return ""
            cands = data.get("candidates")
            if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
                return ""
            content = cands[0].get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            raw = self._extract_non_thought_text(parts if isinstance(parts, list) else [])
            return sanitize_korean_subtitle_out(raw)
        except Exception:
            return ""

    def generate_background_text(
        self,
        api_key: str,
        model: str,
        prompt: str,
        thinking_level: str = "low",
        timeout_sec: float = 40.0,
        max_output_tokens: int = 1200,
    ) -> str:
        """Stateless one-shot Gemini API call for background memory extraction (never mutates chat history)."""
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            return ""
        try:
            clean_key = _validate_api_key_header(api_key, "Gemini")
            clean_model = _validate_gemini_model_id(model)
        except (RuntimeError, ValueError):
            return ""
        base_gen = {"temperature": 0.2, "maxOutputTokens": max(300, int(max_output_tokens))}
        eff_timeout = max(15.0, float(timeout_sec or 40.0))
        try:
            data = self._post_generate_content_with_fallback(
                clean_key=clean_key,
                requested_model=clean_model,
                prompt_text=clean_prompt,
                base_gen=base_gen,
                thinking_level=thinking_level,
                extra_level_budget=1024,
                timeout_sec=eff_timeout,
            )
            if not isinstance(data, dict):
                return ""
            cands = data.get("candidates")
            if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
                return ""
            content = cands[0].get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            return self._extract_non_thought_text(parts if isinstance(parts, list) else []).strip()
        except Exception:
            return ""

    def send_and_stream(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        text: str,
        on_sentence: Callable[[str, bool], None],
        cancel_event: threading.Event | None = None,
        thinking_level: str = "low",
        bilingual_inline: bool = False,
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None = None,
        use_japanese_lock: bool = False,
        use_korean_lock: bool = False,
        temperature: float = 0.84,
        history_user_text: str | None = None,
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        study_visual_cb: Callable[[dict[str, Any]], None] | None = None,
        enable_study_visual_filter: bool = False,
        persona_refresh_block: str = "",
        persona_anchor_fallback: str = "",
        persona_anchor: str = "",
        char_data: dict[str, Any] | None = None,
        force_refresh: bool = False,
        drift_correction_note: str = "",
        is_prime_turn: bool = False,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            return ""
        clean_key = _validate_api_key_header(api_key, "Gemini")
        if not str(text or "").strip() and not image_bytes:
            return ""
        requested_model = _validate_gemini_model_id(model)
        key_hash = self._key_hash(clean_key)

        prev_history, sys_instr, chat_epoch, next_turn, eff_anchor, effective_req_text, should_refresh = (
            self._prepare_stream_turn(
                system_prompt=system_prompt,
                text=text,
                persona_refresh_block=persona_refresh_block,
                persona_anchor_fallback=persona_anchor_fallback,
                persona_anchor=persona_anchor,
                force_refresh=force_refresh,
                drift_correction_note=drift_correction_note,
                is_prime_turn=is_prime_turn,
            )
        )

        img_bytes, img_mime = _normalize_vision_image(image_bytes, image_mime)
        img_b64 = base64.b64encode(img_bytes).decode("ascii") if img_bytes else ""
        visual_filter = _create_study_visual_filter(bool(enable_study_visual_filter))

        bilingual_active = bool(bilingual_inline and on_sentence_pair is not None)
        ko_lock_eff = bool(use_korean_lock and not use_japanese_lock)
        eff_temp = round(_coerce_finite_float(temperature, 0.84, low=0.1, high=1.25), 2)
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        read_to = {"low": 65.0, "medium": 85.0, "high": 115.0, "xhigh": 140.0}.get(lvl, 65.0)
        if enable_study_visual_filter:
            max_out_tokens = 2800 if bilingual_active else 2400
        else:
            max_out_tokens = 1500 if bilingual_active else 950
        base_gen = {
            "temperature": eff_temp,
            "maxOutputTokens": max_out_tokens,
        }

        splitter = self._create_stream_splitter(
            bilingual_active=bilingual_active,
            use_japanese_lock=bool(use_japanese_lock),
            ko_lock_eff=ko_lock_eff,
        )
        emitted_parts: list[str] = []
        raw_full: list[str] = []
        is_first = True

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

        def _make_payload(req_user_text: str, active_gen_cfg: dict[str, Any]) -> dict[str, Any]:
            # Slice even pairs (`prev_history[-22:]`) and drop any orphaned leading non-user turn so Turn 13+ starts with `user`
            tail = [m for m in prev_history[-22:] if isinstance(m, dict) and m.get("parts")]
            while tail and str(tail[0].get("role") or "").lower() != "user":
                tail.pop(0)
            user_parts: list[dict[str, Any]] = []
            if img_b64:
                user_parts.append({"inlineData": {"mimeType": img_mime, "data": img_b64}})
            user_parts.append({"text": req_user_text})
            contents = tail + [{"role": "user", "parts": user_parts}]
            req: dict[str, Any] = {
                "contents": contents,
                "generationConfig": active_gen_cfg,
            }
            if sys_instr:
                req["system_instruction"] = {"parts": [{"text": sys_instr}]}
            return req

        def _consume_sse(req_url: str, req_payload: dict[str, Any]) -> tuple[int, str]:
            nonlocal is_first
            stream_kwargs: dict[str, Any] = {
                "headers": {"x-goog-api-key": clean_key, "Content-Type": "application/json"},
                "json": req_payload,
            }
            if isinstance(self._client, httpx.Client):
                stream_kwargs["timeout"] = httpx.Timeout(read_to + 15.0, connect=8.0, read=read_to, write=10.0, pool=5.0)
            try:
                with self._client.stream(
                    "POST",
                    req_url,
                    **stream_kwargs,
                ) as resp:
                    if resp.status_code != 200:
                        err_body = self._read_bounded_err_body(resp, secret_to_scrub=clean_key)
                        return resp.status_code, err_body

                    total_chars = 0
                    for line in resp.iter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        if not line:
                            continue
                        if len(line) > _MAX_GEMINI_SSE_LINE_CHARS:
                            raise RuntimeError("Gemini API SSE line exceeds safety size limit")
                        total_chars += len(line)
                        if total_chars > _MAX_GEMINI_SSE_TOTAL_CHARS:
                            raise RuntimeError("Gemini API SSE response exceeds safety size limit")
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_str)
                        except Exception:
                            continue
                        if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
                            err_obj = obj["error"]
                            err_code_raw = err_obj.get("code")
                            try:
                                err_status = int(err_code_raw) if err_code_raw is not None else 500
                            except (TypeError, ValueError):
                                err_status = 500
                            if not (400 <= err_status <= 599):
                                err_status = 500
                            err_msg = _scrub_secrets(
                                str(err_obj.get("message") or data_str),
                                extra_secrets=(clean_key,),
                            )
                            return err_status, err_msg
                        cands = obj.get("candidates") if isinstance(obj, dict) else None
                        if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
                            continue
                        content = cands[0].get("content")
                        parts = content.get("parts") if isinstance(content, dict) else None
                        delta = self._extract_non_thought_text(parts if isinstance(parts, list) else [])
                        if not delta:
                            continue
                        raw_full.append(delta)
                        safe_delta = visual_filter.feed_delta(delta) if visual_filter is not None else delta
                        if safe_delta:
                            _feed_splitter_delta(safe_delta)
                    return 200, ""
            except httpx.HTTPError as exc:
                raise RuntimeError(_scrub_secrets(f"Gemini API 스트리밍 오류: {exc}", extra_secrets=(clean_key,))) from None

        def _try_model_stream(cand_model: str, req_user_text: str) -> tuple[int, str]:
            nonlocal is_first

            cand_url = _validate_https_url(
                f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:streamGenerateContent?alt=sse",
                _ALLOWED_GEMINI_API_HOSTS,
            )
            cand_gen_cfg = self._build_gen_config_with_thinking(
                base_gen,
                cand_model,
                thinking_level,
                extra_level_budget=1400,
            )
            req_payload = _make_payload(req_user_text, cand_gen_cfg)
            status_code = 0
            err_body = ""
            for retry_i in range(3):
                splitter.reset()
                if visual_filter is not None:
                    visual_filter.reset()
                emitted_parts.clear()
                raw_full.clear()
                is_first = True
                status_code, err_body = _consume_sse(cand_url, req_payload)
                if (
                    status_code == 503
                    and retry_i < 2
                    and not emitted_parts
                    and (cancel_event is None or not cancel_event.is_set())
                ):
                    self._log(
                        f"⏳ Gemini API 일시 과부하 (HTTP 503) → 재시도 ({retry_i + 1}/2)",
                        extra_secrets=(clean_key,),
                    )
                    if self._sleep_cancellable(0.8 * (retry_i + 1), cancel_event):
                        break
                    continue
                break
            if (
                status_code == 400
                and not emitted_parts
                and "thinkingConfig" in cand_gen_cfg
                and not self._is_bad_api_key_error(err_body)
            ):
                splitter.reset()
                if visual_filter is not None:
                    visual_filter.reset()
                emitted_parts.clear()
                raw_full.clear()
                is_first = True
                req_payload["generationConfig"] = dict(base_gen)
                status_code, err_body = _consume_sse(cand_url, req_payload)
            return status_code, err_body

        def _run_attempt(
            req_user_text: str,
            *,
            allow_defer_flush: bool = False,
        ) -> tuple[str, str, list[dict[str, Any]], dict[str, Any] | None]:
            nonlocal is_first
            with self._cache_lock:
                primary_model = self._model_fallback_map.get((key_hash, requested_model), requested_model)

            status_code, err_body = _try_model_stream(primary_model, req_user_text)
            if (
                status_code != 200
                and not emitted_parts
                and self._is_model_recoverable_error(status_code, err_body)
                and (cancel_event is None or not cancel_event.is_set())
            ):
                if primary_model != requested_model:
                    with self._cache_lock:
                        if self._model_fallback_map.get((key_hash, requested_model)) == primary_model:
                            self._model_fallback_map.pop((key_hash, requested_model), None)
                first_status = status_code
                exclude_set = (
                    {primary_model}
                    if requested_model in GEMINI_FREE_FALLBACK_MODELS
                    else {primary_model, requested_model}
                )
                cands = self._build_free_fallback_candidates(
                    clean_key,
                    primary_model,
                    exclude=exclude_set,
                    max_candidates=self._MAX_FALLBACK_TRIES,
                )
                for cand_model in cands[: self._MAX_FALLBACK_TRIES]:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    c_status, c_err = _try_model_stream(cand_model, req_user_text)
                    if c_status == 200:
                        with self._cache_lock:
                            self._model_fallback_map[(key_hash, requested_model)] = cand_model
                        with self._lock:
                            self._last_turn_used_fallback = True
                        self._log(
                            f"🔄 Gemini API 모델 자동 전환: {primary_model} → {cand_model} "
                            f"(HTTP {first_status}, 무료/계정 호환 모델로 자동 폴백)",
                            extra_secrets=(clean_key,),
                        )
                        status_code, err_body = 200, ""
                        break
                    status_code, err_body = c_status, c_err
                    if emitted_parts or not self._is_model_recoverable_error(c_status, c_err):
                        break

            if status_code != 200:
                safe_err = _scrub_secrets(err_body[:240], extra_secrets=(clean_key,))
                raise RuntimeError(f"Gemini API HTTP {status_code}: {safe_err}")

            if cancel_event is not None and cancel_event.is_set():
                splitter.reset()
                if visual_filter is not None:
                    visual_filter.reset()
                return "", "", [], None

            parsed_visuals: list[dict[str, Any]] = []
            if visual_filter is not None:
                try:
                    tail_safe, parsed_visuals = visual_filter.finalize()
                except Exception:
                    tail_safe, parsed_visuals = "", []
                if tail_safe:
                    _feed_splitter_delta(tail_safe)

            raw_joined = "".join(raw_full).strip()
            clean_spoken_text = _strip_study_visual_for_storage(raw_joined)

            pre_emit_drift, is_first = self._evaluate_pre_emit_drift_and_flush(
                spoken_text=clean_spoken_text,
                allow_defer_flush=allow_defer_flush,
                bilingual_active=bilingual_active,
                use_japanese_lock=bool(use_japanese_lock),
                ko_lock_eff=ko_lock_eff,
                char_data=char_data,
                splitter=splitter,
                emitted_parts=emitted_parts,
                is_first=is_first,
                on_sentence=on_sentence,
                on_sentence_pair=on_sentence_pair,
            )
            return clean_spoken_text, " ".join(emitted_parts).strip(), list(parsed_visuals or []), pre_emit_drift

        try:
            return self._execute_and_finalize_stream_turn(
                run_attempt=lambda req_txt, defer: _run_attempt(req_txt, allow_defer_flush=defer),
                effective_req_text=effective_req_text,
                text=text,
                history_user_text=history_user_text,
                prev_history=prev_history,
                chat_epoch=chat_epoch,
                next_turn=next_turn,
                should_refresh=should_refresh,
                eff_anchor=eff_anchor,
                char_data=char_data,
                use_japanese_lock=bool(use_japanese_lock),
                ko_lock_eff=ko_lock_eff,
                bilingual_active=bilingual_active,
                cancel_event=cancel_event,
                study_visual_cb=study_visual_cb,
                strip_study_visuals=True,
            )
        finally:
            splitter.reset()
            if visual_filter is not None:
                visual_filter.reset()


class OfficialClaudeApiBackend(BaseOfficialApiBackend):
    """
    Official Anthropic Claude Messages API SSE streaming backend (`https://api.anthropic.com/v1/messages`).
    Enforces strict HTTPS host allowlist, header-only `x-api-key` auth, bounded response sizes, and secret scrubbing.
    """

    _PROVIDER_NAME = "Claude"
    _ALLOWED_HOSTS = _ALLOWED_CLAUDE_API_HOSTS
    _CLIENT_TIMEOUT_TOTAL = 85.0
    _CLIENT_TIMEOUT_READ = 75.0
    ANTHROPIC_VERSION = "2023-06-01"
    _CLAUDE_404_FALLBACKS: dict[str, str] = {
        "claude-sonnet-5-5": "claude-sonnet-4-6",
        "claude-haiku-5-5": "claude-haiku-4-5",
        "claude-opus-5-5": "claude-opus-4-6",
        "claude-fable-5-2": "claude-opus-4-6",
    }
    _CLAUDE_404_FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
        "claude-sonnet-5-5": ("claude-sonnet-4-6", "claude-haiku-4-5"),
        "claude-haiku-5-5": ("claude-haiku-4-5", "claude-sonnet-4-6"),
        "claude-opus-5-5": ("claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"),
        "claude-fable-5-2": ("claude-opus-4-6", "claude-opus-5-5", "claude-sonnet-4-6", "claude-haiku-4-5"),
        "claude-opus-4-6": ("claude-sonnet-4-6", "claude-haiku-4-5"),
        "claude-sonnet-4-6": ("claude-haiku-4-5",),
    }
    _CLAUDE_DEFAULT_404_CHAIN: tuple[str, ...] = ("claude-sonnet-4-6", "claude-haiku-4-5")

    @classmethod
    def _get_404_fallback_candidates(cls, model: str, *, exclude: set[str] | None = None) -> list[str]:
        skip = set(exclude or ())
        skip.add(model)
        chain = list(cls._CLAUDE_404_FALLBACK_CHAINS.get(model, ()))
        single = cls._CLAUDE_404_FALLBACKS.get(model)
        if single and single not in chain:
            chain.insert(0, single)
        for d in cls._CLAUDE_DEFAULT_404_CHAIN:
            if d not in chain:
                chain.append(d)
        return [m for m in chain if m not in skip]

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _forbids_temperature(model: str) -> bool:
        """Return True for Claude 4.7+/5.x/Fable models where Anthropic rejects `temperature` with HTTP 400."""
        m = (model or "").strip().lower()
        if not m.startswith("claude-"):
            return False
        if "fable" in m:
            return True
        mv = re.search(r"-(\d+)(?:[.-](\d{1,2}))?(?:$|-)", m)
        if mv:
            major = int(mv.group(1))
            minor = int(mv.group(2) or 0)
            if major >= 5 or (major == 4 and minor >= 7):
                return True
        return False

    @staticmethod
    def _supports_adaptive_thinking(model: str) -> bool:
        """Return True for Claude 4.6+/5.x/Fable models supporting `output_config.effort` & adaptive thinking."""
        m = (model or "").strip().lower()
        if not m.startswith("claude-"):
            return False
        if "fable" in m:
            return True
        if "haiku-4-5" in m or "haiku-4.5" in m:
            return False
        mv = re.search(r"-(\d+)(?:[.-](\d{1,2}))?(?:$|-)", m)
        if mv:
            major = int(mv.group(1))
            minor = int(mv.group(2) or 0)
            if major >= 5 or (major == 4 and minor >= 6):
                return True
        return False

    @staticmethod
    def _normalize_messages(
        prev_history: list[dict[str, Any]],
        req_user_text: str,
        max_messages: int = 24,
    ) -> list[dict[str, Any]]:
        """
        Guarantee Anthropic Messages API invariants even past Turn 13:
        non-empty content, strictly starts with `user`, strictly alternating `user`/`assistant` roles.
        """
        keep_prev = max(0, (int(max_messages) - 2) // 2 * 2)
        tail = list(prev_history[-keep_prev:]) if keep_prev > 0 else []
        cleaned: list[dict[str, Any]] = []
        for item in tail:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            if not cleaned:
                if role != "user":
                    continue
                cleaned.append({"role": "user", "content": content})
            elif cleaned[-1]["role"] == role:
                cleaned[-1]["content"] = f"{cleaned[-1]['content']}\n{content}"
            else:
                cleaned.append({"role": role, "content": content})

        new_txt = str(req_user_text or "").strip()
        if new_txt:
            if cleaned and cleaned[-1]["role"] == "user":
                cleaned[-1]["content"] = f"{cleaned[-1]['content']}\n{new_txt}"
            else:
                cleaned.append({"role": "user", "content": new_txt})
        return cleaned

    @staticmethod
    def _extract_visible_text(content_blocks: list[Any]) -> str:
        """Join visible text blocks while ignoring hidden thinking/redacted_thinking blocks."""
        if not isinstance(content_blocks, list):
            return ""
        return "".join(
            str(b.get("text") or "")
            for b in content_blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )

    @classmethod
    def _apply_thinking_options(
        cls,
        payload: dict[str, Any],
        thinking_level: str,
        base_max_tokens: int,
        temperature: float,
    ) -> bool:
        """Attach model-safe Claude adaptive thinking & effort (never sends `temperature` on 4.7+/5.x or thinking)."""
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        model = str(payload.get("model") or "")
        forbids_temp = cls._forbids_temperature(model)
        adaptive = cls._supports_adaptive_thinking(model)
        if lvl == "low":
            if adaptive:
                payload["max_tokens"] = max(int(base_max_tokens), 1024)
                payload["output_config"] = {"effort": "low"}
                payload.pop("temperature", None)
                return True
            payload["max_tokens"] = int(base_max_tokens)
            if not forbids_temp:
                payload["temperature"] = temperature
            else:
                payload.pop("temperature", None)
            return False
        effort = {"medium": "medium", "high": "high", "xhigh": "max"}[lvl]
        extra = {"medium": 2048, "high": 4096, "xhigh": 8192}[lvl]
        payload["max_tokens"] = max(int(base_max_tokens) + extra, 3072)
        payload["thinking"] = {"type": "adaptive"}
        payload["output_config"] = {"effort": effort}
        payload.pop("temperature", None)
        return True

    @classmethod
    def _build_compat_payloads(
        cls,
        *,
        model: str,
        messages: list[dict[str, Any]],
        system_prompt: str,
        thinking_level: str,
        base_max_tokens: int,
        adaptive_floor: int,
        temperature: float,
        stream: bool,
    ) -> list[dict[str, Any]]:
        """Build deduplicated progressive HTTP-400 compatibility payloads (NEVER re-injecting `temperature` on fallback)."""
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        forbids_temp = cls._forbids_temperature(model)
        adaptive = cls._supports_adaptive_thinking(model)
        eff_base = max(int(base_max_tokens), int(adaptive_floor)) if adaptive else int(base_max_tokens)

        def _base() -> dict[str, Any]:
            req: dict[str, Any] = {"model": model, "messages": messages}
            if system_prompt:
                req["system"] = system_prompt
            if stream:
                req["stream"] = True
            return req

        candidates: list[dict[str, Any]] = []
        if not adaptive:
            # Non-adaptive models (e.g. claude-haiku-4-5): NEVER send `thinking: adaptive` or `output_config`
            p0 = _base()
            p0["max_tokens"] = int(base_max_tokens)
            if not forbids_temp:
                p0["temperature"] = temperature
            candidates.append(p0)
            if "temperature" in p0:
                p1 = _base()
                p1["max_tokens"] = int(base_max_tokens)
                candidates.append(p1)
        else:
            # Tier 0: optimal payload for adaptive model & thinking_level
            p0 = _base()
            if lvl == "low":
                p0["max_tokens"] = eff_base
                p0["output_config"] = {"effort": "low"}
            else:
                effort = {"medium": "medium", "high": "high", "xhigh": "max"}[lvl]
                extra = {"medium": 2048, "high": 4096, "xhigh": 8192}[lvl]
                p0["max_tokens"] = max(eff_base + extra, 3072)
                p0["thinking"] = {"type": "adaptive"}
                p0["output_config"] = {"effort": effort}
            candidates.append(p0)

            # Tier 1: downgrade xhigh `max` -> `high` (some models reject `max` effort)
            if lvl == "xhigh":
                p1 = _base()
                p1["max_tokens"] = max(eff_base + 4096, 3072)
                p1["thinking"] = {"type": "adaptive"}
                p1["output_config"] = {"effort": "high"}
                candidates.append(p1)

            # Tier 2: drop `thinking`, keep `output_config.effort` (when thinking itself is rejected)
            if lvl != "low":
                p2 = _base()
                p2["max_tokens"] = max(eff_base + 1536, 2048)
                p2["output_config"] = {"effort": "high" if lvl == "xhigh" else lvl}
                candidates.append(p2)

            # Tier 3: strip both `thinking` and `output_config` — NEVER inject `temperature`!
            p3 = _base()
            p3["max_tokens"] = eff_base
            candidates.append(p3)

            # Tier 4: bare base_max_tokens without `temperature`, `thinking`, or `output_config`
            if eff_base != int(base_max_tokens):
                p4 = _base()
                p4["max_tokens"] = int(base_max_tokens)
                candidates.append(p4)

        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for cand in candidates:
            sig = json.dumps(cand, sort_keys=True, ensure_ascii=False)
            if sig not in seen:
                seen.add(sig)
                out.append(cand)
        return out

    def _post_one_shot(
        self,
        *,
        api_key: str,
        model: str,
        prompt: str,
        thinking_level: str,
        base_max_tokens: int,
        adaptive_floor: int,
        temperature: float,
        timeout_sec: float,
    ) -> str:
        url = "https://api.anthropic.com/v1/messages"
        messages = [{"role": "user", "content": prompt}]
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        key_hash = self._key_hash(api_key)
        with self._cache_lock:
            primary_model = self._model_fallback_map.get((key_hash, model), model)

        tried_models: set[str] = set()
        candidates_queue: list[str] = [primary_model]
        last_status = 0
        last_err = ""
        idx_q = 0
        while idx_q < len(candidates_queue):
            active_model = candidates_queue[idx_q]
            idx_q += 1
            if active_model in tried_models:
                continue
            tried_models.add(active_model)
            payloads = self._build_compat_payloads(
                model=active_model,
                messages=messages,
                system_prompt="",
                thinking_level=lvl,
                base_max_tokens=base_max_tokens,
                adaptive_floor=adaptive_floor,
                temperature=temperature,
                stream=False,
            )
            for tier_idx, payload in self._ordered_compat_payloads(key_hash, active_model, lvl, False, payloads):
                status_code = 0
                data: Any = None
                err_body = ""
                for retry_i in range(3):
                    status_code, data, err_body = self._request_json_with_error(
                        "POST",
                        url,
                        headers=self._headers(api_key),
                        json_body=payload,
                        timeout=timeout_sec,
                        secret_to_scrub=api_key,
                    )
                    if status_code in (429, 529) and retry_i < 2:
                        time.sleep(0.8 * (retry_i + 1))
                        continue
                    break
                last_status, last_err = status_code, err_body
                if status_code == 200 and isinstance(data, dict):
                    with self._cache_lock:
                        self._compat_tier_cache[(key_hash, active_model, lvl, False)] = tier_idx
                        if active_model != model:
                            self._model_fallback_map[(key_hash, model)] = active_model
                    raw = self._extract_visible_text(data.get("content") or [])
                    stop_reason = str(data.get("stop_reason") or "")
                    if not raw.strip() and stop_reason == "max_tokens":
                        retry_payload = {
                            "model": active_model,
                            "messages": messages,
                            "max_tokens": max(int(payload.get("max_tokens", adaptive_floor)) * 2, 2048),
                        }
                        if "output_config" in payload:
                            retry_payload["output_config"] = {"effort": "low"}
                        r_sc, r_data, _ = self._request_json_with_error(
                            "POST",
                            url,
                            headers=self._headers(api_key),
                            json_body=retry_payload,
                            timeout=timeout_sec,
                            secret_to_scrub=api_key,
                        )
                        if r_sc == 400 and "output_config" in retry_payload:
                            retry_payload.pop("output_config", None)
                            r_sc, r_data, _ = self._request_json_with_error(
                                "POST",
                                url,
                                headers=self._headers(api_key),
                                json_body=retry_payload,
                                timeout=timeout_sec,
                                secret_to_scrub=api_key,
                            )
                        if r_sc == 200 and isinstance(r_data, dict):
                            raw = self._extract_visible_text(r_data.get("content") or [])
                    return raw
                if status_code != 400:
                    break
            if last_status == 404:
                if active_model != model:
                    with self._cache_lock:
                        if self._model_fallback_map.get((key_hash, model)) == active_model:
                            self._model_fallback_map.pop((key_hash, model), None)
                next_fbs = self._get_404_fallback_candidates(active_model, exclude=tried_models)
                if next_fbs:
                    fb_model = next_fbs[0]
                    self._log(
                        f"🔄 Claude API 모델 자동 전환: {active_model} → {fb_model} (HTTP 404)",
                        extra_secrets=(api_key,),
                    )
                    for cand_fb in next_fbs:
                        if cand_fb not in candidates_queue:
                            candidates_queue.append(cand_fb)
                    continue
            break
        if last_status and last_status != 200:
            self._log(
                f"⚠️ Claude API 보조 요청 실패 HTTP {last_status}: {last_err[:180]}",
                extra_secrets=(api_key,),
            )
        return ""

    def list_generate_models(self, api_key: str, timeout_sec: float = 10.0) -> list[str]:
        """Fetch available Claude model IDs from `GET https://api.anthropic.com/v1/models`."""
        if not str(api_key or "").strip():
            return []
        clean_key = _validate_api_key_header(api_key, "Claude")
        url = "https://api.anthropic.com/v1/models"
        status_code, data, err_body = self._request_json_with_error(
            "GET",
            url,
            headers={"x-api-key": clean_key, "anthropic-version": self.ANTHROPIC_VERSION},
            params={"limit": 100},
            timeout=timeout_sec,
            secret_to_scrub=clean_key,
        )
        if status_code != 200:
            detail = f": {err_body[:240]}" if err_body else ""
            raise RuntimeError(f"Claude 모델 목록 조회 실패 HTTP {status_code}{detail}")
        raw_rows = (data if isinstance(data, dict) else {}).get("data")
        rows = raw_rows if isinstance(raw_rows, list) else []
        out: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            mid = str(row.get("id") or "").strip()
            if not mid or not mid.lower().startswith("claude-"):
                continue
            if not _RE_SAFE_GEMINI_MODEL.fullmatch(mid) or ".." in mid:
                continue
            out.append(mid)
        return sorted(set(out))

    def translate_short_line(
        self,
        api_key: str,
        model: str,
        jp_text: str,
        style_guide: str = "",
        context_lines: list[str] | None = None,
        thinking_level: str = "low",
        timeout_sec: float | None = None,
    ) -> str:
        """Stateless one-shot Claude API translation for subtitle refinement."""
        clean_jp = str(jp_text or "").strip()
        if not clean_jp:
            return ""
        try:
            clean_key = _validate_api_key_header(api_key, "Claude")
            clean_model = _validate_api_model_id(model, default="claude-sonnet-5-5", provider_label="Claude")
        except (RuntimeError, ValueError):
            return ""
        eff_timeout = (
            float(timeout_sec)
            if timeout_sec is not None
            else {"low": 22.0, "medium": 35.0, "high": 55.0, "xhigh": 75.0}.get(thinking_level, 25.0)
        )
        prompt = self._build_subtitle_translation_prompt(clean_jp, style_guide=style_guide, context_lines=context_lines)
        try:
            raw = self._post_one_shot(
                api_key=clean_key,
                model=clean_model,
                prompt=prompt,
                thinking_level=thinking_level,
                base_max_tokens=260,
                adaptive_floor=1024,
                temperature=0.25,
                timeout_sec=eff_timeout,
            )
            return sanitize_korean_subtitle_out(raw)
        except Exception:
            return ""

    def generate_background_text(
        self,
        api_key: str,
        model: str,
        prompt: str,
        thinking_level: str = "low",
        timeout_sec: float = 40.0,
        max_output_tokens: int = 1200,
    ) -> str:
        """Stateless one-shot Claude API call for background memory extraction."""
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            return ""
        try:
            clean_key = _validate_api_key_header(api_key, "Claude")
            clean_model = _validate_api_model_id(model, default="claude-sonnet-5-5", provider_label="Claude")
        except (RuntimeError, ValueError):
            return ""
        base_max = max(300, int(max_output_tokens))
        eff_timeout = max(20.0, float(timeout_sec or 40.0))
        try:
            return self._post_one_shot(
                api_key=clean_key,
                model=clean_model,
                prompt=clean_prompt,
                thinking_level=thinking_level,
                base_max_tokens=base_max,
                adaptive_floor=max(base_max, 1600),
                temperature=0.2,
                timeout_sec=eff_timeout,
            ).strip()
        except Exception:
            return ""

    def send_and_stream(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        text: str,
        on_sentence: Callable[[str, bool], None],
        cancel_event: threading.Event | None = None,
        thinking_level: str = "low",
        bilingual_inline: bool = False,
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None = None,
        use_japanese_lock: bool = False,
        use_korean_lock: bool = False,
        temperature: float = 0.84,
        history_user_text: str | None = None,
        persona_refresh_block: str = "",
        persona_anchor_fallback: str = "",
        persona_anchor: str = "",
        char_data: dict[str, Any] | None = None,
        force_refresh: bool = False,
        drift_correction_note: str = "",
        is_prime_turn: bool = False,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            return ""
        clean_key = _validate_api_key_header(api_key, "Claude")
        if not str(text or "").strip():
            return ""
        clean_model = _validate_api_model_id(model, default="claude-sonnet-5-5", provider_label="Claude")
        key_hash = self._key_hash(clean_key)
        url = _validate_https_url("https://api.anthropic.com/v1/messages", _ALLOWED_CLAUDE_API_HOSTS)

        prev_history, sys_instr, chat_epoch, next_turn, eff_anchor, effective_req_text, should_refresh = (
            self._prepare_stream_turn(
                system_prompt=system_prompt,
                text=text,
                persona_refresh_block=persona_refresh_block,
                persona_anchor_fallback=persona_anchor_fallback,
                persona_anchor=persona_anchor,
                force_refresh=force_refresh,
                drift_correction_note=drift_correction_note,
                is_prime_turn=is_prime_turn,
            )
        )

        bilingual_active = bool(bilingual_inline and on_sentence_pair is not None)
        ko_lock_eff = bool(use_korean_lock and not use_japanese_lock)
        base_max = 1500 if bilingual_active else 950
        adaptive_floor = 2560 if bilingual_active else 2048
        eff_temp = round(_coerce_finite_float(temperature, 0.84, low=0.1, high=1.0), 2)
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        read_to = {"low": 65.0, "medium": 85.0, "high": 115.0, "xhigh": 140.0}.get(lvl, 75.0)

        splitter = self._create_stream_splitter(
            bilingual_active=bilingual_active,
            use_japanese_lock=bool(use_japanese_lock),
            ko_lock_eff=ko_lock_eff,
        )
        emitted_parts: list[str] = []
        raw_full: list[str] = []
        is_first = True

        def _consume_sse(req_payload: dict[str, Any]) -> tuple[int, str, str]:
            nonlocal is_first
            stop_reason = ""
            stream_kwargs: dict[str, Any] = {
                "headers": self._headers(clean_key),
                "json": req_payload,
            }
            if isinstance(self._client, httpx.Client):
                stream_kwargs["timeout"] = httpx.Timeout(read_to + 10.0, connect=8.0, read=read_to, write=10.0, pool=5.0)
            try:
                with self._client.stream("POST", url, **stream_kwargs) as resp:
                    if resp.status_code != 200:
                        return resp.status_code, self._read_bounded_err_body(resp, secret_to_scrub=clean_key), ""

                    total_chars = 0
                    for line in resp.iter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        if not line:
                            continue
                        if len(line) > _MAX_GEMINI_SSE_LINE_CHARS:
                            raise RuntimeError("Claude API SSE line exceeds safety size limit")
                        total_chars += len(line)
                        if total_chars > _MAX_GEMINI_SSE_TOTAL_CHARS:
                            raise RuntimeError("Claude API SSE response exceeds safety size limit")
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_str)
                        except Exception:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        ev_type = str(obj.get("type") or "")
                        if ev_type == "error":
                            err_obj = obj.get("error") if isinstance(obj.get("error"), dict) else {}
                            err_type = str(err_obj.get("type") or "").strip()
                            err_msg = str(err_obj.get("message") or data_str).strip()
                            scrubbed = _scrub_secrets(
                                f"{err_type}: {err_msg}" if err_type else err_msg,
                                extra_secrets=(clean_key,),
                            )
                            if err_type == "overloaded_error" or "overloaded" in err_msg.lower():
                                return 529, scrubbed, "error"
                            return 500, scrubbed, "error"
                        if ev_type == "message_delta":
                            md = obj.get("delta")
                            if isinstance(md, dict) and md.get("stop_reason"):
                                stop_reason = str(md.get("stop_reason") or "")
                            continue
                        if ev_type == "message_stop":
                            break
                        if ev_type != "content_block_delta":
                            continue
                        delta_obj = obj.get("delta") or {}
                        if not isinstance(delta_obj, dict) or delta_obj.get("type") != "text_delta":
                            continue
                        delta = str(delta_obj.get("text") or "")
                        if not delta:
                            continue
                        raw_full.append(delta)
                        if bilingual_active:
                            assert isinstance(splitter, BilingualSentenceStreamParser)
                            assert on_sentence_pair is not None
                            for jp_sent, kr_fut in splitter.feed_delta(delta):
                                on_sentence_pair(jp_sent, kr_fut, is_first)
                                emitted_parts.append(jp_sent)
                                is_first = False
                        else:
                            assert isinstance(splitter, IncrementalSentenceSplitter)
                            for sent in splitter.feed_delta(delta):
                                on_sentence(sent, is_first)
                                emitted_parts.append(sent)
                                is_first = False
                    return 200, "", stop_reason
            except httpx.HTTPError as exc:
                raise RuntimeError(_scrub_secrets(f"Claude API 스트리밍 오류: {exc}", extra_secrets=(clean_key,))) from None

        def _run_attempt(
            req_user_text: str,
            *,
            allow_defer_flush: bool = False,
        ) -> tuple[str, str, dict[str, Any] | None]:
            nonlocal is_first
            msgs = self._normalize_messages(prev_history, req_user_text, max_messages=24)
            with self._cache_lock:
                primary_model = self._model_fallback_map.get((key_hash, clean_model), clean_model)
            active_model = primary_model
            status_code = 0
            err_body = ""
            stop_reason = ""
            used_max_tokens = adaptive_floor
            used_output_config = False

            tried_models: set[str] = set()
            candidates_queue: list[str] = [primary_model]
            idx_q = 0
            while idx_q < len(candidates_queue):
                active_model = candidates_queue[idx_q]
                idx_q += 1
                if active_model in tried_models:
                    continue
                tried_models.add(active_model)
                payloads = self._build_compat_payloads(
                    model=active_model,
                    messages=msgs,
                    system_prompt=sys_instr,
                    thinking_level=lvl,
                    base_max_tokens=base_max,
                    adaptive_floor=adaptive_floor,
                    temperature=eff_temp,
                    stream=True,
                )
                for tier_idx, req_payload in self._ordered_compat_payloads(key_hash, active_model, lvl, True, payloads):
                    used_max_tokens = int(req_payload.get("max_tokens", adaptive_floor))
                    used_output_config = "output_config" in req_payload
                    for retry_i in range(3):
                        splitter.reset()
                        emitted_parts.clear()
                        raw_full.clear()
                        is_first = True
                        status_code, err_body, stop_reason = _consume_sse(req_payload)
                        if (
                            status_code in (429, 529)
                            and retry_i < 2
                            and not emitted_parts
                            and (cancel_event is None or not cancel_event.is_set())
                        ):
                            self._log(
                                f"⏳ Claude API 일시 과부하/속도 제한 (HTTP {status_code}) → 재시도 ({retry_i + 1}/2)",
                                extra_secrets=(clean_key,),
                            )
                            if self._sleep_cancellable(0.8 * (retry_i + 1), cancel_event):
                                break
                            continue
                        break
                    if status_code == 200:
                        with self._cache_lock:
                            self._compat_tier_cache[(key_hash, active_model, lvl, True)] = tier_idx
                            if active_model != clean_model:
                                self._model_fallback_map[(key_hash, clean_model)] = active_model
                        if active_model != primary_model:
                            with self._lock:
                                self._last_turn_used_fallback = True
                        break
                    if status_code != 400:
                        break
                if status_code == 200:
                    break
                if status_code == 404 and (cancel_event is None or not cancel_event.is_set()):
                    if active_model != clean_model:
                        with self._cache_lock:
                            if self._model_fallback_map.get((key_hash, clean_model)) == active_model:
                                self._model_fallback_map.pop((key_hash, clean_model), None)
                    next_fbs = self._get_404_fallback_candidates(active_model, exclude=tried_models)
                    if next_fbs:
                        fb_model = next_fbs[0]
                        self._log(
                            f"🔄 Claude API 모델 자동 전환: {active_model} → {fb_model} (HTTP 404)",
                            extra_secrets=(clean_key,),
                        )
                        for cand_fb in next_fbs:
                            if cand_fb not in candidates_queue:
                                candidates_queue.append(cand_fb)
                        continue
                break

            if status_code != 200:
                safe_err = _scrub_secrets(err_body[:240], extra_secrets=(clean_key,))
                raise RuntimeError(f"Claude API HTTP {status_code}: {safe_err}")

            # Retry once with higher max_tokens if adaptive thinking exhausted the token budget with 0 visible text
            if (
                not "".join(raw_full).strip()
                and stop_reason == "max_tokens"
                and (cancel_event is None or not cancel_event.is_set())
            ):
                splitter.reset()
                emitted_parts.clear()
                raw_full.clear()
                is_first = True
                retry_payload: dict[str, Any] = {
                    "model": active_model,
                    "messages": msgs,
                    "stream": True,
                    "max_tokens": max(used_max_tokens * 2, 4096),
                }
                if sys_instr:
                    retry_payload["system"] = sys_instr
                if used_output_config:
                    retry_payload["output_config"] = {"effort": "low"}
                r_sc, r_err, r_stop = _consume_sse(retry_payload)
                if r_sc == 400 and "output_config" in retry_payload:
                    splitter.reset()
                    emitted_parts.clear()
                    raw_full.clear()
                    is_first = True
                    retry_payload.pop("output_config", None)
                    r_sc, r_err, r_stop = _consume_sse(retry_payload)
                if r_sc != 200:
                    safe_err = _scrub_secrets(r_err[:240], extra_secrets=(clean_key,))
                    raise RuntimeError(f"Claude API HTTP {r_sc}: {safe_err}")
                stop_reason = r_stop
                if not "".join(raw_full).strip() and stop_reason == "max_tokens":
                    raise RuntimeError(
                        "Claude API 추론 토큰 한도 초과로 빈 응답이 반환되었습니다 (stop_reason=max_tokens)."
                    )

            if not "".join(raw_full).strip() and stop_reason == "refusal":
                raise RuntimeError("Claude API가 안전 정책으로 응답을 거부했습니다 (refusal).")

            if cancel_event is not None and cancel_event.is_set():
                splitter.reset()
                return "", "", [], None

            raw_joined = "".join(raw_full).strip()
            pre_emit_drift, is_first = self._evaluate_pre_emit_drift_and_flush(
                spoken_text=raw_joined,
                allow_defer_flush=allow_defer_flush,
                bilingual_active=bilingual_active,
                use_japanese_lock=bool(use_japanese_lock),
                ko_lock_eff=ko_lock_eff,
                char_data=char_data,
                splitter=splitter,
                emitted_parts=emitted_parts,
                is_first=is_first,
                on_sentence=on_sentence,
                on_sentence_pair=on_sentence_pair,
            )
            return raw_joined, " ".join(emitted_parts).strip(), [], pre_emit_drift

        try:
            return self._execute_and_finalize_stream_turn(
                run_attempt=lambda req_txt, defer: _run_attempt(req_txt, allow_defer_flush=defer),
                effective_req_text=effective_req_text,
                text=text,
                history_user_text=history_user_text,
                prev_history=prev_history,
                chat_epoch=chat_epoch,
                next_turn=next_turn,
                should_refresh=should_refresh,
                eff_anchor=eff_anchor,
                char_data=char_data,
                use_japanese_lock=bool(use_japanese_lock),
                ko_lock_eff=ko_lock_eff,
                bilingual_active=bilingual_active,
                cancel_event=cancel_event,
            )
        finally:
            splitter.reset()


class OfficialOpenAIApiBackend(BaseOfficialApiBackend):
    """
    Official OpenAI ChatGPT REST SSE streaming backend (`https://api.openai.com/v1/chat/completions`).
    Enforces strict HTTPS host allowlist, Bearer header auth, bounded response sizes, and secret scrubbing.
    """

    _PROVIDER_NAME = "OpenAI"
    _ALLOWED_HOSTS = _ALLOWED_OPENAI_API_HOSTS
    _CLIENT_TIMEOUT_TOTAL = 90.0
    _CLIENT_TIMEOUT_READ = 70.0
    _OPENAI_404_FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
        "gpt-6.2-astra": ("gpt-6.2-sol", "gpt-5.4", "gpt-5.4-mini", "gpt-4o-mini"),
        "gpt-6.2-sol": ("gpt-6-luna", "gpt-5.4-mini", "gpt-4o-mini"),
        "gpt-6-luna": ("gpt-5.4-mini", "gpt-4o-mini"),
        "gpt-5.4": ("gpt-5.4-mini", "gpt-4o-mini"),
        "gpt-5.4-nano": ("gpt-5.4-mini", "gpt-4o-mini"),
        "gpt-5.4-mini": ("gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"),
        "gpt-5-mini": ("gpt-5.4-mini", "gpt-4o-mini"),
        "gpt-4.1-mini": ("gpt-5.4-mini", "gpt-4o-mini"),
    }
    _OPENAI_DEFAULT_404_CHAIN: tuple[str, ...] = ("gpt-5.4-mini", "gpt-4o-mini")

    @classmethod
    def _get_404_fallback_candidates(cls, model: str, *, exclude: set[str] | None = None) -> list[str]:
        skip = set(exclude or ())
        skip.add(model)
        chain = list(cls._OPENAI_404_FALLBACK_CHAINS.get(model, ()))
        for d in cls._OPENAI_DEFAULT_404_CHAIN:
            if d not in chain:
                chain.append(d)
        return [m for m in chain if m not in skip]

    @staticmethod
    def _headers(api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        m = (model or "").strip().lower()
        if "-chat" in m:
            return False
        return m.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))

    @staticmethod
    def _supports_reasoning_none(model: str) -> bool:
        """Return True ONLY for OpenAI reasoning models that accept `reasoning_effort='none'` (`gpt-5.4*`, `gpt-6-luna*`)."""
        m = (model or "").strip().lower()
        if "-chat" in m:
            return False
        return m.startswith(("gpt-5.4", "gpt-6-luna"))

    @staticmethod
    def _extract_content_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") in ("text", "output_text", None):
                    txt = item.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
                    elif isinstance(txt, dict) and isinstance(txt.get("value"), str):
                        parts.append(txt["value"])
            return "".join(parts)
        return ""

    @staticmethod
    def _convert_system_to_user_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fallback for legacy `o1-mini`/`o1-preview` models that reject `role: system`."""
        sys_parts: list[str] = []
        rest: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if str(msg.get("role") or "").lower() == "system":
                c = str(msg.get("content") or "").strip()
                if c:
                    sys_parts.append(c)
            else:
                rest.append(dict(msg))
        if not sys_parts:
            return rest
        prefix = "\n\n".join(sys_parts)
        if rest and str(rest[0].get("role") or "").lower() == "user":
            rest[0] = {"role": "user", "content": f"{prefix}\n\n{rest[0].get('content', '')}"}
            return rest
        return [{"role": "user", "content": prefix}] + rest

    def _build_chat_payload(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        thinking_level: str,
        base_max_tokens: int,
        temperature: float,
        stream: bool,
        compat_tier: int = 0,
    ) -> dict[str, Any]:
        """Build OpenAI chat/completions payload with progressive compatibility fallback tiers (0..4)."""
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        is_reasoning = self._is_reasoning_model(model)
        supports_none = self._supports_reasoning_none(model)
        eff_base = max(int(base_max_tokens), 1024 if base_max_tokens >= 600 else 512) if is_reasoning else int(base_max_tokens)
        req: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if stream:
            req["stream"] = True

        if is_reasoning:
            if compat_tier == 0:
                if lvl == "low" and supports_none:
                    req["max_completion_tokens"] = eff_base + 512
                    req["reasoning_effort"] = "none"
                    req["temperature"] = temperature
                else:
                    extra = {"low": 1536, "medium": 3072, "high": 5120, "xhigh": 8192}[lvl]
                    req["max_completion_tokens"] = eff_base + extra
                    req["reasoning_effort"] = lvl
            elif compat_tier == 1:
                if lvl == "low" and supports_none:
                    req["max_completion_tokens"] = eff_base + 512
                    req["reasoning_effort"] = "none"
                elif lvl == "xhigh":
                    req["max_completion_tokens"] = eff_base + 5120
                    req["reasoning_effort"] = "high"
                else:
                    req["max_completion_tokens"] = eff_base + 2048
            elif compat_tier == 2:
                if lvl == "low" and supports_none:
                    req["max_completion_tokens"] = eff_base + 1536
                    req["reasoning_effort"] = "low"
                else:
                    req["max_completion_tokens"] = eff_base + 2048
            elif compat_tier == 3:
                req["max_completion_tokens"] = eff_base + 2048
            elif compat_tier == 4:
                req["messages"] = self._convert_system_to_user_messages(messages)
                req["max_completion_tokens"] = eff_base + 2048
            else:
                req["max_tokens"] = int(base_max_tokens)
        else:
            if compat_tier == 0:
                req["max_completion_tokens"] = int(base_max_tokens)
                req["temperature"] = temperature
            elif compat_tier == 1:
                req["max_tokens"] = int(base_max_tokens)
                req["temperature"] = temperature
            else:
                req["max_tokens"] = int(base_max_tokens)
        return req

    def _build_compat_payloads(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        thinking_level: str,
        base_max_tokens: int,
        temperature: float,
        stream: bool,
    ) -> list[dict[str, Any]]:
        """Build deduplicated OpenAI chat/completions payloads so identical payloads are never retried on HTTP 400."""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tier in (0, 1, 2, 3, 4, 5):
            cand = self._build_chat_payload(
                model=model,
                messages=messages,
                thinking_level=thinking_level,
                base_max_tokens=base_max_tokens,
                temperature=temperature,
                stream=stream,
                compat_tier=tier,
            )
            sig = json.dumps(cand, sort_keys=True, ensure_ascii=False)
            if sig not in seen:
                seen.add(sig)
                out.append(cand)
        return out

    def list_generate_models(self, api_key: str, timeout_sec: float = 10.0) -> list[str]:
        """Fetch chat-capable OpenAI model IDs from `GET https://api.openai.com/v1/models`."""
        if not str(api_key or "").strip():
            return []
        clean_key = _validate_api_key_header(api_key, "OpenAI")
        url = "https://api.openai.com/v1/models"
        status_code, data, err_body = self._request_json_with_error(
            "GET",
            url,
            headers={"Authorization": f"Bearer {clean_key}"},
            timeout=timeout_sec,
            secret_to_scrub=clean_key,
        )
        if status_code != 200:
            detail = f": {err_body[:240]}" if err_body else ""
            raise RuntimeError(f"OpenAI 모델 목록 조회 실패 HTTP {status_code}{detail}")
        raw_rows = (data if isinstance(data, dict) else {}).get("data")
        rows = raw_rows if isinstance(raw_rows, list) else []
        skip_tokens = (
            "embedding",
            "whisper",
            "tts",
            "dall-e",
            "sora",
            "realtime",
            "audio",
            "transcribe",
            "moderation",
            "image",
            "search",
            "instruct",
            "babbage",
            "davinci",
            "codex",
            "computer-use",
        )
        out: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            mid = str(row.get("id") or "").strip()
            low = mid.lower()
            if not low.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
                continue
            if any(tok in low for tok in skip_tokens):
                continue
            if not _RE_SAFE_GEMINI_MODEL.fullmatch(mid) or ".." in mid:
                continue
            out.append(mid)
        return sorted(set(out))

    def _post_one_shot(
        self,
        api_key: str,
        model: str,
        prompt: str,
        *,
        thinking_level: str,
        base_max_tokens: int,
        temperature: float,
        timeout_sec: float,
    ) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        messages = [{"role": "user", "content": prompt}]
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        key_hash = self._key_hash(api_key)
        with self._cache_lock:
            primary_model = self._model_fallback_map.get((key_hash, model), model)

        tried_models: set[str] = set()
        candidates_queue: list[str] = [primary_model]
        last_status = 0
        last_err = ""
        idx_q = 0
        while idx_q < len(candidates_queue):
            active_model = candidates_queue[idx_q]
            idx_q += 1
            if active_model in tried_models:
                continue
            tried_models.add(active_model)
            payloads = self._build_compat_payloads(
                model=active_model,
                messages=messages,
                thinking_level=lvl,
                base_max_tokens=base_max_tokens,
                temperature=temperature,
                stream=False,
            )
            for tier_idx, payload in self._ordered_compat_payloads(key_hash, active_model, lvl, False, payloads):
                status_code = 0
                data: Any = None
                err_body = ""
                for retry_i in range(3):
                    status_code, data, err_body = self._request_json_with_error(
                        "POST",
                        url,
                        headers=self._headers(api_key),
                        json_body=payload,
                        timeout=timeout_sec,
                        secret_to_scrub=api_key,
                    )
                    if status_code in (429, 503) and retry_i < 2:
                        time.sleep(0.8 * (retry_i + 1))
                        continue
                    break
                last_status, last_err = status_code, err_body
                if status_code == 200 and isinstance(data, dict):
                    with self._cache_lock:
                        self._compat_tier_cache[(key_hash, active_model, lvl, False)] = tier_idx
                        if active_model != model:
                            self._model_fallback_map[(key_hash, model)] = active_model
                    choices = data.get("choices")
                    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                        return ""
                    msg = choices[0].get("message")
                    txt = self._extract_content_text(msg.get("content") if isinstance(msg, dict) else None)
                    fin = str(choices[0].get("finish_reason") or "")
                    if not txt.strip() and fin == "length":
                        retry_p = dict(payload)
                        retry_p.pop("temperature", None)
                        cur_tok = int(retry_p.get("max_completion_tokens") or retry_p.get("max_tokens") or base_max_tokens)
                        if "max_completion_tokens" in retry_p:
                            retry_p["max_completion_tokens"] = max(cur_tok * 2, 2560)
                        else:
                            retry_p["max_tokens"] = max(cur_tok * 2, 2048)
                        if self._is_reasoning_model(active_model):
                            retry_p["reasoning_effort"] = "none" if self._supports_reasoning_none(active_model) else "low"
                        r_sc, r_data, _ = self._request_json_with_error(
                            "POST",
                            url,
                            headers=self._headers(api_key),
                            json_body=retry_p,
                            timeout=timeout_sec,
                            secret_to_scrub=api_key,
                        )
                        if r_sc == 400 and retry_p.get("reasoning_effort") == "none":
                            retry_p["reasoning_effort"] = "low"
                            r_sc, r_data, _ = self._request_json_with_error(
                                "POST",
                                url,
                                headers=self._headers(api_key),
                                json_body=retry_p,
                                timeout=timeout_sec,
                                secret_to_scrub=api_key,
                            )
                        if r_sc == 200 and isinstance(r_data, dict):
                            rc = r_data.get("choices")
                            if isinstance(rc, list) and rc and isinstance(rc[0], dict):
                                r_msg = rc[0].get("message")
                                txt = self._extract_content_text(r_msg.get("content") if isinstance(r_msg, dict) else None)
                    return txt
                if status_code != 400:
                    break
            if last_status == 404:
                if active_model != model:
                    with self._cache_lock:
                        if self._model_fallback_map.get((key_hash, model)) == active_model:
                            self._model_fallback_map.pop((key_hash, model), None)
                next_fbs = self._get_404_fallback_candidates(active_model, exclude=tried_models)
                if next_fbs:
                    fb_model = next_fbs[0]
                    self._log(
                        f"🔄 OpenAI API 모델 자동 전환: {active_model} → {fb_model} (HTTP 404)",
                        extra_secrets=(api_key,),
                    )
                    for cand_fb in next_fbs:
                        if cand_fb not in candidates_queue:
                            candidates_queue.append(cand_fb)
                    continue
            break
        if last_status and last_status != 200:
            self._log(
                f"⚠️ OpenAI API 보조 요청 실패 HTTP {last_status}: {last_err[:180]}",
                extra_secrets=(api_key,),
            )
        return ""

    def translate_short_line(
        self,
        api_key: str,
        model: str,
        jp_text: str,
        style_guide: str = "",
        context_lines: list[str] | None = None,
        thinking_level: str = "low",
        timeout_sec: float | None = None,
    ) -> str:
        """Stateless one-shot OpenAI API translation for subtitle refinement."""
        clean_jp = str(jp_text or "").strip()
        if not clean_jp:
            return ""
        try:
            clean_key = _validate_api_key_header(api_key, "OpenAI")
            clean_model = _validate_api_model_id(model, default="gpt-5.4-mini", provider_label="OpenAI")
        except (RuntimeError, ValueError):
            return ""
        eff_timeout = (
            float(timeout_sec)
            if timeout_sec is not None
            else {"low": 25.0, "medium": 40.0, "high": 65.0, "xhigh": 85.0}.get(thinking_level, 28.0)
        )
        prompt = self._build_subtitle_translation_prompt(clean_jp, style_guide=style_guide, context_lines=context_lines)
        try:
            raw = self._post_one_shot(
                clean_key,
                clean_model,
                prompt,
                thinking_level=thinking_level,
                base_max_tokens=260,
                temperature=0.25,
                timeout_sec=eff_timeout,
            )
            return sanitize_korean_subtitle_out(raw)
        except Exception:
            return ""

    def generate_background_text(
        self,
        api_key: str,
        model: str,
        prompt: str,
        thinking_level: str = "low",
        timeout_sec: float = 40.0,
        max_output_tokens: int = 1200,
    ) -> str:
        """Stateless one-shot OpenAI API call for background memory extraction."""
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            return ""
        try:
            clean_key = _validate_api_key_header(api_key, "OpenAI")
            clean_model = _validate_api_model_id(model, default="gpt-5.4-mini", provider_label="OpenAI")
        except (RuntimeError, ValueError):
            return ""
        try:
            return self._post_one_shot(
                clean_key,
                clean_model,
                clean_prompt,
                thinking_level=thinking_level,
                base_max_tokens=max(300, int(max_output_tokens)),
                temperature=0.2,
                timeout_sec=max(20.0, float(timeout_sec or 45.0)),
            ).strip()
        except Exception:
            return ""

    def send_and_stream(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        text: str,
        on_sentence: Callable[[str, bool], None],
        cancel_event: threading.Event | None = None,
        thinking_level: str = "low",
        bilingual_inline: bool = False,
        on_sentence_pair: Callable[[str, Future[str], bool], None] | None = None,
        use_japanese_lock: bool = False,
        use_korean_lock: bool = False,
        temperature: float = 0.84,
        history_user_text: str | None = None,
        persona_refresh_block: str = "",
        persona_anchor_fallback: str = "",
        persona_anchor: str = "",
        char_data: dict[str, Any] | None = None,
        force_refresh: bool = False,
        drift_correction_note: str = "",
        is_prime_turn: bool = False,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            return ""
        clean_key = _validate_api_key_header(api_key, "OpenAI")
        if not str(text or "").strip():
            return ""
        clean_model = _validate_api_model_id(model, default="gpt-5.4-mini", provider_label="OpenAI")
        key_hash = self._key_hash(clean_key)
        url = _validate_https_url("https://api.openai.com/v1/chat/completions", _ALLOWED_OPENAI_API_HOSTS)

        prev_history, sys_instr, chat_epoch, next_turn, eff_anchor, effective_req_text, should_refresh = (
            self._prepare_stream_turn(
                system_prompt=system_prompt,
                text=text,
                persona_refresh_block=persona_refresh_block,
                persona_anchor_fallback=persona_anchor_fallback,
                persona_anchor=persona_anchor,
                force_refresh=force_refresh,
                drift_correction_note=drift_correction_note,
                is_prime_turn=is_prime_turn,
            )
        )

        bilingual_active = bool(bilingual_inline and on_sentence_pair is not None)
        ko_lock_eff = bool(use_korean_lock and not use_japanese_lock)
        base_max = 1500 if bilingual_active else 950
        eff_temp = round(_coerce_finite_float(temperature, 0.84, low=0.1, high=1.25), 2)
        lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
        read_to = {"low": 65.0, "medium": 85.0, "high": 115.0, "xhigh": 140.0}.get(lvl, 70.0)

        splitter = self._create_stream_splitter(
            bilingual_active=bilingual_active,
            use_japanese_lock=bool(use_japanese_lock),
            ko_lock_eff=ko_lock_eff,
        )
        emitted_parts: list[str] = []
        raw_full: list[str] = []
        is_first = True

        def _make_messages(req_user_text: str) -> list[dict[str, Any]]:
            msgs: list[dict[str, Any]] = []
            if sys_instr:
                msgs.append({"role": "system", "content": sys_instr})
            # Slice even pairs (`prev_history[-22:]`) so Turn 13+ never starts with an orphaned assistant message!
            tail = [m for m in prev_history[-22:] if isinstance(m, dict) and str(m.get("content") or "").strip()]
            while tail and str(tail[0].get("role") or "").lower() != "user":
                tail.pop(0)
            msgs.extend(tail)
            msgs.append({"role": "user", "content": req_user_text})
            return msgs

        def _consume_sse(req_payload: dict[str, Any]) -> tuple[int, str, str, str]:
            nonlocal is_first
            finish_reason = ""
            refusal_parts: list[str] = []
            stream_kwargs: dict[str, Any] = {
                "headers": self._headers(clean_key),
                "json": req_payload,
            }
            if isinstance(self._client, httpx.Client):
                stream_kwargs["timeout"] = httpx.Timeout(read_to + 15.0, connect=8.0, read=read_to, write=10.0, pool=5.0)
            try:
                with self._client.stream("POST", url, **stream_kwargs) as resp:
                    if resp.status_code != 200:
                        return resp.status_code, self._read_bounded_err_body(resp, secret_to_scrub=clean_key), "", ""

                    total_chars = 0
                    for line in resp.iter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        if not line:
                            continue
                        if len(line) > _MAX_GEMINI_SSE_LINE_CHARS:
                            raise RuntimeError("OpenAI API SSE line exceeds safety size limit")
                        total_chars += len(line)
                        if total_chars > _MAX_GEMINI_SSE_TOTAL_CHARS:
                            raise RuntimeError("OpenAI API SSE response exceeds safety size limit")
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_str)
                        except Exception:
                            continue
                        if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
                            err_obj = obj["error"]
                            err_type = str(err_obj.get("type") or err_obj.get("code") or "").strip()
                            err_msg = str(err_obj.get("message") or data_str).strip()
                            scrubbed = _scrub_secrets(
                                f"{err_type}: {err_msg}" if err_type else err_msg,
                                extra_secrets=(clean_key,),
                            )
                            low_err = f"{err_type} {err_msg}".lower()
                            if "rate_limit" in low_err or "too many requests" in low_err:
                                return 429, scrubbed, "", ""
                            if "overloaded" in low_err or "service_unavailable" in low_err:
                                return 503, scrubbed, "", ""
                            return 500, scrubbed, "", ""
                        choices = obj.get("choices") if isinstance(obj, dict) else None
                        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                            continue
                        fr = choices[0].get("finish_reason")
                        if fr:
                            finish_reason = str(fr)
                        delta_obj = choices[0].get("delta") or {}
                        if not isinstance(delta_obj, dict):
                            continue
                        ref = delta_obj.get("refusal")
                        if isinstance(ref, str) and ref:
                            refusal_parts.append(ref)
                        delta = self._extract_content_text(delta_obj.get("content"))
                        if not delta:
                            continue
                        raw_full.append(delta)
                        if bilingual_active:
                            assert isinstance(splitter, BilingualSentenceStreamParser)
                            assert on_sentence_pair is not None
                            for jp_sent, kr_fut in splitter.feed_delta(delta):
                                on_sentence_pair(jp_sent, kr_fut, is_first)
                                emitted_parts.append(jp_sent)
                                is_first = False
                        else:
                            assert isinstance(splitter, IncrementalSentenceSplitter)
                            for sent in splitter.feed_delta(delta):
                                on_sentence(sent, is_first)
                                emitted_parts.append(sent)
                                is_first = False
                    return 200, "", finish_reason, "".join(refusal_parts).strip()
            except httpx.HTTPError as exc:
                raise RuntimeError(_scrub_secrets(f"OpenAI API 스트리밍 오류: {exc}", extra_secrets=(clean_key,))) from None

        def _run_attempt(
            req_user_text: str,
            *,
            allow_defer_flush: bool = False,
        ) -> tuple[str, str, dict[str, Any] | None]:
            nonlocal is_first
            msgs = _make_messages(req_user_text)
            with self._cache_lock:
                primary_model = self._model_fallback_map.get((key_hash, clean_model), clean_model)
            active_model = primary_model
            status_code = 0
            err_body = ""
            finish_reason = ""
            refusal_text = ""
            used_payload: dict[str, Any] = {}

            tried_models: set[str] = set()
            candidates_queue: list[str] = [primary_model]
            idx_q = 0
            while idx_q < len(candidates_queue):
                active_model = candidates_queue[idx_q]
                idx_q += 1
                if active_model in tried_models:
                    continue
                tried_models.add(active_model)
                payloads = self._build_compat_payloads(
                    model=active_model,
                    messages=msgs,
                    thinking_level=lvl,
                    base_max_tokens=base_max,
                    temperature=eff_temp,
                    stream=True,
                )
                for tier_idx, req_payload in self._ordered_compat_payloads(key_hash, active_model, lvl, True, payloads):
                    used_payload = req_payload
                    for retry_i in range(3):
                        splitter.reset()
                        emitted_parts.clear()
                        raw_full.clear()
                        is_first = True
                        status_code, err_body, finish_reason, refusal_text = _consume_sse(req_payload)
                        if (
                            status_code in (429, 503)
                            and retry_i < 2
                            and not emitted_parts
                            and (cancel_event is None or not cancel_event.is_set())
                        ):
                            self._log(
                                f"⏳ OpenAI API 일시 과부하/속도 제한 (HTTP {status_code}) → 재시도 ({retry_i + 1}/2)",
                                extra_secrets=(clean_key,),
                            )
                            if self._sleep_cancellable(0.8 * (retry_i + 1), cancel_event):
                                break
                            continue
                        break
                    if status_code == 200:
                        with self._cache_lock:
                            self._compat_tier_cache[(key_hash, active_model, lvl, True)] = tier_idx
                            if active_model != clean_model:
                                self._model_fallback_map[(key_hash, clean_model)] = active_model
                        if active_model != primary_model:
                            with self._lock:
                                self._last_turn_used_fallback = True
                        break
                    if status_code != 400:
                        break
                if status_code == 200:
                    break
                if status_code == 404 and (cancel_event is None or not cancel_event.is_set()):
                    if active_model != clean_model:
                        with self._cache_lock:
                            if self._model_fallback_map.get((key_hash, clean_model)) == active_model:
                                self._model_fallback_map.pop((key_hash, clean_model), None)
                    next_fbs = self._get_404_fallback_candidates(active_model, exclude=tried_models)
                    if next_fbs:
                        fb_model = next_fbs[0]
                        self._log(
                            f"🔄 OpenAI API 모델 자동 전환: {active_model} → {fb_model} (HTTP 404)",
                            extra_secrets=(clean_key,),
                        )
                        for cand_fb in next_fbs:
                            if cand_fb not in candidates_queue:
                                candidates_queue.append(cand_fb)
                        continue
                break

            if status_code != 200:
                safe_err = _scrub_secrets(err_body[:240], extra_secrets=(clean_key,))
                raise RuntimeError(f"OpenAI API HTTP {status_code}: {safe_err}")

            if refusal_text and not "".join(raw_full).strip():
                safe_ref = _scrub_secrets(refusal_text[:180], extra_secrets=(clean_key,))
                raise RuntimeError(f"OpenAI API가 응답을 거부했습니다 (refusal): {safe_ref}")

            # Retry once with higher token budget / lower effort if reasoning exhausted max_completion_tokens
            if (
                not "".join(raw_full).strip()
                and finish_reason == "length"
                and (cancel_event is None or not cancel_event.is_set())
            ):
                splitter.reset()
                emitted_parts.clear()
                raw_full.clear()
                is_first = True
                retry_payload = dict(used_payload)
                retry_payload.pop("temperature", None)
                cur_budget = int(
                    retry_payload.get("max_completion_tokens") or retry_payload.get("max_tokens") or base_max
                )
                if "max_completion_tokens" in retry_payload:
                    retry_payload["max_completion_tokens"] = max(cur_budget * 2, 4096)
                else:
                    retry_payload["max_tokens"] = max(cur_budget * 2, 3072)
                if self._is_reasoning_model(active_model):
                    retry_payload["reasoning_effort"] = "none" if self._supports_reasoning_none(active_model) else "low"
                r_sc, r_err, r_fin, r_ref = _consume_sse(retry_payload)
                if r_sc == 400 and retry_payload.get("reasoning_effort") == "none":
                    retry_payload["reasoning_effort"] = "low"
                    r_sc, r_err, r_fin, r_ref = _consume_sse(retry_payload)
                if r_sc != 200:
                    safe_err = _scrub_secrets(r_err[:240], extra_secrets=(clean_key,))
                    raise RuntimeError(f"OpenAI API HTTP {r_sc}: {safe_err}")
                if r_ref and not "".join(raw_full).strip():
                    safe_ref = _scrub_secrets(r_ref[:180], extra_secrets=(clean_key,))
                    raise RuntimeError(f"OpenAI API가 응답을 거부했습니다 (refusal): {safe_ref}")
                if not "".join(raw_full).strip() and r_fin == "length":
                    raise RuntimeError("OpenAI API 추론 토큰 한도 초과로 빈 응답이 반환되었습니다 (finish_reason=length).")

            if cancel_event is not None and cancel_event.is_set():
                splitter.reset()
                return "", "", [], None

            raw_joined = "".join(raw_full).strip()
            pre_emit_drift, is_first = self._evaluate_pre_emit_drift_and_flush(
                spoken_text=raw_joined,
                allow_defer_flush=allow_defer_flush,
                bilingual_active=bilingual_active,
                use_japanese_lock=bool(use_japanese_lock),
                ko_lock_eff=ko_lock_eff,
                char_data=char_data,
                splitter=splitter,
                emitted_parts=emitted_parts,
                is_first=is_first,
                on_sentence=on_sentence,
                on_sentence_pair=on_sentence_pair,
            )
            return raw_joined, " ".join(emitted_parts).strip(), [], pre_emit_drift

        try:
            return self._execute_and_finalize_stream_turn(
                run_attempt=lambda req_txt, defer: _run_attempt(req_txt, allow_defer_flush=defer),
                effective_req_text=effective_req_text,
                text=text,
                history_user_text=history_user_text,
                prev_history=prev_history,
                chat_epoch=chat_epoch,
                next_turn=next_turn,
                should_refresh=should_refresh,
                eff_anchor=eff_anchor,
                char_data=char_data,
                use_japanese_lock=bool(use_japanese_lock),
                ko_lock_eff=ko_lock_eff,
                bilingual_active=bilingual_active,
                cancel_event=cancel_event,
            )
        finally:
            splitter.reset()

