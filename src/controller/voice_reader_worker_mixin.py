"""
Voice Reader Studio Adaptation, Verification, Synthesis & Batch Worker Mixin (Local Pro)
----------------------------------------------------------------------------------------
Extracted from `voice_reader_studio.py` (Phase 3 modularization). Provides
`VoiceReaderWorkerMixin` inherited by `VoiceReaderStudioDialog`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import queue
import re
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable

import numpy as np

from src.controller.voice_reader_modals import (
    _ColabRecoveryModal,
    _ScriptVerificationReportModal,
)
from src.controller.voice_reader_engine import (
    ACTING_TAG_HELPER_NOTE,
    ADAPTATION_INTENSITY_CHOICES,
    BATCH_AUTO_MODE_CHOICES,
    BATCH_STATUS_LABELS,
    BatchScriptItem,
    CHECKPOINT_MANIFEST_FILENAME,
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_STALE_MAX_AGE_SEC,
    CUSTOM_INSTRUCTION_PLACEHOLDER,
    ColabConnectionAbortedError,
    DEFAULT_BATCH_AUTO_MODE,
    DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC,
    DEFAULT_DIALOGUE_SAME_SPEAKER_PAUSE_SEC,
    DEFAULT_DIALOGUE_STYLE,
    DEFAULT_DIALOGUE_TURN_PAUSE_SEC,
    DEFAULT_DIALOGUE_TURN_SWITCH_PAUSE_SEC,
    DEFAULT_EXPLANATION_DEPTH,
    DEFAULT_FADE_MS,
    DEFAULT_GEMINI_MODEL_CHOICES,
    DEFAULT_INFO_RETENTION,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_EDGE_SILENCE_MS,
    DEFAULT_MAX_RECONNECT_ATTEMPTS,
    DEFAULT_MAX_SEGMENT_RECONNECT_CYCLES,
    DEFAULT_MAX_TOTAL_RECONNECTS,
    DEFAULT_MIN_CHARS,
    DEFAULT_PARAGRAPH_PAUSE_SEC,
    DEFAULT_RECONNECT_BACKOFF_SEC,
    DEFAULT_RECONNECT_TIMEOUT_SEC,
    DEFAULT_RETRY_BACKOFF_SEC,
    DEFAULT_RETRY_COUNT,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SENTENCE_PAUSE_SEC,
    DEFAULT_TARGET_RMS,
    DIALOGUE_STYLE_CHOICES,
    DRAMA3_ACTING_TAG_HELPER_NOTE,
    DRAMA3_ENGINE_CHOICE,
    DRAMA3_GPU_CHOICES,
    DRAMA3_MAX_CHARS,
    DRAMA3_MIN_CHARS,
    DRAMA3_NATIVE_MAX_SCENE_CHARS,
    DRAMA3_NATIVE_MAX_TURNS_PER_SCENE,
    ENGINE_PREFERENCE_CHOICES,
    EXPLANATION_DEPTH_CHOICES,
    INFO_RETENTION_CHOICES,
    LANGUAGE_CHOICES,
    MAX_CHECKPOINT_MANIFEST_BYTES,
    MAX_DOCUMENT_BYTES,
    MAX_DOCX_XML_BYTES,
    MULTICHAR_ACTING_TAG_HELPER_NOTE,
    MULTICHAR_DRAMA3_ACTING_TAG_HELPER_NOTE,
    PERSONA_VARIANT_CHOICES,
    READING_STYLE_CHOICES,
    SCRIPT_MODE_CHOICES,
    SUPPORTED_EXTENSIONS,
    ScrollableFrame,
    SynthesisCancelledError,
    TEXT_ENCODING_CANDIDATES,
    THINKING_LEVEL_CHOICES,
    VALID_EXPLANATION_DEPTHS,
    VoiceReaderCheckpointStore,
    _ABBREV_END_RE,
    _CITATION_LIKE_BRACKET_RE,
    _CLAUSE_BREAK_CHARS,
    _CLOSE_QUOTES,
    _COMMON_KR_SYLLABLES,
    _CREATE_NO_WINDOW,
    _ColabDrama3AuthError,
    _ColabDrama3Error,
    _ColabDrama3UnavailableError,
    _ColabS2ProAuthError,
    _ColabS2ProError,
    _ColabS2ProUnavailableError,
    _DIALOGUE_STYLE_SHORT_LABELS,
    _DRAMA3_PAIRED_WORD_TAG_RE,
    _DRAMA3_SECRET_TOKEN_RE,
    _DRAMA3_SPEAKER_MARKER_RE,
    _DRAMA3_WORD_TAG_NAMES,
    _DRAMA3_WORD_TAG_RE,
    _EXPLANATION_DEPTH_SHORT_LABELS,
    _FALLBACK_SPEAKER_BRACKET_RE,
    _FALLBACK_SPEAKER_COLON_RE,
    _FallbackDialogueTurn,
    _FallbackMultiSpeakerScene,
    _FallbackParsedMultiCharScript,
    _HTMLTextExtractor,
    _HTML_ERROR_RE,
    _INFO_RETENTION_SHORT_LABELS,
    _INLINE_ACTING_TAG_RE,
    _JP_PUNCT_AND_PROLONG,
    _MD_BLOCKQUOTE_RE,
    _MD_BOLD_STAR_RE,
    _MD_BOLD_UNDER_RE,
    _MD_BULLET_RE,
    _MD_FENCED_CODE_RE,
    _MD_HEADING_RE,
    _MD_HEADING_TRAIL_RE,
    _MD_HR_RE,
    _MD_HTML_COMMENT_RE,
    _MD_IMAGE_RE,
    _MD_INLINE_CODE_RE,
    _MD_ITALIC_STAR_RE,
    _MD_ITALIC_UNDER_RE,
    _MD_LINK_RE,
    _MD_REF_DEF_RE,
    _MD_REF_LINK_RE,
    _MD_STRIKE_RE,
    _MD_TABLE_SEP_RE,
    _MICRO_NONVERBAL_TAGS,
    _NO_START_CHARS,
    _OPEN_TO_CLOSE_QUOTE,
    _PERSONA_SHORT_LABELS,
    _SAFE_JOB_ID_RE,
    _SAFE_SEGMENT_NAME_RE,
    _SENTENCE_END_CHARS,
    _SUB_ASS_TAG_RE,
    _SUB_HTML_TAG_RE,
    _SUB_INDEX_RE,
    _SUB_TIMESTAMP_RE,
    _TRAILING_CLOSERS,
    _WINDOWS_RESERVED_STEMS,
    _XML_FORBIDDEN_DECL_RE,
    _atomic_chunk_spans,
    _atomic_move_file,
    _atomic_write_json,
    _atomic_write_segment_wav,
    _build_common_kr_syllables,
    _call_with_supported_kwargs,
    _can_merge_chunks_respecting_acting_tags,
    _chunk_acting_tag_signature,
    _clean_markdown_text,
    _clean_subtitle_text,
    _coerce_synth_result_to_f32,
    _containing_span,
    _decode_text_bytes,
    _detect_reply_lang_for_script,
    _estimate_s2pro_clause_audio_sec,
    _extract_docx_text,
    _extract_html_text,
    _extract_pdf_text,
    _fallback_match_speaker_to_char_id,
    _fallback_measure_active_speech_rms,
    _fallback_parse_multicharacter_script,
    _fallback_soft_limit_pcm_f32,
    _fallback_split_multicharacter_scenes,
    _finalize_wav_temp_to_output,
    _find_best_split_index,
    _float32_to_pcm16_bytes,
    _format_character_label,
    _get_persona_adapter_module,
    _idx_inside_tag,
    _imported_get_cache_dir,
    _imported_measure_rms,
    _imported_redact_secrets,
    _imported_soft_limit,
    _is_cjk_char,
    _is_non_citation_bracket_tag,
    _join_segments,
    _load_audio_for_preview,
    _local_xml_tag,
    _merge_sorted_spans,
    _non_spoken_spans,
    _normalize_character_list,
    _normalize_chunks_input,
    _normalize_document_whitespace,
    _normalize_job_metadata,
    _normalize_json_value,
    _normalize_output_format,
    _normalize_output_target,
    _normalize_quant_label,
    _parse_reconnect_result,
    _pull_back_trailing_tags,
    _raw_index_for_spoken_limit,
    _read_bounded_manifest,
    _redact_text,
    _reveal_output_file,
    _safe_explorer_exe,
    _safe_rmtree_checkpoint,
    _safe_unlink,
    _sanitize_filename_part,
    _scipy_resample_poly,
    _score_legacy_decoded_text,
    _script_persona_adapter,
    _sha256_file,
    _sha256_text,
    _short_char_display_name,
    _shorten_gpu_label,
    _shorten_lora_label,
    _sleep_cancelable,
    _snap_cut_outside_atomic,
    _split_long_sentence,
    _split_sentence_at_inline_acting_tag_transitions,
    _split_sentences_quote_aware,
    _spoken_length,
    _tag_spans_compact,
    _to_mono_f32,
    _validate_segment_wav,
    annotations,
    bind_responsive_wrap,
    build_default_output_filename,
    build_default_script_filename,
    build_multicharacter_default_output_filename,
    build_multicharacter_turn_chunks,
    clear_reading_checkpoint,
    compute_cast_signature,
    compute_reading_job_fingerprint,
    estimate_reading_duration_sec,
    extract_text_from_file,
    find_drama3_word_tag_spans,
    find_drama3_word_tag_wrapper_spans,
    find_ffmpeg_executable,
    find_inline_acting_tag_spans,
    find_speaker_prefix_spans,
    fit_window_to_screen,
    format_batch_item_adapt_summary,
    format_batch_item_character_summary,
    format_batch_item_status_label,
    format_colab_error_reason_korean,
    format_colab_status_pill_visuals,
    format_drama3_status_pill_visuals,
    format_duration_korean,
    format_filesize,
    get_chunking_limits_for_engine,
    get_engine_preference_choices,
    get_voice_reader_checkpoint_dir,
    get_work_area,
    inspect_reading_checkpoint,
    is_colab_timeout_error,
    is_fatal_colab_connection_error,
    is_reconnectable_colab_error,
    make_pinned_footer,
    measure_active_speech_rms,
    normalize_batch_auto_mode,
    normalize_chunk_pcm,
    normalize_colab_status_dict,
    normalize_drama3_gpu_choice,
    normalize_drama3_status_dict,
    normalize_explanation_depth,
    parse_multicharacter_script_safe,
    resample_if_needed,
    resolve_batch_output_path,
    save_script_text_file,
    soft_limit_pcm_f32,
    split_multicharacter_scenes_safe,
    split_text_for_voice_reading,
    strip_inline_acting_tags,
    synthesize_document_to_audio,
    write_audio_file,
)


class VoiceReaderWorkerMixin:
    """Background adaptation, verification, synthesis, batch, and preview worker methods for `VoiceReaderStudioDialog`."""

    def _snapshot_trait_payload_for_params(
        self,
        *,
        script_mode: str,
        char_snapshot: dict[str, Any] | None,
        cast_snapshot: list[dict[str, Any]],
        apply_trait_weights: bool,
    ) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]:
        """Snapshot Layer-3 trait profiles on the calling (main) thread so workers never race `app.cfg`."""
        if not apply_trait_weights:
            return None, None
        is_multi = str(script_mode or "single").strip().lower() == "multi"
        if is_multi:
            cast_ids = [
                str(c.get("id") or "").strip()
                for c in (cast_snapshot or [])
                if isinstance(c, dict) and str(c.get("id") or "").strip()
            ]
            if not cast_ids:
                return None, None
            snap_multi_fn = getattr(self.app, "snapshot_multichar_trait_profiles", None)
            if callable(snap_multi_fn):
                try:
                    res = snap_multi_fn(cast_ids)
                    if isinstance(res, dict):
                        return None, res
                except Exception:
                    pass
            try:
                from src.controller.persona_trait_weights import get_character_trait_profile
                cfg = getattr(self.app, "cfg", None)
                cfg_d = dict(cfg) if isinstance(cfg, dict) else {}
                return None, {cid: get_character_trait_profile(cfg_d, cid) for cid in cast_ids}
            except Exception:
                return None, None

        cid = str(char_snapshot.get("id") or "").strip() if isinstance(char_snapshot, dict) else ""
        if not cid:
            return None, None
        snap_one_fn = getattr(self.app, "snapshot_character_trait_profile", None)
        if callable(snap_one_fn):
            try:
                res = snap_one_fn(cid)
                if isinstance(res, dict):
                    return res, None
            except Exception:
                pass
        try:
            from src.controller.persona_trait_weights import get_character_trait_profile
            cfg = getattr(self.app, "cfg", None)
            cfg_d = dict(cfg) if isinstance(cfg, dict) else {}
            return get_character_trait_profile(cfg_d, cid), None
        except Exception:
            return None, None

    def _resolve_verify_cast_snapshot(
        self,
        text: str,
        cast_ids: list[str] | tuple[str, ...],
        *,
        char_map: dict[str, dict[str, Any]] | None = None,
        overrides: dict[str, str] | None = None,
        explicit_unmapped: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve a 2..4 character cast for multi-char verification, auto-deriving from script speakers if needed."""
        cmap = char_map if isinstance(char_map, dict) else self._char_id_to_char
        resolved = [dict(cmap[cid]) for cid in (cast_ids or []) if cid in cmap]
        if 2 <= len(resolved) <= 4:
            return resolved
        clean_txt = str(text or "").strip()
        if not clean_txt:
            return resolved
        try:
            parsed_now = self._parse_multichar_script_for_text(
                clean_txt,
                overrides=overrides,
                explicit_unmapped=explicit_unmapped,
            )
            derived_ids: list[str] = []
            spk_to_cid = getattr(parsed_now, "speaker_to_char_id", {}) or {}
            for spk in list(getattr(parsed_now, "speakers", []) or []):
                cid = spk_to_cid.get(spk)
                if cid and cid in cmap and cid not in derived_ids:
                    derived_ids.append(cid)
            if 2 <= len(derived_ids) <= 4:
                return [dict(cmap[cid]) for cid in derived_ids]
        except Exception:
            pass
        return resolved

    def _run_adaptation_for_params(
        self,
        *,
        raw_text: str,
        script_mode: str,
        char_snapshot: dict[str, Any] | None,
        cast_snapshot: list[dict[str, Any]],
        selected_lang: str,
        model_code: str,
        thinking_level: str,
        persona_variant: str,
        info_retention: str,
        dialogue_style: str,
        explanation_depth: str | None = None,
        custom_instruction: str,
        effective_engine: str,
        apply_trait_weights: bool | None = None,
        trait_profile: dict[str, Any] | None = None,
        trait_profiles_by_char: dict[str, dict[str, Any]] | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
        cancel_event: threading.Event,
    ) -> str:
        """Execute single- or multi-character Gemini script adaptation on any thread."""
        is_multi = str(script_mode or "single").strip().lower() == "multi"
        resolved_exp_depth = normalize_explanation_depth(
            explanation_depth or getattr(self, "_default_explanation_depth_code", DEFAULT_EXPLANATION_DEPTH)
        )
        mod = _get_persona_adapter_module()
        derive_fn = getattr(mod, "derive_legacy_adaptation_intensity", None) if mod is not None else None
        intensity = (
            str(derive_fn(info_retention, dialogue_style))
            if callable(derive_fn)
            else (
                "preserve_info"
                if info_retention == "preserve_all"
                else ("immersive" if dialogue_style == "immersive" else "conversational")
            )
        )
        reply_lang = _detect_reply_lang_for_script(raw_text, selected_lang)
        eff_apply_traits = (
            bool(apply_trait_weights)
            if apply_trait_weights is not None
            else bool(getattr(self, "_apply_trait_weights_flag", True))
        )

        if is_multi:
            if len(cast_snapshot) < 2 or len(cast_snapshot) > 4:
                raise ValueError("다중 캐릭터 대본 각색은 최소 2명, 최대 4명의 캐릭터를 선택해야 합니다.")
            adapt_fn = getattr(self.app, "adapt_multicharacter_reading_script", None)
            if not callable(adapt_fn):
                raise RuntimeError(
                    "현재 앱에 다중 캐릭터 대본 각색 인터페이스(adapt_multicharacter_reading_script)가 연결되어 있지 않습니다."
                )
            adapted = _call_with_supported_kwargs(
                adapt_fn,
                raw_text,
                cast_snapshot,
                reply_lang=reply_lang,
                persona_variant=persona_variant,
                intensity=intensity,
                info_retention=info_retention,
                dialogue_style=dialogue_style,
                explanation_depth=resolved_exp_depth,
                custom_instruction=custom_instruction,
                target_engine=effective_engine,
                model_code=model_code,
                thinking_level=thinking_level,
                apply_trait_weights=eff_apply_traits,
                trait_profiles_by_char=(trait_profiles_by_char if eff_apply_traits else None),
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        else:
            if not char_snapshot:
                raise ValueError("각색할 캐릭터를 선택해 주세요.")
            adapt_fn = getattr(self.app, "adapt_reading_script", None)
            if not callable(adapt_fn):
                raise RuntimeError(
                    "현재 앱에 Gemini 대본 각색 인터페이스(adapt_reading_script)가 연결되어 있지 않습니다."
                )
            adapted = _call_with_supported_kwargs(
                adapt_fn,
                raw_text,
                char_data=char_snapshot,
                reply_lang=reply_lang,
                model_code=model_code,
                thinking_level=thinking_level,
                persona_variant=persona_variant,
                adaptation_intensity=intensity,
                info_retention=info_retention,
                dialogue_style=dialogue_style,
                explanation_depth=resolved_exp_depth,
                custom_instruction=custom_instruction,
                target_engine=effective_engine,
                apply_trait_weights=eff_apply_traits,
                trait_profile=(trait_profile if eff_apply_traits else None),
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

        if cancel_event.is_set():
            raise SynthesisCancelledError("사용자가 대본 각색을 중지했습니다.")

        adapted_str = str(adapted or "").strip()
        if not adapted_str:
            raise RuntimeError("Gemini에서 빈 각색 결과가 반환되었습니다.")
        return adapted_str

    # -----------------------------------------------------------------------
    # Non-Blocking Adapt/Verify Queue & Per-Item Isolation Helpers
    # -----------------------------------------------------------------------

    def _is_item_running_llm(self, item_id: str | None) -> bool:
        """Return True iff `item_id` (or standalone `None`) is actively being adapted/verified."""
        running_map = getattr(self, "_running_llm_items", None)
        if isinstance(running_map, dict) and item_id in running_map:
            return True
        if not (self._is_adapting or self._is_verifying):
            return False
        active_task = getattr(self, "_active_llm_task", None)
        if isinstance(active_task, dict):
            return active_task.get("item_id") == item_id
        return item_id is None and self._active_batch_item_id is None

    def _is_active_item_running_llm(self) -> bool:
        """Return True iff the currently displayed script is the exact one running adapt/verify."""
        return self._is_item_running_llm(self._active_batch_item_id)

    def _get_pending_llm_queue_positions(self, item_id: str | None) -> list[tuple[int, str]]:
        """Return 1-based `(position, kind)` entries for `item_id` in `_pending_llm_tasks`."""
        tasks = list(getattr(self, "_pending_llm_tasks", []) or [])
        return [
            (idx, str(t.get("kind") or "adapt"))
            for idx, t in enumerate(tasks, start=1)
            if t.get("item_id") == item_id
        ]

    def _bind_standalone_llm_tasks_to_item(self, item_id: str) -> None:
        """When standalone editor transitions into batch queue item #1, rebind any `item_id=None` tasks."""
        active_task = getattr(self, "_active_llm_task", None)
        if isinstance(active_task, dict) and active_task.get("item_id") is None:
            active_task["item_id"] = item_id
        for t in list(getattr(self, "_pending_llm_tasks", []) or []):
            if isinstance(t, dict) and t.get("item_id") is None:
                t["item_id"] = item_id

    def _resolve_script_title_for_item(self, item_id: str | None) -> str:
        if item_id:
            it = self._find_batch_item(item_id)
            if it is not None and str(it.title or "").strip():
                return str(it.title).strip()
        return str(self._source_filename or "").strip() or "현재 대본"

    def _update_adapt_verify_button_labels(self) -> None:
        if self._destroyed:
            return
        llm_busy = self._is_adapting or self._is_verifying
        is_multi = self.get_script_mode() == "multi"
        try:
            if llm_busy:
                adapt_txt = "📅 다중 각색 예약 추가" if is_multi else "📅 각색 예약 추가"
                verify_txt = "📅 검증·교정 예약 추가"
            else:
                adapt_txt = "✨ AI 다중 캐릭터 대본 각색 (Gemini)" if is_multi else "✨ 캐릭터 말투로 각색"
                verify_txt = "🔍 대본 검증·교정"
            if hasattr(self, "btn_adapt_script"):
                self.btn_adapt_script.configure(text=adapt_txt)
            if hasattr(self, "btn_verify_script"):
                self.btn_verify_script.configure(text=verify_txt)
        except Exception:
            pass

    def _refresh_all_batch_tree_rows(self) -> None:
        if self._destroyed:
            return
        for it in self._batch_items:
            self._refresh_batch_tree_row(it)

    def _refresh_llm_queue_ui(self) -> None:
        """Show/hide the compact scheduled adapt/verify queue strip and refresh row badges."""
        if self._destroyed:
            return
        pending = list(getattr(self, "_pending_llm_tasks", []) or [])
        try:
            bar = getattr(self, "_llm_queue_bar", None)
            lbl = getattr(self, "lbl_llm_queue_status", None)
            if bar is not None and lbl is not None:
                if pending:
                    parts: list[str] = []
                    for idx, t in enumerate(pending[:3], start=1):
                        kind_lbl = "검증·교정" if t.get("kind") == "verify" else "각색"
                        title = str(t.get("title") or self._resolve_script_title_for_item(t.get("item_id")))
                        if len(title) > 18:
                            title = title[:17] + "…"
                        parts.append(f"{idx}. {title} {kind_lbl}")
                    more = f" 외 {len(pending) - 3}건" if len(pending) > 3 else ""
                    lbl.configure(text=f"📅 예약 작업 {len(pending)}건: {' → '.join(parts)}{more}")
                    if not bar.winfo_manager():
                        bar.pack(side="top", fill="x", pady=(0, 5), before=self.adapt_progress_bar)
                else:
                    if bar.winfo_manager():
                        bar.pack_forget()
        except Exception:
            pass
        self._refresh_all_batch_tree_rows()
        self._refresh_batch_summary_and_banner()

    def get_pending_llm_tasks(self) -> list[dict[str, Any]]:
        """Return lightweight snapshot of currently queued follow-up adapt/verify tasks."""
        return [
            {
                "task_id": int(t.get("task_id") or 0),
                "kind": str(t.get("kind") or "adapt"),
                "item_id": t.get("item_id"),
                "title": str(t.get("title") or ""),
            }
            for t in list(getattr(self, "_pending_llm_tasks", []) or [])
        ]

    def clear_pending_llm_tasks(self) -> int:
        """Clear all queued follow-up adapt/verify tasks without interrupting the active job."""
        pending = getattr(self, "_pending_llm_tasks", None)
        if not pending:
            return 0
        count = len(pending)
        pending.clear()
        self._refresh_llm_queue_ui()
        self._log_app(f"[보이스 낭독 스튜디오] 예약된 각색·교정 작업 {count}건을 비웠습니다.")
        return count

    def _on_clear_llm_queue_clicked(self) -> None:
        cleared = self.clear_pending_llm_tasks()
        if cleared > 0 and not (self._is_adapting or self._is_verifying):
            try:
                self.lbl_adapt_status.configure(
                    text=f"🗑️ 예약된 작업 {cleared}건을 비웠습니다.",
                    fg="#64748B",
                )
            except Exception:
                pass

    def _enqueue_pending_llm_task(self, task: dict[str, Any]) -> bool:
        """Schedule a validated adapt/verify task onto the FIFO follow-up queue."""
        kind = str(task.get("kind") or "adapt")
        item_id = task.get("item_id")
        title = str(task.get("title") or self._resolve_script_title_for_item(item_id))
        kind_kr = "대본 검증·교정" if kind == "verify" else "대본 각색"

        active_task = getattr(self, "_active_llm_task", None)
        if (
            isinstance(active_task, dict)
            and active_task.get("kind") == kind
            and active_task.get("item_id") == item_id
        ):
            try:
                self.lbl_adapt_status.configure(
                    text=f"ℹ️ [{title}] {kind_kr}은 현재 진행 중입니다.",
                    fg="#475569",
                )
            except Exception:
                pass
            return False

        pending = self._pending_llm_tasks
        for idx, existing in enumerate(pending, start=1):
            if existing.get("kind") == kind and existing.get("item_id") == item_id:
                try:
                    self.lbl_adapt_status.configure(
                        text=f"ℹ️ [{title}] {kind_kr}은 이미 예약 #{idx}로 등록되어 있습니다.",
                        fg="#475569",
                    )
                except Exception:
                    pass
                return False

        self._llm_task_seq += 1
        task["task_id"] = self._llm_task_seq
        pending.append(task)
        pos = len(pending)
        self._refresh_llm_queue_ui()
        try:
            self.lbl_adapt_status.configure(
                text=f"📅 [{title}] {kind_kr}이 예약 #{pos}로 추가되었습니다. 현재 작업이 끝나면 자동으로 이어서 실행됩니다.",
                fg="#4338CA",
            )
        except Exception:
            pass
        self._log_app(
            f"[보이스 낭독 스튜디오] 후속 작업 예약 #{pos} 등록: [{title}] {kind_kr} ({task.get('display_subject', '')})"
        )
        return True

    def _drain_next_pending_llm_task(self) -> bool:
        """Pop and launch the next queued follow-up adapt/verify task if Studio is ready."""
        if self._destroyed or self._is_generating or self._is_batch_running:
            return False
        if self._is_adapting or self._is_verifying:
            return False

        while self._pending_llm_tasks:
            next_task = self._pending_llm_tasks.pop(0)
            self._refresh_llm_queue_ui()
            kind = str(next_task.get("kind") or "adapt")
            if kind == "verify":
                started = self._start_verification_task(next_task, from_queue=True)
            else:
                started = self._start_adaptation_task(next_task, from_queue=True)
            if started:
                return True
        self._refresh_llm_queue_ui()
        return False

    def _on_adapt_script_clicked(self) -> None:
        if not self._confirm_engine_before_interactive_run(action_label="AI 대본 각색"):
            return
        self.start_script_adaptation()

    def start_script_adaptation(self) -> bool:
        """Run Gemini script adaptation (1-person or 2-4 char) or enqueue it if another adapt/verify is running."""
        if self._is_generating or self._is_batch_running:
            return False

        active_item_id = self._active_batch_item_id
        if active_item_id:
            if not self._is_active_item_running_llm():
                self._save_ui_to_active_batch_item()
        elif not self._is_item_running_llm(None):
            self._reconcile_editor_text_change(self._get_current_text(), None)

        raw_text = self._get_current_text()
        if not raw_text:
            messagebox.showwarning("텍스트 필요", "먼저 각색할 문서나 텍스트를 입력해 주세요.", parent=self)
            return False

        is_multi = self.get_script_mode() == "multi"
        effective_engine = self._get_effective_engine_code()

        if is_multi:
            cast = self.get_selected_cast()
            if len(cast) < 2 or len(cast) > 4:
                messagebox.showwarning(
                    "출연진 선택 필요",
                    "다중 캐릭터 대본 각색은 최소 2명, 최대 4명의 캐릭터를 선택해야 합니다.",
                    parent=self,
                )
                return False
            adapt_fn = getattr(self.app, "adapt_multicharacter_reading_script", None)
            if not callable(adapt_fn):
                messagebox.showwarning(
                    "다중 각색 기능 준비 안 됨",
                    "현재 앱에 다중 캐릭터 대본 각색 인터페이스(adapt_multicharacter_reading_script)가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return False
            char_snapshot: dict[str, Any] | None = None
            cast_snapshot = [dict(c) for c in cast]
            cast_names = ", ".join(
                str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "캐릭터")
                for c in cast_snapshot
            )
            display_subject = f"다중 캐릭터 ({cast_names})"
        else:
            char_data = self.get_selected_character()
            if not char_data:
                messagebox.showwarning("캐릭터 필요", "각색할 캐릭터를 선택해 주세요.", parent=self)
                return False
            adapt_fn = getattr(self.app, "adapt_reading_script", None)
            if not callable(adapt_fn):
                messagebox.showwarning(
                    "각색 기능 준비 안 됨",
                    "현재 앱에 Gemini 대본 각색 인터페이스(adapt_reading_script)가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return False
            char_snapshot = dict(char_data)
            cast_snapshot = []
            display_subject = str(
                char_snapshot.get("name_kr") or char_snapshot.get("name_jp") or char_snapshot.get("id") or "캐릭터"
            )

        model_code = self._gemini_model_label_to_code.get(
            self.gemini_model_var.get(), self._default_gemini_model_code
        )
        thinking_level = self._thinking_label_to_code.get(
            self.thinking_level_var.get(), self._default_thinking_level_code
        )
        persona_variant = self.get_selected_persona_variant()
        info_retention = self.get_selected_info_retention()
        dialogue_style = self.get_selected_dialogue_style()
        explanation_depth = self.get_selected_explanation_depth()
        custom_instruction = self.get_custom_instruction()
        apply_trait_weights = (
            bool(self.apply_trait_weights_var.get())
            if hasattr(self, "apply_trait_weights_var")
            else bool(getattr(self, "_apply_trait_weights_flag", True))
        )
        self._persist_adaptation_prefs()
        selected_lang = self._lang_label_to_code.get(self.language_var.get(), "auto")

        task: dict[str, Any] = {
            "kind": "adapt",
            "item_id": active_item_id,
            "title": self._resolve_script_title_for_item(active_item_id),
            "script_mode": ("multi" if is_multi else "single"),
            "char_snapshot": char_snapshot,
            "cast_snapshot": cast_snapshot,
            "display_subject": display_subject,
            "selected_lang": selected_lang,
            "model_code": model_code,
            "thinking_level": thinking_level,
            "persona_variant": persona_variant,
            "info_retention": info_retention,
            "dialogue_style": dialogue_style,
            "explanation_depth": explanation_depth,
            "custom_instruction": custom_instruction,
            "apply_trait_weights": apply_trait_weights,
            "effective_engine": effective_engine,
            "text_snapshot": raw_text,
            "original_backup_snapshot": self._original_text_backup,
        }

        if self._is_adapting or self._is_verifying:
            return self._enqueue_pending_llm_task(task)
        return self._start_adaptation_task(task, from_queue=False)

    def _start_adaptation_task(self, task: dict[str, Any], *, from_queue: bool = False) -> bool:
        """Launch a single adaptation task (either immediate or popped from the FIFO queue)."""
        if self._destroyed or self._is_generating or self._is_batch_running or self._is_adapting or self._is_verifying:
            return False

        target_item_id = task.get("item_id")
        script_mode = str(task.get("script_mode") or "single")
        char_snapshot = task.get("char_snapshot")
        cast_snapshot = list(task.get("cast_snapshot") or [])
        display_subject = str(task.get("display_subject") or "캐릭터")
        selected_lang = str(task.get("selected_lang") or "auto")
        model_code = str(task.get("model_code") or self._default_gemini_model_code)
        thinking_level = str(task.get("thinking_level") or self._default_thinking_level_code)
        persona_variant = str(task.get("persona_variant") or self._default_persona_variant_code)
        info_retention = str(task.get("info_retention") or self._default_info_retention_code)
        dialogue_style = str(task.get("dialogue_style") or self._default_dialogue_style_code)
        explanation_depth = str(task.get("explanation_depth") or self._default_explanation_depth_code)
        custom_instruction = str(task.get("custom_instruction") or "")
        apply_trait_weights = bool(
            task.get("apply_trait_weights", getattr(self, "_apply_trait_weights_flag", True))
        )
        effective_engine = str(task.get("effective_engine") or self._get_effective_engine_code())

        if target_item_id:
            if target_item_id == self._active_batch_item_id:
                self._save_ui_to_active_batch_item()
            live_item = self._find_batch_item(target_item_id)
            if live_item is None:
                self._log_app(f"[보이스 낭독 스튜디오] 예약된 각색 항목({task.get('title', target_item_id)})이 삭제되어 건너뜁니다.")
                return False
            raw_text = str(live_item.text or "").strip()
            if not raw_text:
                self._log_app(f"[보이스 낭독 스튜디오] 예약된 각색 항목({live_item.title})의 텍스트가 비어 있어 건너뜁니다.")
                return False
            # P0-4 fix: keep backup_snapshot local and commit ONLY inside `_on_done`!
            backup_snapshot = (
                live_item.original_text_backup
                if live_item.original_text_backup is not None
                else raw_text
            )
            task["title"] = live_item.title
            if from_queue:
                script_mode = live_item.script_mode
                if script_mode == "multi":
                    live_cast = [
                        dict(self._char_id_to_char[cid])
                        for cid in live_item.cast_ids
                        if cid in self._char_id_to_char
                    ]
                    if not (2 <= len(live_cast) <= 4):
                        self._log_app(
                            f"[보이스 낭독 스튜디오] 예약된 다중 각색 항목({live_item.title})의 출연진이 2~4명이 아니어서 건너뜁니다."
                        )
                        return False
                    cast_snapshot = live_cast
                    char_snapshot = None
                    cast_names = ", ".join(
                        str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "캐릭터")
                        for c in cast_snapshot
                    )
                    display_subject = f"다중 캐릭터 ({cast_names})"
                else:
                    live_char = self._char_id_to_char.get(live_item.char_id)
                    if live_char is None:
                        self._log_app(
                            f"[보이스 낭독 스튜디오] 예약된 각색 항목({live_item.title})의 캐릭터가 유효하지 않아 건너뜁니다."
                        )
                        return False
                    char_snapshot = dict(live_char)
                    cast_snapshot = []
                    display_subject = str(
                        char_snapshot.get("name_kr")
                        or char_snapshot.get("name_jp")
                        or char_snapshot.get("id")
                        or "캐릭터"
                    )
                selected_lang = live_item.language_code or selected_lang
                model_code = live_item.gemini_model_code or model_code
                thinking_level = live_item.thinking_level_code or thinking_level
                persona_variant = live_item.persona_variant_code or persona_variant
                info_retention = live_item.info_retention_code or info_retention
                dialogue_style = live_item.dialogue_style_code or dialogue_style
                explanation_depth = str(getattr(live_item, "explanation_depth_code", "") or "") or explanation_depth
                custom_instruction = live_item.custom_instruction
                apply_trait_weights = bool(getattr(live_item, "apply_trait_weights", apply_trait_weights))
        else:
            raw_text = (
                self._get_current_text()
                if from_queue
                else str(task.get("text_snapshot") or self._get_current_text()).strip()
            )
            if not raw_text:
                return False
            # P0-4 fix: keep backup_snapshot local and commit ONLY inside `_on_done`!
            backup_snapshot = (
                self._original_text_backup
                if self._original_text_backup is not None
                else raw_text
            )

        is_multi = str(script_mode).strip().lower() == "multi"
        trait_prof_snap, trait_profs_map_snap = self._snapshot_trait_payload_for_params(
            script_mode=("multi" if is_multi else "single"),
            char_snapshot=char_snapshot,
            cast_snapshot=cast_snapshot,
            apply_trait_weights=apply_trait_weights,
        )
        task_title = str(task.get("title") or self._resolve_script_title_for_item(target_item_id))
        title_prefix = f"[{task_title}] " if len(self._batch_items) > 0 else ""

        self._active_llm_task = dict(task)
        self._active_llm_task["title"] = task_title
        self._active_llm_task["display_subject"] = display_subject

        # Fresh cancel event per run so cancelling Run 1 can never be un-cancelled by Run 2
        cancel_ev = threading.Event()
        self._adapt_cancel_event = cancel_ev
        self.adapt_progress_var.set(0.0)
        self.lbl_adapt_status.configure(
            text=f"✨ {title_prefix}{display_subject} Gemini 대본 각색 준비 중...",
            fg="#4338CA",
        )
        self._set_controls_adapting(True)
        self._refresh_llm_queue_ui()

        def _on_progress(info: dict[str, Any]) -> None:
            def _apply() -> None:
                if self._destroyed:
                    return
                pct = float(info.get("percent") or 0.0)
                cur = int(info.get("current") or 0)
                tot = int(info.get("total") or 0)
                detail = str(info.get("detail") or "").strip()
                self.adapt_progress_var.set(max(0.0, min(100.0, pct)))
                if tot > 0:
                    msg = f"✨ {title_prefix}Gemini 각색 중... ({cur}/{tot} 구간 · {pct:.0f}%)"
                else:
                    msg = f"✨ {title_prefix}Gemini 각색 중... ({pct:.0f}%)"
                if detail:
                    msg += f" — {detail}"
                if self._pending_llm_tasks:
                    msg += f" (예약 {len(self._pending_llm_tasks)}건 대기)"
                self.lbl_adapt_status.configure(text=msg, fg="#4338CA")

            self._enqueue_ui(_apply)

        def _adapt_worker() -> None:
            try:
                adapted_str = self._run_adaptation_for_params(
                    raw_text=raw_text,
                    script_mode=("multi" if is_multi else "single"),
                    char_snapshot=char_snapshot,
                    cast_snapshot=cast_snapshot,
                    selected_lang=selected_lang,
                    model_code=model_code,
                    thinking_level=thinking_level,
                    persona_variant=persona_variant,
                    info_retention=info_retention,
                    dialogue_style=dialogue_style,
                    explanation_depth=explanation_depth,
                    custom_instruction=custom_instruction,
                    effective_engine=effective_engine,
                    apply_trait_weights=apply_trait_weights,
                    trait_profile=trait_prof_snap,
                    trait_profiles_by_char=trait_profs_map_snap,
                    progress_cb=_on_progress,
                    cancel_event=cancel_ev,
                )

                def _on_done() -> None:
                    if self._destroyed:
                        return
                    cur_active_meta = self._active_llm_task
                    resolved_item_id = (
                        cur_active_meta.get("item_id")
                        if isinstance(cur_active_meta, dict)
                        else target_item_id
                    )
                    self._active_llm_task = None
                    self.adapt_progress_var.set(100.0)

                    if resolved_item_id:
                        it = self._find_batch_item(resolved_item_id)
                        if it is not None:
                            it.text = adapted_str
                            it.original_text_backup = backup_snapshot
                            it.is_adapted = True
                            it.is_verified = False
                            it.pre_verify_text_backup = None
                            it.last_verify_summary = ""
                            it.revision += 1
                            self._batch_verify_results.pop(resolved_item_id, None)
                            if it.status != "done":
                                it.status = "adapted"
                                it.status_detail = "각색 완료"
                        # ONLY overwrite editor UI if user is currently viewing this exact script!
                        if self._active_batch_item_id == resolved_item_id:
                            self.txt_preview.configure(state="normal")
                            self.txt_preview.delete("1.0", tk.END)
                            self.txt_preview.insert("1.0", adapted_str)
                            self._original_text_backup = backup_snapshot
                            self._last_editor_text_snapshot = adapted_str.strip()
                            self._last_adapted_text_ref = adapted_str.strip()
                            self._clear_verify_state()
                            self._update_text_stats()
                    else:
                        self.txt_preview.configure(state="normal")
                        self.txt_preview.delete("1.0", tk.END)
                        self.txt_preview.insert("1.0", adapted_str)
                        self._original_text_backup = backup_snapshot
                        self._last_editor_text_snapshot = adapted_str.strip()
                        self._last_adapted_text_ref = adapted_str.strip()
                        self._clear_verify_state()
                        self._update_text_stats()

                    self._set_controls_adapting(False)
                    self._refresh_llm_queue_ui()
                    self.lbl_adapt_status.configure(
                        text=f"✅ {title_prefix}{display_subject} 대본 각색 완료! [🔍 대본 검증·교정]으로 오류를 바로잡거나 직접 수정할 수 있습니다.",
                        fg="#15803D",
                    )
                    self._log_app(
                        f"[보이스 낭독 스튜디오] Gemini 대본 각색 완료 ({title_prefix}{display_subject}, {persona_variant}, "
                        f"retention={info_retention}, style={dialogue_style}, depth={explanation_depth}, engine={effective_engine})"
                    )
                    self._drain_next_pending_llm_task()

                self._enqueue_ui(_on_done)
            except SynthesisCancelledError:
                def _on_cancelled() -> None:
                    if self._destroyed:
                        return
                    self._active_llm_task = None
                    dropped = len(self._pending_llm_tasks)
                    self._pending_llm_tasks.clear()
                    self.adapt_progress_var.set(0.0)
                    extra = f" (예약 {dropped}건도 함께 취소됨)" if dropped > 0 else ""
                    self.lbl_adapt_status.configure(
                        text=f"⏹️ 대본 각색이 중지되었습니다.{extra} 기존 텍스트를 그대로 유지합니다.",
                        fg="#B45309",
                    )
                    self._set_controls_adapting(False)
                    self._refresh_llm_queue_ui()

                self._enqueue_ui(_on_cancelled)
            except Exception as exc:
                if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                    def _on_cancelled_exc() -> None:
                        if self._destroyed:
                            return
                        self._active_llm_task = None
                        dropped = len(self._pending_llm_tasks)
                        self._pending_llm_tasks.clear()
                        self.adapt_progress_var.set(0.0)
                        extra = f" (예약 {dropped}건도 함께 취소됨)" if dropped > 0 else ""
                        self.lbl_adapt_status.configure(
                            text=f"⏹️ 대본 각색이 중지되었습니다.{extra} 기존 텍스트를 그대로 유지합니다.",
                            fg="#B45309",
                        )
                        self._set_controls_adapting(False)
                        self._refresh_llm_queue_ui()

                    self._enqueue_ui(_on_cancelled_exc)
                    return

                safe_err = _redact_text(exc)

                def _on_err() -> None:
                    if self._destroyed:
                        return
                    self._active_llm_task = None
                    self.adapt_progress_var.set(0.0)
                    self.lbl_adapt_status.configure(
                        text=f"❌ {title_prefix}각색 실패: {safe_err}",
                        fg="#DC2626",
                    )
                    self._set_controls_adapting(False)
                    self._refresh_llm_queue_ui()
                    self._log_app(f"[보이스 낭독 스튜디오 각색 오류] {title_prefix}{safe_err}")
                    self._drain_next_pending_llm_task()

                self._enqueue_ui(_on_err)

        self._adapt_thread = threading.Thread(
            target=_adapt_worker,
            name="VoiceReaderStudioScriptAdapter",
            daemon=True,
        )
        self._adapt_thread.start()
        return True

    def _run_verification_for_params(
        self,
        *,
        adapted_text: str,
        original_text: str,
        script_mode: str,
        char_snapshot: dict[str, Any] | None,
        cast_snapshot: list[dict[str, Any]],
        selected_lang: str,
        model_code: str,
        thinking_level: str,
        persona_variant: str,
        info_retention: str,
        dialogue_style: str,
        explanation_depth: str | None = None,
        custom_instruction: str,
        effective_engine: str,
        apply_trait_weights: bool | None = None,
        trait_profile: dict[str, Any] | None = None,
        trait_profiles_by_char: dict[str, dict[str, Any]] | None = None,
        max_workers: int | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
        cancel_event: threading.Event,
    ) -> Any:
        """Execute single- or multi-character script verification & surgical auto-fix on any thread."""
        is_multi = str(script_mode or "single").strip().lower() == "multi"
        resolved_exp_depth = normalize_explanation_depth(
            explanation_depth or getattr(self, "_default_explanation_depth_code", DEFAULT_EXPLANATION_DEPTH)
        )
        reply_lang = _detect_reply_lang_for_script(adapted_text or original_text, selected_lang)
        eff_apply_traits = (
            bool(apply_trait_weights)
            if apply_trait_weights is not None
            else bool(getattr(self, "_apply_trait_weights_flag", True))
        )

        if is_multi and (len(cast_snapshot) < 2 or len(cast_snapshot) > 4):
            raise ValueError("다중 캐릭터 대본 검증은 최소 2명, 최대 4명의 캐릭터를 선택해야 합니다.")
        if (not is_multi) and (not char_snapshot):
            raise ValueError("검증할 캐릭터를 선택해 주세요.")

        verify_app_fn = getattr(self.app, "verify_and_fix_reading_script", None)
        if callable(verify_app_fn):
            result = _call_with_supported_kwargs(
                verify_app_fn,
                adapted_text,
                original_text=original_text,
                script_mode=("multi" if is_multi else "single"),
                char_data=char_snapshot,
                cast=(cast_snapshot if is_multi else None),
                reply_lang=reply_lang,
                persona_variant=persona_variant,
                info_retention=info_retention,
                dialogue_style=dialogue_style,
                explanation_depth=resolved_exp_depth,
                custom_instruction=custom_instruction,
                target_engine=effective_engine,
                model_code=model_code,
                thinking_level=thinking_level,
                apply_trait_weights=eff_apply_traits,
                trait_profile=(trait_profile if (eff_apply_traits and not is_multi) else None),
                trait_profiles_by_char=(trait_profiles_by_char if (eff_apply_traits and is_multi) else None),
                max_workers=max_workers,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        else:
            # Graceful fallback when app stub omits verify_and_fix_reading_script: run local diagnosis + deterministic fixes
            mod = _get_persona_adapter_module()
            diag_fn = getattr(mod, "diagnose_adapted_script", None) if mod is not None else None
            fix_fn = getattr(mod, "apply_deterministic_script_fixes", None) if mod is not None else None
            res_cls = getattr(mod, "ScriptVerificationResult", None) if mod is not None else None
            if not (callable(diag_fn) and callable(fix_fn) and res_cls is not None):
                raise RuntimeError(
                    "현재 앱에 대본 검증·교정 인터페이스(verify_and_fix_reading_script)가 연결되어 있지 않습니다."
                )
            loc_before = _call_with_supported_kwargs(
                diag_fn,
                adapted_text,
                original_text=original_text,
                script_mode=("multi" if is_multi else "single"),
                char_data=char_snapshot,
                cast=(cast_snapshot if is_multi else None),
                characters=self._all_characters,
                reply_lang=reply_lang,
                target_engine=effective_engine,
                info_retention=info_retention,
                explanation_depth=resolved_exp_depth,
            )
            fixed_text = fix_fn(
                adapted_text,
                script_mode=("multi" if is_multi else "single"),
                target_engine=effective_engine,
            )
            loc_after = _call_with_supported_kwargs(
                diag_fn,
                fixed_text,
                original_text=original_text,
                script_mode=("multi" if is_multi else "single"),
                char_data=char_snapshot,
                cast=(cast_snapshot if is_multi else None),
                characters=self._all_characters,
                reply_lang=reply_lang,
                target_engine=effective_engine,
                info_retention=info_retention,
                explanation_depth=resolved_exp_depth,
            )
            changed = fixed_text != adapted_text.strip()
            fixed_n = max(0, len(loc_before) - len(loc_after))
            summary_txt = (
                f"🔧 자동 규칙 교정 완료 ({max(1, fixed_n)}건 교정 · 잔여 확인 {len(loc_after)}건)"
                if changed
                else f"✅ 자동 규칙 점검 완료 (잔여 확인 {len(loc_after)}건)"
            )
            result = res_cls(
                corrected_text=fixed_text,
                changed=changed,
                local_issues=loc_before,
                ai_fixes=[],
                remaining_issues=loc_after,
                summary=summary_txt,
                sections_checked=1,
                used_original_reference=bool(str(original_text or "").strip()),
                fallback_local_only=True,
            )

        if cancel_event.is_set():
            raise SynthesisCancelledError("사용자가 대본 검증을 중지했습니다.")

        if isinstance(result, str):
            mod = _get_persona_adapter_module()
            res_cls = getattr(mod, "ScriptVerificationResult", None) if mod is not None else None
            clean_str = result.strip()
            if not clean_str:
                raise RuntimeError("대본 검증 결과가 비어 있습니다.")
            if res_cls is not None:
                return res_cls(
                    corrected_text=clean_str,
                    changed=(clean_str != adapted_text.strip()),
                    summary="✅ 대본 검증·교정을 완료했습니다.",
                    used_original_reference=bool(str(original_text or "").strip()),
                )
            return clean_str

        corrected_str = str(getattr(result, "corrected_text", "") or "").strip()
        if not corrected_str:
            raise RuntimeError("Gemini에서 빈 대본 검증 결과가 반환되었습니다.")
        return result

    def _on_verify_script_clicked(self) -> None:
        if not self._confirm_engine_before_interactive_run(action_label="AI 대본 검증·교정"):
            return
        self.start_script_verification()

    def start_script_verification(self) -> bool:
        """Run hybrid local + Gemini script verification & surgical auto-fix, or enqueue it if busy."""
        if self._is_generating or self._is_batch_running:
            return False

        active_item_id = self._active_batch_item_id
        if active_item_id:
            if not self._is_active_item_running_llm():
                self._save_ui_to_active_batch_item()
        elif not self._is_item_running_llm(None):
            self._reconcile_editor_text_change(self._get_current_text(), None)

        current_text = self._get_current_text()
        if not current_text:
            messagebox.showwarning("텍스트 필요", "먼저 검증할 대본 텍스트를 입력하거나 각색해 주세요.", parent=self)
            return False

        is_multi = self.get_script_mode() == "multi"
        effective_engine = self._get_effective_engine_code()

        if is_multi:
            cast = self._resolve_verify_cast_snapshot(
                current_text,
                list(self._selected_cast_ids),
                overrides=dict(self._speaker_mapping_overrides),
                explicit_unmapped=set(getattr(self, "_speaker_explicit_unmapped", set())),
            )
            if len(cast) < 2 or len(cast) > 4:
                messagebox.showwarning(
                    "출연진 선택 필요",
                    "다중 캐릭터 대본 검증은 최소 2명, 최대 4명의 캐릭터를 선택해야 합니다.",
                    parent=self,
                )
                return False
            char_snapshot: dict[str, Any] | None = None
            cast_snapshot = [dict(c) for c in cast]
            cast_names = ", ".join(
                str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "캐릭터")
                for c in cast_snapshot
            )
            display_subject = f"다중 캐릭터 ({cast_names})"
        else:
            char_data = self.get_selected_character()
            if not char_data:
                messagebox.showwarning("캐릭터 필요", "검증할 캐릭터를 선택해 주세요.", parent=self)
                return False
            char_snapshot = dict(char_data)
            cast_snapshot = []
            display_subject = str(
                char_snapshot.get("name_kr") or char_snapshot.get("name_jp") or char_snapshot.get("id") or "캐릭터"
            )

        model_code = self._gemini_model_label_to_code.get(
            self.gemini_model_var.get(), self._default_gemini_model_code
        )
        thinking_level = self._thinking_label_to_code.get(
            self.thinking_level_var.get(), self._default_thinking_level_code
        )
        persona_variant = self.get_selected_persona_variant()
        info_retention = self.get_selected_info_retention()
        dialogue_style = self.get_selected_dialogue_style()
        explanation_depth = self.get_selected_explanation_depth()
        custom_instruction = self.get_custom_instruction()
        apply_trait_weights = (
            bool(self.apply_trait_weights_var.get())
            if hasattr(self, "apply_trait_weights_var")
            else bool(getattr(self, "_apply_trait_weights_flag", True))
        )
        selected_lang = self._lang_label_to_code.get(self.language_var.get(), "auto")

        task: dict[str, Any] = {
            "kind": "verify",
            "item_id": active_item_id,
            "title": self._resolve_script_title_for_item(active_item_id),
            "script_mode": ("multi" if is_multi else "single"),
            "char_snapshot": char_snapshot,
            "cast_snapshot": cast_snapshot,
            "display_subject": display_subject,
            "selected_lang": selected_lang,
            "model_code": model_code,
            "thinking_level": thinking_level,
            "persona_variant": persona_variant,
            "info_retention": info_retention,
            "dialogue_style": dialogue_style,
            "explanation_depth": explanation_depth,
            "custom_instruction": custom_instruction,
            "apply_trait_weights": apply_trait_weights,
            "effective_engine": effective_engine,
            "text_snapshot": current_text,
            "original_backup_snapshot": str(self._original_text_backup or ""),
        }

        if self._is_adapting or self._is_verifying:
            return self._enqueue_pending_llm_task(task)
        return self._start_verification_task(task, from_queue=False)

    def _start_verification_task(self, task: dict[str, Any], *, from_queue: bool = False) -> bool:
        """Launch a single verification task (either immediate or popped from the FIFO queue)."""
        if self._destroyed or self._is_generating or self._is_batch_running or self._is_adapting or self._is_verifying:
            return False

        target_item_id = task.get("item_id")
        script_mode = str(task.get("script_mode") or "single")
        char_snapshot = task.get("char_snapshot")
        cast_snapshot = list(task.get("cast_snapshot") or [])
        display_subject = str(task.get("display_subject") or "캐릭터")
        selected_lang = str(task.get("selected_lang") or "auto")
        model_code = str(task.get("model_code") or self._default_gemini_model_code)
        thinking_level = str(task.get("thinking_level") or self._default_thinking_level_code)
        persona_variant = str(task.get("persona_variant") or self._default_persona_variant_code)
        info_retention = str(task.get("info_retention") or self._default_info_retention_code)
        dialogue_style = str(task.get("dialogue_style") or self._default_dialogue_style_code)
        explanation_depth = str(task.get("explanation_depth") or self._default_explanation_depth_code)
        custom_instruction = str(task.get("custom_instruction") or "")
        apply_trait_weights = bool(
            task.get("apply_trait_weights", getattr(self, "_apply_trait_weights_flag", True))
        )
        effective_engine = str(task.get("effective_engine") or self._get_effective_engine_code())

        if target_item_id:
            if target_item_id == self._active_batch_item_id:
                self._save_ui_to_active_batch_item()
            live_item = self._find_batch_item(target_item_id)
            if live_item is None:
                self._log_app(f"[보이스 낭독 스튜디오] 예약된 검증 항목({task.get('title', target_item_id)})이 삭제되어 건너뜁니다.")
                return False
            # Always read FRESH text & original backup so `adapt -> verify` chains seamlessly!
            current_text = str(live_item.text or "").strip()
            if not current_text:
                self._log_app(f"[보이스 낭독 스튜디오] 예약된 검증 항목({live_item.title})의 텍스트가 비어 있어 건너뜁니다.")
                return False
            original_ref = str(live_item.original_text_backup or "")
            task["title"] = live_item.title
            if from_queue:
                script_mode = live_item.script_mode
                if script_mode == "multi":
                    live_cast = self._resolve_verify_cast_snapshot(
                        current_text,
                        live_item.cast_ids,
                        overrides=live_item.speaker_mapping_overrides,
                        explicit_unmapped=live_item.speaker_explicit_unmapped,
                    )
                    if not (2 <= len(live_cast) <= 4):
                        self._log_app(
                            f"[보이스 낭독 스튜디오] 예약된 다중 검증 항목({live_item.title})의 출연진이 2~4명이 아니어서 건너뜁니다."
                        )
                        return False
                    cast_snapshot = live_cast
                    char_snapshot = None
                    cast_names = ", ".join(
                        str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "캐릭터")
                        for c in cast_snapshot
                    )
                    display_subject = f"다중 캐릭터 ({cast_names})"
                else:
                    live_char = self._char_id_to_char.get(live_item.char_id)
                    if live_char is None:
                        self._log_app(
                            f"[보이스 낭독 스튜디오] 예약된 검증 항목({live_item.title})의 캐릭터가 유효하지 않아 건너뜁니다."
                        )
                        return False
                    char_snapshot = dict(live_char)
                    cast_snapshot = []
                    display_subject = str(
                        char_snapshot.get("name_kr")
                        or char_snapshot.get("name_jp")
                        or char_snapshot.get("id")
                        or "캐릭터"
                    )
                selected_lang = live_item.language_code or selected_lang
                model_code = live_item.gemini_model_code or model_code
                thinking_level = live_item.thinking_level_code or thinking_level
                persona_variant = live_item.persona_variant_code or persona_variant
                info_retention = live_item.info_retention_code or info_retention
                dialogue_style = live_item.dialogue_style_code or dialogue_style
                explanation_depth = str(getattr(live_item, "explanation_depth_code", "") or "") or explanation_depth
                custom_instruction = live_item.custom_instruction
                apply_trait_weights = bool(getattr(live_item, "apply_trait_weights", apply_trait_weights))
        else:
            current_text = (
                self._get_current_text()
                if from_queue
                else str(task.get("text_snapshot") or self._get_current_text()).strip()
            )
            if not current_text:
                return False
            original_ref = str(self._original_text_backup or "") if from_queue else str(task.get("original_backup_snapshot") or "")

        pre_verify_snapshot = current_text
        is_multi = str(script_mode).strip().lower() == "multi"
        trait_prof_snap, trait_profs_map_snap = self._snapshot_trait_payload_for_params(
            script_mode=("multi" if is_multi else "single"),
            char_snapshot=char_snapshot,
            cast_snapshot=cast_snapshot,
            apply_trait_weights=apply_trait_weights,
        )
        task_title = str(task.get("title") or self._resolve_script_title_for_item(target_item_id))
        title_prefix = f"[{task_title}] " if len(self._batch_items) > 0 else ""
        single_verify_workers = self._get_single_file_verify_workers()

        self._active_llm_task = dict(task)
        self._active_llm_task["title"] = task_title
        self._active_llm_task["display_subject"] = display_subject

        cancel_ev = threading.Event()
        self._adapt_cancel_event = cancel_ev
        self.adapt_progress_var.set(0.0)
        ref_hint = " (원문 1:1 대조 포함)" if original_ref else ""
        self.lbl_adapt_status.configure(
            text=f"🔍 {title_prefix}{display_subject} 대본 오류 검증·교정 준비 중...{ref_hint}",
            fg="#0F766E",
        )
        self._set_controls_verifying(True)
        self._refresh_llm_queue_ui()

        def _on_progress(info: dict[str, Any]) -> None:
            def _apply() -> None:
                if self._destroyed:
                    return
                pct = float(info.get("percent") or 0.0)
                cur = int(info.get("current") or 0)
                tot = int(info.get("total") or 0)
                detail = str(info.get("detail") or "").strip()
                self.adapt_progress_var.set(max(0.0, min(100.0, pct)))
                if tot > 0:
                    msg = f"🔍 {title_prefix}대본 검증·교정 중... ({cur}/{tot} 구간 · {pct:.0f}%)"
                else:
                    msg = f"🔍 {title_prefix}대본 검증·교정 중... ({pct:.0f}%)"
                if detail:
                    msg += f" — {detail}"
                if self._pending_llm_tasks:
                    msg += f" (예약 {len(self._pending_llm_tasks)}건 대기)"
                self.lbl_adapt_status.configure(text=msg, fg="#0F766E")

            self._enqueue_ui(_apply)

        def _verify_worker() -> None:
            try:
                result = self._run_verification_for_params(
                    adapted_text=current_text,
                    original_text=original_ref,
                    script_mode=("multi" if is_multi else "single"),
                    char_snapshot=char_snapshot,
                    cast_snapshot=cast_snapshot,
                    selected_lang=selected_lang,
                    model_code=model_code,
                    thinking_level=thinking_level,
                    persona_variant=persona_variant,
                    info_retention=info_retention,
                    dialogue_style=dialogue_style,
                    explanation_depth=explanation_depth,
                    custom_instruction=custom_instruction,
                    effective_engine=effective_engine,
                    apply_trait_weights=apply_trait_weights,
                    trait_profile=trait_prof_snap,
                    trait_profiles_by_char=trait_profs_map_snap,
                    max_workers=single_verify_workers,
                    progress_cb=_on_progress,
                    cancel_event=cancel_ev,
                )
                corrected_str = str(getattr(result, "corrected_text", result) or "").strip()
                summary_str = str(getattr(result, "summary", "") or "✅ 대본 검증·교정 완료!").strip()
                changed_flag = bool(getattr(result, "changed", corrected_str != pre_verify_snapshot))

                def _on_done() -> None:
                    if self._destroyed:
                        return
                    cur_active_meta = self._active_llm_task
                    resolved_item_id = (
                        cur_active_meta.get("item_id")
                        if isinstance(cur_active_meta, dict)
                        else target_item_id
                    )
                    self._active_llm_task = None
                    self.adapt_progress_var.set(100.0)
                    undo_snap = pre_verify_snapshot if changed_flag else None

                    if resolved_item_id:
                        it = self._find_batch_item(resolved_item_id)
                        if it is not None:
                            it.text = corrected_str
                            it.is_verified = True
                            it.pre_verify_text_backup = undo_snap
                            it.last_verify_summary = summary_str
                            it.revision += 1
                            self._batch_verify_results[resolved_item_id] = result
                            if it.status != "done":
                                it.status = "verified"
                                it.status_detail = "검증 완료"
                        # ONLY overwrite editor UI if user is currently viewing this exact script!
                        if self._active_batch_item_id == resolved_item_id:
                            self.txt_preview.configure(state="normal")
                            self.txt_preview.delete("1.0", tk.END)
                            self.txt_preview.insert("1.0", corrected_str)
                            self._last_editor_text_snapshot = corrected_str.strip()
                            if it is not None and it.is_adapted:
                                self._last_adapted_text_ref = corrected_str.strip()
                            self._pre_verify_text_backup = undo_snap
                            self._last_verify_result = result
                            self._refresh_verify_result_bar(summary_str)
                            self._update_text_stats()
                    else:
                        self.txt_preview.configure(state="normal")
                        self.txt_preview.delete("1.0", tk.END)
                        self.txt_preview.insert("1.0", corrected_str)
                        self._last_editor_text_snapshot = corrected_str.strip()
                        if self._original_text_backup is not None:
                            self._last_adapted_text_ref = corrected_str.strip()
                        self._pre_verify_text_backup = undo_snap
                        self._last_verify_result = result
                        self._refresh_verify_result_bar(summary_str)
                        self._update_text_stats()

                    self._set_controls_verifying(False)
                    self._refresh_llm_queue_ui()
                    self.lbl_adapt_status.configure(text=f"{title_prefix}{summary_str}", fg="#0F766E")
                    self._log_app(
                        f"[보이스 낭독 스튜디오] {title_prefix}{summary_str} ({display_subject}, engine={effective_engine})"
                    )
                    self._drain_next_pending_llm_task()

                self._enqueue_ui(_on_done)
            except SynthesisCancelledError:
                def _on_cancelled() -> None:
                    if self._destroyed:
                        return
                    self._active_llm_task = None
                    dropped = len(self._pending_llm_tasks)
                    self._pending_llm_tasks.clear()
                    self.adapt_progress_var.set(0.0)
                    extra = f" (예약 {dropped}건도 함께 취소됨)" if dropped > 0 else ""
                    self.lbl_adapt_status.configure(
                        text=f"⏹️ 대본 검증이 중지되었습니다.{extra} 기존 대본을 그대로 유지합니다.",
                        fg="#B45309",
                    )
                    self._set_controls_verifying(False)
                    self._refresh_llm_queue_ui()

                self._enqueue_ui(_on_cancelled)
            except Exception as exc:
                if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                    def _on_cancelled_exc() -> None:
                        if self._destroyed:
                            return
                        self._active_llm_task = None
                        dropped = len(self._pending_llm_tasks)
                        self._pending_llm_tasks.clear()
                        self.adapt_progress_var.set(0.0)
                        extra = f" (예약 {dropped}건도 함께 취소됨)" if dropped > 0 else ""
                        self.lbl_adapt_status.configure(
                            text=f"⏹️ 대본 검증이 중지되었습니다.{extra} 기존 대본을 그대로 유지합니다.",
                            fg="#B45309",
                        )
                        self._set_controls_verifying(False)
                        self._refresh_llm_queue_ui()

                    self._enqueue_ui(_on_cancelled_exc)
                    return

                safe_err = _redact_text(exc)

                def _on_err() -> None:
                    if self._destroyed:
                        return
                    self._active_llm_task = None
                    self.adapt_progress_var.set(0.0)
                    self.lbl_adapt_status.configure(
                        text=f"❌ {title_prefix}검증 실패: {safe_err}",
                        fg="#DC2626",
                    )
                    self._set_controls_verifying(False)
                    self._refresh_llm_queue_ui()
                    self._log_app(f"[보이스 낭독 스튜디오 대본 검증 오류] {title_prefix}{safe_err}")
                    self._drain_next_pending_llm_task()

                self._enqueue_ui(_on_err)

        self._adapt_thread = threading.Thread(
            target=_verify_worker,
            name="VoiceReaderStudioScriptVerifier",
            daemon=True,
        )
        self._adapt_thread.start()
        return True

    def _on_show_verify_report_clicked(self) -> None:
        if self._destroyed or self._last_verify_result is None:
            return
        _ScriptVerificationReportModal(
            self,
            result=self._last_verify_result,
            before_text=(self._pre_verify_text_backup or ""),
            after_text=self._get_current_text(),
            on_undo=(self._on_undo_verify_clicked if self._pre_verify_text_backup is not None else None),
        )

    def _on_undo_verify_clicked(self) -> None:
        if (
            self._is_generating
            or self._is_batch_running
            or self._is_active_item_running_llm()
            or self._pre_verify_text_backup is None
        ):
            return
        prev_text = self._pre_verify_text_backup
        self._pre_verify_text_backup = None
        self._last_verify_result = None
        self.txt_preview.delete("1.0", tk.END)
        self.txt_preview.insert("1.0", prev_text)
        self._last_editor_text_snapshot = prev_text.strip()
        if self._original_text_backup is not None:
            self._last_adapted_text_ref = prev_text.strip()
        self.adapt_progress_var.set(0.0)
        active_item = self.get_active_batch_item()
        if active_item is not None:
            active_item.text = prev_text
            active_item.is_verified = False
            active_item.pre_verify_text_backup = None
            active_item.last_verify_summary = ""
            active_item.revision += 1
            self._batch_verify_results.pop(active_item.item_id, None)
            if active_item.status in ("adapted", "verified"):
                active_item.status = "adapted" if active_item.is_adapted else "pending"
                active_item.status_detail = "각색 완료" if active_item.is_adapted else ""
            self._refresh_batch_tree_row(active_item)
            self._refresh_batch_summary_and_banner()
        self._refresh_verify_result_bar()
        self._sync_control_states()
        try:
            self.lbl_adapt_status.configure(
                text="↩️ 검증·교정 직전 대본으로 되돌렸습니다.",
                fg="#475569",
            )
        except Exception:
            pass
        self._update_text_stats()

    def _on_cancel_adapt_clicked(self) -> None:
        if not (self._is_adapting or self._is_verifying):
            return
        self._adapt_cancel_event.set()
        try:
            self.btn_cancel_adapt.configure(state="disabled")
            cancel_msg = "⏹️ 대본 검증 중지 요청 중..." if self._is_verifying else "⏹️ 대본 각색 중지 요청 중..."
            self.lbl_adapt_status.configure(text=cancel_msg, fg="#B45309")
        except Exception:
            pass

    def _on_restore_original_clicked(self) -> None:
        if (
            self._is_generating
            or self._is_batch_running
            or self._is_active_item_running_llm()
            or self._original_text_backup is None
        ):
            return
        original = self._original_text_backup
        self._original_text_backup = None
        self._last_adapted_text_ref = ""
        self._clear_verify_state()
        self.txt_preview.delete("1.0", tk.END)
        self.txt_preview.insert("1.0", original)
        self._last_editor_text_snapshot = original.strip()
        self.adapt_progress_var.set(0.0)
        active_item = self.get_active_batch_item()
        if active_item is not None:
            active_item.text = original
            active_item.original_text_backup = None
            active_item.is_adapted = False
            active_item.is_verified = False
            active_item.pre_verify_text_backup = None
            active_item.last_verify_summary = ""
            active_item.paused_checkpoint_save_path = ""
            self._paused_checkpoint_save_path = None
            self._paused_checkpoint_info = None
            active_item.revision += 1
            self._batch_verify_results.pop(active_item.item_id, None)
            if active_item.status in ("adapted", "verified", "done", "error", "cancelled"):
                active_item.status = "pending"
                active_item.status_detail = ""
                active_item.output_path = ""
            self._refresh_batch_tree_row(active_item)
            self._refresh_batch_summary_and_banner()
        try:
            self.btn_restore_original.configure(state="disabled")
            self.lbl_adapt_status.configure(
                text="↩️ 각색 이전 원문 텍스트로 복원했습니다.",
                fg="#475569",
            )
        except Exception:
            pass
        self._update_text_stats()

    # -----------------------------------------------------------------------
    # Checkpoint Resume Helpers & Synthesis Workflow (Pre-flight + Auto-Reconnect + Modal)
    # -----------------------------------------------------------------------

    def _on_synthesis_setting_changed(self, *_args: Any) -> None:
        if self._destroyed or self._is_generating:
            return
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()
        if self._paused_checkpoint_save_path is not None or self._paused_checkpoint_info is not None:
            self._refresh_resume_state()
        refresher = getattr(self, "refresh_trait_weights_ui", None)
        if callable(refresher):
            try:
                refresher()
            except Exception:
                pass

    @staticmethod
    def _find_unattributed_spoken_turns(parsed: Any) -> list[Any]:
        """Return any spoken turns that lack both a speaker_label and a mapped char_id."""
        out: list[Any] = []
        for t in list(getattr(parsed, "turns", []) or []):
            txt = str(getattr(t, "text", "") or "").strip()
            if not txt or _spoken_length(txt) == 0:
                continue
            spk = str(getattr(t, "speaker_label", "") or "").strip()
            cid = getattr(t, "char_id", None)
            if (not spk) and (not cid):
                out.append(t)
        return out

    def _validate_multichar_parsed(self, parsed: Any) -> tuple[bool, str, str]:
        """Validate a parsed multi-character script without touching UI widgets."""
        turns = list(getattr(parsed, "turns", []) or [])
        speakers = list(getattr(parsed, "speakers", []) or [])
        if not turns or not speakers:
            return (
                False,
                "다중 캐릭터 대본 필요",
                "다중 캐릭터 모드에서는 '캐릭터명: 대사' 형식의 대사가 1개 이상 필요합니다.\n"
                "예) 유우카: [한숨] 선생님, 서류를 확인해 주세요.",
            )
        unattributed = self._find_unattributed_spoken_turns(parsed)
        if unattributed:
            line_hints = ", ".join(f"{int(getattr(t, 'line_number', 1))}번 줄" for t in unattributed[:3])
            return (
                False,
                "화자 표기 필요",
                f"화자 이름이 빠진 대사가 있습니다 ({line_hints}).\n\n"
                "다중 캐릭터 모드에서는 대사가 누락되지 않도록 모든 대사 앞에 '캐릭터명: 대사' 형식으로 화자를 지정해 주세요.",
            )
        unmatched = list(getattr(parsed, "unmatched_speakers", []) or [])
        spk_map = dict(getattr(parsed, "speaker_to_char_id", {}) or {})
        for spk in speakers:
            cid = spk_map.get(spk)
            if (not cid or cid not in self._char_id_to_char) and spk not in unmatched:
                unmatched.append(spk)
        if unmatched:
            names = ", ".join(unmatched)
            return (
                False,
                "화자 캐릭터 매핑 필요",
                f"다음 화자에 블루 아카이브 캐릭터가 지정되지 않았습니다: {names}\n\n"
                "아래 [대본 화자 → 캐릭터 매핑] 패널에서 각 화자의 캐릭터를 선택해 주세요.",
            )
        return True, "", ""

    def _validate_multichar_ready(self) -> tuple[bool, str, str, Any]:
        """Validate multi-character script turns, speaker attribution & mapping before synthesis."""
        parsed = self._refresh_speaker_mapping_panel()
        ok, err_title, err_msg = self._validate_multichar_parsed(parsed)
        return ok, err_title, err_msg, parsed

    def _build_job_spec_from_params(
        self,
        *,
        text: str,
        save_path: str | Path,
        script_mode: str,
        char_data: dict[str, Any] | None,
        speaker_mapping_overrides: dict[str, str] | None,
        speaker_explicit_unmapped: set[str] | None,
        reply_lang: str,
        reading_style: str,
        engine_pref: str,
        persona_variant: str,
        speed_val: float,
        sent_pause: float,
        para_pause: float,
        output_format: str,
        drama3_native_multispk: bool | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Build a synthesis job spec from explicit parameters (shared by single & batch modes)."""
        clean_text = str(text or "").strip()
        if not clean_text:
            return None, "읽을 텍스트가 비어 있습니다."
        if _spoken_length(clean_text) == 0:
            return None, "연기 태그 외에 실제로 읽을 텍스트가 비어 있습니다."

        mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
        dest_path = Path(save_path)
        chosen_fmt = str(output_format or "wav").strip().lower()
        if dest_path.suffix.lower() == ".mp3":
            chosen_fmt = "mp3"
        elif dest_path.suffix.lower() == ".wav":
            chosen_fmt = "wav"
        chosen_fmt = _normalize_output_format(chosen_fmt)

        speed_clamped = max(0.85, min(1.15, float(speed_val)))
        sent_clamped = max(0.20, min(0.80, float(sent_pause)))
        para_clamped = max(0.50, min(1.20, float(para_pause)))

        wants_drama3 = engine_pref == "colab_drama3" and self._has_drama3
        wants_colab = self._has_colab_s2pro and (not wants_drama3) and (
            (engine_pref == "colab_s2pro")
            or (engine_pref == "auto" and self._is_app_colab_enabled())
        )
        effective_engine = "colab_drama3" if wants_drama3 else ("colab_s2pro" if wants_colab else ("fish_api" if engine_pref == "fish_api" else "fish"))

        if mode == "multi":
            parsed = self._parse_multichar_script_for_text(
                clean_text,
                overrides=speaker_mapping_overrides,
                explicit_unmapped=speaker_explicit_unmapped,
            )
            ok_mc, _err_title, err_msg = self._validate_multichar_parsed(parsed)
            if not ok_mc:
                return None, err_msg.replace("\n\n", " ").replace("\n", " ")
            turns = list(getattr(parsed, "turns", []) or [])
            speakers = list(getattr(parsed, "speakers", []) or [])
            spk_map_raw = dict(getattr(parsed, "speaker_to_char_id", {}) or {})
            resolved_map: dict[str, str] = {}
            for spk in speakers:
                cid = str(spk_map_raw.get(spk) or "").strip()
                if not cid or cid not in self._char_id_to_char:
                    return None, f"화자 '{spk}'에 캐릭터가 매핑되지 않았습니다."
                resolved_map[spk] = cid

            cast_signature = compute_cast_signature(resolved_map)

            if wants_drama3:
                native_multispk = (
                    bool(drama3_native_multispk)
                    if drama3_native_multispk is not None
                    else self._is_drama3_native_multispeaker_supported()
                )
                if native_multispk:
                    raw_scenes = split_multicharacter_scenes_safe(
                        turns,
                        resolved_map,
                        max_scene_chars=DRAMA3_NATIVE_MAX_SCENE_CHARS,
                        max_turns_per_scene=DRAMA3_NATIVE_MAX_TURNS_PER_SCENE,
                    )
                    scenes = [sc for sc in raw_scenes if str(getattr(sc, "drama3_text", "") or "").strip()]
                    if not scenes:
                        return None, "다중 캐릭터 장면을 구성할 수 없습니다."
                    chunks: list[tuple[str, bool]] = []
                    scene_speaker_chars: list[list[dict[str, Any]]] = []
                    for idx, sc in enumerate(scenes):
                        next_para = (idx + 1 < len(scenes)) and bool(
                            getattr(scenes[idx + 1], "paragraph_break_before", False)
                        )
                        is_para = (idx == len(scenes) - 1) or next_para
                        chunks.append((str(getattr(sc, "drama3_text", "") or "").strip(), is_para))
                        sc_chars = [
                            dict(self._char_id_to_char[cid])
                            for cid in list(getattr(sc, "speaker_char_ids", []) or [])
                            if cid in self._char_id_to_char
                        ]
                        scene_speaker_chars.append(sc_chars)
                    eff_sent_pause = round(
                        max(0.15, min(0.80, (sent_clamped / DEFAULT_SENTENCE_PAUSE_SEC) * DEFAULT_DIALOGUE_TURN_PAUSE_SEC)),
                        4,
                    )
                    eff_para_pause = round(
                        max(0.35, min(1.20, (para_clamped / DEFAULT_PARAGRAPH_PAUSE_SEC) * DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC)),
                        4,
                    )
                    job_metadata = {
                        "script_mode": "multi",
                        "drama3_multichar_mode": "native_scene",
                        "engine_pref": engine_pref,
                        "engine": effective_engine,
                        "cast_signature": cast_signature,
                        "reply_lang": str(reply_lang),
                        "reading_style": str(reading_style),
                        "speed": round(speed_clamped, 4),
                        "persona_variant": str(persona_variant),
                    }
                    return {
                        "script_mode": "multi",
                        "drama3_native_multispk": True,
                        "chunks": chunks,
                        "chunk_pauses_sec": None,
                        "dest_path": dest_path,
                        "chosen_fmt": chosen_fmt,
                        "reply_lang": reply_lang,
                        "reading_style": reading_style,
                        "engine_pref": engine_pref,
                        "persona_variant": persona_variant,
                        "speed_val": speed_clamped,
                        "sent_pause": eff_sent_pause,
                        "para_pause": eff_para_pause,
                        "wants_colab": False,
                        "wants_drama3": True,
                        "char_snapshot": None,
                        "scene_speaker_chars": scene_speaker_chars,
                        "turn_chunks": [],
                        "cast_signature": cast_signature,
                        "job_metadata": job_metadata,
                    }, ""

                # Non-native multi-speaker Drama 3 (e.g. sglang-omni 0.2.0):
                # Synthesize TURN-BY-TURN with full solo reference quality per character
                # and per-turn checkpoint/resume (`1/N`, `2/N`, ...), NEVER batching mega-scenes!
                turn_chunks = build_multicharacter_turn_chunks(
                    turns,
                    resolved_map,
                    self._char_id_to_char,
                    max_chars=DRAMA3_MAX_CHARS,
                    min_chars=DRAMA3_MIN_CHARS,
                )
                if not turn_chunks:
                    return None, "다중 캐릭터 대사 청크를 생성할 수 없습니다."
                chunks = [(str(item["text"]), bool(item["is_paragraph_end"])) for item in turn_chunks]
                eff_same_spk_pause = round(
                    max(
                        0.08,
                        min(0.40, (sent_clamped / DEFAULT_SENTENCE_PAUSE_SEC) * DEFAULT_DIALOGUE_SAME_SPEAKER_PAUSE_SEC),
                    ),
                    4,
                )
                eff_switch_pause = round(
                    max(
                        0.15,
                        min(0.80, (sent_clamped / DEFAULT_SENTENCE_PAUSE_SEC) * DEFAULT_DIALOGUE_TURN_SWITCH_PAUSE_SEC),
                    ),
                    4,
                )
                eff_para_pause = round(
                    max(
                        0.35,
                        min(1.20, (para_clamped / DEFAULT_PARAGRAPH_PAUSE_SEC) * DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC),
                    ),
                    4,
                )
                chunk_pauses_sec = [
                    (
                        eff_para_pause
                        if bool(item["is_paragraph_end"])
                        else (eff_same_spk_pause if bool(item.get("same_speaker_next")) else eff_switch_pause)
                    )
                    for item in turn_chunks
                ]
                job_metadata = {
                    "script_mode": "multi",
                    "drama3_multichar_mode": "turn_by_turn",
                    "engine_pref": engine_pref,
                    "engine": effective_engine,
                    "cast_signature": cast_signature,
                    "turn_speakers": [str(item["char_id"]) for item in turn_chunks],
                    "reply_lang": str(reply_lang),
                    "reading_style": str(reading_style),
                    "speed": round(speed_clamped, 4),
                    "persona_variant": str(persona_variant),
                }
                return {
                    "script_mode": "multi",
                    "drama3_native_multispk": False,
                    "chunks": chunks,
                    "chunk_pauses_sec": chunk_pauses_sec,
                    "dest_path": dest_path,
                    "chosen_fmt": chosen_fmt,
                    "reply_lang": reply_lang,
                    "reading_style": reading_style,
                    "engine_pref": engine_pref,
                    "persona_variant": persona_variant,
                    "speed_val": speed_clamped,
                    "sent_pause": eff_switch_pause,
                    "para_pause": eff_para_pause,
                    "wants_colab": False,
                    "wants_drama3": True,
                    "char_snapshot": None,
                    "scene_speaker_chars": [],
                    "turn_chunks": turn_chunks,
                    "cast_signature": cast_signature,
                    "job_metadata": job_metadata,
                }, ""

            # S2-Pro / Fish / Auto multi-character per-speaker turn synthesis
            turn_chunks = build_multicharacter_turn_chunks(
                turns,
                resolved_map,
                self._char_id_to_char,
                max_chars=DEFAULT_MAX_CHARS,
                min_chars=DEFAULT_MIN_CHARS,
            )
            if not turn_chunks:
                return None, "다중 캐릭터 대사 청크를 생성할 수 없습니다."
            chunks = [(str(item["text"]), bool(item["is_paragraph_end"])) for item in turn_chunks]
            eff_sent_pause = round(
                max(0.15, min(0.80, (sent_clamped / DEFAULT_SENTENCE_PAUSE_SEC) * DEFAULT_DIALOGUE_TURN_PAUSE_SEC)),
                4,
            )
            eff_para_pause = round(
                max(0.35, min(1.20, (para_clamped / DEFAULT_PARAGRAPH_PAUSE_SEC) * DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC)),
                4,
            )
            job_metadata = {
                "script_mode": "multi",
                "engine_pref": engine_pref,
                "engine": effective_engine,
                "cast_signature": cast_signature,
                "turn_speakers": [str(item["char_id"]) for item in turn_chunks],
                "reply_lang": str(reply_lang),
                "reading_style": str(reading_style),
                "speed": round(speed_clamped, 4),
                "persona_variant": str(persona_variant),
            }
            return {
                "script_mode": "multi",
                "chunks": chunks,
                "dest_path": dest_path,
                "chosen_fmt": chosen_fmt,
                "reply_lang": reply_lang,
                "reading_style": reading_style,
                "engine_pref": engine_pref,
                "persona_variant": persona_variant,
                "speed_val": speed_clamped,
                "sent_pause": eff_sent_pause,
                "para_pause": eff_para_pause,
                "wants_colab": wants_colab,
                "wants_drama3": False,
                "char_snapshot": None,
                "scene_speaker_chars": [],
                "turn_chunks": turn_chunks,
                "cast_signature": cast_signature,
                "job_metadata": job_metadata,
            }, ""

        # Single-character mode (default)
        if not char_data:
            return None, "낭독할 캐릭터를 선택해 주세요."
        max_c, min_c = get_chunking_limits_for_engine(engine_pref)
        chunks = split_text_for_voice_reading(clean_text, max_chars=max_c, min_chars=min_c)
        if not chunks:
            return None, "읽을 문장을 분할할 수 없습니다."
        char_snapshot = dict(char_data)
        job_metadata = {
            "char_id": str(char_snapshot.get("id") or ""),
            "reply_lang": str(reply_lang),
            "reading_style": str(reading_style),
            "speed": round(speed_clamped, 4),
            "engine": effective_engine,
            "engine_pref": engine_pref,
            "script_mode": "single",
            "cast_signature": "",
            "persona_variant": str(persona_variant),
        }
        return {
            "script_mode": "single",
            "chunks": chunks,
            "dest_path": dest_path,
            "chosen_fmt": chosen_fmt,
            "reply_lang": reply_lang,
            "reading_style": reading_style,
            "engine_pref": engine_pref,
            "persona_variant": persona_variant,
            "speed_val": speed_clamped,
            "sent_pause": sent_clamped,
            "para_pause": para_clamped,
            "wants_colab": wants_colab,
            "wants_drama3": wants_drama3,
            "char_snapshot": char_snapshot,
            "scene_speaker_chars": [],
            "turn_chunks": [],
            "cast_signature": "",
            "job_metadata": job_metadata,
        }, ""

    def _build_current_job_spec(self, save_path: str | Path) -> dict[str, Any] | None:
        spec, _err = self._build_job_spec_from_params(
            text=self._get_current_text(),
            save_path=save_path,
            script_mode=self.get_script_mode(),
            char_data=self.get_selected_character(),
            speaker_mapping_overrides=dict(self._speaker_mapping_overrides),
            speaker_explicit_unmapped=set(getattr(self, "_speaker_explicit_unmapped", set())),
            reply_lang=self._lang_label_to_code.get(self.language_var.get(), "auto"),
            reading_style=self._style_label_to_code.get(self.style_var.get(), "auto"),
            engine_pref=self._get_selected_engine_pref(),
            persona_variant=self.get_selected_persona_variant(),
            speed_val=float(self.speed_var.get()),
            sent_pause=float(self.sentence_pause_var.get()),
            para_pause=float(self.paragraph_pause_var.get()),
            output_format=self.output_format_var.get().strip().lower(),
        )
        return spec

    def _inspect_checkpoint_for_spec(self, spec: dict[str, Any] | None) -> dict[str, Any] | None:
        if not spec:
            return None
        try:
            return inspect_reading_checkpoint(
                spec["chunks"],
                spec["dest_path"],
                target_sr=DEFAULT_SAMPLE_RATE,
                sentence_pause_sec=spec["sent_pause"],
                paragraph_pause_sec=spec["para_pause"],
                output_format=spec["chosen_fmt"],
                job_metadata=spec["job_metadata"],
                checkpoint_dir=self._checkpoint_dir_override,
                chunk_pauses_sec=spec.get("chunk_pauses_sec"),
            )
        except Exception:
            return None

    def _refresh_resume_state(self) -> dict[str, Any] | None:
        """Sync the footer resume banner & main button with any valid matching disk checkpoint."""
        if self._destroyed:
            return None
        info: dict[str, Any] | None = None
        if self._paused_checkpoint_save_path is not None:
            spec = self._build_current_job_spec(self._paused_checkpoint_save_path)
            info = self._inspect_checkpoint_for_spec(spec)

        self._paused_checkpoint_info = info
        try:
            if info is not None and int(info.get("completed_chunks") or 0) > 0:
                done_n = int(info["completed_chunks"])
                tot_n = int(info["total_chunks"])
                next_n = int(info.get("next_chunk") or min(tot_n, done_n + 1))
                is_d3 = str(info.get("engine_pref") or "") == "colab_drama3"
                srv_label = "Drama 3" if is_d3 else "코랩"
                self.lbl_resume_banner.configure(
                    text=f"💾 {done_n}/{tot_n} 구간 임시 저장됨 — {srv_label} 재연결 후 {next_n}번째 구간부터 이어서 생성 가능"
                )
                if not self._resume_bar.winfo_manager():
                    self._resume_bar.pack(side="top", fill="x", pady=(0, 5), before=self._btn_row_top)
                self.btn_generate.configure(
                    text=f"▶️ 이어서 녹음 생성 및 저장 ({done_n}/{tot_n} 저장됨)"
                )
                if not self._is_generating and tot_n > 0:
                    if hasattr(self, "_ensure_footer_progress_bar_visible"):
                        self._ensure_footer_progress_bar_visible()
                    self.progress_var.set(round((done_n / float(tot_n)) * 100.0, 1))
            else:
                if self._resume_bar.winfo_manager():
                    self._resume_bar.pack_forget()
                self.btn_generate.configure(text="🎙️ 녹음 파일 생성 및 저장 (다운로드)")
        except Exception:
            pass
        return info

    def clear_saved_checkpoint(self) -> bool:
        """Delete the currently tracked paused checkpoint on disk so the next run starts fresh."""
        cleared = False
        target_path = self._paused_checkpoint_save_path
        if target_path is not None:
            spec = self._build_current_job_spec(target_path)
            if spec is not None:
                try:
                    cleared = clear_reading_checkpoint(
                        spec["chunks"],
                        spec["dest_path"],
                        target_sr=DEFAULT_SAMPLE_RATE,
                        sentence_pause_sec=spec["sent_pause"],
                        paragraph_pause_sec=spec["para_pause"],
                        output_format=spec["chosen_fmt"],
                        job_metadata=spec["job_metadata"],
                        checkpoint_dir=self._checkpoint_dir_override,
                        chunk_pauses_sec=spec.get("chunk_pauses_sec"),
                    )
                except Exception:
                    cleared = False
            if (not cleared) and isinstance(self._paused_checkpoint_info, dict):
                raw_jdir = str(self._paused_checkpoint_info.get("job_dir") or "").strip()
                if raw_jdir:
                    base = (
                        Path(self._checkpoint_dir_override)
                        if self._checkpoint_dir_override is not None
                        else get_voice_reader_checkpoint_dir()
                    )
                    cleared = _safe_rmtree_checkpoint(Path(raw_jdir), base)

        self._paused_checkpoint_save_path = None
        self._paused_checkpoint_info = None
        active_item = self.get_active_batch_item()
        if active_item is not None:
            active_item.paused_checkpoint_save_path = ""
        if not self._destroyed:
            self._refresh_resume_state()
            try:
                if not self._is_generating:
                    self.progress_var.set(0.0)
                    self.lbl_progress_status.configure(
                        text="🔄 임시 저장된 진행 상태를 초기화했습니다. 다음 생성 시 처음부터 시작합니다.",
                        fg="#475569",
                    )
            except Exception:
                pass
        return cleared

    def _on_reset_checkpoint_clicked(self) -> None:
        if self._is_generating or self._is_adapting or self._is_verifying or self._is_batch_running:
            return
        self.clear_saved_checkpoint()
        self._log_app("[보이스 낭독 스튜디오] 임시 저장 체크포인트를 초기화했습니다.")

    def _build_silent_colab_reconnect_hook(self, cancel_ev: threading.Event) -> Callable[..., tuple[bool, str]] | None:
        """
        Return a silent non-UI Colab reconnect/endpoint-refresh callable backed by
        `app.reconnect_colab_s2pro(...)` (or `app.colab_s2pro_backend.reconnect_endpoint(...)`),
        or `None` when the host app does not expose one.
        """
        app_rc = getattr(self.app, "reconnect_colab_s2pro", None)
        backend = getattr(self.app, "colab_s2pro_backend", None)
        backend_rc = getattr(backend, "reconnect_endpoint", None) if backend is not None else None
        use_app_hook = callable(app_rc)
        target_fn = app_rc if use_app_hook else (backend_rc if callable(backend_rc) else None)
        if target_fn is None:
            return None

        def _silent_reconnect(
            *,
            timeout_sec: float = DEFAULT_RECONNECT_TIMEOUT_SEC,
            cancel_event: threading.Event | None = None,
            allow_interactive_launcher: bool = False,
            **_extra: Any,
        ) -> tuple[bool, str]:
            ev = cancel_event if cancel_event is not None else cancel_ev
            if use_app_hook:
                raw = _call_with_supported_kwargs(
                    target_fn,
                    timeout_sec=timeout_sec,
                    cancel_event=ev,
                    allow_interactive_launcher=allow_interactive_launcher,
                )
            else:
                raw = _call_with_supported_kwargs(
                    target_fn,
                    timeout=timeout_sec,
                    cancel_check=ev.is_set,
                    timeout_sec=timeout_sec,
                    cancel_event=ev,
                )
            ok, msg = _parse_reconnect_result(raw)
            if ok and not self._destroyed:
                try:
                    refreshed = self._fetch_colab_live_status(force_check=False)
                    if refreshed.get("state") == "connected":
                        self.notify_colab_status_changed(refreshed)
                    else:
                        snap = dict(self._colab_live_status)
                        snap["state"] = "connected"
                        if msg:
                            snap["message"] = msg
                        self.notify_colab_status_changed(snap)
                except Exception:
                    pass
            return ok, msg

        return _silent_reconnect

    def _build_silent_drama3_reconnect_hook(
        self, cancel_ev: threading.Event
    ) -> Callable[..., tuple[bool, str]] | None:
        """Return a bounded Drama 3 reconnect hook backed by `app.reconnect_colab_drama3(...)`."""
        rc_fn = getattr(self.app, "reconnect_colab_drama3", None)
        if not callable(rc_fn):
            return None
        self._last_drama3_reconnect_status = None

        def _silent_d3_reconnect(
            *,
            timeout_sec: float = DEFAULT_RECONNECT_TIMEOUT_SEC,
            cancel_event: threading.Event | None = None,
            **_extra: Any,
        ) -> tuple[bool, str]:
            ev = cancel_event if cancel_event is not None else cancel_ev
            raw = _call_with_supported_kwargs(
                rc_fn,
                timeout_sec=timeout_sec,
                cancel_event=ev,
            )
            ok, msg = _parse_reconnect_result(raw)
            if not self._destroyed:
                try:
                    if isinstance(raw, dict):
                        norm_raw = normalize_drama3_status_dict(raw)
                        self._last_drama3_reconnect_status = norm_raw
                        self.notify_drama3_status_changed(norm_raw)
                    elif ok:
                        refreshed = self._fetch_drama3_live_status(force_refresh=False)
                        self._last_drama3_reconnect_status = refreshed
                        self.notify_drama3_status_changed(refreshed)
                except Exception:
                    pass
            return ok, msg

        return _silent_d3_reconnect

    def _build_drama3_timeout_wait_hook(
        self, cancel_ev: threading.Event
    ) -> Callable[..., Any] | None:
        """
        Return a cancelable server-idle wait hook backed by `app.wait_colab_drama3_server_idle(...)`
        so Drama 3 response timeouts wait for GPU completion before retrying (preventing zombie pileups).
        """
        wait_fn = getattr(self.app, "wait_colab_drama3_server_idle", None)
        if not callable(wait_fn):
            return None

        def _wait_idle(
            *,
            max_wait_sec: float = 25.0,
            cancel_event: threading.Event | None = None,
            **_extra: Any,
        ) -> Any:
            ev = cancel_event if cancel_event is not None else cancel_ev
            res = _call_with_supported_kwargs(
                wait_fn,
                max_wait_sec=max_wait_sec,
                timeout_sec=max_wait_sec,
                cancel_event=ev,
            )
            if isinstance(res, dict) and not self._destroyed:
                st = res.get("status")
                if isinstance(st, dict):
                    try:
                        self.notify_drama3_status_changed(st)
                    except Exception:
                        pass
            return res

        return _wait_idle

    def _handle_drama3_disconnect_alert(
        self,
        *,
        stage: str,
        reason: str,
        save_path: Path,
        failed_chunk: int = 0,
        total_chunks: int = 0,
        completed_chunks: int = 0,
        is_timeout: bool = False,
    ) -> None:
        """Main-thread alert for Drama 3 offline/disconnect/timeout (strict NO silent fallback to S2-Pro/Fish)."""
        if self._destroyed:
            return
        self._set_controls_generating(False)
        self._set_drama3_bar_visible(True)

        saved_n = max(0, int(completed_chunks or 0))
        if saved_n > 0 and total_chunks > 0:
            self._paused_checkpoint_save_path = Path(save_path)
            self.progress_var.set(round((saved_n / float(total_chunks)) * 100.0, 1))
            self._refresh_resume_state()
        else:
            self.progress_var.set(0.0)

        is_preserved = self._is_drama3_session_preserved()
        p_gpu = _shorten_gpu_label(
            str(
                (self._drama3_live_status or {}).get("preserved_gpu_type")
                or (self._drama3_live_status or {}).get("gpu")
                or ""
            )
        ) or "Colab"

        if stage == "preflight":
            title = "Colab Drama 3 GPU 유지 중 — 재연결 필요" if is_preserved else "Colab Drama 3 연결 필요"
            if is_preserved:
                connect_guide = (
                    f"할당된 {p_gpu} GPU 세션은 반납되지 않고 안전하게 유지 중입니다.\n"
                    "상단 Drama 3 연결 바에서 [⚡ 자동 연결]을 눌러 같은 GPU에 바로 재연결하거나, "
                    "사용하지 않을 경우 [🛑 GPU 반납]으로 반납해 주세요."
                )
            else:
                connect_guide = (
                    "상단 Drama 3 연결 바에서 [⚡ 자동 연결]을 누르거나 "
                    "[🚀 노트북] · [🔄 Drive 연결] · [📋 연결 붙여넣기]로 연결한 뒤 다시 시도해 주세요."
                )
            if saved_n > 0 and total_chunks > 0:
                body = (
                    f"현재 Colab Drama 3 서버가 연결되어 있지 않습니다.\n"
                    f"({saved_n}/{total_chunks} 구간까지 임시 저장됨 — 다시 생성 버튼을 누르면 이어서 진행됩니다.)\n\n"
                    f"원인: {reason}\n\n"
                    "음질 일관성을 위해 다른 엔진(S2-Pro / Fish)으로 자동 전환하지 않습니다.\n"
                    f"{connect_guide}"
                )
            else:
                body = (
                    "현재 Colab Drama 3 서버가 연결되어 있지 않아 녹음을 시작하지 않았습니다.\n\n"
                    f"원인: {reason}\n\n"
                    "음질 일관성을 위해 다른 엔진(S2-Pro / Fish)으로 자동 전환하지 않습니다.\n"
                    f"{connect_guide}"
                )
            status_txt = (
                f"🟠 Drama 3 {p_gpu} GPU 유지 중 — [⚡ 자동 연결]로 재연결 후 생성 가능 ({reason})"
                if is_preserved
                else f"⚠️ Drama 3 미연결로 생성 중단: {reason}"
            )
        elif is_timeout:
            title = "Colab Drama 3 응답 시간 초과"
            if saved_n > 0 and total_chunks > 0:
                next_n = min(total_chunks, saved_n + 1)
                body = (
                    f"{failed_chunk}/{total_chunks}번째 구간 생성 중 Colab Drama 3 서버 응답 시간이 초과되었습니다.\n"
                    f"{saved_n}/{total_chunks} 구간까지 임시 저장됨 — 다시 생성 버튼을 누르면 {next_n}번째 구간부터 이어서 진행됩니다.\n\n"
                    f"원인: {reason}\n\n"
                    "서버는 계속 실행 중일 수 있으며, 다른 엔진(S2-Pro / Fish)으로 섞이지 않도록 안전하게 일시 중단했습니다."
                )
                status_txt = (
                    f"⏱️ Drama 3 응답 시간 초과 · {saved_n}/{total_chunks} 구간까지 임시 저장됨 — "
                    "다시 생성 버튼을 누르면 이어서 진행됩니다"
                )
            else:
                body = (
                    "Colab Drama 3 서버 응답 시간이 초과되어 생성을 일시 중단했습니다.\n\n"
                    f"원인: {reason}\n\n"
                    "다른 엔진으로 자동 전환하지 않고 안전하게 중단했습니다.\n"
                    "잠시 후 다시 생성 버튼을 눌러 시도해 주세요."
                )
                status_txt = f"⏱️ Drama 3 응답 시간 초과로 생성 중단: {reason}"
        else:
            title = "Colab Drama 3 연결 끊김"
            if is_preserved:
                preserved_mid_guide = (
                    f"할당된 {p_gpu} GPU 세션은 유지 중입니다. 상단 [⚡ 자동 연결]로 같은 GPU에 바로 재연결하거나 "
                    "[🛑 GPU 반납]으로 반납할 수 있습니다."
                )
            else:
                preserved_mid_guide = "상단 [⚡ 자동 연결] 또는 Drama 3 연결 상태를 확인한 뒤 다시 시도해 주세요."
            if saved_n > 0 and total_chunks > 0:
                next_n = min(total_chunks, saved_n + 1)
                body = (
                    f"{failed_chunk}/{total_chunks}번째 구간 생성 중 Colab Drama 3 연결이 끊어졌습니다.\n"
                    f"{saved_n}/{total_chunks} 구간까지 임시 저장됨 — 다시 생성 버튼을 누르면 {next_n}번째 구간부터 이어서 진행됩니다.\n\n"
                    f"원인: {reason}\n\n"
                    "다른 엔진으로 섞이지 않도록 생성을 멈췄습니다.\n"
                    f"Drama 3 서버를 다시 연결하면 {next_n}번째 구간부터 바로 이어서 생성할 수 있습니다.\n"
                    f"{preserved_mid_guide}"
                )
                status_txt = f"💾 Drama 3 {saved_n}/{total_chunks} 구간까지 임시 저장됨 — 재연결 후 이어서 생성 가능 ({reason})"
            else:
                body = (
                    "Colab Drama 3 생성 중 연결이 끊어졌습니다.\n\n"
                    f"원인: {reason}\n\n"
                    "다른 엔진으로 자동 전환하지 않고 안전하게 중단했습니다.\n"
                    f"{preserved_mid_guide}"
                )
                status_txt = (
                    f"🟠 Drama 3 {p_gpu} GPU 유지 중 — [⚡ 자동 연결]로 재연결 가능 ({reason})"
                    if is_preserved
                    else f"⏹️ Drama 3 연결 끊김으로 생성 중단: {reason}"
                )

        try:
            self.lbl_progress_status.configure(
                text=status_txt,
                fg=("#B45309" if (saved_n > 0 or is_preserved) else "#DC2626"),
            )
            if is_preserved:
                self._refresh_drama3_shutdown_button_style()
        except Exception:
            pass
        self._log_app(f"[보이스 낭독 스튜디오] {status_txt}")
        messagebox.showwarning(title, body, parent=self)

    def _prompt_colab_recovery_choice(
        self,
        *,
        stage: str,
        reason: str,
        failed_chunk: int = 0,
        total_chunks: int = 0,
        completed_chunks: int = 0,
    ) -> str:
        """Show the Colab recovery modal and return `'reconnect_retry' | 'switch_fish' | 'abort'`."""
        if self._destroyed:
            return "abort"
        modal = _ColabRecoveryModal(
            self,
            stage=stage,
            reason=reason,
            failed_chunk=failed_chunk,
            total_chunks=total_chunks,
            completed_chunks=completed_chunks,
        )
        try:
            self.wait_window(modal)
        except Exception:
            pass
        return str(getattr(modal, "choice", "abort") or "abort")

    def _handle_colab_disconnect_recovery(
        self,
        *,
        stage: str,
        reason: str,
        save_path: Path,
        failed_chunk: int = 0,
        total_chunks: int = 0,
        completed_chunks: int = 0,
    ) -> None:
        """Run on main thread via `_enqueue_ui`: preserve checkpoint, show modal, and recover cleanly."""
        if self._destroyed:
            return
        self._set_controls_generating(False)

        saved_n = max(0, int(completed_chunks or 0))
        if saved_n > 0 and total_chunks > 0:
            self._paused_checkpoint_save_path = Path(save_path)
            self.progress_var.set(round((saved_n / float(total_chunks)) * 100.0, 1))
            self._refresh_resume_state()
        else:
            self.progress_var.set(0.0)

        choice = _call_with_supported_kwargs(
            self._prompt_colab_recovery_choice,
            stage=stage,
            reason=reason,
            failed_chunk=failed_chunk,
            total_chunks=total_chunks,
            completed_chunks=saved_n,
        )
        if self._destroyed:
            return

        if choice == "switch_fish":
            self._paused_checkpoint_save_path = None
            self._paused_checkpoint_info = None
            fish_label = (
                self._engine_code_to_label.get("fish")
                or self._engine_code_to_label.get("fish_api")
                or ENGINE_PREFERENCE_CHOICES[-1][1]
            )
            self.engine_pref_var.set(fish_label)
            self._refresh_engine_pill()
            self._refresh_resume_state()
            self._log_app("[보이스 낭독 스튜디오] 사용자 선택: Fish S3 Free로 전환하여 처음부터 깨끗하게 생성합니다.")
            self.start_synthesis_to_path(save_path, reset_checkpoint=True)
            return

        if choice == "reconnect_retry":
            if saved_n > 0 and total_chunks > 0:
                next_n = min(total_chunks, saved_n + 1)
                self.lbl_progress_status.configure(
                    text=(
                        f"🚀 Colab 재연결 중... ({saved_n}/{total_chunks} 구간 임시 저장됨 — "
                        f"연결되면 {next_n}번째 구간부터 이어서 생성합니다)"
                    ),
                    fg="#D97706",
                )
                self._log_app(
                    f"[보이스 낭독 스튜디오] 사용자 선택: Colab 재연결 후 이어서 생성 ({saved_n}/{total_chunks} 저장됨)"
                )
            else:
                self.lbl_progress_status.configure(
                    text="🚀 Colab 연결을 진행 중입니다. 연결이 완료되면 자동으로 다시 생성합니다...",
                    fg="#D97706",
                )
                self._log_app("[보이스 낭독 스튜디오] 사용자 선택: Colab 연결 후 재시도")

            def _after_reconnect(ok: bool, msg: str) -> None:
                if self._destroyed:
                    return
                if ok:
                    self.start_synthesis_to_path(save_path)
                else:
                    detail = f" ({msg})" if msg else ""
                    if saved_n > 0 and total_chunks > 0:
                        self._paused_checkpoint_save_path = Path(save_path)
                        self._refresh_resume_state()
                        self.lbl_progress_status.configure(
                            text=(
                                f"💾 {saved_n}/{total_chunks} 구간까지 임시 저장됨 — "
                                f"코랩 재연결 후 이어서 생성 가능{detail}"
                            ),
                            fg="#B45309",
                        )
                    else:
                        self.lbl_progress_status.configure(
                            text=f"⚠️ Colab 연결이 완료되지 않았습니다{detail}. 연결 후 다시 시도해 주세요.",
                            fg="#DC2626",
                        )

            self._launch_colab_connector(on_connected=_after_reconnect)
            return

        if saved_n > 0 and total_chunks > 0:
            self._paused_checkpoint_save_path = Path(save_path)
            self._refresh_resume_state()
            self.lbl_progress_status.configure(
                text=f"💾 {saved_n}/{total_chunks} 구간까지 임시 저장됨 — 코랩 재연결 후 이어서 생성 가능 ({reason})",
                fg="#B45309",
            )
            self._log_app(
                f"[보이스 낭독 스튜디오] Colab 연결 끊김으로 일시 중단 "
                f"({saved_n}/{total_chunks} 구간 임시 저장 유지): {reason}"
            )
        else:
            self.lbl_progress_status.configure(
                text=f"⏹️ Colab 연결 끊김으로 음성 생성을 중단했습니다. ({reason})",
                fg="#B45309",
            )
            self._log_app(f"[보이스 낭독 스튜디오] Colab 연결 끊김으로 생성 중단: {reason}")

    def _on_generate_clicked(self) -> None:
        if self._is_generating or self._is_adapting or self._is_verifying or self._is_batch_running:
            return
        text = self._get_current_text()
        if not text:
            messagebox.showwarning("텍스트 필요", "먼저 파일을 불러오거나 읽을 텍스트를 입력해 주세요.", parent=self)
            return
        if _spoken_length(text) == 0:
            messagebox.showwarning(
                "읽을 문장 필요",
                "연기 태그([웃으며] 등) 외에 실제로 읽을 텍스트가 비어 있습니다.",
                parent=self,
            )
            return

        if not self._confirm_engine_before_interactive_run(action_label="녹음"):
            return

        script_mode = self.get_script_mode()
        engine_pref = self._get_selected_engine_pref()
        wants_drama3 = engine_pref == "colab_drama3" and self._has_drama3
        out_fmt = self.output_format_var.get().strip().lower()

        active_item = self.get_active_batch_item()
        src_hint = (
            (active_item.source_filename or active_item.title or self._source_filename)
            if active_item is not None
            else self._source_filename
        )

        if script_mode == "multi":
            ok_mc, err_title, err_msg, parsed = self._validate_multichar_ready()
            if not ok_mc:
                messagebox.showwarning(err_title, err_msg, parent=self)
                return
            spk_map = dict(getattr(parsed, "speaker_to_char_id", {}) or {})
            used_chars = [
                self._char_id_to_char[cid]
                for cid in spk_map.values()
                if cid and cid in self._char_id_to_char
            ]
            default_name = build_multicharacter_default_output_filename(
                used_chars, src_hint, out_fmt
            )
        else:
            char_data = self.get_selected_character()
            if not char_data:
                messagebox.showwarning("캐릭터 필요", "낭독할 캐릭터를 선택해 주세요.", parent=self)
                return
            default_name = build_default_output_filename(char_data, src_hint, out_fmt)

        if wants_drama3:
            use_native_ms = script_mode == "multi" and self._is_drama3_native_multispeaker_supported()
            if use_native_ms:
                req_attr = "synthesize_drama3_multispk_scene_pcm"
                req_fn = getattr(self.app, req_attr, None)
            else:
                req_attr = "synthesize_drama3_chunk_pcm"
                req_fn = getattr(self.app, "synthesize_drama3_chunk_pcm", None) or getattr(
                    self.app, "synthesize_colab_drama3_studio_chunk", None
                )
            if not callable(req_fn):
                messagebox.showerror(
                    "Drama 3 엔진 준비 안 됨",
                    f"현재 앱 인스턴스에 Drama 3 합성 인터페이스({req_attr})가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return
        else:
            synth_method = getattr(self.app, "synthesize_text_chunk_pcm", None)
            if not callable(synth_method):
                messagebox.showerror(
                    "엔진 준비 안 됨",
                    "현재 앱 인스턴스에 음성 합성 인터페이스(synthesize_text_chunk_pcm)가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return

        # If a valid paused checkpoint matches the current script/voice/settings, resume directly to its target path
        paused_info = self._refresh_resume_state()
        if paused_info is not None and self._paused_checkpoint_save_path is not None:
            self.start_synthesis_to_path(self._paused_checkpoint_save_path)
            return

        if out_fmt == "mp3":
            filetypes = [("MP3 오디오 파일", "*.mp3"), ("WAV 오디오 파일", "*.wav")]
            default_ext = ".mp3"
        else:
            filetypes = [("WAV 스튜디오 원음", "*.wav"), ("MP3 오디오 파일", "*.mp3")]
            default_ext = ".wav"

        save_path = filedialog.asksaveasfilename(
            parent=self,
            title="녹음 파일 저장 위치 선택",
            initialfile=default_name,
            defaultextension=default_ext,
            filetypes=filetypes,
        )
        if not save_path:
            return

        self.start_synthesis_to_path(save_path)

    def start_synthesis_to_path(
        self,
        save_path: str | Path,
        *,
        reset_checkpoint: bool = False,
    ) -> bool:
        """
        Start or seamlessly resume background synthesis into `save_path`
        (supporting 1-person & multi-character modes across Drama 3, S2-Pro, and Fish Audio,
        with per-segment disk checkpointing, strict no-silent-fallback for Drama 3, and optional
        post-completion Drama 3 GPU immediate return).
        """
        if self._is_generating or self._is_adapting or self._is_verifying or self._is_batch_running:
            return False

        active_item_id = self._active_batch_item_id

        script_mode = self.get_script_mode()
        if script_mode == "multi":
            ok_mc, err_title, err_msg, _parsed = self._validate_multichar_ready()
            if not ok_mc:
                messagebox.showwarning(err_title, err_msg, parent=self)
                return False

        spec = self._build_current_job_spec(save_path)
        if spec is None:
            return False

        wants_drama3: bool = bool(spec.get("wants_drama3", False))
        wants_colab: bool = bool(spec.get("wants_colab", False))
        drama3_native_multispk: bool = bool(spec.get("drama3_native_multispk", False))

        drama3_single_fn = getattr(self.app, "synthesize_drama3_chunk_pcm", None) or getattr(
            self.app, "synthesize_colab_drama3_studio_chunk", None
        )
        drama3_multi_fn = getattr(self.app, "synthesize_drama3_multispk_scene_pcm", None)
        synth_method = getattr(self.app, "synthesize_text_chunk_pcm", None)

        if wants_drama3:
            if script_mode == "multi" and drama3_native_multispk:
                if not callable(drama3_multi_fn):
                    return False
            else:
                if not callable(drama3_single_fn):
                    return False
        else:
            if not callable(synth_method):
                return False

        chunks = spec["chunks"]
        chunk_pauses_sec: list[float] | None = spec.get("chunk_pauses_sec")
        dest_path: Path = spec["dest_path"]
        chosen_fmt: str = spec["chosen_fmt"]
        reply_lang: str = spec["reply_lang"]
        reading_style: str = spec["reading_style"]
        engine_pref: str = spec["engine_pref"]
        persona_variant: str = spec["persona_variant"]
        speed_val: float = spec["speed_val"]
        sent_pause: float = spec["sent_pause"]
        para_pause: float = spec["para_pause"]
        char_snapshot: dict[str, Any] | None = spec.get("char_snapshot")
        scene_speaker_chars: list[list[dict[str, Any]]] = list(spec.get("scene_speaker_chars") or [])
        turn_chunks: list[dict[str, Any]] = list(spec.get("turn_chunks") or [])
        job_metadata: dict[str, Any] = spec["job_metadata"]

        self._stop_preview_playback()
        self._cancel_event.clear()

        existing_ckpt = None if reset_checkpoint else self._inspect_checkpoint_for_spec(spec)
        existing_completed = int(existing_ckpt["completed_chunks"]) if isinstance(existing_ckpt, dict) else 0
        should_preflight_s2pro = wants_colab and self._supports_live_colab_probe()
        should_preflight_drama3 = wants_drama3
        unit_label = (
            "장면"
            if (script_mode == "multi" and wants_drama3 and drama3_native_multispk)
            else ("대사" if script_mode == "multi" else "문장")
        )

        engine_display = self._get_effective_engine_display_name(engine_pref)
        if hasattr(self, "_ensure_footer_progress_bar_visible"):
            self._ensure_footer_progress_bar_visible()
        if getattr(self, "_progress_status_tooltip", None) is not None:
            self._progress_status_tooltip.set_text("")
        if existing_completed > 0:
            self.progress_var.set(round((existing_completed / float(len(chunks))) * 100.0, 1))
            next_idx = (
                int(existing_ckpt.get("next_chunk") or min(len(chunks), existing_completed + 1))
                if existing_ckpt
                else (existing_completed + 1)
            )
            if should_preflight_drama3:
                init_status = f"🔍 Drama 3 연결 확인 중... ({existing_completed}/{len(chunks)} 구간 저장됨 · {next_idx}번째부터 이어서 생성)"
            elif should_preflight_s2pro:
                init_status = f"🔍 Colab 연결 확인 중... ({existing_completed}/{len(chunks)} 구간 저장됨 · {next_idx}번째부터 이어서 생성)"
            else:
                init_status = f"💾 {existing_completed}/{len(chunks)} 구간 임시 저장 복원 · {next_idx}번째 구간부터 이어서 생성 준비 중... ({engine_display})"
            self.lbl_progress_status.configure(
                text=init_status,
                fg=("#D97706" if (should_preflight_s2pro or should_preflight_drama3) else "#0F766E"),
            )
        else:
            self.progress_var.set(0.0)
            if should_preflight_drama3:
                init_status = "🔍 Colab Drama 3 서버 연결 상태 확인 중..."
            elif should_preflight_s2pro:
                init_status = "🔍 Colab 서버 연결 상태 확인 중..."
            else:
                init_status = f"0 / {len(chunks)} {unit_label} 준비 중... ({engine_display})"
            self.lbl_progress_status.configure(
                text=init_status,
                fg=("#D97706" if (should_preflight_s2pro or should_preflight_drama3) else "#0F766E"),
            )
        self._set_controls_generating(True)

        cancel_ev = self._cancel_event
        if wants_drama3:
            silent_reconnect_fn = self._build_silent_drama3_reconnect_hook(cancel_ev)
            drama3_timeout_wait_fn = self._build_drama3_timeout_wait_hook(cancel_ev)
        elif wants_colab:
            silent_reconnect_fn = self._build_silent_colab_reconnect_hook(cancel_ev)
            drama3_timeout_wait_fn = None
        else:
            silent_reconnect_fn = None
            drama3_timeout_wait_fn = None
        ckpt_dir_override = self._checkpoint_dir_override

        def _synth_indexed(idx: int, chunk_text: str) -> tuple[np.ndarray, int, str]:
            if wants_drama3:
                if script_mode == "multi" and drama3_native_multispk:
                    assert callable(drama3_multi_fn)
                    spks = scene_speaker_chars[idx]
                    raw_res = _call_with_supported_kwargs(
                        drama3_multi_fn,
                        chunk_text,
                        speaker_chars=spks,
                        reply_lang=reply_lang,
                        reading_style=reading_style,
                        cancel_event=cancel_ev,
                    )
                else:
                    assert callable(drama3_single_fn)
                    active_char = turn_chunks[idx]["char_data"] if script_mode == "multi" else char_snapshot
                    raw_res = _call_with_supported_kwargs(
                        drama3_single_fn,
                        chunk_text,
                        char_data=active_char,
                        reply_lang=reply_lang,
                        reading_style=reading_style,
                        cancel_event=cancel_ev,
                    )
                return _coerce_synth_result_to_f32(raw_res, default_sr=DEFAULT_SAMPLE_RATE, default_engine="Colab Drama 3")

            assert callable(synth_method)
            active_char = turn_chunks[idx]["char_data"] if script_mode == "multi" else char_snapshot
            synth_kwargs: dict[str, Any] = {
                "char_data": active_char,
                "reply_lang": reply_lang,
                "reading_style": reading_style,
                "speed": speed_val,
                "engine_preference": engine_pref,
                "cancel_event": cancel_ev,
                "persona_variant": persona_variant,
            }
            if wants_colab:
                # Zero silent engine mixing: surface Colab failure immediately for reconnect/recovery
                synth_kwargs["allow_colab_fallback"] = False
            raw_res = _call_with_supported_kwargs(synth_method, chunk_text, **synth_kwargs)
            return _coerce_synth_result_to_f32(raw_res, default_sr=DEFAULT_SAMPLE_RATE)

        def _synth_fallback_compat(chunk_text: str) -> tuple[np.ndarray, int, str]:
            return _synth_indexed(0, chunk_text)

        def _on_progress(info: dict[str, Any]) -> None:
            def _apply() -> None:
                if self._destroyed:
                    return
                stage = str(info.get("stage") or "synthesizing")
                pct = float(info.get("percent") or 0.0)
                cur = int(info.get("current") or 0)
                tot = int(info.get("total") or len(chunks))
                eta = info.get("eta_sec")
                detail = str(info.get("detail") or "")
                self.progress_var.set(max(0.0, min(100.0, pct)))

                if stage == "finalizing":
                    self.lbl_progress_status.configure(text="💾 구간 병합 및 오디오 파일 마무리 중...", fg="#0F766E")
                elif stage == "resumed":
                    self.lbl_progress_status.configure(
                        text=f"💾 {detail}" if detail else f"💾 이전 임시 저장에서 이어서 생성 중 ({cur}/{tot})...",
                        fg="#0F766E",
                    )
                elif stage == "reconnecting":
                    self.lbl_progress_status.configure(
                        text=f"🔄 {detail}" if detail else f"🔄 서버 자동 재연결 시도 중 ({cur}/{tot})...",
                        fg="#D97706",
                    )
                elif stage == "reconnected":
                    self.lbl_progress_status.configure(
                        text=f"✅ {detail}" if detail else f"✅ 자동 재연결 완료 · {cur}/{tot} {unit_label}부터 이어서 생성 중",
                        fg="#0F766E",
                    )
                elif stage == "timeout_waiting":
                    self.lbl_progress_status.configure(
                        text=detail or f"⏱️ Drama 3 응답 지연 — 서버 상태 확인 후 재시도 중... ({cur}/{tot})",
                        fg="#D97706",
                    )
                elif stage == "retrying":
                    self.lbl_progress_status.configure(
                        text=f"{cur} / {tot} {unit_label} · {detail}",
                        fg="#D97706",
                    )
                elif stage == "synthesizing":
                    eta_str = (
                        f" · 예상 남은 시간 {format_duration_korean(float(eta))}"
                        if eta is not None and float(eta) >= 1.0
                        else ""
                    )
                    self.lbl_progress_status.configure(
                        text=f"{cur} / {tot} {unit_label} 생성 중{eta_str}",
                        fg="#0F766E",
                    )

            self._enqueue_ui(_apply)

        def _worker() -> None:
            try:
                # 1a. Strict pre-flight check for Drama 3 (NEVER falls back to S2-Pro or Fish Audio!)
                if should_preflight_drama3:
                    if cancel_ev.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                    d3_status = self._fetch_drama3_live_status(force_refresh=True)
                    self.notify_drama3_status_changed(d3_status)
                    if cancel_ev.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                    if d3_status.get("state") != "connected":
                        reason = format_colab_error_reason_korean(
                            d3_status.get("message")
                            or (
                                "Colab Drama 3 서버가 아직 연결되어 있지 않습니다."
                                if d3_status.get("state") == "unconfigured"
                                else "Colab Drama 3 서버가 오프라인이거나 터널이 만료되었습니다."
                            )
                        )
                        self._enqueue_ui(
                            lambda r=reason, sc=existing_completed: self._handle_drama3_disconnect_alert(
                                stage="preflight",
                                reason=r,
                                save_path=dest_path,
                                failed_chunk=0,
                                total_chunks=len(chunks),
                                completed_chunks=sc,
                            )
                        )
                        return

                # 1b. Asynchronous pre-flight Colab S2-Pro health check (with 1-shot silent reconnect before modal)
                if should_preflight_s2pro:
                    if cancel_ev.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                    live_status = self._fetch_colab_live_status(force_check=True)
                    self.notify_colab_status_changed(live_status)
                    if cancel_ev.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                    if (
                        live_status.get("state") == "offline"
                        and str(live_status.get("error_kind") or "").strip().lower() not in ("auth", "unconfigured", "config")
                        and callable(silent_reconnect_fn)
                    ):
                        _on_progress(
                            {
                                "stage": "reconnecting",
                                "completed": existing_completed,
                                "current": min(len(chunks), existing_completed + 1),
                                "total": len(chunks),
                                "percent": round((existing_completed / float(len(chunks))) * 100.0, 1),
                                "detail": "Colab 서버 자동 재연결 확인 중...",
                            }
                        )
                        try:
                            rc_ok, _rc_msg = silent_reconnect_fn(
                                timeout_sec=min(15.0, DEFAULT_RECONNECT_TIMEOUT_SEC),
                                cancel_event=cancel_ev,
                                allow_interactive_launcher=False,
                            )
                        except Exception:
                            rc_ok = False
                        if cancel_ev.is_set():
                            raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                        if rc_ok:
                            live_status = self._fetch_colab_live_status(force_check=True)
                            self.notify_colab_status_changed(live_status)

                    if live_status.get("state") != "connected":
                        reason = format_colab_error_reason_korean(
                            live_status.get("message")
                            or (
                                "Colab S2-Pro 서버 주소가 설정되어 있지 않습니다."
                                if live_status.get("state") == "unconfigured"
                                else "Colab 서버가 꺼져 있거나 터널이 만료되었습니다."
                            )
                        )
                        self._enqueue_ui(
                            lambda r=reason, sc=existing_completed: self._handle_colab_disconnect_recovery(
                                stage="preflight",
                                reason=r,
                                save_path=dest_path,
                                failed_chunk=0,
                                total_chunks=len(chunks),
                                completed_chunks=sc,
                            )
                        )
                        return

                # 2. Checkpointed synthesis with bounded silent auto-reconnect & resume
                summary = synthesize_document_to_audio(
                    chunks,
                    _synth_fallback_compat,
                    dest_path,
                    sentence_pause_sec=sent_pause,
                    paragraph_pause_sec=para_pause,
                    target_sr=DEFAULT_SAMPLE_RATE,
                    output_format=chosen_fmt,
                    progress_cb=_on_progress,
                    cancel_event=cancel_ev,
                    checkpoint_dir=ckpt_dir_override,
                    checkpoint_enabled=True,
                    job_metadata=job_metadata,
                    reset_checkpoint=reset_checkpoint,
                    preserve_checkpoint_on_cancel=True,
                    reconnect_fn=silent_reconnect_fn,
                    synthesize_indexed_fn=_synth_indexed,
                    chunk_pauses_sec=chunk_pauses_sec,
                    timeout_wait_fn=drama3_timeout_wait_fn,
                )

                # 3. Optional post-completion Drama 3 GPU immediate return (ONLY on clean Drama 3 completion!)
                gpu_return_note = ""
                if wants_drama3 and self._has_drama3 and self._drama3_auto_return_flag:
                    shutdown_fn = getattr(self.app, "shutdown_colab_drama3", None)
                    if callable(shutdown_fn):
                        try:
                            sd_res = _call_with_supported_kwargs(shutdown_fn, unassign=True)
                            sd_ok = (
                                bool(sd_res.get("ok", sd_res.get("status") != "error"))
                                if isinstance(sd_res, dict)
                                else bool(sd_res)
                            )
                            if sd_ok:
                                gpu_return_note = "Drama 3 GPU 즉시 반납 완료"
                                self.notify_drama3_status_changed(
                                    {
                                        "state": "offline",
                                        "configured": True,
                                        "online": False,
                                        "session_preserved": False,
                                        "has_live_gpu": False,
                                        "message": "완료 후 GPU 반납됨",
                                    }
                                )
                            else:
                                gpu_return_note = "Drama 3 GPU 반납 요청 응답 없음"
                        except Exception as sd_exc:
                            gpu_return_note = f"Drama 3 GPU 반납 오류({_redact_text(sd_exc)})"

                def _on_success() -> None:
                    if self._destroyed:
                        return
                    out_file = Path(str(summary["output_path"]))
                    self._last_output_path = out_file
                    self._paused_checkpoint_save_path = None
                    self._paused_checkpoint_info = None
                    if active_item_id:
                        it = self._find_batch_item(active_item_id)
                        if it is not None:
                            it.output_path = str(out_file)
                            it.paused_checkpoint_save_path = ""
                            it.status = "done"
                            it.status_detail = out_file.name
                            self._refresh_batch_tree_row(it)
                            self._refresh_batch_summary_and_banner()
                    self._refresh_resume_state()
                    self.progress_var.set(100.0)
                    dur_s = format_duration_korean(float(summary.get("duration_sec") or 0.0))
                    sz_s = format_filesize(int(summary.get("size_bytes") or 0))
                    eng_s = str(summary.get("engine_used") or "TTS")
                    fmt_u = str(summary.get("format") or "wav").upper()
                    notice = str(summary.get("notice") or "")
                    resumed_n = int(summary.get("resumed_chunks") or 0)
                    rc_n = int(summary.get("reconnect_recoveries") or 0)
                    extra_notes: list[str] = []
                    if resumed_n > 0:
                        extra_notes.append(f"이전 {resumed_n}구간 이어서 완료")
                    if rc_n > 0:
                        extra_notes.append(f"자동 재연결 {rc_n}회 복구")
                    if gpu_return_note:
                        extra_notes.append(gpu_return_note)
                    extra_suffix = f" · {', '.join(extra_notes)}" if extra_notes else ""
                    status_msg = f"✅ 저장 완료! {out_file.name} ({fmt_u} · {dur_s} · {sz_s} · {eng_s}{extra_suffix})"
                    if notice:
                        status_msg += f" — {notice}"
                    self.lbl_progress_status.configure(text=status_msg, fg="#15803D")
                    self._set_controls_generating(False)
                    self._log_app(f"[보이스 낭독 스튜디오] {status_msg}")

                self._enqueue_ui(_on_success)
            except SynthesisCancelledError:
                saved_after = inspect_reading_checkpoint(
                    chunks,
                    dest_path,
                    target_sr=DEFAULT_SAMPLE_RATE,
                    sentence_pause_sec=sent_pause,
                    paragraph_pause_sec=para_pause,
                    output_format=chosen_fmt,
                    job_metadata=job_metadata,
                    checkpoint_dir=ckpt_dir_override,
                    chunk_pauses_sec=chunk_pauses_sec,
                )
                saved_cnt = int(saved_after["completed_chunks"]) if isinstance(saved_after, dict) else 0

                def _on_cancelled() -> None:
                    if self._destroyed:
                        return
                    if saved_cnt > 0:
                        self._paused_checkpoint_save_path = dest_path
                        self._refresh_resume_state()
                        self.progress_var.set(round((saved_cnt / float(len(chunks))) * 100.0, 1))
                        self.lbl_progress_status.configure(
                            text=(
                                f"⏹️ 음성 생성이 중지되었습니다. "
                                f"💾 {saved_cnt}/{len(chunks)} 구간까지 임시 저장됨 — 다시 실행하면 이어서 생성됩니다."
                            ),
                            fg="#B45309",
                        )
                    else:
                        self.progress_var.set(0.0)
                        self.lbl_progress_status.configure(
                            text="⏹️ 음성 생성이 중지되었습니다. 임시 파일이 깔끔하게 정리되었습니다.",
                            fg="#B45309",
                        )
                    self._set_controls_generating(False)

                self._enqueue_ui(_on_cancelled)
            except ColabConnectionAbortedError as exc:
                reason = exc.reason or format_colab_error_reason_korean(exc)

                if wants_drama3:
                    is_timeout_abort = (
                        str(getattr(exc, "error_kind", "") or "").strip().lower() == "timeout"
                        or is_colab_timeout_error(exc.original_error)
                    )
                    if is_timeout_abort:
                        # Server may still be online after a response timeout; re-probe cleanly instead of
                        # blindly flipping the green Drama 3 pill to red offline!
                        if not cancel_ev.is_set():
                            try:
                                refreshed_d3 = self._fetch_drama3_live_status(force_refresh=True)
                                self.notify_drama3_status_changed(refreshed_d3)
                            except Exception:
                                pass
                    else:
                        # Update ONLY Drama 3 pill & NEVER fall back to S2-Pro or Fish Audio
                        d3_off = dict(self._drama3_live_status)
                        last_rc = getattr(self, "_last_drama3_reconnect_status", None)
                        if isinstance(last_rc, dict) and not last_rc.get("online"):
                            d3_off.update(last_rc)
                        elif not d3_off.get("session_preserved"):
                            try:
                                cached_d3 = self._fetch_drama3_live_status(force_refresh=False)
                                if cached_d3.get("session_preserved"):
                                    d3_off.update(self._extract_preserved_drama3_fields(cached_d3))
                            except Exception:
                                pass
                        d3_off["state"] = "offline"
                        d3_off["online"] = False
                        d3_off["message"] = reason
                        self.notify_drama3_status_changed(d3_off)
                    self._enqueue_ui(
                        lambda r=reason, fc=exc.chunk_index, tc=exc.total_chunks, cc=exc.completed_chunks, ito=is_timeout_abort: (
                            self._handle_drama3_disconnect_alert(
                                stage="midrun",
                                reason=r,
                                save_path=dest_path,
                                failed_chunk=fc,
                                total_chunks=tc,
                                completed_chunks=cc,
                                is_timeout=ito,
                            )
                        )
                    )
                    return

                # Immediately update S2-Pro pill to red offline state
                offline_snap = dict(self._colab_live_status)
                offline_snap["state"] = "offline"
                offline_snap["message"] = reason
                self.notify_colab_status_changed(offline_snap)

                if wants_colab:
                    self._enqueue_ui(
                        lambda r=reason, fc=exc.chunk_index, tc=exc.total_chunks, cc=exc.completed_chunks: (
                            self._handle_colab_disconnect_recovery(
                                stage="midrun",
                                reason=r,
                                save_path=dest_path,
                                failed_chunk=fc,
                                total_chunks=tc,
                                completed_chunks=cc,
                            )
                        )
                    )
                else:
                    safe_err = _redact_text(exc)

                    def _on_non_colab_fatal() -> None:
                        if self._destroyed:
                            return
                        if exc.completed_chunks > 0:
                            self._paused_checkpoint_save_path = dest_path
                            self._refresh_resume_state()
                        elif hasattr(self, "_reset_footer_progress_bar"):
                            self._reset_footer_progress_bar(hide=True)
                        self.lbl_progress_status.configure(text=f"❌ 생성 실패: {safe_err}", fg="#DC2626")
                        self._set_controls_generating(False)
                        self._log_app(f"[보이스 낭독 스튜디오 오류] {safe_err}")

                    self._enqueue_ui(_on_non_colab_fatal)
            except Exception as exc:
                safe_err = _redact_text(exc)
                saved_after = inspect_reading_checkpoint(
                    chunks,
                    dest_path,
                    target_sr=DEFAULT_SAMPLE_RATE,
                    sentence_pause_sec=sent_pause,
                    paragraph_pause_sec=para_pause,
                    output_format=chosen_fmt,
                    job_metadata=job_metadata,
                    checkpoint_dir=ckpt_dir_override,
                    chunk_pauses_sec=chunk_pauses_sec,
                )
                saved_cnt = int(saved_after["completed_chunks"]) if isinstance(saved_after, dict) else 0

                def _on_error() -> None:
                    if self._destroyed:
                        return
                    if saved_cnt > 0:
                        self._paused_checkpoint_save_path = dest_path
                        self._refresh_resume_state()
                        self.lbl_progress_status.configure(
                            text=f"❌ 생성 실패 ({saved_cnt}/{len(chunks)} 구간 임시 저장됨): {safe_err}",
                            fg="#DC2626",
                        )
                    else:
                        if hasattr(self, "_reset_footer_progress_bar"):
                            self._reset_footer_progress_bar(hide=True)
                        self.lbl_progress_status.configure(
                            text=f"❌ 생성 실패: {safe_err}",
                            fg="#DC2626",
                        )
                    self._set_controls_generating(False)
                    self._log_app(f"[보이스 낭독 스튜디오 오류] {safe_err}")

                self._enqueue_ui(_on_error)

        self._worker_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioWorker",
            daemon=True,
        )
        self._worker_thread.start()
        return True

    def _on_cancel_clicked(self) -> None:
        if self._is_batch_running:
            self.stop_batch_operation()
            return
        if not self._is_generating:
            return
        self._cancel_event.set()
        try:
            self.btn_cancel.configure(state="disabled")
            self.lbl_progress_status.configure(text="⏹️ 중지 요청 중... 잠시만 기다려 주세요.", fg="#B45309")
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Multi-Script Batch Queue Management & Workers
    # -----------------------------------------------------------------------

    def _find_batch_item(self, item_id: str | None) -> BatchScriptItem | None:
        if not item_id:
            return None
        for it in self._batch_items:
            if it.item_id == item_id:
                return it
        return None

    def get_batch_items(self) -> list[BatchScriptItem]:
        """Flush active UI edits and return the ordered list of batch script items."""
        if not self._loading_batch_item and not self._is_batch_running:
            self._save_ui_to_active_batch_item()
        return list(self._batch_items)

    def get_active_batch_item(self) -> BatchScriptItem | None:
        return self._find_batch_item(self._active_batch_item_id)

    def _next_batch_item_id(self) -> str:
        self._batch_item_seq += 1
        return f"batch_item_{self._batch_item_seq}"

    def _create_batch_item_from_current_defaults(
        self,
        *,
        title: str,
        source_path: str = "",
        source_filename: str = "",
        text: str = "",
        original_text_backup: str | None = None,
        adapt_enabled: bool = True,
        is_adapted: bool = False,
        is_verified: bool = False,
        pre_verify_text_backup: str | None = None,
        last_verify_summary: str = "",
    ) -> BatchScriptItem:
        cur_char = self.get_selected_character()
        char_id = str(cur_char.get("id") or "") if isinstance(cur_char, dict) else ""
        model_code = self._gemini_model_label_to_code.get(
            self.gemini_model_var.get(), self._default_gemini_model_code
        )
        thinking_code = self._thinking_label_to_code.get(
            self.thinking_level_var.get(), self._default_thinking_level_code
        )
        lang_code = self._lang_label_to_code.get(self.language_var.get(), "ko")
        style_code = self._style_label_to_code.get(self.style_var.get(), "auto")
        apply_traits = (
            bool(self.apply_trait_weights_var.get())
            if hasattr(self, "apply_trait_weights_var")
            else bool(getattr(self, "_apply_trait_weights_flag", True))
        )
        init_status = "verified" if is_verified else ("adapted" if is_adapted else "pending")
        init_detail = "검증 완료" if is_verified else ("각색 완료" if is_adapted else "")
        return BatchScriptItem(
            item_id=self._next_batch_item_id(),
            title=str(title or source_filename or "직접 입력 대본"),
            source_path=str(source_path or ""),
            source_filename=str(source_filename or ""),
            text=str(text or ""),
            original_text_backup=original_text_backup,
            adapt_enabled=bool(adapt_enabled),
            is_adapted=bool(is_adapted),
            is_verified=bool(is_verified),
            pre_verify_text_backup=pre_verify_text_backup,
            last_verify_summary=str(last_verify_summary or ""),
            gemini_model_code=model_code,
            thinking_level_code=thinking_code,
            persona_variant_code=self.get_selected_persona_variant(),
            info_retention_code=self.get_selected_info_retention(),
            dialogue_style_code=self.get_selected_dialogue_style(),
            explanation_depth_code=self.get_selected_explanation_depth(),
            custom_instruction=self.get_custom_instruction(),
            apply_trait_weights=apply_traits,
            script_mode=self.get_script_mode(),
            char_id=char_id,
            cast_ids=list(self._selected_cast_ids),
            speaker_mapping_overrides=dict(self._speaker_mapping_overrides),
            speaker_explicit_unmapped=set(getattr(self, "_speaker_explicit_unmapped", set())),
            language_code=lang_code,
            reading_style_code=style_code,
            speed=float(self.speed_var.get()),
            sentence_pause_sec=float(self.sentence_pause_var.get()),
            paragraph_pause_sec=float(self.paragraph_pause_var.get()),
            status=init_status,
            status_detail=init_detail,
        )

    def _save_ui_to_active_batch_item(self) -> BatchScriptItem | None:
        """Persist current UI widgets/vars into the currently selected BatchScriptItem."""
        if self._loading_batch_item or self._destroyed:
            return None
        item = self.get_active_batch_item()
        if item is None:
            return None
        # Never overwrite an item that is actively being modified by a background adapt/verify worker
        if self._is_item_running_llm(item.item_id):
            return item

        prev_sig = (
            item.text,
            item.adapt_enabled,
            item.gemini_model_code,
            item.thinking_level_code,
            item.persona_variant_code,
            item.info_retention_code,
            item.dialogue_style_code,
            str(getattr(item, "explanation_depth_code", self._default_explanation_depth_code)),
            item.custom_instruction,
            bool(getattr(item, "apply_trait_weights", True)),
            item.script_mode,
            item.char_id,
            tuple(item.cast_ids),
            item.language_code,
        )

        cur_text = self._get_current_text()
        reconcile_fn = getattr(self, "_reconcile_editor_text_change", None)
        reconciled_edit = bool(reconcile_fn(cur_text, item)) if callable(reconcile_fn) else False

        item.text = cur_text
        item.original_text_backup = self._original_text_backup
        item.pre_verify_text_backup = self._pre_verify_text_backup
        if self._last_verify_result is not None:
            item.last_verify_summary = str(getattr(self._last_verify_result, "summary", "") or item.last_verify_summary)
        if self._source_filename:
            item.source_filename = self._source_filename
        if getattr(self, "_source_path", ""):
            item.source_path = self._source_path

        item.adapt_enabled = bool(self.batch_item_adapt_enabled_var.get())
        item.gemini_model_code = self._gemini_model_label_to_code.get(
            self.gemini_model_var.get(), self._default_gemini_model_code
        )
        item.thinking_level_code = self._thinking_label_to_code.get(
            self.thinking_level_var.get(), self._default_thinking_level_code
        )
        item.persona_variant_code = self.get_selected_persona_variant()
        item.info_retention_code = self.get_selected_info_retention()
        item.dialogue_style_code = self.get_selected_dialogue_style()
        item.explanation_depth_code = self.get_selected_explanation_depth()
        item.custom_instruction = self.get_custom_instruction()
        if hasattr(self, "apply_trait_weights_var"):
            item.apply_trait_weights = bool(self.apply_trait_weights_var.get())
        else:
            item.apply_trait_weights = bool(getattr(self, "_apply_trait_weights_flag", True))

        item.script_mode = self.get_script_mode()
        cur_char = self.get_selected_character()
        if isinstance(cur_char, dict) and cur_char.get("id"):
            item.char_id = str(cur_char.get("id") or "")
        item.cast_ids = list(self._selected_cast_ids)
        item.speaker_mapping_overrides = dict(self._speaker_mapping_overrides)
        item.speaker_explicit_unmapped = set(getattr(self, "_speaker_explicit_unmapped", set()))

        item.language_code = self._lang_label_to_code.get(self.language_var.get(), "ko")
        item.reading_style_code = self._style_label_to_code.get(self.style_var.get(), "auto")
        try:
            item.speed = max(0.85, min(1.15, float(self.speed_var.get())))
            item.sentence_pause_sec = max(0.20, min(0.80, float(self.sentence_pause_var.get())))
            item.paragraph_pause_sec = max(0.50, min(1.20, float(self.paragraph_pause_var.get())))
        except Exception:
            pass
        item.paused_checkpoint_save_path = (
            str(self._paused_checkpoint_save_path)
            if self._paused_checkpoint_save_path is not None
            else ""
        )

        new_sig = (
            item.text,
            item.adapt_enabled,
            item.gemini_model_code,
            item.thinking_level_code,
            item.persona_variant_code,
            item.info_retention_code,
            item.dialogue_style_code,
            str(getattr(item, "explanation_depth_code", self._default_explanation_depth_code)),
            item.custom_instruction,
            bool(getattr(item, "apply_trait_weights", True)),
            item.script_mode,
            item.char_id,
            tuple(item.cast_ids),
            item.language_code,
        )
        if (not reconciled_edit) and new_sig != prev_sig:
            item.revision += 1
        if reconciled_edit:
            self._refresh_batch_tree_row(item)
        return item

    def _load_batch_item_to_ui(self, item: BatchScriptItem) -> None:
        """Populate editor, character/cast, adaptation & reading widgets from `item`."""
        if self._destroyed:
            return
        if self._stats_after_id is not None:
            try:
                self.after_cancel(self._stats_after_id)
            except Exception:
                pass
            self._stats_after_id = None
        self._loading_batch_item = True
        try:
            self._source_filename = item.source_filename
            self._source_path = item.source_path
            self._original_text_backup = item.original_text_backup
            self._pre_verify_text_backup = item.pre_verify_text_backup
            self._last_verify_result = self._batch_verify_results.get(item.item_id)
            self._last_editor_text_snapshot = str(item.text or "").strip()
            self._last_adapted_text_ref = str(item.text or "").strip() if item.is_adapted else ""

            # Restore text box safely even if disabled
            prev_state = str(self.txt_preview.cget("state"))
            self.txt_preview.configure(state="normal")
            self.txt_preview.delete("1.0", tk.END)
            if item.text:
                self.txt_preview.insert("1.0", item.text)
            if prev_state == "disabled":
                self.txt_preview.configure(state="disabled")

            # Adaptation controls
            self.batch_item_adapt_enabled_var.set(bool(item.adapt_enabled))
            if hasattr(self, "apply_trait_weights_var"):
                self.apply_trait_weights_var.set(bool(getattr(item, "apply_trait_weights", True)))
            self._apply_trait_weights_flag = bool(getattr(item, "apply_trait_weights", True))
            m_lbl = self._gemini_model_code_to_label.get(
                item.gemini_model_code, self._gemini_model_choices[0][1]
            )
            self.gemini_model_var.set(m_lbl)
            t_lbl = self._thinking_code_to_label.get(
                item.thinking_level_code, self._thinking_level_choices[-1][1]
            )
            self.thinking_level_var.set(t_lbl)
            p_lbl = self._persona_code_to_label.get(
                item.persona_variant_code, self._persona_variant_choices[0][1]
            )
            self.persona_variant_var.set(p_lbl)
            r_lbl = self._info_retention_code_to_label.get(
                item.info_retention_code, self._info_retention_choices[-1][1]
            )
            self.info_retention_var.set(r_lbl)
            d_lbl = self._dialogue_style_code_to_label.get(
                item.dialogue_style_code, self._dialogue_style_choices[0][1]
            )
            self.dialogue_style_var.set(d_lbl)
            e_code = normalize_explanation_depth(
                getattr(item, "explanation_depth_code", "") or self._default_explanation_depth_code
            )
            e_lbl = self._explanation_depth_code_to_label.get(
                e_code, self._explanation_depth_choices[0][1]
            )
            self.explanation_depth_var.set(e_lbl)

            if str(item.custom_instruction or "").strip():
                self._custom_instruction_placeholder_active = False
                self.custom_instruction_var.set(item.custom_instruction)
                self._set_custom_instruction_foreground("#0F172A")
                self._refresh_custom_instruction_tooltip()
            else:
                self._custom_instruction_placeholder_active = False
                self.custom_instruction_var.set("")
                ent_has_focus = False
                try:
                    ent_has_focus = (
                        hasattr(self, "ent_custom_instruction")
                        and self.focus_get() is self.ent_custom_instruction
                    )
                except Exception:
                    ent_has_focus = False
                if not ent_has_focus:
                    self._apply_custom_instruction_placeholder()
                else:
                    self._refresh_custom_instruction_tooltip()

            # Character & multi-character controls
            self.char_search_var.set("")
            self.multi_cast_search_var.set("")
            if item.char_id and item.char_id in self._char_id_to_label:
                self.char_select_var.set(self._char_id_to_label[item.char_id])
            elif self._char_labels:
                self.char_select_var.set(self._char_labels[0])

            self._selected_cast_ids = [
                cid for cid in item.cast_ids if cid in self._char_id_to_char
            ][:4]
            self._speaker_mapping_overrides = dict(item.speaker_mapping_overrides)
            self._speaker_explicit_unmapped = set(item.speaker_explicit_unmapped)
            self._speaker_map_rendered_key = ()

            self.script_mode_var.set("multi" if item.script_mode == "multi" else "single")

            # Reading settings
            lang_map = {code: lbl for code, lbl in LANGUAGE_CHOICES}
            style_map = {code: lbl for code, lbl in READING_STYLE_CHOICES}
            self.language_var.set(lang_map.get(item.language_code, lang_map.get("ko", LANGUAGE_CHOICES[-1][1])))
            self.style_var.set(style_map.get(item.reading_style_code, READING_STYLE_CHOICES[0][1]))
            self.speed_var.set(round(max(0.85, min(1.15, float(item.speed))), 2))
            self.sentence_pause_var.set(round(max(0.20, min(0.80, float(item.sentence_pause_sec))), 2))
            self.paragraph_pause_var.set(round(max(0.50, min(1.20, float(item.paragraph_pause_sec))), 2))
            try:
                self.lbl_speed_val.configure(text=f"{float(self.speed_var.get()):.2f}x")
                self.lbl_sent_pause_val.configure(text=f"{float(self.sentence_pause_var.get()):.2f}초")
                self.lbl_para_pause_val.configure(text=f"{float(self.paragraph_pause_var.get()):.2f}초")
            except Exception:
                pass

            # Checkpoint & output preview path
            self._paused_checkpoint_save_path = (
                Path(item.paused_checkpoint_save_path)
                if str(item.paused_checkpoint_save_path or "").strip()
                else None
            )
            if item.output_path and Path(item.output_path).is_file():
                self._last_output_path = Path(item.output_path)

            self._on_script_mode_changed()
        finally:
            self._loading_batch_item = False

        self._refresh_verify_result_bar(item.last_verify_summary if item.is_verified else "")
        self._refresh_batch_summary_and_banner()
        self._sync_control_states()

    def _on_batch_item_setting_changed(self, *_args: Any) -> None:
        if self._destroyed or self._loading_batch_item or self._is_batch_running:
            return
        item = self._save_ui_to_active_batch_item()
        if item is not None:
            self._refresh_batch_tree_row(item)
            self._refresh_batch_summary_and_banner()

    def _refresh_batch_visibility(self) -> None:
        if self._destroyed:
            return
        try:
            has_items = len(self._batch_items) > 0
            if has_items:
                if self.lbl_batch_empty_hint.winfo_manager():
                    self.lbl_batch_empty_hint.pack_forget()
                if not self._batch_body.winfo_manager():
                    self._batch_body.pack(side="top", fill="x")
            else:
                if self._batch_body.winfo_manager():
                    self._batch_body.pack_forget()
                if not self.lbl_batch_empty_hint.winfo_manager():
                    self.lbl_batch_empty_hint.pack(side="top", fill="x", pady=(4, 0))
        except Exception:
            pass

    def _batch_row_values(self, idx_1based: int, item: BatchScriptItem) -> tuple[str, str, str, str, str]:
        status_lbl = format_batch_item_status_label(item)
        if self._is_item_running_llm(item.item_id):
            running_meta = (getattr(self, "_running_llm_items", None) or {}).get(item.item_id)
            if isinstance(running_meta, dict) and running_meta.get("kind"):
                active_kind = str(running_meta.get("kind"))
            else:
                active_kind = str((self._active_llm_task or {}).get("kind") or ("verify" if self._is_verifying else "adapt"))
            status_lbl = "🔍 검증 중" if active_kind == "verify" else "✨ 각색 중"
        else:
            q_positions = self._get_pending_llm_queue_positions(item.item_id)
            if q_positions:
                first_pos = q_positions[0][0]
                kinds = {k for _p, k in q_positions}
                if len(kinds) > 1:
                    status_lbl = f"📅 각색·검증 #{first_pos}"
                elif "verify" in kinds:
                    status_lbl = f"📅 검증 예약 #{first_pos}"
                else:
                    status_lbl = f"📅 각색 예약 #{first_pos}"
        return (
            str(idx_1based),
            item.title,
            format_batch_item_character_summary(item, self._char_id_to_char),
            format_batch_item_adapt_summary(item),
            status_lbl,
        )

    def _refresh_batch_tree_row(self, item: BatchScriptItem) -> None:
        if self._destroyed:
            return
        try:
            idx = next((i for i, x in enumerate(self._batch_items, start=1) if x.item_id == item.item_id), None)
            if idx is None:
                return
            vals = self._batch_row_values(idx, item)
            if self.tree_batch.exists(item.item_id):
                self.tree_batch.item(item.item_id, values=vals)
        except Exception:
            pass

    def _rebuild_batch_tree(self) -> None:
        if self._destroyed:
            return
        self._refresh_batch_visibility()
        self._suppress_batch_tree_select = True
        try:
            for iid in list(self.tree_batch.get_children()):
                self.tree_batch.delete(iid)
            for idx, item in enumerate(self._batch_items, start=1):
                self.tree_batch.insert(
                    "",
                    "end",
                    iid=item.item_id,
                    values=self._batch_row_values(idx, item),
                )
            if self._active_batch_item_id and self.tree_batch.exists(self._active_batch_item_id):
                self.tree_batch.selection_set(self._active_batch_item_id)
                self.tree_batch.focus(self._active_batch_item_id)
                self.tree_batch.see(self._active_batch_item_id)
        except Exception:
            pass
        finally:
            self._suppress_batch_tree_select = False
        self._refresh_batch_summary_and_banner()

    def _refresh_batch_summary_and_banner(self) -> None:
        if self._destroyed:
            return
        total = len(self._batch_items)
        try:
            if total == 0:
                self.lbl_batch_summary.configure(text="대기열 비어 있음", bg="#F0FDFA", fg="#0F766E")
                return

            done_n = sum(1 for it in self._batch_items if it.status == "done")
            adapted_n = sum(1 for it in self._batch_items if it.is_adapted)
            verified_n = sum(1 for it in self._batch_items if it.is_verified)
            err_n = sum(1 for it in self._batch_items if it.status == "error")
            parts = [f"총 {total}개", f"각색 {adapted_n}/{total}", f"검증 {verified_n}/{total}", f"완료 {done_n}/{total}"]
            if err_n > 0:
                parts.append(f"실패 {err_n}")
                self.lbl_batch_summary.configure(text=" · ".join(parts), bg="#FEF2F2", fg="#B91C1C")
            elif done_n == total:
                self.lbl_batch_summary.configure(text=" · ".join(parts), bg="#DCFCE7", fg="#15803D")
            else:
                self.lbl_batch_summary.configure(text=" · ".join(parts), bg="#F0FDFA", fg="#0F766E")

            active = self.get_active_batch_item()
            if active is None:
                self.lbl_batch_active_info.configure(text="대기열 항목을 선택해 주세요.", fg="#475569")
                self.lbl_batch_filename_preview.configure(text="")
                if self.btn_batch_reset_adapted.winfo_manager():
                    self.btn_batch_reset_adapted.pack_forget()
                return

            idx = next((i for i, x in enumerate(self._batch_items, start=1) if x.item_id == active.item_id), 1)
            char_sum = format_batch_item_character_summary(active, self._char_id_to_char)
            if self._is_item_running_llm(active.item_id):
                running_meta = (getattr(self, "_running_llm_items", None) or {}).get(active.item_id)
                if isinstance(running_meta, dict) and running_meta.get("kind"):
                    run_kind = str(running_meta.get("kind"))
                else:
                    run_kind = str((self._active_llm_task or {}).get("kind") or ("verify" if self._is_verifying else "adapt"))
                is_ver = run_kind == "verify"
                run_icon = "🔍" if is_ver else "✨"
                run_lbl = "검증·교정" if is_ver else "각색"
                if self._is_batch_running:
                    banner_txt = f"{run_icon} [#{idx}] {active.title} ({char_sum}) — 일괄 {run_lbl} 진행 중… 완료되거나 중지될 때까지 잠시 기다려 주세요"
                else:
                    banner_txt = f"{run_icon} [#{idx}] {active.title} ({char_sum}) — 백그라운드 {run_lbl} 중… 다른 대본을 클릭해 자유롭게 확인·편집·예약할 수 있습니다"
                self.lbl_batch_active_info.configure(
                    text=banner_txt,
                    fg=("#0F766E" if is_ver else "#4338CA"),
                )
            elif active.status in ("adapting", "verifying", "synthesizing"):
                if active.status == "adapting":
                    st_icon, st_lbl, st_fg = "✨", "AI 대본 각색 진행 중…", "#4338CA"
                elif active.status == "verifying":
                    st_icon, st_lbl, st_fg = "🔍", "대본 검증·교정 진행 중…", "#0F766E"
                else:
                    st_detail = str(active.status_detail or "").strip()
                    st_icon = "🎙️"
                    st_lbl = f"음성 녹음 진행 중 ({st_detail})…" if st_detail else "음성 녹음 진행 중…"
                    st_fg = "#0F766E"
                self.lbl_batch_active_info.configure(
                    text=f"{st_icon} [#{idx}] {active.title} ({char_sum}) — {st_lbl} 완료되거나 중지될 때까지 잠시 기다려 주세요",
                    fg=st_fg,
                )
            elif active.status == "error" and active.status_detail:
                self.lbl_batch_active_info.configure(
                    text=f"❌ [#{idx}] {active.title} — 실패 사유: {active.status_detail}",
                    fg="#DC2626",
                )
            elif active.status == "done" and active.output_path:
                self.lbl_batch_active_info.configure(
                    text=f"✅ [#{idx}] {active.title} ({char_sum}) — 저장 완료: {Path(active.output_path).name}",
                    fg="#15803D",
                )
            elif self._is_batch_running:
                batch_mode_code = str(getattr(self, "_batch_mode", "") or "")
                mode_desc = {
                    "adapt": "일괄 각색",
                    "verify": "일괄 검증·교정",
                    "adapt_verify": "일괄 각색+검증",
                    "auto": "일괄 자동 실행",
                    "synth": "일괄 녹음",
                }.get(batch_mode_code, "일괄 작업")
                self.lbl_batch_active_info.configure(
                    text=f"⏳ [#{idx}] {active.title} ({char_sum}) — {mode_desc} 진행 중 (잠금)… 완료되거나 중지될 때까지 잠시 기다려 주세요",
                    fg="#475569",
                )
            else:
                q_pos = self._get_pending_llm_queue_positions(active.item_id)
                q_hint = f" · 📅 예약 #{q_pos[0][0]}" if q_pos else ""
                self.lbl_batch_active_info.configure(
                    text=f"✏️ 편집 중: [#{idx}] {active.title} ({char_sum}){q_hint} — 아래 카드에서 개별 설정하세요",
                    fg="#0F172A",
                )

            if active.is_adapted:
                if not self.btn_batch_reset_adapted.winfo_manager():
                    self.btn_batch_reset_adapted.pack(side="left", padx=(6, 0))
            else:
                if self.btn_batch_reset_adapted.winfo_manager():
                    self.btn_batch_reset_adapted.pack_forget()

            out_fmt = self.output_format_var.get().strip().lower()
            if active.script_mode == "multi":
                used = [
                    self._char_id_to_char[cid]
                    for cid in active.cast_ids
                    if cid in self._char_id_to_char
                ]
                preview_name = build_multicharacter_default_output_filename(
                    used, active.source_filename or active.title, out_fmt
                )
            else:
                cdata = self._char_id_to_char.get(active.char_id)
                preview_name = build_default_output_filename(
                    cdata, active.source_filename or active.title, out_fmt
                )
            self.lbl_batch_filename_preview.configure(text=f"💾 {preview_name}")
        except Exception:
            pass

    def select_batch_item(self, item_id: str) -> bool:
        """Select a batch item, saving current edits and loading the selected item into UI.

        Unlocked during single-script adaptation/verification so the user can freely inspect,
        edit, or schedule follow-up tasks on other scripts while a background LLM job runs!
        """
        if self._is_batch_running or self._is_generating:
            return False
        target = self._find_batch_item(item_id)
        if target is None:
            return False
        if self._active_batch_item_id == item_id:
            return True

        self._save_ui_to_active_batch_item()
        self._active_batch_item_id = item_id
        self._load_batch_item_to_ui(target)
        self._suppress_batch_tree_select = True
        try:
            if self.tree_batch.exists(item_id):
                self.tree_batch.selection_set(item_id)
                self.tree_batch.focus(item_id)
                self.tree_batch.see(item_id)
        except Exception:
            pass
        finally:
            self._suppress_batch_tree_select = False
        return True

    def _on_batch_tree_selected(self, _event: Any = None) -> None:
        if self._suppress_batch_tree_select or self._loading_batch_item or self._destroyed:
            return
        sel = self.tree_batch.selection()
        chosen_id = str(sel[0]) if sel else ""
        if self._is_batch_running or self._is_generating:
            # Keep visual selection locked on the active item during audio/batch runs
            if (
                self._active_batch_item_id
                and chosen_id != self._active_batch_item_id
                and self.tree_batch.exists(self._active_batch_item_id)
            ):
                self._suppress_batch_tree_select = True
                try:
                    self.tree_batch.selection_set(self._active_batch_item_id)
                finally:
                    self._suppress_batch_tree_select = False
            return
        if not chosen_id:
            return
        if chosen_id != self._active_batch_item_id:
            self.select_batch_item(chosen_id)

    def add_files_to_batch(self, paths: Sequence[str | Path]) -> list[BatchScriptItem]:
        """Load one or more document files into the batch queue with per-script settings."""
        if self._is_batch_running or self._is_generating:
            return []
        if not paths:
            return []

        # Extract & validate input files BEFORE promoting standalone text so failed adds never strand hidden items
        extracted: list[tuple[Path, str, str]] = []
        errors: list[str] = []
        for raw_p in paths:
            p = Path(raw_p)
            try:
                clean_text, meta = extract_text_from_file(p)
            except Exception as exc:
                errors.append(f"• {p.name}: {_redact_text(exc)}")
                continue
            fname = str(meta.get("filename") or p.name)
            extracted.append((p, fname, clean_text))

        added: list[BatchScriptItem] = []
        if extracted:
            # Preserve unsaved standalone editor text & verification state as item #1 when transitioning from single -> batch
            if not self._batch_items:
                existing_text = self._get_current_text()
                if existing_text:
                    if not self._is_item_running_llm(None):
                        reconcile_fn = getattr(self, "_reconcile_editor_text_change", None)
                        if callable(reconcile_fn):
                            reconcile_fn(existing_text, None)
                    existing_verified = self._last_verify_result is not None
                    existing_summary = (
                        str(getattr(self._last_verify_result, "summary", "") or "")
                        if existing_verified
                        else ""
                    )
                    existing_item = self._create_batch_item_from_current_defaults(
                        title=(self._source_filename or "현재 입력 대본"),
                        source_path=str(getattr(self, "_source_path", "") or ""),
                        source_filename=self._source_filename,
                        text=existing_text,
                        original_text_backup=self._original_text_backup,
                        adapt_enabled=True,
                        is_adapted=(self._original_text_backup is not None),
                        is_verified=existing_verified,
                        pre_verify_text_backup=self._pre_verify_text_backup,
                        last_verify_summary=existing_summary,
                    )
                    if self._last_verify_result is not None:
                        self._batch_verify_results[existing_item.item_id] = self._last_verify_result
                    self._batch_items.append(existing_item)
                    self._active_batch_item_id = existing_item.item_id
                    self._bind_standalone_llm_tasks_to_item(existing_item.item_id)
            else:
                self._save_ui_to_active_batch_item()

            for p, fname, clean_text in extracted:
                new_item = self._create_batch_item_from_current_defaults(
                    title=fname,
                    source_path=str(p),
                    source_filename=fname,
                    text=clean_text,
                    original_text_backup=None,
                    adapt_enabled=True,
                    is_adapted=False,
                )
                self._batch_items.append(new_item)
                added.append(new_item)

            if self._active_batch_item_id is None:
                self._active_batch_item_id = added[0].item_id
                self._load_batch_item_to_ui(added[0])
            self._rebuild_batch_tree()
            self._sync_control_states()
            self._log_app(
                f"[보이스 낭독 스튜디오] 다중 대기열에 파일 {len(added)}개 추가됨 (총 {len(self._batch_items)}개)"
            )

        if errors:
            preview = "\n".join(errors[:6])
            more = f"\n... 외 {len(errors) - 6}건" if len(errors) > 6 else ""
            messagebox.showwarning(
                "일부 파일 불러오기 실패",
                f"다음 파일은 대기열에 추가하지 못했습니다:\n\n{preview}{more}",
                parent=self,
            )
        return added

    def add_current_script_to_batch(self, title: str = "") -> BatchScriptItem | None:
        """Capture the current standalone editor text & settings into the batch queue."""
        if self._is_batch_running or self._is_generating:
            return None
        cur_text = self._get_current_text()
        if not cur_text:
            messagebox.showwarning(
                "텍스트 필요",
                "현재 편집창에 내용이 없습니다. 먼저 텍스트를 입력하거나 파일을 불러와 주세요.",
                parent=self,
            )
            return None
        if self._batch_items and self._active_batch_item_id is not None:
            # Already in batch mode: duplicate active item into a new independent slot
            self._save_ui_to_active_batch_item()
            active = self.get_active_batch_item()
            assert active is not None
            copy_item = active.clone()
            copy_item.item_id = self._next_batch_item_id()
            copy_item.title = title or f"{active.title} (사본)"
            copy_item.status = "verified" if copy_item.is_verified else ("adapted" if copy_item.is_adapted else "pending")
            copy_item.status_detail = "검증 완료" if copy_item.is_verified else ("각색 완료" if copy_item.is_adapted else "")
            copy_item.output_path = ""
            copy_item.paused_checkpoint_save_path = ""
            if active.item_id in self._batch_verify_results:
                self._batch_verify_results[copy_item.item_id] = self._batch_verify_results[active.item_id]
            self._batch_items.append(copy_item)
            self._active_batch_item_id = copy_item.item_id
            self._load_batch_item_to_ui(copy_item)
            self._rebuild_batch_tree()
            self._sync_control_states()
            return copy_item

        if not self._is_item_running_llm(None):
            reconcile_fn = getattr(self, "_reconcile_editor_text_change", None)
            if callable(reconcile_fn):
                reconcile_fn(cur_text, None)
        item_title = title or self._source_filename or f"직접 입력 대본 {len(self._batch_items) + 1}"
        existing_verified = self._last_verify_result is not None
        existing_summary = (
            str(getattr(self._last_verify_result, "summary", "") or "")
            if existing_verified
            else ""
        )
        new_item = self._create_batch_item_from_current_defaults(
            title=item_title,
            source_path=str(getattr(self, "_source_path", "") or ""),
            source_filename=self._source_filename,
            text=cur_text,
            original_text_backup=self._original_text_backup,
            adapt_enabled=True,
            is_adapted=(self._original_text_backup is not None),
            is_verified=existing_verified,
            pre_verify_text_backup=self._pre_verify_text_backup,
            last_verify_summary=existing_summary,
        )
        if self._last_verify_result is not None:
            self._batch_verify_results[new_item.item_id] = self._last_verify_result
        self._batch_items.append(new_item)
        self._active_batch_item_id = new_item.item_id
        self._bind_standalone_llm_tasks_to_item(new_item.item_id)
        self._rebuild_batch_tree()
        self._sync_control_states()
        return new_item

    def add_blank_script_to_batch(self, title: str = "", text: str = "") -> BatchScriptItem:
        """Add a new editable manual script slot to the batch queue and select it."""
        if self._batch_items:
            self._save_ui_to_active_batch_item()
        else:
            existing_text = self._get_current_text()
            if existing_text:
                if not self._is_item_running_llm(None):
                    reconcile_fn = getattr(self, "_reconcile_editor_text_change", None)
                    if callable(reconcile_fn):
                        reconcile_fn(existing_text, None)
                existing_verified = self._last_verify_result is not None
                existing_summary = (
                    str(getattr(self._last_verify_result, "summary", "") or "")
                    if existing_verified
                    else ""
                )
                existing_item = self._create_batch_item_from_current_defaults(
                    title=(self._source_filename or "현재 입력 대본"),
                    source_path=str(getattr(self, "_source_path", "") or ""),
                    source_filename=self._source_filename,
                    text=existing_text,
                    original_text_backup=self._original_text_backup,
                    adapt_enabled=True,
                    is_adapted=(self._original_text_backup is not None),
                    is_verified=existing_verified,
                    pre_verify_text_backup=self._pre_verify_text_backup,
                    last_verify_summary=existing_summary,
                )
                if self._last_verify_result is not None:
                    self._batch_verify_results[existing_item.item_id] = self._last_verify_result
                self._batch_items.append(existing_item)
                self._active_batch_item_id = existing_item.item_id
                self._bind_standalone_llm_tasks_to_item(existing_item.item_id)

        slot_num = len(self._batch_items) + 1
        new_item = self._create_batch_item_from_current_defaults(
            title=(title or f"직접 입력 대본 {slot_num}"),
            source_filename="",
            text=text,
            original_text_backup=None,
            adapt_enabled=True,
            is_adapted=False,
        )
        self._batch_items.append(new_item)
        self._active_batch_item_id = new_item.item_id
        self._load_batch_item_to_ui(new_item)
        self._rebuild_batch_tree()
        self._sync_control_states()
        return new_item

    def remove_batch_item(self, item_id: str | None = None) -> bool:
        """Remove a script from the batch queue and switch selection cleanly."""
        if self._is_batch_running or self._is_generating:
            return False
        target_id = item_id or self._active_batch_item_id
        if not target_id or self._is_item_running_llm(target_id):
            return False
        idx = next((i for i, it in enumerate(self._batch_items) if it.item_id == target_id), None)
        if idx is None:
            return False

        self._batch_items.pop(idx)
        self._batch_verify_results.pop(target_id, None)
        self._pending_llm_tasks = [t for t in self._pending_llm_tasks if t.get("item_id") != target_id]
        if not self._batch_items:
            self._active_batch_item_id = None
            self._source_filename = ""
            self._source_path = ""
            self._original_text_backup = None
            self._last_adapted_text_ref = ""
            self._last_editor_text_snapshot = ""
            self._clear_verify_state()
            self._paused_checkpoint_save_path = None
            self.txt_preview.configure(state="normal")
            self.txt_preview.delete("1.0", tk.END)
            self._rebuild_batch_tree()
            self._refresh_llm_queue_ui()
            self._update_text_stats()
            self._sync_control_states()
            return True

        next_idx = min(idx, len(self._batch_items) - 1)
        next_item = self._batch_items[next_idx]
        self._active_batch_item_id = next_item.item_id
        self._load_batch_item_to_ui(next_item)
        self._rebuild_batch_tree()
        self._refresh_llm_queue_ui()
        self._sync_control_states()
        return True

    def move_batch_item(self, item_id: str, delta: int) -> bool:
        """Move `item_id` up (`delta < 0`) or down (`delta > 0`) in the queue."""
        if self._is_batch_running or self._is_generating:
            return False
        idx = next((i for i, it in enumerate(self._batch_items) if it.item_id == item_id), None)
        if idx is None:
            return False
        new_idx = idx + (-1 if delta < 0 else 1)
        if new_idx < 0 or new_idx >= len(self._batch_items):
            return False
        self._save_ui_to_active_batch_item()
        self._batch_items[idx], self._batch_items[new_idx] = (
            self._batch_items[new_idx],
            self._batch_items[idx],
        )
        self._rebuild_batch_tree()
        self._sync_control_states()
        return True

    def reset_batch_item_status(self, item_id: str | None = None) -> bool:
        """Reset an item's status back to `pending` so it will run again in batch synthesis."""
        if self._is_batch_running or self._is_generating:
            return False
        target_id = item_id or self._active_batch_item_id
        if self._is_item_running_llm(target_id):
            return False
        item = self._find_batch_item(target_id)
        if item is None:
            return False
        item.status = "verified" if item.is_verified else ("adapted" if item.is_adapted else "pending")
        item.status_detail = ""
        item.output_path = ""
        self._refresh_batch_tree_row(item)
        self._refresh_batch_summary_and_banner()
        self._sync_control_states()
        return True

    def clear_batch_queue(self) -> None:
        """Clear all items from the batch queue and return to single-file mode."""
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return
        self._batch_items.clear()
        self._batch_verify_results.clear()
        self._pending_llm_tasks.clear()
        self._active_batch_item_id = None
        self._source_filename = ""
        self._source_path = ""
        self._original_text_backup = None
        self._last_adapted_text_ref = ""
        self._last_editor_text_snapshot = ""
        self._clear_verify_state()
        self._paused_checkpoint_save_path = None
        self._paused_checkpoint_info = None
        self._last_batch_run_mode = ""
        self.txt_preview.configure(state="normal")
        self.txt_preview.delete("1.0", tk.END)
        self.batch_progress_var.set(0.0)
        self._rebuild_batch_tree()
        self._refresh_llm_queue_ui()
        self._update_text_stats()
        self._sync_control_states()

    def _on_batch_add_files_clicked(self) -> None:
        if self._is_batch_running or self._is_generating:
            return
        filetypes = [
            ("지원 문서 파일", "*.txt *.md *.log *.srt *.vtt *.docx *.html *.htm *.pdf"),
            ("텍스트 / 마크다운", "*.txt *.md *.log"),
            ("Word 문서 (.docx)", "*.docx"),
            ("자막 파일 (.srt / .vtt)", "*.srt *.vtt"),
            ("웹 문서 (.html)", "*.html *.htm"),
            ("PDF 문서 (.pdf)", "*.pdf"),
            ("모든 파일", "*.*"),
        ]
        chosen = filedialog.askopenfilenames(
            parent=self,
            title="대기열에 추가할 문서 파일 선택 (여러 개 선택 가능)",
            filetypes=filetypes,
        )
        if chosen:
            self.add_files_to_batch(list(chosen))

    def _on_batch_add_current_clicked(self) -> None:
        self.add_current_script_to_batch()

    def _on_batch_add_blank_clicked(self) -> None:
        if self._is_batch_running or self._is_generating:
            return
        self.add_blank_script_to_batch()

    def _on_batch_move_clicked(self, delta: int) -> None:
        if self._active_batch_item_id:
            self.move_batch_item(self._active_batch_item_id, delta)

    def _on_batch_reset_status_clicked(self) -> None:
        self.reset_batch_item_status()

    def _on_batch_reset_adapted_clicked(self) -> None:
        if self._is_batch_running or self._is_generating or self._is_active_item_running_llm():
            return
        item = self.get_active_batch_item()
        if item is None:
            return
        # P1-8 fix: restore original_text_backup to prevent double-adaptation trap!
        if item.original_text_backup is not None:
            restored = item.original_text_backup
            item.text = restored
            item.original_text_backup = None
            self._original_text_backup = None
            self._last_adapted_text_ref = ""
            self._last_editor_text_snapshot = restored.strip()
            self.txt_preview.configure(state="normal")
            self.txt_preview.delete("1.0", tk.END)
            self.txt_preview.insert("1.0", restored)
        item.is_adapted = False
        item.is_verified = False
        item.pre_verify_text_backup = None
        item.last_verify_summary = ""
        item.paused_checkpoint_save_path = ""
        item.revision += 1
        self._paused_checkpoint_save_path = None
        self._paused_checkpoint_info = None
        self._batch_verify_results.pop(item.item_id, None)
        if item.status in ("adapted", "verified", "done", "error", "cancelled"):
            item.status = "pending"
            item.status_detail = ""
            item.output_path = ""
        self._clear_verify_state()
        self._refresh_batch_tree_row(item)
        self._refresh_batch_summary_and_banner()
        self._update_text_stats()
        self._sync_control_states()

    def _on_batch_remove_clicked(self) -> None:
        self.remove_batch_item()

    def _on_batch_clear_clicked(self) -> None:
        if not self._batch_items:
            return
        if not messagebox.askyesno(
            "대기열 비우기",
            f"대기열에 있는 {len(self._batch_items)}개 대본을 모두 비울까요?",
            parent=self,
        ):
            return
        self.clear_batch_queue()

    def _on_batch_adapt_all_clicked(self) -> None:
        if not self._confirm_engine_before_interactive_run(action_label="대기열 AI 각색"):
            return
        self.start_batch_adaptation(only_failed=False)

    def _on_batch_verify_all_clicked(self) -> None:
        if not self._confirm_engine_before_interactive_run(action_label="대기열 AI 대본 검증·교정"):
            return
        self.start_batch_verification()

    def _prompt_batch_output_directory(self) -> Path | None:
        init_dir = str(self._last_batch_output_dir) if self._last_batch_output_dir and self._last_batch_output_dir.is_dir() else ""
        chosen = filedialog.askdirectory(
            parent=self,
            title="완성된 녹음 파일들을 저장할 폴더 선택",
            initialdir=(init_dir or None),
        )
        if not chosen:
            return None
        return Path(chosen)

    def _on_batch_synth_all_clicked(self) -> None:
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return
        if not self._batch_items:
            return
        if not self._confirm_engine_before_interactive_run(action_label="대기열 전체 녹음"):
            return
        self._save_ui_to_active_batch_item()
        if all(it.status == "done" for it in self._batch_items):
            if not messagebox.askyesno(
                "전체 다시 녹음",
                "대기열의 모든 대본이 이미 완료 상태입니다.\n처음부터 전체 다시 녹음할까요?",
                parent=self,
            ):
                return
            for it in self._batch_items:
                it.status = "verified" if it.is_verified else ("adapted" if it.is_adapted else "pending")
                it.status_detail = ""
                it.output_path = ""
                it.paused_checkpoint_save_path = ""
            self._paused_checkpoint_save_path = None
            self._paused_checkpoint_info = None
            self._rebuild_batch_tree()
        out_dir = self._prompt_batch_output_directory()
        if out_dir is None:
            return
        self.start_batch_synthesis(out_dir, only_failed=False, include_adapt=False)

    def _on_batch_run_all_clicked(self) -> None:
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return
        if not self._batch_items:
            return
        auto_mode = self.get_batch_auto_mode() if hasattr(self, "get_batch_auto_mode") else DEFAULT_BATCH_AUTO_MODE
        if auto_mode == "adapt_verify":
            if not self._confirm_engine_before_interactive_run(action_label="일괄 자동 (각색+검증)"):
                return
            self.start_batch_adapt_and_verify(only_failed=False)
            return
        if not self._confirm_engine_before_interactive_run(action_label="일괄 자동 (각색+검증+녹음)"):
            return
        self._save_ui_to_active_batch_item()
        if all(it.status == "done" for it in self._batch_items):
            if not messagebox.askyesno(
                "전체 다시 실행",
                "대기열의 모든 대본이 이미 완료 상태입니다.\n처음부터 전체 다시 실행할까요?",
                parent=self,
            ):
                return
            for it in self._batch_items:
                it.status = "verified" if it.is_verified else ("adapted" if it.is_adapted else "pending")
                it.status_detail = ""
                it.output_path = ""
                it.paused_checkpoint_save_path = ""
            self._paused_checkpoint_save_path = None
            self._paused_checkpoint_info = None
            self._rebuild_batch_tree()
        out_dir = self._prompt_batch_output_directory()
        if out_dir is None:
            return
        self.start_batch_synthesis(out_dir, only_failed=False, include_adapt=True, include_verify=True)

    def _on_batch_retry_failed_clicked(self) -> None:
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return
        failed_items = [it for it in self._batch_items if it.status in ("error", "cancelled")]
        if not failed_items:
            return
        if not self._confirm_engine_before_interactive_run(action_label="실패 항목 재시도"):
            return
        last_run_mode = str(getattr(self, "_last_batch_run_mode", "") or "")
        if last_run_mode == "adapt":
            self.start_batch_adaptation(only_failed=True)
            return
        if last_run_mode == "verify":
            self.start_batch_verification(only_failed=True)
            return
        if last_run_mode == "adapt_verify":
            self.start_batch_adapt_and_verify(only_failed=True)
            return
        if last_run_mode == "synth":
            if self._last_batch_output_dir is not None and self._last_batch_output_dir.is_dir():
                out_dir = self._last_batch_output_dir
            else:
                out_dir = self._prompt_batch_output_directory()
                if out_dir is None:
                    return
            self.start_batch_synthesis(
                out_dir,
                only_failed=True,
                include_adapt=False,
                include_verify=False,
            )
            return

        # Heuristic fallback only when `last_run_mode` is "" or "auto"
        no_audio_progress = all((not it.output_path and not it.paused_checkpoint_save_path) for it in failed_items)
        needs_adapt_or_verify = any(
            (it.adapt_enabled and not it.is_adapted)
            or ((it.adapt_enabled or it.is_adapted) and not it.is_verified)
            for it in failed_items
        )
        cur_auto_mode = self.get_batch_auto_mode() if hasattr(self, "get_batch_auto_mode") else DEFAULT_BATCH_AUTO_MODE
        if (
            last_run_mode == ""
            and no_audio_progress
            and needs_adapt_or_verify
            and self._last_batch_output_dir is None
            and cur_auto_mode == "adapt_verify"
        ):
            self.start_batch_adapt_and_verify(only_failed=True)
            return
        if self._last_batch_output_dir is not None and self._last_batch_output_dir.is_dir():
            out_dir = self._last_batch_output_dir
        else:
            # If user had only run adaptation and failed there without choosing an output dir,
            # retry adaptation directly if no item has output_path or paused_checkpoint_save_path
            if (
                last_run_mode == ""
                and all((not it.output_path and not it.paused_checkpoint_save_path and not it.is_adapted and it.adapt_enabled) for it in failed_items)
                and self._last_batch_output_dir is None
            ):
                if messagebox.askyesno(
                    "실패 항목 재시도",
                    "실패한 항목들의 AI 대본 각색만 다시 시도할까요?\n('아니오'를 누르면 저장 폴더를 골라 각색+검증+녹음을 실행합니다.)",
                    parent=self,
                ):
                    self.start_batch_adaptation(only_failed=True)
                    return
            out_dir = self._prompt_batch_output_directory()
            if out_dir is None:
                return
        include_adapt = any(it.adapt_enabled and not it.is_adapted for it in failed_items)
        include_verify = bool(include_adapt) or any(
            ("검증" in str(it.status_detail or "")) or (it.is_adapted and not it.is_verified)
            for it in failed_items
        )
        self.start_batch_synthesis(
            out_dir,
            only_failed=True,
            include_adapt=include_adapt,
            include_verify=include_verify,
        )

    def stop_batch_operation(self) -> None:
        """Cancel any running batch adaptation or synthesis cleanly."""
        if not self._is_batch_running:
            return
        self._cancel_event.set()
        self._adapt_cancel_event.set()
        try:
            self.btn_batch_stop.configure(state="disabled")
            self.btn_cancel.configure(state="disabled")
            self.lbl_batch_progress.configure(
                text="⏹️ 일괄 작업 중지 요청 중... 현재 구간 정리 후 멈춥니다.",
                fg="#B45309",
            )
            self.lbl_progress_status.configure(
                text="⏹️ 일괄 작업 중지 요청 중...",
                fg="#B45309",
            )
        except Exception:
            pass

    def _get_batch_llm_concurrency(self, target_count: int) -> int:
        """Return safe multi-file batch adapt/verify concurrency (`1..3`) from host app."""
        if target_count <= 1:
            return 1
        fn = getattr(self.app, "get_studio_parallel_workers", None)
        if callable(fn):
            try:
                return max(1, min(3, int(fn()), int(target_count)))
            except Exception:
                return 1
        return 1

    def _get_single_file_verify_workers(self) -> int | None:
        """Resolve safe per-file verify concurrency from host app when running a single file at a time."""
        fn = getattr(self.app, "get_studio_parallel_workers", None)
        if callable(fn):
            try:
                return max(1, min(3, int(fn())))
            except Exception:
                return 1
        return None

    def _set_batch_progress_monotonic(self, pct: float) -> None:
        """Advance `batch_progress_var` monotonically on the UI thread to prevent out-of-order queue jitter."""
        try:
            cur = float(self.batch_progress_var.get() or 0.0)
        except Exception:
            cur = 0.0
        target = round(max(0.0, min(100.0, float(pct))), 1)
        if target > cur:
            self.batch_progress_var.set(target)

    def _restore_status_after_revision_skip(self, live: BatchScriptItem) -> None:
        """Restore a batch item's status out of `adapting`/`verifying` when stale revision skips write-back."""
        if live.status not in ("adapting", "verifying"):
            self._refresh_batch_tree_row(live)
            return
        if live.is_verified:
            live.status = "verified"
            live.status_detail = "검증 완료"
        elif live.is_adapted:
            live.status = "adapted"
            live.status_detail = "각색 완료"
        else:
            live.status = "pending"
            live.status_detail = ""
        self._refresh_batch_tree_row(live)

    def start_batch_adaptation(self, *, only_failed: bool = False) -> bool:
        """Run Gemini script adaptation for eligible queue items (parallel across files when supported)."""
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return False
        if not self._batch_items:
            messagebox.showwarning("대기열 비어 있음", "먼저 대기열에 대본을 추가해 주세요.", parent=self)
            return False

        self._save_ui_to_active_batch_item()
        targets: list[BatchScriptItem] = []
        for it in self._batch_items:
            if only_failed and it.status not in ("error", "cancelled"):
                continue
            if not it.adapt_enabled:
                continue
            if it.is_adapted and not only_failed:
                continue
            targets.append(it.clone())

        if not targets:
            messagebox.showinfo(
                "각색 대상 없음",
                "대기열에 각색이 필요한 대본이 없습니다.\n(이미 각색 완료되었거나 'AI 각색 실행'이 꺼져 있습니다.)",
                parent=self,
            )
            return False

        effective_engine = self._get_effective_engine_code()
        char_map_snap = {cid: dict(cdata) for cid, cdata in self._char_id_to_char.items()}
        trait_payloads: dict[str, tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]] = {}
        for snap in targets:
            c_snap = dict(char_map_snap[snap.char_id]) if (snap.script_mode != "multi" and snap.char_id in char_map_snap) else None
            m_snap = [dict(char_map_snap[cid]) for cid in snap.cast_ids if cid in char_map_snap] if snap.script_mode == "multi" else []
            trait_payloads[snap.item_id] = self._snapshot_trait_payload_for_params(
                script_mode=snap.script_mode,
                char_snapshot=c_snap,
                cast_snapshot=m_snap,
                apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
            )

        cancel_ev = threading.Event()
        self._adapt_cancel_event = cancel_ev
        self._cancel_event = threading.Event()
        self.batch_progress_var.set(0.0)
        self.adapt_progress_var.set(0.0)
        total_n = len(targets)
        batch_workers = self._get_batch_llm_concurrency(total_n)
        par_hint = f" · {batch_workers}개 동시 진행" if batch_workers > 1 else ""
        self.lbl_batch_progress.configure(
            text=f"✨ 대기열 전체 각색 시작 ({total_n}개 대본{par_hint})...",
            fg="#4338CA",
        )
        self._set_controls_batch_running(True, mode="adapt")

        def _worker() -> None:
            state_lock = threading.Lock()
            counters = {"ok": 0, "err": 0, "cancelled": False, "active": 0}
            item_prog: dict[str, float] = {s.item_id: 0.0 for s in targets}
            highest_overall = [0.0]

            def _compute_overall_pct() -> float:
                with state_lock:
                    raw = (sum(item_prog.values()) / float(max(1, total_n))) * 100.0
                    highest_overall[0] = max(highest_overall[0], min(100.0, raw))
                    return round(highest_overall[0], 1)

            def _process_one(idx: int, snap: BatchScriptItem) -> None:
                if cancel_ev.is_set() or self._destroyed:
                    with state_lock:
                        counters["cancelled"] = True
                    return

                claimed_rev = int(getattr(snap, "revision", 0))
                with state_lock:
                    counters["active"] += 1

                def _mark_adapting(_id: str = snap.item_id, _i: int = idx, _t: str = snap.title) -> None:
                    if self._destroyed:
                        return
                    self._running_llm_items[_id] = {"kind": "adapt", "revision": claimed_rev}
                    live = self._find_batch_item(_id)
                    if live is not None:
                        live.status = "adapting"
                        live.status_detail = "각색 중..."
                        self._refresh_batch_tree_row(live)
                        if self._active_batch_item_id == _id:
                            self._refresh_batch_summary_and_banner()
                        if batch_workers <= 1 and self.tree_batch.exists(_id):
                            self._suppress_batch_tree_select = True
                            try:
                                self.tree_batch.see(_id)
                            finally:
                                self._suppress_batch_tree_select = False
                    if batch_workers <= 1:
                        self.adapt_progress_var.set(0.0)
                        self._set_batch_progress_monotonic(_compute_overall_pct())
                        self.lbl_batch_progress.configure(
                            text=f"✨ [{_i}/{total_n}] {_t} — AI 대본 각색 중...",
                            fg="#4338CA",
                        )

                self._enqueue_ui(_mark_adapting)

                def _on_item_progress(
                    info: dict[str, Any],
                    _id: str = snap.item_id,
                    _i: int = idx,
                    _t: str = snap.title,
                ) -> None:
                    pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                    with state_lock:
                        item_prog[_id] = max(item_prog.get(_id, 0.0), pct / 100.0)
                        done_so_far = counters["ok"] + counters["err"]
                        active_now = counters["active"]
                    overall = _compute_overall_pct()

                    def _apply() -> None:
                        if self._destroyed:
                            return
                        self.adapt_progress_var.set(pct if batch_workers <= 1 else overall)
                        self._set_batch_progress_monotonic(overall)
                        if batch_workers > 1:
                            msg = f"✨ 대기열 각색 중 ({active_now}개 동시 진행 · 완료 {done_so_far}/{total_n} · {overall:.0f}%)"
                        else:
                            detail = str(info.get("detail") or "").strip()
                            msg = f"✨ [{_i}/{total_n}] {_t} — 각색 중 ({pct:.0f}%)"
                            if detail:
                                msg += f" · {detail}"
                        self.lbl_batch_progress.configure(text=msg, fg="#4338CA")
                        self.lbl_adapt_status.configure(text=msg, fg="#4338CA")

                    self._enqueue_ui(_apply)

                try:
                    # P1-8 fix: if retrying an item that was already adapted and has original backup, adapt from original!
                    if only_failed and snap.is_adapted and snap.original_text_backup is not None:
                        raw_text = str(snap.original_text_backup or "").strip()
                    else:
                        raw_text = str(snap.text or "").strip()
                    if not raw_text:
                        raise ValueError("각색할 대본 내용이 비어 있습니다.")

                    if snap.script_mode == "multi":
                        cast_snap = [
                            dict(char_map_snap[cid])
                            for cid in snap.cast_ids
                            if cid in char_map_snap
                        ]
                        char_snap = None
                    else:
                        cast_snap = []
                        char_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None

                    t_prof, t_map = trait_payloads.get(snap.item_id, (None, None))
                    adapted_str = self._run_adaptation_for_params(
                        raw_text=raw_text,
                        script_mode=snap.script_mode,
                        char_snapshot=char_snap,
                        cast_snapshot=cast_snap,
                        selected_lang=snap.language_code,
                        model_code=(snap.gemini_model_code or self._default_gemini_model_code),
                        thinking_level=(snap.thinking_level_code or self._default_thinking_level_code),
                        persona_variant=(snap.persona_variant_code or self._default_persona_variant_code),
                        info_retention=(snap.info_retention_code or self._default_info_retention_code),
                        dialogue_style=(snap.dialogue_style_code or self._default_dialogue_style_code),
                        explanation_depth=(
                            getattr(snap, "explanation_depth_code", "") or self._default_explanation_depth_code
                        ),
                        custom_instruction=snap.custom_instruction,
                        effective_engine=effective_engine,
                        apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
                        trait_profile=t_prof,
                        trait_profiles_by_char=t_map,
                        progress_cb=_on_item_progress,
                        cancel_event=cancel_ev,
                    )
                    orig_backup = snap.original_text_backup if snap.original_text_backup is not None else raw_text
                    with state_lock:
                        counters["ok"] += 1
                        item_prog[snap.item_id] = 1.0
                    overall_done = _compute_overall_pct()

                    def _mark_adapted(
                        _id: str = snap.item_id,
                        _txt: str = adapted_str,
                        _bak: str = orig_backup,
                        _ov: float = overall_done,
                    ) -> None:
                        if self._destroyed:
                            return
                        self._running_llm_items.pop(_id, None)
                        live = self._find_batch_item(_id)
                        if live is not None and int(getattr(live, "revision", 0)) == claimed_rev:
                            live.text = _txt
                            live.original_text_backup = _bak
                            live.is_adapted = True
                            live.is_verified = False
                            live.pre_verify_text_backup = None
                            live.last_verify_summary = ""
                            live.status = "adapted"
                            live.status_detail = "각색 완료"
                            live.revision += 1
                            self._batch_verify_results.pop(_id, None)
                            self._refresh_batch_tree_row(live)
                            if self._active_batch_item_id == _id:
                                self._load_batch_item_to_ui(live)
                        elif live is not None:
                            self._restore_status_after_revision_skip(live)
                        self._set_batch_progress_monotonic(_ov)
                        self._refresh_batch_summary_and_banner()

                    self._enqueue_ui(_mark_adapted)
                except SynthesisCancelledError:
                    with state_lock:
                        counters["cancelled"] = True

                    def _mark_cancel(_id: str = snap.item_id) -> None:
                        if self._destroyed:
                            return
                        self._running_llm_items.pop(_id, None)
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "cancelled"
                            live.status_detail = "각색 중지됨"
                            self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()

                    self._enqueue_ui(_mark_cancel)
                except Exception as exc:
                    if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                        with state_lock:
                            counters["cancelled"] = True

                        def _mark_cancel_exc(_id: str = snap.item_id) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items.pop(_id, None)
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "cancelled"
                                live.status_detail = "각색 중지됨"
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_mark_cancel_exc)
                    else:
                        with state_lock:
                            counters["err"] += 1
                            item_prog[snap.item_id] = 1.0
                        overall_err = _compute_overall_pct()
                        safe_err = _redact_text(exc)

                        def _mark_err(_id: str = snap.item_id, _err: str = safe_err, _ov: float = overall_err) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items.pop(_id, None)
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "error"
                                live.status_detail = _err
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()
                            self._set_batch_progress_monotonic(_ov)
                            self._log_app(f"[보이스 낭독 스튜디오 일괄 각색 오류] {_id}: {_err}")

                        self._enqueue_ui(_mark_err)
                finally:
                    with state_lock:
                        counters["active"] = max(0, counters["active"] - 1)

            if batch_workers <= 1:
                for idx, snap in enumerate(targets, start=1):
                    if cancel_ev.is_set() or self._destroyed or counters["cancelled"]:
                        counters["cancelled"] = True
                        break
                    _process_one(idx, snap)
            else:
                with ThreadPoolExecutor(max_workers=batch_workers, thread_name_prefix="VoiceReaderBatchAdapt") as pool:
                    futs = [pool.submit(_process_one, idx, snap) for idx, snap in enumerate(targets, start=1)]
                    for fut in as_completed(futs):
                        try:
                            fut.result()
                        except Exception:
                            pass

            ok_cnt = int(counters["ok"])
            err_cnt = int(counters["err"])
            cancelled = bool(counters["cancelled"] or cancel_ev.is_set())

            def _finish() -> None:
                if self._destroyed:
                    return
                self._running_llm_items.clear()
                self._refresh_all_batch_tree_rows()
                if cancelled:
                    msg = f"⏹️ 대기열 각색이 중지되었습니다. (완료 {ok_cnt}/{total_n} · 실패 {err_cnt})"
                    fg = "#B45309"
                elif err_cnt > 0:
                    self.batch_progress_var.set(100.0)
                    msg = f"⚠️ 대기열 각색 완료: 성공 {ok_cnt}개 · 실패 {err_cnt}개 (실패 항목을 확인 후 재시도할 수 있습니다)"
                    fg = "#B45309"
                else:
                    self.batch_progress_var.set(100.0)
                    msg = f"✅ 대기열 전체 각색 완료! ({ok_cnt}개) — [🔍 대기열 전체 검증]으로 오류를 교정하거나 [🎙️ 대기열 전체 녹음]을 눌러 주세요."
                    fg = "#15803D"
                self.lbl_batch_progress.configure(text=msg, fg=fg)
                self.lbl_adapt_status.configure(text=msg, fg=fg)
                self._set_controls_batch_running(False)
                self._refresh_batch_summary_and_banner()
                self._log_app(f"[보이스 낭독 스튜디오] {msg}")

            self._enqueue_ui(_finish)

        self._batch_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioBatchAdapter",
            daemon=True,
        )
        self._batch_thread.start()
        return True

    def start_batch_verification(self, *, only_failed: bool = False) -> bool:
        """Run hybrid verification & auto-fix across eligible queue scripts (parallel across files when supported)."""
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return False
        if not self._batch_items:
            messagebox.showwarning("대기열 비어 있음", "먼저 대기열에 대본을 추가해 주세요.", parent=self)
            return False

        self._save_ui_to_active_batch_item()
        targets: list[BatchScriptItem] = []
        for it in self._batch_items:
            if not str(it.text or "").strip():
                continue
            if only_failed and it.status not in ("error", "cancelled"):
                continue
            targets.append(it.clone())
        if not targets:
            messagebox.showinfo(
                "검증 대상 없음",
                "대기열에 검증할 대본 내용이 있는 항목이 없습니다.",
                parent=self,
            )
            return False

        effective_engine = self._get_effective_engine_code()
        char_map_snap = {cid: dict(cdata) for cid, cdata in self._char_id_to_char.items()}
        trait_payloads: dict[str, tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]] = {}
        resolved_casts: dict[str, list[dict[str, Any]]] = {}
        for snap in targets:
            if snap.script_mode == "multi":
                m_snap = self._resolve_verify_cast_snapshot(
                    str(snap.text or ""),
                    snap.cast_ids,
                    char_map=char_map_snap,
                    overrides=snap.speaker_mapping_overrides,
                    explicit_unmapped=snap.speaker_explicit_unmapped,
                )
                resolved_casts[snap.item_id] = m_snap
                c_snap = None
            else:
                m_snap = []
                c_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None
            trait_payloads[snap.item_id] = self._snapshot_trait_payload_for_params(
                script_mode=snap.script_mode,
                char_snapshot=c_snap,
                cast_snapshot=m_snap,
                apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
            )

        cancel_ev = threading.Event()
        self._adapt_cancel_event = cancel_ev
        self._cancel_event = threading.Event()
        self.batch_progress_var.set(0.0)
        self.adapt_progress_var.set(0.0)
        total_n = len(targets)
        batch_workers = self._get_batch_llm_concurrency(total_n)
        per_file_verify_workers = 1 if batch_workers > 1 else self._get_single_file_verify_workers()
        par_hint = f" · {batch_workers}개 동시 진행" if batch_workers > 1 else ""
        self.lbl_batch_progress.configure(
            text=f"🔍 대기열 전체 검증·교정 시작 ({total_n}개 대본{par_hint})...",
            fg="#0F766E",
        )
        self._set_controls_batch_running(True, mode="verify")

        def _worker() -> None:
            state_lock = threading.Lock()
            counters = {"ok": 0, "fixed": 0, "err": 0, "cancelled": False, "active": 0}
            item_prog: dict[str, float] = {s.item_id: 0.0 for s in targets}
            highest_overall = [0.0]

            def _compute_overall_pct() -> float:
                with state_lock:
                    raw = (sum(item_prog.values()) / float(max(1, total_n))) * 100.0
                    highest_overall[0] = max(highest_overall[0], min(100.0, raw))
                    return round(highest_overall[0], 1)

            def _process_one(idx: int, snap: BatchScriptItem) -> None:
                if cancel_ev.is_set() or self._destroyed:
                    with state_lock:
                        counters["cancelled"] = True
                    return

                claimed_rev = int(getattr(snap, "revision", 0))
                with state_lock:
                    counters["active"] += 1

                def _mark_verifying(_id: str = snap.item_id, _i: int = idx, _t: str = snap.title) -> None:
                    if self._destroyed:
                        return
                    self._running_llm_items[_id] = {"kind": "verify", "revision": claimed_rev}
                    live = self._find_batch_item(_id)
                    if live is not None:
                        if live.status != "done":
                            live.status = "verifying"
                            live.status_detail = "검증 중..."
                        self._refresh_batch_tree_row(live)
                        if self._active_batch_item_id == _id:
                            self._refresh_batch_summary_and_banner()
                        if batch_workers <= 1 and self.tree_batch.exists(_id):
                            self._suppress_batch_tree_select = True
                            try:
                                self.tree_batch.see(_id)
                            finally:
                                self._suppress_batch_tree_select = False
                    if batch_workers <= 1:
                        self.adapt_progress_var.set(0.0)
                        self._set_batch_progress_monotonic(_compute_overall_pct())
                        self.lbl_batch_progress.configure(
                            text=f"🔍 [{_i}/{total_n}] {_t} — 대본 검증·교정 중...",
                            fg="#0F766E",
                        )

                self._enqueue_ui(_mark_verifying)

                def _on_item_progress(
                    info: dict[str, Any],
                    _id: str = snap.item_id,
                    _i: int = idx,
                    _t: str = snap.title,
                ) -> None:
                    pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                    with state_lock:
                        item_prog[_id] = max(item_prog.get(_id, 0.0), pct / 100.0)
                        done_so_far = counters["ok"] + counters["err"]
                        active_now = counters["active"]
                    overall = _compute_overall_pct()

                    def _apply() -> None:
                        if self._destroyed:
                            return
                        self.adapt_progress_var.set(pct if batch_workers <= 1 else overall)
                        self._set_batch_progress_monotonic(overall)
                        if batch_workers > 1:
                            msg = f"🔍 대기열 검증 중 ({active_now}개 동시 진행 · 완료 {done_so_far}/{total_n} · {overall:.0f}%)"
                        else:
                            detail = str(info.get("detail") or "").strip()
                            msg = f"🔍 [{_i}/{total_n}] {_t} — 검증 중 ({pct:.0f}%)"
                            if detail:
                                msg += f" · {detail}"
                        self.lbl_batch_progress.configure(text=msg, fg="#0F766E")
                        self.lbl_adapt_status.configure(text=msg, fg="#0F766E")

                    self._enqueue_ui(_apply)

                try:
                    cur_text = str(snap.text or "").strip()
                    orig_ref = str(snap.original_text_backup or "")
                    if snap.script_mode == "multi":
                        cast_snap = list(resolved_casts.get(snap.item_id) or [])
                        char_snap = None
                    else:
                        cast_snap = []
                        char_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None

                    t_prof, t_map = trait_payloads.get(snap.item_id, (None, None))
                    v_res = self._run_verification_for_params(
                        adapted_text=cur_text,
                        original_text=orig_ref,
                        script_mode=snap.script_mode,
                        char_snapshot=char_snap,
                        cast_snapshot=cast_snap,
                        selected_lang=snap.language_code,
                        model_code=(snap.gemini_model_code or self._default_gemini_model_code),
                        thinking_level=(snap.thinking_level_code or self._default_thinking_level_code),
                        persona_variant=(snap.persona_variant_code or self._default_persona_variant_code),
                        info_retention=(snap.info_retention_code or self._default_info_retention_code),
                        dialogue_style=(snap.dialogue_style_code or self._default_dialogue_style_code),
                        explanation_depth=(
                            getattr(snap, "explanation_depth_code", "") or self._default_explanation_depth_code
                        ),
                        custom_instruction=snap.custom_instruction,
                        effective_engine=effective_engine,
                        apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
                        trait_profile=t_prof,
                        trait_profiles_by_char=t_map,
                        max_workers=per_file_verify_workers,
                        progress_cb=_on_item_progress,
                        cancel_event=cancel_ev,
                    )
                    corrected_str = str(getattr(v_res, "corrected_text", v_res) or "").strip()
                    summary_str = str(getattr(v_res, "summary", "") or "✅ 검증 완료").strip()
                    changed_flag = bool(getattr(v_res, "changed", corrected_str != cur_text))
                    with state_lock:
                        counters["ok"] += 1
                        if changed_flag:
                            counters["fixed"] += 1
                        item_prog[snap.item_id] = 1.0
                    overall_done = _compute_overall_pct()

                    def _mark_verified(
                        _id: str = snap.item_id,
                        _txt: str = corrected_str,
                        _prev: str = cur_text,
                        _changed: bool = changed_flag,
                        _sum: str = summary_str,
                        _res: Any = v_res,
                        _ov: float = overall_done,
                    ) -> None:
                        if self._destroyed:
                            return
                        self._running_llm_items.pop(_id, None)
                        live = self._find_batch_item(_id)
                        if live is not None and int(getattr(live, "revision", 0)) == claimed_rev:
                            live.text = _txt
                            live.is_verified = True
                            live.pre_verify_text_backup = (_prev if _changed else None)
                            live.last_verify_summary = _sum
                            live.revision += 1
                            self._batch_verify_results[_id] = _res
                            if live.status != "done":
                                live.status = "verified"
                                live.status_detail = "검증 완료"
                            self._refresh_batch_tree_row(live)
                            if self._active_batch_item_id == _id:
                                self._pre_verify_text_backup = live.pre_verify_text_backup
                                self._last_verify_result = _res
                                self.txt_preview.configure(state="normal")
                                self.txt_preview.delete("1.0", tk.END)
                                self.txt_preview.insert("1.0", _txt)
                                self._last_editor_text_snapshot = _txt.strip()
                                if live.is_adapted:
                                    self._last_adapted_text_ref = _txt.strip()
                                self._refresh_verify_result_bar(_sum)
                                self._update_text_stats()
                                self._sync_control_states()
                        elif live is not None:
                            self._restore_status_after_revision_skip(live)
                        self._set_batch_progress_monotonic(_ov)
                        self._refresh_batch_summary_and_banner()

                    self._enqueue_ui(_mark_verified)
                except SynthesisCancelledError:
                    with state_lock:
                        counters["cancelled"] = True

                    def _mark_cancel_v(_id: str = snap.item_id) -> None:
                        if self._destroyed:
                            return
                        self._running_llm_items.pop(_id, None)
                        live = self._find_batch_item(_id)
                        if live is not None:
                            if live.status != "done":
                                live.status = "cancelled"
                                live.status_detail = "검증 중지됨"
                            self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()

                    self._enqueue_ui(_mark_cancel_v)
                except Exception as exc:
                    if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                        with state_lock:
                            counters["cancelled"] = True

                        def _mark_cancel_ve(_id: str = snap.item_id) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items.pop(_id, None)
                            live = self._find_batch_item(_id)
                            if live is not None:
                                if live.status != "done":
                                    live.status = "cancelled"
                                    live.status_detail = "검증 중지됨"
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_mark_cancel_ve)
                    else:
                        with state_lock:
                            counters["err"] += 1
                            item_prog[snap.item_id] = 1.0
                        overall_err = _compute_overall_pct()
                        safe_err = f"검증 실패: {_redact_text(exc)}"

                        def _mark_err(_id: str = snap.item_id, _err: str = safe_err, _ov: float = overall_err) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items.pop(_id, None)
                            live = self._find_batch_item(_id)
                            if live is not None:
                                if live.status != "done":
                                    live.status = "error"
                                live.status_detail = _err
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()
                            self._set_batch_progress_monotonic(_ov)
                            self._log_app(f"[보이스 낭독 스튜디오 일괄 검증 오류] {_id}: {_err}")

                        self._enqueue_ui(_mark_err)
                finally:
                    with state_lock:
                        counters["active"] = max(0, counters["active"] - 1)

            if batch_workers <= 1:
                for idx, snap in enumerate(targets, start=1):
                    if cancel_ev.is_set() or self._destroyed or counters["cancelled"]:
                        counters["cancelled"] = True
                        break
                    _process_one(idx, snap)
            else:
                with ThreadPoolExecutor(max_workers=batch_workers, thread_name_prefix="VoiceReaderBatchVerify") as pool:
                    futs = [pool.submit(_process_one, idx, snap) for idx, snap in enumerate(targets, start=1)]
                    for fut in as_completed(futs):
                        try:
                            fut.result()
                        except Exception:
                            pass

            ok_cnt = int(counters["ok"])
            fixed_cnt = int(counters["fixed"])
            err_cnt = int(counters["err"])
            cancelled = bool(counters["cancelled"] or cancel_ev.is_set())

            def _finish() -> None:
                if self._destroyed:
                    return
                self._running_llm_items.clear()
                self._refresh_all_batch_tree_rows()
                if cancelled:
                    msg = f"⏹️ 대기열 검증이 중지되었습니다. (완료 {ok_cnt}/{total_n} · 교정 {fixed_cnt}개 · 실패 {err_cnt})"
                    fg = "#B45309"
                elif err_cnt > 0:
                    self.batch_progress_var.set(100.0)
                    msg = f"⚠️ 대기열 검증 완료: 성공 {ok_cnt}개 (교정 {fixed_cnt}개) · 실패 {err_cnt}개"
                    fg = "#B45309"
                else:
                    self.batch_progress_var.set(100.0)
                    msg = f"✅ 대기열 전체 검증·교정 완료! ({ok_cnt}개 점검 · {fixed_cnt}개 오류 교정)"
                    fg = "#0F766E"
                self.lbl_batch_progress.configure(text=msg, fg=fg)
                self.lbl_adapt_status.configure(text=msg, fg=fg)
                self._set_controls_batch_running(False)
                self._refresh_batch_summary_and_banner()
                self._log_app(f"[보이스 낭독 스튜디오] {msg}")

            self._enqueue_ui(_finish)

        self._batch_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioBatchVerifier",
            daemon=True,
        )
        self._batch_thread.start()
        return True

    def start_batch_adapt_and_verify(self, *, only_failed: bool = False) -> bool:
        """
        Run Gemini script adaptation followed immediately by hybrid verification & auto-fix
        across eligible queue items (parallel across files when supported), WITHOUT audio recording.
        """
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return False
        if not self._batch_items:
            messagebox.showwarning("대기열 비어 있음", "먼저 대기열에 대본을 추가해 주세요.", parent=self)
            return False

        self._save_ui_to_active_batch_item()
        targets: list[BatchScriptItem] = []
        for it in self._batch_items:
            if only_failed and it.status not in ("error", "cancelled"):
                continue
            will_adapt = bool(it.adapt_enabled and not it.is_adapted)
            will_verify = bool((it.adapt_enabled or it.is_adapted) and (will_adapt or not it.is_verified))
            if not (will_adapt or will_verify):
                continue
            targets.append(it.clone())

        if not targets:
            messagebox.showinfo(
                "각색·검증 대상 없음",
                "대기열에 각색·검증이 필요한 대본이 없습니다.\n"
                "(이미 각색·검증 완료되었거나 'AI 각색 실행'이 꺼져 있습니다.)",
                parent=self,
            )
            return False

        effective_engine = self._get_effective_engine_code()
        char_map_snap = {cid: dict(cdata) for cid, cdata in self._char_id_to_char.items()}
        trait_payloads: dict[str, tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]] = {}
        for snap in targets:
            if snap.script_mode == "multi":
                m_snap = self._resolve_verify_cast_snapshot(
                    str(snap.text or ""),
                    snap.cast_ids,
                    char_map=char_map_snap,
                    overrides=snap.speaker_mapping_overrides,
                    explicit_unmapped=snap.speaker_explicit_unmapped,
                )
                c_snap = None
            else:
                m_snap = []
                c_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None
            trait_payloads[snap.item_id] = self._snapshot_trait_payload_for_params(
                script_mode=snap.script_mode,
                char_snapshot=c_snap,
                cast_snapshot=m_snap,
                apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
            )

        cancel_ev = threading.Event()
        self._adapt_cancel_event = cancel_ev
        self._cancel_event = threading.Event()
        self.batch_progress_var.set(0.0)
        self.adapt_progress_var.set(0.0)
        total_n = len(targets)
        batch_workers = self._get_batch_llm_concurrency(total_n)
        per_file_verify_workers = 1 if batch_workers > 1 else self._get_single_file_verify_workers()
        par_hint = f" · {batch_workers}개 동시 진행" if batch_workers > 1 else ""
        self.lbl_batch_progress.configure(
            text=f"🚀 일괄 자동 (각색+검증) 시작 ({total_n}개 대본{par_hint})...",
            fg="#4338CA",
        )
        self.lbl_adapt_status.configure(
            text=f"🚀 일괄 자동 (각색+검증) 시작 ({total_n}개 대본{par_hint})...",
            fg="#4338CA",
        )
        self._log_app(f"[보이스 낭독 스튜디오] 일괄 자동 (각색+검증) 시작 ({total_n}개 대본{par_hint})")
        self._set_controls_batch_running(True, mode="adapt_verify")

        def _worker() -> None:
            state_lock = threading.Lock()
            counters = {"ok": 0, "fixed": 0, "err": 0, "cancelled": False, "active": 0}
            item_prog: dict[str, float] = {s.item_id: 0.0 for s in targets}
            highest_overall = [0.0]

            def _compute_overall_pct() -> float:
                with state_lock:
                    raw = (sum(item_prog.values()) / float(max(1, total_n))) * 100.0
                    highest_overall[0] = max(highest_overall[0], min(100.0, raw))
                    return round(highest_overall[0], 1)

            def _process_one(idx: int, snap: BatchScriptItem) -> None:
                if cancel_ev.is_set() or self._destroyed:
                    with state_lock:
                        counters["cancelled"] = True
                    return

                claimed_rev = int(getattr(snap, "revision", 0))
                with state_lock:
                    counters["active"] += 1

                current_text = str(snap.text or "").strip()
                will_adapt = bool(snap.adapt_enabled and not snap.is_adapted)
                will_verify = bool((snap.adapt_enabled or snap.is_adapted) and (will_adapt or not snap.is_verified))
                adapt_span = 0.55 if (will_adapt and will_verify) else (1.0 if will_adapt else 0.0)
                verify_base = adapt_span
                verify_span = max(0.20, 1.0 - verify_base) if will_verify else 0.0

                try:
                    # --- Step 1: Per-item Gemini Script Adaptation (always sequential per file!) ---
                    if will_adapt:
                        def _mark_adapting(_id: str = snap.item_id, _i: int = idx, _t: str = snap.title) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items[_id] = {"kind": "adapt", "revision": claimed_rev}
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "adapting"
                                live.status_detail = "각색 중..."
                                self._refresh_batch_tree_row(live)
                                if self._active_batch_item_id == _id:
                                    self._refresh_batch_summary_and_banner()
                                if batch_workers <= 1 and self.tree_batch.exists(_id):
                                    self._suppress_batch_tree_select = True
                                    try:
                                        self.tree_batch.see(_id)
                                    finally:
                                        self._suppress_batch_tree_select = False
                            if batch_workers <= 1:
                                self.adapt_progress_var.set(0.0)
                                self._set_batch_progress_monotonic(_compute_overall_pct())
                                msg = f"✨ [{_i}/{total_n}] {_t} — AI 대본 각색 중..."
                                self.lbl_batch_progress.configure(text=msg, fg="#4338CA")
                                self.lbl_adapt_status.configure(text=msg, fg="#4338CA")

                        self._enqueue_ui(_mark_adapting)

                        def _on_adapt_prog(
                            info: dict[str, Any],
                            _id: str = snap.item_id,
                            _i: int = idx,
                            _t: str = snap.title,
                            _span: float = adapt_span,
                        ) -> None:
                            pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                            with state_lock:
                                item_prog[_id] = max(item_prog.get(_id, 0.0), _span * (pct / 100.0))
                                done_so_far = counters["ok"] + counters["err"]
                                active_now = counters["active"]
                            overall = _compute_overall_pct()

                            def _apply() -> None:
                                if self._destroyed:
                                    return
                                self.adapt_progress_var.set(pct if batch_workers <= 1 else overall)
                                self._set_batch_progress_monotonic(overall)
                                if batch_workers > 1:
                                    msg = f"🚀 일괄 각색+검증 중 ({active_now}개 동시 진행 · 완료 {done_so_far}/{total_n} · {overall:.0f}%)"
                                else:
                                    detail = str(info.get("detail") or "").strip()
                                    msg = f"✨ [{_i}/{total_n}] {_t} — 각색 중 ({pct:.0f}%)"
                                    if detail:
                                        msg += f" · {detail}"
                                self.lbl_batch_progress.configure(text=msg, fg="#4338CA")
                                self.lbl_adapt_status.configure(text=msg, fg="#4338CA")

                            self._enqueue_ui(_apply)

                        try:
                            if not current_text:
                                raise ValueError("각색할 대본 내용이 비어 있습니다.")
                            if snap.script_mode == "multi":
                                cast_snap = [
                                    dict(char_map_snap[cid])
                                    for cid in snap.cast_ids
                                    if cid in char_map_snap
                                ]
                                char_snap = None
                            else:
                                cast_snap = []
                                char_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None

                            t_prof_a, t_map_a = trait_payloads.get(snap.item_id, (None, None))
                            adapted_str = self._run_adaptation_for_params(
                                raw_text=current_text,
                                script_mode=snap.script_mode,
                                char_snapshot=char_snap,
                                cast_snapshot=cast_snap,
                                selected_lang=snap.language_code,
                                model_code=(snap.gemini_model_code or self._default_gemini_model_code),
                                thinking_level=(snap.thinking_level_code or self._default_thinking_level_code),
                                persona_variant=(snap.persona_variant_code or self._default_persona_variant_code),
                                info_retention=(snap.info_retention_code or self._default_info_retention_code),
                                dialogue_style=(snap.dialogue_style_code or self._default_dialogue_style_code),
                                explanation_depth=(
                                    getattr(snap, "explanation_depth_code", "") or self._default_explanation_depth_code
                                ),
                                custom_instruction=snap.custom_instruction,
                                effective_engine=effective_engine,
                                apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
                                trait_profile=t_prof_a,
                                trait_profiles_by_char=t_map_a,
                                progress_cb=_on_adapt_prog,
                                cancel_event=cancel_ev,
                            )
                            orig_backup = snap.original_text_backup if snap.original_text_backup is not None else current_text
                            current_text = adapted_str
                            snap.text = adapted_str
                            snap.original_text_backup = orig_backup
                            snap.is_adapted = True
                            snap.is_verified = False
                            snap.pre_verify_text_backup = None
                            snap.last_verify_summary = ""

                            step1_done = threading.Event()
                            step1_accepted = [False]
                            step1_give_up = threading.Event()

                            def _sync_adapted(
                                _id: str = snap.item_id,
                                _txt: str = adapted_str,
                                _bak: str = orig_backup,
                                _expected_rev: int = claimed_rev,
                                _done_ev: threading.Event = step1_done,
                                _acc: list[bool] = step1_accepted,
                                _give_up: threading.Event = step1_give_up,
                            ) -> None:
                                try:
                                    if self._destroyed:
                                        return
                                    if cancel_ev.is_set() or _give_up.is_set():
                                        self._running_llm_items.pop(_id, None)
                                        live = self._find_batch_item(_id)
                                        if live is not None:
                                            self._restore_status_after_revision_skip(live)
                                        self._refresh_batch_summary_and_banner()
                                        return
                                    live = self._find_batch_item(_id)
                                    if live is not None and int(getattr(live, "revision", 0)) == _expected_rev:
                                        live.text = _txt
                                        live.original_text_backup = _bak
                                        live.is_adapted = True
                                        live.is_verified = False
                                        live.pre_verify_text_backup = None
                                        live.last_verify_summary = ""
                                        live.status = "adapted"
                                        live.status_detail = "각색 완료"
                                        live.revision += 1
                                        _acc[0] = True
                                        self._batch_verify_results.pop(_id, None)
                                        self._refresh_batch_tree_row(live)
                                        if self._active_batch_item_id == _id:
                                            self._load_batch_item_to_ui(live)
                                    else:
                                        self._running_llm_items.pop(_id, None)
                                        if live is not None:
                                            self._restore_status_after_revision_skip(live)
                                    self._refresh_batch_summary_and_banner()
                                finally:
                                    _done_ev.set()

                            self._enqueue_ui(_sync_adapted)
                            step1_deadline = time.monotonic() + 5.0
                            while not step1_done.is_set():
                                if cancel_ev.is_set() or self._destroyed or time.monotonic() >= step1_deadline:
                                    step1_give_up.set()
                                    break
                                step1_done.wait(timeout=0.05)

                            if not step1_accepted[0]:
                                if cancel_ev.is_set():
                                    with state_lock:
                                        counters["cancelled"] = True
                                else:
                                    with state_lock:
                                        item_prog[snap.item_id] = 1.0
                                overall_skip = _compute_overall_pct()

                                def _clear_step1_skip(_id: str = snap.item_id, _ov: float = overall_skip) -> None:
                                    if self._destroyed:
                                        return
                                    self._running_llm_items.pop(_id, None)
                                    live = self._find_batch_item(_id)
                                    if live is not None:
                                        self._restore_status_after_revision_skip(live)
                                    self._set_batch_progress_monotonic(_ov)
                                    self._refresh_batch_summary_and_banner()

                                self._enqueue_ui(_clear_step1_skip)
                                return

                            claimed_rev += 1
                        except SynthesisCancelledError:
                            with state_lock:
                                counters["cancelled"] = True

                            def _mark_cancel_a(_id: str = snap.item_id) -> None:
                                if self._destroyed:
                                    return
                                self._running_llm_items.pop(_id, None)
                                live = self._find_batch_item(_id)
                                if live is not None:
                                    live.status = "cancelled"
                                    live.status_detail = "각색 중지됨"
                                    self._refresh_batch_tree_row(live)
                                    self._refresh_batch_summary_and_banner()

                            self._enqueue_ui(_mark_cancel_a)
                            return
                        except Exception as exc:
                            if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                                with state_lock:
                                    counters["cancelled"] = True

                                def _mark_cancel_ae(_id: str = snap.item_id) -> None:
                                    if self._destroyed:
                                        return
                                    self._running_llm_items.pop(_id, None)
                                    live = self._find_batch_item(_id)
                                    if live is not None:
                                        live.status = "cancelled"
                                        live.status_detail = "각색 중지됨"
                                        self._refresh_batch_tree_row(live)
                                        self._refresh_batch_summary_and_banner()

                                self._enqueue_ui(_mark_cancel_ae)
                                return

                            with state_lock:
                                counters["err"] += 1
                                item_prog[snap.item_id] = 1.0
                            overall_err = _compute_overall_pct()
                            safe_err = f"각색 실패: {_redact_text(exc)}"

                            def _mark_err_a(_id: str = snap.item_id, _err: str = safe_err, _ov: float = overall_err) -> None:
                                if self._destroyed:
                                    return
                                self._running_llm_items.pop(_id, None)
                                live = self._find_batch_item(_id)
                                if live is not None:
                                    live.status = "error"
                                    live.status_detail = _err
                                    self._refresh_batch_tree_row(live)
                                    self._refresh_batch_summary_and_banner()
                                self._set_batch_progress_monotonic(_ov)
                                self._log_app(f"[보이스 낭독 스튜디오 일괄 각색+검증 오류] {_id}: {_err}")

                            self._enqueue_ui(_mark_err_a)
                            return

                    if cancel_ev.is_set() or self._destroyed:
                        with state_lock:
                            counters["cancelled"] = True

                        def _clear_mid_cancel(_id: str = snap.item_id) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items.pop(_id, None)
                            live = self._find_batch_item(_id)
                            if live is not None:
                                self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_clear_mid_cancel)
                        return

                    # --- Step 2: Per-item Hybrid Script Verification & Auto-Fix ---
                    if will_verify:
                        def _mark_verifying(
                            _id: str = snap.item_id,
                            _i: int = idx,
                            _t: str = snap.title,
                            _base: float = verify_base,
                        ) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items[_id] = {"kind": "verify", "revision": claimed_rev}
                            live = self._find_batch_item(_id)
                            if live is not None:
                                if live.status != "done":
                                    live.status = "verifying"
                                    live.status_detail = "검증 중..."
                                self._refresh_batch_tree_row(live)
                                if self._active_batch_item_id == _id:
                                    self._refresh_batch_summary_and_banner()
                                if batch_workers <= 1 and self.tree_batch.exists(_id):
                                    self._suppress_batch_tree_select = True
                                    try:
                                        self.tree_batch.see(_id)
                                    finally:
                                        self._suppress_batch_tree_select = False
                            if batch_workers <= 1:
                                self.adapt_progress_var.set(0.0)
                                self._set_batch_progress_monotonic(_compute_overall_pct())
                                msg = f"🔍 [{_i}/{total_n}] {_t} — 대본 검증·교정 중..."
                                self.lbl_batch_progress.configure(text=msg, fg="#0F766E")
                                self.lbl_adapt_status.configure(text=msg, fg="#0F766E")

                        self._enqueue_ui(_mark_verifying)

                        def _on_verify_prog(
                            info: dict[str, Any],
                            _id: str = snap.item_id,
                            _i: int = idx,
                            _t: str = snap.title,
                            _base: float = verify_base,
                            _span: float = verify_span,
                        ) -> None:
                            pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                            with state_lock:
                                item_prog[_id] = max(item_prog.get(_id, 0.0), _base + _span * (pct / 100.0))
                                done_so_far = counters["ok"] + counters["err"]
                                active_now = counters["active"]
                            overall = _compute_overall_pct()

                            def _apply() -> None:
                                if self._destroyed:
                                    return
                                self.adapt_progress_var.set(pct if batch_workers <= 1 else overall)
                                self._set_batch_progress_monotonic(overall)
                                if batch_workers > 1:
                                    msg = f"🚀 일괄 각색+검증 중 ({active_now}개 동시 진행 · 완료 {done_so_far}/{total_n} · {overall:.0f}%)"
                                else:
                                    detail = str(info.get("detail") or "").strip()
                                    msg = f"🔍 [{_i}/{total_n}] {_t} — 검증 중 ({pct:.0f}%)"
                                    if detail:
                                        msg += f" · {detail}"
                                self.lbl_batch_progress.configure(text=msg, fg="#0F766E")
                                self.lbl_adapt_status.configure(text=msg, fg="#0F766E")

                            self._enqueue_ui(_apply)

                        try:
                            if not current_text:
                                raise ValueError("검증할 대본 내용이 비어 있습니다.")
                            if snap.script_mode == "multi":
                                cast_snap_v = self._resolve_verify_cast_snapshot(
                                    current_text,
                                    snap.cast_ids,
                                    char_map=char_map_snap,
                                    overrides=snap.speaker_mapping_overrides,
                                    explicit_unmapped=snap.speaker_explicit_unmapped,
                                )
                                char_snap_v = None
                            else:
                                cast_snap_v = []
                                char_snap_v = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None

                            t_prof_v, t_map_v = trait_payloads.get(snap.item_id, (None, None))
                            v_res = self._run_verification_for_params(
                                adapted_text=current_text,
                                original_text=str(snap.original_text_backup or ""),
                                script_mode=snap.script_mode,
                                char_snapshot=char_snap_v,
                                cast_snapshot=cast_snap_v,
                                selected_lang=snap.language_code,
                                model_code=(snap.gemini_model_code or self._default_gemini_model_code),
                                thinking_level=(snap.thinking_level_code or self._default_thinking_level_code),
                                persona_variant=(snap.persona_variant_code or self._default_persona_variant_code),
                                info_retention=(snap.info_retention_code or self._default_info_retention_code),
                                dialogue_style=(snap.dialogue_style_code or self._default_dialogue_style_code),
                                explanation_depth=(
                                    getattr(snap, "explanation_depth_code", "") or self._default_explanation_depth_code
                                ),
                                custom_instruction=snap.custom_instruction,
                                effective_engine=effective_engine,
                                apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
                                trait_profile=t_prof_v,
                                trait_profiles_by_char=t_map_v,
                                max_workers=per_file_verify_workers,
                                progress_cb=_on_verify_prog,
                                cancel_event=cancel_ev,
                            )
                            corrected_str = str(getattr(v_res, "corrected_text", v_res) or "").strip() or current_text
                            summary_str = str(getattr(v_res, "summary", "") or "✅ 검증 완료").strip()
                            changed_flag = bool(getattr(v_res, "changed", corrected_str != current_text))
                            prev_before_verify = current_text
                            current_text = corrected_str
                            snap.text = corrected_str
                            snap.is_verified = True
                            snap.pre_verify_text_backup = (prev_before_verify if changed_flag else None)
                            snap.last_verify_summary = summary_str
                            with state_lock:
                                if changed_flag:
                                    counters["fixed"] += 1
                                counters["ok"] += 1
                                item_prog[snap.item_id] = 1.0
                            overall_done = _compute_overall_pct()

                            def _sync_verified(
                                _id: str = snap.item_id,
                                _txt: str = corrected_str,
                                _prev: str = prev_before_verify,
                                _changed: bool = changed_flag,
                                _sum: str = summary_str,
                                _res: Any = v_res,
                                _expected_rev: int = claimed_rev,
                                _ov: float = overall_done,
                            ) -> None:
                                if self._destroyed:
                                    return
                                self._running_llm_items.pop(_id, None)
                                live = self._find_batch_item(_id)
                                if live is not None and int(getattr(live, "revision", 0)) == _expected_rev:
                                    live.text = _txt
                                    live.is_verified = True
                                    live.pre_verify_text_backup = (_prev if _changed else None)
                                    live.last_verify_summary = _sum
                                    live.revision += 1
                                    self._batch_verify_results[_id] = _res
                                    if live.status != "done":
                                        live.status = "verified"
                                        live.status_detail = "검증 완료"
                                    self._refresh_batch_tree_row(live)
                                    if self._active_batch_item_id == _id:
                                        self._pre_verify_text_backup = live.pre_verify_text_backup
                                        self._last_verify_result = _res
                                        self.txt_preview.configure(state="normal")
                                        self.txt_preview.delete("1.0", tk.END)
                                        self.txt_preview.insert("1.0", _txt)
                                        self._last_editor_text_snapshot = _txt.strip()
                                        if live.is_adapted:
                                            self._last_adapted_text_ref = _txt.strip()
                                        self._refresh_verify_result_bar(_sum)
                                        self._update_text_stats()
                                        self._sync_control_states()
                                elif live is not None:
                                    self._restore_status_after_revision_skip(live)
                                self._set_batch_progress_monotonic(_ov)
                                self._refresh_batch_summary_and_banner()

                            self._enqueue_ui(_sync_verified)
                        except SynthesisCancelledError:
                            with state_lock:
                                counters["cancelled"] = True

                            def _mark_cancel_v(_id: str = snap.item_id) -> None:
                                if self._destroyed:
                                    return
                                self._running_llm_items.pop(_id, None)
                                live = self._find_batch_item(_id)
                                if live is not None:
                                    if live.status != "done":
                                        live.status = "cancelled"
                                        live.status_detail = "검증 중지됨"
                                    self._refresh_batch_tree_row(live)
                                    self._refresh_batch_summary_and_banner()

                            self._enqueue_ui(_mark_cancel_v)
                            return
                        except Exception as exc:
                            if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                                with state_lock:
                                    counters["cancelled"] = True

                                def _mark_cancel_ve(_id: str = snap.item_id) -> None:
                                    if self._destroyed:
                                        return
                                    self._running_llm_items.pop(_id, None)
                                    live = self._find_batch_item(_id)
                                    if live is not None:
                                        if live.status != "done":
                                            live.status = "cancelled"
                                            live.status_detail = "검증 중지됨"
                                        self._refresh_batch_tree_row(live)
                                        self._refresh_batch_summary_and_banner()

                                self._enqueue_ui(_mark_cancel_ve)
                                return

                            with state_lock:
                                counters["err"] += 1
                                item_prog[snap.item_id] = 1.0
                            overall_err = _compute_overall_pct()
                            safe_err = f"검증 실패: {_redact_text(exc)}"

                            def _mark_err_v(_id: str = snap.item_id, _err: str = safe_err, _ov: float = overall_err) -> None:
                                if self._destroyed:
                                    return
                                self._running_llm_items.pop(_id, None)
                                live = self._find_batch_item(_id)
                                if live is not None:
                                    if live.status != "done":
                                        live.status = "error"
                                    live.status_detail = _err
                                    self._refresh_batch_tree_row(live)
                                    self._refresh_batch_summary_and_banner()
                                self._set_batch_progress_monotonic(_ov)
                                self._log_app(f"[보이스 낭독 스튜디오 일괄 검증 오류] {_id}: {_err}")

                            self._enqueue_ui(_mark_err_v)
                            return
                    else:
                        with state_lock:
                            counters["ok"] += 1
                            item_prog[snap.item_id] = 1.0

                        def _clear_adapt_only(_id: str = snap.item_id) -> None:
                            if self._destroyed:
                                return
                            self._running_llm_items.pop(_id, None)
                            live = self._find_batch_item(_id)
                            if live is not None:
                                self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_clear_adapt_only)
                finally:
                    with state_lock:
                        counters["active"] = max(0, counters["active"] - 1)

            if batch_workers <= 1:
                for idx, snap in enumerate(targets, start=1):
                    if cancel_ev.is_set() or self._destroyed or counters["cancelled"]:
                        counters["cancelled"] = True
                        break
                    _process_one(idx, snap)
            else:
                with ThreadPoolExecutor(max_workers=batch_workers, thread_name_prefix="VoiceReaderBatchAV") as pool:
                    futs = [pool.submit(_process_one, idx, snap) for idx, snap in enumerate(targets, start=1)]
                    for fut in as_completed(futs):
                        try:
                            fut.result()
                        except Exception:
                            pass

            ok_cnt = int(counters["ok"])
            fixed_cnt = int(counters["fixed"])
            err_cnt = int(counters["err"])
            cancelled = bool(counters["cancelled"] or cancel_ev.is_set())

            def _finish() -> None:
                if self._destroyed:
                    return
                self._running_llm_items.clear()
                self._refresh_all_batch_tree_rows()
                if cancelled:
                    msg = f"⏹️ 일괄 자동 (각색+검증)이 중지되었습니다. (완료 {ok_cnt}/{total_n} · 교정 {fixed_cnt}개 · 실패 {err_cnt})"
                    fg = "#B45309"
                elif err_cnt > 0:
                    self.batch_progress_var.set(100.0)
                    msg = (
                        f"⚠️ 일괄 자동 (각색+검증) 완료: 성공 {ok_cnt}개 (교정 {fixed_cnt}개) · 실패 {err_cnt}개 — "
                        "실패 항목을 확인 후 [🔁 실패 항목만 재시도]로 다시 처리할 수 있습니다."
                    )
                    fg = "#B45309"
                else:
                    self.batch_progress_var.set(100.0)
                    self.adapt_progress_var.set(100.0)
                    msg = (
                        f"✅ 일괄 자동 (각색+검증) 완료! ({ok_cnt}개 처리 · {fixed_cnt}개 오류 교정) — "
                        "대본을 확인·저장하거나 [🎙️ 대기열 전체 녹음]을 눌러 주세요."
                    )
                    fg = "#0F766E"
                self.lbl_batch_progress.configure(text=msg, fg=fg)
                self.lbl_adapt_status.configure(text=msg, fg=fg)
                self._set_controls_batch_running(False)
                self._refresh_batch_summary_and_banner()
                self._log_app(f"[보이스 낭독 스튜디오] {msg}")

            self._enqueue_ui(_finish)

        self._batch_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioBatchAdaptVerify",
            daemon=True,
        )
        self._batch_thread.start()
        return True

    def start_batch_synthesis(
        self,
        output_dir: str | Path,
        *,
        only_failed: bool = False,
        include_adapt: bool = False,
        include_verify: bool | None = None,
    ) -> bool:
        """
        Sequentially process batch items into `output_dir` with auto-generated filenames.

        - When `include_adapt=True`, each item with `adapt_enabled=True` and `is_adapted=False`
          is adapted via Gemini with its own per-script adaptation config right before verification/synthesis.
        - When `include_verify` is `True` (or omitted while `include_adapt=True`), each adapted/adapt-enabled
          item that is not yet verified (`is_verified=False`) runs hybrid local + Gemini verification & auto-fix
          before audio synthesis.
        - Per-item errors are isolated (`status="error"`) and the batch continues to the next item.
        - Fatal Colab/Drama 3 disconnects preserve checkpoints and pause remaining untouched items.
        - Optional Drama 3 GPU auto-return triggers ONCE after the entire batch succeeds cleanly.
        """
        if self._is_batch_running or self._is_generating or self._is_adapting or self._is_verifying:
            return False
        if not self._batch_items:
            messagebox.showwarning("대기열 비어 있음", "먼저 대기열에 대본을 추가해 주세요.", parent=self)
            return False

        self._save_ui_to_active_batch_item()
        targets: list[BatchScriptItem] = []
        for it in self._batch_items:
            if only_failed:
                if it.status in ("error", "cancelled"):
                    targets.append(it.clone())
            else:
                if it.status != "done":
                    targets.append(it.clone())

        if not targets:
            messagebox.showinfo(
                "처리할 대본 없음",
                "대기열에 녹음할 대본이 없습니다.",
                parent=self,
            )
            return False

        out_dir = Path(output_dir)
        engine_pref = self._get_selected_engine_pref()
        wants_drama3 = engine_pref == "colab_drama3" and self._has_drama3
        wants_colab = self._has_colab_s2pro and (not wants_drama3) and (
            (engine_pref == "colab_s2pro")
            or (engine_pref == "auto" and self._is_app_colab_enabled())
        )
        effective_engine = self._get_effective_engine_code()
        drama3_native_multispk = wants_drama3 and self._is_drama3_native_multispeaker_supported()
        chosen_fmt = _normalize_output_format(self.output_format_var.get().strip().lower())
        drama3_auto_return = bool(self._drama3_auto_return_flag)

        drama3_single_fn = getattr(self.app, "synthesize_drama3_chunk_pcm", None) or getattr(
            self.app, "synthesize_colab_drama3_studio_chunk", None
        )
        drama3_multi_fn = getattr(self.app, "synthesize_drama3_multispk_scene_pcm", None)
        synth_method = getattr(self.app, "synthesize_text_chunk_pcm", None)

        has_multi_target = any(it.script_mode == "multi" for it in targets)
        has_single_target = any(it.script_mode != "multi" for it in targets)
        if wants_drama3:
            if has_multi_target and drama3_native_multispk and not callable(drama3_multi_fn):
                messagebox.showerror(
                    "Drama 3 엔진 준비 안 됨",
                    "현재 앱 인스턴스에 Drama 3 다중 화자 인터페이스(synthesize_drama3_multispk_scene_pcm)가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return False
            if (has_single_target or (has_multi_target and not drama3_native_multispk)) and not callable(drama3_single_fn):
                messagebox.showerror(
                    "Drama 3 엔진 준비 안 됨",
                    "현재 앱 인스턴스에 Drama 3 합성 인터페이스(synthesize_drama3_chunk_pcm)가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return False
        else:
            if not callable(synth_method):
                messagebox.showerror(
                    "엔진 준비 안 됨",
                    "현재 앱 인스턴스에 음성 합성 인터페이스(synthesize_text_chunk_pcm)가 연결되어 있지 않습니다.",
                    parent=self,
                )
                return False

        self._last_batch_output_dir = out_dir
        self._stop_preview_playback()
        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        self._adapt_cancel_event = cancel_ev
        self.batch_progress_var.set(0.0)
        if hasattr(self, "_ensure_footer_progress_bar_visible"):
            self._ensure_footer_progress_bar_visible()
        self.progress_var.set(0.0)
        eff_verify = bool(include_adapt) if include_verify is None else bool(include_verify)
        if include_adapt and eff_verify:
            mode_lbl = "일괄 자동 (각색+검증+녹음)"
        elif include_adapt:
            mode_lbl = "일괄 자동 (각색+녹음)"
        elif eff_verify:
            mode_lbl = "일괄 자동 (검증+녹음)"
        else:
            mode_lbl = "대기열 전체 녹음"
        engine_display = self._get_effective_engine_display_name(engine_pref)
        self.lbl_batch_progress.configure(
            text=f"🚀 {mode_lbl} 시작 ({len(targets)}개 대본 · {engine_display} → {out_dir.name})",
            fg="#0F766E",
        )
        self.lbl_progress_status.configure(
            text=f"🚀 {mode_lbl} 준비 중 ({len(targets)}개 대본 · {engine_display})...",
            fg="#0F766E",
        )
        self._log_app(
            f"[보이스 낭독 스튜디오] {mode_lbl} 시작 ({len(targets)}개 대본 · 엔진: {engine_display} · 저장 폴더: {out_dir.name})"
        )
        prev_batch_run_mode = str(getattr(self, "_last_batch_run_mode", "") or "")
        self._set_controls_batch_running(True, mode=("auto" if (include_adapt or eff_verify) else "synth"))

        if wants_drama3:
            silent_reconnect_fn = self._build_silent_drama3_reconnect_hook(cancel_ev)
            drama3_timeout_wait_fn = self._build_drama3_timeout_wait_hook(cancel_ev)
        elif wants_colab:
            silent_reconnect_fn = self._build_silent_colab_reconnect_hook(cancel_ev)
            drama3_timeout_wait_fn = None
        else:
            silent_reconnect_fn = None
            drama3_timeout_wait_fn = None

        should_preflight_drama3 = wants_drama3
        should_preflight_s2pro = wants_colab and self._supports_live_colab_probe()
        ckpt_dir_override = self._checkpoint_dir_override
        char_map_snap = {cid: dict(cdata) for cid, cdata in self._char_id_to_char.items()}
        trait_payloads: dict[str, tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]] = {}
        for snap in targets:
            if snap.script_mode == "multi":
                m_snap = self._resolve_verify_cast_snapshot(
                    str(snap.text or ""),
                    snap.cast_ids,
                    char_map=char_map_snap,
                    overrides=snap.speaker_mapping_overrides,
                    explicit_unmapped=snap.speaker_explicit_unmapped,
                )
                c_snap = None
            else:
                m_snap = []
                c_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None
            trait_payloads[snap.item_id] = self._snapshot_trait_payload_for_params(
                script_mode=snap.script_mode,
                char_snapshot=c_snap,
                cast_snapshot=m_snap,
                apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
            )
        total_n = len(targets)
        single_verify_workers = self._get_single_file_verify_workers()

        def _worker() -> None:
            ok_cnt = 0
            err_cnt = 0
            cancelled = False
            server_aborted = False
            server_abort_reason = ""
            last_saved_path: Path | None = None
            reserved_paths: set[str] = set()
            preflight_verified = False
            preflight_aborted = False
            used_engines: list[str] = []

            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except Exception as mkdir_exc:
                safe_err = _redact_text(mkdir_exc)

                def _on_dir_err() -> None:
                    if self._destroyed:
                        return
                    self._last_batch_run_mode = prev_batch_run_mode
                    msg = f"❌ 저장 폴더 생성 실패: {safe_err}"
                    self.lbl_batch_progress.configure(text=msg, fg="#DC2626")
                    self.lbl_progress_status.configure(text=msg, fg="#DC2626")
                    self._set_controls_batch_running(False)

                self._enqueue_ui(_on_dir_err)
                return

            # P2-10 fix: Pre-flight TTS server check BEFORE spending minutes on Gemini adapt/verify!
            if not preflight_verified and not (cancel_ev.is_set() or self._destroyed):
                if should_preflight_drama3:
                    d3_status = self._fetch_drama3_live_status(force_refresh=True)
                    self.notify_drama3_status_changed(d3_status)
                    if cancel_ev.is_set():
                        cancelled = True
                    elif d3_status.get("state") != "connected":
                        server_aborted = True
                        server_abort_reason = format_colab_error_reason_korean(
                            d3_status.get("message")
                            or (
                                "Colab Drama 3 서버가 아직 연결되어 있지 않습니다."
                                if d3_status.get("state") == "unconfigured"
                                else "Colab Drama 3 서버가 오프라인이거나 터널이 만료되었습니다."
                            )
                        )
                        self._enqueue_ui(lambda: self._set_drama3_bar_visible(True))
                elif should_preflight_s2pro:
                    live_status = self._fetch_colab_live_status(force_check=True)
                    self.notify_colab_status_changed(live_status)
                    if cancel_ev.is_set():
                        cancelled = True
                    else:
                        if (
                            live_status.get("state") == "offline"
                            and str(live_status.get("error_kind") or "").strip().lower() not in ("auth", "unconfigured", "config")
                            and callable(silent_reconnect_fn)
                        ):
                            try:
                                rc_ok, _rc_msg = silent_reconnect_fn(
                                    timeout_sec=min(15.0, DEFAULT_RECONNECT_TIMEOUT_SEC),
                                    cancel_event=cancel_ev,
                                    allow_interactive_launcher=False,
                                )
                            except Exception:
                                rc_ok = False
                            if cancel_ev.is_set():
                                cancelled = True
                            elif rc_ok:
                                live_status = self._fetch_colab_live_status(force_check=True)
                                self.notify_colab_status_changed(live_status)
                        if (not cancelled) and live_status.get("state") != "connected":
                            server_aborted = True
                            server_abort_reason = format_colab_error_reason_korean(
                                live_status.get("message")
                                or (
                                    "Colab S2-Pro 서버 주소가 설정되어 있지 않습니다."
                                    if live_status.get("state") == "unconfigured"
                                    else "Colab 서버가 꺼져 있거나 터널이 만료되었습니다."
                                )
                            )
                if not cancelled and not server_aborted:
                    preflight_verified = True
                else:
                    preflight_aborted = True

            for idx, snap in enumerate(targets, start=1):
                if cancelled or server_aborted:
                    break
                if cancel_ev.is_set() or self._destroyed:
                    cancelled = True
                    break

                current_text = str(snap.text or "").strip()
                item_dest_path: Path | None = None
                item_spec: dict[str, Any] | None = None

                will_adapt = bool(include_adapt and snap.adapt_enabled and not snap.is_adapted)
                will_verify = bool(eff_verify and (snap.adapt_enabled or snap.is_adapted) and (will_adapt or not snap.is_verified))
                adapt_span = 0.30 if (will_adapt and will_verify) else (0.50 if will_adapt else 0.0)
                verify_base = adapt_span
                verify_span = 0.25 if (will_adapt and will_verify) else (0.30 if will_verify else 0.0)
                synth_base = verify_base + verify_span
                synth_span = max(0.20, 1.0 - synth_base)

                # --- Step A (Optional): Per-item Gemini Script Adaptation ---
                if will_adapt:
                    def _mark_adapting(_id: str = snap.item_id, _i: int = idx, _t: str = snap.title) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "adapting"
                            live.status_detail = "각색 중..."
                            self._refresh_batch_tree_row(live)
                            if self._active_batch_item_id == _id:
                                self._refresh_batch_summary_and_banner()
                            if self.tree_batch.exists(_id):
                                self._suppress_batch_tree_select = True
                                try:
                                    self.tree_batch.see(_id)
                                finally:
                                    self._suppress_batch_tree_select = False
                        self.adapt_progress_var.set(0.0)
                        self.lbl_batch_progress.configure(
                            text=f"✨ [{_i}/{total_n}] {_t} — AI 대본 각색 중...",
                            fg="#4338CA",
                        )
                        self.lbl_progress_status.configure(
                            text=f"✨ [{_i}/{total_n}] {_t} — AI 대본 각색 중...",
                            fg="#4338CA",
                        )

                    self._enqueue_ui(_mark_adapting)

                    def _on_adapt_prog(
                        info: dict[str, Any],
                        _i: int = idx,
                        _t: str = snap.title,
                        _span: float = adapt_span,
                    ) -> None:
                        def _apply() -> None:
                            if self._destroyed:
                                return
                            pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                            self.adapt_progress_var.set(pct)
                            overall = (((_i - 1) + _span * (pct / 100.0)) / float(total_n)) * 100.0
                            self.batch_progress_var.set(round(overall, 1))
                            self.lbl_batch_progress.configure(
                                text=f"✨ [{_i}/{total_n}] {_t} — 각색 중 ({pct:.0f}%)",
                                fg="#4338CA",
                            )

                        self._enqueue_ui(_apply)

                    try:
                        if not current_text:
                            raise ValueError("각색할 대본 내용이 비어 있습니다.")
                        if snap.script_mode == "multi":
                            cast_snap = [
                                dict(char_map_snap[cid])
                                for cid in snap.cast_ids
                                if cid in char_map_snap
                            ]
                            char_snap = None
                        else:
                            cast_snap = []
                            char_snap = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None

                        t_prof_a, t_map_a = trait_payloads.get(snap.item_id, (None, None))
                        adapted_str = self._run_adaptation_for_params(
                            raw_text=current_text,
                            script_mode=snap.script_mode,
                            char_snapshot=char_snap,
                            cast_snapshot=cast_snap,
                            selected_lang=snap.language_code,
                            model_code=(snap.gemini_model_code or self._default_gemini_model_code),
                            thinking_level=(snap.thinking_level_code or self._default_thinking_level_code),
                            persona_variant=(snap.persona_variant_code or self._default_persona_variant_code),
                            info_retention=(snap.info_retention_code or self._default_info_retention_code),
                            dialogue_style=(snap.dialogue_style_code or self._default_dialogue_style_code),
                            explanation_depth=(
                                getattr(snap, "explanation_depth_code", "") or self._default_explanation_depth_code
                            ),
                            custom_instruction=snap.custom_instruction,
                            effective_engine=effective_engine,
                            apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
                            trait_profile=t_prof_a,
                            trait_profiles_by_char=t_map_a,
                            progress_cb=_on_adapt_prog,
                            cancel_event=cancel_ev,
                        )
                        orig_backup = snap.original_text_backup if snap.original_text_backup is not None else current_text
                        current_text = adapted_str
                        snap.text = adapted_str
                        snap.original_text_backup = orig_backup
                        snap.is_adapted = True
                        snap.is_verified = False
                        snap.pre_verify_text_backup = None
                        snap.last_verify_summary = ""

                        def _sync_adapted(
                            _id: str = snap.item_id,
                            _txt: str = adapted_str,
                            _bak: str = orig_backup,
                        ) -> None:
                            if self._destroyed:
                                return
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.text = _txt
                                live.original_text_backup = _bak
                                live.is_adapted = True
                                live.is_verified = False
                                live.pre_verify_text_backup = None
                                live.last_verify_summary = ""
                                live.status = "adapted"
                                live.status_detail = "각색 완료"
                                self._batch_verify_results.pop(_id, None)
                                self._refresh_batch_tree_row(live)
                                if self._active_batch_item_id == _id:
                                    self._load_batch_item_to_ui(live)
                            self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_sync_adapted)
                    except SynthesisCancelledError:
                        cancelled = True

                        def _mark_cancel_a(_id: str = snap.item_id) -> None:
                            if self._destroyed:
                                return
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "cancelled"
                                live.status_detail = "각색 중지됨"
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_mark_cancel_a)
                        break
                    except Exception as exc:
                        if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                            cancelled = True

                            def _mark_cancel_ae(_id: str = snap.item_id) -> None:
                                if self._destroyed:
                                    return
                                live = self._find_batch_item(_id)
                                if live is not None:
                                    live.status = "cancelled"
                                    live.status_detail = "각색 중지됨"
                                    self._refresh_batch_tree_row(live)
                                    self._refresh_batch_summary_and_banner()

                            self._enqueue_ui(_mark_cancel_ae)
                            break

                        err_cnt += 1
                        safe_err = f"각색 실패: {_redact_text(exc)}"

                        def _mark_err_a(_id: str = snap.item_id, _err: str = safe_err, _i: int = idx) -> None:
                            if self._destroyed:
                                return
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "error"
                                live.status_detail = _err
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()
                            self.batch_progress_var.set(round((_i / float(total_n)) * 100.0, 1))
                            self._log_app(f"[보이스 낭독 스튜디오 일괄 오류] {_id}: {_err}")

                        self._enqueue_ui(_mark_err_a)
                        continue

                if cancel_ev.is_set() or self._destroyed:
                    cancelled = True
                    break

                # --- Step A2 (Optional): Per-item Hybrid Script Verification & Auto-Fix ---
                if will_verify:
                    def _mark_verifying(
                        _id: str = snap.item_id,
                        _i: int = idx,
                        _t: str = snap.title,
                        _base: float = verify_base,
                    ) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "verifying"
                            live.status_detail = "검증 중..."
                            self._refresh_batch_tree_row(live)
                            if self._active_batch_item_id == _id:
                                self._refresh_batch_summary_and_banner()
                            if self.tree_batch.exists(_id):
                                self._suppress_batch_tree_select = True
                                try:
                                    self.tree_batch.see(_id)
                                finally:
                                    self._suppress_batch_tree_select = False
                        self.adapt_progress_var.set(0.0)
                        overall = (((_i - 1) + _base) / float(total_n)) * 100.0
                        self.batch_progress_var.set(round(overall, 1))
                        self.lbl_batch_progress.configure(
                            text=f"🔍 [{_i}/{total_n}] {_t} — 대본 검증·교정 중...",
                            fg="#0F766E",
                        )
                        self.lbl_progress_status.configure(
                            text=f"🔍 [{_i}/{total_n}] {_t} — 대본 검증·교정 중...",
                            fg="#0F766E",
                        )

                    self._enqueue_ui(_mark_verifying)

                    def _on_verify_prog(
                        info: dict[str, Any],
                        _i: int = idx,
                        _t: str = snap.title,
                        _base: float = verify_base,
                        _span: float = verify_span,
                    ) -> None:
                        def _apply() -> None:
                            if self._destroyed:
                                return
                            pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                            self.adapt_progress_var.set(pct)
                            overall = (((_i - 1) + _base + _span * (pct / 100.0)) / float(total_n)) * 100.0
                            self.batch_progress_var.set(round(overall, 1))
                            detail = str(info.get("detail") or "").strip()
                            msg = f"🔍 [{_i}/{total_n}] {_t} — 검증 중 ({pct:.0f}%)"
                            if detail:
                                msg += f" · {detail}"
                            self.lbl_batch_progress.configure(text=msg, fg="#0F766E")
                            self.lbl_progress_status.configure(text=msg, fg="#0F766E")

                        self._enqueue_ui(_apply)

                    try:
                        if not current_text:
                            raise ValueError("검증할 대본 내용이 비어 있습니다.")
                        if snap.script_mode == "multi":
                            cast_snap_v = self._resolve_verify_cast_snapshot(
                                current_text,
                                snap.cast_ids,
                                char_map=char_map_snap,
                                overrides=snap.speaker_mapping_overrides,
                                explicit_unmapped=snap.speaker_explicit_unmapped,
                            )
                            char_snap_v = None
                        else:
                            cast_snap_v = []
                            char_snap_v = dict(char_map_snap[snap.char_id]) if snap.char_id in char_map_snap else None

                        t_prof_v, t_map_v = trait_payloads.get(snap.item_id, (None, None))
                        v_res = self._run_verification_for_params(
                            adapted_text=current_text,
                            original_text=str(snap.original_text_backup or ""),
                            script_mode=snap.script_mode,
                            char_snapshot=char_snap_v,
                            cast_snapshot=cast_snap_v,
                            selected_lang=snap.language_code,
                            model_code=(snap.gemini_model_code or self._default_gemini_model_code),
                            thinking_level=(snap.thinking_level_code or self._default_thinking_level_code),
                            persona_variant=(snap.persona_variant_code or self._default_persona_variant_code),
                            info_retention=(snap.info_retention_code or self._default_info_retention_code),
                            dialogue_style=(snap.dialogue_style_code or self._default_dialogue_style_code),
                            explanation_depth=(
                                getattr(snap, "explanation_depth_code", "") or self._default_explanation_depth_code
                            ),
                            custom_instruction=snap.custom_instruction,
                            effective_engine=effective_engine,
                            apply_trait_weights=bool(getattr(snap, "apply_trait_weights", True)),
                            trait_profile=t_prof_v,
                            trait_profiles_by_char=t_map_v,
                            max_workers=single_verify_workers,
                            progress_cb=_on_verify_prog,
                            cancel_event=cancel_ev,
                        )
                        corrected_str = str(getattr(v_res, "corrected_text", v_res) or "").strip() or current_text
                        summary_str = str(getattr(v_res, "summary", "") or "✅ 검증 완료").strip()
                        changed_flag = bool(getattr(v_res, "changed", corrected_str != current_text))
                        prev_before_verify = current_text
                        current_text = corrected_str
                        snap.text = corrected_str
                        snap.is_verified = True
                        snap.pre_verify_text_backup = (prev_before_verify if changed_flag else None)
                        snap.last_verify_summary = summary_str

                        def _sync_verified(
                            _id: str = snap.item_id,
                            _txt: str = corrected_str,
                            _prev: str = prev_before_verify,
                            _changed: bool = changed_flag,
                            _sum: str = summary_str,
                            _res: Any = v_res,
                        ) -> None:
                            if self._destroyed:
                                return
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.text = _txt
                                live.is_verified = True
                                live.pre_verify_text_backup = (_prev if _changed else None)
                                live.last_verify_summary = _sum
                                live.status = "verified"
                                live.status_detail = "검증 완료"
                                self._batch_verify_results[_id] = _res
                                self._refresh_batch_tree_row(live)
                                if self._active_batch_item_id == _id:
                                    self._pre_verify_text_backup = live.pre_verify_text_backup
                                    self._last_verify_result = _res
                                    self.txt_preview.configure(state="normal")
                                    self.txt_preview.delete("1.0", tk.END)
                                    self.txt_preview.insert("1.0", _txt)
                                    self._last_editor_text_snapshot = _txt.strip()
                                    if live.is_adapted:
                                        self._last_adapted_text_ref = _txt.strip()
                                    self._refresh_verify_result_bar(_sum)
                                    self._update_text_stats()
                                    self._sync_control_states()
                            self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_sync_verified)
                    except SynthesisCancelledError:
                        cancelled = True

                        def _mark_cancel_v(_id: str = snap.item_id) -> None:
                            if self._destroyed:
                                return
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "cancelled"
                                live.status_detail = "검증 중지됨"
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()

                        self._enqueue_ui(_mark_cancel_v)
                        break
                    except Exception as exc:
                        if cancel_ev.is_set() or "cancel" in type(exc).__name__.lower():
                            cancelled = True

                            def _mark_cancel_ve(_id: str = snap.item_id) -> None:
                                if self._destroyed:
                                    return
                                live = self._find_batch_item(_id)
                                if live is not None:
                                    live.status = "cancelled"
                                    live.status_detail = "검증 중지됨"
                                    self._refresh_batch_tree_row(live)
                                    self._refresh_batch_summary_and_banner()

                            self._enqueue_ui(_mark_cancel_ve)
                            break

                        err_cnt += 1
                        safe_err = f"검증 실패: {_redact_text(exc)}"

                        def _mark_err_v(_id: str = snap.item_id, _err: str = safe_err, _i: int = idx) -> None:
                            if self._destroyed:
                                return
                            live = self._find_batch_item(_id)
                            if live is not None:
                                live.status = "error"
                                live.status_detail = _err
                                self._refresh_batch_tree_row(live)
                                self._refresh_batch_summary_and_banner()
                            self.batch_progress_var.set(round((_i / float(total_n)) * 100.0, 1))
                            self._log_app(f"[보이스 낭독 스튜디오 일괄 검증 오류] {_id}: {_err}")

                        self._enqueue_ui(_mark_err_v)
                        continue

                if cancel_ev.is_set() or self._destroyed:
                    cancelled = True
                    break

                # --- Step C: Build Item Spec & Synthesize Audio ---
                try:
                    used_chars_for_name: list[dict[str, Any]] | None = None
                    if snap.script_mode == "multi":
                        parsed_mc = self._parse_multichar_script_for_text(
                            current_text,
                            overrides=snap.speaker_mapping_overrides,
                            explicit_unmapped=snap.speaker_explicit_unmapped,
                        )
                        ok_mc, _mc_t, mc_err = self._validate_multichar_parsed(parsed_mc)
                        if not ok_mc:
                            raise ValueError(mc_err.replace("\n\n", " ").replace("\n", " "))
                        spk_map_mc = dict(getattr(parsed_mc, "speaker_to_char_id", {}) or {})
                        used_chars_for_name = [
                            char_map_snap[cid]
                            for cid in spk_map_mc.values()
                            if cid and cid in char_map_snap
                        ]

                    item_dest_path = resolve_batch_output_path(
                        out_dir,
                        snap,
                        char_id_to_char=char_map_snap,
                        output_format=chosen_fmt,
                        used_chars=used_chars_for_name,
                        reserved_paths=reserved_paths,
                    )

                    char_data_for_item = (
                        dict(char_map_snap[snap.char_id])
                        if (snap.script_mode != "multi" and snap.char_id in char_map_snap)
                        else None
                    )
                    item_spec, spec_err = self._build_job_spec_from_params(
                        text=current_text,
                        save_path=item_dest_path,
                        script_mode=snap.script_mode,
                        char_data=char_data_for_item,
                        speaker_mapping_overrides=snap.speaker_mapping_overrides,
                        speaker_explicit_unmapped=snap.speaker_explicit_unmapped,
                        reply_lang=snap.language_code,
                        reading_style=snap.reading_style_code,
                        engine_pref=engine_pref,
                        persona_variant=snap.persona_variant_code,
                        speed_val=snap.speed,
                        sent_pause=snap.sentence_pause_sec,
                        para_pause=snap.paragraph_pause_sec,
                        output_format=chosen_fmt,
                        drama3_native_multispk=drama3_native_multispk,
                    )
                    if item_spec is None:
                        raise ValueError(spec_err or "낭독 작업을 구성할 수 없습니다.")

                    chunks = item_spec["chunks"]
                    chunk_pauses_sec: list[float] | None = item_spec.get("chunk_pauses_sec")
                    item_mode: str = item_spec["script_mode"]
                    item_native_ms: bool = bool(item_spec.get("drama3_native_multispk", False))
                    item_reply_lang: str = item_spec["reply_lang"]
                    item_reading_style: str = item_spec["reading_style"]
                    item_persona_variant: str = item_spec["persona_variant"]
                    item_speed: float = item_spec["speed_val"]
                    item_sent_pause: float = item_spec["sent_pause"]
                    item_para_pause: float = item_spec["para_pause"]
                    item_char_snap: dict[str, Any] | None = item_spec.get("char_snapshot")
                    item_scene_chars: list[list[dict[str, Any]]] = list(item_spec.get("scene_speaker_chars") or [])
                    item_turn_chunks: list[dict[str, Any]] = list(item_spec.get("turn_chunks") or [])
                    item_job_meta: dict[str, Any] = item_spec["job_metadata"]
                    unit_label = (
                        "장면"
                        if (item_mode == "multi" and wants_drama3 and item_native_ms)
                        else ("대사" if item_mode == "multi" else "문장")
                    )

                    def _mark_synthing(
                        _id: str = snap.item_id,
                        _i: int = idx,
                        _t: str = snap.title,
                        _n_ch: int = len(chunks),
                    ) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "synthesizing"
                            live.status_detail = f"0/{_n_ch} 녹음 중"
                            self._refresh_batch_tree_row(live)
                            if self._active_batch_item_id == _id:
                                self._refresh_batch_summary_and_banner()
                            if self.tree_batch.exists(_id):
                                self._suppress_batch_tree_select = True
                                try:
                                    self.tree_batch.see(_id)
                                finally:
                                    self._suppress_batch_tree_select = False
                        self.progress_var.set(0.0)
                        self.lbl_batch_progress.configure(
                            text=f"🎙️ [{_i}/{total_n}] {_t} — 녹음 생성 시작 ({_n_ch}{unit_label})",
                            fg="#0F766E",
                        )
                        self.lbl_progress_status.configure(
                            text=f"[{_i}/{total_n}] {_t} · 0 / {_n_ch} {unit_label} 준비 중...",
                            fg="#0F766E",
                        )

                    self._enqueue_ui(_mark_synthing)

                    def _synth_indexed(
                        c_idx: int,
                        chunk_text: str,
                        _mode: str = item_mode,
                        _native_ms: bool = item_native_ms,
                        _scene_chars: list[list[dict[str, Any]]] = item_scene_chars,
                        _turn_chunks: list[dict[str, Any]] = item_turn_chunks,
                        _char_snap: dict[str, Any] | None = item_char_snap,
                        _rl: str = item_reply_lang,
                        _rs: str = item_reading_style,
                        _spd: float = item_speed,
                        _pv: str = item_persona_variant,
                    ) -> tuple[np.ndarray, int, str]:
                        if wants_drama3:
                            if _mode == "multi" and _native_ms:
                                assert callable(drama3_multi_fn)
                                spks = _scene_chars[c_idx]
                                raw_res = _call_with_supported_kwargs(
                                    drama3_multi_fn,
                                    chunk_text,
                                    speaker_chars=spks,
                                    reply_lang=_rl,
                                    reading_style=_rs,
                                    cancel_event=cancel_ev,
                                )
                            else:
                                assert callable(drama3_single_fn)
                                active_char = _turn_chunks[c_idx]["char_data"] if _mode == "multi" else _char_snap
                                raw_res = _call_with_supported_kwargs(
                                    drama3_single_fn,
                                    chunk_text,
                                    char_data=active_char,
                                    reply_lang=_rl,
                                    reading_style=_rs,
                                    cancel_event=cancel_ev,
                                )
                            return _coerce_synth_result_to_f32(
                                raw_res, default_sr=DEFAULT_SAMPLE_RATE, default_engine="Colab Drama 3"
                            )

                        assert callable(synth_method)
                        active_char = _turn_chunks[c_idx]["char_data"] if _mode == "multi" else _char_snap
                        synth_kwargs: dict[str, Any] = {
                            "char_data": active_char,
                            "reply_lang": _rl,
                            "reading_style": _rs,
                            "speed": _spd,
                            "engine_preference": engine_pref,
                            "cancel_event": cancel_ev,
                            "persona_variant": _pv,
                        }
                        if wants_colab:
                            synth_kwargs["allow_colab_fallback"] = False
                        raw_res = _call_with_supported_kwargs(synth_method, chunk_text, **synth_kwargs)
                        return _coerce_synth_result_to_f32(raw_res, default_sr=DEFAULT_SAMPLE_RATE)

                    def _synth_compat(chunk_text: str) -> tuple[np.ndarray, int, str]:
                        return _synth_indexed(0, chunk_text)

                    def _on_synth_progress(
                        info: dict[str, Any],
                        _i: int = idx,
                        _t: str = snap.title,
                        _tot_ch: int = len(chunks),
                        _ul: str = unit_label,
                        _base: float = synth_base,
                        _span: float = synth_span,
                    ) -> None:
                        def _apply() -> None:
                            if self._destroyed:
                                return
                            pct = max(0.0, min(100.0, float(info.get("percent") or 0.0)))
                            cur = int(info.get("current") or 0)
                            tot = int(info.get("total") or _tot_ch)
                            stage = str(info.get("stage") or "synthesizing")
                            self.progress_var.set(pct)
                            overall = (((_i - 1) + _base + _span * (pct / 100.0)) / float(total_n)) * 100.0
                            self.batch_progress_var.set(round(overall, 1))
                            if stage == "finalizing":
                                msg = f"💾 [{_i}/{total_n}] {_t} — 오디오 병합 및 저장 중..."
                            elif stage == "reconnecting":
                                msg = f"🔄 [{_i}/{total_n}] {_t} — 서버 자동 재연결 중 ({cur}/{tot})"
                            else:
                                msg = f"🎙️ [{_i}/{total_n}] {_t} — {cur}/{tot} {_ul} 생성 중 ({pct:.0f}%)"
                            self.lbl_batch_progress.configure(text=msg, fg="#0F766E")
                            self.lbl_progress_status.configure(text=msg, fg="#0F766E")

                        self._enqueue_ui(_apply)

                    summary = synthesize_document_to_audio(
                        chunks,
                        _synth_compat,
                        item_dest_path,
                        sentence_pause_sec=item_sent_pause,
                        paragraph_pause_sec=item_para_pause,
                        target_sr=DEFAULT_SAMPLE_RATE,
                        output_format=chosen_fmt,
                        progress_cb=_on_synth_progress,
                        cancel_event=cancel_ev,
                        checkpoint_dir=ckpt_dir_override,
                        checkpoint_enabled=True,
                        job_metadata=item_job_meta,
                        reset_checkpoint=False,
                        preserve_checkpoint_on_cancel=True,
                        reconnect_fn=silent_reconnect_fn,
                        synthesize_indexed_fn=_synth_indexed,
                        chunk_pauses_sec=chunk_pauses_sec,
                        timeout_wait_fn=drama3_timeout_wait_fn,
                    )
                    out_file = Path(str(summary["output_path"]))
                    last_saved_path = out_file
                    ok_cnt += 1
                    item_eng = str(summary.get("engine_label") or engine_display).strip() or engine_display
                    if item_eng not in used_engines:
                        used_engines.append(item_eng)
                    item_dur = format_duration_korean(float(summary.get("duration_sec") or 0.0))

                    def _mark_done(
                        _id: str = snap.item_id,
                        _out: Path = out_file,
                        _i: int = idx,
                        _eng: str = item_eng,
                        _dur: str = item_dur,
                    ) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.output_path = str(_out)
                            live.paused_checkpoint_save_path = ""
                            if self._active_batch_item_id == _id:
                                self._paused_checkpoint_save_path = None
                                self._paused_checkpoint_info = None
                            live.status = "done"
                            live.status_detail = f"{_out.name} ({_eng})"
                            self._refresh_batch_tree_row(live)
                        self._last_output_path = _out
                        self.batch_progress_var.set(round((_i / float(total_n)) * 100.0, 1))
                        self._refresh_batch_summary_and_banner()
                        self._log_app(
                            f"[보이스 낭독 스튜디오] ✅ [{_i}/{total_n}] 저장 완료! {_out.name} ({_dur} · {_eng})"
                        )

                    self._enqueue_ui(_mark_done)
                except SynthesisCancelledError:
                    cancelled = True
                    saved_cnt = 0
                    if item_spec is not None and item_dest_path is not None:
                        saved_after = inspect_reading_checkpoint(
                            item_spec["chunks"],
                            item_dest_path,
                            target_sr=DEFAULT_SAMPLE_RATE,
                            sentence_pause_sec=item_spec["sent_pause"],
                            paragraph_pause_sec=item_spec["para_pause"],
                            output_format=item_spec["chosen_fmt"],
                            job_metadata=item_spec["job_metadata"],
                            checkpoint_dir=ckpt_dir_override,
                            chunk_pauses_sec=item_spec.get("chunk_pauses_sec"),
                        )
                        saved_cnt = int(saved_after["completed_chunks"]) if isinstance(saved_after, dict) else 0

                    def _mark_synth_cancel(
                        _id: str = snap.item_id,
                        _dest: Path | None = item_dest_path,
                        _sc: int = saved_cnt,
                        _tot: int = (len(item_spec["chunks"]) if item_spec else 0),
                    ) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "cancelled"
                            if _sc > 0 and _dest is not None:
                                live.paused_checkpoint_save_path = str(_dest)
                                if self._active_batch_item_id == _id:
                                    self._paused_checkpoint_save_path = _dest
                                live.status_detail = f"중지됨 ({_sc}/{_tot} 임시저장)"
                            else:
                                live.status_detail = "중지됨"
                            self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()

                    self._enqueue_ui(_mark_synth_cancel)
                    break
                except ColabConnectionAbortedError as exc:
                    err_cnt += 1
                    reason = exc.reason or format_colab_error_reason_korean(exc)
                    saved_cc = max(0, int(exc.completed_chunks or 0))
                    is_timeout_abort = (
                        str(getattr(exc, "error_kind", "") or "").strip().lower() == "timeout"
                        or is_colab_timeout_error(exc.original_error)
                    )
                    still_online = False
                    if wants_drama3 and is_timeout_abort and not cancel_ev.is_set():
                        try:
                            refreshed_d3 = self._fetch_drama3_live_status(force_refresh=True)
                            self.notify_drama3_status_changed(refreshed_d3)
                            still_online = refreshed_d3.get("state") == "connected"
                        except Exception:
                            still_online = False
                    elif wants_drama3:
                        d3_off = dict(self._drama3_live_status)
                        last_rc = getattr(self, "_last_drama3_reconnect_status", None)
                        if isinstance(last_rc, dict) and not last_rc.get("online"):
                            d3_off.update(last_rc)
                        elif not d3_off.get("session_preserved"):
                            try:
                                cached_d3 = self._fetch_drama3_live_status(force_refresh=False)
                                if cached_d3.get("session_preserved"):
                                    d3_off.update(self._extract_preserved_drama3_fields(cached_d3))
                            except Exception:
                                pass
                        d3_off["state"] = "offline"
                        d3_off["online"] = False
                        d3_off["message"] = reason
                        self.notify_drama3_status_changed(d3_off)
                    else:
                        off_snap = dict(self._colab_live_status)
                        off_snap["state"] = "offline"
                        off_snap["message"] = reason
                        self.notify_colab_status_changed(off_snap)

                    def _mark_conn_err(
                        _id: str = snap.item_id,
                        _dest: Path | None = item_dest_path,
                        _sc: int = saved_cc,
                        _tot: int = max(0, int(exc.total_chunks or 0)),
                        _r: str = reason,
                    ) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "error"
                            if _sc > 0 and _dest is not None:
                                live.paused_checkpoint_save_path = str(_dest)
                                if self._active_batch_item_id == _id:
                                    self._paused_checkpoint_save_path = _dest
                                live.status_detail = f"{_r} ({_sc}/{_tot} 임시저장)"
                            else:
                                live.status_detail = _r
                            self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()
                        self._log_app(f"[보이스 낭독 스튜디오 일괄 연결 오류] {_id}: {_r}")

                    self._enqueue_ui(_mark_conn_err)

                    if still_online:
                        # Server is still connected after single-item timeout -> continue to next item
                        continue
                    server_aborted = True
                    server_abort_reason = reason
                    break
                except Exception as exc:
                    err_cnt += 1
                    safe_err = _redact_text(exc)
                    saved_cnt = 0
                    if item_spec is not None and item_dest_path is not None:
                        saved_after = inspect_reading_checkpoint(
                            item_spec["chunks"],
                            item_dest_path,
                            target_sr=DEFAULT_SAMPLE_RATE,
                            sentence_pause_sec=item_spec["sent_pause"],
                            paragraph_pause_sec=item_spec["para_pause"],
                            output_format=item_spec["chosen_fmt"],
                            job_metadata=item_spec["job_metadata"],
                            checkpoint_dir=ckpt_dir_override,
                            chunk_pauses_sec=item_spec.get("chunk_pauses_sec"),
                        )
                        saved_cnt = int(saved_after["completed_chunks"]) if isinstance(saved_after, dict) else 0

                    def _mark_item_err(
                        _id: str = snap.item_id,
                        _dest: Path | None = item_dest_path,
                        _sc: int = saved_cnt,
                        _tot: int = (len(item_spec["chunks"]) if item_spec else 0),
                        _err: str = safe_err,
                        _i: int = idx,
                    ) -> None:
                        if self._destroyed:
                            return
                        live = self._find_batch_item(_id)
                        if live is not None:
                            live.status = "error"
                            if _sc > 0 and _dest is not None:
                                live.paused_checkpoint_save_path = str(_dest)
                                if self._active_batch_item_id == _id:
                                    self._paused_checkpoint_save_path = _dest
                                live.status_detail = f"{_err} ({_sc}/{_tot} 임시저장)"
                            else:
                                live.status_detail = _err
                            self._refresh_batch_tree_row(live)
                            self._refresh_batch_summary_and_banner()
                        self.batch_progress_var.set(round((_i / float(total_n)) * 100.0, 1))
                        self._log_app(f"[보이스 낭독 스튜디오 일괄 녹음 오류] {_id}: {_err}")

                    self._enqueue_ui(_mark_item_err)
                    continue

            # Optional Drama 3 GPU immediate return: ONLY ONCE at end of entire batch, ONLY on 100% clean success!
            gpu_return_note = ""
            if (
                wants_drama3
                and self._has_drama3
                and drama3_auto_return
                and (not cancelled)
                and (not server_aborted)
                and err_cnt == 0
                and ok_cnt > 0
            ):
                shutdown_fn = getattr(self.app, "shutdown_colab_drama3", None)
                if callable(shutdown_fn):
                    try:
                        sd_res = _call_with_supported_kwargs(shutdown_fn, unassign=True)
                        sd_ok = (
                            bool(sd_res.get("ok", sd_res.get("status") != "error"))
                            if isinstance(sd_res, dict)
                            else bool(sd_res)
                        )
                        if sd_ok:
                            gpu_return_note = "Drama 3 GPU 즉시 반납 완료"
                            self.notify_drama3_status_changed(
                                {
                                    "state": "offline",
                                    "configured": True,
                                    "online": False,
                                    "session_preserved": False,
                                    "has_live_gpu": False,
                                    "message": "배치 완료 후 GPU 반납됨",
                                }
                            )
                        else:
                            gpu_return_note = "Drama 3 GPU 반납 요청 응답 없음"
                    except Exception as sd_exc:
                        gpu_return_note = f"Drama 3 GPU 반납 오류({_redact_text(sd_exc)})"

            def _finish_batch() -> None:
                if self._destroyed:
                    return
                if preflight_aborted:
                    self._last_batch_run_mode = prev_batch_run_mode
                if last_saved_path is not None and last_saved_path.is_file():
                    self._last_output_path = last_saved_path
                suffix = f" · {gpu_return_note}" if gpu_return_note else ""
                used_eng_str = " / ".join(used_engines) if used_engines else engine_display
                if cancelled:
                    msg = f"⏹️ 일괄 녹음이 중지되었습니다. (완료 {ok_cnt}/{total_n} · 실패 {err_cnt} · {used_eng_str})"
                    fg = "#B45309"
                elif server_aborted:
                    srv_lbl = "Drama 3" if wants_drama3 else "Colab"
                    msg = (
                        f"⚠️ {srv_lbl} 서버 연결 문제로 일괄 녹음을 일시 중지했습니다 "
                        f"(완료 {ok_cnt}/{total_n} · 실패 {err_cnt}): {server_abort_reason}"
                    )
                    fg = "#DC2626"
                elif err_cnt > 0:
                    self.batch_progress_var.set(100.0)
                    msg = (
                        f"⚠️ 일괄 녹음 완료: 성공 {ok_cnt}개 · 실패 {err_cnt}개 ({used_eng_str}) — "
                        "실패 항목을 확인 후 [🔁 실패 항목만 재시도]로 다시 처리할 수 있습니다."
                    )
                    fg = "#B45309"
                else:
                    self.batch_progress_var.set(100.0)
                    self.progress_var.set(100.0)
                    msg = f"✅ 일괄 녹음 완료! 총 {ok_cnt}개 파일 저장 ({out_dir.name} · {used_eng_str}{suffix})"
                    fg = "#15803D"
                self.lbl_batch_progress.configure(text=msg, fg=fg)
                self.lbl_progress_status.configure(text=msg, fg=fg)
                self._set_controls_batch_running(False)
                self._refresh_batch_summary_and_banner()
                self._log_app(f"[보이스 낭독 스튜디오] {msg}")

            self._enqueue_ui(_finish_batch)

        self._batch_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioBatchWorker",
            daemon=True,
        )
        self._batch_thread.start()
        return True

    # -----------------------------------------------------------------------
    # Audio Preview & Folder Open
    # -----------------------------------------------------------------------

    def _stop_preview_playback(self) -> None:
        self._preview_stop_event.set()

    def _on_preview_clicked(self) -> None:
        if self._is_previewing:
            self._stop_preview_playback()
            return

        if self._last_output_path is None or not self._last_output_path.is_file():
            return

        # Guard if live MomoTalk audio pipeline is active
        pipe_fn = getattr(self.app, "_is_audio_pipeline_active", None)
        if callable(pipe_fn):
            try:
                if bool(pipe_fn()):
                    messagebox.showinfo(
                        "실시간 통화 진행 중",
                        "실시간 음성 통화가 켜져 있어 미리 듣기를 건너뛰었습니다.\n"
                        "통화 종료 후 재생하거나 [저장 폴더 열기]에서 파일을 직접 열어 들어 주세요.",
                        parent=self,
                    )
                    return
            except Exception:
                pass

        target = self._last_output_path
        self._preview_stop_event.clear()
        self._is_previewing = True
        try:
            self.btn_preview.configure(text="⏹️ 미리 듣기 중지", bg="#FEF3C7", fg="#B45309")
        except Exception:
            pass

        stop_ev = self._preview_stop_event

        def _play_worker() -> None:
            stream = None
            err_msg = ""
            try:
                import sounddevice as sd

                audio, sr = _load_audio_for_preview(target)
                if audio.size > 0 and sr > 0:
                    stereo = np.column_stack([audio, audio]).astype(np.float32, copy=False)
                    block = max(512, int(sr * 0.08))
                    stream = sd.OutputStream(samplerate=int(sr), channels=2, dtype="float32")
                    stream.start()
                    pos = 0
                    total = stereo.shape[0]
                    while pos < total and not stop_ev.is_set() and not self._destroyed:
                        end = min(total, pos + block)
                        stream.write(stereo[pos:end])
                        pos = end
            except Exception as exc:
                err_msg = _redact_text(exc)
            finally:
                if stream is not None:
                    try:
                        stream.stop()
                    except Exception:
                        pass
                    try:
                        stream.close()
                    except Exception:
                        pass

                def _reset_btn() -> None:
                    self._is_previewing = False
                    if self._destroyed:
                        return
                    try:
                        self.btn_preview.configure(
                            text="▶️ 완성 파일 미리 듣기",
                            bg="#EFF6FF",
                            fg="#1D4ED8",
                        )
                        if err_msg:
                            self.lbl_progress_status.configure(
                                text=f"⚠️ 미리 듣기 오류: {err_msg}",
                                fg="#B45309",
                            )
                    except Exception:
                        pass

                self._enqueue_ui(_reset_btn)

        self._preview_thread = threading.Thread(
            target=_play_worker,
            name="VoiceReaderStudioPreview",
            daemon=True,
        )
        self._preview_thread.start()

    def _on_open_folder_clicked(self) -> None:
        target: Path | None = None
        if self._last_output_path is not None and self._last_output_path.exists():
            target = self._last_output_path
        elif self._last_batch_output_dir is not None and self._last_batch_output_dir.is_dir():
            target = self._last_batch_output_dir
        if target is None:
            return
        if not _reveal_output_file(target):
            messagebox.showwarning(
                "폴더 열기 안내",
                f"파일 위치를 자동으로 열지 못했습니다.\n경로: {target}",
                parent=self,
            )

