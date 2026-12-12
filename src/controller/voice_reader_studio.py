"""
MomoTalk Voice Reader Studio (Document-to-Character Voice Recorder — Local Pro)
-------------------------------------------------------------------------------
Main studio Tkinter dialog (`VoiceReaderStudioDialog`) and public facade re-exporting
engine utilities (`voice_reader_engine.py`), modals (`voice_reader_modals.py`), and
synthesis/batch workers (`voice_reader_worker_mixin.py`).
"""

from __future__ import annotations

import hashlib
import html
import inspect
import json
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk
import wave
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from src.utils.ui_scroll import detach_tk_var_traces
from src.controller.voice_reader_engine import (
    ACTING_TAG_HELPER_NOTE,
    ADAPTATION_INTENSITY_CHOICES,
    BATCH_AUTO_MODE_CHOICES,
    BATCH_STATUS_LABELS,
    BatchScriptItem,
    CHECKPOINT_MANIFEST_FILENAME,
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_STALE_MAX_AGE_SEC,
    CUSTOM_INSTRUCTION_OX_NATURAL_PRESET,
    CUSTOM_INSTRUCTION_PLACEHOLDER,
    CUSTOM_INSTRUCTION_PRESETS,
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
from src.controller.persona_trait_dialog import open_persona_trait_weights_dialog
from src.controller.persona_trait_weights import (
    format_trait_badge_text,
    get_character_trait_profile,
    is_trait_profile_active,
    set_character_trait_profile,
)
from src.controller.voice_reader_modals import (
    _ColabRecoveryModal,
    _Drama3PasteBundleModal,
    _ScriptVerificationReportModal,
    _StudioTooltip,
    _detect_colab_s2pro_availability,
    _detect_drama3_availability,
)
from src.controller.voice_reader_worker_mixin import VoiceReaderWorkerMixin


class VoiceReaderStudioDialog(VoiceReaderWorkerMixin, tk.Toplevel):
    """MomoTalk Voice Reader Studio dialog for document-to-character audio recording."""

    def __init__(self, app: Any) -> None:
        parent = getattr(app, "root", None)
        if parent is None and isinstance(app, tk.Misc):
            parent = app
        super().__init__(parent)

        self.app = app
        self._destroyed: bool = False
        self._has_colab_s2pro: bool = _detect_colab_s2pro_availability(app)
        self._has_drama3: bool = _detect_drama3_availability(app)
        self._has_any_colab: bool = bool(self._has_colab_s2pro or self._has_drama3)
        self._is_generating: bool = False
        self._is_adapting: bool = False
        self._is_verifying: bool = False
        self._active_llm_task: dict[str, Any] | None = None
        self._running_llm_items: dict[str, dict[str, Any]] = {}
        self._pending_llm_tasks: list[dict[str, Any]] = []
        self._llm_task_seq: int = 0
        self._batch_verify_results: dict[str, Any] = {}
        self._is_previewing: bool = False
        self._is_connecting_colab: bool = False
        self._is_drama3_busy: bool = False
        self._is_drama3_auto_connecting: bool = False
        self._drama3_connect_owned_by_app: bool = False
        self._drama3_gpu_allocated_hint: bool = False
        self._cancel_event = threading.Event()
        self._adapt_cancel_event = threading.Event()
        self._preview_stop_event = threading.Event()
        self._drama3_connect_cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._adapt_thread: threading.Thread | None = None
        self._preview_thread: threading.Thread | None = None
        self._probe_thread: threading.Thread | None = None
        self._drama3_probe_thread: threading.Thread | None = None
        self._drama3_action_thread: threading.Thread | None = None
        self._probe_seq: int = 0
        self._drama3_probe_seq: int = 0
        self._drama3_connect_seq: int = 0
        self._drama3_bg_run_id: int = 0
        self._last_drama3_reconnect_status: dict[str, Any] | None = None

        self._source_filename: str = ""
        self._source_path: str = ""
        self._last_script_save_dir: Path | None = None
        self._original_text_backup: str | None = None
        self._pre_verify_text_backup: str | None = None
        self._last_verify_result: Any = None
        self._last_editor_text_snapshot: str = ""
        self._last_adapted_text_ref: str = ""
        self._verify_btn_tooltip: _StudioTooltip | None = None
        self._batch_run_all_tooltip: _StudioTooltip | None = None
        self._custom_instruction_tooltip: _StudioTooltip | None = None
        self._explanation_depth_tooltip: _StudioTooltip | None = None
        self._progress_status_tooltip: _StudioTooltip | None = None
        self._last_output_path: Path | None = None
        self._paused_checkpoint_save_path: Path | None = None
        self._paused_checkpoint_info: dict[str, Any] | None = None
        self._checkpoint_dir_override: Path | None = None
        self._ffmpeg_available: bool = find_ffmpeg_executable() is not None
        self._adapt_panel_expanded: bool = True

        # Live Colab S2-Pro connection status snapshot
        self._colab_live_status: dict[str, Any] = self._build_initial_colab_status()
        self._engine_pill_tooltip: _StudioTooltip | None = None
        self._compact_colab_tooltip: _StudioTooltip | None = None

        # Private Drama 3 connection state (100% separate from S2-Pro; widgets omitted when False)
        self._drama3_live_status: dict[str, Any] = (
            self._build_initial_drama3_status() if self._has_drama3 else normalize_drama3_status_dict(None)
        )
        self._drama3_pill_tooltip: _StudioTooltip | None = None
        self._drama3_gpu_tooltip: _StudioTooltip | None = None
        self._drama3_cli_hint_tooltip: _StudioTooltip | None = None
        self._drama3_bar_outer: tk.Frame | None = None
        self._drama3_bar: tk.Frame | None = None
        self._drama3_bar_visible: bool = False
        self.btn_toggle_drama3_bar: tk.Button | None = None
        self.lbl_drama3_pill: tk.Label | None = None
        self.cmb_drama3_gpu: ttk.Combobox | None = None
        self.btn_drama3_auto_connect: tk.Button | None = None
        self.lbl_drama3_cli_hint: tk.Label | None = None
        self.btn_drama3_notebook: tk.Button | None = None
        self.btn_drama3_paste: tk.Button | None = None
        self.btn_drama3_drive: tk.Button | None = None
        self.btn_drama3_shutdown: tk.Button | None = None
        self._drama3_footer_row: tk.Frame | None = None
        self.chk_drama3_auto_return: tk.Checkbutton | None = None
        self.drama3_auto_return_var = tk.BooleanVar(value=False)
        self._drama3_auto_return_flag: bool = False
        self._drama3_gpu_choices: tuple[tuple[str, str], ...] = self._load_drama3_gpu_choices()
        self._drama3_gpu_label_to_code: dict[str, str] = {lbl: code for code, lbl in self._drama3_gpu_choices}
        self._drama3_gpu_code_to_label: dict[str, str] = {code: lbl for code, lbl in self._drama3_gpu_choices}
        init_d3_gpu = self._load_initial_drama3_gpu()
        self.drama3_gpu_var = tk.StringVar(
            value=self._drama3_gpu_code_to_label.get(init_d3_gpu, self._drama3_gpu_choices[0][1])
        )

        # Strict H-8 thread-safe UI dispatch pump
        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._ui_pump_after_id: str | None = None
        self._stats_after_id: str | None = None

        # Character roster lookup tables
        self._all_characters: list[dict[str, Any]] = _normalize_character_list(
            getattr(app, "characters", None)
        )
        cur_char = getattr(app, "current_char", None)
        if isinstance(cur_char, dict) and cur_char.get("id"):
            cur_id = str(cur_char.get("id"))
            if not any(str(c.get("id")) == cur_id for c in self._all_characters):
                self._all_characters.insert(0, dict(cur_char))

        self._label_to_char: dict[str, dict[str, Any]] = {}
        self._char_id_to_char: dict[str, dict[str, Any]] = {}
        self._char_id_to_label: dict[str, str] = {}
        self._char_labels: list[str] = []
        self._char_search_index: list[tuple[str, str]] = []
        self._rebuild_character_index()

        # Multi-character mode state (cast 2..4 + live speaker mapping)
        self._selected_cast_ids: list[str] = []
        self._speaker_mapping_overrides: dict[str, str] = {}
        self._speaker_explicit_unmapped: set[str] = set()
        self._last_parsed_multichar: Any = None
        self._speaker_map_vars: dict[str, tk.StringVar] = {}
        self._speaker_map_combos: dict[str, ttk.Combobox] = {}
        self._speaker_map_rendered_key: tuple[tuple[str, str, int], ...] = ()

        # Multi-script batch queue state (per-script independent character & adaptation configs)
        self._batch_items: list[BatchScriptItem] = []
        self._active_batch_item_id: str | None = None
        self._batch_item_seq: int = 0
        self._loading_batch_item: bool = False
        self._suppress_batch_tree_select: bool = False
        self._is_batch_running: bool = False
        self._batch_mode: str = ""
        self._last_batch_run_mode: str = ""
        self._batch_thread: threading.Thread | None = None
        self._last_batch_output_dir: Path | None = None

        # Gemini studio model / thinking / persona / 3-axis adaptation options
        self._gemini_backend_name: str = "browser"
        self._gemini_model_choices: list[tuple[str, str]] = list(DEFAULT_GEMINI_MODEL_CHOICES)
        self._thinking_level_choices: list[tuple[str, str]] = list(THINKING_LEVEL_CHOICES)
        self._persona_variant_choices: list[tuple[str, str]] = list(PERSONA_VARIANT_CHOICES)
        self._adaptation_intensity_choices: list[tuple[str, str]] = list(ADAPTATION_INTENSITY_CHOICES)
        self._info_retention_choices: list[tuple[str, str]] = list(INFO_RETENTION_CHOICES)
        self._dialogue_style_choices: list[tuple[str, str]] = list(DIALOGUE_STYLE_CHOICES)
        self._explanation_depth_choices: list[tuple[str, str]] = list(EXPLANATION_DEPTH_CHOICES)
        self._custom_instruction_presets: list[tuple[str, str]] = list(CUSTOM_INSTRUCTION_PRESETS)

        default_model_code = self._gemini_model_choices[0][0]
        default_thinking_code = "xhigh"
        default_persona_code = "fanon_pure_love"
        default_info_retention_code = DEFAULT_INFO_RETENTION
        default_dialogue_style_code = DEFAULT_DIALOGUE_STYLE
        default_explanation_depth_code = DEFAULT_EXPLANATION_DEPTH

        self._load_gemini_studio_options(
            default_model_code=default_model_code,
            default_thinking_code=default_thinking_code,
            default_persona_code=default_persona_code,
            default_info_retention_code=default_info_retention_code,
            default_dialogue_style_code=default_dialogue_style_code,
            default_explanation_depth_code=default_explanation_depth_code,
        )

        # Dynamic engine choices (public release exposes Fish Audio s3-pro-free only)
        self._engine_choices: list[tuple[str, str]] = list(
            get_engine_preference_choices(
                has_drama3=self._has_drama3,
                has_colab_s2pro=self._has_colab_s2pro,
            )
        )

        # Lookup maps (code <-> label)
        self._engine_label_to_code = {lbl: code for code, lbl in self._engine_choices}
        self._engine_code_to_label = {code: lbl for code, lbl in self._engine_choices}
        self._lang_label_to_code = {lbl: code for code, lbl in LANGUAGE_CHOICES}
        self._lang_code_to_label = {code: lbl for code, lbl in LANGUAGE_CHOICES}
        self._style_label_to_code = {lbl: code for code, lbl in READING_STYLE_CHOICES}
        self._gemini_model_label_to_code = {lbl: code for code, lbl in self._gemini_model_choices}
        self._gemini_model_code_to_label = {code: lbl for code, lbl in self._gemini_model_choices}
        self._thinking_label_to_code = {lbl: code for code, lbl in self._thinking_level_choices}
        self._thinking_code_to_label = {code: lbl for code, lbl in self._thinking_level_choices}
        self._persona_label_to_code = {lbl: code for code, lbl in self._persona_variant_choices}
        self._persona_code_to_label = {code: lbl for code, lbl in self._persona_variant_choices}
        self._intensity_label_to_code = {lbl: code for code, lbl in self._adaptation_intensity_choices}
        self._intensity_code_to_label = {code: lbl for code, lbl in self._adaptation_intensity_choices}
        self._info_retention_label_to_code = {lbl: code for code, lbl in self._info_retention_choices}
        self._info_retention_code_to_label = {code: lbl for code, lbl in self._info_retention_choices}
        self._dialogue_style_label_to_code = {lbl: code for code, lbl in self._dialogue_style_choices}
        self._dialogue_style_code_to_label = {code: lbl for code, lbl in self._dialogue_style_choices}
        self._explanation_depth_label_to_code = {lbl: code for code, lbl in self._explanation_depth_choices}
        self._explanation_depth_code_to_label = {code: lbl for code, lbl in self._explanation_depth_choices}
        self._custom_instruction_preset_label_to_text = {
            lbl: txt for lbl, txt in self._custom_instruction_presets
        }

        # Tk state variables (Fish s3-pro-free in public release; Drama 3 / auto when Colab installed)
        default_engine_code = (
            "colab_drama3"
            if self._has_drama3
            else ("auto" if self._has_colab_s2pro else "fish_api")
        )
        self.script_mode_var = tk.StringVar(value="single")
        self.engine_pref_var = tk.StringVar(
            value=self._engine_code_to_label.get(default_engine_code, self._engine_choices[0][1])
        )
        self.char_search_var = tk.StringVar(value="")
        self.char_select_var = tk.StringVar(value="")
        self.multi_cast_search_var = tk.StringVar(value="")
        self.multi_cast_pick_var = tk.StringVar(value=(self._char_labels[0] if self._char_labels else ""))
        self.language_var = tk.StringVar(
            value=self._lang_code_to_label.get("ko", LANGUAGE_CHOICES[-1][1])
        )
        self.style_var = tk.StringVar(value=READING_STYLE_CHOICES[0][1])
        self.speed_var = tk.DoubleVar(value=1.00)
        self.sentence_pause_var = tk.DoubleVar(value=DEFAULT_SENTENCE_PAUSE_SEC)
        self.paragraph_pause_var = tk.DoubleVar(value=DEFAULT_PARAGRAPH_PAUSE_SEC)
        self.output_format_var = tk.StringVar(value="wav")
        self.progress_var = tk.DoubleVar(value=0.0)

        self.gemini_model_var = tk.StringVar(
            value=self._gemini_model_code_to_label.get(
                self._default_gemini_model_code, self._gemini_model_choices[0][1]
            )
        )
        self.thinking_level_var = tk.StringVar(
            value=self._thinking_code_to_label.get(
                self._default_thinking_level_code, self._thinking_level_choices[-1][1]
            )
        )
        self.persona_variant_var = tk.StringVar(
            value=self._persona_code_to_label.get(
                self._default_persona_variant_code, self._persona_variant_choices[0][1]
            )
        )
        self.info_retention_var = tk.StringVar(
            value=self._info_retention_code_to_label.get(
                self._default_info_retention_code, self._info_retention_choices[-1][1]
            )
        )
        self.dialogue_style_var = tk.StringVar(
            value=self._dialogue_style_code_to_label.get(
                self._default_dialogue_style_code, self._dialogue_style_choices[0][1]
            )
        )
        self.explanation_depth_var = tk.StringVar(
            value=self._explanation_depth_code_to_label.get(
                self._default_explanation_depth_code, self._explanation_depth_choices[0][1]
            )
        )
        self.custom_instruction_var = tk.StringVar(value="")
        self._custom_instruction_placeholder_active: bool = False
        self.apply_trait_weights_var = tk.BooleanVar(
            master=self,
            value=bool(getattr(self, "_default_apply_trait_weights", True)),
        )
        self._apply_trait_weights_flag: bool = bool(getattr(self, "_default_apply_trait_weights", True))
        _legacy_init_code = (
            "preserve_info"
            if self._default_info_retention_code == "preserve_all"
            else ("immersive" if self._default_dialogue_style_code == "immersive" else "conversational")
        )
        self.adaptation_intensity_var = tk.StringVar(
            value=self._intensity_code_to_label.get(
                _legacy_init_code, self._adaptation_intensity_choices[0][1]
            )
        )
        self.adapt_progress_var = tk.DoubleVar(value=0.0)
        self.batch_item_adapt_enabled_var = tk.BooleanVar(value=True)
        self.batch_auto_mode_var = tk.StringVar(
            value=normalize_batch_auto_mode(getattr(self, "_default_batch_auto_mode", DEFAULT_BATCH_AUTO_MODE))
        )
        self.batch_progress_var = tk.DoubleVar(value=0.0)

        self.title("MomoTalk 보이스 낭독 스튜디오 — 문서·텍스트 녹음 다운로드")
        self.configure(bg="#F6F8FB")
        self._apply_window_geometry(parent)
        if parent is not None:
            try:
                self.transient(parent)
            except Exception:
                pass

        self._build_ui()
        self._select_default_character()
        self._refresh_engine_pill()
        if self._has_drama3:
            self._refresh_drama3_pill()
            self._sync_drama3_footer_visibility()
            if self._get_selected_engine_pref() == "colab_drama3":
                self._set_drama3_bar_visible(True)
        self._refresh_acting_tag_helper_note()
        self.refresh_trait_weights_ui()
        self._update_text_stats()
        self._start_ui_pump()

        # Kick off immediate non-blocking async live health probes on dialog open
        if self._supports_live_colab_probe():
            self.probe_colab_status_async(force_check=True)
        # H4: Attach to app-owned background Drama 3 auto-connect controller (survives Studio close/reopen!)
        if self._has_drama3:
            reg_bg_fn = getattr(self.app, "register_drama3_connect_listener", None)
            if callable(reg_bg_fn):
                try:
                    reg_bg_fn(self._on_app_drama3_bg_event)
                except Exception:
                    pass
            get_bg_fn = getattr(self.app, "get_drama3_auto_connect_state", None)
            bg_running = False
            if callable(get_bg_fn):
                try:
                    bg_st = get_bg_fn()
                    if isinstance(bg_st, dict) and bg_st.get("running"):
                        bg_running = True
                        self._drama3_bg_run_id = int(bg_st.get("run_id") or 0)
                        self._drama3_connect_owned_by_app = True
                        self._is_drama3_auto_connecting = True
                        self._drama3_gpu_allocated_hint = bool(
                            bg_st.get("gpu_allocated")
                            or bg_st.get("has_live_gpu")
                            or bg_st.get("session_preserved")
                        )
                        self._set_drama3_bar_visible(True)
                        self._set_drama3_actions_busy(True)
                        self._apply_drama3_progress_to_ui(
                            str(bg_st.get("message") or "⚡ Colab Drama 3 자동 연결 진행 중..."),
                            float(bg_st.get("percent") or 10.0),
                            str(bg_st.get("phase") or "booting"),
                        )
                    elif isinstance(bg_st, dict):
                        try:
                            st_run_id = int(bg_st.get("run_id") or 0)
                        except Exception:
                            st_run_id = 0
                        if st_run_id > self._drama3_bg_run_id:
                            self._drama3_bg_run_id = st_run_id
                        if (
                            bool(bg_st.get("session_preserved", False))
                            and not bool(self._drama3_live_status.get("online", False))
                            and not bool(self._drama3_live_status.get("session_preserved", False))
                        ):
                            merged_init = dict(self._drama3_live_status)
                            merged_init.update(self._extract_preserved_drama3_fields(bg_st))
                            if bg_st.get("message") and not merged_init.get("message"):
                                merged_init["message"] = str(bg_st.get("message"))
                            self._drama3_live_status = normalize_drama3_status_dict(merged_init)
                except Exception:
                    bg_running = False
            if not bg_running:
                if self._is_drama3_session_preserved():
                    self._drama3_gpu_allocated_hint = True
                    self._set_drama3_bar_visible(True)
                    self._refresh_drama3_pill()
                    self._apply_drama3_preserved_gpu_hint()
                elif self._drama3_live_status.get("state") != "unconfigured":
                    self.probe_drama3_status_async(force_refresh=False)

        self.char_search_var.trace_add("write", self._on_char_search_changed)
        self.multi_cast_search_var.trace_add("write", self._on_multi_cast_search_changed)
        self.drama3_auto_return_var.trace_add("write", self._on_drama3_auto_return_toggled)
        self.info_retention_var.trace_add("write", self._on_adaptation_axis_changed)
        self.dialogue_style_var.trace_add("write", self._on_adaptation_axis_changed)
        self.explanation_depth_var.trace_add("write", self._on_adaptation_axis_changed)
        self.apply_trait_weights_var.trace_add("write", self._on_adaptation_axis_changed)
        self.custom_instruction_var.trace_add("write", self._on_custom_instruction_var_changed)
        self.batch_item_adapt_enabled_var.trace_add("write", self._on_batch_item_setting_changed)
        self.batch_auto_mode_var.trace_add("write", self._on_batch_auto_mode_changed)
        self.gemini_model_var.trace_add("write", self._on_batch_item_setting_changed)
        self.thinking_level_var.trace_add("write", self._on_batch_item_setting_changed)
        for _cfg_var in (
            self.char_select_var,
            self.language_var,
            self.style_var,
            self.engine_pref_var,
            self.persona_variant_var,
            self.speed_var,
            self.sentence_pause_var,
            self.paragraph_pause_var,
            self.output_format_var,
            self.script_mode_var,
        ):
            try:
                _cfg_var.trace_add("write", self._on_synthesis_setting_changed)
            except Exception:
                pass
        self.bind("<Escape>", self._on_escape_key)
        self.bind("<Control-s>", self._on_save_script_shortcut)
        self.bind("<Control-S>", self._on_save_script_shortcut)
        self.protocol("WM_DELETE_WINDOW", self._on_close_requested)

    # -----------------------------------------------------------------------
    # Window Geometry & Thread-Safe Pump (H-8)
    # -----------------------------------------------------------------------

    def _apply_window_geometry(self, parent: tk.Misc | None) -> None:
        if callable(fit_window_to_screen):
            try:
                fit_window_to_screen(
                    self,
                    preferred_w=740,
                    preferred_h=760,
                    min_w=580,
                    min_h=480,
                    center_on=parent,
                )
                return
            except Exception:
                pass
        try:
            if callable(get_work_area):
                wl, wt, ww, wh = get_work_area(parent or self)
                w = min(740, max(560, ww - 40))
                h = min(760, max(480, wh - 40))
                x = wl + max(8, (ww - w) // 2)
                y = wt + max(8, (wh - h) // 2)
                self.geometry(f"{w}x{h}+{x}+{y}")
                self.minsize(min(580, w), min(480, h))
            else:
                self.geometry("740x760")
                self.minsize(580, 480)
        except Exception:
            pass

    def _start_ui_pump(self) -> None:
        if self._destroyed or self._ui_pump_after_id is not None:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            self._ui_pump_after_id = self.after(30, self._drain_ui_queue)
        except Exception:
            self._ui_pump_after_id = None

    def _drain_ui_queue(self) -> None:
        old_aid = self._ui_pump_after_id
        self._ui_pump_after_id = None
        if old_aid is not None:
            try:
                self.after_cancel(old_aid)
            except Exception:
                pass
        if self._destroyed:
            return
        try:
            if not self.winfo_exists():
                self._destroyed = True
                return
        except Exception:
            self._destroyed = True
            return

        while True:
            if self._destroyed:
                return
            try:
                if not self.winfo_exists():
                    self._destroyed = True
                    return
            except Exception:
                self._destroyed = True
                return
            try:
                cb = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass

        if not self._destroyed:
            try:
                if self.winfo_exists():
                    self._ui_pump_after_id = self.after(30, self._drain_ui_queue)
            except Exception:
                self._ui_pump_after_id = None

    def _enqueue_ui(self, callback: Callable[[], None]) -> None:
        """Thread-safe worker-to-Tk dispatch: never calls `self.after()` off the main thread."""
        if self._destroyed:
            return
        if threading.current_thread() is threading.main_thread():
            try:
                if not self._destroyed and self.winfo_exists():
                    callback()
            except Exception:
                pass
            return
        try:
            self._ui_queue.put(callback)
        except Exception:
            pass

    def _log_app(self, message: str) -> None:
        log_fn = getattr(self.app, "log", None)
        if callable(log_fn):
            try:
                log_fn(_redact_text(message))
            except Exception:
                pass

    def _load_gemini_studio_options(
        self,
        *,
        default_model_code: str,
        default_thinking_code: str,
        default_persona_code: str,
        default_info_retention_code: str = DEFAULT_INFO_RETENTION,
        default_dialogue_style_code: str = DEFAULT_DIALOGUE_STYLE,
        default_explanation_depth_code: str = DEFAULT_EXPLANATION_DEPTH,
    ) -> None:
        self._default_gemini_model_code = default_model_code
        self._default_thinking_level_code = default_thinking_code
        self._default_persona_variant_code = default_persona_code
        self._default_info_retention_code = default_info_retention_code
        self._default_dialogue_style_code = default_dialogue_style_code
        self._default_explanation_depth_code = normalize_explanation_depth(default_explanation_depth_code)
        self._default_apply_trait_weights = True
        self._default_batch_auto_mode = DEFAULT_BATCH_AUTO_MODE

        # Read persisted 3-axis + trait-weights + batch-auto preferences via app helper or app.cfg if available
        pref_getter = getattr(self.app, "get_voice_reader_adaptation_prefs", None)
        if callable(pref_getter):
            try:
                prefs = pref_getter()
                if isinstance(prefs, dict):
                    p_ret = str(prefs.get("info_retention") or "").strip().lower()
                    if p_ret in ("preserve_all", "keep_core"):
                        self._default_info_retention_code = p_ret
                    p_sty = str(prefs.get("dialogue_style") or "").strip().lower()
                    if p_sty in ("tutor_1on1", "lecture", "conversational", "immersive"):
                        self._default_dialogue_style_code = p_sty
                    raw_exp = str(prefs.get("explanation_depth") or "").strip()
                    if raw_exp:
                        p_exp = normalize_explanation_depth(raw_exp)
                        if p_exp in VALID_EXPLANATION_DEPTHS:
                            self._default_explanation_depth_code = p_exp
                    if "apply_trait_weights" in prefs:
                        self._default_apply_trait_weights = bool(prefs.get("apply_trait_weights", True))
                    if "batch_auto_mode" in prefs:
                        self._default_batch_auto_mode = normalize_batch_auto_mode(prefs.get("batch_auto_mode"))
            except Exception:
                pass
        else:
            app_cfg = getattr(self.app, "cfg", None)
            if isinstance(app_cfg, dict):
                saved_ret = str(app_cfg.get("voice_reader_info_retention") or "").strip().lower()
                if saved_ret in ("preserve_all", "keep_core"):
                    self._default_info_retention_code = saved_ret
                saved_sty = str(app_cfg.get("voice_reader_dialogue_style") or "").strip().lower()
                if saved_sty in ("tutor_1on1", "lecture", "conversational", "immersive"):
                    self._default_dialogue_style_code = saved_sty
                raw_saved_exp = str(app_cfg.get("voice_reader_explanation_depth") or "").strip()
                if raw_saved_exp:
                    saved_exp = normalize_explanation_depth(raw_saved_exp)
                    if saved_exp in VALID_EXPLANATION_DEPTHS:
                        self._default_explanation_depth_code = saved_exp
                if "voice_reader_apply_trait_weights" in app_cfg:
                    self._default_apply_trait_weights = bool(app_cfg.get("voice_reader_apply_trait_weights", True))
                if "voice_reader_batch_auto_mode" in app_cfg:
                    self._default_batch_auto_mode = normalize_batch_auto_mode(app_cfg.get("voice_reader_batch_auto_mode"))

        getter = getattr(self.app, "get_available_gemini_models_for_studio", None)
        if not callable(getter):
            return
        try:
            info = getter()
        except Exception:
            return
        if not isinstance(info, dict):
            return

        backend = str(info.get("backend") or "").strip().lower()
        if backend:
            self._gemini_backend_name = backend

        raw_models = info.get("models")
        if isinstance(raw_models, (list, tuple)) and raw_models:
            parsed_models: list[tuple[str, str]] = []
            for item in raw_models:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    code, lbl = str(item[0]).strip(), str(item[1]).strip()
                    if code and lbl:
                        parsed_models.append((code, lbl))
            if parsed_models:
                self._gemini_model_choices = parsed_models

        raw_thinking = info.get("thinking_levels")
        if isinstance(raw_thinking, (list, tuple)) and raw_thinking:
            parsed_th: list[tuple[str, str]] = []
            for item in raw_thinking:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    code, lbl = str(item[0]).strip().lower(), str(item[1]).strip()
                    if code and lbl:
                        parsed_th.append((code, lbl))
            if parsed_th:
                self._thinking_level_choices = parsed_th

        raw_personas = info.get("persona_variants")
        if isinstance(raw_personas, (list, tuple)) and raw_personas:
            parsed_p: list[tuple[str, str]] = []
            for item in raw_personas:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    code, lbl = str(item[0]).strip(), str(item[1]).strip()
                    if code and lbl:
                        parsed_p.append((code, lbl))
            if parsed_p:
                self._persona_variant_choices = parsed_p

        def_m = str(info.get("default_model") or "").strip()
        if def_m:
            self._default_gemini_model_code = def_m
        elif self._gemini_model_choices:
            self._default_gemini_model_code = self._gemini_model_choices[0][0]

        def_t = str(info.get("default_thinking_level") or "").strip().lower()
        if def_t:
            self._default_thinking_level_code = def_t

        def_p = str(info.get("default_persona_variant") or "").strip()
        if def_p:
            self._default_persona_variant_code = def_p

        raw_exp_depths = info.get("explanation_depths")
        if isinstance(raw_exp_depths, (list, tuple)) and raw_exp_depths:
            parsed_e: list[tuple[str, str]] = []
            for item in raw_exp_depths:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    code, lbl = normalize_explanation_depth(str(item[0]).strip()), str(item[1]).strip()
                    if code in VALID_EXPLANATION_DEPTHS and lbl:
                        parsed_e.append((code, lbl))
            if parsed_e:
                self._explanation_depth_choices = parsed_e

        def_ret = str(info.get("default_info_retention") or "").strip().lower()
        if def_ret in ("preserve_all", "keep_core"):
            self._default_info_retention_code = def_ret

        def_sty = str(info.get("default_dialogue_style") or "").strip().lower()
        if def_sty in ("tutor_1on1", "lecture", "conversational", "immersive"):
            self._default_dialogue_style_code = def_sty

        def_exp_raw = str(info.get("default_explanation_depth") or "").strip()
        if def_exp_raw:
            def_exp = normalize_explanation_depth(def_exp_raw)
            if def_exp in VALID_EXPLANATION_DEPTHS:
                self._default_explanation_depth_code = def_exp

    def get_selected_info_retention(self) -> str:
        return self._info_retention_label_to_code.get(
            self.info_retention_var.get().strip(),
            self._default_info_retention_code,
        )

    def get_selected_dialogue_style(self) -> str:
        return self._dialogue_style_label_to_code.get(
            self.dialogue_style_var.get().strip(),
            self._default_dialogue_style_code,
        )

    def get_selected_explanation_depth(self) -> str:
        raw = self.explanation_depth_var.get().strip()
        if raw in self._explanation_depth_label_to_code:
            return self._explanation_depth_label_to_code[raw]
        return normalize_explanation_depth(raw or self._default_explanation_depth_code)

    def _set_custom_instruction_foreground(self, color: str) -> None:
        w = getattr(self, "ent_custom_instruction", None)
        if w is None:
            return
        try:
            w.configure(foreground=color)
        except Exception:
            try:
                w.configure(fg=color)
            except Exception:
                pass

    def _refresh_custom_instruction_tooltip(self) -> None:
        tip = getattr(self, "_custom_instruction_tooltip", None)
        if tip is None:
            return
        cur = self.get_custom_instruction()
        if cur:
            tip.set_text(
                f"현재 추가 요청 ({len(cur)}/300자):\n{cur}\n\n"
                "직접 이어서 수정·추가 입력하거나 ▼에서 프리셋을 선택할 수 있습니다."
            )
        else:
            tip.set_text(
                "직접 입력하거나 ▼에서 프리셋을 선택한 뒤 추가 내용을 이어서 입력할 수 있습니다.\n"
                f"• OX 프리셋: {CUSTOM_INSTRUCTION_OX_NATURAL_PRESET}"
            )

    def _focus_custom_instruction_end(self) -> None:
        w = getattr(self, "ent_custom_instruction", None)
        if w is None:
            return
        try:
            if not w.winfo_exists():
                return
            w.selection_clear()
            w.icursor("end")
            w.xview_moveto(1.0)
        except Exception:
            pass

    def get_custom_instruction(self) -> str:
        raw = str(self.custom_instruction_var.get() or "").strip()
        if self._custom_instruction_placeholder_active or raw == CUSTOM_INSTRUCTION_PLACEHOLDER:
            return ""
        if raw in self._custom_instruction_preset_label_to_text:
            raw = self._custom_instruction_preset_label_to_text[raw]
            if not raw:
                return ""
        mod = _get_persona_adapter_module()
        san_fn = getattr(mod, "sanitize_custom_instruction", None) if mod is not None else None
        return str(san_fn(raw)) if callable(san_fn) else raw[:300]

    def select_custom_instruction_preset(self, label_or_text: str) -> str:
        """Select a custom instruction preset by display label (or set custom text) and place cursor at end."""
        key = str(label_or_text or "").strip()
        resolved = self._custom_instruction_preset_label_to_text.get(key, key)
        self._custom_instruction_placeholder_active = False
        self.custom_instruction_var.set(resolved)
        self._set_custom_instruction_foreground("#0F172A")
        if not resolved:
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
            try:
                self.after_idle(self._focus_custom_instruction_end)
            except Exception:
                pass
        self._refresh_custom_instruction_tooltip()
        return self.get_custom_instruction()

    def _on_custom_instruction_dropdown_open(self) -> None:
        if self._custom_instruction_placeholder_active or self.custom_instruction_var.get() == CUSTOM_INSTRUCTION_PLACEHOLDER:
            self._custom_instruction_placeholder_active = False
            self.custom_instruction_var.set("")
            self._set_custom_instruction_foreground("#0F172A")

    def _on_custom_instruction_preset_selected(self, _event: Any = None) -> None:
        raw = str(self.custom_instruction_var.get() or "").strip()
        if raw in self._custom_instruction_preset_label_to_text:
            resolved = self._custom_instruction_preset_label_to_text[raw]
            self._custom_instruction_placeholder_active = False
            self.custom_instruction_var.set(resolved)
            self._set_custom_instruction_foreground("#0F172A")
            try:
                self.after_idle(self._focus_custom_instruction_end)
            except Exception:
                pass
        self._refresh_custom_instruction_tooltip()

    def _apply_custom_instruction_placeholder(self) -> None:
        if not hasattr(self, "ent_custom_instruction") or self.ent_custom_instruction is None:
            return
        cur = str(self.custom_instruction_var.get() or "").strip()
        if not cur:
            self._custom_instruction_placeholder_active = True
            self.custom_instruction_var.set(CUSTOM_INSTRUCTION_PLACEHOLDER)
            self._set_custom_instruction_foreground("#94A3B8")
        self._refresh_custom_instruction_tooltip()

    def _on_custom_instruction_focus_in(self, _event: Any = None) -> None:
        if self._custom_instruction_placeholder_active or self.custom_instruction_var.get() == CUSTOM_INSTRUCTION_PLACEHOLDER:
            self._custom_instruction_placeholder_active = False
            self.custom_instruction_var.set("")
        self._set_custom_instruction_foreground("#0F172A")

    def _on_custom_instruction_focus_out(self, _event: Any = None) -> None:
        try:
            focused = self.focus_get()
            w = getattr(self, "ent_custom_instruction", None)
            if focused is not None and w is not None:
                if focused is w or str(focused).startswith(f"{str(w)}."):
                    return
        except Exception:
            pass
        raw = str(self.custom_instruction_var.get() or "").strip()
        if raw in self._custom_instruction_preset_label_to_text:
            resolved = self._custom_instruction_preset_label_to_text[raw]
            self._custom_instruction_placeholder_active = False
            self.custom_instruction_var.set(resolved)
            raw = resolved
        if not raw:
            self._apply_custom_instruction_placeholder()
        self._refresh_custom_instruction_tooltip()

    def _on_custom_instruction_var_changed(self, *_args: Any) -> None:
        val = str(self.custom_instruction_var.get() or "")
        if val == CUSTOM_INSTRUCTION_PLACEHOLDER and self._custom_instruction_placeholder_active:
            self._refresh_custom_instruction_tooltip()
            return
        if val != CUSTOM_INSTRUCTION_PLACEHOLDER:
            self._custom_instruction_placeholder_active = False
            self._set_custom_instruction_foreground("#0F172A")
        self._refresh_custom_instruction_tooltip()
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()

    def get_batch_auto_mode(self) -> str:
        """Return currently selected batch auto scope: `adapt_verify` or `adapt_verify_synth`."""
        raw = self.batch_auto_mode_var.get() if hasattr(self, "batch_auto_mode_var") else DEFAULT_BATCH_AUTO_MODE
        return normalize_batch_auto_mode(raw)

    def set_batch_auto_mode(self, mode: str) -> str:
        """Select the batch auto scope (`adapt_verify` or `adapt_verify_synth`) and refresh UI."""
        clean = normalize_batch_auto_mode(mode)
        if hasattr(self, "batch_auto_mode_var"):
            if self.batch_auto_mode_var.get() != clean:
                self.batch_auto_mode_var.set(clean)
            else:
                self._refresh_batch_auto_button()
                self._persist_adaptation_prefs()
        return clean

    def _refresh_batch_auto_button(self) -> None:
        if self._destroyed or not hasattr(self, "btn_batch_run_all"):
            return
        mode = self.get_batch_auto_mode()
        is_no_synth = mode == "adapt_verify"
        bar_bg = "#EEF2FF" if is_no_synth else "#FFF1F4"
        bar_border = "#C7D2FE" if is_no_synth else "#FECDD3"
        title_fg = "#3730A3" if is_no_synth else "#9F1239"
        btn_txt = "🚀 일괄 자동 (각색+검증)" if is_no_synth else "🚀 일괄 자동 (각색+검증+녹음)"
        btn_bg = "#4F46E5" if is_no_synth else "#FB7390"
        btn_abg = "#4338CA" if is_no_synth else "#E45C7A"
        try:
            self.btn_batch_run_all.configure(text=btn_txt, bg=btn_bg, activebackground=btn_abg)
            if hasattr(self, "_batch_auto_bar"):
                self._batch_auto_bar.configure(bg=bar_bg, highlightbackground=bar_border)
            if hasattr(self, "lbl_batch_auto_title"):
                self.lbl_batch_auto_title.configure(bg=bar_bg, fg=title_fg)
            if hasattr(self, "rb_batch_auto_adapt_verify"):
                self.rb_batch_auto_adapt_verify.configure(
                    bg=bar_bg,
                    activebackground=bar_bg,
                    fg=("#3730A3" if is_no_synth else "#475569"),
                )
            if hasattr(self, "rb_batch_auto_full"):
                self.rb_batch_auto_full.configure(
                    bg=bar_bg,
                    activebackground=bar_bg,
                    fg=("#9F1239" if not is_no_synth else "#475569"),
                )
        except Exception:
            pass

    def _on_batch_auto_mode_changed(self, *_args: Any) -> None:
        if self._destroyed:
            return
        self._refresh_batch_auto_button()
        self._persist_adaptation_prefs()

    def _persist_adaptation_prefs(self) -> None:
        ret = self.get_selected_info_retention()
        sty = self.get_selected_dialogue_style()
        exp = self.get_selected_explanation_depth()
        apply_traits = bool(self.apply_trait_weights_var.get()) if hasattr(self, "apply_trait_weights_var") else True
        batch_auto_mode = self.get_batch_auto_mode() if hasattr(self, "batch_auto_mode_var") else DEFAULT_BATCH_AUTO_MODE
        self._apply_trait_weights_flag = apply_traits
        saver = getattr(self.app, "save_voice_reader_adaptation_prefs", None)
        if callable(saver):
            try:
                _call_with_supported_kwargs(
                    saver,
                    info_retention=ret,
                    dialogue_style=sty,
                    explanation_depth=exp,
                    apply_trait_weights=apply_traits,
                    batch_auto_mode=batch_auto_mode,
                )
                return
            except Exception:
                pass
        app_cfg = getattr(self.app, "cfg", None)
        if isinstance(app_cfg, dict):
            app_cfg["voice_reader_info_retention"] = ret
            app_cfg["voice_reader_dialogue_style"] = sty
            app_cfg["voice_reader_explanation_depth"] = exp
            app_cfg["voice_reader_apply_trait_weights"] = apply_traits
            app_cfg["voice_reader_batch_auto_mode"] = batch_auto_mode

    def _on_adaptation_axis_changed(self, *_args: Any) -> None:
        ret = self.get_selected_info_retention()
        sty = self.get_selected_dialogue_style()
        legacy = "preserve_info" if ret == "preserve_all" else ("immersive" if sty == "immersive" else "conversational")
        legacy_lbl = self._intensity_code_to_label.get(legacy)
        if legacy_lbl and self.adaptation_intensity_var.get() != legacy_lbl:
            try:
                self.adaptation_intensity_var.set(legacy_lbl)
            except Exception:
                pass
        if not self._loading_batch_item:
            self._persist_adaptation_prefs()
            self._on_batch_item_setting_changed()
        self.refresh_trait_weights_ui()

    # -----------------------------------------------------------------------
    # UI Construction
    # -----------------------------------------------------------------------

    def _build_ui(self) -> None:
        # 1. Pinned Top MomoTalk Coral Header
        hdr = tk.Frame(self, bg="#FB7390", padx=16, pady=9)
        hdr.pack(side="top", fill="x")

        hdr_left = tk.Frame(hdr, bg="#FB7390")
        hdr_left.pack(side="left", fill="x", expand=True)
        tk.Label(
            hdr_left,
            text="📖 보이스 낭독 스튜디오",
            bg="#FB7390",
            fg="#FFFFFF",
            font=("Malgun Gothic", 12, "bold"),
            anchor="w",
        ).pack(side="top", fill="x")
        tk.Label(
            hdr_left,
            text="문서나 텍스트를 캐릭터 말투로 각색하고 스튜디오 고음질 WAV/MP3로 저장합니다",
            bg="#FB7390",
            fg="#FFF1F2",
            font=("Malgun Gothic", 8),
            anchor="w",
        ).pack(side="top", fill="x")

        # 1b. Pinned Live Colab Connection Status Bar (always visible, never truncated)
        self._status_bar_outer = tk.Frame(self, bg="#CBD5E1")
        self._status_bar_outer.pack(side="top", fill="x")
        status_bar = tk.Frame(self._status_bar_outer, bg="#F1F5F9", padx=14, pady=6)
        status_bar.pack(side="top", fill="x", pady=(0, 1))

        status_left = tk.Frame(status_bar, bg="#F1F5F9")
        status_left.pack(side="left", fill="x", expand=True)

        self.lbl_engine_pill = tk.Label(
            status_left,
            text=("🐟 Fish Audio (s3-pro-free)" if not self._has_any_colab else "🟡 연결 확인 중..."),
            bg=("#0F766E" if not self._has_any_colab else "#D97706"),
            fg="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            padx=10,
            pady=3,
        )
        self.lbl_engine_pill.pack(side="left")

        self._engine_pill_tooltip = _StudioTooltip(self.lbl_engine_pill, "")
        self.lbl_colab_compact_status: tk.Label | None = None
        self.btn_unified_engine_switch: tk.Button | None = None
        self._unified_switch_tooltip: _StudioTooltip | None = None
        self._unified_switch_busy: bool = False
        self._compact_colab_tooltip = None
        self.btn_refresh_colab: tk.Button | None = None
        self.btn_connect_colab: tk.Button | None = None

        if self._has_any_colab:
            self.lbl_colab_compact_status = tk.Label(
                status_left,
                text="",
                bg="#64748B",
                fg="#FFFFFF",
                font=("Malgun Gothic", 8, "bold"),
                padx=8,
                pady=3,
            )
            # Shown only when Fish Audio / Drama 3 is explicitly selected

            # High-VRAM unified single-session hot-swap button (shown ONLY on 70GB+ SM80+ sessions)
            self.btn_unified_engine_switch = tk.Button(
                status_left,
                text="⚡ Drama 3 전환",
                command=self._on_unified_engine_switch_clicked,
                bg="#EDE9FE",
                fg="#5B21B6",
                activebackground="#DDD6FE",
                activeforeground="#4C1D95",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                highlightbackground="#C4B5FD",
                highlightthickness=1,
                padx=8,
                pady=2,
                cursor="hand2",
            )
            self._unified_switch_tooltip = _StudioTooltip(
                self.btn_unified_engine_switch,
                "고VRAM 단일 세션 무재연결 핫스왑: 같은 Colab 세션에서 S2-Pro(LoRA) ↔ Drama 3(FP8)을 바로 전환합니다.",
            )
            self._compact_colab_tooltip = _StudioTooltip(self.lbl_colab_compact_status, "")

            status_right = tk.Frame(status_bar, bg="#F1F5F9")
            status_right.pack(side="right", padx=(8, 0))

            if self._has_drama3:
                self.btn_toggle_drama3_bar = tk.Button(
                    status_right,
                    text="🎬 Drama 3",
                    command=self._toggle_drama3_bar,
                    bg="#EDE9FE",
                    fg="#5B21B6",
                    activebackground="#DDD6FE",
                    activeforeground="#4C1D95",
                    font=("Malgun Gothic", 8, "bold"),
                    relief="flat",
                    highlightbackground="#C4B5FD",
                    highlightthickness=1,
                    padx=8,
                    pady=2,
                    cursor="hand2",
                )
                self.btn_toggle_drama3_bar.pack(side="left", padx=(0, 5))

            if self._has_colab_s2pro:
                self.btn_refresh_colab = tk.Button(
                    status_right,
                    text="🔄 확인",
                    command=self._on_refresh_colab_clicked,
                    bg="#FFFFFF",
                    fg="#334155",
                    activebackground="#E2E8F0",
                    activeforeground="#0F172A",
                    font=("Malgun Gothic", 8, "bold"),
                    relief="flat",
                    highlightbackground="#CBD5E1",
                    highlightthickness=1,
                    padx=8,
                    pady=2,
                    cursor="hand2",
                )
                self.btn_refresh_colab.pack(side="left", padx=(0, 5))

                self.btn_connect_colab = tk.Button(
                    status_right,
                    text="🚀 코랩 연결",
                    command=self._on_connect_colab_clicked,
                    bg="#0F766E",
                    fg="#FFFFFF",
                    activebackground="#115E59",
                    activeforeground="#FFFFFF",
                    font=("Malgun Gothic", 8, "bold"),
                    relief="flat",
                    padx=9,
                    pady=3,
                    cursor="hand2",
                )
                self.btn_connect_colab.pack(side="left")

        # 1c. Private Feature-Gated Drama 3 Connection Bar (completely omitted when has_drama3 is False)
        if self._has_drama3:
            self._drama3_bar_outer = tk.Frame(self, bg="#DDD6FE")
            self._drama3_bar = tk.Frame(self._drama3_bar_outer, bg="#F5F3FF", padx=14, pady=5)
            self._drama3_bar.pack(side="top", fill="x", pady=(0, 1))

            # Row 1: Status pill (left) + GPU selector, 1-click Auto Connect, GPU Return (right)
            d3_row1 = tk.Frame(self._drama3_bar, bg="#F5F3FF")
            d3_row1.pack(side="top", fill="x")

            d3_left = tk.Frame(d3_row1, bg="#F5F3FF")
            d3_left.pack(side="left", fill="x", expand=True)

            self.lbl_drama3_pill = tk.Label(
                d3_left,
                text="⚪ Drama 3 미설정",
                bg="#64748B",
                fg="#FFFFFF",
                font=("Malgun Gothic", 8, "bold"),
                padx=9,
                pady=3,
            )
            self.lbl_drama3_pill.pack(side="left")
            self._drama3_pill_tooltip = _StudioTooltip(self.lbl_drama3_pill, "")

            d3_right = tk.Frame(d3_row1, bg="#F5F3FF")
            d3_right.pack(side="right", padx=(6, 0))

            self.cmb_drama3_gpu = ttk.Combobox(
                d3_right,
                textvariable=self.drama3_gpu_var,
                values=[lbl for _, lbl in self._drama3_gpu_choices],
                state="readonly",
                width=15,
                font=("Malgun Gothic", 8, "bold"),
            )
            self.cmb_drama3_gpu.pack(side="left", padx=(0, 4))
            self.cmb_drama3_gpu.bind("<<ComboboxSelected>>", self._on_drama3_gpu_changed)
            self._drama3_gpu_tooltip = _StudioTooltip(
                self.cmb_drama3_gpu,
                "Drama 3 Colab GPU 선택\n"
                "• G4 96GB (기본 · 가성비 추천, 네이티브 FP8)\n"
                "• A100 80GB (40GB 배정 시 즉시 차단·재요청)\n"
                "• H100 80GB (초고속 · 대량 장편용)",
            )

            self.btn_drama3_auto_connect = tk.Button(
                d3_right,
                text="⚡ 자동 연결",
                command=self._on_drama3_auto_connect_clicked,
                bg="#6D28D9",
                fg="#FFFFFF",
                activebackground="#5B21B6",
                activeforeground="#FFFFFF",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                padx=9,
                pady=2,
                cursor="hand2",
            )
            self.btn_drama3_auto_connect.pack(side="left", padx=(0, 4))

            self.btn_drama3_shutdown = tk.Button(
                d3_right,
                text="🛑 GPU 반납",
                command=self._on_drama3_shutdown_clicked,
                bg="#FEE2E2",
                fg="#B91C1C",
                activebackground="#FECACA",
                activeforeground="#991B1B",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                highlightbackground="#FCA5A5",
                highlightthickness=1,
                padx=7,
                pady=2,
                cursor="hand2",
            )
            self.btn_drama3_shutdown.pack(side="left")

            # Row 2: Manual fallback actions pinned right FIRST so long hints/errors NEVER clip buttons!
            d3_row2 = tk.Frame(self._drama3_bar, bg="#F5F3FF")
            d3_row2.pack(side="top", fill="x", pady=(4, 0))

            d3_fallback = tk.Frame(d3_row2, bg="#F5F3FF")
            d3_fallback.pack(side="right", padx=(6, 0))

            self.lbl_drama3_cli_hint = tk.Label(
                d3_row2,
                text="브라우저 없이 원클릭 연결 · A100 선택 시 40GB 자동 차단",
                bg="#F5F3FF",
                fg="#6D28D9",
                font=("Malgun Gothic", 8),
                anchor="w",
            )
            self.lbl_drama3_cli_hint.pack(side="left", fill="x", expand=True)
            self._drama3_cli_hint_tooltip = _StudioTooltip(self.lbl_drama3_cli_hint, "")

            self.btn_drama3_notebook = tk.Button(
                d3_fallback,
                text="🚀 노트북",
                command=self._on_drama3_notebook_clicked,
                bg="#FFFFFF",
                fg="#5B21B6",
                activebackground="#EDE9FE",
                activeforeground="#4C1D95",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                highlightbackground="#C4B5FD",
                highlightthickness=1,
                padx=7,
                pady=1,
                cursor="hand2",
            )
            self.btn_drama3_notebook.pack(side="left", padx=(0, 4))

            self.btn_drama3_paste = tk.Button(
                d3_fallback,
                text="📋 연결 붙여넣기",
                command=self._on_drama3_paste_clicked,
                bg="#FFFFFF",
                fg="#4C1D95",
                activebackground="#EDE9FE",
                activeforeground="#4C1D95",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                highlightbackground="#C4B5FD",
                highlightthickness=1,
                padx=7,
                pady=1,
                cursor="hand2",
            )
            self.btn_drama3_paste.pack(side="left", padx=(0, 4))

            self.btn_drama3_drive = tk.Button(
                d3_fallback,
                text="🔄 Drive 연결",
                command=self._on_drama3_drive_clicked,
                bg="#FFFFFF",
                fg="#0F766E",
                activebackground="#CCFBF1",
                activeforeground="#115E59",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                highlightbackground="#99F6E4",
                highlightthickness=1,
                padx=7,
                pady=1,
                cursor="hand2",
            )
            self.btn_drama3_drive.pack(side="left")

        # 2. Pinned Bottom Footer (Progress + Generate / Stop / Preview / Open Folder)
        if callable(make_pinned_footer):
            footer = make_pinned_footer(
                self,
                bg="#FFFFFF",
                border_color="#CBD5E1",
                padx=14,
                pady=(8, 10),
            )
        else:
            footer = tk.Frame(self, bg="#FFFFFF", padx=14, pady=10)
            footer.pack(side="bottom", fill="x")

        prog_row = tk.Frame(footer, bg="#FFFFFF")
        prog_row.pack(side="top", fill="x", pady=(0, 6))
        self.progress_bar = ttk.Progressbar(
            prog_row,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
        )
        self.progress_bar.pack(side="top", fill="x", pady=(0, 4))
        self.lbl_progress_status = tk.Label(
            prog_row,
            text="대기 중 · 파일을 불러오거나 텍스트를 입력한 뒤 녹음 버튼을 눌러 주세요.",
            bg="#FFFFFF",
            fg="#475569",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
            wraplength=560,
        )
        self.lbl_progress_status.pack(side="top", fill="x")
        self._progress_status_tooltip = _StudioTooltip(self.lbl_progress_status, "")
        if callable(bind_responsive_wrap):
            try:
                bind_responsive_wrap(self.lbl_progress_status, pad=12, min_wrap=260, container=prog_row)
            except Exception:
                pass

        # Conditional resume banner (shown only when a valid disk checkpoint matches current script/settings)
        self._resume_bar = tk.Frame(
            footer,
            bg="#ECFEFF",
            highlightbackground="#99F6E4",
            highlightthickness=1,
            padx=8,
            pady=4,
        )
        self.lbl_resume_banner = tk.Label(
            self._resume_bar,
            text="",
            bg="#ECFEFF",
            fg="#0F766E",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            justify="left",
        )
        self.lbl_resume_banner.pack(side="left", fill="x", expand=True)
        self.btn_reset_checkpoint = tk.Button(
            self._resume_bar,
            text="🔄 임시저장 초기화",
            command=self._on_reset_checkpoint_clicked,
            bg="#FFFFFF",
            fg="#475569",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#CBD5E1",
            highlightthickness=1,
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_reset_checkpoint.pack(side="right", padx=(8, 0))

        # Private Feature-Gated Drama 3 GPU auto-return checkbox (default OFF, shown when Drama 3 selected)
        if self._has_drama3:
            self._drama3_footer_row = tk.Frame(footer, bg="#F5F3FF", padx=8, pady=3)
            self.chk_drama3_auto_return = tk.Checkbutton(
                self._drama3_footer_row,
                text="완료 후 Drama 3 GPU 즉시 반납",
                variable=self.drama3_auto_return_var,
                bg="#F5F3FF",
                fg="#4C1D95",
                activebackground="#F5F3FF",
                activeforeground="#4C1D95",
                selectcolor="#FFFFFF",
                font=("Malgun Gothic", 8, "bold"),
                cursor="hand2",
            )
            self.chk_drama3_auto_return.pack(side="left")

        self._btn_row_top = tk.Frame(footer, bg="#FFFFFF")
        self._btn_row_top.pack(side="top", fill="x", pady=(2, 4))
        self.btn_generate = tk.Button(
            self._btn_row_top,
            text="🎙️ 녹음 파일 생성 및 저장 (다운로드)",
            command=self._on_generate_clicked,
            bg="#0F766E",
            fg="#FFFFFF",
            activebackground="#115E59",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 10, "bold"),
            relief="flat",
            padx=14,
            pady=8,
            cursor="hand2",
        )
        self.btn_generate.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_cancel = tk.Button(
            self._btn_row_top,
            text="⏹️ 생성 중지",
            command=self._on_cancel_clicked,
            bg="#FEE2E2",
            fg="#B91C1C",
            activebackground="#FECACA",
            activeforeground="#991B1B",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=8,
            cursor="hand2",
            state="disabled",
        )
        self.btn_cancel.pack(side="right")

        btn_row_bottom = tk.Frame(footer, bg="#FFFFFF")
        btn_row_bottom.pack(side="top", fill="x")
        self.btn_preview = tk.Button(
            btn_row_bottom,
            text="▶️ 완성 파일 미리 듣기",
            command=self._on_preview_clicked,
            bg="#EFF6FF",
            fg="#1D4ED8",
            activebackground="#DBEAFE",
            activeforeground="#1E40AF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
            state="disabled",
        )
        self.btn_preview.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_open_folder = tk.Button(
            btn_row_bottom,
            text="📂 저장 폴더 열기",
            command=self._on_open_folder_clicked,
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
            state="disabled",
        )
        self.btn_open_folder.pack(side="right")

        # 3. Scrollable Main Body
        if ScrollableFrame is not None:
            self._scroll = ScrollableFrame(self, bg="#F6F8FB")
            self._scroll.pack(side="top", fill="both", expand=True)
            body = self._scroll.inner
        else:
            self._scroll = None
            body = tk.Frame(self, bg="#F6F8FB")
            body.pack(side="top", fill="both", expand=True)

        content = tk.Frame(body, bg="#F6F8FB", padx=14, pady=10)
        content.pack(side="top", fill="both", expand=True)

        # --- Card 0: Multi-Script Batch Queue (compact when empty, auto-expands with items) ---
        batch_outer = tk.Frame(content, bg="#99F6E4", padx=1, pady=1)
        batch_outer.pack(side="top", fill="x", pady=(0, 10))
        card_batch = tk.Frame(batch_outer, bg="#FFFFFF", padx=12, pady=9)
        card_batch.pack(side="top", fill="both", expand=True)

        batch_hdr = tk.Frame(card_batch, bg="#FFFFFF")
        batch_hdr.pack(side="top", fill="x")
        tk.Label(
            batch_hdr,
            text="📋 다중 대본 대기열 (일괄 처리)",
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="left")

        self.lbl_batch_summary = tk.Label(
            batch_hdr,
            text="대기열 비어 있음",
            bg="#F0FDFA",
            fg="#0F766E",
            font=("Malgun Gothic", 8, "bold"),
            padx=7,
            pady=2,
        )
        self.lbl_batch_summary.pack(side="left", padx=(8, 0))

        batch_hdr_btns = tk.Frame(batch_hdr, bg="#FFFFFF")
        batch_hdr_btns.pack(side="right")

        self.btn_batch_add_files = tk.Button(
            batch_hdr_btns,
            text="📚 여러 파일 추가",
            command=self._on_batch_add_files_clicked,
            bg="#0F766E",
            fg="#FFFFFF",
            activebackground="#115E59",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
        )
        self.btn_batch_add_files.pack(side="left", padx=(0, 4))

        self.btn_batch_add_current = tk.Button(
            batch_hdr_btns,
            text="➕ 현재 대본 담기",
            command=self._on_batch_add_current_clicked,
            bg="#F0FDFA",
            fg="#0F766E",
            activebackground="#CCFBF1",
            activeforeground="#115E59",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#99F6E4",
            highlightthickness=1,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_add_current.pack(side="left", padx=(0, 4))

        self.btn_batch_add_blank = tk.Button(
            batch_hdr_btns,
            text="📝 빈 대본",
            command=self._on_batch_add_blank_clicked,
            bg="#F8FAFC",
            fg="#334155",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#CBD5E1",
            highlightthickness=1,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_add_blank.pack(side="left")

        self.lbl_batch_empty_hint = tk.Label(
            card_batch,
            text="여러 파일을 올려 대본마다 캐릭터·각색 옵션을 다르게 지정하고 한꺼번에 각색·검증·녹음할 수 있습니다.",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        self.lbl_batch_empty_hint.pack(side="top", fill="x", pady=(4, 0))

        # Expanded queue body (hidden until at least 1 item is added)
        self._batch_body = tk.Frame(card_batch, bg="#FFFFFF")

        tree_wrap = tk.Frame(self._batch_body, bg="#CBD5E1", bd=1)
        tree_wrap.pack(side="top", fill="x", pady=(6, 5))

        self.tree_batch = ttk.Treeview(
            tree_wrap,
            columns=("idx", "title", "character", "adapt", "status"),
            show="headings",
            selectmode="browse",
            height=5,
        )
        self.tree_batch.heading("idx", text="#")
        self.tree_batch.heading("title", text="대본")
        self.tree_batch.heading("character", text="캐릭터")
        self.tree_batch.heading("adapt", text="대본 각색")
        self.tree_batch.heading("status", text="상태")
        self.tree_batch.column("idx", width=32, minwidth=28, stretch=False, anchor="center")
        self.tree_batch.column("title", width=165, minwidth=100, stretch=True, anchor="w")
        self.tree_batch.column("character", width=125, minwidth=90, stretch=False, anchor="w")
        self.tree_batch.column("adapt", width=195, minwidth=125, stretch=True, anchor="w")
        self.tree_batch.column("status", width=112, minwidth=92, stretch=False, anchor="center")

        batch_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree_batch.yview)
        self.tree_batch.configure(yscrollcommand=batch_scroll.set)
        batch_scroll.pack(side="right", fill="y")
        self.tree_batch.pack(side="left", fill="both", expand=True)
        self.tree_batch.bind("<<TreeviewSelect>>", self._on_batch_tree_selected)

        # Queue item management bar
        batch_mgmt_row = tk.Frame(self._batch_body, bg="#FFFFFF")
        batch_mgmt_row.pack(side="top", fill="x", pady=(0, 5))

        self.btn_batch_move_up = tk.Button(
            batch_mgmt_row,
            text="⬆️ 위로",
            command=lambda: self._on_batch_move_clicked(-1),
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_move_up.pack(side="left", padx=(0, 4))

        self.btn_batch_move_down = tk.Button(
            batch_mgmt_row,
            text="⬇️ 아래로",
            command=lambda: self._on_batch_move_clicked(1),
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_move_down.pack(side="left", padx=(0, 4))

        self.btn_batch_reset_status = tk.Button(
            batch_mgmt_row,
            text="🔄 상태 초기화",
            command=self._on_batch_reset_status_clicked,
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_reset_status.pack(side="left", padx=(0, 4))

        self.btn_batch_remove = tk.Button(
            batch_mgmt_row,
            text="🗑️ 선택 삭제",
            command=self._on_batch_remove_clicked,
            bg="#FEF2F2",
            fg="#B91C1C",
            activebackground="#FEE2E2",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_remove.pack(side="left", padx=(0, 4))

        self.btn_batch_clear = tk.Button(
            batch_mgmt_row,
            text="🧹 목록 비우기",
            command=self._on_batch_clear_clicked,
            bg="#F8FAFC",
            fg="#64748B",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#CBD5E1",
            highlightthickness=1,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_batch_clear.pack(side="right")

        # Active-item per-script toggle & status/filename preview bar
        self._batch_active_bar = tk.Frame(
            self._batch_body,
            bg="#F0FDFA",
            highlightbackground="#99F6E4",
            highlightthickness=1,
            padx=8,
            pady=5,
        )
        self._batch_active_bar.pack(side="top", fill="x", pady=(0, 6))

        active_top = tk.Frame(self._batch_active_bar, bg="#F0FDFA")
        active_top.pack(side="top", fill="x")
        self.lbl_batch_active_info = tk.Label(
            active_top,
            text="",
            bg="#F0FDFA",
            fg="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            justify="left",
        )
        self.lbl_batch_active_info.pack(side="left", fill="x", expand=True)

        active_bottom = tk.Frame(self._batch_active_bar, bg="#F0FDFA")
        active_bottom.pack(side="top", fill="x", pady=(3, 0))
        self.chk_batch_item_adapt = tk.Checkbutton(
            active_bottom,
            text="일괄 처리 시 이 대본 AI 각색 실행",
            variable=self.batch_item_adapt_enabled_var,
            bg="#F0FDFA",
            fg="#115E59",
            activebackground="#F0FDFA",
            activeforeground="#115E59",
            selectcolor="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        )
        self.chk_batch_item_adapt.pack(side="left")

        self.btn_batch_reset_adapted = tk.Button(
            active_bottom,
            text="🔄 재각색 대상으로",
            command=self._on_batch_reset_adapted_clicked,
            bg="#FFFFFF",
            fg="#4338CA",
            activebackground="#EEF2FF",
            font=("Malgun Gothic", 7, "bold"),
            relief="flat",
            highlightbackground="#C7D2FE",
            highlightthickness=1,
            padx=6,
            pady=1,
            cursor="hand2",
        )

        self.lbl_batch_filename_preview = tk.Label(
            active_bottom,
            text="",
            bg="#F0FDFA",
            fg="#475569",
            font=("Malgun Gothic", 8),
            anchor="e",
        )
        self.lbl_batch_filename_preview.pack(side="right")

        # Batch auto execution bar (user selects `각색+검증` vs `각색+검증+녹음`)
        self._batch_auto_bar = tk.Frame(
            self._batch_body,
            bg="#FFF1F4",
            highlightbackground="#FECDD3",
            highlightthickness=1,
            padx=8,
            pady=5,
        )
        self._batch_auto_bar.pack(side="top", fill="x", pady=(0, 5))

        self.lbl_batch_auto_title = tk.Label(
            self._batch_auto_bar,
            text="일괄 자동:",
            bg="#FFF1F4",
            fg="#9F1239",
            font=("Malgun Gothic", 8, "bold"),
        )
        self.lbl_batch_auto_title.pack(side="left", padx=(0, 6))

        self.rb_batch_auto_adapt_verify = tk.Radiobutton(
            self._batch_auto_bar,
            text=BATCH_AUTO_MODE_CHOICES[0][1],
            variable=self.batch_auto_mode_var,
            value="adapt_verify",
            bg="#FFF1F4",
            fg="#475569",
            activebackground="#FFF1F4",
            selectcolor="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        )
        self.rb_batch_auto_adapt_verify.pack(side="left", padx=(0, 8))

        self.rb_batch_auto_full = tk.Radiobutton(
            self._batch_auto_bar,
            text=BATCH_AUTO_MODE_CHOICES[1][1],
            variable=self.batch_auto_mode_var,
            value="adapt_verify_synth",
            bg="#FFF1F4",
            fg="#9F1239",
            activebackground="#FFF1F4",
            selectcolor="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        )
        self.rb_batch_auto_full.pack(side="left", padx=(0, 8))

        self.btn_batch_run_all = tk.Button(
            self._batch_auto_bar,
            text="🚀 일괄 자동 (각색+검증+녹음)",
            command=self._on_batch_run_all_clicked,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )
        self.btn_batch_run_all.pack(side="right", fill="x", expand=True)
        self._batch_run_all_tooltip = _StudioTooltip(
            self.btn_batch_run_all,
            "선택한 범위대로 대기열 대본을 순서대로 자동 처리합니다.\n"
            "• 각색+검증: AI 각색 후 즉시 검증·교정까지 자동 실행 (녹음 없음)\n"
            "• 각색+검증+녹음: 각색·검증·교정 후 선택한 폴더에 음성 파일까지 일괄 녹음",
        )
        self._refresh_batch_auto_button()

        # Batch execution buttons (step-by-step pipeline: 각색 → 검증 → 녹음)
        batch_run_row1 = tk.Frame(self._batch_body, bg="#FFFFFF")
        batch_run_row1.pack(side="top", fill="x", pady=(0, 4))

        self.btn_batch_adapt_all = tk.Button(
            batch_run_row1,
            text="✨ 대기열 전체 각색",
            command=self._on_batch_adapt_all_clicked,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self.btn_batch_adapt_all.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_batch_verify_all = tk.Button(
            batch_run_row1,
            text="🔍 대기열 전체 검증",
            command=self._on_batch_verify_all_clicked,
            bg="#F0FDFA",
            fg="#0F766E",
            activebackground="#CCFBF1",
            activeforeground="#115E59",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#99F6E4",
            highlightthickness=1,
            padx=10,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self.btn_batch_verify_all.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_batch_synth_all = tk.Button(
            batch_run_row1,
            text="🎙️ 대기열 전체 녹음",
            command=self._on_batch_synth_all_clicked,
            bg="#0F766E",
            fg="#FFFFFF",
            activebackground="#115E59",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self.btn_batch_synth_all.pack(side="left", fill="x", expand=True)

        batch_run_row2 = tk.Frame(self._batch_body, bg="#FFFFFF")
        batch_run_row2.pack(side="top", fill="x", pady=(0, 5))

        self.btn_batch_save_scripts = tk.Button(
            batch_run_row2,
            text="💾 대본 일괄 저장",
            command=self._on_batch_save_scripts_clicked,
            bg="#ECFDF5",
            fg="#047857",
            activebackground="#D1FAE5",
            activeforeground="#065F46",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#A7F3D0",
            highlightthickness=1,
            padx=9,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self.btn_batch_save_scripts.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_batch_retry_failed = tk.Button(
            batch_run_row2,
            text="🔁 실패 항목만 재시도",
            command=self._on_batch_retry_failed_clicked,
            bg="#FFFBEB",
            fg="#B45309",
            activebackground="#FEF3C7",
            activeforeground="#92400E",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#FDE68A",
            highlightthickness=1,
            padx=10,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self.btn_batch_retry_failed.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_batch_stop = tk.Button(
            batch_run_row2,
            text="⏹️ 일괄 중지",
            command=self.stop_batch_operation,
            bg="#FEE2E2",
            fg="#B91C1C",
            activebackground="#FECACA",
            activeforeground="#991B1B",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self.btn_batch_stop.pack(side="right")

        self.batch_progress_bar = ttk.Progressbar(
            self._batch_body,
            variable=self.batch_progress_var,
            maximum=100.0,
            mode="determinate",
        )
        self.batch_progress_bar.pack(side="top", fill="x", pady=(0, 3))

        self.lbl_batch_progress = tk.Label(
            self._batch_body,
            text="대기열에서 대본을 클릭해 아래의 캐릭터·각색 옵션을 개별 설정한 뒤 실행해 주세요.",
            bg="#FFFFFF",
            fg="#475569",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        self.lbl_batch_progress.pack(side="top", fill="x")

        # --- Card 1: Document Load & Editable Text Preview ---
        card_doc = self._make_card(content, "1. 파일 불러오기 / 텍스트 입력")
        doc_bar = tk.Frame(card_doc, bg="#FFFFFF")
        doc_bar.pack(side="top", fill="x", pady=(0, 6))

        self.btn_open_file = tk.Button(
            doc_bar,
            text="📂 파일 선택 (.txt/.md/.docx/.srt/.html/.pdf)",
            command=self._on_open_file_clicked,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.btn_open_file.pack(side="left")

        self.btn_clear_text = tk.Button(
            doc_bar,
            text="🗑️ 지우기",
            command=self._on_clear_text_clicked,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=5,
            cursor="hand2",
        )
        self.btn_clear_text.pack(side="right")

        self.btn_save_script = tk.Button(
            doc_bar,
            text="💾 대본 저장",
            command=self._on_save_script_clicked,
            bg="#ECFDF5",
            fg="#047857",
            activebackground="#D1FAE5",
            activeforeground="#065F46",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            highlightbackground="#A7F3D0",
            highlightthickness=1,
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_save_script.pack(side="right", padx=(0, 6))
        self._save_script_tooltip = _StudioTooltip(
            self.btn_save_script,
            "현재 편집창의 각색·교정 대본(연기 태그·화자 포함)을 UTF-8 텍스트(.txt)로 저장합니다. (단축키: Ctrl+S)",
        )

        self.lbl_text_stats = tk.Label(
            card_doc,
            text="텍스트 없음 · 파일을 불러오거나 아래에 직접 붙여넣어 주세요.",
            bg="#F8FAFC",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            padx=8,
            pady=4,
            relief="flat",
            highlightbackground="#E2E8F0",
            highlightthickness=1,
        )
        self.lbl_text_stats.pack(side="top", fill="x", pady=(0, 6))

        text_frame = tk.Frame(card_doc, bg="#CBD5E1", bd=1)
        text_frame.pack(side="top", fill="both", expand=True)
        self.txt_preview = tk.Text(
            text_frame,
            height=6,
            wrap="word",
            bg="#FFFFFF",
            fg="#0F172A",
            insertbackground="#0F766E",
            font=("Malgun Gothic", 10),
            relief="flat",
            padx=8,
            pady=6,
            undo=True,
        )
        self.txt_preview.tag_configure(
            "acting_tag",
            background="#FEF3C7",
            foreground="#92400E",
            font=("Malgun Gothic", 9, "bold"),
        )
        self.txt_preview.tag_configure(
            "drama3_word_tag",
            background="#EDE9FE",
            foreground="#5B21B6",
            font=("Malgun Gothic", 9, "bold"),
        )
        self.txt_preview.tag_configure(
            "speaker_prefix",
            background="#E0F2FE",
            foreground="#0369A1",
            font=("Malgun Gothic", 9, "bold"),
        )
        txt_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.txt_preview.yview)
        self.txt_preview.configure(yscrollcommand=txt_scroll.set)
        txt_scroll.pack(side="right", fill="y")
        self.txt_preview.pack(side="left", fill="both", expand=True)
        self.txt_preview.bind("<KeyRelease>", self._schedule_stats_refresh)
        self.txt_preview.bind("<<Paste>>", self._schedule_stats_refresh)
        self.txt_preview.bind("<<Cut>>", self._schedule_stats_refresh)

        self.lbl_acting_tag_hint = tk.Label(
            card_doc,
            text=ACTING_TAG_HELPER_NOTE,
            bg="#FFFBEB",
            fg="#92400E",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
            padx=8,
            pady=4,
        )
        self.lbl_acting_tag_hint.pack(side="top", fill="x", pady=(6, 0))

        # --- Card 2 (Collapsible): AI Character Script Adaptation (Gemini) ---
        adapt_outer = tk.Frame(content, bg="#C7D2FE", padx=1, pady=1)
        adapt_outer.pack(side="top", fill="x", pady=(0, 10))
        card_adapt = tk.Frame(adapt_outer, bg="#FFFFFF", padx=12, pady=10)
        card_adapt.pack(side="top", fill="both", expand=True)

        adapt_hdr = tk.Frame(card_adapt, bg="#FFFFFF")
        adapt_hdr.pack(side="top", fill="x")
        tk.Label(
            adapt_hdr,
            text="✨ AI 캐릭터 대본 각색 (Gemini)",
            bg="#FFFFFF",
            fg="#3730A3",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="left")

        backend_tag_txt = "Gemini API" if self._gemini_backend_name == "api" else "Gemini 브라우저"
        self.lbl_gemini_backend_tag = tk.Label(
            adapt_hdr,
            text=backend_tag_txt,
            bg="#EEF2FF",
            fg="#4338CA",
            font=("Malgun Gothic", 7, "bold"),
            padx=6,
            pady=2,
        )
        self.lbl_gemini_backend_tag.pack(side="left", padx=(8, 0))

        self.btn_toggle_adapt = tk.Button(
            adapt_hdr,
            text="▾ 접기",
            command=self._toggle_adapt_panel,
            bg="#F8FAFC",
            fg="#475569",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_toggle_adapt.pack(side="right")

        self._adapt_body = tk.Frame(card_adapt, bg="#FFFFFF")
        self._adapt_body.pack(side="top", fill="x", pady=(8, 0))

        adapt_grid = tk.Frame(self._adapt_body, bg="#FFFFFF")
        adapt_grid.pack(side="top", fill="x", pady=(0, 8))
        adapt_grid.columnconfigure(0, weight=1)
        adapt_grid.columnconfigure(1, weight=1)

        tk.Label(adapt_grid, text="제미니 모델", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        tk.Label(adapt_grid, text="추론 강도", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=0, column=1, sticky="w"
        )

        self.cmb_gemini_model = ttk.Combobox(
            adapt_grid,
            textvariable=self.gemini_model_var,
            values=[lbl for _, lbl in self._gemini_model_choices],
            state="readonly",
        )
        self.cmb_gemini_model.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=(2, 6))

        self.cmb_thinking_level = ttk.Combobox(
            adapt_grid,
            textvariable=self.thinking_level_var,
            values=[lbl for _, lbl in self._thinking_level_choices],
            state="readonly",
        )
        self.cmb_thinking_level.grid(row=1, column=1, sticky="ew", pady=(2, 6))

        tk.Label(adapt_grid, text="페르소나 성향", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=2, column=0, sticky="w", padx=(0, 8)
        )
        tk.Label(adapt_grid, text="정보 보존", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=2, column=1, sticky="w"
        )

        self.cmb_persona_variant = ttk.Combobox(
            adapt_grid,
            textvariable=self.persona_variant_var,
            values=[lbl for _, lbl in self._persona_variant_choices],
            state="readonly",
        )
        self.cmb_persona_variant.grid(row=3, column=0, sticky="ew", padx=(0, 8), pady=(2, 6))

        self.cmb_info_retention = ttk.Combobox(
            adapt_grid,
            textvariable=self.info_retention_var,
            values=[lbl for _, lbl in self._info_retention_choices],
            state="readonly",
        )
        self.cmb_info_retention.grid(row=3, column=1, sticky="ew", pady=(2, 6))
        self.cmb_adaptation_intensity = self.cmb_info_retention

        tk.Label(adapt_grid, text="대화 스타일", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=4, column=0, sticky="w", padx=(0, 8)
        )
        tk.Label(adapt_grid, text="부가 설명·풀이", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=4, column=1, sticky="w"
        )

        self.cmb_dialogue_style = ttk.Combobox(
            adapt_grid,
            textvariable=self.dialogue_style_var,
            values=[lbl for _, lbl in self._dialogue_style_choices],
            state="readonly",
        )
        self.cmb_dialogue_style.grid(row=5, column=0, sticky="ew", padx=(0, 8), pady=(2, 6))

        self.cmb_explanation_depth = ttk.Combobox(
            adapt_grid,
            textvariable=self.explanation_depth_var,
            values=[lbl for _, lbl in self._explanation_depth_choices],
            state="readonly",
        )
        self.cmb_explanation_depth.grid(row=5, column=1, sticky="ew", pady=(2, 6))
        self._explanation_depth_tooltip = _StudioTooltip(
            self.cmb_explanation_depth,
            "대화 스타일과 독립적으로 부가 설명·비유·쉬운 풀이 정도를 조절합니다.\n"
            "• 적극적: 직관적 비유·단계별 인과 풀이 적극 추가\n"
            "• 보통: 어려운 전문 용어·핵심 근거만 짧게 보충\n"
            "• 최소: 부가 설명 없이 원문 내용에 캐릭터 말투·호흡만 반영",
        )

        tk.Label(adapt_grid, text="추가 요청 (선택)", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=6, column=0, columnspan=2, sticky="w"
        )

        self.ent_custom_instruction = ttk.Combobox(
            adapt_grid,
            textvariable=self.custom_instruction_var,
            values=[lbl for lbl, _ in self._custom_instruction_presets],
            state="normal",
            postcommand=self._on_custom_instruction_dropdown_open,
        )
        self.cmb_custom_instruction = self.ent_custom_instruction
        self.ent_custom_instruction.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.ent_custom_instruction.bind("<<ComboboxSelected>>", self._on_custom_instruction_preset_selected)
        self.ent_custom_instruction.bind("<FocusIn>", self._on_custom_instruction_focus_in)
        self.ent_custom_instruction.bind("<FocusOut>", self._on_custom_instruction_focus_out)
        self.ent_custom_instruction.bind("<MouseWheel>", lambda _e: "break")
        self._custom_instruction_tooltip = _StudioTooltip(self.ent_custom_instruction, "")
        self._apply_custom_instruction_placeholder()

        trait_row = tk.Frame(adapt_grid, bg="#FFFFFF")
        trait_row.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        self.chk_apply_trait_weights = tk.Checkbutton(
            trait_row,
            text="🎭 성격 가중치 반영 (1인·다중 각색 공용)",
            variable=self.apply_trait_weights_var,
            bg="#FFFFFF",
            fg="#334155",
            activebackground="#FFFFFF",
            activeforeground="#0F172A",
            selectcolor="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            cursor="hand2",
        )
        self.chk_apply_trait_weights.pack(side="left")

        self.btn_edit_studio_traits = tk.Button(
            trait_row,
            text="🎭 성격 설정",
            command=self._on_edit_studio_traits_clicked,
            bg="#FFF1F4",
            fg="#BE185D",
            activebackground="#FECDD3",
            activeforeground="#9D174D",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=2,
            cursor="hand2",
        )
        self.btn_edit_studio_traits.pack(side="right")

        self.lbl_studio_trait_badge = tk.Label(
            trait_row,
            text="미설정",
            bg="#F1F5F9",
            fg="#64748B",
            font=("Malgun Gothic", 8, "bold"),
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.lbl_studio_trait_badge.pack(side="right", padx=(6, 6))
        self.lbl_studio_trait_badge.bind("<Button-1>", lambda _e: self._on_edit_studio_traits_clicked())

        adapt_btn_row = tk.Frame(self._adapt_body, bg="#FFFFFF")
        adapt_btn_row.pack(side="top", fill="x", pady=(0, 6))

        self.btn_adapt_script = tk.Button(
            adapt_btn_row,
            text="✨ 캐릭터 말투로 각색",
            command=self._on_adapt_script_clicked,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_adapt_script.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_verify_script = tk.Button(
            adapt_btn_row,
            text="🔍 대본 검증·교정",
            command=self._on_verify_script_clicked,
            bg="#0F766E",
            fg="#FFFFFF",
            activebackground="#115E59",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=11,
            pady=6,
            cursor="hand2",
        )
        self.btn_verify_script.pack(side="left", padx=(0, 6))
        self._verify_btn_tooltip = _StudioTooltip(
            self.btn_verify_script,
            "1차 각색된 대본의 오류를 정밀 검증하고 즉시 바로잡습니다.\n"
            "• 원문 누락·수치·O/X 정답 뒤바뀜 대조 (원문 백업 시)\n"
            "• 캐릭터 반말/존댓말 이탈 및 문어체 잔재 교정\n"
            "• 깨진 연기 태그(`[...]`, `<forceful>`)·TTS 방해 기호 제거\n"
            "• 다중 캐릭터 화자 누락 및 허용 외 화자 정리",
        )

        self.btn_cancel_adapt = tk.Button(
            adapt_btn_row,
            text="⏹️ 중지",
            command=self._on_cancel_adapt_clicked,
            bg="#FEE2E2",
            fg="#B91C1C",
            activebackground="#FECACA",
            activeforeground="#991B1B",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.btn_cancel_adapt.pack(side="left", padx=(0, 6))

        self.btn_restore_original = tk.Button(
            adapt_btn_row,
            text="↩️ 원문 복원",
            command=self._on_restore_original_clicked,
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.btn_restore_original.pack(side="right")

        # Compact scheduled adapt/verify task queue strip (visible when >=1 follow-up task is queued)
        self._llm_queue_bar = tk.Frame(
            self._adapt_body,
            bg="#EEF2FF",
            highlightbackground="#C7D2FE",
            highlightthickness=1,
            padx=8,
            pady=4,
        )
        self.lbl_llm_queue_status = tk.Label(
            self._llm_queue_bar,
            text="",
            bg="#EEF2FF",
            fg="#3730A3",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            justify="left",
        )
        self.lbl_llm_queue_status.pack(side="left", fill="x", expand=True)
        self.btn_clear_llm_queue = tk.Button(
            self._llm_queue_bar,
            text="🗑️ 예약 비우기",
            command=self._on_clear_llm_queue_clicked,
            bg="#FFFFFF",
            fg="#4338CA",
            activebackground="#E0E7FF",
            activeforeground="#312E81",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_clear_llm_queue.pack(side="right", padx=(6, 0))

        self.adapt_progress_bar = ttk.Progressbar(
            self._adapt_body,
            variable=self.adapt_progress_var,
            maximum=100.0,
            mode="determinate",
        )
        self.adapt_progress_bar.pack(side="top", fill="x", pady=(0, 3))

        self.lbl_adapt_status = tk.Label(
            self._adapt_body,
            text="원문의 핵심 정보는 유지하면서 선택한 캐릭터 말투와 [웃으며] 같은 연기 태그를 자동으로 입힙니다.",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        self.lbl_adapt_status.pack(side="top", fill="x")

        # Compact verification summary & action strip (shown after verification runs)
        self._verify_result_bar = tk.Frame(
            self._adapt_body,
            bg="#F0FDFA",
            highlightbackground="#99F6E4",
            highlightthickness=1,
            padx=8,
            pady=4,
        )
        self.lbl_verify_result_summary = tk.Label(
            self._verify_result_bar,
            text="",
            bg="#F0FDFA",
            fg="#115E59",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            justify="left",
        )
        self.lbl_verify_result_summary.pack(side="left", fill="x", expand=True)

        self.btn_undo_verify = tk.Button(
            self._verify_result_bar,
            text="↩️ 교정 전으로",
            command=self._on_undo_verify_clicked,
            bg="#FFFFFF",
            fg="#B45309",
            activebackground="#FEF3C7",
            activeforeground="#92400E",
            font=("Malgun Gothic", 7, "bold"),
            relief="flat",
            highlightbackground="#FDE68A",
            highlightthickness=1,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_undo_verify.pack(side="right", padx=(5, 0))

        self.btn_show_verify_report = tk.Button(
            self._verify_result_bar,
            text="📋 상세 리포트",
            command=self._on_show_verify_report_clicked,
            bg="#FFFFFF",
            fg="#0F766E",
            activebackground="#CCFBF1",
            activeforeground="#115E59",
            font=("Malgun Gothic", 7, "bold"),
            relief="flat",
            highlightbackground="#99F6E4",
            highlightthickness=1,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_show_verify_report.pack(side="right")

        # --- Card 3: Character & Reading Settings ---
        card_cfg = self._make_card(content, "2. 캐릭터 및 낭독 설정")

        # Script Mode Selector: 1인 낭독 (default) vs 다중 캐릭터 (2~4명 오디오 드라마)
        mode_row = tk.Frame(card_cfg, bg="#F8FAFC", padx=8, pady=5)
        mode_row.pack(side="top", fill="x", pady=(0, 8))
        tk.Label(
            mode_row,
            text="낭독 모드",
            bg="#F8FAFC",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
        ).pack(side="left", padx=(0, 10))

        self.rb_mode_single = tk.Radiobutton(
            mode_row,
            text=SCRIPT_MODE_CHOICES[0][1],
            variable=self.script_mode_var,
            value="single",
            command=self._on_script_mode_changed,
            bg="#F8FAFC",
            fg="#0F172A",
            activebackground="#F8FAFC",
            font=("Malgun Gothic", 9, "bold"),
            cursor="hand2",
        )
        self.rb_mode_single.pack(side="left", padx=(0, 14))

        self.rb_mode_multi = tk.Radiobutton(
            mode_row,
            text=SCRIPT_MODE_CHOICES[1][1],
            variable=self.script_mode_var,
            value="multi",
            command=self._on_script_mode_changed,
            bg="#F8FAFC",
            fg="#4338CA",
            activebackground="#F8FAFC",
            font=("Malgun Gothic", 9, "bold"),
            cursor="hand2",
        )
        self.rb_mode_multi.pack(side="left")

        # Single-Character Selector Container (default visible)
        self._single_char_frame = tk.Frame(card_cfg, bg="#FFFFFF")
        self._single_char_frame.pack(side="top", fill="x")

        char_row_top = tk.Frame(self._single_char_frame, bg="#FFFFFF")
        char_row_top.pack(side="top", fill="x", pady=(0, 4))
        tk.Label(
            char_row_top,
            text="캐릭터 선택",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left")
        self.lbl_char_count = tk.Label(
            char_row_top,
            text=f"총 {len(self._all_characters)}명",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
        )
        self.lbl_char_count.pack(side="right")

        char_row_inputs = tk.Frame(self._single_char_frame, bg="#FFFFFF")
        char_row_inputs.pack(side="top", fill="x", pady=(0, 8))
        self.ent_char_search = ttk.Entry(
            char_row_inputs,
            textvariable=self.char_search_var,
            width=20,
        )
        self.ent_char_search.pack(side="left", padx=(0, 6))
        self.ent_char_search.bind("<Return>", self._on_char_search_enter)

        self.cmb_character = ttk.Combobox(
            char_row_inputs,
            textvariable=self.char_select_var,
            values=self._char_labels,
            state="readonly",
        )
        self.cmb_character.pack(side="left", fill="x", expand=True)

        self.btn_single_char_traits = tk.Button(
            char_row_inputs,
            text="🎭",
            command=self._on_edit_studio_traits_clicked,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#FFEAF0",
            activeforeground="#BE185D",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_single_char_traits.pack(side="left", padx=(6, 0))
        self._single_char_trait_tooltip = _StudioTooltip(
            self.btn_single_char_traits,
            "선택한 캐릭터의 성격 가중치(Layer 3)를 바로 설정합니다. (모모톡 메인 화면과 자동 공유)",
        )

        tk.Label(
            self._single_char_frame,
            text="※ 왼쪽 칸에 캐릭터 이름·학원·영문 ID를 입력해 빠르게 검색할 수 있습니다.",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
        ).pack(side="top", fill="x", pady=(0, 8))

        # Multi-Character Cast Selector (2~4 chars) & Live Speaker Mapping Panel (hidden in single mode)
        self._multi_char_frame = tk.Frame(card_cfg, bg="#FFFFFF")

        cast_box = tk.Frame(
            self._multi_char_frame,
            bg="#F8FAFC",
            highlightbackground="#E2E8F0",
            highlightthickness=1,
            padx=8,
            pady=7,
        )
        cast_box.pack(side="top", fill="x", pady=(0, 8))

        cast_hdr = tk.Frame(cast_box, bg="#F8FAFC")
        cast_hdr.pack(side="top", fill="x", pady=(0, 4))
        tk.Label(
            cast_hdr,
            text="🎭 출연 캐릭터 선택 (2~4명 · AI 다중 대본 각색용)",
            bg="#F8FAFC",
            fg="#1E293B",
            font=("Malgun Gothic", 8, "bold"),
        ).pack(side="left")
        self.lbl_cast_count = tk.Label(
            cast_hdr,
            text="0 / 4명 (최소 2명)",
            bg="#F8FAFC",
            fg="#64748B",
            font=("Malgun Gothic", 8, "bold"),
        )
        self.lbl_cast_count.pack(side="right")

        cast_pick_row = tk.Frame(cast_box, bg="#F8FAFC")
        cast_pick_row.pack(side="top", fill="x", pady=(0, 6))
        self.ent_multi_cast_search = ttk.Entry(
            cast_pick_row,
            textvariable=self.multi_cast_search_var,
            width=16,
        )
        self.ent_multi_cast_search.pack(side="left", padx=(0, 5))
        self.ent_multi_cast_search.bind("<Return>", lambda _e=None: self._on_add_cast_member_clicked())

        self.cmb_multi_cast_pick = ttk.Combobox(
            cast_pick_row,
            textvariable=self.multi_cast_pick_var,
            values=self._char_labels,
            state="readonly",
        )
        self.cmb_multi_cast_pick.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_add_cast_member = tk.Button(
            cast_pick_row,
            text="➕ 추가",
            command=self._on_add_cast_member_clicked,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
        )
        self.btn_add_cast_member.pack(side="right")

        self._cast_chips_frame = tk.Frame(cast_box, bg="#F8FAFC")
        self._cast_chips_frame.pack(side="top", fill="x")

        # Live Speaker Mapping Panel
        spk_box = tk.Frame(
            self._multi_char_frame,
            bg="#F8FAFC",
            highlightbackground="#C7D2FE",
            highlightthickness=1,
            padx=8,
            pady=7,
        )
        spk_box.pack(side="top", fill="x", pady=(0, 8))

        spk_hdr = tk.Frame(spk_box, bg="#F8FAFC")
        spk_hdr.pack(side="top", fill="x", pady=(0, 4))
        tk.Label(
            spk_hdr,
            text="🎙️ 대본 화자 → 캐릭터 매핑",
            bg="#F8FAFC",
            fg="#3730A3",
            font=("Malgun Gothic", 8, "bold"),
        ).pack(side="left")
        self.lbl_speaker_map_summary = tk.Label(
            spk_hdr,
            text="대본에 '캐릭터명: 대사'를 입력하면 화자가 자동 감지됩니다.",
            bg="#F8FAFC",
            fg="#64748B",
            font=("Malgun Gothic", 8),
        )
        self.lbl_speaker_map_summary.pack(side="right")

        self._speaker_map_rows_frame = tk.Frame(spk_box, bg="#F8FAFC")
        self._speaker_map_rows_frame.pack(side="top", fill="x")

        # Language / Style / Engine dropdown grid
        self._grid_frame = tk.Frame(card_cfg, bg="#FFFFFF")
        self._grid_frame.pack(side="top", fill="x", pady=(0, 8))
        grid_frame = self._grid_frame
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)
        grid_frame.columnconfigure(2, weight=1)

        tk.Label(grid_frame, text="낭독 언어", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        tk.Label(grid_frame, text="낭독 스타일", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=0, column=1, sticky="w", padx=(0, 6)
        )
        tk.Label(grid_frame, text="음성 엔진", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold")).grid(
            row=0, column=2, sticky="w"
        )

        self.cmb_language = ttk.Combobox(
            grid_frame,
            textvariable=self.language_var,
            values=[lbl for _, lbl in LANGUAGE_CHOICES],
            state="readonly",
        )
        self.cmb_language.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(2, 0))

        self.cmb_style = ttk.Combobox(
            grid_frame,
            textvariable=self.style_var,
            values=[lbl for _, lbl in READING_STYLE_CHOICES],
            state="readonly",
        )
        self.cmb_style.grid(row=1, column=1, sticky="ew", padx=(0, 6), pady=(2, 0))

        self.cmb_engine = ttk.Combobox(
            grid_frame,
            textvariable=self.engine_pref_var,
            values=[lbl for _, lbl in self._engine_choices],
            state="readonly",
        )
        self.cmb_engine.grid(row=1, column=2, sticky="ew", pady=(2, 0))
        self.cmb_engine.bind("<<ComboboxSelected>>", self._on_engine_preference_changed)

        # Sliders: Speed, Sentence Pause, Paragraph Pause
        sliders_frame = tk.Frame(card_cfg, bg="#F8FAFC", padx=10, pady=8)
        sliders_frame.pack(side="top", fill="x", pady=(0, 8))
        sliders_frame.columnconfigure(1, weight=1)

        self.lbl_speed_val = self._add_slider_row(
            sliders_frame,
            row=0,
            title="말하기 속도",
            var=self.speed_var,
            from_=0.85,
            to=1.15,
            resolution=0.05,
            fmt=lambda v: f"{v:.2f}x",
        )
        self.lbl_sent_pause_val = self._add_slider_row(
            sliders_frame,
            row=1,
            title="문장 간격",
            var=self.sentence_pause_var,
            from_=0.20,
            to=0.80,
            resolution=0.02,
            fmt=lambda v: f"{v:.2f}초",
        )
        self.lbl_para_pause_val = self._add_slider_row(
            sliders_frame,
            row=2,
            title="문단 간격",
            var=self.paragraph_pause_var,
            from_=0.50,
            to=1.20,
            resolution=0.05,
            fmt=lambda v: f"{v:.2f}초",
        )

        # Output Format Radio Buttons
        fmt_frame = tk.Frame(card_cfg, bg="#FFFFFF")
        fmt_frame.pack(side="top", fill="x")
        tk.Label(
            fmt_frame,
            text="저장 형식",
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
        ).pack(side="left", padx=(0, 10))

        self.rb_wav = tk.Radiobutton(
            fmt_frame,
            text="WAV 스튜디오 원음 (추천)",
            variable=self.output_format_var,
            value="wav",
            bg="#FFFFFF",
            fg="#0F172A",
            activebackground="#FFFFFF",
            font=("Malgun Gothic", 9),
        )
        self.rb_wav.pack(side="left", padx=(0, 12))

        mp3_label = "MP3 압축 (192kbps)" if self._ffmpeg_available else "MP3 압축 (FFmpeg 미설치 · WAV 자동저장)"
        self.rb_mp3 = tk.Radiobutton(
            fmt_frame,
            text=mp3_label,
            variable=self.output_format_var,
            value="mp3",
            bg="#FFFFFF",
            fg="#0F172A",
            activebackground="#FFFFFF",
            font=("Malgun Gothic", 9),
        )
        self.rb_mp3.pack(side="left")

        if not self._ffmpeg_available:
            tk.Label(
                card_cfg,
                text="ℹ️ 현재 PC에 FFmpeg가 없어 MP3를 선택해도 무손실 WAV 파일로 안전하게 저장됩니다.",
                bg="#FFFBEB",
                fg="#92400E",
                font=("Malgun Gothic", 8),
                anchor="w",
                padx=8,
                pady=4,
            ).pack(side="top", fill="x", pady=(6, 0))

        if callable(bind_responsive_wrap):
            try:
                bind_responsive_wrap(content, pad=36, min_wrap=260)
            except Exception:
                pass

    def _toggle_adapt_panel(self) -> None:
        if self._destroyed:
            return
        self._adapt_panel_expanded = not self._adapt_panel_expanded
        try:
            if self._adapt_panel_expanded:
                self._adapt_body.pack(side="top", fill="x", pady=(8, 0))
                self.btn_toggle_adapt.configure(text="▾ 접기")
            else:
                self._adapt_body.pack_forget()
                self.btn_toggle_adapt.configure(text="▸ 펼치기")
        except Exception:
            pass

    def _make_card(self, parent: tk.Misc, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg="#E2E8F0", padx=1, pady=1)
        outer.pack(side="top", fill="x", pady=(0, 10))
        inner = tk.Frame(outer, bg="#FFFFFF", padx=12, pady=10)
        inner.pack(side="top", fill="both", expand=True)
        tk.Label(
            inner,
            text=title,
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="top", fill="x", pady=(0, 6))
        return inner

    def _add_slider_row(
        self,
        parent: tk.Misc,
        *,
        row: int,
        title: str,
        var: tk.DoubleVar,
        from_: float,
        to: float,
        resolution: float,
        fmt: Callable[[float], str],
    ) -> tk.Label:
        tk.Label(
            parent,
            text=title,
            bg="#F8FAFC",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
            width=10,
            anchor="w",
        ).grid(row=row, column=0, sticky="w", pady=2)

        val_lbl = tk.Label(
            parent,
            text=fmt(float(var.get())),
            bg="#F8FAFC",
            fg="#0F766E",
            font=("Malgun Gothic", 8, "bold"),
            width=7,
            anchor="e",
        )
        val_lbl.grid(row=row, column=2, sticky="e", padx=(6, 0), pady=2)

        def _on_move(raw_val: str) -> None:
            try:
                v = float(raw_val)
                stepped = round(round(v / resolution) * resolution, 4)
                stepped = max(from_, min(to, stepped))
                val_lbl.configure(text=fmt(stepped))
                self._schedule_stats_refresh()
            except Exception:
                pass

        scale = tk.Scale(
            parent,
            variable=var,
            from_=from_,
            to=to,
            resolution=resolution,
            orient="horizontal",
            showvalue=False,
            command=_on_move,
            bg="#F8FAFC",
            highlightthickness=0,
            troughcolor="#E2E8F0",
            activebackground="#0F766E",
            sliderrelief="flat",
        )
        scale.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
        return val_lbl

    # -----------------------------------------------------------------------
    # Character Roster & Live Colab Connection Status Helpers
    # -----------------------------------------------------------------------

    def _rebuild_character_index(self) -> None:
        self._label_to_char.clear()
        self._char_id_to_char.clear()
        self._char_id_to_label.clear()
        self._char_labels.clear()
        self._char_search_index.clear()
        seen_labels: dict[str, int] = {}

        for char in self._all_characters:
            base_lbl = _format_character_label(char)
            cnt = seen_labels.get(base_lbl, 0)
            seen_labels[base_lbl] = cnt + 1
            lbl = base_lbl if cnt == 0 else f"{base_lbl} ({char.get('id', cnt + 1)})"
            cid = str(char.get("id") or "").strip()
            self._label_to_char[lbl] = char
            if cid:
                self._char_id_to_char[cid] = char
                self._char_id_to_label[cid] = lbl
            self._char_labels.append(lbl)
            searchable = " ".join(
                str(char.get(k) or "")
                for k in ("id", "name_kr", "name_jp", "ruby_jp", "school", "club")
            ).lower()
            self._char_search_index.append((lbl, searchable))

    def _select_default_character(self) -> None:
        cur = getattr(self.app, "current_char", None)
        cur_id = str(cur.get("id") or "") if isinstance(cur, dict) else ""
        if cur_id:
            for lbl, char in self._label_to_char.items():
                if str(char.get("id") or "") == cur_id:
                    self.char_select_var.set(lbl)
                    return
        if self._char_labels:
            self.char_select_var.set(self._char_labels[0])

    def _on_char_search_changed(self, *_args: Any) -> None:
        if self._destroyed:
            return
        query = self.char_search_var.get().strip().lower()
        if not query:
            filtered = list(self._char_labels)
        else:
            tokens = [t for t in query.split() if t]
            filtered = [
                lbl
                for lbl, haystack in self._char_search_index
                if all(tok in haystack or tok in lbl.lower() for tok in tokens)
            ]
        try:
            self.cmb_character.configure(values=filtered)
            if query:
                self.lbl_char_count.configure(text=f"검색 {len(filtered)}명 / 전체 {len(self._all_characters)}명")
            else:
                self.lbl_char_count.configure(text=f"총 {len(self._all_characters)}명")
            cur_val = self.char_select_var.get()
            if filtered and cur_val not in filtered:
                self.char_select_var.set(filtered[0])
        except Exception:
            pass

    def _on_char_search_enter(self, _event: Any = None) -> None:
        vals = list(self.cmb_character.cget("values") or ())
        if vals:
            self.char_select_var.set(vals[0])

    def get_selected_character(self) -> dict[str, Any] | None:
        lbl = self.char_select_var.get()
        if lbl in self._label_to_char:
            return dict(self._label_to_char[lbl])
        cur = getattr(self.app, "current_char", None)
        if isinstance(cur, dict):
            return dict(cur)
        return dict(self._all_characters[0]) if self._all_characters else None

    def get_selected_persona_variant(self) -> str:
        return self._persona_label_to_code.get(self.persona_variant_var.get(), "official")

    def get_script_mode(self) -> str:
        return "multi" if str(self.script_mode_var.get() or "").strip().lower() == "multi" else "single"

    def set_script_mode(self, mode: str) -> None:
        target = "multi" if str(mode or "").strip().lower() == "multi" else "single"
        self.script_mode_var.set(target)
        self._on_script_mode_changed()

    def _get_selected_engine_pref(self) -> str:
        fallback = "fish_api" if not self._has_any_colab else "auto"
        pref = self._engine_label_to_code.get(self.engine_pref_var.get(), fallback)
        if pref == "colab_drama3" and not self._has_drama3:
            return fallback
        if pref == "colab_s2pro" and not self._has_colab_s2pro:
            return fallback
        return pref

    def _get_effective_engine_code(self) -> str:
        pref = self._get_selected_engine_pref()
        if pref == "colab_drama3" and self._has_drama3:
            return "colab_drama3"
        if pref == "colab_s2pro" and self._has_colab_s2pro:
            return "colab_s2pro"
        if pref == "fish_api":
            return "fish_api"
        if pref == "fish":
            return "fish"
        return "colab_s2pro" if (self._has_colab_s2pro and self._is_app_colab_enabled()) else (
            "fish_api" if not self._has_any_colab else "fish"
        )

    def _get_effective_engine_display_name(self, engine_pref: str | None = None) -> str:
        pref = str(engine_pref if engine_pref is not None else self._get_selected_engine_pref()).strip().lower()
        if pref == "colab_drama3" and self._has_drama3:
            return "Colab Drama 3"
        if pref == "colab_s2pro" and self._has_colab_s2pro:
            return "Colab S2-Pro"
        if pref == "fish_api":
            return "Fish Audio (s3-pro-free)"
        if pref == "fish":
            return "Fish Audio"
        if self._has_colab_s2pro and self._is_app_colab_enabled():
            return "Colab S2-Pro"
        return "Fish Audio (s3-pro-free)" if not self._has_any_colab else "Fish Audio"

    def _auto_select_drama3_engine_if_needed(self) -> bool:
        """Switch the engine selector to `Colab Drama 3` when Drama 3 connects explicitly."""
        if self._destroyed or not self._has_drama3:
            return False
        if self._get_selected_engine_pref() == "colab_drama3":
            return False
        d3_label = self._engine_code_to_label.get("colab_drama3", DRAMA3_ENGINE_CHOICE[1])
        self.engine_pref_var.set(d3_label)
        self._set_drama3_bar_visible(True)
        self._refresh_engine_pill()
        self._refresh_acting_tag_helper_note()
        self._sync_drama3_footer_visibility()
        self._update_text_stats()
        return True

    def _confirm_engine_before_interactive_run(self, *, action_label: str = "녹음") -> bool:
        """
        Guard interactive runs when Colab Drama 3 is live/connected yet the engine dropdown is
        still left on `자동 (현재 설정)` (which routes to S2-Pro or Fish Audio instead of Drama 3).
        Offers a 1-click switch to Drama 3 so users never accidentally burn hours on the wrong engine.
        """
        if self._destroyed or not self._has_drama3:
            return True
        if self._get_selected_engine_pref() != "auto":
            return True
        if str((self._drama3_live_status or {}).get("state") or "").strip().lower() != "connected":
            return True

        auto_target = self._get_effective_engine_display_name("auto")
        gpu_s = _shorten_gpu_label(str((self._drama3_live_status or {}).get("gpu") or ""))
        gpu_tag = f" ({gpu_s})" if gpu_s else ""
        choice = messagebox.askyesnocancel(
            "Drama 3 연결됨 — 음성 엔진 확인",
            (
                f"현재 Colab Drama 3{gpu_tag} 서버가 연결되어 있지만,\n"
                f"음성 엔진이 '자동 (현재 설정)'으로 되어 있어 [{auto_target}] 기준으로 {action_label}이 진행됩니다.\n\n"
                f"• 예: 'Colab Drama 3'로 자동 전환하여 {action_label} 진행 (추천)\n"
                f"• 아니오: 현재 설정({auto_target}) 그대로 진행\n"
                "• 취소: 작업 취소"
            ),
            parent=self,
        )
        if choice is None:
            return False
        if choice is True:
            self._auto_select_drama3_engine_if_needed()
            self._log_app(f"[보이스 낭독 스튜디오] {action_label} 시작 전 확인으로 음성 엔진을 'Colab Drama 3'로 전환했습니다.")
        return True

    # -----------------------------------------------------------------------
    # Multi-Character Cast & Live Speaker Mapping Helpers
    # -----------------------------------------------------------------------

    def _on_script_mode_changed(self) -> None:
        if self._destroyed:
            return
        is_multi = self.get_script_mode() == "multi"
        try:
            if is_multi:
                if self._single_char_frame.winfo_manager():
                    self._single_char_frame.pack_forget()
                if not self._multi_char_frame.winfo_manager():
                    self._multi_char_frame.pack(side="top", fill="x", before=self._grid_frame)
                if (not self._selected_cast_ids) and (not self._loading_batch_item):
                    cur = self.get_selected_character()
                    if isinstance(cur, dict) and cur.get("id"):
                        self._selected_cast_ids.append(str(cur["id"]))
                self._render_cast_chips()
                self._update_adapt_verify_button_labels()
                if not self._is_adapting and not self._is_verifying and not self._is_batch_running:
                    self.lbl_adapt_status.configure(
                        text="선택한 2~4명 캐릭터가 자연스럽게 대화하는 '캐릭터명: [연기 지문] 대사' 대본으로 각색합니다.",
                        fg="#64748B",
                    )
            else:
                if self._multi_char_frame.winfo_manager():
                    self._multi_char_frame.pack_forget()
                if not self._single_char_frame.winfo_manager():
                    self._single_char_frame.pack(side="top", fill="x", before=self._grid_frame)
                self._update_adapt_verify_button_labels()
                if not self._is_adapting and not self._is_verifying and not self._is_batch_running:
                    self.lbl_adapt_status.configure(
                        text="원문의 핵심 정보는 유지하면서 선택한 캐릭터 말투와 [웃으며] 같은 연기 태그를 자동으로 입힙니다.",
                        fg="#64748B",
                    )
        except Exception:
            pass
        self._refresh_acting_tag_helper_note()
        self.refresh_trait_weights_ui()
        self._update_text_stats()
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()

    def _on_multi_cast_search_changed(self, *_args: Any) -> None:
        if self._destroyed:
            return
        query = self.multi_cast_search_var.get().strip().lower()
        if not query:
            filtered = list(self._char_labels)
        else:
            tokens = [t for t in query.split() if t]
            filtered = [
                lbl
                for lbl, haystack in self._char_search_index
                if all(tok in haystack or tok in lbl.lower() for tok in tokens)
            ]
        try:
            self.cmb_multi_cast_pick.configure(values=filtered)
            if filtered and self.multi_cast_pick_var.get() not in filtered:
                self.multi_cast_pick_var.set(filtered[0])
        except Exception:
            pass

    def _resolve_char_id(self, char_data_or_id: dict[str, Any] | str) -> str:
        if isinstance(char_data_or_id, dict):
            cid = str(char_data_or_id.get("id") or "").strip()
            return cid if cid in self._char_id_to_char else ""
        raw = str(char_data_or_id or "").strip()
        if not raw:
            return ""
        if raw in self._char_id_to_char:
            return raw
        if raw in self._label_to_char:
            return str(self._label_to_char[raw].get("id") or "").strip()
        low = raw.lower()
        for cid, cdata in self._char_id_to_char.items():
            if cid.lower() == low or str(cdata.get("name_kr") or "").strip().lower() == low:
                return cid
        return ""

    def get_selected_cast(self) -> list[dict[str, Any]]:
        return [
            dict(self._char_id_to_char[cid])
            for cid in self._selected_cast_ids
            if cid in self._char_id_to_char
        ]

    def add_cast_character(self, char_data_or_id: dict[str, Any] | str) -> bool:
        cid = self._resolve_char_id(char_data_or_id)
        if not cid or cid in self._selected_cast_ids or len(self._selected_cast_ids) >= 4:
            return False
        self._selected_cast_ids.append(cid)
        self._render_cast_chips()
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()
        return True

    def remove_cast_character(self, char_id: str) -> bool:
        if self._is_generating or self._is_batch_running or self._is_active_item_running_llm():
            return False
        cid = self._resolve_char_id(char_id) or str(char_id or "").strip()
        if cid not in self._selected_cast_ids:
            return False
        self._selected_cast_ids.remove(cid)
        self._render_cast_chips()
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()
        return True

    def set_selected_cast(self, chars_or_ids: Sequence[dict[str, Any] | str]) -> list[dict[str, Any]]:
        new_ids: list[str] = []
        for item in chars_or_ids:
            cid = self._resolve_char_id(item)
            if cid and cid not in new_ids and len(new_ids) < 4:
                new_ids.append(cid)
        self._selected_cast_ids = new_ids
        self._render_cast_chips()
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()
        return self.get_selected_cast()

    def _on_add_cast_member_clicked(self) -> None:
        if self._is_generating or self._is_batch_running or self._is_active_item_running_llm():
            return
        if len(self._selected_cast_ids) >= 4:
            messagebox.showinfo(
                "출연진 최대 4명",
                "다중 캐릭터 대본 각색 출연진은 최대 4명까지 선택할 수 있습니다.",
                parent=self,
            )
            return
        picked = self.multi_cast_pick_var.get()
        if not picked:
            vals = list(self.cmb_multi_cast_pick.cget("values") or ())
            if vals:
                picked = vals[0]
        if picked:
            self.add_cast_character(picked)

    def _render_cast_chips(self) -> None:
        if self._destroyed:
            return
        try:
            for child in list(self._cast_chips_frame.winfo_children()):
                child.destroy()
            n = len(self._selected_cast_ids)
            if n >= 2:
                self.lbl_cast_count.configure(text=f"{n} / 4명 준비됨", fg="#0F766E")
            else:
                self.lbl_cast_count.configure(text=f"{n} / 4명 (최소 2명 필요)", fg="#D97706")
            if n == 0:
                tk.Label(
                    self._cast_chips_frame,
                    text="출연 캐릭터를 2~4명 추가해 주세요.",
                    bg="#F8FAFC",
                    fg="#94A3B8",
                    font=("Malgun Gothic", 8),
                ).pack(side="left")
                return
            for cid in self._selected_cast_ids:
                cdata = self._char_id_to_char.get(cid, {})
                short_name = str(cdata.get("name_kr") or cdata.get("name_jp") or cid)
                c_prof = self.get_character_trait_profile_for_studio(cid)
                c_badge = format_trait_badge_text(c_prof, max_chips=2)
                has_tr = is_trait_profile_active(c_prof)
                chip = tk.Frame(
                    self._cast_chips_frame,
                    bg="#EEF2FF",
                    highlightbackground="#C7D2FE",
                    highlightthickness=1,
                    padx=6,
                    pady=2,
                )
                chip.pack(side="left", padx=(0, 5), pady=2)
                tk.Label(
                    chip,
                    text=short_name,
                    bg="#EEF2FF",
                    fg="#3730A3",
                    font=("Malgun Gothic", 8, "bold"),
                ).pack(side="left")
                tk.Button(
                    chip,
                    text=(f"🎭 {c_badge}" if (has_tr and c_badge) else "🎭"),
                    command=lambda c=cid: self.open_character_trait_weights_editor(c),
                    bg=("#FFF1F4" if has_tr else "#E0E7FF"),
                    fg=("#BE185D" if has_tr else "#4338CA"),
                    activebackground="#FECDD3",
                    activeforeground="#9D174D",
                    font=("Malgun Gothic", 7, "bold"),
                    relief="flat",
                    padx=4,
                    pady=0,
                    cursor="hand2",
                ).pack(side="left", padx=(4, 0))
                tk.Button(
                    chip,
                    text="✕",
                    command=lambda c=cid: self.remove_cast_character(c),
                    bg="#EEF2FF",
                    fg="#6366F1",
                    activebackground="#E0E7FF",
                    activeforeground="#312E81",
                    font=("Malgun Gothic", 7, "bold"),
                    relief="flat",
                    padx=3,
                    pady=0,
                    cursor="hand2",
                ).pack(side="left", padx=(3, 0))
        except Exception:
            pass
        self._refresh_studio_trait_summary_only()

    def get_character_trait_profile_for_studio(self, char_id: str | None = None) -> dict[str, Any]:
        """Read persisted Layer-3 trait profile for `char_id` from `app` or `app.cfg`."""
        cid = str(char_id or "").strip()
        if not cid:
            cur = self.get_selected_character()
            cid = str(cur.get("id") or "").strip() if isinstance(cur, dict) else ""
        if not cid:
            return get_character_trait_profile(None, "")
        getter = getattr(self.app, "get_current_char_trait_profile", None)
        if callable(getter):
            try:
                return getter(cid)
            except TypeError:
                pass
            except Exception:
                pass
        app_cfg = getattr(self.app, "cfg", None)
        return get_character_trait_profile(app_cfg if isinstance(app_cfg, dict) else None, cid)

    def _refresh_studio_trait_summary_only(self) -> None:
        if self._destroyed:
            return
        apply_on = bool(self.apply_trait_weights_var.get()) if hasattr(self, "apply_trait_weights_var") else True
        is_multi = self.get_script_mode() == "multi"
        try:
            if is_multi:
                cast_ids = list(self._selected_cast_ids)
                active_names: list[str] = []
                for cid in cast_ids:
                    if is_trait_profile_active(self.get_character_trait_profile_for_studio(cid)):
                        cd = self._char_id_to_char.get(cid, {})
                        active_names.append(str(cd.get("name_kr") or cid))
                if not apply_on:
                    txt, bg, fg = "반영 꺼짐", "#F1F5F9", "#94A3B8"
                elif active_names:
                    joined = ", ".join(active_names[:3]) + ("…" if len(active_names) > 3 else "")
                    txt, bg, fg = f"활성 {len(active_names)}명 ({joined})", "#FFF1F4", "#BE185D"
                else:
                    txt, bg, fg = "출연진 미설정", "#F1F5F9", "#64748B"
                if hasattr(self, "lbl_studio_trait_badge"):
                    self.lbl_studio_trait_badge.configure(text=txt, bg=bg, fg=fg)
                if hasattr(self, "btn_edit_studio_traits"):
                    self.btn_edit_studio_traits.configure(text="🎭 출연진 성격 설정")
            else:
                cur = self.get_selected_character()
                cid = str(cur.get("id") or "").strip() if isinstance(cur, dict) else ""
                prof = self.get_character_trait_profile_for_studio(cid)
                badge = format_trait_badge_text(prof, max_chips=3)
                has_tr = is_trait_profile_active(prof)
                if not apply_on:
                    txt, bg, fg = "반영 꺼짐", "#F1F5F9", "#94A3B8"
                elif has_tr and badge:
                    txt, bg, fg = badge, "#FFF1F4", "#BE185D"
                else:
                    txt, bg, fg = "미설정 (기본 원작)", "#F1F5F9", "#64748B"
                if hasattr(self, "lbl_studio_trait_badge"):
                    self.lbl_studio_trait_badge.configure(text=txt, bg=bg, fg=fg)
                if hasattr(self, "btn_edit_studio_traits"):
                    self.btn_edit_studio_traits.configure(text="🎭 성격 설정")
                if hasattr(self, "btn_single_char_traits"):
                    if has_tr and badge:
                        self.btn_single_char_traits.configure(
                            text=f"🎭 {format_trait_badge_text(prof, max_chips=2)}",
                            bg="#FFF1F4",
                            fg="#BE185D",
                        )
                    else:
                        self.btn_single_char_traits.configure(text="🎭", bg="#F1F5F9", fg="#475569")
        except Exception:
            pass

    def refresh_trait_weights_ui(self) -> None:
        """Refresh Studio's trait badges, single-character button, and multi-char cast chips."""
        if self._destroyed:
            return
        if self.get_script_mode() == "multi":
            self._render_cast_chips()
        else:
            self._refresh_studio_trait_summary_only()

    def _on_edit_studio_traits_clicked(self) -> Any:
        if self._destroyed:
            return None
        if self.get_script_mode() == "multi":
            cast_ids = list(self._selected_cast_ids)
            if not cast_ids:
                messagebox.showinfo(
                    "출연 캐릭터 선택 필요",
                    "먼저 아래에서 출연 캐릭터를 추가한 뒤 각 캐릭터의 🎭 버튼을 눌러 성격 가중치를 설정해 주세요.",
                    parent=self,
                )
                return None
            if len(cast_ids) == 1:
                return self.open_character_trait_weights_editor(cast_ids[0])
            # Show a compact popup menu so the user can pick which cast member to edit
            try:
                menu = tk.Menu(self, tearoff=0)
                for cid in cast_ids:
                    cd = self._char_id_to_char.get(cid, {})
                    nm = str(cd.get("name_kr") or cd.get("name_jp") or cid)
                    b = format_trait_badge_text(self.get_character_trait_profile_for_studio(cid), max_chips=2)
                    lbl = f"🎭 {nm}  [{b}]" if b else f"🎭 {nm}  (미설정)"
                    menu.add_command(label=lbl, command=lambda c=cid: self.open_character_trait_weights_editor(c))
                bx = self.btn_edit_studio_traits.winfo_rootx()
                by = self.btn_edit_studio_traits.winfo_rooty() + self.btn_edit_studio_traits.winfo_height()
                menu.tk_popup(bx, by)
            except Exception:
                return self.open_character_trait_weights_editor(cast_ids[0])
            return None
        cur = self.get_selected_character()
        cid = str(cur.get("id") or "").strip() if isinstance(cur, dict) else ""
        if not cid:
            messagebox.showinfo("캐릭터 선택 필요", "먼저 낭독 캐릭터를 선택해 주세요.", parent=self)
            return None
        return self.open_character_trait_weights_editor(cid)

    def open_character_trait_weights_editor(self, char_id: str | None = None) -> Any:
        """Open the compact traits-only Layer-3 editor directly on top of Voice Reader Studio."""
        cid = str(char_id or "").strip()
        if not cid:
            cur = self.get_selected_character()
            cid = str(cur.get("id") or "").strip() if isinstance(cur, dict) else ""
        if not cid:
            return None

        def _after_save(_saved_cid: str, _new_prof: dict[str, Any]) -> None:
            if not self._destroyed:
                self.refresh_trait_weights_ui()

        opener = getattr(self.app, "open_persona_trait_weights_dialog", None)
        if callable(opener):
            try:
                return _call_with_supported_kwargs(
                    opener,
                    cid,
                    traits_only=True,
                    parent=self,
                    on_saved_extra=_after_save,
                )
            except Exception:
                pass

        # Standalone fallback for lightweight app stubs in unit tests
        cd = self._char_id_to_char.get(cid, {})
        cname = str(cd.get("name_kr") or cd.get("name_jp") or cid)
        cur_prof = self.get_character_trait_profile_for_studio(cid)

        def _fallback_save(saved_cid: str, new_prof: dict[str, Any]) -> None:
            app_cfg = getattr(self.app, "cfg", None)
            if isinstance(app_cfg, dict):
                set_character_trait_profile(app_cfg, saved_cid, new_prof)
            _after_save(saved_cid, new_prof)

        return open_persona_trait_weights_dialog(
            self,
            char_id=cid,
            char_name=cname,
            initial_profile=cur_prof,
            on_save=_fallback_save,
            traits_only=True,
        )

    def _parse_multichar_script_for_text(
        self,
        raw_text: str,
        *,
        overrides: dict[str, str] | None = None,
        explicit_unmapped: set[str] | None = None,
    ) -> Any:
        unmapped_set = set(explicit_unmapped or ())
        parsed = parse_multicharacter_script_safe(
            raw_text,
            characters=self._all_characters,
            explicit_mapping=dict(overrides or {}),
        )
        # Apply explicit manual unmapping cleanly
        if unmapped_set:
            spk_map = dict(getattr(parsed, "speaker_to_char_id", {}) or {})
            unmatched = list(getattr(parsed, "unmatched_speakers", []) or [])
            for spk in list(spk_map.keys()):
                if spk in unmapped_set:
                    spk_map[spk] = None
                    if spk not in unmatched:
                        unmatched.append(spk)
            for t in list(getattr(parsed, "turns", []) or []):
                if getattr(t, "speaker_label", "") in unmapped_set:
                    try:
                        t.char_id = None
                    except Exception:
                        pass
            try:
                parsed.speaker_to_char_id = spk_map
                parsed.unmatched_speakers = unmatched
            except Exception:
                pass
        return parsed

    def _parse_current_multichar_script(self) -> Any:
        raw = self._get_current_text()
        unmapped_set: set[str] = getattr(self, "_speaker_explicit_unmapped", set())
        return self._parse_multichar_script_for_text(
            raw,
            overrides=self._speaker_mapping_overrides,
            explicit_unmapped=unmapped_set,
        )

    def get_parsed_multichar_script(self) -> Any:
        parsed = self._parse_current_multichar_script()
        self._last_parsed_multichar = parsed
        return parsed

    def get_speaker_mapping(self) -> dict[str, str | None]:
        parsed = self.get_parsed_multichar_script()
        return dict(getattr(parsed, "speaker_to_char_id", {}) or {})

    def set_speaker_mapping(self, speaker_label: str, char_id_or_none: str | None) -> None:
        spk = str(speaker_label or "").strip()
        if not spk:
            return
        if not hasattr(self, "_speaker_explicit_unmapped"):
            self._speaker_explicit_unmapped: set[str] = set()
        if char_id_or_none is None or not str(char_id_or_none).strip():
            self._speaker_mapping_overrides.pop(spk, None)
            self._speaker_explicit_unmapped.add(spk)
        else:
            cid = self._resolve_char_id(str(char_id_or_none)) or str(char_id_or_none).strip()
            self._speaker_explicit_unmapped.discard(spk)
            self._speaker_mapping_overrides[spk] = cid
        self._refresh_speaker_mapping_panel()
        self._refresh_resume_state()
        if not self._loading_batch_item:
            self._on_batch_item_setting_changed()

    def _refresh_speaker_mapping_panel(self) -> Any:
        parsed = self._parse_current_multichar_script()
        self._last_parsed_multichar = parsed
        if self._destroyed:
            return parsed

        speakers: list[str] = list(getattr(parsed, "speakers", []) or [])
        turns: list[Any] = list(getattr(parsed, "turns", []) or [])
        spk_map: dict[str, str | None] = dict(getattr(parsed, "speaker_to_char_id", {}) or {})
        unmatched: list[str] = list(getattr(parsed, "unmatched_speakers", []) or [])

        counts: dict[str, int] = {}
        for t in turns:
            s = str(getattr(t, "speaker_label", "") or "")
            counts[s] = counts.get(s, 0) + 1

        unattributed = self._find_unattributed_spoken_turns(parsed)
        has_text = bool(self._get_current_text())

        try:
            if not speakers:
                if has_text:
                    self.lbl_speaker_map_summary.configure(
                        text="⚠️ 화자 형식('캐릭터명: 대사')이 감지되지 않았습니다.",
                        fg="#DC2626",
                    )
                else:
                    self.lbl_speaker_map_summary.configure(
                        text="대본에 '캐릭터명: 대사'를 입력하면 화자가 자동 감지됩니다.",
                        fg="#64748B",
                    )
            elif unattributed:
                self.lbl_speaker_map_summary.configure(
                    text=f"⚠️ 화자 미표기 대사 {len(unattributed)}줄 있음 ('캐릭터명: 대사' 필요)",
                    fg="#DC2626",
                )
            elif unmatched:
                self.lbl_speaker_map_summary.configure(
                    text=f"⚠️ 감지 화자 {len(speakers)}명 · 미지정 {len(unmatched)}명 (캐릭터 선택 필요)",
                    fg="#DC2626",
                )
            else:
                self.lbl_speaker_map_summary.configure(
                    text=f"✅ 감지 화자 {len(speakers)}명 · 전원 매핑 완료 ({len(turns)}대사)",
                    fg="#0F766E",
                )

            render_key = tuple((s, str(spk_map.get(s) or ""), counts.get(s, 0)) for s in speakers)
            if render_key == self._speaker_map_rendered_key:
                return parsed
            self._speaker_map_rendered_key = render_key

            for child in list(self._speaker_map_rows_frame.winfo_children()):
                child.destroy()
            self._speaker_map_vars.clear()
            self._speaker_map_combos.clear()

            if not speakers:
                return parsed

            unassigned_lbl = "(미지정)"
            combo_vals = [unassigned_lbl, *self._char_labels]
            active_locked = self._is_generating or self._is_batch_running or self._is_active_item_running_llm()
            combo_state = "disabled" if active_locked else "readonly"

            for spk in speakers:
                row = tk.Frame(self._speaker_map_rows_frame, bg="#F8FAFC")
                row.pack(side="top", fill="x", pady=2)
                cid = spk_map.get(spk)
                dot = "🟢" if cid and cid in self._char_id_to_char else "🟠"
                tk.Label(
                    row,
                    text=f"{dot} {spk} ({counts.get(spk, 0)}대사)",
                    bg="#F8FAFC",
                    fg=("#0F172A" if cid else "#B45309"),
                    font=("Malgun Gothic", 8, "bold"),
                    width=18,
                    anchor="w",
                ).pack(side="left", padx=(0, 6))

                init_lbl = self._char_id_to_label.get(str(cid), unassigned_lbl) if cid else unassigned_lbl
                s_var = tk.StringVar(value=init_lbl)
                cmb = ttk.Combobox(
                    row,
                    textvariable=s_var,
                    values=combo_vals,
                    state=combo_state,
                )
                cmb.pack(side="left", fill="x", expand=True)

                def _on_bind(_ev: Any = None, _spk: str = spk, _var: tk.StringVar = s_var) -> None:
                    chosen_lbl = _var.get()
                    if chosen_lbl == unassigned_lbl or chosen_lbl not in self._label_to_char:
                        self.set_speaker_mapping(_spk, None)
                    else:
                        new_cid = str(self._label_to_char[chosen_lbl].get("id") or "").strip()
                        self.set_speaker_mapping(_spk, new_cid)

                cmb.bind("<<ComboboxSelected>>", _on_bind)
                self._speaker_map_vars[spk] = s_var
                self._speaker_map_combos[spk] = cmb
        except Exception:
            pass
        return parsed

    def _is_app_colab_enabled(self) -> bool:
        if not self._has_colab_s2pro:
            return False
        colab_fn = getattr(self.app, "_is_colab_s2pro_enabled", None)
        if callable(colab_fn):
            try:
                return bool(colab_fn())
            except Exception:
                return False
        cfg = getattr(self.app, "cfg", None)
        if isinstance(cfg, dict):
            return bool(cfg.get("colab_s2pro_enabled", False) and str(cfg.get("colab_s2pro_url") or "").strip())
        return False

    def _supports_live_colab_probe(self) -> bool:
        if not self._has_colab_s2pro:
            return False
        return callable(getattr(self.app, "get_colab_live_status", None)) or callable(
            getattr(self.app, "colab_s2pro_check_health", None)
        )

    def _build_initial_colab_status(self) -> dict[str, Any]:
        if not self._has_colab_s2pro:
            return normalize_colab_status_dict({"state": "unconfigured"})
        # Cached instant status without blocking UI init
        live_fn = getattr(self.app, "get_colab_live_status", None)
        if callable(live_fn):
            try:
                cached = _call_with_supported_kwargs(live_fn, force_check=False)
                if isinstance(cached, dict):
                    return normalize_colab_status_dict(cached)
            except Exception:
                pass
        if callable(getattr(self.app, "colab_s2pro_check_health", None)):
            if not self._is_app_colab_enabled():
                return normalize_colab_status_dict({"state": "unconfigured"})
            return normalize_colab_status_dict({"state": "checking"})
        # Legacy minimal mock fallback
        if self._is_app_colab_enabled():
            gpu_hint = ""
            badge_fn = getattr(self.app, "_compute_tts_engine_badge_state", None)
            if callable(badge_fn):
                try:
                    short_text, _bg, _fg, _tip = badge_fn()
                    gpu_hint = _shorten_gpu_label(str(short_text or ""))
                except Exception:
                    pass
            return normalize_colab_status_dict({"state": "connected", "gpu": gpu_hint})
        return normalize_colab_status_dict({"state": "unconfigured"})

    def _fetch_colab_live_status(self, *, force_check: bool = True) -> dict[str, Any]:
        """Query live Colab status via `app.get_colab_live_status` with safe fallback to `colab_s2pro_check_health`."""
        live_fn = getattr(self.app, "get_colab_live_status", None)
        if callable(live_fn):
            try:
                raw = _call_with_supported_kwargs(live_fn, force_check=force_check)
                if isinstance(raw, dict):
                    return normalize_colab_status_dict(raw)
            except Exception as exc:
                return normalize_colab_status_dict(
                    {
                        "state": "offline",
                        "message": format_colab_error_reason_korean(exc),
                        "error_kind": "error",
                    }
                )

        health_fn = getattr(self.app, "colab_s2pro_check_health", None)
        if callable(health_fn):
            try:
                ok, msg, rtt_ms, _refs = health_fn()
                backend = getattr(self.app, "colab_s2pro_backend", None)
                last_info = getattr(backend, "last_health_info", None)
                extra = last_info if isinstance(last_info, dict) else {}
                clean_msg = _redact_text(msg)
                if ok:
                    state = "connected"
                else:
                    low = clean_msg.lower()
                    if any(k in low for k in ("초기화되지 않았", "미설정", "주소가 설정", "not configured")):
                        state = "unconfigured"
                    else:
                        state = "offline"
                return normalize_colab_status_dict(
                    {
                        "state": state,
                        "gpu": extra.get("gpu") or "",
                        "quantization": extra.get("quantization") or "",
                        "lora": extra.get("lora") or "",
                        "lora_scale": extra.get("lora_scale") or 0.0,
                        "rtt_ms": float(rtt_ms or extra.get("rtt_ms") or 0.0),
                        "message": clean_msg,
                        "error_kind": extra.get("error_kind") or ("" if ok else "offline"),
                        "url": extra.get("url") or "",
                    }
                )
            except Exception as exc:
                return normalize_colab_status_dict(
                    {
                        "state": "offline",
                        "message": format_colab_error_reason_korean(exc),
                        "error_kind": "error",
                    }
                )

        # Minimal mock without live probe endpoints
        return self._build_initial_colab_status()

    def notify_colab_status_changed(self, status_info: dict[str, Any]) -> None:
        """
        Thread-safe push hook called by `aru_fish_bridge.py` keepalive daemon whenever
        Colab connects, refreshes metadata, or drops offline.
        """
        normalized = normalize_colab_status_dict(status_info)

        def _apply() -> None:
            if self._destroyed:
                return
            self._colab_live_status = normalized
            self._refresh_engine_pill()
            if (not self._is_generating) and self._paused_checkpoint_save_path is not None:
                self._refresh_resume_state()

        self._enqueue_ui(_apply)

    def probe_colab_status_async(self, *, force_check: bool = True) -> None:
        """Run an asynchronous live Colab health check and update the status pill via `_enqueue_ui`."""
        if self._destroyed or not self._has_colab_s2pro:
            return
        self._probe_seq += 1
        my_seq = self._probe_seq

        def _set_checking() -> None:
            if self._destroyed or my_seq != self._probe_seq:
                return
            checking = dict(self._colab_live_status)
            checking["state"] = "checking"
            self._colab_live_status = checking
            self._refresh_engine_pill()
            try:
                if self.btn_refresh_colab is not None:
                    self.btn_refresh_colab.configure(state="disabled")
            except Exception:
                pass

        self._enqueue_ui(_set_checking)

        def _probe_worker() -> None:
            result = self._fetch_colab_live_status(force_check=force_check)

            def _apply_result() -> None:
                if self._destroyed or my_seq != self._probe_seq:
                    return
                self._colab_live_status = result
                self._refresh_engine_pill()
                try:
                    if self.btn_refresh_colab is not None:
                        self.btn_refresh_colab.configure(state="normal")
                except Exception:
                    pass

            self._enqueue_ui(_apply_result)

        self._probe_thread = threading.Thread(
            target=_probe_worker,
            name="VoiceReaderStudioColabProbe",
            daemon=True,
        )
        self._probe_thread.start()

    def _on_refresh_colab_clicked(self) -> None:
        if self._has_drama3 and self._get_selected_engine_pref() == "colab_drama3":
            self.probe_drama3_status_async(force_refresh=True)
            return
        self.probe_colab_status_async(force_check=True)

    def _on_connect_colab_clicked(self) -> None:
        if self._is_connecting_colab:
            return
        self._launch_colab_connector(on_connected=None)

    def _launch_colab_connector(
        self,
        *,
        on_connected: Callable[[bool, str], None] | None = None,
    ) -> None:
        if not self._has_colab_s2pro:
            if callable(on_connected):
                on_connected(False, "")
            return
        launcher = getattr(self.app, "launch_colab_connector_async", None)
        if callable(launcher):
            self._is_connecting_colab = True
            try:
                if self.btn_connect_colab is not None:
                    self.btn_connect_colab.configure(state="disabled", text="⏳ 연결 중...")
            except Exception:
                pass

            def _on_done(ok: bool, msg: str = "") -> None:
                safe_msg = _redact_text(msg)

                def _apply() -> None:
                    self._is_connecting_colab = False
                    if self._destroyed:
                        return
                    try:
                        if self.btn_connect_colab is not None:
                            self.btn_connect_colab.configure(state="normal", text="🚀 코랩 연결")
                    except Exception:
                        pass
                    self.probe_colab_status_async(force_check=True)
                    if callable(on_connected):
                        on_connected(bool(ok), safe_msg)

                self._enqueue_ui(_apply)

            try:
                _call_with_supported_kwargs(launcher, on_done=_on_done)
                return
            except Exception as exc:
                self._is_connecting_colab = False
                try:
                    if self.btn_connect_colab is not None:
                        self.btn_connect_colab.configure(state="normal", text="🚀 코랩 연결")
                except Exception:
                    pass
                self._log_app(f"[보이스 낭독 스튜디오] 코랩 연결기 실행 오류: {exc}")

        # Fallback: open main app Colab settings tab if available
        open_settings = getattr(self.app, "open_settings_dialog", None)
        if callable(open_settings):
            try:
                _call_with_supported_kwargs(open_settings, first_run=False, initial_tab=1)
                if callable(on_connected):
                    on_connected(False, "환경 설정 창에서 Colab 연결을 완료한 뒤 다시 시도해 주세요.")
                return
            except Exception:
                pass

        messagebox.showinfo(
            "Colab S2-Pro 연결 안내",
            "메인 창 [환경 설정 → Colab S2-Pro]에서 서버 주소와 토큰을 연결해 주세요.",
            parent=self,
        )
        if callable(on_connected):
            on_connected(False, "Colab 연결 설정을 확인해 주세요.")

    # -----------------------------------------------------------------------
    # Private Feature-Gated Drama 3 Status, Inline Controls & GPU Return
    # -----------------------------------------------------------------------

    def _on_drama3_auto_return_toggled(self, *_args: Any) -> None:
        try:
            self._drama3_auto_return_flag = bool(self.drama3_auto_return_var.get())
        except Exception:
            self._drama3_auto_return_flag = False

    def _set_drama3_bar_visible(self, visible: bool) -> None:
        if self._destroyed or (not self._has_drama3) or self._drama3_bar_outer is None:
            return
        self._drama3_bar_visible = bool(visible)
        try:
            if self._drama3_bar_visible:
                if not self._drama3_bar_outer.winfo_manager():
                    self._drama3_bar_outer.pack(side="top", fill="x", after=self._status_bar_outer)
                if self.btn_toggle_drama3_bar is not None:
                    self.btn_toggle_drama3_bar.configure(text="🎬 Drama 3 ▾")
            else:
                if self._drama3_bar_outer.winfo_manager():
                    self._drama3_bar_outer.pack_forget()
                if self.btn_toggle_drama3_bar is not None:
                    self.btn_toggle_drama3_bar.configure(text="🎬 Drama 3")
        except Exception:
            pass

    def _sync_drama3_footer_visibility(self) -> None:
        if self._destroyed or (not self._has_drama3) or self._drama3_footer_row is None:
            return
        pref = self._get_selected_engine_pref()
        try:
            if pref == "colab_drama3":
                if not self._drama3_footer_row.winfo_manager():
                    self._drama3_footer_row.pack(side="top", fill="x", pady=(0, 4), before=self._btn_row_top)
            else:
                if self._drama3_footer_row.winfo_manager():
                    self._drama3_footer_row.pack_forget()
        except Exception:
            pass

    def _toggle_drama3_bar(self) -> None:
        if not self._has_drama3:
            return
        new_vis = not self._drama3_bar_visible
        self._set_drama3_bar_visible(new_vis)
        if new_vis:
            self.probe_drama3_status_async(force_refresh=True)

    def _build_initial_drama3_status(self) -> dict[str, Any]:
        fn = getattr(self.app, "get_colab_drama3_status", None)
        if callable(fn):
            try:
                raw = _call_with_supported_kwargs(fn, force_refresh=False)
                if isinstance(raw, dict):
                    return normalize_drama3_status_dict(raw)
            except Exception:
                pass
        return normalize_drama3_status_dict({"state": "unconfigured", "configured": False, "online": False})

    def _fetch_drama3_live_status(self, *, force_refresh: bool = True) -> dict[str, Any]:
        fn = getattr(self.app, "get_colab_drama3_status", None)
        if callable(fn):
            try:
                raw = _call_with_supported_kwargs(fn, force_refresh=force_refresh)
                if isinstance(raw, dict):
                    return normalize_drama3_status_dict(raw)
            except Exception as exc:
                return normalize_drama3_status_dict(
                    {
                        "state": "offline",
                        "online": False,
                        "message": format_colab_error_reason_korean(exc),
                        "error_kind": "error",
                    }
                )
        return normalize_drama3_status_dict({"state": "unconfigured", "configured": False, "online": False})

    @staticmethod
    def _extract_preserved_drama3_fields(raw: Any) -> dict[str, Any]:
        """Extract Zero-Waste preserved-GPU fields from a status dict, bg state dict, or exception."""
        if isinstance(raw, dict):
            getter = raw.get
        elif raw is not None:
            getter = lambda k, d=None: getattr(raw, k, d)
        else:
            return {}
        out: dict[str, Any] = {}
        if getter("session_preserved") is not None:
            out["session_preserved"] = bool(getter("session_preserved"))
        for key in ("preserved_session_id", "preserved_endpoint", "preserved_gpu_type", "preserved_reason"):
            val = getter(key)
            if val:
                out[key] = str(val).strip()
        if getter("preserved_vram_gb") is not None:
            try:
                vram = float(getter("preserved_vram_gb") or 0.0)
                if vram > 0.0:
                    out["preserved_vram_gb"] = vram
            except Exception:
                pass
        if getter("has_live_gpu") is not None:
            out["has_live_gpu"] = bool(getter("has_live_gpu"))
        return out

    def _is_drama3_session_preserved(self, status_info: dict[str, Any] | None = None) -> bool:
        st = status_info if isinstance(status_info, dict) else self._drama3_live_status
        if not isinstance(st, dict):
            return False
        if bool(st.get("online", False)) or str(st.get("state") or "").strip().lower() == "connected":
            return False
        return bool(st.get("session_preserved", False))

    def _has_live_drama3_gpu(self, status_info: dict[str, Any] | None = None) -> bool:
        st = status_info if isinstance(status_info, dict) else self._drama3_live_status
        if not isinstance(st, dict):
            return False
        return bool(st.get("online", False)) or bool(st.get("session_preserved", False)) or bool(st.get("has_live_gpu", False))

    @staticmethod
    def _format_drama3_preserved_texts(status_info: dict[str, Any], detail: str = "") -> tuple[str, str, str]:
        """Return `(footer_text, compact_hint_text, full_tooltip_text)` for a live preserved Drama 3 GPU."""
        info = normalize_drama3_status_dict(status_info)
        gpu_lbl = _shorten_gpu_label(info.get("preserved_gpu_type") or info.get("gpu") or "") or "GPU"
        raw_reason = _redact_text(
            str(info.get("preserved_reason") or detail or info.get("message") or "").strip()
        )
        cleaned = re.sub(r"^(?:[⚠️❌🔴🟠]\s*)+", "", raw_reason).strip()
        first_line = cleaned.splitlines()[0].strip() if cleaned.splitlines() else cleaned
        reason_short = (first_line[:77] + "…") if len(first_line) > 78 else first_line
        base_footer = f"🟠 {gpu_lbl} GPU 유지 중 — [⚡ 자동 연결]로 바로 재연결하거나 [🛑 GPU 반납]을 누르세요"
        footer_txt = f"{base_footer} ({reason_short})" if reason_short else base_footer
        hint_txt = f"🟠 {gpu_lbl} GPU 유지 중 · [⚡ 자동 연결] 재시도 또는 [🛑 GPU 반납]"
        tip_lines: list[str] = [
            f"🟠 할당된 {gpu_lbl} GPU 세션이 안전하게 보존되어 있습니다 (반납되지 않음).",
        ]
        if info.get("preserved_session_id"):
            tip_lines.append(f"세션 ID: {info['preserved_session_id']}")
        if cleaned:
            tip_lines.append(f"원인: {cleaned}")
        tip_lines.append("")
        tip_lines.append("💡 [⚡ 자동 연결]을 누르면 새 GPU를 다시 기다리지 않고 같은 GPU에 바로 재연결합니다.")
        tip_lines.append("🛑 더 이상 사용하지 않으면 [🛑 GPU 반납] 버튼으로 즉시 반납할 수 있습니다.")
        return footer_txt, hint_txt, "\n".join(tip_lines)

    def _refresh_drama3_shutdown_button_style(self) -> None:
        if self._destroyed or (not self._has_drama3) or self.btn_drama3_shutdown is None:
            return
        is_preserved = self._is_drama3_session_preserved()
        disabled = bool(
            self._is_drama3_busy
            or self._is_drama3_auto_connecting
            or self._is_generating
            or self._is_batch_running
        )
        try:
            if is_preserved:
                self.btn_drama3_shutdown.configure(
                    text="🛑 GPU 반납",
                    bg="#DC2626",
                    fg="#FFFFFF",
                    activebackground="#B91C1C",
                    activeforeground="#FFFFFF",
                    highlightbackground="#991B1B",
                    state=("disabled" if disabled else "normal"),
                )
            else:
                self.btn_drama3_shutdown.configure(
                    text="🛑 GPU 반납",
                    bg="#FEE2E2",
                    fg="#B91C1C",
                    activebackground="#FECACA",
                    activeforeground="#991B1B",
                    highlightbackground="#FCA5A5",
                    state=("disabled" if disabled else "normal"),
                )
        except Exception:
            pass

    def _apply_drama3_preserved_gpu_hint(self, detail: str = "") -> None:
        """Show amber preserved-GPU guidance in footer, Drama 3 bar hint, and tooltips."""
        if self._destroyed or not self._has_drama3:
            return
        footer_txt, hint_txt, tip_txt = self._format_drama3_preserved_texts(self._drama3_live_status, detail=detail)
        try:
            if not self._is_generating and not self._is_batch_running:
                self.lbl_progress_status.configure(text=footer_txt, fg="#B45309")
                if self._progress_status_tooltip is not None:
                    self._progress_status_tooltip.set_text(tip_txt)
            if self.lbl_drama3_cli_hint is not None:
                self.lbl_drama3_cli_hint.configure(text=hint_txt, fg="#B45309")
            if self._drama3_cli_hint_tooltip is not None:
                self._drama3_cli_hint_tooltip.set_text(tip_txt)
        except Exception:
            pass
        self._refresh_drama3_shutdown_button_style()

    def notify_drama3_status_changed(self, status_info: dict[str, Any]) -> None:
        """Thread-safe push hook updating ONLY the dedicated Drama 3 status pill."""
        if not self._has_drama3:
            return
        normalized = normalize_drama3_status_dict(status_info)

        def _apply() -> None:
            if self._destroyed:
                return
            if self._is_drama3_auto_connecting and normalized.get("state") in ("offline", "unconfigured"):
                return
            self._drama3_live_status = normalized
            self._refresh_drama3_pill()
            if self._is_drama3_session_preserved(normalized):
                self._drama3_gpu_allocated_hint = True
                if not self._is_drama3_auto_connecting:
                    self._apply_drama3_preserved_gpu_hint()
                    if self._get_selected_engine_pref() == "colab_drama3":
                        self._set_drama3_bar_visible(True)

        self._enqueue_ui(_apply)

    def _is_drama3_native_multispeaker_supported(self) -> bool:
        """
        Safely query whether the active Colab Drama 3 server supports native multi-speaker
        synthesis (`<|speaker:1|>`+). Defaults to `False` (turn-by-turn solo synthesis)
        for `sglang-omni 0.2.0` compatibility.
        """
        if not self._has_drama3:
            return False
        checker = getattr(self.app, "is_colab_drama3_native_multi_speaker_supported", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                return False
        if isinstance(self._drama3_live_status, dict):
            return bool(self._drama3_live_status.get("native_multi_speaker", False))
        return False

    def _refresh_drama3_pill(self) -> None:
        if self._destroyed or (not self._has_drama3) or self.lbl_drama3_pill is None:
            return
        text, bg, fg, tooltip = format_drama3_status_pill_visuals(self._drama3_live_status)
        try:
            self.lbl_drama3_pill.configure(text=text, bg=bg, fg=fg)
            if self._drama3_pill_tooltip is not None:
                self._drama3_pill_tooltip.set_text(tooltip)
        except Exception:
            pass
        if self._get_selected_engine_pref() in ("colab_drama3", "auto"):
            self._refresh_engine_pill()
        self._refresh_drama3_shutdown_button_style()

    def _load_drama3_gpu_choices(self) -> tuple[tuple[str, str], ...]:
        fn = getattr(self.app, "get_colab_drama3_gpu_choices", None)
        if callable(fn):
            try:
                raw = fn()
                if isinstance(raw, (tuple, list)) and raw:
                    parsed = tuple((normalize_drama3_gpu_choice(c), str(lbl)) for c, lbl in raw if str(c).strip())
                    if parsed:
                        return parsed
            except Exception:
                pass
        return DRAMA3_GPU_CHOICES

    def _load_initial_drama3_gpu(self) -> str:
        fn = getattr(self.app, "get_colab_drama3_preferred_gpu", None)
        if callable(fn):
            try:
                return normalize_drama3_gpu_choice(fn(), default="G4")
            except Exception:
                pass
        cfg = getattr(self.app, "cfg", None)
        if isinstance(cfg, dict):
            return normalize_drama3_gpu_choice(cfg.get("colab_drama3_preferred_gpu"), default="G4")
        return "G4"

    def get_selected_drama3_gpu(self) -> str:
        """Return currently selected Drama 3 GPU code (`G4` / `A100` / `H100`, default `'G4'`)."""
        raw = str(self.drama3_gpu_var.get() or "").strip()
        if raw in self._drama3_gpu_label_to_code:
            return self._drama3_gpu_label_to_code[raw]
        return normalize_drama3_gpu_choice(raw, default="G4")

    def _on_drama3_gpu_changed(self, _event: Any = None) -> None:
        if not self._has_drama3 or self._destroyed:
            return
        code = self.get_selected_drama3_gpu()
        setter = getattr(self.app, "set_colab_drama3_preferred_gpu", None)
        if callable(setter):
            try:
                code = normalize_drama3_gpu_choice(setter(code), default="G4")
            except Exception:
                pass
        lbl = self._drama3_gpu_code_to_label.get(code, self._drama3_gpu_choices[0][1])
        if self.drama3_gpu_var.get() != lbl:
            self.drama3_gpu_var.set(lbl)

    def _refresh_drama3_auto_connect_button(self) -> None:
        if self._destroyed or not self._has_drama3:
            return
        btn = self.btn_drama3_auto_connect
        if btn is not None:
            try:
                if self._is_drama3_auto_connecting:
                    btn.configure(
                        text="⏹ 연결 취소",
                        bg="#DC2626",
                        fg="#FFFFFF",
                        activebackground="#B91C1C",
                        activeforeground="#FFFFFF",
                        state="normal",
                    )
                else:
                    disabled = bool(self._is_drama3_busy or self._is_generating or self._is_batch_running)
                    btn.configure(
                        text="⚡ 자동 연결",
                        bg="#6D28D9",
                        fg="#FFFFFF",
                        activebackground="#5B21B6",
                        activeforeground="#FFFFFF",
                        state=("disabled" if disabled else "normal"),
                    )
            except Exception:
                pass
        if self.cmb_drama3_gpu is not None:
            try:
                cmb_disabled = bool(
                    self._is_drama3_busy
                    or self._is_drama3_auto_connecting
                    or self._is_generating
                    or self._is_batch_running
                )
                self.cmb_drama3_gpu.configure(state=("disabled" if cmb_disabled else "readonly"))
            except Exception:
                pass

    def _set_drama3_actions_busy(self, busy: bool) -> None:
        self._is_drama3_busy = bool(busy)
        if self._destroyed or not self._has_drama3:
            return
        st = "disabled" if (busy or self._is_drama3_auto_connecting or self._is_generating or self._is_batch_running) else "normal"
        for btn in (
            self.btn_drama3_notebook,
            self.btn_drama3_paste,
            self.btn_drama3_drive,
            self.btn_drama3_shutdown,
        ):
            if btn is not None:
                try:
                    btn.configure(state=st)
                except Exception:
                    pass
        self._refresh_drama3_auto_connect_button()
        self._refresh_drama3_shutdown_button_style()

    def _ensure_footer_progress_bar_visible(self) -> None:
        if self._destroyed or not hasattr(self, "progress_bar"):
            return
        try:
            if not self.progress_bar.winfo_manager():
                if hasattr(self, "lbl_progress_status") and self.lbl_progress_status.winfo_manager():
                    self.progress_bar.pack(side="top", fill="x", pady=(0, 4), before=self.lbl_progress_status)
                else:
                    self.progress_bar.pack(side="top", fill="x", pady=(0, 4))
        except Exception:
            pass

    def _reset_footer_progress_bar(self, *, hide: bool = False) -> None:
        if self._destroyed:
            return
        try:
            if hasattr(self, "progress_bar"):
                self.progress_bar.stop()
        except Exception:
            pass
        try:
            self.progress_var.set(0.0)
            if hasattr(self, "progress_bar"):
                self.progress_bar.configure(value=0.0)
        except Exception:
            pass
        if hide:
            try:
                if hasattr(self, "progress_bar") and self.progress_bar.winfo_manager():
                    self.progress_bar.pack_forget()
            except Exception:
                pass

    @staticmethod
    def _format_drama3_error_texts(detail: str) -> tuple[str, str, str]:
        """Return `(footer_text, compact_hint_text, full_tooltip_text)` without duplicate icons/prefixes."""
        raw = _redact_text(str(detail or "").strip())
        cleaned = re.sub(r"^(?:[⚠️❌🔴]\s*)+", "", raw).strip()
        if not cleaned:
            cleaned = "Drama 3 자동 연결에 실패했습니다."
        if cleaned.startswith("Drama 3"):
            footer_txt = f"❌ {cleaned}"
        else:
            footer_txt = f"❌ Drama 3 자동 연결 실패: {cleaned}"
        first_line = cleaned.splitlines()[0].strip() if cleaned.splitlines() else cleaned
        if len(first_line) > 42:
            hint_txt = f"❌ {first_line[:41]}…"
        else:
            hint_txt = f"❌ {first_line}"
        tip_txt = (
            f"Drama 3 연결 오류 상세:\n{cleaned}\n\n"
            "💡 [⚡ 자동 연결]로 다시 시도하거나 [🚀 노트북] · [📋 연결 붙여넣기]로 수동 연결할 수 있습니다."
        )
        return footer_txt, hint_txt, tip_txt

    def _apply_drama3_progress_to_ui(self, msg: str, pct: float, phase: str, *, seq: int | None = None) -> None:
        if self._destroyed or not self._is_drama3_auto_connecting:
            return
        if seq is not None and seq != self._drama3_connect_seq:
            return
        if str(phase or "").strip().lower() in (
            "gpu_ok",
            "bootstrap",
            "bootstrap_retry",
            "booting",
            "download_weights",
            "install_sglang_omni",
            "starting_sglang_omni",
            "starting_sglang",
            "starting_server",
            "starting_tunnel",
            "verifying",
            "ready",
        ):
            self._drama3_gpu_allocated_hint = True
        clean_m = _redact_text(msg)
        try:
            if not self._is_generating and not self._is_batch_running:
                self._ensure_footer_progress_bar_visible()
                clamped_pct = max(0.0, min(100.0, float(pct)))
                self.progress_var.set(clamped_pct)
                if hasattr(self, "progress_bar"):
                    self.progress_bar.configure(value=clamped_pct)
                fg_col = "#B45309" if phase in ("retry_40gb", "retry_busy", "oauth", "cancelling") else "#6D28D9"
                self.lbl_progress_status.configure(text=clean_m, fg=fg_col)
                if self._progress_status_tooltip is not None:
                    self._progress_status_tooltip.set_text("")
            if self.lbl_drama3_cli_hint is not None:
                first_ln = clean_m.splitlines()[0].strip() if clean_m.splitlines() else clean_m
                short_m = (first_ln[:43] + "…") if len(first_ln) > 44 else first_ln
                fg_h = "#B45309" if phase in ("retry_40gb", "retry_busy", "oauth", "cancelling") else "#6D28D9"
                self.lbl_drama3_cli_hint.configure(text=short_m, fg=fg_h)
                if self._drama3_cli_hint_tooltip is not None:
                    self._drama3_cli_hint_tooltip.set_text(clean_m if len(first_ln) > 44 else "")
        except Exception:
            pass

    def _apply_drama3_connect_done_to_ui(
        self,
        *,
        status_dict: dict[str, Any] | None,
        err_msg: str,
        was_cancelled: bool,
        target_gpu: str,
    ) -> None:
        if self._destroyed:
            return
        self._drama3_connect_seq += 1
        self._drama3_probe_seq += 1
        self._is_drama3_auto_connecting = False
        self._drama3_connect_owned_by_app = False
        if status_dict is not None:
            self._drama3_live_status = normalize_drama3_status_dict(status_dict)
        elif err_msg or was_cancelled or self._drama3_live_status.get("state") == "checking":
            fallback_msg = (
                err_msg
                or ("Drama 3 자동 연결을 취소했습니다." if was_cancelled else "Drama 3 자동 연결에 실패했습니다.")
            )
            was_cfg = bool(self._drama3_live_status.get("configured") or self._drama3_live_status.get("url"))
            self._drama3_live_status = normalize_drama3_status_dict(
                {
                    "state": ("offline" if was_cfg else "unconfigured"),
                    "configured": was_cfg,
                    "online": False,
                    "auth_error": False,
                    "error_kind": ("cancelled" if was_cancelled else "connection"),
                    "message": fallback_msg,
                }
            )
        self._drama3_gpu_allocated_hint = self._has_live_drama3_gpu()
        self._set_drama3_actions_busy(False)
        self._refresh_drama3_pill()
        if self._drama3_live_status.get("online") and not err_msg:
            gpu_s = str(self._drama3_live_status.get("gpu") or target_gpu)
            status_msg = str(self._drama3_live_status.get("message") or "").strip()
            switched = self._auto_select_drama3_engine_if_needed()
            sw_note = " · 음성 엔진 자동 전환됨" if switched else ""
            if not self._is_generating and not self._is_batch_running:
                self._ensure_footer_progress_bar_visible()
                self.progress_var.set(100.0)
                if hasattr(self, "progress_bar"):
                    self.progress_bar.configure(value=100.0)
            if self._progress_status_tooltip is not None:
                self._progress_status_tooltip.set_text("")
            if self._drama3_cli_hint_tooltip is not None:
                self._drama3_cli_hint_tooltip.set_text("")
            if "변경하려면" in status_msg:
                self.lbl_progress_status.configure(text=status_msg, fg="#B45309")
                if self.lbl_drama3_cli_hint is not None:
                    short_sm = (status_msg[:77] + "…") if len(status_msg) > 78 else status_msg
                    self.lbl_drama3_cli_hint.configure(text=short_sm, fg="#B45309")
            else:
                self.lbl_progress_status.configure(
                    text=f"✅ Drama 3 원클릭 자동 연결 완료! ({gpu_s}){sw_note}",
                    fg="#047857",
                )
                if self.lbl_drama3_cli_hint is not None:
                    self.lbl_drama3_cli_hint.configure(
                        text=f"✅ {gpu_s} 연결됨 · 작업 후 [🛑 GPU 반납] 또는 앱 종료 시 자동 반납",
                        fg="#047857",
                    )
            self._log_app(f"[보이스 낭독 스튜디오] Drama 3 자동 연결 완료 ({gpu_s}){sw_note}")
        elif self._is_drama3_session_preserved():
            detail = (
                self._drama3_live_status.get("preserved_reason")
                or err_msg
                or (self._drama3_live_status.get("message") if status_dict is not None else "")
                or "터널 연결이 완료되지 않아 할당된 GPU를 유지한 채 보류했습니다."
            )
            if not self._is_generating and not self._is_batch_running:
                self._reset_footer_progress_bar(hide=True)
            self._set_drama3_bar_visible(True)
            self._apply_drama3_preserved_gpu_hint(detail=str(detail))
            self._log_app(f"[보이스 낭독 스튜디오] Drama 3 연결 보류 (GPU 보존 유지): {detail}")
        else:
            detail = (
                err_msg
                or (self._drama3_live_status.get("message") if status_dict is not None else "")
                or ("Drama 3 자동 연결을 취소했습니다." if was_cancelled else "Drama 3 자동 연결에 실패했습니다.")
            )
            if not self._is_generating and not self._is_batch_running:
                self._reset_footer_progress_bar(hide=True)
            if was_cancelled:
                self.lbl_progress_status.configure(text=detail, fg="#475569")
                if self._progress_status_tooltip is not None:
                    self._progress_status_tooltip.set_text("")
                if self.lbl_drama3_cli_hint is not None:
                    self.lbl_drama3_cli_hint.configure(
                        text="브라우저 없이 원클릭 연결 · A100 선택 시 40GB 자동 차단",
                        fg="#6D28D9",
                    )
                if self._drama3_cli_hint_tooltip is not None:
                    self._drama3_cli_hint_tooltip.set_text("")
            else:
                footer_txt, hint_txt, tip_txt = self._format_drama3_error_texts(detail)
                self.lbl_progress_status.configure(text=footer_txt, fg="#DC2626")
                if self._progress_status_tooltip is not None:
                    self._progress_status_tooltip.set_text(tip_txt)
                if self.lbl_drama3_cli_hint is not None:
                    self.lbl_drama3_cli_hint.configure(text=hint_txt, fg="#DC2626")
                if self._drama3_cli_hint_tooltip is not None:
                    self._drama3_cli_hint_tooltip.set_text(tip_txt)
            self._log_app(f"[보이스 낭독 스튜디오] Drama 3 자동 연결 종료: {detail}")

    def _on_app_drama3_bg_event(self, payload: dict[str, Any]) -> None:
        """Receive app-owned background Drama 3 auto-connect progress/done events safely on Tk thread."""
        if self._destroyed or not isinstance(payload, dict):
            return
        ev_type = str(payload.get("event") or "").strip().lower()
        try:
            ev_run_id = int(payload.get("run_id") or 0)
        except Exception:
            ev_run_id = 0

        def _apply() -> None:
            if self._destroyed:
                return
            if ev_run_id > 0 and self._drama3_bg_run_id > 0 and ev_run_id < self._drama3_bg_run_id:
                return
            if ev_type == "progress":
                phase_s = str(payload.get("phase") or "").strip().lower()
                if payload.get("running") is False or phase_s in ("error", "failed", "cancelled"):
                    return
                if not self._is_drama3_auto_connecting:
                    if phase_s == "cancelling":
                        return
                    get_bg_fn = getattr(self.app, "get_drama3_auto_connect_state", None)
                    if callable(get_bg_fn):
                        try:
                            bg_now = get_bg_fn()
                            if isinstance(bg_now, dict):
                                if bg_now.get("running") is False:
                                    return
                                cur_rid = int(bg_now.get("run_id") or 0)
                                if ev_run_id > 0 and cur_rid > ev_run_id:
                                    return
                        except Exception:
                            pass
                    if ev_run_id > 0:
                        self._drama3_bg_run_id = max(self._drama3_bg_run_id, ev_run_id)
                    self._drama3_connect_seq += 1
                    self._drama3_probe_seq += 1
                    self._is_drama3_auto_connecting = True
                    self._drama3_connect_owned_by_app = True
                    self._set_drama3_actions_busy(True)
                    self.notify_drama3_status_changed(
                        {**self._drama3_live_status, "state": "checking", "auth_error": False, "error_kind": "", "message": ""}
                    )
                elif ev_run_id > self._drama3_bg_run_id:
                    self._drama3_bg_run_id = ev_run_id
                if payload.get("gpu_allocated") or payload.get("has_live_gpu") or payload.get("session_preserved"):
                    self._drama3_gpu_allocated_hint = True
                self._apply_drama3_progress_to_ui(
                    str(payload.get("message") or ""),
                    float(payload.get("percent") or 0.0),
                    str(payload.get("phase") or ""),
                )
            elif ev_type == "done":
                if ev_run_id > 0:
                    if self._drama3_bg_run_id > 0 and ev_run_id < self._drama3_bg_run_id:
                        return
                    self._drama3_bg_run_id = max(self._drama3_bg_run_id, ev_run_id)
                st_payload = dict(payload.get("status")) if isinstance(payload.get("status"), dict) else None
                preserved_top = self._extract_preserved_drama3_fields(payload)
                if preserved_top:
                    if st_payload is None:
                        st_payload = {
                            "state": "offline",
                            "configured": True,
                            "online": False,
                            "message": str(payload.get("error") or payload.get("preserved_reason") or ""),
                        }
                    for pk, pv in preserved_top.items():
                        if pk not in st_payload or not st_payload.get(pk):
                            st_payload[pk] = pv
                self._apply_drama3_connect_done_to_ui(
                    status_dict=st_payload,
                    err_msg=str(payload.get("error") or ""),
                    was_cancelled=bool(payload.get("was_cancelled")),
                    target_gpu=str(payload.get("gpu_type") or self.get_selected_drama3_gpu()),
                )

        self._enqueue_ui(_apply)

    def cancel_drama3_auto_connect(self) -> None:
        """Cancel an in-progress Drama 3 Colab CLI auto-connect cleanly (releasing any newly allocated VM)."""
        if not self._is_drama3_auto_connecting:
            return
        bg_cancel_fn = getattr(self.app, "cancel_drama3_auto_connect_background", None)
        if self._drama3_connect_owned_by_app and callable(bg_cancel_fn):
            try:
                bg_cancel_fn()
            except Exception:
                pass
        self._drama3_connect_cancel_event.set()
        if not self._destroyed:
            try:
                self.lbl_progress_status.configure(
                    text="⏹ Drama 3 자동 연결 취소 중... (할당된 GPU가 있으면 즉시 반납합니다)",
                    fg="#B45309",
                )
                if self.lbl_drama3_cli_hint is not None:
                    self.lbl_drama3_cli_hint.configure(
                        text="⏹ 취소 중... 할당된 GPU를 정리하고 있습니다.",
                        fg="#B45309",
                    )
            except Exception:
                pass

    def auto_connect_drama3_async(self, *, gpu_type: str | None = None) -> bool:
        """Run 1-click Colab CLI Drama 3 auto-connect (app-owned when supported so Studio close won't kill it)."""
        if self._destroyed or not self._has_drama3 or self._is_drama3_busy or self._is_drama3_auto_connecting:
            return False
        if self._is_generating or self._is_batch_running:
            return False

        target_gpu = normalize_drama3_gpu_choice(
            gpu_type if (gpu_type is not None and str(gpu_type).strip()) else self.get_selected_drama3_gpu(),
            default="G4",
        )
        lbl = self._drama3_gpu_code_to_label.get(target_gpu, target_gpu)
        if self.drama3_gpu_var.get() != lbl:
            self.drama3_gpu_var.set(lbl)

        prev_status = dict(self._drama3_live_status)
        retrying_preserved = self._is_drama3_session_preserved(prev_status)
        retrying_gpu_lbl = _shorten_gpu_label(
            str(prev_status.get("preserved_gpu_type") or prev_status.get("gpu") or target_gpu)
        ) or target_gpu
        start_msg = (
            f"⚡ 보존된 {retrying_gpu_lbl} GPU 세션에 다시 연결하는 중..."
            if retrying_preserved
            else f"⚡ Colab Drama 3 ({lbl}) 원클릭 자동 연결을 시작합니다..."
        )

        # H4: Prefer app-owned background controller so Drama 3 auto-connect survives Studio window close!
        bg_start_fn = getattr(self.app, "start_drama3_auto_connect_background", None)
        if callable(bg_start_fn):
            self._drama3_connect_seq += 1
            self._drama3_probe_seq += 1
            my_connect_seq = self._drama3_connect_seq
            self._drama3_gpu_allocated_hint = bool(retrying_preserved)
            self._drama3_connect_owned_by_app = True
            self._is_drama3_auto_connecting = True
            self._set_drama3_actions_busy(True)
            self.notify_drama3_status_changed(
                {**prev_status, "state": "checking", "auth_error": False, "error_kind": "", "message": ""}
            )
            started_bg = False
            try:
                started_bg = bool(bg_start_fn(gpu_type=target_gpu))
            except Exception:
                started_bg = False
            get_bg_fn = getattr(self.app, "get_drama3_auto_connect_state", None)
            if not started_bg:
                reattached = False
                if callable(get_bg_fn):
                    try:
                        bg_now = get_bg_fn()
                        if isinstance(bg_now, dict) and bg_now.get("running"):
                            reattached = True
                            try:
                                self._drama3_bg_run_id = max(self._drama3_bg_run_id, int(bg_now.get("run_id") or 0))
                            except Exception:
                                pass
                            self._drama3_gpu_allocated_hint = bool(
                                bg_now.get("gpu_allocated")
                                or bg_now.get("has_live_gpu")
                                or bg_now.get("session_preserved")
                                or retrying_preserved
                            )
                            self._apply_drama3_progress_to_ui(
                                str(bg_now.get("message") or start_msg),
                                float(bg_now.get("percent") or 10.0),
                                str(bg_now.get("phase") or "booting"),
                                seq=my_connect_seq,
                            )
                    except Exception:
                        reattached = False
                if not reattached:
                    self._drama3_connect_owned_by_app = False
                    self._is_drama3_auto_connecting = False
                    self._drama3_live_status = normalize_drama3_status_dict(prev_status)
                    self._set_drama3_actions_busy(False)
                    self._refresh_drama3_pill()
                    if retrying_preserved:
                        self._apply_drama3_preserved_gpu_hint()
                return False
            if callable(get_bg_fn):
                try:
                    bg_started_st = get_bg_fn()
                    if isinstance(bg_started_st, dict):
                        rid = int(bg_started_st.get("run_id") or 0)
                        if rid > self._drama3_bg_run_id:
                            self._drama3_bg_run_id = rid
                except Exception:
                    pass
            self._apply_drama3_progress_to_ui(
                start_msg,
                5.0,
                "starting",
                seq=my_connect_seq,
            )
            return True

        # Fallback for lightweight test mocks exposing only `auto_connect_colab_drama3`
        fn = getattr(self.app, "auto_connect_colab_drama3", None)
        if not callable(fn):
            messagebox.showwarning(
                "Drama 3 자동 연결",
                "Drama 3 Colab CLI 자동 연결 기능이 연결되어 있지 않습니다.",
                parent=self,
            )
            return False

        self._drama3_connect_seq += 1
        self._drama3_probe_seq += 1
        my_connect_seq = self._drama3_connect_seq
        self._drama3_connect_cancel_event.clear()
        self._drama3_connect_owned_by_app = False
        self._drama3_gpu_allocated_hint = bool(retrying_preserved)
        self._is_drama3_auto_connecting = True
        self._set_drama3_actions_busy(True)
        self.notify_drama3_status_changed(
            {**prev_status, "state": "checking", "auth_error": False, "error_kind": "", "message": ""}
        )
        self._apply_drama3_progress_to_ui(
            start_msg,
            5.0,
            "starting",
            seq=my_connect_seq,
        )

        def _on_progress(msg: str, pct: float, phase: str) -> None:
            self._enqueue_ui(lambda: self._apply_drama3_progress_to_ui(msg, pct, phase, seq=my_connect_seq))

        def _worker() -> None:
            status_dict: dict[str, Any] | None = None
            err_msg = ""
            try:
                res = _call_with_supported_kwargs(
                    fn,
                    gpu_type=target_gpu,
                    progress_cb=_on_progress,
                    cancel_event=self._drama3_connect_cancel_event,
                )
                if isinstance(res, dict):
                    status_dict = normalize_drama3_status_dict(res)
                else:
                    status_dict = self._fetch_drama3_live_status(force_refresh=True)
            except Exception as exc:
                err_msg = _redact_text(exc)
                is_auth_exc = (
                    (_ColabDrama3AuthError is not None and isinstance(exc, _ColabDrama3AuthError))
                    or str(getattr(exc, "error_kind", "") or "").strip().lower() == "auth"
                )
                preserved_extra = self._extract_preserved_drama3_fields(exc)
                if not preserved_extra.get("session_preserved"):
                    get_bg_exc = getattr(self.app, "get_drama3_auto_connect_state", None)
                    if callable(get_bg_exc):
                        try:
                            bg_exc = get_bg_exc()
                            if isinstance(bg_exc, dict) and bg_exc.get("session_preserved"):
                                preserved_extra.update(self._extract_preserved_drama3_fields(bg_exc))
                        except Exception:
                            pass
                if not preserved_extra.get("session_preserved"):
                    try:
                        cached_d3 = self._fetch_drama3_live_status(force_refresh=False)
                        if cached_d3.get("session_preserved"):
                            preserved_extra.update(self._extract_preserved_drama3_fields(cached_d3))
                    except Exception:
                        pass
                raw_err_status: dict[str, Any] = {
                    "state": "offline",
                    "online": False,
                    "message": err_msg,
                    "auth_error": is_auth_exc,
                    "error_kind": ("auth" if is_auth_exc else "connection"),
                }
                raw_err_status.update(preserved_extra)
                if raw_err_status.get("session_preserved") and not raw_err_status.get("preserved_reason"):
                    raw_err_status["preserved_reason"] = err_msg
                status_dict = normalize_drama3_status_dict(raw_err_status)

            was_cancelled = self._drama3_connect_cancel_event.is_set()
            self._enqueue_ui(
                lambda: self._apply_drama3_connect_done_to_ui(
                    status_dict=status_dict,
                    err_msg=err_msg,
                    was_cancelled=was_cancelled,
                    target_gpu=target_gpu,
                )
            )

        self._drama3_action_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioDrama3AutoConnect",
            daemon=True,
        )
        self._drama3_action_thread.start()
        return True

    def _on_drama3_auto_connect_clicked(self) -> None:
        if not self._has_drama3 or self._destroyed:
            return
        if self._is_drama3_auto_connecting:
            # H4 fix: Always require explicit confirmation so an accidental click NEVER discards a GPU!
            gpu_alloc = bool(self._drama3_gpu_allocated_hint)
            get_bg_fn = getattr(self.app, "get_drama3_auto_connect_state", None)
            if callable(get_bg_fn):
                try:
                    st = get_bg_fn()
                    if isinstance(st, dict) and st.get("gpu_allocated"):
                        gpu_alloc = True
                except Exception:
                    pass
            prompt = (
                "⚠️ 이미 할당된 Colab GPU가 있습니다!\n"
                "지금 연결을 취소하면 할당된 GPU가 즉시 반납됩니다.\n\n"
                "정말로 Drama 3 자동 연결을 취소할까요?"
                if gpu_alloc
                else "현재 Colab Drama 3 GPU 자동 연결을 진행 중입니다.\n연결을 취소할까요?"
            )
            if not messagebox.askyesno("Drama 3 자동 연결 취소 확인", prompt, parent=self):
                return
            self.cancel_drama3_auto_connect()
            return
        self.auto_connect_drama3_async()

    def probe_drama3_status_async(
        self,
        *,
        force_refresh: bool = True,
        auto_select_on_online: bool = False,
    ) -> None:
        """Asynchronously probe Drama 3 server status and update the Drama 3 pill via `_enqueue_ui`."""
        if self._destroyed or not self._has_drama3 or self._is_drama3_auto_connecting:
            return
        self._drama3_probe_seq += 1
        my_seq = self._drama3_probe_seq

        def _set_checking() -> None:
            if self._destroyed or my_seq != self._drama3_probe_seq or self._is_drama3_auto_connecting:
                return
            checking = dict(self._drama3_live_status)
            checking["state"] = "checking"
            self._drama3_live_status = checking
            self._refresh_drama3_pill()

        self._enqueue_ui(_set_checking)

        def _worker() -> None:
            result = self._fetch_drama3_live_status(force_refresh=force_refresh)

            def _apply() -> None:
                if self._destroyed or my_seq != self._drama3_probe_seq or self._is_drama3_auto_connecting:
                    return
                self._drama3_live_status = result
                self._refresh_drama3_pill()
                if self._is_drama3_session_preserved(result):
                    self._drama3_gpu_allocated_hint = True
                    self._set_drama3_bar_visible(True)
                    self._apply_drama3_preserved_gpu_hint()
                elif auto_select_on_online and bool(result.get("online")):
                    self._set_drama3_bar_visible(True)
                    switched = self._auto_select_drama3_engine_if_needed()
                    gpu_s = str(result.get("gpu") or "Drama 3").strip()
                    sw_note = " · 음성 엔진 자동 선택됨" if switched else ""
                    try:
                        if not self._is_generating and not self._is_batch_running:
                            self.lbl_progress_status.configure(
                                text=f"✅ 기존 Colab Drama 3 연결 유지 복구 완료! ({gpu_s}){sw_note}",
                                fg="#047857",
                            )
                    except Exception:
                        pass

            self._enqueue_ui(_apply)

        self._drama3_probe_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioDrama3Probe",
            daemon=True,
        )
        self._drama3_probe_thread.start()

    def open_drama3_notebook_async(self) -> bool:
        """Open the Colab Drama 3 notebook on a background thread with thread-safe UI feedback."""
        if self._destroyed or not self._has_drama3 or self._is_drama3_busy:
            return False
        fn = getattr(self.app, "open_colab_drama3_notebook", None)
        if not callable(fn):
            messagebox.showwarning("Drama 3 노트북", "Drama 3 노트북 열기 기능이 연결되어 있지 않습니다.", parent=self)
            return False

        self._set_drama3_actions_busy(True)

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                res = fn()
                if isinstance(res, tuple) and len(res) >= 2:
                    ok, msg = bool(res[0]), _redact_text(res[1])
                elif isinstance(res, dict):
                    ok = bool(res.get("ok", True))
                    msg = _redact_text(res.get("message") or "")
                else:
                    ok = bool(res)
            except Exception as exc:
                ok = False
                msg = _redact_text(exc)

            def _done() -> None:
                if self._destroyed:
                    return
                self._set_drama3_actions_busy(False)
                if ok:
                    self.lbl_progress_status.configure(
                        text=f"🚀 Drama 3 Colab 노트북을 열었습니다. {msg}".strip(),
                        fg="#6D28D9",
                    )
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 노트북 열기: {msg or '완료'}")
                else:
                    if not self._is_generating and not self._is_batch_running:
                        self._reset_footer_progress_bar(hide=True)
                    self.lbl_progress_status.configure(
                        text=f"⚠️ Drama 3 노트북 열기 실패: {msg or '알 수 없는 오류'}",
                        fg="#DC2626",
                    )

            self._enqueue_ui(_done)

        self._drama3_action_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioDrama3Notebook",
            daemon=True,
        )
        self._drama3_action_thread.start()
        return True

    def _on_drama3_notebook_clicked(self) -> None:
        self.open_drama3_notebook_async()

    def apply_drama3_connection_async(self, raw_bundle: str) -> bool:
        """Apply a pasted Drama 3 JSON bundle/URL on a background thread and update the Drama 3 pill."""
        if self._destroyed or not self._has_drama3 or self._is_drama3_busy:
            return False
        bundle = str(raw_bundle or "").strip()
        if not bundle:
            return False
        fn = getattr(self.app, "apply_colab_drama3_connection", None)
        if not callable(fn):
            messagebox.showwarning("Drama 3 연결", "Drama 3 연결 적용 기능이 연결되어 있지 않습니다.", parent=self)
            return False

        self._set_drama3_actions_busy(True)
        self.notify_drama3_status_changed(
            {**self._drama3_live_status, "state": "checking", "auth_error": False, "error_kind": "", "message": ""}
        )

        def _worker() -> None:
            status_dict: dict[str, Any] | None = None
            err_msg = ""
            try:
                res = fn(bundle)
                if isinstance(res, dict):
                    status_dict = normalize_drama3_status_dict(res)
                else:
                    status_dict = self._fetch_drama3_live_status(force_refresh=True)
            except Exception as exc:
                err_msg = _redact_text(exc)
                is_auth_exc = (
                    (_ColabDrama3AuthError is not None and isinstance(exc, _ColabDrama3AuthError))
                    or str(getattr(exc, "error_kind", "") or "").strip().lower() == "auth"
                )
                status_dict = normalize_drama3_status_dict(
                    {
                        "state": "offline",
                        "online": False,
                        "message": err_msg,
                        "auth_error": is_auth_exc,
                        "error_kind": ("auth" if is_auth_exc else "connection"),
                    }
                )

            def _done() -> None:
                if self._destroyed:
                    return
                self._set_drama3_actions_busy(False)
                if status_dict is not None:
                    self._drama3_live_status = status_dict
                    self._refresh_drama3_pill()
                if err_msg or (status_dict is not None and not status_dict.get("online")):
                    detail = err_msg or (status_dict.get("message") if status_dict else "") or "Drama 3 연결에 실패했습니다."
                    if not self._is_generating and not self._is_batch_running:
                        self._reset_footer_progress_bar(hide=True)
                    self.lbl_progress_status.configure(text=f"❌ Drama 3 연결 실패: {detail}", fg="#DC2626")
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 연결 실패: {detail}")
                    messagebox.showerror("Drama 3 연결 오류", detail, parent=self)
                else:
                    gpu_s = str(status_dict.get("gpu") or "") if status_dict else ""
                    switched = self._auto_select_drama3_engine_if_needed()
                    sw_note = " · 음성 엔진 자동 전환됨" if switched else ""
                    self.lbl_progress_status.configure(
                        text=f"✅ Drama 3 연결 완료! ({gpu_s or 'A100/H100 FP8'}){sw_note}",
                        fg="#047857",
                    )
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 연결 완료 ({gpu_s}){sw_note}")

            self._enqueue_ui(_done)

        self._drama3_action_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioDrama3Apply",
            daemon=True,
        )
        self._drama3_action_thread.start()
        return True

    def _on_drama3_paste_clicked(self) -> None:
        if not self._has_drama3 or self._is_drama3_busy:
            return
        initial = ""
        try:
            clip = str(self.clipboard_get() or "").strip()
            if clip and ("http" in clip.lower() or "ba_drama3_" in clip or (clip.startswith("{") and "url" in clip)):
                initial = clip
        except Exception:
            pass
        modal = _Drama3PasteBundleModal(self, initial_text=initial)
        try:
            self.wait_window(modal)
        except Exception:
            pass
        if not self._destroyed and modal.result_text:
            self.apply_drama3_connection_async(modal.result_text)

    def discover_drama3_from_drive_async(self) -> bool:
        """Discover Drama 3 endpoint from Drive `drama3_server/live_endpoint.json` on a background thread."""
        if self._destroyed or not self._has_drama3 or self._is_drama3_busy:
            return False
        fn = getattr(self.app, "discover_colab_drama3_from_drive", None)
        if not callable(fn):
            messagebox.showwarning("Drama 3 Drive 연결", "Drive 자동 연결 기능이 연결되어 있지 않습니다.", parent=self)
            return False

        self._set_drama3_actions_busy(True)
        self.notify_drama3_status_changed(
            {**self._drama3_live_status, "state": "checking", "auth_error": False, "error_kind": "", "message": ""}
        )

        def _worker() -> None:
            status_dict: dict[str, Any] | None = None
            err_msg = ""
            try:
                res = fn()
                if isinstance(res, dict):
                    status_dict = normalize_drama3_status_dict(res)
                else:
                    status_dict = self._fetch_drama3_live_status(force_refresh=True)
            except Exception as exc:
                err_msg = _redact_text(exc)
                is_auth_exc = (
                    (_ColabDrama3AuthError is not None and isinstance(exc, _ColabDrama3AuthError))
                    or str(getattr(exc, "error_kind", "") or "").strip().lower() == "auth"
                )
                status_dict = normalize_drama3_status_dict(
                    {
                        "state": "offline",
                        "online": False,
                        "message": err_msg,
                        "auth_error": is_auth_exc,
                        "error_kind": ("auth" if is_auth_exc else "connection"),
                    }
                )

            def _done() -> None:
                if self._destroyed:
                    return
                self._set_drama3_actions_busy(False)
                if status_dict is not None:
                    self._drama3_live_status = status_dict
                    self._refresh_drama3_pill()
                if err_msg or (status_dict is not None and not status_dict.get("online")):
                    detail = err_msg or (status_dict.get("message") if status_dict else "") or "Drive에서 Drama 3 서버 정보를 찾지 못했습니다."
                    if not self._is_generating and not self._is_batch_running:
                        self._reset_footer_progress_bar(hide=True)
                    self.lbl_progress_status.configure(text=f"⚠️ Drama 3 Drive 연결 실패: {detail}", fg="#B45309")
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 Drive 연결 실패: {detail}")
                else:
                    gpu_s = str(status_dict.get("gpu") or "") if status_dict else ""
                    switched = self._auto_select_drama3_engine_if_needed()
                    sw_note = " · 음성 엔진 자동 전환됨" if switched else ""
                    self.lbl_progress_status.configure(
                        text=f"✅ Drive에서 Drama 3 자동 연결 완료! ({gpu_s or 'FP8'}){sw_note}",
                        fg="#047857",
                    )
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 Drive 자동 연결 완료 ({gpu_s}){sw_note}")

            self._enqueue_ui(_done)

        self._drama3_action_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioDrama3Drive",
            daemon=True,
        )
        self._drama3_action_thread.start()
        return True

    def _on_drama3_drive_clicked(self) -> None:
        self.discover_drama3_from_drive_async()

    def shutdown_drama3_async(self, *, unassign: bool = True) -> bool:
        """Remotely shut down the Colab Drama 3 server & return GPU on a background thread."""
        if self._destroyed or not self._has_drama3 or self._is_drama3_busy:
            return False
        fn = getattr(self.app, "shutdown_colab_drama3", None)
        if not callable(fn):
            messagebox.showwarning("Drama 3 GPU 반납", "Drama 3 원격 GPU 반납 기능이 연결되어 있지 않습니다.", parent=self)
            return False

        self._set_drama3_actions_busy(True)

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                res = _call_with_supported_kwargs(fn, unassign=bool(unassign))
                if isinstance(res, dict):
                    ok = bool(res.get("ok", res.get("status") != "error"))
                    msg = _redact_text(res.get("message") or res.get("status") or "")
                elif isinstance(res, tuple) and len(res) >= 1:
                    ok = bool(res[0])
                    msg = _redact_text(res[1]) if len(res) >= 2 else ""
                else:
                    ok = bool(res)
            except Exception as exc:
                ok = False
                msg = _redact_text(exc)

            def _done() -> None:
                if self._destroyed:
                    return
                self._set_drama3_actions_busy(False)
                if ok:
                    self._drama3_gpu_allocated_hint = False
                    self._drama3_live_status = normalize_drama3_status_dict(
                        {
                            "state": "offline",
                            "configured": True,
                            "online": False,
                            "session_preserved": False,
                            "preserved_session_id": "",
                            "preserved_endpoint": "",
                            "preserved_gpu_type": "",
                            "preserved_vram_gb": 0.0,
                            "preserved_reason": "",
                            "has_live_gpu": False,
                            "message": "GPU 반납 완료",
                        }
                    )
                    self._refresh_drama3_pill()
                    if not self._is_generating and not self._is_batch_running:
                        self._reset_footer_progress_bar(hide=False)
                    self.lbl_progress_status.configure(
                        text="🛑 Drama 3 서버 종료 및 GPU 런타임 반납 요청 완료!",
                        fg="#475569",
                    )
                    if self._progress_status_tooltip is not None:
                        self._progress_status_tooltip.set_text("")
                    if self.lbl_drama3_cli_hint is not None:
                        self.lbl_drama3_cli_hint.configure(
                            text="브라우저 없이 원클릭 연결 · A100 선택 시 40GB 자동 차단",
                            fg="#6D28D9",
                        )
                    if self._drama3_cli_hint_tooltip is not None:
                        self._drama3_cli_hint_tooltip.set_text("")
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 GPU 반납 완료 ({msg or 'unassign=True'})")
                else:
                    if not self._is_generating and not self._is_batch_running:
                        self._reset_footer_progress_bar(hide=True)
                    self.lbl_progress_status.configure(
                        text=f"⚠️ Drama 3 GPU 반납 실패: {msg or '서버 응답 없음'}",
                        fg="#DC2626",
                    )
                    self._log_app(f"[보이스 낭독 스튜디오] Drama 3 GPU 반납 실패: {msg}")

            self._enqueue_ui(_done)

        self._drama3_action_thread = threading.Thread(
            target=_worker,
            name="VoiceReaderStudioDrama3Shutdown",
            daemon=True,
        )
        self._drama3_action_thread.start()
        return True

    def _on_drama3_shutdown_clicked(self) -> None:
        if not self._has_drama3 or self._is_drama3_busy:
            return
        if self._is_drama3_session_preserved():
            p_gpu = _shorten_gpu_label(
                str(self._drama3_live_status.get("preserved_gpu_type") or self._drama3_live_status.get("gpu") or "")
            ) or "Colab"
            prompt = (
                f"현재 보존 중인 Colab Drama 3 {p_gpu} GPU 세션을 종료하고 즉시 반납할까요?\n"
                "(반납 후 다시 사용하려면 새 GPU를 할당받아야 합니다.)"
            )
        else:
            prompt = "현재 연결된 Colab Drama 3 서버를 종료하고 GPU 런타임을 즉시 반납할까요?"
        if not messagebox.askyesno(
            "Drama 3 GPU 반납 확인",
            prompt,
            parent=self,
        ):
            return
        self.shutdown_drama3_async(unassign=True)

    def _refresh_acting_tag_helper_note(self) -> None:
        if self._destroyed:
            return
        is_multi = self.get_script_mode() == "multi"
        is_drama3 = self._get_selected_engine_pref() == "colab_drama3"
        if is_multi and is_drama3:
            note = MULTICHAR_DRAMA3_ACTING_TAG_HELPER_NOTE
        elif is_multi:
            note = MULTICHAR_ACTING_TAG_HELPER_NOTE
        elif is_drama3:
            note = DRAMA3_ACTING_TAG_HELPER_NOTE
        else:
            note = ACTING_TAG_HELPER_NOTE
        try:
            self.lbl_acting_tag_hint.configure(text=note)
        except Exception:
            pass

    def _on_engine_preference_changed(self, _event: Any = None) -> None:
        self._refresh_engine_pill()
        self._refresh_acting_tag_helper_note()
        self._sync_drama3_footer_visibility()
        pref = self._get_selected_engine_pref()
        if pref == "colab_drama3" and self._has_drama3:
            self._set_drama3_bar_visible(True)
            self.probe_drama3_status_async(force_refresh=True)
        elif pref in ("auto", "colab_s2pro") and self._supports_live_colab_probe():
            self.probe_colab_status_async(force_check=True)
        self._update_text_stats()

    def _refresh_engine_pill(self) -> None:
        if self._destroyed:
            return
        pref = self._get_selected_engine_pref()
        text, bg, fg, compact_text, compact_bg, tooltip = format_colab_status_pill_visuals(
            self._colab_live_status,
            engine_pref=pref,
            drama3_status=(self._drama3_live_status if self._has_drama3 else None),
        )
        try:
            self.lbl_engine_pill.configure(text=text, bg=bg, fg=fg)
            if self._engine_pill_tooltip is not None:
                self._engine_pill_tooltip.set_text(tooltip)
            if self.lbl_colab_compact_status is not None:
                if compact_text:
                    self.lbl_colab_compact_status.configure(text=compact_text, bg=compact_bg, fg="#FFFFFF")
                    if not self.lbl_colab_compact_status.winfo_manager():
                        self.lbl_colab_compact_status.pack(side="left", padx=(6, 0))
                    if self._compact_colab_tooltip is not None:
                        self._compact_colab_tooltip.set_text(tooltip)
                else:
                    if self.lbl_colab_compact_status.winfo_manager():
                        self.lbl_colab_compact_status.pack_forget()
            if self.btn_unified_engine_switch is not None:
                st = self._colab_live_status if isinstance(self._colab_live_status, dict) else {}
                uni_getter = getattr(self.app, "get_colab_unified_engine_state", None)
                uni_state: dict[str, Any] = {}
                if callable(uni_getter):
                    try:
                        res_u = uni_getter()
                        if isinstance(res_u, dict):
                            uni_state = res_u
                    except Exception:
                        uni_state = {}
                supports_swap = bool(
                    st.get("supports_engine_hotswap", uni_state.get("supports_engine_hotswap", False))
                )
                is_conn = (st.get("state") == "connected") or bool(uni_state.get("connected", False))
                can_swap = is_conn and supports_swap
                if can_swap:
                    cur_fam = str(
                        st.get("active_model_family") or uni_state.get("active_model_family") or "s2-pro"
                    ).strip().lower()
                    switching_now = self._unified_switch_busy or bool(
                        st.get("switching_engine", uni_state.get("switching_engine", False))
                    )
                    if switching_now:
                        self.btn_unified_engine_switch.configure(
                            text="⏳ 엔진 전환 중...", state="disabled", bg="#FEF3C7", fg="#92400E"
                        )
                    elif cur_fam == "drama-3":
                        self.btn_unified_engine_switch.configure(
                            text="⚡ S2-Pro(LoRA) 전환", state="normal", bg="#DBEAFE", fg="#1D4ED8"
                        )
                    else:
                        self.btn_unified_engine_switch.configure(
                            text="⚡ Drama 3 전환", state="normal", bg="#EDE9FE", fg="#5B21B6"
                        )
                    if not self.btn_unified_engine_switch.winfo_manager():
                        self.btn_unified_engine_switch.pack(side="left", padx=(6, 0))
                else:
                    if self.btn_unified_engine_switch.winfo_manager():
                        self.btn_unified_engine_switch.pack_forget()
        except Exception:
            pass

    def _on_unified_engine_switch_clicked(self) -> None:
        """Toggle `s2-pro` <-> `drama-3` on an active high-VRAM unified Colab session without reconnecting."""
        if self._destroyed or self._unified_switch_busy:
            return
        switch_fn = getattr(self.app, "switch_colab_unified_engine", None)
        if not callable(switch_fn):
            return
        st = self._colab_live_status if isinstance(self._colab_live_status, dict) else {}
        cur_fam = str(st.get("active_model_family") or "s2-pro").strip().lower()
        target_fam = "s2-pro" if cur_fam == "drama-3" else "drama-3"
        self._unified_switch_busy = True
        self._refresh_engine_pill()
        self.status_var.set(f"🔄 단일 세션 GPU 엔진을 {target_fam}로 무재연결 전환하는 중...")

        def _worker() -> None:
            res: dict[str, Any] = {}
            err_txt = ""
            try:
                cur_char_id = str(getattr(self.app, "current_char_id", "") or "")
                res = switch_fn(target_fam, char_id=cur_char_id, reply_lang="ko", wait_ready=True)
            except Exception as exc:
                err_txt = str(exc)

            def _apply() -> None:
                if self._destroyed:
                    return
                self._unified_switch_busy = False
                if err_txt:
                    self.status_var.set(f"⚠️ 단일 세션 엔진 전환 실패: {err_txt[:120]}")
                elif res.get("ok"):
                    now_fam = str(res.get("active_model_family") or target_fam)
                    self.status_var.set(f"✅ 단일 세션 엔진 전환 완료: {now_fam} 활성화됨 (터널 유지)")
                else:
                    detail = str(res.get("detail") or res.get("switch_error") or "전환할 수 없습니다.")
                    self.status_var.set(f"⚠️ {detail[:140]}")
                self.probe_colab_status_async(force_check=True)
                self._refresh_engine_pill()

            self._enqueue_ui(_apply)

        threading.Thread(target=_worker, daemon=True, name="unified-engine-hotswap").start()

    def _default_engine_pill_state(self) -> tuple[str, str, str]:
        if not self._has_any_colab:
            return "🐟 Fish Audio (s3-pro-free)", "#0F766E", "#FFFFFF"
        if self._is_app_colab_enabled():
            return "🟢 Colab 연결됨", "#0F766E", "#FFFFFF"
        return "⚪ Colab 미설정", "#64748B", "#FFFFFF"

    # -----------------------------------------------------------------------
    # Document Loading, Inline Acting Tag Highlighting & Live Text Stats
    # -----------------------------------------------------------------------

    def _highlight_acting_tags(self) -> int:
        """Visually highlight `[...]` acting tags, Drama 3 word tags, and multi-char speaker prefixes."""
        if self._destroyed:
            return 0
        try:
            self.txt_preview.tag_remove("acting_tag", "1.0", tk.END)
            self.txt_preview.tag_remove("drama3_word_tag", "1.0", tk.END)
            self.txt_preview.tag_remove("speaker_prefix", "1.0", tk.END)
            raw = self.txt_preview.get("1.0", "end-1c")
            spans = find_inline_acting_tag_spans(raw)
            for start, end, _tag in spans:
                self.txt_preview.tag_add("acting_tag", f"1.0+{start}c", f"1.0+{end}c")
            for start, end, _wtag in find_drama3_word_tag_wrapper_spans(raw):
                self.txt_preview.tag_add("drama3_word_tag", f"1.0+{start}c", f"1.0+{end}c")
            if self.get_script_mode() == "multi":
                for start, end in find_speaker_prefix_spans(raw):
                    self.txt_preview.tag_add("speaker_prefix", f"1.0+{start}c", f"1.0+{end}c")
            return len(spans)
        except Exception:
            return 0

    def load_file_path(self, path: str | Path) -> bool:
        """Load and extract text from `path` into the preview box cleanly."""
        if self._is_generating or self._is_batch_running or self._is_active_item_running_llm():
            return False
        try:
            clean_text, meta = extract_text_from_file(path)
        except Exception as exc:
            messagebox.showerror("파일 불러오기 오류", _redact_text(exc), parent=self)
            return False

        self._source_filename = str(meta.get("filename") or Path(path).name)
        self._source_path = str(Path(path))
        self._original_text_backup = None
        self._last_adapted_text_ref = ""
        self._clear_verify_state()
        try:
            self.btn_restore_original.configure(state="disabled")
        except Exception:
            pass
        self.txt_preview.configure(state="normal")
        self.txt_preview.delete("1.0", tk.END)
        self.txt_preview.insert("1.0", clean_text)
        self._last_editor_text_snapshot = clean_text.strip()
        active_item = self.get_active_batch_item()
        if (
            active_item is not None
            and not self._loading_batch_item
            and not self._is_item_running_llm(active_item.item_id)
        ):
            active_item.source_path = str(Path(path))
            active_item.source_filename = self._source_filename
            active_item.title = self._source_filename
            active_item.text = clean_text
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
        self._update_text_stats()
        self._sync_control_states()
        self._log_app(
            f"[보이스 낭독 스튜디오] 파일 로드 완료: {self._source_filename} ({meta.get('char_count', 0)}자)"
        )
        return True

    def _on_open_file_clicked(self) -> None:
        if self._is_generating or self._is_batch_running or self._is_active_item_running_llm():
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
        chosen = filedialog.askopenfilename(
            parent=self,
            title="낭독할 문서 파일 선택",
            filetypes=filetypes,
        )
        if chosen:
            self.load_file_path(chosen)

    def _on_clear_text_clicked(self) -> None:
        if self._is_generating or self._is_batch_running or self._is_active_item_running_llm():
            return
        self._source_filename = ""
        self._source_path = ""
        self._original_text_backup = None
        self._last_adapted_text_ref = ""
        self._clear_verify_state()
        try:
            self.btn_restore_original.configure(state="disabled")
        except Exception:
            pass
        self.txt_preview.delete("1.0", tk.END)
        self._last_editor_text_snapshot = ""
        active_item = self.get_active_batch_item()
        if (
            active_item is not None
            and not self._loading_batch_item
            and not self._is_item_running_llm(active_item.item_id)
        ):
            active_item.text = ""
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
        self._update_text_stats()
        self._sync_control_states()

    def _suggest_script_save_initialdir(self) -> str | None:
        if self._last_script_save_dir is not None and self._last_script_save_dir.is_dir():
            return str(self._last_script_save_dir)
        active_item = self.get_active_batch_item()
        for candidate_path in (
            (active_item.source_path if active_item is not None else ""),
            self._source_path,
        ):
            if candidate_path:
                try:
                    p_dir = Path(candidate_path).parent
                    if p_dir.is_dir():
                        return str(p_dir)
                except Exception:
                    pass
        if self._last_batch_output_dir is not None and self._last_batch_output_dir.is_dir():
            return str(self._last_batch_output_dir)
        return None

    def save_current_script_to_file(self, path: str | Path) -> Path:
        """Save the current preview/adapted script to `path` (UTF-8) cleanly."""
        text = self._get_current_text()
        if not text:
            raise ValueError("저장할 대본 텍스트가 비어 있습니다.")
        active_item = self.get_active_batch_item()
        if (
            active_item is not None
            and not self._loading_batch_item
            and not self._is_item_running_llm(active_item.item_id)
        ):
            active_item.text = text
        saved = save_script_text_file(path, text)
        self._last_script_save_dir = saved.parent
        try:
            self.lbl_adapt_status.configure(
                text=f"💾 대본 저장 완료: {saved.name} ({len(text):,}자)",
                fg="#047857",
            )
        except Exception:
            pass
        self._log_app(f"[보이스 낭독 스튜디오] 대본 저장 완료: {saved} ({len(text):,}자)")
        return saved

    def _on_save_script_shortcut(self, _event: Any = None) -> str:
        self._on_save_script_clicked()
        return "break"

    def _on_save_script_clicked(self) -> None:
        if self._is_generating or self._is_batch_running:
            return
        text = self._get_current_text()
        if not text:
            messagebox.showwarning("저장할 대본 없음", "먼저 대본을 입력하거나 각색한 뒤 저장해 주세요.", parent=self)
            return

        active_item = self.get_active_batch_item()
        is_multi = self.get_script_mode() == "multi"
        is_verified = bool(
            (active_item is not None and active_item.is_verified)
            or self._last_verify_result is not None
        )
        is_adapted = bool(
            (active_item is not None and active_item.is_adapted)
            or self._original_text_backup is not None
        )
        src_hint = (
            (active_item.source_filename or active_item.title)
            if active_item is not None
            else self._source_filename
        )
        default_name = build_default_script_filename(
            None if is_multi else self.get_selected_character(),
            src_hint,
            is_adapted=is_adapted,
            is_verified=is_verified,
            multi_cast=self.get_selected_cast() if is_multi else None,
            ext="txt",
        )
        ask_kwargs: dict[str, Any] = {
            "parent": self,
            "title": "각색·교정 대본 저장",
            "defaultextension": ".txt",
            "initialfile": default_name,
            "filetypes": [
                ("텍스트 대본 (*.txt)", "*.txt"),
                ("마크다운 문서 (*.md)", "*.md"),
                ("모든 파일 (*.*)", "*.*"),
            ],
        }
        init_dir = self._suggest_script_save_initialdir()
        if init_dir:
            ask_kwargs["initialdir"] = init_dir
        chosen = filedialog.asksaveasfilename(**ask_kwargs)
        if not chosen:
            return
        try:
            saved = self.save_current_script_to_file(chosen)
        except Exception as exc:
            messagebox.showerror("대본 저장 오류", _redact_text(exc), parent=self)
            return
        messagebox.showinfo(
            "대본 저장 완료",
            f"대본을 저장했습니다.\n\n파일: {saved.name}\n폴더: {saved.parent}",
            parent=self,
        )

    def save_batch_scripts_to_dir(
        self,
        output_dir: str | Path,
        *,
        only_adapted: bool = False,
    ) -> list[Path]:
        """Export all non-empty scripts in the batch queue as numbered UTF-8 `.txt` files."""
        self._save_ui_to_active_batch_item()
        if not self._batch_items:
            raise ValueError("저장할 대기열 대본이 없습니다.")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        reserved: set[str] = set()
        for seq, item in enumerate(self._batch_items, start=1):
            text = str(item.text or "").strip()
            if not text:
                continue
            if only_adapted and not (item.is_adapted or item.is_verified):
                continue
            src_hint = item.source_filename or item.title or f"대본{seq}"
            if item.script_mode == "multi":
                cast_chars = [
                    self._char_id_to_char[cid]
                    for cid in item.cast_ids
                    if cid in self._char_id_to_char
                ]
                base_name = build_default_script_filename(
                    None,
                    src_hint,
                    is_adapted=item.is_adapted,
                    is_verified=item.is_verified,
                    multi_cast=cast_chars,
                    ext="txt",
                )
            else:
                cdata = self._char_id_to_char.get(item.char_id) or self.get_selected_character()
                base_name = build_default_script_filename(
                    cdata,
                    src_hint,
                    is_adapted=item.is_adapted,
                    is_verified=item.is_verified,
                    ext="txt",
                )
            numbered = f"{seq:02d}_{base_name}"
            candidate = out_dir / numbered
            stem = candidate.stem
            suffix = candidate.suffix
            idx_dup = 2
            while str(candidate.resolve()).lower() in reserved or candidate.exists():
                candidate = out_dir / f"{stem}_{idx_dup}{suffix}"
                idx_dup += 1
            reserved.add(str(candidate.resolve()).lower())
            saved_paths.append(save_script_text_file(candidate, text))

        if not saved_paths:
            raise ValueError("저장할 내용이 있는 대기열 대본이 없습니다.")
        self._last_script_save_dir = out_dir
        try:
            self.lbl_batch_progress.configure(
                text=f"💾 대기열 대본 {len(saved_paths)}개 저장 완료 → {out_dir}",
                fg="#047857",
            )
        except Exception:
            pass
        self._log_app(f"[보이스 낭독 스튜디오] 대기열 대본 {len(saved_paths)}개 일괄 저장 완료: {out_dir}")
        return saved_paths

    def _on_batch_save_scripts_clicked(self) -> None:
        if self._is_generating or self._is_batch_running:
            return
        self._save_ui_to_active_batch_item()
        if not self._batch_items:
            messagebox.showwarning("대기열 비어 있음", "먼저 대기열에 대본을 추가해 주세요.", parent=self)
            return
        ask_kwargs: dict[str, Any] = {
            "parent": self,
            "title": "대기열 대본을 일괄 저장할 폴더 선택",
        }
        init_dir = self._suggest_script_save_initialdir()
        if init_dir:
            ask_kwargs["initialdir"] = init_dir
        chosen_dir = filedialog.askdirectory(**ask_kwargs)
        if not chosen_dir:
            return
        try:
            saved_paths = self.save_batch_scripts_to_dir(chosen_dir)
        except Exception as exc:
            messagebox.showerror("대본 일괄 저장 오류", _redact_text(exc), parent=self)
            return
        preview_names = "\n".join(f"• {p.name}" for p in saved_paths[:6])
        if len(saved_paths) > 6:
            preview_names += f"\n… 외 {len(saved_paths) - 6}개"
        messagebox.showinfo(
            "대본 일괄 저장 완료",
            f"대기열 대본 {len(saved_paths)}개를 UTF-8 텍스트로 저장했습니다.\n\n"
            f"폴더: {chosen_dir}\n\n{preview_names}",
            parent=self,
        )

    def _schedule_stats_refresh(self, _event: Any = None) -> None:
        if self._destroyed:
            return
        if self._stats_after_id is not None:
            try:
                self.after_cancel(self._stats_after_id)
            except Exception:
                pass
            self._stats_after_id = None
        try:
            self._stats_after_id = self.after(140, self._update_text_stats)
        except Exception:
            self._stats_after_id = None

    def _get_current_text(self) -> str:
        try:
            return self.txt_preview.get("1.0", "end-1c").strip()
        except Exception:
            return ""

    @staticmethod
    def _estimate_text_overlap_ratio(text_a: str, text_b: str) -> float:
        """Shift-invariant character-trigram Jaccard overlap in `[0.0, 1.0]` for detecting full document replacement."""
        a = re.sub(r"\s+", "", str(text_a or ""))
        b = re.sub(r"\s+", "", str(text_b or ""))
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        if len(a) < 4 or len(b) < 4:
            sa, sb = set(a), set(b)
        else:
            # Bound very long docs via head+middle+tail slices WITHOUT index striding so 1-char edits never shift phase
            if len(a) > 6000:
                mid_a = max(0, (len(a) - 1500) // 2)
                a = f"{a[:2500]}\u0000{a[mid_a : mid_a + 1500]}\u0000{a[-2000:]}"
            if len(b) > 6000:
                mid_b = max(0, (len(b) - 1500) // 2)
                b = f"{b[:2500]}\u0000{b[mid_b : mid_b + 1500]}\u0000{b[-2000:]}"
            sa = {a[i : i + 3] for i in range(len(a) - 2) if "\u0000" not in a[i : i + 3]}
            sb = {b[i : i + 3] for i in range(len(b) - 2) if "\u0000" not in b[i : i + 3]}
        union_n = len(sa | sb)
        return (len(sa & sb) / float(union_n)) if union_n > 0 else 0.0

    def _reconcile_editor_text_change(self, text: str, active_item: BatchScriptItem | None) -> bool:
        """Detect manual editor changes, invalidate stale verification state, and clear stale backup on unrelated doc replacement."""
        prev_snap = str(getattr(self, "_last_editor_text_snapshot", "") or "")
        if text == prev_snap:
            return False
        self._last_editor_text_snapshot = text
        # Detect full cross-document replacement (e.g. Ctrl+A + Ctrl+V pasting Doc B over Doc A)
        adapted_ref = str(getattr(self, "_last_adapted_text_ref", "") or "")
        replaced_unrelated = False
        if self._original_text_backup is not None:
            if not text:
                replaced_unrelated = True
            elif adapted_ref and len(adapted_ref) >= 30:
                if len(text) >= 30:
                    replaced_unrelated = self._estimate_text_overlap_ratio(text, adapted_ref) < 0.30
                else:
                    replaced_unrelated = (
                        (text.strip() not in adapted_ref)
                        and (self._estimate_text_overlap_ratio(text, adapted_ref) < 0.30)
                    )
        if replaced_unrelated:
            self._original_text_backup = None
            self._last_adapted_text_ref = ""
            try:
                self.btn_restore_original.configure(state="disabled")
            except Exception:
                pass
        # Manual edits invalidate stale verification status/report
        if active_item is not None:
            active_item.revision += 1
            if replaced_unrelated:
                active_item.original_text_backup = None
                active_item.is_adapted = False
                active_item.paused_checkpoint_save_path = ""
                self._paused_checkpoint_save_path = None
                self._paused_checkpoint_info = None
                if active_item.status in ("adapted", "verified", "done", "error", "cancelled"):
                    active_item.status = "pending"
                    active_item.status_detail = ""
                    active_item.output_path = ""
            if active_item.is_verified:
                active_item.is_verified = False
                active_item.pre_verify_text_backup = None
                active_item.last_verify_summary = ""
                self._batch_verify_results.pop(active_item.item_id, None)
                if active_item.status == "verified":
                    active_item.status = "adapted" if active_item.is_adapted else "pending"
                    active_item.status_detail = "각색 완료" if active_item.is_adapted else ""
                self._clear_verify_state()
        else:
            if self._last_verify_result is not None or self._pre_verify_text_backup is not None:
                self._clear_verify_state()
        return True

    def _update_text_stats(self) -> None:
        self._stats_after_id = None
        if self._destroyed:
            return
        tag_count = self._highlight_acting_tags()
        text = self._get_current_text()
        if not self._loading_batch_item and not self._is_batch_running:
            active_item = self.get_active_batch_item()
            is_active_running = self._is_item_running_llm(
                active_item.item_id if active_item is not None else None
            )
            if not is_active_running:
                user_edited = self._reconcile_editor_text_change(text, active_item)
                if active_item is not None:
                    active_item.text = text
                    active_item.original_text_backup = self._original_text_backup
                    if user_edited:
                        self._refresh_batch_tree_row(active_item)
                    self._refresh_batch_summary_and_banner()
        is_multi = self.get_script_mode() == "multi"
        if is_multi:
            parsed = self._refresh_speaker_mapping_panel()
        else:
            parsed = None

        if not text:
            self.lbl_text_stats.configure(
                text="텍스트 없음 · 파일을 불러오거나 아래에 직접 붙여넣어 주세요."
            )
            self._refresh_resume_state()
            return

        engine_pref = self._get_selected_engine_pref()
        prefix = f"📄 {self._source_filename} · " if self._source_filename else "✏️ 직접 입력 · "
        tag_part = f" (연기태그 {tag_count}개)" if tag_count > 0 else ""

        if is_multi and parsed is not None:
            turns = list(getattr(parsed, "turns", []) or [])
            speakers = list(getattr(parsed, "speakers", []) or [])
            spoken_chars = sum(_spoken_length(str(getattr(t, "text", "") or "")) for t in turns)
            turn_pairs = [(str(getattr(t, "text", "") or ""), bool(getattr(t, "paragraph_break_before", False))) for t in turns]
            est_sec = estimate_reading_duration_sec(
                turn_pairs,
                speed=float(self.speed_var.get()),
                sentence_pause_sec=DEFAULT_DIALOGUE_TURN_PAUSE_SEC,
                paragraph_pause_sec=DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC,
            )
            self.lbl_text_stats.configure(
                text=(
                    f"{prefix}{spoken_chars:,}자{tag_part} · "
                    f"화자 {len(speakers)}명 · 대사 {len(turns)}턴 · 예상 길이 약 {format_duration_korean(est_sec)}"
                )
            )
            self._refresh_resume_state()
            return

        spoken_chars = _spoken_length(text)
        max_c, min_c = get_chunking_limits_for_engine(engine_pref)
        chunks = split_text_for_voice_reading(text, max_chars=max_c, min_chars=min_c)
        est_sec = estimate_reading_duration_sec(
            chunks,
            speed=float(self.speed_var.get()),
            sentence_pause_sec=float(self.sentence_pause_var.get()),
            paragraph_pause_sec=float(self.paragraph_pause_var.get()),
        )
        self.lbl_text_stats.configure(
            text=(
                f"{prefix}{spoken_chars:,}자{tag_part} · "
                f"분할 {len(chunks)}문장 · 예상 길이 약 {format_duration_korean(est_sec)}"
            )
        )
        self._refresh_resume_state()

    # -----------------------------------------------------------------------
    # AI Character Script Adaptation Workflow (Gemini + H-8 Queue)
    # -----------------------------------------------------------------------

    def _sync_control_states(self) -> None:
        audio_busy = self._is_generating or self._is_batch_running
        llm_busy = self._is_adapting or self._is_verifying
        any_busy = audio_busy or llm_busy
        active_locked = audio_busy or self._is_active_item_running_llm()

        state_audio = "disabled" if audio_busy else "normal"
        state_any = "disabled" if any_busy else "normal"
        state_active = "disabled" if active_locked else "normal"
        state_active_combo = "disabled" if active_locked else "readonly"
        state_engine_combo = "disabled" if audio_busy else "readonly"

        has_batch_items = len(self._batch_items) > 0
        has_active_item = self.get_active_batch_item() is not None
        has_failed_items = any(it.status in ("error", "cancelled") for it in self._batch_items)
        try:
            self.btn_generate.configure(state=state_any)
            self.btn_reset_checkpoint.configure(state=state_any)
            self.btn_open_file.configure(state=state_active)
            self.btn_save_script.configure(state=state_audio)
            self.btn_clear_text.configure(state=state_active)
            self.rb_mode_single.configure(state=state_active)
            self.rb_mode_multi.configure(state=state_active)
            self.ent_char_search.configure(state=state_active)
            self.cmb_character.configure(state=state_active_combo)
            if hasattr(self, "btn_single_char_traits"):
                self.btn_single_char_traits.configure(state=state_active)
            if hasattr(self, "btn_edit_studio_traits"):
                self.btn_edit_studio_traits.configure(state=state_active)
            if hasattr(self, "chk_apply_trait_weights"):
                self.chk_apply_trait_weights.configure(state=state_active)
            self.ent_multi_cast_search.configure(state=state_active)
            self.cmb_multi_cast_pick.configure(state=state_active_combo)
            self.btn_add_cast_member.configure(state=state_active)
            for cmb in self._speaker_map_combos.values():
                try:
                    cmb.configure(state=state_active_combo)
                except Exception:
                    pass
            self.cmb_language.configure(state=state_active_combo)
            self.cmb_style.configure(state=state_active_combo)
            self.cmb_engine.configure(state=state_engine_combo)
            self.cmb_gemini_model.configure(state=state_active_combo)
            self.cmb_thinking_level.configure(state=state_active_combo)
            self.cmb_persona_variant.configure(state=state_active_combo)
            self.cmb_info_retention.configure(state=state_active_combo)
            self.cmb_dialogue_style.configure(state=state_active_combo)
            if hasattr(self, "cmb_explanation_depth"):
                self.cmb_explanation_depth.configure(state=state_active_combo)
            self.ent_custom_instruction.configure(state=state_active)
            # Adapt & Verify remain enabled during llm_busy so users can schedule follow-up tasks!
            self.btn_adapt_script.configure(state=state_audio)
            self.btn_verify_script.configure(state=state_audio)
            self._update_adapt_verify_button_labels()
            self.btn_cancel_adapt.configure(
                state=("normal" if llm_busy else "disabled")
            )
            has_backup = self._original_text_backup is not None
            self.btn_restore_original.configure(state=("normal" if (not active_locked and has_backup) else "disabled"))
            has_verify_undo = self._pre_verify_text_backup is not None
            self.btn_undo_verify.configure(state=("normal" if (not active_locked and has_verify_undo) else "disabled"))
            self.btn_show_verify_report.configure(
                state=("normal" if (not audio_busy and self._last_verify_result is not None) else "disabled")
            )
            self.rb_wav.configure(state=state_audio)
            self.rb_mp3.configure(state=state_audio)
            self.txt_preview.configure(state=state_active)
            self.btn_cancel.configure(state=("normal" if audio_busy else "disabled"))
            has_out = (self._last_output_path is not None) and self._last_output_path.is_file()
            has_folder = has_out or (self._last_batch_output_dir is not None and self._last_batch_output_dir.is_dir())
            self.btn_preview.configure(state=("disabled" if audio_busy or not has_out else "normal"))
            self.btn_open_folder.configure(state=("disabled" if audio_busy or not has_folder else "normal"))
            # Batch queue controls: adding/reordering/browsing stay unlocked during single adapt/verify!
            self.btn_batch_add_files.configure(state=state_audio)
            self.btn_batch_add_current.configure(state=state_audio)
            self.btn_batch_add_blank.configure(state=state_audio)
            move_btn_state = "normal" if (not audio_busy and has_active_item) else "disabled"
            item_edit_btn_state = "normal" if (not active_locked and has_active_item) else "disabled"
            batch_run_btn_state = "normal" if (not any_busy and has_batch_items) else "disabled"
            batch_save_btn_state = "normal" if (not audio_busy and has_batch_items) else "disabled"
            self.btn_batch_move_up.configure(state=move_btn_state)
            self.btn_batch_move_down.configure(state=move_btn_state)
            self.btn_batch_reset_status.configure(state=item_edit_btn_state)
            self.btn_batch_remove.configure(state=item_edit_btn_state)
            self.btn_batch_clear.configure(state=batch_run_btn_state)
            self.chk_batch_item_adapt.configure(state=item_edit_btn_state)
            self.btn_batch_reset_adapted.configure(state=item_edit_btn_state)
            self.btn_batch_adapt_all.configure(state=batch_run_btn_state)
            self.btn_batch_verify_all.configure(state=batch_run_btn_state)
            self.btn_batch_save_scripts.configure(state=batch_save_btn_state)
            self.btn_batch_synth_all.configure(state=batch_run_btn_state)
            self.rb_batch_auto_adapt_verify.configure(state=state_audio)
            self.rb_batch_auto_full.configure(state=state_audio)
            self.btn_batch_run_all.configure(state=batch_run_btn_state)
            self.btn_batch_retry_failed.configure(
                state=("normal" if (not any_busy and has_failed_items) else "disabled")
            )
            self.btn_batch_stop.configure(state=("normal" if self._is_batch_running else "disabled"))
            if self._has_drama3:
                d3_state = (
                    "disabled"
                    if (
                        self._is_generating
                        or self._is_batch_running
                        or self._is_drama3_busy
                        or self._is_drama3_auto_connecting
                    )
                    else "normal"
                )
                for btn in (
                    self.btn_drama3_notebook,
                    self.btn_drama3_paste,
                    self.btn_drama3_drive,
                    self.btn_drama3_shutdown,
                ):
                    if btn is not None:
                        btn.configure(state=d3_state)
                self._refresh_drama3_auto_connect_button()
                self._refresh_drama3_shutdown_button_style()
        except Exception:
            pass

    def _set_controls_generating(self, generating: bool) -> None:
        self._is_generating = generating
        self._sync_control_states()

    def _set_controls_adapting(self, adapting: bool) -> None:
        self._is_adapting = adapting
        self._sync_control_states()

    def _set_controls_verifying(self, verifying: bool) -> None:
        self._is_verifying = verifying
        self._sync_control_states()

    def _clear_verify_state(self) -> None:
        self._pre_verify_text_backup = None
        self._last_verify_result = None
        self._refresh_verify_result_bar()

    def _refresh_verify_result_bar(self, summary_override: str = "") -> None:
        if self._destroyed:
            return
        res = self._last_verify_result
        summary_txt = str(summary_override or (getattr(res, "summary", "") if res is not None else "") or "").strip()
        show = bool(summary_txt or self._pre_verify_text_backup is not None)
        try:
            if show:
                self.lbl_verify_result_summary.configure(
                    text=(summary_txt or "🔍 대본 검증·교정이 적용되었습니다.")
                )
                if not self._verify_result_bar.winfo_manager():
                    self._verify_result_bar.pack(side="top", fill="x", pady=(5, 0))
                if res is not None:
                    if not self.btn_show_verify_report.winfo_manager():
                        self.btn_show_verify_report.pack(side="right")
                else:
                    if self.btn_show_verify_report.winfo_manager():
                        self.btn_show_verify_report.pack_forget()
                if self._pre_verify_text_backup is not None:
                    if not self.btn_undo_verify.winfo_manager():
                        self.btn_undo_verify.pack(side="right", padx=(5, 0))
                else:
                    if self.btn_undo_verify.winfo_manager():
                        self.btn_undo_verify.pack_forget()
            else:
                if self._verify_result_bar.winfo_manager():
                    self._verify_result_bar.pack_forget()
        except Exception:
            pass

    def _set_controls_batch_running(self, running: bool, mode: str = "") -> None:
        self._is_batch_running = running
        self._batch_mode = mode if running else ""
        if running and mode:
            self._last_batch_run_mode = mode
        self._sync_control_states()
        if hasattr(self, "_refresh_batch_summary_and_banner"):
            self._refresh_batch_summary_and_banner()


    # -----------------------------------------------------------------------
    # Close & Destroy Cleanup
    # -----------------------------------------------------------------------

    def _on_escape_key(self, _event: Any = None) -> None:
        if (
            not self._is_generating
            and not self._is_adapting
            and not self._is_verifying
            and not self._is_batch_running
            and not self._is_drama3_auto_connecting
        ):
            self._on_close_requested()

    def _on_close_requested(self) -> None:
        if self._is_drama3_auto_connecting and not self._drama3_connect_owned_by_app:
            if not messagebox.askyesno(
                "Drama 3 자동 연결 취소 확인",
                "현재 Colab Drama 3 자동 연결을 진행 중입니다.\n창을 닫고 연결을 취소(할당된 GPU 즉시 반납)할까요?",
                parent=self,
            ):
                return
        elif self._is_batch_running:
            if not messagebox.askyesno(
                "일괄 작업 중지 확인",
                "현재 다중 대본 일괄 작업을 진행 중입니다.\n창을 닫고 작업을 중지할까요?",
                parent=self,
            ):
                return
        elif self._is_generating:
            if not messagebox.askyesno(
                "녹음 생성 중지 확인",
                "현재 음성 파일을 생성 중입니다.\n창을 닫고 생성을 중지할까요?",
                parent=self,
            ):
                return
        elif self._is_adapting:
            q_note = f"\n(예약된 후속 작업 {len(self._pending_llm_tasks)}건도 함께 취소됩니다.)" if self._pending_llm_tasks else ""
            if not messagebox.askyesno(
                "대본 각색 중지 확인",
                f"현재 Gemini로 캐릭터 대본을 각색 중입니다.{q_note}\n창을 닫고 각색을 중지할까요?",
                parent=self,
            ):
                return
        elif self._is_verifying:
            q_note = f"\n(예약된 후속 작업 {len(self._pending_llm_tasks)}건도 함께 취소됩니다.)" if self._pending_llm_tasks else ""
            if not messagebox.askyesno(
                "대본 검증 중지 확인",
                f"현재 Gemini로 대본 오류를 검증·교정 중입니다.{q_note}\n창을 닫고 검증을 중지할까요?",
                parent=self,
            ):
                return
        self.destroy()

    def destroy(self) -> None:
        self._destroyed = True
        self._pending_llm_tasks.clear()
        self._active_llm_task = None
        self._running_llm_items.clear()
        self._cancel_event.set()
        self._adapt_cancel_event.set()
        self._preview_stop_event.set()
        # H4 fix: Only cancel local Studio-owned connect; app-owned background Drama 3 connect keeps running!
        unreg_bg_fn = getattr(self.app, "unregister_drama3_connect_listener", None)
        if callable(unreg_bg_fn):
            try:
                unreg_bg_fn(self._on_app_drama3_bg_event)
            except Exception:
                pass
        if not self._drama3_connect_owned_by_app:
            self._drama3_connect_cancel_event.set()

        if self._engine_pill_tooltip is not None:
            self._engine_pill_tooltip.hide()
        if self._compact_colab_tooltip is not None:
            self._compact_colab_tooltip.hide()
        if self._drama3_pill_tooltip is not None:
            self._drama3_pill_tooltip.hide()
        if self._drama3_gpu_tooltip is not None:
            self._drama3_gpu_tooltip.hide()
        if self._drama3_cli_hint_tooltip is not None:
            self._drama3_cli_hint_tooltip.hide()
        if self._progress_status_tooltip is not None:
            self._progress_status_tooltip.hide()
        if self._explanation_depth_tooltip is not None:
            self._explanation_depth_tooltip.hide()
        if self._custom_instruction_tooltip is not None:
            self._custom_instruction_tooltip.hide()
        if self._verify_btn_tooltip is not None:
            self._verify_btn_tooltip.hide()
        if self._batch_run_all_tooltip is not None:
            self._batch_run_all_tooltip.hide()
        if getattr(self, "_unified_switch_tooltip", None) is not None:
            self._unified_switch_tooltip.hide()

        detach_tk_var_traces(self)

        if self._ui_pump_after_id is not None:
            try:
                self.after_cancel(self._ui_pump_after_id)
            except Exception:
                pass
            self._ui_pump_after_id = None

        if self._stats_after_id is not None:
            try:
                self.after_cancel(self._stats_after_id)
            except Exception:
                pass
            self._stats_after_id = None

        try:
            if getattr(self.app, "_voice_reader_studio_dlg", None) is self:
                self.app._voice_reader_studio_dlg = None
        except Exception:
            pass

        try:
            super().destroy()
        except Exception:
            pass
        detach_tk_var_traces(self, collect_on_main_thread=True)


def open_voice_reader_studio_dialog(app: Any) -> VoiceReaderStudioDialog:
    """
    Open the Voice Reader Studio dialog or raise the existing live instance
    cached on `app._voice_reader_studio_dlg`.
    """
    existing = getattr(app, "_voice_reader_studio_dlg", None)
    if existing is not None and not getattr(existing, "_destroyed", False):
        try:
            if existing.winfo_exists():
                existing.deiconify()
                existing.lift()
                try:
                    existing.focus_force()
                except Exception:
                    pass
                try:
                    existing._refresh_engine_pill()
                    if existing._supports_live_colab_probe():
                        existing.probe_colab_status_async(force_check=True)
                    if existing._has_drama3:
                        existing._refresh_drama3_pill()
                        if existing._is_drama3_session_preserved():
                            existing._set_drama3_bar_visible(True)
                            existing._apply_drama3_preserved_gpu_hint()
                        elif existing._drama3_bar_visible:
                            existing.probe_drama3_status_async(force_refresh=True)
                except Exception:
                    pass
                return existing
        except Exception:
            pass

    dlg = VoiceReaderStudioDialog(app)
    try:
        app._voice_reader_studio_dlg = dlg
    except Exception:
        pass
    try:
        dlg.lift()
    except Exception:
        pass
    return dlg


__all__ = [
    "ACTING_TAG_HELPER_NOTE",
    "ADAPTATION_INTENSITY_CHOICES",
    "BATCH_AUTO_MODE_CHOICES",
    "BATCH_STATUS_LABELS",
    "BatchScriptItem",
    "CUSTOM_INSTRUCTION_OX_NATURAL_PRESET",
    "CUSTOM_INSTRUCTION_PLACEHOLDER",
    "CUSTOM_INSTRUCTION_PRESETS",
    "DEFAULT_BATCH_AUTO_MODE",
    "DEFAULT_DIALOGUE_STYLE",
    "DEFAULT_EXPLANATION_DEPTH",
    "DEFAULT_INFO_RETENTION",
    "DIALOGUE_STYLE_CHOICES",
    "EXPLANATION_DEPTH_CHOICES",
    "INFO_RETENTION_CHOICES",
    "VALID_EXPLANATION_DEPTHS",
    "CHECKPOINT_MANIFEST_FILENAME",
    "CHECKPOINT_SCHEMA_VERSION",
    "ColabConnectionAbortedError",
    "DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC",
    "DEFAULT_DIALOGUE_SAME_SPEAKER_PAUSE_SEC",
    "DEFAULT_DIALOGUE_TURN_PAUSE_SEC",
    "DEFAULT_DIALOGUE_TURN_SWITCH_PAUSE_SEC",
    "DEFAULT_FADE_MS",
    "DEFAULT_GEMINI_MODEL_CHOICES",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_RECONNECT_ATTEMPTS",
    "DEFAULT_MAX_SEGMENT_RECONNECT_CYCLES",
    "DEFAULT_MAX_TOTAL_RECONNECTS",
    "DEFAULT_MIN_CHARS",
    "DEFAULT_PARAGRAPH_PAUSE_SEC",
    "DEFAULT_RECONNECT_BACKOFF_SEC",
    "DEFAULT_RECONNECT_TIMEOUT_SEC",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SENTENCE_PAUSE_SEC",
    "DEFAULT_TARGET_RMS",
    "DRAMA3_ACTING_TAG_HELPER_NOTE",
    "DRAMA3_ENGINE_CHOICE",
    "DRAMA3_MAX_CHARS",
    "DRAMA3_MIN_CHARS",
    "DRAMA3_NATIVE_MAX_SCENE_CHARS",
    "DRAMA3_NATIVE_MAX_TURNS_PER_SCENE",
    "ENGINE_PREFERENCE_CHOICES",
    "MAX_DOCUMENT_BYTES",
    "MAX_DOCX_XML_BYTES",
    "MULTICHAR_ACTING_TAG_HELPER_NOTE",
    "MULTICHAR_DRAMA3_ACTING_TAG_HELPER_NOTE",
    "PERSONA_VARIANT_CHOICES",
    "SCRIPT_MODE_CHOICES",
    "SUPPORTED_EXTENSIONS",
    "SynthesisCancelledError",
    "THINKING_LEVEL_CHOICES",
    "VoiceReaderCheckpointStore",
    "VoiceReaderStudioDialog",
    "build_default_output_filename",
    "build_default_script_filename",
    "build_multicharacter_default_output_filename",
    "build_multicharacter_turn_chunks",
    "clear_reading_checkpoint",
    "compute_cast_signature",
    "compute_reading_job_fingerprint",
    "estimate_reading_duration_sec",
    "extract_text_from_file",
    "find_drama3_word_tag_spans",
    "find_drama3_word_tag_wrapper_spans",
    "find_ffmpeg_executable",
    "find_inline_acting_tag_spans",
    "find_speaker_prefix_spans",
    "format_batch_item_adapt_summary",
    "format_batch_item_character_summary",
    "format_batch_item_status_label",
    "format_colab_error_reason_korean",
    "format_colab_status_pill_visuals",
    "format_drama3_status_pill_visuals",
    "format_duration_korean",
    "get_chunking_limits_for_engine",
    "get_engine_preference_choices",
    "get_voice_reader_checkpoint_dir",
    "inspect_reading_checkpoint",
    "is_colab_timeout_error",
    "is_fatal_colab_connection_error",
    "is_reconnectable_colab_error",
    "measure_active_speech_rms",
    "normalize_batch_auto_mode",
    "normalize_chunk_pcm",
    "normalize_colab_status_dict",
    "normalize_drama3_status_dict",
    "normalize_explanation_depth",
    "open_voice_reader_studio_dialog",
    "parse_multicharacter_script_safe",
    "resample_if_needed",
    "resolve_batch_output_path",
    "save_script_text_file",
    "soft_limit_pcm_f32",
    "split_multicharacter_scenes_safe",
    "split_text_for_voice_reading",
    "strip_inline_acting_tags",
    "synthesize_document_to_audio",
    "write_audio_file",
]
