r"""
Blue Archive Story Japanese Full-Dubbing Controller & MomoTalk Control Dialog
-----------------------------------------------------------------------------
Orchestrates:
  - ScenarioDatabase (global + japan authentic original SQLite index)
  - FuriganaEngine (Sudachi + SchaleDB student readings + official ruby tags)
  - SpeakerVoiceResolver (saved Fish JP links first -> Steam .molru Zero-Shot -> skip mobs)
  - StoryVoicePipeline (s3-pro-free hybrid synthesis + smart lookahead prefetch + 429 backoff)
  - StoryScreenSyncWorker (automatic BlueArchive.exe tracking + persistent WinRT OCR)
  - StoryRubyOverlay (translucent click-through Japanese Ruby HUD excluded from capture)

Persists user preferences under:
  %LOCALAPPDATA%\VoiceCompanionData\story_dub_config.json
"""

from __future__ import annotations

import inspect
import json
import os
import queue
import re
import threading
import tkinter as tk
from dataclasses import asdict, dataclass
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable

from src.story_dub.furigana_engine import FuriganaEngine, RubySegment
from src.story_dub.gemini_translator import (
    KR_SOURCE_GEMINI_FAITHFUL,
    KR_SOURCE_GEMINI_LITERAL,
    KR_SOURCE_LABELS,
    KR_SOURCE_OFFICIAL,
    STORY_GEMINI_MODEL_CHOICES,
    STORY_GEMINI_MODEL_FOLLOW_APP,
    STORY_GEMINI_THINKING_CHOICES,
    StoryGeminiTranslator,
    VALID_KR_SOURCES,
    VALID_STORY_GEMINI_MODELS,
    VALID_STORY_GEMINI_THINKING_LEVELS,
    get_story_gemini_model_choices,
    is_gemini_kr_source,
    is_safe_story_gemini_model_code,
    resolve_story_gemini_model_and_thinking,
)
from src.story_dub.ruby_overlay import (
    DISPLAY_MODE_JP_BELOW_NATIVE,
    DISPLAY_MODE_JP_RUBY,
    DISPLAY_MODE_JP_RUBY_KO,
    DISPLAY_MODE_KO_ONLY,
    OverlayContent,
    StoryRubyOverlay,
    VALID_DISPLAY_MODES,
)
from src.story_dub.scenario_db import (
    MatchResult,
    SCOPE_ALL,
    SCOPE_FAVOR,
    SCOPE_FAVOR_AND_MAIN,
    ScenarioDatabase,
    ScenarioLine,
    refresh_gamedata_from_github,
)
from src.story_dub.screen_sync import GameRect, StoryScreenSyncWorker
from src.story_dub.speaker_resolver import SpeakerVoiceResolver
from src.story_dub.voice_pipeline import DEFAULT_STORY_MODEL_HEADER, StoryVoicePipeline
from src.utils.app_paths import get_app_root, get_user_data_dir
from src.utils.ui_scroll import ScrollableFrame, fit_window_to_screen

_OUT_DEV_IDX_RE = re.compile(r"^\s*\[(\d+)\]")
_KR_RUBY_TAG_RE = re.compile(r"\[ruby=[^\]]+?\](.*?)\[/ruby\]", re.DOTALL | re.IGNORECASE)
_KR_LOG_TAG_RE = re.compile(r"\[/?log(?:=[^\]]*)?\]", re.IGNORECASE)


def _clean_kr_for_overlay(text: str) -> str:
    """Strip any stray game markup (`[ruby=.]...[/ruby]`, `[log=...]`) before displaying KR subtitles."""
    s = str(text or "")
    if not s:
        return ""
    if "[" in s:
        s = _KR_RUBY_TAG_RE.sub(r"\1", s)
        s = _KR_LOG_TAG_RE.sub("", s)
    return s.strip()

def extract_story_context_lines(
    episode_lines: list[ScenarioLine],
    target: ScenarioLine,
    max_context: int = 4,
) -> list[ScenarioLine]:
    """Return up to `max_context` branch-compatible story lines immediately preceding `target`."""
    if not episode_lines or max_context <= 0:
        return []
    target_sg = int(getattr(target, "selection_group", 0) or 0)
    out: list[ScenarioLine] = []
    for ln in episode_lines:
        if ln.line_idx >= target.line_idx:
            break
        if ln.kind not in ("dialogue", "narration", "selection", "memorial"):
            continue
        ln_sg = int(getattr(ln, "selection_group", 0) or 0)
        if ln_sg not in (0, target_sg):
            continue
        out.append(ln)
    return out[-max_context:]


_SCOPE_LABELS: tuple[tuple[str, str], ...] = (
    (SCOPE_FAVOR, "인연스토리 전용 (추천 · 정확도 최우선)"),
    (SCOPE_FAVOR_AND_MAIN, "인연스토리 + 메인스토리 확장"),
    (SCOPE_ALL, "전체 스토리 (인연 · 메인 · 이벤트/그룹)"),
)

_DISPLAY_MODE_LABELS: tuple[tuple[str, str], ...] = (
    (DISPLAY_MODE_JP_RUBY_KO, "🇯🇵+🇰🇷 요미가나 + 일본어 + 한국어 번역 (추천)"),
    (DISPLAY_MODE_JP_RUBY, "🇯🇵 요미가나 + 일본어 원문만"),
    (DISPLAY_MODE_JP_BELOW_NATIVE, "🇯🇵 투명 자막 (배경 없음 · 게임 한국어 아래 일본어+요미가나 · 번역 OFF)"),
    (DISPLAY_MODE_KO_ONLY, "🇰🇷 한국어만 보기 (오버레이 숨김 · 일본어 음성만)"),
)


@dataclass
class StoryDubConfig:
    scope: str = SCOPE_FAVOR
    display_mode: str = DISPLAY_MODE_JP_RUBY_KO
    kr_source: str = KR_SOURCE_GEMINI_FAITHFUL
    gemini_model: str = STORY_GEMINI_MODEL_FOLLOW_APP
    gemini_thinking_level: str = "low"
    emotion_directing: bool = True
    font_size: int = 22
    alpha: float = 0.97
    click_through: bool = True
    offset_x: float = 0.0
    offset_y: float = 0.0
    volume: float = 1.00
    username_jp: str = "先生"

    @classmethod
    def config_path(cls) -> Path:
        d = get_user_data_dir()
        d.mkdir(parents=True, exist_ok=True)
        return d / "story_dub_config.json"

    @classmethod
    def load(cls) -> "StoryDubConfig":
        p = cls.config_path()
        cfg = cls()
        if not p.is_file():
            return cfg
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("scope") in (SCOPE_FAVOR, SCOPE_FAVOR_AND_MAIN, SCOPE_ALL):
                    cfg.scope = str(raw["scope"])
                if raw.get("display_mode") in VALID_DISPLAY_MODES:
                    cfg.display_mode = str(raw["display_mode"])
                if raw.get("kr_source") in VALID_KR_SOURCES:
                    cfg.kr_source = str(raw["kr_source"])
                raw_gm = str(raw.get("gemini_model") or "").strip()
                if raw_gm and (raw_gm in VALID_STORY_GEMINI_MODELS or is_safe_story_gemini_model_code(raw_gm)):
                    cfg.gemini_model = raw_gm
                if raw.get("gemini_thinking_level") in VALID_STORY_GEMINI_THINKING_LEVELS:
                    cfg.gemini_thinking_level = str(raw["gemini_thinking_level"])
                elif raw.get("gemini_thinking_level") == "xhigh":
                    cfg.gemini_thinking_level = "high"
                if "emotion_directing" in raw:
                    cfg.emotion_directing = bool(raw["emotion_directing"])
                if "font_size" in raw:
                    cfg.font_size = max(13, min(32, int(raw["font_size"])))
                if "alpha" in raw:
                    cfg.alpha = max(0.50, min(1.0, float(raw["alpha"])))
                if "click_through" in raw:
                    cfg.click_through = bool(raw["click_through"])
                if "offset_x" in raw:
                    cfg.offset_x = max(-0.25, min(0.25, float(raw["offset_x"])))
                if "offset_y" in raw:
                    cfg.offset_y = max(-0.45, min(0.15, float(raw["offset_y"])))
                if "volume" in raw:
                    cfg.volume = max(0.0, min(2.0, float(raw["volume"])))
                if "username_jp" in raw and str(raw["username_jp"] or "").strip():
                    cfg.username_jp = str(raw["username_jp"]).strip()[:24]
        except Exception:
            pass
        return cfg

    def save(self) -> None:
        p = self.config_path()
        try:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)
        except Exception:
            pass


def _parse_output_device_index(app: Any) -> int | None:
    try:
        raw = ""
        if hasattr(app, "out_choice_var"):
            raw = str(app.out_choice_var.get() or "").strip()
        if not raw and hasattr(app, "cfg") and isinstance(app.cfg, dict):
            raw = str(app.cfg.get("primary_output_device") or "").strip()
        m = _OUT_DEV_IDX_RE.match(raw)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


class StoryDubController:
    """Main controller tying together MomoTalk app settings, OCR sync, Ruby HUD, and S3 TTS."""

    def __init__(
        self,
        app: Any,
        *,
        on_running_changed: Callable[[bool], None] | None = None,
    ) -> None:
        self.app = app
        self.cfg = StoryDubConfig.load()
        self._on_running_changed = on_running_changed
        self._lock = threading.RLock()

        self._running = False
        self._starting = False
        self._updating_db = False
        self._shutdown_flag = False
        self._session_gen: int = 0
        self._preview_active = False
        self._last_line: ScenarioLine | None = None
        self._last_rect: GameRect | None = None
        self._last_voice_info: str = "-"
        self._last_trans_status: str = self._default_trans_status_text()
        self._last_status_code: str = "stopped"
        self._last_status_text: str = "대기 중 (OFF)"
        self._ui_listeners: list[Callable[[], None]] = []
        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._ui_pump_after_id: str | None = None
        self._ui_notify_queued = False

        self.db = ScenarioDatabase()
        self.furigana: FuriganaEngine | None = None
        self.resolver: SpeakerVoiceResolver | None = None
        self.voice: StoryVoicePipeline | None = None
        self.translator: StoryGeminiTranslator | None = None
        self.sync: StoryScreenSyncWorker | None = None
        self.overlay: StoryRubyOverlay | None = None
        self._dialog: StoryDubDialog | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_starting(self) -> bool:
        return self._starting

    @property
    def is_updating_db(self) -> bool:
        return self._updating_db

    @property
    def status_summary(self) -> tuple[str, str, str]:
        return (self._last_status_code, self._last_status_text, self._last_voice_info)

    @property
    def translation_status(self) -> str:
        return self._last_trans_status

    def _root_exists(self) -> bool:
        root = getattr(self.app, "root", None)
        if root is None:
            return False
        try:
            return bool(root.winfo_exists())
        except Exception:
            return False

    def _ensure_ui_pump(self) -> None:
        """Start the single tracked main-thread UI queue pump (never called from worker threads)."""
        if self._shutdown_flag or threading.current_thread() is not threading.main_thread():
            return
        if self._ui_pump_after_id is not None or not self._root_exists():
            return
        root = getattr(self.app, "root", None)
        if root is None:
            return
        try:
            self._ui_pump_after_id = root.after(30, self._pump_ui_queue)
        except Exception:
            self._ui_pump_after_id = None

    def _cancel_ui_pump(self) -> None:
        aid = self._ui_pump_after_id
        self._ui_pump_after_id = None
        if aid is not None and threading.current_thread() is threading.main_thread():
            root = getattr(self.app, "root", None)
            if root is not None:
                try:
                    if root.winfo_exists():
                        root.after_cancel(aid)
                except Exception:
                    pass

    def _drain_ui_queue_discard(self) -> None:
        while True:
            try:
                self._ui_queue.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._ui_notify_queued = False

    def _pump_ui_queue(self) -> None:
        self._ui_pump_after_id = None
        if self._shutdown_flag or not self._root_exists():
            self._drain_ui_queue_discard()
            return
        for _ in range(64):
            try:
                cb = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass
        keep_alive = (
            not self._shutdown_flag
            and self._root_exists()
            and (
                self._running
                or self._starting
                or self._updating_db
                or bool(self._ui_listeners)
                or not self._ui_queue.empty()
            )
        )
        if keep_alive:
            self._ensure_ui_pump()

    def _post_to_ui(self, fn: Callable[[], None]) -> None:
        """Dispatch `fn` cleanly on the Tk main thread without ever calling `root.after` off-thread."""
        if self._shutdown_flag:
            return
        root = getattr(self.app, "root", None)
        if root is None:
            try:
                fn()
            except Exception:
                pass
            return
        if threading.current_thread() is threading.main_thread():
            if self._root_exists():
                try:
                    fn()
                except Exception:
                    pass
            return
        try:
            self._ui_queue.put(fn)
        except Exception:
            pass

    def _emit_running_changed(self, running: bool) -> None:
        cb = self._on_running_changed
        if cb is None or self._shutdown_flag:
            return
        self._post_to_ui(lambda _r=bool(running): cb(_r))

    def add_ui_listener(self, fn: Callable[[], None]) -> None:
        if fn not in self._ui_listeners:
            self._ui_listeners.append(fn)
        self._ensure_ui_pump()

    def remove_ui_listener(self, fn: Callable[[], None]) -> None:
        try:
            self._ui_listeners.remove(fn)
        except ValueError:
            pass

    def _run_ui_listeners(self) -> None:
        with self._lock:
            self._ui_notify_queued = False
        if self._shutdown_flag:
            return
        for fn in list(self._ui_listeners):
            try:
                fn()
            except Exception:
                pass

    def _notify_ui(self) -> None:
        if self._shutdown_flag or not self._ui_listeners:
            return
        root = getattr(self.app, "root", None)
        if root is None or threading.current_thread() is threading.main_thread():
            if root is None or self._root_exists():
                self._run_ui_listeners()
            return
        with self._lock:
            if self._ui_notify_queued:
                return
            self._ui_notify_queued = True
        try:
            self._ui_queue.put(self._run_ui_listeners)
        except Exception:
            with self._lock:
                self._ui_notify_queued = False

    def _log(self, msg: str) -> None:
        log_fn = getattr(self.app, "log", None)
        if callable(log_fn):
            try:
                log_fn(msg)
            except Exception:
                pass

    def _get_fish_api_key(self) -> str:
        try:
            return str((getattr(self.app, "cfg", None) or {}).get("fish_api_key") or "").strip()
        except Exception:
            return ""

    def _get_saved_voices_jp(self) -> dict[str, str]:
        try:
            sv = (getattr(self.app, "cfg", None) or {}).get("saved_voices")
            return sv if isinstance(sv, dict) else {}
        except Exception:
            return {}

    def _is_public_release_mode(self) -> bool:
        ctrl_dir = get_app_root() / "src" / "controller"
        return not (
            (ctrl_dir / "colab_s2pro_backend.py").is_file()
            or (ctrl_dir / "colab_drama3_backend.py").is_file()
        )

    def _get_fish_model_header(self) -> str:
        # In public release mode, strictly enforce s3-pro-free only.
        if self._is_public_release_mode():
            return DEFAULT_STORY_MODEL_HEADER
        try:
            hdr = str((getattr(self.app, "cfg", None) or {}).get("fish_model_header") or "").strip()
            if hdr.lower().startswith("s3"):
                return hdr
        except Exception:
            pass
        return DEFAULT_STORY_MODEL_HEADER

    def _get_steam_game_dir(self) -> Path | None:
        try:
            fn = getattr(self.app, "_get_resolved_ba_game_dir", None)
            if callable(fn):
                res = fn()
                if res is not None:
                    return Path(res)
        except Exception:
            pass
        return None

    def _get_browser_backend(self) -> Any | None:
        try:
            mgr = getattr(self.app, "gemini_mgr", None)
            return getattr(mgr, "browser", None) if mgr is not None else None
        except Exception:
            return None

    def _get_app_cfg(self) -> dict[str, Any]:
        try:
            cfg = getattr(self.app, "cfg", None)
            return cfg if isinstance(cfg, dict) else {}
        except Exception:
            return {}

    def _ensure_translator(self) -> StoryGeminiTranslator:
        if self.translator is None:
            self.translator = StoryGeminiTranslator(
                browser_backend_getter=self._get_browser_backend,
                app_cfg_getter=self._get_app_cfg,
                kr_source_getter=lambda: self.cfg.kr_source,
                model_getter=lambda: self.cfg.gemini_model,
                thinking_level_getter=lambda: self.cfg.gemini_thinking_level,
                username_getter=lambda: self.cfg.username_jp,
                on_chunk_ready=self._on_translation_chunk_ready,
                on_status_changed=self._on_translation_status_changed,
                log_cb=self._log,
            )
        return self.translator

    def _ensure_overlay(self) -> StoryRubyOverlay:
        if self.overlay is None:
            self.overlay = StoryRubyOverlay(
                self.app.root,
                display_mode=self.cfg.display_mode,
                font_size=self.cfg.font_size,
                alpha=self.cfg.alpha,
                click_through=self.cfg.click_through,
                offset_x=self.cfg.offset_x,
                offset_y=self.cfg.offset_y,
                on_position_changed=self._on_overlay_moved,
            )
        return self.overlay

    def _on_overlay_moved(self, ox: float, oy: float) -> None:
        self.cfg.offset_x = ox
        self.cfg.offset_y = oy
        self.cfg.save()

    def _ensure_furigana(self) -> FuriganaEngine:
        with self._lock:
            if self.furigana is None:
                gd_dirs: list[Path] = []
                if self.db.global_gamedata_dir:
                    gd_dirs.append(self.db.global_gamedata_dir)
                ov_files: list[Path] = []
                cfg_ov = get_app_root() / "config" / "story_reading_overrides.json"
                if cfg_ov.is_file():
                    ov_files.append(cfg_ov)
                user_ov = get_user_data_dir() / "story_reading_overrides.json"
                if user_ov.is_file():
                    ov_files.append(user_ov)
                self.furigana = FuriganaEngine(gamedata_dirs=gd_dirs, override_files=ov_files)
            return self.furigana

    def _ensure_components_ready(self, *, progress_cb: Callable[[str], None] | None = None) -> None:
        boot_cancel = getattr(self, "_boot_cancel_event", None)
        if boot_cancel is not None:
            try:
                self.db.ensure_ready(
                    progress_cb=progress_cb,
                    auto_download=True,
                    cancel_event=boot_cancel,
                )
            except TypeError:
                self.db.ensure_ready(progress_cb=progress_cb)
        else:
            self.db.ensure_ready(progress_cb=progress_cb)
        self._ensure_furigana()
        self._ensure_translator()
        if self.resolver is None:
            self.resolver = SpeakerVoiceResolver(
                saved_voices_getter=self._get_saved_voices_jp,
                gamedata_dir=self.db.global_gamedata_dir,
                steam_game_dir=self._get_steam_game_dir(),
            )
        if self.voice is None:
            self.voice = StoryVoicePipeline(
                api_key_getter=self._get_fish_api_key,
                speaker_resolver=self.resolver,
                model_header_getter=self._get_fish_model_header,
                emotion_directing_getter=lambda: bool(self.cfg.emotion_directing),
                username_getter=lambda: self.cfg.username_jp,
                steam_game_dir_getter=self._get_steam_game_dir,
                gamedata_dir_getter=lambda: self.db.global_gamedata_dir,
                output_device_getter=lambda: _parse_output_device_index(self.app),
                volume_getter=lambda: float(self.cfg.volume),
                log_cb=self._log,
                status_cb=self._on_voice_status,
            )

    def start_async(self) -> None:
        boot_cancel = threading.Event()
        with self._lock:
            if self._shutdown_flag or self._running or self._starting:
                return
            self._session_gen += 1
            my_gen = self._session_gen
            self._starting = True
            self._boot_cancel_event = boot_cancel
        self._ensure_overlay()
        self._ensure_ui_pump()
        self._last_status_code = "starting"
        self._last_status_text = "일본어 원문 DB 및 OCR 엔진 준비 중..."
        self._notify_ui()

        def _boot() -> None:
            try:
                if not self._get_fish_api_key():
                    self._log("⚠️ [스토리 더빙] Fish Audio API 키가 비어 있습니다. 오버레이 일본어 원문은 표시되지만 음성은 키 등록 후 재생됩니다.")

                self._ensure_components_ready(progress_cb=self._on_boot_progress)

                with self._lock:
                    if self._shutdown_flag or my_gen != self._session_gen:
                        return
                    assert self.voice is not None
                    voice_ref = self.voice

                voice_ref.start()

                sync = StoryScreenSyncWorker(
                    scenario_db=self.db,
                    scope_getter=lambda: self.cfg.scope,
                    on_line_matched=self._on_line_matched,
                    on_story_exited=self._on_story_exited,
                    on_memorial_transition=self._on_memorial_transition,
                    on_game_rect_changed=self._on_game_rect_changed,
                    on_state_changed=self._on_sync_state_changed,
                    log_cb=self._log,
                )

                with self._lock:
                    if self._shutdown_flag or my_gen != self._session_gen:
                        voice_ref.stop()
                        return
                    self.sync = sync
                    self._starting = False
                    self._running = True

                sync.start()
                with self._lock:
                    if self._shutdown_flag or my_gen != self._session_gen:
                        if self.sync is sync:
                            self.sync = None
                        self._running = False
                        self._starting = False
                        cancelled_late = True
                    else:
                        cancelled_late = False
                if cancelled_late:
                    try:
                        sync.stop()
                    except Exception:
                        pass
                    try:
                        voice_ref.stop()
                    except Exception:
                        pass
                    return

                self._log("🎧 [스토리 일본어 풀더빙 ON] 블루 아카이브에서 인연스토리에 들어가면 자동으로 동기화됩니다!")
                self._emit_running_changed(True)
                self._notify_ui()
            except Exception as exc:
                with self._lock:
                    if self._shutdown_flag or my_gen != self._session_gen:
                        return
                    self._starting = False
                    self._running = False
                self._last_status_code = "error"
                self._last_status_text = f"시작 실패: {exc}"
                self._log(f"❌ [스토리 더빙 시작 오류] {exc}")
                self._emit_running_changed(False)
                self._notify_ui()

        threading.Thread(target=_boot, name="StoryDubBoot", daemon=True).start()

    def _on_boot_progress(self, msg: str) -> None:
        self._last_status_text = msg
        self._log(f"📖 [스토리 DB] {msg}")
        self._notify_ui()

    def stop(self, *, _from_shutdown: bool = False) -> None:
        with self._lock:
            self._session_gen += 1
            self._running = False
            self._starting = False
            boot_cancel = getattr(self, "_boot_cancel_event", None)
            self._boot_cancel_event = None
            self._last_line = None
            self._preview_active = False
            sync = self.sync
            self.sync = None
            voice = self.voice
            translator = self.translator
        if boot_cancel is not None:
            boot_cancel.set()
        if sync is not None:
            try:
                sync.stop()
            except Exception:
                pass
        if voice is not None:
            try:
                voice.stop()
            except Exception:
                pass
        if translator is not None:
            try:
                translator.stop()
            except Exception:
                pass
        if self.overlay is not None:
            self.overlay.hide(clear_content=True)
        self._last_status_code = "stopped"
        self._last_status_text = "중지됨 (OFF)"
        self._last_voice_info = "-"
        if not _from_shutdown:
            self._log("⏹ [스토리 일본어 풀더빙 OFF] 중지되었습니다.")
            self._emit_running_changed(False)
            self._notify_ui()

    def toggle(self) -> None:
        if self._running or self._starting:
            self.stop()
        else:
            self.start_async()

    def shutdown(self) -> None:
        self._shutdown_flag = True
        self._cancel_ui_pump()
        self._drain_ui_queue_discard()
        self._ui_listeners.clear()
        self.stop(_from_shutdown=True)
        if self.voice is not None:
            try:
                self.voice.shutdown()
            except Exception:
                pass
            self.voice = None
        if self.translator is not None:
            try:
                self.translator.shutdown()
            except Exception:
                pass
            self.translator = None
        if self.overlay is not None:
            try:
                self.overlay.destroy()
            except Exception:
                pass
            self.overlay = None
        dlg = self._dialog
        self._dialog = None
        if dlg is not None and threading.current_thread() is threading.main_thread():
            try:
                if dlg.winfo_exists():
                    dlg.destroy()
            except Exception:
                pass
        self.resolver = None
        self.furigana = None
        self._on_running_changed = None
        self.app = None
        self.db.close()

    def __del__(self) -> None:
        try:
            tr = getattr(self, "translator", None)
            if tr is not None:
                tr.cache.close()
        except Exception:
            pass
        try:
            db = getattr(self, "db", None)
            if db is not None:
                db.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ Callbacks from sync & voice

    def _on_sync_state_changed(self, code: str, detail: str) -> None:
        self._last_status_code = code
        self._last_status_text = detail
        self._notify_ui()

    def _on_game_rect_changed(self, rect: GameRect | None) -> None:
        self._last_rect = rect
        if self.overlay is not None:
            self.overlay.update_game_rect(rect)

    def _on_memorial_transition(self) -> None:
        # Stop any lingering TTS immediately the instant the dark dialogue box fades into a Memorial Lobby L2D!
        if self.voice is not None and self.voice.player.is_playing:
            self.voice.player.stop()

    def _on_story_exited(self) -> None:
        self._last_line = None
        self._preview_active = False
        if self.voice is not None:
            self.voice.player.stop()
        if self.translator is not None:
            self.translator.cancel_active_job()
        if self.overlay is not None:
            self.overlay.hide(clear_content=True)
        self._last_voice_info = "스토리 대기 중"
        self._notify_ui()

    def _on_voice_status(self, state: str, detail: str) -> None:
        self._last_voice_info = detail or state
        if self.overlay is not None:
            badge_map = {
                "synthesizing": ("⏳ 合成中", "#FBBF24"),
                "playing": ("🔊 再生中", "#34D399"),
                "memorial": ("🎙 メモリアルロビー", "#F472B6"),
                "official": ("🎙 公式ボイス", "#A78BFA"),
                "subtitle": ("字幕のみ", "#94A3B8"),
                "synced": ("● 同期中", "#38BDF8"),
                "error": ("⚠ 音声エラー", "#F87171"),
            }
            txt, col = badge_map.get(state, ("● 同期中", "#38BDF8"))
            self.overlay.update_status(txt, col)
        self._notify_ui()

    def _default_trans_status_text(self) -> str:
        if self.cfg.display_mode == DISPLAY_MODE_JP_BELOW_NATIVE:
            return "투명 자막 모드 (번역 OFF · Gemini 미사용)"
        if self.cfg.display_mode != DISPLAY_MODE_JP_RUBY_KO:
            return "한국어 자막 숨김 (Gemini 미사용)"
        if is_gemini_kr_source(self.cfg.kr_source):
            return "Gemini 구독 번역 대기 중"
        return "게임 공식 한국어 원문"

    def _on_translation_status_changed(self, code: str, text: str) -> None:
        self._last_trans_status = text or "대기 중"
        # If Gemini translation finished/errored/partially-completed while the current line was showing
        # `[✨ Gemini 번역 중]`, clear the pending banner immediately so it never gets stuck!
        cur = self._last_line
        if (
            code in ("error", "partial", "cached")
            and self._running
            and cur is not None
            and self.cfg.display_mode == DISPLAY_MODE_JP_RUBY_KO
            and self.overlay is not None
        ):
            content = self._build_overlay_content(cur, translating_pending=False)
            self.overlay.show_content(content, self._last_rect, preserve_status=True)
        self._notify_ui()

    def _on_translation_chunk_ready(self, group_id: int, style: str, line_indices: set[int]) -> None:
        cur = self._last_line
        if (
            self._running
            and cur is not None
            and cur.group_id == group_id
            and cur.line_idx in line_indices
            and self.cfg.display_mode == DISPLAY_MODE_JP_RUBY_KO
            and self.cfg.kr_source == style
            and self.overlay is not None
        ):
            content = self._build_overlay_content(cur, translating_pending=False)
            self.overlay.show_content(content, self._last_rect, preserve_status=True)
        self._notify_ui()

    def _resolve_kr_for_line(
        self,
        line: ScenarioLine,
        *,
        translating_pending: bool = False,
    ) -> tuple[str, list[str]]:
        """
        Return `(body_kr, choice_kr_rows)` using either cached Gemini JP->KR translation
        or official Korean script (falling back cleanly while batch translation loads).
        """
        use_gemini = (
            self.cfg.display_mode == DISPLAY_MODE_JP_RUBY_KO
            and is_gemini_kr_source(self.cfg.kr_source)
        )
        if not use_gemini:
            if line.kind == "selection":
                return "", [_clean_kr_for_overlay(ch.text_kr) for ch in line.choices]
            return _clean_kr_for_overlay(line.text_kr), []

        tr = self._ensure_translator()
        body_tr, choice_trs = tr.get_cached_line_translation(
            line,
            style=self.cfg.kr_source,
            username_jp=self.cfg.username_jp,
        )

        if line.kind == "selection":
            out_choices: list[str] = []
            for idx, ch in enumerate(line.choices):
                c_tr = choice_trs[idx] if idx < len(choice_trs) else None
                clean_off = _clean_kr_for_overlay(ch.text_kr)
                if c_tr:
                    out_choices.append(c_tr)
                elif translating_pending and clean_off:
                    out_choices.append(f"[✨ 번역중] {clean_off}")
                else:
                    out_choices.append(clean_off)
            return "", out_choices

        if body_tr:
            return body_tr, []
        clean_off_body = _clean_kr_for_overlay(line.text_kr)
        if translating_pending and clean_off_body:
            return f"[✨ Gemini 번역 중] {clean_off_body}", []
        return clean_off_body, []

    def _build_overlay_content(
        self,
        line: ScenarioLine,
        *,
        translating_pending: bool = False,
    ) -> OverlayContent:
        furi = self._ensure_furigana()
        uname = self.cfg.username_jp or "先生"
        resolved_body_kr, resolved_choice_krs = self._resolve_kr_for_line(
            line,
            translating_pending=translating_pending,
        )

        if line.kind == "selection":
            spk_segs = furi.annotate_segments("選択肢", username_replacement=uname)
            choice_rows: list[tuple[str, list[RubySegment]]] = []
            for ch in line.choices:
                segs = furi.annotate_segments(ch.text_jp, username_replacement=uname)
                choice_rows.append((ch.tag, segs))
            return OverlayContent(
                kind="selection",
                speaker_segments=spk_segs,
                body_segments=[],
                choice_rows=choice_rows,
                choice_kr_rows=resolved_choice_krs,
                badge_text="選択肢",
                badge_color="#FBBF24",
            )

        if line.kind == "memorial":
            body_segs = furi.annotate_segments(line.text_jp_raw, username_replacement=uname)
            return OverlayContent(
                kind="memorial",
                speaker_segments=[],
                body_segments=body_segs,
                choice_rows=[],
                body_kr=resolved_body_kr,
                badge_text="🎙 メモリアルロビー",
                badge_color="#F472B6",
            )

        club_segs: list[RubySegment] = []
        if line.kind == "dialogue":
            spk_label = line.speaker_jp or line.speaker_kr or ""
            spk_segs = furi.annotate_segments(spk_label, username_replacement=uname)
            club_jp = str(getattr(line, "speaker_club_jp", "") or "").strip()
            if not club_jp:
                try:
                    club_jp = self.db.get_speaker_club_jp(
                        line.speaker_kr,
                        line.speaker_jp,
                        str(getattr(line, "speaker_raw", "") or ""),
                    )
                except TypeError:
                    club_jp = self.db.get_speaker_club_jp(line.speaker_kr, line.speaker_jp)
            if club_jp:
                club_segs = furi.annotate_segments(club_jp, username_replacement=uname)
        else:
            spk_segs = []

        body_segs = furi.annotate_segments(line.text_jp_raw, username_replacement=uname)
        return OverlayContent(
            kind=line.kind,
            speaker_segments=spk_segs,
            speaker_club_segments=club_segs,
            body_segments=body_segs,
            choice_rows=[],
            body_kr=resolved_body_kr,
            badge_text="🎙 公式ボイス" if line.has_official_voice else "● 同期中",
            badge_color="#A78BFA" if line.has_official_voice else "#38BDF8",
        )

    def _trigger_episode_translation_if_needed(
        self,
        line: ScenarioLine,
        *,
        force: bool = False,
    ) -> bool:
        """Kick off background Gemini batch translation for `line.group_id` if enabled. Returns True if in-flight."""
        if self.cfg.display_mode != DISPLAY_MODE_JP_RUBY_KO or not is_gemini_kr_source(self.cfg.kr_source):
            self._last_trans_status = self._default_trans_status_text()
            return False
        ep_lines = self.db.get_episode_lines(line.group_id)
        tr = self._ensure_translator()
        state = tr.request_episode_translation(
            line.group_id,
            line.line_idx,
            ep_lines,
            force=force,
        )
        return state in ("queued", "in_progress")

    def _speak_line_with_context(
        self,
        line: ScenarioLine,
        *,
        lookahead_lines: list[ScenarioLine] | None = None,
        episode_lines: list[ScenarioLine] | None = None,
    ) -> Any:
        """Invoke `self.voice.speak_line_async` passing branch-aware story context & episode lines."""
        assert self.voice is not None
        ep_lines = episode_lines if episode_lines is not None else self.db.get_episode_lines(line.group_id)
        ctx_lines = extract_story_context_lines(ep_lines, line, max_context=4)
        speak_fn = self.voice.speak_line_async
        opt_kwargs: dict[str, Any] = {
            "lookahead_lines": lookahead_lines,
            "context_lines": ctx_lines,
            "episode_lines": ep_lines,
        }
        try:
            sig = inspect.signature(speak_fn)
            params = sig.parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                call_kw = opt_kwargs
            else:
                call_kw = {k: v for k, v in opt_kwargs.items() if k in params}
        except Exception:
            call_kw = {"lookahead_lines": lookahead_lines} if lookahead_lines is not None else {}
        return speak_fn(line, **call_kw)

    def _on_line_matched(self, match: MatchResult, rect: GameRect) -> None:
        line = match.line
        self._last_line = line
        self._last_rect = rect
        self._preview_active = False

        # 0. Trigger background Gemini JP->KR episode batch translation (no-op if already cached/official/box-free)
        translating_pending = self._trigger_episode_translation_if_needed(line)

        # 1. Immediately display authentic Japanese original + yomigana + optional Korean subtitle overlay
        content = self._build_overlay_content(line, translating_pending=translating_pending)
        if self.overlay is not None:
            self.overlay.show_content(content, rect)

        # 2. Synthesize & speak (if voiced character & no in-game official voice) + story-context-aware lookahead prefetch
        if self.voice is not None:
            ep_lines = self.db.get_episode_lines(line.group_id)
            lookahead = self.db.get_lookahead_lines(line.group_id, line.line_idx, count=12)
            res = self._speak_line_with_context(line, lookahead_lines=lookahead, episode_lines=ep_lines)
            if res.has_voice:
                src_lbl = "등록 링크" if res.source == "saved_model" else "최대품질 Zero-Shot"
                self._last_voice_info = f"{res.display_name_jp or res.display_name_kr} ({src_lbl})"
            elif line.is_memorial_scene:
                self._last_voice_info = "메모리얼 로비 (공식 성우 음성 유지)"
            elif line.has_official_voice:
                self._last_voice_info = "인게임 공식 성우 음성 유지"
            else:
                self._last_voice_info = "자막 전용 (지문/선택지/미보유)"
        self._notify_ui()

    # ------------------------------------------------------------------ Interactive helpers

    def apply_config_updates(self, **kwargs: Any) -> None:
        trans_keys = {"kr_source", "gemini_model", "gemini_thinking_level", "display_mode", "username_jp"}
        cooldown_reset_keys = {"kr_source", "gemini_model", "gemini_thinking_level", "username_jp"}
        touched_trans = any(k in trans_keys for k in kwargs)
        reset_cd = any(k in cooldown_reset_keys for k in kwargs)
        for k, v in kwargs.items():
            if hasattr(self.cfg, k):
                setattr(self.cfg, k, v)
        self.cfg.save()
        if self.overlay is not None:
            self.overlay.set_appearance(
                display_mode=self.cfg.display_mode,
                font_size=self.cfg.font_size,
                alpha=self.cfg.alpha,
                click_through=self.cfg.click_through,
                offset_x=self.cfg.offset_x,
                offset_y=self.cfg.offset_y,
            )
        if touched_trans:
            if reset_cd and self.translator is not None:
                self.translator.clear_cooldowns()
            if (
                self.cfg.display_mode != DISPLAY_MODE_JP_RUBY_KO
                or not is_gemini_kr_source(self.cfg.kr_source)
            ):
                if self.translator is not None:
                    self.translator.cancel_active_job()
                self._last_trans_status = self._default_trans_status_text()
            elif self._last_line is None:
                self._last_trans_status = "Gemini 구독 번역 대기 중"

            if (
                self._running
                and self._last_line is not None
                and self.overlay is not None
                and self.cfg.display_mode != DISPLAY_MODE_KO_ONLY
            ):
                pending = self._trigger_episode_translation_if_needed(self._last_line)
                content = self._build_overlay_content(self._last_line, translating_pending=pending)
                self.overlay.show_content(content, self._last_rect, preserve_status=True)
            elif (
                self._preview_active
                and self._last_line is None
                and self.cfg.display_mode != DISPLAY_MODE_KO_ONLY
                and any(k in {"kr_source", "username_jp", "display_mode"} for k in kwargs)
            ):
                self.show_preview_overlay()
            self._notify_ui()

    def retranslate_current_episode(self) -> bool:
        """Clear Gemini cache for the currently active episode and immediately re-translate it."""
        if self._last_line is None:
            return False
        if self.cfg.display_mode != DISPLAY_MODE_JP_RUBY_KO or not is_gemini_kr_source(self.cfg.kr_source):
            return False
        pending = self._trigger_episode_translation_if_needed(self._last_line, force=True)
        if self.overlay is not None:
            content = self._build_overlay_content(self._last_line, translating_pending=pending)
            self.overlay.show_content(content, self._last_rect, preserve_status=True)
        self._notify_ui()
        return True

    def reset_overlay_position(self) -> None:
        self.apply_config_updates(offset_x=0.0, offset_y=0.0)

    def show_preview_overlay(self) -> None:
        """Show a sample in-game dialogue cover so the user can check layout/size anytime."""
        if self.cfg.display_mode == DISPLAY_MODE_KO_ONLY:
            self._preview_active = False
            self.hide_overlay()
            return
        overlay = self._ensure_overlay()
        furi = self._ensure_furigana()
        uname = (self.cfg.username_jp or "先生").strip() or "先生"
        spk_segs = furi.annotate_segments("アル", username_replacement=uname)
        club_segs = furi.annotate_segments("便利屋68", username_replacement=uname)
        body_segs = furi.annotate_segments(
            "ふふふ、そういうわけなんだけど、[USERNAME]。何かご褒美として欲しいものとかある？",
            username_replacement=uname,
        )
        if self.cfg.kr_source == KR_SOURCE_GEMINI_LITERAL:
            preview_kr = "후후후, 그런 연유인 건데, 선생님. 무언가 포상으로서 원하는 것 같은 거 있어?"
            badge = "👁 プレビュー · 직역"
        elif self.cfg.kr_source == KR_SOURCE_GEMINI_FAITHFUL:
            preview_kr = "후후후, 그런 셈인데 말이야, 선생님. 뭔가 포상으로 갖고 싶은 거라도 있어?"
            badge = "👁 プレビュー · 밀착번역"
        else:
            preview_kr = "후후후, 그래서 말인데. 선생님. 혹시 받고 싶은 포상이라든가 있어?"
            badge = "👁 プレビュー · 공식KR"
        content = OverlayContent(
            kind="dialogue",
            speaker_segments=spk_segs,
            speaker_club_segments=club_segs,
            body_segments=body_segs,
            choice_rows=[],
            body_kr=preview_kr,
            badge_text=badge if self.cfg.display_mode == DISPLAY_MODE_JP_RUBY_KO else "👁 プレビュー",
            badge_color="#38BDF8",
        )
        self._preview_active = True
        overlay.show_content(content, self._last_rect)

    def hide_overlay(self) -> None:
        self._preview_active = False
        if self.overlay is not None:
            self.overlay.hide()

    def replay_current_line(self) -> bool:
        """Replay TTS for the current line safely using identical story context (100% cache hit)."""
        if not self._running or self._last_line is None or self.voice is None:
            return False
        cur = self._last_line
        if cur.kind == "selection":
            return False
        self._speak_line_with_context(cur, lookahead_lines=None)
        return True

    def step_line(self, delta: int) -> MatchResult | None:
        with self._lock:
            sync = self.sync
        if sync is not None:
            return sync.step_line(delta)
        return None

    def reset_sync_lock(self) -> None:
        with self._lock:
            sync = self.sync
            translator = self.translator
            running = self._running
        if translator is not None:
            translator.cancel_active_job()
        self._last_line = None
        self._preview_active = False
        if sync is not None:
            sync.reset_lock()
        if self.overlay is not None:
            self.overlay.hide(clear_content=True)
        if running:
            self._last_status_code = "scanning"
            self._last_status_text = "잠금 해제됨 · 스토리 진입 자동 감지 중..."
            self._last_voice_info = "스토리 대기 중"
            self._notify_ui()

    def refresh_db_async(self, *, on_done: Callable[[bool, str], None] | None = None) -> None:
        with self._lock:
            if self._updating_db or self._shutdown_flag:
                return
            self._updating_db = True
        self._ensure_ui_pump()
        self._last_status_text = "GitHub에서 최신 일본어 원문 다운로드 중..."
        self._notify_ui()

        def _worker() -> None:
            try:
                out_g, _out_j = refresh_gamedata_from_github(progress_cb=self._on_boot_progress)
                self.db._explicit_gamedata = out_g
                stats = self.db.ensure_ready(force_rebuild=True, progress_cb=self._on_boot_progress)
                with self._lock:
                    self.furigana = None
                    sync = self.sync
                    resolver = self.resolver
                if resolver is not None:
                    resolver.reload(gamedata_dir=out_g)
                if sync is not None:
                    # Clear old DB line IDs so active sync re-locks cleanly onto rebuilt SQLite rows
                    try:
                        sync.reset_lock()
                    except Exception:
                        pass
                msg = (
                    f"최신화 완료! 인연 {stats.get('favor_episodes', 0)}화 · "
                    f"메인 {stats.get('main_episodes', 0)}화 · 총 {stats.get('total_lines', 0):,}줄"
                )
                self._last_status_text = msg
                self._log(f"✅ [원문 DB 최신화] {msg}")
                if on_done is not None:
                    self._post_to_ui(lambda _m=msg: on_done(True, _m))
            except Exception as exc:
                msg = f"최신화 실패: {exc}"
                self._last_status_text = msg
                self._log(f"❌ [원문 DB 최신화 오류] {exc}")
                if on_done is not None:
                    self._post_to_ui(lambda _m=msg: on_done(False, _m))
            finally:
                with self._lock:
                    self._updating_db = False
                self._notify_ui()

        threading.Thread(target=_worker, name="StoryDbRefresh", daemon=True).start()

    def open_dialog(self) -> "StoryDubDialog":
        if self._dialog is not None and self._dialog.winfo_exists():
            self._dialog.deiconify()
            self._dialog.lift()
            self._dialog.focus_force()
            return self._dialog
        self._dialog = StoryDubDialog(self.app.root, self)
        self._ensure_ui_pump()
        return self._dialog


class StoryDubDialog(tk.Toplevel):
    """Clean, beginner-friendly MomoTalk-styled control dialog for Story Japanese Full-Dubbing."""

    def __init__(self, parent: tk.Misc, controller: StoryDubController) -> None:
        super().__init__(parent)
        self.ctrl = controller
        self.title("🎧 블루 아카이브 스토리 일본어 풀더빙 (인연 · 메인)")
        self.configure(bg="#F8FAFC")
        self.resizable(True, True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self.ctrl.add_ui_listener(self._refresh_ui)
        self._refresh_ui()

        self.update_idletasks()
        self._scroll.refresh_scrollregion(defer=False)
        req_w = max(580, int(self.winfo_reqwidth()) + 12)
        req_h = max(755, int(self._hdr.winfo_reqheight()) + int(self._scroll.inner.winfo_reqheight()) + 32)
        fit_window_to_screen(
            self,
            preferred_w=req_w,
            preferred_h=req_h,
            min_w=500,
            min_h=440,
            center_on=parent,
        )

    def destroy(self) -> None:
        ctrl = getattr(self, "ctrl", None)
        sf = getattr(self, "_scroll", None)
        if ctrl is not None:
            ctrl.remove_ui_listener(self._refresh_ui)
            if getattr(ctrl, "_dialog", None) is self:
                ctrl._dialog = None
        try:
            super().destroy()
        finally:
            # Break ScrollableFrame internal child.master cycles immediately on main thread
            if sf is not None:
                for sf_attr in ("canvas", "scrollbar", "_host", "inner", "_detach_wheel"):
                    if hasattr(sf, sf_attr):
                        try:
                            setattr(sf, sf_attr, None)
                        except Exception:
                            pass
            # Break dlg <-> child.master & tk.Variable reference cycles immediately on the Tk main thread
            # so background-thread cyclic GC can NEVER run tk.Variable.__del__ off-thread!
            for attr in (
                "scope_var",
                "dmode_var",
                "krsrc_var",
                "gmodel_var",
                "gthink_var",
                "emotion_var",
                "user_jp_var",
                "lock_var",
                "_hdr",
                "_scroll",
                "btn_toggle",
                "lbl_status",
                "lbl_voice_info",
                "lbl_trans_status",
                "btn_retranslate",
                "cb_krsrc",
                "cb_gmodel",
                "cb_gthink",
                "lbl_db_stats",
                "btn_refresh_db",
                "ctrl",
            ):
                if hasattr(self, attr):
                    setattr(self, attr, None)

    def _on_close(self) -> None:
        # Closing the control dialog does NOT stop active dubbing; it just hides the panel!
        self.destroy()

    def _build_ui(self) -> None:
        # --- Header Banner (pinned at top) ---
        hdr = tk.Frame(self, bg="#1E293B", padx=16, pady=12)
        hdr.pack(fill="x")
        self._hdr = hdr
        tk.Label(
            hdr,
            text="🎧 스팀 블루 아카이브 일본어 풀더빙 & 원문 요미가나",
            bg="#1E293B",
            fg="#FFFFFF",
            font=("Malgun Gothic", 11, "bold"),
        ).pack(anchor="w")
        tk.Label(
            hdr,
            text="켜 두기만 하면 인연스토리 진입 시 자동 동기화 · 등록 링크 우선 + 미등록 최대품질 Zero-Shot",
            bg="#1E293B",
            fg="#94A3B8",
            font=("Malgun Gothic", 8),
        ).pack(anchor="w", pady=(2, 0))

        self._scroll = ScrollableFrame(
            self,
            bg="#F8FAFC",
            padx=16,
            pady=12,
            bottom_pad=16,
            autohide_scrollbar=True,
        )
        self._scroll.pack(fill="both", expand=True)
        body = self._scroll.inner

        # --- Big ON/OFF Action Card ---
        top_card = tk.Frame(body, bg="#FFFFFF", bd=1, relief="solid", padx=14, pady=12)
        top_card.pack(fill="x", pady=(0, 10))

        self.btn_toggle = tk.Button(
            top_card,
            text="▶ 자동 스토리 더빙 켜기",
            command=self.ctrl.toggle,
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 11, "bold"),
            relief="flat",
            padx=16,
            pady=9,
            cursor="hand2",
        )
        self.btn_toggle.pack(fill="x")

        self.lbl_status = tk.Label(
            top_card,
            text="상태: 대기 중 (OFF)",
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        )
        self.lbl_status.pack(fill="x", pady=(8, 0))

        self.lbl_voice_info = tk.Label(
            top_card,
            text="현재 화자 / 보이스: -",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
        )
        self.lbl_voice_info.pack(fill="x", pady=(2, 0))

        row_trans_st = tk.Frame(top_card, bg="#FFFFFF")
        row_trans_st.pack(fill="x", pady=(2, 0))
        self.lbl_trans_status = tk.Label(
            row_trans_st,
            text="한국어 번역: -",
            bg="#FFFFFF",
            fg="#2563EB",
            font=("Malgun Gothic", 8),
            anchor="w",
        )
        self.lbl_trans_status.pack(side="left", fill="x", expand=True)

        self.btn_retranslate = tk.Button(
            row_trans_st,
            text="🔄 이 화 재번역",
            command=self._on_retranslate_episode,
            bg="#EFF6FF",
            fg="#1D4ED8",
            relief="flat",
            padx=8,
            pady=1,
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        )
        self.btn_retranslate.pack(side="right", padx=(6, 0))

        # --- Core Options Card ---
        opt_card = tk.Frame(body, bg="#FFFFFF", bd=1, relief="solid", padx=14, pady=10)
        opt_card.pack(fill="x", pady=(0, 10))

        # Scope selector
        row_scope = tk.Frame(opt_card, bg="#FFFFFF")
        row_scope.pack(fill="x", pady=(0, 6))
        tk.Label(
            row_scope,
            text="자동 인식 범위",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            width=14,
            anchor="w",
        ).pack(side="left")

        self._scope_label_by_code = dict(_SCOPE_LABELS)
        self._scope_code_by_label = {lbl: code for code, lbl in _SCOPE_LABELS}
        self.scope_var = tk.StringVar(value=self._scope_label_by_code.get(self.ctrl.cfg.scope, _SCOPE_LABELS[0][1]))
        cb_scope = ttk.Combobox(
            row_scope,
            textvariable=self.scope_var,
            values=[lbl for _, lbl in _SCOPE_LABELS],
            state="readonly",
            font=("Malgun Gothic", 9),
        )
        cb_scope.pack(side="left", fill="x", expand=True)
        cb_scope.bind("<<ComboboxSelected>>", self._on_scope_changed)

        # Subtitle Display Mode selector (JP+Ruby+KR / JP+Ruby / KR only)
        row_dmode = tk.Frame(opt_card, bg="#FFFFFF")
        row_dmode.pack(fill="x", pady=(0, 6))
        tk.Label(
            row_dmode,
            text="자막 표시 모드",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            width=14,
            anchor="w",
        ).pack(side="left")

        self._dmode_label_by_code = dict(_DISPLAY_MODE_LABELS)
        self._dmode_code_by_label = {lbl: code for code, lbl in _DISPLAY_MODE_LABELS}
        self.dmode_var = tk.StringVar(
            value=self._dmode_label_by_code.get(self.ctrl.cfg.display_mode, _DISPLAY_MODE_LABELS[0][1])
        )
        cb_dmode = ttk.Combobox(
            row_dmode,
            textvariable=self.dmode_var,
            values=[lbl for _, lbl in _DISPLAY_MODE_LABELS],
            state="readonly",
            font=("Malgun Gothic", 9),
        )
        cb_dmode.pack(side="left", fill="x", expand=True)
        cb_dmode.bind("<<ComboboxSelected>>", self._on_display_mode_changed)

        # Korean subtitle source selector (Gemini subscription faithful/literal vs official KR)
        row_krsrc = tk.Frame(opt_card, bg="#FFFFFF")
        row_krsrc.pack(fill="x", pady=(0, 6))
        tk.Label(
            row_krsrc,
            text="한국어 번역 방식",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            width=14,
            anchor="w",
        ).pack(side="left")

        self._krsrc_label_by_code = dict(KR_SOURCE_LABELS)
        self._krsrc_code_by_label = {lbl: code for code, lbl in KR_SOURCE_LABELS}
        self.krsrc_var = tk.StringVar(
            value=self._krsrc_label_by_code.get(self.ctrl.cfg.kr_source, KR_SOURCE_LABELS[0][1])
        )
        self.cb_krsrc = ttk.Combobox(
            row_krsrc,
            textvariable=self.krsrc_var,
            values=[lbl for _, lbl in KR_SOURCE_LABELS],
            state="readonly",
            font=("Malgun Gothic", 9),
        )
        self.cb_krsrc.pack(side="left", fill="x", expand=True)
        self.cb_krsrc.bind("<<ComboboxSelected>>", self._on_kr_source_changed)

        # Gemini web subscription model + thinking level selector
        row_gmodel = tk.Frame(opt_card, bg="#FFFFFF")
        row_gmodel.pack(fill="x", pady=(0, 6))
        tk.Label(
            row_gmodel,
            text="Gemini 웹 모델",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            width=14,
            anchor="w",
        ).pack(side="left")

        init_gmodels = get_story_gemini_model_choices(self.ctrl._get_app_cfg())
        self._gmodel_label_by_code = dict(init_gmodels)
        self._gmodel_code_by_label = {lbl: code for code, lbl in init_gmodels}
        self.gmodel_var = tk.StringVar(
            value=self._gmodel_label_by_code.get(self.ctrl.cfg.gemini_model, init_gmodels[0][1])
        )
        self.cb_gmodel = ttk.Combobox(
            row_gmodel,
            textvariable=self.gmodel_var,
            values=[lbl for _, lbl in init_gmodels],
            state="readonly",
            font=("Malgun Gothic", 9),
            width=19,
        )
        self.cb_gmodel.pack(side="left", fill="x", expand=True)
        self.cb_gmodel.bind("<<ComboboxSelected>>", self._on_gemini_model_changed)

        tk.Label(
            row_gmodel,
            text="추론",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left", padx=(8, 4))

        self._gthink_label_by_code = dict(STORY_GEMINI_THINKING_CHOICES)
        self._gthink_code_by_label = {lbl: code for code, lbl in STORY_GEMINI_THINKING_CHOICES}
        self.gthink_var = tk.StringVar(
            value=self._gthink_label_by_code.get(
                self.ctrl.cfg.gemini_thinking_level,
                STORY_GEMINI_THINKING_CHOICES[0][1],
            )
        )
        self.cb_gthink = ttk.Combobox(
            row_gmodel,
            textvariable=self.gthink_var,
            values=[lbl for _, lbl in STORY_GEMINI_THINKING_CHOICES],
            state="readonly",
            font=("Malgun Gothic", 9),
            width=16,
        )
        self.cb_gthink.pack(side="left")
        self.cb_gthink.bind("<<ComboboxSelected>>", self._on_gemini_thinking_changed)

        # Emotion directing toggle
        self.emotion_var = tk.BooleanVar(value=bool(self.ctrl.cfg.emotion_directing))
        tk.Checkbutton(
            opt_card,
            text="시나리오 표정·이모트 기반 자연스러운 S3 감정 디렉팅 자동 적용",
            variable=self.emotion_var,
            command=lambda: self.ctrl.apply_config_updates(emotion_directing=bool(self.emotion_var.get())),
            bg="#FFFFFF",
            fg="#0F172A",
            activebackground="#FFFFFF",
            font=("Malgun Gothic", 9),
            anchor="w",
        ).pack(fill="x", pady=(2, 4))

        # Username JP row
        row_user = tk.Frame(opt_card, bg="#FFFFFF")
        row_user.pack(fill="x", pady=(2, 2))
        tk.Label(
            row_user,
            text="선생님 호칭 (JP)",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            width=14,
            anchor="w",
        ).pack(side="left")
        self.user_jp_var = tk.StringVar(value=self.ctrl.cfg.username_jp)
        ent_u = tk.Entry(row_user, textvariable=self.user_jp_var, font=("Malgun Gothic", 9), width=16)
        ent_u.pack(side="left")
        ent_u.bind("<Return>", lambda _e: self._on_apply_username())
        tk.Button(
            row_user,
            text="적용",
            command=self._on_apply_username,
            bg="#E2E8F0",
            fg="#0F172A",
            relief="flat",
            padx=8,
            pady=2,
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=(6, 0))
        tk.Label(
            row_user,
            text="([USERNAME] 치환, 기본: 先生)",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
        ).pack(side="left", padx=(6, 0))

        # --- Overlay Appearance Card ---
        ov_card = tk.Frame(body, bg="#FFFFFF", bd=1, relief="solid", padx=14, pady=10)
        ov_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            ov_card,
            text="일본어 원문·요미가나 오버레이 설정",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        # Click-through lock + Preview + Reset pos
        row_lock = tk.Frame(ov_card, bg="#FFFFFF")
        row_lock.pack(fill="x", pady=(0, 6))
        self.lock_var = tk.BooleanVar(value=bool(self.ctrl.cfg.click_through))
        tk.Checkbutton(
            row_lock,
            text="🔒 클릭 통과 잠금 (해제 시 드래그 이동)",
            variable=self.lock_var,
            command=lambda: self.ctrl.apply_config_updates(click_through=bool(self.lock_var.get())),
            bg="#FFFFFF",
            fg="#0F172A",
            activebackground="#FFFFFF",
            font=("Malgun Gothic", 9),
        ).pack(side="left")

        tk.Button(
            row_lock,
            text="👁 미리보기",
            command=self.ctrl.show_preview_overlay,
            bg="#EFF6FF",
            fg="#1D4ED8",
            relief="flat",
            padx=8,
            pady=2,
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(4, 0))
        tk.Button(
            row_lock,
            text="📍 위치 초기화",
            command=self.ctrl.reset_overlay_position,
            bg="#F1F5F9",
            fg="#334155",
            relief="flat",
            padx=8,
            pady=2,
            font=("Malgun Gothic", 8),
            cursor="hand2",
        ).pack(side="right")

        # Sliders: Font Size, Opacity, Volume
        self._add_slider_row(
            ov_card,
            "글자 크기",
            14,
            32,
            self.ctrl.cfg.font_size,
            lambda v: self.ctrl.apply_config_updates(font_size=int(round(float(v)))),
            fmt=lambda v: f"{int(round(v))}pt",
        )
        self._add_slider_row(
            ov_card,
            "배경 불투명도",
            55,
            100,
            int(round(self.ctrl.cfg.alpha * 100)),
            lambda v: self.ctrl.apply_config_updates(alpha=round(float(v) / 100.0, 2)),
            fmt=lambda v: f"{int(round(v))}%",
        )
        self._add_slider_row(
            ov_card,
            "음성 볼륨",
            0,
            180,
            int(round(self.ctrl.cfg.volume * 100)),
            lambda v: self.ctrl.apply_config_updates(volume=round(float(v) / 100.0, 2)),
            fmt=lambda v: f"{int(round(v))}%",
        )

        # --- Utility & Emergency Controls ---
        util_card = tk.Frame(body, bg="#FFFFFF", bd=1, relief="solid", padx=14, pady=10)
        util_card.pack(fill="x")

        row_nav = tk.Frame(util_card, bg="#FFFFFF")
        row_nav.pack(fill="x", pady=(0, 8))
        for txt, cmd in (
            ("◀ 이전 줄", lambda: self.ctrl.step_line(-1)),
            ("🔁 다시 듣기", self.ctrl.replay_current_line),
            ("▶ 다음 줄", lambda: self.ctrl.step_line(1)),
            ("🔄 재잠금", self.ctrl.reset_sync_lock),
            ("🙈 숨기기", self.ctrl.hide_overlay),
        ):
            tk.Button(
                row_nav,
                text=txt,
                command=cmd,
                bg="#F1F5F9",
                fg="#0F172A",
                relief="flat",
                padx=8,
                pady=4,
                font=("Malgun Gothic", 8, "bold"),
                cursor="hand2",
            ).pack(side="left", padx=(0, 5))

        row_db = tk.Frame(util_card, bg="#FFFFFF")
        row_db.pack(fill="x")
        self.lbl_db_stats = tk.Label(
            row_db,
            text="원문 DB: 확인 중...",
            bg="#FFFFFF",
            fg="#475569",
            font=("Malgun Gothic", 8),
            anchor="w",
        )
        self.lbl_db_stats.pack(side="left", fill="x", expand=True)

        self.btn_refresh_db = tk.Button(
            row_db,
            text="🔄 일본어 원문 DB 최신화",
            command=self._on_refresh_db,
            bg="#E0F2FE",
            fg="#0369A1",
            relief="flat",
            padx=10,
            pady=4,
            font=("Malgun Gothic", 8, "bold"),
            cursor="hand2",
        )
        self.btn_refresh_db.pack(side="right")

    def _add_slider_row(
        self,
        parent: tk.Misc,
        label: str,
        lo: int,
        hi: int,
        initial: int,
        on_change: Callable[[float], None],
        *,
        fmt: Callable[[float], str],
    ) -> None:
        row = tk.Frame(parent, bg="#FFFFFF")
        row.pack(fill="x", pady=2)
        tk.Label(
            row,
            text=label,
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
            width=11,
            anchor="w",
        ).pack(side="left")
        val_lbl = tk.Label(
            row,
            text=fmt(float(initial)),
            bg="#FFFFFF",
            fg="#2563EB",
            font=("Malgun Gothic", 8, "bold"),
            width=6,
            anchor="e",
        )
        val_lbl.pack(side="right")

        last_txt = [fmt(float(initial))]

        def _cb(raw_val: str) -> None:
            fv = float(raw_val)
            txt = fmt(fv)
            if txt == last_txt[0]:
                return
            last_txt[0] = txt
            val_lbl.configure(text=txt)
            on_change(fv)

        scale = ttk.Scale(row, from_=lo, to=hi, value=initial)
        scale.configure(command=_cb)
        scale.pack(side="left", fill="x", expand=True, padx=(4, 4))

    def _on_scope_changed(self, _event: Any = None) -> None:
        code = self._scope_code_by_label.get(self.scope_var.get(), SCOPE_FAVOR)
        self.ctrl.apply_config_updates(scope=code)

    def _on_display_mode_changed(self, _event: Any = None) -> None:
        code = self._dmode_code_by_label.get(self.dmode_var.get(), DISPLAY_MODE_JP_RUBY_KO)
        self.ctrl.apply_config_updates(display_mode=code)

    def _on_kr_source_changed(self, _event: Any = None) -> None:
        code = self._krsrc_code_by_label.get(self.krsrc_var.get(), KR_SOURCE_GEMINI_FAITHFUL)
        self.ctrl.apply_config_updates(kr_source=code)

    def _on_gemini_model_changed(self, _event: Any = None) -> None:
        code = self._gmodel_code_by_label.get(self.gmodel_var.get(), STORY_GEMINI_MODEL_FOLLOW_APP)
        self.ctrl.apply_config_updates(gemini_model=code)

    def _on_gemini_thinking_changed(self, _event: Any = None) -> None:
        code = self._gthink_code_by_label.get(self.gthink_var.get(), "low")
        self.ctrl.apply_config_updates(gemini_thinking_level=code)

    def _on_retranslate_episode(self) -> None:
        ok = self.ctrl.retranslate_current_episode()
        if not ok:
            messagebox.showinfo(
                "이 화 재번역",
                "현재 동기화된 스토리가 없거나 '게임 공식 한국어 원문' 모드입니다.\n"
                "스토리에 진입한 상태에서 Gemini 번역 모드를 선택한 뒤 눌러 주세요.",
                parent=self,
            )

    def _on_apply_username(self) -> None:
        val = self.user_jp_var.get().strip() or "先生"
        self.user_jp_var.set(val)
        self.ctrl.apply_config_updates(username_jp=val)

    def _on_refresh_db(self) -> None:
        self.btn_refresh_db.configure(state="disabled", text="⏳ 업데이트 중...")

        def _done(ok: bool, msg: str) -> None:
            if not self.winfo_exists():
                return
            self.btn_refresh_db.configure(state="normal", text="🔄 일본어 원문 DB 최신화")
            if ok:
                messagebox.showinfo("원문 DB 최신화 완료", msg, parent=self)
            else:
                messagebox.showerror("원문 DB 최신화 실패", msg, parent=self)

        self.ctrl.refresh_db_async(on_done=_done)

    def _refresh_ui(self) -> None:
        if getattr(self, "ctrl", None) is None or not self.winfo_exists():
            return
        if self.ctrl.is_running:
            self.btn_toggle.configure(
                text="⏹ 자동 스토리 더빙 중지 (실행 중)",
                bg="#DC2626",
                activebackground="#B91C1C",
            )
        elif self.ctrl.is_starting:
            self.btn_toggle.configure(
                text="⏳ 준비 중...",
                bg="#D97706",
                activebackground="#B45309",
            )
        else:
            self.btn_toggle.configure(
                text="▶ 자동 스토리 더빙 켜기",
                bg="#2563EB",
                activebackground="#1D4ED8",
            )

        code, detail, vinfo = self.ctrl.status_summary
        dot = {
            "locked": "🟢",
            "scanning": "🔵",
            "waiting_game": "🟡",
            "starting": "⏳",
            "error": "🔴",
        }.get(code, "⚪")
        self.lbl_status.configure(text=f"상태: {dot} {detail}")
        self.lbl_voice_info.configure(text=f"현재 화자 / 보이스: {vinfo}")
        self.lbl_trans_status.configure(text=f"한국어 번역: {self.ctrl.translation_status}")

        # Sync dynamic custom web_models list from app.cfg cleanly
        app_cfg = self.ctrl._get_app_cfg()
        cur_choices = get_story_gemini_model_choices(app_cfg)
        if self.ctrl.cfg.gemini_model not in {c for c, _ in cur_choices}:
            cur_choices.append((self.ctrl.cfg.gemini_model, self.ctrl.cfg.gemini_model))
        new_labels = [lbl for _, lbl in cur_choices]
        if list(self.cb_gmodel.cget("values")) != new_labels:
            self._gmodel_label_by_code = dict(cur_choices)
            self._gmodel_code_by_label = {lbl: code for code, lbl in cur_choices}
            self.cb_gmodel.configure(values=new_labels)
        want_gm_lbl = self._gmodel_label_by_code.get(self.ctrl.cfg.gemini_model, cur_choices[0][1])
        if self.gmodel_var.get() != want_gm_lbl:
            self.gmodel_var.set(want_gm_lbl)

        kr_mode_on = self.ctrl.cfg.display_mode == DISPLAY_MODE_JP_RUBY_KO
        g_enabled = kr_mode_on and is_gemini_kr_source(self.ctrl.cfg.kr_source)
        eff_model, _eff_think = resolve_story_gemini_model_and_thinking(
            self.ctrl.cfg.gemini_model,
            self.ctrl.cfg.gemini_thinking_level,
            app_cfg,
        )
        think_enabled = g_enabled and (eff_model != "auto")
        self.cb_krsrc.configure(state="readonly" if kr_mode_on else "disabled")
        self.cb_gmodel.configure(state="readonly" if g_enabled else "disabled")
        self.cb_gthink.configure(state="readonly" if think_enabled else "disabled")
        self.btn_retranslate.configure(state="normal" if g_enabled else "disabled")

        if self.ctrl.is_updating_db:
            self.btn_refresh_db.configure(state="disabled", text="⏳ 업데이트 중...")
        else:
            self.btn_refresh_db.configure(state="normal", text="🔄 일본어 원문 DB 최신화")

        stats = self.ctrl.db.get_stats()
        if stats:
            self.lbl_db_stats.configure(
                text=f"원문 DB: 인연 {stats.get('favor_episodes', 0)}화 · 메인 {stats.get('main_episodes', 0)}화 ({stats.get('total_lines', 0):,}줄)"
            )
        else:
            self.lbl_db_stats.configure(text="원문 DB: 시작 시 자동 로드")
