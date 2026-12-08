"""
Screen Vision & Offline Economics Study Board package (`src.screen_vision`).
----------------------------------------------------------------------------
Included in Public Core releases (`RELEASE_SRC_SUBDIRS`) with zero extra pip dependencies.
"""

from __future__ import annotations

from src.screen_vision.config import (
    DEFAULT_SCREEN_VISION_CONFIG,
    DEFAULT_SENSITIVE_PATTERNS,
    SCREEN_VISION_CFG_FILENAME,
    get_screen_vision_config_path,
    load_screen_vision_config,
    sanitize_screen_vision_config,
    save_screen_vision_config,
)
from src.screen_vision.global_hotkeys import (
    DEFAULT_HOTKEYS,
    GlobalHotkeyManager,
)
from src.screen_vision.watcher import ScreenWatcher
from src.screen_vision.win_capture import (
    CaptureFrame,
    MonitorInfo,
    WindowInfo,
    capture_monitor_jpeg,
    capture_target,
    capture_window_jpeg,
    compute_frame_diff,
    find_window_by_hint,
    get_foreground_window_info,
    is_privacy_sensitive,
    is_sensitive_window,
    list_capturable_windows,
    list_monitors,
    set_window_exclude_from_capture,
)

SCREEN_VISION_AVAILABLE = True


def is_screen_vision_available() -> bool:
    """Return True when the local-only `src.screen_vision` package is present."""
    return bool(SCREEN_VISION_AVAILABLE)


__all__ = [
    "SCREEN_VISION_AVAILABLE",
    "is_screen_vision_available",
    # config
    "SCREEN_VISION_CFG_FILENAME",
    "DEFAULT_SENSITIVE_PATTERNS",
    "DEFAULT_SCREEN_VISION_CONFIG",
    "get_screen_vision_config_path",
    "sanitize_screen_vision_config",
    "load_screen_vision_config",
    "save_screen_vision_config",
    # win_capture
    "MonitorInfo",
    "WindowInfo",
    "CaptureFrame",
    "list_monitors",
    "list_capturable_windows",
    "get_foreground_window_info",
    "is_sensitive_window",
    "is_privacy_sensitive",
    "capture_monitor_jpeg",
    "capture_window_jpeg",
    "find_window_by_hint",
    "capture_target",
    "compute_frame_diff",
    "set_window_exclude_from_capture",
    # global_hotkeys
    "DEFAULT_HOTKEYS",
    "GlobalHotkeyManager",
    # watcher
    "ScreenWatcher",
]

# Optional guarded re-exports from companion visual modules
try:
    from src.screen_vision.prompts import (
        SCREEN_MODES,
        SCREEN_MODE_CAPTURE_PROFILES,
        SCREEN_MODE_LABELS,
        STUDY_VISUAL_END_TAG,
        STUDY_VISUAL_START_TAG,
        StudyVisualStreamFilter,
        build_screen_turn_addon,
        parse_study_visual_json,
        strip_study_visual_blocks,
    )

    __all__.extend(
        [
            "SCREEN_MODES",
            "SCREEN_MODE_LABELS",
            "SCREEN_MODE_CAPTURE_PROFILES",
            "STUDY_VISUAL_START_TAG",
            "STUDY_VISUAL_END_TAG",
            "build_screen_turn_addon",
            "parse_study_visual_json",
            "strip_study_visual_blocks",
            "StudyVisualStreamFilter",
        ]
    )
except ImportError:
    pass

try:
    from src.screen_vision.study_board import (
        EconomicsStudyBoard,
        latex_to_mathml,
        render_econ_graph_svg,
        render_payoff_matrix_html,
        render_study_card_html,
    )

    __all__.extend(
        [
            "latex_to_mathml",
            "render_econ_graph_svg",
            "render_payoff_matrix_html",
            "render_study_card_html",
            "EconomicsStudyBoard",
        ]
    )
except ImportError:
    pass

try:
    from src.screen_vision.mini_overlay import MiniSubtitleOverlay

    __all__.append("MiniSubtitleOverlay")
except ImportError:
    pass
