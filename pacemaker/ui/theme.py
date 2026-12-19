from dataclasses import dataclass

# Clinical dark palette (high contrast for classroom projectors and laptops)
BG_WINDOW = "#0A0F16"
BG_CARD = "#101722"
BG_SUBCARD = "#151E2B"
BG_VIEWPORT = "#070B10"
BORDER_SUBTLE = "#1F2B3D"
BORDER_STRONG = "#2D3D54"

TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

ACCENT_REAL = "#10B981"
ACCENT_FAKE = "#EF4444"
ACCENT_INFO = "#38BDF8"
ACCENT_WARN = "#F59E0B"

ROI_STYLES: dict[str, tuple[tuple[int, int, int], str]] = {
    "forehead": ((248, 189, 56), "FOREHEAD"),
    "left_cheek": ((129, 185, 16), "L-CHEEK"),
    "right_cheek": ((129, 185, 16), "R-CHEEK"),
}

APP_STYLESHEET = f"""
QMainWindow {{
    background-color: {BG_WINDOW};
}}
QLabel {{
    color: {TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Roboto", sans-serif;
}}
QFrame#panelCard {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 14px;
}}
QFrame#metricCard {{
    background-color: {BG_SUBCARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
}}
QFrame#evidenceCard {{
    background-color: {BG_SUBCARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
}}
QPushButton {{
    background-color: {BG_SUBCARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: #1C293B;
    border-color: {ACCENT_REAL};
}}
QPushButton:disabled {{
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
    background-color: {BG_CARD};
}}
QPushButton#demoChip {{
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
    border-radius: 6px;
    background-color: #121B28;
    border: 1px solid {BORDER_SUBTLE};
    color: {TEXT_SECONDARY};
}}
QPushButton#demoChip:hover {{
    color: {TEXT_PRIMARY};
    border-color: {ACCENT_INFO};
    background-color: #182536;
}}
QProgressBar {{
    background-color: #0D141F;
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {ACCENT_INFO};
    border-radius: 3px;
}}
"""


def active_button_style(accent_hex: str) -> str:
    return (
        f"background-color: {accent_hex}; color: #061014; "
        f"border: 1px solid {accent_hex}; font-weight: 700;"
    )


@dataclass(frozen=True)
class VerdictTheme:
    background: str
    border: str
    title_color: str
    badge_bg: str
    badge_fg: str
    description_color: str = TEXT_SECONDARY


THEME_IDLE = VerdictTheme(BG_SUBCARD, BORDER_STRONG, TEXT_PRIMARY, "#1F2937", TEXT_SECONDARY)
THEME_STREAM_DONE = VerdictTheme(BG_SUBCARD, BORDER_STRONG, TEXT_SECONDARY, "#1F2937", TEXT_SECONDARY)
THEME_SEARCHING = VerdictTheme("#1F1809", ACCENT_WARN, ACCENT_WARN, "#3B2B0D", ACCENT_WARN)
THEME_CALIBRATING = VerdictTheme("#0B1D2C", ACCENT_INFO, ACCENT_INFO, "#12344D", ACCENT_INFO)
THEME_REAL = VerdictTheme("#072219", ACCENT_REAL, ACCENT_REAL, "#0D3D2C", "#34D399")
THEME_FAKE = VerdictTheme("#260C10", ACCENT_FAKE, ACCENT_FAKE, "#45141B", "#FCA5A5")
