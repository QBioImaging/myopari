"""Small Qt/magicgui helpers used by the segmentation widget."""

from magicgui import magic_factory
from napari.layers import Image
from qtpy.QtCore import QThread, Signal
from qtpy.QtWidgets import QFrame, QLabel, QVBoxLayout

ACCENT = "#1f9aad"  # the teal of the QBI logo
ACCENT_HOVER = "#27aec3"

# Colours are translucent greys, so that the same style works on napari's
# dark and light themes.
def tab_bar_style(text_color="#d8d8d8"):
    """Style of the tab bar, with the text colour of the napari theme.

    napari themes its widgets with a style sheet, not with the Qt palette,
    so the colour must be given: the palette text is dark on the dark theme.
    """
    return f"""
    QTabBar {{
        background: transparent;
    }}
    QTabBar::tab {{
        background: transparent;
        color: {text_color};
        border: none;
        border-bottom: 2px solid transparent;
        padding: 7px 14px;
        margin-right: 2px;
        min-height: 18px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        color: {text_color};
        border-bottom: 2px solid {ACCENT};
    }}
    QTabBar::tab:!selected {{
        color: {text_color};
    }}
    QTabBar::tab:hover:!selected {{
        border-bottom: 2px solid rgba(127, 127, 127, 0.5);
    }}
"""


def theme_text_color(viewer):
    """Text colour of the viewer's napari theme (light grey if unknown)."""
    try:
        from napari.utils.theme import get_theme

        return str(get_theme(viewer.theme).text)
    except Exception:
        return "#d8d8d8"


TAB_PANE_STYLE = f"""
    QTabWidget::pane {{
        border: none;
        background: transparent;
        top: -1px;
    }}

    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QWidget#content {{
        background: transparent;
    }}

    /* napari paints every QWidget solid; the layer picker (magicgui) must
       show the card behind it */
    QWidget#magicrow {{
        background: transparent;
    }}

    QFrame#card {{
        background: rgba(127, 127, 127, 0.10);
        border: 1px solid rgba(127, 127, 127, 0.28);
        border-radius: 8px;
    }}
    QLabel#cardTitle {{
        color: {ACCENT};
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    QLabel#appTitle {{
        font-size: 18px;
        font-weight: 700;
    }}
    QLabel#hint, QLabel#status {{
        color: #8a8f9a;
    }}
    QFrame#headerLine {{
        background: {ACCENT};
        max-height: 2px;
        border: none;
    }}

    QPushButton {{
        background: rgba(127, 127, 127, 0.16);
        border: 1px solid rgba(127, 127, 127, 0.38);
        border-radius: 6px;
        padding: 6px 12px;
    }}
    QPushButton:hover {{
        background: rgba(127, 127, 127, 0.28);
        border-color: {ACCENT};
    }}
    QPushButton:pressed {{
        background: rgba(127, 127, 127, 0.40);
    }}
    QPushButton:disabled {{
        color: rgba(127, 127, 127, 0.7);
        background: rgba(127, 127, 127, 0.08);
        border-color: rgba(127, 127, 127, 0.2);
    }}
    QPushButton#primary {{
        background: {ACCENT};
        border: 1px solid {ACCENT};
        color: white;
        font-weight: 600;
        padding: 8px 12px;
    }}
    QPushButton#primary:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton#primary:disabled {{
        background: rgba(31, 154, 173, 0.35);
        border-color: rgba(31, 154, 173, 0.35);
        color: rgba(255, 255, 255, 0.7);
    }}

    QComboBox {{
        min-width: 60px;
        border: 1px solid rgba(127, 127, 127, 0.45);
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 20px;
    }}
    QComboBox:hover {{
        border-color: {ACCENT};
    }}

    QProgressBar {{
        border: none;
        background: rgba(127, 127, 127, 0.25);
        border-radius: 3px;
        max-height: 6px;
    }}
    QProgressBar::chunk {{
        background: {ACCENT};
        border-radius: 3px;
    }}

    QFrame#chip {{
        background: rgba(31, 154, 173, 0.16);
        border: 1px solid rgba(31, 154, 173, 0.45);
        border-radius: 10px;
    }}
    QToolButton {{
        border: none;
        border-radius: 8px;
    }}
    QToolButton:hover {{
        background: rgba(127, 127, 127, 0.35);
    }}

    QPlainTextEdit#log {{
        background: rgba(127, 127, 127, 0.10);
        border: 1px solid rgba(127, 127, 127, 0.28);
        border-radius: 6px;
        padding: 6px;
        font-family: "DejaVu Sans Mono", "Consolas", "Menlo", monospace;
        font-size: 11px;
    }}
"""


def make_card(title, parent_layout):
    """A rounded group with a small title; returns its inner layout."""
    card = QFrame()
    card.setObjectName("card")
    outer = QVBoxLayout(card)
    outer.setContentsMargins(12, 10, 12, 12)
    outer.setSpacing(8)
    label = QLabel(title.upper())
    label.setObjectName("cardTitle")
    outer.addWidget(label)
    parent_layout.addWidget(card)
    return outer


def hint_label(text):
    """Small muted explanatory text."""
    label = QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(True)
    return label


class BarThread(QThread):
    """Thread used to update a progress bar.

    Computes a percent completion from value, min, max and emits it.

    Signals:
        progressChanged (int): Percentage (0-100).
    """

    progressChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.max = 1
        self.min = 0
        self.value = 1

    def run(self):
        percent = (self.value - self.min) / (self.max - self.min) * 100
        self.progressChanged.emit(int(percent))


@magic_factory
def choose_layer(image: Image):
    """Layer-selection helper used by magicgui."""
    pass  # TODO: substitute with a qtwidget without magic functions
