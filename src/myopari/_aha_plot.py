"""AHA 17-segment figure drawn with Qt (no matplotlib dependency)."""

import numpy as np
from qtpy.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from qtpy.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)

from ._pdf import _to_qimage
from .processors.aha import GROUPS

WIDTH, HEIGHT = 1600, 1060
BULLSEYE_FONT_PX = 32
LEVELS = ("basal", "mid", "apical")  # the apex cap (17) is not shown
RADII = {"basal": (0.75, 1.0), "mid": (0.5, 0.75), "apical": (0.25, 0.5)}
OVERLAY_ALPHA = 0.7
CROP_PAD = 30  # px around the myocardium in the slice panels

# matplotlib "tab20", the colours of the segments
TAB20 = [
    "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
    "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
    "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
    "#17becf", "#9edae5",
]  # fmt: skip


def _rgb(hex_color):
    color = QColor(hex_color)
    return color.red(), color.green(), color.blue()


def segment_color(number):
    """RGB of AHA segment `number` (1-17)."""
    return _rgb(TAB20[(number - 1) % 20])


def _font(pixels, bold=False):
    font = QFont("Helvetica")
    font.setPixelSize(pixels)
    font.setBold(bold)
    return font


def _outlined_text(painter, x, y, text, font, fill, outline, width=5):
    """Text centred on (x, y) with a halo."""
    metrics = QFontMetricsF(font)
    path = QPainterPath()
    path.addText(
        x - metrics.horizontalAdvance(text) / 2,
        y + (metrics.ascent() - metrics.descent()) / 2,
        font,
        text,
    )
    painter.setPen(QPen(QColor(outline), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(path)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(fill))
    painter.drawPath(path)


def _centred_text(painter, rect, text, font, color="black"):
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(rect, Qt.AlignHCenter | Qt.AlignVCenter | Qt.TextWordWrap, text)


def _slice_panel(painter, box, gray, label, title):
    """One cropped slice with the segment overlay, numbers and a title."""
    gray = np.asarray(gray, np.float32)
    low, high = np.percentile(gray, [1, 99.5])
    gray = np.clip((gray - low) / max(high - low, 1e-6), 0, 1) * 255.0
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for k in np.unique(label[label > 0]):
        mask = label == k
        rgb[mask] = (1 - OVERLAY_ALPHA) * rgb[mask] + OVERLAY_ALPHA * np.array(
            segment_color(int(k)), np.float32
        )
    image = _to_qimage(rgb)

    title_h = 84
    _centred_text(
        painter,
        QRectF(box.x(), box.y(), box.width(), title_h),
        title,
        _font(28),
    )
    area = QRectF(box.x(), box.y() + title_h, box.width(), box.height() - title_h)
    scale = min(area.width() / image.width(), area.height() / image.height())
    target = QRectF(
        area.center().x() - image.width() * scale / 2,
        area.center().y() - image.height() * scale / 2,
        image.width() * scale,
        image.height() * scale,
    )
    painter.drawImage(target, image)
    for k in np.unique(label[label > 0]):
        y, x = np.nonzero(label == k)
        _outlined_text(
            painter,
            target.x() + (x.mean() + 0.5) * scale,
            target.y() + (y.mean() + 0.5) * scale,
            str(int(k)),
            _font(34, bold=True),
            "white",
            "black",
            4,
        )


def _bullseye(
    painter, centre, radius, colors, texts, text_colors=None, font_px=BULLSEYE_FONT_PX
):
    """AHA bullseye of the segments 1-16: base outside, segment 1 on top,
    numbered counter-clockwise, an empty circle in the centre (the apex
    cap, segment 17, is not shown, as in clinical CMR reports).

    With `text_colors` the numbers are plain text in these colours,
    otherwise black with a white halo.
    """
    cx, cy = centre
    text_font = _font(font_px)

    def label(x, y, index):
        if text_colors is None:
            _outlined_text(painter, x, y, texts[index], text_font, "black", "white", 6)
        else:
            _centred_text(
                painter,
                QRectF(x - 60, y - 24, 120, 48),
                texts[index],
                text_font,
                text_colors[index],
            )

    thin, thick = QPen(QColor("black"), 2), QPen(QColor("black"), 6)

    def ring_rect(frac):
        r = radius * frac
        return QRectF(cx - r, cy - r, 2 * r, 2 * r)

    septum_edges = []  # drawn last so neighbouring fills do not hide them
    for name, n_seg, offset in GROUPS:
        r0, r1 = RADII[name]
        width = 360.0 / n_seg
        for i in range(n_seg):
            centre_angle = 90 + i * width
            start = centre_angle - width / 2
            path = QPainterPath()
            path.arcMoveTo(ring_rect(r1), start)
            path.arcTo(ring_rect(r1), start, width)
            path.arcTo(ring_rect(r0), start + width, -width)
            path.closeSubpath()
            painter.setPen(thin)
            painter.setBrush(QColor(*colors[offset + i]))
            painter.drawPath(path)

            mid = np.radians(centre_angle)
            rm = radius * (r0 + r1) / 2
            label(cx + rm * np.cos(mid), cy - rm * np.sin(mid), offset + i)
            # thick edges mark the septum (RV insertion points)
            if (i in (0, 2)) if n_seg == 6 else (i in (0, 1)):
                edge = np.radians(90 + (i + 0.5) * width)
                septum_edges.append((edge, r0, r1))

    painter.setPen(thin)
    painter.setBrush(QColor("white"))
    painter.drawEllipse(ring_rect(0.25))
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(QColor("black"), 7, Qt.SolidLine, Qt.FlatCap))
    for edge, r0, r1 in septum_edges:
        painter.drawLine(
            QPointF(cx + radius * r0 * np.cos(edge), cy - radius * r0 * np.sin(edge)),
            QPointF(cx + radius * r1 * np.cos(edge), cy - radius * r1 * np.sin(edge)),
        )
    for frac, pen in ((1.0, thick), (0.75, thin), (0.5, thin), (0.25, thin)):
        painter.setPen(pen)
        painter.drawEllipse(ring_rect(frac))


def render_aha_figure(aha, image_zyx=None):
    """AHA segment figure (slices and numbering) as a QImage.

    `aha` is the result of `processors.aha.compute_aha17`; `image_zyx` the
    matching grey-scale volume (z, y, x) or None (the mask is shown).
    """
    seg, info = aha["seg"], aha["info"]
    label = np.where(aha["label"] == 17, 0, aha["label"])  # no apex cap
    if image_zyx is not None:
        image = np.asarray(image_zyx, np.float32).transpose(1, 2, 0)
        image = image[..., ::-1] if aha["flip"] else image
    else:
        image = (seg > 0).astype(np.float32)

    used = list(info)
    ys, xs = np.nonzero((seg == 1)[..., used].any(-1))
    crop = (
        slice(max(ys.min() - CROP_PAD, 0), ys.max() + CROP_PAD),
        slice(max(xs.min() - CROP_PAD, 0), xs.max() + CROP_PAD),
    )
    groups = {}
    for s, inf in info.items():
        groups.setdefault(inf["group"], []).append(s)

    canvas = QImage(WIDTH, HEIGHT, QImage.Format_ARGB32_Premultiplied)
    canvas.fill(QColor("white"))
    painter = QPainter(canvas)
    painter.setRenderHints(
        QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform
    )

    margin, gap = 30, 30
    n_panels = len(LEVELS)
    panel_w = (WIDTH - 2 * margin - (n_panels - 1) * gap) / n_panels
    for j, level in enumerate(LEVELS):
        if level not in groups:
            continue
        slices = sorted(groups[level])
        s = slices[len(slices) // 2]  # middle slice of the level
        _slice_panel(
            painter,
            QRectF(margin + j * (panel_w + gap), 10, panel_w, 500),
            image[..., s][crop],
            label[..., s][crop],
            f"{level} (slice {s + 1}/{len(info)})\n"
            f"septum: {info[s]['source']}",
        )

    top = 530
    radius = 215
    _centred_text(
        painter, QRectF(0, top, WIDTH, 55), "AHA segments", _font(38)
    )
    _bullseye(
        painter,
        (WIDTH / 2, top + 60 + radius + 8),
        radius,
        [segment_color(k + 1) for k in range(17)],
        [str(k + 1) for k in range(17)],
    )
    painter.end()
    return canvas


# colour maps of the polar maps (as in clinical CMR software)
RED_GREEN = [
    (0.0, "#7f0000"), (0.2, "#e60000"), (0.4, "#ff9a00"),
    (0.55, "#ffff00"), (0.75, "#7ac000"), (1.0, "#006400"),
]  # fmt: skip
RED_BLUE = [(0.0, "#ff0000"), (0.5, "#9b1fa0"), (1.0, "#0000ff")]
NO_VALUE = (211, 211, 211)


def stops_color(stops, t):
    """RGB of a colour map given as (position, hex) stops at t in [0, 1]."""
    t = float(np.clip(t, 0.0, 1.0))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            a, b = np.array(_rgb(c0)), np.array(_rgb(c1))
            return tuple(int(round(v)) for v in a + (b - a) * (t - t0) / (t1 - t0))
    return _rgb(stops[-1][1])


def _text_color(rgb):
    """Black or white, whichever reads better on `rgb`."""
    r, g, b = rgb
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"


def _polar_colorbar(painter, rect, stops, vmin, vmax, unit):
    """Colour bar with the extreme values in boxes above and below."""
    steps = int(rect.height())
    for i in range(steps):
        painter.fillRect(
            QRectF(rect.x(), rect.y() + i, rect.width(), 1.5),
            QColor(*stops_color(stops, 1 - i / max(steps - 1, 1))),
        )
    painter.setPen(QPen(QColor("black"), 2))
    painter.setBrush(Qt.NoBrush)
    painter.drawRect(rect)
    font = _font(24)
    for value, y in ((vmax, rect.top() - 36), (vmin, rect.bottom() + 6)):
        box = QRectF(rect.center().x() - 70, y, 140, 30)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#eeeeee"))
        painter.drawRoundedRect(box, 4, 4)
        _centred_text(painter, box, f"{value:.2f} {unit}", font)


def _badge(painter, centre_x, y, text):
    font = _font(30)
    width = QFontMetricsF(font).horizontalAdvance(text) + 50
    box = QRectF(centre_x - width / 2, y, width, 52)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#555555"))
    painter.drawRoundedRect(box, 10, 10)
    _centred_text(painter, box, text, font, "white")


def _polar_map(painter, box, spec, length_mm):
    """One polar map: bullseye, colour bar, length badge and caption."""
    title, values, unit, stops, fixed, digits = spec
    values = np.asarray(values, float)
    finite = np.isfinite(values)
    if fixed is not None:
        vmin, vmax = fixed
    elif finite.any():
        vmin, vmax = float(values[finite].min()), float(values[finite].max())
        vmax = max(vmax, vmin + 0.01)
    else:
        vmin, vmax = 0.0, 1.0
    colors = [
        stops_color(stops, (v - vmin) / (vmax - vmin)) if np.isfinite(v) else NO_VALUE
        for v in values
    ]
    texts = [f"{v:.{digits}f}" if np.isfinite(v) else "n/a" for v in values]
    radius = 215
    cx, cy = box.x() + radius + 10, box.y() + radius + 45
    bar = QRectF(box.right() - 90, cy - radius + 25, 30, 2 * radius - 50)
    _bullseye(
        painter,
        (cx, cy),
        radius,
        colors,
        texts,
        [_text_color(c) for c in colors],
        font_px=27,
    )
    # black tick at the anterior RV insertion point
    angle = np.radians(150)
    painter.setPen(QPen(QColor("black"), 5, Qt.SolidLine, Qt.RoundCap))
    painter.drawLine(
        QPointF(cx + radius * 1.0 * np.cos(angle), cy - radius * 1.0 * np.sin(angle)),
        QPointF(cx + radius * 1.1 * np.cos(angle), cy - radius * 1.1 * np.sin(angle)),
    )
    _polar_colorbar(painter, bar, stops, vmin, vmax, unit)
    y = cy + radius + 22
    if length_mm:
        _badge(painter, cx, y, f"{length_mm:.1f} mm (AHA)")
    painter.setFont(_font(30))
    painter.setPen(QColor("black"))
    painter.drawText(
        QRectF(box.x(), y + 66, box.width() - 90, 90),
        Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
        title,
    )


POLAR_COLUMNS = 3
POLAR_CELL = QRectF(0, 0, 640, 690)


def render_polar_maps(maps, length_mm=None):
    """Polar maps, three per row, as a QImage.

    `maps` is a list of (title, 17 values, unit, colour stops, fixed
    (min, max) or None for the data range, decimals). NaN = no value.
    """
    columns = min(POLAR_COLUMNS, len(maps))
    rows = -(-len(maps) // POLAR_COLUMNS)
    cell_w, cell_h = POLAR_CELL.width(), POLAR_CELL.height()
    canvas = QImage(
        int(columns * cell_w), int(rows * cell_h), QImage.Format_ARGB32_Premultiplied
    )
    canvas.fill(QColor("white"))
    painter = QPainter(canvas)
    painter.setRenderHints(
        QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform
    )
    for k, spec in enumerate(maps):
        row, col = divmod(k, POLAR_COLUMNS)
        _polar_map(
            painter,
            QRectF(col * cell_w + 20, row * cell_h, cell_w - 20, cell_h),
            spec,
            length_mm,
        )
    painter.end()
    return canvas


def polar_map_specs(ed, es=None, thickening=None, motion=None):
    """The polar maps of the report: wall thickening and motion (4D only),
    then the wall thickness at end-diastole and end-systole."""
    specs = []
    if thickening is not None:
        specs.append(
            ("Wall Thickening Polar Map (%)", thickening, "%", RED_GREEN, (0.0, 100.0), 1)
        )
    if motion is not None:
        specs.append(
            ("Wall Motion Polar Map (mm)", motion, "mm", RED_GREEN, (0.0, 10.0), 1)
        )
    name = "Diastole" if es is not None else ""
    specs.append(
        (
            f"Wall Thickness {name} Polar Map (mm)".replace("  ", " "),
            ed["thickness"],
            "mm",
            RED_BLUE,
            None,
            1,
        )
    )
    if es is not None:
        specs.append(
            ("Wall Thickness Systole Polar Map (mm)", es["thickness"], "mm", RED_BLUE, None, 1)
        )
    return specs


def to_png_bytes(image):
    """PNG file content of a QImage."""
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    buffer.close()
    return bytes(data.data())
