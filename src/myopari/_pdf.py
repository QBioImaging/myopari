"""PDF report writer (Qt only, no extra dependency)."""

import datetime
import html
import re

import numpy as np
from qtpy.QtCore import QMarginsF, QRectF, QSizeF, Qt, QUrl
from qtpy.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPageLayout,
    QPageSize,
    QPainter,
    QPdfWriter,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
    QTextDocumentFragment,
    QTextFormat,
    QTextTable,
)

from . import _report

AHA_WIDTH_PX = 580  # two sections fit one page; text width is ~680 px
FIGURE_WIDTH_PX = 300  # two images + padding must fit the 680 px text width
BASE_FONT = ("Helvetica", 11)
PDF_DPI = 96
FOOTER_PX = 30  # room for the page number
DEFAULT_COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
]
OVERLAY_ALPHA = 0.5

STYLE = """
<style>
  h1 { font-size: 20pt; margin-bottom: 0; }
  h2 { font-size: 15pt; margin-top: 14px; }
  th { background-color: #dfe8f0; text-align: left; }
  td, th { padding: 3px 8px; }
  .muted { color: #333333; }
</style>
"""


def middle_slice(data, frame=0, index=None):
    """Middle 2D slice of a 2D (y, x), 3D (z, y, x) or 4D (t, z, y, x) array.

    `index` picks another slice. Returns (slice, slice index or None).
    """
    data = np.asarray(data)
    if data.ndim == 4:
        data = data[min(frame, data.shape[0] - 1)]
    if data.ndim == 3:
        index = data.shape[0] // 2 if index is None else index
        return data[index], index
    return data, None


def _to_qimage(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width = rgb.shape[:2]
    image = QImage(
        rgb.data, width, height, 3 * width, QImage.Format_RGB888
    )
    return image.copy()  # own the memory: `rgb` is freed after return


def render_slice_images(image_slice, seg_slice, colors, spacing=(1.0, 1.0)):
    """Grayscale slice and the same slice with the segmentation on top.

    `colors` maps a label id to an (r, g, b) tuple, `spacing` is the pixel
    size (y, x) used to keep the aspect ratio. Returns two QImage.
    """
    gray = np.asarray(image_slice, dtype=np.float32)
    low, high = np.percentile(gray, [1, 99.5])
    if high <= low:
        high = low + 1.0
    gray = np.clip((gray - low) / (high - low), 0.0, 1.0) * 255.0
    plain = np.repeat(gray[..., np.newaxis], 3, axis=2)

    overlay = plain.copy()
    for label, color in colors.items():
        mask = np.asarray(seg_slice) == label
        if mask.any():
            overlay[mask] = (1 - OVERLAY_ALPHA) * overlay[mask] + (
                OVERLAY_ALPHA * np.asarray(color, dtype=np.float32)
            )

    height, width = gray.shape
    spacing_y, spacing_x = spacing
    aspect = (height * spacing_y) / (width * spacing_x)
    out_w = FIGURE_WIDTH_PX * 2
    out_h = max(1, round(out_w * aspect))

    return tuple(
        _to_qimage(arr).scaled(
            out_w, out_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
        )
        for arr in (plain, overlay)
    )


def _legend_html(entries):
    """Colour swatch + name for every (name, rgb) pair, as inline text."""
    items = [
        f'<span style="background-color:#{r:02x}{g:02x}{b:02x}">'
        f"&nbsp;&nbsp;&nbsp;&nbsp;</span>&nbsp;{html.escape(name)}"
        for name, (r, g, b) in entries
    ]
    return "&nbsp;&nbsp;&nbsp; ".join(items)


BANNER_WIDTH_PX = 678  # text width of the page (180 mm at 96 dpi)
BANNER_HEIGHT_PX = 100
BANNER_SCALE = 3  # rendered at 3x so it stays sharp in the PDF
BANNER_COLORS = ("#1f9aad", "#56c7bd")  # left -> right: teal of the logo


def _cropped_logo(path):
    """The logo with its original colours, cropped to the shapes (most of
    the file is white space)."""
    logo = QImage(path)
    if logo.isNull():
        return logo
    xs, ys = [], []
    for y in range(logo.height()):
        for x in range(logo.width()):
            colour = QColor(logo.pixel(x, y))
            if min(colour.red(), colour.green(), colour.blue()) < 225:
                xs.append(x)
                ys.append(y)
    if not xs:
        return logo
    return logo.copy(
        min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
    )


def banner_image():
    """Banner at the top of the report: a rounded bar with a colour
    gradient, the lab logo and name centred on it (as the banner of
    clinical CMR reports)."""
    scale = BANNER_SCALE
    width, height = BANNER_WIDTH_PX * scale, BANNER_HEIGHT_PX * scale
    image = QImage(width, height, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.TextAntialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)

    gradient = QLinearGradient(0, 0, width, 0)
    gradient.setColorAt(0, QColor(BANNER_COLORS[0]))
    gradient.setColorAt(1, QColor(BANNER_COLORS[1]))
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(gradient))
    painter.drawRoundedRect(QRectF(0, 0, width, height), 8 * scale, 8 * scale)

    # logo + text block, centred as a whole
    big = QFont(BASE_FONT[0], 1)
    big.setPixelSize(30 * scale)
    big.setBold(True)
    small = QFont(BASE_FONT[0], 1)
    small.setPixelSize(12 * scale)
    big_w = QFontMetrics(big).horizontalAdvance("Myopari")
    small_w = QFontMetrics(small).horizontalAdvance(_report.LAB_NAME)
    logo = _cropped_logo(_report.LOGO_PATH)
    # the logo keeps its colours: it sits on a white rounded plate
    plate_w = plate_h = 0
    pad = 10 * scale
    if not logo.isNull():
        logo_h = 34 * scale
        logo_w = logo_h * logo.width() / logo.height()
        plate_w, plate_h = logo_w + 2 * pad, logo_h + 2 * pad
    gap = 18 * scale if plate_w else 0
    text_w = max(big_w, small_w)
    left = (width - (plate_w + gap + text_w)) / 2
    if plate_w:
        plate = QRectF(left, (height - plate_h) / 2, plate_w, plate_h)
        painter.setBrush(QColor("white"))
        painter.drawRoundedRect(plate, 8 * scale, 8 * scale)
        painter.drawImage(
            QRectF(left + pad, plate.top() + pad, logo_w, logo_h), logo
        )
    painter.setPen(QColor("white"))
    text_left = left + plate_w + gap
    painter.setFont(big)
    painter.drawText(
        QRectF(text_left, 14 * scale, text_w, 40 * scale),
        Qt.AlignLeft | Qt.AlignVCenter,
        "Myopari",
    )
    painter.setFont(small)
    painter.drawText(
        QRectF(text_left, 54 * scale, text_w, 18 * scale),
        Qt.AlignLeft | Qt.AlignVCenter,
        _report.LAB_NAME,
    )
    painter.drawText(
        QRectF(text_left, 72 * scale, text_w, 18 * scale),
        Qt.AlignLeft | Qt.AlignVCenter,
        _report.LAB_URL.replace("https://", ""),
    )
    painter.end()
    return image


def _header_html():
    return (
        f'<p style="margin-bottom:6px"><img src="banner.png" '
        f'width="{BANNER_WIDTH_PX}" height="{BANNER_HEIGHT_PX}"></p>'
    )


CLINICAL_TITLE = "CLINICAL INFORMATION"
LABEL_COLOR = "#8a8a8a"


def _clinical_html(rows):
    """Patient-information block as in clinical CMR reports: a small bold
    upper-case title, label / value pairs in three columns (labels in
    grey) and a rule below."""
    if not rows:
        return ""
    cells = []
    for label, value in rows:
        cells.append(
            f'<td width="14%"><font color="{LABEL_COLOR}">'
            f"{html.escape(str(label))}</font></td>"
            f'<td width="19%">{html.escape(str(value))}</td>'
        )
    while len(cells) % 3:
        # &nbsp;: with empty cells Qt drops the rule below the table
        cells.append("<td>&nbsp;</td><td>&nbsp;</td>")
    body = "".join(
        "<tr>" + "".join(cells[i : i + 3]) + "</tr>"
        for i in range(0, len(cells), 3)
    )
    return (
        '<p style="margin-top:14px; margin-bottom:2px; font-size:12pt;">'
        f'<b><font color="#444444">{CLINICAL_TITLE}</font></b></p>'
        f'<table cellspacing="0" cellpadding="3" width="100%">{body}</table>'
        "<hr>"
    )


REPORT_TITLE = "Cardiac Segmentation Report"
FIGURE_TITLE = "Segmentation preview"


def _figure_html(figure, title=FIGURE_TITLE, prefix="slice"):
    """Heading + one table (images, caption, legend)."""
    caption = html.escape(figure["caption"])
    return (
        f"<h2>{html.escape(title)}</h2>"
        f'<table id="{prefix}_figure" cellspacing="6">'
        f'<tr><td align="center"><img src="{prefix}_plain.png" '
        f'width="{FIGURE_WIDTH_PX}"><br><b>Image</b></td>'
        f'<td align="center"><img src="{prefix}_overlay.png" '
        f'width="{FIGURE_WIDTH_PX}"><br><b>Segmentation</b></td></tr>'
        f'<tr><td colspan="2"><span class="muted">{caption}</span><br>'
        f'{_legend_html(figure["legend"])}</td></tr></table>'
    )


def _aha_html(index, aha):
    """Heading + a one-cell table (figure, caption) so it can be measured."""
    caption = html.escape(aha["caption"])
    width = aha.get("width", AHA_WIDTH_PX)
    return (
        f'<h2>{html.escape(aha["title"])}</h2>'
        '<table cellspacing="6"><tr><td>'
        f'<img src="aha_{index}.png" width="{width}"><br>'
        f'<span class="muted">{caption}</span></td></tr></table>'
    )


def _sections_html(sections):
    """One heading + table per section, rows shaded in turn.

    Columns NAME and VALUE; VALUE / HEIGHT and VALUE / BSA too when some
    row has indexed values (they need the height and weight).
    """
    gray = '<font color="#555555">{}</font>'
    parts = []
    for section in sections:
        rows = [tuple(row) for row in section["rows"]]
        indexed = any(len(row) > 2 for row in rows)
        heads = ["NAME", "VALUE"] + (
            ["VALUE / HEIGHT", "VALUE / BSA"] if indexed else []
        )
        head = "".join(
            f'<th bgcolor="#ffffff">{gray.format(h)}</th>' for h in heads
        )
        body = ""
        for i, row in enumerate(rows):
            row += ("",) * (len(heads) - len(row))
            cells = f'<td width="30%"><b>{gray.format(html.escape(str(row[0])))}</b></td>'
            cells += "".join(
                f"<td><b>{html.escape(str(v))}</b></td>" for v in row[1:]
            )
            colour = "#eeeeee" if i % 2 == 0 else "#ffffff"
            body += f'<tr bgcolor="{colour}">{cells}</tr>'
        parts.append(
            f'<h2>{html.escape(section["title"])}</h2>'
            '<table cellspacing="0" cellpadding="4" width="100%">'
            f'<tr bgcolor="#ffffff">{head}</tr>{body}</table>'
        )
    return "".join(parts)


def _strip_title(markdown):
    """Drop the LLM's own report title: the PDF already has one."""
    kept = [
        line
        for line in markdown.splitlines()
        if line.lstrip("# ").strip().lower() != REPORT_TITLE.lower()
        or not line.lstrip().startswith("#")
    ]
    text = "\n".join(kept).lstrip("\n")
    # a small model may run the items together: each "**Label:**" starts a
    # paragraph (markdown joins single newlines)
    label = r"(\*\*[A-Z][\w ]{2,30}:\*\*)"
    text = re.sub(r"(?<=\S)[ \t]+" + label, r"\n\n\1", text)  # same line
    return re.sub(r"(?<=[^\n])\n" + label, r"\n\n\1", text)  # next line


AHA_TEXT_MARK = "@@AHA_TEXT@@"
LLM_TEXT_MARK = "@@LLM_TEXT@@"
ORPHAN_PX = 90  # a heading chain needs this much room below it


def _insert_markdown(doc, mark, markdown):
    """Replace the paragraph holding `mark` with rendered markdown."""
    cursor = doc.find(mark)
    if cursor.isNull():
        return
    body = QTextDocument()
    body.setMarkdown(markdown)
    cursor.movePosition(QTextCursor.StartOfBlock)
    cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
    cursor.removeSelectedText()
    cursor.insertFragment(QTextDocumentFragment(body))


def _build_doc(report, break_before=()):
    """The report as a QTextDocument; `break_before` are block numbers."""
    doc = QTextDocument()
    doc.setDefaultFont(QFont(*BASE_FONT))
    parts = [
        STYLE,
        _header_html(),
        f"<h1>{REPORT_TITLE}</h1>",
        '<p class="muted">Generated '
        f"{datetime.datetime.now():%Y-%m-%d %H:%M}</p>",
    ]
    parts.append(_clinical_html(report.get("clinical") or []))
    figure = report.get("figure")
    lge_figure = report.get("lge_figure")  # second segmentation of the study
    if figure:
        title = FIGURE_TITLE + (" (CINE)" if lge_figure else "")
        parts.append(_figure_html(figure, title))
    if lge_figure:
        parts.append(
            _figure_html(lge_figure, FIGURE_TITLE + " (LGE)", prefix="lge")
        )
    parts.append(_sections_html(report.get("sections") or []))
    if report.get("llm_markdown"):
        # own paragraph (after a blank one): inserting the markdown at the
        # end of the document would merge its first heading into the last
        # paragraph above instead of starting a new line
        parts.append(f"<p>&nbsp;</p><p>{LLM_TEXT_MARK}</p>")
    # the AHA analysis closes the report
    aha_list = report.get("aha") or []
    for i, aha in enumerate(aha_list):
        parts.append(_aha_html(i, aha))
    if aha_list and report.get("aha_interpretation"):
        parts.append(f"<h2>AHA interpretation</h2><p>{AHA_TEXT_MARK}</p>")
    doc.setHtml("".join(parts))

    doc.addResource(
        QTextDocument.ImageResource,
        QUrl("banner.png"),
        banner_image(),
    )
    if figure:
        doc.addResource(
            QTextDocument.ImageResource,
            QUrl("slice_plain.png"),
            figure["image"],
        )
        doc.addResource(
            QTextDocument.ImageResource,
            QUrl("slice_overlay.png"),
            figure["overlay"],
        )

    if lge_figure:
        for name, key in (("lge_plain.png", "image"), ("lge_overlay.png", "overlay")):
            doc.addResource(
                QTextDocument.ImageResource, QUrl(name), lge_figure[key]
            )

    for i, aha in enumerate(aha_list):
        doc.addResource(
            QTextDocument.ImageResource, QUrl(f"aha_{i}.png"), aha["image"]
        )

    if aha_list and report.get("aha_interpretation"):
        _insert_markdown(doc, AHA_TEXT_MARK, report["aha_interpretation"])

    if report.get("llm_markdown"):
        _insert_markdown(
            doc, LLM_TEXT_MARK, _strip_title(report["llm_markdown"])
        )

    # page breaks found by an earlier layout pass (block numbers do not
    # change between passes: the content is the same)
    for number in break_before:
        fmt = QTextBlockFormat()
        fmt.setPageBreakPolicy(QTextFormat.PageBreak_AlwaysBefore)
        QTextCursor(doc.findBlockByNumber(number)).mergeBlockFormat(fmt)
    return doc


def _print(doc, path):
    """Paginate `doc` into the PDF at `path`.

    Pages are laid out here (not with QTextDocument.print, which adds
    hidden margins) so that the page height is known exactly. Returns the
    page body height in layout pixels.
    """
    writer = QPdfWriter(path)
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(15, 15, 15, 15), QPageLayout.Millimeter)
    writer.setResolution(PDF_DPI)
    rect = writer.pageLayout().paintRectPixels(PDF_DPI)
    width, height = rect.width(), rect.height()
    body_height = height - FOOTER_PX

    doc.documentLayout().setPaintDevice(writer)  # metrics at PDF_DPI
    doc.setDocumentMargin(0)
    doc.setPageSize(QSizeF(width, body_height))

    painter = QPainter(writer)
    painter.setFont(QFont(BASE_FONT[0], 9))
    pages = doc.pageCount()
    for page in range(pages):
        if page:
            writer.newPage()
        painter.save()
        painter.translate(0, -page * body_height)
        doc.drawContents(
            painter, QRectF(0, page * body_height, width, body_height)
        )
        painter.restore()
        painter.drawText(
            QRectF(0, body_height, width, FOOTER_PX),
            Qt.AlignRight | Qt.AlignVCenter,
            f"{page + 1} / {pages}",
        )
    painter.end()
    return body_height


def _split_titles(doc, page_height, titles):
    """Blocks of the titles whose heading and table are not on one page.

    Qt moves a table row that does not fit to the next page but leaves the
    heading behind (or cuts the table between rows); such a section is
    moved as a whole to a new page instead.
    """
    layout = doc.documentLayout()
    tables = [
        layout.frameBoundingRect(frame)
        for frame in doc.rootFrame().childFrames()
        if isinstance(frame, QTextTable)
    ]
    split = []
    for title in titles:
        cursor = doc.find(title)
        if cursor.isNull():
            continue
        top = layout.blockBoundingRect(cursor.block()).top()
        rect = next((r for r in tables if r.top() >= top), None)
        if rect is None:
            continue
        if int(top // page_height) != int((rect.bottom() - 1) // page_height):
            split.append(cursor.blockNumber())
    return split


def _content_rect(doc, block):
    """Layout rectangle of `block`, or of its whole table if it is in one."""
    table = QTextCursor(block).currentTable()
    layout = doc.documentLayout()
    if table is not None:
        return layout.frameBoundingRect(table), True
    return layout.blockBoundingRect(block), False


def _stranded_headings(doc, page_height):
    """Blocks of heading chains that are separated from their content.

    A chain is consecutive headings (e.g. "Summary of Findings" followed
    by "Segmentation Results"). It is stranded if its content (the next
    paragraph, or the whole table) does not start on the chain's page, if
    that table is cut by a page break although it would fit one page, or if
    only a few lines of room are left below it. It then starts a new page.
    """
    layout = doc.documentLayout()
    stranded = []
    block = doc.begin()
    while block.isValid():
        if block.blockFormat().headingLevel() <= 0:
            block = block.next()
            continue
        first = last = block
        content = block.next()
        while content.isValid() and content.blockFormat().headingLevel() > 0:
            last, content = content, content.next()
        if content.isValid():
            head = layout.blockBoundingRect(first)
            page = int(head.top() // page_height)
            at_top = head.top() - page * page_height < 5
            rect, is_table = _content_rect(doc, content)
            first_page = int(rect.top() // page_height)
            end_page = int((rect.bottom() - 1) // page_height)
            room = (page + 1) * page_height - layout.blockBoundingRect(last).bottom()
            cut = is_table and end_page != first_page and rect.height() < page_height
            if not at_top and (first_page != page or cut or room < ORPHAN_PX):
                stranded.append(first.blockNumber())
        block = content
    return stranded


def _paginate(path, report):
    """Print the PDF, moving sections to new pages where needed.

    Returns (doc, page_height) of the final layout.
    """
    figure_titles = (
        [f"{FIGURE_TITLE} (CINE)", f"{FIGURE_TITLE} (LGE)"]
        if report.get("lge_figure")
        else [FIGURE_TITLE]
    )
    titles = (
        figure_titles
        + [s["title"] for s in report.get("sections") or []]
        + [a["title"] for a in report.get("aha") or []]
    )
    break_before = []
    for _ in range(8):  # moving one section can push the next over a page
        doc = _build_doc(report, break_before)
        page_height = _print(doc, path)
        found = _split_titles(doc, page_height, titles) + _stranded_headings(
            doc, page_height
        )
        new = [n for n in dict.fromkeys(found) if n not in break_before]
        if not new:
            return doc, page_height
        break_before += new
    doc = _build_doc(report, break_before)  # out of passes
    return doc, _print(doc, path)


def write_pdf(path, report):
    """Write the PDF.

    `report` keys: ``info`` [(key, value)], ``figure`` (or None) with
    ``image``/``overlay`` QImage, ``caption`` and ``legend``; ``lge_figure``
    (same, optional) the LGE segmentation of the same study;
    ``aha`` (list, may be empty) of sections with ``title``, ``image``
    (QImage), ``caption`` and optionally ``width`` in px;
    ``aha_interpretation`` (markdown from the LLM, or empty);
    ``sections`` (list of {"title", "rows": [(name, value)]}: the results
    tables);  ``llm_markdown`` (str or
    None, the LLM's clinical interpretation, after the results tables).
    The AHA sections come last.

    The figures and the results table are never split by a page break, and
    no heading is left alone at the bottom of a page: such a section
    starts on a new page.
    """
    _paginate(path, report)
