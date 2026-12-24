"""Page layout of the PDF: a heading must stay with its content."""

import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtGui import QGuiApplication  # noqa: E402

from myopari import _pdf  # noqa: E402

APP = QGuiApplication.instance() or QGuiApplication([])

MARKDOWN = """### Clinical Information
{patient}

### Summary of Findings
#### Segmentation Results

| Cardiac Structure | Measurement | Value |
| :--- | :--- | :--- |
| **Left Ventricle** | Volume (ED) | 224.32 mL |
| | Volume (ES) | 162.31 mL |
| | Ejection Fraction (EF) | 27.65 % |
| **Right Ventricle** | Volume (ED) | 129.09 mL |
| | Volume (ES) | 65.81 mL |
| | Ejection Fraction (EF) | 49.02 % |
| **Myocardium** | Volume (ED) | 126.43 mL |
| | Volume (ES) | 131.46 mL |
| | Mass (ED) | 132.75 g |
| | Mass (ES) | 138.03 g |

#### Clinical Interpretation
**Cardiac Status:** {text}

**Risk Factors:** {text}

**Clinical Implications:** {text}
"""
SENTENCE = "The measurements are consistent with the known diagnosis. "


def report(extra_rows, patient_sentences):
    return {
        "clinical": [("Row %d" % i, "x") for i in range(extra_rows)] or [("a", "b")],
        "figure": None,
        "aha": [],
        "aha_interpretation": "",
        "sections": [{"title": "Left ventricle (LV)", "rows": [("LV EDV", "1 mL")]}],
        "llm_markdown": MARKDOWN.format(
            patient=SENTENCE * patient_sentences, text=SENTENCE * 6
        ),
    }


def heading_chains(doc, page_height):
    """(heading, page of the heading, first and last page of its content,
    whether it must stay whole) for each chain of consecutive headings; the
    content is the next block or table. Only a table must stay whole: a
    paragraph may continue on the next page."""
    layout = doc.documentLayout()
    chains = []
    block = doc.begin()
    while block.isValid():
        if block.blockFormat().headingLevel() <= 0:
            block = block.next()
            continue
        first, content = block, block.next()
        while content.isValid() and content.blockFormat().headingLevel() > 0:
            content = content.next()
        if content.isValid():
            rect, is_table = _pdf._content_rect(doc, content)
            chains.append(
                (
                    first.text(),
                    int(layout.blockBoundingRect(first).top() // page_height),
                    int(rect.top() // page_height),
                    int((rect.bottom() - 1) // page_height),
                    is_table and rect.height() < page_height,
                )
            )
        block = content
    return chains


def test_no_heading_is_left_behind_its_content():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "report.pdf")
        for rows in range(0, 40, 2):
            for sentences in (3, 12):
                doc, height = _pdf._paginate(path, report(rows, sentences))
                for title, head, start, end, fits in heading_chains(doc, height):
                    where = f"{title!r} (rows={rows}, sentences={sentences})"
                    assert head == start, f"content of {where} on another page"
                    assert not fits or start == end, f"table of {where} is cut"


def test_the_pdf_is_written():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "report.pdf")
        _pdf.write_pdf(path, report(3, 3))
        with open(path, "rb") as f:
            assert f.read(5) == b"%PDF-"


def test_llm_items_run_together_become_paragraphs():
    text = (
        "## Clinical Interpretation\n"
        "**Cardiac Status:** EF low. **Structural Assessment:** big.\n"
        "**Risk Factors:** DCM."
    )
    out = _pdf._strip_title(text)
    for label in ("Structural Assessment", "Risk Factors"):
        assert f"\n\n**{label}:**" in out
    assert _pdf._strip_title("Total **mL:** x") == "Total **mL:** x"


def test_two_previews_for_a_cine_and_lge_study():
    from qtpy.QtGui import QImage, QColor

    def preview():
        image = QImage(60, 60, QImage.Format_RGB888)
        image.fill(QColor("gray"))
        return {
            "image": image,
            "overlay": image,
            "legend": [("1: Left ventricle", (255, 0, 0))],
            "caption": "Middle slice 5/11.",
        }

    base = report(3, 3)
    base.update(figure=preview(), lge_figure=preview())
    base["sections"].append(
        {"title": "Late gadolinium enhancement (LGE, single phase)", "rows": [("Scar volume", "0 mL")]}
    )
    html = _pdf._build_doc(base).toPlainText()
    assert "Segmentation preview (CINE)" in html and "Segmentation preview (LGE)" in html
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "report.pdf")
        doc, height = _pdf._paginate(path, base)
        for title, head, start, end, fits in heading_chains(doc, height):
            assert head == start and (not fits or start == end), title
        _pdf.write_pdf(path, base)
        with open(path, "rb") as f:
            assert f.read(5) == b"%PDF-"
    one = report(3, 3)
    one.update(figure=preview())
    assert "(CINE)" not in _pdf._build_doc(one).toPlainText()
