"""End-to-end test of the report pipeline, without clicking in napari.

It drives the real ``SegmentationWidget`` the way a user would:

1. load a 4D short-axis image,
2. segment it with the NATA-Net CINE SAX model,
3. add the patient information file (``Info.cfg``),
4. create the report with the LLM text and the LLM reading of the AHA plots,
5. save the PDF.

Run it from anywhere (needs the ONNX models and, for the LLM, the
cached Gemma 4 files or an internet connection the first time):

    python tests/pipeline_test.py
    python tests/pipeline_test.py --no-llm          # segmentation + PDF only
    python tests/pipeline_test.py --no-lge          # CINE only, no LGE image
    python tests/pipeline_test.py --lge other_lge.nii.gz   # another LGE image

By default the LGE image is data/ABC_nii/SAX_LGE_sample100001.nii.gz, so the
report combines the CINE and the LGE segmentations.
    python tests/pipeline_test.py --image data/ACDC2017_test/patient101_4d.nii.gz \
        --info data/ACDC2017_test/Info.cfg --output reports/out.pdf

Use only de-identified data. The PDF goes to ``reports/``: do not commit it
unless it is an intentional example.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_IMAGE = ROOT / "data/ABC_nii/SAX_CINE_sample1_4D.nii.gz"
DEFAULT_LGE = ROOT / "data/ABC_nii/SAX_LGE_sample1.nii.gz"
DEFAULT_INFO = ROOT / "data/ABC_nii/info_patient_sample1.txt"
DEFAULT_OUTPUT = ROOT / "reports/abc_sample_1.pdf"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument(
        "--info",
        type=Path,
        nargs="*",
        default=[DEFAULT_INFO],
        help="patient information files (.cfg, .txt, .md)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--print-report",
        action="store_true",
        help="print the plain-text report (what the LLM receives)",
    )
    parser.add_argument(
        "--lge",
        type=Path,
        default=DEFAULT_LGE,
        help="LGE SAX image, also segmented with NATA-Net LGE SAX; the report "
        "combines the CINE and the LGE segmentations (default: %(default)s)",
    )
    parser.add_argument(
        "--no-lge",
        action="store_true",
        help="skip the LGE image (CINE only)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="skip the LLM text and the LLM reading of the AHA plots",
    )
    parser.add_argument(
        "--no-aha-llm",
        action="store_true",
        help="use the LLM for the report text only, not for the AHA plots",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800,
        help="seconds to wait for the segmentation (default 1800)",
    )
    return parser.parse_args()


def load_image(viewer, path):
    """Add the image to the viewer as the plugin does (ITK keeps spacing)."""
    import itk
    from itk_napari_conversion import image_layer_from_image

    layer = image_layer_from_image(itk.imread(str(path)))
    layer.name = path.name.removesuffix(".gz")
    return viewer.add_layer(layer)


def wait_for_segmentation(widget, timeout):
    """Process Qt events until the Segment button is enabled again."""
    from qtpy.QtWidgets import QApplication

    start = time.time()
    while not widget.segment_button.isEnabled():
        if time.time() - start > timeout:
            raise TimeoutError(f"segmentation took more than {timeout} s")
        QApplication.processEvents()
        time.sleep(0.05)
    for _ in range(20):  # let the "returned" callback add the layer
        QApplication.processEvents()


def main():
    args = parse_args()
    if args.no_lge:
        args.lge = None
    for path in [args.image, *args.info]:
        if not path.exists():
            sys.exit(f"File not found: {path}")

    import napari

    from myopari import _pdf
    from myopari._segmentation_widget import SegmentationWidget
    from myopari.processors.SEGProcessor import SegModel

    viewer = napari.Viewer(show=False)
    widget = SegmentationWidget(viewer)
    viewer.window.add_dock_widget(widget, name="myopari")

    # 1. input image
    layer = load_image(viewer, args.image)
    widget.choose_layer_widget_segmentation.image.value = layer
    widget.select_layer_segmentation()
    print(f"Image {layer.name}: shape {layer.data.shape}, scale {layer.scale}")

    # 2. segmentation with NATA-Net CINE SAX
    if widget._get_current_model_key() != SegModel.NATA_NET_CINE_SAX.name:
        sys.exit("The model is not NATA-Net CINE SAX; it is the widget default")
    widget.segment_button.click()
    wait_for_segmentation(widget, args.timeout)
    if widget.segmentation_layer_name not in viewer.layers:
        sys.exit("Segmentation failed:\n" + widget.report_chat_box.toPlainText())
    print("Segmentation layer:", widget.segmentation_layer_name)

    # 2b. the LGE of the same patient: the report combines both segmentations
    if args.lge:
        if not args.lge.exists():
            sys.exit(f"File not found: {args.lge}")
        lge_layer = load_image(viewer, args.lge)
        widget.choose_layer_widget_segmentation.image.value = lge_layer
        widget.select_layer_segmentation()
        widget.segmentation_model.combo.setCurrentIndex(
            SegModel.NATA_NET_LGE_SAX.value
        )
        if widget._get_current_model_key() != SegModel.NATA_NET_LGE_SAX.name:
            sys.exit("Could not select the NATA-Net LGE SAX model")
        first_seg = widget.segmentation_layer_name
        widget.segment_button.click()
        wait_for_segmentation(widget, args.timeout)
        if widget.segmentation_layer_name == first_seg:
            sys.exit("LGE segmentation failed:\n" + widget.report_chat_box.toPlainText())
        print("LGE segmentation layer:", widget.segmentation_layer_name)

    # 3. patient information
    widget.external_info_files = [str(p) for p in args.info]
    widget._refresh_info_files()

    # 4. report: the same code as the "Create report" button
    use_llm = not args.no_llm
    widget.use_llm_for_report.sbox.setChecked(use_llm)
    widget.use_llm_for_aha.sbox.setChecked(use_llm and not args.no_aha_llm)
    print(
        "LLM for report:",
        widget.use_llm_for_report.val,
        "| LLM for AHA:",
        widget.use_llm_for_aha.val,
    )
    widget.create_report()
    report = getattr(widget, "latest_pdf_report", None)
    if not report:
        sys.exit("No report was created:\n" + widget.report_chat_box.toPlainText())

    # 5. PDF (what "Save report (PDF)" writes, without the file dialog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _pdf.write_pdf(str(args.output), report)
    if args.print_report:
        print("----- report text -----")
        print(widget.latest_report)
        print("-----------------------")
    print("Sections:", [s["title"] for s in report["sections"]])
    print("LGE preview:", report.get("lge_figure") is not None)
    print(f"AHA sections: {[a['title'] for a in report['aha']]}")
    print(f"AHA interpretation: {len(report['aha_interpretation'])} characters")
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
