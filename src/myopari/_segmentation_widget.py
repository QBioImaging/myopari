import os
from time import time

import napari
import numpy as np
from napari.layers import Image
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtGui import QPixmap, QTextCursor
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import _aha_plot, _llm, _pdf, _report
from ._ui_helpers import (
    ACCENT,
    TAB_PANE_STYLE,
    BarThread,
    choose_layer,
    hint_label,
    make_card,
    tab_bar_style,
    theme_text_color,
)
from ._widget import Combo_box, Settings
from .processors import (
    MODEL_DISPLAY_NAMES,
    EdgeDevice,
    SEG_module,
    SegModel,
)
from .processors import aha as aha_utils
from .processors.temporal_smoothing import temporal_smooth

INPUT_TYPES = {2: "2D", 3: "3D", 4: "4D"}


FORM_LABEL_WIDTH = 84  # same label column in the input and model forms


class SegmentationWidget(QTabWidget):

    name = "Segmentator"

    def __init__(self, viewer: napari.Viewer):
        self.viewer = viewer
        super().__init__()
        self.llm = None
        self.segmentation_layer_name = None
        self._segmentation_counts = {}
        # what made each segmentation layer (image, model) and the latest layer
        # of each kind (cine / lge): a report uses them, not the widget state
        self._seg_info = {}
        self._latest_by_kind = {}
        self.model_label_map = _report.load_model_label_map()
        self.setup_ui_segmentation()

        self.bar_thread_segmentation = BarThread(self)
        self.bar_thread_segmentation.progressChanged.connect(self.progressBar_segmentation.setValue)
        self.set_tab_style()

    # ------------------------------------------------------------------ UI
    def setup_ui_segmentation(self):
        # The content scrolls, so the widget also works in a small window
        # (an edge device may have a small screen).
        self.params_widget_basic = QWidget()
        self.params_widget_basic.setObjectName("content")
        self.segmentation_layout = QVBoxLayout(self.params_widget_basic)
        self.segmentation_layout.setContentsMargins(10, 10, 10, 10)
        self.segmentation_layout.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setWidget(self.params_widget_basic)
        self.addTab(scroll, "Myopari Segmentation")

        self._build_header(self.segmentation_layout)
        self._build_input_card(self.segmentation_layout)
        self._build_segmentation_card(self.segmentation_layout)
        self._build_report_card(self.segmentation_layout)
        self.segmentation_layout.addStretch(1)

    def _build_header(self, layout):
        row = QHBoxLayout()
        row.setSpacing(10)
        logo = QLabel()
        pixmap = QPixmap(_report.MYOPARI_LOGO_PATH)
        if not pixmap.isNull():
            logo.setPixmap(pixmap.scaledToHeight(48, Qt.SmoothTransformation))
        row.addWidget(logo)

        text = QVBoxLayout()
        text.setSpacing(0)
        title = QLabel("myopari")
        title.setObjectName("appTitle")
        subtitle = QLabel(
            f"Cardiac MRI segmentation and reporting &middot; "
            f'<a href="{_report.LAB_URL}" style="color:{ACCENT}">'
            f"{_report.LAB_NAME.split(',')[0]}</a>"
        )
        subtitle.setObjectName("hint")
        subtitle.setOpenExternalLinks(True)
        subtitle.setWordWrap(True)
        text.addWidget(title)
        text.addWidget(subtitle)
        row.addLayout(text, 1)
        layout.addLayout(row)

        line = QFrame()
        line.setObjectName("headerLine")
        line.setFixedHeight(2)
        layout.addWidget(line)

    def _build_input_card(self, layout):
        card = make_card("1  Input image", layout)
        self.choose_layer_widget_segmentation = choose_layer()
        self.choose_layer_widget_segmentation.call_button.visible = False
        # magicgui's own label is painted solid by napari: hide it and use a
        # plain form row, like in the segmentation card
        self.choose_layer_widget_segmentation.labels = False
        native = self.choose_layer_widget_segmentation.native
        for container in [native, *native.findChildren(QWidget, "magicgui.QWidget")]:
            container.setObjectName("magicrow")  # transparent, see the style
            if container.layout() is not None:  # no padding around the combo
                container.layout().setContentsMargins(0, 0, 0, 0)
                container.layout().setSpacing(0)
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        card.addLayout(form)
        self.add_magic_function(self.choose_layer_widget_segmentation, form, label="Layer")
        form.labelForField(native).setMinimumWidth(FORM_LABEL_WIDTH)
        self._make_shrinkable(native.findChildren(QComboBox))
        self._add_button(card, "Select image layer", self.select_layer_segmentation)
        self.input_status_label = QLabel("No image layer selected")
        self.input_status_label.setObjectName("status")
        self.input_status_label.setWordWrap(True)
        card.addWidget(self.input_status_label)

    def _build_segmentation_card(self, layout):
        self.createSettingsSegmentation(layout)

    def _build_report_card(self, layout):
        card = make_card("3  Report", layout)
        self.use_llm_for_report = Settings("Use LLM for report", dtype=bool, initial=False, layout=card)
        # separate: reading the AHA figures needs the ~1 GB vision file and
        # more time and memory, which an edge device may not have
        self.use_llm_for_aha = Settings(
            "Use LLM for AHA interpretation",
            dtype=bool,
            initial=False,
            layout=card,
        )
        self.use_llm_for_aha.sbox.setToolTip(
            "The LLM reads the AHA plots (needs a ~1 GB vision file, more "
            "time and memory). Leave it off on a small device."
        )
        card.addWidget(hint_label("The LLM options are slow on small devices; the PDF is " "complete without them."))

        self._add_button(
            card,
            "Choose patient info files",
            self.select_external_info_files,
        )
        self.selected_files_label = QLabel("No external info files selected")
        self.selected_files_label.setObjectName("status")
        self.selected_files_label.setWordWrap(True)
        card.addWidget(self.selected_files_label)
        self.info_files_layout = QVBoxLayout()
        self.info_files_layout.setSpacing(4)
        card.addLayout(self.info_files_layout)

        # stacked, so that the panel also fits a narrow dock
        self.create_report_button = self._add_button(card, "Create report", self.create_report, primary=True)
        self.save_report_button = self._add_button(card, "Save report (PDF)", self.save_report_to_pdf)

        # Chat-style log box showing report creation progress.
        log_title = QLabel("Log")
        log_title.setObjectName("hint")
        card.addWidget(log_title)
        self.report_chat_box = QPlainTextEdit()
        self.report_chat_box.setObjectName("log")
        self.report_chat_box.setReadOnly(True)
        self.report_chat_box.setPlaceholderText("Segmentation and report progress will appear here...")
        self.report_chat_box.setMinimumHeight(180)
        card.addWidget(self.report_chat_box)

    def createSettingsSegmentation(self, slayout):
        """The "2  Segmentation" card: model, options and the Segment button."""
        self.external_info_files = []
        card = make_card("2  Segmentation", slayout)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        card.addLayout(form)

        self.edge_device = Combo_box(
            "Edge device",
            initial=EdgeDevice.JETSON_NANO.value,
            choices=EdgeDevice,
            layout=form,
            write_function=self.set_segmentation_processor,
        )
        self.segmentation_model = Combo_box(
            "Model",
            initial=SegModel.NATA_NET_CINE_SAX.value,
            choices=SegModel,
            layout=form,
            write_function=self.set_segmentation_processor,
            display_names=MODEL_DISPLAY_NAMES,
        )
        for combo in (self.edge_device.combo, self.segmentation_model.combo):
            form.labelForField(combo).setMinimumWidth(FORM_LABEL_WIDTH)
        self._make_shrinkable([self.edge_device.combo, self.segmentation_model.combo])
        self.myo_only = Settings(
            "Myocardium only",
            dtype=bool,
            initial=False,
            layout=card,
            write_function=self.set_segmentation_processor,
        )

        self.segment_button = self._add_button(card, "Segment", self.volume_segmentation, primary=True)
        # busy indicator, only shown while the model runs
        self.progressBar_segmentation = QProgressBar()
        self.progressBar_segmentation.setTextVisible(False)
        self.progressBar_segmentation.setRange(0, 0)
        self.progressBar_segmentation.hide()
        card.addWidget(self.progressBar_segmentation)

    @staticmethod
    def _make_shrinkable(combos):
        """Let combo boxes get narrower than their longest item (the text is
        elided), so that the panel fits a narrow dock."""
        for combo in combos:
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)

    @staticmethod
    def _add_button(layout, text, callback, primary=False):
        button = QPushButton(text)
        button.setCursor(Qt.PointingHandCursor)
        if primary:
            button.setObjectName("primary")
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def add_magic_function(self, widget, _layout, label=None):
        """Attach a magicgui widget to the layout and auto-refresh layers.

        With a form layout and a `label` the widget becomes a labelled row.
        """
        self.viewer.layers.events.inserted.connect(widget.reset_choices)
        self.viewer.layers.events.removed.connect(widget.reset_choices)
        if isinstance(_layout, QFormLayout) and label:
            _layout.addRow(label, widget.native)
        else:
            _layout.addWidget(widget.native)

    def set_tab_style(self):
        self.setDocumentMode(True)
        self.setStyleSheet(TAB_PANE_STYLE)
        self._apply_theme()
        try:  # follow napari when the theme is switched
            self.viewer.events.theme.connect(self._apply_theme)
        except Exception:
            pass

    def _apply_theme(self, *args):
        """Tab text in the colour of the current napari theme."""
        self.tabBar().setStyleSheet(tab_bar_style(theme_text_color(self.viewer)))

    # ------------------------------------------------------------- logging
    def _scroll_log_to_end(self):
        bar = self.report_chat_box.verticalScrollBar()
        bar.setValue(bar.maximum())
        QApplication.processEvents()

    def _append_report_log(self, message):
        if not hasattr(self, "report_chat_box"):
            return
        self.report_chat_box.appendPlainText(str(message))
        self._scroll_log_to_end()

    def _append_report_stream(self, text):
        if not hasattr(self, "report_chat_box"):
            return
        self.report_chat_box.moveCursor(QTextCursor.End)
        self.report_chat_box.insertPlainText(str(text))
        self._scroll_log_to_end()

    # -------------------------------------------------------- segmentation
    def select_layer_segmentation(self, image: Image = None):
        """Store the chosen layer's info and start the processor.

        Accepts 2D, 3D (with more than one column) and 4D image layers.
        """
        image = self.choose_layer_widget_segmentation.image.value
        shape = image.data.shape
        input_type = INPUT_TYPES.get(len(shape))
        if input_type is None or (input_type == "3D" and shape[2] <= 1):
            print(f"Unsupported image shape: {shape}. " "Please select a 2D, 3D, or 4D image layer.")
            self.input_status_label.setText(f"Unsupported shape {shape}: select a 2D, 3D or 4D image.")
            return

        self.input_type = input_type
        self.image_data = {
            "name": image.name,
            "shape": shape,
            "scale": image.scale,
            "affine": image.affine,
            "metadata": image.metadata,
            "translate": image.translate,
        }
        print(*shape)
        if not hasattr(self, "h_segmentation"):
            self.start_segmentation_processor()
        print(f"Selected image layer: {image.name}")
        dims = " \u00d7 ".join(str(n) for n in shape)
        self.input_status_label.setText(f"\u2713 {image.name}  \u00b7  {dims}  \u00b7  {input_type}")

    def show_segmentation(self, image_values, fullname, **kwargs):
        scale = kwargs.get("scale", [1.0] * image_values.ndim)

        if "hold" in kwargs and fullname in self.viewer.layers:
            self.viewer.layers[fullname].data = image_values
        else:
            return self.viewer.add_labels(
                image_values,
                name=fullname,
                affine=kwargs.get("affine"),
                metadata=kwargs.get("metadata"),
                translate=kwargs.get("translate"),
                scale=scale,
            )

    def _register_segmentation(self, seg_name, image_name, model_key):
        """Remember which image and model made a segmentation layer."""
        entry = {"seg": seg_name, "image": image_name, "model_key": model_key}
        self._seg_info[seg_name] = entry
        kind = _report.STUDY_KIND.get(model_key)
        if kind:
            self._latest_by_kind[kind] = entry

    def volume_segmentation(self):
        if not hasattr(self, "image_data"):
            self._append_report_log("No input layer selected. Please select an image layer first.")
            return

        model_name = self.segmentation_model.text
        model_key = self._get_current_model_key()
        source_name = self.image_data["name"]
        self._append_report_log(f"Segmenting with {model_name}, please wait...")
        if not self.h_segmentation.weights_available():
            self._append_report_log(
                "First run: the model weights are being downloaded (internet needed), this can take a few minutes."
            )
        time_start = time()
        self.progressBar_segmentation.show()
        self.segment_button.setEnabled(False)

        def update_segmentation_image(stack):
            self._segmentation_finished()
            image_name = self.image_data["name"]
            count = self._segmentation_counts.get(image_name, 0) + 1
            self._segmentation_counts[image_name] = count
            self.segmentation_layer_name = f"segmentation_{image_name}_{count}"
            self._register_segmentation(self.segmentation_layer_name, source_name, model_key)
            self.show_segmentation(stack, fullname=self.segmentation_layer_name, **self.image_data)
            elapsed = time() - time_start
            print(f"Segmentation time: {elapsed:.4f} seconds")
            self._append_report_log(
                f"Segmentation completed in {elapsed:.1f} s. " f"Layer: {self.segmentation_layer_name}"
            )

        def segmentation_failed(exc):
            self._segmentation_finished()
            self._append_report_log(f"Segmentation failed: {exc}")

        @thread_worker(
            connect={
                "returned": update_segmentation_image,
                "errored": segmentation_failed,
            }
        )
        def _segmentation():
            volume = self.get_image()
            # Work on a (time, x, y, z) array whatever the input rank.
            if self.input_type == "2D":
                volume = volume[np.newaxis, np.newaxis, :, :]
            elif self.input_type == "3D":
                volume = volume[np.newaxis]
            seg_array = np.zeros_like(volume, dtype=np.uint8)
            # All phases are segmented together so that the SAX slice range is
            # the same for every phase.
            segs = self.h_segmentation.segment_sequence([volume[t].transpose(2, 1, 0) for t in range(volume.shape[0])])
            for t, seg in enumerate(segs):
                seg_array[t] = seg.transpose(2, 1, 0)
            if self.input_type == "2D":
                return seg_array[0, 0]
            if self.input_type == "3D":
                return seg_array[0]
            # Replace volume-outlier frames to stabilise ED/ES and LVEF.
            labels = [int(v) for v in np.unique(seg_array) if v > 0]
            return temporal_smooth(seg_array, labels)

        _segmentation()

    def _segmentation_finished(self):
        """Hide the busy bar and allow segmenting again."""
        self.progressBar_segmentation.hide()
        self.segment_button.setEnabled(True)

    def get_image(self):
        try:
            return self.viewer.layers[self.image_data["name"]].data
        except Exception:
            raise KeyError("Please select a valid image")

    def set_segmentation_processor(self, *args):
        if hasattr(self, "h_segmentation"):
            self.h_segmentation.model_name = self.segmentation_model.val
            self.h_segmentation.myo_only = self.myo_only.val
            self.h_segmentation.edge_device = self.edge_device.val

    def stop_segmentation_processor(self):
        if hasattr(self, "h_segmentation"):
            delattr(self, "h_segmentation")

    def start_segmentation_processor(self):
        """Initialize or reset the Segmentation Processor instance."""
        self.stop_segmentation_processor()
        print("Reset")
        self.h_segmentation = SEG_module()

    # -------------------------------------------------------------- report
    def _get_current_model_key(self):
        try:
            return SegModel(self.segmentation_model.val).name
        except Exception:
            return ""

    def _warn_missing(self, log_message, title, box_message):
        self._append_report_log(log_message)
        QMessageBox.warning(self, title, box_message)

    def _entry_layers(self, entry):
        """(segmentation layer, source image layer, label groups) of an entry."""
        seg_layer = self.viewer.layers[entry["seg"]]
        source_layer = self.viewer.layers[entry["image"]]
        label_groups = _report.get_label_groups(self.model_label_map, entry["model_key"])
        return seg_layer, source_layer, label_groups

    def _entry_result(self, entry, read_info):
        """`_report.build_report` of one segmentation entry."""
        seg_layer, source_layer, label_groups = self._entry_layers(entry)
        seg = seg_layer.data
        self._append_report_log(f"Using segmentation layer: {entry['seg']}")
        self._append_report_log(f"Segmentation shape: {seg.shape}")
        voxel_spacing = _report.get_voxel_spacing(source_layer, seg, fallback_layer=seg_layer)
        print("Voxel spacing used for volume calculation:", voxel_spacing)
        return _report.build_report(
            seg,
            voxel_spacing,
            label_groups,
            image_name=entry["image"],
            image_shape=source_layer.data.shape,
            seg_layer_name=entry["seg"],
            myo_only=self.myo_only.val,
            external_files=self.external_info_files,
            log=self._append_report_log,
            read_info=read_info,
        )

    def _layers_available(self, entry):
        return entry["seg"] in self.viewer.layers and entry["image"] in self.viewer.layers

    def create_report(self):
        self.report_chat_box.clear()
        self._append_report_log("Starting report creation...")

        try:
            if not hasattr(self, "image_data"):
                return self._warn_missing(
                    "No input layer selected. " "Please select an image layer first.",
                    "Missing input",
                    "Please select an image layer first.",
                )

            seg_name = self.segmentation_layer_name
            if not seg_name or seg_name not in self.viewer.layers:
                return self._warn_missing(
                    "No segmentation result found. Run segmentation first.",
                    "Missing segmentation",
                    "Please run segmentation before creating a report.",
                )

            # the image and model that made the segmentation, not whatever is
            # selected now
            entry = self._seg_info.get(seg_name) or {
                "seg": seg_name,
                "image": self.image_data["name"],
                "model_key": self._get_current_model_key(),
            }
            pair = _report.study_pair(entry["model_key"], self._latest_by_kind, self._layers_available)
            lge_entry = None
            if pair:
                entry, lge_entry = pair  # the CINE drives the report
                self._append_report_log(
                    "A CINE and an LGE segmentation exist: one combined "
                    f"report from {entry['seg']} (CINE) and "
                    f"{lge_entry['seg']} (LGE). Remove one of the layers "
                    "to report a single segmentation."
                )
                result = _report.combine_results(
                    self._entry_result(entry, read_info=False),
                    self._entry_result(lge_entry, read_info=False),
                    _report.read_external_files(self.external_info_files, self._append_report_log),
                )
            else:
                result = self._entry_result(entry, read_info=True)
            seg_layer, source_layer, label_groups = self._entry_layers(entry)
            self._report_image_name = entry["image"]
            report_text = result["text"]
            self.latest_segmentation_summary = result["summary"]

            if self.use_llm_for_report.val:
                self._append_report_log("LLM report option enabled. Preparing model...")
                # load the image-reading model at once if the AHA plots will
                # need it too, instead of loading twice
                try:
                    self.download_llm_model(vision=self.use_llm_for_aha.val)
                except Exception as exc:
                    # a failing LLM must not lose the report: use the plain one
                    self.llm = None
                    self._append_report_log(f"LLM unavailable: {exc}. Using the standard report.")
                if self.llm is not None:
                    self._append_report_log("Generating report with LLM...")
                    report_text = _llm.generate_report(
                        self.llm,
                        report_text,
                        self._append_report_log,
                        self._append_report_stream,
                    )

            self.latest_report = report_text
            self._append_report_log("Report created successfully.")
            self._append_report_log("----- REPORT START -----")
            self._append_report_log(self.latest_report)
            self._append_report_log("----- REPORT END -----")

            self.latest_pdf_report = self._build_pdf_report(
                result,
                source_layer,
                seg_layer,
                label_groups,
                # the LLM text only; if it failed the plain report came back
                llm_markdown=report_text if self.use_llm_for_report.val and report_text != result["text"] else None,
                model_key=entry["model_key"],
                lge_entry=lge_entry,
            )
            self._append_report_log("Click 'Save report (PDF)' to export it.")
        except Exception as exc:
            self._append_report_log(f"Report creation failed: {exc}")
            QMessageBox.critical(self, "Report error", str(exc))

    def download_llm_model(self, vision=False):
        """Load the LLM; with `vision` it must also be able to read images."""
        if self.llm is not None and (not vision or getattr(self.llm, "myopari_vision", False)):
            self._append_report_log("LLM already loaded.")
            return
        self.llm = None  # free the text-only model before loading the other
        self.llm = _llm.load_llm(self._append_report_log, vision=vision)

    def select_external_info_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select patient info files",
            "",
            "Patient Info Files (*.cfg *.txt *.md);;All Files (*)",
        )
        if not file_paths:
            self._append_report_log("File selection canceled.")
            return

        # Keep only supported extensions, even if "All Files" was used.
        paths = [p for p in file_paths if os.path.splitext(p)[1].lower() in _report.SUPPORTED_INFO_EXT]
        self.external_info_files = paths
        self._refresh_info_files()
        if not paths:
            self.selected_files_label.setText("No valid files selected (.cfg, .txt, .md)")
            self._append_report_log("No valid files selected. Allowed: .cfg, .txt, .md")
            return
        self._append_report_log(f"Selected {len(paths)} external info file(s).")

    def _refresh_info_files(self):
        """Rebuild the chosen-file list, one row with an x button per file."""
        while self.info_files_layout.count():
            item = self.info_files_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        paths = self.external_info_files
        self.selected_files_label.setText(
            f"Selected {len(paths)} file(s)" if paths else "No external info files selected"
        )
        for path in paths:
            row = QFrame()
            row.setObjectName("chip")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 2, 4, 2)
            name = QLabel(os.path.basename(path))
            name.setToolTip(path)
            remove_btn = QToolButton()
            remove_btn.setText("\u00d7")
            remove_btn.setToolTip("Remove this file")
            remove_btn.setAutoRaise(True)
            remove_btn.setFixedSize(18, 18)
            remove_btn.clicked.connect(lambda _checked=False, p=path: self._remove_info_file(p))
            row_layout.addWidget(name, 1)
            row_layout.addWidget(remove_btn)
            self.info_files_layout.addWidget(row)

    def _remove_info_file(self, path):
        if path not in self.external_info_files:
            return
        self.external_info_files.remove(path)
        self._refresh_info_files()
        self._append_report_log(f"Removed {os.path.basename(path)}.")

    def _report_figure(self, source_layer, seg_layer, label_groups, summary, busiest=False):
        """Middle slice of the image and of the segmentation, with legend.

        With `busiest` the slice with the most labelled pixels instead (for
        an LGE, which covers only part of the stack).
        """
        frame = 0
        if summary:
            frame = next(iter(summary.values())).get("ED_index", 0)
        index = None
        if busiest and seg_layer.data.ndim == 3:
            index = int(np.argmax((seg_layer.data > 0).sum(axis=(1, 2))))
        seg_slice, index = _pdf.middle_slice(seg_layer.data, frame, index)
        image_slice, _ = _pdf.middle_slice(source_layer.data, frame, index)

        names = _report.label_names(label_groups)
        palette = iter(_pdf.DEFAULT_COLORS)
        colors, legend = {}, []
        for label in (int(v) for v in np.unique(seg_slice) if v > 0):
            try:
                rgba = seg_layer.get_color(label)
                color = tuple(int(round(c * 255)) for c in rgba[:3])
            except Exception:
                color = next(palette, (255, 255, 255))
            colors[label] = color
            name = _report.pretty_name(names.get(label, f"label {label}"))
            legend.append((f"{label}: {name}", color))

        spacing = self._inplane_spacing(seg_layer, source_layer)
        image, overlay = _pdf.render_slice_images(image_slice, seg_slice, colors, spacing)
        where = f"slice {index + 1}/{seg_layer.data.shape[-3]}" if index is not None else "single slice"
        if summary:
            where += f", ED frame {frame + 1}"
        kind = "Most segmented" if busiest else "Middle"
        return {
            "image": image,
            "overlay": overlay,
            "legend": legend,
            "caption": f"{kind} {where}.",
        }

    @staticmethod
    def _inplane_spacing(seg_layer, source_layer):
        """In-plane pixel size (y, x) in mm from the layer scale.

        The scale follows the napari axis order (..., z, y, x), unlike a
        NIfTI header, so the last two values are always y and x.
        """
        for layer in (seg_layer, source_layer):
            scale = tuple(float(v) for v in layer.scale)
            if len(scale) >= 2 and any(abs(v - 1.0) > 1e-9 for v in scale):
                return scale[-2:]
        return (1.0, 1.0)

    @staticmethod
    def _slice_spacing(seg_layer):
        """Slice distance in mm: the z entry of the layer scale (or None)."""
        scale = tuple(float(v) for v in seg_layer.scale)
        return scale[-3] if len(scale) >= 3 and scale[-3] > 0 else None

    def _report_aha(self, source_layer, seg_layer, label_groups, summary, model_key):
        """AHA 17-segment sections of the PDF for the CINE short-axis model.

        A segment figure plus polar maps: the wall thickness for a 3D
        volume; thickening, motion and the thickness at end-diastole and
        end-systole for a 4D series. Returns
        (sections, facts): `facts` is what the LLM needs to interpret them
        (None if there are no sections).
        """
        if model_key != "NATA_NET_CINE_SAX":  # the AHA analysis is for CINE only
            return [], None
        seg_data, image_data = seg_layer.data, source_layer.data
        if seg_data.ndim < 3:
            return [], None

        myo = label_groups.get("myocardium", [])
        lv = label_groups.get("left_ventricle") or label_groups.get("cavity", [])
        rv = label_groups.get("right_ventricle", [])
        spacing = float(np.mean(self._inplane_spacing(seg_layer, source_layer)))

        def frame_data(frame):
            if seg_data.ndim == 4:
                return seg_data[frame], image_data[frame]
            return seg_data, image_data

        stats = next(iter(summary.values())) if summary else {}
        ed = stats.get("ED_index", 0)
        es = stats.get("ES_index", ed)
        is_series = seg_data.ndim == 4

        seg, image = frame_data(ed)
        ed_result = aha_utils.compute_aha17(seg, spacing, myo, lv, rv, slice_mm=self._slice_spacing(seg_layer))
        if ed_result is None:
            self._append_report_log(
                "AHA plot skipped: it needs at least " f"{aha_utils.MIN_SLICES} short-axis slices with myocardium."
            )
            return [], None

        explanation = (
            "Segments numbered counter-clockwise, anterior wall up; the "
            "septum is where the RV touches the myocardium."
        )
        facts = {
            "peak_wall_mm": None,
            "table": aha_utils.measurement_table(ed_result),
            "context": "AHA 17-segment polar map of a short-axis volume.",
            "pixel_mm": spacing,
            "has_thickening": False,
        }
        segment_section = {
            "title": "LV regional analysis (AHA segments)",
            "image": _aha_plot.render_aha_figure(ed_result, image),
            "caption": explanation,
            "width": 640,
        }
        es_result = values = motion = None
        if is_series and es != ed:
            seg, es_image = frame_data(es)
            es_result = aha_utils.compute_aha17(seg, spacing, myo, lv, rv, reference=ed_result)
            if es_result is None:
                self._append_report_log("AHA end-systole plot skipped.")
            else:
                values = aha_utils.wall_thickening(ed_result, es_result)
                motion = aha_utils.wall_motion(ed_result, es_result)
                facts.update(
                    table=aha_utils.measurement_table(ed_result, es_result, values),
                    context=(
                        "AHA 17-segment polar maps of a short-axis series: "
                        f"wall thickening, wall motion and wall thickness at "
                        f"end-diastole (frame {ed + 1}) and end-systole "
                        f"(frame {es + 1})."
                    ),
                    has_thickening=True,
                )
        thicknesses = [ed_result["thickness"]] + ([es_result["thickness"]] if es_result is not None else [])
        peak = np.nanmax(np.concatenate(thicknesses))
        facts["peak_wall_mm"] = float(peak) if np.isfinite(peak) else None
        specs = _aha_plot.polar_map_specs(ed_result, es_result, values, motion)
        columns = min(_aha_plot.POLAR_COLUMNS, len(specs))
        caption = (
            "Wall thickness is the radial extent of the myocardium on the "
            "segmentation, with a precision of about one pixel."
        )
        if es_result is not None:
            caption = (
                "Thickening = (ES - ED) / ED wall thickness; motion = inward "
                "movement of the endocardium from ED to ES. " + caption
            )
        sections = [
            {
                "title": "LV polar maps",
                "image": _aha_plot.render_polar_maps(specs, ed_result.get("length_mm")),
                "caption": caption,
                "width": 300 + 170 * (columns - 1),
            },
            segment_section,
        ]
        return sections, facts

    def _append_patient_log(self, info_lines):
        """Height, weight and heart rate found in the patient files."""
        patient = _report.parse_patient_metrics("\n".join(info_lines))
        if patient:
            self._append_report_log(
                "Patient values for the indexed measurements: " + ", ".join(f"{k} {v}" for k, v in patient.items())
            )
        return patient

    def _build_pdf_report(
        self,
        result,
        source_layer,
        seg_layer,
        label_groups,
        llm_markdown=None,
        model_key=None,
        lge_entry=None,
    ):
        """Everything the PDF needs, captured when the report is created.

        `lge_entry` is the LGE segmentation of a combined report (the other
        arguments are those of the CINE); it adds its preview figure.
        """
        patient = self._append_patient_log(result["info_lines"])
        try:
            figure = self._report_figure(
                source_layer,
                seg_layer,
                label_groups,
                result["summary"],
            )
        except Exception as exc:
            self._append_report_log(f"Image preview skipped: {exc}")
            figure = None
        try:
            aha, facts = self._report_aha(
                source_layer,
                seg_layer,
                label_groups,
                result["summary"],
                model_key,
            )
        except Exception as exc:
            self._append_report_log(f"AHA plot skipped: {exc}")
            aha, facts = [], None
        lge_figure = None
        if lge_entry is not None:
            try:
                lge_seg, lge_source, lge_groups = self._entry_layers(lge_entry)
                lge_figure = self._report_figure(lge_source, lge_seg, lge_groups, None, busiest=True)
            except Exception as exc:
                self._append_report_log(f"LGE image preview skipped: {exc}")
        aha_text = ""
        if aha and facts and self.use_llm_for_aha.val:
            self._append_report_log("Interpreting the AHA plots with the LLM...")
            try:
                self.download_llm_model(vision=True)
            except Exception as exc:
                self.llm = None
                self._append_report_log(f"LLM unavailable: {exc}. The AHA interpretation is skipped.")
            if self.llm is not None:
                aha_text = _llm.interpret_aha(
                    self.llm,
                    [_aha_plot.to_png_bytes(a["image"]) for a in aha],
                    facts["table"],
                    facts["context"],
                    facts["pixel_mm"],
                    facts["has_thickening"],
                    self._append_report_log,
                    self._append_report_stream,
                )
        return {
            "clinical": _report.clinical_rows(
                result["info_lines"] if self.external_info_files else [],
                patient,
            ),
            "figure": figure,
            "lge_figure": lge_figure,
            "aha": aha,
            "aha_interpretation": aha_text,
            "sections": _report.result_sections(
                result["volumes"],
                result["summary"],
                patient=patient,
                peak_wall_mm=(facts or {}).get("peak_wall_mm"),
                lge=result.get("lge"),
            ),
            "llm_markdown": llm_markdown,
        }

    def save_report_to_pdf(self):
        report = getattr(self, "latest_pdf_report", None)
        if not report:
            self._append_report_log("No report available to save. Create a report first.")
            QMessageBox.information(self, "No report", "Please create a report before saving.")
            return

        default_name = "myopari_report.pdf"
        image_name = getattr(self, "_report_image_name", None) or (
            self.image_data["name"] if hasattr(self, "image_data") else None
        )
        if image_name:
            safe_name = str(image_name).replace(" ", "_")
            default_name = f"myopari_report_{safe_name}.pdf"
        file_path, _ = QFileDialog.getSaveFileName(self, "Save report as PDF", default_name, "PDF Files (*.pdf)")
        if not file_path:
            self._append_report_log("Save report canceled.")
            return
        if not file_path.lower().endswith(".pdf"):
            file_path += ".pdf"

        try:
            _pdf.write_pdf(file_path, report)
            self._append_report_log(f"Report saved to: {file_path}")
            QMessageBox.information(self, "Report saved", f"Report saved to:\n{file_path}")
        except Exception as exc:
            self._append_report_log(f"Failed to save report: {exc}")
            QMessageBox.critical(self, "Save error", str(exc))
