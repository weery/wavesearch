"""Qt visualizers for waveform and wavelet analysis."""

from __future__ import annotations

from math import ceil, gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import resample_poly

from wavesearch.similarity import (
    AudioRepresentation,
    WaveRepresentation,
    compare_all,
    compute_cwt,
    compute_dwt,
    compute_dwt_energy,
    compute_features,
    compute_stft,
    create_representation,
)

_MAX_ANALYSIS_SECONDS = 10
_MAX_ANALYSIS_SAMPLE_RATE = 8_000
_MAX_HEATMAP_ROWS = 512
_MAX_HEATMAP_COLUMNS = 900
_MAX_WAVEFORM_BINS = 1_200


class AnalysisPlot(QWidget):
    """Draw a waveform, time-frequency map, or discrete wavelet energy chart."""

    def __init__(self, object_name: str, title: str) -> None:
        super().__init__()
        self.setObjectName(object_name)
        self.setMinimumSize(380, 260)
        self._title = title
        self._kind = "empty"
        self._samples: NDArray[np.float64] | None = None
        self._sample_rate = 0
        self._image: QImage | None = None
        self._x_extent = 0.0
        self._y_min = 0.0
        self._y_max = 0.0
        self._x_label = ""
        self._y_label = ""
        self._bar_labels: tuple[str, ...] = ()
        self._bar_values: NDArray[np.float64] | None = None

    def set_waveform(self, samples: NDArray[np.float64], sample_rate: int) -> None:
        self._kind = "waveform"
        self._samples = samples
        self._sample_rate = sample_rate
        self.update()

    def set_heatmap(
        self,
        values: NDArray[np.float64],
        x_extent: float,
        frequencies: NDArray[np.float64],
        *,
        y_label: str,
        logarithmic_frequency: bool = False,
    ) -> None:
        order = np.argsort(frequencies)
        sorted_frequencies = frequencies[order]
        selected_columns = np.linspace(
            0,
            values.shape[1] - 1,
            min(values.shape[1], _MAX_HEATMAP_COLUMNS),
            dtype=int,
        )
        selected = np.asarray(values[order][:, selected_columns], dtype=np.float64)

        if logarithmic_frequency and sorted_frequencies[0] > 0:
            row_count = min(_MAX_HEATMAP_ROWS, max(128, selected.shape[0] * 4))
            display_frequencies = np.geomspace(
                sorted_frequencies[0], sorted_frequencies[-1], row_count
            )
        else:
            row_count = min(_MAX_HEATMAP_ROWS, selected.shape[0])
            display_frequencies = np.linspace(
                sorted_frequencies[0], sorted_frequencies[-1], row_count
            )
        selected = np.stack(
            [
                np.interp(display_frequencies, sorted_frequencies, selected[:, column])
                for column in range(selected.shape[1])
            ],
            axis=1,
        )
        self._image = self._color_map(selected)
        self._kind = "heatmap"
        self._x_extent = x_extent
        self._y_min = float(display_frequencies[0])
        self._y_max = float(display_frequencies[-1])
        self._x_label = "Time (seconds)"
        self._y_label = y_label
        self.update()

    def set_bars(self, labels: tuple[str, ...], values: NDArray[np.float64]) -> None:
        self._kind = "bars"
        self._bar_labels = labels
        self._bar_values = values
        self.update()

    @staticmethod
    def _color_map(values: NDArray[np.float64]) -> QImage:
        peak = float(np.max(values))
        if peak > 0:
            decibels = 20 * np.log10(np.maximum(values / peak, 1e-4))
            intensity = np.clip((decibels + 80) / 80, 0, 1)
        else:
            intensity = np.zeros_like(values)

        red = np.clip(1.6 * intensity - 0.35, 0, 1)
        green = np.clip(1.5 - np.abs(2 * intensity - 1) * 1.5, 0, 1)
        blue = np.clip(1.25 - 1.5 * intensity, 0, 1)
        pixels = np.stack((red, green, blue), axis=-1)
        pixels = np.flipud(np.asarray(pixels * 255, dtype=np.uint8))
        height, width, _ = pixels.shape
        return QImage(
            pixels.tobytes(),
            width,
            height,
            width * 3,
            QImage.Format.Format_RGB888,
        ).copy()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#101827"))
        painter.setPen(QColor("#e5e7eb"))
        painter.drawText(14, 24, self._title)

        plot = self.rect().adjusted(58, 38, -18, -48)
        if plot.width() <= 0 or plot.height() <= 0:
            return
        painter.setPen(QPen(QColor("#526174"), 1))
        painter.drawRect(plot)

        if self._kind == "waveform":
            self._draw_waveform(painter, plot)
        elif self._kind == "heatmap" and self._image is not None:
            self._draw_heatmap(painter, plot)
        elif self._kind == "bars":
            self._draw_bars(painter, plot)
        else:
            painter.setPen(QColor("#aab5c5"))
            painter.drawText(
                plot,
                Qt.AlignmentFlag.AlignCenter,
                "Load a WAV file to view its analysis.",
            )

        painter.setPen(QColor("#c4cedb"))
        if self._kind == "waveform":
            painter.drawText(
                self.rect().adjusted(0, 0, 0, -8),
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                "Time (seconds)",
            )
        elif self._kind == "heatmap":
            painter.drawText(
                self.rect().adjusted(0, 0, 0, -8),
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                self._x_label,
            )
        elif self._kind == "bars":
            painter.drawText(
                self.rect().adjusted(0, 0, 0, -8),
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                "Wavelet level",
            )

    def _draw_waveform(self, painter: QPainter, plot) -> None:
        if self._samples is None or self._samples.size == 0:
            return
        samples = self._samples
        bin_size = max(1, ceil(samples.size / _MAX_WAVEFORM_BINS))
        amplitude = max(float(np.max(np.abs(samples))), 1e-12)
        painter.setPen(QPen(QColor("#46d6c8"), 1))
        middle = plot.top() + plot.height() / 2
        scale = plot.height() * 0.45 / amplitude
        bin_count = ceil(samples.size / bin_size)
        for index in range(bin_count):
            start = index * bin_size
            segment = samples[start : start + bin_size]
            x = plot.left() + index * plot.width() / max(1, bin_count - 1)
            high = middle - float(np.max(segment)) * scale
            low = middle - float(np.min(segment)) * scale
            painter.drawLine(int(x), int(high), int(x), int(low))

        painter.setPen(QColor("#aab5c5"))
        duration = samples.size / self._sample_rate
        painter.drawText(int(plot.left()), int(plot.bottom() + 18), "0")
        painter.drawText(
            int(plot.right() - 48), int(plot.bottom() + 18), f"{duration:.2f}"
        )
        painter.drawText(8, int(plot.top() + 8), f"{amplitude:.2f}")
        painter.drawText(28, int(middle + 4), "0")
        painter.drawText(8, int(plot.bottom()), f"-{amplitude:.2f}")

    def _draw_heatmap(self, painter: QPainter, plot) -> None:
        if self._image is None:
            return
        painter.drawImage(plot, self._image)
        painter.setPen(QColor("#aab5c5"))
        painter.drawText(
            2,
            int(plot.top() + 8),
            f"{self._y_max:.0f}",
        )
        painter.drawText(
            2,
            int(plot.bottom()),
            f"{self._y_min:.0f}",
        )
        painter.drawText(int(plot.left()), int(plot.bottom() + 18), "0")
        painter.drawText(
            int(plot.right() - 48), int(plot.bottom() + 18), f"{self._x_extent:.2f}"
        )
        painter.drawText(8, int(plot.top() - 8), self._y_label)

    def _draw_bars(self, painter: QPainter, plot) -> None:
        if self._bar_values is None or self._bar_values.size == 0:
            return
        maximum = max(float(np.max(self._bar_values)), 1e-12)
        slot = plot.width() / self._bar_values.size
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#46d6c8"))
        for index, value in enumerate(self._bar_values):
            bar_height = plot.height() * float(value) / maximum
            left = plot.left() + index * slot + slot * 0.15
            painter.drawRect(
                int(left),
                int(plot.bottom() - bar_height),
                max(1, int(slot * 0.7)),
                max(1, int(bar_height)),
            )
            painter.setPen(QColor("#c4cedb"))
            painter.drawText(
                int(plot.left() + index * slot),
                int(plot.bottom() + 18),
                self._bar_labels[index],
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#46d6c8"))


def _read_analysis_audio(path: Path) -> tuple[WaveRepresentation, str]:
    with sf.SoundFile(path) as source:
        source_rate = int(source.samplerate)
        source_duration = source.frames / source_rate
        frames_to_read = min(source.frames, source_rate * _MAX_ANALYSIS_SECONDS)
        samples = np.asarray(
            source.read(
                frames=frames_to_read,
                dtype="float64",
                always_2d=True,
            ),
            dtype=np.float64,
        )

    if samples.size == 0:
        raise ValueError("The selected WAV file contains no audio.")

    analysis_rate = min(source_rate, _MAX_ANALYSIS_SAMPLE_RATE)
    if analysis_rate != source_rate:
        divisor = gcd(source_rate, analysis_rate)
        samples = resample_poly(
            samples,
            analysis_rate // divisor,
            source_rate // divisor,
            axis=0,
        )

    representation = create_representation(
        AudioRepresentation(
            name=path.name,
            samples=samples,
            sample_rate=analysis_rate,
            metadata={
                "source_path": str(path),
                "source_sample_rate": source_rate,
                "source_duration_seconds": source_duration,
            },
        )
    )
    status = f"{path.name} | {source_duration:.2f}s | analysis at {analysis_rate:,} Hz"
    if source_duration > _MAX_ANALYSIS_SECONDS:
        status += f" | first {_MAX_ANALYSIS_SECONDS}s shown"
    return representation, status


def _set_features(table: QTableWidget, features: dict[str, float]) -> None:
    table.setRowCount(len(features))
    for row, (name, value) in enumerate(features.items()):
        table.setItem(row, 0, QTableWidgetItem(name.replace("_", " ").title()))
        if name.endswith("_hz") or name == "sample_rate":
            unit = " Hz"
        elif name == "duration_seconds":
            unit = " s"
        else:
            unit = ""
        table.setItem(row, 1, QTableWidgetItem(f"{value:.5g}{unit}"))


def create_analysis_widget() -> QWidget:
    """Create an audio-source picker with waveform and analysis visualizers."""
    widget = QWidget()
    widget.setObjectName("audioAnalysis")
    layout = QVBoxLayout(widget)

    source_controls = QHBoxLayout()
    load_source_button = QPushButton("Load WAV")
    load_source_button.setObjectName("loadAnalysisSourceButton")
    load_comparison_button = QPushButton("Load comparison WAV")
    load_comparison_button.setObjectName("loadAnalysisComparisonButton")
    source_controls.addWidget(load_source_button)
    source_controls.addWidget(load_comparison_button)
    layout.addLayout(source_controls)

    source_label = QLabel("Source: no audio loaded")
    source_label.setObjectName("analysisSourceLabel")
    comparison_label = QLabel("Comparison: no audio loaded")
    comparison_label.setObjectName("analysisComparisonLabel")
    source_label.setWordWrap(True)
    comparison_label.setWordWrap(True)
    status = QLabel(
        f"Analyzes up to {_MAX_ANALYSIS_SECONDS}s per file; "
        f"sample rates are reduced to at most {_MAX_ANALYSIS_SAMPLE_RATE:,} Hz."
    )
    status.setObjectName("analysisStatus")
    status.setWordWrap(True)
    source_form = QFormLayout()
    source_form.addRow("Source", source_label)
    source_form.addRow("Comparison", comparison_label)
    layout.addLayout(source_form)
    layout.addWidget(status)

    views = QTabWidget()
    views.setObjectName("analysisViews")
    waveform_plot = AnalysisPlot("waveformPlot", "Waveform")
    fourier_plot = AnalysisPlot("fourierPlot", "Fourier spectrogram (STFT)")
    cwt_plot = AnalysisPlot("cwtPlot", "Continuous wavelet transform")
    dwt_plot = AnalysisPlot("dwtPlot", "Discrete wavelet energy")

    for title, plot in (
        ("Waveform", waveform_plot),
        ("Fourier", fourier_plot),
        ("CWT", cwt_plot),
        ("DWT", dwt_plot),
    ):
        views.addTab(plot, title)

    feature_table = QTableWidget(0, 2)
    feature_table.setObjectName("analysisFeatureTable")
    feature_table.setHorizontalHeaderLabels(["Feature", "Value"])
    feature_vertical_header = feature_table.verticalHeader()
    if feature_vertical_header is not None:
        feature_vertical_header.setVisible(False)
    feature_horizontal_header = feature_table.horizontalHeader()
    if feature_horizontal_header is not None:
        feature_horizontal_header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        feature_horizontal_header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
    views.addTab(feature_table, "Features")

    comparison_table = QTableWidget(0, 3)
    comparison_table.setObjectName("analysisComparisonTable")
    comparison_table.setHorizontalHeaderLabels(["Mode", "Similarity", "Components"])
    comparison_vertical_header = comparison_table.verticalHeader()
    if comparison_vertical_header is not None:
        comparison_vertical_header.setVisible(False)
    comparison_horizontal_header = comparison_table.horizontalHeader()
    if comparison_horizontal_header is not None:
        comparison_horizontal_header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        comparison_horizontal_header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        comparison_horizontal_header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch
        )
    views.addTab(comparison_table, "Compare")
    layout.addWidget(views)

    source: WaveRepresentation | None = None
    comparison: WaveRepresentation | None = None

    def refresh_source(path: Path) -> None:
        nonlocal source
        try:
            new_source, source_description = _read_analysis_audio(path)
            frequencies, _, magnitude = compute_stft(new_source)
            cwt_coefficients, cwt_frequencies = compute_cwt(new_source)
            coefficients = compute_dwt(new_source)
            energy = compute_dwt_energy(new_source)
            features = compute_features(new_source)
        except (OSError, RuntimeError, ValueError) as error:
            status.setText(f"Could not analyze WAV: {error}")
            QMessageBox.warning(widget, "Could not analyze WAV", str(error))
            return

        source = new_source
        waveform_plot.set_waveform(source.samples, source.sample_rate)
        fourier_plot.set_heatmap(
            magnitude,
            source.audio.duration,
            frequencies,
            y_label="Frequency (Hz)",
        )
        cwt_plot.set_heatmap(
            np.abs(cwt_coefficients),
            source.audio.duration,
            cwt_frequencies,
            y_label="Frequency (Hz)",
            logarithmic_frequency=True,
        )
        level = len(coefficients) - 1
        labels = (f"A{level}",) + tuple(f"D{index}" for index in range(level, 0, -1))
        dwt_plot.set_bars(labels, energy)
        _set_features(feature_table, features)
        source_label.setText(source_description)
        if comparison is None:
            status.setText("Analysis complete.")
        else:
            refresh_comparison()

    def refresh_comparison() -> None:
        if source is None or comparison is None:
            comparison_table.setRowCount(0)
            if comparison is not None:
                status.setText("Load a source WAV to compare.")
            return
        try:
            results = compare_all(source, comparison)
        except (RuntimeError, ValueError) as error:
            comparison_table.setRowCount(0)
            status.setText(f"Could not compare WAVs: {error}")
            QMessageBox.warning(widget, "Could not compare WAVs", str(error))
            return
        comparison_table.setRowCount(len(results))
        for row, result in enumerate(results.values()):
            comparison_table.setItem(row, 0, QTableWidgetItem(result.mode.title()))
            comparison_table.setItem(
                row, 1, QTableWidgetItem(f"{result.score * 100:.1f}%")
            )
            components = ", ".join(
                f"{name.replace('_', ' ')}: {score * 100:.0f}%"
                for name, score in result.component_scores.items()
            )
            comparison_table.setItem(row, 2, QTableWidgetItem(components))

    def select_source(is_comparison: bool) -> None:
        nonlocal comparison
        filename, _ = QFileDialog.getOpenFileName(
            widget,
            "Select WAV audio",
            "",
            "WAV audio (*.wav)",
        )
        if not filename:
            return
        path = Path(filename)
        if is_comparison:
            try:
                comparison, comparison_description = _read_analysis_audio(path)
            except (OSError, RuntimeError, ValueError) as error:
                status.setText(f"Could not load comparison WAV: {error}")
                QMessageBox.warning(widget, "Could not load comparison WAV", str(error))
                return
            comparison_label.setText(comparison_description)
            refresh_comparison()
            return
        refresh_source(path)

    load_source_button.clicked.connect(lambda: select_source(False))
    load_comparison_button.clicked.connect(lambda: select_source(True))
    return widget
