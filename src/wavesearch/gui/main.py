"""PyQt6 desktop application."""

import sys
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from wavesearch.gui.analysis import create_analysis_widget
from wavesearch.gui.music import create_music_widget
from wavesearch.synth import generate_instrument_note, generate_sine, save_wav


def create_window() -> QMainWindow:
    """Create a desktop form for generating and exporting synthetic audio."""
    window = QMainWindow()
    window.setWindowTitle("WaveSearch")
    central = QWidget()
    layout = QVBoxLayout(central)
    form = QFormLayout()

    frequency = QDoubleSpinBox()
    frequency.setObjectName("frequencyHz")
    frequency.setRange(1.0, 22_049.0)
    frequency.setValue(440.0)
    frequency.setSuffix(" Hz")
    duration = QDoubleSpinBox()
    duration.setObjectName("durationSeconds")
    duration.setRange(0.01, 60.0)
    duration.setValue(1.0)
    duration.setSuffix(" s")
    amplitude = QDoubleSpinBox()
    amplitude.setObjectName("amplitude")
    amplitude.setRange(0.0, 1.0)
    amplitude.setSingleStep(0.05)
    amplitude.setValue(0.8)
    sound_type = QComboBox()
    sound_type.setObjectName("soundType")
    sound_type.addItems(["Sine", "Instrument note"])
    instrument = QComboBox()
    instrument.setObjectName("instrument")
    instrument.addItems(["piano", "guitar", "flute", "violin"])
    instrument.setEnabled(False)
    form.addRow("Frequency", frequency)
    form.addRow("Duration", duration)
    form.addRow("Amplitude", amplitude)
    form.addRow("Sound", sound_type)
    form.addRow("Instrument", instrument)
    layout.addLayout(form)

    status = QLabel("Generate a sine tone or instrument note and save it as WAV.")
    status.setObjectName("status")
    button = QPushButton("Generate and save WAV")
    button.setObjectName("generateButton")

    def export_tone() -> None:
        filename, _ = QFileDialog.getSaveFileName(
            window,
            "Save generated tone",
            "tone.wav",
            "WAV audio (*.wav)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".wav":
            path = path.with_suffix(".wav")
        try:
            if sound_type.currentText() == "Sine":
                audio = generate_sine(
                    frequency.value(),
                    duration.value(),
                    amplitude.value(),
                )
            else:
                audio = generate_instrument_note(
                    frequency.value(),
                    duration.value(),
                    instrument.currentText(),
                    amplitude.value(),
                )
            saved_path = save_wav(audio, path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(window, "Could not generate audio", str(error))
            return
        status.setText(f"Saved {saved_path}")

    button.clicked.connect(export_tone)
    sound_type.currentTextChanged.connect(
        lambda value: instrument.setEnabled(value == "Instrument note")
    )
    layout.addWidget(button)
    layout.addWidget(status)
    tabs = QTabWidget()
    tabs.addTab(central, "Synthesis")
    music_workspace = QScrollArea()
    music_workspace.setObjectName("musicEditorScrollArea")
    music_workspace.setWidgetResizable(True)
    music_workspace.setWidget(create_music_widget())
    tabs.addTab(music_workspace, "Music editor")
    tabs.addTab(create_analysis_widget(), "Visualizers")
    window.setCentralWidget(tabs)
    window.resize(960, 680)
    return window


def main() -> int:
    """Launch the WaveSearch desktop window."""
    application = QApplication(sys.argv)
    window = create_window()
    window.show()
    return application.exec()
