from pathlib import Path

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QTabWidget,
)

import wavesearch.gui.main as gui_main
import wavesearch.gui.music as music_gui


@pytest.mark.gui_headed
def test_visible_desktop_music_creation_flow(qtbot, monkeypatch, tmp_path) -> None:
    results_directory = Path("test_results")
    results_directory.mkdir(exist_ok=True)
    wav_output = results_directory / "gui-headed-sequence.wav"
    wav_output.unlink(missing_ok=True)

    monkeypatch.setattr(
        gui_main,
        "create_music_widget",
        lambda: music_gui.create_music_widget(tmp_path / "projects"),
    )
    monkeypatch.setattr(
        music_gui.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(wav_output), "WAV audio (*.wav)"),
    )
    window = gui_main.create_window()
    window.resize(1100, 800)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window, timeout=5_000)

    assert QApplication.platformName().lower() not in {"offscreen", "minimal"}
    assert window.isVisible()

    def capture(step: str) -> None:
        QApplication.processEvents()
        screenshot = results_directory / f"gui-headed-{step}.png"
        assert window.grab().save(str(screenshot)), f"Could not save {screenshot}"

    capture("01-main-window")
    qtbot.wait(2_000)
    tabs = window.findChild(QTabWidget)
    assert tabs is not None
    tabs.setCurrentIndex(1)
    capture("02-music-editor")
    qtbot.wait(2_000)

    project_name = window.findChild(QLineEdit, "musicProjectName")
    create_project = window.findChild(QPushButton, "createMusicProjectButton")
    add_track = window.findChild(QPushButton, "addMusicTrackButton")
    add_note = window.findChild(QPushButton, "addMusicNoteButton")
    note = window.findChild(QLineEdit, "musicNote")
    duration_beats = window.findChild(QDoubleSpinBox, "musicDurationBeats")
    start_beats = window.findChild(QDoubleSpinBox, "musicStartBeats")
    clips = window.findChild(QListWidget, "musicClips")
    play = window.findChild(QPushButton, "playMusicButton")
    render = window.findChild(QPushButton, "renderMusicButton")
    music_scroll = window.findChild(QScrollArea, "musicEditorScrollArea")
    assert project_name is not None
    assert create_project is not None
    assert add_track is not None
    assert add_note is not None
    assert note is not None
    assert duration_beats is not None
    assert start_beats is not None
    assert clips is not None
    assert play is not None
    assert render is not None
    assert music_scroll is not None

    project_name.setText("headed-ui-test")
    qtbot.mouseClick(create_project, Qt.MouseButton.LeftButton)
    capture("03-project-created")
    qtbot.wait(2_000)
    qtbot.mouseClick(add_track, Qt.MouseButton.LeftButton)
    capture("04-track-added")
    qtbot.wait(2_000)
    duration_beats.setValue(0.5)
    for index, note_name in enumerate(("C4", "D4", "E4", "G4")):
        note.setText(note_name)
        start_beats.setValue(index * 0.5)
        music_scroll.ensureWidgetVisible(add_note)
        qtbot.mouseClick(add_note, Qt.MouseButton.LeftButton)
        assert clips.count() == index + 1
        screenshot_step = "05-note-added" if index == 0 else f"0{5 + index}-note-added"
        capture(screenshot_step)
        qtbot.wait(2_000)

    clip_labels = [clips.item(index).text() for index in range(clips.count())]
    assert all(
        note_name in label
        for note_name, label in zip(("C4", "D4", "E4", "G4"), clip_labels)
    )
    music_scroll.ensureWidgetVisible(play)
    qtbot.mouseClick(play, Qt.MouseButton.LeftButton)
    capture("09-sequence-playing")
    qtbot.wait(2_000)

    music_scroll.ensureWidgetVisible(render)
    qtbot.mouseClick(render, Qt.MouseButton.LeftButton)
    assert wav_output.is_file()
    assert wav_output.stat().st_size > 44
    assert wav_output.read_bytes().startswith(b"RIFF")
    capture("10-sequence-exported")
    qtbot.wait(2_000)
