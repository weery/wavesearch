import pytest
import soundfile as sf
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTabWidget,
)

import wavesearch.gui.analysis as analysis_gui
from wavesearch.gui import music as music_gui
from wavesearch.gui.analysis import AnalysisPlot
from wavesearch.gui.main import QFileDialog, create_window
from wavesearch.music import ProjectStore
from wavesearch.synth import generate_sine, save_wav

pytestmark = [pytest.mark.integration, pytest.mark.gui_integration]


def test_main_window_generates_a_wav(qtbot, monkeypatch, tmp_path) -> None:
    outputs = iter((tmp_path / "tone.wav", tmp_path / "instrument.wav"))
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(next(outputs)), "WAV audio (*.wav)"),
    )
    window = create_window()
    qtbot.addWidget(window)

    button = window.findChild(QPushButton, "generateButton")
    sound_type = window.findChild(QComboBox, "soundType")
    instrument = window.findChild(QComboBox, "instrument")
    assert window.windowTitle() == "WaveSearch"
    tabs = window.findChild(QTabWidget)
    assert tabs is not None
    assert tabs.tabText(2) == "Visualizers"
    assert button is not None
    assert sound_type is not None
    assert instrument is not None
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    tone_output = tmp_path / "tone.wav"
    assert tone_output.exists()

    sound_type.setCurrentText("Instrument note")
    instrument.setCurrentText("violin")
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    instrument_output = tmp_path / "instrument.wav"
    assert instrument_output.exists()
    assert instrument_output.stat().st_size > 44


def test_visualizers_analyze_wav_and_compare_two_sources(
    qtbot, monkeypatch, tmp_path
) -> None:
    source_path = save_wav(
        generate_sine(440, 0.5, sample_rate=8_000),
        tmp_path / "source.wav",
    )
    comparison_path = save_wav(
        generate_sine(880, 0.5, sample_rate=8_000),
        tmp_path / "comparison.wav",
    )
    selected_paths = iter((source_path, comparison_path))
    monkeypatch.setattr(
        analysis_gui.QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(next(selected_paths)), "WAV audio (*.wav)"),
    )
    widget = analysis_gui.create_analysis_widget()
    qtbot.addWidget(widget)

    load_source = widget.findChild(QPushButton, "loadAnalysisSourceButton")
    load_comparison = widget.findChild(QPushButton, "loadAnalysisComparisonButton")
    source_label = widget.findChild(QLabel, "analysisSourceLabel")
    feature_table = widget.findChild(QTableWidget, "analysisFeatureTable")
    comparison_table = widget.findChild(QTableWidget, "analysisComparisonTable")
    plots = [
        widget.findChild(AnalysisPlot, object_name)
        for object_name in ("waveformPlot", "fourierPlot", "cwtPlot", "dwtPlot")
    ]
    assert load_source is not None
    assert load_comparison is not None
    assert source_label is not None
    assert feature_table is not None
    assert comparison_table is not None
    assert all(plot is not None for plot in plots)

    qtbot.mouseClick(load_source, Qt.MouseButton.LeftButton)
    assert "source.wav" in source_label.text()
    assert feature_table.rowCount() == 11
    feature_names = []
    for row in range(feature_table.rowCount()):
        feature_name = feature_table.item(row, 0)
        assert feature_name is not None
        feature_names.append(feature_name.text())
    assert "Dominant Frequency Hz" in feature_names
    assert all(not plot.grab().isNull() for plot in plots if plot is not None)

    qtbot.mouseClick(load_comparison, Qt.MouseButton.LeftButton)
    assert comparison_table.rowCount() == 3
    first_mode = comparison_table.item(0, 0)
    assert first_mode is not None
    assert first_mode.text() == "Exact"


def test_visualizer_limits_analysis_duration_and_sample_rate(tmp_path) -> None:
    source_path = save_wav(
        generate_sine(440, 12, sample_rate=16_000),
        tmp_path / "long-source.wav",
    )

    representation, source_description = analysis_gui._read_analysis_audio(source_path)

    assert representation.sample_rate == 8_000
    assert representation.audio.duration == pytest.approx(10)
    assert "first 10s shown" in source_description


def test_music_workspace_creates_and_renders_project(
    qtbot, monkeypatch, tmp_path
) -> None:
    output = tmp_path / "workspace.wav"
    players = []

    class FakePlayer:
        def __init__(self, _parent) -> None:
            self.position_seconds = 0.75
            self.paused = False
            self.stopped = False
            self.played_audio = None
            self.playback_finished = FakeSignal()
            self.playback_error = FakeSignal()
            players.append(self)

        def play(self, audio) -> None:
            self.played_audio = audio

        def pause(self) -> None:
            self.paused = True

        def resume(self) -> None:
            self.paused = False

        def stop(self) -> None:
            self.stopped = True
            self.position_seconds = 0

    class FakeSignal:
        def connect(self, _callback) -> None:
            pass

    monkeypatch.setattr(music_gui, "QtAudioPlayer", FakePlayer)
    monkeypatch.setattr(
        music_gui.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(output), "WAV audio (*.wav)"),
    )
    widget = music_gui.create_music_widget(tmp_path / "projects")
    qtbot.addWidget(widget)

    project_name = widget.findChild(QLineEdit, "musicProjectName")
    create_button = widget.findChild(QPushButton, "createMusicProjectButton")
    track_name = widget.findChild(QLineEdit, "musicTrackName")
    instrument = widget.findChild(QComboBox, "musicInstrument")
    add_track_button = widget.findChild(QPushButton, "addMusicTrackButton")
    note = widget.findChild(QLineEdit, "musicNote")
    add_note_button = widget.findChild(QPushButton, "addMusicNoteButton")
    duration_beats = widget.findChild(QDoubleSpinBox, "musicDurationBeats")
    clip_list = widget.findChild(QListWidget, "musicClips")
    project_id = widget.findChild(QLabel, "musicProjectId")
    render_button = widget.findChild(QPushButton, "renderMusicButton")
    export_subtype = widget.findChild(QComboBox, "musicExportSubtype")
    play_button = widget.findChild(QPushButton, "playMusicButton")
    pause_button = widget.findChild(QPushButton, "pauseMusicButton")
    resume_button = widget.findChild(QPushButton, "resumeMusicButton")
    stop_button = widget.findChild(QPushButton, "stopMusicButton")
    restart_button = widget.findChild(QPushButton, "restartMusicButton")
    playback_position = widget.findChild(QLabel, "musicPlaybackPosition")
    add_chord_button = widget.findChild(QPushButton, "addMusicChordButton")
    add_scale_button = widget.findChild(QPushButton, "addMusicScaleButton")
    add_arpeggio_button = widget.findChild(QPushButton, "addMusicArpeggioButton")
    add_rhythm_button = widget.findChild(QPushButton, "addMusicRhythmButton")
    track_volume = widget.findChild(QDoubleSpinBox, "musicTrackVolume")
    track_muted = widget.findChild(QCheckBox, "musicTrackMuted")
    move_clip_button = widget.findChild(QPushButton, "moveMusicClipButton")
    duplicate_clip_button = widget.findChild(QPushButton, "duplicateMusicClipButton")
    edit_clip_button = widget.findChild(QPushButton, "editMusicClipButton")
    clip_start = widget.findChild(QDoubleSpinBox, "musicStartBeats")
    assert project_name is not None
    assert create_button is not None
    assert track_name is not None
    assert instrument is not None
    assert add_track_button is not None
    assert note is not None
    assert add_note_button is not None
    assert duration_beats is not None
    assert clip_list is not None
    assert project_id is not None
    assert render_button is not None
    assert export_subtype is not None
    assert play_button is not None
    assert pause_button is not None
    assert resume_button is not None
    assert stop_button is not None
    assert restart_button is not None
    assert playback_position is not None
    assert add_chord_button is not None
    assert add_scale_button is not None
    assert add_arpeggio_button is not None
    assert add_rhythm_button is not None
    assert track_volume is not None
    assert track_muted is not None
    assert move_clip_button is not None
    assert duplicate_clip_button is not None
    assert edit_clip_button is not None
    assert clip_start is not None

    project_name.setText("workspace")
    qtbot.mouseClick(
        create_button,
        Qt.MouseButton.LeftButton,
    )
    track_name.setText("Violin")
    instrument.setCurrentText("violin")
    qtbot.mouseClick(add_track_button, Qt.MouseButton.LeftButton)
    duration_beats.setValue(0.5)
    for index, note_name in enumerate(("A4", "C5", "D5", "E5")):
        note.setText(note_name)
        clip_start.setValue(index * 0.5)
        qtbot.mouseClick(add_note_button, Qt.MouseButton.LeftButton)
    assert clip_list.count() == 4
    sequence_project = ProjectStore(tmp_path / "projects").load(project_id.text())
    sequence = sequence_project.tracks[0].clips[:4]
    assert [clip.source_metadata["note"] for clip in sequence] == [
        "A4",
        "C5",
        "D5",
        "E5",
    ]
    assert [clip.start_beats for clip in sequence] == pytest.approx([0, 0.5, 1, 1.5])
    qtbot.mouseClick(play_button, Qt.MouseButton.LeftButton)
    sequence_audio = players[0].played_audio
    assert sequence_audio is not None
    assert sequence_audio.duration_seconds == pytest.approx(1)
    assert sequence_audio.samples.any()
    note.setText("C4")
    clip_start.setValue(0)

    track_volume.setValue(0.7)
    track_muted.setChecked(True)
    track_muted.setChecked(False)
    qtbot.mouseClick(add_chord_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(add_scale_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(add_arpeggio_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(add_rhythm_button, Qt.MouseButton.LeftButton)
    assert clip_list.count() == 8
    clip_list.setCurrentRow(7)
    clip_start.setValue(0.5)
    qtbot.mouseClick(move_clip_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(duplicate_clip_button, Qt.MouseButton.LeftButton)
    assert clip_list.count() == 9
    qtbot.mouseClick(edit_clip_button, Qt.MouseButton.LeftButton)
    assert project_id.text()
    qtbot.mouseClick(render_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(play_button, Qt.MouseButton.LeftButton)
    assert playback_position.text() == "0.75 s"
    assert players[0].played_audio is not None
    assert players[0].played_audio.duration_seconds >= 2
    qtbot.mouseClick(pause_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(resume_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(restart_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(stop_button, Qt.MouseButton.LeftButton)

    export_subtype.setCurrentText("PCM_24")
    qtbot.mouseClick(render_button, Qt.MouseButton.LeftButton)
    assert output.exists()
    assert output.stat().st_size > 44
    assert sf.info(output).subtype == "PCM_24"
    export_subtype.setCurrentText("FLOAT")
    qtbot.mouseClick(render_button, Qt.MouseButton.LeftButton)
    assert sf.info(output).subtype == "FLOAT"


def test_music_workspace_reopens_and_edits_project_settings_and_clips(
    qtbot, monkeypatch, tmp_path
) -> None:
    project_directory = tmp_path / "projects"
    monkeypatch.setattr(
        music_gui.QMessageBox, "warning", lambda *_args, **_kwargs: None
    )
    widget = music_gui.create_music_widget(project_directory)
    qtbot.addWidget(widget)

    project_name = widget.findChild(QLineEdit, "musicProjectName")
    tempo = widget.findChild(QDoubleSpinBox, "musicTempo")
    numerator = widget.findChild(QSpinBox, "musicTimeSignatureNumerator")
    denominator = widget.findChild(QComboBox, "musicTimeSignatureDenominator")
    create_button = widget.findChild(QPushButton, "createMusicProjectButton")
    add_track_button = widget.findChild(QPushButton, "addMusicTrackButton")
    add_note_button = widget.findChild(QPushButton, "addMusicNoteButton")
    start_beats = widget.findChild(QDoubleSpinBox, "musicStartBeats")
    quantize_subdivision = widget.findChild(QDoubleSpinBox, "musicQuantizeSubdivision")
    quantize_button = widget.findChild(QPushButton, "quantizeMusicClipButton")
    transpose_semitones = widget.findChild(QSpinBox, "musicTransposeSemitones")
    transpose_button = widget.findChild(QPushButton, "transposeMusicClipButton")
    project_picker = widget.findChild(QComboBox, "musicProjectPicker")
    open_button = widget.findChild(QPushButton, "openMusicProjectButton")
    save_button = widget.findChild(QPushButton, "saveMusicProjectButton")
    project_id = widget.findChild(QLabel, "musicProjectId")
    assert project_name is not None
    assert tempo is not None
    assert numerator is not None
    assert denominator is not None
    assert create_button is not None
    assert add_track_button is not None
    assert add_note_button is not None
    assert start_beats is not None
    assert quantize_subdivision is not None
    assert quantize_button is not None
    assert transpose_semitones is not None
    assert transpose_button is not None
    assert project_picker is not None
    assert open_button is not None
    assert save_button is not None
    assert project_id is not None

    project_name.setText("reopenable")
    tempo.setValue(92)
    numerator.setValue(3)
    denominator.setCurrentText("8")
    qtbot.mouseClick(create_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(add_track_button, Qt.MouseButton.LeftButton)
    start_beats.setValue(0.62)
    qtbot.mouseClick(add_note_button, Qt.MouseButton.LeftButton)
    quantize_subdivision.setValue(0.25)
    qtbot.mouseClick(quantize_button, Qt.MouseButton.LeftButton)
    transpose_semitones.setValue(3)
    qtbot.mouseClick(transpose_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(save_button, Qt.MouseButton.LeftButton)

    project = ProjectStore(project_directory).load(project_id.text())
    assert project.tempo == 92
    assert project.time_signature == (3, 8)
    assert project.tracks[0].clips[0].start_beats == pytest.approx(0.5)
    assert (
        project.tracks[0].clips[0].source_metadata["edits"][-1]["operation"]
        == "pitch_shift"
    )
    assert project_picker.count() == 1

    reopened = music_gui.create_music_widget(project_directory)
    qtbot.addWidget(reopened)
    open_button = reopened.findChild(QPushButton, "openMusicProjectButton")
    reopened_project_name = reopened.findChild(QLineEdit, "musicProjectName")
    reopened_tempo = reopened.findChild(QDoubleSpinBox, "musicTempo")
    reopened_numerator = reopened.findChild(QSpinBox, "musicTimeSignatureNumerator")
    reopened_denominator = reopened.findChild(
        QComboBox, "musicTimeSignatureDenominator"
    )
    reopened_track_picker = reopened.findChild(QComboBox, "musicTrackPicker")
    reopened_clips = reopened.findChild(QListWidget, "musicClips")
    assert open_button is not None
    assert reopened_project_name is not None
    assert reopened_tempo is not None
    assert reopened_numerator is not None
    assert reopened_denominator is not None
    assert reopened_track_picker is not None
    assert reopened_clips is not None

    qtbot.mouseClick(open_button, Qt.MouseButton.LeftButton)

    assert reopened_project_name.text() == "reopenable"
    assert reopened_tempo.value() == 92
    assert reopened_numerator.value() == 3
    assert reopened_denominator.currentText() == "8"
    assert reopened_track_picker.count() == 1
    assert reopened_clips.count() == 1

    reopened_tempo.setValue(100)
    reopened_numerator.setValue(4)
    reopened_denominator.setCurrentText("4")
    reopened_project = ProjectStore(project_directory).load(project.project_id)
    assert reopened_project.tempo == 100
    assert reopened_project.time_signature == (4, 4)
