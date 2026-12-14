"""PyQt workspace for basic shared music-project editing."""

from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from wavesearch.gui.playback import QtAudioPlayer
from wavesearch.music import Clip, MusicEditor, MusicProject, ProjectStore, Track
from wavesearch.synth import INSTRUMENT_PRESETS, save_wav


def create_music_widget(
    project_directory: str | Path = ".wavesearch/music-projects",
) -> QWidget:
    """Create a compact project/track/note arranger and WAV exporter."""
    widget = QWidget()
    widget.setObjectName("musicEditor")
    layout = QVBoxLayout(widget)
    project_form = QFormLayout()

    project_name = QLineEdit("untitled")
    project_name.setObjectName("musicProjectName")
    tempo = QDoubleSpinBox()
    tempo.setObjectName("musicTempo")
    tempo.setRange(1, 400)
    tempo.setValue(120)
    time_signature_numerator = QSpinBox()
    time_signature_numerator.setObjectName("musicTimeSignatureNumerator")
    time_signature_numerator.setRange(1, 32)
    time_signature_numerator.setValue(4)
    time_signature_denominator = QComboBox()
    time_signature_denominator.setObjectName("musicTimeSignatureDenominator")
    time_signature_denominator.addItems(["2", "4", "8", "16", "32", "64"])
    time_signature_denominator.setCurrentText("4")
    project_form.addRow("Project", project_name)
    project_form.addRow("Tempo (BPM)", tempo)
    project_form.addRow("Time signature numerator", time_signature_numerator)
    project_form.addRow("Time signature denominator", time_signature_denominator)
    layout.addLayout(project_form)

    create_button = QPushButton("Create project")
    create_button.setObjectName("createMusicProjectButton")
    project_id = QLabel("No project")
    project_id.setObjectName("musicProjectId")
    layout.addWidget(create_button)
    layout.addWidget(project_id)
    project_controls = QHBoxLayout()
    project_picker = QComboBox()
    project_picker.setObjectName("musicProjectPicker")
    refresh_projects_button = QPushButton("Refresh projects")
    refresh_projects_button.setObjectName("refreshMusicProjectsButton")
    open_project_button = QPushButton("Open selected")
    open_project_button.setObjectName("openMusicProjectButton")
    save_project_button = QPushButton("Save project")
    save_project_button.setObjectName("saveMusicProjectButton")
    project_controls.addWidget(project_picker)
    project_controls.addWidget(refresh_projects_button)
    project_controls.addWidget(open_project_button)
    project_controls.addWidget(save_project_button)
    layout.addLayout(project_controls)

    editor_form = QFormLayout()
    track_name = QLineEdit("Piano")
    track_name.setObjectName("musicTrackName")
    instrument = QComboBox()
    instrument.setObjectName("musicInstrument")
    instrument.addItems(["sine", *INSTRUMENT_PRESETS, "percussion"])
    track_volume = QDoubleSpinBox()
    track_volume.setObjectName("musicTrackVolume")
    track_volume.setRange(0, 1)
    track_volume.setSingleStep(0.1)
    track_volume.setValue(1)
    track_muted = QCheckBox("Mute selected track")
    track_muted.setObjectName("musicTrackMuted")
    track_picker = QComboBox()
    track_picker.setObjectName("musicTrackPicker")
    note = QLineEdit("C4")
    note.setObjectName("musicNote")
    duration_beats = QDoubleSpinBox()
    duration_beats.setObjectName("musicDurationBeats")
    duration_beats.setRange(0.01, 128)
    duration_beats.setValue(1)
    start_beats = QDoubleSpinBox()
    start_beats.setObjectName("musicStartBeats")
    start_beats.setRange(0, 4096)
    start_beats.setValue(0)
    velocity = QDoubleSpinBox()
    velocity.setObjectName("musicVelocity")
    velocity.setRange(0, 1)
    velocity.setSingleStep(0.1)
    velocity.setValue(0.8)
    chord_root = QLineEdit("C4")
    chord_root.setObjectName("musicChordRoot")
    chord_type = QComboBox()
    chord_type.setObjectName("musicChordType")
    chord_type.addItems(
        ["major", "minor", "diminished", "augmented", "major_seventh", "minor_seventh"]
    )
    editor_form.addRow("Track name", track_name)
    editor_form.addRow("Instrument", instrument)
    editor_form.addRow("Target track", track_picker)
    editor_form.addRow("Track volume", track_volume)
    editor_form.addRow("Track mute", track_muted)
    editor_form.addRow("Note", note)
    editor_form.addRow("Chord root", chord_root)
    editor_form.addRow("Chord type", chord_type)
    editor_form.addRow("Duration (beats)", duration_beats)
    editor_form.addRow("Start (beats)", start_beats)
    editor_form.addRow("Velocity", velocity)
    layout.addLayout(editor_form)

    add_track_button = QPushButton("Add track")
    add_track_button.setObjectName("addMusicTrackButton")
    add_note_button = QPushButton("Add note")
    add_note_button.setObjectName("addMusicNoteButton")
    add_chord_button = QPushButton("Add chord")
    add_chord_button.setObjectName("addMusicChordButton")
    add_scale_button = QPushButton("Add major scale")
    add_scale_button.setObjectName("addMusicScaleButton")
    add_arpeggio_button = QPushButton("Add arpeggio")
    add_arpeggio_button.setObjectName("addMusicArpeggioButton")
    add_rhythm_button = QPushButton("Add rhythm")
    add_rhythm_button.setObjectName("addMusicRhythmButton")
    render_button = QPushButton("Render and export WAV")
    render_button.setObjectName("renderMusicButton")
    buttons = QHBoxLayout()
    buttons.addWidget(add_track_button)
    buttons.addWidget(add_note_button)
    buttons.addWidget(add_chord_button)
    buttons.addWidget(add_scale_button)
    buttons.addWidget(add_arpeggio_button)
    buttons.addWidget(add_rhythm_button)
    buttons.addWidget(render_button)
    layout.addLayout(buttons)

    clip_controls = QHBoxLayout()
    move_clip_button = QPushButton("Move selected to start beat")
    move_clip_button.setObjectName("moveMusicClipButton")
    duplicate_clip_button = QPushButton("Duplicate selected")
    duplicate_clip_button.setObjectName("duplicateMusicClipButton")
    remove_clip_button = QPushButton("Remove selected")
    remove_clip_button.setObjectName("removeMusicClipButton")
    edit_operation = QComboBox()
    edit_operation.setObjectName("musicClipEditOperation")
    edit_operation.addItems(["reverse", "fade-in", "fade-out", "normalize"])
    edit_amount = QDoubleSpinBox()
    edit_amount.setObjectName("musicClipEditAmount")
    edit_amount.setRange(0, 60)
    edit_amount.setValue(0.1)
    edit_clip_button = QPushButton("Apply edit")
    edit_clip_button.setObjectName("editMusicClipButton")
    quantize_subdivision = QDoubleSpinBox()
    quantize_subdivision.setObjectName("musicQuantizeSubdivision")
    quantize_subdivision.setRange(0.0625, 16)
    quantize_subdivision.setDecimals(4)
    quantize_subdivision.setSingleStep(0.125)
    quantize_subdivision.setValue(0.25)
    quantize_clip_button = QPushButton("Quantize selected")
    quantize_clip_button.setObjectName("quantizeMusicClipButton")
    transpose_semitones = QSpinBox()
    transpose_semitones.setObjectName("musicTransposeSemitones")
    transpose_semitones.setRange(-24, 24)
    transpose_clip_button = QPushButton("Transpose selected")
    transpose_clip_button.setObjectName("transposeMusicClipButton")
    clip_controls.addWidget(move_clip_button)
    clip_controls.addWidget(duplicate_clip_button)
    clip_controls.addWidget(remove_clip_button)
    clip_controls.addWidget(edit_operation)
    clip_controls.addWidget(edit_amount)
    clip_controls.addWidget(edit_clip_button)
    clip_controls.addWidget(quantize_subdivision)
    clip_controls.addWidget(quantize_clip_button)
    clip_controls.addWidget(transpose_semitones)
    clip_controls.addWidget(transpose_clip_button)
    layout.addLayout(clip_controls)

    export_controls = QHBoxLayout()
    export_subtype = QComboBox()
    export_subtype.setObjectName("musicExportSubtype")
    export_subtype.addItems(["PCM_16", "PCM_24", "FLOAT"])
    export_controls.addWidget(QLabel("WAV encoding"))
    export_controls.addWidget(export_subtype)
    layout.addLayout(export_controls)

    playback_controls = QHBoxLayout()
    play_button = QPushButton("Play")
    play_button.setObjectName("playMusicButton")
    pause_button = QPushButton("Pause")
    pause_button.setObjectName("pauseMusicButton")
    resume_button = QPushButton("Resume")
    resume_button.setObjectName("resumeMusicButton")
    stop_button = QPushButton("Stop")
    stop_button.setObjectName("stopMusicButton")
    restart_button = QPushButton("Restart")
    restart_button.setObjectName("restartMusicButton")
    playback_position = QLabel("0.00 s")
    playback_position.setObjectName("musicPlaybackPosition")
    for button in (
        play_button,
        pause_button,
        resume_button,
        stop_button,
        restart_button,
    ):
        playback_controls.addWidget(button)
    playback_controls.addWidget(playback_position)
    layout.addLayout(playback_controls)

    clips = QListWidget()
    clips.setObjectName("musicClips")
    layout.addWidget(clips)
    status = QLabel("Create a project to begin.")
    status.setObjectName("musicStatus")
    layout.addWidget(status)

    project_store = ProjectStore(project_directory)
    active_editor: MusicEditor | None = None
    player = QtAudioPlayer(widget)
    playback_timer = QTimer(widget)
    playback_timer.setInterval(100)

    def persist() -> None:
        if active_editor is not None:
            project_store.save(active_editor.project)
            project_id.setText(active_editor.project.project_id)

    def selected_clip() -> tuple[str, str] | None:
        item = clips.currentItem()
        if item is None:
            return None
        track_id, clip_id = item.data(Qt.ItemDataRole.UserRole)
        return str(track_id), str(clip_id)

    def add_clip_item(
        track: Track, clip: Clip, label: str, project: MusicProject
    ) -> None:
        item = QListWidgetItem(
            f"{track.name}: {label} at beat {clip.start_beats:g} "
            f"({clip.duration_beats(project):g} beats)"
        )
        item.setData(Qt.ItemDataRole.UserRole, (track.track_id, clip.clip_id))
        clips.addItem(item)
        clips.setCurrentItem(item)

    def update_clip_item(track: Track, clip: Clip, project: MusicProject) -> None:
        item = clips.currentItem()
        if item is not None:
            item.setText(
                f"{track.name}: {describe_clip(clip)} at beat "
                f"{clip.start_beats:g} ({clip.duration_beats(project):g} beats)"
            )

    def show_error(error: Exception) -> None:
        QMessageBox.warning(widget, "Music editor", str(error))
        status.setText(str(error))

    def refresh_project_picker(selected_id: str | None = None) -> None:
        if selected_id is None and active_editor is not None:
            selected_id = active_editor.project.project_id
        try:
            projects = project_store.list_projects()
        except (OSError, KeyError, TypeError, ValueError) as error:
            show_error(error)
            return
        project_picker.clear()
        for project in projects:
            project_picker.addItem(project["name"], project["project_id"])
        selected_index = project_picker.findData(selected_id)
        if selected_index >= 0:
            project_picker.setCurrentIndex(selected_index)
        open_project_button.setEnabled(project_picker.count() > 0)

    def describe_clip(clip: Clip) -> str:
        metadata = clip.source_metadata
        if "note" in metadata:
            return str(metadata["note"])
        if "root_note" in metadata and "chord_type" in metadata:
            return f"{metadata['root_note']} {metadata['chord_type']}"
        if "root_note" in metadata:
            return str(metadata["root_note"])
        return str(metadata.get("generator", "clip"))

    def refresh_clip_list(project: MusicProject) -> None:
        clips.clear()
        for track in project.tracks:
            for clip in track.clips:
                add_clip_item(track, clip, describe_clip(clip), project)

    def create_project() -> None:
        nonlocal active_editor
        try:
            project = MusicProject(
                project_name.text(),
                tempo.value(),
                (
                    time_signature_numerator.value(),
                    int(time_signature_denominator.currentText()),
                ),
            )
            project_store.save(project)
            active_editor = MusicEditor(project)
        except (OSError, ValueError) as error:
            show_error(error)
            return
        track_picker.clear()
        clips.clear()
        project_id.setText(project.project_id)
        refresh_project_picker(project.project_id)
        status.setText(f"Created {project.name}")

    def open_project() -> None:
        nonlocal active_editor
        selected_id = project_picker.currentData()
        if selected_id is None:
            status.setText("Select a saved project first.")
            return
        try:
            project = project_store.load(str(selected_id))
        except (OSError, KeyError, TypeError, ValueError) as error:
            show_error(error)
            return
        active_editor = MusicEditor(project)
        project_name.setText(project.name)
        tempo.blockSignals(True)
        tempo.setValue(project.tempo)
        tempo.blockSignals(False)
        time_signature_numerator.blockSignals(True)
        time_signature_numerator.setRange(1, max(32, project.time_signature[0]))
        time_signature_numerator.setValue(project.time_signature[0])
        time_signature_numerator.blockSignals(False)
        time_signature_denominator.blockSignals(True)
        if time_signature_denominator.findText(str(project.time_signature[1])) < 0:
            time_signature_denominator.addItem(str(project.time_signature[1]))
        time_signature_denominator.setCurrentText(str(project.time_signature[1]))
        time_signature_denominator.blockSignals(False)
        track_picker.blockSignals(True)
        track_picker.clear()
        for track in project.tracks:
            track_picker.addItem(track.name, track.track_id)
        track_picker.blockSignals(False)
        if track_picker.count():
            track_picker.setCurrentIndex(0)
        update_track_controls()
        refresh_clip_list(project)
        project_id.setText(project.project_id)
        status.setText(f"Opened {project.name}")
        refresh_project_picker(project.project_id)

    def save_project() -> None:
        if active_editor is None:
            status.setText("Create or open a project first.")
            return
        try:
            persist()
        except (OSError, TypeError, ValueError) as error:
            show_error(error)
            return
        status.setText(f"Saved {active_editor.project.name}")

    def change_tempo(value: float) -> None:
        if active_editor is None:
            return
        try:
            active_editor.project.set_tempo(value)
            persist()
        except (OSError, TypeError, ValueError) as error:
            show_error(error)

    def change_time_signature() -> None:
        if active_editor is None:
            return
        try:
            active_editor.project.set_time_signature(
                (
                    time_signature_numerator.value(),
                    int(time_signature_denominator.currentText()),
                )
            )
            persist()
        except (OSError, TypeError, ValueError) as error:
            show_error(error)

    def add_track() -> None:
        if active_editor is None:
            status.setText("Create a project first.")
            return
        try:
            track = active_editor.add_track(
                track_name.text(),
                instrument.currentText(),
                track_volume.value(),
            )
            persist()
        except (OSError, ValueError) as error:
            show_error(error)
            return
        track_picker.addItem(track.name, track.track_id)
        track_picker.setCurrentIndex(track_picker.count() - 1)
        track_muted.setChecked(track.muted)
        status.setText(f"Added {track.name} track")

    def add_note() -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            status.setText("Create a project and add a track first.")
            return
        try:
            clip = active_editor.add_note(
                track_picker.currentData(),
                note.text(),
                duration_beats.value(),
                velocity.value(),
                start_beats.value(),
            )
            persist()
        except (OSError, TypeError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_picker.currentData())
        add_clip_item(
            track,
            clip,
            str(clip.source_metadata["note"]),
            active_editor.project,
        )
        status.setText("Added note")

    def add_chord() -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            status.setText("Create a project and add a track first.")
            return
        try:
            clip = active_editor.add_chord(
                track_picker.currentData(),
                chord_root.text(),
                chord_type.currentText(),
                duration_beats.value(),
                velocity.value(),
                start_beats.value(),
            )
            persist()
        except (OSError, TypeError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_picker.currentData())
        add_clip_item(
            track,
            clip,
            f"{clip.source_metadata['root_note']} {clip.source_metadata['chord_type']}",
            active_editor.project,
        )
        status.setText("Added chord")

    def add_scale() -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            status.setText("Create a project and add a track first.")
            return
        try:
            clip = active_editor.add_scale(
                track_picker.currentData(),
                note.text(),
                "major",
                duration_beats.value(),
                velocity.value(),
                start_beats.value(),
            )
            persist()
        except (OSError, TypeError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_picker.currentData())
        add_clip_item(
            track,
            clip,
            f"{clip.source_metadata['root_note']} major scale",
            active_editor.project,
        )
        status.setText("Added scale")

    def add_arpeggio() -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            status.setText("Create a project and add a track first.")
            return
        try:
            clip = active_editor.add_arpeggio(
                track_picker.currentData(),
                chord_root.text(),
                chord_type.currentText(),
                duration_beats.value(),
                velocity.value(),
                start_beats.value(),
            )
            persist()
        except (OSError, TypeError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_picker.currentData())
        add_clip_item(
            track,
            clip,
            f"{clip.source_metadata['root_note']} arpeggio",
            active_editor.project,
        )
        status.setText("Added arpeggio")

    def add_rhythm() -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            status.setText("Create a project and add a track first.")
            return
        try:
            clip = active_editor.add_rhythm(track_picker.currentData(), bars=1)
            persist()
        except (OSError, TypeError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_picker.currentData())
        add_clip_item(
            track,
            clip,
            "1-bar rhythm",
            active_editor.project,
        )
        status.setText("Added rhythm")

    def update_track_controls() -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            return
        track = active_editor.project.get_track(track_picker.currentData())
        track_volume.setValue(track.volume)
        track_muted.setChecked(track.muted)

    def change_track_volume(value: float) -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            return
        try:
            active_editor.set_track_volume(track_picker.currentData(), value)
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)

    def change_track_mute(muted: bool) -> None:
        if active_editor is None or track_picker.currentIndex() < 0:
            return
        try:
            active_editor.set_track_muted(track_picker.currentData(), muted)
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)

    def move_selected_clip() -> None:
        selected = selected_clip()
        if active_editor is None or selected is None:
            status.setText("Select a clip first.")
            return
        try:
            track_id, clip_id = selected
            clip = active_editor.move_clip(track_id, clip_id, start_beats.value())
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_id)
        update_clip_item(track, clip, active_editor.project)

    def quantize_selected_clip() -> None:
        selected = selected_clip()
        if active_editor is None or selected is None:
            status.setText("Select a clip first.")
            return
        try:
            track_id, clip_id = selected
            clip = active_editor.quantize_clip(
                track_id, clip_id, quantize_subdivision.value()
            )
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_id)
        update_clip_item(track, clip, active_editor.project)
        status.setText(f"Quantized to {quantize_subdivision.value():g} beats")

    def transpose_selected_clip() -> None:
        selected = selected_clip()
        if active_editor is None or selected is None:
            status.setText("Select a clip first.")
            return
        try:
            track_id, clip_id = selected
            clip = active_editor.transpose_clip(
                track_id, clip_id, transpose_semitones.value()
            )
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_id)
        update_clip_item(track, clip, active_editor.project)
        status.setText(f"Transposed by {transpose_semitones.value()} semitones")

    def duplicate_selected_clip() -> None:
        selected = selected_clip()
        if active_editor is None or selected is None:
            status.setText("Select a clip first.")
            return
        try:
            track_id, clip_id = selected
            clip = active_editor.duplicate_clip(
                track_id, clip_id, offset_beats=duration_beats.value()
            )
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)
            return
        track = active_editor.project.get_track(track_id)
        add_clip_item(
            track,
            clip,
            str(clip.source_metadata.get("note", clip.source_metadata.get("kind"))),
            active_editor.project,
        )

    def remove_selected_clip() -> None:
        selected = selected_clip()
        if active_editor is None or selected is None:
            status.setText("Select a clip first.")
            return
        try:
            track_id, clip_id = selected
            active_editor.remove_clip(track_id, clip_id)
            persist()
        except (OSError, KeyError) as error:
            show_error(error)
            return
        clips.takeItem(clips.currentRow())

    def edit_selected_clip() -> None:
        selected = selected_clip()
        if active_editor is None or selected is None:
            status.setText("Select a clip first.")
            return
        try:
            track_id, clip_id = selected
            operation = edit_operation.currentText()
            if operation == "reverse":
                active_editor.reverse_clip(track_id, clip_id)
            elif operation == "fade-in":
                active_editor.fade_clip_in(track_id, clip_id, edit_amount.value())
            elif operation == "fade-out":
                active_editor.fade_clip_out(track_id, clip_id, edit_amount.value())
            else:
                active_editor.normalize_clip(track_id, clip_id, edit_amount.value())
            persist()
        except (OSError, ValueError, KeyError) as error:
            show_error(error)
            return
        status.setText(f"Applied {edit_operation.currentText()}")

    def render() -> None:
        if active_editor is None:
            status.setText("Create a project first.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            widget,
            "Export music project",
            f"{active_editor.project.name}.wav",
            "WAV audio (*.wav)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".wav":
            path = path.with_suffix(".wav")
        try:
            save_wav(
                active_editor.render(),
                path,
                subtype=export_subtype.currentText(),
            )
        except (OSError, ValueError) as error:
            show_error(error)
            return
        status.setText(f"Exported {path}")

    def update_playback_position() -> None:
        playback_position.setText(f"{player.position_seconds:.2f} s")

    def play() -> None:
        if active_editor is None:
            status.setText("Create a project first.")
            return
        try:
            player.play(active_editor.render())
        except (OSError, RuntimeError, ValueError) as error:
            show_error(error)
            return
        playback_timer.start()
        update_playback_position()

    def stop_playback() -> None:
        player.stop()
        playback_timer.stop()
        update_playback_position()

    def finish_playback() -> None:
        playback_timer.stop()
        update_playback_position()

    create_button.clicked.connect(create_project)
    refresh_projects_button.clicked.connect(refresh_project_picker)
    open_project_button.clicked.connect(open_project)
    save_project_button.clicked.connect(save_project)
    tempo.valueChanged.connect(change_tempo)
    time_signature_numerator.valueChanged.connect(
        lambda _value: change_time_signature()
    )
    time_signature_denominator.currentTextChanged.connect(
        lambda _value: change_time_signature()
    )
    add_track_button.clicked.connect(add_track)
    add_note_button.clicked.connect(add_note)
    add_chord_button.clicked.connect(add_chord)
    add_scale_button.clicked.connect(add_scale)
    add_arpeggio_button.clicked.connect(add_arpeggio)
    add_rhythm_button.clicked.connect(add_rhythm)
    track_picker.currentIndexChanged.connect(update_track_controls)
    track_volume.valueChanged.connect(change_track_volume)
    track_muted.toggled.connect(change_track_mute)
    move_clip_button.clicked.connect(move_selected_clip)
    duplicate_clip_button.clicked.connect(duplicate_selected_clip)
    remove_clip_button.clicked.connect(remove_selected_clip)
    edit_clip_button.clicked.connect(edit_selected_clip)
    quantize_clip_button.clicked.connect(quantize_selected_clip)
    transpose_clip_button.clicked.connect(transpose_selected_clip)
    render_button.clicked.connect(render)
    play_button.clicked.connect(play)
    pause_button.clicked.connect(player.pause)
    resume_button.clicked.connect(player.resume)
    stop_button.clicked.connect(stop_playback)
    restart_button.clicked.connect(play)
    playback_timer.timeout.connect(update_playback_position)
    player.playback_finished.connect(finish_playback)
    player.playback_error.connect(lambda message: show_error(RuntimeError(message)))
    refresh_project_picker()
    return widget
