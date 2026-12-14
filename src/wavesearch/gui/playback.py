"""Non-blocking Qt Multimedia playback for rendered music projects."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QObject, pyqtSignal
from PyQt6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

from wavesearch.synth.models import SyntheticAudio


def audio_to_pcm16(audio: SyntheticAudio) -> bytes:
    """Encode finite float samples as bounded signed 16-bit little-endian PCM."""
    samples = audio.samples.astype(np.float64, copy=False)
    peak = float(np.max(np.abs(samples)))
    if peak > 1:
        samples = samples / peak
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    return pcm.tobytes()


class QtAudioPlayer(QObject):
    """Play an in-memory audio signal asynchronously through Qt Multimedia."""

    playback_finished = pyqtSignal(arguments=[])
    playback_error = pyqtSignal(str, arguments=["message"])

    def __init__(self, parent: QObject | None = None) -> None:
        if parent is None:
            super().__init__()
        else:
            super().__init__(parent)
        self._sink: QAudioSink | None = None
        self._buffer: QBuffer | None = None

    @property
    def position_seconds(self) -> float:
        """Return the number of seconds already consumed by the output device."""
        if self._sink is None:
            return 0.0
        return self._sink.processedUSecs() / 1_000_000

    def play(self, audio: SyntheticAudio) -> None:
        """Start playback and return immediately to the Qt event loop."""
        self.stop()
        device = QMediaDevices.defaultAudioOutput()
        audio_format = QAudioFormat()
        audio_format.setSampleRate(audio.sample_rate)
        audio_format.setChannelCount(audio.channels or 1)
        audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if device.isNull() or not device.isFormatSupported(audio_format):
            raise RuntimeError(
                "The default audio output does not support this project's "
                "sample rate and channel count."
            )

        buffer = QBuffer(self)
        buffer.setData(QByteArray(audio_to_pcm16(audio)))
        if not buffer.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError("Could not open the in-memory playback buffer.")
        sink = QAudioSink(device, audio_format, self)
        sink.stateChanged.connect(self._handle_sink_state)
        self._buffer = buffer
        self._sink = sink
        sink.start(buffer)

    def pause(self) -> None:
        """Suspend playback without blocking the GUI thread."""
        if self._sink is not None:
            self._sink.suspend()

    def resume(self) -> None:
        """Resume suspended playback."""
        if self._sink is not None:
            self._sink.resume()

    def stop(self) -> None:
        """Stop playback and release the current in-memory buffer."""
        sink, self._sink = self._sink, None
        if sink is not None:
            sink.stop()
            sink.deleteLater()
        buffer, self._buffer = self._buffer, None
        if buffer is not None:
            buffer.close()
            buffer.deleteLater()

    def _handle_sink_state(self, state: QAudio.State) -> None:
        if state == QAudio.State.StoppedState and self._sink is not None:
            error = self._sink.error()
            self.stop()
            if error == QAudio.Error.NoError:
                self.playback_finished.emit()
            else:
                self.playback_error.emit(f"Audio playback failed: {error.name}")
