from __future__ import annotations

import numpy as np
from PyQt6.QtMultimedia import QAudio

from wavesearch.gui import playback
from wavesearch.synth import SyntheticAudio


class FakeSignal:
    def connect(self, callback) -> None:
        self.callback = callback


class FakeAudioSink:
    instance: FakeAudioSink | None = None

    def __init__(self, _device, audio_format, _parent) -> None:
        self.audio_format = audio_format
        self.stateChanged = FakeSignal()
        self.started_with = None
        self.paused = False
        self.stopped = False
        FakeAudioSink.instance = self

    def start(self, buffer) -> None:
        self.started_with = buffer

    def processedUSecs(self) -> int:
        return 250_000

    def error(self) -> QAudio.Error:
        return QAudio.Error.NoError

    def suspend(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def stop(self) -> None:
        self.stopped = True

    def deleteLater(self) -> None:
        pass


class FakeAudioDevice:
    def isNull(self) -> bool:
        return False

    def isFormatSupported(self, _audio_format) -> bool:
        return True


class FakeMediaDevices:
    @staticmethod
    def defaultAudioOutput() -> FakeAudioDevice:
        return FakeAudioDevice()


def test_audio_to_pcm16_scales_out_of_range_signal() -> None:
    audio = SyntheticAudio(np.array([-2.0, 0.0, 2.0]), sample_rate=8_000)

    pcm = np.frombuffer(playback.audio_to_pcm16(audio), dtype="<i2")

    np.testing.assert_array_equal(pcm, [-32767, 0, 32767])


def test_qt_audio_player_controls_sink_without_waiting_for_audio_device(
    monkeypatch,
) -> None:
    monkeypatch.setattr(playback, "QAudioSink", FakeAudioSink)
    monkeypatch.setattr(playback, "QMediaDevices", FakeMediaDevices)
    player = playback.QtAudioPlayer()
    audio = SyntheticAudio(np.ones((800, 1), dtype=np.float32), sample_rate=8_000)

    player.play(audio)
    sink = FakeAudioSink.instance
    assert sink is not None
    assert sink.started_with is not None
    assert player.position_seconds == 0.25
    player.pause()
    assert sink.paused
    player.resume()
    assert not sink.paused
    finished = []
    player.playback_finished.connect(lambda: finished.append(True))
    sink.stateChanged.callback(QAudio.State.StoppedState)

    assert finished == [True]
    player.stop()

    assert sink.stopped
    assert player.position_seconds == 0
