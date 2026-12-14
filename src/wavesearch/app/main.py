"""FastAPI application."""

from __future__ import annotations

from io import BytesIO
from typing import Literal

import soundfile as sf
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field, model_validator

from wavesearch.app.music import router as music_router
from wavesearch.synth import generate_instrument_note, generate_sine, note_to_frequency

app = FastAPI(title="WaveSearch API")
app.include_router(music_router)


class SineRequest(BaseModel):
    """Validated request for generating an audio tone."""

    frequency_hz: float = Field(default=440.0, gt=0)
    duration_seconds: float = Field(default=1.0, gt=0, le=60)
    amplitude: float = Field(default=0.8, ge=0, le=1)
    sample_rate: int = Field(default=44_100, ge=8_000, le=192_000)

    @model_validator(mode="after")
    def check_frequency_below_nyquist(self) -> SineRequest:
        if self.frequency_hz >= self.sample_rate / 2:
            raise ValueError("frequency_hz must be below the Nyquist frequency.")
        return self


class InstrumentNoteRequest(BaseModel):
    """Validated request for generating an instrument-like note."""

    note: int | float | str = "A4"
    instrument: Literal["piano", "guitar", "flute", "violin"] = "piano"
    duration_seconds: float = Field(default=1.0, gt=0, le=60)
    amplitude: float = Field(default=0.8, ge=0, le=1)
    sample_rate: int = Field(default=44_100, ge=8_000, le=192_000)

    @model_validator(mode="after")
    def check_note_below_nyquist(self) -> InstrumentNoteRequest:
        frequency_hz = note_to_frequency(self.note)
        if frequency_hz >= self.sample_rate / 2:
            raise ValueError("note must be below the Nyquist frequency.")
        return self


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API is running."""
    return {"status": "ok"}


@app.post("/synth/sine", response_class=Response)
def synthesize_sine(request: SineRequest) -> Response:
    """Generate a sine tone and return it as a PCM-16 WAV response."""
    audio = generate_sine(
        request.frequency_hz,
        request.duration_seconds,
        request.amplitude,
        sample_rate=request.sample_rate,
    )
    buffer = BytesIO()
    sf.write(
        buffer,
        audio.samples,
        audio.sample_rate,
        format="WAV",
        subtype="PCM_16",
    )
    return Response(
        content=buffer.getvalue(),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="wavesearch-tone.wav"'},
    )


@app.post("/synth/instrument-note", response_class=Response)
def synthesize_instrument_note(request: InstrumentNoteRequest) -> Response:
    """Generate an instrument-like note and return it as a PCM-16 WAV."""
    audio = generate_instrument_note(
        request.note,
        request.duration_seconds,
        request.instrument,
        request.amplitude,
        request.sample_rate,
    )
    buffer = BytesIO()
    sf.write(
        buffer,
        audio.samples,
        audio.sample_rate,
        format="WAV",
        subtype="PCM_16",
    )
    return Response(
        content=buffer.getvalue(),
        media_type="audio/wav",
        headers={
            "Content-Disposition": (
                'attachment; filename="wavesearch-instrument-note.wav"'
            )
        },
    )
