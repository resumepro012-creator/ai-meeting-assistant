from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.ml import stt as stt_module
from app.ml.classifier import Prediction
from app.ml.notes import ExtractiveSummarizer
from app.ml.transcript_io import RawSegment
from app.services import audio_capture_service as audio_capture_module
from app.services.audio_capture_service import (
    AudioCaptureService,
    RecordingError,
    RecordingSession,
)


def test_recording_requires_explicit_consent() -> None:
    service = AudioCaptureService()

    with pytest.raises(RecordingError, match="authorized to record"):
        service.start_recording("user-1", "course-1", consent_confirmed=False)

    assert service._session is None


def test_live_results_include_classification_and_quiz_announcement(monkeypatch) -> None:
    text = "There will be a short quiz on convolution at the start of next class."
    monkeypatch.setattr(
        audio_capture_module,
        "transcribe_audio_samples",
        lambda _audio: [RawSegment(text=text, start=0.5, end=4.0)],
    )

    class FakeClassifier:
        def classify(self, texts: list[str]) -> list[Prediction]:
            assert texts == [text]
            return [Prediction(label="INFORMATION", confidence=0.91, method="test")]

    session = RecordingSession(
        user_id="user-1",
        course_id="course-1",
        file_path=Path("unused.wav"),
    )

    AudioCaptureService._process_live_window(
        session,
        FakeClassifier(),
        ExtractiveSummarizer(),
        np.zeros(8 * 16_000, dtype=np.float32),
        window_start=8.0,
    )

    assert session.live_transcript[0]["category"] == "INFORMATION"
    assert session.live_transcript[0]["start_seconds"] == 8.5
    assert session.live_announcements == [
        {"text": text, "category": "Quiz", "source_seconds": 8.5}
    ]
    assert text in session.live_summary


def test_live_status_is_scoped_to_the_recording_owner() -> None:
    service = AudioCaptureService()
    session = RecordingSession(
        user_id="owner",
        course_id="course-1",
        file_path=Path("unused.wav"),
    )
    service._session = session

    assert service.get_live_status("owner")["active"] is True
    assert service.get_live_status("other-user")["status"] == "idle"


def test_live_worker_keeps_offsets_when_audio_queue_has_a_gap(monkeypatch) -> None:
    text = "There will be a short quiz on convolution at the start of next class."
    monkeypatch.setattr(audio_capture_module, "load_speech_model", lambda: None)
    monkeypatch.setattr(
        audio_capture_module,
        "transcribe_audio_samples",
        lambda _audio: [RawSegment(text=text, start=0.5, end=2.0)],
    )

    class FakeClassifier:
        def classify(self, texts: list[str]) -> list[Prediction]:
            return [
                Prediction(label="INFORMATION", confidence=0.91, method="test")
                for _ in texts
            ]

    monkeypatch.setattr(audio_capture_module, "get_classifier", FakeClassifier)
    session = RecordingSession(
        user_id="user-1",
        course_id="course-1",
        file_path=Path("unused.wav"),
    )
    one_second = np.zeros(16_000, dtype=np.float32)
    for offset in (0, 1, 2, 10, 11, 12):
        session.live_chunks.put_nowait((float(offset), one_second))
    session.stop_event.set()

    AudioCaptureService()._live_transcription_worker(session)

    assert [item["start_seconds"] for item in session.live_transcript] == [0.5, 10.5]
    assert session.live_processed_seconds == 13.0
    assert session.live_status == "stopped"


def test_live_transcription_normalizes_quiet_loopback_audio(monkeypatch) -> None:
    class FakeWhisperModel:
        received_audio: np.ndarray | None = None

        def transcribe(self, audio: np.ndarray, **_kwargs):
            self.received_audio = audio
            return iter([SimpleNamespace(text="spoken words", start=0.0, end=1.0)]), None

    model = FakeWhisperModel()
    monkeypatch.setattr(stt_module, "_whisper_model", model)

    segments = stt_module.transcribe_audio_samples(
        np.full(16_000, 0.01, dtype=np.float32)
    )

    assert model.received_audio is not None
    assert float(np.max(np.abs(model.received_audio))) == pytest.approx(0.18)
    assert [(segment.text, segment.start, segment.end) for segment in segments] == [
        ("spoken words", 0.0, 1.0)
    ]


def test_recording_endpoint_rejects_missing_consent(client, new_user) -> None:
    created = client.post(
        "/api/classes",
        headers=new_user["headers"],
        json={"title": "Authorized capture test", "subject": "Testing"},
    )
    assert created.status_code == 201, created.text

    response = client.post(
        f"/api/meetings/recording/start?course_id={created.json()['id']}",
        headers=new_user["headers"],
    )

    assert response.status_code == 400
    assert "informed its participants" in response.json()["detail"]


def test_live_recording_endpoint_returns_camel_case_status(client, new_user) -> None:
    response = client.get(
        "/api/meetings/recording/live",
        headers=new_user["headers"],
    )

    assert response.status_code == 200
    assert response.json() == {
        "active": False,
        "status": "idle",
        "processedSeconds": 0.0,
        "transcript": [],
        "announcements": [],
        "summary": "",
        "error": None,
        "warning": None,
    }
