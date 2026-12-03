
"""Continuous system-audio capture for meeting recordings."""

from __future__ import annotations

import logging
import queue
import re
import threading
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundcard as sc

from app.core.config import settings
from app.ml.classifier import SegmentClassifier, get_classifier
from app.ml.extractors import run_extraction
from app.ml.notes import ExtractiveSummarizer
from app.ml.stt import load_speech_model, transcribe_audio_samples
from app.ml.types import PipelineSegment

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
CHUNK_SECONDS = 1
LIVE_WINDOW_SECONDS = 8
LIVE_QUEUE_SECONDS = 60
START_TIMEOUT_SECONDS = 15
STOP_TIMEOUT_SECONDS = 10
LIVE_STOP_TIMEOUT_SECONDS = 60


class RecordingError(RuntimeError):
    """Raised when an audio recording cannot start or stop safely."""


@dataclass
class RecordingSession:
    user_id: str
    course_id: str
    file_path: Path
    stop_event: threading.Event = field(default_factory=threading.Event)
    ready_event: threading.Event = field(default_factory=threading.Event)
    live_chunks: queue.Queue[tuple[float, np.ndarray]] = field(
        default_factory=lambda: queue.Queue(maxsize=LIVE_QUEUE_SECONDS)
    )
    live_lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    live_thread: threading.Thread | None = None
    error: str | None = None
    live_status: str = "starting"
    live_error: str | None = None
    live_warning: str | None = None
    live_processed_seconds: float = 0.0
    live_transcript: list[dict] = field(default_factory=list)
    live_announcements: list[dict] = field(default_factory=list)
    live_summary: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None
    frames_written: int = 0
    channels: int = 0
    device_name: str = ""


class AudioCaptureService:
    """Allows one continuous system-audio recording at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: RecordingSession | None = None

    def start_recording(
        self, user_id: str, course_id: str, consent_confirmed: bool
    ) -> dict:
        """Start capturing the default Windows output device."""

        if not consent_confirmed:
            raise RecordingError(
                "Confirm that you are authorized to record and transcribe this meeting "
                "and have informed its participants."
            )

        with self._lock:
            if self._session is not None:
                raise RecordingError(
                    "A recording session is already active or awaiting cleanup."
                )

            safe_course_id = re.sub(r"[^A-Za-z0-9_-]", "_", course_id)
            recording_dir = Path(settings.upload_dir) / safe_course_id
            recording_dir.mkdir(parents=True, exist_ok=True)

            filename = f"meeting_recording_{uuid.uuid4().hex}.wav"
            file_path = recording_dir / filename

            session = RecordingSession(
                user_id=user_id,
                course_id=course_id,
                file_path=file_path,
            )

            session.thread = threading.Thread(
                target=self._capture_worker,
                args=(session,),
                name="meeting-audio-capture",
                daemon=True,
            )
            session.live_thread = threading.Thread(
                target=self._live_transcription_worker,
                args=(session,),
                name="meeting-live-transcription",
                daemon=True,
            )

            self._session = session
            session.thread.start()

        # Wait until the worker has opened the audio device and WAV file.
        if not session.ready_event.wait(START_TIMEOUT_SECONDS):
            session.stop_event.set()
            session.thread.join(timeout=STOP_TIMEOUT_SECONDS)
            with self._lock:
                if self._session is session and not session.thread.is_alive():
                    self._session = None
            raise RecordingError("Audio recording did not initialize in time.")

        if session.error:
            session.thread.join(timeout=STOP_TIMEOUT_SECONDS)
            with self._lock:
                if self._session is session and not session.thread.is_alive():
                    self._session = None
            raise RecordingError(session.error)

        session.live_thread.start()

        return {
            "message": "Audio recording started.",
            "course_id": course_id,
            "device": session.device_name,
            "started_at": session.started_at.isoformat(),
            "live_status": session.live_status,
        }

    def stop_recording(self, user_id: str) -> dict:
        """Stop capture and wait for the WAV file to be finalized."""

        with self._lock:
            session = self._session

            if session is None:
                raise RecordingError("There is no active recording.")

            if session.user_id != user_id:
                raise RecordingError("This recording belongs to another user.")

            session.stop_event.set()
            thread = session.thread

        if thread is not None:
            thread.join(timeout=STOP_TIMEOUT_SECONDS)

            if thread.is_alive():
                raise RecordingError(
                    "Recording is still stopping. The WAV file is not ready yet."
                )

        live_thread = session.live_thread
        if live_thread is not None:
            live_thread.join(timeout=LIVE_STOP_TIMEOUT_SECONDS)
            if live_thread.is_alive():
                raise RecordingError(
                    "Live transcription is still finishing. The recording is saved; "
                    "please retry ending the class shortly."
                )

        with self._lock:
            if self._session is session:
                self._session = None

        if session.error:
            raise RecordingError(session.error)

        if not session.file_path.exists():
            raise RecordingError("The recording WAV file was not created.")

        with wave.open(str(session.file_path), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()

        if duration <= 0:
            raise RecordingError("The recording contains no audio frames.")

        session.finished_at = datetime.now(timezone.utc)

        return {
            "message": "Recording stopped and WAV file finalized.",
            "course_id": session.course_id,
            "file_path": str(session.file_path),
            "duration_seconds": round(duration, 2),
            "channels": channels,
            "sample_rate": sample_rate,
            "file_size_bytes": session.file_path.stat().st_size,
            "finished_at": session.finished_at.isoformat(),
        }

    def get_live_status(self, user_id: str) -> dict:
        """Return a consistent snapshot of live transcript and extraction results."""
        with self._lock:
            session = self._session

        if session is None or session.user_id != user_id:
            return {
                "active": False,
                "status": "idle",
                "processed_seconds": 0.0,
                "transcript": [],
                "announcements": [],
                "summary": "",
                "error": None,
                "warning": None,
            }

        with session.live_lock:
            return {
                "active": not session.stop_event.is_set(),
                "status": session.live_status,
                "processed_seconds": round(session.live_processed_seconds, 2),
                "transcript": list(session.live_transcript[-100:]),
                "announcements": list(session.live_announcements),
                "summary": session.live_summary,
                "error": session.live_error,
                "warning": session.live_warning,
            }

    def _capture_worker(self, session: RecordingSession) -> None:
        """Capture audio in a dedicated thread and write PCM16 WAV."""

        try:
            speaker = sc.default_speaker()
            session.device_name = speaker.name

            loopback = sc.get_microphone(
                id=str(speaker.name),
                include_loopback=True,
            )

            with wave.open(str(session.file_path), "wb") as wav:
                first_chunk = True

                while not session.stop_event.is_set():
                    audio = loopback.record(
                        samplerate=SAMPLE_RATE,
                        numframes=SAMPLE_RATE * CHUNK_SECONDS,
                    )

                    audio = np.asarray(audio, dtype=np.float32)

                    if audio.ndim == 1:
                        audio = audio.reshape(-1, 1)

                    if audio.size == 0:
                        continue

                    # Convert stereo system audio to mono.
                    if audio.shape[1] > 1:
                        audio = np.mean(audio, axis=1, keepdims=True)

                    if first_chunk:
                        session.channels = audio.shape[1]
                        wav.setnchannels(session.channels)
                        wav.setsampwidth(2)
                        wav.setframerate(SAMPLE_RATE)
                        session.started_at = datetime.now(timezone.utc)
                        first_chunk = False
                        session.ready_event.set()

                    pcm_audio = (
                        np.clip(audio, -1.0, 1.0) * 32767
                    ).astype("<i2")

                    wav.writeframes(pcm_audio.tobytes())
                    session.frames_written += len(audio)

                    live_thread = session.live_thread
                    if live_thread is not None and (
                        live_thread.ident is None or live_thread.is_alive()
                    ):
                        try:
                            chunk_start = (
                                session.frames_written - len(audio)
                            ) / SAMPLE_RATE
                            session.live_chunks.put_nowait(
                                (chunk_start, audio[:, 0].copy())
                            )
                        except queue.Full:
                            with session.live_lock:
                                session.live_warning = (
                                    "Live transcription is falling behind. The complete "
                                    "recording will still be processed after class."
                                )
                                session.live_status = "lagging"

            logger.info(
                "Audio recording finalized: %s (%s frames)",
                session.file_path,
                session.frames_written,
            )

        except Exception as exc:
            session.error = f"Audio capture failed: {exc}"
            logger.exception(session.error)

        finally:
            session.stop_event.set()
            session.ready_event.set()

    def _live_transcription_worker(self, session: RecordingSession) -> None:
        """Transcribe and classify bounded windows without blocking audio capture."""
        with session.live_lock:
            session.live_status = "loading_model"

        try:
            load_speech_model()
            classifier = get_classifier()
            summarizer = ExtractiveSummarizer()
            buffer: list[np.ndarray] = []
            buffered_frames = 0
            buffer_start = 0.0

            with session.live_lock:
                session.live_status = "listening"

            while not session.stop_event.is_set() or not session.live_chunks.empty():
                try:
                    chunk_start, chunk = session.live_chunks.get(timeout=0.25)
                except queue.Empty:
                    continue

                expected_chunk_start = buffer_start + buffered_frames / SAMPLE_RATE
                if buffered_frames and chunk_start > expected_chunk_start:
                    with session.live_lock:
                        session.live_status = "processing"
                    self._process_live_window(
                        session,
                        classifier,
                        summarizer,
                        np.concatenate(buffer),
                        buffer_start,
                    )
                    buffer = []
                    buffered_frames = 0
                    with session.live_lock:
                        session.live_status = "listening"

                if not buffered_frames:
                    buffer_start = chunk_start
                buffer.append(chunk)
                buffered_frames += len(chunk)

                if buffered_frames < SAMPLE_RATE * LIVE_WINDOW_SECONDS:
                    continue

                window = np.concatenate(buffer)
                with session.live_lock:
                    session.live_status = "processing"
                self._process_live_window(
                    session,
                    classifier,
                    summarizer,
                    window,
                    buffer_start,
                )
                buffer = []
                buffered_frames = 0

                with session.live_lock:
                    session.live_status = "listening"

            if buffered_frames:
                with session.live_lock:
                    session.live_status = "processing"
                self._process_live_window(
                    session,
                    classifier,
                    summarizer,
                    np.concatenate(buffer),
                    buffer_start,
                )

            with session.live_lock:
                if session.live_status not in {"error", "unavailable"}:
                    session.live_status = "stopped"

        except Exception as exc:
            with session.live_lock:
                session.live_status = "error"
                session.live_error = f"Live transcription failed: {exc}"
            logger.exception("Live transcription failed for course %s", session.course_id)

    @staticmethod
    def _process_live_window(
        session: RecordingSession,
        classifier: SegmentClassifier,
        summarizer: ExtractiveSummarizer,
        audio: np.ndarray,
        window_start: float,
    ) -> None:
        raw_segments = transcribe_audio_samples(audio)
        predictions = classifier.classify([segment.text for segment in raw_segments])
        pipeline_segments = [
            PipelineSegment(
                index=0,
                text=raw.text,
                start=window_start + raw.start,
                end=window_start + raw.end,
                category=prediction.label,
                confidence=prediction.confidence,
                method=prediction.method,
            )
            for raw, prediction in zip(raw_segments, predictions, strict=True)
        ]

        with session.live_lock:
            next_index = len(session.live_transcript)
            for segment in pipeline_segments:
                session.live_transcript.append(
                    {
                        "index": next_index,
                        "text": segment.text,
                        "category": segment.category,
                        "confidence": segment.confidence,
                        "start_seconds": segment.start,
                        "end_seconds": segment.end,
                    }
                )
                next_index += 1
            all_segments = [
                PipelineSegment(
                    index=item["index"],
                    text=item["text"],
                    start=item["start_seconds"],
                    end=item["end_seconds"],
                    category=item["category"],
                    confidence=item["confidence"],
                )
                for item in session.live_transcript
            ]
            session.live_processed_seconds = max(
                session.live_processed_seconds,
                window_start + len(audio) / SAMPLE_RATE,
            )

        questions, announcements, _ = run_extraction(
            all_segments, datetime.now(timezone.utc)
        )
        note = summarizer.generate(
            all_segments,
            [item.text for item in questions],
            [item.text for item in announcements],
        )

        with session.live_lock:
            session.live_announcements = [
                {
                    "text": item.text,
                    "category": item.category or "General Announcement",
                    "source_seconds": item.source_seconds,
                }
                for item in announcements
            ]
            session.live_summary = note.summary


audio_capture_service = AudioCaptureService()
