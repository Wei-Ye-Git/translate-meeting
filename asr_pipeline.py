"""Bounded ASR-window construction and decoding for a meeting timeline."""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from asr import build_asr_prompt
from audio_capture import extract_audio_range
from audio_preprocess import highpass
from text_processing import TimedWord, asr_output_issue, select_timed_words_for_target


@dataclass(frozen=True)
class ASRWindowResult:
    words: list
    audio: np.ndarray
    audio_start: int
    glossary_version: int
    latency_seconds: float
    audio_seconds: float
    issue: str | None = None
    primary_error: Exception | None = None
    retry_error: Exception | None = None
    lock_wait_seconds: float = 0.0


def try_acquire_correction_slot(audio_queue, asr_lock, live_audio_active=None):
    """Background decoding may take an idle model, never queue behind live decoding."""
    def live_pending():
        return not audio_queue.empty() or (
            live_audio_active is not None and live_audio_active.is_set()
        )

    if live_pending() or not asr_lock.acquire(blocking=False):
        return False
    if live_pending():
        asr_lock.release()
        return False
    return True


def transcribe_audio_window(
    source_chunks,
    recent_chunks,
    committed_until_frame,
    sample_rate,
    boundary_padding_seconds,
    max_word_seconds,
    glossary_snapshot,
    recent_context,
    matching_terms,
    asr,
    asr_lock,
    beam_size,
    repetition_penalty,
    max_initial_timestamp,
):
    """Decode one utterance with bounded context and absolute timestamps."""
    if not source_chunks:
        return ASRWindowResult([], np.empty(0, dtype=np.float32), 0, 0, 0.0, 0.0)

    padding = int(boundary_padding_seconds * sample_rate)
    target_start = source_chunks[0].start_frame
    target_end = source_chunks[-1].end_frame
    if committed_until_frame:
        target_start = max(target_start, committed_until_frame)

    available_chunks = list(recent_chunks)
    known_starts = {chunk.start_frame for chunk in available_chunks}
    available_chunks.extend(
        chunk for chunk in source_chunks if chunk.start_frame not in known_starts
    )
    available_chunks.sort(key=lambda chunk: chunk.start_frame)
    audio_start = max(0, target_start - padding)
    audio_end = target_end + padding
    audio_start = max(audio_start, available_chunks[0].start_frame)
    audio_end = min(audio_end, available_chunks[-1].end_frame)
    audio = extract_audio_range(available_chunks, audio_start, audio_end)
    if len(audio) == 0:
        return ASRWindowResult(
            [], np.empty(0, dtype=np.float32), audio_start,
            getattr(glossary_snapshot, "version", 0), 0.0, 0.0,
        )

    audio = highpass(audio, sample_rate)
    primary_error = None
    retry_error = None
    latency_seconds = 0.0
    lock_wait_seconds = 0.0

    def decode(beam):
        nonlocal latency_seconds, lock_wait_seconds
        waiting_at = monotonic()
        with asr_lock:
            started_at = monotonic()
            lock_wait_seconds += started_at - waiting_at
            try:
                return asr.transcribe(
                    audio,
                    initial_prompt=build_asr_prompt(recent_context) or None,
                    hotwords=matching_terms or None,
                    beam_size=beam,
                    repetition_penalty=repetition_penalty,
                    max_initial_timestamp=max_initial_timestamp,
                )
            finally:
                latency_seconds += monotonic() - started_at

    try:
        words = decode(beam_size)
    except Exception as error:
        primary_error = error
        try:
            words = decode(1)
        except Exception as retry_error_value:
            retry_error = retry_error_value
            words = []

    timed_words = [
        TimedWord(
            (audio_start / sample_rate) + word.start,
            (audio_start / sample_rate) + word.end,
            word.text,
            word.probability,
        )
        for word in words
    ]
    timed_words = select_timed_words_for_target(
        timed_words,
        target_start / sample_rate,
        target_end / sample_rate,
        max_word_seconds=max_word_seconds,
    )
    issue = asr_output_issue(
        timed_words,
        max(0.0, (target_end - target_start) / sample_rate),
    )
    return ASRWindowResult(
        timed_words,
        audio,
        audio_start,
        getattr(glossary_snapshot, "version", 0),
        latency_seconds,
        len(audio) / sample_rate,
        issue,
        primary_error,
        retry_error,
        lock_wait_seconds,
    )
