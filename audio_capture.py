import queue
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import soundcard as sc
from i18n import t


def _safe_print(message):
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="backslashreplace").decode("ascii"))


class AudioWarningRecorder:
    """Count repeated capture warnings without flooding the console log."""

    def __init__(self, warning_callback):
        self.warning_callback = warning_callback
        self.counts = {}
        self.total_counts = {}
        self.details = {}
        self.observed_ranges = {}
        self._lock = threading.Lock()
        self._capture_context = threading.local()

    @contextmanager
    def capture_read(self, start_frame, chunk_frames):
        """Associate backend warnings with the requested read, not a measured gap."""
        self._capture_context.frames = (start_frame, start_frame + chunk_frames)
        try:
            yield
        finally:
            self._capture_context.frames = None

    def __call__(self, message, category, filename, lineno, file=None, line=None):
        key = (category.__name__, str(message), filename, lineno)
        observed_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        observed_monotonic = time.monotonic()
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + 1
            self.total_counts[key] = self.total_counts.get(key, 0) + 1
            self.details[key] = (category.__name__, str(message), filename, lineno)
            if key not in self.observed_ranges:
                self.observed_ranges[key] = {
                    "first_observed_at": observed_at,
                    "first_observed_monotonic": observed_monotonic,
                    "observations": [],
                    "capture_reads": [],
                }
            self.observed_ranges[key]["last_observed_at"] = observed_at
            self.observed_ranges[key]["last_observed_monotonic"] = observed_monotonic
            if len(self.observed_ranges[key]["observations"]) < 256:
                self.observed_ranges[key]["observations"].append(observed_at)
            frames = getattr(self._capture_context, "frames", None)
            if frames is not None:
                reads = self.observed_ranges[key]["capture_reads"]
                if reads and reads[-1]["start_frame"] == frames[0]:
                    reads[-1]["count"] += 1
                else:
                    reads.append({"start_frame": frames[0], "end_frame": frames[1], "count": 1})

    def flush(self):
        with self._lock:
            items = [
                (self.details[key], count, self.observed_ranges[key].copy())
                for key, count in self.counts.items()
            ]
            self.counts.clear()
            self.details.clear()
            self.observed_ranges.clear()
        for (category, message, filename, lineno), count, observed_range in items:
            self.warning_callback(
                category, message, filename, lineno, observed_range, count
            )

    def summary_counts(self):
        """Return warning totals for the session summary without flushing."""
        with self._lock:
            return {
                f"{category}:{message}": count
                for (category, message, _, _), count in self.total_counts.items()
            }


def enqueue_audio_chunk(
    out_queue,
    chunk,
    config,
    stop_event=None,
    gap_callback=None,
    consumer_done_event=None,
    drop_callback=None,
    capture_stats=None,
):
    if config.mode == "complete":
        if isinstance(out_queue, list):
            out_queue.append(chunk)
        else:
            while True:
                try:
                    out_queue.put(chunk, timeout=0.1)
                    return False
                except queue.Full:
                    if (
                        stop_event is not None
                        and stop_event.is_set()
                        and (
                            consumer_done_event is None
                            or consumer_done_event.is_set()
                        )
                    ):
                        if drop_callback is not None:
                            drop_callback(chunk)
                        if capture_stats is not None:
                            capture_stats["dropped_chunks"] = capture_stats.get("dropped_chunks", 0) + 1
                            capture_stats["dropped_frames"] = capture_stats.get("dropped_frames", 0) + len(chunk.data)
                        if gap_callback is not None:
                            gap_callback(chunk.start_frame)
                        return True
        return False
    if isinstance(out_queue, list):
        if len(out_queue) >= config.low_latency_queue_chunks:
            dropped = out_queue.pop(0)
            if capture_stats is not None:
                capture_stats["dropped_chunks"] = capture_stats.get("dropped_chunks", 0) + 1
                capture_stats["dropped_frames"] = capture_stats.get("dropped_frames", 0) + len(dropped.data)
            if drop_callback is not None:
                drop_callback(dropped)
            chunk.gap_before = True
            if out_queue:
                out_queue[0].gap_before = True
            out_queue.append(chunk)
            if gap_callback is not None:
                gap_callback(dropped.end_frame)
            return True
        out_queue.append(chunk)
        return False
    try:
        out_queue.put_nowait(chunk)
        return False
    except queue.Full:
        dropped = None
        try:
            dropped = out_queue.get_nowait()
            out_queue.task_done()
        except queue.Empty:
            pass
        if dropped is not None and drop_callback is not None:
            drop_callback(dropped)
        if dropped is not None and capture_stats is not None:
            capture_stats["dropped_chunks"] = capture_stats.get("dropped_chunks", 0) + 1
            capture_stats["dropped_frames"] = capture_stats.get("dropped_frames", 0) + len(dropped.data)
        chunk.gap_before = True
        with out_queue.mutex:
            if out_queue.queue:
                out_queue.queue[0].gap_before = True
        out_queue.put_nowait(chunk)
        if gap_callback is not None:
            gap_callback(dropped.end_frame if dropped is not None else chunk.start_frame)
        return True


def queued_audio_seconds(out_queue, chunk_seconds):
    size = out_queue.qsize() if hasattr(out_queue, "qsize") else len(out_queue)
    return size * chunk_seconds


def audio_chunks_duration(chunks, samplerate):
    """Return the timeline duration spanning an ordered chunk window."""
    if not chunks or samplerate <= 0:
        return 0.0
    return max(0, chunks[-1].end_frame - chunks[0].start_frame) / samplerate


@dataclass
class AudioChunk:
    start_frame: int
    data: np.ndarray
    gap_before: bool = False
    captured_at: float = 0.0

    @property
    def end_frame(self):
        return self.start_frame + len(self.data)


_VIRTUAL_KEYWORDS = (
    "todesk", "virtual", "stereo mix", "what u hear", "voicemeeter",
    "vb-audio", "remote audio", "cable", "blackhole",
)


def list_loopback_devices():
    try:
        return [m for m in sc.all_microphones(include_loopback=True) if m.isloopback]
    except Exception:
        return []


def _is_virtual(name: str) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in _VIRTUAL_KEYWORDS)


def pick_loopback_device(name: str = ""):
    loops = list_loopback_devices()
    if not loops:
        raise RuntimeError(t("error.no_loopback_device"))
    if name:
        for device in loops:
            if name.lower() in device.name.lower():
                return device
        print(t("log.loopback_config_missing", name=name))
    try:
        speaker_name = sc.default_speaker().name
        for device in loops:
            if speaker_name in device.name:
                return device
    except Exception:
        pass
    real = [device for device in loops if not _is_virtual(device.name)]
    selected = real[0] if real else loops[0]
    print(t("log.loopback_selected", name=selected.name))
    return selected


def capture_loop(device, samplerate, chunk_frames, out_queue: queue.Queue,
                 stop_event: threading.Event, config, audio_sink=None,
                 gap_callback=None, diagnostic_callback=None, capture_stats=None,
                  audio_timeline_sink=None, consumer_done_event=None,
                  failure_callback=None, drop_callback=None,
                   captured_chunk_callback=None, warning_recorder=None):
    next_frame = 0
    current_device = device
    last_audio_time = time.monotonic()
    reconnect_attempt = 0
    outage_started_at = None
    last_progress_reported_chunk = 0
    next_warning_flush = time.monotonic() + 10.0
    while not stop_event.is_set():
        try:
            with current_device.recorder(samplerate=samplerate) as input_recorder:
                while not stop_event.is_set():
                    read_context = (warning_recorder.capture_read(next_frame, chunk_frames)
                                    if warning_recorder is not None else nullcontext())
                    with read_context:
                        data = input_recorder.record(numframes=chunk_frames)
                    if warning_recorder is not None and time.monotonic() >= next_warning_flush:
                        warning_recorder.flush()
                        next_warning_flush = time.monotonic() + 10.0
                    if data.ndim > 1:
                        data = np.mean(data, axis=1)
                    audio = data.astype(np.float32)
                    last_audio_time = time.monotonic()
                    outage_started_at = None
                    reconnect_attempt = 0
                    if audio_sink is not None:
                        audio_sink.write(audio)
                    if capture_stats is not None:
                        capture_stats["chunks"] += 1
                        capture_stats["frames"] += len(audio)
                        capture_stats["next_frame"] = next_frame + len(audio)
                        if (
                            diagnostic_callback is not None
                            and capture_stats["chunks"] - last_progress_reported_chunk >= 120
                        ):
                            last_progress_reported_chunk = capture_stats["chunks"]
                            diagnostic_callback(
                                "audio_capture_progress",
                                chunks=capture_stats["chunks"],
                                captured_seconds=round(
                                    capture_stats["frames"] / samplerate, 3
                                ),
                                chunk_seconds=round(len(audio) / samplerate, 3),
                                queued_chunks=(
                                    out_queue.qsize()
                                    if hasattr(out_queue, "qsize") else len(out_queue)
                                ),
                                chunk_frames=len(audio),
                                audio_rms=round(
                                    float(np.sqrt(np.mean(np.square(audio)))), 6
                                ) if len(audio) else 0.0,
                                audio_peak=round(
                                    float(np.max(np.abs(audio))), 6
                                ) if len(audio) else 0.0,
                            )
                    chunk = AudioChunk(
                        next_frame, audio, captured_at=time.monotonic()
                    )
                    if captured_chunk_callback is not None:
                        captured_chunk_callback(chunk)
                    was_dropped = enqueue_audio_chunk(
                        out_queue,
                        chunk,
                        config,
                        stop_event,
                        gap_callback=gap_callback or (
                            lambda frame: print(t("log.audio_chunk_dropped", frame=frame))
                        ),
                        consumer_done_event=consumer_done_event,
                        drop_callback=drop_callback,
                        capture_stats=capture_stats,
                    )
                    next_frame += len(audio)
                    if was_dropped:
                        continue
        except Exception as error:
            if stop_event.is_set():
                break
            _safe_print(t("log.audio_reconnect", error=error))
            if diagnostic_callback is not None:
                diagnostic_callback("audio_device_reconnect", error=repr(error))
            if outage_started_at is None:
                outage_started_at = time.monotonic()
            if time.monotonic() - outage_started_at >= 30.0:
                if failure_callback is not None:
                    failure_callback(error)
                break
            if config.mode == "complete" and stop_event.is_set():
                break
            reconnect_attempt += 1
            stop_event.wait(min(8.0, 0.5 * (2 ** min(reconnect_attempt - 1, 4))))
            if stop_event.is_set():
                break
            try:
                current_device = pick_loopback_device(config.loopback_device_name)
            except Exception:
                pass
            missing_frames = max(
                0, int((time.monotonic() - last_audio_time) * samplerate)
            )
            next_frame += missing_frames
            if capture_stats is not None:
                capture_stats["reconnects"] += 1
                capture_stats["estimated_missing_frames"] += missing_frames
                capture_stats["next_frame"] = next_frame
                if missing_frames:
                    capture_stats["timeline_gap_events"] = capture_stats.get(
                        "timeline_gap_events", 0
                    ) + 1
                    capture_stats["timeline_gap_frames"] = capture_stats.get(
                        "timeline_gap_frames", 0
                    ) + missing_frames
            if missing_frames and audio_sink is not None:
                write_silence = getattr(audio_sink, "write_silence", None)
                if write_silence is not None:
                    write_silence(missing_frames)
            if missing_frames and audio_timeline_sink is not None:
                timeline_sink = audio_timeline_sink
                if timeline_sink is not audio_sink:
                    write_silence = getattr(timeline_sink, "write_silence", None)
                    if write_silence is not None:
                        write_silence(missing_frames)
            if missing_frames and diagnostic_callback is not None:
                diagnostic_callback(
                    "audio_timeline_gap",
                    estimated_missing_frames=missing_frames,
                    estimated_missing_seconds=round(missing_frames / samplerate, 3),
                    next_frame=next_frame,
                )
            last_audio_time = time.monotonic()


def extract_audio_range(chunks, start_frame, end_frame):
    """Return the samples belonging to an absolute frame range."""
    if end_frame <= start_frame:
        return np.empty(0, dtype=np.float32)
    parts = []
    expected_frame = start_frame
    saw_overlap = False
    for chunk in sorted(chunks, key=lambda item: item.start_frame):
        if expected_frame >= end_frame:
            break
        if chunk.end_frame <= start_frame or chunk.start_frame >= end_frame:
            continue
        if chunk.start_frame > expected_frame:
            gap_end = min(chunk.start_frame, end_frame)
            parts.append(np.zeros(gap_end - expected_frame, dtype=np.float32))
            expected_frame = gap_end
        overlap_start = max(start_frame, chunk.start_frame)
        overlap_end = min(end_frame, chunk.end_frame)
        if overlap_start >= overlap_end:
            continue
        start = overlap_start - chunk.start_frame
        end = overlap_end - chunk.start_frame
        parts.append(chunk.data[start:end])
        saw_overlap = True
        expected_frame = max(expected_frame, overlap_end)
    if not saw_overlap:
        return np.empty(0, dtype=np.float32)
    if expected_frame < end_frame:
        parts.append(np.zeros(end_frame - expected_frame, dtype=np.float32))
    return np.concatenate(parts).astype(np.float32, copy=False)
