import argparse
import json
import os
import sys
import time
import wave

import numpy as np

from asr import ASR
from audio_preprocess import highpass
from config import Config
from i18n import t
from terminology import TerminologyManager, configured_terminology_paths
from text_processing import (
    TimedWord,
    clean_repetitions,
    is_asr_anomaly,
    is_recordable_sentence,
    merge_incomplete_sentences,
    remove_chunk_overlap_words,
    split_timed_sentences,
    words_to_text,
)
from translator import Translator


def iter_wav_chunks(path, chunk_seconds=8.5, overlap_seconds=0.35, *,
                    start_seconds=0.0, duration_seconds=None):
    """Stream mono 16 kHz PCM WAV windows without loading the whole meeting."""
    with wave.open(os.fspath(path), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getframerate() != 16000
            or source.getsampwidth() != 2
            or source.getcomptype() != "NONE"
        ):
            raise ValueError(t("error.invalid_replay_audio"))
        chunk_frames = max(1, int(chunk_seconds * source.getframerate()))
        overlap_frames = min(
            max(0, int(overlap_seconds * source.getframerate())),
            chunk_frames - 1,
        )
        step_frames = max(1, chunk_frames - overlap_frames)
        buffer = np.empty(0, dtype=np.float32)
        rate = source.getframerate()
        next_start = min(source.getnframes(), max(0, round(start_seconds * rate)))
        last_frame = source.getnframes()
        if duration_seconds is not None:
            last_frame = min(last_frame, next_start + max(0, round(duration_seconds * rate)))
        source.setpos(next_start)
        while source.tell() < last_frame:
            raw = source.readframes(min(step_frames, last_frame - source.tell()))
            if not raw:
                break
            new_audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            buffer = np.concatenate((buffer, new_audio)) if len(buffer) else new_audio
            if len(buffer) >= chunk_frames:
                yield next_start / source.getframerate(), buffer[:chunk_frames].copy()
                buffer = buffer[step_frames:]
                next_start += step_frames
        if len(buffer):
            yield next_start / source.getframerate(), buffer


def write_jsonl_exclusive(path, records):
    with open(path, "x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def audio_range_duration(path, start_seconds=0.0, duration_seconds=None):
    with wave.open(os.fspath(path), "rb") as source:
        total_seconds = source.getnframes() / source.getframerate()
    start = min(total_seconds, max(0.0, start_seconds))
    end = (
        total_seconds
        if duration_seconds is None
        else min(total_seconds, start + max(0.0, duration_seconds))
    )
    return max(0.0, end - start)


def build_replay_hotwords(terminology, context):
    return terminology.asr_prompt(
        " ".join(context[-4:]), include_always=False
    ) or None


def deferred_audio_ranges(events, padding_seconds=0.0):
    sample_rate = 16000
    latest_versions = {}
    deferred = []
    for event in events:
        if event["event"] == "session_started":
            sample_rate = event.get("sample_rate", sample_rate)
        if event["event"] in {"asr_revision", "history_translation"}:
            index = event.get("record_index", event.get("index"))
            version = event.get("record_version", event.get("version", 1))
            latest_versions[index] = max(latest_versions.get(index, 1), version)
        if event["event"] == "asr_correction_deferred":
            deferred.append(event)
    ranges = sorted(
        (max(0.0, row["start_frame"] / sample_rate - padding_seconds),
         row["end_frame"] / sample_rate + padding_seconds)
        for row in deferred
        if row["record_version"] >= latest_versions.get(row["record_index"], 1)
        and row["end_frame"] > row["start_frame"]
    )
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def load_replay_models():
    root = os.path.dirname(os.path.abspath(__file__))
    config = Config()
    terminology = TerminologyManager.from_files(
        configured_terminology_paths(root, config)
    )
    asr = ASR(
        config.whisper_model,
        config.whisper_device,
        config.whisper_compute_type,
        os.path.join(root, "models", "whisper_base_en"),
        cpu_threads=config.whisper_cpu_threads,
    )
    translator = Translator(
        os.path.join(root, config.translate_model_dir),
        config.translate_device,
        terminology,
        intra_threads=config.translate_intra_threads,
        inter_threads=config.translate_inter_threads,
    )
    return asr, translator, terminology


def replay_records(path, models, start_seconds, duration_seconds, beam_size):
    asr, translator, terminology = models
    records = []
    previous_words = []
    pending_words = []
    translation_context = []
    started = time.monotonic()
    processed_audio_seconds = audio_range_duration(path, start_seconds, duration_seconds)
    pending_asr_seconds = 0.0

    for window_start, audio in iter_wav_chunks(
        path, start_seconds=start_seconds, duration_seconds=duration_seconds,
    ):
        asr_started = time.monotonic()
        words = asr.transcribe(
            highpass(audio, 16000),
            hotwords=build_replay_hotwords(terminology, translation_context),
            beam_size=beam_size,
        )
        asr_seconds = time.monotonic() - asr_started
        pending_asr_seconds += asr_seconds
        timed_words = [
            TimedWord(window_start + word.start, window_start + word.end, word.text)
            for word in words
        ]
        if previous_words and timed_words:
            timed_words = remove_chunk_overlap_words(previous_words[-24:], timed_words)
        if timed_words:
            previous_words.extend(timed_words)
            previous_words = previous_words[-24:]
            pending_words.extend(timed_words)
        completed, remainder = split_timed_sentences(pending_words)
        groups = merge_incomplete_sentences(completed + ([remainder] if remainder else []))
        pending_words = groups[-1] if remainder and groups else []
        finalized_groups = groups[:-1] if remainder else groups
        for group_index, group in enumerate(finalized_groups):
            english = terminology.normalize_source(clean_repetitions(words_to_text(group)))
            if not english or is_asr_anomaly(english) or not is_recordable_sentence(english):
                continue
            translation_started = time.monotonic()
            chinese = translator.translate_with_context(
                english, translation_context[-2:], quality=False
            )
            translation_seconds = time.monotonic() - translation_started
            translation_context.append(english)
            records.append({
                "event": "sentence",
                "start": round(group[0].start, 3),
                "end": round(group[-1].end, 3),
                "en": english,
                "zh": chinese,
                "translation_issues": translator.quality_issues(english, chinese),
                "asr_seconds": round(pending_asr_seconds if group_index == 0 else 0, 3),
                "translation_seconds": round(translation_seconds, 3),
            })
        if finalized_groups:
            pending_asr_seconds = 0.0

    if pending_words:
        english = terminology.normalize_source(clean_repetitions(words_to_text(pending_words)))
        if english and not is_asr_anomaly(english) and is_recordable_sentence(english):
            translation_started = time.monotonic()
            chinese = translator.translate_with_context(
                english, translation_context[-2:], quality=False
            )
            translation_context.append(english)
            records.append({
                "event": "sentence",
                "start": round(pending_words[0].start, 3),
                "end": round(pending_words[-1].end, 3),
                "en": english,
                "zh": chinese,
                "translation_issues": translator.quality_issues(english, chinese),
                "asr_seconds": round(pending_asr_seconds, 3),
                "translation_seconds": round(time.monotonic() - translation_started, 3),
            })

    records.insert(0, {
        "event": "replay_summary",
        "input": os.path.abspath(path),
        "start_seconds": start_seconds,
        "audio_seconds": round(processed_audio_seconds, 3),
        "processing_seconds": round(time.monotonic() - started, 3),
        "sentences": len(records),
        "beam_size": beam_size,
    })
    return records


def replay(path, output_path, start_seconds=0.0, duration_seconds=None, beam_size=1):
    records = replay_records(path, load_replay_models(), start_seconds, duration_seconds, beam_size)
    write_jsonl_exclusive(output_path, records)
    return len(records) - 1


def replay_deferred(path, diagnostics_path, output_path, beam_size):
    with open(diagnostics_path, encoding="utf-8") as source:
        ranges = deferred_audio_ranges((json.loads(line) for line in source if line.strip()), 0.5)
    result = [{
        "event": "deferred_replay_summary",
        "source": "local_asr_replay_candidate",
        "input": os.path.abspath(path),
        "diagnostics": os.path.abspath(diagnostics_path),
        "ranges": ranges,
    }]
    if ranges:
        models = load_replay_models()
        for start, end in ranges:
            result.extend(replay_records(path, models, start, end - start, beam_size)[1:])
    write_jsonl_exclusive(output_path, result)
    return len(result) - 1


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=t("cli.replay_description"))
    parser.add_argument("wav", help="16 kHz mono 16-bit PCM WAV")
    parser.add_argument("--output", required=True, help=t("cli.output_help"))
    parser.add_argument("--start", type=float, default=0.0, help=t("cli.start_help"))
    parser.add_argument("--duration", type=float, help=t("cli.duration_help"))
    parser.add_argument("--beam-size", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--deferred-from", help="Replay deferred ASR ranges from this diagnostics JSONL")
    args = parser.parse_args()
    if args.deferred_from:
        if args.start or args.duration is not None:
            parser.error("--deferred-from cannot be combined with --start or --duration")
        count = replay_deferred(args.wav, args.deferred_from, args.output, args.beam_size)
    else:
        count = replay(args.wav, args.output, args.start, args.duration, args.beam_size)
    print(t("cli.replay_complete", count=count, path=args.output))


if __name__ == "__main__":
    main()
