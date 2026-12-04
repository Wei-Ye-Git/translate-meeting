"""Offline audio replay tests."""

import os
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import replay_audio
from replay_audio import (
    audio_range_duration,
    build_replay_hotwords,
    iter_wav_chunks,
    write_jsonl_exclusive,
)
from terminology import Terminology


class ReplayAudioTests(unittest.TestCase):
    def test_deferred_ranges_merge_and_skip_superseded_records(self):
        select = getattr(replay_audio, "deferred_audio_ranges", None)
        self.assertIsNotNone(select)
        rows = [
            {"event": "session_started", "sample_rate": 16000},
            {"event": "asr_correction_deferred", "record_index": 5, "record_version": 1,
             "start_frame": 16000, "end_frame": 48000},
            {"event": "asr_correction_deferred", "record_index": 6, "record_version": 2,
             "start_frame": 32000, "end_frame": 64000},
            {"event": "asr_correction_deferred", "record_index": 7, "record_version": 1,
             "start_frame": 160000, "end_frame": 192000},
            {"event": "asr_revision", "record_index": 7, "version": 2},
        ]
        self.assertEqual(select(rows), [(1.0, 4.0)])

    def test_hotwords_include_only_recently_spoken_terms(self):
        terms = Terminology({
            "AI": {"target": "AI", "asr_always": True},
            "PR": {"target": "PR", "asr_always": True},
            "prompt": {"target": "提示", "asr_always": True},
            "ticket": {"target": "工单", "asr_always": True},
            "prompt engineering": {"target": "提示工程"},
            "PowerPoint": {"target": "PowerPoint"},
            "Teams": {"target": "Teams"},
        })

        hotwords = build_replay_hotwords(
            terms,
            ["Earlier note about prompt engineering.", "The speaker shares PowerPoint in Teams."],
        )

        self.assertEqual(hotwords, "prompt engineering, PowerPoint, Teams")
        self.assertEqual(
            build_replay_hotwords(terms, ["No configured terms are spoken here."]),
            None,
        )

    def test_reads_wav_as_timestamped_float_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "fixture.wav")
            samples = np.array([0, 16384, -16384, 32767, -32768], dtype="<i2")
            with wave.open(path, "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(samples.tobytes())

            chunks = list(
                iter_wav_chunks(path, chunk_seconds=0.00025, overlap_seconds=0.0000625)
            )
            selection = list(iter_wav_chunks(Path(path), start_seconds=2 / 16000,
                                             duration_seconds=2 / 16000))

        self.assertEqual([chunk[0] for chunk in chunks], [0.0, 3 / 16000])
        self.assertEqual([len(chunk[1]) for chunk in chunks], [4, 2])
        self.assertAlmostEqual(float(chunks[0][1][1]), 0.5, places=4)
        self.assertEqual(selection[0][0], 2 / 16000)
        self.assertEqual(selection[0][1].tolist(), [-0.5, 32767 / 32768])

    def test_audio_range_duration_does_not_count_overlap_windows_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "fixture.wav")
            with wave.open(path, "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(np.zeros(16000 * 10, dtype="<i2").tobytes())

            self.assertEqual(audio_range_duration(path, 2.0, 3.0), 3.0)
            self.assertEqual(audio_range_duration(path, 8.0, 5.0), 2.0)

    def test_refuses_to_overwrite_replay_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "replay.jsonl")
            with open(path, "w", encoding="utf-8") as output:
                output.write("keep")

            with self.assertRaises(FileExistsError):
                write_jsonl_exclusive(path, [])

            with open(path, encoding="utf-8") as source:
                self.assertEqual(source.read(), "keep")


if __name__ == "__main__":
    unittest.main()
