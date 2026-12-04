import unittest

from audio_capture import AudioWarningRecorder


class CaptureWarningsTests(unittest.TestCase):
    def test_repeated_warnings_are_located_to_their_capture_reads(self):
        events = []
        recorder = AudioWarningRecorder(lambda *args: events.append(args))
        capture_read = getattr(recorder, "capture_read", None)
        self.assertIsNotNone(capture_read)
        for start, count in ((8000, 2), (24000, 1)):
            with capture_read(start, 8000):
                for _ in range(count):
                    recorder("data discontinuity", RuntimeWarning, "driver.py", 1)
        recorder.flush()
        self.assertEqual(events[0][4]["capture_reads"], [
            {"start_frame": 8000, "end_frame": 16000, "count": 2},
            {"start_frame": 24000, "end_frame": 32000, "count": 1},
        ])
        self.assertEqual(events[0][5], 3)
