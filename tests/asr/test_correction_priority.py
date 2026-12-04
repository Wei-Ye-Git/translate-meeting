import queue
import threading
import unittest

import asr_pipeline


class CorrectionPriorityTests(unittest.TestCase):
    def test_background_decode_cannot_take_lock_during_audio_backlog(self):
        acquire = getattr(asr_pipeline, "try_acquire_correction_slot", None)
        self.assertIsNotNone(acquire)
        audio = queue.Queue()
        lock = threading.Lock()
        audio.put("live audio")
        self.assertFalse(acquire(audio, lock))
        self.assertFalse(lock.locked())
        audio.get_nowait()
        with lock:
            self.assertFalse(acquire(audio, lock))
        live = threading.Event()
        live.set()
        self.assertFalse(acquire(audio, lock, live))
        self.assertFalse(lock.locked())
        self.assertTrue(acquire(audio, lock))
        lock.release()
