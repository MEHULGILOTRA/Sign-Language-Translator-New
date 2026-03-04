from __future__ import annotations

import threading
import time
from typing import Optional

from app.config import TTS_DEBOUNCE_SECONDS, TTS_RATE


class TTSService:

    def __init__(self) -> None:
        self._engine = None
        self._last_spoken: str   = ""
        self._last_time: float   = 0.0
        self._lock               = threading.Lock()
        self._available          = False

    def init(self) -> None:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", TTS_RATE)
            self._engine    = engine
            self._available = True
        except Exception as exc:
            print(f"[TTS] Unavailable: {exc}")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def speak(self, text: str) -> None:
        if not self._available or not text:
            return
        now = time.monotonic()
        with self._lock:
            if text == self._last_spoken and now - self._last_time < TTS_DEBOUNCE_SECONDS:
                return
            self._last_spoken = text
            self._last_time   = now

        def _run() -> None:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception:
                pass

        threading.Thread(target=_run, daemon=True).start()


_tts_instance: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = TTSService()
    return _tts_instance
