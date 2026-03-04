from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Optional

from app.config import AUDIO_EXPORT_DIR


class AudioService:

    def text_to_mp3_bytes(self, text: str) -> Optional[bytes]:
        if not text or not text.strip():
            return None

        try:
            from gtts import gTTS  # type: ignore
            buf = io.BytesIO()
            gTTS(text=text, lang="en", slow=False).write_to_fp(buf)
            buf.seek(0)
            return buf.read()
        except Exception:
            pass

        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)
            AUDIO_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", dir=str(AUDIO_EXPORT_DIR), delete=False)
            tmp_path = tmp.name
            tmp.close()
            engine.save_to_file(text, tmp_path)
            engine.runAndWait()
            data = Path(tmp_path).read_bytes()
            Path(tmp_path).unlink(missing_ok=True)
            return data
        except Exception:
            return None

    @staticmethod
    def mime_type(data: bytes) -> str:
        if data[:3] == b"ID3" or data[:2] == b"\xff\xfb":
            return "audio/mpeg"
        return "audio/wav"


_audio_instance: Optional[AudioService] = None


def get_audio_service() -> AudioService:
    global _audio_instance
    if _audio_instance is None:
        _audio_instance = AudioService()
    return _audio_instance
