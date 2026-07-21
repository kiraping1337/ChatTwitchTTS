from __future__ import annotations

import logging
import queue
import re
import threading

from twitch_chat_tts.tts.engine import TTSEngine

logger = logging.getLogger(__name__)

_VOICE_RE = re.compile(r"--voice:([^\s]+)")


class SpeechQueue:
    def __init__(self, engine: TTSEngine, maxsize: int = 0):
        self.engine = engine
        self.queue: queue.Queue[tuple[str, str | None] | None] = queue.Queue(
            maxsize=maxsize
        )
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self.queue.get()
            try:
                if item is not None:
                    text, voice_name = item
                    if voice_name and voice_name not in self.engine.voices:
                        logger.warning(
                            "Голос '%s' не найден, используется случайный", voice_name
                        )
                        voice_name = None
                    self.engine.synthesize(text, voice_name=voice_name)
            finally:
                self.queue.task_done()

    @staticmethod
    def parse_voice(text: str) -> tuple[str, str | None]:
        match = _VOICE_RE.search(text)
        if not match:
            return text, None
        voice_name = match.group(1) or None
        cleaned = _VOICE_RE.sub("", text).strip()
        return cleaned, voice_name

    def enqueue(self, text: str, voice_name: str | None = None) -> bool:
        parsed_text, parsed_voice = self.parse_voice(text)
        voice_name = parsed_voice or voice_name
        try:
            self.queue.put_nowait((parsed_text, voice_name))
            logger.info(
                "Добавлено в очередь (размер: %d, голос: %s)",
                self.queue.qsize(),
                voice_name or "случайный",
            )
            return True
        except queue.Full:
            logger.warning("Очередь полна – сообщение пропущено")
            return False

    def stop(self) -> None:
        self.queue.put(None)
