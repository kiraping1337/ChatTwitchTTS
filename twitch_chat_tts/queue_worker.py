from __future__ import annotations

import logging
import queue
import threading

from twitch_chat_tts.tts.engine import TTSEngine

logger = logging.getLogger(__name__)


class SpeechQueue:
    def __init__(self, engine: TTSEngine, maxsize: int = 0):
        self.engine = engine
        self.queue: queue.Queue[str | None] = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            message = self.queue.get()
            try:
                if message is not None:
                    self.engine.synthesize(message)
            finally:
                self.queue.task_done()

    def enqueue(self, text: str) -> bool:
        try:
            self.queue.put_nowait(text)
            logger.info("Добавлено в очередь (размер: %d)", self.queue.qsize())
            return True
        except queue.Full:
            logger.warning("Очередь полна – сообщение пропущено")
            return False

    def stop(self) -> None:
        self.queue.put(None)
