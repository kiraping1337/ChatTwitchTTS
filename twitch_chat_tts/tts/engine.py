from __future__ import annotations

import logging

import numpy as np
import torch
from omnivoice import OmniVoice

from twitch_chat_tts.audio.player import play_audio
from twitch_chat_tts.config import TTSConfig
from twitch_chat_tts.tts.voices import pick_voice

logger = logging.getLogger(__name__)


class TTSEngine:
    def __init__(self, tts_config: TTSConfig, voices: dict[str, str]):
        self.config = tts_config
        self.voices = voices
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Python: %s", __import__("sys").executable)
        logger.info("PyTorch: %s", torch.__version__)
        logger.info("Устройство: %s", self.device)
        if self.device == "cpu":
            logger.warning(
                "CUDA недоступна – генерация будет очень медленной. "
                "Проверьте: активирован ли .venv и установлен ли PyTorch с CUDA "
                "(torch.__version__ должен содержать +cu..., не +cpu)."
            )
        elif torch.cuda.is_available():
            logger.info("GPU: %s", torch.cuda.get_device_name(0))
        logger.info("Загрузка модели OmniVoice...")
        self.model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="auto",
            dtype=torch.float16,
        )
        logger.info("Модель загружена")

    def synthesize(self, text: str, voice_name: str | None = None) -> None:
        if not text:
            logger.debug("Пустой текст – пропуск")
            return

        ref_wav, ref_text_path = pick_voice(self.voices, voice_name)
        logger.info("Голос: %s", ref_wav)

        with open(ref_text_path, encoding="utf-8") as f:
            ref_text = f.read()

        try:
            logger.info("Генерация: %s", text[:80])
            wavs = self.model.generate(
                text=text,
                ref_audio=ref_wav,
                position_temperature=self.config.position_temperature,
                num_step=self.config.num_step,
                ref_text=ref_text,
            )

            audio = wavs[0]
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            audio = np.asarray(audio).squeeze()
            play_audio(audio, self.config.sample_rate)

            del wavs
            if self.device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            logger.exception("Ошибка синтеза")
