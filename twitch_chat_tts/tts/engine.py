from __future__ import annotations

import logging

import numpy as np
import torch
from omnivoice import OmniVoice, VoiceClonePrompt

from twitch_chat_tts.audio.player import play_audio
from twitch_chat_tts.config import PathsConfig, TTSConfig
from twitch_chat_tts.tts.voices import build_voice_prompts, pick_voice

logger = logging.getLogger(__name__)


class TTSEngine:
    def __init__(
        self,
        tts_config: TTSConfig,
        voices: dict[str, dict[str, str | None]],
        paths_config: PathsConfig,
    ):
        self.config = tts_config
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

        logger.info("Подготовка промптов голосов...")
        self.prompt_paths = build_voice_prompts(
            self.model, voices, paths_config.refs_prompts_dir
        )
        if not self.prompt_paths:
            raise ValueError(
                "Не удалось подготовить ни одного голоса. "
                "Добавьте .wav/.txt в refs_wavs/refs_texts или .pt в refs_prompts/."
            )
        self.voices = {n: v for n, v in voices.items() if n in self.prompt_paths}
        self._prompt_cache: dict[str, VoiceClonePrompt] = {}
        logger.info("Промпты готовы: %d", len(self.prompt_paths))

    def _get_prompt(self, name: str) -> VoiceClonePrompt:
        prompt = self._prompt_cache.get(name)
        if prompt is None:
            prompt = VoiceClonePrompt.load(self.prompt_paths[name])
            self._prompt_cache[name] = prompt
        return prompt

    def synthesize(self, text: str, voice_name: str | None = None) -> None:
        if not text:
            logger.debug("Пустой текст – пропуск")
            return

        name = pick_voice(self.voices, voice_name)
        logger.info("Голос: %s", name)

        prompt = self._get_prompt(name)

        try:
            logger.info("Генерация: %s", text[:80])
            wavs = self.model.generate(
                text=text,
                voice_clone_prompt=prompt,
                position_temperature=self.config.position_temperature,
                num_step=self.config.num_step,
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
