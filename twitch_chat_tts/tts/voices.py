from __future__ import annotations

import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)


def _text_path_for_wav(wav_path: Path, texts_dir: Path) -> Path | None:
    text_name = wav_path.stem.replace("_dataset", "_text") + ".txt"
    candidate = texts_dir / text_name
    return candidate if candidate.exists() else None

#автоматически сопоставляет .wav из refs_wavs/ с .txt из refs_texts/
def discover_voices(wavs_dir: Path, texts_dir: Path) -> dict[str, str]:
    
    voices: dict[str, str] = {}

    if not wavs_dir.exists():
        logger.warning("Папка с голосами не найдена: %s", wavs_dir)
        return voices

    for wav_path in sorted(wavs_dir.glob("*.wav")):
        text_path = _text_path_for_wav(wav_path, texts_dir)
        if text_path:
            voices[str(wav_path)] = str(text_path)
        else:
            logger.warning("Нет расшифровки для %s", wav_path.name)

    logger.info("Найдено голосов: %d", len(voices))
    return voices


def pick_voice(voices: dict[str, str], voice_name: str | None = None) -> tuple[str, str]:
    if not voices:
        raise ValueError("Нет доступных голосов. Добавьте .wav и .txt файлы в refs_wavs/ и refs_texts/.")

    if voice_name:
        for wav, text in voices.items():
            if voice_name in Path(wav).stem:
                return wav, text
        raise ValueError(f"Голос '{voice_name}' не найден.")

    wav = random.choice(list(voices.keys()))
    return wav, voices[wav]
