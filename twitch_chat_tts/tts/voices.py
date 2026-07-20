from __future__ import annotations

import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)


def _text_path_for_wav(wav_path: Path, texts_dir: Path) -> Path | None:
    text_name = wav_path.stem.replace("_dataset", "_text") + ".txt"
    candidate = texts_dir / text_name
    return candidate if candidate.exists() else None


def _prompt_path_for_name(name: str, prompts_dir: Path) -> Path:
    return prompts_dir / (name + ".pt")

#голос доступен, если есть либо пара .wav+.txt, либо готовый .pt.
def discover_voices(
    wavs_dir: Path, texts_dir: Path, prompts_dir: Path
) -> dict[str, dict[str, str | None]]:
    voices: dict[str, dict[str, str | None]] = {}

    #голоса с исходниками (.wav + .txt) можно склонировать при отсутствии .pt.
    if wavs_dir.exists():
        for wav_path in sorted(wavs_dir.glob("*.wav")):
            text_path = _text_path_for_wav(wav_path, texts_dir)
            if text_path is None:
                logger.warning("Нет расшифровки для %s", wav_path.name)
                continue
            name = wav_path.stem
            voices[name] = {
                "wav": str(wav_path),
                "text": str(text_path),
                "prompt": None,
            }
    else:
        logger.warning("Папка с голосами не найдена: %s", wavs_dir)

    #готовые промпты (.pt) работают даже без исходных .wav/.txt.
    if prompts_dir.exists():
        for prompt_path in sorted(prompts_dir.glob("*.pt")):
            name = prompt_path.stem
            entry = voices.setdefault(name, {"wav": None, "text": None, "prompt": None})
            entry["prompt"] = str(prompt_path)

    logger.info("Найдено голосов: %d", len(voices))
    return voices


def pick_voice(
    voices: dict[str, dict[str, str | None]], voice_name: str | None = None
) -> str:
    if not voices:
        raise ValueError(
            "Нет доступных голосов. Добавьте .wav и .txt в refs_wavs/ и refs_texts/ "
            "либо готовые .pt промпты в refs_prompts/."
        )

    if voice_name:
        for name in voices:
            if voice_name in name:
                return name
        raise ValueError(f"Голос '{voice_name}' не найден.")

    return random.choice(list(voices.keys()))


#для каждого голоса гарантирует наличие .pt-промпта.
#если промпта нет, он клонируется из .wav/.txt и сохраняется в prompts_dir.
#голоса без .pt и без исходников пропускаются.
def build_voice_prompts(
    model, voices: dict[str, dict[str, str | None]], prompts_dir: Path
) -> dict[str, str]:
    prompts_dir.mkdir(parents=True, exist_ok=True)
    prompt_paths: dict[str, str] = {}

    for name, entry in voices.items():
        existing = entry.get("prompt")
        if existing:
            logger.info("Промпт уже существует: %s", Path(existing).name)
            prompt_paths[name] = existing
            continue

        wav = entry.get("wav")
        text = entry.get("text")
        if not wav or not text:
            logger.warning(
                "Голос %s пропущен: нет ни .pt промпта, ни пары .wav/.txt", name
            )
            continue

        prompt_path = _prompt_path_for_name(name, prompts_dir)
        logger.info("Создание промпта для голоса %s...", name)
        with open(text, encoding="utf-8") as f:
            ref_text = f.read()
        prompt = model.create_voice_clone_prompt(ref_audio=wav, ref_text=ref_text)
        prompt.save(str(prompt_path))
        logger.info("Промпт сохранён: %s", prompt_path.name)

        entry["prompt"] = str(prompt_path)
        prompt_paths[name] = str(prompt_path)

    return prompt_paths
