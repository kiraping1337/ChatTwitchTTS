import logging

import sounddevice as sd

logger = logging.getLogger(__name__)


def play_audio(audio, sample_rate: int) -> None:
    logger.info("Воспроизведение (%d Hz)", sample_rate)
    sd.play(audio, sample_rate)
    sd.wait()
