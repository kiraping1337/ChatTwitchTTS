from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_LOGIN_PATH = Path("twitch_config.env")


@dataclass
class TwitchConfig:
    token: str
    client_id: str
    broadcaster_id: str
    reward_id: str


@dataclass
class TTSConfig:
    position_temperature: float = 4.0
    num_step: int = 64
    sample_rate: int = 24000


@dataclass
class PathsConfig:
    refs_wavs_dir: Path = Path("refs_wavs")
    refs_texts_dir: Path = Path("refs_texts")
    refs_prompts_dir: Path = Path("refs_prompts")


@dataclass
class AppConfig:
    twitch: TwitchConfig
    tts: TTSConfig = field(default_factory=TTSConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    queue_maxsize: int = 0
    reconnect_delay: float = 10.0
    log_level: str = "INFO"
    log_file: Path | None = None


def _load_env_file(path: Path) -> None:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())


def _load_env_login(path: Path) -> TwitchConfig:
    _load_env_file(path)
    
    token = os.environ.get("TWITCH_TOKEN")
    client_id = os.environ.get("TWITCH_CLIENT_ID")
    broadcaster_id = os.environ.get("TWITCH_BROADCASTER_ID")
    reward_id = os.environ.get("TWITCH_REWARD_ID")

    missing = []
    if not token:
        missing.append("TWITCH_TOKEN")
    if not client_id:
        missing.append("TWITCH_CLIENT_ID")
    if not broadcaster_id:
        missing.append("TWITCH_BROADCASTER_ID")
    if not reward_id:
        missing.append("TWITCH_REWARD_ID")

    if missing:
        raise ValueError(
            f"Отсутствуют переменные окружения: {", ".join(missing)}. "
            f"Выполните команду `twitch-tts setup` для настройки."
        )

    return TwitchConfig(
        token=token,
        client_id=client_id,
        broadcaster_id=broadcaster_id,
        reward_id=reward_id,
    )


def _load_yaml_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(
    login_path: Path = DEFAULT_LOGIN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> AppConfig:
    twitch = _load_env_login(login_path)
    raw = _load_yaml_config(config_path)

    tts_raw = raw.get("tts", {})
    paths_raw = raw.get("paths", {})

    return AppConfig(
        twitch=twitch,
        tts=TTSConfig(
            position_temperature=tts_raw.get("position_temperature", 4.0),
            num_step=tts_raw.get("num_step", 64),
            sample_rate=tts_raw.get("sample_rate", 24000),
        ),
        paths=PathsConfig(
            refs_wavs_dir=Path(paths_raw.get("refs_wavs_dir", "refs_wavs")),
            refs_texts_dir=Path(paths_raw.get("refs_texts_dir", "refs_texts")),
            refs_prompts_dir=Path(paths_raw.get("refs_prompts_dir", "refs_prompts")),
        ),
        queue_maxsize=raw.get("queue_maxsize", 0),
        reconnect_delay=raw.get("reconnect_delay", 10.0),
        log_level=raw.get("log_level", "INFO"),
        log_file=Path(raw["log_file"]) if raw.get("log_file") else None,
    )


def save_env_config(
    token: str,
    client_id: str,
    broadcaster_id: str,
    reward_id: str,
    path: Path = DEFAULT_LOGIN_PATH,
) -> None:
    env_content = f"""TWITCH_TOKEN={token}
TWITCH_CLIENT_ID={client_id}
TWITCH_BROADCASTER_ID={broadcaster_id}
TWITCH_REWARD_ID={reward_id}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(env_content)
