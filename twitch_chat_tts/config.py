from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_LOGIN_PATH = Path("login.json")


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


def _load_login(path: Path) -> TwitchConfig:
    if not path.exists():
        raise FileNotFoundError(
            f"Файл {path} не найден. Скопируйте login.example.json → login.json и заполните данные."
        )

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return TwitchConfig(
        token=os.environ.get("TWITCH_TOKEN", data["token"]),
        client_id=os.environ.get("TWITCH_CLIENT_ID", data["client_id"]),
        broadcaster_id=os.environ.get("TWITCH_BROADCASTER_ID", data["broadcaster_id"]),
        reward_id=os.environ.get("TWITCH_REWARD_ID", data["reward_id"]),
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
    twitch = _load_login(login_path)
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
