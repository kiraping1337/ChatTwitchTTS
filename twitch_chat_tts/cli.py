from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import torch
import typer

from twitch_chat_tts import __version__
from twitch_chat_tts.config import TwitchConfig, load_config, save_env_config
from twitch_chat_tts.logging_setup import setup_logging
from twitch_chat_tts.queue_worker import SpeechQueue
from twitch_chat_tts.tts.engine import TTSEngine
from twitch_chat_tts.tts.voices import discover_voices
from twitch_chat_tts.twitch.api import get_channel_rewards, validate_token
from twitch_chat_tts.twitch.eventsub import run_bot

app = typer.Typer(
    name="twitch-tts",
    help="Twitch Chat TTS Bot – озвучивание чата через OmniVoice",
    no_args_is_help=True,
)
logger = logging.getLogger(__name__)


def _init(config_path: Path, login_path: Path):
    if login_path.exists():
        with open(login_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())
    
    config = load_config(login_path=login_path, config_path=config_path)
    setup_logging(config.log_level, config.log_file)
    return config


def ensure_config_or_setup(login_path: Path) -> bool:
    try:
        _init(Path("config.yaml"), login_path)
        return True
    except (FileNotFoundError, ValueError):
        typer.echo("Конфигурация не найдена или неполная.", err=True)
        setup_prompt = input("Выполнить автоматическую настройку? [y/N]: ").strip().lower()
        if setup_prompt in ("y", "yes", "да"):
            setup()
            return False
        else:
            typer.echo("Настройка отменена. Выполните команду 'twitch-tts setup' позже.", err=True)
            raise typer.Exit(1)


@app.command()
def run(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Путь к config.yaml"),
    login_path: Path = typer.Option(Path("twitch_config.env"), "--login", "-l", help="Путь к twitch_config.env"),
) -> None:
    if not ensure_config_or_setup(login_path):
        raise typer.Exit(0)
    
    config = _init(config_path, login_path)
    voices = discover_voices(
        config.paths.refs_wavs_dir,
        config.paths.refs_texts_dir,
        config.paths.refs_prompts_dir,
    )

    if not voices:
        typer.echo("Ошибка: не найдено ни одного голоса. Проверьте refs_wavs/ и refs_texts/.", err=True)
        raise typer.Exit(1)

    engine = TTSEngine(config.tts, voices, config.paths)
    speech_queue = SpeechQueue(engine, maxsize=config.queue_maxsize)

    typer.echo("Бот запущен. Ctrl+C для остановки.")
    try:
        asyncio.run(run_bot(config, speech_queue))
    except KeyboardInterrupt:
        typer.echo("\nОстановка...")


@app.command()
def doctor(
    login_path: Path = typer.Option(Path("twitch_config.env"), "--login", "-l"),
) -> None:
    
    typer.echo(f"Python:     {sys.executable}")

    typer.echo(f"PyTorch:    {torch.__version__}")
    cuda = torch.cuda.is_available()
    typer.echo(f"CUDA:       {'да' if cuda else 'НЕТ'}")
    if cuda:
        typer.echo(f"GPU:        {torch.cuda.get_device_name(0)}")
    elif "+cpu" in torch.__version__:
        typer.echo(
            "\n⚠ Установлен CPU-only PyTorch. Переустановите CUDA-версию:\n"
            "  pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 "
            "--extra-index-url https://download.pytorch.org/whl/cu128",
            err=True,
        )
    elif ".venv" not in sys.executable and "venv" not in Path(sys.executable).parts:
        typer.echo(
            "\n⚠ Похоже, используется не venv проекта. Активируйте:\n"
            "  .venv\\Scripts\\activate",
            err=True,
        )

    try:
        config = load_config(login_path=login_path)
        voices = discover_voices(
            config.paths.refs_wavs_dir,
            config.paths.refs_texts_dir,
            config.paths.refs_prompts_dir,
        )
        typer.echo(f"Голоса:     {len(voices)}")
        typer.echo(f"twitch_config.env: OK")
    except FileNotFoundError as e:
        typer.echo(f"twitch_config.env: {e}", err=True)


@app.command("check-token")
def check_token(
    login_path: Path = typer.Option(Path("twitch_config.env"), "--login", "-l", help="Путь к twitch_config.env"),
) -> None:
    config = load_config(login_path=login_path)
    setup_logging("INFO")

    typer.echo("Проверка токена...")
    data = asyncio.run(validate_token(config.twitch.token))

    if not data:
        typer.echo("Токен невалиден.", err=True)
        raise typer.Exit(1)

    typer.echo(f"Токен валиден")
    typer.echo(f"  Broadcaster ID: {data.get('user_id')}")
    typer.echo(f"  Login: {data.get('login')}")
    typer.echo(f"  Scopes: {', '.join(data.get('scopes', []))}")

    if "channel:read:redemptions" not in data.get("scopes", []):
        typer.echo("⚠ У токена нет scope channel:read:redemptions!", err=True)

    broadcaster_id = data.get("user_id") or config.twitch.broadcaster_id
    typer.echo("\nНаграды канала:")
    rewards = asyncio.run(get_channel_rewards(config.twitch, broadcaster_id))

    if not rewards:
        typer.echo("  Наград не найдено")
        return

    for reward in rewards:
        typer.echo(f"\n  {reward['title']}")
        typer.echo(f"    ID: {reward['id']}")
        typer.echo(f"    Цена: {reward['cost']}")
        typer.echo(f"    Требует ввода: {reward.get('is_user_input_required', False)}")


@app.command("list-voices")
def list_voices(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    config = load_config(config_path=config_path)
    voices = discover_voices(
        config.paths.refs_wavs_dir,
        config.paths.refs_texts_dir,
        config.paths.refs_prompts_dir,
    )

    if not voices:
        typer.echo("Голоса не найдены.")
        raise typer.Exit(1)

    typer.echo(f"Найдено голосов: {len(voices)}\n")
    for name, entry in voices.items():
        typer.echo(f"  {name}")
        typer.echo(f"    wav:    {entry.get('wav') or '—'}")
        typer.echo(f"    text:   {entry.get('text') or '—'}")
        typer.echo(f"    prompt: {entry.get('prompt') or '(будет создан)'}")


@app.command()
def test(
    text: str = typer.Argument(..., help="Текст для озвучки"),
    voice: str | None = typer.Option(None, "--voice", "-v", help="Имя голоса (часть имени файла)"),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    login_path: Path = typer.Option(Path("twitch_config.env"), "--login", "-l"),
) -> None:
    config = _init(config_path, login_path)
    voices = discover_voices(
        config.paths.refs_wavs_dir,
        config.paths.refs_texts_dir,
        config.paths.refs_prompts_dir,
    )

    if not voices:
        typer.echo("Ошибка: голоса не найдены.", err=True)
        raise typer.Exit(1)

    engine = TTSEngine(config.tts, voices, config.paths)
    engine.synthesize(text, voice_name=voice)
    typer.echo("Готово.")


@app.command()
def setup() -> None:
    typer.echo("Автоматическая настройка Twitch TTS Bot\n")

    typer.echo("Для настройки вам понадобится OAuth токен с scope channel:read:redemptions")
    typer.echo("Получите токен через API твича (Подробнее: https://dev.twitch.tv/docs/authentication/)")
    typer.echo("или используйте другой способ получения токена.")
    typer.echo("Подробнее смотрите в README.md\n")

    token = input("Введите OAuth токен (без префикса 'oauth:'): ").strip()
    if token.startswith("oauth:"):
        token = token[6:]

    typer.echo("\nПроверка токена...")
    data = asyncio.run(validate_token(token))

    if not data:
        typer.echo("Токен невалиден.", err=True)
        raise typer.Exit(1)

    typer.echo("Токен валиден!")
    login = data.get("login")
    user_id = data.get("user_id")
    typer.echo(f"  Login: {login}")
    typer.echo(f"  User ID: {user_id}")

    client_id = data.get("client_id")
    if not client_id:
        typer.echo("Не удалось получить client_id из токена.", err=True)
        client_id = input("Введите client_id вручную: ").strip()

    typer.echo("\nПолучение списка наград канала...")
    twitch_config = TwitchConfig(
        token=token, client_id=client_id, broadcaster_id=user_id, reward_id=""
    )
    rewards = asyncio.run(get_channel_rewards(twitch_config, user_id))

    if not rewards:
        typer.echo("Наград не найдено. Убедитесь, что вы вошли в аккаунт broadcaster.", err=True)
        raise typer.Exit(1)

    typer.echo("\nДоступные награды:")
    for i, reward in enumerate(rewards, 1):
        typer.echo(f"\n{i}. {reward['title']}")
        typer.echo(f"   ID: {reward['id']}")
        typer.echo(f"   Цена: {reward['cost']}")

    reward_choice = int(input("\nВведите номер награды для озвучивания (по умолчанию 1): ") or "1")

    if reward_choice < 1 or reward_choice > len(rewards):
        typer.echo("Неверный номер награды.", err=True)
        raise typer.Exit(1)

    reward_id = rewards[reward_choice - 1]["id"]

    typer.echo("\nСохранение конфигурации в twitch_config.env...")
    save_env_config(token, client_id, user_id, reward_id)
    typer.echo("Конфигурация успешно сохранена в twitch_config.env!")

    typer.echo("\nНастройка завершена!")
    typer.echo("Теперь вы можете запустить бота командой: twitch-tts run")


@app.callback()
def main_callback(
    version: bool = typer.Option(False, "--version", "-V", help="Показать версию"),
) -> None:
    if version:
        typer.echo(f"twitch-tts {__version__}")
        raise typer.Exit()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
