from __future__ import annotations

import asyncio
import functools
import logging

import requests

from twitch_chat_tts.config import TwitchConfig

logger = logging.getLogger(__name__)


def _headers(config: TwitchConfig) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {config.token}",
        "Client-Id": config.client_id,
    }


async def _get(url: str, headers: dict, params: dict | None = None) -> requests.Response:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, functools.partial(requests.get, url, headers=headers, params=params)
    )


async def _post(
    url: str, headers: dict, params: dict | None = None, json: dict | None = None
) -> requests.Response:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, functools.partial(requests.post, url, headers=headers, params=params, json=json)
    )


async def get_user_id(config: TwitchConfig, login: str) -> str | None:
    resp = await _get("https://api.twitch.tv/helix/users", _headers(config), {"login": login})
    if resp.status_code == 200:
        data = resp.json().get("data", [])
        if data:
            return data[0].get("id")
    return None


async def validate_token(token: str) -> dict | None:
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(
        None,
        functools.partial(
            requests.get,
            "https://id.twitch.tv/oauth2/validate",
            headers={"Authorization": f"OAuth {token}"},
        ),
    )
    if resp.status_code == 200:
        return resp.json()
    logger.error("Токен невалиден: %s", resp.text)
    return None


async def get_channel_rewards(config: TwitchConfig, broadcaster_id: str) -> list[dict]:
    resp = await _get(
        "https://api.twitch.tv/helix/channel_points/custom_rewards",
        _headers(config),
        {"broadcaster_id": broadcaster_id},
    )
    if resp.status_code == 200:
        return resp.json().get("data", [])
    logger.error("Ошибка получения наград: %s %s", resp.status_code, resp.text)
    return []
