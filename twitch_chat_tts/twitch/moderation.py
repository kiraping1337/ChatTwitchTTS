from __future__ import annotations

import logging
import uuid

from twitch_chat_tts.config import TwitchConfig
from twitch_chat_tts.twitch.api import _get, _headers, _post, get_user_id

logger = logging.getLogger(__name__)


async def is_user_banned(
    config: TwitchConfig,
    broadcaster_id: str,
    user_id: str | None = None,
    user_login: str | None = None,
) -> bool:
    if not user_id and user_login:
        user_id = await get_user_id(config, user_login)

    if not user_id:
        logger.warning("Не удалось определить user_id – пропускаем проверку бана")
        return False

    resp = await _get(
        "https://api.twitch.tv/helix/moderation/banned",
        _headers(config),
        {"broadcaster_id": broadcaster_id, "user_id": user_id},
    )
    if resp.status_code == 200:
        return len(resp.json().get("data", [])) > 0

    logger.error("Ошибка проверки банов: %s %s", resp.status_code, resp.text)
    return False


async def is_message_permitted_by_automod(
    config: TwitchConfig,
    broadcaster_id: str,
    msg_text: str,
    msg_id: str | None = None,
) -> bool:
    if not msg_id:
        msg_id = uuid.uuid4().hex

    headers = {**_headers(config), "Content-Type": "application/json"}
    body = {"data": [{"msg_id": msg_id, "msg_text": msg_text}]}

    resp = await _post(
        "https://api.twitch.tv/helix/moderation/enforcements/status",
        headers,
        {"broadcaster_id": broadcaster_id},
        body,
    )
    if resp.status_code == 200:
        data = resp.json().get("data", [])
        if data and isinstance(data, list):
            return bool(data[0].get("is_permitted", True))
        return True

    logger.error("Ошибка проверки AutoMod: %s %s", resp.status_code, resp.text)
    return True
