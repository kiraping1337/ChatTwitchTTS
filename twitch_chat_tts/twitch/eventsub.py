from __future__ import annotations

import asyncio
import json
import logging

import requests
import websockets

from twitch_chat_tts.config import AppConfig
from twitch_chat_tts.queue_worker import SpeechQueue
from twitch_chat_tts.twitch.moderation import is_message_permitted_by_automod, is_user_banned

logger = logging.getLogger(__name__)

EVENTSUB_URI = "wss://eventsub.wss.twitch.tv/ws"


async def _create_subscription(config: AppConfig, session_id: str) -> bool:
    headers = {
        "Authorization": f"Bearer {config.twitch.token}",
        "Client-Id": config.twitch.client_id,
        "Content-Type": "application/json",
    }
    subscription_data = {
        "type": "channel.channel_points_custom_reward_redemption.add",
        "version": "1",
        "condition": {"broadcaster_user_id": config.twitch.broadcaster_id},
        "transport": {"method": "websocket", "session_id": session_id},
    }

    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None,
        lambda: requests.post(
            "https://api.twitch.tv/helix/eventsub/subscriptions",
            headers=headers,
            json=subscription_data,
        ),
    )

    if response.status_code in (200, 202):
        logger.info("Подписка EventSub создана")
        return True

    logger.error("Ошибка подписки: %s %s", response.status_code, response.text)
    return False


async def _handle_reward_event(config: AppConfig, event: dict, speech_queue: SpeechQueue) -> None:
    user = event.get("user_name", "Unknown")
    user_input = event.get("user_input", "")
    reward_id = event.get("reward", {}).get("id")
    reward_title = event.get("reward", {}).get("title")

    logger.info(
        "Событие: награда='%s' user=%s текст='%s' match=%s",
        reward_title,
        user,
        user_input,
        reward_id == config.twitch.reward_id,
    )

    if reward_id != config.twitch.reward_id:
        return

    await asyncio.sleep(1)

    user_id = event.get("user_id")
    if await is_user_banned(config.twitch, config.twitch.broadcaster_id, user_id=user_id, user_login=user):
        logger.warning("Пользователь %s в бане — пропуск", user)
        return

    if not await is_message_permitted_by_automod(config.twitch, config.twitch.broadcaster_id, user_input):
        logger.warning("AutoMod заблокирует '%s' — пропуск", user_input)
        return

    text, voice_name = SpeechQueue.parse_voice(user_input)
    speech_queue.enqueue(text, voice_name=voice_name)


async def listen_eventsub(config: AppConfig, speech_queue: SpeechQueue) -> None:
    async with websockets.connect(EVENTSUB_URI) as ws:
        logger.info("Подключено к Twitch EventSub")

        while True:
            try:
                msg_str = await asyncio.wait_for(ws.recv(), timeout=60.0)
                msg = json.loads(msg_str)
                msg_type = msg.get("metadata", {}).get("message_type")

                if msg_type == "session_welcome":
                    session_id = msg["payload"]["session"]["id"]
                    logger.info("Session ID: %s", session_id)
                    if not await _create_subscription(config, session_id):
                        return

                elif msg_type == "notification":
                    event = msg["payload"]["event"]
                    subscription_type = msg["payload"]["subscription"]["type"]
                    if subscription_type == "channel.channel_points_custom_reward_redemption.add":
                        await _handle_reward_event(config, event, speech_queue)

                elif msg_type == "session_reconnect":
                    logger.warning("Требуется переподключение")
                    break

                elif msg_type == "session_keepalive":
                    continue

                else:
                    logger.debug("Неизвестный тип сообщения: %s", msg_type)

            except asyncio.TimeoutError:
                logger.warning("Таймаут WebSocket")
                break
            except websockets.exceptions.ConnectionClosed as e:
                logger.warning("Соединение закрыто: %s", e)
                break
            except Exception:
                logger.exception("Ошибка обработки EventSub")
                break


async def run_bot(config: AppConfig, speech_queue: SpeechQueue) -> None:
    while True:
        try:
            await listen_eventsub(config, speech_queue)
        except Exception:
            logger.exception("Ошибка EventSub")
        logger.info("Переподключение через %.0f сек...", config.reconnect_delay)
        await asyncio.sleep(config.reconnect_delay)
