import random
import threading
import websockets
import asyncio
import requests
import functools
import uuid
import torch
import sounddevice as sd
from omnivoice import OmniVoice
import json
import queue

#Twitch данные
with open("login.json", "r", encoding="utf-8") as file:
    login = json.load(file)
TWITCH_CLIENT_ID    = login["client_id"]
TWITCH_OAUTH_TOKEN = login["token"]
CHANNEL_ID     = login["broadcaster_id"]
MY_REWARD_ID = login["reward_id"]

speech_queue = queue.Queue()

#список голосов и их текстовые расшифровки
refs = {"refs_wavs/arthas_dataset.wav":"refs_texts/arthas_text.txt",
        "refs_wavs/dio_dataset.wav":"refs_texts/dio_text.txt",
        "refs_wavs/berserk_dataset.wav":"refs_texts/berserk_text.txt",
        "refs_wavs/meepo_dataset.wav":"refs_texts/meepo_text.txt",
        "refs_wavs/cobold_dataset.wav":"refs_texts/cobold_text.txt",
        "refs_wavs/dude_dataset.wav": "refs_texts/dude_text.txt",
        "refs_wavs/jaina_dataset.wav": "refs_texts/jaina_text.txt",
        "refs_wavs/kingpin_dataset.wav": "refs_texts/kingpin_text.txt",
        "refs_wavs/kingpin_female_dataset.wav": "refs_texts/kingpin_female_text.txt",
        "refs_wavs/ork_dataset.wav": "refs_texts/ork_text.txt",
        "refs_wavs/pudge_dataset.wav": "refs_texts/pudge_text.txt",
        "refs_wavs/spongebob_dataset.wav": "refs_texts/spongebob_text.txt",
        "refs_wavs/valakas_dataset.wav": "refs_texts/valakas_text.txt",
        "refs_wavs/vasap_maboi_dataset_1.wav": "refs_texts/vasap_maboi_text_1.txt",
        "refs_wavs/vasap_maboi_dataset_2.wav": "refs_texts/vasap_maboi_text_2.txt",
        "refs_wavs/vasap_maboi_dataset_3.wav": "refs_texts/vasap_maboi_text_3.txt",
        "refs_wavs/vasap_maboi_dataset_4.wav": "refs_texts/vasap_maboi_text_4.txt",
        }

#загрузка модели и голосов
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Устройство: {device}")

print("Загрузка модели")
model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="auto",
    dtype=torch.float16
)

#основная функция преобразования текста в речь
def text_to_speech(text):
    if not text:
        print("Пропущено")
        return

    REF_WAV = random.choice(list(refs.keys()))
    print(REF_WAV)
    with open(refs[REF_WAV], "r", encoding="utf-8") as f:
        REF_TEXT = f.read()
    try:
        print("Генерация")

        wavs = model.generate(
            text=text,
            ref_audio=REF_WAV,
            position_temperature= 4.0,
            num_step = 64,
            ref_text=REF_TEXT
        )

        print("Проигрывание")
        audio = wavs[0].detach().cpu().numpy()
        audio = audio.squeeze()

        sd.play(audio, 24000)
        sd.wait()

        del wavs
        if device == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        print("Ошибка:", e)

# фоновый поток для озвучки
def speech_worker():
    while True:
        message = speech_queue.get()
        if message:
            text_to_speech(message)
        speech_queue.task_done()

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()


# проверка на случай, если после отправки сообщения пользователь получил бан (т.е сообщение потенциально содержит банворды)
async def is_user_banned(broadcaster_id: str, user_id: str | None = None, user_login: str | None = None) -> bool:
    loop = asyncio.get_event_loop()
    headers = {
        "Authorization": f"Bearer {TWITCH_OAUTH_TOKEN}",
        "Client-Id": TWITCH_CLIENT_ID,
    }
    if not user_id and user_login:
        url_users = "https://api.twitch.tv/helix/users"
        params = {"login": user_login}
        try:
            resp = await loop.run_in_executor(None, functools.partial(requests.get, url_users, headers=headers,
                                                                      params=params))
            if resp.status_code == 200:
                data = resp.json().get("data", [])
                if data:
                    user_id = data[0].get("id")
        except Exception as e:
            print(f"Ошибка при получении user_id: {e}")
            return False
    if not user_id:
        print("Пропускаем проверку.")
        return False

    url = "https://api.twitch.tv/helix/moderation/banned"
    params = {"broadcaster_id": broadcaster_id, "user_id": user_id}
    try:
        resp = await loop.run_in_executor(None, functools.partial(requests.get, url, headers=headers, params=params))
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            return len(data) > 0
        else:
            print(f"Ошибка проверки банов: {resp.status_code} {resp.text}")
            return False
    except Exception as e:
        print(f"Ошибка при запросе банов: {e}")
        return False


# проверка на случай, если сообщение задержано AutoMod
async def is_message_permitted_by_automod(broadcaster_id: str, msg_text: str, msg_id: str | None = None) -> bool:
    loop = asyncio.get_event_loop()
    if not msg_id:
        msg_id = uuid.uuid4().hex

    url = "https://api.twitch.tv/helix/moderation/enforcements/status"
    headers = {
        "Authorization": f"Bearer {TWITCH_OAUTH_TOKEN}",
        "Client-Id": TWITCH_CLIENT_ID,
        "Content-Type": "application/json"
    }
    params = {"broadcaster_id": broadcaster_id}
    body = {"data": [{"msg_id": msg_id, "msg_text": msg_text}]}
    try:
        resp = await loop.run_in_executor(None, functools.partial(requests.post, url, headers=headers, params=params,
                                                                  json=body))
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            if data and isinstance(data, list):
                return bool(data[0].get("is_permitted", True))
            return True
        else:
            print(f"Ошибка проверки AutoMod: {resp.status_code} {resp.text}")
            return True
    except Exception as e:
        print(f"Ошибка AutoMod: {e}")
        return True


# Twitch EventSub
async def listen_eventsub():
    uri = "wss://eventsub.wss.twitch.tv/ws"

    async with websockets.connect(uri) as ws:
        print("Подключено к Twitch EventSub")

        while True:
            try:
                msg_str = await asyncio.wait_for(ws.recv(), timeout=60.0)
                msg = json.loads(msg_str)

                metadata = msg.get("metadata", {})
                msg_type = metadata.get("message_type")

                if msg_type == "session_welcome":
                    session_id = msg["payload"]["session"]["id"]
                    print(f"Session ID: {session_id}")

                    token = TWITCH_OAUTH_TOKEN
                    headers = {
                        "Authorization": f"Bearer {token}",
                        "Client-Id": TWITCH_CLIENT_ID,
                        "Content-Type": "application/json"
                    }
                    subscription_data = {
                        "type": "channel.channel_points_custom_reward_redemption.add",
                        "version": "1",
                        "condition": {
                            "broadcaster_user_id": CHANNEL_ID
                        },
                        "transport": {
                            "method": "websocket",
                            "session_id": session_id
                        }
                    }

                    response = requests.post(
                        "https://api.twitch.tv/helix/eventsub/subscriptions",
                        headers=headers,
                        json=subscription_data
                    )

                    if response.status_code in [200, 202]:
                        print("Подписка создана")
                    else:
                        print(f"Ошибка подписки: {response.status_code}")
                        print(f"   {response.text}")
                        return

                elif msg_type == "notification":
                    event = msg["payload"]["event"]
                    subscription_type = msg["payload"]["subscription"]["type"]

                    if subscription_type == "channel.channel_points_custom_reward_redemption.add":
                        user = event.get("user_name", "Unknown")
                        user_input = event.get("user_input", "")
                        reward_id = event.get("reward", {}).get("id")
                        reward_title = event.get("reward", {}).get("title")

                        print(f"\nПолучено событие")
                        print(f"Награда: {reward_title} (ID: {reward_id})")
                        print(f"Пользователь: {user}")
                        print(f"Текст: '{user_input}'")
                        print(f"Ожидаемый ID: {MY_REWARD_ID}")
                        print(f"Совпадение: {reward_id == MY_REWARD_ID}")

                        if reward_id == MY_REWARD_ID:
                            print(f"\n {user}: {user_input}")
                            try:
                                await asyncio.sleep(1)
                                user_id = event.get("user_id")
                                banned = await is_user_banned(CHANNEL_ID, user_id=user_id, user_login=user)
                                if banned:
                                    print(
                                        f"Пользователь {user} (id={user_id}) находится в бане — сообщение не озвучивается.")
                                    continue
                                automod_allowed = await is_message_permitted_by_automod(CHANNEL_ID, user_input)
                                if not automod_allowed:
                                    print(f"AutoMod удержит сообщение '{user_input}' — не озвучивается.")
                                    continue
                                try:
                                    speech_queue.put_nowait(user_input)
                                    print("Добавлено в очередь \n")
                                except queue.Full:
                                    print("Очередь полна")
                            except Exception as e:
                                print(f"Ошибка при обработке события награды: {e}")


                elif msg_type == "session_reconnect":
                    print("Требуется переподключение")
                    break

                elif msg_type == "session_keepalive":
                    continue
                else:
                    print(f"Неизвестный тип: {msg_type}")

            except asyncio.TimeoutError:
                print("Таймаут")
                break
            except websockets.exceptions.ConnectionClosed as e:
                print(f"Соединение закрыто: {e}")
                break
            except Exception as e:
                print(f"Ошибка: {e}")
                import traceback
                traceback.print_exc()
                break


async def main():
    while True:
        try:
            await listen_eventsub()
        except Exception as e:
            print(f"Ошибка: {e}")
            import traceback
            traceback.print_exc()
        print("Переподключение через 10 секунд...")
        await asyncio.sleep(10)


if __name__ == "__main__":
    asyncio.run(main())