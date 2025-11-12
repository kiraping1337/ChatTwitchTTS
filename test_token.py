import requests
import json

with open("login.json", "r", encoding="utf-8") as file:
    login = json.load(file)

TWITCH_CLIENT_ID = login["client_id"]
TWITCH_OAUTH_TOKEN = login["token"]
BROADCASTER_ID = ""

# Проверяем токен
print("Проверка токена")
headers = {
    "Authorization": f"Bearer {TWITCH_OAUTH_TOKEN}",
    "Client-Id": TWITCH_CLIENT_ID
}

# Валидация токена
validate_url = "https://id.twitch.tv/oauth2/validate"
response = requests.get(validate_url, headers={"Authorization": f"OAuth {TWITCH_OAUTH_TOKEN}"})
print(f"Статус валидации: {response.status_code}")
if response.status_code == 200:
    data = response.json()
    print(f"Токен валиден")
    print(f"Broadcaster ID: {data.get('user_id')}")
    print(f"Login: {data.get('login')}")
    print(f"Scopes: {data.get('scopes')}")
    BROADCASTER_ID = data.get('user_id')
    if 'channel:read:redemptions' not in data.get('scopes', []):
        print("Ошибка: У токена нет прав channel:read:redemptions!")
else:
    print(f"Токен невалиден: {response.text}")
    exit()

# Получаем список наград
print("\nСписок наград канала")
rewards_url = f"https://api.twitch.tv/helix/channel_points/custom_rewards?broadcaster_id={BROADCASTER_ID}"
response = requests.get(rewards_url, headers=headers)
print(f"Статус запроса наград: {response.status_code}")

if response.status_code == 200:
    rewards = response.json().get("data", [])
    if rewards:
        print(f"Найдено наград: {len(rewards)}\n")
        for reward in rewards:
            print(f"Название: {reward['title']}")
            print(f"ID: {reward['id']}")
            print(f"Цена: {reward['cost']}")
            print(f"Требует ввода: {reward.get('is_user_input_required', False)}")
            print()
    else:
        print("Наград не найдено")
else:
    print(f"Ошибка: {response.status_code}")
    print(response.text)
