# ChatTwitchTTS

Бот для озвучивания сообщений из чата Twitch за баллы канала с использованием OmniVoice

Проект позволяет зрителям обменивать баллы канала на озвучивание своих сообщений. Бот подписывается на событие через EventSub, отслеживает активацию определённой награды канала и синтезирует речь в реальном времени с помощью нейросетевой модели OmniVoice

## Основные возможности

- Интеграция с Twitch EventSub через награды канала (Channel Points)
- Синтез речи на основе OmniVoice
- Поддержка русского языка
- Использование собственных голосовых датасетов
- Возможность обработки на GPU
- Автоматическое переподключение при обрыве связи

## Требования

- Python 3.12 (проект разработан и протестирован на этой версии)
- NVIDIA GPU с CUDA (опционально, для ускорения генерации)

## Установка

### 1. Клонирование репозитория

```bash
git clone kiraping1337/ChatTwitchTTS
cd ChatTwitchTTS
```

### 2. Создание виртуального окружения

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

### 3. Установка зависимостей

#### PyTorch

**Для GPU (NVIDIA):**

1. Проверьте версию CUDA:

```bash
nvidia-smi
```

Посмотрите на строку "CUDA Version" в правом верхнем углу вывода.

2. Установите PyTorch с поддержкой CUDA. Пример:

**CUDA 12.8:**

```bash
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
```

#### [OmniVoice](https://github.com/k2-fsa/OmniVoice)

```bash
pip install omnivoice
```

#### Установка проекта

**Важно:** всегда работайте внутри виртуального окружения проекта. PyTorch с CUDA нужно ставить **до** установки проекта, иначе pip подтянет CPU-only версию.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 1. Сначала PyTorch с CUDA (пример для CUDA 12.8):
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128

# 2. Затем проект:
pip install -e .
```

Проверка окружения:

```bash
twitch-tts doctor
```

Должно показать `CUDA: да` и путь к Python внутри `.venv`. Если `CUDA: НЕТ` – команда `twitch-tts` запущена не из того окружения.

## Настройка

### 1. Создайте файл `login.json`

Скопируйте шаблон и заполните данные:

```bash
copy login.example.json login.json   # Windows
cp login.example.json login.json     # Linux/macOS
```

```json
{
  "token": "ваш oauth токен",
  "client_id": "ваш client id",
  "broadcaster_id": "id пользователя",
  "reward_id": "id награды канала"
}
```

Также можно задать через переменные окружения: `TWITCH_TOKEN`, `TWITCH_CLIENT_ID`, `TWITCH_BROADCASTER_ID`, `TWITCH_REWARD_ID`.

### 2. Создайте `config.yaml` (опционально)

```bash
copy config.example.yaml config.yaml   # Windows
cp config.example.yaml config.yaml     # Linux/macOS
```

Здесь настраиваются параметры TTS, размер очереди, уровень логов и пути к голосам.

#### Как получить данные:

- **token** — OAuth токен. Получить можно несколькими способами:
  - Простой способ: https://twitchtokengenerator.com/ (выберите "Bot Chat Token" и авторизуйтесь)
  - Официальный способ: создайте приложение на https://dev.twitch.tv/console/apps и получите токен через OAuth flow
  - **Важно:** token в файле указывается БЕЗ префиксов `oauth:` или `Bearer`
- **client_id** — ID клиента. Получается аналогично OAuth токену через https://twitchtokengenerator.com/ или через запрос к API
- **broadcaster_id** — ID пользователя. Получается через запрос к API либо через команду **twitch-tts check-token** в данном репозитории. Для получения необходим OAuth token и client id
- **reward_id** — ID награды канала. Как получить:
  - Создайте награду канала в панели стримера (Creator Dashboard → Community → Channel Points → Manage Rewards & Challenges)
  - Активируйте эту награду в чате
  - Используйте команду **twitch-tts check-token** в данном репозитории или запросите ID через Twitch API

### 3. Добавление своих голосов

Перейдите в папку `refs_wavs` и поместите туда:

- Отдельные `.wav` файлы с образцами голоса

Перейдите в папку `refs_texts` и поместите туда:

- Отдельные `.txt` файлы с расшифровкой образца голоса

Голоса подхватываются автоматически по имени файла:

- `arthas_dataset.wav` → `arthas_text.txt`
- `vasap_maboi_dataset_1.wav` → `vasap_maboi_text_1.txt`

Проверить список: `twitch-tts list-voices`
**Требования к аудио:**

- Формат: WAV (обязательно)
- Частота дискретизации: любая (автоматически ресэмплируется)
- Каналы: mono или stereo (stereo автоматически конвертируется в mono)
- Качество: чистая речь без фонового шума, эха и посторонних звуков
- Длительность: минимум 6 секунд, рекомендуется 20 секунд для качественного клонирования голоса
- Содержание: эмоционально нейтральная речь даёт лучшие результаты

## Использование

### CLI-команды

```bash
twitch-tts run              # запустить бота
twitch-tts doctor           # проверить Python, CUDA, голоса
twitch-tts check-token      # проверить токен и показать награды
twitch-tts list-voices      # список доступных голосов
twitch-tts test "Привет"    # тест синтеза без Twitch
twitch-tts test "Привет" --voice arthas   # тест с конкретным голосом
```

Альтернативные способы запуска:

```bash
python -m twitch_chat_tts run
python main.py              # обратная совместимость
```

### Работа с Twitch

1. Бот подписывается на событие через EventSub, отслеживает активацию определённой награды канала
2. Зрители активируют награду канала (указанную в `reward_id`), вводят текст
3. Сообщение автоматически попадает в очередь и озвучивается
4. При каждом запросе случайным образом выбирается один голос из доступных датасетов
5. Озвучка воспроизводится через системный аудиовыход

### Логи

В консоли вы увидите структурированные логи:

```
12:00:00 [INFO] twitch_chat_tts.tts.engine: Устройство: cuda
12:00:05 [INFO] twitch_chat_tts.tts.engine: Модель загружена
12:00:06 [INFO] twitch_chat_tts.twitch.eventsub: Подключено к Twitch EventSub
12:00:07 [INFO] twitch_chat_tts.twitch.eventsub: Session ID: abc123
12:00:08 [INFO] twitch_chat_tts.twitch.eventsub: Подписка EventSub создана
12:01:00 [INFO] twitch_chat_tts.twitch.eventsub: Событие: награда='Озвучить' user=viewer текст='привет' match=True
```

Уровень логов и запись в файл настраиваются в `config.yaml`.

## Решение проблем

### Бот не подключается к Twitch

- Проверьте правильность введенных данных в `login.json`
- Убедитесь, что токен действителен (они могут истекать). Для проверки используйте скрипт test_token.py
- Проверьте, что в `token` НЕ указан префикс `oauth:` или `Bearer`
- Попробуйте сгенерировать новый токен

### Сообщения не озвучиваются

- Проверьте, что `reward_id` соответствует созданной награде канала
- Убедитесь, что награда активна в настройках канала
- Попробуйте активировать награду сами для теста

### Ошибки при загрузке модели

- Убедитесь, что установлен PyTorch правильной версии
- Проверьте наличие интернета при первом запуске (модель скачивается ~3GB)
- Проверьте свободное место на диске

### Плохое качество голоса

- Используйте более качественные датасеты (чистая запись, хороший микрофон)
- Увеличьте длительность референсных аудио
- Проверьте правильность текстовой расшифровки
- Экспериментируйте с параметрами `position_temperature` и `num_step`

### Медленная генерация на CPU

- Запустите `twitch-tts doctor` – если `CUDA: НЕТ`, проблема в окружении, а не в коде
- Убедитесь, что активирован `.venv` **до** запуска команды
- `twitch-tts` из cmd без активации venv может использовать глобальный Python с CPU-only PyTorch
- Переустановите CUDA PyTorch внутри venv (см. раздел «Установка проекта»)

### Медленная генерация (общее)

- Это нормально для CPU, рассмотрите использование GPU
- Уменьшите длину сообщений (установите лимит символов в награде)
- Закройте другие программы для освобождения ресурсов

## Настройка и кастомизация

### Изменение параметров синтеза речи

В `config.yaml` секция `tts`:

- `position_temperature`: стабильность vs. естественность (по умолчанию 4.0)
- `num_step`: качество vs. скорость (по умолчанию 64)

### Изменение размера очереди

В `config.yaml`: `queue_maxsize: 10` (0 = без ограничения)

## Структура проекта

```
twitch_chat_tts/
├── cli.py              # CLI-команды
├── config.py           # загрузка login.json и config.yaml
├── queue_worker.py     # очередь озвучки
├── tts/
│   ├── engine.py       # OmniVoice
│   └── voices.py       # автоподхват голосов
├── twitch/
│   ├── api.py          # Helix API
│   ├── eventsub.py     # EventSub WebSocket
│   └── moderation.py   # бан, AutoMod
└── audio/
    └── player.py       # воспроизведение
```
