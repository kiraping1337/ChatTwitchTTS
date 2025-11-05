import random
import simpleaudio as sa
import torch
import numpy as np
import soundfile as sf
import TTS.tts.models.xtts as xtts_mod
from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
import re
import unicodedata
import os
import torch.nn.functional as F
import irc.client
import threading
import queue
import time
import json

torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    BaseDatasetConfig,
    XttsArgs
])
user_choice = input("через что идет обработка. 1-CPU 2-GPU:").strip()
if user_choice == "2":
    is_GPU = True
elif user_choice == "1":
    is_GPU = False
else:
    is_GPU = torch.cuda.is_available()

with open("login.json", "r", encoding="utf-8") as file:
    login = json.load(file)
# Twitch
USERNAME    = login["username"]
OAUTH_TOKEN = "oauth:"+login["token"]
CHANNEL     = "#"+login["channel"]
MY_REWARD_ID = login["reward_id"]
speech_queue = queue.Queue(maxsize=2)

# манки-патч для обхода TorchCodec
def _sf_load_audio(audiopath: str, load_sr: int):
    wav, sr = sf.read(audiopath, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    audio = torch.from_numpy(wav)
    if sr != load_sr:
        try:
            import torchaudio.functional as AF
            audio = AF.resample(audio, sr, load_sr)
        except Exception:
            target_len = int(audio.numel() * load_sr / sr)
            audio = F.interpolate(audio.view(1, 1, -1), size=target_len, mode="linear", align_corners=False).view(-1)
    return audio.unsqueeze(0)

xtts_mod.load_audio = _sf_load_audio

# предобработка текста для избежания лишних символов, а так же очень длинных чисел
_ALLOWED_PUNCT = set(".,!?;:-")

_NUM_RE = re.compile(r"\d{7,}")

def _group_thousands(num: str) -> str:
    parts = []
    i = len(num)
    while i > 0:
        start = max(0, i - 3)
        parts.append(num[start:i])
        i = start
    return " ".join(reversed(parts))

def _normalize_big_numbers(s: str) -> str:
    return _NUM_RE.sub(lambda m: _group_thousands(m.group(0)), s)

def preprocess_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    replacements = {
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2015": "-",
        "\u2026": "...",
        "\u2018": "'", "\u2019": "'", "\u201C": '"', "\u201D": '"',
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith("P"):
            if ch in _ALLOWED_PUNCT:
                out.append(ch)
            else:
                continue
        elif cat.startswith("L") or cat.startswith("N"):
            out.append(ch)
        elif cat == "Zs" or ch.isspace():
            out.append(" ")
    s = "".join(out)
    # разбиваем длинные числа на группы по 3 цифры
    s = _normalize_big_numbers(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# разбиение длинного текста на куски
_MAX_TOKENS = 400
_MAX_CHARS_NOSPACE = 1100

_SENT_SPLIT_RE = re.compile(r"[^.!?;:]+[.!?;:]*")

def _len_nospace(s: str) -> int:
    return len(re.sub(r"\s+", "", s))

def split_text_for_xtts(s: str, max_chars_nospace: int = _MAX_CHARS_NOSPACE) -> list[str]:
    try:
        tok = tts.synthesizer.tts_model.tokenizer
        lang = "ru"
        MAX_TOKENS = 380
        if len(tok.encode(s, lang=lang)) <= MAX_TOKENS:
            return [s]
        n = len(s)
        chunks: list[str] = []
        i = 0
        while i < n:
            lo, hi = 1, min(n - i, 4000)
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = s[i : i + mid]
                tlen = len(tok.encode(cand, lang=lang))
                if tlen <= MAX_TOKENS:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            cut = i + best
            space = s[i:cut].rfind(" ")
            if space != -1 and (cut - (i + space)) < 50:
                cut = i + space + 1
            chunk = s[i:cut].strip()
            if chunk:
                chunks.append(chunk)
            i = cut
        return chunks
    except Exception:
        if _len_nospace(s) <= max_chars_nospace:
            return [s]
        sentences = [seg.strip() for seg in _SENT_SPLIT_RE.findall(s) if seg.strip()]
        if not sentences:
            return [s]
        chunks = []
        cur = ""
        for sent in sentences:
            candidate = (cur + (" " if cur else "") + sent) if cur else sent
            if _len_nospace(candidate) <= max_chars_nospace:
                cur = candidate
            else:
                if cur:
                    chunks.append(cur)
                    cur = sent
                else:
                    t = sent
                    while _len_nospace(t) > max_chars_nospace:
                        cut = max_chars_nospace
                        acc = 0
                        i = 0
                        for i, ch in enumerate(t):
                            if not ch.isspace():
                                acc += 1
                            if acc >= cut:
                                break
                        chunks.append(t[: i + 1].strip())
                        t = t[i + 1 :].lstrip()
                    if t:
                        cur = t
        if cur:
            chunks.append(cur)
        return chunks



#загрузка модели и голосов
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
_device = "cuda" if is_GPU and torch.cuda.is_available() else "cpu"
tts.to(_device)
if hasattr(tts, "synthesizer"):
    tts.synthesizer.use_cuda = (_device == "cuda")
print(f"Device: {_device}")

_REF_DIR = "dataset_wavs"
_SPEAKER_SOURCES: list[object] = []
if os.path.isdir(_REF_DIR):
    entries = sorted(os.listdir(_REF_DIR))
    for name in entries:
        p = os.path.join(_REF_DIR, name)
        if os.path.isfile(p) and name.lower().endswith(".wav"):
            _SPEAKER_SOURCES.append(p)
        elif os.path.isdir(p):
            wavs = [
                os.path.join(p, f)
                for f in sorted(os.listdir(p))
                if f.lower().endswith(".wav") and os.path.isfile(os.path.join(p, f))
            ]
            if wavs:
                _SPEAKER_SOURCES.append(wavs)
if not _SPEAKER_SOURCES:
    _SPEAKER_SOURCES = ["default_dataset.wav"]

print("Модель загружена")

#основная функция преобразования текста в речь

def text_to_speech (raw_text):
    text = preprocess_text(raw_text)
    if not text:
        print("пропускаю")
        return
    chunks = split_text_for_xtts(text)
    out_arrays = []
    ref = random.choice(_SPEAKER_SOURCES)
    print(ref)
    speaker_arg = ref if not isinstance(ref, list) else ref
    for ch_text in chunks:
        ch_out = tts.tts(text=ch_text,
                         speaker_wav=speaker_arg,
                         temperature=0.3,
                         top_p=0.5,
                         language="ru")
        if isinstance(ch_out, list):
            out_arrays.extend([np.atleast_1d(x).astype(np.float32) for x in ch_out if x is not None])
        else:
            out_arrays.append(np.atleast_1d(ch_out).astype(np.float32))


    speech = np.concatenate(out_arrays) if len(out_arrays) > 1 else out_arrays[0]
    speech = (speech * 32767).astype(np.int16)
    play_obj = sa.play_buffer(speech, 1, 2, 22050)
    play_obj.wait_done()


# фоновый поток для озвучки
def speech_worker():
    while True:
        message = speech_queue.get()
        if message:
            text_to_speech(message)
        speech_queue.task_done()

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

#обработчики Twitch IRC
def on_connect(connection, event):
    print("Подключено к серверу Twitch IRC")
    connection.join(CHANNEL)

def on_join(connection, event):
    print(f"Присоединился к каналу {CHANNEL}")

def on_disconnect(connection, event):
    print("Отключено. Переподключение через 5 сек...")
    time.sleep(5)
    main()

def on_pubmsg(connection, event):
    username = event.source.split('!')[0]
    message = event.arguments[0]
    tags = {tag['key']: tag['value'] for tag in event.tags if tag['value'] is not None}
    reward_id = tags.get("custom-reward-id")
    if reward_id != MY_REWARD_ID:
        return
    print(f"[REWARD] {username}: {message}")
    try:
        speech_queue.put_nowait(message)
    except queue.Full:
        print("озвучка занята")

def main():
    try:
        reactor = irc.client.Reactor()
        c = reactor.server().connect(
            "irc.chat.twitch.tv", 6667,
            USERNAME, password=OAUTH_TOKEN
        )
        c.cap('REQ', 'twitch.tv/tags')
        c.add_global_handler("welcome", on_connect)
        c.add_global_handler("join", on_join)
        c.add_global_handler("disconnect", on_disconnect)
        c.add_global_handler("pubmsg", on_pubmsg)
        reactor.process_forever()
    except irc.client.ServerConnectionError as e:
        print(f"[Ошибка подключения] {e}")
        time.sleep(5)
        main()

if __name__ == "__main__":
    main()