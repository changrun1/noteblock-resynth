"""Demucs 人聲分離（結果快取在 output/separated/<歌名>/）。"""
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import MUSIC, OUTPUT, SR

AUDIO_EXTS = (".mp4", ".mp3", ".wav", ".flac", ".m4a", ".ogg")


def find_audio(song):
    """支援直接傳檔路徑，或在 music/ 底下依常見副檔名尋找音檔。"""
    p = Path(song)
    if p.is_file():
        return p
    for ext in AUDIO_EXTS:
        cand = MUSIC / f"{song}{ext}"
        if cand.exists():
            return cand
    return None


def song_key(song):
    p = Path(song)
    return p.stem if p.is_file() else song


def load_mix(song):
    """回傳整首混音（單聲道、44.1 kHz），直接讀音樂檔，不跑 Demucs。"""
    src = find_audio(song)
    if src is not None:
        y, _ = librosa.load(src, sr=SR, mono=True)
        return y
    v, b = load_stems(song)
    return v + b


def load_stems(song):
    """回傳 (vocals, background)，單聲道、44.1 kHz、等長。沒有快取就先跑 Demucs。"""
    d = OUTPUT / "separated" / song_key(song)
    if not (d / "vocals.wav").exists():
        src = find_audio(song)
        if src is None:
            exts = "/".join(e.lstrip(".") for e in AUDIO_EXTS)
            raise FileNotFoundError(f"找不到音檔：{MUSIC / song}.({exts})")
        separate(src, d)
    v, _ = librosa.load(d / "vocals.wav", sr=SR)
    b, _ = librosa.load(d / "background.wav", sr=SR)
    n = min(len(v), len(b))
    return v[:n], b[:n]


def separate(src, out_dir):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Demucs 分離 {src.name} ({device}) ...", flush=True)
    y, _ = librosa.load(src, sr=44100, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    model = get_model("htdemucs")
    model.to(device)
    sources = apply_model(model, torch.tensor(y, dtype=torch.float32, device=device).unsqueeze(0),
                          shifts=1, split=True, overlap=0.25, progress=True)[0]
    vi = model.sources.index("vocals")
    vocals = sources[vi]
    bg = sum(sources[i] for i in range(len(model.sources)) if i != vi)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / "vocals.wav", vocals.mean(dim=0).cpu().numpy(), 44100)
    sf.write(out_dir / "background.wav", bg.mean(dim=0).cpu().numpy(), 44100)
