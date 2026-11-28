"""Demucs 人聲分離（結果快取在 output/separated/<歌名>/）。"""
import librosa
import numpy as np
import soundfile as sf

from .config import MUSIC, OUTPUT, SR


def load_stems(song):
    """回傳 (vocals, background)，單聲道、44.1 kHz、等長。沒有快取就先跑 Demucs。"""
    d = OUTPUT / "separated" / song
    if not (d / "vocals.wav").exists():
        separate(MUSIC / f"{song}.mp4", d)
    v, _ = librosa.load(d / "vocals.wav", sr=SR)
    b, _ = librosa.load(d / "background.wav", sr=SR)
    n = min(len(v), len(b))
    return v[:n], b[:n]


def separate(src, out_dir):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    print(f"Demucs 分離 {src.name} ...", flush=True)
    y, _ = librosa.load(src, sr=44100, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    model = get_model("htdemucs")
    model.cpu()
    sources = apply_model(model, torch.tensor(y, dtype=torch.float32).unsqueeze(0),
                          shifts=1, split=True, overlap=0.25, progress=True)[0]
    vi = model.sources.index("vocals")
    vocals = sources[vi]
    bg = sum(sources[i] for i in range(len(model.sources)) if i != vi)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / "vocals.wav", vocals.mean(dim=0).numpy(), 44100)
    sf.write(out_dir / "background.wav", bg.mean(dim=0).numpy(), 44100)
