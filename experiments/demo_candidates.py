"""demo 候選曲：人聲分離（缺的才跑）→ 人聲優化版流程（solve_song_vocal）→ 輸出響度對齊的原曲與遊戲內版本。"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SONGS = sys.argv[1:] or ["聖誕鈴聲", "瑞克搖", "學貓叫"]
SR = 44100


def norm(y):
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def main():
    import os
    os.chdir(ROOT)
    import synthesize_vocal
    out = ROOT / "output" / "compare" / "demo候選"
    out.mkdir(parents=True, exist_ok=True)
    for s in SONGS:
        print("==", s, flush=True)
        synthesize_vocal.separate_vocals(ROOT / "music" / f"{s}.mp4")
        subprocess.run([sys.executable, str(ROOT / "analysis" / "solve_song_vocal.py"), "--song", s], check=True,
                       cwd=ROOT / "analysis")
        sim, _ = librosa.load(ROOT / "output" / "song" / f"{s}_nmf_vocal" / "sim_follow.wav", sr=SR)
        v, _ = librosa.load(ROOT / "output" / "separated" / s / "vocals.wav", sr=SR)
        b, _ = librosa.load(ROOT / "output" / "separated" / s / "background.wav", sr=SR)
        n = min(len(v), len(b), len(sim))
        sf.write(out / f"{s}_原曲.wav", norm(v[:n] + b[:n]), SR)
        sf.write(out / f"{s}_音符盒遊戲內.wav", norm(sim[:n]), SR)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
