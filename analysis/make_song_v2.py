"""一首歌做到底（v2 電路）：人聲分離 → 求解 → datapack → 遊戲內模擬 → 對比音檔。

有人聲：人聲優化版（harp 主旋律 → 人聲 NMF → 伴奏 NMF×0.7，依序分名額）
純樂器（--instrumental）：整首混音做 NMF，不抓旋律、不分人聲
限制：每 tick 52 個（v2 電路）、同時發聲 ≤247（遊戲聲道），每個音最多疊 5 次
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ceiling  # noqa: E402
import mc_sim  # noqa: E402
import vocal_opt as vo  # noqa: E402
from mc_sim import SR, Samples, compare  # noqa: E402

CAP = 52


def norm(y):
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", required=True)
    ap.add_argument("--instrumental", action="store_true")
    ap.add_argument("--bg", type=float, default=0.7)
    a = ap.parse_args()
    song = a.song
    os.chdir(ROOT)
    sep = ROOT / "output" / "separated" / song
    if not (sep / "vocals.wav").exists():
        import synthesize_vocal
        synthesize_vocal.separate_vocals(ROOT / "music" / f"{song}.mp4")
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    v, b = v[:n], b[:n]
    mix = v + b

    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    work = ROOT / "output" / "song" / f"{song}_v2"
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "G.npz"
    old_cache = ROOT / "output" / "song" / f"{song}_nmf_vocal" / "G_cache.npz"
    if not cache.exists() and old_cache.exists() and not a.instrumental:
        cache = old_cache
    if cache.exists():
        z = np.load(cache)
        Gv, Gb = z["Gv"], z["Gb"]
    elif a.instrumental:
        print("NMF mix ...", flush=True)
        Gb = vo.nmf_gain(mix, W, 200, 0.3)
        Gv = np.zeros_like(Gb)
        np.savez(cache, Gv=Gv, Gb=Gb)
    else:
        print("NMF vocals ...", flush=True)
        Gv = vo.nmf_gain(v, W, 200, 0.3)
        print("NMF background ...", flush=True)
        Gb = vo.nmf_gain(b, W, 200, 0.3)
        np.savez(cache, Gv=Gv, Gb=Gb)
    T = Gb.shape[1]
    tot = np.sqrt(Gv ** 2 + Gb ** 2)
    sc = 5.0 / max(np.percentile(tot[tot > tot.max() * 0.01], 99), 1e-9)
    Gv, Gb = Gv * sc, Gb * sc

    vo.CAP = (CAP, CAP)
    vlen = np.array([int(np.ceil(len(game.get(*lab)) / ceiling.HOP)) for lab in labels])
    if a.instrumental:
        Q = vo.alloc([Gb], T, voice_len=vlen, max_voices=mc_sim.CHANNELS)[0]
    else:
        midi, rms = vo.melody(v, T)
        L = vo.lead_matrix(midi, rms, labels, "harp2", retrig=2, max_hits=4)
        L = np.pad(L, ((0, 0), (0, max(0, T - L.shape[1]))))[:, :T]
        ql, qv, qb = vo.alloc([L, Gv, Gb * a.bg], T, voice_len=vlen, max_voices=mc_sim.CHANNELS)
        Q = ql + qv + qb
    cmds = vo.to_commands(Q, labels)
    json.dump(cmds, open(work / "minecraft_commands.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(cmds)} hits", flush=True)

    dp_dir = ROOT / "output" / f"datapack_v2_{song}"
    subprocess.run([sys.executable, str(ROOT / "generate_datapack_v2.py"), "--input", str(work / "minecraft_commands.json"),
                    "--output-dir", str(dp_dir)], check=True)
    pl = json.load(open(dp_dir / "placements.json", encoding="utf-8"))
    y, st = mc_sim.render_placements(pl, game)
    y = y[:n]
    m = compare(mix, y)
    print("metrics", m, st, flush=True)

    out = ROOT / "output" / "compare" / "v2電路"
    out.mkdir(parents=True, exist_ok=True)
    org, ys = norm(mix), norm(y)
    sf.write(out / f"{song}_原曲.wav", org, SR)
    sf.write(out / f"{song}_音符盒v2遊戲內.wav", ys, SR)
    gap = np.zeros(int(0.6 * SR), np.float32)
    seq, dur = [], len(mix) / SR
    for frac in (0.2, 0.45, 0.7):
        s0, s1 = int(frac * dur * SR), int((frac * dur + 12) * SR)
        seq += [org[s0:s1], gap, ys[s0:s1], gap, gap]
    sf.write(out / f"{song}_AB_原曲→音符盒_三段.wav", np.concatenate(seq), SR)
    json.dump({"metrics": m, "stats": st, "hits": len(cmds)}, open(work / "report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
