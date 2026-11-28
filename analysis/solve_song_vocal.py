"""整首歌的人聲優化版（vocal_opt.py 的 E 方案）：
harp 主旋律（pYIN）優先 → 人聲軌 NMF → 伴奏軌 NMF ×0.7，依序分每 tick 14/15 個名額。
輸出 minecraft_commands.json，並做遊戲模擬與對比音檔。
"""
import argparse
import json

import librosa
import numpy as np
import soundfile as sf

import ceiling
import mc_sim
import vocal_opt as vo
from mc_sim import SR, Samples, compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--l1", type=float, default=0.3)
    ap.add_argument("--bg", type=float, default=0.7)
    ap.add_argument("--cap", type=int, default=0, help="每 tick 名額（0=舊電路 14/15；52=v2 電路）")
    a = ap.parse_args()
    if a.cap:
        vo.CAP = (a.cap, a.cap)

    sep = mc_sim.ROOT / "output" / "separated" / a.song
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    v, b = v[:n], b[:n]
    mix = v + b
    out_dir = mc_sim.ROOT / "output" / "song" / f"{a.song}_nmf_vocal{'_cap' + str(a.cap) if a.cap else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)

    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    cache = mc_sim.ROOT / "output" / "song" / f"{a.song}_nmf_vocal" / "G_cache.npz"
    if cache.exists():
        z = np.load(cache)
        Gv, Gb = z["Gv"], z["Gb"]
    else:
        print("NMF vocals ...", flush=True)
        Gv = vo.nmf_gain(v, W, a.iters, a.l1)
        print("NMF background ...", flush=True)
        Gb = vo.nmf_gain(b, W, a.iters, a.l1)
        np.savez(cache, Gv=Gv, Gb=Gb)
    T = Gv.shape[1]
    tot = np.sqrt(Gv ** 2 + Gb ** 2)
    sc = 5.0 / max(np.percentile(tot[tot > tot.max() * 0.01], 99), 1e-9)
    Gv, Gb = Gv * sc, Gb * sc

    print("pYIN ...", flush=True)
    midi, rms = vo.melody(v, T)
    L = vo.lead_matrix(midi, rms, labels, "harp2", retrig=2, max_hits=4)
    L = np.pad(L, ((0, 0), (0, max(0, T - L.shape[1]))))[:, :T]
    if a.cap:  # v2：同時考慮 247 聲道（每個音佔到音檔播完）
        vlen = np.array([int(np.ceil(len(game.get(*lab)) / ceiling.HOP)) for lab in labels])
        ql, qv, qb = vo.alloc([L, Gv, Gb * a.bg], T, voice_len=vlen, max_voices=mc_sim.CHANNELS)
    else:
        ql, qv, qb = vo.alloc([L, Gv, Gb * a.bg], T)
    cmds = vo.to_commands(ql + qv + qb, labels)
    json.dump(cmds, open(out_dir / "minecraft_commands.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(cmds)} hits -> {out_dir / 'minecraft_commands.json'}")

    if a.cap:  # 交給 v2 佈局，模擬 v2 的鏡頭與距離
        return
    y, st = mc_sim.render(cmds, game, redstone=True, channels=True, listener="follow")
    y = y[:n]
    m = compare(mix, y)
    print("full-song metrics", m, st)
    sf.write(out_dir / "sim_follow.wav", y / max(np.abs(y).max(), 1e-9) * 0.9, SR)
    json.dump({"metrics": m, "stats": st}, open(out_dir / "sim.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
