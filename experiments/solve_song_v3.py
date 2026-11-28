"""整首歌 v3：人聲用「壓縮 2:1 + 預強調 0.9」後的 NMF（盲測勝出的方法），優先佔名額；
伴奏 NMF ×0.7 填剩下名額；不加 harp 主旋律。
人聲整體能量對齊未處理時的人聲 NMF，避免預強調讓人聲整體變小。
"""
import argparse
import json

import librosa
import numpy as np
import soundfile as sf

import ceiling
import mc_sim
import vocal_opt as vo
from mc_sim import SR, Samples


def compress_gated(y, ratio=2.0, win=0.02, gate_db=-40):
    n = int(win * SR)
    env = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, mode="same")) + 1e-7
    ref = np.percentile(env, 95)
    g = np.clip((env / ref) ** (1 / ratio - 1), 0.5, 8.0)
    g = np.where(env < ref * 10 ** (gate_db / 20), 1.0, g)  # 安靜處（分離殘留）不放大
    g = np.convolve(g, np.ones(n) / n, mode="same")
    return (y * g).astype(np.float32)


def preemph(y, a=0.9):
    return np.append(y[0], y[1:] - a * y[:-1]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--bg", type=float, default=0.7)
    a = ap.parse_args()
    root = mc_sim.ROOT
    sep = root / "output" / "separated" / a.song
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    v, b = v[:n], b[:n]

    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    old = np.load(root / "output" / "song" / f"{a.song}_nmf_vocal" / "G_cache.npz")
    Gv_old, Gb = old["Gv"], old["Gb"]
    out_dir = root / "output" / "song" / f"{a.song}_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "Gv_new.npy"
    if cache.exists():
        Gv = np.load(cache)
    else:
        x = preemph(compress_gated(v))
        print("NMF processed vocals ...", flush=True)
        Gv = np.sqrt(ceiling.conv_nmf(ceiling.mel(np.concatenate([x, np.zeros(4096)])), W, iters=200, l1=0.3))
        np.save(cache, Gv)
    T = min(Gv.shape[1], Gb.shape[1])
    Gv, Gb, Gv_old = Gv[:, :T], Gb[:, :T], Gv_old[:, :T]
    Gv = Gv * np.sqrt((Gv_old ** 2).sum() / max((Gv ** 2).sum(), 1e-12))
    tot = np.sqrt(Gv_old ** 2 + Gb ** 2)
    sc = 5.0 / max(np.percentile(tot[tot > tot.max() * 0.01], 99), 1e-9)
    qv, qb = vo.alloc([Gv * sc, Gb * sc * a.bg], T)
    cmds = vo.to_commands(qv + qb, labels)
    json.dump(cmds, open(out_dir / "minecraft_commands.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(cmds)} hits；人聲 {int(qv.sum())}、伴奏 {int(qb.sum())}", flush=True)

    y, st = mc_sim.render(cmds, game, redstone=True, channels=True, listener="follow")
    y = y[:n]
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 10 ** (-20 / 20)
    comp = root / "output" / "compare"
    sf.write(comp / "5_v3新人聲方法_遊戲內.wav", np.clip(y, -0.99, 0.99).astype(np.float32), SR)

    org, _ = sf.read(comp / "1_原曲.wav")
    cur, _ = sf.read(comp / "4_人聲優化版_遊戲內(最終).wav")
    gap = np.zeros(int(0.6 * SR))
    seq = []
    for s in (40, 75, 110, 202):
        s0, s1 = int(s * SR), int((s + 12) * SR)
        seq += [org[s0:s1], gap, cur[s0:s1], gap, y[s0:s1], gap, gap]
    sf.write(comp / "AB_原曲→目前裝的→v3_四段.wav", np.concatenate(seq).astype(np.float32), SR)
    print("done", st)


if __name__ == "__main__":
    main()
