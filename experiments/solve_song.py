"""用功率域稀疏卷積 NMF 解整首歌，輸出與 generate_datapack.py 相容的 minecraft_commands.json。

限制與現有紅石佈局一致：每個音 ≤5 次疊加，偶數 tick ≤14 個、奇數 tick ≤15 個。
"""
import argparse
import json
import time

import librosa
import numpy as np

import ceiling
import mc_sim
from mc_sim import SR, Samples, compare

ceiling.POWER = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--l1", type=float, default=0.3)
    ap.add_argument("--scale-pct", type=float, default=99)
    a = ap.parse_args()

    sep = mc_sim.ROOT / "output" / "separated" / a.song
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    ref = v[:n] + b[:n]

    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    V = ceiling.mel(np.concatenate([ref, np.zeros(4096)]))
    t0 = time.time()
    H = ceiling.conv_nmf(V, W, iters=a.iters, l1=a.l1)
    print(f"NMF {time.time() - t0:.0f}s")
    G = np.sqrt(H)
    thr = G.max() * 0.01
    scale = 5.0 / max(np.percentile(G[G > thr], a.scale_pct), 1e-9)
    Q = ceiling.quantize(G * scale, 5, per_tick=(mc_sim.EVEN_MAX, mc_sim.ODD_MAX))

    commands = []
    for t in range(Q.shape[1]):
        ks = np.nonzero(Q[:, t])[0]
        ks = ks[np.argsort(-Q[ks, t])]
        for k in ks:
            inst, note = labels[k]
            commands += [{"tick": int(t), "instrument": inst, "note": int(note)}] * int(Q[k, t])
    out_dir = mc_sim.ROOT / "output" / "song" / f"{a.song}_nmf"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(commands, open(out_dir / "minecraft_commands.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(commands)} hits -> {out_dir / 'minecraft_commands.json'}")

    # 用遊戲模擬（跟飛）驗證，並與舊流程同條件比較
    old = json.load(open(mc_sim.ROOT / "output" / "song" / f"{a.song}_vocal_optimized" / "minecraft_commands.json", encoding="utf-8"))
    rep = {}
    for name, cmds in (("old", old), ("nmf", commands)):
        y, st = mc_sim.render(cmds, game, redstone=True, channels=True, listener="follow")
        rep[name] = {"metrics": compare(ref, y), "stats": st}
        import soundfile as sf
        sf.write(out_dir / f"sim_follow_{name}.wav", y / max(np.abs(y).max(), 1e-9) * 0.9, SR)
        print(name, rep[name], flush=True)
    json.dump(rep, open(out_dir / "sim_compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
