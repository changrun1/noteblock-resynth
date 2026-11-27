"""用遊戲真實音色當固定字典，做卷積 NMF（全域最佳化）求還原度上限，
再逐步加上遊戲限制（整數次數、每 tick 數量上限），分出「音色極限」與「演算法損失」。

模型：V(mel, t) ≈ Σ_k Σ_l W_k(mel, l) · H_k(t - l)，H ≥ 0，KL 散度乘法更新。
W_k 是第 k 個（樂器, 音高）在遊戲中的完整時間頻譜（重取樣變調，所以低音較長）。
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import mc_sim
from mc_sim import SR, Samples, compare

HOP = 2205
GAME_INSTRUMENTS = ["banjo", "bassattack", "bd", "bell", "bit", "cow_bell", "didgeridoo", "flute",
                    "guitar", "harp2", "hat", "icechime", "iron_xylophone", "pling", "snare", "xylobone"]
LMAX = 40  # 模板最長 2 秒


POWER = 1


def mel(y):
    return librosa.feature.melspectrogram(y=y, sr=SR, n_fft=4096, hop_length=HOP, n_mels=128,
                                          fmin=30, fmax=11025, power=POWER, center=False)


def build_templates(samples):
    labels, W = [], []
    for inst in GAME_INSTRUMENTS:
        for n in range(25):
            y = samples.get(inst, n)
            y = np.concatenate([y, np.zeros(4096)])
            M = mel(y)[:, :LMAX]
            pad = np.zeros((M.shape[0], LMAX))
            pad[:, :M.shape[1]] = M
            W.append(pad)
            labels.append((inst, n))
    W = np.stack(W, axis=2)          # (M, L, K)
    return labels, np.ascontiguousarray(W.transpose(1, 0, 2))  # (L, M, K)


def approx(W, H):
    L, M, K = W.shape
    T = H.shape[1]
    out = np.zeros((M, T))
    for l in range(L):
        out[:, l:] += W[l] @ H[:, :T - l]
    return out


def conv_nmf(V, W, iters=200, l1=0.0, mask=None):
    L, M, K = W.shape
    T = V.shape[1]
    H = np.full((K, T), 1e-2)
    if mask is not None:
        H *= mask
    denom = np.zeros((K, T))
    ones = np.ones((M, T))
    for l in range(L):
        denom[:, :T - l] += W[l].T @ ones[:, l:]
    denom += l1 * denom.mean()
    for it in range(iters):
        Lam = approx(W, H) + 1e-9
        R = V / Lam
        num = np.zeros((K, T))
        for l in range(L):
            num[:, :T - l] += W[l].T @ R[:, l:]
        H *= num / denom
        if it % 50 == 0:
            kl = (V * np.log((V + 1e-9) / Lam) - V + Lam).sum()
            print(f"  iter {it}: KL={kl:.1f}", flush=True)
    return H


def render_H(H, labels, samples, n_samples, thr=0.0, channels=False):
    out = np.zeros(n_samples + 3 * SR)
    K, T = H.shape
    import heapq
    active, dropped, played = [], 0, 0
    for t in range(T):
        start = t * HOP
        ks = np.nonzero(H[:, t] > thr)[0]
        ks = ks[np.argsort(-H[ks, t])]
        for k in ks:
            y = samples.get(*labels[k])
            if channels:
                while active and active[0] <= start:
                    heapq.heappop(active)
                if len(active) >= mc_sim.CHANNELS:
                    dropped += 1
                    continue
                heapq.heappush(active, start + len(y))
            out[start:start + len(y)] += H[k, t] * y
            played += 1
    return out[:n_samples].astype(np.float32), {"played": played, "dropped_channels": dropped}


def quantize(H, max_hits=5, per_tick=None):
    Q = np.minimum(np.rint(H), max_hits)
    if per_tick is not None:
        for t in range(Q.shape[1]):
            cap = per_tick[t % 2]
            col = Q[:, t]
            if col.sum() <= cap:
                continue
            # 依連續解大小分配名額（貪婪：每次給「最缺」的音一個 hit）
            want = np.minimum(H[:, t], max_hits)
            q = np.zeros_like(col)
            for _ in range(int(cap)):
                k = np.argmax(want - q)
                if want[k] - q[k] < 0.5:
                    break
                q[k] += 1
            Q[:, t] = q
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--start", type=float, default=60)
    ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--power", type=int, default=1, help="1=幅度域, 2=功率域")
    ap.add_argument("--l1", type=float, default=0.0, help="稀疏懲罰（相對於平均分母）")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global POWER
    POWER = a.power

    root = mc_sim.ROOT
    sep = root / "output" / "separated" / a.song
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    ref_full = v[:n] + b[:n]
    s0, s1 = int(a.start * SR), int((a.start + a.dur) * SR)
    ref = ref_full[s0:s1]
    out_dir = root / "output" / "analysis" / a.song
    out_dir.mkdir(parents=True, exist_ok=True)

    game = Samples("game")
    labels, W = build_templates(game)
    print("templates", W.shape)
    V = mel(np.concatenate([ref, np.zeros(4096)]))

    results = {}
    # 對照：目前流程在同一段的結果（S4 條件）
    cmds = json.load(open(root / "output" / "song" / f"{a.song}_vocal_optimized" / "minecraft_commands.json", encoding="utf-8"))
    y_cur, st = mc_sim.render(cmds, game, redstone=True, channels=True)
    cur = y_cur[s0:s1]
    results["現行流程(S4)"] = (compare(ref, cur), st)
    sf.write(out_dir / "excerpt_original.wav", ref / np.abs(ref).max() * 0.9, SR)
    sf.write(out_dir / "excerpt_current.wav", cur / np.abs(cur).max() * 0.9, SR)

    # 頻寬：原曲有多少能量落在音符盒做不到的高頻
    S = np.abs(librosa.stft(ref, n_fft=4096)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    Sc = np.abs(librosa.stft(cur, n_fft=4096)) ** 2
    band = {}
    for lo, hi in ((0, 200), (200, 1000), (1000, 4000), (4000, 22050)):
        m = (f >= lo) & (f < hi)
        band[f"{lo}-{hi}Hz"] = {"orig": round(float(S[m].sum() / S.sum()), 3),
                                 "current": round(float(Sc[m].sum() / Sc.sum()), 3)}
    print("band energy share", band)

    # 縮放：讓連續解的大音量約落在 5 hits
    H = conv_nmf(V, W, iters=a.iters, l1=a.l1)
    G = np.sqrt(H) if POWER == 2 else H  # 轉成振幅增益
    Vr = approx(W, H)
    print("model fit (mel cosine of approx):",
          float(((V * Vr).sum(0) / (np.linalg.norm(V, axis=0) * np.linalg.norm(Vr, axis=0) + 1e-12)).mean()))
    np.save(out_dir / f"H_conv_nmf{a.tag}.npy", H)

    y, st = render_H(G, labels, game, len(ref))
    results["C1_連續音量上限(無數量限制)"] = (compare(ref, y), {**st, "active_per_tick": float((G > G.max() * 1e-3).sum(0).mean())})
    sf.write(out_dir / f"excerpt_C1_ceiling{a.tag}.wav", y / np.abs(y).max() * 0.9, SR)

    # 實務 playsound 版：去掉很小的音、套 247 聲道上限
    thr = G.max() * 0.01
    y, st = render_H(G, labels, game, len(ref), thr=thr, channels=True)
    results["C2_playsound(連續音量,去小音,247聲道)"] = (compare(ref, y), {**st, "per_tick": float((G > thr).sum(0).mean())})
    sf.write(out_dir / f"excerpt_C2_playsound{a.tag}.wav", y / np.abs(y).max() * 0.9, SR)

    # 音符盒版：整數 hits，scale 掃描
    best = None
    for p in (90, 99, 99.9):
        scale = 5.0 / max(np.percentile(G[G > thr], p), 1e-9)
        Hs = G * scale
        Q = quantize(Hs, 5)
        y, st = render_H(Q, labels, game, len(ref))
        m = compare(ref, y)
        results[f"C3_整數hits(≤5/音, scale p{p})"] = (m, {**st, "hits_per_tick": float(Q.sum(0).mean()), "max_hits_tick": int(Q.sum(0).max())})
        if best is None or m["chroma_cosine"] > best[0]["chroma_cosine"]:
            best = (m, Hs, p)
    Q = quantize(best[1], 5, per_tick=(mc_sim.EVEN_MAX, mc_sim.ODD_MAX))
    y, st = render_H(Q, labels, game, len(ref), channels=True)
    results[f"C4_+每tick 14/15上限(紅石,scale p{best[2]})"] = (compare(ref, y), {**st, "hits_per_tick": float(Q.sum(0).mean())})
    sf.write(out_dir / f"excerpt_C4_noteblock{a.tag}.wav", y / np.abs(y).max() * 0.9, SR)

    shift = int(7.3 * SR)
    results["baseline_unrelated"] = (compare(ref_full[s0 + shift:s1 + shift], ref), {})

    json.dump({"excerpt": [a.start, a.dur], "band_energy_share": band,
               "results": {k: {"metrics": v[0], "stats": v[1]} for k, v in results.items()}},
              open(out_dir / f"ceiling_report{a.tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n%-44s %8s %7s %7s %7s" % ("stage", "LSD dB", "melcos", "chroma", "env"))
    for k, (m, s) in results.items():
        print("%-44s %8.2f %7.3f %7.3f %7.3f  %s" % (k, m["log_mel_dist_dB"], m["mel_cosine"], m["chroma_cosine"], m["envelope_corr"], s))


if __name__ == "__main__":
    main()
