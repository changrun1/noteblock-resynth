"""把說話/人聲做成幾種音符盒版本給人耳聽。

版本（都用遊戲音色、每 tick ≤14/15 個方塊）：
  1 原聲
  2 A  現行：對聲音本身做 NMF，整數疊加（現有佈局可做）
  3 E  harp 音高 + 白化包絡 NMF，整數疊加（現有佈局可做）
  4 Ed harp 音高 + 白化包絡 NMF，音量靠距離連續調整、每音一塊（需重新設計佈局）
  5 上限：白化包絡 NMF，連續音量、不限數量（不可能在遊戲裡做到，參考用）
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import ceiling
import mc_sim
import vocal_opt as vo
import vowel_lab as vl
from mc_sim import SR, Samples

OUT = mc_sim.ROOT / "output" / "analysis" / "lyrics"


def best_window(v, dur):
    """找人聲最密集的一段。"""
    hop = SR // 2
    e = np.array([np.sqrt(np.mean(v[i:i + hop] ** 2)) for i in range(0, len(v) - hop, hop)])
    active = (e > np.percentile(e, 60)).astype(float)
    w = int(dur * 2)
    score = np.convolve(active, np.ones(w), mode="valid")
    s = int(np.argmax(score)) * hop
    return s, s + int(dur * SR)


def lead(audio, labels, T, hits=2):
    f0 = vl.pitch_track(audio)
    midi = np.where(np.isfinite(f0), np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))), np.nan)
    rms = librosa.feature.rms(y=audio, frame_length=4096, hop_length=vl.HOP, center=False)[0]
    L = vo.lead_matrix(midi[:T], rms[:T], labels, "harp2", retrig=2, max_hits=hits)
    return np.pad(L, ((0, 0), (0, max(0, T - L.shape[1]))))[:, :T], f0


def render_cmds(Q, labels, game, n):
    cmds = vo.to_commands(Q, labels)
    y, _ = mc_sim.render(cmds, game, redstone=True, channels=True, listener="follow")
    return fit(y, n)


def fit(y, n):
    y = np.asarray(y, np.float32)[:n]
    return np.pad(y, (0, n - len(y))) if len(y) < n else y


def versions(audio, labels, W, game):
    n = len(audio)
    out = {"1_原聲": audio}
    # A
    G = vo.scale_to_hits(np.sqrt(ceiling.conv_nmf(ceiling.mel(np.concatenate([audio, np.zeros(4096)])), W, iters=150, l1=0.3)))
    T = G.shape[1]
    out["2_A現行"] = render_cmds(vo.alloc([G], T)[0], labels, game, n)
    # 白化包絡 NMF
    L, f0 = lead(audio, labels, T)
    V = vl.envelope_power(audio, f0)
    w = vl.band_weight("whiten", V)
    Ge = np.sqrt(ceiling.conv_nmf(V * w[:, None], W * w[None, :, None], iters=150, l1=0.3))[:, :T]
    ql, qe = vo.alloc([L, vo.scale_to_hits(Ge)], T)
    out["3_E音高+白化包絡(現有佈局)"] = render_cmds(ql + qe, labels, game, n)
    # 距離音量：harp 主旋律先佔名額（每個 hit 一塊、音量 1），剩下名額給連續音量的包絡音
    lead_slots = L.sum(0).astype(int)
    A = Ge / max(np.percentile(Ge[Ge > Ge.max() * 0.01], 99), 1e-9)
    Gd = np.zeros_like(A)
    for t in range(T):
        left = vo.CAP[t % 2] - lead_slots[t]
        a = np.minimum(A[:, t], 1.0)
        for k in np.argsort(-a):
            if left <= 0 or a[k] < 0.08:
                break
            Gd[k, t] = np.round(a[k] / 0.05) * 0.05
            left -= 1
    y, _ = ceiling.render_H(Gd + L, labels, game, n)
    out["4_Ed音高+白化包絡+距離音量(需新佈局)"] = fit(y, n)
    y, _ = ceiling.render_H(Ge, labels, game, n)
    out["5_上限(不限數量與音量)"] = fit(y, n)
    return out


def loud(y):
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="tts,光年之外,夜曲")
    ap.add_argument("--dur", type=float, default=20)
    a = ap.parse_args()
    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    for item in a.items.split(","):
        if item == "tts":
            audio, _ = librosa.load(OUT / "tts_原聲.wav", sr=SR)
            name = "說話TTS"
        else:
            v, _ = librosa.load(mc_sim.ROOT / "output" / "separated" / item / "vocals.wav", sr=SR)
            s0, s1 = best_window(v, a.dur)
            audio = v[s0:s1]
            name = f"{item}_人聲_{s0 / SR:.0f}s起"
        print("==", name, flush=True)
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        for k, y in versions(audio, labels, W, game).items():
            sf.write(d / f"{k}.wav", loud(y), SR)
        # A/B 串接：原聲 → 現有佈局最佳 → 新佈局
        vs = {p.stem: librosa.load(p, sr=SR)[0] for p in sorted(d.glob("[1-4]_*.wav"))}
        gap = np.zeros(int(0.7 * SR), np.float32)
        seq = []
        for k in sorted(vs):
            seq += [vs[k], gap]
        sf.write(d / "串接_1到4.wav", np.concatenate(seq), SR)


if __name__ == "__main__":
    main()
