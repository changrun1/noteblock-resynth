"""母音可行性研究：音符盒能不能做出「聽得出是哪個母音」的聲音？

1. 控制組：共振峰合成的 6 個華語母音 × 4 個基頻（男 130 / 220 / 女高音 440 / 高音 660 Hz）
2. 方法（都受遊戲限制：遊戲音色、整數次數 ≤5、每 tick 14/15 個名額）
   A 現行     ：對母音本身做稀疏卷積 NMF（追最大聲的分音）
   B 音高+包絡：harp 演奏基頻（pYIN）＋ 對「頻譜包絡」做 NMF（倒頻譜平滑，去掉諧波結構，只留共振峰形狀）
   C 只有包絡 ：只有包絡 NMF，沒有音高層（像悄悄話）
3. 客觀評分：MFCC 最近質心分類器（質心由原始合成母音的各基頻平均而來），看分不分得出是哪個母音
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import ceiling
import mc_sim
import vocal_opt as vo
from mc_sim import SR, Samples

ceiling.POWER = 2
HOP = ceiling.HOP
OUT = mc_sim.ROOT / "output" / "analysis" / "vowel"
# 女聲近似共振峰 (F1, F2, F3) Hz
VOWELS = {"a啊": (850, 1220, 2810), "i衣": (310, 2790, 3310), "u嗚": (370, 780, 2670),
          "o喔": (530, 920, 2700), "e鵝": (540, 1300, 2800), "y魚": (300, 2050, 2700)}
F0S = (130, 220, 440, 660)
DUR, GAP = 1.2, 0.4
MELFB = librosa.filters.mel(sr=SR, n_fft=4096, n_mels=128, fmin=30, fmax=11025)


def formant_vowel(f0, formants, dur=DUR):
    """加法合成：諧波振幅 = 聲門源斜率 × 共振峰響應；含 5 Hz 顫音。"""
    t = np.arange(int(dur * SR)) / SR
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5 * t)
    phase = 2 * np.pi * np.cumsum(f0 * vib) / SR
    bws = (90, 110, 170, 250)
    fs = list(formants) + [3800]
    y = np.zeros_like(t)
    for k in range(1, int(7500 / f0) + 1):
        f = k * f0
        h = 1.0
        for F, B in zip(fs, bws):
            h *= 1 / np.sqrt((1 - (f / F) ** 2) ** 2 + (f * B / F ** 2) ** 2)
        y += (k ** -1.2) * h * np.sin(k * phase)
    env = np.minimum(1, np.minimum(t / 0.05, (dur - t) / 0.08))
    y = y * env
    return (y / np.abs(y).max() * 0.5).astype(np.float32)


def build_sequence():
    segs, marks = [], []
    pos = 0
    for f0 in F0S:
        for name, fm in VOWELS.items():
            y = formant_vowel(f0, fm)
            segs += [y, np.zeros(int(GAP * SR), np.float32)]
            marks.append((name, f0, pos, pos + len(y)))
            pos += len(y) + int(GAP * SR)
    return np.concatenate(segs), marks


def envelope_power(audio, f0_track=None):
    """每幀倒頻譜平滑：保留比諧波間距更寬的結構（共振峰），去掉諧波梳狀結構。能量與原幀相同。"""
    S = np.abs(librosa.stft(np.concatenate([audio, np.zeros(4096)]), n_fft=4096, hop_length=HOP, center=False)) ** 2
    logS = np.log(S + 1e-10)
    cep = np.fft.irfft(logS, axis=0)
    E = np.zeros_like(S)
    for t in range(S.shape[1]):
        f0 = f0_track[t] if f0_track is not None and t < len(f0_track) and np.isfinite(f0_track[t]) else 200.0
        L = int(np.clip(0.7 * SR / f0, 25, 150))
        c = cep[:, t].copy()
        c[L:-L] = 0
        e = np.exp(np.fft.rfft(c).real)[:S.shape[0]]
        E[:, t] = e * (S[:, t].sum() / max(e.sum(), 1e-12))
    return MELFB @ E


def pitch_track(audio):
    f0, voiced, prob = librosa.pyin(audio, fmin=80, fmax=1100, sr=SR, frame_length=4096, hop_length=HOP, center=False)
    return np.where(voiced & (prob > 0.3), f0, np.nan)


MEL_F = librosa.mel_frequencies(n_mels=128, fmin=30, fmax=11025)


def band_weight(kind, V):
    if kind == "preemph":   # 500 Hz 以上每八度 +6 dB（功率域 ×4）
        return np.maximum(1.0, (MEL_F / 500.0) ** 2)
    if kind == "whiten":    # 以整段平均頻譜的倒數加權（平滑），讓每個頻帶同等重要
        lt = V.mean(1)
        lt = np.convolve(lt, np.ones(9) / 9, mode="same")
        w = 1 / np.maximum(lt, lt.max() * 1e-4)
        return w / w.min()
    return np.ones(len(MEL_F))


def distance_quantize(G, cap=(14, 15), max_stack=1, step=0.05, floor=0.08):
    """每 tick 最多 cap 個音符盒；每個音符盒的音量靠距離連續可調（gain = 1 - d/48，最小 floor）。
    一個音最多疊 max_stack 個方塊（每個 ≤1），依振幅大小分配名額。"""
    A = G / max(np.percentile(G[G > G.max() * 0.01], 99), 1e-9) * max_stack
    out = np.zeros_like(A)
    for t in range(A.shape[1]):
        a = np.minimum(A[:, t], max_stack)
        left = cap[t % 2]
        for k in np.argsort(-a):
            if left <= 0 or a[k] < floor:
                break
            need = int(np.ceil(a[k] - 1e-9))
            use = min(need, left)
            amp = min(a[k], use)
            out[k, t] = np.round(amp / step) * step
            left -= use
    return out


def solve(audio, method, labels, W, game, l1=0.3):
    T = (len(audio)) // HOP + 1
    f0 = pitch_track(audio)
    midi = np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)))
    midi = np.where(np.isfinite(f0), midi, np.nan)
    rms = librosa.feature.rms(y=audio, frame_length=4096, hop_length=HOP, center=False)[0]
    if method in ("A", "Adist1"):
        V = ceiling.mel(np.concatenate([audio, np.zeros(4096)]))
    else:
        V = envelope_power(audio, f0)
    wk = {"D": "preemph", "E": "whiten", "Efree": "whiten", "E40": "whiten",
          "Edist1": "whiten", "Edist3": "whiten", "Adist1": None}.get(method)
    w = band_weight(wk, V)
    G = np.sqrt(ceiling.conv_nmf(V * w[:, None], W * w[None, :, None], iters=150, l1=l1))
    if method.startswith(("Edist", "Adist")):  # 距離調音量、每 tick 仍 ≤14/15 個方塊
        Gq = distance_quantize(G, max_stack=int(method[-1]))
        y, _ = ceiling.render_H(Gq, labels, game, len(audio))
        return np.asarray(y, np.float32), int(np.ceil(Gq).sum())
    if method == "Efree":  # 上限：連續音量、不限數量
        y, _ = ceiling.render_H(G, labels, game, len(audio))
        return np.asarray(y, np.float32), int((G > G.max() * 0.01).sum())
    G = vo.scale_to_hits(G)
    T = G.shape[1]
    if method == "E40":  # 假設佈局改成每 tick 40 個名額
        old = vo.CAP
        vo.CAP = (40, 40)
    if method in ("B", "D", "E", "E40"):
        L = vo.lead_matrix(midi[:T], rms[:T], labels, "harp2", retrig=2, max_hits=3)
        L = np.pad(L, ((0, 0), (0, max(0, T - L.shape[1]))))[:, :T]
        ql, qg = vo.alloc([L, G], T)
        Q = ql + qg
    else:
        Q = vo.alloc([G], T)[0]
    if method == "E40":
        vo.CAP = old
    cmds = vo.to_commands(Q, labels)
    y, _ = mc_sim.render(cmds, game, redstone=(method != "E40"), channels=True, listener="follow") if cmds else (np.zeros(len(audio)), {})
    y = np.asarray(y[:len(audio)], np.float32)
    if len(y) < len(audio):
        y = np.pad(y, (0, len(audio) - len(y)))
    return y, len(cmds)


def mfcc_feat(y):
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=14, n_fft=2048, hop_length=512, fmax=5000)
    return M[1:].mean(1)


def classify(y, marks, centroids, mu, sd):
    res = []
    for name, f0, s, e in marks:
        seg = y[s + int(0.2 * SR): e - int(0.2 * SR)]
        f = (mfcc_feat(seg) - mu) / sd
        d = {k: np.linalg.norm(f - c) for k, c in centroids.items()}
        res.append((name, f0, min(d, key=d.get)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="A,B,C,D,E")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ref, marks = build_sequence()
    sf.write(OUT / "0_原始合成母音.wav", ref, SR)

    feats = {}
    for name, f0, s, e in marks:
        feats.setdefault(name, []).append(mfcc_feat(ref[s + int(0.2 * SR): e - int(0.2 * SR)]))
    allf = np.array([f for v in feats.values() for f in v])
    mu, sd = allf.mean(0), allf.std(0) + 1e-9
    centroids = {k: ((np.array(v) - mu) / sd).mean(0) for k, v in feats.items()}

    def acc(res):
        by = {f0: np.mean([p == n for n, f, p in res if f == f0]) for f0 in F0S}
        return round(float(np.mean([p == n for n, f, p in res])), 3), {f: round(float(v), 2) for f, v in by.items()}

    # 上限參考：原始母音（只留 5 kHz 以下）用留一基頻法分類
    loo = []
    for name, f0, s, e in marks:
        others = {k: ((np.array([ff for (ff, (nn, f00, _, _)) in zip(feats[k], [m for m in marks if m[0] == k]) if f00 != f0]) - mu) / sd).mean(0)
                  for k in feats}
        fz = (mfcc_feat(ref[s + int(0.2 * SR): e - int(0.2 * SR)]) - mu) / sd
        d = {k: np.linalg.norm(fz - c) for k, c in others.items()}
        loo.append((name, f0, min(d, key=d.get)))
    report = {"chance": round(1 / len(VOWELS), 3), "reference_leave_one_f0_out": acc(loo)}
    print("reference", report["reference_leave_one_f0_out"], flush=True)

    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    for m in a.methods.split(","):
        y, hits = solve(ref, m, labels, W, game)
        sf.write(OUT / f"{m}_音符盒.wav", y / max(np.abs(y).max(), 1e-9) * 0.9, SR)
        res = classify(y, marks, centroids, mu, sd)
        # 自洽分類：只用音符盒渲染本身，留一基頻交叉驗證（耳朵會適應整體音色，這個比較公平）
        rf = {mk: mfcc_feat(y[mk[2] + int(0.2 * SR): mk[3] - int(0.2 * SR)]) for mk in marks}
        arr = np.array(list(rf.values())); mu2, sd2 = arr.mean(0), arr.std(0) + 1e-9
        self_res = []
        for mk in marks:
            cents = {k: np.mean([(rf[o] - mu2) / sd2 for o in marks if o[0] == k and o[1] != mk[1]], axis=0) for k in VOWELS}
            fz = (rf[mk] - mu2) / sd2
            self_res.append((mk[0], mk[1], min(cents, key=lambda k: np.linalg.norm(fz - cents[k]))))
        report[m] = {"accuracy": acc(res), "self_consistent": acc(self_res), "hits": hits,
                     "confusions": [f"{n}@{f}->{p}" for n, f, p in res if p != n]}
        print(m, "vs原音色", report[m]["accuracy"], " 自洽", report[m]["self_consistent"], flush=True)
    json.dump(report, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump([{"vowel": n, "f0": f, "start_s": round(s / SR, 2)} for n, f, s, e in marks],
              open(OUT / "順序.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
