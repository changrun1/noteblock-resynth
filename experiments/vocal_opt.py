"""人聲清晰度優化實驗。

A  現行：整首混音做 NMF
B  分軌 NMF：人聲軌、伴奏軌各做 NMF，人聲加權並優先佔每 tick 名額
C* 混合：人聲用 pYIN 抓旋律 → 單一樂器演奏（長音重複觸發），伴奏軌 NMF 填剩下名額

評估（都經過遊戲模擬：遊戲音色、紅石 14/15 上限、跟飛距離衰減）：
- mix_*：與原曲混音比
- vocal_chroma：與人聲軌在「有唱歌的幀」上的 chroma 相似度（旋律線是否浮出）
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import ceiling
import mc_sim
from mc_sim import SR, Samples, compare

ceiling.POWER = 2
HOP = ceiling.HOP
CAP = (mc_sim.EVEN_MAX, mc_sim.ODD_MAX)
# 各樂器 note 0 對應的 MIDI 音高（F#）
BASE_MIDI = {"harp2": 54, "bit": 54, "banjo": 54, "pling": 54, "iron_xylophone": 54, "guitar": 42,
             "flute": 66, "bell": 78, "icechime": 78, "xylobone": 78, "cow_bell": 66, "bassattack": 30,
             "didgeridoo": 30}


def nmf_gain(audio, W, iters, l1):
    V = ceiling.mel(np.concatenate([audio, np.zeros(4096)]))
    return np.sqrt(ceiling.conv_nmf(V, W, iters=iters, l1=l1))


def scale_to_hits(G, pct=99):
    thr = G.max() * 0.01
    return G * (5.0 / max(np.percentile(G[G > thr], pct), 1e-9))


def alloc(want_list, T, voice_len=None, max_voices=None):
    """依序（優先權高的先）把每 tick 名額分給各來源的連續需求，回傳整數 hits 矩陣列表。
    voice_len（每個音持續幾 tick）+ max_voices：同時發聲上限（遊戲 247 個聲道，滿了新聲音直接不播）。"""
    outs = [np.zeros_like(w) for w in want_list]
    release = np.zeros(T + 400, int)
    active = 0
    for t in range(T):
        active -= release[t]
        left = CAP[t % 2]
        if max_voices is not None:
            left = min(left, max_voices - active)
        for w, q in zip(want_list, outs):
            col = np.minimum(w[:, t], 5)
            while left > 0:
                k = np.argmax(col - q[:, t])
                if col[k] - q[k, t] < 0.5:
                    break
                q[k, t] += 1
                left -= 1
                if voice_len is not None:
                    active += 1
                    release[t + voice_len[k]] += 1
    return outs


def melody(vocals, T):
    f0, voiced, prob = librosa.pyin(vocals, fmin=80, fmax=1100, sr=SR, frame_length=4096,
                                    hop_length=HOP, center=False)
    midi = np.where(voiced & (prob > 0.3), np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))), np.nan)
    # 3 幀中值平滑，去掉單幀跳動
    m = midi.copy()
    for i in range(1, len(m) - 1):
        w = midi[i - 1:i + 2]
        if np.isfinite(w).sum() >= 2:
            m[i] = np.nanmedian(w)
    rms = librosa.feature.rms(y=vocals, frame_length=4096, hop_length=HOP, center=False)[0]
    n = min(T, len(m), len(rms))
    return m[:n], rms[:n]


def lead_matrix(midi, rms, labels, inst, retrig=4, max_hits=3):
    """把旋律轉成 hits：換音時觸發，同一個音持續時每 retrig tick 再觸發一次；次數依人聲響度。"""
    idx = {lab: k for k, lab in enumerate(labels)}
    Q = np.zeros((len(labels), len(midi)))
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    ref = np.percentile(db[np.isfinite(midi)], 90) if np.isfinite(midi).any() else 0
    last, since = None, 0
    for t, p in enumerate(midi):
        if not np.isfinite(p):
            last = None
            continue
        n = int(p) - BASE_MIDI[inst]
        while n < 0:
            n += 12
        while n > 24:
            n -= 12
        since += 1
        if n != last or since >= retrig:
            hits = int(np.clip(np.round(max_hits + (db[t] - ref) / 6), 1, max_hits))
            Q[idx[(inst, n)], t] = hits
            last, since = n, 0
    return Q


def to_commands(Q, labels):
    cmds = []
    for t in range(Q.shape[1]):
        for k in np.nonzero(Q[:, t])[0]:
            inst, note = labels[k]
            cmds += [{"tick": int(t), "instrument": inst, "note": int(note)}] * int(Q[k, t])
    return cmds


def evaluate(cmds, game, mix, vocals, voiced_mask):
    y, st = mc_sim.render(cmds, game, redstone=True, channels=True, listener="follow")
    y = y[:len(mix)]
    m = compare(mix, y)
    Cv = librosa.feature.chroma_stft(S=np.abs(librosa.stft(vocals, n_fft=4096, hop_length=HOP)) ** 2, sr=SR)
    Cy = librosa.feature.chroma_stft(S=np.abs(librosa.stft(y, n_fft=4096, hop_length=HOP)) ** 2, sr=SR)
    n = min(Cv.shape[1], Cy.shape[1], len(voiced_mask))
    vm = voiced_mask[:n]
    cos = (Cv[:, :n] * Cy[:, :n]).sum(0) / (np.linalg.norm(Cv[:, :n], axis=0) * np.linalg.norm(Cy[:, :n], axis=0) + 1e-12)
    return y, {"mix_chroma": m["chroma_cosine"], "mix_mel": m["mel_cosine"], "mix_env": m["envelope_corr"],
               "vocal_chroma": round(float(cos[vm].mean()), 3), "hits": len(cmds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--start", type=float, default=60)
    ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--l1", type=float, default=0.3)
    a = ap.parse_args()

    sep = mc_sim.ROOT / "output" / "separated" / a.song
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    s0, s1 = int(a.start * SR), int((a.start + a.dur) * SR)
    v, b = v[s0:s1], b[s0:s1]
    mix = v + b
    out_dir = mc_sim.ROOT / "output" / "analysis" / a.song / "vocal"
    out_dir.mkdir(parents=True, exist_ok=True)

    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    print("NMF mix / vocals / bg ...", flush=True)
    cache = out_dir / f"G_cache_{a.start:g}_{a.dur:g}.npz"
    if cache.exists():
        z = np.load(cache)
        Gm, Gv, Gb = z["Gm"], z["Gv"], z["Gb"]
    else:
        Gm = scale_to_hits(nmf_gain(mix, W, a.iters, a.l1))
        Gv = nmf_gain(v, W, a.iters, a.l1)
        Gb = nmf_gain(b, W, a.iters, a.l1)
        np.savez(cache, Gm=Gm, Gv=Gv, Gb=Gb)
    T = Gm.shape[1]
    # 人聲/伴奏用同一個尺度（以混音的尺度為準），才保有原本的相對音量
    sc = 5.0 / max(np.percentile(np.sqrt(Gv ** 2 + Gb ** 2)[(Gv + Gb) > (Gv + Gb).max() * 0.01], 99), 1e-9)
    Gv, Gb = Gv * sc, Gb * sc

    midi, rms = melody(v, T)
    voiced = np.isfinite(midi)
    print(f"voiced frames {voiced.mean():.2f}", flush=True)

    def lead(inst, hits, retrig):
        L = lead_matrix(midi, rms, labels, inst, retrig=retrig, max_hits=hits)
        return np.pad(L, ((0, 0), (0, max(0, T - L.shape[1]))))[:, :T]

    variants = {"A_現行混音NMF": alloc([Gm], T)[0]}
    qv, qb = alloc([Gv, Gb], T)
    variants["B_分軌NMF_人聲優先"] = qv + qb
    for inst in ("harp2", "flute"):
        for bg in (0.5, 0.35):
            ql, qb = alloc([lead(inst, 5, 2), Gb * bg], T)
            variants[f"C_旋律{inst}(5,每2tick)_伴奏x{bg:g}"] = ql + qb
    ql, ql2, qb = alloc([lead("harp2", 4, 2), lead("flute", 3, 2), Gb * 0.5], T)
    variants["C_旋律harp2+flute疊_伴奏x0.5"] = ql + ql2 + qb
    ql, qv, qb = alloc([lead("harp2", 4, 2), Gv, Gb * 0.7], T)
    variants["E_旋律harp2+人聲NMF+伴奏x0.7"] = ql + qv + qb

    sf.write(out_dir / "original.wav", mix / np.abs(mix).max() * 0.9, SR)
    rep = {}
    for name, Q in variants.items():
        y, m = evaluate(to_commands(Q, labels), game, mix, v, voiced)
        rep[name] = m
        sf.write(out_dir / f"{name.split('_')[0]}_{name.split('_', 1)[1].replace('+', '_')}.wav", y / max(np.abs(y).max(), 1e-9) * 0.9, SR)
        print(name, m, flush=True)
    json.dump(rep, open(out_dir / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # 基準：原曲本身跟人聲軌的 vocal_chroma（上限參考）
    Cv = librosa.feature.chroma_stft(S=np.abs(librosa.stft(v, n_fft=4096, hop_length=HOP)) ** 2, sr=SR)
    Cm = librosa.feature.chroma_stft(S=np.abs(librosa.stft(mix, n_fft=4096, hop_length=HOP)) ** 2, sr=SR)
    k = min(Cv.shape[1], len(voiced))
    cos = (Cv[:, :k] * Cm[:, :k]).sum(0) / (np.linalg.norm(Cv[:, :k], axis=0) * np.linalg.norm(Cm[:, :k], axis=0) + 1e-12)
    print("reference: original mix vs vocal stem vocal_chroma =", round(float(cos[voiced[:k]].mean()), 3))


if __name__ == "__main__":
    main()
