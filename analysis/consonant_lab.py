"""子音層實驗：A（對聲音本身 NMF）為底，只在子音幀加上 hat/snare 噪音層。

子音幀：有能量，且高頻（>2 kHz）占比高，或沒有音高但有一定高頻。
子音層目標：該幀 1.5 kHz 以上的頻譜；字典只有 hat、snare × 25 音高（中心 1.9–8.3 kHz、28–119 ms）。
母音幀子音層一個音都不放，避免「A 上面疊噪音」。
"""
import argparse

import librosa
import numpy as np
import soundfile as sf

import ceiling
import lyrics_lab as ll
import mc_sim
import vocal_opt as vo
import vowel_lab as vl
from mc_sim import SR, Samples

NOISE = ("hat", "snare")


def consonant_mask(audio, f0, T, lb_th=0.35, floor_db=-40):
    """子音幀：(a) 1.5 kHz 以下能量占比 < lb_th（擦音、送氣），或
    (b) 2 kHz 以上能量突增（爆音起頭）且低頻占比 < 0.6。
    不用 pYIN 的有無音高，因為它在女高音上常常失效。"""
    S = np.abs(librosa.stft(np.concatenate([audio, np.zeros(4096)]), n_fft=4096, hop_length=vl.HOP, center=False)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    E = S.sum(0) + 1e-12
    act = 10 * np.log10(E / E.max()) > floor_db
    lb = S[f < 1500].sum(0) / E
    hb = np.log(S[f > 2000].sum(0) + 1e-12)
    flux = np.maximum(0, np.diff(hb, prepend=hb[0]))
    burst = flux > max(np.percentile(flux[act], 95), 1.5) if act.any() else np.zeros_like(act)
    m = act & ((lb < lb_th) | (burst & (lb < 0.6)))
    return m[:T], S[:, :T], f


def versions(audio, labels, W, game, boosts=(1.0, 2.0)):
    n = len(audio)
    out = {"1_原聲": audio}
    GA = np.sqrt(ceiling.conv_nmf(ceiling.mel(np.concatenate([audio, np.zeros(4096)])), W, iters=150, l1=0.3))
    T = GA.shape[1]
    sA = 5.0 / max(np.percentile(GA[GA > GA.max() * 0.01], 99), 1e-9)
    out["2_A現行"] = ll.render_cmds(vo.alloc([GA * sA], T)[0], labels, game, n)

    f0 = vl.pitch_track(audio)
    mask, S, f = consonant_mask(audio, f0, T)
    print(f"  子音幀比例 {mask.mean():.1%}", flush=True)
    Vc = vl.MELFB @ (S * (f > 1500)[:, None])
    Vc[:, ~mask] = 0
    idx = [k for k, (inst, _) in enumerate(labels) if inst in NOISE]
    Gc_sub = np.sqrt(ceiling.conv_nmf(Vc, np.ascontiguousarray(W[:, :, idx]), iters=150, l1=0.3))
    Gc = np.zeros_like(GA)
    Gc[idx, :Gc_sub.shape[1]] = Gc_sub[:, :T]
    Gc[:, ~mask] = 0  # 母音幀不放噪音
    for b in boosts:
        qc, qa = vo.alloc([Gc * sA * b, GA * sA], T)
        out[f"3_A+子音層x{b:g}"] = ll.render_cmds(qc + qa, labels, game, n)
    qc = vo.alloc([Gc * sA * boosts[-1]], T)[0]
    out[f"4_只有子音層x{boosts[-1]:g}(聽它補了什麼)"] = ll.render_cmds(qc, labels, game, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="tts,光年之外,夜曲")
    ap.add_argument("--dur", type=float, default=20)
    a = ap.parse_args()
    game = Samples("game")
    labels, W = ceiling.build_templates(game)
    root = ll.OUT.parent / "consonant"
    for item in a.items.split(","):
        if item == "tts":
            audio, _ = librosa.load(ll.OUT / "tts_原聲.wav", sr=SR)
            name = "說話TTS"
        else:
            v, _ = librosa.load(mc_sim.ROOT / "output" / "separated" / item / "vocals.wav", sr=SR)
            s0, s1 = ll.best_window(v, a.dur)
            audio = v[s0:s1]
            name = f"{item}_人聲_{s0 / SR:.0f}s起"
        print("==", name, flush=True)
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        vs = versions(audio, labels, W, game)
        for k, y in vs.items():
            sf.write(d / f"{k}.wav", ll.loud(y), SR)
        gap = np.zeros(int(0.7 * SR), np.float32)
        seq = []
        for k in ("1_原聲", "2_A現行", "3_A+子音層x1", "3_A+子音層x2"):
            seq += [ll.loud(vs[k]), gap]
        sf.write(d / "串接_原聲_A_子音x1_子音x2.wav", np.concatenate(seq), SR)


if __name__ == "__main__":
    main()
