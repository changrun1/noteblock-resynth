"""遊戲內播放模擬：依每個音符盒的實際位置、鏡頭路徑、距離衰減與聲道上限渲染成音訊，並和原曲比較。"""
import heapq
from collections import defaultdict

import librosa
import numpy as np

from .config import CHANNELS, HOP, MAX_DIST, SR, TICK
from .layout import CAM_DX, CAM_Y


def render(placements, samples, cam_dx=CAM_DX, cam_y=CAM_Y):
    """回傳 (未正規化的音訊, 統計)。振幅 = 遊戲音量 100% 時的值（加總常遠超過 1，播放時要調低音量）。"""
    n_ticks = max(p["tick"] for p in placements) + 1
    out = np.zeros(int(n_ticks * TICK * SR) + 3 * SR)
    active, st = [], defaultdict(int)
    for p in sorted(placements, key=lambda q: q["tick"]):
        t = p["tick"]
        d = np.sqrt((p["x"] + 0.5 - (1.5 * t + cam_dx)) ** 2 + (p["y"] + 0.5 - cam_y) ** 2 + (p["z"]) ** 2)
        gain = max(0.0, 1 - d / MAX_DIST)
        y = samples.get(p["instrument"], p["note"])
        start = int(round(t * TICK * SR))
        while active and active[0] <= start:
            heapq.heappop(active)
        if len(active) >= CHANNELS:
            st["dropped_channels"] += 1
            continue
        heapq.heappush(active, start + len(y))
        out[start:start + len(y)] += gain * y
        st["played"] += 1
    return out.astype(np.float32), dict(st)


def _mel(y):
    return librosa.feature.melspectrogram(y=y, sr=SR, n_fft=4096, hop_length=HOP, n_mels=128,
                                          fmin=30, fmax=11025, power=1)


def compare(ref, syn):
    """和原曲比較（響度先對齊）。只適合拿來比較不同音符盒版本，不能取代耳朵。
    log_mel_dist_dB 越低越好；mel_cosine（音色）、chroma_cosine（和聲/旋律）、envelope_corr（強弱）越高越好。"""
    n = min(len(ref), len(syn))
    ref, syn = ref[:n], syn[:n]
    R, S = _mel(ref), _mel(syn)
    S = S * (np.sqrt((R ** 2).sum()) / max(np.sqrt((S ** 2).sum()), 1e-12))
    active = R.sum(0) > R.sum(0).max() * 1e-3
    floor = R.max() * 1e-4
    lr, ls = 20 * np.log10(np.maximum(R, floor)), 20 * np.log10(np.maximum(S, floor))
    lsd = np.sqrt(((lr - ls) ** 2).mean(0))[active].mean()

    def cos(A, B):
        num = (A * B).sum(0)
        den = np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-12
        return (num / den)[active].mean()

    Cr = librosa.feature.chroma_stft(S=np.abs(librosa.stft(ref, n_fft=4096, hop_length=HOP)) ** 2, sr=SR)
    Cs = librosa.feature.chroma_stft(S=np.abs(librosa.stft(syn, n_fft=4096, hop_length=HOP)) ** 2, sr=SR)
    m = min(Cr.shape[1], Cs.shape[1], R.shape[1])
    active = active[:m]
    er = 20 * np.log10(np.maximum(R.sum(0), floor))[:m]
    es = 20 * np.log10(np.maximum(S.sum(0), floor))[:m]
    return {
        "log_mel_dist_dB": round(float(lsd), 2),
        "mel_cosine": round(float(cos(R[:, :m], S[:, :m])), 3),
        "chroma_cosine": round(float(cos(Cr[:, :m], Cs[:, :m])), 3),
        "envelope_corr": round(float(np.corrcoef(er[active], es[active])[0, 1]), 3),
    }


def loudness_normalize(y, rms=0.1):
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * rms
    return np.clip(y, -0.99, 0.99).astype(np.float32)


MIX_PERIOD = 0.02   # OpenAL Soft 混音週期：聲音只會在這個網格上開始（真客戶端錄音量到的間隔都是 40/60/80 ms）
BATCH = 0.0036      # 一個 tick 的 stop+play 指令送完要多久；跨過混音邊界時，後半批晚一個週期才響（實測約 18% 的 tick）


def client_timing(T, rng):
    """真客戶端的觸發時序。回傳 (每 tick 開始時間 [秒], 後半批比例)；長度 T+1，最後一格是結尾的 stopsound。
    封包在下一個畫面幀處理（0–1/60 秒），再對齊到混音網格。"""
    arrive = np.arange(T + 1) * 0.05 + rng.uniform(0, 1 / 60, T + 1) + rng.uniform(0, MIX_PERIOD)
    grid = np.ceil(arrive / MIX_PERIOD) * MIX_PERIOD
    split = np.clip((arrive + BATCH - grid) / BATCH, 0, 1)
    return grid, split
