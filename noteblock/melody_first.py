"""主旋律優先的音樂重建：主旋律 > 歌詞 > 伴奏，三者共用同一個音符配置（純紅石大廳、尾音自然響完）。

    人聲 stem → pYIN（置中窗）→ 維特比半音旋律線 → 把人聲「對齊到音符盒的半音格」再合成（保留共振峰與子音）
    伴奏 stem → 依人聲讓位（sidechain：中頻退、低音與鼓點留）→ 混成目標
    → 可微分渲染（真實波形、自然尾音、客戶端抖動）最小化 加權聽覺誤差 + 旋律顯著度門檻 + 起音密度
    → 選音（聲道上限 / 大廳格子）→ 固定選音後再微調音量 → 放進大廳的真實格子

為什麼要把人聲對齊半音格：音符盒只有 12 平均律。原聲的滑音、抖音和整體調音偏差會讓求解器同時點亮相鄰兩個半音，
聽起來就是拍頻與不協和；先把目標改成「同一個旋律、落在格子上」，有限的聲道就只會用在旋律音上。
"""
import librosa
import numpy as np
import torch

from . import perceptual as pc
from .config import CHANNELS, GAME_INSTRUMENTS
from .hall import Hall
from .openal import note_waves

FS, HOP = 24000, 1200          # 1 tick = 1200 樣本
VOICES = CHANNELS - 5
LABELS = [(i, n) for i in GAME_INSTRUMENTS for n in range(25)]


# ------------------------------------------------------------ 旋律線

def track(vocals, hop=240, switch=5.0, shortest=7):
    """人聲 → 每 10 ms 的 (原始 f0, 半音旋律線或 nan, 調音偏差)。所有時間座標 = 第 i 幀的中心在 i·hop。"""
    f0, vd, pr = librosa.pyin(vocals, fmin=120, fmax=1100, sr=FS, frame_length=2048, hop_length=hop, center=True,
                              resolution=0.1, max_transition_rate=60, switch_prob=0.02)
    m = 69 + 12 * np.log2(np.where(vd, f0, np.nan) / 440)
    rms = librosa.feature.rms(y=vocals, frame_length=1024, hop_length=hop, center=True)[0][:len(m)]
    m[rms < 0.15 * np.percentile(rms, 95)] = np.nan
    ok = np.isfinite(m)
    ph = np.exp(2j * np.pi * m[ok])
    tune = float(np.angle((ph * rms[ok]).sum()) / (2 * np.pi))
    # 維特比：狀態 = 半音；一個音至少要撐過 switch 幀的代價才換，抖音與滑音不會讓旋律線跳動
    S = np.arange(45, 90)
    # 調性先驗：找最能涵蓋人聲的大調音階，音階外的半音稍貴（滑音不會被記成經過音；真的唱很久的變化音仍會保留）
    hist = np.bincount(np.round(m[ok] - tune).astype(int) % 12, weights=rms[ok], minlength=12)
    key = int(np.argmax([hist[[(r + d) % 12 for d in (0, 2, 4, 5, 7, 9, 11)]].sum() for r in range(12)]))
    outside = ~np.isin((S - key) % 12, (0, 2, 4, 5, 7, 9, 11))
    cost = np.where(ok[:, None], np.minimum(np.abs(np.nan_to_num(m)[:, None] - tune - S[None]), 2.0), 0.0)
    cost = np.maximum(cost - 0.25, 0) + 0.45 * outside[None] * ok[:, None]
    D, back = cost[0].copy(), np.zeros(cost.shape, int)
    for i in range(1, len(cost)):
        j = int(np.argmin(D))
        sw = switch * (1.0 if ok[i] else 0.2)
        jump = D[j] + sw
        back[i] = np.where(D <= jump, np.arange(len(S)), j)
        D = np.minimum(D, jump) + cost[i]
    s = np.zeros(len(cost), int)
    s[-1] = int(np.argmin(D))
    for i in range(len(cost) - 1, 0, -1):
        s[i - 1] = back[i][s[i]]
    line = np.where(ok, S[s], np.nan)
    # 補上 < 60 ms 的空洞（子音）；太短的音併進音高最近的相鄰音，孤立的碎片去掉
    def runs():
        cut = [0] + [i for i in range(1, len(line)) if not (line[i] == line[i - 1] or (np.isnan(line[i]) and np.isnan(line[i - 1])))] + [len(line)]
        return list(zip(cut, cut[1:]))
    for a, b in runs():
        if np.isnan(line[a]) and 0 < a and b < len(line) and b - a <= 6:
            line[a:b] = line[a - 1]
    while True:
        short = [(b - a, a, b) for a, b in runs() if np.isfinite(line[a]) and b - a < shortest]
        if not short:
            break
        _, a, b = min(short)
        near = [line[q] for q in (a - 1, b) if 0 <= q < len(line) and np.isfinite(line[q])]
        line[a:b] = min(near, key=lambda z: abs(z - line[a])) if near else np.nan
    return m, line, tune, rms


def to_grid(vocals, m, line, tune, hop=240, n_h=48):
    """人聲的諧波搬到半音旋律線上（振幅沿用原聲各諧波，所以母音不變）；無聲段與高頻氣音照原樣保留。"""
    N, n = 1024, len(vocals)
    x = np.pad(vocals, (N // 2, N))
    F = len(m)
    mm = np.where(np.isfinite(m), m, line)                 # 補洞的幀沒有原始 f0，用旋律線
    voiced = np.isfinite(line) & np.isfinite(mm)
    f = 440 * 2 ** ((np.nan_to_num(mm, nan=69) - 69) / 12)
    g = 440 * 2 ** ((np.nan_to_num(line, nan=0) - 69) / 12)
    w = np.hanning(N)
    A = np.zeros((F, n_h))
    tt = (np.arange(N) - N // 2) / FS
    for i in np.nonzero(voiced)[0]:
        h = np.arange(1, n_h + 1)
        h = h[h * f[i] < 0.45 * FS]
        seg = x[i * hop:i * hop + N] * w
        A[i, :len(h)] = 2 * np.abs(np.exp(-2j * np.pi * np.outer(h * f[i], tt)) @ seg) / w.sum()
    # 半音線在換音處用 20 ms 平滑（避免喀聲），音高本身維持階梯
    last = 440.0
    for i in range(F):
        last = g[i] = g[i] if voiced[i] else last
    t = np.arange(n) / hop
    gi = np.interp(t, np.arange(F), g)
    ph = 2 * np.pi * np.cumsum(gi) / FS
    y = np.zeros(n)
    for h in range(n_h):
        if A[:, h].any():
            a = np.interp(t, np.arange(F), A[:, h]) * (gi * (h + 1) < 0.47 * FS)
            y += a * np.cos((h + 1) * ph)
    gate = np.interp(t, np.arange(F), np.convolve(voiced.astype(float), np.ones(3) / 3, "same"))
    import scipy.signal as ss
    hp = ss.sosfiltfilt(ss.butter(4, 5000, "highpass", fs=FS, output="sos"), vocals)
    return (y + vocals * (1 - gate) + 0.7 * hp * gate).astype(np.float32)


def duck(bg, voc, line, hop=240, low=-3.0, mid=-11.0, high=-7.0, rest=-3.0):
    """伴奏讓位：唱歌時中頻退到 mid dB、低音只退 low dB、鈸類退 high dB；沒唱的空檔回到 rest dB。"""
    n_fft, h = 2048, hop
    B = librosa.stft(bg, n_fft=n_fft, hop_length=h)
    F = B.shape[1]
    sing = np.zeros(F)
    k = min(F, len(line))
    sing[:k] = np.isfinite(line[:k])
    sing = np.clip(np.convolve(sing, np.hanning(41) / 12, "same"), 0, 1)
    fr = np.arange(B.shape[0]) * FS / n_fft
    oct_ = np.log2(np.maximum(fr, 1))
    s = np.interp(oct_, np.log2([20, 140, 260, 3500, 6500, 12000]), [low, low, mid, mid, high, high])
    dB = rest * (1 - sing)[None] + s[:, None] * sing[None]
    return librosa.istft(B * 10 ** (dB / 20), hop_length=h, length=len(bg)).astype(np.float32)


# ------------------------------------------------------------ 聽覺模型（24 kHz）

class Loud:
    def __init__(self, n_fft, hop, bank):
        self.n_fft, self.hop, self.win = n_fft, hop, torch.hann_window(n_fft)
        self.fc, W = bank(np.fft.rfftfreq(n_fft, 1 / FS))
        W = W * 2 / (n_fft * float((self.win ** 2).sum())) * 10 ** (pc.LEVEL_DB / 10)
        self.W = torch.tensor(W, dtype=torch.float32)
        self.etq = torch.tensor(10 ** (np.minimum(pc._threshold_db(self.fc), 90) / 10), dtype=torch.float32)[:, None]

    def __call__(self, x):
        X = torch.stft(x, self.n_fft, self.hop, window=self.win, center=True, pad_mode="constant", return_complex=True)
        E = self.W @ (X.real ** 2 + X.imag ** 2)
        return self.etq ** 0.23 * ((0.5 + 0.5 * E / self.etq) ** 0.23 - 0.5 ** 0.23)


class Mod:
    """響度包絡的調變（4–128 Hz）：每 tick 重彈的 20 Hz 顆粒感在這裡被罰。"""

    def __init__(self, n_fft=256, hop=60, n_mod=128):
        self.env = Loud(n_fft, hop, lambda f: pc._roex_bank(f, step=1.0, fmin=150.0, fmax=11000.0))
        self.n_mod, self.win = n_mod, torch.hann_window(n_mod)
        f = np.fft.rfftfreq(n_mod, hop / FS)
        cf = 4.0 * 2.0 ** np.arange(6)
        W = np.maximum(1 - np.abs(np.log2(np.maximum(f, 1e-3)[None] / cf[:, None])), 0)
        self.W = torch.tensor(W * 4 / float(self.win.sum()) ** 2, dtype=torch.float32)

    def __call__(self, x):
        N = self.env(x)
        X = torch.stft(N - N.mean(1, keepdim=True), self.n_mod, 40, window=self.win, center=True, pad_mode="constant", return_complex=True)
        return torch.sqrt(self.W @ (X.real ** 2 + X.imag ** 2) + 1e-8).flatten(0, 1)


# ------------------------------------------------------------ 可微分渲染（自然尾音全部疊加）

LEAD = 480  # 目標與渲染都晚 20 ms，客戶端時序抖動才不會跑到負的時間


class Renderer:
    def __init__(self, waves, T, buckets=8):
        self.T, self.K = T, len(waves)
        self.n = LEAD + T * HOP + int(1.2 * FS)
        self.b = []
        for ks in np.array_split(np.argsort([len(w) for w in waves]), buckets):
            S = np.zeros((len(ks), max(len(waves[k]) for k in ks)), np.float32)
            for i, k in enumerate(ks):
                S[i, :len(waves[k])] = waves[k]
            self.b.append((ks, S))

    def forward(self, A, pos):
        x = np.zeros(self.n, np.float32)
        for ks, S in self.b:
            sub = A[ks].astype(np.float32)
            use, tt = np.nonzero(sub.any(1))[0], np.nonzero(sub.any(0))[0]
            if len(tt):
                for y, t in zip(sub[np.ix_(use, tt)].T @ S[use], tt):
                    m = min(len(y), self.n - pos[t])
                    x[pos[t]:pos[t] + m] += y[:m]
        return x

    def adjoint(self, gx, pos):
        G = np.zeros((self.K, self.T), np.float32)
        for ks, S in self.b:
            L = S.shape[1]
            pad = np.concatenate([gx, np.zeros(L + 1, np.float32)])
            G[ks] = S @ np.stack([pad[p:p + L] for p in pos]).T
        return G


def positions(T, rng):
    """真客戶端時序（畫面幀 + 20 ms 混音網格），去掉平均延遲。"""
    from .simulate import client_timing
    st, _ = client_timing(T, rng)
    st = st[:T] - np.mean(st - np.arange(T + 1) * 0.05)
    return np.maximum(np.round(st * FS).astype(int) + LEAD, 0)


# ------------------------------------------------------------ 目標函數

ON = ((0, 4.0), (12, 2.5), (19, 1.5), (24, 1.2), (28, 0.8), (31, 0.8))  # 旋律音與諧波（半音）→ 權重
LO, HI = 33, 104


class Hear:
    """歌詞引導：Whisper 編碼器聽到的特徵和「只有人聲的目標」差多少（本機模型；只在後段加入，權重遠小於旋律）。"""

    def __init__(self, ref, model="base"):
        import whisper
        self.net = whisper.load_model(model, device="cpu").float().eval().requires_grad_(False).encoder
        self.fb = whisper.audio.mel_filters("cpu", 80)
        self.win = torch.hann_window(600)          # 24 kHz 的 600 點 = 16 kHz 的 400 點：頻點間隔同為 40 Hz
        with torch.no_grad():
            h = self.feat(ref)
            self.mu = [z.mean(0) for z in h]
            self.h = [z - m for z, m in zip(h, self.mu)]
            self.w = h[0].new_tensor(np.interp(np.arange(len(h[0])) * 480, np.arange(0, len(ref), 480),
                                               [float(b.pow(2).mean().sqrt()) for b in ref.split(480)]))
            self.w = (self.w / self.w.max()).clamp(0.05, 1) ** 0.5

    def feat(self, x):
        x = x * 0.08 / (x.pow(2).mean().sqrt() + 1e-9)
        X = torch.stft(x, 600, 240, window=self.win, center=True, return_complex=True)[:201, :-1]
        M = (self.fb @ (X.real ** 2 + X.imag ** 2) * (400 / 600) ** 2).clamp(min=1e-10).log10()
        M = (torch.maximum(M, M.max().detach() - 8) + 4) / 4
        M = M[:, :M.shape[1] // 2 * 2][None]
        g, n = torch.nn.functional.gelu, self.net
        z = g(n.conv2(g(n.conv1(M)))).permute(0, 2, 1)
        z, out = z + n.positional_embedding[:z.shape[1]], []
        for i, b in enumerate(n.blocks):
            z = b(z)
            if i == len(n.blocks) // 2:
                out.append(z[0])
        return out + [n.ln_post(z)[0]]

    def __call__(self, x):
        c = [(torch.nn.functional.cosine_similarity(z - m, h, dim=1) * self.w).sum() / self.w.sum()
             for z, m, h in zip(self.feat(x), self.mu, self.h)]
        return 1 - sum(c) / len(c)


class Objective:
    """加權響度誤差（人聲佔優的時頻格較重）+ 旋律連續性 + 旋律相對競爭音的突出度。"""

    def __init__(self, voc, bg, line, n, w_voc=2.0, w_mel=1.0, margin=1.35, w_hear=0.0, share=(1.0, 0.8, 1.2, 0.7)):
        fit = lambda y: torch.from_numpy(np.pad(y, (LEAD, n))[:n].astype(np.float32))
        V, M = fit(voc), fit(voc + bg)
        s = 1 / float(M.pow(2).mean().sqrt())
        V, M = V * s, M * s
        semi = lambda f: pc._semitone_bank(f, LO, HI)
        roex = lambda f: pc._roex_bank(f, fmax=11000.0)
        self.models = [Loud(512, 240, roex), Loud(2048, 600, roex), Loud(4096, HOP, semi), Mod()]
        self.share = share
        self.w_hear, self.hear, self.hear_on = w_hear, Hear(V) if w_hear else None, False
        with torch.no_grad():
            self.N = [m(M) for m in self.models]
            NV = [m(V) for m in self.models[:3]]
        self.W = []
        for N, nv in zip(self.N, NV):
            self.W.append(1 + w_voc * (nv / (N + 0.05 * N.max() + 1e-12)).clamp(0, 1) ** 2)
        F = self.N[2].shape[1]
        mel = np.array([line[min(int(round((i * HOP - LEAD) / 240)), len(line) - 1)] if i * HOP >= LEAD else np.nan for i in range(F)])
        mel = np.where(np.arange(F) * HOP - LEAD < len(line) * 240, mel, np.nan)
        self.fr = np.nonzero(np.isfinite(mel))[0]
        p = mel[self.fr].astype(int) - LO
        B = HI - LO + 1
        on = np.zeros((B, F), np.float32)
        comp = np.zeros((B, F), np.float32)
        for i, q in zip(self.fr, p):
            for d, w in ON:
                if q + d < B:
                    on[q + d, i] = w
            for d in range(-14, 12):
                if d not in (-12, -1, 0, 1) and 0 <= q + d < B:
                    comp[q + d, i] = 1
        self.W[2] = self.W[2] + torch.from_numpy(on)
        self.comp = torch.from_numpy(comp)
        self.p, self.fi = torch.from_numpy(p), torch.from_numpy(self.fr)
        self.tm = self.N[2][self.p, self.fi]              # 目標裡旋律基頻的響度
        self.w_mel, self.margin = w_mel, margin
        self.norm = [max(float((N * w).sum()), 1e-12) for N, w in zip(self.N, self.W)] + [max(float(self.N[3].sum()), 1e-12)]

    def __call__(self, x, parts=False):
        L, out = 0.0, {}
        for i, (m, N, s) in enumerate(zip(self.models, self.N, self.share)):
            X = m(x)
            e = (X - N).abs()
            e = (e * self.W[i] if i < 3 else e).sum() / self.norm[i]
            out[("短窗", "長窗", "半音", "調變")[i]] = float(e.detach())
            L = L + s * e / sum(self.share)
            if i == 2:
                S = X
        if len(self.fr):
            on = S[self.p, self.fi]
            gap = torch.relu(0.9 * self.tm - on).sum() / self.tm.sum()                # 旋律不能斷
            c = (S * self.comp)[:, self.fi]
            off = (c.pow(8).sum(0) + 1e-9) ** (1 / 8)                                # 最強的競爭音
            clash = torch.relu(self.margin * off - on).sum() / self.tm.sum()          # 旋律要比競爭音突出
            extra = (torch.relu(S - self.N[2]) * self.comp).sum() / self.norm[2]      # 不准多出目標沒有的競爭音
            L = L + self.w_mel * (0.5 * gap + 0.35 * clash + 0.8 * extra)
            out |= {"旋律缺口": float(gap.detach()), "競爭": float(clash.detach()), "雜音高": float(extra.detach())}
        if self.hear is not None and self.hear_on:
            q = self.hear(x)
            L = L + self.w_hear * q
            out["歌詞"] = float(q.detach())
        return (L, out) if parts else L


def onset_price(mix, T, lo=0.6, hi=1.7):
    """每個 tick 的起音價格倍率：原曲真的有起音的 tick 便宜、沒有的貴 → 起音對齊節奏，不會每 tick 都重彈。"""
    e = librosa.onset.onset_strength(y=mix, sr=FS, hop_length=240, n_fft=1024)
    e = np.pad(e, (0, max(0, T * 5 + 5 - len(e))))
    v = np.array([e[max(t * 5 - 1, 0):t * 5 + 5].max() for t in range(T)])
    r = np.clip(v / (np.percentile(v, 85) + 1e-9), 0, 1)
    return hi - (hi - lo) * r


# ------------------------------------------------------------ 選音與限制

import numba  # noqa: E402

GREF = 0.68     # 一顆音符盒（最近那批格子）約能給的增益；更大聲就疊


@numba.njit(cache=True)
def _pack(kk, tt, nn, occ, cap, snare, sand, K, T, limit):
    Q = np.zeros((K, T), np.int64)
    V, U, Sd = np.zeros(T + occ.max() + 1, np.int64), np.zeros(T, np.int64), np.zeros(T, np.int64)
    for i in range(len(kk)):
        k, t = kk[i], tt[i]
        for _ in range(nn[i]):
            if U[t] >= cap[t] or (snare[k] and Sd[t] >= sand):
                break
            ok = True
            for s in range(t, t + occ[k]):
                if V[s] >= limit:
                    ok = False
                    break
            if not ok:
                break
            V[t:t + occ[k]] += 1
            U[t] += 1
            Sd[t] += snare[k]
            Q[k, t] += 1
    return Q


YAW = 270.0     # 聽者面向東（+x）：蛇行主線沿 x 來回，若面向兩側牆，整首歌會每 1 秒多從左耳掃到右耳（±25 dB）；
                # 面向 x 時左右牆分在兩耳、尾音互相填滿，0.5 秒平均左右差的標準差從 11.6 dB 降到 1.6 dB


def gain(p):
    """面向 +x 的聽者聽到的增益（左右耳平均），公式同 hall.gain，只是「前方」換成 +x。"""
    from .hall import EYE, PAN
    x, y, z = p[0], p[1] + 0.5 - EYE, p[2]
    d = np.sqrt(x * x + y * y + z * z)
    az = abs(np.arctan2(z, x))
    az = min(az * 1.5, np.pi / 2) if az < np.pi / 2 else az
    return max((1 - d / 48.0) * (1 + PAN * np.cos(az) * np.hypot(x, z) / d), 0.0)


class Space:
    def __init__(self, T, samples):
        self.hall, self.T = Hall(T), T
        J = max(len(s) for s in self.hall.slots)
        self.kind = self.hall.kinds()
        self.G = np.zeros((T, J))
        for t, s in enumerate(self.hall.slots):
            self.G[t, :len(s)] = [gain(q[:3]) for q in s]
        self.G[self.kind == 2] = 0
        self.cap = np.minimum((self.G > 0.05).sum(1), 70).astype(np.int64)
        self.gmax = np.sort(self.G, 1)[:, -10]                       # 第 10 大：大聲的音通常不只一顆
        self.occ = np.array([samples.ticks(*l) for l in LABELS], np.int64) + 1
        self.snare = np.array([l[0] == "snare" for l in LABELS])
        self.low = np.array([l[0] in ("bassattack", "didgeridoo", "bd") for l in LABELS])

    def project(self, a, value, bonus=None, floor=0.05):
        k, t = np.nonzero(a > floor)
        n = np.maximum(np.round(a[k, t] / np.maximum(self.gmax[t], 0.3)), 1).astype(np.int64)
        pr = value[k] * a[k, t] ** 0.6 / (self.occ[k] / VOICES + 1 / 70)
        if bonus is not None:
            pr = pr * bonus[k, t]
        o = np.argsort(-pr, kind="stable")
        return _pack(k[o], t[o], n[o], self.occ, self.cap, self.snare, 6, len(LABELS), self.T, VOICES)

    def usage(self, u):
        c = np.concatenate([np.zeros((len(u), 1)), np.cumsum(u, 1)], 1)
        end = np.arange(1, self.T + 1)
        st = np.maximum(end[None] - self.occ[:, None], 0)
        return (c[:, end] - np.take_along_axis(c, st, 1)).sum(0), u.sum(0)

    def price(self, lv, ls):
        c = np.concatenate([[0], np.cumsum(np.concatenate([lv, np.zeros(self.occ.max() + 1)]))])
        t = np.arange(self.T)
        return c[t[None] + self.occ[:, None]] - c[t][None] + ls[None]

    def place(self, a, Q):
        """(振幅, 顆數) → 每格音色 P [T, 格] 與實際振幅 [K, T]：每 tick 做一次最小成本配對，讓格子增益最接近想要的音量。"""
        from scipy.optimize import linear_sum_assignment
        P, R = np.full(self.G.shape, -1, np.int64), np.zeros(a.shape)
        for t in range(self.T):
            ks = np.repeat(np.nonzero(Q[:, t])[0], Q[Q[:, t] > 0, t])
            if not len(ks):
                continue
            want = a[ks, t] / Q[ks, t]
            js = np.nonzero(self.G[t] > 0)[0]
            C = np.abs(np.log(self.G[t, js][None] / np.maximum(want, 1e-3)[:, None])) * (want[:, None] ** 0.5)
            C[np.ix_(self.snare[ks], self.kind[t, js] != 1)] = 1e6
            i, j = linear_sum_assignment(C)
            good = C[i, j] < 1e5
            P[t, js[j[good]]] = ks[i[good]]
            np.add.at(R, (ks[i[good]], t), self.G[t, js[j[good]]])
        return P, R


def nmf_start(target, waves, T, iters=40, lmax=30):
    from .solver import conv_nmf
    fb = librosa.filters.mel(sr=FS, n_fft=2048, n_mels=128, fmin=40, fmax=11500)
    sp = lambda y: fb @ np.abs(librosa.stft(y.astype(np.float32), n_fft=2048, hop_length=HOP, center=False)) ** 2
    W = np.zeros((lmax, 128, len(waves)))
    for k, w in enumerate(waves):
        M = sp(np.concatenate([np.zeros(HOP), w, np.zeros(4096)]))[:, :lmax]
        W[:M.shape[1], :, k] = M.T
    V = sp(np.concatenate([np.zeros(HOP), target, np.zeros(8192)]))[:, :T]
    return np.sqrt(conv_nmf(V, np.ascontiguousarray(W), iters=iters, verbose=False))


# ------------------------------------------------------------ 求解

def solve(voc, bg, line, samples, relax=90, ramp=90, polish=50, seed=0, sparsity=1.0, log=print, **obj):
    """voc：已對齊半音格的人聲、bg：已讓位的伴奏（24 kHz、等長）。回傳 (Space, P, R, log_g, 報告)。"""
    waves = note_waves(LABELS, samples, FS)
    T = int(np.ceil(len(voc) / HOP))
    sp, r = Space(T, samples), Renderer(waves, T)
    J = Objective(voc, bg, line, r.n, **obj)
    rng = np.random.default_rng(seed)
    a = nmf_start(voc + bg, waves, T)
    a = a * 1.2 / np.percentile(a[a > a.max() * 0.02], 97)
    value = np.array([float(J.models[1](torch.from_numpy(np.pad(w, (0, 2048)) * 3)).sum()) for w in waves])
    value /= value.mean()
    on_price = onset_price(voc + bg, T)

    def lossgrad(x, lg):
        xt = torch.from_numpy(x).requires_grad_(True)
        g = torch.tensor(float(lg), requires_grad=True)
        L = J(xt * torch.exp(g))
        L.backward()
        return float(L.detach()), xt.grad.numpy(), float(g.grad)

    def ev(X, lg, draws=2, parts=False):
        q = np.random.default_rng(777)
        o = []
        with torch.no_grad():
            for _ in range(draws):
                o.append(J(torch.from_numpy(r.forward(X, positions(T, q)) * np.float32(np.exp(lg))), True))
        return (float(np.mean([float(z[0]) for z in o])), o[0][1]) if parts else float(np.mean([float(z[0]) for z in o]))

    x0 = r.forward(a, positions(T, rng))
    lg = -float(np.log(np.sqrt(np.mean(x0 ** 2)) + 1e-9))
    lg = min(np.arange(-1.5, 1.01, 0.25) + lg, key=lambda g: ev(a, g, 1))
    m, v, mg, vg = np.zeros_like(a), np.zeros_like(a), 0.0, 0.0
    lv, ls = np.zeros(T), np.zeros(T)
    best = (9e9, a, lg)
    tot = relax + ramp
    for it in range(1, tot + 1):
        J.hear_on = it > relax
        ph = float(np.clip((it - relax) / ramp, 0, 1))
        al = min(0.7, 1.4 * ph)
        if al > 0:
            Q = sp.project(a, value)
            real = sp.place(a, Q)[1] if ph > 0.25 else np.where(Q > 0, a, 0)   # 前向用真實格子的增益，梯度直通
            X = al * real + (1 - al) * a
        else:
            X = a
        pos = positions(T, rng)
        L, gx, gg = lossgrad(r.forward(X, pos), lg)
        G = r.adjoint(gx, pos)
        u = a / (a + 0.10) * (a > 0.01) + np.maximum(a / sp.gmax[None] - 1, 0)
        du = 0.10 / (a + 0.10) ** 2 * 0.35 + (a > sp.gmax[None]) / sp.gmax[None]
        uv, us = sp.usage(u)
        unit = np.abs(G[a > 0.02]).mean() if (a > 0.02).any() else 1e-6
        lv = np.maximum(lv + 0.25 * unit / sp.occ.mean() * np.clip(uv / VOICES - 1, -0.3, 1), 0)
        ls = np.maximum(ls + 0.25 * unit * np.clip(us / sp.cap - 1, -0.3, 1), 0)
        G = G + (sp.price(lv, ls) + 0.05 * sparsity * unit) * on_price[None] * du
        m, v = 0.9 * m + 0.1 * G, 0.99 * v + 0.01 * G ** 2
        lr = 0.03 * (0.15 ** ph)
        a = np.maximum(a - lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.99 ** it)) + 0.3 * np.sqrt(v.mean()) + 1e-20), 0)
        a = np.minimum(a, 4 * sp.gmax[None])
        mg, vg = 0.9 * mg + 0.1 * gg, 0.99 * vg + 0.01 * gg ** 2
        lg -= 0.02 * (1 - 0.7 * al) * (mg / (1 - 0.9 ** it)) / (np.sqrt(vg / (1 - 0.99 ** it)) + 1e-9)
        if it % (10 if ph > 0.4 else 30) == 0:
            Q = sp.project(a, value)
            s, prt = ev(sp.place(a, Q)[1], lg, 1, True)
            if ph > 0.4 and s < best[0]:
                best = (s, a.copy(), lg)
            log(f"  iter {it}/{tot} 連續 {L:.4f} 放進格子後 {s:.4f} 顆 {Q.sum()} 聲道 {int(sp.usage(Q)[0].max())} " +
                " ".join(f"{k}{v:.3f}" for k, v in prt.items()))
    _, a, lg = best
    # 選音固定，只調音量；前向直接用「放進真實格子後」的增益，讓解適應每個 tick 實際有哪些距離
    Q = sp.project(a, value)
    a = np.where(Q > 0, a, 0)

    def rescale(a, lg):
        """整體音量由玩家決定：挑一個最配合格子增益分布的刻度。"""
        c = []
        for f in (0.7, 0.85, 1.0, 1.2):
            q = np.where(Q > 0, np.maximum(np.round(a * f / sp.gmax[None]), 1), 0).astype(np.int64)
            q = np.minimum(q, Q)
            c.append((ev(sp.place(a * f, q)[1], lg - np.log(f), 1), f, q))
        z = min(c, key=lambda z: z[0])
        log("  刻度", [(round(x[0], 4), x[1]) for x in c])
        return a * z[1], lg - np.log(z[1]), z[2]

    a, lg, Q = rescale(a, lg)
    m, v, best = np.zeros_like(a), np.zeros_like(a), (9e9,)
    for it in range(1, polish + 1):
        pos = positions(T, rng)
        P, R = sp.place(a, Q)
        if it % 10 == 1 or it == polish:
            s = ev(R, lg, 2)
            if s < best[0]:
                best = (s, P, R, lg)
        L, gx, gg = lossgrad(r.forward(R, pos), lg)
        G = r.adjoint(gx, pos) * (Q > 0)
        m, v = 0.9 * m + 0.1 * G, 0.99 * v + 0.01 * G ** 2
        a = np.clip(a - 0.012 * (1 - 0.8 * it / polish) * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.99 ** it)) + 0.3 * np.sqrt(v[Q > 0].mean()) + 1e-20), 0.02, None) * (Q > 0)
        a = np.minimum(a, Q * sp.gmax[None] * 1.3)
        lg -= 0.004 * np.sign(gg)
    _, P, R, lg = best
    s, prt = ev(R, lg, 3, True)
    uv = sp.usage((R > 0) * Q)[0]
    rep = {"loss": round(s, 4), "notes": int((P >= 0).sum()), "voices_peak": int(uv.max()), "voices_mean": round(float(uv.mean()), 1),
           "ticks": T, **{k: round(v, 4) for k, v in prt.items()}}
    return sp, P, R, lg, rep
