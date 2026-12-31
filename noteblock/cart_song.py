"""整首歌的礦車版求解：目標函數沿用 melody_first（主旋律 > 歌詞 > 伴奏），格子換成 CartHall，視窗依序求解。

和單段版不同的地方：
  1. 全曲共用同一個音量刻度（遊戲音量只有一個），慢速壓縮原曲的強弱（約 18 dB → 9 dB），安靜的主歌才聽得到又不會突然變大聲。
  2. 每個視窗右邊多解一小段再丟掉、左邊帶入前一段已定案音符的尾音與聲道佔用，所以接縫沒有斷點，全曲聲道不超過上限。
  3. 左右對稱的格子增益完全相同，求解後再決定每顆放左或放右，讓兩耳在每個頻帶都平均（不影響單聲道的解）。
"""
import json
import time
from pathlib import Path

import librosa
import numba
import numpy as np
import soundfile as sf
import torch

from . import melody_first as mf
from .cart_hall import CartHall
from .openal import note_waves

FS, HOP, LABELS, VOICES = mf.FS, mf.HOP, mf.LABELS, mf.VOICES
WINDOW, MARGIN = 320, 24


def configure(version):
    """Select only the sounds available in the requested installed game."""
    from .config import GAME_INSTRUMENTS, TRUMPETS
    from .game import Samples
    global LABELS, VOICES
    samples = Samples(version=version)
    instruments = list(GAME_INSTRUMENTS)
    for name in instruments:
        samples._sound_path(name)
    for name in TRUMPETS:
        try:
            samples._sound_path(name)
        except FileNotFoundError:
            continue
        instruments.append(name)
    LABELS = mf.LABELS = [(i, n) for i in instruments for n in range(25)]
    VOICES = mf.VOICES = 215
    return instruments



# ------------------------------------------------------------ 目標

def slow_gain(mix, ratio=0.5, win=3.5, top=97, most=11.0):
    """慢速音量曲線（每樣本一個增益）：把 win 秒平均響度到最大聲段落的距離乘上 ratio；最多放大 most dB。"""
    h = FS // 20
    p = np.add.reduceat(mix.astype(np.float64) ** 2, np.arange(0, len(mix), h)) / h
    k = np.hanning(max(3, min(int(win * 20) | 1, (len(p) // 2) * 2 + 1)))
    L = 10 * np.log10(np.convolve(p, k / k.sum(), "same") + 1e-9)
    g = np.minimum(np.maximum(np.percentile(L, top) - L, 0) * (1 - ratio), most)
    g = np.convolve(np.pad(g, 20, "edge"), np.hanning(41) / np.hanning(41).sum(), "valid")
    return 10 ** (np.interp(np.arange(len(mix)), np.arange(len(g)) * h + h / 2, g) / 20).astype(np.float32)


def prep(stems, out):
    """分離音軌 → 半音旋律線、對齊半音格的人聲 g、讓位後的伴奏 d（都已套用慢速音量曲線）。"""
    def r(f):
        y, sr = sf.read(Path(stems) / f, dtype="float32")
        return librosa.resample(y.mean(1) if y.ndim > 1 else y, orig_sr=sr, target_sr=FS)
    v, bg = r("vocals.wav"), r("background.wav")
    n = min(len(v), len(bg))
    v, bg = v[:n], bg[:n]
    if n < FS // 2 or not np.any(v + bg):
        raise ValueError("Input must contain at least half a second of non-silent audio")
    q = slow_gain(v + bg)
    va, ba = v * q, bg * q
    m, line, tune, _ = mf.track(va)
    np.savez(out, v=va, bg=ba, q=q[::HOP], m=m, line=line, tune=tune, g=mf.to_grid(va, m, line, tune), d=mf.duck(ba, va, line))
    return tune, line


# ------------------------------------------------------------ 選音與放置

@numba.njit(cache=True)
def _pack(kk, tt, nn, occ, cap, snare, sand, K, T, limit, V0):
    Q = np.zeros((K, T), np.int64)
    V, U, Sd = V0.copy(), np.zeros(T, np.int64), np.zeros(T, np.int64)
    for i in range(len(kk)):
        k, t = kk[i], tt[i]
        for _ in range(nn[i]):
            if U[t] >= cap[t] or (snare[k] and Sd[t] >= sand) or V[t:t + occ[k]].max() >= limit:
                break
            V[t:t + occ[k]] += 1
            U[t] += 1
            Sd[t] += snare[k]
            Q[k, t] += 1
    return Q


@numba.njit(cache=True)
def _place(a, Q, G, kind, snare, K, T, J):
    """每 tick 由大聲到小聲，逐顆挑增益最接近「還缺多少 ÷ 還剩幾顆」的空格；沙子先挑。"""
    P, R = np.full((T, J), -1, np.int64), np.zeros((K, T))
    for t in range(T):
        ks = np.nonzero(Q[:, t])[0]
        w = np.array([-a[k, t] / Q[k, t] - 100.0 * snare[k] for k in ks])
        for k in ks[np.argsort(w)]:
            for c in range(Q[k, t], 0, -1):
                want = max((a[k, t] - R[k, t]) / c, 1e-3)
                best, e = -1, 1e9
                for j in range(J):
                    g = G[t, j]
                    if g <= 0 or P[t, j] >= 0 or (snare[k] and kind[t, j] != 1):
                        continue
                    d = abs(np.log(g / want))
                    if d < e:
                        best, e = j, d
                if best < 0:
                    break
                P[t, best] = k
                R[k, t] += G[t, best]
    return P, R


class Space(mf.Space):
    """melody_first.Space 的介面，格子來自 CartHall 的第 a..a+T 個 tick；V0 = 前一段尾音佔用的聲道。"""

    def __init__(self, hall, a, T, samples, V0):
        self.hall, self.a, self.T = hall, a, T
        J = max(len(g) for g in hall.gain[a:a + T])
        self.G, self.kind = np.zeros((T, J)), np.full((T, J), 2, np.int64)
        for t in range(T):
            n = len(hall.gain[a + t])
            self.G[t, :n], self.kind[t, :n] = hall.gain[a + t], hall.kind[a + t]
        self.G[self.kind == 2] = 0
        self.cap = np.minimum((self.G > 0.05).sum(1), 80).astype(np.int64)
        self.gmax = np.sort(self.G, 1)[:, -10]
        self.occ = np.array([samples.ticks(*l) for l in LABELS], np.int64) + 1
        self.snare = np.array([l[0] == "snare" for l in LABELS])
        self.V0 = np.zeros(T + self.occ.max() + 1, np.int64)
        self.V0[:min(len(V0), len(self.V0))] = V0[:len(self.V0)]

    def project(self, a, value, floor=0.05):
        k, t = np.nonzero(a > floor)
        n = np.maximum(np.round(a[k, t] / np.maximum(self.gmax[t], 0.3)), 1).astype(np.int64)
        o = np.argsort(-value[k] * a[k, t] ** 0.6 / (self.occ[k] / VOICES + 1 / 80), kind="stable")
        return _pack(k[o], t[o], n[o], self.occ, self.cap, self.snare, 10, len(LABELS), self.T, VOICES, self.V0)

    def usage(self, u):
        uv, us = super().usage(u)
        return uv + self.V0[:self.T], us

    def place(self, a, Q):
        return _place(a, Q, self.G, self.kind, self.snare, len(LABELS), self.T, self.G.shape[1])


# ------------------------------------------------------------ 一個視窗

def solve_window(hall, a, T, voc, bg, line, samples, ctx=None, V0=np.zeros(1, np.int64), G=None, hold=None, relax=90, ramp=110, polish=50,
                 seed=0, sparsity=2.0, log=print, w_hear=0.4, w_voc=3.0, w_mel=1.5, lr0=0.03):
    """歌曲 tick a..a+T；只有前 hold 個 tick 可以放音（後面是已定案的下一段）。G = ln(目標波形 ÷ 遊戲增益單位的波形)，全曲固定；None 時自己找。
    回傳 (P [T, 格], R [K, T] 實際增益, G, 報告)。"""
    waves = note_waves(LABELS, samples, FS)
    sp, r = Space(hall, a, T, samples, V0), mf.Renderer(waves, T)
    sung = float(np.isfinite(line).mean())
    from .acoustic_cost import Priced
    if not np.any(voc + bg):
        return np.full((T, sp.G.shape[1]), -1, np.int64), np.zeros((len(LABELS), T)), G or -2.6, {"loss": 0., "notes": 0, "voices_peak": 0}
    J = Priced(voc.astype(np.float32), bg.astype(np.float32), np.pad(line, (0, 100), constant_values=np.nan), r.n,
               w_voc=3.0, w_mel=1.5, w_hear=0.0, share=(1.5, .8, 1.1, 1.2), over=.3, over_mod=.4)
    s = 1 / float(np.sqrt((np.pad(voc + bg, (mf.LEAD, r.n))[:r.n] ** 2).mean()))
    ctx = np.zeros(r.n, np.float32) if ctx is None else np.pad(ctx, (0, r.n))[:r.n].astype(np.float32)
    rng = np.random.default_rng(seed)
    a0 = mf.nmf_start(voc + bg, waves, T)
    free = G is None
    if free:
        G = float(np.log(np.percentile(a0[a0 > a0.max() * 0.02], 97) / 1.2))
    hold = T if hold is None else hold
    a0[:, hold:] = 0
    A = a0 / np.exp(G)
    lg, size = G + np.log(s), float(np.clip(np.percentile(A[A > A.max() * 0.02], 97) / 1.2, 0.25, 1.0))   # size：這段大約多大聲
    value = np.array([float(J.models[1](torch.from_numpy(np.pad(w, (0, 2048)) * 3)).sum()) for w in waves])
    value /= value.mean()
    on_price = mf.onset_price(voc + bg, T)
    floor = 0.05 * size

    def lossgrad(x, lg):
        xt = torch.from_numpy(x + ctx).requires_grad_(True)
        g = torch.tensor(float(lg), requires_grad=True)
        L = J(xt * torch.exp(g))
        L.backward()
        return float(L.detach()), xt.grad.numpy(), float(g.grad)

    def ev(X, lg, draws=2, parts=False):
        q, o = np.random.default_rng(777), []
        with torch.no_grad():
            for _ in range(draws):
                o.append(J(torch.from_numpy((r.forward(X, mf.positions(T, q)) + ctx) * np.float32(np.exp(lg))), True))
        L = float(np.mean([float(z[0]) for z in o]))
        return (L, o[0][1]) if parts else L

    m, v, mg, vg = np.zeros_like(A), np.zeros_like(A), 0.0, 0.0
    lv, ls = np.zeros(T), np.zeros(T)
    best, tot = (9e9, A, lg), relax + ramp
    for it in range(1, tot + 1):
        J.hear_on = it > relax
        ph = float(np.clip((it - relax) / ramp, 0, 1))
        al = min(0.7, 1.4 * ph)
        if al > 0:
            Q = sp.project(A, value, floor)
            real = sp.place(A, Q)[1] if ph > 0.25 else np.where(Q > 0, A, 0)
            X = al * real + (1 - al) * A
        else:
            X = A
        pos = mf.positions(T, rng)
        L, gx, gg = lossgrad(r.forward(X, pos), lg)
        g = r.adjoint(gx, pos)
        k = 0.10 * size
        u = A / (A + k) * (A > 0.1 * k) + np.maximum(A / sp.gmax[None] - 1, 0)
        du = k / (A + k) ** 2 * 0.35 + (A > sp.gmax[None]) / sp.gmax[None]
        uv, us = sp.usage(u)
        unit = np.abs(g[A > 0.2 * k]).mean() if (A > 0.2 * k).any() else 1e-6
        lv = np.maximum(lv + 0.25 * size * unit / sp.occ.mean() * np.clip(uv / VOICES - 1, -0.3, 1), 0)
        ls = np.maximum(ls + 0.25 * size * unit * np.clip(us / sp.cap - 1, -0.3, 1), 0)
        g = g + (sp.price(lv, ls) + 0.05 * sparsity * size * unit) * on_price[None] * du
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g ** 2
        A = np.maximum(A - lr0 * size * 0.15 ** ph * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.99 ** it)) + 0.3 * np.sqrt(v.mean()) + 1e-20), 0)
        A = np.minimum(A, 4 * sp.gmax[None])
        A[:, hold:] = 0
        if free:
            mg, vg = 0.9 * mg + 0.1 * gg, 0.99 * vg + 0.01 * gg ** 2
            lg -= 0.02 * (1 - 0.7 * al) * (mg / (1 - 0.9 ** it)) / (np.sqrt(vg / (1 - 0.99 ** it)) + 1e-9)
        if it % (10 if ph > 0.4 else 30) == 0:
            Q = sp.project(A, value, floor)
            e, prt = ev(sp.place(A, Q)[1], lg, 1, True)
            if ph > 0.4 and e < best[0]:
                best = (e, A.copy(), lg)
            log(f"  iter {it}/{tot} 連續 {L:.4f} 放進格子後 {e:.4f} 顆 {Q.sum()} 聲道 {int(sp.usage(Q)[0].max())} " + " ".join(f"{k}{v:.3f}" for k, v in prt.items()))
    _, A, lg = best
    Q = sp.project(A, value, floor)
    A = np.where(Q > 0, A, 0)
    m, v, best = np.zeros_like(A), np.zeros_like(A), (9e9,)
    for it in range(1, polish + 1):
        pos = mf.positions(T, rng)
        P, R = sp.place(A, Q)
        if it % 10 == 1 or it == polish:
            e = ev(R, lg, 2)
            if e < best[0]:
                best = (e, P, R, lg)
        L, gx, gg = lossgrad(r.forward(R, pos), lg)
        g = r.adjoint(gx, pos) * (Q > 0)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g ** 2
        A = np.clip(A - 0.012 * size * (1 - 0.8 * it / polish) * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.99 ** it)) + 0.3 * np.sqrt(v[Q > 0].mean()) + 1e-20), 0.4 * floor, None) * (Q > 0)
        A = np.minimum(A, Q * sp.gmax[None] * 1.3)
        if free:
            lg -= 0.004 * np.sign(gg)
    _, P, R, lg = best
    e, prt = ev(R, lg, 3, True)
    uv = sp.usage(Q)[0]
    rep = {"loss": round(e, 4), "notes": int((P >= 0).sum()), "voices_peak": int(uv.max()), "voices_mean": round(float(uv.mean()), 1), "size": round(size, 3),
           "ticks": T, "G": round(lg - np.log(s), 4), "sung": round(sung, 2), **{k: round(v, 4) for k, v in prt.items()}}
    return P, R, lg - np.log(s), rep


# ------------------------------------------------------------ 整首

def target(z, a, T):
    y = lambda k: np.pad(z[k][a * HOP:(a + T) * HOP], (0, max(0, T * HOP - len(z[k][a * HOP:(a + T) * HOP]))))
    ln = z["line"][a * 5:(a + T) * 5]
    return y("g"), y("d"), np.pad(ln, (0, max(0, T * 5 - len(ln))), constant_values=np.nan)


def context(near, a, T, waves, occ, samples_n):
    """已定案的音 [(K 索引, 絕對 tick, 增益, 顆數)]（前一段的尾音、後一段的開頭）→ 視窗裡的固定波形與聲道佔用。"""
    x, V = np.zeros(samples_n, np.float32), np.zeros(T + 64, np.int64)
    for k, t, g, n in near:
        if t + occ[k] <= a or t >= a + T:
            continue
        V[max(t - a, 0):t + occ[k] - a] += n
        o = (t - a) * HOP + mf.LEAD                         # 視窗波形的第 0 樣本 = tick a 之前 LEAD 個樣本
        y = waves[k][max(-o, 0):]
        o = max(o, 0)
        y = y[:samples_n - o].copy()
        if t < a:
            y[:max(mf.LEAD - o, 0)] = 0                     # tick a 之前的部分目標也是 0
        x[o:o + len(y)] += g * y
    return x, V


def windows(total):
    n = max(int(round(total / WINDOW)), 1)
    return [(i * WINDOW, (i + 1) * WINDOW if i < n - 1 else total) for i in range(n)]


def load_window(work, w, a, tag=""):
    q = np.load(Path(work) / f"win{tag}_{w:02d}.npz")
    P, R, out = q["P"], q["R"], []
    for t in range(P.shape[0]):
        ks, n = np.unique(P[t][P[t] >= 0], return_counts=True)
        out += [(int(k), a + t, float(R[k, t]), int(c)) for k, c in zip(ks, n)]
    return out, P


def work_loop(work, G, threads=2, tag="", total=None, **kw):
    """多個程序可同時執行：先各自解偶數視窗（左右各多解一小段再丟掉），奇數視窗等兩側都定案才解，兩側的音當成固定背景。可中斷續跑。"""
    from .game import Samples
    torch.set_num_threads(int(threads))
    work, samples = Path(work), Samples()
    z = dict(np.load(work / "prep.npz"))
    total = total or int(np.ceil(len(z["g"]) / HOP))
    hall, W = CartHall(total), windows(total)
    waves, occ = note_waves(LABELS, samples, FS), np.array([samples.ticks(*l) for l in LABELS]) + 1
    f = lambda w: work / f"win{tag}_{w:02d}.npz"
    order = [*range(0, len(W), 2), *range(1, len(W), 2)]
    while any(not f(w).exists() for w in order):
        for w in order:
            near = [q for q in (w - 1, w + 1) if 0 <= q < len(W)]
            if f(w).exists() or (w % 2 and not all(f(q).exists() for q in near)):
                continue
            try:
                lock = open(work / f"win{tag}_{w:02d}.lock", "x")
            except FileExistsError:
                continue
            (a, b), t0 = W[w], time.time()
            lo, hi = (a, min(b + MARGIN, total)) if w % 2 else (max(a - MARGIN, 0), min(b + MARGIN, total))
            T = hi - lo
            fixed = [q for v in near for q in load_window(work, v, W[v][0], tag)[0]] if w % 2 else []
            x, V = context(fixed, lo, T, waves, occ, mf.LEAD + T * HOP + int(1.2 * FS))
            print(f"視窗 {w}：tick {a}..{b}", flush=True)
            P, R, g, rep = solve_window(hall, lo, T, *target(z, lo, T), samples, x, V, G, hold=b - lo if w % 2 else T,
                                        log=lambda *q: print(f"w{w}", *q, f"[{time.time() - t0:.0f}s]", flush=True), **kw)
            print(json.dumps({"window": w, "seconds": round(time.time() - t0), **rep}, ensure_ascii=False), flush=True)
            np.savez_compressed(work / f"tmp{tag}_{w:02d}.npz", P=P[a - lo:b - lo], R=R[:, a - lo:b - lo], G=g, rep=json.dumps(rep, ensure_ascii=False))
            (work / f"tmp{tag}_{w:02d}.npz").replace(f(w))
            lock.close()
            break
        else:
            time.sleep(3)


# ------------------------------------------------------------ 合併、左右平衡、輸出

@numba.njit(cache=True)
def _balance(who, onset, dif, W, L, D, inv, passes):
    """逐對決定要不要左右對調：D[t, b] = 右耳 − 左耳的能量，讓 Σ (D·inv)² 最小。回傳每對的方向（±1）。"""
    s, B = np.ones(len(onset)), W.shape[2]
    for _ in range(passes):
        flips = 0
        for i in range(len(onset)):
            t0, gain = onset[i], 0.0
            n = 0
            for h in range(2):
                if who[i, h] >= 0:
                    n = max(n, L[who[i, h]])
            n = min(n, D.shape[0] - t0)
            for u in range(n):
                for b in range(B):
                    d = 0.0
                    for h in range(2):
                        if who[i, h] >= 0:
                            d += dif[i, h] * W[who[i, h], u, b]
                    d *= s[i]
                    gain += (4 * d * d - 4 * d * D[t0 + u, b]) * inv[t0 + u, b]
            if gain < 0:
                for u in range(n):
                    for b in range(B):
                        d = 0.0
                        for h in range(2):
                            if who[i, h] >= 0:
                                d += dif[i, h] * W[who[i, h], u, b]
                        D[t0 + u, b] -= 2 * s[i] * d
                s[i] = -s[i]
                flips += 1
        if not flips:
            break
    return s


def stereo(hall, P, waves, passes=6, smooth=5):
    """左右對稱的兩格增益相同：對調不改變單聲道的解，只用來讓兩耳在每個頻帶、約 1/4 秒內能量相等。"""
    fb = librosa.filters.mel(sr=FS, n_fft=2048, n_mels=40, fmin=80, fmax=9000).astype(np.float32)
    lmax = max(len(w) for w in waves) // HOP + 2 + smooth
    W, L = np.zeros((len(waves), lmax, 40), np.float32), np.zeros(len(waves), np.int64)
    ker = np.hanning(smooth + 2)[1:-1] / np.hanning(smooth + 2).sum()
    for k, w in enumerate(waves):
        M = fb @ np.abs(librosa.stft(np.concatenate([w, np.zeros(4096, np.float32)]), n_fft=2048, hop_length=HOP)) ** 2
        M = np.apply_along_axis(lambda q: np.convolve(q, ker), 1, M)[:, :lmax]
        W[k, :M.shape[1]], L[k] = M.T, M.shape[1]
    T = len(P)
    who, onset, dif, where = [], [], [], []
    D, E = np.zeros((T + lmax + 1, 40)), np.zeros((T + lmax + 1, 40))
    for t in range(T):
        s = hall.slots[t]
        at = {tuple(q[:3]): j for j, q in enumerate(s.tolist())}
        for j, (x, y, z, _) in enumerate(s.tolist()):
            if z > 0:
                i = at[x, y, -z]
                if P[t, j] < 0 and P[t, i] < 0:
                    continue
                w, d = [], []
                for q in (j, i):
                    k = P[t, q]
                    l, r = hall.lr[t][q]
                    w.append(k), d.append(float(r * r - l * l))
                    if k >= 0:
                        D[t:t + L[k]] += d[-1] * W[k, :L[k]]
                        E[t:t + L[k]] += float(r * r + l * l) * W[k, :L[k]]
                who.append(w), dif.append(d), onset.append(t), where.append((t, j, i))
    ref = E.max(1, keepdims=True)
    inv = 1 / (E + 1e-3 * ref + 1e-9 * E.max()) ** 2 * (E / (E.max() + 1e-12)) ** 0.23
    before = float(np.sqrt((D ** 2 * inv).sum() / ((E ** 2) * inv).sum()))
    s = _balance(np.array(who, np.int64), np.array(onset, np.int64), np.array(dif), W.astype(np.float64), L, D, inv, passes)
    P = P.copy()
    for (t, j, i), q in zip(where, s):
        if q < 0:
            P[t, j], P[t, i] = P[t, i], P[t, j]
    return P, before, float(np.sqrt((D ** 2 * inv).sum() / ((E ** 2) * inv).sum()))


def merge(work, total, tag=""):
    """所有視窗 → (hall, P [T, 格], 每 tick 同時發聲數, 為了聲道上限而拿掉的顆數)。"""
    from .game import Samples
    samples, W, hall = Samples(), windows(total), CartHall(total)
    occ = np.array([samples.ticks(*l) for l in LABELS]) + 1
    P = np.full((total, max(len(g) for g in hall.gain)), -1, np.int64)
    for w, (a, b) in enumerate(W):
        q = load_window(work, w, a, tag)[1]
        P[a:b, :q.shape[1]] = q
    V = np.zeros(total + 64, np.int64)
    for t, j in zip(*np.nonzero(P >= 0)):
        V[t:t + occ[P[t, j]]] += 1
    cut = 0
    for t in np.nonzero(V > VOICES)[0]:                       # 視窗尾端的長音可能壓到再下一段：拿掉那一刻最小聲的音
        live = sorted((hall.gain[u][j], u, j) for u in range(max(t - occ.max(), 0), min(t + 1, total)) for j in np.nonzero(P[u] >= 0)[0] if u + occ[P[u, j]] > t)
        for _, u, j in live[:max(V[t] - VOICES, 0)]:
            V[u:u + occ[P[u, j]]] -= 1
            P[u, j], cut = -1, cut + 1
    for t in range(total):
        assert (hall.kind[t][np.nonzero(P[t] >= 0)[0]] != 2).all()
    return hall, P, V, cut


def play(notes, samples, ear, seed=0, channels=247, tail=3.0, start=0, stop=None):
    """整首歌用遊戲自己的 OpenAL 播一遍（立體聲）：聽者面向 +x、隨礦車移動，含客戶端時序與聲道上限。
    start/stop：只渲染一段（tick），方便分段並行。回傳 (波形, 沒聲道而被丟掉的顆數, 同時發聲數)。"""
    from .config import SR
    from .cart_hall import EYE
    from .game import pitch_rate
    from .openal import C, Mixer
    from .simulate import MIX_PERIOD, client_timing
    T = max((n["tick"] for n in notes), default=-1) + 1
    stop = T if stop is None else stop
    t_on, split = client_timing(max(T, stop), np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    late = rng.random(len(notes))
    due, k0 = {}, int(round(start * .05 / MIX_PERIOD))
    for n, u in zip(notes, late):
        if start <= n["tick"] < stop:
            due.setdefault(int(round(t_on[n["tick"]] / MIX_PERIOD)) + int(u < split[n["tick"]]) - k0, []).append(n)
    m, step, live, out, lost, peak = Mixer(yaw=270.0), int(round(MIX_PERIOD * SR)), [], [], 0, []
    for k in range(int(((stop - start) * .05 + tail) / MIX_PERIOD)):
        x = np.interp((k + k0) * MIX_PERIOD / .05, np.arange(len(ear)), ear) + max((k + k0) * MIX_PERIOD / .05 - len(ear) + 1, 0) * .4
        m.al.alListener3f(0x1004, C.c_float(x), C.c_float(EYE), C.c_float(0))
        if k % 5 in (0, 2):                                   # client tick 才回收播完的聲道
            old = [s for s, e in live if e <= k]
            if old:
                m.free(old)
            live = [q for q in live if q[1] > k]
        new = []
        for n in due.get(k, ()):
            if len(live) >= channels:
                lost += 1
                continue
            i, p = n["instrument"], n["note"]
            s = m.source(m.buffer(str(samples._sound_path(i))), pitch_rate(p), (n["x"] + .5, n["y"] + .5, n["z"]))
            new.append(s)
            live.append((s, k + int(np.ceil(len(samples.get(i, p)) / step)) + 1))
        if new:
            m.play(new)
        peak.append(len(live))
        out.append(m.render(step))
    return np.concatenate(out), lost, max(peak)
