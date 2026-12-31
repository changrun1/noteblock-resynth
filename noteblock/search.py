"""離散局部搜尋：直接在真實格子上增、減、換音，讓期望 log Mel 誤差下降。

不同 tick 的相位關係被客戶端時序抖動打散，所以功率相加；同一個 tick 內是同一批開始、相位固定，所以振幅相加：
    E P(f, τ) = Σ_t | Σ_{tick t 的每顆} 增益 · S_音色(f, τ − 5t) |²
每個音色的複數頻譜事先算好，試加一顆音只要算「自己的能量 + 和同 tick 其他音的交叉項」，一次約 50 µs，
所以可以把 400 個音色 × 各種距離全部試過，挑扣掉聲道價格後改善最多的那個。
"""
import librosa
import numba
import numpy as np
import torch

FRAME = 160  # 10 ms @ 16 kHz；一個 tick = 5 幀
PRE = 2      # 分析窗會提早看到起音


def spectrum(x, n_fft, times=None, n=None):
    """|STFT|² [幀, bin]，Hann 窗、每 10 ms 一幀共 n 幀；給 times [秒] 時改在指定的時刻取樣（變速對齊用，不必真的拉伸波形）。"""
    pos = np.arange(n) * FRAME if times is None else np.round(np.asarray(times) * 16000).astype(np.int64)
    x = np.pad(np.asarray(x, np.float32), (n_fft // 2, n_fft))
    idx = np.clip(pos, 0, len(x) - n_fft)[:, None] + np.arange(n_fft)
    X = np.fft.rfft(x[idx] * torch.hann_window(n_fft).numpy(), axis=1)
    return (X.real ** 2 + X.imag ** 2).astype(np.float32)


class Spectra:
    """音色 × 兩種解析度的複數頻譜（截到 cap 幀），與 Mel 濾波器。"""

    def __init__(self, bank, res=((400, 80), (800, 128)), cap=80, fs=16000):
        self.res = res
        S, A, W, lo, hi, wf, off = [], [], [], [], [], [], 0
        bins = 0
        # 每個音色算到能量掉 45 dB 為止
        n = [np.nonzero(np.cumsum(w[::-1].astype(np.float64) ** 2)[::-1] > 3e-5 * np.sum(w.astype(np.float64) ** 2))[0][-1] for w in bank.waves]
        self.F = np.array([min(int(np.ceil((x + 400) / FRAME)) + PRE, cap) for x in n], np.int64)
        for n_fft, n_mels in res:
            win = torch.hann_window(n_fft)
            M = librosa.filters.mel(sr=fs, n_fft=n_fft, n_mels=n_mels, fmin=0, fmax=8000, norm=None).astype(np.float32)
            parts = []
            for w, f in zip(bank.waves, self.F):
                x = np.zeros((f - 1) * FRAME + n_fft, np.float32)
                p0 = PRE * FRAME + n_fft // 2
                m = min(len(w), len(x) - p0)
                x[p0:p0 + m] = w[:m]
                X = torch.stft(torch.from_numpy(x), n_fft, FRAME, window=win, center=False, return_complex=True)
                parts.append(X.numpy().T)
            X = np.concatenate(parts)
            S.append(X)
            A.append((X.real ** 2 + X.imag ** 2) @ M.T)
            for r in M:
                nz = np.nonzero(r)[0]
                a, b = (nz[0], nz[-1] + 1) if len(nz) else (0, 0)
                lo.append(bins + a), hi.append(bins + b), W.append(off)
                wf.append(r[a:b])
                off += b - a
            bins += X.shape[1]
        S = np.concatenate(S, 1)
        self.Sr, self.Si = np.ascontiguousarray(S.real.astype(np.float32)), np.ascontiguousarray(S.imag.astype(np.float32))
        self.A = np.ascontiguousarray(np.concatenate(A, 1).astype(np.float32))
        self.off = np.concatenate([[0], np.cumsum(self.F)[:-1]])
        self.lo, self.hi, self.woff, self.w = np.array(lo), np.array(hi), np.array(W), np.concatenate(wf).astype(np.float32)
        self.n_mels = sum(m for _, m in res)
        # 每個 Mel 帶裡約有幾個獨立頻點（Hann 窗讓相鄰 bin 相關）：帶越寬，隨機相位造成的起伏越小
        self.ineff = np.array([1 / max(1.0, self.w[o:o + b - a].sum() ** 2 / max((self.w[o:o + b - a] ** 2).sum(), 1e-9) / 1.7)
                               for a, b, o in zip(self.lo, self.hi, self.woff)], np.float32)

    def target(self, ref, T, times, floor_db=-50.0):
        """目標波形 → (log(Mel 功率 + 門檻), 權重, 門檻)，形狀都是 [幀, mel]。權重總和 = 1（兩種解析度各半）。
        低於最大值 floor_db 的東西聽不到、也不必重現；小聲的幀權重較低。times(幀數) → 每一幀對應的原聲時刻。"""
        F = T * 5 + int(self.F.max()) + PRE
        L, Wt, E = [], [], []
        for n_fft, n_mels in self.res:
            M = librosa.filters.mel(sr=16000, n_fft=n_fft, n_mels=n_mels, fmin=0, fmax=8000, norm=None).astype(np.float32)
            P = spectrum(ref, n_fft, times(F), F) @ M.T
            eps = P.max() * 10 ** (floor_db / 10)
            lp = np.log(P + eps)
            w = np.clip((lp.max(1) - np.log(eps)) / 5, 0.15, 1)
            w[T * 5 + 10:] = 0
            L.append(lp), E.append(np.full_like(P, eps)), Wt.append(np.repeat(w[:, None], n_mels, 1) / (w.sum() * n_mels * len(self.res)))
        return [np.ascontiguousarray(np.concatenate(x, 1).astype(np.float32)) for x in (L, Wt, E)]


@numba.njit(fastmath=True, inline="always")
def _err(base, s0, own, B, A, g, thr, lt, wt, tl, ineff, n, buf, ibuf, r):
    """單一幀的 Σ w·E|log(功率 + 門檻) − 目標| + tl·(同一個差)，功率 = 別的 tick 的和 base + 自己這個 tick 的 own（加上增益 g 的一顆音）。
    s0 = base² − Σ p²：不同 tick 相位隨機，總功率的變異數 = s0 + 2·base·own（除以頻帶內獨立頻點數）。
    log 功率的平均往下偏 0.577·r、變異約 r(1 + 0.64r)（r = 變異係數²，Gamma 分布近似）。"""
    g2 = g * g
    for m in range(n):
        o = own[m] + g * B[m] + g2 * A[m]
        o = o if o > 0 else np.float32(0)
        v = base[m] + o + thr[m]
        buf[m] = v
        r[m] = (s0[m] + np.float32(2) * base[m] * o) * ineff[m] / (v * v)
    s = np.float32(0)
    for m in range(n):
        i = ibuf[m]
        e = np.float32((i >> 23) - 127)
        ibuf[m] = (i & 0x7FFFFF) | 0x3F800000
        x = buf[m]
        y = np.float32(-1.7417939) + x * (np.float32(2.8212026) + x * (np.float32(-1.4699568) + x * (np.float32(0.44717955) - np.float32(0.056570851) * x)))
        d = e * np.float32(0.69314718) + y - lt[m] - np.float32(0.577) * r[m]
        s += wt[m] * np.sqrt(d * d + np.float32(0.637) * r[m] * (np.float32(1) + np.float32(0.64) * r[m])) + tl[m] * d
    return s


@numba.njit(fastmath=True, inline="always")
def _cross(Cr, Ci, Sr, Si, lo, hi, woff, w, pw, B):
    """2·Re(C*·S) 投影到 Mel。"""
    for b in range(len(pw)):
        pw[b] = np.float32(2) * (Cr[b] * Sr[b] + Ci[b] * Si[b])
    for m in range(len(lo)):
        s = np.float32(0)
        o = woff[m] - lo[m]
        for b in range(lo[m], hi[m]):
            s += pw[b] * w[o + b]
        B[m] = s


@numba.njit(fastmath=True, inline="always")
def _own(Cr, Ci, lo, hi, woff, w, pw, out):
    for b in range(len(pw)):
        pw[b] = Cr[b] * Cr[b] + Ci[b] * Ci[b]
    for m in range(len(lo)):
        s = np.float32(0)
        o = woff[m] - lo[m]
        for b in range(lo[m], hi[m]):
            s += pw[b] * w[o + b]
        out[m] = s


@numba.njit(parallel=True, cache=True, fastmath=True)
def _sweep(ticks, P, G, kind, snare, M, M2, V, price, occ, limit, lt, wt, tl, thr, ineff, Sr, Si, A, off, F, lo, hi, woff, w,
           max_add, n_top, n_g, f_scan, tol, swap):
    """對一批互不重疊的 tick 平行做局部搜尋（加、減、換距離、換音）。
    P [T, 格] = 音色或 -1；M、M2 [幀, mel] = Σ_t p、Σ_t p²（就地更新）。kind：0 一般格、1 可放沙子（snare）、2 不可用。回傳動了幾次。"""
    K, nm, nb, J, NF = len(off), len(lo), Sr.shape[1], G.shape[1], M.shape[0]
    fmax = F.max()
    moves = np.zeros(len(ticks), np.int64)
    for q in numba.prange(len(ticks)):
        t = ticks[q]
        f0 = 5 * t - PRE
        fa, fb = max(0, -f0), min(fmax, NF - f0)
        Cr, Ci = np.zeros((fmax, nb), np.float32), np.zeros((fmax, nb), np.float32)
        own = np.zeros((fmax, nm), np.float32)
        pw, B, zero = np.zeros(nb, np.float32), np.zeros((fmax, nm), np.float32), np.zeros(nm, np.float32)
        buf, r = np.zeros(nm, np.float32), np.zeros(nm, np.float32)
        ibuf = buf.view(np.int32)
        for j in range(J):
            k = P[t, j]
            if k >= 0:
                g = np.float32(G[t, j])
                for f in range(F[k]):
                    for b in range(nb):
                        Cr[f, b] += g * Sr[off[k] + f, b]
                        Ci[f, b] += g * Si[off[k] + f, b]
        base, s0 = np.zeros((fmax, nm), np.float32), np.zeros((fmax, nm), np.float32)
        e0 = np.zeros(fmax, np.float32)
        for f in range(fa, fb):
            _own(Cr[f], Ci[f], lo, hi, woff, w, pw, own[f])
            fr = f0 + f
            for m in range(nm):
                o = own[f, m]
                base[f, m] = max(M[fr, m] - o, np.float32(0))
                s0[f, m] = max(base[f, m] * base[f, m] - max(M2[fr, m] - o * o, np.float32(0)), np.float32(0))
            e0[f] = _err(base[f], s0[f], own[f], zero, zero, np.float32(0), thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r)
        cost = np.zeros(K, np.float64)
        room = np.ones(K, np.bool_)
        for k in range(K):
            for s in range(t, min(t + occ[k], len(price))):
                cost[k] += price[s]
        top = np.arange(K)      # 目前最有希望的音色
        n_cand, scans, n_add, sw = K, 0, 0, 0
        score = np.zeros(K, np.float64)
        d = np.zeros(n_g, np.float64)
        cand = np.zeros(n_g, np.int64)
        idle, dirty = False, True  # dirty：上次檢查「拿掉／換距離」之後，這個 tick 有沒有真的變動
        for _ in range(6 * max_add + 60):
            # --- 1. 拿掉一顆，或換到別的距離 ---
            best, bj, bk, bg, to = -tol, -1, -1, np.float32(0), -1
            for j in range(J if dirty else 0):
                k = P[t, j]
                if k < 0:
                    continue
                g = np.float32(G[t, j])
                rm = -cost[k]
                up, dn = -1, -1  # 往大聲／小聲最近的幾個空格
                for f in range(fa, min(F[k], fb)):
                    fr = f0 + f
                    _cross(Cr[f], Ci[f], Sr[off[k] + f], Si[off[k] + f], lo, hi, woff, w, pw, B[f])
                    rm += _err(base[f], s0[f], own[f], B[f], A[off[k] + f], -g, thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r) - e0[f]
                if rm < best:
                    best, bj, bk, bg, to = rm, j, k, -g, -1
                for side in (-1, 1):
                    seen, jj = 0, j + side
                    while 0 <= jj < J and seen < 3:
                        if P[t, jj] < 0 and G[t, jj] > 0 and kind[t, jj] < 2 and (kind[t, jj] == 1 or not snare[k]) and \
                                abs(G[t, jj] - g) > 0.06 * g:
                            seen += 1
                            dg = np.float32(G[t, jj]) - g
                            x = 0.0
                            for f in range(fa, min(F[k], fb)):
                                fr = f0 + f
                                x += _err(base[f], s0[f], own[f], B[f], A[off[k] + f], dg, thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r) - e0[f]
                            if x < best:
                                best, bj, bk, bg, to = x, j, k, dg, jj
                        jj += side
            dirty, hole = bj >= 0, -1  # hole：換音時被挖掉的那一格
            if bj < 0 and swap and idle:
                # --- 3. 換音：輪流把每顆挖掉，看看有沒有更好的替代 ---
                while sw < J and P[t, sw] < 0:
                    sw += 1
                if sw >= J:
                    break
                hole = sw
                sw += 1
            if bj < 0:
                if hole < 0 and (idle or n_add >= max_add):
                    if not swap:
                        break
                    idle = True
                    continue
                hk = P[t, hole] if hole >= 0 else -1
                hg = np.float32(G[t, hole]) if hole >= 0 else np.float32(0)
                gain0 = 0.0
                if hole >= 0:  # 暫時拿掉
                    gain0 = -cost[hk]
                    for f in range(F[hk]):
                        for b in range(nb):
                            Cr[f, b] -= hg * Sr[off[hk] + f, b]
                            Ci[f, b] -= hg * Si[off[hk] + f, b]
                    for f in range(fa, min(F[hk], fb)):
                        fr = f0 + f
                        _own(Cr[f], Ci[f], lo, hi, woff, w, pw, own[f])
                        x = _err(base[f], s0[f], own[f], zero, zero, np.float32(0), thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r)
                        gain0 += x - e0[f]
                        e0[f] = x
                    P[t, hole] = -1
                    for s in range(t, min(t + occ[hk], len(V))):
                        V[s] -= 1
                best = -tol - gain0 if hole >= 0 else -tol
                # --- 2. 加一顆 ---
                hiG, loG = 0.0, 1.0
                for j in range(J):
                    if P[t, j] < 0 and G[t, j] > 0 and kind[t, j] < 2:
                        hiG, loG = max(hiG, G[t, j]), min(loG, G[t, j])
                if hiG > 0:
                    for c in range(n_g):
                        want = hiG * (max(loG, 0.02) / hiG) ** (c / (n_g - 1))
                        bd = 1e9
                        for j in range(J):
                            if P[t, j] < 0 and G[t, j] > 0 and kind[t, j] < 2:
                                dd = abs(np.log(G[t, j] / want))
                                if dd < bd:
                                    bd, cand[c] = dd, j
                    if hole < 0 and scans % 4 == 0:
                        top, n_cand = np.arange(K), K
                    scans += hole < 0
                    # 先用前 f_scan 幀粗篩
                    n = min(n_cand, K)
                    for i in range(n):
                        k = top[i]
                        ok = True
                        for s in range(t, min(t + occ[k], len(V))):
                            if V[s] >= limit:
                                ok = False
                                break
                        room[k] = ok
                        if not ok:
                            score[k] = 1e9
                            continue
                        d[:] = cost[k]
                        for f in range(fa, min(F[k], fb, f_scan)):
                            fr = f0 + f
                            _cross(Cr[f], Ci[f], Sr[off[k] + f], Si[off[k] + f], lo, hi, woff, w, pw, B[f])
                            for c in range(0, n_g, 2):
                                d[c] += _err(base[f], s0[f], own[f], B[f], A[off[k] + f], np.float32(G[t, cand[c]]), thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r) - e0[f]
                        x = 1e9
                        for c in range(0, n_g, 2):
                            x = min(x, d[c])
                        score[k] = x
                    o = np.argsort(score[top[:n]])
                    top = top[:n][o]
                    n_cand = min(n, 4 * n_top)
                    for i in range(min(n_top, n)):
                        k = top[i]
                        if not room[k] or score[k] > 0:
                            break
                        d[:] = cost[k]
                        for f in range(fa, min(F[k], fb)):
                            fr = f0 + f
                            _cross(Cr[f], Ci[f], Sr[off[k] + f], Si[off[k] + f], lo, hi, woff, w, pw, B[f])
                            for c in range(n_g):
                                d[c] += _err(base[f], s0[f], own[f], B[f], A[off[k] + f], np.float32(G[t, cand[c]]), thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r) - e0[f]
                        for c in range(n_g):
                            if d[c] < best and (kind[t, cand[c]] == 1 or not snare[k]):
                                best, bj, bk, bg = d[c], cand[c], k, np.float32(G[t, cand[c]])
                    if bj >= 0:  # 在鄰近的空格裡再細調距離
                        k, jc = bk, bj
                        for f in range(fa, min(F[k], fb)):
                            _cross(Cr[f], Ci[f], Sr[off[k] + f], Si[off[k] + f], lo, hi, woff, w, pw, B[f])
                        last = -1.0
                        for j in range(max(jc - 9, 0), min(jc + 10, J)):
                            if P[t, j] >= 0 or G[t, j] <= 0 or kind[t, j] == 2 or (snare[k] and kind[t, j] != 1) or abs(G[t, j] - last) < 0.03 * last:
                                continue
                            last = G[t, j]
                            x = cost[k]
                            for f in range(fa, min(F[k], fb)):
                                fr = f0 + f
                                x += _err(base[f], s0[f], own[f], B[f], A[off[k] + f], np.float32(G[t, j]), thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r) - e0[f]
                            if x < best:
                                best, bj, bg = x, j, np.float32(G[t, j])
                if hole >= 0 and bj < 0:  # 沒有更好的，放回去
                    bj, bk, bg = hole, hk, hg
                    moves[q] -= 1
                elif bj < 0:
                    if not swap:
                        break
                    idle = True
                    continue
                n_add += hole < 0
                dirty = not (bj == hole and bk == hk) if hole >= 0 else True
                to = -2
            # --- 套用 ---
            k = bk
            for f in range(F[k]):
                for b in range(nb):
                    Cr[f, b] += bg * Sr[off[k] + f, b]
                    Ci[f, b] += bg * Si[off[k] + f, b]
            for f in range(fa, min(F[k], fb)):
                fr = f0 + f
                _own(Cr[f], Ci[f], lo, hi, woff, w, pw, own[f])
                e0[f] = _err(base[f], s0[f], own[f], zero, zero, np.float32(0), thr[fr], lt[fr], wt[fr], tl[fr], ineff, nm, buf, ibuf, r)
            moves[q] += 1
            if to == -2:      # 加
                P[t, bj] = k
                dv = 1
            elif to == -1:    # 減
                P[t, bj] = -1
                dv = -1
            else:             # 換距離
                P[t, to], P[t, bj] = k, -1
                dv = 0
            if dv:
                for s in range(t, min(t + occ[k], len(V))):
                    V[s] += dv
        for f in range(fa, fb):
            fr = f0 + f
            for m in range(nm):
                b = base[f, m]
                M[fr, m] = b + own[f, m]
                M2[fr, m] = max(b * b - s0[f, m], np.float32(0)) + own[f, m] * own[f, m]
    return moves.sum()


@numba.njit(parallel=True, cache=True, fastmath=True)
def _power(P, G, n_frames, Sr, Si, off, F, lo, hi, woff, w):
    """(Σ_t p, Σ_t p²)，形狀 [幀, mel]，從 P 重新算（清掉累積誤差）。"""
    T, J = P.shape
    nm, nb, fmax = len(lo), Sr.shape[1], F.max()
    M, M2 = np.zeros((n_frames, nm), np.float32), np.zeros((n_frames, nm), np.float32)
    span = fmax // 5 + 2
    for r in range(span):
        for q in numba.prange((T - r + span - 1) // span):
            t = r + q * span
            Cr, Ci, pw = np.zeros((fmax, nb), np.float32), np.zeros((fmax, nb), np.float32), np.zeros(nb, np.float32)
            own = np.zeros(nm, np.float32)
            for j in range(J):
                k = P[t, j]
                if k >= 0:
                    g = np.float32(G[t, j])
                    for f in range(F[k]):
                        for b in range(nb):
                            Cr[f, b] += g * Sr[off[k] + f, b]
                            Ci[f, b] += g * Si[off[k] + f, b]
            for f in range(fmax):
                fr = 5 * t - PRE + f
                if 0 <= fr < n_frames:
                    _own(Cr[f], Ci[f], lo, hi, woff, w, pw, own)
                    for m in range(nm):
                        M[fr, m] += own[m]
                        M2[fr, m] += own[m] * own[m]
    return M, M2


def total(M, M2, lt, wt, thr, ineff):
    r = np.maximum(M * M - M2, 0) * ineff / (M + thr) ** 2
    d = np.log(M + thr) - lt - 0.577 * r
    return float((np.sqrt(d * d + 0.637 * r * (1 + 0.64 * r)) * wt).sum())


def search(G, ref, spec, occ, snare, kind, times, schedule, limit, guide=None, log_g=-0.3, n_top=16, n_g=6, f_scan=14, tol=1e-7, verbose=True):
    """從空的大廳開始做局部搜尋。G [T, 格] 增益；ref：16 kHz 原聲；times(幀數) → 每一幀對應的原聲時刻；
    schedule：每一輪 (每 tick 最多加幾顆, 是否換音)；limit：同時佔用的聲道上限。回傳 (P [T, 格] = 音色或 -1, log 整體音量, 每輪紀錄)。
    guide(P, log_g, wt) → (權重, 傾斜, 說明)：告訴搜尋哪些誤差最傷可懂度；紀錄裡的期望誤差仍用原始權重。"""
    T = len(G)
    P = np.full(G.shape, -1, np.int64)
    lt0, wt, thr0 = spec.target(ref, T, times)
    w1, tl = wt, np.zeros_like(wt)
    span = int(spec.F.max()) // 5 + 2
    price, V = np.zeros(T), np.zeros(T)
    a = (spec.Sr, spec.Si, spec.off, spec.F, spec.lo, spec.hi, spec.woff, spec.w)
    hist = []
    for it, (max_add, swap) in enumerate(schedule):
        M, M2 = _power(P, G, len(lt0), *a)
        msg = ""
        if it:  # 整體音量：玩家可以自己調，所以是自由變數
            gs = np.arange(-0.6, 0.61, 0.1) + log_g
            log_g = float(gs[np.argmin([total(M * np.exp(2 * g), M2 * np.exp(4 * g), lt0, wt, thr0, spec.ineff) for g in gs])])
            if guide is not None:
                w1, tl, msg = guide(P, log_g, wt)
        lt, thr = lt0 - np.float32(2 * log_g), thr0 * np.float32(np.exp(-2 * log_g))  # 把整體音量吸收進目標
        moves = 0
        for r in np.random.default_rng(it).permutation(span):
            moves += _sweep(np.arange(r, T, span), P, G, kind, snare, M, M2, V, price, occ, limit, lt, w1, tl, thr, spec.ineff, spec.Sr, spec.Si,
                            spec.A, spec.off, spec.F, spec.lo, spec.hi, spec.woff, spec.w, max_add, n_top, n_g, f_scan, tol, bool(swap))
        hist.append({"error": round(total(M, M2, lt, wt, thr, spec.ineff), 4), "moves": int(moves), "notes_per_tick": round(float((P >= 0).sum() / T), 1),
                     "voices_mean": round(float(V.mean())), "voices_peak": int(V.max())})
        if verbose:
            h = hist[-1]
            print(f"  第 {it + 1}/{len(schedule)} 輪：期望誤差 {h['error']:.4f}，動 {moves}，{h['notes_per_tick']} 顆/tick，聲道 {h['voices_mean']}/{h['voices_peak']}"
                  + (f"（搜尋前 {msg}）" if msg else ""), flush=True)
        price = np.clip(price * np.exp(0.5 * np.clip(V / limit - 0.97, -0.3, 0.3)) + (V > 0.97 * limit) * tol, 0, 1e-3)  # 快滿的時段漲價
    return P, log_g, hist
