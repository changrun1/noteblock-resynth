"""感知最佳化求解器：把「遊戲實際會播出的聲音」放進迴圈，直接最小化聽覺模型上的響度誤差。

    min_{Q 整數, g}  平均_面向  Σ_{時間,頻帶} |N(原曲) − N(g · 遊戲渲染(Q))| / Σ N(原曲)
    s.t.  每 tick ≤ 52 格、奇數層避開偶數層沙子的支撐格、任何時刻 ≤ 247 聲道

- 遊戲渲染：同 tick 同音疊加 = 波形相加；每顆的增益 = 它實際會被放到的格子的距離衰減；
  每個 tick 隨機延遲 0–1/60 秒（客戶端以畫面幀處理聲音），所以解不會依賴 tick 之間的相位巧合。
- N：Glasberg–Moore roex 濾波器的激發 → Zwicker 特徵響度（含安靜閾值），兩種時間解析度；
  半音解析度的長窗，代表音高（聽覺濾波器本身分不出低音的半音）；
  響度包絡的調變濾波器組，代表質感（每 tick 觸發的 20 Hz 顆粒感只有這裡看得到）。
- g：整體音量。遊戲音量由玩家決定，所以是自由變數，和 Q 一起解。

求解：NMF 給起點 → 連續鬆弛（聲道／格子限制用對偶價格，長尾音在聲道吃緊時自動變貴）
→ 前向逐漸混入取整後的可行解（延續法），沿路保留實測 loss 最低的整數解。

沒有任何樂器權重：用哪個樂器、疊幾顆、要不要為長尾音付聲道，全部由誤差與限制決定。
"""
import numba
import numpy as np
import torch

from .config import CAP, CHANNELS, HOP, MAX_DIST, SR
from .layout import CAM_DX, CAM_Y, LAYER, slots
from .solver import conv_nmf, mel

LEVEL_DB = 70.0        # 假設的聆聽音量（整首 RMS 對應的 dB SPL）；決定安靜閾值落在哪裡
JITTER = SR // 60      # 客戶端一個畫面幀
VOICE_LIMIT = CHANNELS  # 聲道佔用以「音檔長度 + 1 tick」計（客戶端每 tick 才回收播完的聲道）


# ---------------------------------------------------------------- 聽覺模型

def _erb(f):
    return 24.7 * (4.37 * f / 1000 + 1)


def _roex_bank(freqs, step=0.5, fmin=40.0, fmax=16000.0):
    """roex(p) 激發濾波器，每 step 個 ERB 一條。回傳 (中心頻率, 權重[帶, bin])。"""
    e = np.arange(21.4 * np.log10(4.37 * fmin / 1000 + 1), 21.4 * np.log10(4.37 * fmax / 1000 + 1), step)
    fc = (10 ** (e / 21.4) - 1) / 4.37 * 1000
    g = np.abs(freqs[None] - fc[:, None]) / fc[:, None]
    p = (4 * fc / _erb(fc))[:, None]
    return fc, (1 + p * g) * np.exp(-p * g)


def _semitone_bank(freqs, lo=33, hi=108):
    """半音三角濾波器（MIDI lo..hi）；低音處至少涵蓋一個 bin 寬。"""
    fc = 440 * 2 ** ((np.arange(lo, hi + 1) - 69) / 12)
    width = np.maximum(fc * (2 ** (1 / 12) - 1), freqs[1] - freqs[0])
    return fc, np.maximum(1 - np.abs(freqs[None] - fc[:, None]) / width[:, None], 0)


def _threshold_db(f):
    """安靜閾值（Terhardt 近似，dB SPL）。"""
    k = f / 1000
    return 3.64 * k ** -0.8 - 6.5 * np.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4


class Loudness:
    """波形 → 特徵響度 [帶, 幀]。輸入須已縮放成 RMS 1 = LEVEL_DB。"""

    def __init__(self, n_fft, hop, bank):
        self.n_fft, self.hop = n_fft, hop
        self.win = torch.hann_window(n_fft)
        fc, W = bank(np.fft.rfftfreq(n_fft, 1 / SR))
        # 單邊功率譜 → 訊號功率（Parseval），再到 dB SPL 的線性功率
        W = W * 2 / (n_fft * float((self.win ** 2).sum())) * 10 ** (LEVEL_DB / 10)
        self.W = torch.tensor(W, dtype=torch.float32)
        self.etq = torch.tensor(10 ** (np.minimum(_threshold_db(fc), 90) / 10), dtype=torch.float32)[:, None]

    def __call__(self, x):
        X = torch.stft(x, self.n_fft, self.hop, window=self.win, center=True, pad_mode="constant",
                       return_complex=True)
        E = self.W @ (X.real ** 2 + X.imag ** 2)
        return self.etq ** 0.23 * ((0.5 + 0.5 * E / self.etq) ** 0.23 - 0.5 ** 0.23)


class Modulation:
    """特徵響度包絡 → 調變濾波器組（每倍頻程一條，4–128 Hz，320 ms 窗）的振幅 [聽覺帶×調變帶, 幀]。
    粗糙感與顫動來自這裡：每 tick 觸發會產生 20 Hz 的顆粒，逐幀響度誤差看得到大小、看不到它的週期性。"""

    def __init__(self, n_fft=256, hop=110, n_mod=128):
        self.env = Loudness(n_fft, hop, lambda f: _roex_bank(f, step=1.0, fmin=150.0))
        self.n_mod, self.hop_mod = n_mod, 40
        self.win = torch.hann_window(n_mod)
        f = np.fft.rfftfreq(n_mod, hop / SR)
        cf = 4.0 * 2.0 ** np.arange(6)
        W = np.maximum(1 - np.abs(np.log2(np.maximum(f, 1e-3)[None] / cf[:, None])), 0)
        self.W = torch.tensor(W * 4 / float(self.win.sum()) ** 2, dtype=torch.float32)

    def __call__(self, x):
        N = self.env(x)
        X = torch.stft(N - N.mean(1, keepdim=True), self.n_mod, self.hop_mod, window=self.win, center=True,
                       pad_mode="constant", return_complex=True)
        P = self.W @ (X.real ** 2 + X.imag ** 2)
        return torch.sqrt(P + 1e-8).flatten(0, 1)


def auditory_model():
    """音色與強弱（短窗、長窗）、音高（半音）、質感（調變）四個面向，等權重。"""
    return [Loudness(1024, 441, _roex_bank), Loudness(4096, 1102, _roex_bank),
            Loudness(8192, HOP, _semitone_bank), Modulation()]


# ---------------------------------------------------------------- 遊戲渲染（可求梯度）

class Renderer:
    """x = Σ_t Σ_k A[k, t] · s_k(· − t·HOP − late[t])。依音檔長度分桶以減少計算。"""

    def __init__(self, waves, T):
        self.T, self.n = T, T * HOP + 8192
        order = np.argsort([len(w) for w in waves])
        self.buckets = []
        for ks in np.array_split(order, 6):
            L = max(len(waves[k]) for k in ks)
            S = np.zeros((len(ks), L), np.float32)
            for i, k in enumerate(ks):
                S[i, :len(waves[k])] = waves[k]
            self.buckets.append((ks, torch.from_numpy(S)))

    def forward(self, A, late):
        x = np.zeros(self.n, np.float32)
        for ks, S in self.buckets:
            sub = A[ks].astype(np.float32)
            tt = np.nonzero(sub.any(0))[0]
            if not len(tt):
                continue
            use = np.nonzero(sub.any(1))[0]
            for i0 in range(0, len(tt), 256):
                tb = tt[i0:i0 + 256]
                Y = (torch.from_numpy(sub[np.ix_(use, tb)].T.copy()) @ S[use]).numpy()
                for y, t in zip(Y, tb):
                    a = t * HOP + late[t]
                    m = min(len(y), self.n - a)
                    x[a:a + m] += y[:m]
        return x

    def adjoint(self, gx, late):
        G = np.zeros((sum(len(ks) for ks, _ in self.buckets), self.T), np.float32)
        for ks, S in self.buckets:
            L = S.shape[1]
            pad = np.concatenate([gx, np.zeros(L + JITTER, np.float32)])
            for t0 in range(0, self.T, 256):
                ts = np.arange(t0, min(t0 + 256, self.T))
                D = np.stack([pad[t * HOP + late[t]:][:L] for t in ts])
                G[np.ix_(ks, ts)] = (S @ torch.from_numpy(D).T).numpy()
        return G


# ---------------------------------------------------------------- 原版限制

def slot_gains():
    """[奇偶, 名次] → 該格的距離增益；名次順序與 layout.assign 相同（近 → 遠）。"""
    out = np.zeros((2, CAP))
    for par, layer in LAYER.items():
        for i, (dx, z) in enumerate(slots()):
            d = np.sqrt((dx + 0.5 - 1.5 * par - CAM_DX) ** 2 + (layer["stone"] + 0.5 - CAM_Y) ** 2 + z ** 2)
            out[par, i] = 1 - d / MAX_DIST
    return out


@numba.njit(cache=True)
def _pack(order, K, T, occ, snare, cap, limit):
    """依 order（k*T+t，可重複 = 疊加）逐顆放入，放得下才放。"""
    Q = np.zeros((K, T), np.int64)
    voices = np.zeros(T + occ.max() + 1, np.int64)
    used = np.zeros(T + 2, np.int64)      # 每 tick 用掉的格子；偶數 tick 的 snare 也佔下一個奇數 tick 一格
    for u in order:
        k, t = u // T, u % T
        sand = snare[k] and t % 2 == 0
        if used[t] >= cap or (sand and used[t + 1] >= cap):
            continue
        ok = True
        for s in range(t, t + occ[k]):
            if voices[s] >= limit:
                ok = False
                break
        if not ok:
            continue
        voices[t:t + occ[k]] += 1
        used[t] += 1
        if sand:
            used[t + 1] += 1
        Q[k, t] += 1
    return Q


@numba.njit(cache=True)
def _gains(Q, csg):
    G = np.full(Q.shape, 0.85, np.float32)
    for t in range(Q.shape[1]):
        ks = np.nonzero(Q[:, t])[0]
        n = 0
        for k in ks[np.argsort(-Q[ks, t], kind="mergesort")]:
            q = Q[k, t]
            G[k, t] = (csg[t % 2, n + q] - csg[t % 2, n]) / q
            n += q
    return G


class Constraints:
    def __init__(self, labels, voice_ticks, T):
        self.T, self.K = T, len(labels)
        self.occ = np.asarray(voice_ticks, np.int64) + 1
        self.snare = np.array([lab[0] == "snare" for lab in labels])
        self.cost = self.occ / VOICE_LIMIT + 1 / CAP  # 一顆佔掉的資源比例：聲道·tick 與格子
        self.sg = slot_gains()

    def project(self, A, value):
        """連續強度 A（單位：顆）→ 可行的整數解。每顆的優先度 = 它補上的響度 ÷ 它佔的資源。"""
        k, t = np.nonzero(A >= 0.5)
        n = np.minimum(np.round(A[k, t]), CAP).astype(int)
        u = np.repeat(k * self.T + t, n)
        m = np.concatenate([np.arange(c) for c in n]) if len(n) else np.zeros(0)
        kk = u // self.T
        # 疊 m 顆的響度 ∝ m^0.46（Zwicker：功率^0.23）
        pr = value[kk] * ((m + 1) ** 0.46 - m ** 0.46) / self.cost[kk]
        return _pack(u[np.argsort(-pr, kind="stable")], self.K, self.T, self.occ, self.snare, CAP, VOICE_LIMIT)

    def gains(self, Q):
        """Q 經 layout.assign 擺放後，每個 (k, t) 的平均距離增益（疊得多的先放近處）。"""
        return _gains(Q, np.concatenate([np.zeros((2, 1)), np.cumsum(self.sg, 1)], 1))

    def usage(self, A):
        """(每 tick 佔用聲道數, 每 tick 用掉的格子數)；A 可以是小數。"""
        c = np.concatenate([np.zeros((self.K, 1)), np.cumsum(A, 1)], 1)
        end = np.arange(1, self.T + 1)
        start = np.maximum(end[None] - self.occ[:, None], 0)
        used = A.sum(0)
        used[1::2] += A[self.snare][:, 0::2].sum(0)[:len(used[1::2])]
        return (c[:, end] - np.take_along_axis(c, start, 1)).sum(0), used

    def price(self, lv, ls):
        """聲道價 lv[t]、格子價 ls[t] → 在 t 觸發 k 一顆的總價。"""
        c = np.concatenate([[0], np.cumsum(np.concatenate([lv, np.zeros(self.occ.max() + 1)]))])
        t = np.arange(self.T)
        out = c[t[None] + self.occ[:, None]] - c[t][None] + ls[None]
        nxt = np.append(ls[1:], 0)
        out[np.ix_(self.snare, t[::2])] += nxt[::2]
        return out


# ---------------------------------------------------------------- 求解

class Problem:
    def __init__(self, target, samples, labels, T, seed=0):
        self.T, self.labels = T, labels
        self.waves = [samples.get(*lab) for lab in labels]
        self.r = Renderer(self.waves, T)
        self.c = Constraints(labels, [samples.ticks(*lab) for lab in labels], T)
        self.models = auditory_model()
        ref = np.zeros(self.r.n, np.float32)
        n = min(len(target), self.r.n)
        ref[:n] = target[:n]
        ref /= np.sqrt(np.mean(target ** 2)) + 1e-12
        with torch.no_grad():
            self.N = [m(torch.from_numpy(ref)) for m in self.models]
            # 每個音色單獨播放時的總響度：projection 的優先度用
            self.value = np.array([float(self.models[1](torch.from_numpy(
                np.pad(w, (0, 4096)) * 0.1)).sum()) for w in self.waves])
        self.norm = [float(N.sum()) for N in self.N]
        self.rng = np.random.default_rng(seed)

    def late(self):
        return self.rng.integers(0, JITTER, self.T)

    def loss(self, x, log_g, grad=True):
        """回傳 (loss, ∂/∂x, ∂/∂log_g)。"""
        xt = torch.from_numpy(x).requires_grad_(grad)
        lg = torch.tensor(float(log_g), requires_grad=grad)
        with torch.set_grad_enabled(grad):
            y = xt * torch.exp(lg)
            L = sum((m(y) - N).abs().sum() / s for m, N, s in zip(self.models, self.N, self.norm)) / len(self.N)
        if not grad:
            return float(L), None, None
        L.backward()
        return float(L.detach()), xt.grad.numpy(), float(lg.grad)

    def score(self, Q, log_g, draws=2):
        """整數解的實測 loss：固定幾組時序抖動取平均（不同解用同一組，才能互比）。"""
        X, rng = Q * self.c.gains(Q), np.random.default_rng(12345)
        return float(np.mean([self.loss(self.r.forward(X, rng.integers(0, JITTER, self.T)), log_g, False)[0]
                              for _ in range(draws)]))


def nmf_init(target, waves, T, iters=60, lmax=41, stack=5):
    """起點：混音的卷積 NMF。目標與字典都先補一個 tick 的靜音，字典才含有「起音前一幀」，
    否則分析窗跨過起音的能量會被解釋成提早一個 tick 的觸發。"""
    lmax = min(lmax, T)
    W = np.zeros((lmax, 128, len(waves)))
    for k, w in enumerate(waves):
        M = mel(np.concatenate([np.zeros(HOP), w, np.zeros(8192)]).astype(np.float32))[:, :lmax]
        W[:M.shape[1], :, k] = M.T
    V = mel(np.concatenate([np.zeros(HOP), target, np.zeros(8192)]).astype(np.float32))[:, :T]
    A = np.sqrt(conv_nmf(V, np.ascontiguousarray(W), iters=iters, verbose=False))
    A = np.pad(A, ((0, 0), (0, T - A.shape[1])))
    big = A[A > A.max() * 0.01]
    return A * stack / max(np.percentile(big, 99), 1e-9) if len(big) else A


def solve(target, samples, labels, relax=80, ramp=80, settle=20, mix_max=0.5, seed=0, verbose=True):
    """回傳 (Q 整數觸發矩陣 [音色, tick], 報告)。"""
    T = int(np.ceil(len(target) / HOP))
    if np.sqrt(np.mean(target ** 2)) < 1e-6:
        raise ValueError("音檔是靜音，沒有東西可以重建")
    p = Problem(target, samples, labels, T, seed)
    c = p.c
    a = nmf_init(target, p.waves, T)
    X0 = c.project(a, p.value)
    log_g = min(np.arange(-4, 3, 0.5), key=lambda g: p.score(X0, g, 1))
    best = (p.score(X0, log_g), X0, log_g)
    m, v, mg, vg = np.zeros_like(a), np.zeros_like(a), 0.0, 0.0
    lv, ls = np.zeros(T), np.zeros(T)
    lr0, lr1, b1, b2 = 0.1, 0.01, 0.9, 0.99
    total = relax + ramp + settle
    for it in range(1, total + 1):
        phase = float(np.clip((it - relax) / ramp, 0, 1))
        al = mix_max * phase
        if al > 0:
            Q = c.project(a, p.value)
            gain = c.gains(Q)
            X = (al * Q + (1 - al) * a) * gain
            want = al * np.where(a >= 0.5, np.round(a), 0) + (1 - al) * a
        else:
            gain = float(c.sg.mean())
            X, want = a * gain, a
        late = p.late()
        L, gx, gg = p.loss(p.r.forward(X, late), log_g)
        G = p.r.adjoint(gx, late) * gain
        # 對偶上升：超額的 tick 漲價、有餘裕的降價；價格以「目前一顆音的典型梯度」為單位
        uv, us = c.usage(want)
        unit = np.abs(G[want > 0]).mean() if (want > 0).any() else 0.0
        lv = np.maximum(lv + 0.3 * unit / c.occ.mean() * np.clip(uv / VOICE_LIMIT - 1, -0.3, 1), 0)
        ls = np.maximum(ls + 0.3 * unit * np.clip(us / CAP - 1, -0.3, 1), 0)
        G = G + c.price(lv, ls)
        m, v = b1 * m + (1 - b1) * G, b2 * v + (1 - b2) * G ** 2
        lr = lr0 * (lr1 / lr0) ** phase
        if it > relax + ramp:
            lr *= max(0.1, (total - it) / settle)
        a = np.maximum(a - lr * (m / (1 - b1 ** it)) /
                       (np.sqrt(v / (1 - b2 ** it)) + 0.3 * np.sqrt(v.mean()) + 1e-20), 0)
        mg, vg = 0.9 * mg + 0.1 * gg, 0.99 * vg + 0.01 * gg ** 2
        log_g -= 0.03 * (1 - 0.8 * al) * (mg / (1 - 0.9 ** it)) / (np.sqrt(vg / (1 - 0.99 ** it)) + 1e-9)
        if it == relax or (phase > 0.3 and it % 5 == 0):
            Q = c.project(a, p.value)
            sc = p.score(Q, log_g)
            if sc < best[0]:
                best = (sc, Q, log_g)
        if verbose and it % 40 == 0:
            print(f"  iter {it}/{total}: 感知誤差 {L:.4f}（目前最佳整數解 {best[0]:.4f}）", flush=True)
    sc, Q, log_g = best
    uv, us = c.usage(Q)
    return Q, {"perceptual_error": round(sc, 4), "hits": int(Q.sum()), "voices_peak": int(uv.max()),
               "slots_peak": int(us.max())}
