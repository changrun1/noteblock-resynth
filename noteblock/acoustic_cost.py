"""聲學代價。只吃「混音波形」和「歌曲目標」，不知道是哪種樂器發的聲，所以對所有樂器是同一把尺。

單位一律是 JND：1 JND = 某個聽覺通道的激發改變 1 dB（Zwicker 準則）。同一個 1 dB 換算出：
  擬合誤差／多餘聲音：特徵響度 N ∝ E^0.23 → 1 dB = 5.4% 響度
  抖動：峰谷差 1 dB = 調幅深度 m 5.75%（文獻的調幅門檻約 2–5%，這裡取較不敏感的一端）
三者都用「目標響度加權」平均，所以可以直接相加，沒有手調的權重，也沒有任何樂器專屬的項。
"""
import numpy as np
import torch
from .melody_first import FS, LEAD, Objective
hz = lambda m: 440 * 2 ** ((np.asarray(m, float) - 69) / 12)
from . import perceptual as pc                  # noqa: E402

SONE = 10 ** .023 - 1                                   # 1 dB ↔ 響度比例
M_JND = (10 ** .05 - 1) / (10 ** .05 + 1)               # 峰谷 1 dB ↔ 調幅深度


def runs(line, mn):
    """旋律線 → [(起, 迄, MIDI)]（10 ms 幀），只留夠長的。"""
    o, a = [], 0
    for i in range(1, len(line) + 1):
        if i == len(line) or not (line[i] == line[a]):
            if np.isfinite(line[a]) and i - a >= mn:
                o.append((a, i, float(line[a])))
            a = i
    return o


class Flutter(torch.nn.Module):
    """持續音裡每條旋律泛音的包絡起伏（約 6–33 Hz）和目標包絡差多少，換成 JND。
    目標自己的起伏（音節、咬字）要照樣做出來才是 0；重彈、拍頻造成的隨機起伏則全部算代價。"""
    WIN, HOP5, MA = 720, 120, 25                        # 30 ms 窗、5 ms 一幀、125 ms 滑動平均

    def __init__(self, ref, line, lead=0, H=10, fmax=5500.0, mn=20):
        """ref：目標混音（目標單位）。lead：輸入波形裡 tick 0 之前的樣本數。"""
        super().__init__()
        self.lead, self.seg = lead, []
        w = np.hanning(self.WIN + 1)[:-1]; tt = (np.arange(self.WIN) - self.WIN / 2) / FS
        for a, b, m in runs(line, mn):
            i = np.arange(a * 2 + 10, b * 2 - 4)        # 5 ms 幀：略過起音 50 ms 與結尾 20 ms
            f = hz(m) * np.arange(1, H + 1); f = f[f < fmax]
            if len(i) < 16:
                continue
            c = np.exp(-2j * np.pi * np.outer(f, tt)) * w * 2 / w.sum()
            self.seg.append((int(i[0]), len(i), torch.tensor(np.concatenate([c.real, c.imag]).T, dtype=torch.float32), len(f)))
        with torch.no_grad():
            A = self.env(torch.from_numpy(np.asarray(ref, np.float32)), 0)
            self.ref = [self.mod(q) for q in A]
            self.w = [q.pow(2).mean(0).pow(.23) * len(q) for q in A]      # 目標響度 × 時間
        self.tot = sum(float(q.sum()) for q in self.w)

    def env(self, x, lead=None):
        lead = self.lead if lead is None else lead
        x = torch.nn.functional.pad(x, (self.WIN, self.WIN + self.HOP5 * 40)); out = []
        for i, n, ker, H in self.seg:
            s = self.WIN + lead + i * self.HOP5 - self.WIN // 2
            q = x[s:s + (n - 1) * self.HOP5 + self.WIN].unfold(0, self.WIN, self.HOP5) @ ker
            out.append((q[:, :H].pow(2) + q[:, H:].pow(2) + 1e-14).sqrt())
        return out

    def mod(self, A):
        """包絡 [幀, 泛音] → 相對起伏 [泛音, 幀]（除以 125 ms 滑動平均再減 1）。"""
        k = torch.ones(1, 1, self.MA); p = self.MA // 2
        B = A.T[:, None]; n = torch.nn.functional.conv1d(torch.ones(1, 1, B.shape[2]), k, padding=p)
        return (B / (torch.nn.functional.conv1d(B, k, padding=p) / n + 1e-7) - 1)[:, 0]

    def err(self, A):
        return [((self.mod(q) - r).pow(2).mean(1) + 1e-8).sqrt() for q, r in zip(A, self.ref)]

    def forward(self, x):
        if not self.tot:
            return x.sum() * 0
        return sum((e * w).sum() for e, w in zip(self.err(self.env(x)), self.w)) / self.tot * 2 ** .5 / M_JND

    def split(self, A):
        """回報用：(和目標的起伏誤差 %, 與目標無關的起伏 %)。後者先扣掉和目標同步的部分。"""
        e = u = 0.0
        for q, r, w in zip(A, self.ref, self.w):
            m = self.mod(q); b = (m * r).sum(1) / (r.pow(2).sum(1) + 1e-9)
            e += float(((m - r).pow(2).mean(1).sqrt() * w).sum()); u += float(((m - b[:, None] * r).pow(2).mean(1).sqrt() * w).sum())
        return 100 * e / self.tot, 100 * u / self.tot


class Extra(torch.nn.Module):
    """目標裡沒有的聲音（別的音高、走音的泛音、噪聲、換音後還沒停的尾音）讓各聽覺通道多出多少響度，換成 JND。"""
    N, HP, TOL = 2048, 480, 10.0                        # 85 ms 窗、20 ms 一幀；目標泛音本身大小不合（10 dB 內）算擬合，不算在這裡

    def __init__(self, ref, voc, n, line, lead=0, w_voc=3.0):
        super().__init__()
        self.lead, self.win = lead, torch.hann_window(self.N)
        self.s = 1 / float(np.sqrt((np.pad(ref, (lead, n))[:n] ** 2).mean()))
        fc, W = pc._roex_bank(np.fft.rfftfreq(self.N, 1 / FS), fmax=11000.0)
        self.W = torch.tensor(W * 2 / (self.N * float((self.win ** 2).sum())) * 10 ** (pc.LEVEL_DB / 10), dtype=torch.float32)
        self.etq = torch.tensor(10 ** (np.minimum(pc._threshold_db(fc), 90) / 10), dtype=torch.float32)[:, None]
        fit = lambda y: torch.from_numpy((np.pad(y, (lead, n))[:n] * self.s).astype(np.float32))
        with torch.no_grad():
            P = self.power(fit(ref)); self.EM = self.W @ P; self.NM = self.loud(self.EM)
            nv = self.loud(self.W @ self.power(fit(voc)))
            self.weight = 1 + w_voc * (nv / (self.NM + .05 * self.NM.max() + 1e-12)).clamp(0, 1) ** 2
            D = torch.nn.functional.max_pool2d(P[None, None], (5, 3), 1, (2, 1))[0, 0]      # 容許 ±2 bin、±20 ms
            self.allow = D * 10 ** (self.TOL / 10) + 1e-9 * P.max()
        self.norm = max(float((self.NM * self.weight).sum()) * SONE, 1e-12)
        # 每幀屬於哪一種時刻：0 休止、1 換音／收尾後 200 ms 內、2 同一個音的持續段
        F = P.shape[1]; t = (np.arange(F) * self.HP - lead) / FS
        L = np.array([line[int(q * 100)] if 0 <= q * 100 < len(line) else np.nan for q in t]); self.zone = np.zeros(F, int)
        same = 0
        for i in range(F):
            same = same + 1 if i and (L[i] == L[i - 1] or (np.isnan(L[i]) and np.isnan(L[i - 1]))) else 0
            self.zone[i] = 1 if same < 10 else (0 if np.isnan(L[i]) else 2)

    def power(self, x):
        X = torch.stft(x, self.N, self.HP, window=self.win, center=True, pad_mode="constant", return_complex=True)
        return X.real ** 2 + X.imag ** 2

    def loud(self, E):
        return self.etq ** .23 * ((.5 + .5 * E / self.etq) ** .23 - .5 ** .23)

    def gain(self, x):
        """把渲染調到和目標一樣大聲的倍率。聽的人會自己調音量，噪音刺不刺耳是相對於音樂本身；盲聽校準（listened.py）也是音量對齊後量的。
        不傳梯度：避免求解器靠堆能量來稀釋噪音。"""
        return 1 / max(float((x.detach() * self.s).pow(2).mean().sqrt()), 1e-6)

    def forward(self, x, zones=False, g=None):
        E = self.W @ torch.relu(self.power(x * (self.s * (self.gain(x) if g is None else g))) - self.allow)
        d = (self.loud(self.EM + E) - self.NM) * self.weight
        if zones:
            q = d.sum(0).numpy() / self.norm
            return float(q.sum()), {z: float(q[self.zone == i].sum()) for i, z in enumerate(("休止", "換音後200ms", "持續段"))}
        return d.sum() / self.norm

def share(E, F, line):
    """旋律泛音（持續段）佔目標加權響度的比例 φ：抖動只發生在這些格子上。"""
    fc = np.array([]); from . import perceptual as pc
    fc, _ = pc._roex_bank(np.fft.rfftfreq(E.N, 1 / FS), fmax=11000.0); m = np.zeros(E.NM.shape, bool); fr = (np.arange(E.NM.shape[1]) * E.HP - E.lead) / FS
    for (i, n, ker, H), (a, b, p) in zip(F.seg, [q for q in runs(line, 20) if len(range(q[0] * 2 + 10, q[1] * 2 - 4)) >= 16]):
        t = (fr >= i * .005) & (fr <= (i + n) * .005)
        for h in range(1, H + 1):
            m[np.ix_(np.abs(fc - h * hz(p)) < .5 * pc._erb(h * hz(p)), t)] = True
    q = (E.NM * E.weight).numpy(); return float(q[m].sum() / max(q.sum(), 1e-12))

class Human(Objective):
    def __init__(self, *a, over=1.0, over_mod=1.0, **k):
        super().__init__(*a, **k)
        self.over, self.over_mod = over, over_mod

    def __call__(self, x, parts=False):
        L, out = 0.0, {}
        for i, (m, N, s) in enumerate(zip(self.models, self.N, self.share)):
            X = m(x); d = X - N
            e = d.abs() + (self.over if i < 3 else self.over_mod) * torch.relu(d)      # 多出來的比缺的更刺耳
            e = (e * self.W[i] if i < 3 else e).sum() / self.norm[i]
            out[("短窗", "長窗", "半音", "調變")[i]] = float((d.abs().mul(self.W[i] if i < 3 else 1).sum() / self.norm[i]).detach())
            L = L + s * e / sum(self.share)
            if i == 2:
                S = X
        if len(self.fr) and float(self.tm.sum()) > 0:
            on = S[self.p, self.fi]
            gap = torch.relu(0.9 * self.tm - on).sum() / self.tm.sum()
            c = (S * self.comp)[:, self.fi]
            off = (c.pow(8).sum(0) + 1e-9) ** (1 / 8)
            clash = torch.relu(self.margin * off - on).sum() / self.tm.sum()
            extra = (torch.relu(S - self.N[2]) * self.comp).sum() / self.norm[2]
            L = L + self.w_mel * (0.5 * gap + 0.35 * clash + 0.8 * extra)
            out |= {"旋律缺口": float(gap.detach()), "競爭": float(clash.detach()), "雜音高": float(extra.detach())}
        return (L, out) if parts else L



class Priced(Human):
    def __init__(self, voc, bed, line, n, **k):
        super().__init__(voc, bed, line, n, **k)
        ref = (voc + bed).astype(np.float32); self.F, self.E = Flutter(ref, line, LEAD), Extra(ref, voc, n, line, LEAD); self.phi = share(self.E, self.F, line)

    def __call__(self, x, parts=False, g=None):
        L, out = super().__call__(x, True); y = x / self.E.s; f, e = self.F(y), self.E(y, g=g); fit = float(L.detach())
        L = L + SONE * (self.phi * f + 4 * e); out |= {"擬合": fit / SONE, "抖動": float(f.detach()) * self.phi, "多餘": float(e.detach())}
        return (L, out) if parts else L
