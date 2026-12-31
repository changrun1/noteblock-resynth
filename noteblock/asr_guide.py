"""可懂度引導：看目前的音符盒成品，算出哪些頻帶、哪個方向的誤差最傷可懂度，讓搜尋把有限的聲道花在那裡。

兩種訊號：本機 Whisper 編碼器聽到的特徵和原聲差多少（離線、免費）、人耳可懂度指標 ESTOI 的包絡相關。
搜尋的目標仍是「頻譜像原聲」：每格的代價由 w·|d| 變成 w'·|d| + 傾斜·d（|傾斜| ≤ c·w'），最小值還是 d = 0，
所以不會長出只騙得過 Whisper 的對抗樣本。
"""
import librosa
import numpy as np
import torch

from .search import spectrum

FS, MELS = 16000, 80


def envelope_score(P, R, band=5, n=38, step=4, drop_db=40.0):
    """人耳可懂度（ESTOI 的作法）：每 380 ms 一段，各頻帶的振幅包絡先沿時間、再沿頻率正規化，和原聲求相關。0..1 越高越好。
    P、R：成品與原聲的 Mel 功率 [幀, mel]（torch）；每 band 個 Mel 帶併成一帶；原聲安靜的段落不算。"""
    b = lambda x: x[:, :x.shape[1] // band * band].reshape(len(x), -1, band).sum(2).add(1e-10).sqrt()
    X, Y = b(R).unfold(0, n, step), b(P).unfold(0, n, step)  # [段, 帶, 幀]
    e = X.pow(2).sum((1, 2))
    loud = e > e.max() * 10 ** (-drop_db / 10)

    def norm(z):
        for d in (2, 1):
            z = z - z.mean(d, keepdim=True)
            z = z / (z.norm(dim=d, keepdim=True) + 1e-8)
        return z

    return (norm(X[loud]) * norm(Y[loud])).sum((1, 2)).mean() / n


class Guide:
    """給 search() 的 guide 參數：每一輪搜尋前呼叫一次，回傳 (權重, 傾斜)。"""

    def __init__(self, y, render, times, frames, model="small", ear=1.0, mix=0.5, tilt=0.8, draws=3, smooth=(2, 1), seed=0):
        """y：16 kHz 原聲；render(P, log_g, rng) → 16 kHz 波形（含客戶端時序抖動，已對齊目標時間軸）；
        times(幀數)、frames：目標時間軸每一幀（10 ms）對應的原聲時刻、總幀數。
        model：Whisper 模型，None 或沒安裝時只用人耳指標；ear：人耳梯度相對於 Whisper 梯度的比重；
        mix：權重裡引導佔多少；tilt：不對稱程度；draws：每次對幾種播放時序取平均；smooth：權重往鄰近幾幀、幾個頻帶取平均。"""
        self.render, self.ear, self.mix, self.tilt, self.draws, self.smooth = render, ear, mix, tilt, draws, smooth
        self.rng, self.F = np.random.default_rng(seed), frames
        self.fb = librosa.filters.mel(sr=FS, n_fft=400, n_mels=MELS).T  # 和 Whisper 的前端相同
        P = torch.from_numpy(spectrum(y, 400, times(frames), frames) @ self.fb)
        self.ref, self.net, self.parts = P, None, self._split(P.sum(1).numpy())
        if model:
            try:
                import whisper
            except ImportError:
                print("沒裝 openai-whisper，只用人耳指標引導（辨識率會差一些）", flush=True)
            else:
                self.net = whisper.load_model(model, device="cpu").float().eval().requires_grad_(False).encoder
                with torch.no_grad():
                    self.h = [self._hear(P[a:b]) for a, b in self.parts]

    @staticmethod
    def _split(e, size=2900):
        """[(起, 迄)] 幀；超過 Whisper 的 30 秒窗就切在安靜處。"""
        cuts, a = [], 0
        while len(e) - a > size:
            b = a + size // 2 + int(np.convolve(e[a + size // 2:a + size], np.ones(10), "same").argmin())
            cuts.append((a, b))
            a = b
        return cuts + [(a, len(e))]

    def _hear(self, P):
        """功率 Mel [幀, mel] → 編碼器特徵（正規化和 whisper.log_mel_spectrogram 相同）。"""
        x = torch.log10(torch.nn.functional.pad(P.T, (0, 3000 - len(P))).clamp_min(1e-10))
        return self.net(((torch.maximum(x, x.max() - 8) + 4) / 4)[None])

    def grad(self, P, log_g):
        """→ d(可懂度損失)/d(ln Mel 功率) [幀, mel]，以及 (特徵差異, 人耳可懂度)。"""
        g, rep = np.zeros((2, self.F, MELS)), np.zeros(2)
        for _ in range(self.draws):
            L = torch.log(torch.from_numpy(spectrum(self.render(P, log_g, self.rng), 400, None, self.F) @ self.fb).clamp_min(1e-10)).requires_grad_(True)
            far = L.sum() * 0
            if self.net:
                for (a, b), h in zip(self.parts, self.h):
                    far = far + (1 - torch.cosine_similarity(self._hear(L[a:b].exp()), h, -1)).mean()
            near = envelope_score(L.exp(), self.ref)
            for i, q in enumerate((far, -near)):
                g[i] += torch.autograd.grad(q, L, retain_graph=not i)[0].numpy()
            rep += float(far.detach()) / self.draws, float(near.detach()) / self.draws
        s = np.abs(g).sum((1, 2))
        return (g[0] / s[0] if s[0] else 0) + self.ear * g[1] / s[1], rep

    def __call__(self, P, log_g, wt):
        g, rep = self.grad(P, log_g)
        w, tl = wt.copy(), np.zeros_like(wt)
        n = min(len(g), len(wt))
        g, w0 = g[:n], wt[:n, :MELS]
        s = np.abs(g)
        for ax, r in enumerate(self.smooth):  # 單點梯度很吵，權重取鄰近平均
            s = sum(np.roll(s, d, ax) for d in range(-r, r + 1)) / (2 * r + 1)
        s = np.minimum(s, np.quantile(s, 0.995))
        k = self.mix * w0.sum() / s.sum()
        w[:n, :MELS] = (1 - self.mix) * w0 + k * s
        lim = self.tilt * w[:n, :MELS]
        tl[:n, :MELS] = np.clip(self.tilt * k * g, -lim, lim)
        return w.astype(np.float32), tl.astype(np.float32), f"特徵差異 {rep[0]:.4f}，人耳可懂度 {rep[1]:.3f}"
