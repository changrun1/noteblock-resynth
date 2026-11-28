"""把聲音拆成音符盒的觸發序列。

1. 稀疏卷積 NMF（功率域、KL 散度、L1 稀疏）：以遊戲音色的完整時間頻譜當固定字典，
   全域求每個（樂器, 音高）在每個 tick 的觸發強度。
2. 人聲旋律（pYIN）→ harp 主旋律，長音每 2 tick 重彈。
3. 依優先順序（旋律 → 人聲 → 伴奏）把強度量化成整數次數，
   同時遵守每 tick 名額、每音疊加上限、遊戲同時發聲上限。
"""
import librosa
import numpy as np

from .config import CAP, CHANNELS, GAME_INSTRUMENTS, HOP, MAX_STACK, SR

N_FFT = 4096
LMAX = 40  # 模板最長 40 tick（2 秒）
MELFB = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=128, fmin=30, fmax=11025)
# note 0 對應的 MIDI 音高（F#），用於把旋律放到樂器音域
BASE_MIDI = {"harp2": 54, "bit": 54, "banjo": 54, "pling": 54, "iron_xylophone": 54, "guitar": 42,
             "flute": 66, "bell": 78, "icechime": 78, "xylobone": 78, "cow_bell": 66, "bassattack": 30,
             "didgeridoo": 30}


def mel(y):
    """功率 Mel 頻譜，幀 = 1 tick、不置中（第 0 幀對齊起音）。"""
    return librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=128,
                                          fmin=30, fmax=11025, power=2, center=False)


def build_templates(samples):
    """回傳 labels [(樂器, note)] 與字典 W，形狀 (LMAX, 128, K)。"""
    labels, W = [], []
    for inst in GAME_INSTRUMENTS:
        for n in range(25):
            y = np.concatenate([samples.get(inst, n), np.zeros(4096)])
            M = mel(y)[:, :LMAX]
            pad = np.zeros((M.shape[0], LMAX))
            pad[:, :M.shape[1]] = M
            W.append(pad)
            labels.append((inst, n))
    W = np.stack(W, axis=2)
    return labels, np.ascontiguousarray(W.transpose(1, 0, 2))


def _approx(W, H):
    L, M, K = W.shape
    T = H.shape[1]
    out = np.zeros((M, T))
    for l in range(L):
        out[:, l:] += W[l] @ H[:, :T - l]
    return out


def conv_nmf(V, W, iters=200, l1=0.3, verbose=True):
    """V ≈ Σ_l W_l · H(t-l)，H ≥ 0；KL 散度乘法更新，l1 是相對平均分母的稀疏懲罰。"""
    L, M, K = W.shape
    T = V.shape[1]
    H = np.full((K, T), 1e-2)
    denom = np.zeros((K, T))
    ones = np.ones((M, T))
    for l in range(L):
        denom[:, :T - l] += W[l].T @ ones[:, l:]
    denom += l1 * denom.mean()
    for it in range(iters):
        Lam = _approx(W, H) + 1e-9
        R = V / Lam
        num = np.zeros((K, T))
        for l in range(L):
            num[:, :T - l] += W[l].T @ R[:, l:]
        H *= num / denom
        if verbose and it % 50 == 0:
            kl = (V * np.log((V + 1e-9) / Lam) - V + Lam).sum()
            print(f"  iter {it}: KL={kl:.1f}", flush=True)
    return H


def nmf_gain(audio, W, iters=200, l1=0.3):
    """振幅域的觸發強度 G = sqrt(H)（功率域模型，振幅疊加用平方根）。"""
    V = mel(np.concatenate([audio, np.zeros(4096)]))
    return np.sqrt(conv_nmf(V, W, iters=iters, l1=l1))


def joint_scale(*Gs, pct=99):
    """多個來源共用一個尺度：把整體第 pct 百分位的強度對應到 MAX_STACK 次。"""
    tot = np.sqrt(sum(G ** 2 for G in Gs))
    return MAX_STACK / max(np.percentile(tot[tot > tot.max() * 0.01], pct), 1e-9)


def melody(vocals, T):
    """pYIN 抓人聲音高（半音），回傳 (midi 或 nan, rms)。"""
    f0, voiced, prob = librosa.pyin(vocals, fmin=80, fmax=1100, sr=SR, frame_length=4096,
                                    hop_length=HOP, center=False)
    midi = np.where(voiced & (prob > 0.3), np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))), np.nan)
    m = midi.copy()
    for i in range(1, len(m) - 1):  # 3 幀中值平滑
        w = midi[i - 1:i + 2]
        if np.isfinite(w).sum() >= 2:
            m[i] = np.nanmedian(w)
    rms = librosa.feature.rms(y=vocals, frame_length=4096, hop_length=HOP, center=False)[0]
    n = min(T, len(m), len(rms))
    return m[:n], rms[:n]


def lead_matrix(midi, rms, labels, inst="harp2", retrig=2, max_hits=4):
    """旋律 → 觸發矩陣：換音時觸發，同一個音持續時每 retrig tick 再彈；次數隨人聲響度。"""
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
            Q[idx[(inst, n)], t] = int(np.clip(np.round(max_hits + (db[t] - ref) / 6), 1, max_hits))
            last, since = n, 0
    return Q


def allocate(wants, T, voice_len, cap=CAP, max_voices=CHANNELS):
    """依優先順序把連續強度量化成整數次數。
    每 tick ≤ cap 個方塊、每音 ≤ MAX_STACK 次、同時發聲 ≤ max_voices（每個音佔聲道到音檔播完）。"""
    outs = [np.zeros_like(w) for w in wants]
    release = np.zeros(T + 400, int)
    active = 0
    for t in range(T):
        active -= release[t]
        left = min(cap, max_voices - active)
        for w, q in zip(wants, outs):
            col = np.minimum(w[:, t], MAX_STACK)
            while left > 0:
                k = np.argmax(col - q[:, t])
                if col[k] - q[k, t] < 0.5:
                    break
                q[k, t] += 1
                left -= 1
                active += 1
                release[t + voice_len[k]] += 1
    return outs


def to_commands(Q, labels):
    cmds = []
    for t in range(Q.shape[1]):
        for k in np.nonzero(Q[:, t])[0]:
            inst, note = labels[k]
            cmds += [{"tick": int(t), "instrument": inst, "note": int(note)}] * int(Q[k, t])
    return cmds
