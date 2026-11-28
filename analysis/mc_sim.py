"""Minecraft 音符盒遊戲內播放模擬 + 與原曲比對。

把 minecraft_commands.json 依照遊戲實際行為渲染成音訊，分階段疊加限制，
量化每一層造成的還原度損失。

遊戲行為模型（Java 1.20.x）：
- 音色：sounds.json 中 harp -> note/harp2、bass -> note/bassattack，其他同名。
- 音高：OpenAL AL_PITCH = 2^((n-12)/12)，是重取樣（變調同時變長短），不是 librosa 的保長變調。
- 音量：音符盒 volume=3.0，增益夾在 [0,1]，所以 >1 只拉長距離；線性衰減 gain = 1 - d/48。
  伺服器只把 48 格內的聲音送給玩家。
- 同時發聲上限：靜態音源池 247 個，滿了新聲音直接不播。
- 紅石：主線紅石粉從中繼器出來強度 15，每格 -1，偶數 tick 只有 z=1..14 的音符盒會被觸發；
  奇數 tick 由紅石塊驅動，z=-1..-15。
"""
import argparse
import heapq
import json
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 44100
TICK = 0.05
ROOT = Path(__file__).resolve().parent.parent
NOTE_DIR = ROOT / "minecraft" / "sounds" / "note"
LIB_DIR = ROOT / "library"
GAME_FILE = {"harp": "harp2", "bass": "bassattack"}  # 其他樂器同名
MAX_DIST = 48.0
CHANNELS = 247
EVEN_MAX, ODD_MAX = 14, 15


class Samples:
    def __init__(self, mode):
        self.mode = mode  # "library" 或 "game"
        self.cache = {}
        self.raw = {}

    def get(self, inst, note):
        key = (inst, note)
        if key in self.cache:
            return self.cache[key]
        if self.mode == "library":
            y, _ = sf.read(LIB_DIR / inst / f"note_{note:02d}.wav")
        else:
            name = GAME_FILE.get(inst, inst)
            if name not in self.raw:
                y0, sr0 = sf.read(NOTE_DIR / f"{name}.ogg")
                if y0.ndim > 1:
                    y0 = y0.mean(1)
                if sr0 != SR:
                    y0 = librosa.resample(y0, orig_sr=sr0, target_sr=SR)
                self.raw[name] = y0
            rate = 2 ** ((note - 12) / 12)
            y = librosa.resample(self.raw[name], orig_sr=SR * rate, target_sr=SR)
        if y.ndim > 1:
            y = y.mean(1)
        self.cache[key] = y.astype(np.float32)
        return self.cache[key]


def block_positions(commands):
    """依 generate_datapack.py 的佈局算出每個 hit 的方塊座標與在該 tick 的序號。"""
    by_tick = defaultdict(list)
    for c in commands:
        by_tick[c["tick"]].append(c)
    out = []
    for t, notes in by_tick.items():
        odd = (t % 2 == 1)  # t_main 從 -2 起跳步長 2：偶數 tick 直連，奇數 tick = t_main+3
        for i, c in enumerate(notes):
            if odd:
                base_x = t - 3 + 2
                pos = (base_x + 1.5, -0.5, -(i + 1) + 0.5)
            else:
                base_x = t + 2
                pos = (base_x + 1.5, 4.5, (i + 1) + 0.5)
            out.append((t, c, i, odd, pos))
    out.sort(key=lambda x: x[0])
    return out


def listener_pos(t, mode):
    eye_y = 7 + 1.62  # 站在 y=6 玻璃走道上
    if mode == "follow":   # 理想情況：玩家以 20 格/秒 跟著訊號移動
        return (t + 3.0, eye_y, 0.5)
    if mode == "static":   # 站在起點不動
        return (2.5, eye_y, 0.5)
    return None


def render(commands, samples, redstone=False, channels=False, listener=None, layer=None):
    hits = block_positions(commands)
    n_ticks = max(c["tick"] for c in commands) + 1
    out = np.zeros(int(n_ticks * TICK * SR) + 3 * SR, dtype=np.float64)
    active = []  # (end_sample)
    stats = defaultdict(int)
    for t, c, i, odd, pos in hits:
        if layer and c.get("layer") != layer:
            continue
        stats["total"] += 1
        if redstone and i >= (ODD_MAX if odd else EVEN_MAX):
            stats["dropped_redstone"] += 1
            continue
        gain = 1.0
        if listener:
            lp = listener_pos(t, listener)
            d = float(np.linalg.norm(np.subtract(pos, lp)))
            if d >= MAX_DIST:
                stats["out_of_range"] += 1
                continue
            gain = 1.0 - d / MAX_DIST
        y = samples.get(c["instrument"], c["note"])
        start = int(round(t * TICK * SR))
        if channels:
            while active and active[0] <= start:
                heapq.heappop(active)
            if len(active) >= CHANNELS:
                stats["dropped_channels"] += 1
                continue
            heapq.heappush(active, start + len(y))
        end = min(len(out), start + len(y))
        out[start:end] += gain * y[: end - start]
        stats["played"] += 1
    return out.astype(np.float32), dict(stats)


def render_placements(placements, samples, cam_dx=-0.25, cam_y=7.0, channels=True):
    """v2 佈局：依實際方塊位置與鏡頭（每 gt 前進 1.5 格）算距離衰減。"""
    n_ticks = max(p["tick"] for p in placements) + 1
    out = np.zeros(int(n_ticks * TICK * SR) + 3 * SR)
    active, st = [], defaultdict(int)
    for p in sorted(placements, key=lambda q: q["tick"]):
        t = p["tick"]
        d = np.sqrt((p["x"] + 0.5 - (1.5 * t + cam_dx)) ** 2 + (p["y"] + 0.5 - cam_y) ** 2 + (p["z"]) ** 2)
        gain = max(0.0, 1 - d / MAX_DIST)
        y = samples.get(p["instrument"], p["note"])
        start = int(round(t * TICK * SR))
        if channels:
            while active and active[0] <= start:
                heapq.heappop(active)
            if len(active) >= CHANNELS:
                st["dropped_channels"] += 1
                continue
            heapq.heappush(active, start + len(y))
        out[start:start + len(y)] += gain * y
        st["played"] += 1
    return out.astype(np.float32), dict(st)


# ---------- metrics ----------
def _mel(y):
    return librosa.feature.melspectrogram(y=y, sr=SR, n_fft=4096, hop_length=2205,
                                          n_mels=128, fmin=30, fmax=11025, power=1)


def compare(ref, syn):
    n = min(len(ref), len(syn))
    ref, syn = ref[:n], syn[:n]
    R, S = _mel(ref), _mel(syn)
    # 整體響度對齊（遊戲裡玩家可調音量，比的是形狀不是絕對大小）
    S = S * (np.sqrt((R ** 2).sum()) / max(np.sqrt((S ** 2).sum()), 1e-12))
    active = R.sum(0) > R.sum(0).max() * 1e-3
    floor = R.max() * 1e-4
    lr, ls = 20 * np.log10(np.maximum(R, floor)), 20 * np.log10(np.maximum(S, floor))
    lsd = np.sqrt(((lr - ls) ** 2).mean(0))[active].mean()

    def cos(A, B):
        num = (A * B).sum(0)
        den = np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-12
        return (num / den)[active].mean()

    Cr = librosa.feature.chroma_stft(S=np.abs(librosa.stft(ref, n_fft=4096, hop_length=2205)) ** 2, sr=SR)
    Cs = librosa.feature.chroma_stft(S=np.abs(librosa.stft(syn, n_fft=4096, hop_length=2205)) ** 2, sr=SR)
    m = min(Cr.shape[1], Cs.shape[1], R.shape[1])
    active = active[:m]
    er = 20 * np.log10(np.maximum(R.sum(0), floor))[:m]
    es = 20 * np.log10(np.maximum(S.sum(0), floor))[:m]
    env = np.corrcoef(er[active], es[active])[0, 1]
    return {
        "log_mel_dist_dB": round(float(lsd), 2),
        "mel_cosine": round(float(cos(R[:, :m], S[:, :m])), 3),
        "chroma_cosine": round(float(cos(Cr[:, :m], Cs[:, :m])), 3),
        "envelope_corr": round(float(env), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--commands")
    ap.add_argument("--preview")
    ap.add_argument("--save-wav", action="store_true")
    a = ap.parse_args()

    sep = ROOT / "output" / "separated" / a.song
    vocals, _ = librosa.load(sep / "vocals.wav", sr=SR)
    bg, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(vocals), len(bg))
    ref = vocals[:n] + bg[:n]
    cmd_path = Path(a.commands) if a.commands else ROOT / "output" / "song" / f"{a.song}_vocal_optimized" / "minecraft_commands.json"
    commands = json.load(open(cmd_path, encoding="utf-8"))
    out_dir = ROOT / "output" / "analysis" / a.song
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    shift = int(7.3 * SR)
    results["baseline_unrelated(原曲錯開7.3秒)"] = (compare(ref[shift:], ref[:-shift]), {})
    prev = Path(a.preview) if a.preview else cmd_path.parent / "synthesized.wav"
    if prev.exists():
        p, _ = librosa.load(prev, sr=SR)
        results["P_preview(你當初聽的 synthesized.wav)"] = (compare(ref, p), {})

    lib, game = Samples("library"), Samples("game")
    stages = [
        ("S1_指令+字典音色(假設)", dict(samples=lib)),
        ("S2_+遊戲真實音色與重取樣變調", dict(samples=game)),
        ("S3_+紅石粉15格限制", dict(samples=game, redstone=True)),
        ("S4_+247同時發聲上限", dict(samples=game, redstone=True, channels=True)),
        ("S5a_+距離衰減(玩家20格/秒跟飛)", dict(samples=game, redstone=True, channels=True, listener="follow")),
        ("S5b_+距離衰減(站在起點)", dict(samples=game, redstone=True, channels=True, listener="static")),
    ]
    for name, kw in stages:
        y, st = render(commands, **kw)
        peak = float(np.abs(y).max())
        results[name] = (compare(ref, y), {**st, "peak": round(peak, 1)})
        if a.save_wav:
            sf.write(out_dir / f"{name.split('_')[0]}.wav", y / max(peak, 1e-9) * 0.9, SR)
        print(name, results[name], flush=True)

    # 分層：人聲層 vs 人聲音軌、背景層 vs 背景音軌（S4 條件）
    for layer, target in (("vocal", vocals[:n]), ("bg", bg[:n])):
        y, st = render(commands, game, redstone=True, channels=True, layer=layer)
        results[f"layer_{layer}_vs_{layer}_stem(S4)"] = (compare(target, y), st)
        print(layer, results[f"layer_{layer}_vs_{layer}_stem(S4)"], flush=True)

    json.dump({k: {"metrics": v[0], "stats": v[1]} for k, v in results.items()},
              open(out_dir / "sim_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n%-40s %8s %7s %7s %7s" % ("stage", "LSD dB", "melcos", "chroma", "env"))
    for k, (m, _) in results.items():
        print("%-40s %8.2f %7.3f %7.3f %7.3f" % (k, m["log_mel_dist_dB"], m["mel_cosine"], m["chroma_cosine"], m["envelope_corr"]))


if __name__ == "__main__":
    main()
