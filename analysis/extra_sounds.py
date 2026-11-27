"""評估「音符盒以外、紅石可觸發的音效」加進字典後有沒有幫助。

做法：在 ceiling.py 的功率域稀疏卷積 NMF 字典裡加入額外音效，
用與音符盒相同的限制（整數次數、每 tick 14/15 個）量化後，
以遊戲行為「隨機變體 + 隨機音高」渲染，跟只用音符盒的結果比較。

音效的音量/音高模型：
- sounds.json 的 volume/pitch/weight 照實讀取。
- 程式碼層的音量與隨機音高是依我對原始碼的理解（未進遊戲驗證）：
  生物頭經音符盒播放 volume 3、pitch 1；門/活板門/柵欄門 pitch U(0.9,1.0)；
  活塞 volume 0.5、extend pitch U(0.6,0.85)、contract U(0.6,0.75)；
  發射器 click pitch 1.0、fail 1.2、射箭 1.2；鐘 volume 2；TNT pitch 1。
"""
import argparse
import json
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import ceiling
import mc_sim
from mc_sim import SR, Samples, compare

ceiling.POWER = 2
ASSETS = Path(os.environ["APPDATA"]) / ".minecraft" / "assets"
RNG = np.random.default_rng(0)

HEADS = [("head_zombie", "entity.zombie.ambient", 3.0, (1, 1)),
         ("head_skeleton", "entity.skeleton.ambient", 3.0, (1, 1)),
         ("head_wither_skeleton", "entity.wither_skeleton.ambient", 3.0, (1, 1)),
         ("head_piglin", "entity.piglin.ambient", 3.0, (1, 1)),
         ("head_ender_dragon", "entity.ender_dragon.ambient", 3.0, (1, 1)),
         ("head_creeper", "entity.creeper.primed", 3.0, (0.5, 0.5))]
DOOR = (0.9, 1.0)
MECH = [(f"mech_{e.split('.')[1]}_{e.split('.')[2]}", e, 1.0, DOOR) for e in [
    "block.wooden_door.open", "block.wooden_door.close", "block.iron_door.open", "block.iron_door.close",
    "block.wooden_trapdoor.open", "block.wooden_trapdoor.close", "block.iron_trapdoor.open", "block.iron_trapdoor.close",
    "block.fence_gate.open", "block.fence_gate.close", "block.cherry_wood_door.open", "block.bamboo_wood_door.open",
    "block.nether_wood_door.open", "block.cherry_wood_trapdoor.open", "block.bamboo_wood_trapdoor.open",
    "block.nether_wood_trapdoor.open", "block.bamboo_wood_fence_gate.open", "block.cherry_wood_fence_gate.open",
    "block.nether_wood_fence_gate.open"]] + [
    ("mech_piston_extend", "block.piston.extend", 0.5, (0.6, 0.85)),
    ("mech_piston_contract", "block.piston.contract", 0.5, (0.6, 0.75)),
    ("mech_dispenser_click", "block.dispenser.dispense", 1.0, (1.0, 1.0)),
    ("mech_dispenser_fail", "block.dispenser.fail", 1.0, (1.2, 1.2)),
    ("mech_dispenser_arrow", "block.dispenser.launch", 1.0, (1.2, 1.2)),
    ("mech_bell", "block.bell.use", 2.0, (1.0, 1.0)),
    ("mech_tnt", "entity.tnt.primed", 1.0, (1.0, 1.0))]


class Assets:
    def __init__(self, index):
        self.obj = json.load(open(ASSETS / "indexes" / f"{index}.json"))["objects"]
        self.sounds = json.load(open(self._path("minecraft/sounds.json"), encoding="utf-8"))
        self.cache = {}

    def _path(self, key):
        h = self.obj[key]["hash"]
        return ASSETS / "objects" / h[:2] / h

    def ogg(self, name):
        if name not in self.cache:
            y, sr = sf.read(self._path(f"minecraft/sounds/{name}.ogg"))
            if y.ndim > 1:
                y = y.mean(1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            self.cache[name] = y.astype(np.float32)
        return self.cache[name]

    def variants(self, event):
        out = []
        for e in self.sounds[event]["sounds"]:
            if isinstance(e, str):
                e = {"name": e}
            if e.get("type") == "event":
                sub = self.variants(e["name"])
                out += [(n, p * e.get("pitch", 1), v * e.get("volume", 1), w) for n, p, v, w in sub]
            else:
                out.append((e["name"], e.get("pitch", 1.0), e.get("volume", 1.0), e.get("weight", 1)))
        return out


class Event:
    """一個可觸發音效：隨機變體 + 隨機音高。"""
    def __init__(self, assets, label, event, code_vol, prange):
        self.label, self.assets, self.prange = label, assets, prange
        self.vars = assets.variants(event)
        self.code_vol = code_vol
        w = np.array([v[3] for v in self.vars], float)
        self.w = w / w.sum()

    def render(self, variant=None, pitch=None):
        i = RNG.choice(len(self.vars), p=self.w) if variant is None else variant
        name, jp, jv, _ = self.vars[i]
        p = RNG.uniform(*self.prange) if pitch is None else pitch
        gain = min(1.0, self.code_vol * jv)
        y = self.assets.ogg(name)
        return gain * librosa.resample(y, orig_sr=SR * p * jp, target_sr=SR)

    def template(self):
        acc, n = None, 0
        pitches = np.linspace(*self.prange, 3) if self.prange[0] != self.prange[1] else [self.prange[0]]
        for i in range(len(self.vars)):
            for p in pitches:
                y = np.concatenate([self.render(i, p), np.zeros(4096)])
                M = ceiling.mel(y)[:, :ceiling.LMAX]
                pad = np.zeros((M.shape[0], ceiling.LMAX))
                pad[:, :M.shape[1]] = M
                acc = pad * self.w[i] if acc is None else acc + pad * self.w[i]
                n += 1
        return acc * len(self.vars) / n


class NoiseAtom:
    """對照組：每次觸發都是新的隨機白噪音爆音（指數衰減），用來檢驗「只是填頻段」的效果。"""
    def __init__(self, label, decay_s, lowpass=None):
        self.label, self.decay, self.lp = label, decay_s, lowpass

    def render(self):
        n = int(min(2.0, self.decay * 5) * SR)
        y = RNG.standard_normal(n) * np.exp(-np.arange(n) / (self.decay * SR))
        if self.lp:
            from scipy.signal import butter, sosfilt
            y = sosfilt(butter(4, self.lp, fs=SR, output="sos"), y)
        return (0.3 * y).astype(np.float32)

    def template(self):
        acc = 0
        for _ in range(8):
            M = ceiling.mel(np.concatenate([self.render(), np.zeros(4096)]))[:, :ceiling.LMAX]
            pad = np.zeros((M.shape[0], ceiling.LMAX))
            pad[:, :M.shape[1]] = M
            acc = acc + pad / 8
        return acc


def note_atoms(game, instruments):
    labels, W, rend = [], [], []
    for inst in instruments:
        for n in range(25):
            y = game.get(inst, n)
            M = ceiling.mel(np.concatenate([y, np.zeros(4096)]))[:, :ceiling.LMAX]
            pad = np.zeros((M.shape[0], ceiling.LMAX))
            pad[:, :M.shape[1]] = M
            W.append(pad)
            labels.append(f"nb_{inst}_{n:02d}")
            rend.append(lambda y=y: y)
    return labels, W, rend


class TrumpetSamples(Samples):
    """26.1+ 的小號音色，從新版 asset index 讀。"""
    def __init__(self, assets):
        super().__init__("game")
        self.assets = assets

    def get(self, inst, note):
        key = (inst, note)
        if key not in self.cache:
            rate = 2 ** ((note - 12) / 12)
            y = self.assets.ogg(f"note/{inst}")
            self.cache[key] = librosa.resample(y, orig_sr=SR * rate, target_sr=SR).astype(np.float32)
        return self.cache[key]


def run(ref, groups, iters, l1, rng_seed=0):
    labels, W, rend, group_of = [], [], [], []
    for gname, (lab, Wg, rg) in groups.items():
        labels += lab
        W += Wg
        rend += rg
        group_of += [gname] * len(lab)
    W = np.ascontiguousarray(np.stack(W, axis=2).transpose(1, 0, 2))
    V = ceiling.mel(np.concatenate([ref, np.zeros(4096)]))
    H = ceiling.conv_nmf(V, W, iters=iters, l1=l1)
    G = np.sqrt(H)
    thr = G.max() * 0.01
    scale = 5.0 / max(np.percentile(G[G > thr], 99), 1e-9)
    Q = ceiling.quantize(G * scale, 5, per_tick=(mc_sim.EVEN_MAX, mc_sim.ODD_MAX))
    global RNG
    RNG = np.random.default_rng(rng_seed)
    out = np.zeros(len(ref) + 3 * SR)
    energy = {g: 0.0 for g in groups}
    for t in range(Q.shape[1]):
        for k in np.nonzero(Q[:, t])[0]:
            for _ in range(int(Q[k, t])):
                y = rend[k]()
                s = t * ceiling.HOP
                e = min(len(out), s + len(y))
                out[s:e] += y[:e - s]
            energy[group_of[k]] += Q[k, t] ** 2 * float(W[:, :, k].sum())
    tot = sum(energy.values())
    y = out[:len(ref)].astype(np.float32)
    used = {g: round(e / tot, 3) for g, e in energy.items()}
    top = {}
    for k in np.argsort(-(Q ** 2).sum(1) * W.sum((0, 1)))[:8]:
        if Q[k].sum() > 0:
            top[labels[k]] = int(Q[k].sum())
    return y, compare(ref, y), used, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", default="光年之外")
    ap.add_argument("--target", default="mix", choices=["mix", "vocals"])
    ap.add_argument("--config", default="nb", help="nb | nb+heads | nb+mech | nb+all | nb+trumpet")
    ap.add_argument("--start", type=float, default=60)
    ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--l1", type=float, default=0.3)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    sep = mc_sim.ROOT / "output" / "separated" / a.song
    v, _ = librosa.load(sep / "vocals.wav", sr=SR)
    b, _ = librosa.load(sep / "background.wav", sr=SR)
    n = min(len(v), len(b))
    s0, s1 = int(a.start * SR), int((a.start + a.dur) * SR)
    ref = (v[:n] + b[:n] if a.target == "mix" else v[:n])[s0:s1]

    game = Samples("game")
    groups = {"noteblock": note_atoms(game, ceiling.GAME_INSTRUMENTS)}
    old = Assets(5)
    if "heads" in a.config or "all" in a.config:
        ev = [Event(old, *h) for h in HEADS]
        groups["heads"] = ([e.label for e in ev], [e.template() for e in ev], [e.render for e in ev])
    if "mech" in a.config or "all" in a.config:
        ev = [Event(old, *m) for m in MECH]
        groups["mech"] = ([e.label for e in ev], [e.template() for e in ev], [e.render for e in ev])
    if "noise" in a.config:
        ev = [NoiseAtom(f"noise_{d}_{lp}", d, lp) for d in (0.05, 0.2, 0.6) for lp in (None, 3000)]
        groups["noise"] = ([e.label for e in ev], [e.template() for e in ev], [e.render for e in ev])
    if "trumpet" in a.config:
        ts = TrumpetSamples(Assets(30))
        groups["trumpet"] = note_atoms(ts, ["trumpet", "trumpet_exposed", "trumpet_weathered", "trumpet_oxidized"])

    y, m, used, top = run(ref, groups, a.iters, a.l1, rng_seed=a.seed)
    out_dir = mc_sim.ROOT / "output" / "analysis" / a.song / "extra"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.target}_{a.config}{a.suffix}"
    sf.write(out_dir / f"{tag}.wav", y / max(np.abs(y).max(), 1e-9) * 0.9, SR)
    rep = {"target": a.target, "config": a.config, "metrics": m, "energy_share": used, "top_atoms": top}
    json.dump(rep, open(out_dir / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("RESULT", json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
