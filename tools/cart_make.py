"""整首歌 → 礦車版音符盒：分離好的音軌一路做到 notes.json 與遊戲音效預覽。之後用 cart_build.py 建存檔、cart_check.py 離線驗證。

    python tools/cart_make.py prep   <dir> --stems <含 vocals.wav、background.wav 的資料夾>
    python tools/cart_make.py solve  <dir> [--workers 4 --threads 2 --gain -2.6]     可中斷續跑，14 個視窗約 25 分鐘
    python tools/cart_make.py merge  <dir>                                            → <dir>/notes.json
    python tools/cart_make.py render <dir>                                            → <dir>/preview.wav（遊戲的 OpenAL、移動中的聽者）
"""
import argparse
import os
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
from noteblock import cart_song as cs  # noqa: E402


def ticks(work):
    return int(np.ceil(len(np.load(work / "prep.npz")["g"]) / cs.HOP))


def solve(d, a):
    """開 a.workers 個程序分頭解視窗；上次中斷留下的鎖先清掉。"""
    w = d / "work"
    for lock in w.glob("win_*.lock"):
        if not lock.with_suffix(".npz").exists():
            lock.unlink()
    ps = [subprocess.Popen([sys.executable, __file__, "worker", str(d), "--threads", str(a.threads), "--gain", str(a.gain)],
                           stdout=open(w / f"solve_{i + 1}.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT) for i in range(a.workers)]
    codes = [p.wait() for p in ps]
    assert not any(codes), f"求解程序異常結束 {codes}，看 {w}/solve_*.log"


def merge(d, a):
    from noteblock.game import Samples
    from noteblock.openal import note_waves
    w = d / "work"
    hall, P, V, cut = cs.merge(w, ticks(w))
    if not (P >= 0).any():
        raise ValueError("No playable notes generated")
    P, before, after = cs.stereo(hall, P, note_waves(cs.LABELS, Samples(), cs.FS))
    notes = hall.notes(P, cs.LABELS)
    reps = [json.loads(str(np.load(f)["rep"])) for f in sorted(w.glob("win_??.npz"))]
    rep = {"notes": len(notes), "cut_for_voices": cut, "voices_peak": int(V.max()), "voices_mean": round(float(V[:hall.T].mean()), 1), "per_tick_max": int((P >= 0).sum(1).max()),
           "lr_imbalance": [round(before, 3), round(after, 3)], "windows": [{k: r[k] for k in ("loss", "notes", "voices_peak")} for r in reps]}
    (d / "notes.json").write_text(json.dumps({"ticks": hall.T, "minecraft_version": a.version, "report": rep, "notes": notes}), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


def render(d, a):
    import soundfile as sf
    from noteblock.cart_hall import ear_track
    from noteblock.game import Samples
    z = json.loads((d / "notes.json").read_text(encoding="utf-8"))
    y, lost, peak = cs.play(z["notes"], Samples(), ear_track(z["ticks"]), seed=a.seed, stop=z["ticks"])
    top = max(float(np.abs(y).max()), 1e-12)
    sf.write(d / "preview.wav", y * (0.97 / top), 44100, subtype="PCM_16")
    rms = np.sqrt((y ** 2).mean(0))
    # 音符的增益是 3.0 × 音量滑桿（超過 1 就截到 1），所以滑桿 = 1 / (3 × 峰值) 時剛好不削波
    print(json.dumps({"seconds": round(len(y) / 44100, 2), "notes": len(z["notes"]), "dropped": lost, "channels_peak": peak, "peak_at_full_gain": round(top, 3),
                      "slider_percent_no_clip": int(100 / (3 * top)), "right_minus_left_dB": round(float(20 * np.log10(rms[1] / rms[0])), 2)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prep", "solve", "worker", "merge", "render"))
    ap.add_argument("dir")
    ap.add_argument("--stems")
    ap.add_argument("--song", help="Audio file (Demucs will prepare stems)")
    ap.add_argument("--version", help="Installed Minecraft Java version; default 1.20.1")

    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gain", type=float, default=-2.6, help="ln(目標波形 ÷ 遊戲增益)：越小音符越多越滿")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.workers < 1 or a.threads < 1:
        ap.error("workers and threads must be positive")
    d, t = Path(a.dir).resolve(), time.time()
    (d / "work").mkdir(parents=True, exist_ok=True)
    meta = d / "work/version.json"
    previous = json.loads(meta.read_text()) if meta.exists() else None
    a.version = a.version or (previous["version"] if previous else "1.20.1")
    if previous and previous["version"] != a.version:
        ap.error("Use a fresh output directory when changing Minecraft version")
    os.environ["NOTEBLOCK_MC_VERSION"] = a.version
    instruments = cs.configure(a.version)
    settings = {"version": a.version, "instruments": instruments}
    if previous and previous != settings:
        ap.error("Sound bank changed; use a fresh output directory")
    meta.write_text(json.dumps(settings))
    if a.step == "prep":
        if a.song:
            from noteblock.separate import separate
            a.stems = d / "stems"
            separate(Path(a.song), a.stems)
        if not a.stems:
            ap.error("prep requires --song or --stems")
        print("調音偏差 %.3f 半音" % cs.prep(a.stems, d / "work/prep.npz")[0])
    elif a.step == "worker":
        cs.work_loop(d / "work", a.gain, a.threads)
    else:
        {"solve": solve, "merge": merge, "render": render}[a.step](d, a)
    if a.step != "worker":
        print(f"{a.step} 完成，{time.time() - t:.0f} 秒")


if __name__ == "__main__":
    main()
