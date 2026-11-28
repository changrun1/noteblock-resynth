"""一首歌做到底：人聲分離 → 求解 → datapack → 遊戲內模擬 → 對比音檔（→ 安裝進世界）。

    python -m noteblock.make_song --song 小幸運
    python -m noteblock.make_song --song Summer --instrumental
    python -m noteblock.make_song --song 小幸運 --install 新的世界3

有人聲：harp 主旋律 → 人聲 NMF → 伴奏 NMF ×0.7，依序分名額（「人聲優化版」）
純樂器：整首混音做 NMF
輸出：
  output/song/<歌>_v2/          G.npz（NMF 快取）、minecraft_commands.json、report.json
  output/datapack_v2_<歌>/      music_pack（datapack）、placements.json
  output/compare/v2電路/        <歌>_原曲.wav、<歌>_音符盒v2遊戲內.wav、<歌>_AB_原曲→音符盒_三段.wav
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import layout, simulate, solver
from .config import OUTPUT, SR
from .game import Samples
from .separate import load_mix, load_stems, song_key

SAVES = Path(os.environ.get("APPDATA", "")) / ".minecraft" / "saves"


def solve(song, instrumental=False, bg_weight=0.7):
    name = song_key(song)
    if instrumental:
        mix = load_mix(song)
        v = b = None
    else:
        v, b = load_stems(song)
        mix = v + b
    samples = Samples()
    labels, W = solver.build_templates(samples)
    work = OUTPUT / "song" / f"{name}_v2"
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "G.npz"
    old_cache = OUTPUT / "song" / f"{name}_nmf_vocal" / "G_cache.npz"  # 舊版流程留下的快取
    if not cache.exists() and old_cache.exists() and not instrumental:
        cache = old_cache
    if cache.exists():
        z = np.load(cache)
        Gv, Gb = z["Gv"], z["Gb"]
    elif instrumental:
        print("NMF（整首）...", flush=True)
        Gb = solver.nmf_gain(mix, W)
        Gv = np.zeros_like(Gb)
        np.savez(cache, Gv=Gv, Gb=Gb)
    else:
        print("NMF（人聲）...", flush=True)
        Gv = solver.nmf_gain(v, W)
        print("NMF（伴奏）...", flush=True)
        Gb = solver.nmf_gain(b, W)
        np.savez(cache, Gv=Gv, Gb=Gb)
    T = Gb.shape[1]
    sc = solver.joint_scale(Gv, Gb)
    Gv, Gb = Gv * sc, Gb * sc
    vlen = np.array([samples.ticks(*lab) for lab in labels])
    if instrumental:
        Q = solver.allocate([Gb], T, vlen)[0]
    else:
        midi, rms = solver.melody(v, T)
        L = solver.lead_matrix(midi, rms, labels)
        L = np.pad(L, ((0, 0), (0, max(0, T - L.shape[1]))))[:, :T]
        Q = sum(solver.allocate([L, Gv, Gb * bg_weight], T, vlen))
    cmds = solver.to_commands(Q, labels)
    json.dump(cmds, open(work / "minecraft_commands.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(cmds)} hits", flush=True)
    return cmds, mix, samples, work


def preview(song, placements, mix, samples, work, n_hits):
    y, st = simulate.render(placements, samples)
    y = y[:len(mix)]
    m = simulate.compare(mix, y)
    print("metrics", m, st, flush=True)
    out = OUTPUT / "compare" / "v2電路"
    out.mkdir(parents=True, exist_ok=True)
    org, ys = simulate.loudness_normalize(mix), simulate.loudness_normalize(y)
    sf.write(out / f"{song}_原曲.wav", org, SR)
    sf.write(out / f"{song}_音符盒v2遊戲內.wav", ys, SR)
    gap, seq, dur = np.zeros(int(0.6 * SR), np.float32), [], len(mix) / SR
    for frac in (0.2, 0.45, 0.7):
        s0, s1 = int(frac * dur * SR), int((frac * dur + 12) * SR)
        seq += [org[s0:s1], gap, ys[s0:s1], gap, gap]
    sf.write(out / f"{song}_AB_原曲→音符盒_三段.wav", np.concatenate(seq), SR)
    json.dump({"metrics": m, "stats": st, "hits": n_hits}, open(work / "report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def install(song, world):
    """把 datapack 裝進世界；原本的 music_pack 先備份到 saves_backup。遊戲開著的話之後要 /reload。"""
    src = OUTPUT / f"datapack_v2_{song}" / "music_pack"
    dst = SAVES / world / "datapacks" / "music_pack"
    if dst.exists():
        bak = SAVES.parent / "saves_backup" / f"{world}_music_pack_{time.strftime('%Y%m%d_%H%M%S')}"
        bak.parent.mkdir(exist_ok=True)
        shutil.move(str(dst), str(bak))
        print(f"原本的 datapack 備份到 {bak}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    print(f"已安裝到 {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--song", required=True, help="歌名（對應 music/<歌名>.mp4/mp3/wav 等）或音檔路徑")
    ap.add_argument("--instrumental", action="store_true", help="純樂器：不跑 Demucs、不抓人聲旋律")
    ap.add_argument("--bg", type=float, default=0.7, help="伴奏權重（有人聲時）")
    ap.add_argument("--no-preview", action="store_true", help="不做模擬與對比音檔")
    ap.add_argument("--install", metavar="世界名稱", action="append", default=[], help="裝進這個世界（可重複）")
    a = ap.parse_args()
    name = song_key(a.song)
    cmds, mix, samples, work = solve(a.song, a.instrumental, a.bg)
    placements = layout.write_datapack(cmds, OUTPUT / f"datapack_v2_{name}")
    if not a.no_preview:
        preview(name, placements, mix, samples, work, len(cmds))
    for w in a.install:
        install(name, w)


if __name__ == "__main__":
    main()
