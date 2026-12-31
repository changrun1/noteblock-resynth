"""礦車版的離線檢查，不開遊戲：原版限制、礦車物理、逐 tick 紅石模擬。

    python tools/cart_check.py output/let-it-go-cart     整首成品（讀 notes.json，約 2–4 分鐘）
    python tools/cart_check.py --stress 90               每一格都塞滿的壓力測試，連播兩次（不需要音樂）

模擬是決定性的：播完若每格方塊、紅石粉、中繼器、鐵軌都和按下按鈕前相同，重播就必然和第一次一樣。
"""
import argparse
import os
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import hall_check as hc  # noqa: E402
from cart_build import parse  # noqa: E402
from noteblock import cart_hall as ch  # noqa: E402
from noteblock.config import GAME_INSTRUMENTS, MAX_DIST  # noqa: E402
from noteblock.game import Samples  # noqa: E402


def stress(T, seed=0):
    H, rng, out = ch.CartHall(T), np.random.default_rng(seed), []
    other = [i for i in GAME_INSTRUMENTS if i != "snare"]
    for t in range(T):
        for (x, y, z, g), k in zip(H.slots[t].tolist(), H.kind[t]):
            if k < 2:
                out.append({"tick": t, "x": x, "y": y, "z": z, "seg": g, "instrument": "snare" if k == 1 else other[rng.integers(len(other))], "note": int(rng.integers(25))})
    return out


def limits(notes, B, T):
    """原版限制；除了最後兩項，全部應為 0。"""
    s, v, sx = Samples(), np.zeros(T + 80, int), ch.ear_track(T) + ch.LAG
    for n in notes:
        v[n["tick"]:n["tick"] + s.ticks(n["instrument"], n["note"]) + 1] += 1
    feet = [((n["x"] + .5 - sx[n["tick"]]) ** 2 + (n["y"] + .5 - ch.FEET) ** 2 + (n["z"]) ** 2) ** .5 for n in notes]
    return {"位置重複": len(notes) - len({(n["x"], n["y"], n["z"]) for n in notes}), "上方不是空氣": sum((n["x"], n["y"] + 1, n["z"]) in B for n in notes),
            "沙子沒支撐": sum(n["instrument"] == "snare" and (n["x"], n["y"] - 2, n["z"]) not in B for n in notes), "音高超出": sum(not 0 <= n["note"] <= 24 for n in notes),
            "指令方塊": sum("command" in b for b in B.values()), "超過48格": sum(d >= MAX_DIST for d in feet), "最遠格數": round(max(feet), 1), "同時發聲上限(可用247)": int(v.max())}


def cart(T):
    """聽者（客戶端畫面位置）相對波前的距離；全程應幾乎不變。"""
    ear, C = ch.ear_track(T), ch.cells(T)
    lead = np.array([C[t // 2][0] + .5 - ear[t] for t in range(T)])
    w = lead[:T // 30 * 30].reshape(-1, 30).mean(1)              # 波前每 30 gt 一個週期
    x = ch.ride(ch.rails(T), ch.FIRST + T + 400, launch=ch.LAUNCH)
    return {"波前領先耳朵_格(平均,最小,最大)": [round(float(q), 2) for q in (lead.mean(), lead.min(), lead.max())], "整首漂移_格": float(f"{w[-1] - w[min(4, len(w) - 1)]:.1e}"),
            "巡航_格每gt": round(float(np.median(np.diff(x[ch.FIRST:ch.FIRST + T]))), 4), "終點x": round(x[-1], 2)}


def redstone(notes, T, runs, log=print):
    B = {p: parse(b) for p, b in ch.blocks(notes, T).items()}
    B = {p: v for p, v in B.items() if v[0] != "rail"}
    s, t1 = hc.Sim(dict(B)), time.time()
    for p in s.on:                                            # 紅石塊供電的鐵軌一開始就是亮的
        if B[p][0] == "powered_rail":
            s.on[p] = s.powered(p)
    base, out = dict(s.on), []
    for _ in range(runs):
        t0 = s.t
        s.played.clear(), s.rail.clear(), s.press((ch.START + 2, ch.RAIL_Y + 1, 1))
        while not s.idle():
            s.step()
            if (s.t - t0) % 1000 == 0:
                log(f"  模擬到 {s.t - t0} gt（{time.time() - t1:.0f} 秒）", flush=True)
        off = Counter()
        for n in notes:
            ts = s.played.get((n["x"], n["y"], n["z"]), [])
            off[ts[0] - t0 - n["tick"] if len(ts) == 1 else f"響{len(ts)}次"] += 1
        out.append({"按下到響−歌曲tick": dict(off), "完全復位": B == s.B and s.on == base and not any(s.dust.values()), "總長gt": s.t - t0,
                    "起點鐵軌供電gt": [t - t0 for t, q, on in s.rail if on and q[0] == ch.START]})
    return {"方塊": len(B), "結果": out, "通過": all(list(r["按下到響−歌曲tick"]) == [ch.FIRST] and r["完全復位"] for r in out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--stress", type=int)
    a = ap.parse_args()
    if a.stress:
        T, notes = a.stress, stress(a.stress)
    else:
        z = json.loads((Path(a.dir) / "notes.json").read_text(encoding="utf-8"))
        os.environ["NOTEBLOCK_MC_VERSION"] = z.get("minecraft_version", "1.20.1")
        T, notes = z["ticks"], z["notes"]
    say = lambda k, v: print(json.dumps({k: v}, ensure_ascii=False, default=lambda q: q.item()), flush=True)
    say("音符", {"顆數": len(notes), "tick": T, "秒": T / 20})
    if not a.stress:                                          # 塞滿時必然超過聲道，壓力測試只看電路
        say("限制", limits(notes, ch.blocks(notes, T), T))
    say("礦車", cart(T))
    r = redstone(notes, T, 2 if a.stress else 1)
    say("紅石", r)
    sys.exit(not r["通過"])


if __name__ == "__main__":
    main()
