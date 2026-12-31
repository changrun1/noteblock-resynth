"""說話大廳：聽者站著不動、全程只靠紅石的音符盒電路幾何（播放時沒有任何指令）。

聽者站在中央走廊（z = -1..1）。兩側各一面牆：左牆（z<0）響偶數 tick，右牆（z>0）響奇數 tick。
每面牆有一條中繼器主線在 |z|=2，沿 x 每 3 格一段、每段 2 gt，走到底就上升 3 格折返（蛇行）。
每一段往外伸出一根「肋骨」：紅石粉在石頭上，兩側貼著音符盒；每 15 格經過一個中繼器（再晚 2 gt）。

    肋骨剖面（往 |z| 方向看）        一根肋骨（往外）
      空  粉  空   ← Y+1            |z| = 2  主線
      音  石  音   ← Y              |z| = 3..15   第 0 節：第 t 個 tick
      底  .   底   ← Y-1            |z| = 17..31  第 1 節：t+2（16 是中繼器）
                                    |z| = 33..47  第 2 節：t+4（32 是中繼器）

所以每個 tick 都有 0.0x～0.9 的各種距離可選：音量完全由「放在哪裡」決定（gain = 1 - d/48）。
所有方塊都在聽者 48 格內，聽者不必移動；按鈕脈衝走過之後整個電路自己復位，可以重複播放。
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import MAX_DIST
from .layout import INSTRUMENT_BLOCK

PITCH_X, PITCH_Y = 3, 3
SEGS = ((3, 15), (17, 31), (33, 47))  # 每一節的 |z| 範圍；第 s 節比主線晚 2s gt
EYE = 1.62
PAN = 0.1913  # 立體聲解碼的前後差，用遊戲附的 OpenAL Soft 1.21.1 量到：正前方 +1.5 dB、正後方 -1.8 dB
FACE = {(1, 0): "west", (-1, 0): "east", (0, 1): "north", (0, -1): "south"}  # 訊號前進方向 → 中繼器 facing（= 輸入端）


class Hall:
    """n_ticks 個 tick 的蛇行路徑與每個 tick 的可用格子。座標：聽者腳下方塊 = (0, 0, 0)，耳朵在 (0.5, 1.62, 0.5)。"""

    def __init__(self, n_ticks):
        self.T = n_ticks
        n = (n_ticks + 1) // 2 + 1
        r = 6.0
        while True:
            cells = self._path(r)
            if len(cells) >= n:
                break
            r += 0.5
        self.radius = r
        extra = len(cells) - n
        self.cells = cells[extra // 2: extra // 2 + n]  # (x0, Y, 前進方向)：第 i 段
        self.slots = [self._tick_slots(t) for t in range(n_ticks)]

    @staticmethod
    def _path(r):
        """半徑 r 的圓盤內由下往上蛇行。相鄰兩列共用轉彎那一端的 x。"""
        rows = np.arange(-int(r // PITCH_Y), int(r // PITCH_Y) + 1)
        half = lambda l: np.sqrt(max(r ** 2 - (l * PITCH_Y) ** 2, 0)) / PITCH_X
        cells, d = [], 1
        a = -int(round(half(rows[0])))
        for i, l in enumerate(rows):
            nxt = rows[min(i + 1, len(rows) - 1)]
            b = d * max(int(round((half(l) + half(nxt)) / 2)), 0)
            b = b if (b - a) * d >= 0 else a
            for c in range(a, b + d, d):
                cells.append((c * PITCH_X, int(l) * PITCH_Y + 1, d))
            a, d = b, -d
        return cells

    def _tick_slots(self, t):
        """[(x, y, z, 增益, 節)]，由大聲到小聲。"""
        side, out = (-1, 1)[t % 2], []
        for s, (z0, z1) in enumerate(SEGS):
            i = t // 2 - s
            if i < 0:
                continue
            x0, y, _ = self.cells[i]
            for z in range(z0, z1 + 1):
                for dx in (-1, 1):
                    p = (x0 + dx, y, side * z)
                    feet = np.sqrt((p[0]) ** 2 + (p[1] + 0.5) ** 2 + p[2] ** 2)
                    g = gain(p)
                    if feet < MAX_DIST - 0.5 and g > 0.004:
                        out.append((*p, g, s))
        return sorted(out, key=lambda q: -q[3])

    def kinds(self, n_sand=6):
        """[T, 格]：0 一般、1 可放沙子（snare 的樂器方塊會掉落，下面一層同一格必須空著讓給支撐）、2 因此保留不用。
        每個 tick 均勻挑 n_sand 個距離當沙子格；下面那格屬於另一個 tick，預先保留，求解時各 tick 就互不影響。"""
        J = max(len(s) for s in self.slots)
        K = np.full((self.T, J), 2, np.int64)
        where = {}
        for t, s in enumerate(self.slots):
            K[t, :len(s)] = 0
            for j, q in enumerate(s):
                where[q[:3]] = (t, j)
        for t, s in enumerate(self.slots):
            got = 0
            for c in (np.arange(3 * n_sand) * 7 % (3 * n_sand)):  # 打散順序，讓選到的距離分布均勻
                j = int(c * len(s) / (3 * n_sand))
                below = where.get((s[j][0], s[j][1] - PITCH_Y, s[j][2]))
                if got < n_sand and K[t, j] == 0 and (below is None or K[below] == 0):
                    K[t, j] = 1
                    if below is not None:
                        K[below] = 2
                    got += 1
        return K

    def notes(self, P, labels):
        """求解結果 P [T, 格] → 每顆音符盒 [{tick, x, y, z, instrument, note}]。"""
        out = []
        for t, j in zip(*np.nonzero(P >= 0)):
            x, y, z, _, seg = self.slots[t][j]
            inst, note = labels[P[t, j]]
            out.append({"tick": int(t), "x": int(x), "y": int(y), "z": int(z), "seg": int(seg), "instrument": inst, "note": int(note)})
        return out

    # ---------------------------------------------------------------- 電路

    def blocks(self, notes):
        """音符盒列表 → 整個電路的方塊 {(x, y, z): 方塊狀態}。"""
        B = {}

        def put(p, b):
            assert B.get(p, b) == b, f"方塊衝突 {p}: {B[p]} / {b}"
            B[p] = b

        def dust(x, y, z, base="stone"):
            put((x, y - 1, z), base)
            put((x, y, z), "redstone_wire")

        def rep(x, y, z, way, delay=1):
            """way：訊號前進方向 (dx, dz)。中繼器的 facing 是輸入端，也就是前進方向的反面。"""
            put((x, y - 1, z), "stone")
            put((x, y, z), f"repeater[delay={delay},facing={FACE[way]}]")

        last = max(n["tick"] for n in notes) // 2
        far = defaultdict(int)  # (第幾段, 側) → 肋骨要伸到多遠
        for n in notes:
            side = 1 if n["z"] > 0 else -1
            i = n["tick"] // 2 - n["seg"]
            assert self.cells[i][1] == n["y"] and abs(n["x"] - self.cells[i][0]) == 1 and side == (-1, 1)[n["tick"] % 2]
            far[i, side] = max(far[i, side], abs(n["z"]))
            p = (n["x"], n["y"], n["z"])
            blk = INSTRUMENT_BLOCK[n["instrument"]].removeprefix("minecraft:")
            if blk == "sand":
                put((p[0], p[1] - 2, p[2]), "glass")
            put((p[0], p[1] - 1, p[2]), blk)
            put(p, f"note_block[note={n['note']}]")
        # 主線與肋骨
        for i, (x0, y, d) in enumerate(self.cells[:last + 1]):
            for s in (-1, 1):
                dust(x0, y + 1, 2 * s)
                for z in range(3, far[i, s] + 1):
                    rep(x0, y + 1, z * s, (0, s)) if z in (SEGS[0][1] + 1, SEGS[1][1] + 1) else dust(x0, y + 1, z * s)
                if i == last:
                    continue
                if self.cells[i + 1][1] == y:
                    rep(x0 + d, y + 1, 2 * s, (d, 0))
                    dust(x0 + 2 * d, y + 1, 2 * s)
                else:  # 走到底：在走廊側爬三階紅石粉，中繼器掉頭進上一層
                    dust(x0 + d, y + 1, 2 * s)
                    dust(x0 + d, y + 2, s)
                    dust(x0 + 2 * d, y + 3, s)
                    dust(x0 + 2 * d, y + 4, 2 * s)
                    rep(x0 + d, y + 4, 2 * s, (-d, 0))
        for flat in range(40):  # 走線樓梯不能碰到任何一列盡頭的爬升段：撞到就先平走一格再下去
            wires, C = self._start(flat), dict(B)
            near = [(x, y + k, z + s) for (x, y, z), b in wires.items() if b == "redstone_wire" and z == 0 for k in (-1, 0, 1) for s in (-1, 1)]
            if all(C.get(p, w) == w for p, w in wires.items()) and not any(B.get(q) == "redstone_wire" for q in near):
                C.update(wires)
                for (x, y, z), b in wires.items():  # 活塞會被上方兩格的充能方塊撐住（準連接），上一列主線的支撐要改成不導電的
                    if b.startswith("sticky_piston") and C.get((x, y + 2, z)) == "stone":
                        C[x, y + 2, z] = "glass"
                return C
        raise ValueError("找不到不衝突的按鈕走線")

    def _start(self, flat=0):
        """按鈕 → 走廊中間的紅石粉樓梯 → 起點。左線 8 gt（中繼器 4 檔）、右線 9 gt：
        兩顆黏性活塞接力推紅石塊。第一塊在方塊實體階段落地，所以第二顆活塞要到下一個 gt 才動，剛好差 1 gt。"""
        W = {}

        def put(p, b):
            assert W.get(p, b) == b, f"走線衝突 {p}: {W[p]} / {b}"
            W[p] = b

        def dust(x, y, z):
            put((x, y - 1, z), "stone")
            put((x, y, z), "redstone_wire")

        def rep(x, y, z, way, delay=1):
            put((x, y - 1, z), "stone")
            put((x, y, z), f"repeater[delay={delay},facing={FACE[way]}]")

        x_a, y_b, d = self.cells[0]
        y_b += 1
        for x in (-1, 0, 1):  # 聽者的位置：三格寬的小隔間
            put((x, -1, 0), "smooth_quartz")
            for y in (0, 1, 2):
                for z in (-1, 1):
                    put((x, y, z), "glass")
        for y in (0, 1):
            put((-2, y, 0), "glass"), put((2, y, 0), "glass")
        put((0, 0, 0), "stone_button[face=floor,facing=north]")
        x, y, run = 0, -2, 0  # 這一段的中繼器都開 4 檔當引信：按下後約 2 秒才開始，來得及抬頭
        dust(x, y, 0)
        rep(x - d, y, 0, (-d, 0), 4)
        x -= 2 * d
        dust(x, y, 0)
        while y > y_b or flat:
            x, y, flat, run = x - d, y - (flat == 0), max(flat - 1, 0), run + 1
            dust(x, y, 0)
            if run % 11 == 0:  # 平的一段放中繼器，把強度補滿
                rep(x - d, y, 0, (-d, 0), 4)
                x -= 2 * d
                dust(x, y, 0)
        rep(x - d, y, 0, (-d, 0), 4)
        x -= 2 * d
        xs = list(range(x, x_a - 10 * d, -d))
        for i, q in enumerate(xs):  # 轉角後左線還有 9 格紅石粉，所以最後一個中繼器離轉角不能超過 6 格
            rep(q, y, 0, (-d, 0), 4) if len(xs) - i == 6 else dust(q, y, 0)
        x -= len(xs) * d
        for z in range(-2, 3):
            dust(x, y, z)
        # 右線（奇數 tick）
        rep(x + d, y, 2, (d, 0))
        f = "east" if d > 0 else "west"
        for o, b in ((2, f"sticky_piston[facing={f}]"), (3, "redstone_block"), (5, f"sticky_piston[facing={f}]"), (6, "redstone_block")):
            put((x + o * d, y, 2), b)
        # 左線（偶數 tick）
        for i in range(1, 8):
            dust(x + i * d, y, -2)
        rep(x + 8 * d, y, -2, (d, 0), 4)
        rep(x + 8 * d, y, 2, (d, 0), 1)
        for n, q in enumerate(range(x + 9 * d, x_a, d)):
            for z in (-2, 2):
                rep(q, y, z, (d, 0)) if n % 12 == 11 or q == x_a - d else dust(q, y, z)
        return W


def gain(p):
    """方塊座標 → 聽者聽到的增益（左右耳平均，不分方向的聲音 = 1）：線性距離衰減 × OpenAL 立體聲聲像。
    聽者面向北（-z）。前方的方位角在立體聲輸出會被放大 1.5 倍，所以斜前方比正前方小聲一點。"""
    x, y, z = p[0], p[1] + 0.5 - EYE, p[2]
    d = np.sqrt(x * x + y * y + z * z)
    az = abs(np.arctan2(x, -z))
    az = min(az * 1.5, np.pi / 2) if az < np.pi / 2 else az
    return (1 - d / MAX_DIST) * (1 + PAN * np.cos(az) * np.hypot(x, z) / d)


NS = "speech"


def write_datapack(blocks, out_dir, notes=None, pack_format=15):
    """方塊 → 可安裝的 datapack（只有建造函式；蓋好後沒有任何指令方塊、排程或 tick 函式）。
    /function speech:build：以玩家腳下那格為聽音位置，把整個電路蓋在四周，蓋完把玩家放回原位；
    /function speech:clear：站在聽音位置執行，拆除。"""
    out_dir = Path(out_dir)
    dp = out_dir / "speech_pack"
    if dp.exists():
        shutil.rmtree(dp)
    fd = dp / "data" / NS / ("function" if pack_format >= 45 else "functions")
    fd.mkdir(parents=True)
    (dp / "pack.mcmeta").write_text(json.dumps({"pack": {"pack_format": pack_format, "description": "Note block speech (redstone only)"}}), encoding="utf-8")
    lo = [min(p[i] for p in blocks) - 1 for i in range(3)]
    hi = [max(p[i] for p in blocks) + 1 for i in range(3)]

    def order(b):  # 先放支撐與樂器方塊，再放紅石，最後放會因鄰居變化而動作的東西
        n = b.split("[")[0]
        return {"redstone_wire": 1, "note_block": 2, "repeater": 3, "sticky_piston": 4, "redstone_block": 5, "stone_button": 6}.get(n, 0)

    # 沿 z 連續同樣的方塊合併成 fill
    cmds = []
    by = defaultdict(list)
    for (x, y, z), b in blocks.items():
        by[order(b), b, x, y].append(z)
    for (o, b, x, y), zs in sorted(by.items(), key=lambda q: (q[0][0], q[0][3], q[0][2], q[0][1])):
        zs = sorted(zs)
        a = zs[0]
        for q, n in zip(zs, zs[1:] + [None]):
            if n != q + 1:
                cmds.append(f"setblock ~{x} ~{y} ~{q} minecraft:{b}" if a == q else f"fill ~{x} ~{y} ~{a} ~{x} ~{y} ~{q} minecraft:{b}")
                a = n
    slabs = [f"fill ~{x} ~{y} ~{lo[2]} ~{min(x + 15, hi[0])} ~{min(y + 15, hi[1])} ~{hi[2]} minecraft:air"
             for y in range(lo[1], hi[1] + 1, 16) for x in range(lo[0], hi[0] + 1, 16)]
    at = f"execute at @e[type=marker,tag={NS}_origin,limit=1] run"
    area = f"~{lo[0]} ~{lo[2]} ~{hi[0]} ~{hi[2]}"
    wait = ["scoreboard players set #ok speech_build 1"] + [
        f"execute at @e[type=marker,tag={NS}_origin,limit=1] unless loaded ~{x} ~ ~{z} run scoreboard players set #ok speech_build 0"
        for x in sorted({*range(lo[0], hi[0], 15), hi[0]}) for z in sorted({*range(lo[2], hi[2], 15), hi[2]})]

    def write(name, lines):
        (fd / f"{name}.mcfunction").write_text("\n".join(lines) + "\n", encoding="utf-8")

    chunks = [cmds[i:i + 6000] for i in range(0, len(cmds), 6000)]
    write("build", [f"kill @e[type=marker,tag={NS}_origin]", f"execute align xyz run summon marker ~ ~ ~ {{Tags:[\"{NS}_origin\"]}}",
                    "scoreboard objectives add speech_build dummy", f"tag @a remove {NS}_owner", f"tag @s add {NS}_owner",
                    f"{at} forceload add {area}", f"schedule function {NS}:wait 10t"])
    write("wait", wait + [f"execute if score #ok speech_build matches 1 run function {NS}:clear_area",
                          f"execute if score #ok speech_build matches 1 run schedule function {NS}:b0 2t",
                          f"execute if score #ok speech_build matches 0 run schedule function {NS}:wait 5t"])
    write("clear_area", [f"{at} {c}" for c in slabs])
    for i, c in enumerate(chunks):
        write(f"b{i}_raw", c)
        write(f"b{i}", [f"{at} function {NS}:b{i}_raw"] + ([f"schedule function {NS}:b{i + 1} 1t"] if i + 1 < len(chunks) else [
            f"{at} forceload remove {area}", f"{at} tp @a[tag={NS}_owner] ~0.5 ~ ~0.5 180 0", f"tag @a remove {NS}_owner",
            f"kill @e[type=marker,tag={NS}_origin]", "scoreboard objectives remove speech_build",
            "say 建造完成！音符盒音量先調到約 10%，按腳邊的按鈕，然後抬頭看正前方（約 2 秒後開始）"]))
    write("clear", [f"execute align xyz run function {NS}:clear_raw", "say 已拆除"])
    write("clear_raw", slabs)
    if notes is not None:
        (out_dir / "notes.json").write_text(json.dumps(notes), encoding="utf-8")
    return {"commands": len(cmds) + len(slabs), "box": [lo, hi], "path": str(dp)}
