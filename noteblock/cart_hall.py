"""礦車聲場（山谷版）：聽者坐礦車以引擎限速 0.4 格/gt 直線前進，紅石波前在截面內上下折疊，淨前進速度剛好也是 0.4 格/gt。

播放時沒有指令、指令方塊、datapack：一顆按鈕同時放車和點火；播完電路自己復位，終點的按鈕可把車送回起點重播。

截面（往前 +x 看；軌道在 y=13，每列間距 3 格）        兩耳都聽得到每個 tick：
    牆 牆 牆 │           │ 牆 牆 牆   y=21,18,15,12   奇數 tick：兩側牆同時響（主幹 |z|=6，音符 |z|=7..47）
             │     車     │
    地板 地板 地板 地板 地板 地板 地板   y=9,6,3,0       偶數 tick：軌道正下方的地板（主幹 z=0，音符 |z|=1..45，左右對稱）

每 3 格一欄，每欄 4、4、4、3 步（每步 2 gt）→ 4 欄 = 15 步 = 30 gt = 12 格 = 0.4 格/gt，和礦車同速，長期漂移為 0。
每列各有一條沿 x 的主幹：欄間中繼器的檔位 = 該欄步數；肋骨（紅石粉）從主幹往 |z| 伸出，每 15 格一個中繼器（再晚 2 gt）。
音符時間只由中繼器決定；礦車位置只影響音量。波前在耳朵前方約 LEAD 格：看得到音符跳動，近的音也比較置中。
"""
from collections import defaultdict

import numpy as np

from .config import MAX_DIST
from .hall import FACE, PAN
from .layout import INSTRUMENT_BLOCK

ROWS = (4, 4, 4, 3)                    # 每欄幾步
ROW_Y = ((9, 6, 3, 0), (15, 12, 18, 21))   # [奇偶][第 q 步] → 音符盒的 y
ZT = 6                                 # 牆的主幹 |z|
SEGS = (((1, 13), (15, 29), (31, 45)), ((ZT + 1, ZT + 13), (ZT + 15, ZT + 29), (ZT + 31, 47)))
RAIL_Y = 13
EYE = RAIL_Y + 0.0625 - 0.35 + 1.62    # 礦車座位的眼睛高度
LAG = 1.6                              # 客戶端插值造成的落後（格），由 client_lag() 算出
FEET = RAIL_Y + 0.0625 - 0.35
SAND = ((8, 12, 17, 23, 31, 41), (9, 13, 18, 25, 33, 43))   # 可放沙子的 |z|（dx=+1），上下列交錯；正下方那格保留給支撐
XS, REPS = -17, (4,) * 7               # 點火電路輸入端的 x；按鈕到點火的延遲線（中繼器檔位）
START = XS - len(REPS) - 7             # 礦車起點那格鐵軌的 x
ICE, SNOW, TRUNK, HARP = "packed_ice", "snow_block", "blue_ice", "snow_block"


def cells(n_ticks):
    """第 k 步（= tick // 2）→ (x0, q)。"""
    out, c = [], 0
    while len(out) < (n_ticks + 1) // 2 + 1:
        out += [(3 * c, q) for q in range(ROWS[c % 4])]
        c += 1
    return out


def hear(dx, dy, dz):
    """相對於耳朵的座標 → (左耳, 右耳) 增益；面向 +x、右耳朝 +z。公式與遊戲附的 OpenAL Soft 1.21.1 實測一致。"""
    d = np.sqrt(dx * dx + dy * dy + dz * dz)
    az = np.abs(np.arctan2(dz, dx))
    az = np.where(az < np.pi / 2, np.minimum(az * 1.5, np.pi / 2), az)
    h = np.hypot(dx, dz) / d
    far = np.maximum(1 - d / MAX_DIST, 0)
    mid, side = 1 + PAN * np.cos(az) * h, np.sin(az) * h * np.sign(dz)
    return far * (mid - side), far * (mid + side)


class CartHall:
    """slots[t] = [n, 4] 的整數陣列 (x, y, z, 節)；gain[t] = 兩耳平均增益；依增益由大到小。kind：0 一般、1 可放沙子、2 保留。"""

    def __init__(self, n_ticks, ear=None):
        self.T, self.cells = n_ticks, cells(n_ticks)
        self.ear = ear or ear_track(n_ticks)
        self.slots, self.gain, self.kind, self.lr = [], [], [], []
        for t in range(n_ticks):
            p, s = t % 2, []
            for g, (a, b) in enumerate(SEGS[p]):
                if t // 2 - g >= 0:
                    x0, q = self.cells[t // 2 - g]
                    s += [(x0 + dx, ROW_Y[p][q], sg * z, g) for z in range(a, b + 1) for sg in (-1, 1) for dx in (-1, 1)]
            s = np.array(s, np.int64)
            x = s[:, 0] + .5 - self.ear[t]
            l, r = hear(x, s[:, 1] + .5 - EYE, s[:, 2].astype(float))
            feet = np.sqrt((x - LAG) ** 2 + (s[:, 1] + .5 - FEET) ** 2 + s[:, 2] ** 2)   # 伺服器用腳的位置判斷 48 格
            keep = (feet < MAX_DIST - .5) & (l + r > .02)
            o = np.nonzero(keep)[0][np.argsort(-(l + r)[keep], kind="stable")]
            s, l, r = s[o], l[o], r[o]
            row = s[:, 1] // 3
            own, up = np.array(SAND)[row % 2], np.array(SAND)[(row + 1) % 2]
            z, back = np.abs(s[:, 2])[:, None], s[:, 0] % 3 == 1      # x0 + 1
            k = np.where(back & (own == z).any(1), 1, 0)
            k = np.where(back & (up == z).any(1) & (row < 7), 2, k)
            self.slots.append(s), self.gain.append((l + r) / 2), self.kind.append(k), self.lr.append(np.stack([l, r], 1))

    def notes(self, P, labels, t0=0):
        """P[t] = {格: 標籤} 或 [T, 格] 陣列（-1 = 空）→ 每顆音符盒。"""
        out = []
        for t, j in zip(*np.nonzero(P >= 0)):
            x, y, z, g = map(int, self.slots[t0 + t][j])
            i, n = labels[P[t, j]]
            out.append({"tick": int(t0 + t), "x": x, "y": y, "z": z, "seg": g, "instrument": i, "note": int(n)})
        return out


def rails(n_ticks, tail=60):
    """x → (鐵軌種類, 供電)。起點、終點的動力鐵軌只由按鈕供電（平常 = 煞車）；普通鐵軌把它們和常開段隔開。"""
    end = int(0.4 * (n_ticks + tail)) + 3
    R = {START: ("powered_rail", "start"), START + 1: ("rail", None)}
    for x in range(START + 2, end - 1):
        R[x] = ("powered_rail", "source" if (x - START) % 15 == 9 or x == end - 2 else "on")
    R[end - 1], R[end] = ("rail", None), ("powered_rail", "end")
    return R


def ride(R, n, launch=0, push=20, x=None, v=0.0, way=1, loaded=True, water=False):
    """1.20.1 AbstractMinecart 在直線鐵軌上的逐 tick 位置（double 運算順序照 moveAlongTrack）。
    第 i 項 = 第 i 個實體 tick 之後；起點（way=1）或終點（way=-1）的鐵軌在第 launch..launch+push 個 tick 供電。"""
    lo, hi = min(R), max(R)
    x, out, cap = (START + .5 if way > 0 else hi + .51) if x is None else x, [], (4.0 if water else 8.0) / 20.0
    for t in range(n):
        cell = int(np.floor(x))
        kind, power = R[cell]
        on = kind == "powered_rail" and (power in ("on", "source") or power == ("start" if way > 0 else "end") and launch <= t < launch + push)
        v = min(2.0, v)
        if kind == "powered_rail" and not on:
            v = 0.0 if v < 0.03 else v * 0.5
        nx = x + way * min(cap, (0.75 if loaded else 1.0) * v)
        if not lo + .49 <= nx <= hi + .51:                        # 撞到起點靠背或終點擋塊
            nx, v = min(max(nx, lo + .49), hi + .51), 0.0
        x = nx
        v *= 0.997 if loaded else 0.96
        if water:
            v *= 0.95
        if on:
            v = v + 0.06 if v > 0.01 else 0.02
        out.append(x)
    return out


def client_lag(speed=0.4, n=300):
    """客戶端看到的礦車（每 3 gt 收一次位置，lSteps = 3 + 2 線性追趕）落後伺服器多少格：(平均, 峰對峰)。"""
    x, target, k, d = 0.0, 0.0, 0, []
    for t in range(n):
        if t % 3 == 0:
            target, k = speed * t, 5
        if k:
            x, k = x + (target - x) / k, k - 1
        d.append(speed * t - x)
    d = d[60:]
    return float(np.mean(d)), float(np.ptp(d))


LAUNCH = 8                             # 按下 → 起點鐵軌供電（gt）
FIRST = 2 * sum(REPS) + 8 + 2 + 2 + 2  # 按下 → 歌曲 tick 0（gt）；由紅石模擬與實機核對


def ear_track(n_ticks):
    """每個歌曲 tick 時客戶端耳朵的 x。"""
    x = ride(rails(n_ticks), FIRST + n_ticks + 1, launch=LAUNCH)
    return np.array(x[FIRST:FIRST + n_ticks]) - LAG


def blocks(notes, n_ticks, tail=60):
    """音符 [{tick,x,y,z,seg,instrument,note}] → {(x,y,z): 方塊狀態}，含鐵軌、車站、點火電路。"""
    B, C = {}, cells(n_ticks)

    def put(p, b):
        assert B.get(p, b) == b, f"方塊衝突 {p}: {B[p]} / {b}"
        B[p] = b

    def dust(x, y, z, base=ICE):
        put((x, y - 1, z), base), put((x, y, z), "redstone_wire")

    def rep(x, y, z, way, delay=1, base=ICE):
        put((x, y - 1, z), base), put((x, y, z), f"repeater[delay={delay},facing={FACE[way]}]")

    far = defaultdict(int)             # (x0, 音符 y, 側) → 肋骨要伸到多遠
    for n in notes:
        p, side = n["tick"] % 2, 1 if n["z"] > 0 else -1
        x0, q = C[n["tick"] // 2 - n["seg"]]
        a, b = SEGS[p][n["seg"]]
        assert abs(n["x"] - x0) == 1 and n["y"] == ROW_Y[p][q] and a <= abs(n["z"]) <= b
        far[x0, n["y"], side] = max(far[x0, n["y"], side], abs(n["z"]))
        blk = INSTRUMENT_BLOCK[n["instrument"]].removeprefix("minecraft:")
        blk = HARP if blk == "dirt" else blk
        if blk == "sand":
            put((n["x"], n["y"] - 2, n["z"]), "glass")
        put((n["x"], n["y"] - 1, n["z"]), blk)
        put((n["x"], n["y"], n["z"]), f"note_block[note={n['note']}]")
    last = max(C[n["tick"] // 2 - n["seg"]][0] for n in notes) // 3
    for p in (0, 1):
        for q, y in enumerate(ROW_Y[p]):
            for zt in ((0,) if p == 0 else (-ZT, ZT)):
                h = y + 1
                rep(-2, h, zt, (1, 0), q + 1, TRUNK), dust(-1, h, zt, TRUNK)
                for c in range(last + 1):
                    x0, rows = 3 * c, ROWS[c % 4]
                    dust(x0, h, zt, TRUNK)
                    if c < last:
                        rep(x0 + 1, h, zt, (1, 0), rows, TRUNK), dust(x0 + 2, h, zt, TRUNK)
                    for s in ((-1, 1) if p == 0 else (np.sign(zt),)):
                        reps = {SEGS[p][1][0] - 1, SEGS[p][2][0] - 1}
                        for z in range(abs(zt) + 1, far[x0, y, s] + 1):
                            (rep(x0, h, z * s, (0, s), 1, SNOW) if z in reps else dust(x0, h, z * s, SNOW))
    station(put, dust, rep)
    R = rails(n_ticks, tail)
    for x, (kind, power) in R.items():
        put((x, RAIL_Y - 1, 0), "redstone_block" if power == "source" else SNOW)
        put((x, RAIL_Y, 0), f"{kind}[shape=east_west]")
    end = max(R) + 1
    put((end, RAIL_Y, 0), "gold_block"), put((end, RAIL_Y + 1, 0), "stone_button[face=floor,facing=north]")
    return B


def station(put, dust, rep):
    """起點：右前方柱子上的按鈕 → (1) 起點鐵軌、(2) 延遲線 → 點火 → 三座螺旋梯 → 12 條主幹。"""
    y, X = RAIL_Y, START
    put((X - 1, y, 0), "gold_block"), put((X - 1, y - 1, 0), SNOW)                  # 靠背：鐵軌供電時把車往 +x 推
    put((X + 3, y + 1, 1), "gold_block"), put((X + 2, y + 1, 1), "stone_button[face=wall,facing=west]")
    dust(X + 3, y, 1)
    for x in range(X, X + 4):
        dust(x, y, 2)
    rep(X, y, 1, (0, -1), LAUNCH // 2)                                              # 起點鐵軌
    for i, p in enumerate(((X + 4, 2), (X + 5, 2), (X + 6, 2))):
        dust(p[0], y - 1 - i, p[1])
    h = y - 3
    dust(X + 6, h, 1), dust(X + 6, h, 0)
    for i, d in enumerate(REPS):
        rep(X + 7 + i, h, 0, (1, 0), d)
    # 點火：中央 8 gt、兩側 9 gt。兩顆黏性活塞接力推紅石塊；第一塊在方塊實體階段落地，第二顆活塞要到下一個 gt 才動，剛好差 1 gt
    for z in range(-4, 5):
        dust(XS, h, z)
    for i in range(1, 8):
        dust(XS + i, h, 0)
    for z in (-4, 4):
        rep(XS + 1, h, z, (1, 0))
        for o, b in ((2, "sticky_piston[facing=east]"), (3, "redstone_block"), (5, "sticky_piston[facing=east]"), (6, "redstone_block")):
            put((XS + o, h, z), b), put((XS + o, h - 1, z), ICE)
    for z, k in ((-4, 1), (0, 4), (4, 1)):
        rep(XS + 8, h, z, (1, 0), k), dust(XS + 9, h, z), rep(XS + 10, h, z, (1, 0)), dust(XS + 11, h, z)
    rep(-5, h, 0, (1, 0))
    for s in (-1, 1):
        dust(XS + 11, h + 1, 5 * s), dust(XS + 11, h + 2, 6 * s), dust(-5, y, ZT * s), rep(-4, y, ZT * s, (1, 0))
    # 螺旋梯：每層的平台在 (-3, 層高, z0)，往 +x 的中繼器（檔位 q+1）進主幹
    for z0, z1, hs in ((0, 1, (1, 4, 7, 10)), (-ZT, -ZT - 1, (13, 16, 19, 22)), (ZT, ZT + 1, (13, 16, 19, 22))):
        for i, k in enumerate(hs):
            dust(-3, k, z0)
            if i < 3:
                dust(-3, k + 1, z1), dust(-4, k + 2, z1), dust(-4, k + 3, z0)
