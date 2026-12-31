"""離線紅石驗證：不開遊戲，直接讀 datapack 的建造指令、還原方塊，再依原版規則逐 tick 模擬。

    python tools/hall_check.py output/<名稱>            檢查一個做好的說話電路
    python tools/hall_check.py --stress 440             每個 tick 塞滿所有格子的壓力測試（不需要求解）
    python tools/hall_check.py --sweep 8 640 9          各種長度只放少量音符，檢查走線與啟動電路

模擬的規則（1.20.1）：紅石粉連線與強度（含上下坡、切斷）、弱充能／強充能、中繼器排程、音符盒上升緣、
黏性活塞推紅石塊（同 gt 起動、+2 gt 的方塊實體階段落地；落地時才充能的活塞延到下一個 gt）、按鈕 20 gt。
報告每顆音符盒響的時間 − 歌曲 tick 是否全部相同、樂器與上方空氣是否正確、播完是否完全復位（可重播）、有沒有指令方塊。
"""
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from noteblock.layout import INSTRUMENT_BLOCK, INSTRUMENT_NAME  # noqa: E402

DIRS = {"east": (1, 0, 0), "west": (-1, 0, 0), "south": (0, 0, 1), "north": (0, 0, -1)}
OPP = {"east": "west", "west": "east", "south": "north", "north": "south"}
SOLID = {"stone", "dirt", "oak_planks", "sand", "white_wool", "clay", "gold_block", "packed_ice", "bone_block", "iron_block", "soul_sand",
         "pumpkin", "emerald_block", "hay_block", "note_block", "smooth_quartz", "snow_block", "blue_ice"}  # 會傳導充能的完整方塊
SOLID.update({"waxed_copper_block", "waxed_exposed_copper", "waxed_weathered_copper", "waxed_oxidized_copper"})
SEE_THROUGH = {"glass", "glowstone", "redstone_block"}  # 完整但不傳導
SOUND = {b.removeprefix("minecraft:"): INSTRUMENT_NAME[i] for i, b in INSTRUMENT_BLOCK.items()}


def load(dp):
    """datapack 的 b*_raw 函式 → {(x, y, z): (名稱, 屬性)}。"""
    B = {}
    fd = Path(dp) / "speech_pack/data/speech/functions"
    text = "\n".join(p.read_text(encoding="utf-8") for p in fd.glob("*.mcfunction"))
    for i in range(len(list(fd.glob("b*_raw.mcfunction")))):
        for l in (fd / f"b{i}_raw.mcfunction").read_text(encoding="utf-8").split("\n"):
            m = re.match(r"(setblock|fill) (.*) minecraft:(\w+)(?:\[(.*)\])?$", l)
            if not m:
                assert not l, l
                continue
            c = [int(v[1:] or 0) for v in m[2].split()]
            a, b = c[:3], c[3:] or c[:3]
            for x in range(a[0], b[0] + 1):
                for y in range(a[1], b[1] + 1):
                    for z in range(a[2], b[2] + 1):
                        B[x, y, z] = (m[3], dict(q.split("=") for q in m[4].split(",")) if m[4] else {})
    return B, text


add = lambda p, d: (p[0] + d[0], p[1] + d[1], p[2] + d[2])
UP, DOWN = (0, 1, 0), (0, -1, 0)
ALL6 = [*DIRS.values(), UP, DOWN]


class Sim:
    def __init__(self, B):
        self.B = B
        self.on = {p: False for p, (n, _) in B.items() if n in ("repeater", "stone_button", "note_block", "sticky_piston", "powered_rail")}
        self.dust = {p: 0 for p, (n, _) in B.items() if n == "redstone_wire"}
        self.due, self.pending, self.events, self.landing = defaultdict(list), set(), deque(), defaultdict(list)
        self.played = defaultdict(list)
        self.rail = []
        self.t = 0
        self.conn, self.feed = {}, {}
        for p in self.dust:
            c, f = set(), []
            cut = self.name(add(p, UP)) in SOLID
            for d, v in DIRS.items():
                q = add(p, v)
                n, pr = B.get(q, ("air", {}))
                if not cut and (n in SOLID or n in SEE_THROUGH) and add(q, UP) in self.dust:
                    c.add(d)
                elif n == "redstone_wire" or (n == "repeater" and pr["facing"] in (d, OPP[d])) or n in ("redstone_block", "stone_button"):
                    c.add(d)
                elif n not in SOLID and add(q, DOWN) in self.dust:
                    c.add(d)
                if q in self.dust:
                    f.append(q)
                if n in SOLID and not cut and add(q, UP) in self.dust:
                    f.append(add(q, UP))
                elif n not in SOLID and add(q, DOWN) in self.dust:
                    f.append(add(q, DOWN))
            if c and not c & {"north", "south"}:
                c |= {"east", "west"}
            if c and not c & {"east", "west"}:
                c |= {"north", "south"}
            self.conn[p], self.feed[p] = c, f
        # 紅石粉連成的網
        self.net, self.nets = {}, []
        g = defaultdict(set)
        for p, f in self.feed.items():
            for q in f:
                g[p].add(q), g[q].add(p)
        for p in self.dust:
            if p not in self.net:
                st, i = [p], len(self.nets)
                self.net[p] = i
                self.nets.append([])
                while st:
                    a = st.pop()
                    self.nets[i].append(a)
                    for b in g[a]:
                        if b not in self.net:
                            self.net[b] = i
                            st.append(b)
        self.consumers = defaultdict(set)  # 紅石粉 2 格內會受影響的元件
        for p in self.dust:
            for a in ALL6:
                for b in [(0, 0, 0), *ALL6]:
                    q = add(add(p, a), b)
                    if self.name(q) in ("repeater", "note_block", "sticky_piston", "powered_rail"):
                        self.consumers[p].add(q)

    def name(self, p):
        return self.B.get(p, ("air",))[0]

    def direct(self, u, d, wires=True):
        """u 對「從它的 d 反方向那一側」的方塊的強充能（d = 該方塊 → u 的方向）。"""
        n, pr = self.B.get(u, ("air", {}))
        if n == "repeater":
            return 15 if self.on[u] and DIRS[pr["facing"]] == d else 0
        if n == "stone_button":
            return 15 if self.on[u] and d == (UP if pr["face"] == "floor" else DIRS[pr["facing"]]) else 0  # 強充能它依附的方塊
        if n == "redstone_wire" and wires:
            return self.wire(u, d)
        return 0

    def wire(self, u, d):
        s = self.dust[u]
        if d == DOWN or not s:
            return 0
        return s if d == UP or next(k for k, v in DIRS.items() if v == (-d[0], 0, -d[2])) in self.conn[u] else 0

    def signal(self, r, d, wires=True):
        """level.getSignal(r, d)：d = 受電方 → r。"""
        n = self.name(r)
        if n == "redstone_block":
            return 15
        if n in SOLID:
            return max(self.direct(add(r, v), v, wires) for v in ALL6)
        if n == "stone_button":
            return 15 if self.on[r] else 0
        return self.direct(r, d, wires)

    def powered(self, p):
        return any(self.signal(add(p, d), d) > 0 for d in ALL6)

    def refresh(self, around):
        """某處電源變了：重算附近的紅石粉網，再通知受影響的元件。"""
        nets = {self.net[q] for q in around if q in self.net}
        hit = set(around)
        for i in nets:
            old = {p: self.dust[p] for p in self.nets[i]}
            for p in old:
                self.dust[p] = 0
            new = {p: max(self.signal(add(p, d), d, False) for d in ALL6) for p in old}
            lv = defaultdict(set)
            for p, s in new.items():
                lv[s].add(p)
            into = defaultdict(list)
            for p in old:
                for q in self.feed[p]:
                    into[q].append(p)
            for s in range(15, 1, -1):
                for q in lv[s]:
                    if new[q] == s:
                        for p in into[q]:
                            if new[p] < s - 1:
                                new[p] = s - 1
                                lv[s - 1].add(p)
            self.dust.update(new)
            for p in old:
                if old[p] != new[p]:
                    hit |= self.consumers[p]
        for q in sorted(hit):
            n = self.name(q)
            if n == "note_block":
                on = self.powered(q)
                if on and not self.on[q]:
                    self.played[q].append(self.t + (self.phase > 6))
                self.on[q] = on
            elif n == "powered_rail":  # 只看直接供電，不算沿鐵軌傳遞
                if self.powered(q) != self.on[q]:
                    self.on[q] = not self.on[q]
                    self.rail.append((self.t, q, self.on[q]))
            elif n == "repeater":
                if self.on[q] != self.wants(q) and q not in self.pending:
                    self.pending.add(q)
                    self.due[self.t + 2 * int(self.B[q][1]["delay"])].append(q)
            elif n == "sticky_piston":
                f = DIRS[self.B[q][1]["facing"]]
                up = add(q, UP)
                on = any(self.signal(add(q, d), d) > 0 for d in ALL6 if d != f) or any(self.signal(add(up, d), d) > 0 for d in ALL6 if d != DOWN)
                if on != self.on[q]:
                    self.on[q] = on
                    self.events.append((q, on))

    def wants(self, p):
        f = DIRS[self.B[p][1]["facing"]]
        r = add(p, f)
        return self.signal(r, f) > 0 or self.dust.get(r, 0) > 0

    def near(self, p):
        return [add(p, a) for a in ALL6] + [add(add(p, a), b) for a in ALL6 for b in ALL6]

    def press(self, p):
        self.phase = 0
        self.on[p] = True
        self.refresh(self.near(p))
        self.due[self.t + 20].append(p)

    def step(self):
        self.phase = 3
        for q in self.due.pop(self.t, []):
            if self.name(q) == "stone_button":
                self.on[q] = False
            else:
                self.pending.discard(q)
                w = self.wants(q)
                if self.on[q] and not w:
                    self.on[q] = False
                elif not self.on[q]:
                    self.on[q] = True
                    if not w:
                        self.pending.add(q)
                        self.due[self.t + 2 * int(self.B[q][1]["delay"])].append(q)
            self.refresh(self.near(q))
        self.phase = 6
        while self.events:
            q, ext = self.events.popleft()
            f = DIRS[self.B[q][1]["facing"]]
            a, b = add(q, f), add(add(q, f), f)
            a, b = (a, b) if ext else (b, a)
            assert self.name(a) == "redstone_block" and self.name(b) == "air", (q, ext, self.name(a), self.name(b))
            del self.B[a]
            self.landing[self.t + 2].append(b)
            self.refresh(self.near(a))
        self.phase = 8
        for b in self.landing.pop(self.t, []):
            self.B[b] = ("redstone_block", {})
            self.refresh(self.near(b))
        self.t += 1

    def idle(self):
        return not (self.due or self.events or self.landing)


def check(dp, replay=True, verbose=True):
    B, text = load(dp)
    notes = json.loads((Path(dp) / "notes.json").read_text(encoding="utf-8"))
    rep = {"blocks": len(B), "notes": len(notes), "command_blocks": sum("command_block" in n for n, _ in B.values()),
           "tick_functions": len(re.findall(r"tick\.json|playsound|stopsound", text))}
    assert {(n["x"], n["y"], n["z"]) for n in notes} == {p for p, (n, _) in B.items() if n == "note_block"}
    bad = 0
    for n in notes:
        p = (n["x"], n["y"], n["z"])
        bad += B[p][1]["note"] != str(n["note"]) or SOUND.get(B.get(add(p, DOWN), ("air",))[0], "harp") != INSTRUMENT_NAME[n["instrument"]] or add(p, UP) in B
        if B.get(add(p, DOWN), ("",))[0] == "sand":
            bad += add(add(p, DOWN), DOWN) not in B
    rep["bad_note_state"] = bad
    rep["max_distance"] = round(max((p[0] ** 2 + (p[1] + .5) ** 2 + p[2] ** 2) ** .5 for p in ((n["x"], n["y"], n["z"]) for n in notes)), 1)
    s = Sim(dict(B))
    btn = next(p for p, (n, _) in B.items() if n == "stone_button")
    for run in range(2 if replay else 1):
        t0 = s.t
        s.played.clear()
        s.press(btn)
        while not s.idle():
            s.step()
            if s.t > t0 + 5000:
                raise RuntimeError("電路停不下來")
        off = Counter()
        wrong = []
        for n in notes:
            ts = s.played.get((n["x"], n["y"], n["z"]), [])
            k = ts[0] - t0 - n["tick"] if len(ts) == 1 else f"響{len(ts)}次"
            off[k] += 1
            wrong.append((k, n))
        main = off.most_common(1)[0][0]
        rep[f"run{run + 1}"] = {"offsets(響 − 按下 − 歌曲 tick)": dict(off), "reset": B == s.B and not any(s.on.values()) and not any(s.dust.values()),
                                "length_gt": s.t - t0}
        ex = [(k, n["tick"], n["x"], n["y"], n["z"]) for k, n in wrong if k != main][:5]
        if ex:
            rep[f"run{run + 1}"]["wrong"] = ex
    rep["ok"] = not bad and not rep["command_blocks"] and not rep["tick_functions"] and all(len(rep[r]["offsets(響 − 按下 − 歌曲 tick)"]) == 1 and rep[r]["reset"] for r in rep if r.startswith("run"))
    if verbose:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


if __name__ == "__main__":
    if sys.argv[1] in ("--stress", "--sweep"):
        import numpy as np
        from noteblock import hall as h
        from noteblock.config import GAME_INSTRUMENTS
        ok, sweep = True, sys.argv[1] == "--sweep"
        for T in range(*map(int, sys.argv[2:])) if sweep else map(int, sys.argv[2:]):
            H, rng = h.Hall(T), np.random.default_rng(T)
            labels = [(i, n) for i in GAME_INSTRUMENTS for n in range(25)]
            K = H.kinds()
            P = np.where((K < 2) & (rng.random(K.shape) < (0.06 if sweep else 1)), rng.integers(0, len(labels), K.shape), -1)
            snare = np.array([l[0] == "snare" for l in labels])
            P[(P >= 0) & snare[P] & (K != 1)] = 0
            notes = H.notes(P, labels)
            d = ROOT / f"output/speech_redstone/stress/{T}"
            info = h.write_datapack(H.blocks(notes), d, notes)
            r = check(d, verbose=False)
            ok &= r["ok"]
            if not sweep or not r["ok"]:
                print(T, info["commands"], "指令", info["box"], json.dumps(r, ensure_ascii=False)[:900], flush=True)
        print("全部通過" if ok else "有錯", sys.argv[2:], flush=True)
        sys.exit(not ok)
    check(sys.argv[1])
