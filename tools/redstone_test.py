"""在真的 1.20.1 伺服器上驗證紅石電路（需要 output/redstone_server/server.jar 與啟動器附的 Java 17）。

    python tools/redstone_test.py          # v2：時序與方塊狀態
    python tools/redstone_test.py --v1     # 舊版電路（legacy/generate_datapack.py）
    python tools/redstone_test.py --build output/datapack_v2_小幸運   # 整首歌的分區建造

1. 產生測試歌：每 tick 塞滿（或接近塞滿）、偶數/奇數交錯，含 snare（沙子）與多種樂器
2. 用 generate_datapack_v2 產生 datapack，另加一個測試用 datapack：每 tick 記錄每個音符盒第一次 powered=true 的 gametime
3. 啟動伺服器 → 在 (0,100,0) 執行 music:play → 等建造完成 → 在開始按鈕的位置放紅石塊（等同按下按鈕）
4. 讀回每個音符盒的觸發時間，檢查：觸發時間 − 歌曲 tick 是否為常數；樂器、音高、上方空氣是否正確
"""
import json
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRV = ROOT / "output" / "redstone_server"
JAVA = Path.home() / "AppData/Local/Packages/Microsoft.4297127D64EC6_8wekyb3d8bbwe/LocalCache/Local/runtime/java-runtime-gamma/windows-x64/java-runtime-gamma/bin/java.exe"
ORIGIN = (0, 100, 0)
sys.path.insert(0, str(ROOT))
from noteblock import layout as g2  # noqa: E402

INSTR = ["harp2", "bassattack", "bd", "snare", "hat", "guitar", "flute", "bell", "icechime", "xylobone",
         "iron_xylophone", "cow_bell", "didgeridoo", "bit", "banjo", "pling"]


def test_song(n_ticks=16, seed=3):
    rng = random.Random(seed)
    cmds = []
    for t in range(n_ticks):
        n = 52 if t < 8 else rng.randint(5, 52)
        for i in range(n):
            inst = "snare" if (t % 2 == 0 and i % 7 == 0) else rng.choice(INSTR)
            cmds.append({"tick": t, "instrument": inst, "note": (t * 7 + i) % 25})
    return cmds


def write_probe(placements, dp_root):
    d = dp_root / "probe"
    fd = d / "data" / "probe" / "functions"
    fd.mkdir(parents=True, exist_ok=True)
    (d / "pack.mcmeta").write_text(json.dumps({"pack": {"pack_format": 15, "description": "probe"}}))
    tags = d / "data" / "minecraft" / "tags" / "functions"
    tags.mkdir(parents=True, exist_ok=True)
    (tags / "tick.json").write_text(json.dumps({"values": ["probe:tick"]}))
    (tags / "load.json").write_text(json.dumps({"values": ["probe:load"]}))
    (fd / "load.mcfunction").write_text("scoreboard objectives add first dummy\n")
    lines, check = [], []
    ox, oy, oz = ORIGIN
    for i, p in enumerate(placements):
        x, y, z = ox + p["x"], oy + p["y"], oz + p["z"]
        lines.append(f"execute unless score n{i} first matches -2147483648.. if block {x} {y} {z} minecraft:note_block[powered=true] "
                     f"store result score n{i} first run time query gametime")
        inst = g2.INSTRUMENT_NAME[p["instrument"]]
        check.append(f"execute unless block {x} {y} {z} minecraft:note_block[instrument={inst},note={p['note']}] run say BAD n{i}")
        check.append(f"execute unless block {x} {y + 1} {z} minecraft:air run say NOAIR n{i}")
    (fd / "tick.mcfunction").write_text("\n".join(lines) + "\n")
    (fd / "check.mcfunction").write_text("\n".join(check) + "\nsay CHECK_DONE\n")
    (fd / "dump.mcfunction").write_text("\n".join(f"scoreboard players get n{i} first" for i in range(len(placements))) + "\nsay DUMP_DONE\n")


class Server:
    def __init__(self):
        self.p = subprocess.Popen([str(JAVA), "-Xmx2G", "-Dsun.stdout.encoding=UTF-8", "-Dfile.encoding=UTF-8", "-jar", "server.jar", "nogui"], cwd=SRV, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        self.q = queue.Queue()
        self.log = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.log.append(line.rstrip())
            self.q.put(line.rstrip())

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def wait_for(self, pat, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                line = self.q.get(timeout=1)
            except queue.Empty:
                continue
            if re.search(pat, line):
                return line
        raise TimeoutError(pat)


def init_server_files():
    """準備全新平坦世界與伺服器設定。"""
    world = SRV / "world"
    if world.exists():
        shutil.rmtree(world)
    (SRV / "eula.txt").write_text("eula=true\n")
    (SRV / "server.properties").write_text("\n".join([
        "level-type=minecraft\\:flat", "online-mode=false", "server-ip=127.0.0.1", "server-port=25599",
        "spawn-protection=0", "enable-command-block=true", "function-permission-level=4", "max-tick-time=-1",
        "generate-structures=false", "spawn-monsters=false", "spawn-animals=false", "view-distance=4",
        "simulation-distance=4"]) + "\n")
    dps = world / "datapacks"
    dps.mkdir(parents=True)
    return dps


def _parse_run(lines, placements):
    scores, press = {}, None
    for l in lines:
        m = re.search(r"(n\d+|#press) has (-?\d+) \[first\]", l)
        if m:
            if m.group(1) == "#press":
                press = int(m.group(2))
            else:
                scores[int(m.group(1)[1:])] = int(m.group(2))
    missing = [i for i in range(len(placements)) if i not in scores]
    offs = {}
    for i, p in enumerate(placements):
        if i in scores:
            offs.setdefault(scores[i] - press - p["tick"], []).append(i)
    rep = {"notes": len(placements), "fired": len(scores), "never_fired": len(missing),
           "offset_histogram(觸發gametime-按下-歌曲tick)": {k: len(v) for k, v in sorted(offs.items())}}
    if missing:
        rep["missing_examples"] = [placements[i] for i in missing[:10]]
    if len(offs) > 1:
        main_off = max(offs, key=lambda k: len(offs[k]))
        rep["wrong_timing_examples"] = [dict(placements[i], off=k) for k, v in offs.items() if k != main_off for i in v[:5]]
    return rep


def main():
    cmds = test_song()
    tmp = ROOT / "output" / "redstone_test"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "test_song.json").write_text(json.dumps(cmds), encoding="utf-8")
    placements = g2.write_datapack(cmds, tmp)

    dps = init_server_files()
    shutil.copytree(tmp / "music_pack", dps / "music_pack")
    write_probe(placements, dps)

    s = Server()
    try:
        s.wait_for(r"Done \(")
        s.send("datapack enable \"file/music_pack\"")
        s.send("datapack enable \"file/probe\"")
        s.send("reload")
        time.sleep(3)
        s.send(f"execute positioned {ORIGIN[0]} {ORIGIN[1]} {ORIGIN[2]} run function music:play")
        s.wait_for("建造完成", timeout=180)
        s.send("function probe:check")
        s.wait_for("CHECK_DONE", timeout=60)
        bad = [l for l in s.log if "BAD n" in l or "NOAIR n" in l]
        # 連續測兩次播放，驗證啟動脈衝復位與一鍵重播
        bx, by, bz = ORIGIN[0] - 6, ORIGIN[1] + 5, ORIGIN[2] + 3
        run_logs = []
        for r in range(2):
            if r > 0:
                s.send(f"setblock {bx} {by} {bz} minecraft:stone_button[face=floor]")
                time.sleep(1)
                s.send("scoreboard players reset * first")
                time.sleep(0.5)
            mark = len(s.log)
            s.send(f"setblock {bx} {by} {bz} minecraft:redstone_block")
            s.send("execute store result score #press first run time query gametime")
            time.sleep(5)
            s.send("scoreboard players get #press first")
            for i in range(len(placements)):  # 函式內的指令輸出不會印到主控台，要直接從主控台查
                s.send(f"scoreboard players get n{i} first")
            s.send(f"say DUMP_DONE_{r}")
            s.wait_for(f"DUMP_DONE_{r}", timeout=120)
            run_logs.append(s.log[mark:])
    finally:
        s.send("stop")
        s.p.wait(timeout=60)

    rep = _parse_run(run_logs[0], placements)
    rep["bad_state"] = len(bad)
    rep["bad_examples"] = bad[:10]
    rep["replay"] = _parse_run(run_logs[1], placements)
    (tmp / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (tmp / "server_log.txt").write_text("\n".join(s.log), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))




def main_v1():
    """用同一套方法測舊版（v1）電路：奇數 tick 靠活塞推紅石塊。"""
    rng = random.Random(5)
    cmds = [{"tick": t, "instrument": rng.choice(INSTR[:3] + INSTR[4:]), "note": (t + i) % 25}
            for t in range(16) for i in range(rng.randint(3, 14 if t % 2 == 0 else 15))]
    tmp = ROOT / "output" / "redstone_test_v1"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "test_song.json").write_text(json.dumps(cmds), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "legacy" / "generate_datapack.py"), "--input", str(tmp / "test_song.json"),
                    "--output-dir", str(tmp)], check=True)
    by = {}
    for c in cmds:
        by.setdefault(c["tick"], []).append(c)
    placements = []
    for t, notes in by.items():
        for i, c in enumerate(notes):
            if t % 2 == 0:
                placements.append(dict(c, x=t + 3, y=4, z=i + 1))
            else:
                placements.append(dict(c, x=t, y=-1, z=-(i + 1)))
    dps = init_server_files()
    shutil.copytree(tmp / "music_pack", dps / "music_pack")
    write_probe(placements, dps)
    s = Server()
    try:
        s.wait_for(r"Done \(")
        s.send("reload")
        time.sleep(3)
        s.send(f"execute positioned {ORIGIN[0]} {ORIGIN[1]} {ORIGIN[2]} run function music:play")
        s.wait_for(r"z=\+3", timeout=180)
        s.send("function probe:check")
        s.wait_for("CHECK_DONE", timeout=60)
        bad = [l for l in s.log if "BAD n" in l or "NOAIR n" in l]
        s.send(f"setblock {ORIGIN[0] - 3} {ORIGIN[1] + 6} {ORIGIN[2] + 3} minecraft:redstone_block")
        s.send("execute store result score #press first run time query gametime")
        time.sleep(4)
        s.send("scoreboard players get #press first")
        for i in range(len(placements)):
            s.send(f"scoreboard players get n{i} first")
        s.send("say DUMP_DONE")
        s.wait_for("DUMP_DONE", timeout=120)
    finally:
        s.send("stop")
        s.p.wait(timeout=60)
    scores, press = {}, None
    for l in s.log:
        m = re.search(r"(n\d+|#press) has (-?\d+) \[first\]", l)
        if m:
            if m.group(1) == "#press":
                press = int(m.group(2))
            else:
                scores[int(m.group(1)[1:])] = int(m.group(2))
    hist = {}
    for i, p in enumerate(placements):
        key = ("even" if p["tick"] % 2 == 0 else "odd", (scores[i] - press - p["tick"]) if i in scores else "never")
        hist[str(key)] = hist.get(str(key), 0) + 1
    rep = {"notes": len(placements), "fired": len(scores), "hist(層, 觸發-按下-歌曲tick)": hist, "bad_state": len(bad), "bad": bad[:6]}
    (tmp / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


def build_test(dp_dir, n_samples=40):
    """完整歌曲 datapack 的建造測試：分區建造能否完成、遠端方塊是否正確、結束後強制載入是否只剩起點。"""
    placements = json.load(open(Path(dp_dir) / "placements.json", encoding="utf-8"))
    dps = init_server_files()
    shutil.copytree(Path(dp_dir) / "music_pack", dps / "music_pack")
    step = max(1, len(placements) // n_samples)
    sample = placements[::step]
    s = Server()
    t0 = time.time()
    try:
        s.wait_for(r"Done \(")
        s.send("reload")
        time.sleep(3)
        s.send(f"execute positioned {ORIGIN[0]} {ORIGIN[1]} {ORIGIN[2]} run function music:play")
        s.wait_for("建造完成", timeout=1800)
        build_s = time.time() - t0
        s.send("forceload query")
        time.sleep(1)
        for p in sample:
            s.send(f"forceload add {ORIGIN[0] + p['x']} {ORIGIN[2] + p['z']}")
        time.sleep(5)
        for i, p in enumerate(sample):
            x, y, z = ORIGIN[0] + p["x"], ORIGIN[1] + p["y"], ORIGIN[2] + p["z"]
            inst = g2.INSTRUMENT_NAME[p["instrument"]]
            s.send(f"execute unless block {x} {y} {z} minecraft:note_block[instrument={inst},note={p['note']}] run say BAD s{i} x={p['x']}")
        s.send("say SAMPLE_DONE")
        s.wait_for("SAMPLE_DONE", timeout=60)
    finally:
        s.send("stop")
        s.p.wait(timeout=120)
    fq = [l for l in s.log if "forceload" in l.lower() or "force loaded" in l.lower() or "chunks" in l.lower()]
    bad = [l for l in s.log if "BAD s" in l]
    prog = [l for l in s.log if "建造進度" in l]
    rep = {"build_seconds": round(build_s), "sections_logged": len(prog), "samples": len(sample), "bad": len(bad),
           "bad_examples": bad[:5], "forceload_after_build": [l[-160:] for l in fq if "query" in l.lower() or "force" in l.lower()][:4]}
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if "--v1" in sys.argv:
        main_v1()
    elif "--build" in sys.argv:
        build_test(sys.argv[sys.argv.index("--build") + 1])
    else:
        main()
