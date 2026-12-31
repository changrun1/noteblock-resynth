"""notes.json → 可在選定的原版 Minecraft Java 版本開啟的獨立存檔。

    python tools/cart_build.py output/my-song --server-jar server.jar --java java          建造 → 逐塊核對 → 輸出 world/

建造用暫時的 datapack（分區 setblock／fill），蓋完就從世界移除；存檔裡沒有 datapack、指令方塊、排程函式。
核對不靠遊戲指令：關掉伺服器後直接解析區域檔，每一格方塊（含音高、樂器、充能狀態）都要和設計一致。
"""
import argparse
import os
import zipfile
import io
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import anvil  # noqa: E402
import redstone_test as rt  # noqa: E402
from noteblock import cart_hall as ch  # noqa: E402
from noteblock.layout import INSTRUMENT_NAME  # noqa: E402

OY, W = -60, 96                        # 電路 y=0 在世界的高度（地面是 y=-62 的雪）；分區寬度
ORDER = {"redstone_wire": 1, "note_block": 2, "repeater": 3, "sticky_piston": 4, "redstone_block": 5, "rail": 6, "powered_rail": 7, "stone_button": 8}
SOFT = {"sand": -1}


def parse(b):
    n, _, p = b.partition("[")
    return n, dict(q.split("=") for q in p[:-1].split(",")) if p else {}


def decor():
    """上車平台（在起點左側）與一塊說明牌。"""
    x, y = ch.START, ch.RAIL_Y
    B = {(i, y - 1, z): "snow_block" for i in range(x - 4, x + 4) for z in range(-5, 0)}
    B |= {(i, y - 1, 0): "snow_block" for i in range(x - 4, x - 1)} | {(i, y - 1, z): "snow_block" for i in range(x - 4, x) for z in (1, 2, 3)}
    return B


def sign():
    x, y = ch.START, ch.RAIL_Y
    t = lambda s: "'" + json.dumps({"text": s}, ensure_ascii=False) + "'"
    m = ",".join(map(t, ("1 右鍵坐上礦車", "2 面向軌道前方", "3 按右前方按鈕", "音符盒音量約 10%")))
    return (x - 2, y, -2), f'oak_sign[rotation=6]{{front_text:{{messages:[{m}]}}}}'


def commands(B, lo, hi):
    """x 在 [lo, hi) 的方塊 → 指令；先放支撐，再放紅石，最後放會因鄰居而動作的東西。沿 z、x 合併成 fill。"""
    by = defaultdict(list)
    for (x, y, z), b in B.items():
        if lo <= x < hi:
            n = b.split("[")[0]
            o = ORDER.get(n, 0) if n != "sand" else 0.5
            along_x = n in ("rail", "powered_rail", "snow_block") and z == 0
            by[(o, y, b, z, "x") if along_x else (o, y, b, x, "z")].append(x if along_x else z)
    out = []
    for (o, y, b, c, axis), v in sorted(by.items(), key=lambda q: (q[0][0], q[0][1], q[0][3], q[0][2])):
        v = sorted(v)
        a = v[0]
        for q, n in zip(v, v[1:] + [None]):
            if n != q + 1:
                p, r = ((a, y + OY, c), (q, y + OY, c)) if axis == "x" else ((c, y + OY, a), (c, y + OY, q))
                out.append("setblock {} {} {} minecraft:{}".format(*p, b) if a == q else "fill {} {} {} {} {} {} minecraft:{}".format(*p, *r, b))
                a = n
    return out


def server_files(srv, port, creative=True, view=10, sim=6, extra=()):
    srv.mkdir(parents=True, exist_ok=True)
    (srv / "eula.txt").write_text("eula=true\n")
    flat = {"layers": [{"block": "minecraft:bedrock", "height": 1}, {"block": "minecraft:snow_block", "height": 2}], "biome": "minecraft:snowy_plains", "structure_overrides": []}
    (srv / "server.properties").write_text("\n".join([
        "level-type=minecraft\\:flat", "generator-settings=" + json.dumps(flat).replace(":", "\\:"), "online-mode=false", "server-ip=127.0.0.1",
        f"server-port={port}", "spawn-protection=0", "enable-command-block=false", "function-permission-level=4", "max-tick-time=-1", "generate-structures=false",
        "spawn-monsters=false", "spawn-animals=false", "spawn-npcs=false", "gamemode=creative", "difficulty=peaceful", "allow-flight=true",
        f"view-distance={view}", f"simulation-distance={sim}", "level-name=world", "level-seed=1", *extra]) + "\n")


def game_metadata(jar):
    """Read the actual server's Minecraft version and data pack format."""
    with zipfile.ZipFile(jar) as z:
        if "version.json" in z.namelist():
            return json.loads(z.read("version.json"))
        nested = next(n for n in z.namelist() if n.startswith("META-INF/versions/") and n.endswith(".jar"))
        with zipfile.ZipFile(io.BytesIO(z.read(nested))) as inner:
            return json.loads(inner.read("version.json"))


def write_pack(B, world, info):
    pv = info["pack_version"]["data"] if "data" in info["pack_version"] else info["pack_version"]["data_major"]
    modern = pv >= 48
    new_format = pv >= 82
    pack = world / "datapacks/cart_build"
    fd = pack / ("data/cart/function" if modern else "data/cart/functions")
    fd.mkdir(parents=True)
    p = {"description": "Temporary construction pack"}
    if new_format:
        fmt = [pv, info["pack_version"].get("data_minor", 0)]
        p.update(min_format=fmt, max_format=fmt)
    else:
        p["pack_format"] = pv
    (pack / "pack.mcmeta").write_text(json.dumps({"pack": p}), encoding="utf-8")
    zones, total = sorted({p[0] // W for p in B}), 0
    for i, q in enumerate(zones):
        L = commands(B, q * W, q * W + W)
        total += len(L)
        parts = [L[k:k + 20000] for k in range(0, len(L), 20000)]
        area = f"{q * W - 16} -48 {q * W + W + 15} 48"
        (fd / f"f{i}.mcfunction").write_text(f"forceload add {area}\nschedule function cart:b{i}_0 25t\n")
        for k, c in enumerate(parts):
            nxt = [f"schedule function cart:b{i}_{k + 1} 1t"] if k + 1 < len(parts) else [f"schedule function cart:e{i} 25t"]
            (fd / f"b{i}_{k}.mcfunction").write_text("\n".join(c + nxt) + "\n")
        (fd / f"e{i}.mcfunction").write_text(f"forceload remove {area}\n" + (f"schedule function cart:f{i + 1} 1t\n" if i + 1 < len(zones) else "say BUILT\n"))
    return total, zones


def build(B, srv, port=25741, info=None):
    server_files(srv, port)
    if (srv / "world").exists():
        raise FileExistsError("Use a fresh build output directory; refusing to delete an existing world")
    info = info or game_metadata(srv / "server.jar")
    total, zones = write_pack(B, srv / "world", info)
    modern = info["pack_version"].get("data_major", info["pack_version"].get("data", 0)) >= 82
    rt.SRV = srv
    t0, s = time.time(), rt.Server()
    x, y = ch.START, ch.RAIL_Y + OY
    try:
        s.wait_for(r"Done \(", 180)
        rules = ("gamerule spawnRadius 0", "gamerule doDaylightCycle false", "gamerule doWeatherCycle false",
                 "gamerule doMobSpawning false", "gamerule randomTickSpeed 0", "gamerule maxCommandChainLength 1000000") if not modern else (
                 "gamerule minecraft:advance_time false", "gamerule minecraft:advance_weather false",
                 "gamerule minecraft:spawn_mobs false", "gamerule minecraft:random_tick_speed 0", "gamerule minecraft:max_command_sequence_length 1000000")
        for c in (*rules, "time set 6000", "weather clear", (f"setworldspawn {x - 1} {y} -2 -90 0" if modern else f"setworldspawn {x - 1} {y} -2 -90"), "function cart:f0"):
            s.send(c)
        s.wait_for("BUILT", 1200)
        secs = time.time() - t0
        (sx, sy, sz), b = sign()
        area = f"{x - 16} -16 {x + 16} 16"
        for c in (f"forceload add {area}",):
            s.send(c)
        time.sleep(2)
        s.send(f"setblock {sx} {sy + OY} {sz} minecraft:{b if not modern else b.split(chr(123))[0]}")
        s.send(f"summon minecart {x + .5} {y + .0625} 0.5 {{Silent:1b}}")
        time.sleep(2)
        for c in (f"forceload remove {area}", ("gamerule minecraft:max_command_sequence_length 65536" if modern else "gamerule maxCommandChainLength 65536"), 'datapack disable "file/cart_build"'):
            s.send(c)
        s.wait_for(r"Disabling data pack|Disabled data pack", 60)
        s.send("save-all flush")
        s.wait_for("Saved the game", 120)
    finally:
        s.send("stop")
        s.p.wait(timeout=120)
    bad = [l for l in s.log if any(k in l for k in ("ERROR", "Could not", "Failed", "Unknown", "Incorrect", "Expected", "Incomplete"))
           and "Yggdrasil Key Fetcher" not in l and "MinecraftClientException: Failed to read from https://api.minecraftservices.com/publickeys" not in l]
    return {"commands": total, "zones": len(zones), "build_seconds": round(secs), "log_problems": bad[:10]}


def verify(world, B, notes, T):
    """區域檔逐格核對：設計的每一格都在、範圍內沒有多餘的方塊、音符盒音高與樂器正確、沒有任何東西處於充能狀態。"""
    inst = {(n["x"], n["y"], n["z"]): INSTRUMENT_NAME[n["instrument"]] for n in notes}
    (sg, _), left, rep, bad = sign(), dict(B), Counter(), []
    left[sg] = "oak_sign[rotation=6]"
    on = {x for x, (k, p) in ch.rails(T).items() if p in ("on", "source")}
    overworld = world if (world / "region").is_dir() else world / "dimensions/minecraft/overworld"
    for cx, cz, c in anvil.chunks(overworld / "region"):
        rep["區塊"] += 1
        rep["排程中的方塊更新"] += len(c["block_ticks"].v[1]) if "block_ticks" in c else 0
        for sy, pal, idx in anvil.blocks(c):
            keep = [i for i, (n, _) in enumerate(pal) if n != "air"]
            if not keep:
                continue
            import numpy as np
            for y, z, x in zip(*np.nonzero(np.isin(idx, keep))):
                n, pr = pal[idx[y, z, x]]
                p = (cx * 16 + int(x), sy * 16 + int(y) - OY, cz * 16 + int(z))
                if p[1] < -1 and n in ("bedrock", "snow_block") and p not in left:
                    continue
                want = left.pop(p, None)
                rep["command_block"] += "command_block" in n
                if want is None:
                    ok = False
                else:
                    wn, wp = parse(want)
                    ok = n == wn and all(pr.get(k) == v for k, v in wp.items())
                    if n == "note_block":
                        ok &= pr["instrument"] == inst[p] and pr["powered"] == "false"
                    elif n == "powered_rail":
                        ok &= pr["powered"] == str(p[0] in on).lower()
                    elif n == "redstone_wire":
                        ok &= pr["power"] == "0"
                    elif n in ("repeater", "stone_button"):
                        ok &= pr["powered"] == "false"
                    elif n == "sticky_piston":
                        ok &= pr["extended"] == "false"
                rep["正確" if ok else "錯誤"] += 1
                if not ok and len(bad) < 12:
                    bad.append((p, n, pr, want))
    rep["缺少"] = len(left)
    carts = [[q.v for q in e["Pos"].v[1]] for _, _, c in anvil.chunks(overworld / "entities") for e in c["Entities"].v[1] if e["id"].v == "minecraft:minecart"]
    rep["礦車位置正確"] = carts == [[ch.START + .5, ch.RAIL_Y + OY + .0625, .5]]
    return dict(rep), bad, list(left.items())[:12]


def finish(world, out, name):
    """移除建造 datapack、改名稱、允許指令；複製成獨立存檔。"""
    if out.exists():
        raise FileExistsError(f"Refusing to replace existing {out}")
    shutil.copytree(world, out, ignore=shutil.ignore_patterns("session.lock", "playerdata", "stats", "advancements"))
    if (out / "datapacks").exists():
        shutil.rmtree(out / "datapacks")
    (out / "datapacks").mkdir()
    T = anvil.Tag

    def edit(d):
        d.v["LevelName"] = T(8, name)
        d.v["allowCommands"] = T(1, 1)
        d.v["GameType"] = T(3, 1)
        # The modern world format stores spawn as a compound, old versions as separate tags.
        if "spawn" in d:
            spawn = d["spawn"]
            spawn.v["pos"] = T(11, __import__("numpy").array([ch.START - 1, ch.RAIL_Y + OY, -2], dtype=">i4"))
            spawn.v["yaw"] = T(5, -90.)
            spawn.v["pitch"] = T(5, 0.)
        else:
            d.v.update(SpawnX=T(3, ch.START - 1), SpawnY=T(3, ch.RAIL_Y + OY), SpawnZ=T(3, -2), SpawnAngle=T(5, -90.))
        d.v["DataPacks"] = T(10, {"Enabled": T(9, (8, [T(8, "vanilla")])), "Disabled": T(9, (8, []))})
        d.v.pop("Player", None)
    anvil.level(out / "level.dat", edit)
    (out / "level.dat_old").unlink(missing_ok=True)
    d = anvil.level(out / "level.dat")
    return {k: d[k].v for k in ("LevelName", "GameType", "allowCommands", "SpawnX", "SpawnY", "SpawnZ", "SpawnAngle", "DayTime", "Difficulty") if k in d}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--name", default="Note Block Cart")
    ap.add_argument("--port", type=int, default=25741)
    ap.add_argument("--server-jar", type=Path, required=True, help="Official server.jar for the exact target version")
    ap.add_argument("--java", default=os.environ.get("JAVA", "java"), help="Java executable matching the game version")
    ap.add_argument("--pack-only", action="store_true", help="Write only the temporary construction datapack")

    a = ap.parse_args()
    d = Path(a.dir).resolve()
    z = json.loads((d / "notes.json").read_text(encoding="utf-8"))
    notes, T = z["notes"], z["ticks"]
    info = game_metadata(a.server_jar)
    version = z.get("minecraft_version", "1.20.1")
    if info["id"] != version:
        ap.error(f"Expected server version {version}, got {info['id']}")
    from noteblock.cart_song import configure
    allowed = configure(version)
    if any(n["instrument"] not in allowed for n in notes):
        ap.error("Notes include an instrument not available in the selected version")
    B = ch.blocks(notes, T) | decor()
    if a.pack_only:
        total, _ = write_pack(B, d / "construction", info)
        print(f"Wrote {total} commands to {d / 'construction/datapacks/cart_build'}")
        return
    srv = d / "server"
    if (srv / "world").exists() or (d / "world").exists():
        ap.error("Use a fresh output directory or move previous generated worlds aside")
    srv.mkdir(parents=True, exist_ok=True)
    if a.server_jar.resolve() != (srv / "server.jar").resolve():
        shutil.copyfile(a.server_jar, srv / "server.jar")
    rt.JAVA = a.java
    rep = {"notes": len(notes), "ticks": T, "blocks": len(B), "minecraft_version": version, **build(B, srv, a.port, info)}
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    v, bad, lost = verify(srv / "world", B, notes, T)
    print(json.dumps(v, ensure_ascii=False), *bad, *lost, sep="\n", flush=True)
    if v.get("錯誤") or v["缺少"] or v["command_block"] or not v["礦車位置正確"] or rep["log_problems"]:
        raise RuntimeError("World verification failed; inspect the build log above")
    rep |= {"verify": v, "level": finish(srv / "world", d / "world", a.name)}
    (d / "build_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep["level"], ensure_ascii=False), "建造", "通過" if not v.get("錯誤") and not v["缺少"] and not v["command_block"] and v["礦車位置正確"] and not rep["log_problems"] else "有問題", flush=True)


if __name__ == "__main__":
    main()
