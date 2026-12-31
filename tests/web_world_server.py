"""把網頁產生的世界放進官方伺服器：載入、按下開始、逐顆記錄音符盒觸發的 tick、存檔後逐格核對。

    python tests/web_world_server.py <含 world.zip、notes.json 的資料夾> --server-jar server.jar --java java

只在測試用的副本裡加一個探針資料包；世界本身不變。適合幾秒的短世界（每顆音符每 tick 查一次）。
"""
import argparse, gzip, json, re, shutil, sys, time, zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import anvil  # noqa: E402
import cart_build as cb  # noqa: E402
import redstone_test as rt  # noqa: E402
from noteblock import cart_hall as ch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path); ap.add_argument("--server-jar", type=Path, required=True); ap.add_argument("--java", required=True); ap.add_argument("--port", type=int, default=25747)
    a = ap.parse_args(); d = a.dir.resolve(); z = json.loads((d / "notes.json").read_text(encoding="utf-8")); notes, T = z["notes"], z["ticks"]
    srv = d / f"server-{int(time.time())}"; cb.server_files(srv, a.port, view=4, sim=4); shutil.copyfile(a.server_jar, srv / "server.jar")
    with zipfile.ZipFile(d / "world.zip") as f:
        top = {n.split("/")[0] for n in f.namelist()}; assert len(top) == 1 and f.testzip() is None; f.extractall(srv / "x")
    (srv / "x" / top.pop()).rename(srv / "world")
    info = cb.game_metadata(a.server_jar); pv = info["pack_version"]; pv = pv.get("data", pv.get("data_major")); new = pv >= 82
    p = srv / "world/datapacks/probe"; fd = p / "data/probe" / ("function" if pv >= 48 else "functions"); tg = p / "data/minecraft/tags" / ("function" if pv >= 48 else "functions"); fd.mkdir(parents=True); tg.mkdir(parents=True)
    m = {"description": "probe", **({"min_format": [pv, 0], "max_format": [pv, 99]} if new else {"pack_format": pv})}; (p / "pack.mcmeta").write_text(json.dumps({"pack": m}))
    (tg / "tick.json").write_text('{"values":["probe:tick"]}')
    Y, X = cb.OY, ch.START; gold = f"{X + 3} {ch.RAIL_Y + 1 + Y} 1"; at = lambda n: f"{n['x']} {n['y'] + Y} {n['z']}"
    (fd / "tick.mcfunction").write_text("scoreboard players add now t 1\n" + "\n".join(f"execute if score on t matches 1 if block {at(n)} minecraft:note_block[powered=true] unless score n{i} t matches 0.. store result score n{i} t run scoreboard players get now t" for i, n in enumerate(notes)))
    (fd / "go.mcfunction").write_text(f"scoreboard players set on t 1\nscoreboard players set now t 0\nsetblock {gold} minecraft:redstone_block\nschedule function probe:off 20t\n")
    (fd / "off.mcfunction").write_text(f"setblock {gold} minecraft:gold_block\n")
    rt.SRV, rt.JAVA = srv, a.java; s = rt.Server(); x1 = max(n["x"] for n in notes) + 40
    try:
        s.wait_for(r"Done \(", 180)
        for c in ("scoreboard objectives add t dummy", f"forceload add -48 -56 {min(x1, 200)} 55", 'datapack enable "file/probe"'):
            s.send(c)
        time.sleep(8); s.send("data get entity @e[type=minecart,limit=1] Pos"); time.sleep(.5); s.send("function probe:go"); time.sleep((ch.FIRST + T) * .05 + 4); s.send("data get entity @e[type=minecart,limit=1] Pos"); s.send("save-all flush"); s.wait_for("Saved the game", 60)
    finally:
        s.send("stop"); s.p.wait(timeout=120)
    text = "\n".join(s.log); board = next(f for f in (srv / "world/data/minecraft/scoreboard.dat", srv / "world/data/scoreboard.dat") if f.exists())
    got = {int(q["Name"].v[1:]): q["Score"].v for q in anvil.loads(gzip.decompress(board.read_bytes()))["data"]["PlayerScores"].v[1] if re.fullmatch(r"n\d+", q["Name"].v)}; off = Counter(got[i] - n["tick"] if i in got else "沒響" for i, n in enumerate(notes))
    v, bad, lost = cb.verify(srv / "world", ch.blocks(notes, T) | cb.decor(), notes, T)
    log = [l for l in s.log if re.search(r"ERROR|WARN|Exception|Unknown", l) and not re.search(r"OFFLINE|authenticat|hackers|insecure|offline|online-mode|Yggdrasil|Ambiguity|spoof|usernames|MinecraftClientException", l)]
    print(json.dumps({"版本": info["id"], "音符": len(notes), "觸發 tick − 歌曲 tick": {str(k): n for k, n in off.items()}, "礦車位置": re.findall(r"entity data: \[(-?[\d.]+)d", text), "播放並存檔後逐格核對": {k: v.get(k, 0) for k in ("正確", "錯誤", "缺少")}, "差異": [str(q) for q in (bad + lost)[:4] if "oak_sign" not in str(q)], "伺服器警告": log[:6]}, ensure_ascii=False, indent=1))
    sys.exit(not (len(off) == 1 and "沒響" not in off and not v.get("錯誤")))


if __name__ == "__main__":
    main()
