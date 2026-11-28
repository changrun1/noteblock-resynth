"""音符盒 datapack v2 佈局：兩層獨立中繼器線（偶數/奇數 tick），每 tick 52 個音符盒。

座標（相對原點，第 k 段中心 x0 = 3k）：
  偶數層：石頭 y=3、紅石粉 y=4、音符盒 y=3、樂器方塊 y=2、音符盒上方空氣 y=4
  奇數層：石頭 y=0、紅石粉 y=1、音符盒 y=0、樂器方塊 y=-1、音符盒上方空氣 y=1
  每段：紅石粉沿 z 從 -13 到 13；音符盒在 x0-1 與 x0+1、z≠0（共 52 格/層）
  段間連接（z=0）：x0+1 中繼器(1 檔=2 gt)、x0+2 紅石粉 → 下一段中心
  偶數層第 k 段在啟動後 2k gt 觸發 → 歌曲 tick 2k；奇數層晚 1 gt 啟動 → 歌曲 tick 2k+1
沙子（snare）會掉落：偶數層的 snare 需要在 y=1 放支撐，會占用奇數層同一格，分配時會避開。
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NS = "music"
ZMAX = 13
LAYER = {0: {"stone": 3, "dust": 4}, 1: {"stone": 0, "dust": 1}}  # 0=偶數 tick, 1=奇數 tick
CAM_Y = 7.0
MAX_DIST = 48.0
INSTRUMENT_BLOCK = {
    "harp": "minecraft:dirt", "harp2": "minecraft:dirt", "bass": "minecraft:oak_planks",
    "bassattack": "minecraft:oak_planks", "bd": "minecraft:stone", "snare": "minecraft:sand",
    "hat": "minecraft:glass", "guitar": "minecraft:white_wool", "flute": "minecraft:clay",
    "bell": "minecraft:gold_block", "icechime": "minecraft:packed_ice", "chime": "minecraft:packed_ice",
    "xylobone": "minecraft:bone_block", "xylophone": "minecraft:bone_block",
    "iron_xylophone": "minecraft:iron_block", "cow_bell": "minecraft:soul_sand",
    "didgeridoo": "minecraft:pumpkin", "bit": "minecraft:emerald_block", "banjo": "minecraft:hay_block",
    "pling": "minecraft:glowstone",
}
INSTRUMENT_NAME = {  # note_block 的 instrument 屬性值，驗證用
    "harp": "harp", "harp2": "harp", "bass": "bass", "bassattack": "bass", "bd": "basedrum", "snare": "snare",
    "hat": "hat", "guitar": "guitar", "flute": "flute", "bell": "bell", "icechime": "chime", "chime": "chime",
    "xylobone": "xylophone", "xylophone": "xylophone", "iron_xylophone": "iron_xylophone",
    "cow_bell": "cow_bell", "didgeridoo": "didgeridoo", "bit": "bit", "banjo": "banjo", "pling": "pling",
}


def slots():
    """一段裡的音符盒位置 (dx, z)，依離中心（鏡頭正下方）由近到遠排序。"""
    s = [(dx, z) for z in range(-ZMAX, ZMAX + 1) if z != 0 for dx in (-1, 1)]
    return sorted(s, key=lambda p: (abs(p[1]), p[1] < 0, p[0]))


def assign(commands):
    """把每個 hit 放到具體方塊。回傳 placements 與被丟棄數。大聲的音（同 tick 重複多次的）優先放近的位置。"""
    by_tick = defaultdict(list)
    for c in commands:
        by_tick[c["tick"]].append(c)
    seg_count = max(by_tick) // 2 + 1
    placements, dropped = [], 0
    order = slots()
    for k in range(seg_count):
        reserved_odd = set()
        for parity in (0, 1):
            t = 2 * k + parity
            hits = by_tick.get(t, [])
            # 同一個音的多次 hit 放在一起；hit 多的（大聲）先放
            groups = defaultdict(list)
            for h in hits:
                groups[(h["instrument"], h["note"])].append(h)
            ordered = [h for g in sorted(groups.values(), key=len, reverse=True) for h in g]
            free = [p for p in order if not (parity == 1 and p in reserved_odd)]
            for h in ordered:
                if not free:
                    dropped += 1
                    continue
                if parity == 0 and h["instrument"] == "snare":
                    p = free.pop(0)
                    reserved_odd.add(p)  # y=1 要放支撐，奇數層同格不能用
                else:
                    p = free.pop(0)
                placements.append({"tick": t, "seg": k, "parity": parity, "x": 3 * k + p[0], "z": p[1],
                                   "y": LAYER[parity]["stone"], "instrument": h["instrument"], "note": h["note"]})
    return placements, dropped, seg_count


def build_commands(placements, seg_count):
    """回傳每一段的指令列表（list of list）。"""
    per_seg = []
    by_seg = defaultdict(list)
    for p in placements:
        by_seg[p["seg"]].append(p)
    for k in range(seg_count):
        cmds = []
        per_seg.append(cmds)
        x0 = 3 * k
        # 第 k 段擁有 x0..x0+2（x0-1 是上一段的連接欄，不能清）；第 0 段另外清 x=-1
        x_lo = -1 if k == 0 else x0
        cmds.append(f"fill ~{x_lo} ~-2 ~{-ZMAX - 1} ~{x0 + 2} ~5 ~{ZMAX + 1} minecraft:air")
        for parity, L in LAYER.items():
            ys, yd = L["stone"], L["dust"]
            cmds.append(f"fill ~{x0} ~{ys} ~{-ZMAX} ~{x0} ~{ys} ~{ZMAX} minecraft:stone")
            cmds.append(f"fill ~{x0} ~{yd} ~{-ZMAX} ~{x0} ~{yd} ~{ZMAX} minecraft:redstone_wire")
            if k < seg_count - 1:
                cmds.append(f"setblock ~{x0 + 1} ~{ys} ~0 minecraft:stone")
                cmds.append(f"setblock ~{x0 + 1} ~{yd} ~0 minecraft:repeater[delay=1,facing=west]")
                cmds.append(f"setblock ~{x0 + 2} ~{ys} ~0 minecraft:stone")
                cmds.append(f"setblock ~{x0 + 2} ~{yd} ~0 minecraft:redstone_wire")
        for p in by_seg[k]:
            x, y, z = p["x"], p["y"], p["z"]
            blk = INSTRUMENT_BLOCK.get(p["instrument"], "minecraft:dirt")
            if blk == "minecraft:sand":
                cmds.append(f"setblock ~{x} ~{y - 2} ~{z} minecraft:glass")  # 支撐
            cmds.append(f"setblock ~{x} ~{y - 1} ~{z} {blk}")
            cmds.append(f"setblock ~{x} ~{y} ~{z} minecraft:note_block[note={p['note']}]")
    return per_seg


def mean_gain(placements, cam_dx, cam_y=CAM_Y):
    d = []
    for p in placements:
        tau = p["tick"] + 0.0  # 第 τ gt 觸發；鏡頭在 x = 1.5τ + cam_dx
        cx = 1.5 * tau + cam_dx
        d.append(np.sqrt((p["x"] + 0.5 - cx) ** 2 + (p["y"] + 0.5 - cam_y) ** 2 + (p["z"] + 0.5 - 0.5) ** 2))
    return float(np.clip(1 - np.array(d) / MAX_DIST, 0, 1).mean())


def write_fn(d, name, lines):
    (d / f"{name}.mcfunction").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cb(kind, pos, facing, command, auto=False):
    block = {"impulse": "command_block", "chain": "chain_command_block", "repeat": "repeating_command_block"}[kind]
    nbt = "{" + ("auto:1b," if auto else "") + f"Command:'{command}'" + "}"
    return f"setblock ~{pos[0]} ~{pos[1]} ~{pos[2]} minecraft:{block}[facing={facing}]{nbt}"


def rel(target, here, center=False):
    off = 0.5 if center else 0.0
    return " ".join(f"~{t - h - off:.2f}".replace(".00", "") for t, h in zip(target, here))


def station(x_end, cam):
    """起點旁的指令方塊。開始鍵：標記玩家、放鏡頭、切旁觀者、放偶數層啟動紅石塊、觸發 CB2；
    CB2 隔 1 gt 執行，放奇數層啟動紅石塊。"""
    kick_even, kick_odd = (-1, LAYER[0]["dust"], 0), (-1, LAYER[1]["dust"], 0)
    stand = "@e[type=armor_stand,tag=music_cam]"
    nbt_stand = '{Tags:["music_cam","new"],Invisible:1b,Marker:1b,NoGravity:1b,Invulnerable:1b,Rotation:[-90f,35f]}'
    s = []
    start = [(-6, 4, 3 + i) for i in range(6)]
    cb2 = (-8, 4, 3)
    cmds = ["tag @p add music_listener", f"kill {stand}",
            None,  # summon
            "gamemode spectator @a[tag=music_listener]",
            None,  # kick even
            None]  # trigger CB2
    cmds[2] = f"summon armor_stand {rel(cam, start[2], center=True)} {nbt_stand}"
    cmds[4] = f"setblock {rel(kick_even, start[4])} minecraft:redstone_block"
    cmds[5] = f"setblock {rel((cb2[0], cb2[1] + 1, cb2[2]), start[5])} minecraft:redstone_block"
    for i, (pos, c) in enumerate(zip(start, cmds)):
        s.append(cb("impulse" if i == 0 else "chain", pos, "south", c, auto=i > 0))
    s.append(f"setblock ~{start[0][0]} ~{start[0][1] + 1} ~{start[0][2]} minecraft:stone_button[face=floor]")
    s.append(cb("impulse", cb2, "south", f"setblock {rel(kick_odd, cb2)} minecraft:redstone_block"))
    # 鏡頭：每 gt 前進 1.5 格（每段 3 格、每段 2 gt）
    chain = [
        f"execute as @a[tag=music_listener,tag=!music_spec] if entity @e[type=armor_stand,tag=music_cam,tag=!new] run spectate {stand}[limit=1] @s".replace(f"{stand}[limit=1]", "@e[type=armor_stand,tag=music_cam,limit=1]"),
        "execute if entity @e[type=armor_stand,tag=music_cam,tag=!new] run tag @a[tag=music_listener] add music_spec",
        f"tag {stand} remove new",
        f"execute as {stand} at @s run tp @s ~1.5 ~ ~",
        f"execute if entity @e[type=armor_stand,tag=music_cam,distance={x_end}..] run gamemode creative @a[tag=music_listener]",
        f"kill @e[type=armor_stand,tag=music_cam,distance={x_end}..]",
        f"execute unless entity {stand} run tag @a remove music_spec",
        f"execute unless entity {stand} run tag @a remove music_listener",
    ]
    for i, c in enumerate(chain):
        s.append(cb("repeat" if i == 0 else "chain", (-10, 4, 3 + i), "south", c, auto=True))
    # 重設：拿掉兩個啟動紅石塊與 CB2 的紅石塊、收鏡頭、切回創造
    rs = [(-6, 4, -3 - i) for i in range(6)]
    rcmds = [f"setblock {rel(kick_even, rs[0])} minecraft:air",
             f"setblock {rel(kick_odd, rs[1])} minecraft:air",
             f"setblock {rel((cb2[0], cb2[1] + 1, cb2[2]), rs[2])} minecraft:air",
             "gamemode creative @a[tag=music_listener]", f"kill {stand}", "tag @a remove music_listener"]
    for i, (pos, c) in enumerate(zip(rs, rcmds)):
        s.append(cb("impulse" if i == 0 else "chain", pos, "north", c, auto=i > 0))
    s.append(f"setblock ~{rs[0][0]} ~{rs[0][1] + 1} ~{rs[0][2]} minecraft:stone_button[face=floor]")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", default=str(ROOT / "output" / "datapack_v2"))
    ap.add_argument("--pack-format", type=int, default=15)
    a = ap.parse_args()
    commands = json.load(open(a.input, encoding="utf-8"))
    placements, dropped, seg_count = assign(commands)
    x_end = 3 * seg_count + 2
    print(f"{len(commands)} hits → 放置 {len(placements)}，超出容量丟棄 {dropped}；{seg_count} 段、長 {x_end} 格")

    cam_dx = -0.25  # 偶數層音符盒平均在 1.5τ+0.5、奇數層 1.5τ-1，取中間
    cam = (cam_dx, CAM_Y, 0.5)
    print(f"平均距離增益 {mean_gain(placements, cam_dx):.3f}")

    dp = Path(a.output_dir) / "music_pack"
    if dp.exists():
        shutil.rmtree(dp)
    fd = dp / "data" / NS / ("function" if a.pack_format >= 45 else "functions")
    fd.mkdir(parents=True)
    (dp / "pack.mcmeta").write_text(json.dumps({"pack": {"pack_format": a.pack_format, "description": "Note block music v2"}}), encoding="utf-8")
    at_origin = "execute at @e[type=marker,tag=music_origin,limit=1] run"
    per_seg = build_commands(placements, seg_count)
    per_seg[0] = station(x_end + 50, cam) + per_seg[0]
    # 分區建造：一次只強制載入一區（約 510 格、≤100 區塊），確認全部載入才放方塊，蓋完就解除。
    # 播放時只保留起點控制台那 4 個區塊強制載入，其餘由跟著鏡頭移動的玩家自己載入。
    SEC = 170  # 每區 170 段 = 510 格
    origin_area = f"~-12 ~{-ZMAX - 2} ~2 ~{ZMAX + 2}"
    sections = [list(range(i, min(i + SEC, seg_count))) for i in range(0, seg_count, SEC)]
    rm_all = [f"{at_origin} forceload remove {origin_area}"]
    total_cmds = 0
    for j, segs in enumerate(sections):
        xa, xb = 3 * segs[0] - 2, 3 * segs[-1] + 3
        area = f"~{xa} ~{-ZMAX - 2} ~{xb} ~{ZMAX + 2}"
        rm_all.append(f"{at_origin} forceload remove {area}")
        cmds = [c for k in segs for c in per_seg[k]]
        total_cmds += len(cmds)
        batches = [cmds[i:i + 8000] for i in range(0, len(cmds), 8000)]
        # 等待：檢查這一區每個區塊都載入了
        checks = ["scoreboard players set #ok music_build 1"]
        # 檢查點間距 ≤15 且都在強制載入範圍內 → 範圍內每個區塊至少被檢查一次
        for cx in sorted(set(list(range(xa, xb + 1, 15)) + [xb])):
            for cz in (-15, 0, 15):
                checks.append(f"execute at @e[type=marker,tag=music_origin,limit=1] unless loaded ~{cx} ~ ~{cz} "
                              f"run scoreboard players set #ok music_build 0")
        # 最後一區蓋完：起點控制台重新強制載入（第 0 區的範圍與它重疊，解除時會一起被解除）
        if j + 1 < len(sections):
            finish = [f"schedule function {NS}:sec_{j + 1}_load 1t"]
        else:
            finish = [f"{at_origin} forceload add {origin_area}",
                      "say 建造完成！起點旁 z=+3 的按鈕開始、z=-3 的按鈕重設"]
        write_fn(fd, f"sec_{j}_load", [f"{at_origin} forceload add {area}", f"schedule function {NS}:sec_{j}_wait 10t"])
        write_fn(fd, f"sec_{j}_wait", checks + [
            f"execute if score #ok music_build matches 1 run function {NS}:sec_{j}_b0",
            f"execute if score #ok music_build matches 0 run schedule function {NS}:sec_{j}_wait 5t"])
        for i, ch in enumerate(batches):
            write_fn(fd, f"sec_{j}_b{i}_raw", ch)
            if i + 1 < len(batches):
                tail = [f"schedule function {NS}:sec_{j}_b{i + 1} 1t"]
            else:
                tail = [f"{at_origin} forceload remove {area}", f"say 建造進度 {j + 1}/{len(sections)}"] + finish
            write_fn(fd, f"sec_{j}_b{i}", [f"{at_origin} function {NS}:sec_{j}_b{i}_raw"] + tail)
    write_fn(fd, "play", [f"function {NS}:unload", "kill @e[type=marker,tag=music_origin]",
                          "execute align xyz run summon marker ~ ~ ~ {Tags:[\"music_origin\"]}",
                          "gamerule commandBlockOutput false", "scoreboard objectives add music_build dummy",
                          f"{at_origin} forceload add {origin_area}",
                          f"say 開始分區建造，共 {len(sections)} 區", f"schedule function {NS}:sec_0_load 20t"])
    write_fn(fd, "unload", rm_all)
    build = [None] * total_cmds
    chunks = sections
    json.dump(placements, open(Path(a.output_dir) / "placements.json", "w", encoding="utf-8"))
    print(f"{len(build)} 指令、{len(chunks)} 區 → {dp}")


if __name__ == "__main__":
    main()
