import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

# Configuration
ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = ROOT / "output" / "song" / "光年之外_vocal_optimized" / "minecraft_commands.json"
OUTPUT_DIR = ROOT / "output" / "datapack"
DATAPACK_NAME = "music_pack"
NS = "music"

# 紅石粉從中繼器/紅石塊出來強度 15，每格 -1：偶數線 z=1..14、奇數線 z=-1..-15 才會被觸發
EVEN_MAX, ODD_MAX = 14, 15
PISTON_DELAY = 3  # 奇數 tick 線的活塞延遲（原設計假設值，未進遊戲驗證）
MAX_DIST = 48.0

# Instrument to Block Mapping
INSTRUMENT_MAPPING = {
    "harp": "minecraft:dirt",
    "harp2": "minecraft:dirt",  # 遊戲裡 harp 實際播的是 harp2.ogg
    "bass": "minecraft:oak_planks",
    "bassattack": "minecraft:oak_planks",  # 遊戲裡 bass 實際播的是 bassattack.ogg
    "bd": "minecraft:stone",
    "snare": "minecraft:sand",
    "hat": "minecraft:glass",
    "guitar": "minecraft:white_wool",
    "flute": "minecraft:clay",
    "bell": "minecraft:gold_block",
    "chime": "minecraft:packed_ice",
    "icechime": "minecraft:packed_ice",
    "xylophone": "minecraft:bone_block",
    "xylobone": "minecraft:bone_block",
    "iron_xylophone": "minecraft:iron_block",
    "cow_bell": "minecraft:soul_sand",
    "didgeridoo": "minecraft:pumpkin",
    "bit": "minecraft:emerald_block",
    "banjo": "minecraft:hay_block",
    "pling": "minecraft:glowstone",
}
DEFAULT_BLOCK = "minecraft:dirt"  # Default to Harp


def geometric_median(points, weights=None, iters=200):
    p = np.asarray(points, float)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    x = (p * w[:, None]).sum(0) / w.sum()
    for _ in range(iters):
        d = np.maximum(np.linalg.norm(p - x, axis=1), 1e-6)
        x = ((p * (w / d)[:, None]).sum(0)) / (w / d).sum()
    return x


def mean_gain(points, at):
    d = np.linalg.norm(np.asarray(points) - at, axis=1)
    return float(np.clip(1 - d / MAX_DIST, 0, 1).mean())


def write_fn(functions_dir, name, lines):
    with open(functions_dir / f"{name}.mcfunction", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate Minecraft Datapack from JSON commands")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT_FILE), help="Path to the input JSON file")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--pack-format", type=int, default=15, help="15 = 1.20.1")
    args = parser.parse_args()

    input_file = args.input
    print(f"Reading {input_file}...")
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        return
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Group notes by tick
    notes_by_tick = {}
    max_tick = 0
    for entry in data:
        tick = entry['tick']
        max_tick = max(max_tick, tick)
        notes_by_tick.setdefault(tick, []).append(entry)

    # 超過紅石粉傳導距離的音放了也不會響，直接截掉
    dropped = 0
    for tick, notes in notes_by_tick.items():
        cap = ODD_MAX if tick % 2 else EVEN_MAX
        if len(notes) > cap:
            dropped += len(notes) - cap
            notes_by_tick[tick] = notes[:cap]
    print(f"Max tick: {max_tick}")
    print(f"Total notes: {len(data)}  (超過紅石粉範圍而截掉: {dropped})")

    # Prepare Datapack Structure
    datapack_path = Path(args.output_dir) / DATAPACK_NAME
    if datapack_path.exists():
        shutil.rmtree(datapack_path)
    folder = "function" if args.pack_format >= 45 else "functions"
    functions_dir = datapack_path / "data" / NS / folder
    functions_dir.mkdir(parents=True)
    with open(datapack_path / "pack.mcmeta", 'w') as f:
        json.dump({"pack": {"pack_format": args.pack_format, "description": "Generated Music Datapack"}}, f, indent=4)

    # ---------- 建造指令（佈局與原版相同） ----------
    commands = []
    start_tick = -2
    min_z, max_z = 0, 0
    for t_main in range(start_tick, max_tick + 1, 2):
        base_x = t_main - start_tick
        notes_even = notes_by_tick.get(t_main, [])
        notes_odd = notes_by_tick.get(t_main + 3, [])

        z_even_map = {i + 1: note for i, note in enumerate(notes_even)}
        z_odd_map = {-(i + 1): note for i, note in enumerate(notes_odd)}
        max_even_z = max(z_even_map.keys()) if z_even_map else 0
        min_odd_z = min(z_odd_map.keys()) if z_odd_map else 0
        has_odd = bool(z_odd_map)
        min_z, max_z = min(min_z, min_odd_z), max(max_z, max_even_z)

        main_wire_min_z = -1 if has_odd else 0
        main_wire_max_z = max(0, max_even_z)

        # 1. Main wire line (Y=5) on supports / piston (Y=4)
        for z in range(main_wire_min_z, main_wire_max_z + 1):
            if z == -1 and has_odd:
                commands.append(f"setblock ~{base_x} ~4 ~{z} minecraft:sticky_piston[facing=down]")
            else:
                commands.append(f"setblock ~{base_x} ~4 ~{z} minecraft:stone")
            commands.append(f"setblock ~{base_x} ~5 ~{z} minecraft:redstone_wire")

        # 2. Repeater to next segment
        commands.append(f"setblock ~{base_x + 1} ~4 ~ minecraft:stone")
        commands.append(f"setblock ~{base_x + 1} ~5 ~ minecraft:repeater[delay=1,facing=west]")

        # 3. Even notes (Z > 0)
        for z, note in z_even_map.items():
            block_under = INSTRUMENT_MAPPING.get(note['instrument'], DEFAULT_BLOCK)
            commands.append(f"setblock ~{base_x + 1} ~4 ~{z} minecraft:note_block[note={note['note']}]")
            commands.append(f"setblock ~{base_x + 1} ~3 ~{z} {block_under}")
            commands.append(f"setblock ~{base_x + 1} ~5 ~{z} minecraft:air")

        # 4. Odd notes (Z < 0) via piston-moved redstone block
        if has_odd:
            commands.append(f"setblock ~{base_x} ~3 ~-1 minecraft:slime_block")
            commands.append(f"setblock ~{base_x} ~2 ~-1 minecraft:redstone_block")
            commands.append(f"setblock ~{base_x} ~1 ~-1 minecraft:air")
            for z in range(min_odd_z, -1 + 1):
                commands.append(f"setblock ~{base_x} ~-1 ~{z} minecraft:stone")
                commands.append(f"setblock ~{base_x} ~0 ~{z} minecraft:redstone_wire")
                if z in z_odd_map:
                    note = z_odd_map[z]
                    block_under = INSTRUMENT_MAPPING.get(note['instrument'], DEFAULT_BLOCK)
                    commands.append(f"setblock ~{base_x + 1} ~-1 ~{z} minecraft:note_block[note={note['note']}]")
                    commands.append(f"setblock ~{base_x + 1} ~-2 ~{z} {block_under}")
                    commands.append(f"setblock ~{base_x + 1} ~0 ~{z} minecraft:air")

        # 5. Walkway (Y=6 Glass, Y=7 Fence)
        for z_walk in [-1, 0, 1]:
            commands.append(f"setblock ~{base_x} ~6 ~{z_walk} minecraft:glass")
            commands.append(f"setblock ~{base_x + 1} ~6 ~{z_walk} minecraft:glass")
        for z_fence in [-1, 1]:
            commands.append(f"setblock ~{base_x} ~7 ~{z_fence} minecraft:oak_fence")
            commands.append(f"setblock ~{base_x + 1} ~7 ~{z_fence} minecraft:oak_fence")

    x_max = (max_tick - start_tick) + 2

    # ---------- 最佳收音位置 ----------
    # 啟動後第 τ tick：偶數線音符盒在 x=τ+1、奇數線在 x=τ+1-PISTON_DELAY（相對原點，方塊中心 +0.5）
    pts = []
    for tick, notes in notes_by_tick.items():
        odd = tick % 2 == 1
        for i, _ in enumerate(notes):
            if odd:
                pts.append((1 - PISTON_DELAY + 0.5, -0.5, -(i + 1) + 0.5))
            else:
                pts.append((1 + 0.5, 4.5, (i + 1) + 0.5))
    best = geometric_median(pts)
    walk = np.array([best[0], 7 + 1.62, 0.5])  # 走道上方、人眼高度
    print(f"平均距離增益：結構內最佳點 {mean_gain(pts, best):.3f}  走道上方 {mean_gain(pts, walk):.3f}  (1.0 = 無衰減)")
    cam = tuple(walk)  # 鏡頭（耳朵）位置

    # ---------- function 檔 ----------
    MAX_COMMANDS = 10000
    chunks = [commands[i:i + MAX_COMMANDS] for i in range(0, len(commands), MAX_COMMANDS)]
    at_origin = f"execute at @e[type=marker,tag=music_origin,limit=1] run"

    # 強制載入整個結構範圍（每條指令 ≤256 區塊）
    fl_add, fl_remove = [], []
    for x0 in range(-2, x_max + 1, 1000):
        x1 = min(x0 + 999, x_max)
        area = f"~{x0} ~{min_z - 1} ~{x1} ~{max_z + 1}"
        fl_add.append(f"{at_origin} forceload add {area}")
        fl_remove.append(f"{at_origin} forceload remove {area}")

    write_fn(functions_dir, "play", [
        f"function {NS}:unload",  # 若之前建過，先解除舊位置的強制載入
        "kill @e[type=marker,tag=music_origin]",
        "execute align xyz run summon marker ~ ~ ~ {Tags:[\"music_origin\"]}",
        "gamerule commandBlockOutput false",
        *fl_add,
        "say 區塊強制載入中，5 秒後開始建造…",
        f"schedule function {NS}:build_0 100t",
    ])
    for i, chunk in enumerate(chunks):
        write_fn(functions_dir, f"build_{i}_raw", chunk)
        nxt = (f"schedule function {NS}:build_{i + 1} 1t" if i + 1 < len(chunks)
               else "say 建造完成！起點旁 z=+3 的按鈕開始、z=-3 的按鈕重設")
        write_fn(functions_dir, f"build_{i}", [f"{at_origin} function {NS}:build_{i}_raw", nxt])

    # ---------- 起點旁的指令方塊控制台（跟隨不靠 datapack 函式，全在世界裡的指令方塊） ----------
    # 啟動紅石塊放在 (-1,5,0)，緊貼第一段主線紅石粉。控制台在 x=-3 / x=-5，離電路至少 2 格。
    def cb(kind, pos, facing, command, auto=False):
        x, y, z = pos
        block = {"impulse": "command_block", "chain": "chain_command_block",
                 "repeat": "repeating_command_block"}[kind]
        nbt = "{" + (f"auto:1b," if auto else "") + f"Command:'{command}'" + "}"
        return f"setblock ~{x} ~{y} ~{z} minecraft:{block}[facing={facing}]{nbt}"

    def rel(target, here, center=False):  # 指令方塊以自身方塊中心為執行位置
        off = 0.5 if center else 0.0
        return "".join(f" ~{t - h - off:.2f}".replace(".00", "") for t, h in zip(target, here)).strip()

    kick = (-1, 5, 0)
    station = []
    # 鏡頭：隱形、無重力的盔甲座（Marker 盔甲座眼高為 0，所以直接放在耳朵位置），面向 +X、往下看 25 度。
    # 玩家用 /spectate 附在它身上：客戶端會平滑內插實體移動，不會掉落、不會被活塞推、也不在方塊裡。
    stand = "@e[type=armor_stand,tag=music_cam]"
    stand1 = "@e[type=armor_stand,tag=music_cam,limit=1]"
    nbt_stand = '{Tags:["music_cam","new"],Invisible:1b,Marker:1b,NoGravity:1b,Invulnerable:1b,Rotation:[-90f,25f]}'
    # 開始：按鈕 → 標記玩家、放鏡頭、切旁觀者、放紅石塊
    a, b, c, d, e = (-3, 5, 3), (-3, 5, 4), (-3, 5, 5), (-3, 5, 6), (-3, 5, 7)
    station += [
        cb("impulse", a, "south", "tag @p add music_listener"),
        cb("chain", b, "south", f"kill {stand}", auto=True),
        cb("chain", c, "south", f"summon armor_stand {rel(cam, c, center=True)} {nbt_stand}", auto=True),
        cb("chain", d, "south", "gamemode spectator @a[tag=music_listener]", auto=True),
        cb("chain", e, "south", f"setblock {rel(kick, e)} minecraft:redstone_block", auto=True),
        "setblock ~-3 ~6 ~3 minecraft:stone_button[face=floor]",
    ]
    # 跟隨：重複型指令方塊鏈（每 tick）
    end_dist = x_max + 45
    chain = [
        # 鏡頭生成後隔一 tick 才 spectate（客戶端要先收到這個實體）
        f"execute as @a[tag=music_listener,tag=!music_spec] if entity @e[type=armor_stand,tag=music_cam,tag=!new] run spectate {stand1} @s",
        f"execute if entity @e[type=armor_stand,tag=music_cam,tag=!new] run tag @a[tag=music_listener] add music_spec",
        f"tag {stand} remove new",
        f"execute as {stand} at @s run tp @s ~1 ~ ~",
        f"execute if entity @e[type=armor_stand,tag=music_cam,distance={end_dist}..] run gamemode creative @a[tag=music_listener]",
        f"kill @e[type=armor_stand,tag=music_cam,distance={end_dist}..]",
        f"execute unless entity {stand} run tag @a remove music_spec",
        f"execute unless entity {stand} run tag @a remove music_listener",
    ]
    for i, cmd in enumerate(chain):
        station.append(cb("repeat" if i == 0 else "chain", (-5, 5, 3 + i), "south", cmd, auto=True))
    # 重設：按鈕 → 拿掉紅石塊、收鏡頭、切回創造
    e1, e2, e3, e4 = (-3, 5, -3), (-3, 5, -4), (-3, 5, -5), (-3, 5, -6)
    station += [
        cb("impulse", e1, "north", f"setblock {rel(kick, e1)} minecraft:air"),
        cb("chain", e2, "north", "gamemode creative @a[tag=music_listener]", auto=True),
        cb("chain", e3, "north", f"kill {stand}", auto=True),
        cb("chain", e4, "north", "tag @a remove music_listener", auto=True),
        "setblock ~-3 ~6 ~-3 minecraft:stone_button[face=floor]",
    ]
    with open(functions_dir / "build_0_raw.mcfunction", "a", encoding="utf-8") as f:
        f.write("\n".join(station) + "\n")

    write_fn(functions_dir, "unload", fl_remove + ["say 已解除強制載入"])

    print(f"Total {len(commands)} build commands in {len(chunks)} chunks; 結構長 {x_max} 格, z {min_z}..{max_z}")
    print(f"鏡頭位置（相對原點、相對波前）: x{cam[0]:+.2f} y{cam[1]:+.2f} z{cam[2]:+.2f}")
    print("Done.")


if __name__ == "__main__":
    main()
