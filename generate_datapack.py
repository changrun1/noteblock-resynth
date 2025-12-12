import argparse
import json
import os
import shutil

# Configuration
DEFAULT_INPUT_FILE = r"D:\projects\minecraft\sound\output\song\光年之外_vocal_optimized\minecraft_commands.json"
OUTPUT_DIR = r"D:\projects\minecraft\sound\output\datapack"
DATAPACK_NAME = "music_pack"
FUNCTION_NAMESPACE = "music"
FUNCTION_NAME = "play"

# Instrument to Block Mapping
INSTRUMENT_MAPPING = {
    "harp": "minecraft:dirt",
    "harp2": "minecraft:dirt",  # Fallback
    "bass": "minecraft:oak_planks",
    "bassattack": "minecraft:oak_planks", # Fallback
    "bd": "minecraft:stone",
    "snare": "minecraft:sand",
    "hat": "minecraft:glass",
    "guitar": "minecraft:white_wool",
    "flute": "minecraft:clay",
    "bell": "minecraft:gold_block",
    "chime": "minecraft:packed_ice",
    "icechime": "minecraft:packed_ice", # Fallback
    "xylophone": "minecraft:bone_block",
    "xylobone": "minecraft:bone_block", # Fallback
    "iron_xylophone": "minecraft:iron_block",
    "cow_bell": "minecraft:soul_sand",
    "didgeridoo": "minecraft:pumpkin",
    "bit": "minecraft:emerald_block",
    "banjo": "minecraft:hay_block",
    "pling": "minecraft:glowstone",
    # Add more if needed
}

DEFAULT_BLOCK = "minecraft:dirt" # Default to Harp

def main():
    parser = argparse.ArgumentParser(description="Generate Minecraft Datapack from JSON commands")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT_FILE, help="Path to the input JSON file")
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
        if tick > max_tick:
            max_tick = tick
        if tick not in notes_by_tick:
            notes_by_tick[tick] = []
        notes_by_tick[tick].append(entry)

    print(f"Max tick: {max_tick}")
    print(f"Total notes: {len(data)}")

    # Prepare Datapack Structure
    datapack_path = os.path.join(OUTPUT_DIR, DATAPACK_NAME)
    if os.path.exists(datapack_path):
        shutil.rmtree(datapack_path)

    functions_dir = os.path.join(datapack_path, "data", FUNCTION_NAMESPACE, "functions")
    os.makedirs(functions_dir)

    # Create pack.mcmeta
    with open(os.path.join(datapack_path, "pack.mcmeta"), 'w') as f:
        json.dump({
            "pack": {
                "pack_format": 15, # 1.20+
                "description": "Generated Music Datapack"
            }
        }, f, indent=4)

    # Generate Function Commands
    commands = []

    # Initial setup (optional, maybe clear area?)
    # commands.append("fill ~ ~ ~ ~100 ~10 ~10 air")

    # Start from -2 to handle t=1 (since -2 + 3 = 1)
    start_tick = -2

    for t_main in range(start_tick, max_tick + 1, 2):
        # Calculate physical X position
        base_x = t_main - start_tick

        # Notes for Even tick (t_main) - Direct connection
        notes_even = notes_by_tick.get(t_main, [])

        # Notes for Odd tick (t_main + 3) - Piston delay (3 ticks)
        notes_odd = notes_by_tick.get(t_main + 3, [])

        # Assign Z positions
        # Even notes: Z > 0 (1, 2, 3...)
        # Odd notes: Z < 0 (-1, -2, -3...)

        z_even_map = {}
        for i, note in enumerate(notes_even):
            z = i + 1
            z_even_map[z] = note

        z_odd_map = {}
        for i, note in enumerate(notes_odd):
            z = -(i + 1)
            z_odd_map[z] = note

        # Determine Z ranges
        max_even_z = max(z_even_map.keys()) if z_even_map else 0
        min_odd_z = min(z_odd_map.keys()) if z_odd_map else 0
        has_odd = bool(z_odd_map)

        # Main Wire Range (Y=5)
        # Must cover Z=0 (Repeater line) and all Even Notes
        # If Odd Notes exist, must cover Piston at Z=-1
        main_wire_min_z = -1 if has_odd else 0
        main_wire_max_z = max(0, max_even_z)

        # 1. Place Main Wire Line (Y=5)
        for z in range(main_wire_min_z, main_wire_max_z + 1):
            # Y=4: Support or Piston (Place FIRST to support wire)
            if z == -1 and has_odd:
                # Piston for Odd Tick Mechanism
                commands.append(f"setblock ~{base_x} ~4 ~{z} minecraft:sticky_piston[facing=down]")
            else:
                # Standard Support
                commands.append(f"setblock ~{base_x} ~4 ~{z} minecraft:stone")

            # Y=5: Wire (Place SECOND)
            commands.append(f"setblock ~{base_x} ~5 ~{z} minecraft:redstone_wire")

        # 2. Place Repeater to next segment at base_x + 1 (Z=0)
        commands.append(f"setblock ~{base_x + 1} ~4 ~ minecraft:stone")
        commands.append(f"setblock ~{base_x + 1} ~5 ~ minecraft:repeater[delay=1,facing=west]")

        # 3. Place Even Notes (Z > 0)
        # Note Block at base_x + 1, adjacent to Stone at base_x
        for z, note in z_even_map.items():
            instrument = note['instrument']
            note_val = note['note']
            block_under = INSTRUMENT_MAPPING.get(instrument, DEFAULT_BLOCK)

            # Note Block at Y=4 (Same height as Bus Stone)
            commands.append(f"setblock ~{base_x + 1} ~4 ~{z} minecraft:note_block[note={note_val}]")
            # Instrument Block at Y=3
            commands.append(f"setblock ~{base_x + 1} ~3 ~{z} {block_under}")
            # Air at Y=5 (Above Note Block)
            commands.append(f"setblock ~{base_x + 1} ~5 ~{z} minecraft:air")

        # 4. Place Odd Notes (Z < 0)
        if has_odd:
            # Piston Mechanism at Z=-1 (Y=4 is Piston, placed in Main Wire loop)
            # Stack below Piston:
            commands.append(f"setblock ~{base_x} ~3 ~-1 minecraft:slime_block")
            commands.append(f"setblock ~{base_x} ~2 ~-1 minecraft:redstone_block")
            commands.append(f"setblock ~{base_x} ~1 ~-1 minecraft:air") # Space for extension

            # Odd Bus (Y=0)
            # Runs from min_odd_z to -1
            # Note Block at base_x + 1, adjacent to Stone at base_x
            for z in range(min_odd_z, -1 + 1):
                # Bus Support at Y=-1 (Place FIRST)
                commands.append(f"setblock ~{base_x} ~-1 ~{z} minecraft:stone")
                # Bus Wire at Y=0 (Place SECOND)
                commands.append(f"setblock ~{base_x} ~0 ~{z} minecraft:redstone_wire")

                # Place Note if exists at this Z
                if z in z_odd_map:
                    note = z_odd_map[z]
                    instrument = note['instrument']
                    note_val = note['note']
                    block_under = INSTRUMENT_MAPPING.get(instrument, DEFAULT_BLOCK)

                    # Note Block at Y=-1 (Same height as Bus Stone)
                    commands.append(f"setblock ~{base_x + 1} ~-1 ~{z} minecraft:note_block[note={note_val}]")
                    # Instrument Block at Y=-2
                    commands.append(f"setblock ~{base_x + 1} ~-2 ~{z} {block_under}")
                    # Air at Y=0 (Above Note Block)
                    commands.append(f"setblock ~{base_x + 1} ~0 ~{z} minecraft:air")

        # 5. Walkway (Y=6 Glass, Y=7 Fence)
        for z_walk in [-1, 0, 1]:
            commands.append(f"setblock ~{base_x} ~6 ~{z_walk} minecraft:glass")
            commands.append(f"setblock ~{base_x + 1} ~6 ~{z_walk} minecraft:glass")

        for z_fence in [-1, 1]:
            commands.append(f"setblock ~{base_x} ~7 ~{z_fence} minecraft:oak_fence")
            commands.append(f"setblock ~{base_x + 1} ~7 ~{z_fence} minecraft:oak_fence")

    # Write function files (Split to avoid maxCommandChainLength)
    # Minecraft default maxCommandChainLength is 65536.
    # We split into smaller chunks and chain them with 'schedule' to run in subsequent ticks.
    # IMPORTANT: 'schedule' runs commands at the server context (world spawn usually), losing relative coordinates.
    # We must use a marker entity to preserve the execution position.

    MAX_COMMANDS = 10000
    total_commands = len(commands)

    chunks = [commands[i:i + MAX_COMMANDS] for i in range(0, total_commands, MAX_COMMANDS)]

    MARKER_TAG = "music_builder_marker"

    for i, chunk in enumerate(chunks):
        is_first = (i == 0)
        is_last = (i == len(chunks) - 1)

        # Function names
        # Main entry point: play
        # Subsequent raw commands: play_i_raw
        # Subsequent schedulers: play_i (These wrap the raw commands)

        if is_first:
            # The first function (play.mcfunction)
            # 1. Setup marker
            # 2. Run its own commands
            # 3. Schedule next

            current_func_name = FUNCTION_NAME

            # Prepend marker setup
            header = [
                f"kill @e[type=marker,tag={MARKER_TAG}]",
                f"summon marker ~ ~ ~ {{Tags:[\"{MARKER_TAG}\"]}}"
            ]
            chunk = header + chunk

            if not is_last:
                next_scheduler_name = f"{FUNCTION_NAME}_{i+1}"
                chunk.append(f"schedule function {FUNCTION_NAMESPACE}:{next_scheduler_name} 1t")
            else:
                # Cleanup if it's the only chunk
                chunk.append(f"kill @e[type=marker,tag={MARKER_TAG}]")

            file_name = f"{current_func_name}.mcfunction"
            file_path = os.path.join(functions_dir, file_name)
            with open(file_path, 'w') as f:
                f.write("\n".join(chunk))
            print(f"Generated {file_name} with {len(chunk)} commands.")

        else:
            # Subsequent chunks
            # We need TWO files per chunk:
            # 1. The raw commands (play_i_raw.mcfunction) - contains setblocks
            # 2. The scheduler/wrapper (play_i.mcfunction) - executes raw at marker, schedules next

            raw_func_name = f"{FUNCTION_NAME}_{i}_raw"
            scheduler_func_name = f"{FUNCTION_NAME}_{i}"

            # 1. Write Raw Commands
            raw_file_name = f"{raw_func_name}.mcfunction"
            raw_file_path = os.path.join(functions_dir, raw_file_name)
            with open(raw_file_path, 'w') as f:
                f.write("\n".join(chunk))

            # 2. Write Scheduler Wrapper
            wrapper_commands = []
            # Execute raw commands at marker
            wrapper_commands.append(f"execute at @e[type=marker,tag={MARKER_TAG},limit=1] run function {FUNCTION_NAMESPACE}:{raw_func_name}")

            if not is_last:
                next_scheduler_name = f"{FUNCTION_NAME}_{i+1}"
                wrapper_commands.append(f"schedule function {FUNCTION_NAMESPACE}:{next_scheduler_name} 1t")
            else:
                # Cleanup marker at the very end
                wrapper_commands.append(f"kill @e[type=marker,tag={MARKER_TAG}]")
                wrapper_commands.append(f"say Music generation complete!")

            scheduler_file_name = f"{scheduler_func_name}.mcfunction"
            scheduler_file_path = os.path.join(functions_dir, scheduler_file_name)
            with open(scheduler_file_path, 'w') as f:
                f.write("\n".join(wrapper_commands))

            print(f"Generated {scheduler_file_name} and {raw_file_name}.")

    print(f"Total {total_commands} commands split into {len(chunks)} chunks (with wrappers).")
    print("Done.")

if __name__ == "__main__":
    main()
