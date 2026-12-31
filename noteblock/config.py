"""全專案共用的常數與路徑。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
MUSIC = ROOT / "music"
NOTE_SOUNDS = ROOT / "minecraft" / "sounds" / "note"  # 從遊戲 assets 解出的音符盒音色

SR = 44100
TICK = 0.05             # 1 game tick = 50 ms
HOP = int(TICK * SR)    # 2205：分析幀 = 1 tick

# v2 紅石電路與遊戲限制
CAP = 52                # 每 tick 可觸發的音符盒數（兩層各 52 格，偶數/奇數 tick 各用一層）
MAX_STACK = 5           # 同一個音同一 tick 最多疊幾個方塊（疊加 = 變大聲）
CHANNELS = 247          # 遊戲同時發聲上限（OpenAL 靜態音源池；滿了新聲音直接不播）
MAX_DIST = 48.0         # 音符盒 volume 3 → 48 格內線性衰減 gain = 1 - d/48

# 音符盒在遊戲裡實際播放的 16 種音檔（sounds.json：harp → harp2、bass → bassattack）
GAME_INSTRUMENTS = ["banjo", "bassattack", "bd", "bell", "bit", "cow_bell", "didgeridoo", "flute",
                    "guitar", "harp2", "hat", "icechime", "iron_xylophone", "pling", "snare", "xylobone"]

# All four timbres use waxed copper so the sound does not change over time.
TRUMPETS = ("trumpet", "trumpet_exposed", "trumpet_weathered", "trumpet_oxidized")
