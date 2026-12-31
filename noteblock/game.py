"""遊戲內的音符盒音色：照遊戲方式變調（OpenAL AL_PITCH = 重取樣，音高越高聲音越短）。

優先讀取本地 minecraft/sounds/note/*.ogg；若不存在，自動從本機 .minecraft/assets 依 index hash 載入。
"""
import json
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import NOTE_SOUNDS, SR

LEGACY_NAME = {"harp": "harp2", "bass": "bassattack"}  # 舊資料裡的樂器名 → 遊戲實際播的音檔


def pitch_rate(note):
    """音符盒 note 0..24 對應的播放速率；12 = 原速。"""
    return 2 ** ((note - 12) / 12)


def _find_minecraft_assets():
    """尋找本機 .minecraft/assets 目錄（支援 MINECRAFT_DIR 環境變數與各平台預設路徑）。"""
    candidates = []
    if env := os.environ.get("MINECRAFT_DIR"):
        candidates.append(Path(env))
    if appdata := os.environ.get("APPDATA"):
        candidates.append(Path(appdata) / ".minecraft")
    home = Path.home()
    candidates += [
        home / "Library" / "Application Support" / "minecraft",
        home / ".minecraft",
    ]
    for root in candidates:
        assets = root / "assets"
        if (assets / "indexes").is_dir() and (assets / "objects").is_dir():
            return assets
    return None


def _load_asset_index(assets, version=None):
    """從 .minecraft/assets/indexes 挑一個含 note/*.ogg 的索引（優先 1.20.1 的 5.json 或最新版本）。"""
    if version:
        manifest = assets.parent / "versions" / version / f"{version}.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Install Minecraft Java {version} first (missing {manifest})")
        idx = json.loads(manifest.read_text(encoding="utf-8"))["assetIndex"]["id"]
        return json.loads((assets / "indexes" / f"{idx}.json").read_text(encoding="utf-8"))["objects"]
    indexes = list((assets / "indexes").glob("*.json"))
    if not indexes:
        return {}
    # 優先 5.json（1.20.1），否則依數字版本由新到舊嘗試
    def sort_key(p):
        if p.stem == "5":
            return (2, 0)
        return (1, int(p.stem)) if p.stem.isdigit() else (0, 0)

    for idx_path in sorted(indexes, key=sort_key, reverse=True):
        try:
            objs = json.loads(idx_path.read_text(encoding="utf-8")).get("objects", {})
        except (OSError, json.JSONDecodeError):
            continue
        if "minecraft/sounds/note/harp2.ogg" in objs:
            return objs
    return {}


class Samples:
    def __init__(self, prefer_assets=False, version=None):
        self.cache, self.raw = {}, {}
        self.version = version or os.environ.get("NOTEBLOCK_MC_VERSION")
        self.prefer_assets = prefer_assets or bool(self.version)
        self._assets = None
        self._objects = None

    def _sound_path(self, name):
        local = NOTE_SOUNDS / f"{name}.ogg"
        if not self.prefer_assets and local.exists():
            return local
        if self._objects is None:
            self._assets = _find_minecraft_assets()
            self._objects = _load_asset_index(self._assets, self.version) if self._assets else {}
        key = f"minecraft/sounds/note/{name}.ogg"
        if self._assets and key in self._objects:
            h = self._objects[key]["hash"]
            obj_path = self._assets / "objects" / h[:2] / h
            if obj_path.exists():
                return obj_path
        if local.exists() and not self.version:
            return local
        raise FileNotFoundError(
            f"找不到音符盒音檔 {name}.ogg。請安裝 Minecraft Java 版（或設定環境變數 MINECRAFT_DIR），"
            f"或將遊戲內的 minecraft/sounds/note/*.ogg 解壓到 {NOTE_SOUNDS}"
        )

    def get(self, inst, note):
        key = (inst, note)
        if key not in self.cache:
            name = LEGACY_NAME.get(inst, inst)
            if name not in self.raw:
                y0, sr0 = sf.read(self._sound_path(name))
                if y0.ndim > 1:
                    y0 = y0.mean(1)
                if sr0 != SR:
                    y0 = librosa.resample(y0, orig_sr=sr0, target_sr=SR)
                self.raw[name] = y0
            y = librosa.resample(self.raw[name], orig_sr=SR * pitch_rate(note), target_sr=SR)
            self.cache[key] = y.astype(np.float32)
        return self.cache[key]

    def ticks(self, inst, note):
        """這個音佔用聲道的時間（tick）：聲音會佔著聲道直到音檔播完。"""
        from .config import HOP
        return int(np.ceil(len(self.get(inst, note)) / HOP))
