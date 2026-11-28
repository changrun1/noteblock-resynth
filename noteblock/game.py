"""遊戲內的音符盒音色：照遊戲方式變調（OpenAL AL_PITCH = 重取樣，音高越高聲音越短）。"""
import librosa
import numpy as np
import soundfile as sf

from .config import NOTE_SOUNDS, SR

LEGACY_NAME = {"harp": "harp2", "bass": "bassattack"}  # 舊資料裡的樂器名 → 遊戲實際播的音檔


def pitch_rate(note):
    """音符盒 note 0..24 對應的播放速率；12 = 原速。"""
    return 2 ** ((note - 12) / 12)


class Samples:
    def __init__(self):
        self.cache, self.raw = {}, {}

    def get(self, inst, note):
        key = (inst, note)
        if key not in self.cache:
            name = LEGACY_NAME.get(inst, inst)
            if name not in self.raw:
                y0, sr0 = sf.read(NOTE_SOUNDS / f"{name}.ogg")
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
