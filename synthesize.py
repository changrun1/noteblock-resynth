import argparse
import json
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.optimize import nnls

# Minecraft 音階盒設定
# 音階盒有 25 個音符，從 F#3 (0) 到 F#5 (24)
# 基準音符是 F#4 (12)，頻率是 369.99 Hz
BASE_NOTE = 12  # F#4
BASE_FREQ = 369.99  # Hz
SAMPLE_RATE = 44100
GAME_TICK = 0.05  # 100ms per game tick
MUSIC_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".mp4")

def note_to_pitch_shift(note):
    """計算從基準音符到目標音符的音高偏移（半音）"""
    return note - BASE_NOTE

def pitch_shift_audio(audio, sr, semitones):
    """使用 librosa 進行音高偏移"""
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=semitones)

def generate_note_library():
    """生成所有音階盒音色的 25 個音高樣本"""
    note_dir = Path("minecraft/sounds/note")
    library = {}
    
    # 檢查是否已經生成過
    library_dir = Path("library")
    if library_dir.exists():
        print("音符庫已存在，正在載入...")
        # 載入已生成的音符
        for instrument_dir in library_dir.iterdir():
            if instrument_dir.is_dir():
                instrument_name = instrument_dir.name
                library[instrument_name] = {}
                for note in range(25):
                    note_file = instrument_dir / f"note_{note:02d}.wav"
                    if note_file.exists():
                        audio, _ = sf.read(note_file)
                        library[instrument_name][note] = audio
        
        if len(library) > 0:
            print(f"音符庫載入完成！共 {len(library)} 種音色 × 25 音符")
            return library
    
    print("正在生成音符庫...")
    
    for ogg_file in note_dir.glob("*.ogg"):
        instrument_name = ogg_file.stem
        print(f"  處理 {instrument_name}...")
        
        # 讀取原始音效
        audio, sr = librosa.load(ogg_file, sr=SAMPLE_RATE)
        
        # 生成 25 個音高
        library[instrument_name] = {}
        for note in range(25):  # 0-24
            semitones = note_to_pitch_shift(note)
            pitched_audio = pitch_shift_audio(audio, sr, semitones)
            library[instrument_name][note] = pitched_audio
            
            # 儲存樣本
            output_dir = Path(f"library/{instrument_name}")
            output_dir.mkdir(parents=True, exist_ok=True)
            sf.write(output_dir / f"note_{note:02d}.wav", pitched_audio, sr)
    
    print(f"音符庫生成完成！共 {len(library)} 種音色 × 25 音符")
    return library

def build_dictionary_matrix(library, frequencies, n_fft, hop_length=None, time_horizon=None):
    """建立字典矩陣並為每個音符記錄完整的時間演化頻譜"""
    print("正在建立字典矩陣...")
    
    # 計算每個音符的理論頻率
    note_freqs = []
    dictionary = []
    note_labels = []
    note_profiles = {}

    actual_hop = hop_length if hop_length is not None else max(1, n_fft // 4)
    horizon = time_horizon if time_horizon is not None and time_horizon > 0 else None
    
    for instrument_name, notes in library.items():
        for note_num, audio in notes.items():
            # 計算這個音符的 STFT
            stft = librosa.stft(audio, n_fft=n_fft, hop_length=actual_hop)
            full_magnitude = np.abs(stft)
            
            if full_magnitude.size == 0:
                freq_bins = n_fft // 2 + 1
                full_magnitude = np.zeros((freq_bins, 1))

            max_mag = full_magnitude.max()
            if max_mag > 0:
                normalized = full_magnitude / max_mag
            else:
                normalized = full_magnitude

            dictionary.append(normalized[:, 0])
            note_labels.append(f"{instrument_name}_{note_num:02d}")
            
            # 計算理論頻率
            semitones = note_to_pitch_shift(note_num)
            freq = BASE_FREQ * (2 ** (semitones / 12))
            note_freqs.append(freq)

            # 紀錄時間演化頻譜（供殘差模式使用）
            if horizon is None:
                profile = normalized
            else:
                profile = normalized[:, :min(horizon, normalized.shape[1])]

            if profile.shape[1] == 0:
                profile = np.zeros((normalized.shape[0], 1))

            profile_key = f"{instrument_name}_{note_num:02d}"
            note_profiles[profile_key] = profile
    
    dictionary = np.array(dictionary).T  # shape: (freq_bins, n_atoms)
    
    print(f"字典大小: {dictionary.shape} (頻率bins × 音符數)")
    print(f"音符數量: {len(note_labels)}")
    
    return dictionary, note_labels, note_freqs, note_profiles


def aggregate_future_frames(spec, frame_idx, lookahead_frames=1, decay=0.8):
    """將未來多幀加權後作為目前的擬合目標"""
    if lookahead_frames <= 1:
        return spec[:, frame_idx]

    freq_bins = spec.shape[0]
    aggregated = np.zeros(freq_bins)
    weight_sum = 0.0

    for offset in range(lookahead_frames):
        idx = frame_idx + offset
        if idx >= spec.shape[1]:
            break
        weight = decay ** offset
        aggregated += weight * spec[:, idx]
        weight_sum += weight

    if weight_sum == 0:
        return spec[:, frame_idx]

    return aggregated / weight_sum


def apply_residual_update(residual_spec, frame_idx, active_notes, note_profiles,
                          residual_horizon=None):
    """把這幀決策的音符完整影響扣到未來的殘差頻譜"""
    if residual_horizon == 0:
        return

    for label, coeff in active_notes:
        profile = note_profiles.get(label)
        if profile is None or coeff <= 0:
            continue

        profile_frames = profile.shape[1]
        horizon = profile_frames if residual_horizon is None else min(residual_horizon, profile_frames)

        for offset in range(horizon):
            idx = frame_idx + offset
            if idx >= residual_spec.shape[1]:
                break
            residual_spec[:, idx] -= coeff * profile[:, offset]
            residual_spec[:, idx] = np.maximum(residual_spec[:, idx], 0)


def slugify_name(name):
    """將檔名轉為安全的資料夾名稱"""
    slug = re.sub(r"[^0-9A-Za-z_-]+", "_", name)
    slug = slug.strip("_")
    return slug or "song"


def collect_music_targets(music_dir, single_path=None, songs_file=None):
    """蒐集要處理的音樂檔案清單"""
    if songs_file:
        playlist_path = Path(songs_file).expanduser()
        if not playlist_path.exists():
            raise FileNotFoundError(f"找不到歌曲清單檔案: {songs_file}")

        entries = []
        missing = []
        with open(playlist_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                candidate = Path(line)
                if not candidate.is_absolute():
                    candidate = Path(music_dir) / candidate
                candidate = candidate.expanduser()
                if candidate.exists():
                    entries.append(candidate)
                else:
                    missing.append(line)

        if missing:
            missing_text = "\n".join(missing)
            raise FileNotFoundError(
                "歌曲清單中有不存在的檔案:\n" + missing_text
            )

        return entries

    if single_path:
        target = Path(single_path).expanduser()
        if not target.exists():
            raise FileNotFoundError(f"找不到指定音訊檔: {single_path}")
        return [target]

    root = Path(music_dir)
    if not root.exists():
        raise FileNotFoundError(f"找不到音樂資料夾: {music_dir}")

    candidates = {}
    for ext in MUSIC_EXTENSIONS:
        for path in root.glob(f"*{ext}"):
            resolved = path.resolve()
            candidates[resolved] = path

    ordered = sorted(candidates.values(), key=lambda p: p.name.lower())
    return ordered

def sparse_coding_frame(target_spectrum, dictionary, alpha=0.01, max_notes=None):
    """使用非負最小二乘法進行稀疏編碼

    為了避免 scipy.optimize.nnls 在某些幀上迭代不收斂導致整個程式中止，
    這裡加上簡單的例外處理：如果 nnls 達到最大迭代次數，就回退到
    一個較便宜的啟發式解法（例如用 (D^T D)^{-1} D^T y 再截成非負）。
    這樣會犧牲一點精確度，但可以讓整體流程不中斷。
    """
    # 非負最小二乘法
    try:
        coefficients, residual = nnls(dictionary, target_spectrum)
    except RuntimeError as e:
        # nnls 可能因為達到最大迭代次數而失敗，這裡採用後備方案
        print("[警告] nnls 未收斂，改用啟發式解 (本幀音色可能略有誤差):", e)
        # 後備：最小平方法解，再截成非負
        AtA = dictionary.T @ dictionary
        Aty = dictionary.T @ target_spectrum
        # 加一點對角正則化避免矩陣奇異
        reg = 1e-6 * np.eye(AtA.shape[0])
        x = np.linalg.lstsq(AtA + reg, Aty, rcond=None)[0]
        coefficients = np.maximum(x, 0)
        residual = np.linalg.norm(dictionary @ coefficients - target_spectrum)
    
    # 稀疏化：移除小係數
    threshold = alpha * coefficients.max() if coefficients.max() > 0 else 0
    coefficients[coefficients < threshold] = 0
    
    # 如果設定了最大音符數，只保留前 N 個最強的
    if max_notes is not None and np.sum(coefficients > 0) > max_notes:
        # 找到第 max_notes 大的值
        sorted_coeffs = np.sort(coefficients[coefficients > 0])[::-1]
        if len(sorted_coeffs) > max_notes:
            threshold = sorted_coeffs[max_notes - 1]
            coefficients[coefficients < threshold] = 0
    
    return coefficients

def synthesize_audio(library, note_labels, coefficients_sequence, sr=SAMPLE_RATE, ingame_mode=False):
    """根據稀疏編碼係數序列合成音頻
    
    Args:
        ingame_mode: 如果為 True，使用與遊戲相同的閾值和音量映射
                     這樣合成的音頻就是遊戲內實際聽到的效果
    """
    print("正在合成音頻...")
    if ingame_mode:
        print("  使用遊戲模式：模擬真實遊戲效果")
    
    # 計算總長度（需要考慮音符延續）
    frame_length = int(GAME_TICK * sr)
    
    # 找出最長的音符長度
    max_note_length = max(len(notes[0]) for notes in library.values())
    
    # 總長度 = 所有幀 + 最後一個音符的延續
    total_length = len(coefficients_sequence) * frame_length + max_note_length
    synthesized = np.zeros(total_length)
    
    for frame_idx, coefficients in enumerate(coefficients_sequence):
        frame_start = frame_idx * frame_length
        
        # 疊加所有活躍的音符
        active_notes = []
        for note_idx, coeff in enumerate(coefficients):
            # 使用與遊戲相同的閾值
            threshold = 0.02 if ingame_mode else 0
            
            if coeff > threshold:
                # 解析音符標籤
                parts = note_labels[note_idx].rsplit('_', 1)
                instrument = parts[0]
                note_num = int(parts[1])
                
                # 獲取音符音頻（完整長度）
                note_audio = library[instrument][note_num]
                
                # 計算這個音符可以延伸到的範圍
                end_pos = frame_start + len(note_audio)
                if end_pos > len(synthesized):
                    end_pos = len(synthesized)
                    note_audio = note_audio[:end_pos - frame_start]
                
                if ingame_mode:
                    # 使用與遊戲相同的音量映射：平方根映射 + 重複次數
                    repeat_count = max(1, min(5, int(np.sqrt(coeff) * 5)))
                    # 在遊戲中，重複次數代表「疊加多個相同音符」
                    # 這裡我們用 repeat_count 來模擬音量
                    effective_volume = repeat_count / 5.0  # 歸一化到 0.2~1.0
                    synthesized[frame_start:end_pos] += effective_volume * note_audio
                else:
                    # 原本的線性加權
                    synthesized[frame_start:end_pos] += coeff * note_audio
                
                active_notes.append((note_labels[note_idx], coeff))
        
        # 顯示進度
        if frame_idx % 20 == 0:
            print(f"  幀 {frame_idx}/{len(coefficients_sequence)}, 活躍音符: {len(active_notes)}")
    
    # 正規化避免削波
    if synthesized.max() > 0:
        synthesized = synthesized / (synthesized.max() / 0.8)
    
    return synthesized

def process_version(
    library,
    target_file,
    frame_duration,
    alpha,
    max_notes,
    version_name,
    lookahead_frames=1,
    lookahead_decay=0.8,
    use_residual=False,
    residual_horizon=None,
    residual_note_threshold=0.01,
    max_frames=None,
    song_name="unknown",
    song_slug="song",
    output_root="output",
):
    """處理一個版本的合成"""
    print(f"\n{'='*60}")
    print(f"處理歌曲: {song_name}")
    print(f"輸出資料夾: {song_slug}/{version_name}")
    print(f"處理版本: {version_name}")
    print(f"幀時長: {frame_duration}s, 稀疏度: α={alpha}, 最大音符: {max_notes}")
    residual_horizon_text = "auto" if residual_horizon is None else residual_horizon
    print(
        f"前視幀數: {lookahead_frames}, 衰減: {lookahead_decay}, 殘差模式: {use_residual}, 殘差幀數: {residual_horizon_text}"
    )
    print(f"{'='*60}")
    
    # 分析目標音樂
    print("正在分析目標音樂...")
    audio, sr = librosa.load(target_file, sr=SAMPLE_RATE)
    if len(audio.shape) > 1:
        audio = librosa.to_mono(audio)
    
    frame_length = int(frame_duration * sr)
    hop_length = frame_length
    n_fft = 4096

    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    if max_frames is not None:
        frame_cap = min(max_frames, magnitude.shape[1])
        if frame_cap < magnitude.shape[1]:
            print(f"  ⚠️  只處理前 {frame_cap} 幀 (開發/測試模式)")
            magnitude = magnitude[:, :frame_cap]
        else:
            frame_cap = magnitude.shape[1]
    else:
        frame_cap = magnitude.shape[1]
    
    # 全域正規化（保留強弱起伏）+ 人聲頻段增益
    print("正在進行全域正規化與人聲增益...")
    global_max = magnitude.max()
    if global_max > 0:
        magnitude = magnitude / global_max

    # 簡單人聲增強：大約 300Hz~3kHz 區間加一點權重
    # 這裡不再做高頻衰減，只是稍微拉高人聲區，避免爆炸
    vocal_low, vocal_high = 300, 3000
    vocal_gain = 1.3
    freq_mask = (frequencies >= vocal_low) & (frequencies <= vocal_high)
    magnitude[freq_mask, :] *= vocal_gain

    print(f"音樂時長: {len(audio)/sr:.2f}秒，共 {magnitude.shape[1]} 幀")
    print(f"全域最大振幅: {global_max:.2f}")
    
    # 建立字典矩陣
    print("正在建立字典矩陣...")
    if use_residual:
        profile_horizon = residual_horizon if residual_horizon is not None else None
    else:
        profile_horizon = 1
    dictionary, note_labels, note_freqs, note_profiles = build_dictionary_matrix(
        library,
        frequencies,
        n_fft=n_fft,
        hop_length=hop_length,
        time_horizon=profile_horizon,
    )
    
    # 稀疏編碼
    print("正在進行稀疏編碼...")
    coefficients_sequence = []
    active_counts = []

    working_spec = magnitude.copy() if use_residual else magnitude
    
    for frame_idx in range(magnitude.shape[1]):
        target_source = working_spec if use_residual else magnitude
        target_spectrum = aggregate_future_frames(
            target_source, frame_idx, lookahead_frames=lookahead_frames, decay=lookahead_decay
        )
        
        coefficients = sparse_coding_frame(
            target_spectrum, dictionary,
            alpha=alpha,
            max_notes=max_notes
        )
        coefficients_sequence.append(coefficients)
        active = np.sum(coefficients > 0)
        active_counts.append(active)

        if use_residual and (residual_horizon is None or residual_horizon > 0):
            residual_active = []
            for note_idx, coeff in enumerate(coefficients):
                if coeff <= residual_note_threshold:
                    continue
                residual_active.append((note_labels[note_idx], coeff))
            apply_residual_update(
                working_spec,
                frame_idx,
                residual_active,
                note_profiles,
                residual_horizon=residual_horizon,
            )
        
        if frame_idx % 20 == 0:
            print(f"  幀 {frame_idx}/{magnitude.shape[1]}, 活躍音符: {active}")
    
    avg_active = np.mean(active_counts)
    max_active = np.max(active_counts)
    print(f"平均活躍音符: {avg_active:.1f}, 最大活躍音符: {max_active}")
    
    # 合成音頻 - 使用遊戲模式，模擬真實遊戲效果
    synthesized = synthesize_audio(library, note_labels, coefficients_sequence, sr, ingame_mode=True)
    
    # 儲存結果
    output_dir = Path(output_root) / song_slug / version_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / "synthesized.wav"
    sf.write(output_file, synthesized, sr)
    
    print(f"✅ 合成完成！")
    print(f"合成音樂: {len(synthesized)/sr:.2f}秒")
    print(f"輸出檔案: {output_file}")
    
    # 生成 Minecraft 指令
    commands_file = output_dir / "minecraft_commands.json"
    commands = []
    
    # 統計實際會進入遊戲的音符數
    ingame_active_counts = []
    
    for frame_idx, coefficients in enumerate(coefficients_sequence):
        tick = frame_idx
        frame_commands = 0
        
        for note_idx, coeff in enumerate(coefficients):
            # 降低閾值：讓更多音符能進入遊戲
            # 原本 0.1 太高，導致很多音符被過濾掉
            if coeff > 0.02:
                parts = note_labels[note_idx].rsplit('_', 1)
                instrument = parts[0]
                note_num = int(parts[1])
                
                # 改進音量映射：使用平方根讓小音量更明顯
                # coeff=0.02 → 1次, coeff=0.1 → 2次, coeff=0.5 → 4次, coeff=1.0 → 5次
                repeat_count = max(1, min(5, int(np.sqrt(coeff) * 5)))
                
                for _ in range(repeat_count):
                    commands.append({
                        "tick": tick,
                        "instrument": instrument,
                        "note": note_num
                    })
                    frame_commands += 1
        
        ingame_active_counts.append(frame_commands)
    
    with open(commands_file, 'w', encoding='utf-8') as f:
        json.dump(commands, f, indent=2, ensure_ascii=False)
    
    # 計算遊戲內實際的音符統計
    avg_ingame = np.mean(ingame_active_counts)
    max_ingame = np.max(ingame_active_counts)
    
    print(f"Minecraft 指令: {commands_file}")
    print(f"總指令數: {len(commands)}")
    print(f"遊戲內平均音符數/幀: {avg_ingame:.1f}")
    print(f"遊戲內最大音符數/幀: {max_ingame}")
    
    # 儲存統計資訊
    stats = {
        "song_name": song_name,
        "song_slug": song_slug,
        "version": version_name,
        "frame_duration": frame_duration,
        "alpha": alpha,
        "max_notes": max_notes,
        "total_frames": len(coefficients_sequence),
        "avg_active_notes": float(avg_active),
        "max_active_notes": int(max_active),
        "total_commands": len(commands),
        "avg_ingame_notes": float(avg_ingame),
        "max_ingame_notes": int(max_ingame),
        "duration": len(synthesized) / sr,
        "lookahead_frames": lookahead_frames,
        "lookahead_decay": lookahead_decay,
        "use_residual": use_residual,
        "residual_horizon": residual_horizon,
        "residual_note_threshold": residual_note_threshold,
    }
    
    with open(output_dir / "stats.json", 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    return stats

def parse_args():
    parser = argparse.ArgumentParser(description="Minecraft note block sparse synthesis")
    parser.add_argument("--music-dir", default="music", help="包含音訊檔的資料夾")
    parser.add_argument("--song", help="只處理單一音訊檔 (可覆蓋 music-dir)")
    parser.add_argument(
        "--songs-file",
        help="提供要處理的歌曲清單檔，每行一個路徑，可相對於 music-dir",
    )
    parser.add_argument("--version-name", default="v_lookahead_residual", help="輸出版本名稱")
    parser.add_argument("--output-root", default="output", help="輸出根目錄")
    parser.add_argument("--frame-duration", type=float, default=0.05, help="幀時長 (秒)")
    parser.add_argument("--alpha", type=float, default=0.08, help="稀疏化係數 α")
    parser.add_argument("--max-notes", type=int, default=25, help="每幀最大音符數")
    parser.add_argument("--max-frames", type=int, default=None, help="只處理前 N 幀以便測試")
    parser.add_argument("--lookahead-frames", type=int, default=4, help="前視幀數")
    parser.add_argument("--lookahead-decay", type=float, default=0.75, help="前視權重衰減")
    parser.add_argument("--residual-horizon", type=int, default=None, help="殘差更新幀數 (預設依照音色長度)")
    parser.add_argument(
        "--residual-threshold",
        type=float,
        default=0.02,
        help="係數大於此值才寫入殘差",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 步驟 1: 生成音符庫（只需生成一次）
    library = generate_note_library()
    try:
        music_targets = collect_music_targets(
            args.music_dir, args.song, args.songs_file
        )
    except FileNotFoundError as exc:
        print(f"錯誤: {exc}")
        return

    if not music_targets:
        print("⚠️ 音樂資料夾沒有可處理的音訊檔")
        return

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    all_stats = []

    for target_path in music_targets:
        song_name = target_path.stem
        song_slug = slugify_name(song_name)
        song_output_dir = output_root / song_slug
        song_output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'#'*60}")
        print(f"🎵 處理歌曲: {song_name} ({target_path.name})")
        print(f"輸出資料夾: {song_output_dir}")
        print(f"{'#'*60}")

        # 儲存原始音頻
        print("\n正在儲存原始音頻...")
        original_audio, sr = librosa.load(target_path, sr=SAMPLE_RATE)
        sf.write(song_output_dir / "original.wav", original_audio, sr)
        print(f"原始音頻: {song_output_dir / 'original.wav'} ({len(original_audio)/sr:.2f}秒)")

        stats = process_version(
            library,
            str(target_path),
            frame_duration=args.frame_duration,
            alpha=args.alpha,
            max_notes=args.max_notes,
            version_name=args.version_name,
            lookahead_frames=args.lookahead_frames,
            lookahead_decay=args.lookahead_decay,
            use_residual=True,
            residual_horizon=args.residual_horizon,
            residual_note_threshold=args.residual_threshold,
            max_frames=args.max_frames,
            song_name=song_name,
            song_slug=song_slug,
            output_root=str(output_root),
        )
        all_stats.append(stats)

    if not all_stats:
        print("⚠️ 沒有任何歌曲被處理，結束程式。")
        return

    comparison_path = output_root / "comparison.json"
    with open(comparison_path, 'w', encoding='utf-8') as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("處理完成！歌曲摘要：")
    print(f"{'='*60}")
    print(f"{'歌曲':<16} {'版本':<24} {'平均音符':<10} {'最大音符':<10} {'遊戲內平均':<12} {'遊戲內最大':<12} {'總指令':<10} {'幀數':<8}")
    print("-" * 120)
    for stat in all_stats:
        print(
            f"{stat['song_name']:<16} {stat['version']:<24} {stat['avg_active_notes']:<10.1f} {stat['max_active_notes']:<10} "
            f"{stat['avg_ingame_notes']:<12.1f} {stat['max_ingame_notes']:<12} {stat['total_commands']:<10} {stat['total_frames']:<8}"
        )

    print(f"\n✅ 所有歌曲處理完成！總結檔案: {comparison_path}")


if __name__ == "__main__":
    main()
