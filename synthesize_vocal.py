import argparse
import json
import re
import shutil
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from scipy.optimize import nnls
from tqdm import tqdm
import synthesize  # Import original script to reuse functions

# Constants
BASE_NOTE = 12  # F#4
BASE_FREQ = 369.99  # Hz
SAMPLE_RATE = 44100
GAME_TICK = 0.05
# Align HOP_LENGTH with GAME_TICK to ensure playback speed is correct (1 frame = 1 tick)
HOP_LENGTH = int(GAME_TICK * SAMPLE_RATE)  # 2205
N_FFT = 4096  # Increased for better frequency resolution
N_MELS = 128  # Number of Mel bands

def build_mel_dictionary_matrix(library, n_fft, hop_length, n_mels, fmax=4000):
    """Builds a dictionary matrix using Mel spectrograms."""
    print("正在建立 Mel 字典矩陣...")
    
    dictionary = []
    note_labels = []
    note_profiles = {}
    
    for instrument_name, notes in library.items():
        for note_num, audio in notes.items():
            # Compute Mel spectrogram
            # We use power=1 (magnitude) for sparse coding usually, but melspectrogram defaults to power=2
            # Let's use magnitude (power=1) to match the linear magnitude logic
            mel_spec = librosa.feature.melspectrogram(
                y=audio, sr=SAMPLE_RATE, n_fft=n_fft, hop_length=hop_length, 
                n_mels=n_mels, fmax=fmax, power=1
            )
            
            # Normalize
            max_val = mel_spec.max()
            if max_val > 0:
                normalized = mel_spec / max_val
            else:
                normalized = mel_spec

            # We take the average or max profile? 
            # The original script takes the first frame or time evolution.
            # For simplicity in sparse coding, let's take the max across time for the atom
            # Or better, just take the first few frames if they are percussive.
            # But Note blocks have decay.
            # The original script takes `normalized[:, 0]` (first frame) for the dictionary.
            # Let's stick to that for consistency, but for Mel it might be different.
            # Let's take the column with maximum energy.
            
            energy = np.sum(normalized, axis=0)
            max_frame_idx = np.argmax(energy)
            atom = normalized[:, max_frame_idx]
            
            dictionary.append(atom)
            label = f"{instrument_name}_{note_num:02d}"
            note_labels.append(label)
            note_profiles[label] = normalized
            
    dictionary = np.array(dictionary).T
    print(f"Mel 字典大小: {dictionary.shape}")
    return dictionary, note_labels, note_profiles

import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model

def separate_vocals(song_path):
    """
    Separates vocals using Demucs API directly to avoid torchaudio.save issues.
    Returns (vocals_audio, background_audio).
    """
    # Check cache first
    song_name = song_path.stem
    sep_dir = Path("output/separated") / song_name
    vocals_path = sep_dir / "vocals.wav"
    bg_path = sep_dir / "background.wav"
    
    if vocals_path.exists() and bg_path.exists():
        print(f"發現已分離的音軌，正在載入: {sep_dir}")
        y_vocals, _ = librosa.load(vocals_path, sr=44100, mono=True)
        y_bg, _ = librosa.load(bg_path, sr=44100, mono=True)
        return y_vocals, y_bg

    print("正在使用 Demucs (Direct API) 進行人聲分離...")
    
    # 1. Load Audio
    # Demucs expects (channels, length) tensor at specific SR (usually 44100)
    # htdemucs uses 44100
    
    # Use librosa to load to ensure we get numpy array, then convert to tensor
    y, sr = librosa.load(song_path, sr=44100, mono=False)
    
    # If mono, duplicate channels
    if y.ndim == 1:
        y = np.stack([y, y])
    
    # Convert to tensor
    wav = torch.tensor(y, dtype=torch.float32)
    
    # Add batch dimension: (1, channels, length)
    wav = wav.unsqueeze(0)
    
    # 2. Load Model
    print("載入 Demucs 模型 (htdemucs)...")
    model = get_model('htdemucs')
    model.cpu() # Use CPU if GPU not available or to be safe
    
    # 3. Apply Model
    print("開始分離...")
    # shifts=1, split=True, overlap=0.25 are defaults for good quality
    # progress=True shows progress bar
    sources = apply_model(model, wav, shifts=1, split=True, overlap=0.25, progress=True)[0]
    # sources shape: (sources, channels, length)
    # htdemucs sources: ["drums", "bass", "other", "vocals"]
    
    source_names = model.sources
    print(f"分離出的音軌: {source_names}")
    
    vocals_idx = source_names.index("vocals")
    vocals_wav = sources[vocals_idx]
    
    # Combine others into background
    bg_wav = torch.zeros_like(vocals_wav)
    for i in range(len(source_names)):
        if i != vocals_idx:
            bg_wav += sources[i]
            
    # Convert back to numpy and mono (average channels)
    # vocals_wav: (channels, length)
    y_vocals = vocals_wav.mean(dim=0).numpy()
    y_bg = bg_wav.mean(dim=0).numpy()
    
    # Save separated files
    song_name = song_path.stem
    sep_dir = Path("output/separated") / song_name
    sep_dir.mkdir(parents=True, exist_ok=True)
    
    sf.write(sep_dir / "vocals.wav", y_vocals, 44100)
    sf.write(sep_dir / "background.wav", y_bg, 44100)
    print(f"已儲存分離音軌至: {sep_dir}")
    
    return y_vocals, y_bg

def process_vocals(vocal_audio, dictionary, note_labels, note_profiles, n_mels, fmax=4000):
    """Processes the vocal track using Mel-band sparse coding with residual updates."""
    print("正在處理人聲軌 (Mel-band Sparse Coding with Residuals)...")
    
    # 1. Cut off frequencies above 8kHz (already handled by fmax in melspectrogram)
    # But we should also filter the audio if we were using it directly, 
    # but here we just compute the spectrogram up to fmax.
    
    target_mel = librosa.feature.melspectrogram(
        y=vocal_audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=n_mels, fmax=fmax, power=1
    )
    
    # Sparse Coding
    n_frames = target_mel.shape[1]
    coeffs_sequence = []
    
    # Working spectrum for residual updates
    working_spec = target_mel.copy()
    
    print(f"總幀數: {n_frames}")
    
    for i in tqdm(range(n_frames), desc="處理人聲"):
        # Use future aggregation to stabilize
        target_spectrum = synthesize.aggregate_future_frames(
            working_spec, i, lookahead_frames=2, decay=0.5
        )
        
        if np.sum(target_spectrum) < 1e-6:
            coeffs_sequence.append(np.zeros(len(note_labels)))
            continue
            
        # Use the same sparse coding logic
        coeffs = synthesize.sparse_coding_frame(target_spectrum, dictionary, alpha=0.05, max_notes=5)
        coeffs_sequence.append(coeffs)
        
        # Apply residual update
        active_notes = []
        for note_idx, coeff in enumerate(coeffs):
            if coeff > 0.01:
                active_notes.append((note_labels[note_idx], coeff))
        
        synthesize.apply_residual_update(
            working_spec, i, active_notes, note_profiles, residual_horizon=None
        )
        
    return coeffs_sequence

def process_background(bg_audio, library):
    """Processes the background track using the standard linear method with residual updates."""
    print("正在處理背景音樂 (Standard Linear Sparse Coding with Residuals)...")
    
    # Build standard dictionary
    # We can reuse the function from synthesize.py but we need to pass the library
    # synthesize.build_dictionary_matrix returns (dictionary, note_labels, note_freqs, note_profiles)
    dictionary, note_labels, _, note_profiles = synthesize.build_dictionary_matrix(
        library, [], N_FFT, HOP_LENGTH, time_horizon=None # Get full profiles
    )
    
    # Compute STFT
    stft = librosa.stft(bg_audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude = np.abs(stft)
    
    # Global normalization
    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max()
    
    n_frames = magnitude.shape[1]
    coeffs_sequence = []
    
    # Working spectrum for residual updates
    working_spec = magnitude.copy()
    
    for i in tqdm(range(n_frames), desc="處理背景"):
        # Use future aggregation like in synthesize.py
        target_spectrum = synthesize.aggregate_future_frames(
            working_spec, i, lookahead_frames=4, decay=0.75
        )
        
        coeffs = synthesize.sparse_coding_frame(target_spectrum, dictionary, alpha=0.1, max_notes=4)
        coeffs_sequence.append(coeffs)
        
        # Apply residual update
        active_notes = []
        for note_idx, coeff in enumerate(coeffs):
            if coeff > 0.01:
                active_notes.append((note_labels[note_idx], coeff))
        
        synthesize.apply_residual_update(
            working_spec, i, active_notes, note_profiles, residual_horizon=None
        )
        
    return coeffs_sequence, note_labels

def generate_commands(vocal_coeffs, bg_coeffs, note_labels, vocal_note_profiles, output_path):
    """Generates Minecraft commands JSON using a per-tick non-negative solver."""
    print("正在生成 Minecraft 指令 (Per-tick optimizer)...")
    commands = []

    if not vocal_coeffs and not bg_coeffs:
        print("沒有可用的係數可生成指令。")
        return commands
    
    # Ensure lengths match (use the overlapping region between vocal/bg)
    if not bg_coeffs:
        n_frames = len(vocal_coeffs)
    elif not vocal_coeffs:
        n_frames = len(bg_coeffs)
    else:
        n_frames = min(len(vocal_coeffs), len(bg_coeffs))

    # 1. Build normalized envelopes & instantaneous gains for each note
    vocal_envelopes = {}
    instantaneous_gain = np.ones(len(note_labels))
    print("正在計算人聲樂器包絡線...")

    for idx, label in enumerate(note_labels):
        profile = vocal_note_profiles.get(label)
        if profile is None or profile.size == 0:
            env = np.ones(1, dtype=np.float32)
        else:
            envelope = np.sum(profile, axis=0)
            max_val = envelope.max()
            if max_val > 0:
                env = (envelope / max_val).astype(np.float32)
            else:
                env = np.ones(1, dtype=np.float32)

        # Guard against empty envelopes
        if env.size == 0:
            env = np.ones(1, dtype=np.float32)

        onset_gain = float(env[0]) if env[0] > 0 else 1.0
        instantaneous_gain[idx] = max(onset_gain, 1e-3)
        vocal_envelopes[label] = env

    max_env_len = max((len(env) for env in vocal_envelopes.values()), default=1)
    simulated_loudness = np.zeros((n_frames + max_env_len + 1, len(note_labels)), dtype=np.float32)

    max_hits_per_tick = 5
    noise_floor = 0.01  # Ignore extremely small requests

    for tick in range(n_frames):
        # Process Vocals with per-tick NNLS-style closed form
        if tick < len(vocal_coeffs):
            target = vocal_coeffs[tick]
            current = simulated_loudness[tick]
            needed = target - current
            needed = np.where(needed > noise_floor, needed, 0.0)

            ideal_hits = needed / instantaneous_gain
            ideal_hits = np.clip(ideal_hits, 0, max_hits_per_tick)
            hits = np.rint(ideal_hits).astype(int)

            for note_idx, hit_count in enumerate(hits):
                if hit_count <= 0:
                    continue

                label = note_labels[note_idx]
                parts = label.rsplit('_', 1)
                instrument = parts[0]
                note_num = int(parts[1])

                for _ in range(hit_count):
                    commands.append({
                        "tick": tick,
                        "instrument": instrument,
                        "note": note_num,
                        "layer": "vocal"
                    })

                env = vocal_envelopes[label]
                valid_len = min(len(env), simulated_loudness.shape[0] - tick)
                if valid_len > 0:
                    simulated_loudness[tick:tick+valid_len, note_idx] += env[:valid_len] * hit_count

        # Process Background (unchanged logic)
        if bg_coeffs and tick < len(bg_coeffs):
            b_coeffs = bg_coeffs[tick]
            for note_idx, coeff in enumerate(b_coeffs):
                if coeff > 0.02:
                    parts = note_labels[note_idx].rsplit('_', 1)
                    instrument = parts[0]
                    note_num = int(parts[1])
                    
                    repeat_count = max(1, min(5, int(np.sqrt(coeff) * 5)))
                    
                    for _ in range(repeat_count):
                        commands.append({
                            "tick": tick,
                            "instrument": instrument,
                            "note": note_num,
                            "layer": "bg"
                        })
                    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(commands, f, indent=2, ensure_ascii=False)
    print(f"已儲存指令檔: {output_path}")
    return commands

def main():
    parser = argparse.ArgumentParser(description="Vocal Optimized Synthesizer")
    parser.add_argument("--song", type=str, required=True, help="Path to the song file")
    parser.add_argument("--min-vocal-ratio", type=float, default=0.6, help="Target minimum vocal energy ratio (0.0-1.0)")
    parser.add_argument("--vocals-only", action="store_true", help="Only process and synthesize vocals, ignoring background")
    args = parser.parse_args()
    
    song_path = Path(args.song)
    if not song_path.exists():
        print(f"找不到檔案: {song_path}")
        return

    # 1. Separate Vocals
    # Note: separate_vocals now handles loading and separation via Demucs
    y_vocals, y_bg = separate_vocals(song_path)
    
    # 2. Load Note Library
    library = synthesize.generate_note_library()
    
    # 4. Build Mel Dictionary for Vocals
    mel_dict, mel_labels, mel_profiles = build_mel_dictionary_matrix(library, N_FFT, HOP_LENGTH, N_MELS, fmax=4000)
    
    # 5. Process Vocals
    vocal_coeffs = process_vocals(y_vocals, mel_dict, mel_labels, mel_profiles, N_MELS, fmax=4000)
    
    # 6. Process Background
    if not args.vocals_only:
        bg_coeffs, bg_labels = process_background(y_bg, library)
    else:
        bg_coeffs = []
        # If we skip background, we need labels. mel_labels should be same as bg_labels would be.
        bg_labels = mel_labels 
    
    # 7. Synthesize both
    # We need to synthesize them separately to adjust energy
    
    # Synthesize Vocals
    print("合成人聲部分...")
    # We need to map coeffs back to the library
    # Note: mel_labels and bg_labels should be identical if generated from same library in same order
    # But let's be safe.
    
    # Re-organize library for synthesis
    # synthesize.synthesize_audio expects (library, note_labels, coeffs)
    
    audio_vocal = synthesize.synthesize_audio(library, mel_labels, vocal_coeffs, sr=SAMPLE_RATE)

    if not args.vocals_only:
        audio_bg = synthesize.synthesize_audio(library, bg_labels, bg_coeffs, sr=SAMPLE_RATE)
    else:
        audio_bg = np.zeros_like(audio_vocal)
    
    # 8. Energy Balancing
    # "Vocals account for 60% of energy"
    # Energy = sum(samples^2)
    
    # Ensure lengths match
    min_len = min(len(audio_vocal), len(audio_bg))
    audio_vocal = audio_vocal[:min_len]
    audio_bg = audio_bg[:min_len]
    
    e_vocal = np.sum(audio_vocal ** 2)
    e_bg = np.sum(audio_bg ** 2)
    
    print(f"原始能量 - 人聲: {e_vocal:.2f}, 背景: {e_bg:.2f}")
    
    if args.vocals_only:
        final_mix = audio_vocal
    elif e_vocal == 0:
        print("警告: 人聲能量為 0")
        final_mix = audio_bg
    else:
        # Target: E_v_new / (E_v_new + E_bg_new) = args.min_vocal_ratio
        target_ratio = args.min_vocal_ratio
        
        if e_bg > 0 and target_ratio < 1.0:
            # k^2 * Ev / (k^2 * Ev + Eb) = target_ratio
            # k^2 * Ev = target_ratio * (k^2 * Ev + Eb)
            # k^2 * Ev * (1 - target_ratio) = target_ratio * Eb
            # k^2 = (target_ratio * Eb) / (Ev * (1 - target_ratio))
            
            if target_ratio > 0.99:
                 k = 10.0 # Just boost it a lot
            else:
                 k = np.sqrt((target_ratio * e_bg) / (e_vocal * (1 - target_ratio)))
                 
            print(f"人聲增益係數: {k:.2f}")
            audio_vocal_balanced = audio_vocal * k
        else:
            audio_vocal_balanced = audio_vocal
            
        final_mix = audio_vocal_balanced + audio_bg
        
        # Check new energy
        e_v_new = np.sum(audio_vocal_balanced ** 2)
        ratio = e_v_new / (e_v_new + e_bg)
        print(f"調整後人聲能量佔比: {ratio:.2%}")

    # Normalize final mix
    if np.max(np.abs(final_mix)) > 0:
        final_mix = final_mix / np.max(np.abs(final_mix))
        
    # Save
    output_dir = Path("output/song") / f"{song_path.stem}_vocal_optimized"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "synthesized.wav"
    sf.write(output_path, final_mix, SAMPLE_RATE)
    print(f"已儲存優化後的音訊: {output_path}")
    
    # Generate Commands
    commands_path = output_dir / "minecraft_commands.json"
    # If vocals_only, bg_labels might be mel_labels (if we set it above) or empty.
    # We need to pass a valid labels list if we have coeffs.
    # If vocals_only=True, bg_coeffs=[], so bg_labels doesn't matter for bg part.
    # But vocal_coeffs needs labels.
    # generate_commands uses the 3rd arg as labels for both.
    
    labels_to_use = mel_labels if mel_labels else bg_labels
    
    generate_commands(vocal_coeffs, bg_coeffs, labels_to_use, mel_profiles, commands_path)

if __name__ == "__main__":
    main()
