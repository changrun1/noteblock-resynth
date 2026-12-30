# noteblock-resynth

English · [繁體中文](README.zh-TW.md)

**Turn audio into a playable note-block machine in vanilla Minecraft Java 1.20.1.** Instead of converting MIDI notes to blocks, this project uses the game's original note-block sounds as a constrained acoustic synthesizer, approximating vocals, speech, and accompaniment.

## Demo: v3 minecart prototype

https://github.com/user-attachments/assets/13851969-b975-49fd-bd2e-362fb5bf3515

*Let It Go — 30-second highlight (1:03–1:33 of the full gameplay recording). Actual vanilla Minecraft Java 1.20.1 gameplay and note-block audio, with no original recording or simulated soundtrack mixed in. A minecart follows a folded redstone sound field; playback requires no commands, command blocks, mods, resource packs or data packs. The build uses a temporary construction pack that is removed before playback.*

The full 225-second machine uses **90,338 note blocks**. Two complete server-side playbacks verified that every note fired exactly once at its intended tick, with a physical return trip in between.

> v3 is an experimental prototype shown here. The released v2.0 code and downloadable data pack below still use the original moving-listener blueprint.

[Earlier v2.0 full-length performance (MP4)](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/Let-It-Go-full-gameplay.mp4) · [Original v2.0 demo (A Little Happiness, MP4)](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/demo_little_happiness.mp4) · [Download the v2.0 build data pack](https://github.com/changrun1/noteblock-resynth/releases/download/v2.0/little_happiness_music_pack.zip)

## How it works

Treat each note block as a sound source rather than as a MIDI instrument:

- Load the game's 16 note-block sound samples, pitch-shifted to the 25 vanilla note values. Fit their overlapping spectra to the target audio with sparse convolutional non-negative matrix factorization (NMF).
- For songs with vocals, separate the backing track with Demucs and estimate the dominant vocal pitch with pYIN to reinforce melody.
- Optimize under real game constraints: one game tick (50 ms), the OpenAL 247 static-source budget, 48-block distance attenuation, block geometry, and sand support.
- Assign blocks to a redstone layout and generate a data pack for construction. Simulate physical note-block playback before entering the game.

```mermaid
flowchart LR
    Audio["Audio file"] --> Stems["Demucs / full mix"]
    Stems --> Pitch["Melody pitch"]
    Stems --> Fit["Sparse acoustic fit"]
    Pitch --> Budget["Tick & voice allocation"]
    Fit --> Budget
    Budget --> Layout["Redstone layout"]
    Layout --> Pack["Construction data pack"]
    Layout --> Sim["Playback simulation"]
```

### Experimental melody-first renderer

The newer experimental fitting objective prioritizes the main melody, then vocal intelligibility, then accompaniment. It estimates the dominant vocal pitch, aligns the harmonic energy to the available note-block pitches, and reduces competing accompaniment where the melody is active. The earlier experimental renderer used the original v2.0 linear layout. The v3 minecart prototype instead folds the redstone paths around a rail corridor, keeping the wave and the minecart synchronized at 0.4 blocks per game tick.

## Quick start (released v2.0)

Requirements: Python 3.10+, FFmpeg, and a locally installed Minecraft Java Edition. Sound samples are loaded from the local Minecraft asset index, or from the directory specified by `MINECRAFT_DIR`.

```bash
pip install -r requirements.txt
```

Put a supported audio file in `music/` (.mp4, .mp3, .wav, .flac, .m4a or .ogg), or pass its path:

```bash
# Vocal music
python -m noteblock.make_song --song "my-song.mp3"

# Instrumental music (skip vocal separation)
python -m noteblock.make_song --song "my-instrumental.wav" --instrumental

# Optionally install into an existing Minecraft world
python -m noteblock.make_song --song "my-song.mp3" --install "My World"
```

Generated data packs are placed under `output/datapack_v2_*/music_pack/`. Copy the pack into your world's `datapacks/` folder, then in Minecraft Java 1.20.1:

1. Run `/reload` and, if needed, enable the pack with `/datapack enable "file/music_pack"`.
2. Fly to an open area and run `/function music:play`. Wait until construction completes.
3. Press the stone button beside the starting point. In v2.0, the listener travels with the redstone wave and returns automatically at the end.

**Volume:** many note blocks play simultaneously. Lower the effective master × jukebox/note-block volume to roughly 10% to avoid clipping.

## Validation and limitations

- The released v2.0 circuit's first playback and replay were tested on an actual headless Java 1.20.1 server: all 616 test note blocks fired at their intended tick.
- The v3 prototype's full-song redstone timings and return trip were verified on a vanilla server, and its gameplay recording was captured from a real Java client riding the minecart. Its solver and world layout remain experimental.
- At 20 game ticks per second, attacks and consonants cannot be reproduced perfectly. The sound is an approximation, not a copy of the original waveform.
- Spectrum and melody scores help screen examples, but do not replace listening tests or measure song recognition directly.

## Project structure

| Path | Purpose |
|---|---|
| `noteblock/separate.py` | Audio input and vocal separation |
| `noteblock/game.py` | Original note-block sample loading and pitch shifting |
| `noteblock/solver.py` | Sparse acoustic fitting, pitch estimation, voice allocation |
| `noteblock/layout.py` | v2.0 redstone layout and construction |
| `noteblock/simulate.py` | Physical playback simulation |
| `noteblock/make_song.py` | CLI pipeline |
| `tools/redstone_test.py` | Server-side timing and replay tests |
| `experiments/`, `legacy/` | Earlier experiments and prototypes |

## License

[MIT](LICENSE). Music examples are demonstrations; music and Minecraft assets retain their respective rights.
