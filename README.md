# noteblock-resynth

English · [繁體中文](README.zh-TW.md)

**Turn audio into a playable note-block machine in vanilla Minecraft Java Edition.** Instead of converting MIDI notes to blocks, this project uses the game's original note-block sounds as a constrained acoustic synthesizer, approximating vocals, speech, and accompaniment.

**[Try the browser converter →](https://changrun1.github.io/noteblock-resynth/)** · [繁體中文](https://changrun1.github.io/noteblock-resynth/zh-TW.html)

## Demo: WebGPU resynthesis in Minecraft Java 26.2

[![Play the 30-second Minecraft gameplay demo](web/demo/Let-It-Go-preview.jpg)](https://changrun1.github.io/noteblock-resynth/demo/Let-It-Go-26.2-WebGPU-chorus.mp4)

**[▶ Watch the 30-second gameplay demo (with sound)](https://changrun1.github.io/noteblock-resynth/demo/Let-It-Go-26.2-WebGPU-chorus.mp4)**

*Let It Go — a real in-game recording of the world produced by the WebGPU audio converter. The sound comes from vanilla note blocks triggered by redstone; no original recording or simulated soundtrack is mixed in. The minecart follows the redstone sound field, with no commands, command blocks, mods, resource packs or data packs required during playback.* The recording uses the previous ice-and-snow visual layout; the current converter uses wooden planks and plains ground.

[Earlier Minecraft 1.20.1 v3 minecart demo](https://github.com/user-attachments/assets/13851969-b975-49fd-bd2e-362fb5bf3515)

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

## Browser version (no Python)

**[Open the browser converter](https://changrun1.github.io/noteblock-resynth/)** in a desktop Chrome or Edge browser with WebGPU. No Python, server, build command or installation of this project is required.

1. Choose the target Minecraft Java version (26.2 or 1.20.1). Install and launch that version once with the official launcher, then select its `assets/objects` folder (Windows: `%APPDATA%/.minecraft/assets/objects`; macOS: `~/Library/Application Support/minecraft/assets/objects`; Linux: `~/.minecraft/assets/objects`). The converter reads and caches only the required note-block sounds.
2. Select an audio file, choose the audio mode, and click **Convert**. Song mode downloads the ~67 MB UVR Kim_Vocal_2 model and ONNX runtime on first use. Instrumental and separate-stem modes do not need that model. Audio and sound assets are processed in the browser, not uploaded; model and runtime downloads require an internet connection.
3. Listen to the simulated preview, download the world ZIP, extract its world folder into your Minecraft `saves` directory, and open it in the matching Java version. Lower the Jukebox/Note Blocks volume to the recommended level, sit in the minecart, and press the button.

Start with a short excerpt if you are testing. The maximum input duration is 10 minutes after cropping. Conversion time depends on your GPU. The game sound assets are not redistributed.

For developers, the same static app is in `web/`; `tests/web_world_server.py` loads a downloaded test world into an official server and checks when every note block fires.

## Quick start (v3, version-aware minecart)

Install Python 3.10+, FFmpeg, the dependencies below, and the target Minecraft Java version using the launcher. Set `MINECRAFT_DIR` if your installation is elsewhere. On Linux/macOS install OpenAL Soft (or set `OPENAL_LIBRARY` to its shared library).

- **Java 1.20.1:** 16 instruments × 25 pitches (400 sounds).
- **Java 26.1 and later:** the four copper trumpet timbres are included when the target version's locally installed assets contain them (500 sounds). Waxed copper preserves their oxidation stages. Version 26.2 was tested; other versions should be verified before relying on the physical playback.
- The original game sound assets are loaded locally, not included in this repository. The same version is used for optimization, simulation and construction. The new solver penalizes excess audible excitation and sustained-note modulation rather than banning specific instruments. Whisper is not required.

```bash
pip install -r requirements.txt
python tools/cart_make.py prep output/my-song --song "my-song.mp3" --version 26.2
python tools/cart_make.py solve output/my-song --workers 2 --threads 2
python tools/cart_make.py merge output/my-song
python tools/cart_make.py render output/my-song
python tools/cart_check.py output/my-song
```

Use `--stems path/to/stems` instead of `--song` if you already have vocals.wav and background.wav. Solving is resumable; use a new output directory when changing the target game version. The simulated preview is saved as `preview.wav`.

To construct a standalone world, download the official server JAR for that exact game version, use its matching Java runtime (Java 17 for 1.20.1, Java 25 for 26.2), and review the [Minecraft EULA](https://www.minecraft.net/eula) before running the builder, which initializes a temporary local server:

```bash
python tools/cart_build.py output/my-song --server-jar /path/to/server.jar --java /path/to/java
```

Copy the generated `output/my-song/world` into your Minecraft saves folder. The builder checks the actual block states and removes the temporary construction data pack; playback needs only the physical circuit and minecart. Sit in the minecart, face forward (+X), press the start button, and turn down note-block volume. No commands, mods, resource packs or runtime data packs are required. The existing v2.0 workflow is retained below.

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
- The v3 prototype's full-song redstone timings and return trip were verified on a vanilla server, and its gameplay recording was captured from a real Java client riding the minecart. The newer version-aware solver and world layout are available above; new-version full-song timing and client playback still require validation.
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
| `noteblock/make_song.py` | v2 CLI pipeline |
| `noteblock/cart_song.py`, `noteblock/acoustic_cost.py` | v3 melody-first acoustic optimization |
| `tools/cart_make.py`, `tools/cart_build.py` | v3 version-aware CLI and standalone world builder |
| `tools/redstone_test.py` | Server-side timing and replay tests |
| `experiments/`, `legacy/` | Earlier experiments and prototypes |

## License

[MIT](LICENSE). Music examples are demonstrations; music and Minecraft assets retain their respective rights.
