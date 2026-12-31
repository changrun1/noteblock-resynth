import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from noteblock import cart_song
from noteblock.config import GAME_INSTRUMENTS, TRUMPETS
from noteblock.game import Samples
from noteblock.layout import INSTRUMENT_BLOCK, INSTRUMENT_NAME
from noteblock.cart_hall import CartHall, blocks


class TestVersionCompatibility(unittest.TestCase):
    def test_exact_version_sound_bank(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            assets = root / "assets"
            (assets / "indexes").mkdir(parents=True)
            (assets / "objects" / "ab").mkdir(parents=True)
            (assets / "objects" / "ab" / "abc").write_bytes(b"fixture")
            for version, names in [("1.20.1", GAME_INSTRUMENTS), ("26.2", [*GAME_INSTRUMENTS, *TRUMPETS])]:
                folder = root / "versions" / version
                folder.mkdir(parents=True)
                (folder / f"{version}.json").write_text(json.dumps({"assetIndex": {"id": version}}))
                (assets / "indexes" / f"{version}.json").write_text(json.dumps({
                    "objects": {f"minecraft/sounds/note/{i}.ogg": {"hash": "abc"} for i in names}
                }))
            with patch("noteblock.game._find_minecraft_assets", return_value=assets):
                self.assertEqual(cart_song.configure("1.20.1"), GAME_INSTRUMENTS)
                self.assertEqual(len(cart_song.LABELS), 400)
                with self.assertRaises(FileNotFoundError):
                    Samples(version="1.20.1")._sound_path("trumpet")
                self.assertEqual(cart_song.configure("26.2"), [*GAME_INSTRUMENTS, *TRUMPETS])
                self.assertEqual(len(cart_song.LABELS), 500)

    def test_waxed_copper_layout(self):
        hall = CartHall(40)
        notes = []
        for index, i in enumerate(TRUMPETS):
            t = index * 2
            x, y, z, g = map(int, hall.slots[t][0])
            notes.append(dict(tick=t, x=x, y=y, z=z, seg=g, instrument=i, note=12))
        world = blocks(notes, hall.T)
        for n in notes:
            i, x, y, z = (n[k] for k in ("instrument", "x", "y", "z"))
            self.assertTrue(INSTRUMENT_BLOCK[i].startswith("minecraft:waxed_"))
            self.assertEqual(INSTRUMENT_NAME[i], i)
            self.assertEqual(world[x, y-1, z], INSTRUMENT_BLOCK[i].split(":")[1])
            self.assertEqual(world[x, y, z], "note_block[note=12]")


if __name__ == "__main__":
    unittest.main()
