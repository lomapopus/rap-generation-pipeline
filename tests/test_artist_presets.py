import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from rap_generator.generation import presets


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ArtistPresetTest(unittest.TestCase):
    def test_selects_one_matching_label_and_distinct_seed(self):
        configurations = [presets.configure_artist(artist, {"attempts": 1}) for artist in presets.ARTISTS]
        all_labels = [next(iter(config["style_references"])) for config in configurations]
        self.assertEqual(all_labels, ["FEDUK", "OG Buda", "Платина (Platina)"])
        self.assertEqual(len({config["seed_base"] for config in configurations}), 3)
        for config, artist in zip(configurations, presets.ARTISTS, strict=True):
            self.assertEqual(config["attempts"], 1)
            self.assertEqual(config["adapter_sha256"], presets.ARTISTS[artist].weights_sha256)

    def test_downloads_once_and_detects_a_corrupted_cache(self):
        config_body = b'{"revision":"demo"}'
        weights = b"demo-weight-bytes"
        members = {presets.CONFIG_NAME: config_body, presets.WEIGHTS_NAME: weights}
        packed = BytesIO()
        with ZipFile(packed, "w") as archive:
            for name, body in members.items():
                archive.writestr(name, body)
        artist = presets.ArtistPreset("Demo", "Лирический", 0, digest(weights))
        with (TemporaryDirectory() as work,
              patch.dict(presets.ARTISTS, demo=artist),
              patch.object(presets, "CONFIG_SHA256", digest(config_body)),
              patch.object(presets, "ASSET_SIZES", {name: len(body) for name, body in members.items()}),
              patch.object(presets, "urlopen", return_value=BytesIO(packed.getvalue())) as download):
            cache = Path(work)
            first = presets.resolve_adapter("demo", cache)
            self.assertEqual((first / presets.WEIGHTS_NAME).read_bytes(), weights)
            self.assertEqual(first, presets.resolve_adapter("demo", cache))
            self.assertEqual(first, presets.resolve_adapter("demo", cache, local=first))
            download.assert_called_once()
            (first / presets.WEIGHTS_NAME).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                presets.resolve_adapter("demo", cache)


if __name__ == "__main__":
    unittest.main()
