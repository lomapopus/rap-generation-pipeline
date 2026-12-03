"""Versioned artist adapters downloaded into a verified local cache."""

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import urlopen
from zipfile import ZipFile

from .prompts import reference_lines
from ..runs import verify_sha256


RELEASE_URL = "https://github.com/lomapopus/rap-generation-pipeline/releases/download/artist-adapters-v1"
CONFIG_NAME = "adapter_config.json"
WEIGHTS_NAME = "adapter_model.safetensors"
CONFIG_SHA256 = "8f7430903fef2a5c371e8afc5c2b24249fe0d259609e347246aabdd04f3133ff"
ASSET_SIZES = {CONFIG_NAME: 1223, WEIGHTS_NAME: 69838856}


@dataclass(frozen=True)
class ArtistPreset:
    label: str
    reference_style: str
    seed_offset: int
    weights_sha256: str


ARTISTS = {
    "feduk": ArtistPreset("FEDUK", "Лирический", 0,
                          "8743258e88114a6b6198c897b0ef9d223e9065ae13795ad1eae447b845604711"),
    "og-buda": ArtistPreset("OG Buda", "Ритмичный", 10,
                            "1efbd1c4951189e5b533fb5c27f86b222dcacc64c0bd6cbed0b575febf01aad7"),
    "platina": ArtistPreset("Платина (Platina)", "Ритмичный", 20,
                            "4652b42564a9b924f28cac15b5ecd4d0c66e204e4c3a6448027345fa2d505a6e"),
}


def verify_adapter(directory, preset):
    verify_sha256(directory / CONFIG_NAME, CONFIG_SHA256)
    verify_sha256(directory / WEIGHTS_NAME, preset.weights_sha256)


def resolve_adapter(artist, cache, local=None):
    preset = ARTISTS[artist]
    if local is not None:
        verify_adapter(local, preset)
        return local

    parent = cache / "artist-adapters-v1"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / artist
    if not target.is_dir():
        with TemporaryDirectory(dir=parent) as work:
            folder = Path(work)
            archive = folder / "adapter.zip"
            with urlopen(f"{RELEASE_URL}/{artist}.zip", timeout=60) as response, archive.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            checkpoint = folder / "adapter"
            checkpoint.mkdir()
            with ZipFile(archive) as bundle:
                names = bundle.namelist()
                if any(names.count(name) != 1 for name in ASSET_SIZES):
                    raise ValueError(f"{artist}: invalid adapter archive")
                for name, size in ASSET_SIZES.items():
                    entry = bundle.getinfo(name)
                    if entry.file_size != size:
                        raise ValueError(f"{artist}: unexpected size of {name}")
                    with bundle.open(entry) as source, (checkpoint / name).open("wb") as output:
                        shutil.copyfileobj(source, output)
            verify_adapter(checkpoint, preset)
            try:
                checkpoint.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    verify_adapter(target, preset)
    return target


def configure_artist(artist, overrides):
    preset = ARTISTS[artist]
    with files("rap_generator").joinpath("presets.toml").open("rb") as stream:
        config = tomllib.load(stream)
    config["decoding"].update(overrides.get("decoding", {}))
    config.update({key: value for key, value in overrides.items() if key != "decoding"})
    references = config.get("style_references", {}).get(preset.label, reference_lines[preset.reference_style])
    config.update(
        adapter_source=f"{RELEASE_URL}/{artist}.zip",
        adapter_sha256=preset.weights_sha256,
        seed_base=config["seed_base"] + preset.seed_offset,
        style_references={preset.label: references},
    )
    return config
