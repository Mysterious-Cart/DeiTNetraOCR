"""Tests for the cached image-size scan used to build token budgets."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from deitnetra.data.batching import _image_size, read_sizes_cached
from deitnetra.data.manifest import LineSample


def _make_sample(path: Path) -> LineSample:
    return LineSample(image_path=path, text="x")


def test_read_sizes_cached_matches_real_images(tmp_path: Path) -> None:
    samples = []
    for index, size in enumerate([(48, 256), (96, 512), (32, 1024)]):
        path = tmp_path / f"line_{index}.png"
        Image.new("L", (size[1], size[0]), color=255).save(path)
        samples.append(_make_sample(path))

    cache = tmp_path / "sizes.tsv"
    sizes = read_sizes_cached(samples, cache, threads=2)

    assert sizes == [(48, 256), (96, 512), (32, 1024)]
    assert cache.exists()


def test_read_sizes_cached_reuses_cache_without_opening_files(tmp_path: Path) -> None:
    path = tmp_path / "line.png"
    Image.new("L", (300, 60), color=0).save(path)
    samples = [_make_sample(path)]
    cache = tmp_path / "sizes.tsv"

    assert read_sizes_cached(samples, cache, threads=1) == [(60, 300)]

    # Delete the image: a cache hit must not need the file any more.
    path.unlink()
    assert read_sizes_cached(samples, cache, threads=1) == [(60, 300)]


def test_read_sizes_cached_falls_back_for_unreadable_paths(tmp_path: Path) -> None:
    samples = [_make_sample(tmp_path / "missing.png")]
    sizes = read_sizes_cached(samples, tmp_path / "sizes.tsv", threads=1)
    assert sizes == [(48, 256)]


def test_image_size_reads_height_and_width(tmp_path: Path) -> None:
    path = tmp_path / "line.png"
    Image.new("L", (128, 40), color=255).save(path)
    assert _image_size(str(path)) == (40, 128)
