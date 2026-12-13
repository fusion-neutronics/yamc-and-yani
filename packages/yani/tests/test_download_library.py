"""yani.download_library refuses a request it cannot fetch before it asks the
data origin anything.

The download itself, into the cache and into a folder of its own, is tested
in Rust against a local origin (crates/yamc-nuclide/src/storage/release_cache/
tests.rs), since a test here would have to download a real library. These
check the registration and the refusals that need no network.
"""

from pathlib import Path

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")


def test_an_unknown_library_is_refused(tmp_path):
    with pytest.raises(ValueError, match="endf-b8.1, jeff-4.0"):
        yani.download_library("endf-b8.0", path=str(tmp_path / "lib"))


def test_an_unknown_part_is_refused(tmp_path):
    with pytest.raises(ValueError, match="neutron, photon, photonuclear, thermal, decay"):
        yani.download_library("endf-b8.1", parts=["photons"], path=str(tmp_path / "lib"))


def test_an_empty_list_of_parts_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no parts are named"):
        yani.download_library("endf-b8.1", parts=[], path=str(tmp_path / "lib"))


def test_a_folder_holding_other_files_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("not a library")
    with pytest.raises(RuntimeError, match="already holds files and no manifest.json"):
        yani.download_library("irdff-ii", path=str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["notes.txt"]


def test_a_file_is_refused(tmp_path):
    (tmp_path / "lib").write_text("a file")
    with pytest.raises(RuntimeError, match="is not a folder"):
        yani.download_library("irdff-ii", path=str(tmp_path / "lib"))


def test_a_copy_inside_the_cache_is_refused():
    # Refused before anything is made, so pointing it inside the real cache
    # leaves the cache as it was.
    inside = Path(yani.cache_dir()) / "download-library-test"
    with pytest.raises(RuntimeError, match="inside the nuclear data cache"):
        yani.download_library("irdff-ii", path=str(inside))
    assert not inside.exists()


def test_the_keyword_is_the_only_positional_argument(tmp_path):
    with pytest.raises(TypeError):
        yani.download_library("irdff-ii", ["branching"])
