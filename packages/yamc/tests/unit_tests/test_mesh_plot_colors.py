"""``MeshGeometry.plot``: the colours it is given, and the engine it re-slices with."""

from pathlib import Path

import pytest

import yamc
from yamc._core import _mesh_to_arrow as mesh_to_arrow


@pytest.fixture
def cube(tmp_path):
    """One 10 cm void cube, volume id 1."""
    vertices = [
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10],
    ]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)]
    triangles = [i for a, b, c, d in quads for i in (a, b, c, a, c, d)]
    path = str(tmp_path / "cube.arrow")
    mesh_to_arrow(
        path,
        [float(x) for v in vertices for x in v],
        triangles,
        [1] * 12,
        [1] * 12,
        physical_groups_json='{"1": {"name": "mat:void", "dim": 3}}',
        surface_volumes_json="[[0, null]]",
    )
    return yamc.MeshGeometry.from_arrow(path, {}, graveyard_offset=1.0)


def test_colors_reach_the_plot(cube, tmp_path):
    cell_id = 1
    default = cube.plot(resolution=(20, 20))
    painted = cube.plot(resolution=(20, 20), colors={cell_id: "#12ab34"})
    assert "12ab34" not in default.html.lower()
    assert "12ab34" in painted.html.lower()

    default.to_png(str(tmp_path / "default.png"))
    painted.to_png(str(tmp_path / "painted.png"))
    assert (tmp_path / "default.png").read_bytes() != (tmp_path / "painted.png").read_bytes()


def test_the_page_carries_the_engine_it_re_slices_with(cube):
    """The page's script calls all three names; without them it stops."""
    if not (Path(yamc.__file__).parent / "_wasm" / "yamt_bg.wasm").is_file():
        pytest.skip("this build has no wasm blobs (scripts/build_wasm_blobs.sh)")
    for plot in (cube.plot(resolution=(20, 20)), yamc.Model(cube).plot(resolution=(20, 20))):
        assert "const YAMT_WASM_BASE64 = " in plot.html
        assert "const { yamtWasmInitSync, YamtWasmMeshPlotter } = " in plot.html
