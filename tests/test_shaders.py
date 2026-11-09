"""The .wgsl files: valid WGSL, composed verbatim into their modules.

Kernel sources live in standalone files so WGSL linters and editors see
them; `ittyon.load_wgsl` expands `// #include "x.wgsl"` lines by verbatim
concatenation (ao.wgsl includes neighbors.wgsl, its neighbor query).  A
fragment that references another file's declarations (neighbors.wgsl calls
ao.wgsl's pair steps) cannot type-check alone, so the LINT is: the module
constant (the composed text) validates as one shader module, and the
composition is exactly the file texts with include lines swapped -- no
byte a shader runs comes from anywhere else."""

from pathlib import Path

import pytest
import re

import ittyon
from ittyon import ao_gpu, load_wgsl, render

SHADERS = [("ao.wgsl", ao_gpu), ("raster.wgsl", render)]
WGSL_FILES = sorted(p.name for p in Path(ittyon.__file__).parent.glob("*.wgsl"))


@pytest.mark.parametrize(("name", "module"), SHADERS, ids=[n for n, _ in SHADERS])
def test_shader_module_lints_and_matches_constant(device, name, module):
    # the composed source parses and type-checks as a whole (wgpu's lint)
    device.create_shader_module(code=module.WGSL)  # raises GPUValidationError
    # and the constant is exactly load_wgsl's composition of the files
    assert module.WGSL == load_wgsl(name)


def test_every_wgsl_file_is_used_verbatim():
    """Each file's full text appears in a module constant, with include
    lines (only) replaced by the included file's text -- pure
    concatenation, nothing else."""
    texts = {name: (Path(ittyon.__file__).parent / name).read_text("utf-8")
             for name in WGSL_FILES}
    assert set(texts) == {"ao.wgsl", "pairs.wgsl", "neighbors.wgsl", "raster.wgsl"}
    for name, text in texts.items():
        assert text, f"{name} is empty"

    def compose(name):
        return texts[name].replace(
            '// #include "pairs.wgsl"\n', texts["pairs.wgsl"]
        ).replace('// #include "neighbors.wgsl"\n', texts["neighbors.wgsl"])

    assert render.WGSL == compose("raster.wgsl")
    assert ao_gpu.WGSL == compose("ao.wgsl")
    assert texts["neighbors.wgsl"] in ao_gpu.WGSL  # the fragment, whole
    assert texts["pairs.wgsl"] in render.WGSL  # the shared pair physics


def test_uniform_offsets_match_the_wgsl_struct_comments():
    """The packed uniform dtypes mirror, byte for byte, the offsets the
    WGSL struct comments document -- under WGSL's natural alignment rules
    (u32/f32 align 4, vec3 aligns 16, the struct rounds to 16).  The
    itemsize asserts in ao_gpu cannot catch a field reorder that keeps the
    size; this can, and such a reorder once silently corrupted rb/d_cut
    (the kernel read them from padding).  Every member must carry an
    offset comment, so an undocumented field fails loudly too."""
    def documented(src, struct):
        m = re.search(rf"struct {struct} \{{(.*?)\}};", load_wgsl(src), re.S)
        assert m, (src, struct)
        out = {}
        for line in m.group(1).splitlines():
            mm = re.match(r"\s*(\w+)\s*:\s*[^,]+,\s*//\s*(\d+)", line)
            if mm:
                out[mm.group(1)] = int(mm.group(2))
        return out

    for name, dt, src, struct in (
        ("PARAMS", ao_gpu.PARAMS, "ao.wgsl", "Params"),
        ("GRIDS", ao_gpu.GRIDS, "neighbors.wgsl", "Grids"),
    ):
        doc = documented(src, struct)
        py = {field: dt.fields[field][1] for field in dt.names}
        assert doc == py, (name, "WGSL comments", doc, "packed dtype", py)


def test_load_wgsl_expands_includes_and_guards_cycles(tmp_path):
    (tmp_path / "a.wgsl").write_text('const A = 1;\n// #include "b.wgsl"\n')
    (tmp_path / "b.wgsl").write_text("const B = 2;\n")
    assert load_wgsl("a.wgsl", tmp_path) == "const A = 1;\nconst B = 2;\n"
    (tmp_path / "b.wgsl").write_text('// #include "a.wgsl"\n')
    with pytest.raises(ValueError, match="cycle"):
        load_wgsl("a.wgsl", tmp_path)
