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
    assert set(texts) == {"ao.wgsl", "neighbors.wgsl", "raster.wgsl"}
    for name, text in texts.items():
        assert text, f"{name} is empty"
    assert render.WGSL == texts["raster.wgsl"]  # no includes: verbatim
    composed = texts["ao.wgsl"].replace(
        '// #include "neighbors.wgsl"\n', texts["neighbors.wgsl"]
    )
    assert ao_gpu.WGSL == composed
    assert texts["neighbors.wgsl"] in ao_gpu.WGSL  # the fragment, whole


def test_load_wgsl_expands_includes_and_guards_cycles(tmp_path):
    (tmp_path / "a.wgsl").write_text('const A = 1;\n// #include "b.wgsl"\n')
    (tmp_path / "b.wgsl").write_text("const B = 2;\n")
    assert load_wgsl("a.wgsl", tmp_path) == "const A = 1;\nconst B = 2;\n"
    (tmp_path / "b.wgsl").write_text('// #include "a.wgsl"\n')
    with pytest.raises(ValueError, match="cycle"):
        load_wgsl("a.wgsl", tmp_path)
