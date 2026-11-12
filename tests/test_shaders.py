"""The .wgsl files: valid WGSL, composed into their modules.

Kernel sources live in standalone files so WGSL linters and editors see
them; `ittyon.load_wgsl` expands `// #include "x.wgsl"` lines (ao.wgsl
includes pairs.wgsl and neighbors.wgsl).  The composed module must
type-check as a whole, the uniform offsets must match the WGSL struct
comments, and the include expansion must resolve and reject cycles."""

import pytest
import re

from ittyon import ao_gpu, load_wgsl, render

SHADERS = [("ao.wgsl", ao_gpu), ("raster.wgsl", render)]


@pytest.mark.parametrize(("name", "module"), SHADERS, ids=[n for n, _ in SHADERS])
def test_shader_module_compiles(device, name, module):
    # the composed source parses and type-checks as a whole (wgpu's lint)
    device.create_shader_module(code=module.WGSL)  # raises GPUValidationError


def test_uniform_offsets_match_the_wgsl_struct_comments():
    """The packed uniform dtypes mirror the offsets the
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
        ("UNIFORMS", render.UNIFORMS, "raster.wgsl", "Uniforms"),
    ):
        doc = documented(src, struct)
        py = {field: dt.fields[field][1] for field in dt.names}
        assert doc == py, (name, "WGSL comments", doc, "packed dtype", py)


def test_load_wgsl_expands_includes_and_guards_cycles(tmp_path):
    (tmp_path / "a.wgsl").write_text('const A = 1;\n// #include "b.wgsl"\n')
    (tmp_path / "b.wgsl").write_text("const B = 2;\n")
    got = load_wgsl("a.wgsl", tmp_path)
    assert "const A = 1;" in got and "const B = 2;" in got
    (tmp_path / "b.wgsl").write_text('// #include "a.wgsl"\n')
    with pytest.raises(ValueError, match="cycle"):
        load_wgsl("a.wgsl", tmp_path)
