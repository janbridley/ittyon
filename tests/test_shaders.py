"""Standalone .wgsl shader files must stay lintable and in sync: each one is
loaded verbatim into its module's WGSL constant, so it has to parse and
type-check on its own (wgpu validates the full source) and match the constant
byte for byte."""

from pathlib import Path

import pytest

import ovmini as om
from ovmini import ao_gpu, render

SHADERS = [("ao.wgsl", ao_gpu), ("raster.wgsl", render)]


@pytest.mark.parametrize(("name", "module"), SHADERS, ids=[n for n, _ in SHADERS])
def test_shader_file_lints_and_matches_constant(device, name, module):
    # The shaders live in standalone .wgsl files so WGSL linters/editors see
    # them; this keeps each file non-empty, valid standalone WGSL (wgpu
    # parses and type-checks it -- the "lint"), and identical to the module
    # constant that loads it.
    path = Path(om.__file__).parent / name
    text = path.read_text(encoding="utf-8")
    assert text, f"{name} is empty"
    device.create_shader_module(code=text)  # raises GPUValidationError
    assert module.WGSL == text, f"{name} differs from {module.__name__}.WGSL"
