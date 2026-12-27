# SPDX-License-Identifier: Apache-2.0
import os

import numpy as np
import pytest

import xobjects as xo
from xobjects import _metal


def _register(ctx):
    return ctx.add_metal_kernel(
        "step",
        args=[
            xo.Arg(xo.Float64, pointer=True, name="x"),
            xo.Arg(xo.Float64, pointer=True, name="p", const=True),
            xo.Arg(xo.Int64, pointer=True, name="turn"),
            xo.Arg(xo.Float64, pointer=True, name="coeff", const=True),
        ],
        shared=("coeff",),
        body="""
            x[i] = x[i] + p[i] * coeff[0];
            turn[i] += 1;
        """,
    )


def _inputs(n):
    return dict(
        x=np.linspace(-0.2, 0.2, n),
        p=np.linspace(0.1, 0.8, n),
        turn=np.arange(n, dtype=np.int64),
        coeff=np.array([0.75]),
    )


class _TestProgram:
    """Independent host stand-in to test dispatch without macOS."""

    def __init__(self, source, path, fetch):
        assert (
            "soft_mul64" in source and "device const xo_real *coeff" in source
        )
        self.calls = []
        self.pending = False
        self.corrupt = False

    def submit(self, n, arrays):
        assert not self.pending
        assert len(arrays["x"]) == n
        self.calls.append(n)
        self.pending = True
        self.arrays = {k: v.copy() for k, v in arrays.items()}
        return self.arrays

    def finish(self):
        assert self.pending
        self.pending = False
        a = self.arrays
        a["x"] += a["p"] * a["coeff"][0]
        a["turn"] += 1
        if self.corrupt:
            a["x"].view(np.uint64)[0] ^= np.uint64(1)


def _step(ctx, arrays):
    x = arrays["x"] + arrays["p"] * arrays["coeff"][0]
    turn = arrays["turn"] + 1
    ctx.kernels.step(**arrays)
    np.testing.assert_array_equal(x.view("u8"), arrays["x"].view("u8"))
    np.testing.assert_array_equal(turn, arrays["turn"])


def test_context_string(monkeypatch, tmp_path):
    monkeypatch.setenv("XOBJECTS_VF64_PATH", str(tmp_path))
    ctx = xo.context.get_context_from_string("ContextMetal:12,0.3")
    assert isinstance(ctx, xo.ContextMetal)
    assert ctx.omp_num_threads == 12
    assert ctx.gpu_fraction == 0.3
    assert ctx.vf64_path == tmp_path.resolve()
    assert not ctx.fetch_vf64


@pytest.mark.parametrize("context_cls", [xo.ContextCpu, xo.ContextMetal])
def test_compilation_messages(context_cls, monkeypatch):
    messages = []
    monkeypatch.setattr(xo.context_cpu, "_print", messages.append)
    ctx = context_cls(omp_num_threads=0)
    ctx.allow_kernel_compilation = True
    ctx.build_kernels(
        {"noop": xo.Kernel(args=[])},
        sources=["void noop(void) {}"],
    )
    name = context_cls.__name__
    assert messages == [
        f"Compiling {name} kernels...",
        f"Done compiling {name} kernels.",
    ]


def test_control_and_arguments():
    ctx = xo.ContextMetal(omp_num_threads=0, gpu_fraction=0)
    _register(ctx)
    for n in (0, 1, 129):
        _step(ctx, _inputs(n))
        assert ctx.last_execution["cpu_particles"] == n
    with pytest.raises(ValueError, match="registered"):
        _register(ctx)
    for bad in (-1, 2, np.nan, True, "0.5"):
        with pytest.raises(ValueError):
            ctx.gpu_fraction = bad
    with pytest.raises(ValueError):
        xo.ContextMetal(verify=False)
    with pytest.raises(ValueError):
        xo.ContextMetal(vf64_path=".", fetch_vf64=True)
    a = _inputs(5)
    for bad in (a["x"], a["p"][:-1], a["p"][::-1], a["p"][None, :]):
        with pytest.raises(ValueError):
            ctx.kernels.step(**dict(a, p=bad))
    with pytest.raises(TypeError):
        ctx.kernels.step(**dict(a, p=np.zeros(5, np.float32)))
    a["x"].flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        ctx.kernels.step(**a)
    with pytest.raises(ValueError, match="const"):
        ctx.add_metal_kernel(
            "bad",
            args=[xo.Arg(xo.Float64, pointer=True, name="x")],
            shared=["x"],
            body="",
        )


def test_split_and_mismatch(monkeypatch):
    monkeypatch.setattr(_metal, "Program", _TestProgram)
    ctx = xo.ContextMetal(omp_num_threads=0, gpu_fraction=0.25, verify="once")
    kernel = _register(ctx)
    a = _inputs(257)
    _step(ctx, a)
    assert ctx.last_execution["gpu_particles"] == 64
    assert ctx.last_execution["verified"]
    _step(ctx, a)
    assert not ctx.last_execution["verified"]
    a["coeff"][0] = 0.63
    _step(ctx, a)
    assert ctx.last_execution["verified"]
    ctx.gpu_fraction = 1
    _step(ctx, a)
    assert ctx.last_execution["backend"] == "metal"
    assert ctx.last_execution["verified"]
    ctx.gpu_fraction = 0.4
    before = {k: v.copy() for k, v in a.items()}
    kernel._program.corrupt = True
    with pytest.raises(ArithmeticError, match="step.x"):
        ctx.kernels.step(**a)
    for key in before:
        np.testing.assert_array_equal(a[key], before[key])
    assert not kernel._program.pending


def test_calibration(monkeypatch):
    monkeypatch.setattr(_metal, "Program", _TestProgram)
    ctx = xo.ContextMetal(omp_num_threads=0, gpu_fraction="auto")
    kernel = _register(ctx)
    a = _inputs(1031)
    _step(ctx, a)
    assert kernel._program.calls[:2] == [1031, 1031]
    n_calls = len(kernel._program.calls)
    _step(ctx, a)
    assert len(kernel._program.calls) == n_calls + int(
        ctx.last_execution["gpu_particles"] > 0
    )


def test_pinned_dependency(tmp_path):
    with pytest.raises(ValueError, match="vf64_path"):
        _metal._load_vf64(None, False)
    (tmp_path / "LICENSE").write_text("wrong revision")
    with pytest.raises(ValueError, match="Unexpected bytes"):
        _metal._load_vf64(tmp_path, False)


@pytest.mark.skipif(
    not os.environ.get("XOBJECTS_VF64_PATH"),
    reason="Set XOBJECTS_VF64_PATH to a pinned checkout on Apple Silicon",
)
def test_native_metal():
    ctx = xo.ContextMetal(
        omp_num_threads=0,
        vf64_path=os.environ["XOBJECTS_VF64_PATH"],
    )
    _register(ctx)
    for fraction in (1, 0.3, "auto"):
        ctx.gpu_fraction = fraction
        for n in (1, 257, 1024, 33):
            _step(ctx, _inputs(n))


@pytest.mark.parametrize("threads", [0, 2])
def test_metal_shared_header_and_blocks(tmp_path, threads):
    ctx = xo.ContextMetal(omp_num_threads=threads, gpu_fraction=0)
    assert not ctx.allow_cpu_fallback
    (tmp_path / "test_map.h").write_text("""
        #ifdef XO_CONTEXT_METAL
        #define INLINE inline
        #else
        #define INLINE static inline
        #endif
        INLINE xo_real step(xo_real x) { return xo_sqrt(x + XO_ONE); }
        """)
    args = [xo.Arg(xo.Float64, pointer=True, name="x")]
    kernel = ctx.add_metal_kernel(
        "blocked",
        args=args,
        preamble='#include "test_map.h"\n',
        include_dirs=[tmp_path],
        cpu_block_size=64,
        body="for (xo_int j=i; j<xo_end; j++) x[j] = step(x[j]);",
    )
    assert "inline xo_real step(" in kernel.metal_source
    for n in (0, 1, 63, 64, 129):
        x = np.arange(n, dtype=np.float64)
        expected = np.sqrt(x + 1)
        kernel(x=x)
        np.testing.assert_array_equal(x, expected)
    with pytest.raises(ValueError, match="cpu_block_size"):
        ctx.add_metal_kernel("bad", args=args, body="", cpu_block_size=0)
