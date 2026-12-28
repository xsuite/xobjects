# SPDX-License-Identifier: Apache-2.0
"""Experimental hybrid CPU/Metal execution for independent binary64 work."""

from pathlib import Path
import re
import struct
import subprocess
from threading import Lock
from time import perf_counter

import numpy as np

from . import _metal
from .context import Arg, Kernel
from .context_cpu import ContextCpu
from .scalar import Float64, Int64

_HEADER_DIR = Path(__file__).resolve().parent / "headers"


# Only expand markers produced by XO_CONST, after macro expansion. Never
# rewrite unmarked literals, integer indices or arbitrary C expressions.
_LITERAL = re.compile(r'\bxo_binary64_literal\s*\(\s*"([^"]*)"\s*\)')
_DECIMAL = re.compile(
    r"([+-]?)\s*((?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|[0-9]+[eE][+-]?[0-9]+|0|[1-9][0-9]*)"
)


def _binary64_literal(match):
    token = match[1]
    number = _DECIMAL.fullmatch(token)
    if number is None:
        raise ValueError(
            f"Expected one unsuffixed decimal in XO_CONST({token})"
        )
    sign, digits = number.groups()
    if digits.isdigit():
        # Match C integer semantics, including the sign of -0.
        integer = int(sign + digits)
        if abs(integer) >= 2**63:
            raise ValueError(f"Use an exponent for large XO_CONST({token})")
        value = float(integer)
    else:
        value = float(sign + digits)
    if not np.isfinite(value):
        raise ValueError(f"Overflow in XO_CONST({token})")
    bits = struct.unpack(">Q", struct.pack(">d", value))[0]
    return f"xo_value(0x{bits:016x}ul)"


def _preprocess_metal(source, include_dirs):
    # newLibraryWithSource has no filesystem include path. Resolve the
    # project's guarded headers once, before handing the source to Metal.
    cmd = [
        "cc",
        "-E",
        "-P",
        "-nostdinc",
        "-undef",
        "-x",
        "c++",
    ]
    cmd.extend(f"-I{path}" for path in include_dirs)
    expanded = subprocess.run(
        cmd + ["-"],
        input=source,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    return _LITERAL.sub(_binary64_literal, expanded)


class ContextMetal(ContextCpu):
    """Experimental CPU context with opt-in Metal map kernels.

    Ordinary Xobjects kernels, NumPy views and FFTs use ContextCpu. Only
    kernels registered with add_metal_kernel can use the GPU. Use a numeric
    gpu_fraction in [0, 1], or 'auto' to estimate the split on first use.
    Zero is a CPU-only control that works without a Mac. Supply a local
    vf64_path or explicitly enable in-memory downloads with fetch_vf64=True.
    verify=True compares every GPU result against strict CPU binary64.
    With verify='once', only the first invocation per split, shape and
    parameter set is checked. No process-wide OpenMP settings are changed.
    """

    def __init__(
        self,
        omp_num_threads="auto",
        gpu_fraction="auto",
        *,
        vf64_path=None,
        fetch_vf64=False,
        verify=True,
        allow_cpu_fallback=False,
    ):
        super().__init__(omp_num_threads=omp_num_threads)
        if vf64_path is not None and fetch_vf64:
            raise ValueError("Choose either vf64_path or fetch_vf64.")
        if verify is not True and verify != "once":
            raise ValueError("verify must be True or 'once'.")
        self.vf64_path = (
            None if vf64_path is None else Path(vf64_path).resolve()
        )
        self.fetch_vf64 = fetch_vf64
        self.gpu_fraction = gpu_fraction
        self.verify = verify
        self.allow_cpu_fallback = allow_cpu_fallback
        self.last_execution = None
        self.allow_prebuilt_kernels = False
        self.allow_kernel_compilation = True

    @property
    def gpu_fraction(self):
        return self._gpu_fraction

    @gpu_fraction.setter
    def gpu_fraction(self, value):
        if value != "auto":
            if isinstance(value, (str, bool)) or not 0 <= float(value) <= 1:
                raise ValueError("gpu_fraction must be 'auto' or in [0, 1].")
            value = float(value)
        self._gpu_fraction = value

    def record_cpu_fallback(self, reason):
        """For adapters which cannot implement a requested operation."""
        self.last_execution = {"backend": "cpu", "reason": reason}
        if not self.allow_cpu_fallback:
            raise NotImplementedError(reason)

    def add_metal_kernel(
        self,
        name,
        *,
        args,
        body,
        shared=(),
        preamble="",
        include_dirs=(),
        cpu_block_size=1,
    ):
        """Register a trusted per-index C/MSL body as context.kernels.<name>.

        Arguments are named xo.Arg pointers to contiguous one-dimensional
        Float64 or Int64 arrays. Each invocation may read and write only
        its own index i by default, except for read-only shared arguments.
        The optional preamble contains shared declarations and includes.
        With cpu_block_size > 1 the body must process [i, xo_end) on CPU.
        On Metal xo_end is always i + 1. Use xo_real for binary64.
        """
        if name in self.kernels:
            raise ValueError(f"Kernel {name!r} already registered")
        if not isinstance(cpu_block_size, int) or cpu_block_size < 1:
            raise ValueError("cpu_block_size must be a positive integer")
        kernel = _MetalKernel(
            self,
            name,
            tuple(args),
            body,
            frozenset(shared),
            preamble,
            tuple(include_dirs),
            cpu_block_size,
        )
        self.kernels[name] = kernel
        return kernel


class _MetalKernel:
    def __init__(
        self,
        context,
        name,
        args,
        body,
        shared,
        preamble,
        include_dirs,
        block_size,
    ):
        self.context = context
        self.name = name
        self.shared = shared
        self.args = {arg.name: arg for arg in args}
        self.writes = [arg.name for arg in args if not arg.const]
        self.description = Kernel(args=list(args), c_name=name)
        self._lock = Lock()
        self._program = None
        self._verified_key = self._calibration = None
        self._verified_splits = set()
        if not self.writes or len(args) > 30 or len(args) != len(self.args):
            raise ValueError(
                "Require up to 30 unique arguments and at least one output."
            )
        if not shared <= self.args.keys() or shared.intersection(self.writes):
            raise ValueError("Only declared const arguments may be shared.")
        for key in [name, *self.args]:
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[a-zA-Z_]\w*", key, re.ASCII)
                or key in {"i", "xo_start", "xo_stop", "xo_end"}
            ):
                raise ValueError(f"Invalid or reserved name {key!r}")
        cpu_args, metal_args = [], []
        for j, arg in enumerate(args):
            if not arg.pointer or arg.atype not in (Float64, Int64):
                raise TypeError(
                    "Only Float64 and Int64 pointers are supported."
                )
            kind = "xo_real" if arg.atype is Float64 else "xo_int"
            decl = f"{'const ' if arg.const else ''}{kind} *{arg.name}"
            cpu_args.append(decl)
            metal_args.append(f"device {decl} [[buffer({j})]]")
        include_dirs = (_HEADER_DIR, *include_dirs)
        self.metal_source = f"""
#define XO_CONTEXT_METAL 1
#include "metal_real.h"
{preamble}
kernel void xo_map({', '.join(metal_args)}, uint i [[thread_position_in_grid]]) {{
    const xo_int xo_end = (xo_int)i + 1;
{body}
}}
"""
        self.metal_source = _preprocess_metal(self.metal_source, include_dirs)
        parallel = ""
        if context.openmp_enabled and block_size > 1:
            parallel = "#pragma omp parallel for schedule(dynamic, 1)"
        elif context.openmp_enabled:
            parallel = """
    const int64_t blocks = 16LL * omp_get_max_threads();
    int64_t chunk = (xo_stop - xo_start + blocks - 1) / blocks;
    if (chunk < 64) chunk = 64;
    #pragma omp parallel for schedule(dynamic, chunk)
"""
        cpu_source = f"""
#include "metal_real.h"
{preamble}
void xo_map_cpu(int64_t xo_start, int64_t xo_stop, {', '.join(cpu_args)}) {{
    {parallel}
    for (int64_t i = xo_start; i < xo_stop; i += {block_size}) {{
        const xo_int xo_end = i + {block_size} < xo_stop ? i + {block_size} : xo_stop;
        (void)xo_end;
        {body}
    }}
}}
#include "metal/end_math.h"
"""
        desc = Kernel(
            args=[
                Arg(Int64, name="xo_start"),
                Arg(Int64, name="xo_stop"),
                *args,
            ]
        )
        self.cpu = context.build_kernels(
            {"xo_map_cpu": desc},
            sources=[cpu_source],
            extra_include_dirs=include_dirs,
            extra_compile_args=("-fno-fast-math", "-ffp-contract=off"),
        )["xo_map_cpu"]

    def _validate(self, kwargs):
        if self.args.keys() != kwargs.keys():
            raise TypeError(f"Expected arguments {list(self.args)}")
        arrays = {}
        n = None
        for key, arg in self.args.items():
            value = kwargs[key]
            if (
                not isinstance(value, np.ndarray)
                or value.dtype != arg.atype._dtype
            ):
                raise TypeError(
                    f"{key} must be a NumPy array of dtype {arg.atype._dtype}"
                )
            a = np.asarray(value)
            if a.ndim != 1 or not a.flags.c_contiguous or not a.flags.aligned:
                raise ValueError(
                    f"{key} must be a contiguous, aligned 1D array"
                )
            if not arg.const and not a.flags.writeable:
                raise ValueError(f"{key} is read-only")
            if key in self.shared:
                if not len(a):
                    raise ValueError(f"Empty shared argument {key}")
            else:
                if n is None:
                    n = len(a)
                if len(a) != n or n > 2**32 - 1:
                    raise ValueError(
                        "Incompatible array lengths or Metal index overflow"
                    )
            for other, prev in arrays.items():
                if (
                    key in self.writes or other in self.writes
                ) and np.shares_memory(a, prev):
                    raise ValueError(f"Overlapping arrays {key} and {other}")
            arrays[key] = a
        return n, arrays

    def _reference(self, n, arrays):
        ref = {
            k: a.copy() if k in self.writes else a for k, a in arrays.items()
        }
        start = perf_counter()
        self.cpu(xo_start=0, xo_stop=n, **ref)
        return ref, perf_counter() - start

    def _check(self, ref, gpu, m):
        for k in self.writes:
            if not np.array_equal(
                ref[k][:m].view(np.uint64), gpu[k].view(np.uint64)
            ):
                raise ArithmeticError(
                    f"Metal binary64 mismatch in {self.name}.{k}"
                )

    def _auto(self, key, n, arrays):
        if self._calibration is None or self._calibration[0] != key:
            # Warm allocation and the CPU team, then measure each device alone.
            # The input must remain unchanged, including for in-place maps.
            self._program.submit(n, arrays)
            self._program.finish()
            self._reference(n, arrays)
            ref, tc = self._reference(n, arrays)
            start = perf_counter()
            gpu = self._program.submit(n, arrays)
            self._program.finish()
            result = {k: gpu[k].copy() for k in self.writes}
            tg = perf_counter() - start
            self._check(ref, result, n)
            self._calibration = (key, tc / (tc + tg))
        return self._calibration[1]

    def __call__(self, **kwargs):
        with self._lock:
            self._run(**kwargs)

    def _run(self, **kwargs):
        ctx = self.context
        ctx.last_execution = None
        n, arrays = self._validate(kwargs)
        fraction = ctx.gpu_fraction
        if n and fraction != 0 and self._program is None:
            self._program = _metal.Program(
                self.metal_source, ctx.vf64_path, ctx.fetch_vf64
            )
        key = (
            n,
            ctx.omp_num_threads,
            tuple(arrays[k].tobytes() for k in sorted(self.shared)),
        )
        if n and fraction == "auto":
            fraction = self._auto(key, n, arrays)
        m = round(n * fraction) if n else 0
        check = False
        if not m:
            if n:
                self.cpu(xo_start=0, xo_stop=n, **arrays)
        else:
            if self._verified_key != key:
                self._verified_key = key
                self._verified_splits.clear()
            check = ctx.verify is True or m not in self._verified_splits
            prefix = {
                k: a if k in self.shared else a[:m] for k, a in arrays.items()
            }
            gpu = self._program.submit(m, prefix)
            try:
                if check:
                    ref, _ = self._reference(n, arrays)
                elif m < n:
                    self.cpu(xo_start=m, xo_stop=n, **arrays)
            finally:
                self._program.finish()
            if check:
                self._check(ref, gpu, m)
                for k in self.writes:
                    arrays[k][m:] = ref[k][m:]
                self._verified_splits.add(m)
            for k in self.writes:
                arrays[k][:m] = gpu[k]
        ctx.last_execution = dict(
            backend="cpu" if not m else "metal" if m == n else "hybrid",
            kernel=self.name,
            cpu_particles=n - m,
            gpu_particles=m,
            verified=check,
        )
