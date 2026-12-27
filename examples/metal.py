# copyright ################################# #
# This file is part of the Xobjects Package.  #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

# SPDX-License-Identifier: Apache-2.0
"""Try a binary64 map. Run without options for a CPU-only smoke test."""

import argparse

import numpy as np
import xobjects as xo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fetch", action="store_true")
    source.add_argument("--vf64")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--particles", type=int, default=100003)
    parser.add_argument("--fraction", default="auto")
    args = parser.parse_args()
    fraction = args.fraction
    if fraction != "auto":
        fraction = float(fraction)
    elif not args.fetch and not args.vf64:
        fraction = 0

    ctx = xo.ContextMetal(
        omp_num_threads=args.threads,
        gpu_fraction=fraction,
        vf64_path=args.vf64,
        fetch_vf64=args.fetch,
    )
    ctx.add_metal_kernel(
        "drift_x",
        args=[
            xo.Arg(xo.Float64, name="x", pointer=True),
            xo.Arg(xo.Float64, name="px", pointer=True, const=True),
            xo.Arg(xo.Float64, name="rpp", pointer=True, const=True),
            xo.Arg(xo.Float64, name="length", pointer=True, const=True),
        ],
        shared=("length",),
        body="""
            const xo_real xp = XO_MUL(px[i], rpp[i]);
            x[i] = XO_ADD(x[i], XO_MUL(xp, length[0]));
        """,
    )
    rng = np.random.default_rng(42)
    x, px, delta = rng.normal(0.0, 0.001, size=(3, args.particles))
    rpp = 1.0 / (1.0 + delta)
    length = np.array([0.87])
    expected = x + (px * rpp) * length[0]
    ctx.kernels.drift_x(x=x, px=px, rpp=rpp, length=length)
    np.testing.assert_array_equal(x.view("u8"), expected.view("u8"))
    print("Bitwise OK", ctx.last_execution)


if __name__ == "__main__":
    main()
