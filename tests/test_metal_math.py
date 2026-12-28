# SPDX-License-Identifier: Apache-2.0
"""Exercise the same map on CPU and, when available, on native Metal."""

import math
import os

import numpy as np
import pytest

import xobjects as xo


def _evaluate(x, y, expressions, setup=""):
    path = os.environ.get("XOBJECTS_VF64_PATH")
    ctx = xo.ContextMetal(
        omp_num_threads=0, gpu_fraction=1 if path else 0, vf64_path=path
    )
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.broadcast_to(y, x.shape).astype(np.float64, copy=True)
    outputs = {f"out{j}": np.empty_like(x) for j in range(len(expressions))}
    arrays = dict(xs=x, ys=y, **outputs)
    body = ["xo_real x = xs[i], y = ys[i];", setup]
    for name, expr in zip(outputs, expressions):
        body.append(f"{name}[i] = {expr};")
    kernel = ctx.add_metal_kernel(
        "math_test",
        args=[
            xo.Arg(xo.Float64, name=k, pointer=True, const=k not in outputs)
            for k in arrays
        ],
        body="\n".join(body),
    )
    kernel(**arrays)
    if path:
        assert ctx.last_execution["verified"]
    return list(outputs.values())


def test_operators_and_classification():
    x = np.array([-np.inf, -1.0, -0.0, 0.0, 1.0, np.inf, np.nan])
    y = np.array([np.inf, -2.0, 0.0, -0.0, 0.5, 1.0, 2.0])
    predicates = {
        "x < y": x < y,
        "x <= y": x <= y,
        "x == y": x == y,
        "x != y": x != y,
        "x >= y": x >= y,
        "x > y": x > y,
        "isfinite(x)": np.isfinite(x),
        "isnan(x)": np.isnan(x),
        "isinf(x)": np.isinf(x),
        "signbit(x)": np.signbit(x),
    }
    out = _evaluate(x, y, [f"{p} ? XO_ONE : XO_ZERO" for p in predicates])
    for result, expected in zip(out, predicates.values()):
        np.testing.assert_array_equal(result, expected)

    lo, hi = _evaluate(x, y, ["fmin(x, y)", "fmax(x, y)"])
    assert np.signbit(lo[2:4]).all() and not np.signbit(hi[2:4]).any()
    assert lo[-1] == hi[-1] == 2

    (z,) = _evaluate(
        [1.0, -2.0],
        3.0,
        ["+x"],
        "x += y; x *= XO_TWO; x -= XO_ONE; x /= XO_TWO;",
    )
    np.testing.assert_array_equal(z, [3.5, 0.5])


def test_integer_operands():
    x = np.array([-4.0, -2.0, 2.0, 4.0])
    cases = {
        "1 / x": 1 / x,
        "x / 2": x / 2,
        "1 + x": 1 + x,
        "x - 1": x - 1,
        "2 * x": 2 * x,
        "x < 0 ? -1 : 1": np.sign(x),
        "z": x * 3 - 1,
        "fma(x, 2, -1)": x * 2 - 1,
        "9007199254740995ul": np.full_like(x, 2**53 + 4),
        "(-9223372036854775807l - 1l)": np.full_like(x, -(2**63)),
        "18446744073709551615ul": np.full_like(x, float(2**64)),
    }
    out = _evaluate(x, 0.0, cases, "xo_real z = 0; z += x; z *= 3; z -= 1;")
    for result, (expr, expected) in zip(out, cases.items()):
        np.testing.assert_array_equal(
            result.view("u8"), expected.view("u8"), err_msg=expr
        )


def test_basic_math():
    x = np.array([-5.5, -3.0, -2.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 5.5])
    y = np.full_like(x, 2.0)
    cases = {
        "sqrt(fabs(x))": np.sqrt(abs(x)),
        "fma(x, y, XO_ONE)": x * y + 1,
        "copysign(y, x)": np.copysign(y, x),
        "floor(x)": np.floor(x),
        "ceil(x)": np.ceil(x),
        "trunc(x)": np.trunc(x),
        "rint(x)": np.rint(x),
        "nearbyint(x)": np.rint(x),
        "round(x)": np.copysign(np.floor(abs(x) + 0.5), x),
        "fmod(x, y)": np.fmod(x, y),
        "remainder(x, y)": np.array([math.remainder(t, 2.0) for t in x]),
        "ldexp(x, -3)": np.ldexp(x, -3),
        "scalbn(x, 4)": np.ldexp(x, 4),
    }
    for result, (expr, expected) in zip(_evaluate(x, y, cases), cases.items()):
        np.testing.assert_array_equal(
            result.view("u8"), expected.view("u8"), err_msg=expr
        )


@pytest.mark.parametrize(
    "names, points",
    [
        (
            "sin cos tan atan",
            [
                -0.0,
                0.0,
                1e-310,
                -0.5,
                math.pi / 2,
                math.pi,
                np.nextafter(2.0**17, 0.0),
                2.0**17,
                2.0**18,
                2.0**19,
                2.0**20,
                -1e100,
                1e306,
                np.finfo(float).max,
            ],
        ),
        ("asin acos atanh", [-0.9999999999999999, -0.0, 0.125, 0.9]),
        (
            "exp expm1 sinh cosh tanh asinh",
            [-710.0, -2.0, -0.0, 1e-30, 0.36, 20.0, 709.0],
        ),
        ("log log2 log10 log1p", [5e-324, 1e-308, 0.1, 1.0, 1.1, 1e300]),
        ("acosh", [1.0, 1.00000000001, 2.0, 1e300]),
        (
            "erf erfc",
            [-2.0, -0.0, 0.5, 0.9932863502975147, 1.49, 1.5, 2.0, 8.0, 26.8],
        ),
    ],
)
def test_unary_math(names, points):
    # The CPU/GPU check inside the context is bitwise. This separate check
    # against the platform libm allows for differences in final rounding.
    functions = names.split()
    out = _evaluate(points, 0.0, [f"{name}(x)" for name in functions])
    for name, result in zip(functions, out):
        expected = np.array([getattr(math, name)(x) for x in points])
        np.testing.assert_array_max_ulp(result, expected, maxulp=6)
        zeros = expected == 0
        np.testing.assert_array_equal(
            np.signbit(result[zeros]), np.signbit(expected[zeros])
        )


def test_power_and_quadrants():
    x = np.array([-2.0, -0.0, 0.0, 1.0, 0.7113855912298107, 1e300, 1e-300])
    y = np.array([3.0, -3.0, -0.0, 0.5, -1982.3195203654468, 0.5, 1e-300])
    power, angle, radius = _evaluate(
        x, y, ["pow(x, y)", "atan2(y, x)", "hypot(x, y)"]
    )
    with np.errstate(divide="ignore"):
        np.testing.assert_array_max_ulp(power, np.power(x, y), maxulp=4)
    np.testing.assert_array_max_ulp(angle, np.arctan2(y, x), maxulp=4)
    np.testing.assert_array_max_ulp(radius, np.hypot(x, y), maxulp=2)
    assert np.signbit(power[1]) and np.signbit(angle[2])

    exps = np.array([-1075.0, -1074.0, -0.5, 0.0, 0.5, 1023.0])
    (out,) = _evaluate(exps, 0.0, ["exp2(x)"])
    np.testing.assert_array_max_ulp(out, np.exp2(exps), maxulp=2)


def test_domains_and_limits():
    x = [-np.inf, -1.0, -0.0, 0.0, 1.0, np.inf, np.nan]
    cases = {
        "isnan(log(x))": [1, 1, 0, 0, 0, 0, 1],
        "isnan(sin(x))": [1, 0, 0, 0, 0, 1, 1],
        "isnan(pow(x, y))": [0, 1, 0, 0, 0, 0, 1],
        "isinf(atanh(x))": [0, 1, 0, 0, 1, 0, 0],
        "isinf(log1p(x))": [0, 1, 0, 0, 0, 1, 0],
    }
    out = _evaluate(x, 0.5, [f"{p} ? XO_ONE : XO_ZERO" for p in cases])
    for result, expected in zip(out, cases.values()):
        np.testing.assert_array_equal(result, expected)


def test_binary64_constants():
    # Compare against binary64 values, including the sign of negative zero.
    cases = {
        "XO_CONST(0.1)": 0.1,
        "XO_CONST(- 2.5e-6)": -2.5e-6,
        "XO_CONST(.125)": 0.125,
        "XO_CONST(1E+4)": 1e4,
        "XO_CONST(-0.0)": -0.0,
        "XO_CONST(5e-324)": 5e-324,
        "XO_CONST(1.0000000000000002)": 1.0000000000000002,
        "XO_CONST(1) / 2": 0.5,
    }
    out = _evaluate([1.0], 0.0, cases)
    for result, expected in zip(out, cases.values()):
        assert result.view("u8")[0] == np.float64(expected).view("u8")


@pytest.mark.parametrize("token", ["0.1f", "1 + 2", "x", "010", "1e500"])
def test_invalid_binary64_constant(token):
    with pytest.raises(ValueError, match="XO_CONST"):
        _evaluate([1.0], 0.0, [f"XO_CONST({token})"])
