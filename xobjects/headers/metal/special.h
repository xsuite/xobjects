// SPDX-License-Identifier: Apache-2.0
XO_INLINE xo_real xo_math_hypot(xo_real x, xo_real y) {
    if (isinf(x) || isinf(y)) return XO_INF;
    if (isnan(x) || isnan(y)) return XO_NAN;
    xo_real a = fabs(x), b = fabs(y);
    if (a < b) {
        xo_real tmp = a;
        a = b;
        b = tmp;
    }
    if (a == XO_ZERO) return XO_ZERO;
    int k = xo_exponent(a);
    a = xo_scale(a, -k);
    b = xo_scale(b, -k);
    return xo_scale(sqrt(fma(a, a, b * b)), k);
}

// Delay overflow of exp(a)/2 until the hyperbolic result itself overflows.
XO_INLINE xo_real xo_half_exp(xo_real a) {
    xo_real t = xo_math_exp(XO_HALF * a);
    return (XO_HALF * t) * t;
}
XO_INLINE xo_real xo_math_sinh(xo_real x) {
    xo_real a = fabs(x);
    if (a < xo_pow2(-27)) return x;
    if (a > xo_pow2(5)) return copysign(xo_half_exp(a), x);
    xo_real t = xo_math_expm1(a);
    return copysign(XO_HALF * (t + t / (XO_ONE + t)), x);
}
XO_INLINE xo_real xo_math_cosh(xo_real x) {
    xo_real a = fabs(x);
    if (a > xo_pow2(5)) return xo_half_exp(a);
    xo_real t = xo_math_exp(a);
    return XO_HALF * (t + XO_ONE / t);
}
XO_INLINE xo_real xo_math_tanh(xo_real x) {
    xo_real a = fabs(x);
    if (a > xo_pow2(5)) return copysign(XO_ONE, x);
    xo_real t = xo_math_expm1(XO_TWO * a);
    return copysign(t / (t + XO_TWO), x);
}
XO_INLINE xo_real xo_math_asinh(xo_real x) {
    xo_real a = fabs(x);
    if (a > xo_pow2(28)) return copysign(xo_math_log(a) + XO_LN2, x);
    xo_real t = a * a;
    return copysign(xo_math_log1p(a + t / (XO_ONE + sqrt(XO_ONE + t))), x);
}
XO_INLINE xo_real xo_math_acosh(xo_real x) {
    if (x < XO_ONE) return XO_NAN;
    if (x > xo_pow2(28)) return xo_math_log(x) + XO_LN2;
    return xo_math_log1p((x - XO_ONE) + sqrt(fma(x, x, -XO_ONE)));
}
XO_INLINE xo_real xo_math_atanh(xo_real x) {
    xo_real a = fabs(x);
    if (a > XO_ONE) return XO_NAN;
    if (a == XO_ONE) return copysign(XO_INF, x);
    return copysign(XO_HALF * xo_math_log1p(XO_TWO * a / (XO_ONE - a)), x);
}

// Near zero evaluate exp(x^2) erf(x) as a positive series, starting
// with 2x/sqrt(pi) and ratio 2x^2/(2k+1). The tail is negligible at k=28.
XO_INLINE xo_real xo_erf_small(xo_real a) {
    xo_real z = a * a;
    xo_real p = XO_ONE;
    for (int k = 28; k > 0; --k) {
        p = fma(p, (XO_TWO * z) / xo_from_index(2*k + 1), XO_ONE);
    }
    return (a * xo_value(0x3ff20dd750429b6dul)) * (p * xo_math_exp(-z));
}

// Taylor coefficients of erfc(1+t) through degree 26. From f'' + 2x f' = 0,
// (n+2)(n+1)c[n+2] = -2((n+1)c[n+1] + n c[n]).
XO_TABLE xo_word xo_erfc_coeff[] = {
    0x3fc4226162fbddd5ul, 0xbfda911f096fbc26ul, 0x3fda911f096fbc26ul,
    0xbfc1b614b0f52819ul, 0xbfb1b614b0f52819ul, 0x3fb1b614b0f52819ul,
    0xbf72e45a565ad570ul, 0xbf8f096fd702f0eful, 0x3f7391146bb981a2ul,
    0x3f5ee30d995fae39ul, 0xbf54176c4374eb1eul, 0xbf166b6afbde3cc2ul,
    0x3f2a38bca0efc115ul, 0xbef3a035a7960672ul, 0xbef8dbd3052dd336ul,
    0x3ed6fa38387ffecful, 0x3ec17503b2712bd4ul, 0xbeac7d4267b540c0ul,
    0xbe808c1e370a1521ul, 0x3e7a244d23aeb8b2ul, 0x3e20ace36243eb08ul,
    0xbe43519775284f8cul, 0x3e06532f5af13e04ul, 0x3e07b715f9e1d28bul,
    0xbdde0bdb399fb032ul, 0xbdc848806a27d502ul, 0x3da938e1bccc44cful,
};
// The complementary tail must be computed directly. Evaluate the Laplace
// continued fraction for exp(x^2) erfc(x), using backward recurrence.
XO_INLINE xo_real xo_erfc_tail(xo_real a) {
    if (a >= xo_pow2(5)) return XO_ZERO;
    xo_real d = a;
    int depth = a < XO_TWO ? 112 : (a < xo_pow2(2) ? 64 : 24);
    for (int k = depth; k > 0; --k) {
        d = a + (XO_HALF * xo_from_index(k)) / d;
    }
    xo_real z = a * a;
    xo_real e = xo_exp_split(-z, fma(-a, a, z));
    return e * (xo_value(0x3fe20dd750429b6dul) / d);
}
XO_INLINE xo_real xo_math_erf(xo_real x) {
    xo_real a = fabs(x);
    xo_real y = a < XO_ONE + XO_HALF ? xo_erf_small(a) : XO_ONE - xo_erfc_tail(a);
    return copysign(y, x);
}
XO_INLINE xo_real xo_math_erfc(xo_real x) {
    xo_real a = fabs(x);
    if (a <= XO_HALF) return XO_ONE - copysign(xo_erf_small(a), x);
    xo_real y = a < XO_ONE + XO_HALF
        ? XO_POLY(a - XO_ONE, xo_erfc_coeff) : xo_erfc_tail(a);
    return signbit(x) ? XO_TWO - y : y;
}
