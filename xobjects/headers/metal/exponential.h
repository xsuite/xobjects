// SPDX-License-Identifier: Apache-2.0
// Range reduction and polynomial evaluation are shared by the CPU and GPU.
#define XO_LN2    xo_value(0x3fe62e42fefa39eful)
#define XO_LN2_LO xo_value(0x3c7abc9e3b39803ful)
#define XO_LOG2E  xo_value(0x3ff71547652b82feul)

// Coefficients 1/k! for k = 2,...,15. |r| <= log(2)/2.
XO_TABLE xo_word xo_exp_coeff[] = {
    0x3fe0000000000000ul, 0x3fc5555555555555ul, 0x3fa5555555555555ul,
    0x3f81111111111111ul, 0x3f56c16c16c16c17ul, 0x3f2a01a01a01a01aul,
    0x3efa01a01a01a01aul, 0x3ec71de3a556c734ul, 0x3e927e4fb7789f5cul,
    0x3e5ae64567f544e4ul, 0x3e21eed8eff8d898ul, 0x3de6124613a86d09ul,
    0x3da93974a8c07c9dul, 0x3d6ae7f3e733b81ful,
};
XO_INLINE xo_real xo_reduced_expm1(xo_real r) {
    return fma(r * r, XO_POLY(r, xo_exp_coeff), r);
}

// Evaluate exp(x + tail), retaining the product residual for pow and erfc.
XO_INLINE xo_real xo_exp_split(xo_real x, xo_real tail) {
    if (isnan(x)) return x;
    if (x > xo_pow2(10)) return XO_INF;
    if (x < -xo_pow2(10)) return XO_ZERO;
    xo_real k = rint(x * XO_LOG2E);
    xo_real r = fma(-k, XO_LN2, x);
    r = fma(-k, XO_LN2_LO, r) + tail;
    return xo_scale(XO_ONE + xo_reduced_expm1(r), xo_small_int(k));
}
XO_INLINE xo_real xo_math_exp(xo_real x) {
    return xo_exp_split(x, XO_ZERO);
}
XO_INLINE xo_real xo_math_expm1(xo_real x) {
    if (x == XO_ZERO) return x;
    if (fabs(x) <= XO_HALF * XO_LN2) return xo_reduced_expm1(x);
    // For |k|=1 combine the scale and subtraction before rounding.
    if (fabs(x) <= XO_LN2 + XO_HALF * XO_LN2) {
        xo_real r = (fabs(x) - XO_LN2) - XO_LN2_LO;
        if (x > XO_ZERO) return XO_ONE + XO_TWO * xo_reduced_expm1(r);
        return XO_HALF * (xo_reduced_expm1(-r) - XO_ONE);
    }
    return xo_math_exp(x) - XO_ONE;
}
XO_INLINE xo_real xo_math_exp2(xo_real x) {
    if (isnan(x)) return x;
    if (x >= xo_pow2(10)) return XO_INF;
    if (x < -xo_pow2(11)) return XO_ZERO;
    xo_real k = rint(x);
    return xo_scale(xo_math_exp((x - k) * XO_LN2), xo_small_int(k));
}

// log(m) = 2 atanh((m-1)/(m+1)). With 1/sqrt(2) <= m <= sqrt(2)
// the argument has magnitude below 0.172. Coefficients 1/(2k+1), k=2..12.
XO_TABLE xo_word xo_log_coeff[] = {
    0x3fc999999999999aul, 0x3fc2492492492492ul,
    0x3fbc71c71c71c71cul, 0x3fb745d1745d1746ul, 0x3fb3b13b13b13b14ul,
    0x3fb1111111111111ul, 0x3fae1e1e1e1e1e1eul, 0x3faaf286bca1af28ul,
    0x3fa8618618618618ul, 0x3fa642c8590b2164ul, 0x3fa47ae147ae147bul,
};
typedef struct { xo_real hi, lo; } xo_log_pair;

XO_INLINE xo_log_pair xo_log_positive(xo_real x) {
    int k = xo_exponent(x);
    xo_real m = xo_scale(x, -k);
    if (m > xo_value(0x3ff6a09e667f3bcdul)) {
        m *= XO_HALF;
        ++k;
    }
    xo_real num = m - XO_ONE;
    xo_real den = m + XO_ONE;
    xo_real t = num / den;
    // Recover the rounding of the sum and the division before multiplying
    // by a potentially large exponent in pow.
    xo_real den_lo = (XO_TWO - den) + num;
    xo_real t_lo = fma(-t, den_lo, fma(-t, den, num)) / den;
    xo_real u = t * t;
    // Keep the cubic term separate. Rounding it into the rest of the
    // series would lose significant bits in pow(x, y) when x is near 1.
    xo_real v = t * u;
    xo_real v_lo = fma(t, u, -v) + t * fma(t, t, -u);
    xo_real third = xo_value(0x3fd5555555555555ul);
    xo_real cubic = v * third;
    xo_real err = fma(-(XO_TWO + XO_ONE), cubic, v) + v_lo;
    xo_real rem = fma(v * u, XO_POLY(u, xo_log_coeff), err * third);
    rem += t_lo / (XO_ONE - u);
    xo_real n = xo_integer(k);
    xo_real base = n * XO_LN2;
    xo_real lead = base + XO_TWO * t;
    xo_real tail = (base - lead) + XO_TWO * t;
    xo_real high = lead + XO_TWO * cubic;
    tail += (lead - high) + XO_TWO * cubic;
    tail += fma(n, XO_LN2, -base) + n * XO_LN2_LO + XO_TWO * rem;
    xo_real sum = high + tail;
    xo_log_pair result = {sum, (high - sum) + tail};
    return result;
}

XO_INLINE xo_real xo_math_log(xo_real x) {
    if (x == XO_ZERO) return -XO_INF;
    if (x < XO_ZERO) return XO_NAN;
    if (!isfinite(x)) return x;
    return xo_log_positive(x).hi;
}
XO_INLINE xo_real xo_math_log1p(xo_real x) {
    if (x == XO_ZERO || !isfinite(x) || x <= -XO_ONE) {
        return x == XO_ZERO ? x : xo_math_log(XO_ONE + x);
    }
    xo_real u = XO_ONE + x;
    xo_real correction = fabs(x) < XO_ONE ? x - (u - XO_ONE) : XO_ONE - (u - x);
    return xo_math_log(u) + correction / u;
}
XO_INLINE xo_real xo_math_log2(xo_real x) {
    if (!(x > XO_ZERO) || !isfinite(x)) return xo_math_log(x);
    xo_log_pair v = xo_log_positive(x);
    return fma(v.hi, XO_LOG2E, v.lo * XO_LOG2E + v.hi * xo_value(0x3c7777d0ffda0d24ul));
}
XO_INLINE xo_real xo_math_log10(xo_real x) {
    return xo_math_log(x) * xo_value(0x3fdbcb7b1526e50eul);
}

XO_INLINE xo_real xo_math_pow(xo_real x, xo_real y) {
    if (y == XO_ZERO || x == XO_ONE) return XO_ONE;
    if (isnan(x) || isnan(y)) return XO_NAN;
    xo_real a = fabs(x);
    if (isinf(y)) {
        if (a == XO_ONE) return XO_ONE;
        return (a > XO_ONE) == (y > XO_ZERO) ? XO_INF : XO_ZERO;
    }
    int odd = signbit(x) && fabs(remainder(y, XO_TWO)) == XO_ONE;
    if (a == XO_ZERO || isinf(a)) {
        xo_real z = y > XO_ZERO ? a : XO_ONE / a;
        return odd ? -z : z;
    }
    if (x < XO_ZERO && trunc(y) != y) return XO_NAN;
    if (y == XO_ONE) return x;
    if (y == -XO_ONE) return XO_ONE / x;
    if (y == XO_TWO) return x * x;
    if (y == XO_HALF) return sqrt(x);
    xo_log_pair l = xo_log_positive(a);
    xo_real p = l.hi * y;
    xo_real tail = isfinite(p) ? fma(l.hi, y, -p) + l.lo * y : XO_ZERO;
    xo_real z = xo_exp_split(p, tail);
    return odd ? -z : z;
}
