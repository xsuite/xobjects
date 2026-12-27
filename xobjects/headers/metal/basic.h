// SPDX-License-Identifier: Apache-2.0
// Internal to metal_real.h. All floating-point bit patterns are binary64.
#ifdef XO_CONTEXT_METAL
#define XO_INLINE inline
typedef ulong xo_word;
inline xo_word xo_bits(xo_real x) { return x.bits; }
inline xo_real xo_value(xo_word bits) { return {bits}; }

inline xo_real sqrt(xo_real x) { return {soft_sqrt64(x.bits)}; }
inline xo_real fma(xo_real x, xo_real y, xo_real z) {
    return {soft_fma64(x.bits, y.bits, z.bits)};
}
inline xo_real fabs(xo_real x) { return {x.bits & 0x7ffffffffffffffful}; }
inline bool signbit(xo_real x) { return (x.bits >> 63) != 0; }
inline bool isnan(xo_real x) { return soft_is_nan(x.bits); }
inline bool isinf(xo_real x) { return soft_is_inf(x.bits); }
inline bool isfinite(xo_real x) { return (x.bits << 1) < 0xffe0000000000000ul; }
inline xo_real copysign(xo_real x, xo_real y) {
    return signbit(y) ? -fabs(x) : fabs(x);
}
inline xo_real xo_round(xo_real x, uint mode) {
    uint flags = 0;
    return {soft_round_to_int64_status(x.bits, mode, false, flags)};
}
inline xo_real floor(xo_real x) { return xo_round(x, soft_round_min); }
inline xo_real ceil(xo_real x) { return xo_round(x, soft_round_max); }
inline xo_real trunc(xo_real x) { return xo_round(x, soft_round_min_mag); }
inline xo_real round(xo_real x) { return xo_round(x, soft_round_near_max_mag); }
inline xo_real rint(xo_real x) { return xo_round(x, soft_round_near_even); }
inline xo_real nearbyint(xo_real x) { return rint(x); }

inline xo_real remainder(xo_real x, xo_real y) {
    uint flags = 0;
    return {soft_remainder64_status(x.bits, y.bits, flags)};
}
inline xo_real fmod(xo_real x, xo_real y) {
    // IEEE remainder rounds the quotient to nearest. Undo the extra unit
    // when the remainder has crossed zero. Preserve the sign of exact zero.
    xo_real r = remainder(x, y);
    if (isnan(r) || r == XO_ZERO || signbit(r) == signbit(x)) return r;
    return r + copysign(y, x);
}
#else
#include <string.h>
#define XO_INLINE static inline
typedef uint64_t xo_word;
XO_INLINE xo_word xo_bits(xo_real x) {
    xo_word bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}
XO_INLINE xo_real xo_value(xo_word bits) {
    xo_real x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}
#endif

#define XO_HALF xo_value(0x3fe0000000000000ul)
#define XO_INF  xo_value(0x7ff0000000000000ul)
#define XO_NAN  xo_value(0x7ff8000000000000ul)

// Resolve ties consistently for signed zero on both halves of a map.
XO_INLINE xo_real xo_math_fmin(xo_real x, xo_real y) {
    if (isnan(x)) return y;
    if (isnan(y)) return x;
    return x < y || (x == y && signbit(x)) ? x : y;
}
XO_INLINE xo_real xo_math_fmax(xo_real x, xo_real y) {
    if (isnan(x)) return y;
    if (isnan(y)) return x;
    return x > y || (x == y && !signbit(x)) ? x : y;
}

// Construct 2^k for -1022 <= k <= 1023.
XO_INLINE xo_real xo_pow2(int k) {
    return xo_value((xo_word)(k + 1023) << 52);
}

// Keep the first multiplication exact when the final result is subnormal.
XO_INLINE xo_real xo_scale(xo_real x, int k) {
    if (!isfinite(x) || x == XO_ZERO) return x;
    if (k > 2097) return copysign(XO_INF, x);
    if (k < -2098) return copysign(XO_ZERO, x);
    while (k > 1023) {
        x *= xo_pow2(1023);
        k -= 1023;
    }
    while (k < -1022) {
        x *= xo_pow2(-969);
        k += 969;
    }
    return x * xo_pow2(k);
}
#ifdef XO_CONTEXT_METAL
inline xo_real ldexp(xo_real x, int k) { return xo_scale(x, k); }
inline xo_real scalbn(xo_real x, int k) { return xo_scale(x, k); }
#endif

// Exponent of a positive finite nonzero number, including subnormals.
XO_INLINE int xo_exponent(xo_real x) {
    int k = (int)(xo_bits(x) >> 52);
    if (k != 0) return k - 1023;
    return (int)(xo_bits(x * xo_pow2(54)) >> 52) - 1077;
}

// Only for finite integral values strictly inside the signed 32-bit range.
XO_INLINE int xo_small_int(xo_real x) {
#ifdef XO_CONTEXT_METAL
    uint flags = 0;
    return (int)soft_f64_to_int_status(x.bits, soft_round_min_mag, false, true, 32, flags);
#else
    return (int)x;
#endif
}
XO_INLINE xo_real xo_integer(int k) {
    return k < 0 ? -xo_from_index(-k) : xo_from_index(k);
}

// Store coefficients in constant memory on Metal. Order is low to high.
#ifdef XO_CONTEXT_METAL
#define XO_TABLE constant
#else
#define XO_TABLE const
#endif
XO_INLINE xo_real xo_poly(xo_real x, XO_TABLE xo_word* c, int n) {
    xo_real y = xo_value(c[n - 1]);
    for (int i = n - 2; i >= 0; --i) y = fma(x, y, xo_value(c[i]));
    return y;
}
#define XO_POLY(x, c) xo_poly((x), (c), (int)(sizeof(c) / sizeof((c)[0])))
