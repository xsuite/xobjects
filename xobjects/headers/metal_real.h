// SPDX-License-Identifier: Apache-2.0
#ifndef XO_METAL_REAL_H
#define XO_METAL_REAL_H

#ifdef XO_CONTEXT_METAL
// Preserve the spelling until the host has expanded included headers.
// The extra macro level expands named constants before stringification.
#define XO_CONST(x) XO_STRINGIFY_REAL(x)
#define XO_STRINGIFY_REAL(x) xo_binary64_literal(#x)
typedef long xo_int;

// Use integer literals directly in shared expressions. Convert the magnitude
// in unsigned arithmetic so that LONG_MIN does not overflow. Floating-point
// literals are deliberately rejected: Metal has already rounded them to FP32.
inline ulong xo_integer_bits(ulong magnitude, bool negative) {
    uint flags = 0;
    return soft_uint_to_f64_status(magnitude, negative, soft_round_near_even, flags);
}
inline ulong xo_signed_bits(long n) {
    return xo_integer_bits(n < 0 ? 0ul - (ulong)n : (ulong)n, n < 0);
}

struct xo_real {
    ulong bits;

    xo_real() = default;
    xo_real(int n) : bits(xo_signed_bits(n)) {}
    xo_real(long n) : bits(xo_signed_bits(n)) {}
    xo_real(uint n) : bits(xo_integer_bits(n, false)) {}
    xo_real(ulong n) : bits(xo_integer_bits(n, false)) {}
    xo_real(float) = delete;
};

// Only this factory interprets its argument as a binary64 bit pattern.
inline xo_real xo_value(ulong bits) {
    xo_real x;
    x.bits = bits;
    return x;
}
static_assert(sizeof(xo_real) == 8, "Unexpected binary64 storage size");
#define XO_THREAD thread
#define XO_GLOBAL device
#define XO_ZERO xo_value(0ul)
#define XO_ONE xo_value(0x3ff0000000000000ul)
#define XO_TWO xo_value(0x4000000000000000ul)
inline xo_real operator+(xo_real a, xo_real b) { return xo_value(soft_add64(a.bits, b.bits)); }
inline xo_real operator-(xo_real a, xo_real b) { return xo_value(soft_sub64(a.bits, b.bits)); }
inline xo_real operator*(xo_real a, xo_real b) { return xo_value(soft_mul64(a.bits, b.bits)); }
inline xo_real operator/(xo_real a, xo_real b) { return xo_value(soft_div64(a.bits, b.bits)); }
inline xo_real operator-(xo_real a) { return xo_value(a.bits ^ 0x8000000000000000ul); }
inline bool operator<=(xo_real a, xo_real b) {
    uint flags = 0;
    return soft_less64_status(a.bits, b.bits, true, true, flags);
}
inline bool operator>=(xo_real a, xo_real b) { return b <= a; }
inline bool operator<(xo_real a, xo_real b) {
    uint flags = 0;
    return soft_less64_status(a.bits, b.bits, false, true, flags);
}
inline bool operator>(xo_real a, xo_real b) { return b < a; }
inline bool operator==(xo_real a, xo_real b) {
    uint flags = 0;
    return soft_equal64_status(a.bits, b.bits, false, flags);
}
inline bool operator!=(xo_real a, xo_real b) { return !(a == b); }
inline xo_real operator+(xo_real a) { return a; }

// Each thread owns its output slots. Support both local temporaries and
// in-place updates of the device arrays passed to a map.
#define XO_COMPOUND(space, op)                                          \
    inline space xo_real& operator op##=(space xo_real& a, xo_real b) {  \
        a = a op b;                                                     \
        return a;                                                       \
    }
XO_COMPOUND(thread, +)
XO_COMPOUND(thread, -)
XO_COMPOUND(thread, *)
XO_COMPOUND(thread, /)
XO_COMPOUND(device, +)
XO_COMPOUND(device, -)
XO_COMPOUND(device, *)
XO_COMPOUND(device, /)
#undef XO_COMPOUND

inline xo_real xo_from_index(ulong n) { return n; }
#else
#include <math.h>
#define XO_CONST(x) ((double)(x))
typedef double xo_real;
typedef int64_t xo_int;
#define XO_THREAD
#define XO_GLOBAL
#define XO_ZERO 0.0
#define XO_ONE 1.0
#define XO_TWO 2.0
#define xo_from_index(n) ((double)(n))
#endif

#include "metal/basic.h"
#include "metal/exponential.h"
#include "metal/trigonometric.h"
#include "metal/special.h"
#include "metal/functions.h"
#endif
