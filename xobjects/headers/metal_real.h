// SPDX-License-Identifier: Apache-2.0
#ifndef XO_METAL_REAL_H
#define XO_METAL_REAL_H

// Keep the buffer ABI identical to Float64. An aggregate prevents integer
// arithmetic on the representation and accidental conversion from float.
#ifdef XO_CONTEXT_METAL
typedef long xo_int;
struct xo_real { ulong bits; };
static_assert(sizeof(xo_real) == 8, "Unexpected binary64 storage size");
#define XO_THREAD thread
#define XO_GLOBAL device
#define XO_ZERO (xo_real{0ul})
#define XO_ONE (xo_real{0x3ff0000000000000ul})
#define XO_TWO (xo_real{0x4000000000000000ul})
inline xo_real operator+(xo_real a, xo_real b) { return {soft_add64(a.bits, b.bits)}; }
inline xo_real operator-(xo_real a, xo_real b) { return {soft_sub64(a.bits, b.bits)}; }
inline xo_real operator*(xo_real a, xo_real b) { return {soft_mul64(a.bits, b.bits)}; }
inline xo_real operator/(xo_real a, xo_real b) { return {soft_div64(a.bits, b.bits)}; }
inline xo_real operator-(xo_real a) { return {a.bits ^ 0x8000000000000000ul}; }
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

inline xo_real xo_from_index(ulong n) {
    uint flags = 0;
    return {soft_uint_to_f64_status(n, false, soft_round_near_even, flags)};
}
#else
#include <math.h>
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
