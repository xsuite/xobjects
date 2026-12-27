// SPDX-License-Identifier: Apache-2.0
#define XO_PI   xo_value(0x400921fb54442d18ul)
#define XO_PI_2 xo_value(0x3ff921fb54442d18ul)
#define XO_PI_4 xo_value(0x3fe921fb54442d18ul)
#define XO_PI_2_LO xo_value(0x3c91a62633145c07ul)

// floor(2^1280 * 2/pi), least significant 32-bit limb first.
// Even for the largest binary64 input, >250 fractional bits remain.
XO_TABLE unsigned int xo_two_over_pi[] = {
    0x9af4361du, 0xf0cfbc20u, 0xfc7b6babu, 0x56033046u, 0x1f8d5d08u,
    0x6bfb5fb1u, 0x8a5292eau, 0x3d0739f7u, 0xebe5f17bu, 0x7527bac7u,
    0x9e5fea2du, 0x4f463f66u, 0x27cb09b7u, 0x6d367ecfu, 0x5a0a6d1fu,
    0xef2f118bu, 0xde05980fu, 0x1ff897ffu, 0xbdf9283bu, 0x9c845f8bu,
    0x835339f4u, 0x3991d639u, 0xb45f7e41u, 0xe99c7026u, 0x2ebb4484u,
    0xe88235f5u, 0xb129a73eu, 0xfe1deb1cu, 0x09d1921cu, 0x06492eeau,
    0x424dd2e0u, 0xb7246e3au, 0xdebbc561u, 0xfe5163abu, 0x3c439041u,
    0xdb629599u, 0xf534ddc0u, 0xfc2757d1u, 0x4e441529u, 0xa2f9836eu,
};

typedef struct { xo_real angle; int quadrant; } xo_angle;

XO_INLINE xo_angle xo_reduce_angle(xo_real a) {
    xo_angle out = {a, 0};
    if (a <= XO_PI_4) return out;
    if (a < xo_pow2(17)) {
        xo_real k = rint(a * xo_value(0x3fe45f306dc9c883ul));
        out.angle = fma(-k, XO_PI_2_LO, fma(-k, XO_PI_2, a));
        out.quadrant = xo_small_int(k) & 3;
        return out;
    }

    // Payne-Hanek reduction. Multiply the 53-bit significand by the fixed
    // point expansion. Both 32x32 products and carries fit in 64 bits.
    xo_word m = (xo_bits(a) & 0x000ffffffffffffful) | 0x0010000000000000ul;
    unsigned int product[43] = {0};  // Includes a zero guard limb for the window.
    for (int j = 0; j < 2; ++j) {
        xo_word carry = 0;
        xo_word limb = (m >> (32*j)) & 0xfffffffful;
        for (int i = 0; i < 40; ++i) {
            xo_word v = limb * xo_two_over_pi[i] + product[i+j] + carry;
            product[i+j] = (unsigned int)v;
            carry = v >> 32;
        }
        product[40+j] = (unsigned int)carry;
    }

    // The binary point is just above bit (point-1). Read two integer
    // bits and the rounding bit together, including across limb boundaries.
    int point = 1280 + 52 - xo_exponent(a);
    int top = (point - 1) / 32;
    int width = point - 32 * top;
    xo_word window = ((xo_word)product[top+1] << 32) | product[top];
    int q = (int)((window >> (width - 1)) & 7ul);
    out.quadrant = ((q + 1) >> 1) & 3;
    // Complement before conversion to avoid cancellation near multiples of
    // pi/2. The omitted last unit is at most 2^-161 of a quarter turn.
    unsigned int invert = (q & 1) ? 0xffffffffu : 0;
    xo_real fraction = XO_ZERO;
    for (int i = top - 5; i < top; ++i) {
        fraction = (fraction + xo_from_index(product[i] ^ invert)) * xo_pow2(-32);
    }
    xo_word leading = (product[top] ^ invert) & ((1ul << width) - 1ul);
    fraction = (fraction + xo_from_index(leading)) * xo_pow2(-width);
    out.angle = ((q & 1) ? -fraction : fraction) * XO_PI_2;
    return out;
}

// Taylor tails (-1)^k/(2k+1)! and (-1)^k/(2k)! starting at k=1.
XO_TABLE xo_word xo_sin_coeff[] = {
    0xbfc5555555555555ul, 0x3f81111111111111ul, 0xbf2a01a01a01a01aul,
    0x3ec71de3a556c734ul, 0xbe5ae64567f544e4ul, 0x3de6124613a86d09ul,
    0xbd6ae7f3e733b81ful, 0x3ce952c77030ad4aul, 0xbc62f49b46814157ul,
};
XO_TABLE xo_word xo_cos_coeff[] = {
    0xbfe0000000000000ul, 0x3fa5555555555555ul, 0xbf56c16c16c16c17ul,
    0x3efa01a01a01a01aul, 0xbe927e4fb7789f5cul, 0x3e21eed8eff8d898ul,
    0xbda93974a8c07c9dul, 0x3d2ae7f3e733b81ful, 0xbca6827863b97d97ul,
    0x3c1e542ba4020225ul,
};
XO_INLINE xo_real xo_sin_kernel(xo_real x) {
    xo_real z = x * x;
    return fma(x * z, XO_POLY(z, xo_sin_coeff), x);
}
XO_INLINE xo_real xo_cos_kernel(xo_real x) {
    xo_real z = x * x;
    return fma(z, XO_POLY(z, xo_cos_coeff), XO_ONE);
}
XO_INLINE xo_real xo_math_sin(xo_real x) {
    if (!isfinite(x)) return XO_NAN;
    if (x == XO_ZERO) return x;
    xo_angle a = xo_reduce_angle(fabs(x));
    xo_real y = (a.quadrant & 1) ? xo_cos_kernel(a.angle) : xo_sin_kernel(a.angle);
    if (a.quadrant & 2) y = -y;
    return signbit(x) ? -y : y;
}
XO_INLINE xo_real xo_math_cos(xo_real x) {
    if (!isfinite(x)) return XO_NAN;
    xo_angle a = xo_reduce_angle(fabs(x));
    xo_real y = (a.quadrant & 1) ? xo_sin_kernel(a.angle) : xo_cos_kernel(a.angle);
    return a.quadrant == 1 || a.quadrant == 2 ? -y : y;
}
XO_INLINE xo_real xo_math_tan(xo_real x) {
    if (!isfinite(x)) return XO_NAN;
    if (x == XO_ZERO) return x;
    xo_angle a = xo_reduce_angle(fabs(x));
    xo_real s = xo_sin_kernel(a.angle);
    xo_real c = xo_cos_kernel(a.angle);
    xo_real y = (a.quadrant & 1) ? -c / s : s / c;
    return signbit(x) ? -y : y;
}

// atan on [0,1]. Subtract pi/4 above tan(pi/8), so |t| <= sqrt(2)-1.
// Coefficients (-1)^k/(2k+1), k=1..21.
XO_TABLE xo_word xo_atan_coeff[] = {
    0xbfd5555555555555ul, 0x3fc999999999999aul, 0xbfc2492492492492ul,
    0x3fbc71c71c71c71cul, 0xbfb745d1745d1746ul, 0x3fb3b13b13b13b14ul,
    0xbfb1111111111111ul, 0x3fae1e1e1e1e1e1eul, 0xbfaaf286bca1af28ul,
    0x3fa8618618618618ul, 0xbfa642c8590b2164ul, 0x3fa47ae147ae147bul,
    0xbfa2f684bda12f68ul, 0x3fa1a7b9611a7b96ul, 0xbfa0842108421084ul,
    0x3f9f07c1f07c1f08ul, 0xbf9d41d41d41d41dul, 0x3f9bacf914c1bad0ul,
    0xbf9a41a41a41a41aul, 0x3f98f9c18f9c18faul, 0xbf97d05f417d05f4ul,
};
XO_INLINE xo_real xo_atan_unit(xo_real x) {
    int shift = x > xo_value(0x3fda827999fcef32ul);
    xo_real t = shift ? (x - XO_ONE) / (x + XO_ONE) : x;
    xo_real z = t * t;
    xo_real y = fma(t * z, XO_POLY(z, xo_atan_coeff), t);
    return shift ? XO_PI_4 + (y + XO_HALF * XO_PI_2_LO) : y;
}
XO_INLINE xo_real xo_math_atan2(xo_real y, xo_real x) {
    if (isnan(y) || isnan(x)) return XO_NAN;
    if (y == XO_ZERO) return copysign(signbit(x) ? XO_PI : XO_ZERO, y);
    if (x == XO_ZERO || (isinf(y) && !isinf(x))) return copysign(XO_PI_2, y);
    xo_real a = fabs(y), b = fabs(x);
    xo_real angle;
    if (a == b) angle = XO_PI_4;
    else if (a < b) angle = xo_atan_unit(a / b);
    else angle = XO_PI_2 - (xo_atan_unit(b / a) - XO_PI_2_LO);
    if (signbit(x)) angle = XO_PI - (angle - XO_TWO * XO_PI_2_LO);
    return copysign(angle, y);
}
XO_INLINE xo_real xo_math_atan(xo_real x) {
    return xo_math_atan2(x, XO_ONE);
}
XO_INLINE xo_real xo_math_asin(xo_real x) {
    if (fabs(x) > XO_ONE) return XO_NAN;
    return xo_math_atan2(x, sqrt(fma(-x, x, XO_ONE)));
}
XO_INLINE xo_real xo_math_acos(xo_real x) {
    if (fabs(x) > XO_ONE) return XO_NAN;
    return xo_math_atan2(sqrt(fma(-x, x, XO_ONE)), x);
}
