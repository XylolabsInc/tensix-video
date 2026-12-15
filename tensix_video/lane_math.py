# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from .sfpu import clipped, literal, rounded, source


def choose(mask, yes, no):
    return no + ((yes-no) & mask)


def negative(value):
    return value >> 31


def absolute(value):
    return choose(negative(value), -value, value)


def ok(value):
    return literal(-1) - negative(value)


def dc_program(n):
    total = sum((source(i) + source(32+i) for i in range(n)), literal(0))
    return [rounded(total, n.bit_length())]


def directional_program():
    a, b, c = map(source, range(3))
    return [rounded(a + (b << 1) + c, 2)]


def vp9_filter():
    v = [source(i) for i in range(16)]
    interior, limit, threshold, width = map(source, range(16,20))
    edge = absolute(v[7]-v[8])*2 + (absolute(v[6]-v[9]) >> 1)
    passed = ok(limit-edge)
    flat = literal(-1)
    for i in range(1,4):
        for a,b,c in ((7-i,8-i,7),(8+i,7+i,8)):
            passed = passed & ok(interior-absolute(v[a]-v[b]))
            flat = flat & ok(1-absolute(v[a]-v[c]))
    use8 = passed & flat & ok(width-8)
    use16 = use8 & ok(width-16)
    for i in range(4,8):
        use16 = use16 & ok(1-absolute(v[7-i]-v[7])) & ok(1-absolute(v[8+i]-v[8]))
    quiet = ok(threshold-absolute(v[6]-v[7])) & ok(threshold-absolute(v[9]-v[8]))
    d = clipped(choose(quiet, literal(0), clipped(v[6]-v[9],-128,127)) + 3*(v[8]-v[7]), -128,127)
    a, b = clipped(d+4,-128,127) >> 3, clipped(d+3,-128,127) >> 3
    narrow = list(v)
    for pos, val in ((6,v[6]+(rounded(a,1)&quiet)),(7,v[7]+b),(8,v[8]-a),(9,v[9]-(rounded(a,1)&quiet))):
        narrow[pos] = choose(passed, clipped(val,0,255), v[pos])
    for n, mask in ((8,use8),(16,use16)):
        r=n//2-1
        for i in range(-r,r):
            total=v[i+8]
            for j in range(i-r,i+r+1):
                total += v[8+min(r,max(-r-1,j))]
            narrow[i+8]=choose(mask,rounded(total,n.bit_length()-1),narrow[i+8])
    return narrow
