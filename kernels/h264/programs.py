# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Fixed integer transforms, prediction and deblocking for progressive H.264."""

from tensix_video.lane_math import absolute, choose, dc_program, directional_program, negative, ok
from tensix_video.sfpu import clipped, image, rounded, source


def inverse4(values):
    a, b, c, d = values
    s, t = a+c, a-c
    u, v = (b >> 1)-d, b+(d >> 1)
    return [s+v, t+u, t-u, s-v]


def packed4():
    rows = [inverse4([source(4*y+x) for x in range(4)]) for y in range(4)]
    cols = [inverse4([rows[y][x] for y in range(4)]) for x in range(4)]
    return [rounded(cols[x][y], 6) for y in range(4) for x in range(4)]


def inverse8():
    a, b, c, d, e, f, g, h = map(source, range(8))
    even0, even2, even4, even6 = a+e, a-e, (c >> 1)-g, c+(g >> 1)
    odd1, odd3 = f-d-h-(h >> 1), b+h-d-(d >> 1)
    odd5, odd7 = h-b+f+(f >> 1), d+f+b+(b >> 1)
    l = [even0+even6, even2+even4, even2-even4, even0-even6]
    r = [odd7-(odd1 >> 2), (odd3 >> 2)-odd5, odd3+(odd5 >> 2), odd1+(odd7 >> 2)]
    return [a+b for a, b in zip(l, r)] + [a-b for a, b in reversed(list(zip(l, r)))]


def hadamard(line):
    if len(line) == 2:
        a, b = line
        return [a+b, a-b]
    a, b, c, d = line
    return [a+b+c+d, a+b-c-d, a-b-c+d, a-b+c-d]


def separate_dc(n):
    row = [hadamard([source(n*y+x) for x in range(n)]) for y in range(n)]
    col = [hadamard([row[y][x] for y in range(n)]) for x in range(n)]
    scaled = [col[x][y]*source(16) for y in range(n) for x in range(n)]
    return [v >> 5 for v in scaled] if n == 2 else [rounded(v,6) for v in scaled]


def plane_slopes(n):
    mid = n//2-1
    slopes = []
    for base in (0,32):
        gradient = sum(i*(source(base+mid+i)-source(base+mid-i if mid>=i else 16))
                       for i in range(1,n//2+1))
        slopes.append(rounded((17 if n == 8 else 5)*gradient, 5 if n == 8 else 6))
    return [(source(n-1)+source(32+n-1)) << 4, *slopes]


def filter_edge(samples, controls, chroma):
    p3,p2,p1,p0,q0,q1,q2,q3 = samples
    bs,alpha,beta,c = controls
    passing = ok(bs-1) & negative(absolute(p0-q0)-alpha)
    passing = passing & negative(absolute(p1-p0)-beta) & negative(absolute(q1-q0)-beta)
    normal, strong = passing & negative(bs-4), passing & ok(bs-4)
    luma = -1-chroma
    ap, aq = luma & negative(absolute(p2-p0)-beta), luma & negative(absolute(q2-q0)-beta)
    k = c+(ap&1)+(aq&1)+(chroma&1)
    delta = clipped(rounded(4*(q0-p0)+p1-q1,3),-k,k)
    mean = rounded(p0+q0,1)
    pn = choose(normal,clipped(p0+delta,0,255),p0)
    qn = choose(normal,clipped(q0-delta,0,255),q0)
    p1n = choose(normal&ap,p1+clipped((p2+mean-2*p1)>>1,-c,c),p1)
    q1n = choose(normal&aq,q1+clipped((q2+mean-2*q1)>>1,-c,c),q1)
    close = negative(absolute(p0-q0)-((alpha>>2)+2))
    def side(v3,v2,v1,v0,t0,t1,a,n0,n1):
        wide = close & a
        s0 = choose(wide,rounded(v2+2*v1+2*v0+2*t0+t1,3),rounded(2*v1+v0+t1,2))
        return [choose(strong,s0,n0),
                choose(strong&wide,rounded(v2+v1+v0+t0,2),n1),
                choose(strong&wide,rounded(2*v3+3*v2+v1+v0+t0,3),v2)]
    return side(p3,p2,p1,p0,q0,q1,ap,pn,p1n) + side(q3,q2,q1,q0,p0,p1,aq,qn,q1n)


def deblocking():
    line = [source(i) for i in range(20)]
    for edge in range(4):
        start = 4*edge
        controls = [source(32+start+i) for i in range(4)]
        p0,p1,p2,q0,q1,q2 = filter_edge(line[start:start+8], controls, source(48))
        line[start+1:start+7] = [p2,p1,p0,q0,q1,q2]
    return line[1:19]


def operations():
    a, b, c = map(source, range(3))
    dot = sum(source(i)*w for i,w in enumerate((1,-5,20,20,-5,1)))
    weight = clipped(rounded(a*b + c*source(3),8) + source(4),0,255)
    return [packed4(), inverse8(), separate_dc(4), separate_dc(2),
            [rounded(a*b,6)], [clipped(a+b,0,255)], directional_program(),
            dc_program(4), dc_program(8), dc_program(16),
            [clipped(weight+source(5),0,255)], [rounded(a+b,1)], [rounded(a,6)],
            [dot], [clipped(rounded(dot,5),0,255)], [clipped(rounded(dot,10),0,255)],
            [rounded(sum(source(i)*source(4+i) for i in range(4)),6)],
            plane_slopes(8), plane_slopes(16),
            [clipped(rounded(a+b*c+source(3)*source(4),5),0,255)], [a+b], deblocking()]


def instruction_image(wormhole=False):
    return image(operations(), wormhole)
