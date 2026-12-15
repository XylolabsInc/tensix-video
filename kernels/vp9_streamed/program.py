# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""SFPU programs for VP9 sections 8.5.1 and 8.6, followed by dequantization and DC reconstruction."""
from ..sfpu_schedule import check_directory

from .sfpu import INPUT, OUTPUT, PRED, TEMP, SFPU
from .loop_program import changed_neighbors, edge_program
from .mc_program import CHUNK_EDGE, program_image as mc_image
from .transforms import KEYS, program_image as m1_image


def predict(n, family):
    p = SFPU()
    # Each lane belongs to one column of one transform. For DC the two
    # inputs hold equally sized edge sets; a single available edge is doubled.
    if family == 0:
        p.immediate(0, n)
        for k in range(n):
            p.load(1, INPUT + k)
            p.add(0, 1)
            p.load(1, PRED + k)
            p.add(0, 1)
        p.shift(0, 0, -n.bit_length())
        for y in range(n):
            p.store(0, OUTPUT + y)
        return p.words
    for y in range(n):
        p.load(0, INPUT + y)
        p.load(1, PRED + y)
        p.load(2, TEMP + y)
        if family == 1:
            p.shift(1, 1, 1)
            p.add(0, 1)
            p.add(0, 2)
            p.offset(0, 0, 2)
            p.shift(0, 0, -2)
        else:
            p.add(0, 1)
            p.subtract_from(2, 0)
            p.offset(1, 2, -255)
            p.absolute(0, 2)
            p.absolute(1, 1)
            p.subtract_from(1, 0)
            p.offset(1, 1, 255)
            p.shift(0, 1, -1)
        p.store(0, OUTPUT + y)
    return p.words


def dequant_value(p, coefficient, step, n):
    p.load(0, coefficient)
    p.load(1, step)
    # Recombine SFPMUL24's unsigned partial products in signed int32.
    p.shift(4, 0, -23, signed=False)
    p.mul24(2, 0, 1, high=True)
    p.mul24(3, 4, 1)
    p.mul24(5, 0, 1)
    p.add(2, 3)
    p.shift(2, 2, 23)
    p.add(5, 2)
    if n == 32:
        p.shift(1, 5, -31, signed=False)
        p.add(5, 1)
        p.shift(5, 5, -1)


def dequantize(n):
    p = SFPU()
    for x in range(n):
        dequant_value(p, INPUT+x, PRED+x, n)
        p.store(5, INPUT+x)
    return p.words


def dc_reconstruct(n):
    # With only coefficient (0,0), every DCT output has the same value.
    # Each dimension still has its own signed, rounded cos(pi/4) rotation.
    p = SFPU()
    dequant_value(p, INPUT, INPUT+1, n)
    p.immediate(7, 8192)
    for _ in range(2):
        p.store(5, INPUT)
        p.product(INPUT, 11585, 5)
        p.round14(5)
    shift = min(6, n.bit_length()+1)
    p.offset(5, 5, 1 << (shift-1))
    p.shift(5, 5, -shift)
    for y in range(n):
        p.load(0, PRED+y)
        p.add(0, 5)
        p.offset(1, 0, -255)
        p.absolute(0, 0)
        p.absolute(1, 1)
        p.subtract_from(1, 0)
        p.offset(1, 1, 255)
        p.shift(1, 1, -1)
        p.store(1, OUTPUT+y)
    return p.words


def program_image(track_changes=False):
    image = list(m1_image()[0])
    directory = len(image)
    image.extend([0] * 32)
    for tx in range(4):
        n = 4 << tx
        programs = [predict(n, family) for family in range(3)] + [dequantize(n)]
        for i, words in enumerate(programs):
            slot = directory + 8 * tx + 2 * i
            image[slot:slot + 2] = [len(image), len(words)]
            image.extend(words)
    loop_dir = len(image)
    image.extend([0] * (12 if track_changes else 6))
    for index, width in enumerate((4, 8, 16)):
        words = edge_program(width)
        image[loop_dir+2*index:loop_dir+2*index+2] = [len(image), len(words)]
        image.extend(words)
        if track_changes:
            delta = changed_neighbors(width)
            entry = loop_dir+6+2*index
            image[entry:entry+2] = [len(image), len(delta)]
            image.extend(delta)
    mc_dir = len(image)
    mc = list(mc_image())
    for i in range(65):
        mc[2*i] += mc_dir
    image.extend(mc)
    dc_dir = len(image)
    image.extend([0] * 8)
    for tx in range(4):
        words = dc_reconstruct(4 << tx)
        image[dc_dir+2*tx:dc_dir+2*tx+2] = [len(image), len(words)]
        image.extend(words)
    check_directory(image, 0, len(KEYS) * 3)
    check_directory(image, directory, 16)
    check_directory(image, loop_dir, 6 if track_changes else 3)
    check_directory(image, mc_dir, 65, CHUNK_EDGE)
    check_directory(image, dc_dir, 4)
    return image, directory, loop_dir, mc_dir, dc_dir
