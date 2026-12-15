# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Prepare lane code and access units for the native repository decoder."""

from pathlib import Path
import sys

def generate(index, outputs):
    local = {}
    statements = []

    def expression(value):
        op, args = value.op, value.args
        if op == "source":
            return f"in({args[0]})"
        if op == "constant":
            return str(args[0])
        if value in local:
            return local[value]
        a = expression(args[0])
        if op == "shift":
            shift = args[1]
            rhs = f"{a} >> {-shift}" if shift < 0 else f"int32_t(uint32_t({a}) << {shift})"
        else:
            binary = {"add": "+", "sub": "-", "mul": "*", "and": "&"}[op]
            rhs = f"{a} {binary} {expression(args[1])}"
        name = f"v{len(local)}"
        local[value] = name
        statements.append(f"        const int32_t {name} = {rhs};")
        return name

    values = [expression(v) for v in outputs]
    return "\n".join([f"    case {index}: {{", *statements,
                      *(f"        out({i}, {value});" for i, value in enumerate(values)),
                      "        break;", "    }"])


def lane_source(output):
    from kernels.h264.programs import operations

    start = """// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

template<class Get, class Put>
void lane_program(unsigned op, Get in, Put out) {
    switch (op) {
"""
    end = "    default: throw std::runtime_error(\"unknown decoder operation\");\n    }\n}\n"
    output.write_text(start + "\n".join(generate(i, values) for i, values in enumerate(operations())) + "\n" + end)


def access_units(source, output):
    from tensix_video.containers import annex_b_units

    with output.open("wb") as stream:
        for unit in annex_b_units(source.read_bytes()):
            stream.write(len(unit).to_bytes(4, "little"))
            stream.write(unit)
        stream.write(bytes(4))


if __name__ == "__main__":
    decoder, source, lanes, units = map(Path, sys.argv[1:])
    sys.path.insert(0, str(decoder.resolve()))
    lane_source(lanes)
    access_units(source, units)
