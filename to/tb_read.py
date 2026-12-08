"""Read scalar summaries from TensorBoard event files with no dependencies (TFRecord + the Event protobuf by hand).

    python3 tb_read.py --list <events-file>
    python3 tb_read.py <events-file> <tag> [<tag> ...]  ->  JSON {tag: [[step, value], ...]}
Only scalars written as simple_value (torch's SummaryWriter, tensorboardX). CPU only.
"""
import json
import struct
import sys


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


def fields(b):
    i, n = 0, len(b)
    while i < n:
        key, i = varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 1:
            v = b[i:i + 8]
            i += 8
        elif w == 2:
            ln, i = varint(b, i)
            v = b[i:i + ln]
            i += ln
        elif w == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f"wire type {w}")
        yield f, w, v


def records(path):
    with open(path, "rb") as fh:
        while True:
            h = fh.read(12)
            if len(h) < 12:
                return
            (ln,) = struct.unpack("<Q", h[:8])
            data = fh.read(ln)
            fh.read(4)
            yield data


def scalars(path, wanted=None):
    for rec in records(path):
        step = 0
        summ = None
        for f, w, v in fields(rec):
            if f == 2 and w == 0:
                step = v
            elif f == 5 and w == 2:
                summ = v
        if summ is None:
            continue
        for f, w, v in fields(summ):
            if f != 1:
                continue
            tag, val = None, None
            for f2, w2, v2 in fields(v):
                if f2 == 1:
                    tag = v2.decode("utf-8", "replace")
                elif f2 == 2 and w2 == 5:
                    (val,) = struct.unpack("<f", v2)
            if tag is not None and val is not None and (wanted is None or tag in wanted):
                yield tag, step, val


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        counts = {}
        for tag, _s, _v in scalars(sys.argv[2]):
            counts[tag] = counts.get(tag, 0) + 1
        for t in sorted(counts):
            print(counts[t], t)
    else:
        want = set(sys.argv[2:])
        out = {t: [] for t in want}
        for tag, s, v in scalars(sys.argv[1], want):
            out[tag].append([s, v])
        print(json.dumps(out))
