#!/usr/bin/env python3
"""Show what a GGUF model file contains, without loading it.

    python3 gguf_check.py /path/to/model.gguf

Reads only the file header (metadata and tensor list): no dependencies, no
model weights loaded, nothing written. Prints the architecture, its settings,
and which tensors every layer has, marking layers that differ from the rest.
"""

import struct
import sys
from collections import Counter, defaultdict

TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        size = struct.calcsize(fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise EOFError("the file ends in the middle of its header (incomplete download?)")
        return struct.unpack(fmt, data)[0]

    def string(self):
        n = self.take("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            it = self.take("<I")
            n = self.take("<Q")
            return [self.value(it) for _ in range(n)]
        if t in TYPES:
            return self.take(TYPES[t])
        raise ValueError(f"unknown metadata type {t}")


def show(v):
    if isinstance(v, list):
        if len(v) > 64:
            return f"[{len(v)} items]"
        return "[" + ", ".join(str(x) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:g}"
    return repr(v) if isinstance(v, str) else str(v)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        version = r.take("<I")
        n_tensors = r.take("<Q")
        n_kv = r.take("<Q")
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.take("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.take("<Q") for _ in range(r.take("<I"))]
            r.take("<I")  # type
            r.take("<Q")  # offset
            tensors.append((name, dims))

    arch = meta.get("general.architecture", "?")
    print(f"file:          {path}")
    print(f"GGUF version:  {version}")
    print(f"architecture:  {arch}")
    for k in ("general.name", "general.basename", "general.size_label", "general.quantized_by"):
        if k in meta:
            print(f"{k}: {show(meta[k])}")
    print()
    print(f"== {arch} settings")
    for k, v in sorted(meta.items()):
        if not k.startswith(("general.", "tokenizer.")):
            print(f"  {k} = {show(v)}")
    print()

    # tensors per layer
    layers = defaultdict(set)
    other = []
    for name, dims in tensors:
        if name.startswith("blk."):
            _, idx, rest = name.split(".", 2)
            layers[int(idx)].add(rest)
        else:
            other.append(name)
    print(f"== {n_tensors} tensors: {len(other)} outside layers, layers {min(layers) if layers else '-'}..{max(layers) if layers else '-'} ({len(layers)} layers)")
    print("  outside layers: " + ", ".join(sorted(other)))
    shapes = Counter(frozenset(s) for s in layers.values())
    common = shapes.most_common(1)[0][0] if shapes else frozenset()
    print("  tensors in most layers: " + ", ".join(sorted(t.replace(".weight", "") for t in common)))
    print()
    print("== layers that differ from that")
    differ = False
    for i in sorted(layers):
        missing = sorted(t.replace(".weight", "") for t in common - layers[i])
        extra = sorted(t.replace(".weight", "") for t in layers[i] - common)
        if missing or extra:
            differ = True
            print(f"  blk.{i}: missing [{', '.join(missing)}]  extra [{', '.join(extra)}]")
    if not differ:
        print("  none: every layer has the same tensors")
    gaps = [i for i in range(max(layers) + 1) if i not in layers] if layers else []
    if gaps:
        print(f"  layers with no tensors at all: {gaps}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, ValueError, OSError) as e:
        sys.exit(f"error: {e}")
