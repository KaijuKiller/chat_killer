#!/usr/bin/env python3
"""Attach a staged chat_killer release to the launcher, making one file.

usage: pack.py <launcher> <stage_dir> <output> <app_name>

The stage dir holds `chat_killer` and `lib/*.so`. They are stored in a simple
archive, zlib-compressed, appended to a copy of the launcher, followed by a
trailer: the program's name (32 bytes, NUL-padded; the launcher starts the
file of that name), payload length, FNV-1a 64 hash of the payload, b"CKBUNDL2".
"""
import os, stat, struct, sys, zlib

def fnv1a(data: bytes) -> int:
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

def main() -> None:
    launcher, stage, out, app = sys.argv[1:5]
    if not (0 < len(app) <= 32 and os.path.isfile(os.path.join(stage, app))):
        sys.exit(f"pack.py: {app!r} must be a file in {stage} (at most 32 characters)")
    archive = bytearray()
    for root, _, files in sorted(os.walk(stage)):
        for name in sorted(files):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, stage).replace(os.sep, "/")
            mode = stat.S_IMODE(os.stat(path).st_mode)
            data = open(path, "rb").read()
            enc = rel.encode()
            archive += struct.pack("<H", len(enc)) + enc + struct.pack("<IQ", mode, len(data)) + data
    payload = zlib.compress(bytes(archive), 9)
    with open(out, "wb") as f:
        f.write(open(launcher, "rb").read())
        f.write(payload)
        f.write(app.encode().ljust(32, b"\0"))
        f.write(struct.pack("<QQ", len(payload), fnv1a(payload)) + b"CKBUNDL2")
    os.chmod(out, 0o755)
    print(f"{out}: {len(archive)/1e6:.1f} MB unpacked, {os.path.getsize(out)/1e6:.1f} MB file")

if __name__ == "__main__":
    main()
