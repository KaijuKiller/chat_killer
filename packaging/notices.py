#!/usr/bin/env python3
"""Write THIRD-PARTY-NOTICES.txt: the licenses of everything compiled into
the release binaries (Rust crates, llama.cpp and the code it vendors).

Run from the project root after changing dependencies:

    python3 packaging/notices.py

It uses `cargo tree` / `cargo metadata` (offline) for the crates that are
really linked in (normal dependencies, release features, both targets), and
each crate's own license files for the exact texts and copyright lines.
"""

import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "THIRD-PARTY-NOTICES.txt")
TARGETS = ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"]
LICENSE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|UNLICENSE|COPYRIGHT)", re.I)
LLAMA = os.path.join(ROOT, "vendor", "llama-cpp-sys-2", "llama.cpp")


def run(*args):
    return subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def shipped_crates():
    """(name, version) of every crate linked into chat_killer, chat_killer-agent
    and the launcher, excluding our own packages."""
    out = set()
    for t in TARGETS:
        for extra in (["--features", "bundle,agent"], ["-p", "chat_killer_launcher"]):
            tree = run("cargo", "tree", "--offline", "-e", "normal", "--prefix", "none",
                       "--format", "{p}", "--target", t, *extra)
            for line in tree.splitlines():
                m = re.match(r"(\S+) v(\S+)", line)
                if m:
                    out.add((m.group(1), m.group(2)))
    return out - {("chat_killer", v) for _, v in out} - {("chat_killer_launcher", v) for _, v in out}


def license_files(d):
    try:
        names = sorted(n for n in os.listdir(d) if LICENSE_FILE.match(n) and os.path.isfile(os.path.join(d, n)))
    except OSError:
        return []
    return [os.path.join(d, n) for n in names]


def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read().strip("\n")


def pick(files, expr):
    """For "A OR B" licenses one text is enough: prefer MIT (it carries the
    copyright line), then whatever the crate ships."""
    if " OR " in expr or "/" in expr:
        mit = [f for f in files if "MIT" in os.path.basename(f).upper()]
        if mit:
            others = [f for f in files if re.search(r"UNICODE|NOTICE", os.path.basename(f), re.I)]
            return mit + others
        apache = [f for f in files if "APACHE" in os.path.basename(f).upper()]
        if apache:
            return apache
    return files


# Where each library llama.cpp vendors keeps its license: a license file, or
# the lines of a source file between two markers (single-header libraries).
VENDORED = [
    ("cpp-httplib", "MIT", ("file", "cpp-httplib/LICENSE")),
    ("nlohmann/json", "MIT", ("mit", "nlohmann/json.hpp", r"SPDX-FileCopyrightText: (.+)")),
    ("sheredom/subprocess.h", "Unlicense (public domain)", ("block", "sheredom/subprocess.h", "This is free and unencumbered", "unlicense.org")),
    ("miniaudio", "Public domain (Unlicense) or MIT-0", ("block", "miniaudio/miniaudio.h", "This software is available as a choice", "*/")),
    ("stb_image", "MIT or public domain", ("block", "stb/stb_image.h", "This software is available under 2 licenses", "*/")),
    ("hash/rotate-bits", "MIT", ("file", "hash/rotate-bits/LICENSE.md")),
    ("hash/sha1", "Public domain", ("block", "hash/sha1/sha1.c", "SHA-1 in C", "Public Domain")),
    ("hash/sha256", "Public domain", ("file", "hash/sha256/LICENSE")),
    ("hash/xxhash", "BSD-2-Clause", ("file", "hash/xxhash/LICENSE")),
]
COVERED_DIRS = {"cpp-httplib", "nlohmann", "sheredom", "miniaudio", "stb", "hash"}


def vendored_licenses(vend, mit_template):
    if not os.path.isdir(vend):
        return []
    extra = {d for d in os.listdir(vend) if os.path.isdir(os.path.join(vend, d))} - COVERED_DIRS
    hash_dirs = {d for d in os.listdir(os.path.join(vend, "hash")) if os.path.isdir(os.path.join(vend, "hash", d))}
    extra |= {"hash/" + d for d in hash_dirs - {"rotate-bits", "sha1", "sha256", "xxhash"}}
    if extra:
        sys.exit(f"llama.cpp vendors libraries this script doesn't know yet: {sorted(extra)} — add them to VENDORED")
    out = []
    for name, lic, how in VENDORED:
        path = os.path.join(vend, how[1])
        text = read(path)
        if how[0] == "file":
            body = text
        elif how[0] == "mit":
            m = re.search(how[2], text)
            if not m:
                sys.exit(f"no copyright line found in {how[1]}")
            body = re.sub(r"(?m)^Copyright.*$", "Copyright (c) " + m.group(1).strip(), mit_template)
        else:
            start = text.find(how[2])
            end = text.find(how[3], start)
            if start < 0 or end < 0:
                sys.exit(f"license text not found in {how[1]} — check VENDORED")
            body = text[start:end + len(how[3])]
            if how[3] == "*/":
                body = body[: -2]
            body = "\n".join(l.rstrip() for l in body.splitlines()).strip()
        out.append((f"llama.cpp/vendor/{name}  —  {lic}", body))
    return out


def main():
    meta = json.loads(run("cargo", "metadata", "--offline", "--format-version", "1",
                          "--features", "bundle,agent"))
    pkgs = {(p["name"], p["version"]): p for p in meta["packages"]}
    crates = sorted(shipped_crates())
    sections = []
    missing = []
    for name, ver in crates:
        p = pkgs.get((name, ver))
        if not p:
            missing.append(f"{name} {ver}")
            continue
        expr = p.get("license") or "see crate"
        d = os.path.dirname(p["manifest_path"])
        files = pick(license_files(d), expr)
        head = f"{name} {ver}  —  {expr}"
        if p.get("repository"):
            head += f"\n{p['repository']}"
        if files:
            body = "\n\n".join(read(f) for f in files)
        else:
            authors = ", ".join(p.get("authors") or []) or f"the {name} authors"
            body = f"(No license file in the published crate.) Licensed {expr}; copyright {authors}.\nThe MIT and Apache-2.0 texts are given at the end of this file."
            missing.append(f"{name} {ver} (no license file)")
        sections.append((head, body))

    # llama.cpp and the libraries it vendors (built into libllama/ggml).
    c_sections = [("llama.cpp / ggml (bundled, commit " + read(os.path.join(ROOT, "vendor", "llama-cpp-sys-2", "LLAMA_CPP_COMMIT")) + ")  —  MIT\nhttps://github.com/ggml-org/llama.cpp",
                   read(os.path.join(LLAMA, "LICENSE")))]
    vend = os.path.join(LLAMA, "vendor")
    for title, text in vendored_licenses(vend, read(os.path.join(ROOT, "vendor", "llama-cpp-2", "LICENSE-MIT"))):
        c_sections.append((title, text))

    rule = "=" * 78
    out = [
        "THIRD-PARTY NOTICES",
        "",
        "chat_killer and chat_killer-agent include the following third-party",
        "software. Each is used under the license shown; the full license texts",
        "and copyright notices follow. Where a component is offered under a choice",
        "of licenses (e.g. \"MIT OR Apache-2.0\"), chat_killer uses it under the",
        "first-mentioned permissive license whose text is reproduced here.",
        "",
        "System libraries the programs load but don't include (glibc, libstdc++,",
        "libgcc, libgomp, the Vulkan loader and your GPU driver) are not covered",
        "here; they come with your system under their own licenses.",
        "",
        f"Components: llama.cpp and {len(c_sections) - 1} libraries it vendors; {len(sections)} Rust crates.",
        "",
    ]
    for head, body in c_sections + sections:
        out += [rule, head, rule, "", body, ""]
    apache = os.path.join(ROOT, "vendor", "llama-cpp-2", "LICENSE-APACHE")
    mit = os.path.join(ROOT, "vendor", "llama-cpp-2", "LICENSE-MIT")
    out += [rule, "Apache License 2.0 (full text)", rule, "", read(apache), "",
            rule, "MIT License (template)", rule, "",
            re.sub(r"(?m)^Copyright.*$", "Copyright (c) <the authors named above>", read(mit)), ""]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"wrote {OUT}: {len(c_sections)} C/C++ components, {len(sections)} crates")
    for m in missing:
        print("note:", m, file=sys.stderr)


if __name__ == "__main__":
    main()
