#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shows the changed lines that .clang-format would write in another way. It changes nothing and refuses nothing.

    python3 tests/format_diff.py [--markdown] [BASE]

BASE: the commit to compare the files with, by default the one where the branch left origin/main. The lines that were
there before are never shown: the sources are not formatted again as a whole.
"""
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The templates hold words that ppokit-new replaces, which are not C++.
FILES = ["--", ".", ":(exclude)Tools/new/templates"]


def run(*command):
    done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout, done.stderr.strip()


def main():
    arguments = [word for word in sys.argv[1:] if word != "--markdown"]
    markdown = "--markdown" in sys.argv
    if not shutil.which("git-clang-format"):
        print("git-clang-format was not found: sudo apt-get install clang-format")
        return 0
    if arguments:
        base = arguments[0]
    else:
        code, base, error = run("git", "merge-base", "origin/main", "HEAD")
        if code:
            print(f"name the commit to compare with: {error}")
            return 0
        base = base.strip()
    # 0 or 1 by its version, when there is something to show.
    _, text, error = run("git", "clang-format", "--diff", "--extensions", "c,cpp,h,hpp,inl", base, *FILES)
    if error:
        print(error)
    elif not text.startswith("diff "):
        print("Format: nothing to say about the changed lines.")
    elif markdown:
        lines = text.splitlines()
        print("Format of the changed lines, for information (.clang-format):\n\n````diff")
        print("\n".join(lines[:400]))
        print("````" + (f"\n\n{len(lines) - 400} lines more: python3 tests/format_diff.py" if len(lines) > 400 else ""))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
