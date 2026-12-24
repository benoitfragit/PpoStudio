#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Checks the documentation without building anything, in less than a second.

  python3 tests/docs_check.py

- every link to a file, a picture or a title of this repository leads somewhere, also when it is written as a
  GitHub address of the main branch, and every page that a source file names exists;
- every page of docs/ can be reached from docs/README.md, and every picture of docs/images/ is shown somewhere;
- the pictures have different names: the HTML documentation puts them all in one folder;
- every page of tutorials/, guides/ and reference/ starts with the line that leads back to docs/README.md;
- every code block is closed.
"""

import pathlib
import re
import subprocess
import sys
import urllib.parse

REPOSITORY = pathlib.Path(__file__).resolve().parent.parent
DOCS = REPOSITORY / "docs"
START = DOCS / "README.md"
ON_GITHUB = re.compile(r"https://github\.com/benoitfragit/PpoStudio/(?:blob|tree)/main/([^#]*)(#.*)?$")
LINKS = (
    re.compile(r"\]\(\s*(?:<([^>\n]+)>|([^)\s<]+))(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"),  # [text](target "title")
    re.compile(r"^ {0,3}\[[^\]\n]+\]:\s*<?([^\s>]+)", re.M),  # [name]: target
    re.compile(r"<(?:img|a)\b[^>]*?\b(?:src|href)=[\"']([^\"']+)[\"']"),
)
SOURCES = {".cmake", ".cpp", ".hpp", ".h", ".in", ".py", ".yml"}
# A page named in the comments of the sources: docs/tutorials/from-scratch.md.
CITED = re.compile(r"(?<![\w/.-])docs/[\w./-]+\.md\b")


def blank(match):
    """Spaces in the place of a text, on the same lines."""
    return re.sub(r"[^\n]", " ", match.group(0))


def without_code(text, problems, name):
    """The page with its code and its comments left blank: what they hold is not a link nor a title."""
    lines, fence = [], None
    for line in text.splitlines():
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and fence is None:
            fence = mark.group(1)
        elif mark and mark.group(1).startswith(fence) and not line.strip().strip(fence[0]):
            fence = None
        elif fence is None:
            lines.append(line)
            continue
        lines.append("")
    if fence is not None:
        problems.append(f"{name}: a code block is not closed")
    return re.sub(r"<!--.*?-->", blank, "\n".join(lines), flags=re.S)


def anchors(text):
    """The names GitHub gives to the titles of a page, and those written as <a id="...">."""
    found = set(re.findall(r"<a\s[^>]*?\b(?:id|name)=[\"']([^\"']+)", text))
    for line in text.splitlines():
        title = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        if not title:
            continue
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", title.group(1))
        name = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
        number, unique = 0, name
        while unique in found:
            number += 1
            unique = f"{name}-{number}"
        found.add(unique)
    return found


def main():
    listing = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=REPOSITORY,
                             stdout=subprocess.PIPE)
    if listing.returncode != 0:
        print("this check needs a git clone of the repository")
        return 1
    listed = listing.stdout.decode("utf-8").split("\0")
    files = {name for name in listed if name and (REPOSITORY / name).is_file()}
    folders = {str(parent) for name in files for parent in pathlib.PurePosixPath(name).parents}
    problems, pages = [], {}
    for name in sorted(files):
        if name.endswith(".md"):
            pages[name] = without_code((REPOSITORY / name).read_text(encoding="utf-8"), problems, name)
    titles = {name: anchors(text) for name, text in pages.items()}

    leads_to = {name: set() for name in pages}
    links = 0
    for name, page in pages.items():
        page = re.sub(r"(?<!`)(`+)(?!`)(?:(?!\n\n).)*?(?<!`)\1(?!`)", blank, page, flags=re.S)
        for pattern in LINKS:
            for match in pattern.finditer(page):
                number = page.count("\n", 0, match.start()) + 1
                target = urllib.parse.unquote(next(group for group in match.groups() if group))
                github = ON_GITHUB.match(target)
                if github:
                    path, anchor = pathlib.PurePosixPath(github.group(1)), (github.group(2) or "")[1:]
                elif re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                    continue
                else:
                    text, _, anchor = target.partition("#")
                    parts = [] if text.startswith("/") else list(pathlib.PurePosixPath(name).parent.parts)
                    for part in text.split("/"):
                        if part == ".." and parts:
                            parts.pop()
                        elif part not in ("", "."):
                            parts.append(part)
                    path = pathlib.PurePosixPath(*parts) if text else pathlib.PurePosixPath(name)
                links += 1
                path = str(path)
                if path not in files and path not in folders:
                    problems.append(f"{name}:{number}: no file for the link {target}")
                    continue
                leads_to[name].add(path)
                if anchor and path in titles and anchor not in titles[path]:
                    problems.append(f"{name}:{number}: no title for the link {target}")

    for name in sorted(files):
        if pathlib.PurePosixPath(name).suffix in SOURCES or name.endswith("CMakeLists.txt"):
            text = (REPOSITORY / name).read_text(encoding="utf-8", errors="replace")
            for match in CITED.finditer(text):
                if match.group(0) not in files:
                    problems.append(f"{name}:{text.count(chr(10), 0, match.start()) + 1}: no page {match.group(0)}")

    start = START.relative_to(REPOSITORY).as_posix()
    reached, waiting = set(), [start]
    while waiting:
        name = waiting.pop()
        if name in reached:
            continue
        reached.add(name)
        waiting += [path for path in leads_to.get(name, ()) if path in pages]
        # A link to a folder shows its pages.
        waiting += [page for page in pages for path in leads_to.get(name, ())
                    if path in folders and str(pathlib.PurePosixPath(page).parent) == path]
    shown = set().union(*leads_to.values())
    names = {}
    for name in sorted(files):
        if name.startswith("docs/") and name.endswith(".md") and name not in reached:
            problems.append(f"{name}: no link leads to this page from {start}")
        if name.startswith("docs/images/"):
            if name not in shown:
                problems.append(f"{name}: no page shows this picture")
            base = name.rsplit("/", 1)[1]
            if base in names:
                problems.append(f"{name}: {names[base]} has the same name")
            names[base] = name
        section = re.match(r"docs/(tutorials|guides|reference)/[^/]+\.md$", name)
        if section and not any(line.startswith("[Documentation](../README.md) › ")
                               for line in pages[name].splitlines()[:4]):
            problems.append(f"{name}: the line that leads back to docs/README.md is missing under the title")

    for problem in problems:
        print(problem)
    print(f"{len(pages)} pages, {links} links, {len(names)} pictures: "
          + (f"{len(problems)} problems" if problems else "all good"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
