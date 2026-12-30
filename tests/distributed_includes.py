#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Checks who includes whom in Distributed/ (docs/distributed-architecture.md): the cipher, the network and PPO stay apart.

    python3 tests/distributed_includes.py [--self-test]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUBLIC = "ppokit/distributed/"
CIPHER = "Distributed/protection/sodium_protection.cpp"

# For each module: the other modules it knows, then the headers from elsewhere, by how they begin.
ENGINE = ("ppokit/artifacts/", "ppokit/runtime/", "ppokit/schema/program_folder.hpp")
MODULES = {
    "include": ((), ()),
    "scheduling": ((), ()),
    "protocol": ((), ()),
    "program": ((), ()),
    "protection": ((), ()),
    "transport": (("protocol", "protection"), ("socket_platform.hpp",)),
    "host": ((), ()),
    "coordinator": (("protocol", "protection", "transport", "host"), ENGINE + ("json_validation.hpp",)),
    "worker": (("protocol", "protection", "transport", "host"), ENGINE + ("json_validation.hpp", "stop_request.hpp")),
    "local": (("protocol", "protection", "transport", "host", "coordinator", "worker"), ENGINE),
}
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)


def problems(path, text):
    """What `path`, relative to the sources, must not include."""
    parts = path.split("/")
    ours = parts[0] == "Distributed"
    module = parts[1] if ours else None
    if ours and module != "tests" and module not in MODULES:
        yield f"{path}: the module '{module}' is not in tests/distributed_includes.py"
        return
    for kind, name in INCLUDE.findall(text):
        first = name.split("/")[0]
        if (name == "sodium.h" or first == "sodium") and path != CIPHER:
            yield f"{path}: only {CIPHER} includes libsodium, not <{name}>"
        elif ours and module != "tests":
            modules, others = MODULES[module]
            if (kind == "<" and not name.startswith("ppokit/")) or name.startswith(PUBLIC) or first == module or first in modules:
                continue
            if not name.startswith(others) or not others:
                yield f"{path}: the module '{module}' does not know \"{name}\""
        elif parts[0] == "tests" or ours:
            continue
        elif first in MODULES and first != "include":
            yield f"{path}: \"{name}\" is inside Distributed: only {PUBLIC}*.hpp is for the others"
        elif name.startswith(PUBLIC) and parts[0] != "Tools":
            yield f"{path}: only ppokit-run uses the other computers, not {parts[0]} (\"{name}\")"


def self_test():
    wrong = [
        ("Distributed/transport/a.cpp", "#include <sodium.h>"),
        ("Distributed/transport/a.cpp", '#include "coordinator/hub.hpp"'),
        ("Distributed/scheduling/a.cpp", '#include "protocol/wire.hpp"'),
        ("Distributed/worker/a.cpp", '#include "ppokit/training/ppo.hpp"'),
        ("Distributed/worker/a.cpp", '#include "coordinator/hub.hpp"'),
        ("Distributed/unknown/a.cpp", ""),
        ("Studio/a.cpp", '#include "ppokit/distributed/computers.hpp"'),
        ("Tools/run/a.cpp", '  #  include "transport/channel.hpp"'),
    ]
    right = [
        (CIPHER, "#include <sodium.h>"),
        ("Distributed/coordinator/a.cpp", '#include "transport/channel.hpp"\n#include <vector>'),
        ("Tools/run/a.cpp", '#include "ppokit/distributed/computers.hpp"'),
    ]
    assert all(list(problems(*case)) for case in wrong), "something forbidden passes"
    assert not any(list(problems(*case)) for case in right), "something allowed is refused"


def main():
    self_test()
    if "--self-test" in sys.argv[1:]:
        return 0
    found, files = [], 0
    for folder in ("Distributed", "PPOKit", "Studio", "Viewer", "Tools", "tests", "examples"):
        for file in sorted((ROOT / folder).rglob("*")):
            if file.suffix in (".cpp", ".hpp", ".h", ".c") and file.is_file():
                files += 1
                found += problems(file.relative_to(ROOT).as_posix(), file.read_text(encoding="utf-8", errors="replace"))
    if files < 100:
        found.append(f"only {files} sources were found in {ROOT}")
    print("\n".join(found) or f"{files} sources respect the modules of Distributed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
