#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Makes the two download packages of one build, the runtime and the SDK, from its installation.

  python3 packaging/package.py --install DIR --os linux --arch x64 --config release --out DIR [--forbid TEXT]...

It stops if a file holds something that must stay here: a path of this machine (--forbid), a header that is not
public, debug information, the engine in a library to link, or a symbol of it that ppokit_graph_network would show.
Beside each archive it writes <archive>.json, its entry in the catalog of the website (ppostudio-production).
"""

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

import sbom

SOURCES = pathlib.Path(__file__).resolve().parent.parent
# In the runtime, the examples that need no compiler.
READY_EXAMPLES = {"pong", "flappy", "flappyteam", "apex"}
# In the names of the engine's classes, as both compilers write them: only ppokit_graph_network holds it.
ENGINE_NAMES = (b"graphlearnercore", b"graphprobes", b"maskedattentionnode", b"ppoupdateengine", b"runlogwriter")
SITE = "https://benoitfragit.github.io/ppostudio-production/"
# The sources are not public: a page of theirs is replaced by the site.
SOURCE_LINK = re.compile(r"https://github\.com/benoitfragit/PpoStudio(?:/(?:blob|tree)/main/[^\s)>\"]*)?(?![\w/.-])")

README = """PPOStudio {version} - {title}
{system}

START
  1. Keep this folder where you like.{first}
  2. {start}
  3. Click "Watch an AI learn Pong".

{more}
FOLDERS
{folders}
{needs}
Tutorials and help: {site}

LICENCE
Free for any noncommercial use. Any commercial use needs the agreement of the author first.
See share/doc/PPOStudio/LICENSE, and THIRD_PARTY_NOTICES.md beside it.
"""


def version_of_the_sources():
    text = (SOURCES / "CMakeLists.txt").read_text(encoding="utf-8")
    return re.search(r"^project\(PPOStudio VERSION ([0-9.]+)", text, re.M).group(1)


def readme(product, system, arch, config, version):
    windows, sdk = system == "windows", product == "sdk"
    bits = "64 bits" if arch == "x64" else "32 bits"
    first = "" if windows else ' In a terminal, go into it: cd <this folder>'
    start = "Double-click bin\\ppokit-studio.exe" if windows else "./bin/ppokit-studio"
    more = "IN A TERMINAL\n  " + ("bin\\ppokit-run --help" if windows else "./bin/ppokit-run --help") + "\n"
    if sdk:
        new = ("bin\\ppokit-new my_game --into ..\\agents" if windows else "./bin/ppokit-new my_game --into ../agents")
        more += f"\nYOUR OWN GAME IN C++\n  {new}\n  It writes a game that already learns in the folder agents, beside this one, and prints the lines that build and train it.\n"
    if windows:
        worker = "copy this same folder there and double-click bin\\ppokit-worker.exe"
        attempt = "double-click test-two-computers.cmd" if not sdk else "bin\\ppokit-run computers check"
    else:
        worker, attempt = "copy this same folder there and start ./bin/ppokit-worker", "./bin/ppokit-run computers check"
    more += (f"\nWITH ANOTHER COMPUTER\n  On the other computer: {worker}. It shows a code.\n"
             f"  On this one: {attempt}. It asks for the code, tries both together and writes a report.\n"
             "  Both need this same package: the same version, the same system, the same number of bits.\n")
    folders = ["  bin/      the programs", "  share/    the examples and the licences"]
    if sdk:
        folders.insert(1, "  include/, lib/    the C++ headers, the libraries and the CMake package")
    needs = []
    if windows:
        needs.append("Windows 10 or 11.")
        if config == "debug":
            needs.append("Debug: slower, made to debug your C++ game. Needs Visual Studio 2022 on this computer.")
    else:
        needs.append("Ubuntu 22.04, Debian 12 or newer, with a desktop for the Studio.")
        if arch == "x86":
            needs.append("On a 64-bit system, the 32-bit libraries too: sudo dpkg --add-architecture i386 && sudo apt update &&\n"
                         "  sudo apt install libstdc++6:i386 libgl1:i386 libx11-6:i386 libxrandr2:i386 libxinerama1:i386 "
                         "libxcursor1:i386 libxi6:i386")
        if config == "debug":
            needs.append("Debug: slower, made to debug your C++ game.")
    needs.append("The examples in Python (flappy, flappyteam, apex): Python 3 (3.10 to 3.13 for apex) and an internet connection, once.")
    if sdk:
        needs.append("To build a game: CMake 3.21 or newer and "
                     + ("Visual Studio 2022 with Desktop development with C++." if windows else
                        "g++ 11 or newer" + (", with g++-multilib." if arch == "x86" else ".")))
    return README.format(version=version, title="C++ SDK" if sdk else "Runtime", system=f"{system.capitalize()} {bits}, {config}",
                         first=first, start=start, more=more, folders="\n".join(folders),
                         needs="\nNEEDS\n  " + "\n  ".join(needs) + "\n", site=SITE)


def lines_for(text, system, arch, config):
    """The lines that build an example, as LinesForThisInstallation (Tools/new/project_build.cpp) writes those of ppokit-new."""
    if config == "debug":
        text = text.replace("-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_BUILD_TYPE=Debug").replace("--config Release", "--config Debug")
    if arch == "x86":
        size = "-A Win32" if system == "windows" else '-DCMAKE_CXX_FLAGS="-m32 -msse2 -mfpmath=sse"'
        text = text.replace("cmake -S . -B build ", f"cmake -S . -B build {size} ")
    return text


def lay_out(install, folder, product, system, arch, config):
    """The installation, less what this package does not give."""
    shutil.copytree(install, folder)
    examples = folder / "share" / "PPOStudio" / "examples"
    shutil.rmtree(folder / "share" / "pkgconfig", ignore_errors=True)
    if product == "runtime":
        shutil.rmtree(folder / "include")
        shutil.rmtree(folder / "lib")
        shutil.rmtree(folder / "share" / "cmake")
        for example in examples.iterdir():
            if example.name not in READY_EXAMPLES:
                shutil.rmtree(example)
        if system == "windows":
            attempt = SOURCES / "packaging" / "test-two-computers.cmd"
            (folder / attempt.name).write_text(attempt.read_text(encoding="utf-8"), encoding="utf-8", newline="\r\n")
    shutil.copyfile(SOURCES / "packaging" / "pong.md", examples / "pong" / "README.md")
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in {".md", ".txt", ".cpp", ".hpp", ".h", ".json", ".py", ".cmake"}:
            text = path.read_bytes().decode("utf-8")
            changed = SOURCE_LINK.sub(SITE, text)
            if examples in path.parents:
                changed = lines_for(changed, system, arch, config)
            # The Required Notice of the licence is the one of the author: it stays as it is.
            if changed != text and path.name != "LICENSE":
                path.write_bytes(changed.encode("utf-8"))


def output(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def problems_in(folder, product, system, config, forbidden):
    """What must not leave this machine."""
    found = []
    needles = [variant.lower() for text in forbidden if text
               for variant in {text.encode(), text.replace("/", "\\").encode(), text.replace("\\", "/").encode()}]
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink():
            found.append(f"{name}: a link")
        if not path.is_file():
            continue
        if path.suffix.lower() in {".pdb", ".ilk", ".exp", ".o", ".obj"}:
            found.append(f"{name}: a file of the build")
        data = path.read_bytes().lower()
        found += [f"{name}: holds {needle.decode()!r}" for needle in needles if needle in data]
        if data.startswith(b"\x7felf"):
            if re.search(r"\.(debug_info|symtab)\b", output("readelf", "-SW", str(path))):
                found.append(f"{name}: not stripped")
            if path.stem == "ppokit_graph_network":
                shown = [line.split()[-1] for line in output("nm", "-D", "--defined-only", str(path)).splitlines()]
                found += [f"{name}: shows {symbol}" for symbol in shown if not symbol.startswith("ppokit_")]
        elif path.suffix in {".a", ".lib"} and any(name_of_ours in data for name_of_ours in ENGINE_NAMES):
            found.append(f"{name}: holds the engine")
        elif path.suffix == ".a" and ".debug_info" in output("readelf", "-SW", str(path)):
            found.append(f"{name}: holds debug information")
    if system == "windows":
        found += windows_problems(folder, config)
    if product == "sdk":
        text = (SOURCES / "cmake" / "PublicHeaders.cmake").read_text(encoding="utf-8")
        public = set(re.findall(r"^\s+(ppokit/\S+?)\)?$", text, re.M))
        headers = {path.relative_to(folder / "include").as_posix() for path in (folder / "include" / "ppokit").rglob("*") if path.is_file()}
        found += [f"include/{name}: not the public headers" for name in sorted(public ^ headers)]
        # A dependency that would install itself with PPOStudio.
        ours = {"include": r"ppokit|nlohmann", "lib": r"cmake|(lib)?ppokit_\w+\.(a|lib)", "lib/cmake": "PPOStudio"}
        found += [f"{place}/{path.name}: not part of the SDK" for place, names in ours.items()
                  for path in sorted((folder / place).iterdir()) if not re.fullmatch(names, path.name)]
    return found


def windows_problems(folder, config):
    """The exports of the engine, and the runtime of Visual C++ (dumpbin of the developer prompt)."""
    found = []
    library = folder / "bin" / "ppokit_graph_network.dll"
    exports = re.findall(r"^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)", output("dumpbin", "/nologo", "/exports", str(library)), re.M)
    if not exports:
        found.append("ppokit_graph_network.dll: no export read")
    found += [f"ppokit_graph_network.dll: shows {name}" for name in exports if not name.lstrip("_").startswith("ppokit_")]
    beside = {path.name.lower() for path in (folder / "bin").iterdir()}
    for program in sorted((folder / "bin").glob("ppokit*")):
        needed = {name.lower() for name in re.findall(r"^\s+(\S+\.dll)\s*$", output("dumpbin", "/nologo", "/dependents", str(program)), re.M)}
        runtime = {name for name in needed if re.match(r"(msvcp|vcruntime|concrt)\d", name)}
        if config == "release":
            found += [f"{program.name}: needs {name}, not in the package" for name in sorted(runtime - beside)]
    if config == "debug" and any(re.match(r"(msvcp|vcruntime|ucrtbase)\S*d\.dll", name) for name in beside):
        found.append("the Debug runtime of Visual C++ may not be given away")
    return found


def archive(folder, system, out):
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    if system == "windows":
        target = out / f"{folder.name}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as package:
            for path in files:
                package.write(path, path.relative_to(folder.parent).as_posix())
        return target
    target = out / f"{folder.name}.tar.gz"

    def anonymous(entry):
        entry.uid = entry.gid = 0
        entry.uname = entry.gname = ""
        program = entry.name.startswith(f"{folder.name}/bin/ppokit-")
        entry.mode = 0o755 if program else 0o644
        return entry

    with tarfile.open(target, "w:gz", compresslevel=9) as package:
        for path in files:
            package.add(path, path.relative_to(folder.parent).as_posix(), filter=anonymous)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", type=pathlib.Path, required=True)
    parser.add_argument("--os", choices=["linux", "windows"], required=True)
    parser.add_argument("--arch", choices=["x64", "x86"], required=True)
    parser.add_argument("--config", choices=["release", "debug"], required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--forbid", action="append", default=[], help="a text that no file may hold")
    arguments = parser.parse_args()
    version = version_of_the_sources()
    arguments.out.mkdir(parents=True, exist_ok=True)
    work = arguments.out / "work"
    shutil.rmtree(work, ignore_errors=True)
    failed = False
    for product in ("runtime", "sdk"):
        folder = work / f"ppostudio-{product}-{version}-{arguments.os}-{arguments.arch}-{arguments.config}"
        lay_out(arguments.install, folder, product, arguments.os, arguments.arch, arguments.config)
        text = readme(product, arguments.os, arguments.arch, arguments.config, version)
        (folder / "README.txt").write_text(text, encoding="utf-8", newline="\r\n" if arguments.os == "windows" else "\n")
        document = sbom.bill(product, arguments.os, arguments.arch, arguments.config, version)
        (folder / "share" / "doc" / "PPOStudio" / "sbom.spdx.json").write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        problems = problems_in(folder, product, arguments.os, arguments.config, arguments.forbid)
        for problem in problems[:40]:
            print(f"{folder.name}: {problem}", file=sys.stderr)
        if problems:
            failed = True
            continue
        target = archive(folder, arguments.os, arguments.out)
        entry = {"product": product, "os": arguments.os, "arch": arguments.arch, "config": arguments.config, "version": version,
                 "file": target.name, "size": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        (arguments.out / f"{target.name}.json").write_text(json.dumps(entry) + "\n", encoding="utf-8")
        print(f"{target.name}: {entry['size'] / 1e6:.1f} MB")
    shutil.rmtree(work)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
