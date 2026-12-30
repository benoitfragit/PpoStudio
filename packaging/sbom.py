#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The software bill of materials of a package: what others wrote and PPOStudio contains, in SPDX 2.3 (ISO/IEC 5962).

  python3 packaging/sbom.py --product runtime|sdk --os linux|windows --arch x64 --config release --out sbom.spdx.json

The versions come from cmake/Dependencies.cmake and THIRD_PARTY_NOTICES.md. A dependency added there and not here stops the packaging.
"""

import argparse
import datetime
import json
import os
import pathlib
import re
import subprocess
import uuid

SOURCES = pathlib.Path(__file__).resolve().parent.parent
SITE = "https://benoitfragit.github.io/ppostudio-production/"
NOTICES = "Files of its copy bundled in {}, which carry their notices. See THIRD_PARTY_NOTICES.md."

# FetchContent name: (name, supplier, licence, copyright). rltools serves the tests: no package holds it.
FETCHED = {
    "json": ("nlohmann/json", "Person: Niels Lohmann", "MIT", "Copyright (c) 2013-2025 Niels Lohmann"),
    "sodium": ("libsodium", "Person: Frank Denis", "ISC", "Copyright (c) 2013-2026 Frank Denis"),
    "imgui": ("Dear ImGui", "Person: Omar Cornut", "MIT", "Copyright (c) 2014-2025 Omar Cornut"),
    "implot": ("ImPlot", "Person: Evan Pezent", "MIT", "Copyright (c) 2020 Evan Pezent"),
    "imnodes": ("imnodes", "Person: Johann Muszynski", "MIT", "Copyright (c) 2019 Johann Muszynski"),
    "raylib": ("raylib", "Person: Ramon Santamaria", "Zlib", "Copyright (c) 2013-2024 Ramon Santamaria (@raysan5)"),
    "rlimgui": ("rlImGui", "Person: Jeffery Myers", "Zlib", "Copyright (c) 2020-2021 Jeffery Myers"),
}
NOT_SHIPPED = {"rltools"}
# Bundled in the sources of a dependency: (name, supplier, licence, copyright, inside).
BUNDLED = [
    ("GLFW", "Organization: GLFW", "Zlib", "Copyright (c) 2002-2006 Marcus Geelnard, 2006-2019 Camilla Löwy", "raylib"),
    ("glad", "Person: David Herberth", "MIT AND Apache-2.0", "David Herberth; The Khronos Group Inc.", "raylib"),
    ("stb", "Person: Sean Barrett", "MIT", "Copyright (c) 2017 Sean Barrett", "raylib"),
    ("stb", "Person: Sean Barrett", "MIT", "Copyright (c) 2017 Sean Barrett", "imgui"),
    ("msf_gif", "Person: Miles Fogle", "MIT", "Miles Fogle", "raylib"),
    ("sinfl and sdefl", "Person: Micha Mettke", "MIT", "Micha Mettke", "raylib"),
    ("qoi", "Person: Dominic Szablewski", "MIT", "Dominic Szablewski", "raylib"),
    ("rprand and rl_gputex", "Person: Ramon Santamaria", "Zlib", "Ramon Santamaria", "raylib"),
    ("cgltf", "Person: Johannes Kuhlmann", "MIT", "Johannes Kuhlmann; Serge A. Zaitsev", "raylib"),
    ("tinyobj_loader_c", "Person: Syoyo Fujita", "MIT", "Syoyo Fujita and many contributors", "raylib"),
    ("par_shapes", "Person: Philip Rideout", "MIT", "Philip Rideout", "raylib"),
    ("vox_loader", "Person: Johann Nadalutti", "MIT", "Johann Nadalutti", "raylib"),
    ("m3d", "Person: bzt", "MIT", "bzt (bztsrc@gitlab)", "raylib"),
]


def fetched():
    """The address and the version of each dependency: a Git repository and its tag, or the archive of a release."""
    text = (SOURCES / "cmake" / "Dependencies.cmake").read_text(encoding="utf-8")
    found = {}
    for block in re.findall(r"FetchContent_Declare\((.*?)\)\s*$", text, re.S | re.M):
        name = block.split()[0]
        archive = re.search(r"\sURL\s+(\S+/[a-z]+-([0-9.]+)\.tar\.gz)", block)
        if archive:
            found[name] = (archive.group(1), archive.group(2))
        else:
            address, tag = (re.search(rf"{key}\s+(\S+)", block).group(1) for key in ("GIT_REPOSITORY", "GIT_TAG"))
            found[name] = (f"git+{address}@{tag}", tag)
    if set(found) != set(FETCHED) | NOT_SHIPPED:
        raise SystemExit(f"sbom.py does not describe the dependencies of cmake/Dependencies.cmake: {sorted(set(found) ^ (set(FETCHED) | NOT_SHIPPED))}")
    return found


def identifier(*parts):
    return "SPDXRef-" + re.sub(r"[^A-Za-z0-9.-]+", "-", "-".join(parts)).strip("-")


def creation_time():
    """The date of the commit, so that the same sources give the same file."""
    stamp = os.environ.get("SOURCE_DATE_EPOCH")
    if stamp is None:
        done = subprocess.run(["git", "-C", str(SOURCES), "log", "-1", "--format=%ct"], capture_output=True, text=True)
        stamp = done.stdout.strip() if done.returncode == 0 else ""
    moment = datetime.datetime.fromtimestamp(int(stamp), datetime.timezone.utc) if stamp else datetime.datetime.now(datetime.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def bill(product, system, arch, config, version):
    name = f"ppostudio-{product}-{version}-{system}-{arch}-{config}"
    main = identifier("PPOStudio")
    packages = [{
        "name": "PPOStudio", "SPDXID": main, "versionInfo": version, "supplier": "Person: benoitfragit",
        "downloadLocation": SITE + "downloads.html", "packageFileName": name, "filesAnalyzed": False,
        "licenseConcluded": "PolyForm-Noncommercial-1.0.0", "licenseDeclared": "PolyForm-Noncommercial-1.0.0",
        "copyrightText": "Copyright 2026 benoitfragit", "primaryPackagePurpose": "APPLICATION"}]
    relations = [("SPDXRef-DOCUMENT", "DESCRIBES", main)]

    def add(title, supplier, licence, text, reference, version, where, parent, comment=None):
        package = {"name": title, "SPDXID": reference, "versionInfo": version, "supplier": supplier, "downloadLocation": where,
                   "filesAnalyzed": False, "licenseConcluded": licence, "licenseDeclared": licence, "copyrightText": text}
        if comment:
            package["comment"] = comment
        packages.append(package)
        relations.append((parent, "CONTAINS", reference))

    references = fetched()
    for key, (title, supplier, licence, text) in FETCHED.items():
        address, tag = references[key]
        add(title, supplier, licence, text, identifier(key), re.sub(r"^v(?=\d)", "", tag), address, main)
    for title, supplier, licence, text, parent in BUNDLED:
        host, (address, tag) = FETCHED[parent][0], references[parent]
        add(title, supplier, licence, text, identifier(parent, title), f"copy in {host} {tag}", address, identifier(parent),
            NOTICES.format(host))
    if system == "windows":
        add("dirent", "Person: Kevlin Henney", "NOASSERTION", "Kevlin Henney", identifier("raylib", "dirent"), "copy in raylib 5.5",
            references["raylib"][0], identifier("raylib"), NOTICES.format("raylib"))
        if config == "release":
            add("Microsoft Visual C++ runtime", "Organization: Microsoft Corporation", "NOASSERTION", "Microsoft Corporation",
                identifier("msvc-runtime"), "14 (Visual Studio 2022)", "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist",
                main, "Redistributed under the licence terms of Microsoft Visual Studio.")
    # The same content always has the same name.
    content = json.dumps([packages, relations], sort_keys=True)
    return {
        "spdxVersion": "SPDX-2.3", "dataLicense": "CC0-1.0", "SPDXID": "SPDXRef-DOCUMENT", "name": name,
        "documentNamespace": f"{SITE}sbom/{name}-{uuid.uuid5(uuid.NAMESPACE_URL, content)}",
        "creationInfo": {"created": creation_time(), "creators": ["Person: benoitfragit", f"Tool: ppostudio-sbom-{version}"]},
        "packages": packages,
        "relationships": [{"spdxElementId": one, "relationshipType": kind, "relatedSpdxElement": other} for one, kind, other in relations]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product", choices=["runtime", "sdk"], default="sdk")
    parser.add_argument("--os", choices=["linux", "windows"], default="linux")
    parser.add_argument("--arch", choices=["x64", "x86"], default="x64")
    parser.add_argument("--config", choices=["release", "debug"], default="release")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    version = re.search(r"^project\(PPOStudio VERSION ([0-9.]+)", (SOURCES / "CMakeLists.txt").read_text(encoding="utf-8"), re.M).group(1)
    document = bill(arguments.product, arguments.os, arguments.arch, arguments.config, version)
    arguments.out.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
