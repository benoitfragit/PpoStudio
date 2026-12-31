#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Gives the sixteen packages of a version to the website: python3 packaging/publish.py DIR [--check [--release-only]]

1. checks that DIR holds the sixteen archives, that each is the file of its catalog entry, and that the audit passed;
2. creates the release v<version> of ppostudio-production with them (a draft until every file is there);
3. replaces site/quality.json, the results of the audit, then site/releases.json there: the site then offers this version,
   and no older one.

It needs the GitHub CLI, with GH_TOKEN allowed to write the contents of ppostudio-production. After a failure, "Re-run
failed jobs" finishes the work with the same archives: a published release is never changed. --check stops after 1. With
--release-only, it asks for the eight Release archives, all that a pull request builds: they are never published.
"""

import argparse
import base64
import hashlib
import itertools
import json
import pathlib
import subprocess

from package import SOURCES, version_of_the_sources

REPOSITORY = "benoitfragit/ppostudio-production"
CATALOG = f"repos/{REPOSITORY}/contents/site/releases.json"
QUALITY = f"repos/{REPOSITORY}/contents/site/quality.json"


def gh(*arguments, given=None, may_fail=False):
    done = subprocess.run(["gh", *arguments], input=given, capture_output=True, text=True)
    if done.returncode and not may_fail:
        raise SystemExit(f"gh {' '.join(map(str, arguments[:4]))}: {done.stderr.strip()}")
    return done.stdout if done.returncode == 0 else None


def packages_in(folder, version, configs):
    """The catalog entries, in the order the site shows them."""
    entries = []
    for product, system, arch, config in itertools.product(("runtime", "sdk"), ("windows", "linux"), ("x64", "x86"), configs):
        extension = "zip" if system == "windows" else "tar.gz"
        file = folder / f"ppostudio-{product}-{version}-{system}-{arch}-{config}.{extension}"
        if not file.is_file():
            raise SystemExit(f"{file.name} is missing: nothing is published")
        entry = json.loads(pathlib.Path(f"{file}.json").read_text(encoding="utf-8"))
        expected = {"product": product, "os": system, "arch": arch, "config": config, "version": version, "file": file.name,
                    "size": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
        if entry != expected:
            raise SystemExit(f"{file.name} is not the file of its entry: nothing is published")
        entries.append(entry)
    return entries


def audit_in(folder, version):
    """The results of the audit of these packages, as the site shows them."""
    file = folder / "quality.json"
    if not file.is_file():
        raise SystemExit("quality.json is missing, the packages were not audited: nothing is published")
    text = file.read_text(encoding="utf-8")
    result = json.loads(text)
    if result["version"] != version or not result["passed"]:
        raise SystemExit(f"quality.json is not the audit passed by {version}: nothing is published")
    return text


def refuse_older(version):
    """A version of the past, started again, must not take the place of the one people download."""
    catalog = json.loads(base64.b64decode(json.loads(gh("api", CATALOG))["content"]))
    offered = [package["version"] for package in catalog["packages"]]
    if offered and numbers(offered[0]) > numbers(version):
        raise SystemExit(f"the site offers {offered[0]}, newer than {version}: nothing is published")


def publish_release(folder, version, entries):
    tag = f"v{version}"
    # Drafts have no tag yet: they are found in the list.
    known = json.loads(gh("api", f"repos/{REPOSITORY}/releases?per_page=100"))
    release = next((release for release in known if release["tag_name"] == tag), None)
    if release and not release["draft"]:
        published = {asset["name"]: asset["size"] for asset in release["assets"]}
        if any(published.get(entry["file"]) != entry["size"] for entry in entries):
            raise SystemExit(f"{tag} is already published with other files: give the new packages a new version")
        for entry in entries:
            digest = next(asset.get("digest") for asset in release["assets"] if asset["name"] == entry["file"])
            if digest and digest != f"sha256:{entry['sha256']}":
                raise SystemExit(f"{tag} is already published with another {entry['file']}: give the new packages a new version")
        print(f"{tag} is already published")
        return
    notes = SOURCES / "docs" / "releases" / f"{version}.md"
    if not release:
        gh("release", "create", tag, "--repo", REPOSITORY, "--draft", "--title", f"PPOStudio {version}", "--notes-file", str(notes))
    files = [str(folder / entry["file"]) for entry in entries]
    gh("release", "upload", tag, "--repo", REPOSITORY, "--clobber", *files)
    # What GitHub holds, before anyone can download it: an immutable release cannot be corrected afterwards.
    known = json.loads(gh("api", f"repos/{REPOSITORY}/releases?per_page=100"))
    release = next(release for release in known if release["tag_name"] == tag and release["draft"])
    held = {asset["name"]: asset.get("digest") for asset in release["assets"]}
    if held != {entry["file"]: f"sha256:{entry['sha256']}" for entry in entries}:
        raise SystemExit(f"the files of the draft {tag} are not the sixteen packages: it stays a draft")
    gh("release", "edit", tag, "--repo", REPOSITORY, "--draft=false", "--latest")
    print(f"{tag} published, {len(files)} files")


def numbers(version):
    return [int(number) for number in version.split(".")]


def replace(address, text, message):
    """Puts a file of the site; False when it holds that already."""
    current = gh("api", address, may_fail=True)
    change = {"message": message, "content": base64.b64encode(text.encode()).decode()}
    if current:
        current = json.loads(current)
        if base64.b64decode(current["content"]).decode("utf-8") == text:
            return False
        change["sha"] = current["sha"]
    gh("api", "-X", "PUT", address, "--input", "-", given=json.dumps(change))
    return True


def publish_catalog(version, entries):
    lines = ",\n".join(f"  {json.dumps(entry)}" for entry in entries)
    catalog = f'{{"schema": 2, "packages": [\n{lines}\n]}}\n'
    replaced = replace(CATALOG, catalog, f"Offer PPOStudio {version}")
    print("the catalog of the site is replaced" if replaced else "the site already offers this version")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--release-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.release_only and not arguments.check:
        parser.error("--release-only goes with --check: only the sixteen packages are published")
    version = version_of_the_sources()
    entries = packages_in(arguments.folder, version, ("release",) if arguments.release_only else ("release", "debug"))
    quality = audit_in(arguments.folder, version)
    print(f"the {len(entries)} packages of {version} are complete, and passed the audit")
    if not arguments.check:
        refuse_older(version)
        publish_release(arguments.folder, version, entries)
        replace(QUALITY, quality, f"Show the audit of PPOStudio {version}")
        publish_catalog(version, entries)


if __name__ == "__main__":
    main()
