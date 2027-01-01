#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Checks that the CMakeLists.txt keep the rules of AGENTS.md ("CMake: one CMakeLists.txt per folder").

    python3 tests/cmake_rules.py [--self-test]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Not built with PPOStudio: the examples that the reader builds alone, and the text of the templates.
APART = tuple(f"examples/{name}/" for name in ("apex", "booster", "cart", "catch", "conveyor", "flappy", "flappyteam", "lander", "plates",
                                                "starbot", "starteam", "storm", "tanks", "walker")) + ("examples/pong/c/", "Tools/new/templates/")
SOURCE = (".c", ".cpp")
# A source that the build writes: the name of its folder is a variable of this list.
GENERATED = re.compile(r"\$\{(CMAKE_CURRENT_BINARY_DIR|project|_reach_data)\}/[^/]+")
# Commands that change every target declared after them. What is for the whole build is in cmake/, nowhere else.
FOR_ALL = {"include_directories": "target_include_directories", "link_libraries": "target_link_libraries",
           "link_directories": "target_link_directories", "add_definitions": "target_compile_definitions",
           "add_compile_definitions": "target_compile_definitions", "add_compile_options": "target_compile_options",
           "add_link_options": "target_link_options"}
TESTS = ("ppokit_add_test", "ppokit_add_command_test")
SETTINGS = re.compile(r"CMAKE_(C|CXX)_(STANDARD\w*|EXTENSIONS|FLAGS\w*)|CMAKE_(RUNTIME|LIBRARY|ARCHIVE)_OUTPUT_DIRECTORY"
                      r"|CMAKE_POSITION_INDEPENDENT_CODE|BUILD_SHARED_LIBS")


def commands(text):
    """The commands of a CMake file, without its comments: (name in lower case, arguments)."""
    text = re.sub(r'("(?:\\.|[^"\\])*")|#[^\n]*', lambda found: found.group(1) or "", text)
    start = 0
    while True:
        found = re.compile(r"\b([A-Za-z_]\w*)\s*\(").search(text, start)
        if not found:
            return
        depth, end, quoted = 1, found.end(), False
        while depth and end < len(text):
            if text[end] == '"' and text[end - 1] != "\\":
                quoted = not quoted
            elif not quoted:
                depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        arguments = [word.strip('"') for word in re.findall(r'"(?:\\.|[^"\\])*"|[^\s"]+', text[found.end():end - 1])]
        yield found.group(1).lower(), arguments
        start = end


def problems(path, text, sources=(), aliases={}):
    """What `path`, relative to the sources, does against the rules. `sources`: the C and C++ files of its folder.
    `aliases`: the namespaced name of each library that has one."""
    shared = path.startswith("cmake/")
    named = set()
    for command, arguments in commands(text):
        if command in FOR_ALL and not shared:
            yield f"{path}: {command} changes every target that follows: use {FOR_ALL[command]}"
        if command == "set" and arguments and SETTINGS.fullmatch(arguments[0]) and not shared:
            yield f"{path}: {arguments[0]} is for the whole build: cmake/CompilerOptions.cmake, or a property of the target"
        if command in ("string", "list") and len(arguments) > 1 and arguments[0] in ("APPEND", "PREPEND", "REPLACE", "REMOVE_ITEM") \
                and any(SETTINGS.fullmatch(word) for word in arguments[1:]) and not shared:
            yield f"{path}: {command}({arguments[0]}) changes the flags of the whole build: use target_compile_options"
        if command in ("set_property", "set_directory_properties") and not shared \
                and (command != "set_property" or arguments[:1] == ["DIRECTORY"]) \
                and {"COMPILE_OPTIONS", "COMPILE_DEFINITIONS", "INCLUDE_DIRECTORIES", "LINK_LIBRARIES", "LINK_OPTIONS"} & set(arguments):
            yield f"{path}: {command} changes every target of the folder: set the option on the target"
        if command == "target_link_libraries":
            for word in arguments[1:]:
                if word in aliases:
                    yield f"{path}: link {aliases[word]}, not {word}: a wrong name then stops the configuration"
        if command in TESTS and path.endswith("CMakeLists.txt") and "tests" not in path.split("/"):
            yield f"{path}: a test is in the tests folder of its product"
        if command == "set" and "CACHE" in arguments and "FORCE" in arguments:
            yield f"{path}: set({arguments[0]} ... FORCE) erases the choice of the user"
        if command == "file" and arguments and arguments[0].startswith("GLOB") and not shared \
                and any(word.endswith(SOURCE + (".hpp", ".h", "*")) for word in arguments):
            yield f"{path}: file({arguments[0]}) of sources: name each file, or a new one is not built"
        if command == "target_include_directories" and any("PROJECT_SOURCE_DIR" in word or ".." in word for word in arguments):
            yield f"{path}: the headers of another folder come with its library: link it"
        if command == "add_test" and path != "tests/cmake/TestSupport.cmake":
            yield f"{path}: declare a test with ppokit_add_test or ppokit_add_command_test"
        if any("CMAKE_SOURCE_DIR" in word for word in arguments) and not shared:
            yield f"{path}: CMAKE_SOURCE_DIR is the project of the user when PPOStudio is inside it: use PROJECT_SOURCE_DIR"
        for word in arguments:
            if not word.endswith(SOURCE) or not path.endswith("CMakeLists.txt"):
                continue
            if "/" in word and not GENERATED.fullmatch(word):
                yield f"{path}: {word} is in another folder: it belongs to the CMakeLists.txt of that folder"
            if command not in ("set_source_files_properties", "set_property"):
                named.add(word)
    for name in sorted(set(sources) - named):
        yield f"{path}: {name} is in the folder and is not built"


def self_test():
    folder = "Tools/run/CMakeLists.txt"
    wrong = [
        ("include_directories(a)", ()), ("link_libraries(PPOKit::Engine)", ()), ("add_compile_options(-O3)", ()),
        ("set(CMAKE_CXX_STANDARD 20)", ()), ('set(X ON CACHE BOOL "" FORCE)', ()), ('file(GLOB files "*.cpp")', ()),
        ("target_include_directories(a PRIVATE ../other)", ()), ("add_test(NAME a COMMAND a)", ()),
        ("add_library(a ${CMAKE_SOURCE_DIR}/x)", ()), ("add_library(a sub/a.cpp)", ("sub/a.cpp",)),
        ('target_sources(a PRIVATE "${_run}/a.cpp")', ()), ("add_library(a a.cpp)", ("a.cpp", "b.cpp")),
        ('string(APPEND CMAKE_CXX_FLAGS " -O3")', ()), ("list(APPEND CMAKE_CXX_FLAGS -O3)", ()),
        ("set_property(DIRECTORY APPEND PROPERTY COMPILE_OPTIONS -O3)", ()), ("target_link_libraries(a PRIVATE real)", ()),
        ("ppokit_add_test(a SOURCES a.cpp)", ("a.cpp",)),
        ("add_library(a a.cpp)\nset_source_files_properties(b.cpp PROPERTIES X 1)", ("a.cpp", "b.cpp")),
        ("# b.cpp\nadd_library(a a.cpp)", ("a.cpp", "b.cpp")),
    ]
    right = [
        ("# include_directories(a)\nadd_library(a a.cpp\n    b.cpp)", ("a.cpp", "b.cpp")),
        ('add_library(a "${CMAKE_CURRENT_BINARY_DIR}/a.cpp")', ()),
        ('target_include_directories(a PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")', ()),
        ("target_link_libraries(real PRIVATE PPOKit::Real)", ()),
        ('set(X ON CACHE BOOL "what it does")', ()),
    ]
    aliases = {"real": "PPOKit::Real"}
    for text, sources in wrong:
        assert list(problems(folder, text, sources, aliases)), f"something forbidden passes: {text}"
    for text, sources in right:
        assert not list(problems(folder, text, sources, aliases)), f"something allowed is refused: {text}"


def ours(path):
    return not path.startswith(APART) and not any(part.startswith((".", "build")) for part in path.split("/")[:-1])


def main():
    self_test()
    if "--self-test" in sys.argv:
        return 0
    # The folders of the sources: a build folder inside them is not ours.
    tops = [ROOT / name for name in ("cmake", "docs", "Distributed", "examples", "PPOKit", "Studio", "Tools", "Viewer", "tests")]
    files = [ROOT / "CMakeLists.txt"] + [file for top in tops for file in sorted(top.rglob("*")) if file.is_file()]
    names = {file.relative_to(ROOT).as_posix(): file for file in files}
    names = {name: file for name, file in names.items() if ours(name)}
    folders = {}
    for name in names:
        if name.endswith(SOURCE):
            folder, _, file = name.rpartition("/")
            folders.setdefault(folder, []).append(file)
    found = [f"{folder}: no CMakeLists.txt builds {', '.join(sources)}" for folder, sources in folders.items()
             if f"{folder}/CMakeLists.txt" not in names]
    aliases = {}
    for name, file in names.items():
        if file.name == "CMakeLists.txt":
            aliases.update({words[2]: words[0] for command, words in commands(file.read_text(encoding="utf-8"))
                            if command == "add_library" and words[1:2] == ["ALIAS"] and "$" not in words[2]})
    checked = 0
    for name, file in names.items():
        if file.name == "CMakeLists.txt" or name in ("tests/cmake/TestSupport.cmake", "PPOKit/cmake/PPOKitTask.cmake", "Tools/new/Templates.cmake") or re.fullmatch(r"cmake/\w+\.cmake", name):
            checked += 1
            found += problems(name, file.read_text(encoding="utf-8"), folders.get(name.rpartition("/")[0], ()) if file.name == "CMakeLists.txt" else (), aliases)
    for line in found:
        print(line)
    print(f"{checked} CMake files checked, {len(found)} against the rules (AGENTS.md, CMake)")
    return 1 if found or checked < 50 else 0


if __name__ == "__main__":
    sys.exit(main())
