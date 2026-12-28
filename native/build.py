"""Compile the C++ modules into one library that raytracer/native.py loads.

    python native/build.py

Needs a C++ compiler: g++ (on Windows from MSYS2) or clang++.
Set the CXX environment variable to use a particular one.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raytracer.native import LIBRARY, SOURCE_DIR, NativeUnavailable, load, source_id

WINDOWS = sys.platform == "win32"
# Usual places of MSYS2, which does not add itself to PATH
MSYS2 = [Path(drive) / "msys64" / kind / "bin" for drive in ("C:/", "D:/") for kind in ("ucrt64", "mingw64")]


def find_compiler():
    if os.environ.get("CXX"):
        return shutil.which(os.environ["CXX"])
    for name in ("g++", "clang++"):
        if found := shutil.which(name):
            return found
    if WINDOWS:
        for folder in MSYS2:
            if (folder / "g++.exe").exists():
                return str(folder / "g++.exe")
    return None


def command(compiler, output):
    sources = [str(SOURCE_DIR / name) for name in ("bvh.cpp", "tracer.cpp")]
    define = f'RT_SOURCE_ID="{source_id()}"'
    if WINDOWS:
        # -static: the library then needs no other compiler files to run. The second option is
        # for g++ only: on Windows it can put AVX values at addresses that crash normal AVX moves
        system = ["-static"] + ([] if "clang" in Path(compiler).stem else ["-Wa,-muse-unaligned-vector-move"])
    else:
        system = ["-fPIC", "-pthread"]
    return [compiler, "-O3", "-mavx2", "-mfma", "-std=c++17", "-fno-math-errno", "-fno-trapping-math",
            "-Wall", "-Wextra", "-fvisibility=hidden", "-shared",
            *system, "-D" + define, *sources, "-o", str(output)]


def main():
    compiler = find_compiler()
    if compiler is None:
        print("No C++ compiler found. Install g++ (Windows: https://www.msys2.org), or set CXX to one.")
        if os.environ.get("CXX"):
            print(f"CXX is set to {os.environ['CXX']}, which was not found.")
        return 1
    LIBRARY.parent.mkdir(exist_ok=True)
    # Built under another name first, so a failed build leaves the old library in place
    fresh = LIBRARY.with_name("new_" + LIBRARY.name)
    print(f"Compiling with {compiler}")
    # The compiler's own folder must be on PATH, or g++ cannot find its DLLs
    env = dict(os.environ, PATH=str(Path(compiler).parent) + os.pathsep + os.environ.get("PATH", ""))
    if subprocess.run(command(compiler, fresh), env=env).returncode != 0:
        print("Compiling failed.")
        return 1
    try:
        os.replace(fresh, LIBRARY)
    except PermissionError:
        print(f"Can't replace {LIBRARY}: a running render is using it. Close it and try again.")
        return 1
    try:
        load()
    except NativeUnavailable as reason:
        print(f"Compiled, but it can't be used: {reason}")
        return 1
    print(f"Done: {LIBRARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
