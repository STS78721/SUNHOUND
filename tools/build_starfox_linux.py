"""Build the 100% Pure-Rust SteelTemple Star Fox (Switch 2 — PC) Linux / Steam Deck AppImage.

Usage (on Linux x86_64 with Rust stable 1.85+, cmake, meson, nasm, make, pkg-config, binutils):
    python3 tools/build_starfox_linux.py [--out build/release-starfox-linux] [--skip-appimage]

Emits into <out>/:
  - SteelTemple-StarFox-<ver>-x86_64.AppImage
  - SteelTemple-StarFox-<ver>-x86_64.AppImage.sha256

Architecture:
  - 100% Pure-Rust inside the AppImage: zero Python runtime, zero .py scripts, zero .NET, zero Tcl/Tk.
  - Native Rust binaries (StarFoxLauncher, bin/st-recomp, bin/ns2_xlate) and all C/C++ runtime components
    (libstarfoxrt.a, SDL3 3.4.18, dav1d, zstd, LGPL FFmpeg 7.1 H.264) are built against the pinned
    Steam Runtime 3 "sniper" SDK sysroot (glibc 2.31), so the AppImage and locally-compiled starfox binary
    run cleanly on SteamOS / Steam Deck (Gaming Mode & Desktop Mode) and modern Linux distros.
  - Builds libstarfoxrt.a WITHOUT requiring copyrighted game files or generated/.
  - Runs Zero-Fault gates before packing: strict allowlist + check_content, 0 Python / 0 .NET check,
    title.json <-> expected-starfox102.json module & version parity, readelf glibc floor + libSDL3.so.0
    DT_NEEDED audit, isolated env -i CLI & ns2_xlate --probe-nvn2-c0 & AppRun --selftest smokes,
    and a full synthetic C + libstarfoxrt.a link gate using the AppImage's own Clang + pruned Sniper sysroot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_game  # noqa: E402
import check_content  # noqa: E402

LLVM_VERSION = "23.1.4"
LLVM_MAJOR = LLVM_VERSION.split(".")[0]
SNIPER = "3.0.20261021.266025"
SNIPER_URL = "https://repo.steampowered.com/steamrt-images-sniper/snapshots"

PINS: dict[str, tuple[str, str]] = {
    "llvm-linux": (
        f"https://github.com/llvm/llvm-project/releases/download/llvmorg-{LLVM_VERSION}/"
        f"LLVM-{LLVM_VERSION}-Linux-X64.tar.xz",
        "25d814fda50d5fb0084b42be09605d8b1595d49d5e2e03a3345d7e112ff6f9f3",
    ),
    "llvm-license": (
        f"https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-{LLVM_VERSION}/llvm/LICENSE.TXT",
        "8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee",
    ),
    "sniper-sdk": (
        f"{SNIPER_URL}/{SNIPER}/com.valvesoftware.SteamRuntime.Sdk-amd64%2Ci386-sniper-sysroot.tar.gz",
        "8f71947035f97925a311b2ed753f22efcf2f13d6f1631945b8e537f8903ce2cf",
    ),
    "sdl3-src": (
        "https://github.com/libsdl-org/SDL/releases/download/release-3.4.18/SDL3-3.4.18.tar.gz",
        "9c75cf16330322c217dedd2e0609f1124f1b54b8633e763467b4684d0f4334a3",
    ),
    "zstd-src": (
        "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz",
        "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3",
    ),
    "dav1d-src": (
        "https://downloads.videolan.org/pub/videolan/dav1d/1.5.1/dav1d-1.5.1.tar.xz",
        "401813f1f89fa8fd4295805aa5284d9aed9bc7fc1fdbe554af4292f64cbabe21",
    ),
    "ffmpeg-src": (
        "https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz",
        "40973d44970dbc83ef302b0609f2e74982be2d85916dd2ee7472d30678a7abe6",
    ),
    "vulkan-headers-src": (
        "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.4.363.tar.gz",
        "cbaf687d3c59b9666fe080e7f8396b6b4f4d344a768ee6b337c59852f4526b68",
    ),
    "vma-header": build_game.VMA_FETCH,
    "ninja-linux": (
        "https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-linux.zip",
        "5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6",
    ),
    "appimagetool": (
        "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage",
        "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0",
    ),
    "appimage-runtime": (
        "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64",
        "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d",
    ),
    "ffx-vk-linux": (
        "https://github.com/DuIslingr/ffx-vk-linux/archive/e1d5a415ed78dd5db7c6d00258d06acccb424307.tar.gz",
        "99d52fc6e29edcdc7774e71c653de2155c0c2955454b52f83612ad4903eb7b06",
    ),
    "ffx-loader-vk-dll": (
        "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/"
        "7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/signedbin/amd_fidelityfx_loader_vk.dll",
        "38a56a01fb3565c0757d9f5c1e4e69de4b65e5f2e5769b323b200dc1f142bab9",
    ),
    "ffx-upscaler-vk-dll": (
        "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/"
        "7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_vk.dll",
        "4a7e895af6e0b615d40a84d59eb8c2b1054ad91cdd0c739567940270d51bdab7",
    ),
    "ffx-license": (
        "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/"
        "7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/docs/license.md",
        "32357259b965d6a8001e9e508ba60eda6034027c5923a7d226ffbaff813c2bfb",
    ),
}

LLVM_MEMBERS = [
    f"bin/clang-{LLVM_MAJOR}",
    "bin/clang",
    "bin/clang++",
    "bin/lld",
    "bin/ld.lld",
    "bin/llvm-ar",
    "bin/llvm-ranlib",
    "bin/llvm-nm",
    "bin/llvm-objcopy",
    "bin/llvm-strip",
    f"lib/clang/{LLVM_MAJOR}/include",
]

SNIPER_MEMBERS = [
    "usr/include",
    "usr/share/pkgconfig",
    "usr/share/wayland-protocols",
    "usr/bin/wayland-scanner",
    "usr/lib/x86_64-linux-gnu",
    "usr/lib/gcc/x86_64-linux-gnu",
    "lib/x86_64-linux-gnu",
    "lib64",
    "usr/share/doc/libopus0",
    "usr/share/doc/libvpx6",
    "usr/share/doc/libc6",
    "usr/share/doc/gcc-10-base",
    "usr/share/doc/libvulkan1",
]

GLIBC_LIBS = ["c", "m", "mvec", "dl", "pthread", "rt", "util"]
GCC_LIBS = {"libgcc.a", "libgcc_eh.a", "libgcc_s.so", "libstdc++.a", "libsupc++.a"}
RELEASE_LIBS = [
    "-lvulkan",
    "-lSDL3",
    "-l:libopus.a",
    "-l:libvpx.a",
    "-l:libdav1d.a",
    "-l:libzstd.a",
    "-l:libstdc++.a",
    "-lm",
    "-lpthread",
    "-ldl",
]
SDL_ALLOWED_NEEDED = {
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "ld-linux-x86-64.so.2",
}

GLIBC_FLOOR_TOOLS = (2, 34)
GLIBC_FLOOR_RUNTIME = (2, 31)

APPRUN = """#!/bin/sh
set -eu
HERE="$(dirname "$(readlink -f "$0")")"
export ST_BUNDLE_DIR="$HERE"
export STARFOX_BUNDLE_DIR="$HERE"
export STARFOX_DATA_DIR="${STARFOX_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/SteelTemple-StarFox}"
exec "$HERE/StarFoxLauncher" "$@"
"""

DESKTOP = """[Desktop Entry]
Type=Application
Name=SteelTemple Star Fox
Comment=Breath of the Wild - Switch 2 Edition PC Launcher and Setup Hub
Exec=AppRun
Icon=steeltemple-starfox
StartupWMClass=sunhound-launcher
Categories=Game;
Terminal=false
"""


def read_version() -> str:
    tjson = ROOT / "titles" / "sunhound.json"
    if tjson.is_file():
        data = json.loads(tjson.read_text(encoding="utf-8"))
        pv = str(data.get("port_version") or "").strip()
        if pv:
            return pv
    vfile = ROOT / "VERSION"
    if vfile.is_file():
        txt = vfile.read_text(encoding="utf-8-sig").strip()
        if txt:
            return txt.splitlines()[0].strip()
    return "0.2.2"


def version_slug(ver: str) -> str:
    return "-".join(ver.split())


def mib(n: int) -> str:
    return f"{n / (1 << 20):.1f} MiB"


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def run(cmd: list[str | Path], **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, dl_dir: Path) -> Path:
    url, want_sha = PINS[name]
    dl_dir.mkdir(parents=True, exist_ok=True)
    fname = url.rsplit("/", 1)[-1].replace("%2B", "+").replace("%2C", ",")
    if name in ("llvm-license", "vma-header", "vulkan-headers-src"):
        fname = f"{name}-{fname}"
    dst = dl_dir / fname
    if dst.is_file():
        if sha256_file(dst) == want_sha:
            return dst
        dst.unlink()
    print(f"Downloading {name} -> {dst}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SteelTemple-StarFox-LinuxBuilder/2.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    got = sha256_file(tmp)
    if got != want_sha:
        tmp.unlink(missing_ok=True)
        sys.exit(f"{name} SHA-256 mismatch: got {got}, expected {want_sha}")
    tmp.replace(dst)
    return dst


def tar_extract(name: str, dl_dir: Path, dest: Path, members: list[str] | None = None, strip: int = 0) -> Path:
    stamp = dest / ".unpacked"
    if stamp.is_file():
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    archive = fetch(name, dl_dir)
    cmd: list[str | Path] = ["tar", "-xf", archive, "-C", dest]
    if strip:
        cmd.append(f"--strip-components={strip}")
    if members:
        cmd += ["--wildcards", "--no-wildcards-match-slash", *members]
    t0 = time.time()
    run(cmd)
    print(f"{name}: unpacked in {time.time() - t0:.1f} s")
    stamp.write_text("", encoding="utf-8")
    return dest


def strip_elfs(where: Path, strip_tool: Path) -> None:
    for p in sorted(where.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        try:
            with p.open("rb") as f:
                if f.read(4) != b"\x7fELF":
                    continue
            subprocess.run([str(strip_tool), "--strip-unneeded", str(p)], check=False, stderr=subprocess.DEVNULL)
        except OSError:
            continue


def sysroot_cc(llvm: Path, sysroot: Path) -> str:
    return f"{llvm / 'bin' / 'clang'} --target=x86_64-linux-gnu --sysroot={sysroot} -fuse-ld=lld"


def stage_llvm(appdir: Path, dl_dir: Path, work_dir: Path) -> Path:
    top = f"LLVM-{LLVM_VERSION}-Linux-X64"
    src = tar_extract("llvm-linux", dl_dir, work_dir / "llvm-linux", [f"{top}/{m}" for m in LLVM_MEMBERS], strip=1)
    dst = appdir / "llvm"
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(".unpacked"))
    strip_elfs(dst / "bin", dst / "bin" / "llvm-strip")
    r = subprocess.run([str(dst / "bin" / "clang"), "--version"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Staged clang failed to run:\n{r.stderr}")
    print(" ", r.stdout.splitlines()[0])
    return dst


def prepare_sniper_sysroot(dl_dir: Path, work_dir: Path) -> Path:
    root = work_dir / "sniper"
    if (root / ".relinked").is_file():
        return root
    tar_extract("sniper-sdk", dl_dir, root, SNIPER_MEMBERS)
    for p in root.rglob("*"):
        if p.is_symlink() and os.readlink(p).startswith("/"):
            target = root / os.readlink(p).lstrip("/")
            p.unlink()
            p.symlink_to(os.path.relpath(target, p.parent))
    sdk_lib = root / "usr" / "lib" / "x86_64-linux-gnu"
    for p in [*sdk_lib.glob("libSDL3.*"), *sdk_lib.glob("libSDL3_test.*"), sdk_lib / "pkgconfig" / "sdl3.pc"]:
        p.unlink(missing_ok=True)
    shutil.rmtree(root / "usr" / "include" / "SDL3", ignore_errors=True)
    (root / ".relinked").write_text("", encoding="utf-8")
    return root


def stage_ninja(appdir: Path, dl_dir: Path) -> Path:
    b = appdir / "bin"
    b.mkdir(parents=True, exist_ok=True)
    zpath = fetch("ninja-linux", dl_dir)
    dst = b / "ninja"
    with zipfile.ZipFile(zpath) as zf:
        dst.write_bytes(zf.read("ninja"))
    dst.chmod(0o755)
    r = subprocess.run([str(dst), "--version"], capture_output=True, text=True, check=True)
    print("  ninja OK:", r.stdout.strip())
    return dst


def build_rust_binaries(appdir: Path, llvm: Path, sysroot: Path, work_dir: Path) -> None:
    """Compile StarFoxLauncher, st-recomp, and Pure-Rust ns2_xlate against Steam Runtime 3 Sniper (glibc 2.31)."""
    linker_sh = work_dir / "sniper-rust-linker.sh"
    linker_sh.write_text(
        "#!/bin/sh\n"
        f'exec "{llvm / "bin" / "clang"}" --target=x86_64-linux-gnu --sysroot="{sysroot}" -fuse-ld=lld "$@"\n',
        encoding="utf-8",
    )
    linker_sh.chmod(0o755)

    cc_sh = work_dir / "sniper-rust-cc.sh"
    cc_sh.write_text(
        "#!/bin/sh\n"
        f'exec "{llvm / "bin" / "clang"}" --target=x86_64-linux-gnu --sysroot="{sysroot}" "$@"\n',
        encoding="utf-8",
    )
    cc_sh.chmod(0o755)

    env = dict(
        os.environ,
        CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=str(linker_sh),
        CC_x86_64_unknown_linux_gnu=str(cc_sh),
        AR_x86_64_unknown_linux_gnu=str(llvm / "bin" / "llvm-ar"),
    )
    run(
        [
            "cargo",
            "build",
            "--release",
            "--target",
            "x86_64-unknown-linux-gnu",
            "-p",
            "st-launcher",
            "-p",
            "st-cli",
            "-p",
            "st-sm86-spirv",
        ],
        cwd=ROOT,
        env=env,
    )

    rel_dir = ROOT / "target" / "x86_64-unknown-linux-gnu" / "release"
    bin_dst = appdir / "bin"
    bin_dst.mkdir(parents=True, exist_ok=True)

    launcher_dst = appdir / "StarFoxLauncher"
    shutil.copy2(rel_dir / "st-launcher", launcher_dst)
    launcher_dst.chmod(0o755)

    recomp_dst = bin_dst / "st-recomp"
    shutil.copy2(rel_dir / "st-recomp", recomp_dst)
    recomp_dst.chmod(0o755)

    xlate_dst = bin_dst / "ns2_xlate"
    shutil.copy2(rel_dir / "st-sm86-spirv", xlate_dst)
    xlate_dst.chmod(0o755)
    xlate_sha = sha256_file(xlate_dst)
    (bin_dst / "ns2_xlate.id").write_text(xlate_sha + "\n", encoding="utf-8")

    for font_name in ("Roboto-Medium.ttf", "LICENSE-Roboto.txt"):
        shutil.copy2(ROOT / "runtime" / "ui" / "fonts" / font_name, bin_dst / font_name)

    print(f"  StarFoxLauncher OK ({mib(launcher_dst.stat().st_size)})")
    print(f"  bin/st-recomp OK ({mib(recomp_dst.stat().st_size)})")
    print(f"  bin/ns2_xlate OK ({mib(xlate_dst.stat().st_size)}, id={xlate_sha[:16]})")


def build_sdl3(appdir: Path, llvm: Path, sysroot: Path, ninja: Path, dl_dir: Path, work_dir: Path) -> None:
    prefix = work_dir / "sdl3-install"
    so_out = prefix / "lib" / "libSDL3.so.0"
    if not so_out.is_file():
        src = tar_extract("sdl3-src", dl_dir, work_dir / "sdl3-src", strip=1)
        scanner = work_dir / "sniper-wayland-scanner.sh"
        scanner.write_text(
            "#!/bin/sh\n"
            f'LD_LIBRARY_PATH="{sysroot}/usr/lib/x86_64-linux-gnu:{sysroot}/lib/x86_64-linux-gnu" '
            f'exec "{sysroot}/usr/bin/wayland-scanner" "$@"\n',
            encoding="utf-8",
        )
        scanner.chmod(0o755)
        pc = [sysroot / "usr/lib/x86_64-linux-gnu/pkgconfig", sysroot / "usr/share/pkgconfig"]
        env = dict(
            os.environ,
            PKG_CONFIG_SYSROOT_DIR=str(sysroot),
            PKG_CONFIG_PATH="",
            PKG_CONFIG_LIBDIR=os.pathsep.join(map(str, pc)),
        )
        bld = work_dir / "sdl3-build"
        shutil.rmtree(bld, ignore_errors=True)
        run(
            [
                "cmake",
                "-S", src,
                "-B", bld,
                "-G", "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={ninja}",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_C_COMPILER={llvm / 'bin' / 'clang'}",
                "-DCMAKE_C_COMPILER_TARGET=x86_64-linux-gnu",
                "-DCMAKE_SYSTEM_NAME=Linux",
                "-DCMAKE_SYSTEM_PROCESSOR=x86_64",
                f"-DCMAKE_SYSROOT={sysroot}",
                "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld",
                "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld",
                "-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY",
                "-DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY",
                "-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY",
                "-DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER",
                f"-DCMAKE_INSTALL_PREFIX={prefix}",
                "-DCMAKE_INSTALL_LIBDIR=lib",
                "-DSDL_STATIC=OFF",
                "-DSDL_TEST_LIBRARY=OFF",
                "-DSDL_TESTS=OFF",
                "-DSDL_EXAMPLES=OFF",
                "-DSDL_RPATH=OFF",
                "-DSDL_DEPS_SHARED=ON",
                f"-DWAYLAND_SCANNER={scanner}",
            ],
            env=env,
        )
        run(["cmake", "--build", bld, f"-j{os.cpu_count() or 4}"], env=env)
        run(["cmake", "--install", bld], env=env)
        lic = work_dir / "licenses"
        lic.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "LICENSE.txt", lic / "SDL3-LICENSE.txt")

    real_so = so_out.resolve()
    dyn = subprocess.run(["readelf", "-d", str(real_so)], capture_output=True, text=True, check=True).stdout
    needed = {line.split("[", 1)[1].rstrip("]") for line in dyn.splitlines() if "(NEEDED)" in line}
    extra = needed - SDL_ALLOWED_NEEDED
    if extra:
        sys.exit(f"libSDL3.so.0 DT_NEEDED audit FAILED: unexpected deps {sorted(extra)}")
    print(f"  SDL3 DT_NEEDED OK: {sorted(needed)}")

    deps = appdir / "runtime" / "deps"
    shutil.copytree(prefix / "include" / "SDL3", deps / "include" / "SDL3", dirs_exist_ok=True)
    (deps / "lib").mkdir(parents=True, exist_ok=True)
    shutil.copy2(real_so, deps / "lib" / "libSDL3.so.0")
    strip_elfs(deps / "lib", llvm / "bin" / "llvm-strip")
    link_so = deps / "lib" / "libSDL3.so"
    link_so.unlink(missing_ok=True)
    link_so.symlink_to("libSDL3.so.0")
    shutil.copy2(deps / "lib" / "libSDL3.so.0", appdir / "bin" / "libSDL3.so.0")


def build_zstd(appdir: Path, llvm: Path, sysroot: Path, dl_dir: Path, work_dir: Path) -> None:
    zs = tar_extract("zstd-src", dl_dir, work_dir / "zstd-src", strip=1)
    lib = zs / "lib"
    if not (lib / "libzstd.a").is_file():
        run(
            [
                "make",
                "-C", lib,
                f"-j{os.cpu_count() or 4}",
                "libzstd.a",
                f"CC={sysroot_cc(llvm, sysroot)}",
                f"AR={llvm / 'bin' / 'llvm-ar'}",
                "ZSTD_LEGACY_SUPPORT=0",
                "MOREFLAGS=-O2 -fPIC",
            ],
            stdout=subprocess.DEVNULL,
        )
    deps = appdir / "runtime" / "deps"
    (deps / "lib").mkdir(parents=True, exist_ok=True)
    (deps / "include").mkdir(parents=True, exist_ok=True)
    shutil.copy2(lib / "libzstd.a", deps / "lib" / "libzstd.a")
    for name in ("zstd.h", "zstd_errors.h"):
        shutil.copy2(lib / name, deps / "include" / name)
    lic = work_dir / "licenses"
    lic.mkdir(parents=True, exist_ok=True)
    shutil.copy2(zs / "LICENSE", lic / "zstd-LICENSE.txt")


def build_dav1d(appdir: Path, llvm: Path, sysroot: Path, ninja: Path, dl_dir: Path, work_dir: Path) -> None:
    prefix = work_dir / "dav1d-install"
    if not (prefix / "lib" / "libdav1d.a").is_file():
        src = tar_extract("dav1d-src", dl_dir, work_dir / "dav1d-src", strip=1)
        bld = work_dir / "dav1d-build"
        shutil.rmtree(bld, ignore_errors=True)
        native = work_dir / "dav1d-native.ini"
        native.write_text(
            "[binaries]\n"
            f"c = '{llvm / 'bin' / 'clang'}'\n"
            f"ar = '{llvm / 'bin' / 'llvm-ar'}'\n"
            f"strip = '{llvm / 'bin' / 'llvm-strip'}'\n"
            "nasm = 'nasm'\n\n"
            "[built-in options]\n"
            f"c_args = ['--target=x86_64-linux-gnu', '--sysroot={sysroot}', '-fPIC']\n"
            f"c_link_args = ['--target=x86_64-linux-gnu', '--sysroot={sysroot}', '-fuse-ld=lld']\n",
            encoding="utf-8",
        )
        env = dict(os.environ, PATH=f"{ninja.parent}{os.pathsep}{os.environ.get('PATH', '')}")
        run(
            [
                "meson",
                "setup",
                bld,
                src,
                f"--native-file={native}",
                f"--prefix={prefix}",
                "--libdir=lib",
                "--buildtype=release",
                "--default-library=static",
                "-Denable_tools=false",
                "-Denable_tests=false",
                "-Denable_examples=false",
                "-Denable_docs=false",
            ],
            env=env,
        )
        run([ninja, "-C", bld, f"-j{os.cpu_count() or 4}"], env=env)
        run([ninja, "-C", bld, "install"], env=env)
        lic = work_dir / "licenses"
        lic.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "COPYING", lic / "dav1d-COPYING.txt")

    deps = appdir / "runtime" / "deps"
    shutil.copy2(prefix / "lib" / "libdav1d.a", deps / "lib" / "libdav1d.a")
    shutil.copytree(prefix / "include" / "dav1d", deps / "include" / "dav1d", dirs_exist_ok=True)


def build_ffmpeg_h264(appdir: Path, llvm: Path, sysroot: Path, dl_dir: Path, work_dir: Path) -> None:
    """Build minimal LGPL FFmpeg 7.1 (H.264 software decoder + parser only) against Sniper glibc 2.31."""
    prefix = work_dir / "ffmpeg-install"
    if not list((prefix / "lib").glob("libavcodec.so.*")):
        src = tar_extract("ffmpeg-src", dl_dir, work_dir / "ffmpeg-src", strip=1)
        bld = work_dir / "ffmpeg-build"
        shutil.rmtree(bld, ignore_errors=True)
        bld.mkdir(parents=True)
        cfg_cmd = [
            str(src / "configure"),
            f"--prefix={prefix}",
            f"--cc={llvm / 'bin' / 'clang'}",
            f"--ar={llvm / 'bin' / 'llvm-ar'}",
            f"--ranlib={llvm / 'bin' / 'llvm-ranlib'}",
            f"--strip={llvm / 'bin' / 'llvm-strip'}",
            f"--extra-cflags=--target=x86_64-linux-gnu --sysroot={sysroot} -O2",
            f"--extra-ldflags=--target=x86_64-linux-gnu --sysroot={sysroot} -fuse-ld=lld",
            "--disable-everything",
            "--disable-programs",
            "--disable-doc",
            "--disable-network",
            "--disable-autodetect",
            "--disable-avdevice",
            "--disable-avformat",
            "--disable-swresample",
            "--disable-swscale",
            "--disable-avfilter",
            "--disable-postproc",
            "--disable-static",
            "--enable-shared",
            "--enable-decoder=h264",
            "--enable-parser=h264",
        ]
        print("+", " ".join(cfg_cmd), flush=True)
        res = subprocess.run(cfg_cmd, cwd=bld)
        if res.returncode != 0:
            clog = bld / "ffbuild" / "config.log"
            if clog.is_file():
                print("=== ffbuild/config.log (tail) ===", flush=True)
                print("\n".join(clog.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]), flush=True)
            sys.exit(f"FFmpeg configure failed (rc={res.returncode})")
        run(["make", f"-j{os.cpu_count() or 4}"], cwd=bld, stdout=subprocess.DEVNULL)
        run(["make", "install"], cwd=bld, stdout=subprocess.DEVNULL)
        lic = work_dir / "licenses"
        lic.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "COPYING.LGPLv2.1", lic / "ffmpeg-COPYING.LGPLv2.1.txt")

    deps = appdir / "runtime" / "deps"
    for inc in ("libavcodec", "libavutil"):
        shutil.copytree(prefix / "include" / inc, deps / "include" / inc, dirs_exist_ok=True)
    for stem in ("libavcodec", "libavutil"):
        soname = next(
            (p for p in sorted((prefix / "lib").glob(f"{stem}.so.*")) if len(p.name.split(".")) == 3 and p.name.split(".")[2].isdigit()),
            None,
        )
        if soname is None:
            sys.exit(f"FFmpeg build did not produce {stem}.so.<major> in {prefix / 'lib'}")
        real_so = soname.resolve()
        dst_bin = appdir / "bin" / soname.name
        shutil.copy2(real_so, dst_bin)
        subprocess.run([str(llvm / "bin" / "llvm-strip"), "--strip-unneeded", str(dst_bin)], check=False)
        shutil.copy2(dst_bin, deps / "lib" / soname.name)
        print(f"  FFmpeg H.264 lib OK: {soname.name} ({mib(dst_bin.stat().st_size)})")


def stage_vulkan_and_vma(appdir: Path, dl_dir: Path, work_dir: Path) -> None:
    deps = appdir / "runtime" / "deps"
    (deps / "include" / "vma").mkdir(parents=True, exist_ok=True)
    vk = tar_extract(
        "vulkan-headers-src",
        dl_dir,
        work_dir / "vulkan-headers",
        ["Vulkan-Headers-1.4.363/include", "Vulkan-Headers-1.4.363/LICENSE.md"],
        strip=1,
    )
    for sub in ("vulkan", "vk_video"):
        shutil.copytree(vk / "include" / sub, deps / "include" / sub, dirs_exist_ok=True)
    shutil.copy2(fetch("vma-header", dl_dir), deps / "include" / "vma" / "vk_mem_alloc.h")
    lic = work_dir / "licenses"
    lic.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vk / "LICENSE.md", lic / "vulkan-headers-LICENSE.txt")


def build_runtime_lib(appdir: Path, llvm: Path, sysroot: Path, ninja: Path, work_dir: Path) -> Path:
    rtbuild = work_dir / "rtlib-starfox"
    shutil.rmtree(rtbuild, ignore_errors=True)
    run(
        [
            sys.executable,
            ROOT / "tools" / "build_game.py",
            "--make-runtime-lib",
            "--version", "starfox102",
            "--expected", ROOT / "tools" / "data" / "expected-starfox102.json",
            "--out", rtbuild,
            "--toolchain", llvm,
            "--sysroot", sysroot,
            "--deps", appdir / "runtime" / "deps",
            "--ninja", ninja,
        ]
    )
    built_lib = rtbuild / "libstarfoxrt.a"
    if not built_lib.is_file():
        sys.exit(f"Expected {built_lib} from --make-runtime-lib")
    h264_obj = rtbuild / "obj" / "runtime" / "h264_sdl.o"
    if not h264_obj.is_file():
        sys.exit(f"Expected {h264_obj} from --make-runtime-lib")
    if b"avcodec_find_decoder" not in h264_obj.read_bytes():
        sys.exit("h264_sdl.o was compiled WITHOUT FFmpeg H.264 support (HAVE_FFMPEG_H264 missing)!")
    shutil.copy2(built_lib, appdir / "runtime" / "libstarfoxrt.a")
    print(f"  libstarfoxrt.a OK ({mib(built_lib.stat().st_size)}, FFmpeg H.264 active)")
    return rtbuild


def used_sysroot_files(appdir: Path, llvm: Path, sysroot: Path, rtlib_build: Path, work_dir: Path) -> set[Path]:
    used: set[str] = set()
    for dep in rtlib_build.rglob("*.d"):
        used.update(re.findall(r"\S+", dep.read_text(encoding="utf-8", errors="replace").replace("\\\n", " ")))
    probe = work_dir / "sysroot-probe"
    shutil.rmtree(probe, ignore_errors=True)
    probe.mkdir(parents=True)
    cc = [
        llvm / "bin" / "clang",
        "--target=x86_64-linux-gnu",
        f"--sysroot={sysroot}",
        "-I", appdir / "runtime",
        "-I", appdir / "runtime" / "deps" / "include",
        "-I", rtlib_build,
    ]
    for i, src in enumerate(ROOT / "runtime" / n for n in sorted(build_game.INSTALL_SIDE)):
        subprocess.run([str(c) for c in [*cc, "-fsyntax-only", "-MD", "-MF", probe / f"{i}.d", src]], capture_output=True)
        if (probe / f"{i}.d").is_file():
            used.update(re.findall(r"\S+", (probe / f"{i}.d").read_text(encoding="utf-8", errors="replace").replace("\\\n", " ")))
    trace = subprocess.run(
        [
            str(c)
            for c in [
                llvm / "bin" / "clang",
                "--target=x86_64-linux-gnu",
                f"--sysroot={sysroot}",
                "-fuse-ld=lld",
                "-no-pie",
                "-Wl,-z,noexecstack",
                "-Wl,--trace",
                "-Wl,--unresolved-symbols=ignore-all",
                "-Wl,--whole-archive",
                appdir / "runtime" / "libstarfoxrt.a",
                "-Wl,--no-whole-archive",
                "-L", appdir / "runtime" / "deps" / "lib",
                *RELEASE_LIBS,
                "-o", probe / "trace.out",
            ]
        ],
        capture_output=True,
        text=True,
    )
    if trace.returncode != 0:
        sys.exit(f"sysroot trace link failed:\n{trace.stderr[-3000:]}")
    used.update(line.split("(")[0] for line in trace.stdout.splitlines())
    root_str = str(sysroot.resolve())
    files: set[Path] = set()
    for p in used:
        path = Path(p)
        if not path.is_absolute():
            continue
        for q in (path, path.resolve()):
            if str(q).startswith(root_str + "/") and q.exists():
                files.add(q)
    inc = sysroot / "usr" / "include"
    arch = inc / "x86_64-linux-gnu"
    files.update(p for p in [*inc.glob("*.h"), *arch.glob("*.h")] if p.is_file())
    for d in (arch / "bits", arch / "sys", arch / "gnu", arch / "asm", inc / "linux", inc / "asm-generic"):
        if d.is_dir():
            files.update(p for p in d.rglob("*") if p.is_file() or p.is_symlink())
    lib = sysroot / "usr" / "lib" / "x86_64-linux-gnu"
    for name in GLIBC_LIBS:
        files.update(p for p in lib.glob(f"lib{name}[._]*") if p.suffix in (".so", ".a") or ".so" in p.name)
        files.update(p for p in (sysroot / "lib" / "x86_64-linux-gnu").glob(f"lib{name}.so*"))
    files.update(lib.glob("*crt*.o"))
    files.update((sysroot / "lib64").glob("ld-linux*"))
    files.update((sysroot / "lib" / "x86_64-linux-gnu").glob("ld-linux*"))
    files.update((sysroot / "lib" / "x86_64-linux-gnu").glob("libgcc_s.so*"))
    gcc = next((sysroot / "usr" / "lib" / "gcc" / "x86_64-linux-gnu").iterdir())
    files.update(p for p in gcc.iterdir() if p.name.startswith("crt") or p.name in GCC_LIBS)
    return files


def link_chain(path: Path) -> list[Path]:
    hops = [path]
    while hops[-1].is_symlink() and len(hops) < 16:
        hops.append(hops[-1].parent / os.readlink(hops[-1]))
    return hops


def stage_pruned_sysroot(appdir: Path, sysroot: Path, files: set[Path]) -> None:
    dst = appdir / "llvm" / "sysroot"
    expanded = {Path(os.path.normpath(h)) for f in files for h in link_chain(f)}
    for f in sorted(expanded):
        if not f.exists() and not f.is_symlink():
            continue
        rel = f.relative_to(sysroot)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        if f.is_symlink():
            if not (dst / rel).is_symlink():
                (dst / rel).symlink_to(os.readlink(f))
        elif not (dst / rel).exists():
            shutil.copy2(f, dst / rel)
    for link in [p for p in dst.rglob("*") if p.is_symlink()]:
        target = (sysroot / link.relative_to(dst)).resolve()
        if not target.exists():
            continue
        mirrored = dst / target.relative_to(sysroot.resolve())
        if not mirrored.exists():
            mirrored.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, mirrored)
    count = sum(1 for p in dst.rglob("*") if p.is_file())
    print(f"  pruned sysroot: {count} files, {mib(dir_size(dst))}")


def stage_sources_and_assets(appdir: Path, sysroot: Path, dl_dir: Path, work_dir: Path, ver: str) -> None:
    rt_src = ROOT / "runtime"
    rt_dst = appdir / "runtime"
    keep_names = {
        "romfs.c",
        "patches.c",
        "ov_zstd.c",
        "starfox.png",
        "starfox_emblem.png",
        "Roboto-Medium.ttf",
        "LICENSE-Roboto.txt",
    }
    for p in sorted(rt_src.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(rt_src)
        rel_posix = rel.as_posix()
        if rel_posix.startswith(("deps/", "__pycache__/")):
            continue
        if rel_posix.startswith("shaders/"):
            pass
        elif rel_posix.startswith("third_party/"):
            if p.suffix.lower() not in {".h", ".hpp", ".inc", ".txt", ".md"} and "LICENSE" not in p.name:
                continue
        elif p.suffix.lower() not in {".h", ".inc"} and p.name not in keep_names:
            continue
        out = rt_dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)

    # Pure-Rust data files ONLY (zero .py files!)
    recomp_dst = appdir / "recomp"
    recomp_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "recomp" / "patches-starfox102.txt", recomp_dst / "patches-starfox102.txt")

    data_dst = appdir / "tools" / "data"
    data_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "tools" / "data" / "expected-starfox102.json", data_dst / "expected-starfox102.json")
    warm_route = ROOT / "tools" / "data" / "starfox_warm_route.txt"
    if warm_route.is_file():
        shutil.copy2(warm_route, data_dst / warm_route.name)

    # Title manifest for st-launcher (with port_version synced to ver)
    title_data = json.loads((ROOT / "titles" / "sunhound.json").read_text(encoding="utf-8"))
    title_data["port_version"] = ver
    (appdir / "title.json").write_text(json.dumps(title_data, indent=2) + "\n", encoding="utf-8")

    shutil.copy2(ROOT / "starfox.ini.example", appdir / "starfox.ini.example")
    if (ROOT / "recomplauncher.json").is_file():
        shutil.copy2(ROOT / "recomplauncher.json", appdir / "recomplauncher.json")
    (appdir / "VERSION").write_text(ver + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", appdir / "LICENSE")
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", appdir / "THIRD_PARTY_NOTICES.md")

    lic_dst = appdir / "licenses"
    lic_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fetch("llvm-license", dl_dir), lic_dst / "llvm-LICENSE.txt")
    doc = sysroot / "usr" / "share" / "doc"
    for src, name in (
        (doc / "libopus0" / "copyright", "opus-copyright.txt"),
        (doc / "libvpx6" / "copyright", "libvpx-copyright.txt"),
        (doc / "libc6" / "copyright", "glibc-copyright.txt"),
        (doc / "gcc-10-base" / "copyright", "libstdc++-copyright.txt"),
        (doc / "libvulkan1" / "copyright", "vulkan-loader-copyright.txt"),
        (ROOT / "runtime" / "shaders" / "ffx" / "LICENSE.txt", "FidelityFX-FSR-LICENSE.txt"),
    ):
        if src.is_file():
            shutil.copy2(src, lic_dst / name)
    work_lic = work_dir / "licenses"
    if work_lic.is_dir():
        for lf in work_lic.iterdir():
            if lf.is_file():
                shutil.copy2(lf, lic_dst / lf.name)

    # AppImage entry points
    apprun = appdir / "AppRun"
    apprun.write_text(APPRUN, encoding="utf-8", newline="\n")
    apprun.chmod(0o755)
    (appdir / "steeltemple-starfox.desktop").write_text(DESKTOP, encoding="utf-8", newline="\n")
    shutil.copy2(ROOT / "runtime" / "starfox.png", appdir / "steeltemple-starfox.png")
    dir_icon = appdir / ".DirIcon"
    dir_icon.unlink(missing_ok=True)
    dir_icon.symlink_to("steeltemple-starfox.png")


def stage_fsr4_linux(appdir: Path, dl_dir: Path, work_dir: Path) -> None:
    """Build MIT ffx-vk-linux bridge + bundle signed AMD FidelityFX SDK 2.4.0 (FSR 4.1.2 / 3.1.6) for Linux & Steam Deck."""
    src_tar = fetch("ffx-vk-linux", dl_dir)
    vk_tar = fetch("vulkan-headers-src", dl_dir)
    loader_dll = fetch("ffx-loader-vk-dll", dl_dir)
    upscaler_dll = fetch("ffx-upscaler-vk-dll", dl_dir)
    ffx_lic = fetch("ffx-license", dl_dir)

    ffx_work = work_dir / "ffx-vk-linux"
    shutil.rmtree(ffx_work, ignore_errors=True)
    ffx_work.mkdir(parents=True)
    run(["tar", "-xzf", src_tar, "-C", ffx_work, "--strip-components=1"])

    vk_reg = work_dir / "vk-headers-reg"
    if not (vk_reg / "registry" / "vk.xml").is_file():
        shutil.rmtree(vk_reg, ignore_errors=True)
        vk_reg.mkdir(parents=True)
        run(["tar", "-xzf", vk_tar, "-C", vk_reg, "--strip-components=1"])

    build_dir = ffx_work / "build"
    cmake_args = [
        "cmake",
        "-S", str(ffx_work),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=OFF",
        f"-DVulkan_INCLUDE_DIR={vk_reg / 'include'}",
        f"-DVK_XML={vk_reg / 'registry' / 'vk.xml'}",
    ]
    static_spv = Path("/usr/lib/x86_64-linux-gnu/libSPIRV-Tools.a")
    if static_spv.is_file():
        cmake_args.append(f"-DSPIRV_TOOLS_LIBRARY={static_spv}")
    run(cmake_args)
    run(["cmake", "--build", str(build_dir), "--target", "ffx_vk_linux", "--parallel"])

    built_so = build_dir / "libffx_vk_linux.so"
    if not built_so.is_file():
        sys.exit(f"Expected built {built_so}")

    fsr4_dst = appdir / "bin" / "fsr4"
    fsr4_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_so, fsr4_dst / "libffx_vk_linux.so")
    (fsr4_dst / "libffx_vk_linux.so").chmod(0o755)
    shutil.copy2(loader_dll, fsr4_dst / "amd_fidelityfx_loader_vk.dll")
    shutil.copy2(upscaler_dll, fsr4_dst / "amd_fidelityfx_upscaler_vk.dll")
    shutil.copy2(ffx_lic, fsr4_dst / "LICENSE-AMD-FSR-SDK.md")

    lic_dst = appdir / "licenses"
    lic_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ffx_lic, lic_dst / "LICENSE-AMD-FSR-SDK.md")
    if (ffx_work / "LICENSE").is_file():
        shutil.copy2(ffx_work / "LICENSE", lic_dst / "ffx-vk-linux-LICENSE.txt")
    print(f"  staged native Linux/Steam Deck FSR 4.1.2 bridge in bin/fsr4/ ({mib(dir_size(fsr4_dst))})")


def synthetic_link_gate(appdir: Path, ver: str, work_dir: Path) -> None:
    """Prove the AppImage's own clang + pruned Sniper sysroot + deps + libstarfoxrt.a links a real Linux binary."""
    probe = work_dir / "synthetic-link-gate"
    shutil.rmtree(probe, ignore_errors=True)
    probe.mkdir(parents=True)

    (probe / "layout.h").write_text(
        "#pragma once\n"
        "#define MOD_MAIN_BASE 0x7000000000ull\n"
        "#define MOD_MAIN_SIZE 0x10000ull\n",
        encoding="utf-8",
    )
    (probe / "patches.h").write_text(
        "#pragma once\n#define RT_PATCH_COUNT 0\n",
        encoding="utf-8",
    )
    (probe / "romfs_config.h").write_text(
        "#pragma once\n"
        "#define ROMFS_IMAGE_SIZE 0ull\n"
        '#define ROMFS_IMAGE_SHA256 "0000000000000000000000000000000000000000000000000000000000000000"\n'
        '#define ROMFS_INDEX_SHA256 "0000000000000000000000000000000000000000000000000000000000000000"\n'
        "#define ROMFS_FILE_COUNT 0ull\n",
        encoding="utf-8",
    )
    (probe / "stub_modules.c").write_text(
        '#include "dispatch.h"\n'
        '#include "host.h"\n'
        '#include "layout.h"\n'
        'const RtLayoutEntry rt_layout[] = {{"main", MOD_MAIN_BASE, MOD_MAIN_SIZE}};\n'
        "const int rt_layout_count = 1;\n"
        "int rt_linked_modules(RtModule *out, int max) { (void)out; (void)max; return 0; }\n"
        'const RtFileHash rt_exefs_sha256[] = {{0, ""}};\n'
        "const int rt_exefs_sha256_count = 0;\n"
        'const char rt_default_exefs[] = "./exefs";\n'
        'const char rt_default_romfs[] = "./romfs_packed";\n'
        'const char rt_default_profile[] = "./profile";\n'
        "const uint64_t rt_application_id = 0x0400e88025b1a000ull;\n"
        "const int rt_game_version = 0;\n"
        f'const char rt_port_version[] = "{ver}";\n'
        'const char rt_game_display_version[] = "1.0.2";\n'
        'const char rt_game_short_name[] = "starfox";\n'
        'const char rt_game_display_name[] = "Star Fox";\n',
        encoding="utf-8",
    )

    clang = appdir / "llvm" / "bin" / "clang"
    sysroot = appdir / "llvm" / "sysroot"
    deps_inc = appdir / "runtime" / "deps" / "include"
    deps_lib = appdir / "runtime" / "deps" / "lib"
    common = [
        str(clang),
        "--target=x86_64-linux-gnu",
        f"--sysroot={sysroot}",
        "-O2",
        "-fno-strict-aliasing",
        "-march=x86-64-v2",
        "-I", str(appdir / "runtime"),
        "-I", str(probe),
        "-I", str(deps_inc),
        "-I", str(deps_inc / "vma"),
    ]
    objs: list[Path] = []
    for src in [probe / "stub_modules.c", *(appdir / "runtime" / n for n in sorted(build_game.INSTALL_SIDE))]:
        obj = probe / (src.stem + ".o")
        run([*common, "-c", str(src), "-o", str(obj)])
        objs.append(obj)

    out_bin = probe / "starfox_link_probe"
    run(
        [
            str(clang),
            "--target=x86_64-linux-gnu",
            f"--sysroot={sysroot}",
            "-fuse-ld=lld",
            "-no-pie",
            "-Wl,-z,noexecstack",
            "-Wl,-rpath,$ORIGIN",
            *[str(o) for o in objs],
            "-Wl,--whole-archive",
            str(appdir / "runtime" / "libstarfoxrt.a"),
            "-Wl,--no-whole-archive",
            "-L", str(deps_lib),
            *RELEASE_LIBS,
            "-o", str(out_bin),
        ]
    )
    txt = subprocess.run(["readelf", "-V", str(out_bin)], capture_output=True, text=True, check=True).stdout
    need = max((tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_(\d+\.\d+(?:\.\d+)?)", txt)), default=(0, 0))
    if need > GLIBC_FLOOR_RUNTIME:
        sys.exit(f"Synthetic linked binary requires GLIBC_{'.'.join(map(str, need))} > 2.31")
    print(f"  synthetic link gate PASSED: linked starfox_link_probe ({mib(out_bin.stat().st_size)}, GLIBC_{'.'.join(map(str, need))} <= 2.31)")
    shutil.rmtree(probe, ignore_errors=True)


def verify_appdir(appdir: Path, ver: str, work_dir: Path) -> None:
    # 1. Strict allowlist + 0 Python + 0 .NET + check_content
    forbidden_names = {
        "yatmb.ini", "starfox.ini", "ff.ini", "mtf.ini", "dkb.ini", "mkw.ini", "botw.ini", "totk.ini",
        "mtf", "mtf.exe", "yatmb", "yatmb.exe", "starfox", "starfox.exe", "dkb.exe", "botw.exe", "totk.exe",
        "botw.ico", "botw.png", "wildwinds_emblem.png", "dkb.ico", "yatmb.ico", "yatmb.png", "yatmb_book.png", "mtf.ico", "mtf.png", "mtf_ball.png", "totk.ico", "totk.png",
    }
    forbidden_parts = {"python", "exefs", "romfs", "romfs_packed", "generated", "spirv", "profile", "save", "logs", "shader-cache"}
    bad: list[str] = []
    file_count = 0
    for p in sorted(appdir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        file_count += 1
        rel = p.relative_to(appdir)
        rel_posix = rel.as_posix()
        parts_low = {part.lower() for part in rel.parts[:-1]}
        hit_dirs = parts_low & forbidden_parts
        if hit_dirs == {"profile"} and rel_posix.startswith("llvm/lib/clang/"):
            hit_dirs = set()
        if hit_dirs:
            bad.append(f"{rel_posix}: forbidden directory segment ({sorted(hit_dirs)})")
        name_low = p.name.lower()
        allowed_fsr4_dll = rel_posix in {
            "bin/fsr4/amd_fidelityfx_loader_vk.dll",
            "bin/fsr4/amd_fidelityfx_upscaler_vk.dll",
        }
        if (name_low.endswith((".py", ".pyc", ".dll", ".exe", ".save", ".nsp", ".xci", ".nca", ".nup")) and not allowed_fsr4_dll) or "libcoreclr" in name_low:
            bad.append(f"{rel_posix}: forbidden file type/runtime ({p.name})")
        if name_low in forbidden_names:
            bad.append(f"{rel_posix}: forbidden file name {p.name}")
        if rel_posix not in {"bin/st-recomp", "bin/fsr4/libffx_vk_linux.so", "bin/fsr4/amd_fidelityfx_loader_vk.dll", "bin/fsr4/amd_fidelityfx_upscaler_vk.dll"}:
            for prob in check_content.problems_for(p, allow_large=True):
                bad.append(f"{rel_posix}: {prob}")
    if bad:
        sys.exit("AppDir validation FAILED:\n" + "\n".join(bad[:50]))
    print(f"verify_appdir: {file_count} files passed 0-Python/0-.NET allowlist + check_content.")

    # 2. Required files + title.json <-> expected-starfox102.json <-> ns2_xlate.id parity
    for req in (
        "AppRun",
        "StarFoxLauncher",
        "title.json",
        "VERSION",
        "starfox.ini.example",
        "bin/st-recomp",
        "bin/ns2_xlate",
        "bin/ns2_xlate.id",
        "bin/ninja",
        "bin/libSDL3.so.0",
        "bin/libavcodec.so.61",
        "bin/libavutil.so.59",
        "bin/fsr4/libffx_vk_linux.so",
        "bin/fsr4/amd_fidelityfx_loader_vk.dll",
        "bin/fsr4/amd_fidelityfx_upscaler_vk.dll",
        "bin/fsr4/LICENSE-AMD-FSR-SDK.md",
        "bin/Roboto-Medium.ttf",
        "runtime/libstarfoxrt.a",
        "llvm/bin/clang",
        "llvm/sysroot/lib64/ld-linux-x86-64.so.2",
        "recomp/patches-starfox102.txt",
        "tools/data/expected-starfox102.json",
    ):
        if not (appdir / req).exists():
            sys.exit(f"Missing required staged file: {req}")

    tjson = json.loads((appdir / "title.json").read_text(encoding="utf-8"))
    exp = json.loads((appdir / "tools" / "data" / "expected-starfox102.json").read_text(encoding="utf-8"))
    if str(tjson.get("port_version")) != ver or str(exp.get("port_version")) != ver:
        sys.exit(f"Version parity FAILED: title.json={tjson.get('port_version')} expected={exp.get('port_version')} ver={ver}")
    exp_mods = sorted(k for k in exp.get("exefs_sha256", {}) if k not in {"rtld", "main.npdm"})
    title_mods = sorted(tjson.get("modules", []))
    if title_mods != exp_mods:
        sys.exit(f"Module parity FAILED: title.json={title_mods} != expected={exp_mods}")

    xlate_sha = sha256_file(appdir / "bin" / "ns2_xlate")
    xlate_id = (appdir / "bin" / "ns2_xlate.id").read_text(encoding="utf-8").strip().lower()
    if xlate_id != xlate_sha:
        sys.exit(f"ns2_xlate.id mismatch: {xlate_id} != {xlate_sha}")

    # 3. glibc floor audit (readelf -V)
    newest_tools, newest_rt = (0, 0), (0, 0)
    bad_glibc: list[str] = []
    for p in sorted(appdir.rglob("*")):
        if not p.is_file() or p.is_symlink() or (appdir / "llvm" / "sysroot") in p.parents:
            continue
        with p.open("rb") as f:
            if f.read(4) != b"\x7fELF":
                continue
        txt = subprocess.run(["readelf", "-V", str(p)], capture_output=True, text=True).stdout
        need = max((tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_(\d+\.\d+(?:\.\d+)?)", txt)), default=(0, 0))
        rel = p.relative_to(appdir).as_posix()
        is_optional_fsr4_bridge = rel == "bin/fsr4/libffx_vk_linux.so"
        is_rt_shipped = (rel == "StarFoxLauncher" or (rel.startswith("bin/") and p.name != "ninja" and not is_optional_fsr4_bridge) or rel.startswith("runtime/deps/lib/"))
        floor = (2, 35) if is_optional_fsr4_bridge else (GLIBC_FLOOR_RUNTIME if is_rt_shipped else GLIBC_FLOOR_TOOLS)
        if is_rt_shipped and need > newest_rt:
            newest_rt = need
        if not is_rt_shipped and need > newest_tools:
            newest_tools = need
        if need > floor:
            bad_glibc.append(f"{rel} needs GLIBC_{'.'.join(map(str, need))} > {'.'.join(map(str, floor))}")
    if bad_glibc:
        sys.exit("glibc floor audit FAILED:\n  " + "\n  ".join(bad_glibc[:20]))
    print(
        f"verify_appdir: glibc floor OK (runtime+Rust={'.'.join(map(str, newest_rt))} <= 2.31, "
        f"llvm/ninja={'.'.join(map(str, newest_tools))} <= 2.34)"
    )

    # 4. Isolated env -i smoke runs for every shipped Pure-Rust binary + AppRun --selftest
    smoke_home = work_dir / "smoke-home"
    shutil.rmtree(smoke_home, ignore_errors=True)
    smoke_home.mkdir(parents=True)
    clean_env = {"PATH": "/usr/bin:/bin", "HOME": str(smoke_home)}

    for args in (
        [str(appdir / "bin" / "st-recomp"), "--version"],
        [str(appdir / "bin" / "st-recomp"), "lift", "--help"],
        [str(appdir / "bin" / "st-recomp"), "build", "--help"],
        [str(appdir / "bin" / "st-recomp"), "pack-romfs", "--help"],
        [str(appdir / "bin" / "st-recomp"), "prewarm-shaders", "--help"],
        [str(appdir / "bin" / "ns2_xlate"), "--probe-nvn2-c0"],
        [str(appdir / "bin" / "ninja"), "--version"],
        [str(appdir / "llvm" / "bin" / "clang"), "--version"],
        [str(appdir / "AppRun"), "--selftest"],
    ):
        r = subprocess.run(args, cwd="/", env=clean_env, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            sys.exit(f"Isolated smoke FAILED for {args} (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
        if args[-1] == "--selftest":
            print(r.stdout.strip())
    shutil.rmtree(smoke_home, ignore_errors=True)

    # 5. Full synthetic C + libstarfoxrt.a link gate using AppDir's own Clang + pruned Sniper sysroot
    synthetic_link_gate(appdir, ver, work_dir)
    print("verify_appdir: ALL Pure-Rust Linux AppImage gates PASSED.")


def pack_appimage(appdir: Path, out_file: Path, dl_dir: Path) -> None:
    tool = fetch("appimagetool", dl_dir)
    tool.chmod(0o755)
    rt = fetch("appimage-runtime", dl_dir)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ARCH="x86_64", APPIMAGE_EXTRACT_AND_RUN="1")
    run([tool, "--no-appstream", "--runtime-file", rt, appdir, out_file], env=env)
    out_file.chmod(0o755)
    digest = sha256_file(out_file)
    sha_file = out_file.with_name(out_file.name + ".sha256")
    sha_file.write_text(f"{digest}  {out_file.name}\n", encoding="utf-8")
    print(f"{out_file}: {mib(out_file.stat().st_size)}  sha256 {digest}")


def main() -> None:
    if os.name == "nt":
        sys.exit("tools/build_starfox_linux.py must be run on Linux x86_64.")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "release-starfox-linux")
    ap.add_argument("--dl-dir", type=Path, default=ROOT / "toolchain" / "release-dl")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "toolchain" / "release-work-starfox-linux")
    ap.add_argument("--version", default="", help="Override release version (default: titles/sunhound.json)")
    ap.add_argument("--skip-appimage", action="store_true", help="Build and verify AppDir only, skip appimagetool")
    args = ap.parse_args()

    t0 = time.time()
    ver = args.version.strip() or read_version()
    slug = version_slug(ver)
    out_dir = args.out.resolve()
    dl_dir = args.dl_dir.resolve()
    work_dir = args.work_dir.resolve()
    appdir = out_dir / "SteelTemple-StarFox.AppDir"
    shutil.rmtree(appdir, ignore_errors=True)
    appdir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    llvm = stage_llvm(appdir, dl_dir, work_dir)
    sysroot = prepare_sniper_sysroot(dl_dir, work_dir)
    ninja = stage_ninja(appdir, dl_dir)
    stage_vulkan_and_vma(appdir, dl_dir, work_dir)
    build_sdl3(appdir, llvm, sysroot, ninja, dl_dir, work_dir)
    build_zstd(appdir, llvm, sysroot, dl_dir, work_dir)
    build_dav1d(appdir, llvm, sysroot, ninja, dl_dir, work_dir)
    build_ffmpeg_h264(appdir, llvm, sysroot, dl_dir, work_dir)
    build_rust_binaries(appdir, llvm, sysroot, work_dir)
    rtbuild = build_runtime_lib(appdir, llvm, sysroot, ninja, work_dir)
    stage_pruned_sysroot(appdir, sysroot, used_sysroot_files(appdir, llvm, sysroot, rtbuild, work_dir))
    stage_sources_and_assets(appdir, sysroot, dl_dir, work_dir, ver)
    stage_fsr4_linux(appdir, dl_dir, work_dir)
    verify_appdir(appdir, ver, work_dir)

    print(f"AppDir total: {mib(dir_size(appdir))}")
    if not args.skip_appimage:
        appimage_path = out_dir / f"SteelTemple-StarFox-{slug}-x86_64.AppImage"
        pack_appimage(appdir, appimage_path, dl_dir)
    print(f"Done in {time.time() - t0:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()
