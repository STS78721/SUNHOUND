<div align="center">

<img src="runtime/starfox.png" width="128" alt="SteelTemple Star Fox icon">

# 🦊 SteelTemple Star Fox

### Star Fox, running natively on Windows PC

*A 100% Pure-Rust static recompilation of the Nintendo Switch 2 game, not an emulator.*

[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?style=for-the-badge&logo=windows&logoColor=white)](#-requirements)
[![Toolchain](https://img.shields.io/badge/toolchain-Pure%20Rust%200.3.0-CE422B?style=for-the-badge&logo=rust&logoColor=white)](#-under-the-hood)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3-AC162C?style=for-the-badge&logo=vulkan&logoColor=white)](#-under-the-hood)
[![Game version](https://img.shields.io/badge/game-1.0.2-00E5A0?style=for-the-badge&labelColor=091322)](#-quick-start)
[![Release](https://img.shields.io/badge/release-0.3.0-FFC845?style=for-the-badge&labelColor=091322)](https://github.com/STS78721/SUNHOUND/releases/tag/0.3.0)
[![License](https://img.shields.io/badge/license-GPL--3.0%2B-blue?style=for-the-badge)](#-credits--licence)

**[Quick start](#-quick-start)** · **[Upgrading](#-upgrading-from-01x--020)** · **[Features](#-highlights)** · **[Status](#-status-030)** · **[How it works](#-under-the-hood)** · **[Changelog](CHANGELOG.md)** · **[Credits](#-credits--licence)**

</div>

---

> [!IMPORTANT]
> **No game files are included.** You need your own legally dumped copy of **Star Fox (1.0.2)** (either a `.nup` container or `ExeFS` and `RomFS` dump folders). This repository contains only the recompiler, runtime, launcher, and setup tools.

> [!NOTE]
> **Clean Zero-Config Defaults:** SteelTemple Star Fox launches on a safe, hardware-agnostic baseline (`1920x1080` windowed, Original internal resolution, Star Fox HUD `F1` menu, `16x` anisotropic filtering, SMAA 1x Off, AMD FSR, Frame Generation Off, `60 FPS` limit, Auto system language & GPU) with no personal `.ini` settings bundled. Adjust resolution up to native `4K (2160p)`, SMAA 1x, fullscreen, upscaling, themes, and controls anytime in **StarFoxLauncher** or in-game (`F1`).

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🦀 100% Pure-Rust Toolchain & SM86 Shader Compiler
Zero Python runtime, zero `.NET` / C# shader translator. All 6 ARM64 modules (`main`, `subsdk0`, `subsdk1`, `subsdk2`, `subsdk3`, `sdk`) lift natively with **`st-recomp`**, and Ampere (`SM86`) shaders compile directly to Vulkan 1.3 SPIR-V via **`st-sm86-spirv`**.

### 🖼️ Native 720p–4K Rendering & Live SMAA 1x
Switch cleanly between **Original**, **720p**, **900p**, **1080p**, **1440p**, and **native 4K (2160p)** internal 3D resolutions with borderless fullscreen (`F11` or `F1` menu), live **SMAA 1x** morphological anti-aliasing, AMD FSR 1.0, and colour presets.

### ⚡ Vulkan 1.3 Renderer, Full Shadows & Locked 60 FPS
Translates Switch 2 NVN 2 commands onto **Vulkan 1.3** with full separate-texture/sampler and shadow-map lighting parity, Graphics Pipeline Libraries, and zero-overhead native execution for locked 60 FPS flight action.

</td>
<td width="50%" valign="top">

### 🎯 Star Fox HUD F1 Menu & Themes
Press **F1** or **Esc** (or **Back + Y** on a controller) for the native settings overlay in the **Star Fox HUD** theme, with instant switching to **Light (White)** and **Dark (Black)** themes, a live FPS / frametime pill (`F10`), and automatic saving to `starfox.ini`.

### 🖥️ Native Setup Wizard, StarFoxLauncher & 1-Click Updates
Install cleanly with **`SteelTemple-StarFox-0.3.0-Full-Setup-Wizard.exe`** or the portable archive. The native Rust **StarFoxLauncher** verifies all 8 `1.0.2` ExeFS hashes from your `.nup` or dump folders, builds `starfox.exe` locally with bundled LLVM & Ninja, pre-warms shaders, and checks GitHub Releases for 1-click updates.

### 🎮 Controllers, Locales, Mods & Save Folders
Supports Xbox, DualSense, Nintendo Switch / Switch 2 Pro controllers, and keyboard/mouse out of the box, with all 12 official game languages (`Auto` + `en-US`, `ja`, `fr`, `de`, `it`, `es`, `nl`, `pt`, `ru`, `ko`, `zh-Hans`, `zh-Hant`) and quick access to saves, mods, and logs.

</td>
</tr>
</table>

## 📊 Status (`0.3.0`)

| Area | State |
|---|---|
| Boot, title, cutscenes & menus | ✅ Working |
| 3D flight gameplay & lighting/shadows | ✅ Playable (locked 60 fps target) |
| Pure-Rust `st-sm86-spirv` SM86 shader pipeline | ✅ Working (zero validation errors) |
| Native internal resolution (`original` – `2160p` 4K) & SMAA 1x | ✅ Working |
| Audio, saves, 12 locales & controller input | ✅ Working |
| Online play | ❌ Not supported, by design |

## 🚀 Quick start

**1. Install SteelTemple Star Fox `0.3.0`**

Download **`0.3.0`** from the **[Releases page](https://github.com/STS78721/SUNHOUND/releases/tag/0.3.0)**:
- Run **`SteelTemple-StarFox-0.3.0-Full-Setup-Wizard.exe`** (no administrator rights required), or extract **`SteelTemple-StarFox-0.3.0-Portable-StandAlone.zip`**.

**2. Build `starfox.exe` from your Star Fox 1.0.2 dump**

Open **StarFoxLauncher** → **Setup & Build**, select your **`.nup`** container or dump folder containing **`exefs/`** and **`romfs/`**, and click **RUN SETUP & BUILD GAME**.
StarFoxLauncher verifies all 8 `1.0.2` ExeFS SHA-256 hashes, packs RomFS, lifts all 6 ARM64 modules via `st-recomp`, compiles `starfox.exe` natively, and supports 1-click shader pre-warming.

**3. Play:** click **PLAY STAR FOX** (or run `starfox.exe`).

## 🔄 Upgrading from `0.1.x` / `0.2.0`

- **From `0.1.x`:** Use the built-in updater in `StarFoxLauncher` or run **`SteelTemple-StarFox-0.3.0-Full-Setup-Wizard.exe`** over your existing folder. Legacy Python files are cleaned automatically while preserving `profile/`, `starfox.ini`, `exefs/`, `romfs_packed/`, and `mods/`.
- **From `0.2.0`:** Run **`SteelTemple-StarFox-0.3.0-Full-Setup-Wizard.exe`** over your existing folder (or extract **`SteelTemple-StarFox-0.3.0-Update.zip`**). On first launch, **StarFoxLauncher** automatically syncs the Pure-Rust `ns2_xlate` shader compiler, clears stale pipeline caches, and offers **Update & Relink v0.3.0** in one click.
- **From `0.3.0+`:** Click **Check Updates** right inside **StarFoxLauncher** for 1-click in-app updates.

## 🖥️ Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 64-bit | Windows 11 |
| CPU | x86-64 with AVX2 | 8 cores or more |
| GPU | Vulkan 1.3, 6 GB VRAM | NVIDIA RTX 30/40/50, AMD RX 6000/7000/9000, or Intel Arc (8+ GB VRAM) |
| RAM | 16 GB | 32 GB |
| Disk | ~25 GB free during setup | NVMe SSD |

## ⚙️ Settings

Press **F1** / **Esc** in game or configure before launch inside **StarFoxLauncher**. Settings save cleanly to `starfox.ini` next to `starfox.exe`, and any option can also be overridden with `STARFOX_` / `NS2_` environment variables.

## 🔧 Under the hood

```mermaid
flowchart LR
    A["Your 1.0.2 dump<br/>.nup or ExeFS + RomFS"] --> B["st-recomp (Pure Rust)<br/>SHA-256 verify + ARM64 → C lifter"]
    B --> C["Generated C<br/>6 modules (main, subsdk0..3, sdk)"]
    C --> D["Bundled LLVM Clang + Ninja<br/>links locally on your PC"]
    E["runtime/<br/>NVN 2 on Vulkan 1.3,<br/>Horizon OS, Star Fox HUD F1 menu"] --> F["starfox.exe 🦊"]
    D --> F
    A --> G["st-recomp pack-romfs<br/>16-byte aligned RomFS"] --> F
    H["st-sm86-spirv (Pure Rust)<br/>Ampere SM86 → Vulkan 1.3 SPIR-V"] --> F
```

- **CPU:** *Star Fox*'s six ARM64 modules (`main`, `subsdk0`, `subsdk1`, `subsdk2`, `subsdk3`, `sdk`) are statically lifted to portable C by **`st-recomp`**; [`runtime/`](runtime/) supplies the Horizon OS kernel, asynchronous preemption, dynamic memory management, audio, controller input, and the Star Fox HUD settings overlay.
- **GPU:** Switch 2 NVN 2 commands execute on **Vulkan 1.3** with Graphics Pipeline Libraries, **`st-sm86-spirv`** native Ampere SM86 → SPIR-V shader compilation, full `c[2]` and compute `c[0]` separate texture/sampler binding support, live 3-pass compute **SMAA 1x**, AMD FSR 1.0, and frame pacing.
- **Launcher & Packaging:** **`StarFoxLauncher.exe`** (native Rust / egui) and the native MSVC SDL3/ImGui Setup Wizard ship with zero Python and zero `.NET` dependencies.

## 🙏 Credits & licence

Part of the SteelTemple recomp family alongside **[SkywardTears](https://github.com/STS78721/SkywardTears)**, **[WildWinds](https://github.com/STS78721/WildWinds)**, **[MKW-THWOMP](https://github.com/STS78721/MKW-THWOMP)**, **[YATMB](https://github.com/STS78721/YATMB)**, **[MTF-ShadowRacket](https://github.com/STS78721/MTF-ShadowRacket)**, **[SlowSeparation](https://github.com/STS78721/SlowSeparation)**, **[OOT-MASTERSWORD](https://github.com/STS78721/OOT-MASTERSWORD)**, **[dkb-BANANAS](https://github.com/STS78721/dkb-BANANAS)**, **[ORBIT](https://github.com/STS78721/ORBIT)**, **[SMBWONDERBLOOM](https://github.com/STS78721/SMBWONDERBLOOM)**, **[BYEGUIDE](https://github.com/STS78721/BYEGUIDE)**, **[SteelTempleSanctum](https://github.com/STS78721/SteelTempleSanctum)**, and **[totk-pc-recomp-SteelTempleBuild](https://github.com/STS78721/totk-pc-recomp-SteelTempleBuild)**. Built on **SteelTemple-RS** (`st-recomp`, `st-sm86-spirv`, `st-launcher`), **SDL3**, **Dear ImGui**, **Vulkan Memory Allocator (VMA)**, **libopus**, **libvpx**, **dav1d**, **zstd**, **SMAA**, and **FidelityFX FSR**.

Licensed under the **GNU GPL v3 or later** (see [`LICENSE`](LICENSE)); permissive and third-party notices are preserved in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

<div align="center">

<sub>Star Fox is a trademark of Nintendo. This is an unofficial non-commercial fan research project, not affiliated with or endorsed by Nintendo. Please support the official release.</sub>

</div>
