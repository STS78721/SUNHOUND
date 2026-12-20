<div align="center">

<img src="runtime/starfox.png" width="128" alt="SteelTemple Star Fox icon">

# 🦊 SteelTemple Star Fox

### Star Fox, running natively on Windows PC

*A 100% Pure-Rust static recompilation of the Nintendo Switch 2 game, not an emulator.*

[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?style=for-the-badge&logo=windows&logoColor=white)](#-requirements)
[![Toolchain](https://img.shields.io/badge/toolchain-Pure%20Rust%200.4.0-CE422B?style=for-the-badge&logo=rust&logoColor=white)](#-under-the-hood)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3%20%7C%201.4-AC162C?style=for-the-badge&logo=vulkan&logoColor=white)](#-under-the-hood)
[![Game version](https://img.shields.io/badge/game-1.0.2-00E5A0?style=for-the-badge&labelColor=091322)](#-quick-start)
[![Release](https://img.shields.io/badge/release-0.4.0-FFC845?style=for-the-badge&labelColor=091322)](https://github.com/STS78721/SUNHOUND/releases/tag/0.4.0)
[![License](https://img.shields.io/badge/license-GPL--3.0%2B-blue?style=for-the-badge)](#-credits--licence)

**[Quick start](#-quick-start)** · **[What's new in 0.4.0](#-whats-new-in-040)** · **[Upgrading](#-upgrading-from-01x--030)** · **[Features](#-highlights)** · **[Status](#-status-040)** · **[How it works](#-under-the-hood)** · **[Changelog](CHANGELOG.md)** · **[Credits](#-credits--licence)**

</div>

---

> [!IMPORTANT]
> **No game files are included.** You need your own legally dumped copy of **Star Fox (1.0.2)** (either a `.nup` container or `ExeFS` and `RomFS` dump folders). This repository contains only the recompiler, runtime, launcher, and setup tools.

> [!NOTE]
> **Clean Zero-Config Defaults:** SteelTemple Star Fox launches on a safe, hardware-agnostic baseline (`1920x1080` windowed, Original internal resolution, tear-free V-Sync `FIFO`, Star Fox HUD `F1` menu, `16x` anisotropic filtering, SMAA 1x Off, AMD FSR 1.0, Frame Generation Off, Frame Warp Off, `60 FPS` limit, Auto system language & GPU) with no personal `.ini` settings bundled. Adjust resolution up to native `4K (2160p)`, DLSS 4/4.5, FSR 4/3.1, XeSS 2, Frame Generation, low-latency modes, fullscreen/borderless, themes, and controls anytime in **StarFoxLauncher** or in-game (`F1`).

## 🆕 What's new in `0.4.0`

- **Full Multi-Vendor Upscaling Stack:** Adds **NVIDIA DLSS 4 / 4.5** (with Transformer AI model presets & DLAA), **AMD FSR 4 (4.1.2 ML) & FSR 3.1 (3.1.6)**, **Intel XeSS 2**, **NVIDIA Image Scaling (NIS)**, **MAKO Spatial Scaler**, and **AMD FSR 1.0** — all runtime-detected per GPU with safe defaults.
- **Full Multi-Vendor Frame Generation & Low Latency:** Adds **NVIDIA DLSS Frame Generation & Multi-Frame Generation (2×/3×/4×/6×)** with VRR-ceiling Reflex pacing, **AMD Native Vulkan FSR Frame Generation**, **Intel XeSS Frame Generation + XeLL**, **Universal GPU Compute Optical-Flow Frame Generation (2×/3×/4×)** for all Vulkan GPUs, **NVIDIA Reflex**, **AMD Anti-Lag 2**, and opt-in **Experimental Frame Warp**.
- **Zero-Copy RomFS Storage (`TOTKRFS2` & `TOTKRFS3`):** Mount your `.nup` container or unpacked loose `romfs/` folder directly in-place with zero `romfs_packed` duplication (while remaining 100% compatible with existing `romfs_packed` installs).
- **Mission 1 Stability & Bloom/Lighting Fixes:** Adds guarded GPU memory/snapshot teardown to eliminate Mission 1 unload/transition crashes, plus `NoContraction`/FMZ and `IABS` shader fixes for cleaner bloom and lighting across NVIDIA, AMD, and Intel GPUs.
- **Display, Vulkan 1.4 & CPU Compatibility:** Tear-free `FIFO` V-Sync default, 3-mode **Windowed / Fullscreen / Borderless (DWM-Safe)** display support with automatic Windows 11 virtual-display protection, Vulkan 1.4 fast-path with ReBAR/non-ReBAR safety, **x86-64-v2 (SSE4.2)** universal CPU compatibility, and a Pure-Rust zero-PowerShell self-updater.

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🦀 100% Pure-Rust Toolchain & SM86 Shader Compiler
Zero Python runtime, zero `.NET` / C# shader translator. All 6 ARM64 modules (`main`, `subsdk0`, `subsdk1`, `subsdk2`, `subsdk3`, `sdk`) lift natively with **`st-recomp`**, and Ampere (`SM86`) shaders compile directly to Vulkan 1.3/1.4 SPIR-V via **`st-sm86-spirv`** into a single `shader-cache.pack`.

### 🖼️ Native 720p–4K, DLSS 4/4.5, FSR 4 & XeSS 2
Switch cleanly between **Original**, **720p**, **900p**, **1080p**, **1440p**, and **native 4K (2160p)** internal 3D resolutions with **Windowed / Fullscreen / Borderless (DWM-Safe)** (`F11` or `F1` menu), live **SMAA 1x**, **DLSS 4/4.5**, **FSR 4 / 3.1 / 1.0**, **XeSS 2**, **NIS**, **MAKO**, and colour presets.

### ⚡ Multi-Vendor Frame Generation & Low Latency
Includes **NVIDIA DLSS-G / MFG (2×–6×)**, **AMD Native Vulkan FSR-FG**, **Intel XeSS-FG**, and **Universal Optical-Flow FG (2×–4×)**, paired with **NVIDIA Reflex**, **AMD Anti-Lag 2**, **Intel XeLL**, and opt-in **Experimental Frame Warp** on a **Vulkan 1.3 / 1.4** renderer.

</td>
<td width="50%" valign="top">

### 🎯 Star Fox HUD F1 Menu & Themes
Press **F1** or **Esc** (or **Back + Y** on a controller) for the native settings overlay in the **Star Fox HUD** theme, with instant switching to **Light (White)** and **Dark (Black)** themes, a live FPS / frametime pill (`F10`), and automatic saving to `starfox.ini`.

### 🖥️ Native Setup Wizard, StarFoxLauncher & Zero-Copy Storage
Install cleanly with **`SteelTemple-StarFox-0.4.0-Full-Setup-Wizard.exe`** or the portable archive. The native Rust **StarFoxLauncher** verifies all 8 `1.0.2` ExeFS hashes, supports zero-copy `.nup` and loose `romfs/` mounting, builds `starfox.exe` locally with bundled LLVM & Ninja, and updates in 1 click without PowerShell.

### 🎮 Controllers, Locales, Mods & Save Folders
Supports Xbox, DualSense, Nintendo Switch / Switch 2 Pro controllers, and keyboard/mouse out of the box, with all 12 official game languages (`Auto` + `en-US`, `ja`, `fr`, `de`, `it`, `es`, `nl`, `pt`, `ru`, `ko`, `zh-Hans`, `zh-Hant`) and quick access to saves, mods, and logs.

</td>
</tr>
</table>

## 📊 Status (`0.4.0`)

| Area | State |
|---|---|
| Boot, title, cutscenes & menus | ✅ Working (sub-second cold boot) |
| 3D flight gameplay & lighting/shadows | ✅ Playable (locked 60 fps + Multi-Vendor FG) |
| Pure-Rust `st-sm86-spirv` SM86 shader pipeline | ✅ Working (`shader-cache.pack`, zero validation errors) |
| Native internal resolution (`original` – `2160p` 4K), DLSS 4/4.5, FSR 4/3.1, XeSS 2 & SMAA 1x | ✅ Working |
| Multi-vendor Frame Gen (DLSS-G, FSR-FG, XeSS-FG, Optical-Flow FG) & Low Latency | ✅ Working |
| Zero-copy `.nup` (`TOTKRFS2`) & loose `romfs/` (`TOTKRFS3`) | ✅ Working |
| Audio, saves, 12 locales & controller input | ✅ Working |
| Online play | ❌ Not supported, by design |

## 🚀 Quick start

**1. Install SteelTemple Star Fox `0.4.0`**

Download **`0.4.0`** from the **[Releases page](https://github.com/STS78721/SUNHOUND/releases/tag/0.4.0)**:
- Run **`SteelTemple-StarFox-0.4.0-Full-Setup-Wizard.exe`** (no administrator rights required), or extract **`SteelTemple-StarFox-0.4.0-Portable-StandAlone.zip`**.

**2. Build `starfox.exe` from your Star Fox 1.0.2 dump**

Open **StarFoxLauncher** → **Setup & Build**, select your **`.nup`** container or dump folder containing **`exefs/`** and **`romfs/`**, and click **RUN SETUP & BUILD GAME**.
StarFoxLauncher verifies all 8 `1.0.2` ExeFS SHA-256 hashes, indexes RomFS in-place (zero copy) or packs RomFS, lifts all 6 ARM64 modules via `st-recomp`, compiles `starfox.exe` natively, and supports 1-click shader pre-warming.

**3. Play:** click **PLAY STAR FOX** (or run `starfox.exe`).

## 🔄 Upgrading from `0.1.x` – `0.3.0`

- **From `0.3.0`:** Click **Check Updates** inside **StarFoxLauncher** for a 1-click pure-Rust in-app update, or run **`SteelTemple-StarFox-0.4.0-Full-Setup-Wizard.exe`** / extract **`SteelTemple-StarFox-0.4.0-Update.zip`** over your install folder. Your saves (`profile/`), `starfox.ini`, dumps, and `mods/` are preserved automatically.
- **From `0.1.x` / `0.2.0`:** Run **`SteelTemple-StarFox-0.4.0-Full-Setup-Wizard.exe`** over your existing folder. Legacy Python/`.NET` files are cleaned automatically and **StarFoxLauncher** offers **Update & Relink v0.4.0** in one click.

## 🖥️ Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 64-bit | Windows 11 |
| CPU | x86-64 with SSE4.2 (`x86-64-v2`) | 8 cores or more |
| GPU | Vulkan 1.3, 6 GB VRAM | NVIDIA RTX 30/40/50, AMD RX 6000/7000/9000, or Intel Arc (8+ GB VRAM) |
| RAM | 16 GB | 32 GB |
| Disk | ~10 GB free (zero-copy `.nup`/loose RomFS) | NVMe SSD |

## ⚙️ Settings

Press **F1** / **Esc** in game or configure before launch inside **StarFoxLauncher**. Settings save cleanly to `starfox.ini` next to `starfox.exe`, and any option can also be overridden with `STARFOX_` / `NS2_` environment variables.

## 🔧 Under the hood

```mermaid
flowchart LR
    A["Your 1.0.2 dump<br/>.nup or ExeFS + RomFS"] --> B["st-recomp (Pure Rust)<br/>SHA-256 verify + ARM64 → C lifter"]
    B --> C["Generated C<br/>6 modules (main, subsdk0..3, sdk)"]
    C --> D["Bundled LLVM Clang + Ninja<br/>links locally on your PC"]
    E["runtime/<br/>NVN 2 on Vulkan 1.3/1.4,<br/>DLSS / FSR 4 / XeSS / FG,<br/>Horizon OS, Star Fox HUD F1 menu"] --> F["starfox.exe 🦊"]
    D --> F
    A --> G["Zero-copy TOTKRFS2/3<br/>or packed RomFS"] --> F
    H["st-sm86-spirv (Pure Rust)<br/>Ampere SM86 → Vulkan SPIR-V"] --> F
```

- **CPU:** *Star Fox*'s six ARM64 modules (`main`, `subsdk0`, `subsdk1`, `subsdk2`, `subsdk3`, `sdk`) are statically lifted to portable C by **`st-recomp`**; [`runtime/`](runtime/) supplies the Horizon OS kernel, asynchronous preemption, dynamic memory management, audio, controller input, and the Star Fox HUD settings overlay (`x86-64-v2` universal baseline).
- **GPU:** Switch 2 NVN 2 commands execute on **Vulkan 1.3 / 1.4** with Graphics Pipeline Libraries, **`st-sm86-spirv`** native Ampere SM86 → SPIR-V shader compilation (`shader-cache.pack`), full multi-vendor upscaling (**DLSS 4/4.5**, **FSR 4/3.1/1.0**, **XeSS 2**, **NIS**, **MAKO**), multi-vendor Frame Generation (**DLSS-G / MFG**, **AMD FSR-FG**, **Intel XeSS-FG**, **Optical-Flow FG**), low-latency pacing (**Reflex**, **Anti-Lag 2**, **XeLL**, opt-in **Experimental Frame Warp**), and live 3-pass compute **SMAA 1x**.
- **Launcher & Packaging:** **`StarFoxLauncher.exe`** (native Rust / egui) and the native MSVC SDL3/ImGui Setup Wizard ship with zero Python and zero `.NET` dependencies.

## 🙏 Credits & licence

Part of the SteelTemple recomp family alongside **[SkywardTears](https://github.com/STS78721/SkywardTears)**, **[WildWinds](https://github.com/STS78721/WildWinds)**, **[MKW-THWOMP](https://github.com/STS78721/MKW-THWOMP)**, **[YATMB](https://github.com/STS78721/YATMB)**, **[MTF-ShadowRacket](https://github.com/STS78721/MTF-ShadowRacket)**, **[SlowSeparation](https://github.com/STS78721/SlowSeparation)**, **[OOT-MASTERSWORD](https://github.com/STS78721/OOT-MASTERSWORD)**, **[dkb-BANANAS](https://github.com/STS78721/dkb-BANANAS)**, **[ORBIT](https://github.com/STS78721/ORBIT)**, **[SMBWONDERBLOOM](https://github.com/STS78721/SMBWONDERBLOOM)**, **[BYEGUIDE](https://github.com/STS78721/BYEGUIDE)**, **[SteelTempleSanctum](https://github.com/STS78721/SteelTempleSanctum)**, and **[totk-pc-recomp-SteelTempleBuild](https://github.com/STS78721/totk-pc-recomp-SteelTempleBuild)**. Built on **SteelTemple-RS** (`st-recomp`, `st-sm86-spirv`, `st-launcher`), **SDL3**, **Dear ImGui**, **Vulkan Memory Allocator (VMA)**, **NVIDIA Streamline SDK**, **AMD FidelityFX SDK**, **Intel XeSS SDK**, **MAKO Spatial Scaler**, **libopus**, **libvpx**, **dav1d**, **zstd**, and **SMAA**.

Licensed under the **GNU GPL v3 or later** (see [`LICENSE`](LICENSE)); permissive and third-party notices are preserved in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

<div align="center">

<sub>Star Fox is a trademark of Nintendo. This is an unofficial non-commercial fan research project, not affiliated with or endorsed by Nintendo. Please support the official release.</sub>

</div>
