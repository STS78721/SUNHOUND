## 0.4.1 — Scene & Character Lighting Fix, Ultrawide Crop Fix, Pure-Rust Linux AppImage, RecompLauncher & Cross-Title Stack Parity

- **Full Lighting & Shadow Parity Restored (`#2`):** Restored Star Fox's NVN 2 separate-texture / separate-sampler `c[0]`/`c[2]` handle resolution (`sep_textures` / `sep_samplers` in `nvn2_c0.h`, `gfx_shader.c`, and `vk_exec_draw.c`), `shadow_dummy()` `1.0` unshadowed depth stand-ins with `VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT` validation, `RS_PTRS=64`, and shadow-pass one-shot waits — completely eliminating the `0.4.0` black/dark General Pepper briefing room, Arwing, and Yaru De Pon lighting regression.
- **Ultrawide Window Crop Fix & Canonical Upscaler Scaling (`#2`):** Gated the TotK `OUTPUT_RES > 1920` crop override in `nvnWindowSetCrop()` on `GAME_QUIRK_TOTK_PATCH_RES` so `2560×1080` / wide windows keep Star Fox's exact `1920×1080` crop inside its `3840×2160` NVN swapchain (eliminating the quarter-screen `960×540` display bug); wired `NS2_UPSCALER_PRESET` into Star Fox's `render.resolution_scale` for automatic DLSS / FSR 4 / FSR 3.1 / XeSS scaling; hid UE5-only aspect/HUD dropdown entries and duplicate `Render Scale` on Star Fox in both F1 menu and `StarFoxLauncher`.
- **Audio Crackle & Shader Lowering Fixes:** Fixed periodic 64-frame (`1.33 ms`) ADPCM EOS silence gaps and voice counter resets in `audio_mixer.c` / `audren.c`, and added predicated-`EXIT` + trailing self-`BRA` / NOP-padding lowering in both runtime (`lower_to_maxwell.h`) and Pure-Rust offline (`st-sm86` / `ns2_xlate.exe`) shader compilers.
- **Vulkan & Low-BAR Hardening:** Added non-fatal `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` fallback in `storage_dummy()`, `rebar_mib >= 512` BAR guard in `vk_usnap.c` for 214–256 MiB non-ReBAR GPUs, and responsive 50-variant GPL prewarm progress flushes in `vk_pipeline.c`.
- **RecompLauncher, Pure-Rust Linux AppImage & Launcher QoL:** Added **`recomplauncher.json`** with headless `--prepare` support, upgraded Linux / Steam Deck packaging to a **100% Pure-Rust AppImage** (`glibc 2.31` Sniper + AMD FSR 4.1.2 / 3.1.6 bridge + `StartupWMClass=sunhound-launcher`), added trailing-TOC / 4-byte-aligned `.nup` & `TOTKRFS2` direct-NUP AOC support, accelerated `Update & Relink` (`-MMD`, `_hdr` write-if-changed, `files_identical` updater skip, `.st-lift-stamp`), and added silent startup update checks, Wayland `app_id`, and Diagnostics Save Backup / 2-click Reset.

## 0.4.0 — Full Multi-Vendor Upscaling & Frame Generation Stack, Zero-Copy RomFS & Mission 1 Stability

- **Full Multi-Vendor Upscaling Stack:** Added **NVIDIA DLSS 4 / 4.5** (DLAA through Ultra Performance + Transformer AI model presets), **AMD FSR 4 (4.1.2 ML) & FSR 3.1 (3.1.6)**, **Intel XeSS 2**, **NVIDIA Image Scaling (NIS)**, and **MAKO Spatial Scaler** alongside **AMD FSR 1.0**, all exposed in both the F1 Menu and `StarFoxLauncher.exe` with automatic GPU runtime detection.
- **Full Multi-Vendor Frame Generation & Low Latency:** Added **NVIDIA DLSS Frame Generation & Multi-Frame Generation (2×/3×/4×/6×)** with tear-free `FIFO` VRR-ceiling Reflex pacing, **AMD Native Vulkan FSR Frame Generation**, **Intel XeSS Frame Generation + XeLL**, **Universal GPU Compute Optical-Flow Frame Generation (2×/3×/4×)**, **NVIDIA Reflex**, **AMD Anti-Lag 2**, and opt-in **Experimental Frame Warp**.
- **Zero-Copy RomFS Storage (`TOTKRFS2` & `TOTKRFS3`):** Added direct in-place reading for both `.nup` dumps and unpacked loose `romfs/` directories without duplicating game assets into `romfs_packed/`, while retaining full backward compatibility with existing packed installs.
- **Mission 1 Stability & Bloom/Lighting Accuracy:** Added guarded GPU memory/snapshot teardown to eliminate Mission 1 unload/transition crashes, plus `NoContraction`/FMZ and `IABS` shader fixes for cleaner bloom and lighting across NVIDIA, AMD, and Intel GPUs.
- **Display, Vulkan 1.4 & CPU Compatibility:** Switched clean default present mode to tear-free **`FIFO`** (V-Sync ON), added 3-mode **Windowed / Fullscreen / Borderless (DWM-Safe)** support with automatic Windows 11 virtual-display protection, enabled Vulkan 1.4 fast-paths with ReBAR/non-ReBAR safety, compiled the prebuilt runtime for universal **`x86-64-v2` (SSE4.2)** CPUs, and upgraded `StarFoxLauncher.exe` to a pure-Rust zero-PowerShell self-updater.

## 0.3.0 — 100% Pure-Rust Pipeline & Auto-Updating Launcher

- **100% Pure-Rust SM86 Shader Compiler (`st-sm86-spirv`):** Replaced the legacy C#/.NET shader translator with a native Rust Ampere SM86 → Vulkan 1.3 SPIR-V compiler (`bin/ns2_xlate.exe`), removing all `.NET` dependencies while keeping full visual and performance parity.
- **Built-In 1-Click GitHub Auto-Updater:** Added in-app update checking, SHA-256 verification, and rollback-safe upgrade installation to `StarFoxLauncher.exe` (preserving saves, `starfox.ini`, dumps, and mods).
- **Automatic Translator Sync & 1-Click Relink:** Upgrading from `0.1.x` or `0.2.0` automatically syncs `ns2_xlate.exe`/`ns2_xlate.id`, clears stale pipeline caches, removes obsolete legacy `python/` directories, and exposes a 1-click **Update & Relink v0.3.0** button.
- **F1 Menu Theme Selector in Launcher:** Added direct F1 Menu Theme selection (**Star Fox Tactical Navy**, **Light (White)**, **Dark (Black)**) in `StarFoxLauncher.exe` → **Settings**.

## 0.2.0 — Pure-Rust Toolchain & Native Rust Launcher

- Replaced the embedded Python toolchain and launcher with native Rust `st-recomp.exe` and `StarFoxLauncher.exe` (zero Python runtime) and native MSVC SDL3/ImGui Setup Wizard.

## 0.1.1

- Fixed `StarFoxLauncher.py` omitting `subsdk3` from `--modules` and `gen_ready` during client setup (all 6 static NSO modules `main`, `subsdk0`, `subsdk1`, `subsdk2`, `subsdk3`, and `sdk` are now lifted and linked).
- Fixed isolated Python (`-I`) `sys.path` import in `tools/romfs_index.py`.
- Updated ExeFS prompt/error text in `StarFoxLauncher.py` and `starfox_dump.py` to list all eight ExeFS files (`main` … `subsdk3`).
- Added automated AST import-closure, Launcher-to-`expected-starfox102.json` module parity, and isolated `-B -I` smoke gates to `tools/build_starfox_release.py`.

# Changelog

All notable changes to **SteelTemple Star Fox** are documented here.

## [0.1.0] - 2026-11-23 (Early Release)

### Added
- **Initial Windows PC Static Recompilation (`Star Fox 1.0.2`):** Statically lifts and compiles `main`, `subsdk0`, `subsdk1`, `subsdk2`, `subsdk3`, and `sdk` into a native x86-64 `starfox.exe` with Vulkan 1.3 rendering and Horizon OS runtime.
- **Full Lighting, Shadows & Indirect/IBL Parity:** Full NVN 2 graphics `c[2]` and compute `c[0]` separate-texture/sampler binding support, volumetric lighting compute storage image handling, and shadow depth-comparison safety for accurate character, cockpit, and environment lighting with zero Vulkan validation errors.
- **True Native 720p–4K Resolution & Live SMAA 1x:** Unlocks full native internal 3D rendering (`Original`, `720p`, `900p`, `1080p`, `1440p`, and native `4K / 2160p`) with automatic physical memory heap scaling and a live 3-pass compute **SMAA 1x** morphological anti-aliasing toggle in the `F1` Graphics menu and `StarFoxLauncher`.
- **Locked 60 FPS Gameplay Performance:** Eliminated per-call virtual memory query syscalls in render config hooks, cached hot environment/operation-mode lookups, and raised the NVN 2 shader control-block size cap so gameplay shaders translate cleanly with zero log spam.
- **Custom Star Fox HUD `F1` Menu, Launcher & Setup Wizard:** Orbital cockpit navy, emerald-cyan, and squadron gold UI theme across the `F1` menu, `StarFoxLauncher.exe`, and native SDL3/ImGui Setup Wizard + uninstaller, complete with original Arwing icon and tactical emblem artwork.
- **Clean Zero-Config Defaults:** Fresh installs always launch at `1920x1080` windowed with safe hardware-agnostic settings; no copyrighted game files, saves, or developer `.ini` files are ever bundled.
