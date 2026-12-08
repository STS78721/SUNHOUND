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
