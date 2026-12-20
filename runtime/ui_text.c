// Catalog of the text the host shows the player (ui_text.h). One array per catalog language, indexed by UiTextId: a new
// string gets an id in ui_text.h and an entry in every language that has one (a missing entry falls back to English).
// The software keyboard has every language; the menu has English and Russian.
#include <stdatomic.h>
#include <string.h>

#include "cfg.h"
#include "ov.h"
#include "platform/platform.h"
#include "ui_text.h"

typedef struct { const char *lang; const char *const *text; } Row;

// The language names are the same in every row.
#define LANG_NAMES \
    [UI_MENU_LANGNAME_EN] = "English", [UI_MENU_LANGNAME_JA] = "日本語", [UI_MENU_LANGNAME_FR] = "Français", \
    [UI_MENU_LANGNAME_DE] = "Deutsch", [UI_MENU_LANGNAME_IT] = "Italiano", [UI_MENU_LANGNAME_ES] = "Español", \
    [UI_MENU_LANGNAME_NL] = "Nederlands", [UI_MENU_LANGNAME_PT_BR] = "Português (Brasil)", [UI_MENU_LANGNAME_RU] = "Русский", \
    [UI_MENU_LANGNAME_ZH_HANS] = "简体中文", [UI_MENU_LANGNAME_ZH_HANT] = "繁體中文", [UI_MENU_LANGNAME_KO] = "한국어"

// SWKBD: TITLE, PROMPT, DEFAULT_NAME (at most 9 UTF-16 units, no '@' '%' '\'), OK, CANCEL, PAD_HINT.
#define SWKBD(title, prompt, name, ok, cancel, hint) \
    [UI_SWKBD_TITLE] = title, [UI_SWKBD_PROMPT] = prompt, [UI_SWKBD_DEFAULT_NAME] = name, [UI_SWKBD_OK] = ok, \
    [UI_SWKBD_CANCEL] = cancel, [UI_SWKBD_PAD_HINT] = hint, LANG_NAMES

static const char *const text_en[UI_TEXT_COUNT] = {
    SWKBD("Text entry", "Enter a name", "Player", "OK", "Cancel", "Controller: A = OK, B = Cancel"),

    [UI_MENU_TITLE] = "Settings",
    [UI_MENU_TAB_SCREEN] = "Screen", [UI_MENU_TAB_GAME] = "Game", [UI_MENU_TAB_SOUND] = "Sound",
    [UI_MENU_TAB_CONTROLS] = "Controls", [UI_MENU_TAB_MENU] = "Menu", [UI_MENU_TAB_ADVANCED] = "Advanced",
    [UI_MENU_TAB_DISPLAY] = "Display", [UI_MENU_TAB_GRAPHICS] = "Graphics", [UI_MENU_TAB_SYSTEM] = "System",
    [UI_MENU_VSYNC] = "V-Sync",
    [UI_MENU_VSYNC_DESC] = "Waits for the monitor before showing a frame, as the console does: no tearing. Off shows frames at once (lower latency, may tear).",
    [UI_MENU_RUMBLE] = "Rumble", [UI_MENU_RUMBLE_DESC] = "How strongly the controller vibrates.",
    [UI_MENU_RUMBLE_LOW] = "Low", [UI_MENU_RUMBLE_NORMAL] = "Normal", [UI_MENU_RUMBLE_STRONG] = "Strong",
    [UI_MENU_CONSOLE_MODE_DESC] = "Plays the game as on a docked Switch 2 (TV) or in handheld mode. The game picks its own resolution and detail for each mode.",
    [UI_MENU_FRAME_LIMIT_DESC] = "The game runs at 60 frames per second on the console. 30 halves the GPU load.",
    [UI_MENU_MEMORY_MODE_DESC] = "How the GPU reads the game's memory. Auto (Mirror on discrete GPUs, Import on integrated GPUs) is fastest.",
    [UI_MENU_MEMORY_IMPORT_REC] = "Import (iGPU / UMA)",
    [UI_MENU_GPU_DESC_RESTART] = "The graphics card that draws the game.",
    [UI_MENU_HINT_OK] = "OK", [UI_MENU_HINT_BACK] = "Back",
    [UI_MENU_THEME] = "Menu theme",
    [UI_MENU_THEME_STORYBOOK] = "Storybook Meadow",
    [UI_MENU_THEME_STARFOX] = "Star Fox HUD",
    [UI_MENU_THEME_TENNIS] = "SteelTemple ShadowRacket", [UI_MENU_THEME_LIGHT] = "Light", [UI_MENU_THEME_DARK] = "Dark",
    [UI_MENU_THEME_DESC] = "The colours and visual motif of this menu. Light: grey and white with cyan. Dark: black with red accents.",
    [UI_MENU_THEME_DESC_STORYBOOK] = "The colours and visual motif of this menu. Storybook Meadow: lush meadow emerald, warm parchment text, golden stars and spotted egg emblem. Light: grey and white with cyan. Dark: black with red accents.",
    [UI_MENU_THEME_DESC_STARFOX] = "The colours and visual motif of this menu. Star Fox HUD: orbital cockpit navy, tactical emerald-cyan accents and Arwing crest. Light: grey and white with cyan. Dark: black with red accents.",
    [UI_MENU_CONTINUE] = "Continue", [UI_MENU_QUIT] = "Quit game",
    [UI_MENU_ON] = "On", [UI_MENU_OFF] = "Off", [UI_MENU_AUTO] = "Automatic", [UI_MENU_DEFAULT_MARK] = "default",
    [UI_MENU_AFTER_RESTART] = "after restart", [UI_MENU_SET_BY_ENV] = "set by environment variable",
    [UI_MENU_SAVE_FAILED] = "could not save settings",
    [UI_MENU_VERSION] = "PC %s  ·  update %s",

    [UI_MENU_FULLSCREEN] = "Fullscreen", [UI_MENU_FULLSCREEN_DESC] = "Fills the screen with the game; F11 toggles it.",
    [UI_MENU_WINDOW_SIZE] = "Window size", [UI_MENU_WINDOW_SIZE_DESC] = "Size of the game window when not fullscreen.",
    [UI_MENU_WINDOW_SIZE_CUSTOM] = "Custom",
    [UI_MENU_WINDOWED_ONLY] = "Only available in windowed mode",
    [UI_MENU_PRESENT] = "Presentation", [UI_MENU_PRESENT_DESC] = "How finished frames reach the screen.",
    [UI_MENU_PRESENT_MAILBOX] = "Mailbox", [UI_MENU_PRESENT_VSYNC] = "VSync", [UI_MENU_PRESENT_IMMEDIATE] = "Immediate",
    [UI_MENU_PRESENT_IN_USE] = "in use: %s",
    [UI_MENU_GPU] = "Graphics card", [UI_MENU_GPU_DESC] = "The Vulkan device that draws the game.",
    [UI_MENU_GPU_AUTO] = "Automatic",
    [UI_MENU_PERF_OVERLAY] = "Performance overlay",
    [UI_MENU_PERF_OVERLAY_DESC] = "Frame rate in the top right corner. Full adds frame times with a graph, CPU, GPU and "
                                  "memory load, temperatures and the render thread's waits. F10 cycles the modes.",
    [UI_MENU_PERF_OFF] = "Off", [UI_MENU_PERF_FPS] = "FPS", [UI_MENU_PERF_FULL] = "Full",
    // printf format of the overlay line in FPS mode: the frame rate
    [UI_PERF_LINE_FPS] = "%.0f fps",
    [UI_MENU_GRAPHICS] = "Picture",
    [UI_MENU_RESOLUTION] = "Internal resolution",
    [UI_MENU_RESOLUTION_DESC] = "Internal frame size (3D and HUD). Original uses the console tier. Higher values "
                                "turn off dynamic shrink where supported. Restart.",
    [UI_MENU_RESOLUTION_ORIGINAL] = "Original",
    [UI_MENU_ANISO] = "Anisotropic filtering",
    [UI_MENU_ANISO_DESC] = "Minimum anisotropy on mipmapped textures (ground, lines, terrain). Game keeps the title's "
                           "own setting; 8 / 16 restore angled detail lost at distance. Restart.",
    [UI_MENU_ANISO_GAME] = "Game",
    [UI_MENU_OUTPUT_RES] = "Render resolution",
    [UI_MENU_OUTPUT_RES_DESC] = "The size the game draws its picture and interface in. Above 1920 x 1080 the game needs "
                                "more video memory and GPU time. A wider size (21:9) widens the camera's view and moves "
                                "the HUD to the screen's corners; a taller one (16:10, Steam Deck) moves it to the top "
                                "and bottom edges.",
    [UI_MENU_RENDER_SCALE] = "Render scale (UE5 TSR)",
    [UI_MENU_RENDER_SCALE_DESC] = "Internal UE5 3D render resolution percentage (r.ScreenPercentage). Below 100% uses UE5 "
                                  "Temporal Super Resolution for higher FPS; above 100% supersamples. Restart to apply.",
    [UI_MENU_RENDER_SCALE_GAME] = "Game Default",
    [UI_MENU_UPSCALER] = "Upscaler",
    [UI_MENU_UPSCALER_DESC] = "Super resolution and scaling: AMD FSR 1.0 (default), AMD FSR 4 (4.1.2 ML — Windows, "
                              "Linux & Steam Deck), AMD FSR 3.1 (temporal), NVIDIA Streamline DLSS 4/4.5 (RTX), "
                              "Intel XeSS 2 (Windows), NVIDIA NIS, MAKO Scaler, Bilinear, or Off. Restart for temporal modes.",
    [UI_MENU_UPSCALER_FSR] = "AMD FSR 1", [UI_MENU_UPSCALER_FSR3] = "AMD FSR 3.1",
    [UI_MENU_UPSCALER_FSR3_DESC] = "AMD FidelityFX Super Resolution 3.1 with decoupled temporal upscaling and frame pacing.",
    [UI_MENU_UPSCALER_BILINEAR] = "Bilinear",
    [UI_MENU_UPSCALE_PRESET] = "Upscaler quality preset",
    [UI_MENU_UPSCALE_PRESET_DESC] = "Internal 3D render scale for DLSS, FSR 4, FSR 3.1, and XeSS: Native AA / DLAA (100%), "
                                    "Ultra Quality (77%), Quality (67%), Balanced (58%), Performance (50%), Ultra Performance (33%). Restart.",
    [UI_MENU_DLSS_MODEL] = "DLSS AI model",
    [UI_MENU_DLSS_MODEL_DESC] = "NVIDIA Streamline DLSS neural model: Transformer 2 (DLSS 4.5 Preset M/L), Transformer "
                                "(DLSS 4 Preset K), CNN (Preset F), or Auto.",
    [UI_MENU_FSR4_MODEL] = "FSR 4 neural model",
    [UI_MENU_FSR4_MODEL_DESC] = "AMD FSR 4.1.2 model selection: Auto (FP8 on RDNA 4, INT8 on RDNA 3/2, INT8 Lite on "
                                "Steam Deck / non-AMD GPUs) or force INT8 Lite for faster handheld/iGPU inference. Restart.",
    [UI_MENU_FG_MODE] = "Frame Generation",
    [UI_MENU_FG_MODE_DESC] = "NVIDIA Streamline DLSS-G Multi-Frame Generation (RTX 40/50), AMD Native Vulkan FSR Frame Gen (4.0/3.1), Intel XeSS-FG (DX12 Interop), or Universal GPU Optical Flow (all Vulkan GPUs). Restart for DLSS-G.",
    [UI_MENU_FG_MULT] = "Frame Gen multiplier",
    [UI_MENU_FG_MULT_DESC] = "Presented frames per rendered frame (2x = 120 FPS, 3x = 180 FPS, 4x = 240 FPS, 6x on RTX 50).",
    [UI_MENU_REFLEX] = "NVIDIA Reflex Low Latency",
    [UI_MENU_REFLEX_DESC] = "Synchronises CPU simulation and GPU submission via VK_NV_low_latency2 / Streamline Reflex "
                            "to minimize input lag.",
    [UI_MENU_ANTILAG2] = "AMD Anti-Lag 2",
    [UI_MENU_ANTILAG2_DESC] = "Synchronises CPU frame pacing with GPU execution via VK_AMD_anti_lag to minimize click-to-photon "
                              "latency on AMD Radeon GPUs & Steam Deck.",
    [UI_MENU_FRAMEWARP] = "Frame Warp (Reflex 2 — Experimental)",
    [UI_MENU_FRAMEWARP_DESC] = "Experimental pure-Vulkan late camera reprojection (~0.09 ms at 4K) that works on NVIDIA, "
                               "AMD, Intel, and Steam Deck. Off by default; enable only for testing.",
    [UI_MENU_FRAMEWARP_MODE] = "Frame Warp mode (Experimental)",
    [UI_MENU_FRAMEWARP_MODE_DESC] = "Which late-latched input drives experimental Frame Warp: Auto (mouse/camera), "
                                    "Camera stick, Left stick, or Demo sweep.",
    [UI_MENU_XELL] = "Intel Xe Low Latency (XeLL)",
    [UI_MENU_XELL_DESC] = "Intel Xe Low Latency frame pacing for Intel Arc and Iris Xe graphics. Dynamically synchronizes "
                          "render dispatch and presentation to reduce click-to-photon latency.",
    [UI_MENU_XESS_QUALITY] = "Intel XeSS Quality Preset",
    [UI_MENU_XESS_QUALITY_DESC] = "Picks the Intel XeSS super sampling mode: Ultra Quality Plus (1.3x), Ultra Quality (1.5x), "
                                  "Quality (1.7x), Balanced (2.0x), Performance (2.3x), Ultra Performance (3.0x), or Native AA (1.0x). "
                                  "Accelerated by XMX AI matrix engines on Intel Arc, or universal DP4a vector neural instructions on other GPUs.",
    [UI_MENU_FXAA] = "Game anti-aliasing (FXAA)",
    [UI_MENU_FXAA_DESC] = "The game's own FXAA edge smoothing. It blurs fine detail a little.",
    [UI_MENU_SMAA] = "SMAA 1x Anti-Aliasing",
    [UI_MENU_SMAA_DESC] = "Subpixel Morphological Anti-Aliasing. High-quality morphological edge smoothing with zero temporal blur or ghosting.",
    [UI_MENU_AO] = "Ambient Occlusion",
    [UI_MENU_AO_DESC] = "Calculates contact shadows and depth-based ambient shading in real-time. SSAO provides fast hemisphere occlusion; HBAO delivers physically accurate horizon-based contact shadows.",
    [UI_MENU_AO_OFF] = "Off",
    [UI_MENU_AO_SSAO] = "SSAO (Fast)",
    [UI_MENU_AO_HBAO] = "HBAO (Accurate)",
    [UI_MENU_AO_INTENSITY] = "Ambient Occlusion Intensity",
    [UI_MENU_AO_INTENSITY_DESC] = "Controls the darkness and strength of the ambient occlusion contact shadows.",
    [UI_MENU_LOW_LATENCY] = "Low-latency mode",
    [UI_MENU_LOW_LATENCY_DESC] = "Reduces render queue latency with NVIDIA Reflex, AMD Anti-Lag 2, or Intel XeLL.",
    [UI_MENU_FRAME_GEN] = "Frame generation",
    [UI_MENU_FRAME_GEN_DESC] = "Enables frame interpolation with Nodix Super Motion, FSR 3.1 FG, or XeSS Frame Generation.",
    [UI_MENU_ASPECT] = "Aspect ratio",
    [UI_MENU_ASPECT_DESC] = "Display aspect ratio: 16:9 (Fit), Auto (matches display), Window (fills any window shape "
                            "Hor+/Vert+), native 21:9 Ultrawide, 32:9 Super Ultrawide (2160p renders 7680x2160), 16:10 "
                            "(Steam Deck), or Stretch. Restart to change the shape.",
    [UI_MENU_ASPECT_FIT] = "Black bars", [UI_MENU_ASPECT_STRETCH] = "Stretch",
    [UI_MENU_HUD_POSITION] = "HUD position",
    [UI_MENU_HUD_POSITION_DESC] = "On non-16:9 shapes (Window / 21:9 / 32:9 / 16:10): keep the HUD in the centred 16:9 "
                                  "area, or dock each piece to its screen edge or corner.",
    [UI_MENU_FOV] = "Field of view",
    [UI_MENU_FOV_DESC] = "How much of the world the camera shows, in percent of the game's own.",
    [UI_MENU_SHARPNESS] = "Upscaler sharpness",
    [UI_MENU_SHARPNESS_DESC] = "Adaptive RCAS sharpening strength for FSR 4, FSR 3.1, FSR 1.0, NVIDIA NIS, and MAKO Scaler; 0 turns it off.",
    [UI_MENU_SMRS_SHARPNESS] = "Super Motion sharpness",
    [UI_MENU_SMRS_SHARPNESS_DESC] = "Spatial reconstruction and edge enhancement filter; 0 turns it off.",
    [UI_MENU_FG_FLOW] = "Optical flow sensitivity",
    [UI_MENU_FG_FLOW_DESC] = "Motion-vector interpolation blend sensitivity for GPU Optical-Flow Frame Generation.",
    [UI_MENU_HDR_GROUP] = "HDR",
    [UI_MENU_HDR] = "HDR output",
    [UI_MENU_HDR_DESC] = "Native HDR10: the game's own HDR renderer writes a 10-bit picture for your display's range. "
                         "HDR must be on in the system's display settings.",
    [UI_MENU_HDR_NO_DISPLAY] = "the display is not in HDR mode",
    [UI_MENU_HDR_PEAK] = "Peak brightness",
    [UI_MENU_HDR_PEAK_DESC] = "The brightest the display can show. Highlights are tone mapped to end here.",
    [UI_MENU_HDR_PAPER] = "Paper white",
    [UI_MENU_HDR_PAPER_DESC] = "Brightness of plain white surfaces in the 3D scene, and with it of the whole picture. "
                               "203 is the HDR reference white.",
    [UI_MENU_HDR_UI] = "Interface brightness",
    [UI_MENU_HDR_UI_DESC] = "Brightness of white in the game's interface and in this menu.",
    [UI_MENU_DLSS5_GROUP] = "DLSS 5",
    [UI_MENU_DLSS5] = "Neural Rendering",
    [UI_MENU_DLSS5_DESC] = "NVIDIA's DLSS 5 model reworks light and materials in the upscaled 3D scene. Needs your own "
                           "nvngx_dlssnr.dll beside the game's executable, and DLSS, FSR 3/4 or XeSS as the upscaler.",
    [UI_MENU_DLSS5_NO_FILE] = "nvngx_dlssnr.dll is not beside the executable",
    [UI_MENU_DLSS5_NO_GPU] = "this GPU cannot run it",
    [UI_MENU_DLSS5_NO_SR] = "needs DLSS, FSR 3/4 or XeSS (restart)",
    [UI_MENU_DLSS5_FAILED] = "the driver or the model refused; see the log",
    [UI_MENU_DLSS5_STYLE] = "Style",
    [UI_MENU_DLSS5_STYLE_DESC] = "Default is the strongest, Natural keeps closer to the game's own tones, Cinematic is softer.",
    [UI_MENU_DLSS5_PRESET] = "Model preset",
    [UI_MENU_DLSS5_PRESET_DESC] = "Which of the library's models runs. Auto lets it choose.",
    [UI_MENU_DLSS5_INTENSITY] = "Intensity",
    [UI_MENU_DLSS5_INTENSITY_DESC] = "Overall strength. A change takes hold half a second after you stop moving the slider.",
    [UI_MENU_DLSS5_STRUCTURE] = "Local structure",
    [UI_MENU_DLSS5_STRUCTURE_DESC] = "How strongly the model works fine detail and surfaces.",
    [UI_MENU_DLSS5_TONE] = "Local tone",
    [UI_MENU_DLSS5_TONE_DESC] = "How strongly the model reworks local light and shade.",
    [UI_MENU_STEREO_GROUP] = "Stereoscopic 3D",
    [UI_MENU_STEREO] = "3D output",
    [UI_MENU_STEREO_DESC] = "The game renders the scene twice, once for each eye. Side by side and over/under are for 3D TVs, "
                            "projectors and headsets; LeiaSR is for glasses-free displays such as Acer SpatialLabs. "
                            "Frame generation is off in 3D.",
    [UI_MENU_STEREO_SBS] = "Side by side",
    [UI_MENU_STEREO_OU] = "Over/under",
    [UI_MENU_STEREO_LEIA] = "LeiaSR display",
    [UI_MENU_STEREO_NO_RUNTIME] = "the SpatialLabs / LeiaSR software is missing or not running",
    [UI_MENU_STEREO_NO_DISPLAY] = "the window is not on a LeiaSR display",
    [UI_MENU_STEREO_NO_INTEROP] = "this graphics driver cannot share the picture with it",
    [UI_MENU_STEREO_DEPTH] = "Depth",
    [UI_MENU_STEREO_DEPTH_DESC] = "How far apart the two eyes' cameras are. Lower it if the background is hard to fuse.",
    [UI_MENU_STEREO_CONV] = "Convergence",
    [UI_MENU_STEREO_CONV_DESC] = "What appears at the depth of the screen. At 100 % it is Yoshi; lower values pull the screen "
                                 "towards you and push the scene behind it, higher ones bring more of the scene out.",
    [UI_MENU_STEREO_UI] = "Interface depth",
    [UI_MENU_STEREO_UI_DESC] = "Moves the game's interface behind the screen (above 0) or in front of it (below 0).",
    [UI_MENU_STEREO_SWAP] = "Swap eyes",
    [UI_MENU_STEREO_SWAP_DESC] = "For displays that show the pictures to the wrong eyes: near and far look reversed.",
    [UI_MENU_COLOR] = "Colour",
    [UI_MENU_COLOR_PRESET] = "Colour profile",
    [UI_MENU_COLOR_PRESET_DESC] = "Sets the four values below. Vivid: more contrast and saturation, shadows opened a "
                                  "little (made for OLED screens). Clarity: a little more contrast, saturation and "
                                  "brightness. Moving a value makes the profile Custom. The HUD changes with the picture; "
                                  "this menu does not.",
    [UI_MENU_COLOR_DEFAULT] = "Game's own", [UI_MENU_COLOR_VIVID] = "Vivid (OLED)", [UI_MENU_COLOR_CLARITY] = "Clarity",
    [UI_MENU_COLOR_CUSTOM] = "Custom",
    [UI_MENU_COLOR_BRIGHTNESS] = "Brightness", [UI_MENU_COLOR_BRIGHTNESS_DESC] = "Added to every colour; 0 leaves it.",
    [UI_MENU_COLOR_CONTRAST] = "Contrast",
    [UI_MENU_COLOR_CONTRAST_DESC] = "Spreads colours away from mid-grey (above 100 %) or towards it; 100 % leaves them.",
    [UI_MENU_COLOR_SATURATION] = "Saturation",
    [UI_MENU_COLOR_SATURATION_DESC] = "Colour strength against grey; 100 % leaves it.",
    [UI_MENU_COLOR_GAMMA] = "Gamma",
    [UI_MENU_COLOR_GAMMA_DESC] = "Below 1 brightens dark and middle tones, above 1 darkens them; 1 leaves them.",

    [UI_MENU_FPS_LIMIT] = "Frame rate limit",
    [UI_MENU_FPS_LIMIT_DESC] = "The most frames per second the game draws. Above 60 is experimental and needs Game speed "
                               "follows the clock.",
    [UI_MENU_FPS_30] = "30 FPS", [UI_MENU_FPS_40] = "40 FPS", [UI_MENU_FPS_45] = "45 FPS",
    [UI_MENU_FPS_60] = "60 FPS", [UI_MENU_FPS_90] = "90 FPS", [UI_MENU_FPS_120] = "120 FPS", [UI_MENU_FPS_144] = "144 FPS",
    // the monitor's refresh rate; printf format with the rate in Hz when it is known
    [UI_MENU_FPS_DISPLAY] = "Monitor rate", [UI_MENU_FPS_DISPLAY_HZ] = "Monitor rate (%.0f Hz)",
    [UI_MENU_REALTIME] = "Game speed follows the clock",
    [UI_MENU_REALTIME_DESC] = "Steps the game by real time, so a slow frame does not slow the game down.",
    [UI_MENU_CLOTH_REALTIME] = "Cloth on the clock",
    [UI_MENU_CLOTH_REALTIME_DESC] = "Steps cloth and hair by real time as well.",
    [UI_MENU_HIGHFPS_FIX] = "High frame rate fixes",
    [UI_MENU_HIGHFPS_FIX_DESC] = "Corrects physics that misbehave above 30 frames per second, and objects that stay see-through or invisible above 60.",
    [UI_MENU_GAME_LANG] = "Game language", [UI_MENU_GAME_LANG_DESC] = "Language of the game's text and voices.",
    [UI_MENU_GAME_LANG_AUTO] = "Automatic",
    [UI_MENU_OPERATION_MODE] = "Console mode",
    [UI_MENU_OPERATION_MODE_DESC] = "Docked renders internally at 1080p; Handheld renders at 720p (55% lighter GPU workload) - pair with FSR / XeSS upscaling for massive FPS gains.",
    [UI_MENU_MODE_DOCKED] = "Docked", [UI_MENU_MODE_HANDHELD] = "Handheld",
    [UI_MENU_ASSUME_FOCUS] = "Keep running out of focus",
    [UI_MENU_ASSUME_FOCUS_DESC] = "On (the default), the game keeps running while you are in another window, and the "
                                  "keyboard stays quiet until the window is in front again. Off, it pauses when its "
                                  "window loses focus, as on the Switch when Home is pressed; a load interrupted that "
                                  "way can stop for good.",

    [UI_MENU_VOLUME] = "Volume", [UI_MENU_VOLUME_DESC] = "Master volume of the game.",

    [UI_MENU_MOTION] = "Motion controls", [UI_MENU_MOTION_DESC] = "Aiming with the controller's gyroscope.",
    [UI_MENU_RUMBLE_STRENGTH] = "Vibration strength",
    [UI_MENU_RUMBLE_STRENGTH_DESC] = "How strong the controller vibrates.",
    [UI_MENU_RUMBLE_CURVE] = "Vibration curve",
    [UI_MENU_RUMBLE_CURVE_DESC] = "Lower values make weak vibration stronger.",
    [UI_MENU_RUMBLE_TRIGGERS] = "Trigger vibration (Xbox)",
    [UI_MENU_RUMBLE_TRIGGERS_DESC] = "Vibrates the triggers of an Xbox controller too.",
    [UI_MENU_PAD_BACKEND] = "Controller backend",
    [UI_MENU_PAD_BACKEND_DESC] = "Which Windows driver API reads controllers (restart required). Choose XInput only if a 2.4GHz wireless dongle (such as GameSir Cyclone 2) is not detected.",
    [UI_MENU_PAD_BACKEND_AUTO] = "Automatic", [UI_MENU_PAD_BACKEND_XINPUT] = "XInput only",
    [UI_MENU_PAD_BACKEND_ALL] = "All backends",
    [UI_MENU_PAD_LAYOUT] = "Button layout",
    [UI_MENU_PAD_LAYOUT_DESC] = "Which button is A. Nintendo: the right one, as on a Switch. Xbox: the bottom one, as "
                                "labelled on an Xbox controller (cross on a PlayStation controller). Automatic picks "
                                "Nintendo for controllers with Nintendo labels and Xbox for the others. Xbox prompts: "
                                "A is the right one as with Nintendo, and the game shows the Xbox labels (B for A, A "
                                "for B, Y for X, X for Y); the prompts change after a restart. The letters are part of the "
                                 "game's files, so a button you remap in Controls keeps the old letter on screen.",
    [UI_MENU_PAD_LAYOUT_AUTO] = "Automatic", [UI_MENU_PAD_LAYOUT_NINTENDO] = "Nintendo (A right)",
    [UI_MENU_PAD_LAYOUT_XBOX] = "Xbox (A bottom)", [UI_MENU_PAD_LAYOUT_XBOX_PROMPTS] = "Xbox prompts (A right)",
    [UI_MENU_PAD_LAYOUT_IN_USE] = "in use: %s",
    [UI_MENU_PAD_LAYOUT_PROMPTS_MISSING] = "prompt files missing: run the setup again",
    [UI_MENU_PAD_LAYOUT_PROMPTS_RESTART] = "prompts change after restart",
    [UI_MENU_STICK_DEADZONE] = "Stick dead zone",
    [UI_MENU_STICK_DEADZONE_DESC] = "How far a gamepad stick moves before the game sees it. Raise it if the character or the camera moves on its own.",
    [UI_MENU_MOUSE_SENS] = "Mouse camera sensitivity",
    [UI_MENU_MOUSE_SENS_DESC] = "How fast the mouse turns the camera.",
    [UI_MENU_GROUP_DUALSENSE] = "PlayStation DualSense Immersion",
    [UI_MENU_DUALSENSE] = "DualSense native USB & Bluetooth",
    [UI_MENU_DUALSENSE_DESC] = "Enables hardware-level haptic feedback and dynamic adaptive triggers on Sony DualSense controllers.",
    [UI_MENU_DUALSENSE_TRIGGERS] = "Adaptive triggers",
    [UI_MENU_DUALSENSE_TRIGGERS_DESC] = "Simulates physical trigger resistance, clicks, and recoil tailored to in-game actions.",
    [UI_MENU_DUALSENSE_TRIGGER_STRENGTH] = "Trigger effect strength",
    [UI_MENU_DUALSENSE_TRIGGER_STRENGTH_DESC] = "Scales the mechanical resistance felt on L2 and R2 triggers.",
    [UI_MENU_DUALSENSE_AUDIO] = "Controller speaker audio",
    [UI_MENU_DUALSENSE_AUDIO_DESC] = "Routes in-game haptic audio cues directly to the controller built-in speaker.",
    [UI_MENU_DUALSENSE_VOL] = "Controller speaker volume",
    [UI_MENU_DUALSENSE_VOL_DESC] = "Master volume level for the DualSense internal audio driver.",
    [UI_MENU_DUALSENSE_HAPTICS] = "Advanced DualSense voice-coil haptics",
    [UI_MENU_DUALSENSE_HAPTICS_DESC] = "High-definition dual actuator haptic vibrations.",
    [UI_MENU_AUDIO_CHANNELS] = "Audio channel format",
    [UI_MENU_AUDIO_CHANNELS_DESC] = "Speaker surround sound topology: Stereo, 5.1 Surround, or Auto-detect.",
    [UI_MENU_CHANNELS_AUTO] = "Automatic",
    [UI_MENU_CHANNELS_STEREO] = "Stereo (2.0)",
    [UI_MENU_CHANNELS_51] = "Surround (5.1)",

    [UI_BINDS_HELP] = "Select a cell and press A or Enter, then the key, mouse button or controller button. Delete or "
                      "X clears a cell. A key in use moves here; a controller button swaps with the one it replaces.",
    [UI_BINDS_COL_KEY1] = "Key 1", [UI_BINDS_COL_KEY2] = "Key 2", [UI_BINDS_COL_PAD] = "Controller",
    [UI_BINDS_GROUP_BUTTONS] = "Buttons", [UI_BINDS_GROUP_MOVE] = "Movement", [UI_BINDS_GROUP_CAMERA] = "Camera",
    [UI_BINDS_PRESS_KEY] = "Press a key or mouse button for %s",
    [UI_BINDS_PRESS_PAD] = "Press a controller button for %s",
    [UI_BINDS_CANCEL_HINT] = "Esc cancels, or wait %d s",
    [UI_BINDS_TAKEN] = "%s was taken from %s", [UI_BINDS_SWAPPED] = "%s swapped with %s",
    [UI_BINDS_RESET] = "Reset all buttons",
    [UI_BINDS_RESET_DESC] = "Back to the default keys and controller buttons. The button layout above applies again: remapped controller buttons stay where you put them until this reset.",
    [UI_BIND_A] = "A", [UI_BIND_B] = "B", [UI_BIND_X] = "X", [UI_BIND_Y] = "Y",
    [UI_BIND_LCLICK] = "Left stick click", [UI_BIND_RCLICK] = "Right stick click", [UI_BIND_L] = "L",
    [UI_BIND_R] = "R", [UI_BIND_ZL] = "ZL", [UI_BIND_ZR] = "ZR", [UI_BIND_PLUS] = "Plus", [UI_BIND_MINUS] = "Minus",
    [UI_BIND_LEFT] = "D-pad left", [UI_BIND_UP] = "D-pad up", [UI_BIND_RIGHT] = "D-pad right",
    [UI_BIND_DOWN] = "D-pad down",
    [UI_BIND_LSTICK_LEFT] = "Move left", [UI_BIND_LSTICK_UP] = "Move forward", [UI_BIND_LSTICK_RIGHT] = "Move right",
    [UI_BIND_LSTICK_DOWN] = "Move back",
    [UI_BIND_RSTICK_LEFT] = "Camera left", [UI_BIND_RSTICK_UP] = "Camera up", [UI_BIND_RSTICK_RIGHT] = "Camera right",
    [UI_BIND_RSTICK_DOWN] = "Camera down",
    [UI_BIND_DESC_A] = "Interact, pick up, talk.", [UI_BIND_DESC_B] = "Run, cancel, go back.",
    [UI_BIND_DESC_X] = "Jump.", [UI_BIND_DESC_Y] = "Attack.", [UI_BIND_DESC_LCLICK] = "Crouch.",
    [UI_BIND_DESC_RCLICK] = "First-person view.", [UI_BIND_DESC_L] = "Abilities.",
    [UI_BIND_DESC_R] = "Throw a weapon.", [UI_BIND_DESC_ZL] = "Shield, lock on.", [UI_BIND_DESC_ZR] = "Bow.",
    [UI_BIND_DESC_PLUS] = "Menu, inventory.", [UI_BIND_DESC_MINUS] = "Map.",
    [UI_BIND_DESC_DPAD] = "Quick-select.",
    [UI_BIND_DESC_MOVE] = "Moves the character like the left stick. The controller's left stick always works too.",
    [UI_BIND_DESC_CAMERA] = "Turns the camera like the right stick. The mouse and the controller's right stick always "
                            "work too.",
    [UI_KEY_SPACE] = "Space", [UI_KEY_TAB] = "Tab", [UI_KEY_LSHIFT] = "Left Shift", [UI_KEY_LCTRL] = "Left Ctrl",
    [UI_KEY_UP] = "Up arrow", [UI_KEY_DOWN] = "Down arrow", [UI_KEY_LEFT] = "Left arrow",
    [UI_KEY_RIGHT] = "Right arrow",
    [UI_KEY_MOUSE_L] = "Left mouse", [UI_KEY_MOUSE_R] = "Right mouse", [UI_KEY_MOUSE_M] = "Middle mouse",
    [UI_KEY_MOUSE_X1] = "Mouse 4", [UI_KEY_MOUSE_X2] = "Mouse 5",
    [UI_KEY_ENTER] = "Enter", [UI_KEY_BACKSPACE] = "Backspace", [UI_KEY_RSHIFT] = "Right Shift",
    [UI_KEY_RCTRL] = "Right Ctrl", [UI_KEY_LALT] = "Alt", [UI_KEY_CAPSLOCK] = "Caps Lock", [UI_KEY_INSERT] = "Insert",
    [UI_KEY_DELETE] = "Delete", [UI_KEY_HOME] = "Home", [UI_KEY_END] = "End", [UI_KEY_PAGEUP] = "Page Up",
    [UI_KEY_PAGEDOWN] = "Page Down", [UI_KEY_NUM_FMT] = "Num %s",
    [UI_PAD_SOUTH] = "Bottom button", [UI_PAD_EAST] = "Right button", [UI_PAD_WEST] = "Left button",
    [UI_PAD_NORTH] = "Top button", [UI_PAD_LSTICK] = "Left stick", [UI_PAD_RSTICK] = "Right stick",
    [UI_PAD_L] = "Left bumper", [UI_PAD_R] = "Right bumper", [UI_PAD_START] = "Start", [UI_PAD_BACK] = "Back",
    [UI_PAD_DPAD_LEFT] = "D-pad left", [UI_PAD_DPAD_UP] = "D-pad up", [UI_PAD_DPAD_RIGHT] = "D-pad right",
    [UI_PAD_DPAD_DOWN] = "D-pad down", [UI_PAD_ZL] = "Left trigger", [UI_PAD_ZR] = "Right trigger",
    [UI_PAD_LPADDLE1] = "Left back button", [UI_PAD_RPADDLE1] = "Right back button",
    [UI_PAD_LPADDLE2] = "Left back button 2", [UI_PAD_RPADDLE2] = "Right back button 2",
    [UI_PAD_CROSS] = "Cross", [UI_PAD_CIRCLE] = "Circle", [UI_PAD_SQUARE] = "Square", [UI_PAD_TRIANGLE] = "Triangle",

    [UI_MENU_MENU_LANG] = "Menu language", [UI_MENU_MENU_LANG_DESC] = "Language of this menu and the overlay.",
    [UI_MENU_MENU_LANG_AUTO] = "Automatic (from Windows)",

    [UI_MENU_ADV_WARNING] = "These settings are for testing and troubleshooting. Change them only when you know why.",
    [UI_MENU_GROUP_SCHED] = "Scheduling", [UI_MENU_GROUP_SHADERS] = "Shaders and pipelines",
    [UI_MENU_GROUP_TEXMEM] = "Textures and memory", [UI_MENU_GROUP_FIXES] = "Render fixes",
    [UI_MENU_GROUP_VULKAN] = "Vulkan", [UI_MENU_GROUP_DIAG] = "Diagnostics",
    [UI_MENU_ASYNC_PREEMPT] = "Virtual core preemption",
    [UI_MENU_ASYNC_PREEMPT_DESC] = "Lets a game thread interrupt another one on the same virtual core.",
    [UI_MENU_PREEMPT_OFF] = "Off", [UI_MENU_PREEMPT_ON] = "On", [UI_MENU_PREEMPT_INHERIT] = "Inheritance only",
    [UI_MENU_REPLAY_ASYNC] = "GPU frame prep on its own thread",
    [UI_MENU_REPLAY_ASYNC_DESC] = "Prepares frames for the GPU on a separate thread instead of the game thread. Adds up to one frame of latency.",
    [UI_MENU_TIMER_1MS] = "1 ms Windows timer",
    [UI_MENU_TIMER_1MS_DESC] = "Raises the system timer resolution to 1 ms for steadier frame pacing.",
    [UI_MENU_PIPE_WAIT] = "Waiting draw handling",
    [UI_MENU_PIPE_WAIT_DESC] = "Default keeps the current scheduling with a reserved worker for waiting draws; Old (draw) uses the previous scheduling.",
    [UI_MENU_PIPE_WAIT_DEFAULT] = "Default", [UI_MENU_PIPE_WAIT_DRAW] = "Old (draw)",
    [UI_MENU_PIPE_SKIP] = "Draws skipped while a pipeline builds",
    [UI_MENU_PIPE_SKIP_DESC] = "Which draws are dropped instead of waiting for their pipeline.",
    [UI_MENU_PIPE_SKIP_STRICT] = "Strict", [UI_MENU_PIPE_SKIP_ANY] = "Any",
    [UI_MENU_PIPE_SKIP_FULLSCREEN] = "Fullscreen passes",
    [UI_MENU_LIB_PREBUILD] = "Stage library prebuild",
    [UI_MENU_LIB_PREBUILD_DESC] = "Builds shader stage libraries ahead of time in the background.",
    [UI_MENU_LIB_PREBUILD_THREADS] = "Stage library prebuild threads",
    [UI_MENU_LIB_PREBUILD_THREADS_DESC] = "Threads used for the prebuild; Automatic picks a number from your CPU.",
    [UI_MENU_PIPE_PREBUILD] = "Pipeline prebuild",
    [UI_MENU_PIPE_PREBUILD_DESC] = "Builds known pipelines ahead of time.",
    [UI_MENU_PREWARM_XLATE] = "Translator prewarm",
    [UI_MENU_PREWARM_XLATE_DESC] = "Threads that translate known shaders at start; Automatic takes half the CPU threads, at most 16.",
    [UI_MENU_GPL] = "Graphics pipeline library",
    [UI_MENU_GPL_DESC] = "Uses the Vulkan pipeline library extension; turn off if your driver misbehaves with it.",
    [UI_MENU_ASTC] = "ASTC texture decoding", [UI_MENU_ASTC_DESC] = "Where compressed ASTC textures are decoded.",
    [UI_MENU_ASTC_AUTO] = "Automatic", [UI_MENU_ASTC_GPU] = "GPU shader", [UI_MENU_ASTC_NATIVE] = "Native",
    [UI_MENU_ASTC_CPU] = "CPU",
    [UI_MENU_MEMORY] = "GPU memory mode", [UI_MENU_MEMORY_DESC] = "How game memory is shared with the GPU.",
    [UI_MENU_MEMORY_AUTO] = "Automatic", [UI_MENU_MEMORY_IMPORT] = "Import", [UI_MENU_MEMORY_MIRROR] = "Mirror",
    [UI_MENU_MEMORY_VERIFY] = "Verify",
    [UI_MENU_TEX_ALIAS] = "Texture aliasing", [UI_MENU_TEX_ALIAS_DESC] = "A new texture created over a live texture's memory starts with that content instead of empty.",
    [UI_MENU_TEX_VRAM_PRESSURE] = "Texture memory limit", [UI_MENU_TEX_VRAM_PRESSURE_DESC] = "Percent of video memory above which textures the game released are dropped (they come back from storage when used again). 0 keeps them.",
    [UI_MENU_ASTC_BC] = "Compress ASTC to BC3", [UI_MENU_ASTC_BC_DESC] = "With the GPU decoder: re-encodes decoded ASTC textures to BC3, a quarter of the video memory. For GPUs with 4 GB or less; textures look slightly blockier.",
    [UI_MENU_LOD_GUARD] = "LOD guard", [UI_MENU_LOD_GUARD_DESC] = "Prevents objects flashing in the wrong place or a flat far field for a frame, by waiting for the game to finish rewriting level-of-detail data before the GPU reads it.",
    [UI_MENU_FIX_C0] = "Constant buffer fix",
    [UI_MENU_FIX_C0_DESC] = "Fills the driver-reserved constant bank c0 (storage sizes, dispatch size, point size, base instance) instead of reading zeros.",
    [UI_MENU_FIX_ZERO] = "Zero new GPU memory",
    [UI_MENU_FIX_ZERO_DESC] = "New GPU memory pools start zero-filled, as Switch memory does.",
    [UI_MENU_BIND_SKIP] = "Skip repeated binds",
    [UI_MENU_BIND_SKIP_DESC] = "Optimisation: skips bindings that did not change.",
    [UI_MENU_SHADER_MEMO] = "Shader memo", [UI_MENU_SHADER_MEMO_DESC] = "Optimisation: remembers shader lookups.",
    [UI_MENU_PIPE_MEMO] = "Pipeline memo", [UI_MENU_PIPE_MEMO_DESC] = "Optimisation: reuses the previous draw's pipeline when its state repeats.",
    [UI_MENU_TEX_MEMO] = "Texture binding memo", [UI_MENU_TEX_MEMO_DESC] = "Optimisation: remembers texture descriptors between draws.",
    [UI_MENU_DESC_TEMPLATE] = "Descriptor templates",
    [UI_MENU_DESC_TEMPLATE_DESC] = "Optimisation: updates descriptors in bulk.",
    [UI_MENU_PUSH_SKIP] = "Skip repeated push constants",
    [UI_MENU_PUSH_SKIP_DESC] = "Optimisation: skips push constants that did not change.",
    [UI_MENU_SPLIT_DRAWS] = "Early GPU submission",
    [UI_MENU_SPLIT_DRAWS_DESC] = "Submits GPU work in parts every N draws between passes so the GPU starts earlier; 0 turns it off.",
    [UI_MENU_VK_VALIDATION] = "Validation layer",
    [UI_MENU_VK_VALIDATION_DESC] = "Checks every Vulkan call and slows the game down a lot.",
    [UI_MENU_VK_VALIDATION_MISSING] = "The validation layer is not installed.",
    [UI_MENU_VK_DYN_VERTEX] = "Dynamic vertex state",
    [UI_MENU_VK_DYN_VERTEX_DESC] = "Forces dynamic vertex input on or off; the default depends on the GPU.",
    [UI_MENU_VK_DYN_A2C] = "Dynamic alpha to coverage",
    [UI_MENU_VK_DYN_A2C_DESC] = "Forces dynamic alpha to coverage on or off. Default: off on AMD's driver for RDNA 2 and "
                                "older, which draws characters black with it, on elsewhere.",
    [UI_MENU_VK_SUBGROUP_PIN] = "Pin subgroup size", [UI_MENU_VK_SUBGROUP_PIN_DESC] = "Fixes the shader subgroup size.",
    [UI_MENU_TRACE] = "Performance log", [UI_MENU_TRACE_DESC] = "Writes frame timings to a file.",
    [UI_MENU_FLIGHT] = "Flight recorder",
    [UI_MENU_FLIGHT_DESC] = "Keeps a short history and saves it when a frame freezes.",
    [UI_MENU_FLIGHT_SPIKE_MS] = "Freeze threshold (ms)",
    [UI_MENU_FLIGHT_SPIKE_MS_DESC] = "Frame time that counts as a freeze.",
    [UI_MENU_INPUT_RECORD] = "Input recording",
    [UI_MENU_INPUT_RECORD_DESC] = "Writes your inputs to a file for bug reports.",
    [UI_MENU_OPEN_LOG] = "Open log folder", [UI_MENU_OPEN_LOG_DESC] = "Shows the folder with the log files.",
    [UI_MENU_COPY_INFO] = "Copy system info",
    [UI_MENU_COPY_INFO_DESC] = "Copies GPU, driver, CPU, RAM and changed settings to the clipboard.",
    [UI_MENU_COPY_INFO_DONE] = "Copied", [UI_MENU_ACTION_FAILED] = "did not work",
    [UI_MENU_RESET] = "Reset all settings to defaults", [UI_MENU_RESET_DESC] = "Applies to every tab.",
    [UI_MENU_RESET_CONFIRM] = "Reset every setting to its default?", [UI_MENU_RESET_YES] = "Reset",
    [UI_MENU_RESET_NO] = "Cancel",

    [UI_MENU_OV_FPS] = "%.0f FPS", [UI_MENU_OV_FRAME_MS] = "%.1f ms", [UI_MENU_OV_GAME_PCT] = "game %.0f%%",
    [UI_MENU_OV_MAX_MS] = "max %.1f ms",
    [UI_MENU_OV_GPU] = "GPU", [UI_MENU_OV_CPU] = "CPU", [UI_MENU_OV_RAM] = "RAM", [UI_MENU_OV_VRAM] = "VRAM",
    [UI_MENU_OV_TEMP] = "Temperature", [UI_MENU_OV_POWER] = "Power", [UI_MENU_OV_CLOCK] = "Clock",
    [UI_MENU_OV_NONE] = "-",
    [UI_MENU_OV_REPLAY] = "GPU frame prep", [UI_MENU_OV_GPU_TIME] = "GPU busy per frame",
    [UI_MENU_OV_PIPE_WAIT] = "Pipeline waits",
    [UI_MENU_OV_SHADER_WAIT] = "Shader waits", [UI_MENU_OV_TEX_UPLOADS] = "Texture uploads",
    [UI_MENU_OV_FMT_PCT] = "%.0f%%", [UI_MENU_OV_FMT_TEMP] = "%.0f °C", [UI_MENU_OV_FMT_POWER] = "%.0f W",
    [UI_MENU_OV_FMT_MHZ] = "%.0f MHz", [UI_MENU_OV_FMT_GB] = "%.1f GB", [UI_MENU_OV_FMT_GB_OF] = "/ %.1f GB",
    [UI_MENU_OV_GAME_GB] = "game %.1f GB", [UI_MENU_OV_FMT_MS] = "%.2f ms", [UI_MENU_OV_PER_FRAME] = "%.1f per frame",
    [UI_MENU_OV_WINDOW] = "Window", [UI_MENU_OV_OUTPUT] = "Game image", [UI_MENU_OV_SCENE] = "3D scene",
    [UI_MENU_OV_SCALING] = "Scaling", [UI_MENU_OV_FPS_LABEL] = "FPS", [UI_MENU_OV_FRAME_LABEL] = "Frame", [UI_MENU_OV_FMT_FPS] = "%.0f",
    [UI_MENU_OV_LOW1] = "1%% low %.0f", [UI_MENU_OV_LOW01] = "0.1%% low %.0f",
    [UI_MENU_OV_SCALE_DOWN] = "bilinear (FSR only enlarges)",
    [UI_MENU_OV_LIMIT] = "Frame limit", [UI_MENU_OV_PRESENT] = "Presentation",
    [UI_MENU_OV_FMT_SIZE] = "%ux%u", [UI_MENU_OV_FMT_SCENE] = "%ux%u, %.0f%%",
    [UI_MENU_OV_FMT_FSR] = "AMD FSR 1, sharpness %d%%", [UI_MENU_OV_SCALE_NONE] = "none (1:1)",
    [UI_MENU_OV_SCALE_BILINEAR] = "bilinear",
};

static const char *const text_ru[UI_TEXT_COUNT] = {
    SWKBD("Ввод текста", "Введите имя", "Игрок", "ОК", "Отмена", "Контроллер: A — ОК, B — отмена"),

    [UI_MENU_TITLE] = "Настройки",
    [UI_MENU_TAB_SCREEN] = "Экран", [UI_MENU_TAB_GAME] = "Игра", [UI_MENU_TAB_SOUND] = "Звук",
    [UI_MENU_TAB_CONTROLS] = "Управление", [UI_MENU_TAB_MENU] = "Меню", [UI_MENU_TAB_ADVANCED] = "Дополнительно",
    [UI_MENU_TAB_DISPLAY] = "Экран", [UI_MENU_TAB_GRAPHICS] = "Графика", [UI_MENU_TAB_SYSTEM] = "Система",
    [UI_MENU_VSYNC] = "Вертикальная синхронизация",
    [UI_MENU_VSYNC_DESC] = "Ждёт обновления монитора перед показом кадра, без разрывов изображения.",
    [UI_MENU_RUMBLE] = "Вибрация", [UI_MENU_RUMBLE_DESC] = "Сила вибрации контроллера.",
    [UI_MENU_RUMBLE_LOW] = "Слабая", [UI_MENU_RUMBLE_NORMAL] = "Обычная", [UI_MENU_RUMBLE_STRONG] = "Сильная",
    [UI_MENU_CONSOLE_MODE_DESC] = "Режим консоли Switch 2: ТВ (док-станция) или портативный.",
    [UI_MENU_FRAME_LIMIT_DESC] = "Ограничение частоты кадров (на консоли — 60 к/с).",
    [UI_MENU_MEMORY_MODE_DESC] = "Способ доступа GPU к памяти игры. Авто (Зеркало на дискретных GPU, Импорт на встроенных) — быстрее всего.",
    [UI_MENU_MEMORY_IMPORT_REC] = "Импорт (встроенные GPU / UMA)",
    [UI_MENU_GPU_DESC_RESTART] = "Видеокарта для отрисовки игры.",
    [UI_MENU_HINT_OK] = "OK", [UI_MENU_HINT_BACK] = "Назад",
    [UI_MENU_THEME] = "Тема меню",
    [UI_MENU_THEME_STORYBOOK] = "Сказочный луг",
    [UI_MENU_THEME_STARFOX] = "Star Fox HUD",
    [UI_MENU_THEME_TENNIS] = "SteelTemple ShadowRacket", [UI_MENU_THEME_LIGHT] = "Светлая", [UI_MENU_THEME_DARK] = "Тёмная",
    [UI_MENU_THEME_DESC] = "Цвета и оформление меню. Светлая: серый и белый. Тёмная: чёрный с красным.",
    [UI_MENU_THEME_DESC_STORYBOOK] = "Цвета и оформление меню. Сказочный луг: изумрудный лес, тёплый пергамент, золотые звёзды и пятнистое яйцо. Светлая: серый и белый. Тёмная: чёрный с красным.",
    [UI_MENU_THEME_DESC_STARFOX] = "Цвета и оформление меню. Star Fox HUD: орбитальный синий, тактический изумрудно-бирюзовый акцент и эмблема Arwing. Светлая: серый и белый. Тёмная: чёрный с красным.",
    [UI_MENU_CONTINUE] = "Продолжить", [UI_MENU_QUIT] = "Выйти из игры",
    [UI_MENU_ON] = "Вкл.", [UI_MENU_OFF] = "Выкл.", [UI_MENU_AUTO] = "Автоматически",
    [UI_MENU_DEFAULT_MARK] = "по умолчанию",
    [UI_MENU_AFTER_RESTART] = "после перезапуска", [UI_MENU_SET_BY_ENV] = "задано переменной окружения",
    [UI_MENU_SAVE_FAILED] = "не удалось сохранить настройки",
    [UI_MENU_VERSION] = "PC %s  ·  обновление %s",

    [UI_MENU_FULLSCREEN] = "Полный экран", [UI_MENU_FULLSCREEN_DESC] = "Игра на весь экран; F11 переключает режим.",
    [UI_MENU_WINDOW_SIZE] = "Размер окна", [UI_MENU_WINDOW_SIZE_DESC] = "Размер окна игры вне полноэкранного режима.",
    [UI_MENU_WINDOW_SIZE_CUSTOM] = "Другой",
    [UI_MENU_WINDOWED_ONLY] = "Доступно только в оконном режиме",
    [UI_MENU_PRESENT] = "Вывод кадров", [UI_MENU_PRESENT_DESC] = "Как готовые кадры попадают на экран.",
    [UI_MENU_PRESENT_MAILBOX] = "Mailbox", [UI_MENU_PRESENT_VSYNC] = "Вертикальная синхронизация",
    [UI_MENU_PRESENT_IMMEDIATE] = "Без ожидания",
    [UI_MENU_PRESENT_IN_USE] = "сейчас: %s",
    [UI_MENU_GPU] = "Видеокарта", [UI_MENU_GPU_DESC] = "Устройство Vulkan, которое рисует игру.",
    [UI_MENU_GPU_AUTO] = "Автоматически",
    [UI_MENU_PERF_OVERLAY] = "Индикатор производительности",
    [UI_MENU_PERF_OVERLAY_DESC] = "Частота кадров в правом верхнем углу. «Полный» добавляет время кадров с графиком, "
                                  "загрузку ЦП, GPU и памяти, температуры и ожидания потока отрисовки. F10 переключает "
                                  "режимы.",
    [UI_MENU_PERF_OFF] = "Выкл.", [UI_MENU_PERF_FPS] = "FPS", [UI_MENU_PERF_FULL] = "Полный",
    [UI_PERF_LINE_FPS] = "%.0f к/с",
    [UI_MENU_GRAPHICS] = "Изображение",
    [UI_MENU_RESOLUTION] = "Внутреннее разрешение",
    [UI_MENU_RESOLUTION_DESC] = "Размер внутреннего кадра (3D и интерфейс). «Исходное» оставляет консольное значение. "
                                "Высокие режимы отключают динамическое сжатие там, где это поддерживается. После перезапуска.",
    [UI_MENU_RESOLUTION_ORIGINAL] = "Исходное",
    [UI_MENU_ANISO] = "Анизотропная фильтрация",
    [UI_MENU_ANISO_DESC] = "Минимальная анизотропия для текстур с мипмапами (поверхности, разметка, рельеф). «Как в игре» "
                           "оставляет настройку игры; 8 / 16 возвращают детализацию под углом. После перезапуска.",
    [UI_MENU_ANISO_GAME] = "Как в игре",
    [UI_MENU_OUTPUT_RES] = "Разрешение рендеринга",
    [UI_MENU_OUTPUT_RES_DESC] = "Размер, в котором игра рисует картинку и интерфейс. Выше 1920 × 1080 игре нужно больше "
                                "видеопамяти и времени GPU. Более широкий размер (21:9) расширяет обзор камеры и "
                                "переносит интерфейс в углы экрана, более высокий (16:10, Steam Deck) переносит его к "
                                "верхнему и нижнему краям.",
    [UI_MENU_RENDER_SCALE] = "Масштаб 3D-отрисовки",
    [UI_MENU_RENDER_SCALE_DESC] = "Размер 3D-сцены относительно разрешения игры; FSR игры доводит её до этого размера. "
                                  "Выше 100 % сглаживает лесенки на краях (суперсэмплинг) ценой большой нагрузки на GPU.",
    [UI_MENU_RENDER_SCALE_GAME] = "Как в игре (83 %)",
    [UI_MENU_UPSCALER] = "Масштабирование под окно",
    [UI_MENU_UPSCALER_DESC] = "Как картинка растягивается, когда окно больше разрешения игры. FSR сохраняет края и "
                              "детали чётче билинейного.",
    [UI_MENU_UPSCALER_FSR] = "AMD FSR 1", [UI_MENU_UPSCALER_FSR3] = "AMD FSR 3.1",
    [UI_MENU_UPSCALER_FSR3_DESC] = "AMD FidelityFX Super Resolution 3.1 с раздельным масштабированием и генерацией кадров.",
    [UI_MENU_UPSCALER_BILINEAR] = "Билинейное",
    [UI_MENU_DLSS_MODEL] = "Модель ИИ DLSS",
    [UI_MENU_DLSS_MODEL_DESC] = "Нейросеть NVIDIA Streamline DLSS: Transformer 2 (DLSS 4.5), Transformer (DLSS 4), CNN или Авто.",
    [UI_MENU_FRAMEWARP] = "Frame Warp (Reflex 2 — Эксп.)",
    [UI_MENU_FRAMEWARP_DESC] = "Экспериментальная поздняя репроекция камеры на чистом Vulkan (NVIDIA, AMD, Intel, Steam Deck). По умолчанию выкл.",
    [UI_MENU_FRAMEWARP_MODE] = "Режим Frame Warp (Эксп.)",
    [UI_MENU_FRAMEWARP_MODE_DESC] = "Источник ввода для экспериментального Frame Warp: Авто, правый стик, левый стик или демо.",
    [UI_MENU_ASPECT] = "Подгонка картинки под окно",
    [UI_MENU_ASPECT_DESC] = "Форма картинки: 16:9 (Fit), Auto (по экрану), Window (под окно Hor+/Vert+), 21:9, 32:9 "
                            "(2160p — это 7680x2160), 16:10 или Stretch. Широкие форматы показывают больше мира по "
                            "бокам. Смена формы — после перезапуска.",
    [UI_MENU_ASPECT_FIT] = "Чёрные полосы", [UI_MENU_ASPECT_STRETCH] = "Растянуть",
    [UI_MENU_HUD_POSITION] = "Положение HUD",
    [UI_MENU_HUD_POSITION_DESC] = "Для экранов не 16:9: оставить HUD в центре 16:9 или прижать элементы к краям и углам окна.",
    [UI_MENU_FOV] = "Поле зрения",
    [UI_MENU_FOV_DESC] = "Сколько мира показывает камера, в процентах от игрового. Только для версии игры 1.4.3.",
    [UI_MENU_SHARPNESS] = "Резкость FSR",
    [UI_MENU_SHARPNESS_DESC] = "Повышение резкости после масштабирования FSR; 0 выключает его.",
    [UI_MENU_SMRS_SHARPNESS] = "Резкость Super Motion",
    [UI_MENU_SMRS_SHARPNESS_DESC] = "Фильтр резкости и пространственной реконструкции Nodix SMRS; 0 выключает его.",
    [UI_MENU_FG_FLOW] = "Чувствительность оптического потока",
    [UI_MENU_FG_FLOW_DESC] = "Плавность интерполяции векторов движения для Super Motion и MFG.",
    [UI_MENU_HDR_GROUP] = "HDR",
    [UI_MENU_HDR] = "Вывод HDR",
    [UI_MENU_HDR_DESC] = "Настоящий HDR10: собственный HDR-рендер игры выводит 10-битную картинку под диапазон экрана. "
                         "HDR должен быть включён в настройках экрана системы.",
    [UI_MENU_HDR_NO_DISPLAY] = "экран не в режиме HDR",
    [UI_MENU_HDR_PEAK] = "Пиковая яркость",
    [UI_MENU_HDR_PEAK_DESC] = "Наибольшая яркость экрана. Блики сжимаются до этого значения.",
    [UI_MENU_HDR_PAPER] = "Яркость белого",
    [UI_MENU_HDR_PAPER_DESC] = "Яркость белых поверхностей в 3D-сцене, а с ней и всей картинки. 203 — эталонный белый HDR.",
    [UI_MENU_HDR_UI] = "Яркость интерфейса",
    [UI_MENU_HDR_UI_DESC] = "Яркость белого в интерфейсе игры и в этом меню.",
    [UI_MENU_DLSS5_GROUP] = "DLSS 5",
    [UI_MENU_DLSS5] = "Нейрорендеринг",
    [UI_MENU_DLSS5_DESC] = "Модель NVIDIA DLSS 5 перерабатывает свет и материалы 3D-сцены. Нужен ваш файл nvngx_dlssnr.dll "
                           "рядом с исполняемым файлом игры и апскейлер DLSS, FSR 3/4 или XeSS.",
    [UI_MENU_DLSS5_NO_FILE] = "нет nvngx_dlssnr.dll рядом с игрой",
    [UI_MENU_DLSS5_NO_GPU] = "видеокарта не поддерживается",
    [UI_MENU_DLSS5_NO_SR] = "нужен DLSS, FSR 3/4 или XeSS (перезапуск)",
    [UI_MENU_DLSS5_FAILED] = "отказ драйвера или модели; см. журнал",
    [UI_MENU_DLSS5_STYLE] = "Стиль",
    [UI_MENU_DLSS5_STYLE_DESC] = "Default — самый сильный, Natural ближе к тонам игры, Cinematic — мягче.",
    [UI_MENU_DLSS5_PRESET] = "Пресет модели",
    [UI_MENU_DLSS5_PRESET_DESC] = "Какая из моделей библиотеки работает. Auto — выбор библиотеки.",
    [UI_MENU_DLSS5_INTENSITY] = "Сила",
    [UI_MENU_DLSS5_INTENSITY_DESC] = "Общая сила эффекта. Применяется через полсекунды после остановки ползунка.",
    [UI_MENU_DLSS5_STRUCTURE] = "Локальная структура",
    [UI_MENU_DLSS5_STRUCTURE_DESC] = "Насколько сильно модель работает с мелкими деталями и поверхностями.",
    [UI_MENU_DLSS5_TONE] = "Локальный тон",
    [UI_MENU_DLSS5_TONE_DESC] = "Насколько сильно модель меняет местный свет и тень.",
    [UI_MENU_STEREO_GROUP] = "Стереоскопическое 3D",
    [UI_MENU_STEREO] = "Вывод 3D",
    [UI_MENU_STEREO_DESC] = "Игра рисует сцену дважды, отдельно для каждого глаза. Рядом и друг под другом — для 3D-телевизоров, "
                            "проекторов и шлемов; LeiaSR — для экранов без очков, таких как Acer SpatialLabs. "
                            "Генерация кадров в 3D отключена.",
    [UI_MENU_STEREO_SBS] = "Рядом (SBS)",
    [UI_MENU_STEREO_OU] = "Друг под другом (OU)",
    [UI_MENU_STEREO_LEIA] = "Экран LeiaSR",
    [UI_MENU_STEREO_NO_RUNTIME] = "программа SpatialLabs / LeiaSR не установлена или не запущена",
    [UI_MENU_STEREO_NO_DISPLAY] = "окно не на экране LeiaSR",
    [UI_MENU_STEREO_NO_INTEROP] = "драйвер видеокарты не может передать ей картинку",
    [UI_MENU_STEREO_DEPTH] = "Глубина",
    [UI_MENU_STEREO_DEPTH_DESC] = "Расстояние между камерами глаз. Уменьшите, если фон двоится.",
    [UI_MENU_STEREO_CONV] = "Сведение",
    [UI_MENU_STEREO_CONV_DESC] = "Что находится на глубине экрана. При 100 % это Йоши; меньше — сцена уходит за экран, "
                                 "больше — выступает из него.",
    [UI_MENU_STEREO_UI] = "Глубина интерфейса",
    [UI_MENU_STEREO_UI_DESC] = "Сдвигает интерфейс игры за экран (больше 0) или перед ним (меньше 0).",
    [UI_MENU_STEREO_SWAP] = "Поменять глаза",
    [UI_MENU_STEREO_SWAP_DESC] = "Если экран показывает картинки не тем глазам: близкое и далёкое поменялись местами.",
    [UI_MENU_COLOR] = "Цвет",
    [UI_MENU_COLOR_PRESET] = "Цветовой профиль",
    [UI_MENU_COLOR_PRESET_DESC] = "Задаёт четыре значения ниже. «Яркий»: больше контраста и насыщенности, тени немного "
                                  "светлее (для OLED-экранов). «Чёткость»: немного больше контраста, насыщенности и "
                                  "яркости. Изменение любого значения делает профиль «Своим». Интерфейс игры меняется "
                                  "вместе с картинкой, это меню — нет.",
    [UI_MENU_COLOR_DEFAULT] = "Как в игре", [UI_MENU_COLOR_VIVID] = "Яркий (OLED)", [UI_MENU_COLOR_CLARITY] = "Чёткость",
    [UI_MENU_COLOR_CUSTOM] = "Свой",
    [UI_MENU_COLOR_BRIGHTNESS] = "Яркость", [UI_MENU_COLOR_BRIGHTNESS_DESC] = "Прибавляется к каждому цвету; 0 — без изменений.",
    [UI_MENU_COLOR_CONTRAST] = "Контраст",
    [UI_MENU_COLOR_CONTRAST_DESC] = "Отдаляет цвета от среднего серого (выше 100 %) или приближает к нему; 100 % — без "
                                    "изменений.",
    [UI_MENU_COLOR_SATURATION] = "Насыщенность",
    [UI_MENU_COLOR_SATURATION_DESC] = "Сила цвета относительно серого; 100 % — без изменений.",
    [UI_MENU_COLOR_GAMMA] = "Гамма",
    [UI_MENU_COLOR_GAMMA_DESC] = "Ниже 1 осветляет тёмные и средние тона, выше 1 затемняет их; 1 — без изменений.",

    [UI_MENU_FPS_LIMIT] = "Ограничение частоты кадров",
    [UI_MENU_FPS_LIMIT_DESC] = "Наибольшее число кадров в секунду. Выше 60 — экспериментальный режим, нужна «Скорость "
                               "игры по часам».",
    [UI_MENU_FPS_30] = "30 FPS", [UI_MENU_FPS_40] = "40 FPS", [UI_MENU_FPS_45] = "45 FPS",
    [UI_MENU_FPS_60] = "60 FPS", [UI_MENU_FPS_90] = "90 FPS", [UI_MENU_FPS_120] = "120 FPS", [UI_MENU_FPS_144] = "144 FPS",
    [UI_MENU_FPS_DISPLAY] = "Как у монитора", [UI_MENU_FPS_DISPLAY_HZ] = "Как у монитора (%.0f Гц)",
    [UI_MENU_REALTIME] = "Скорость игры по часам",
    [UI_MENU_REALTIME_DESC] = "Игра идёт по реальному времени, медленный кадр её не замедляет.",
    [UI_MENU_CLOTH_REALTIME] = "Ткань по часам",
    [UI_MENU_CLOTH_REALTIME_DESC] = "Ткань и волосы тоже идут по реальному времени.",
    [UI_MENU_HIGHFPS_FIX] = "Исправления для высокого FPS",
    [UI_MENU_HIGHFPS_FIX_DESC] = "Исправляет физику, которая ломается при частоте выше 30 кадров в секунду, и объекты, которые выше 60 остаются полупрозрачными или невидимыми.",
    [UI_MENU_GAME_LANG] = "Язык игры", [UI_MENU_GAME_LANG_DESC] = "Язык текста и озвучки игры.",
    [UI_MENU_GAME_LANG_AUTO] = "Автоматически",
    [UI_MENU_OPERATION_MODE] = "Режим консоли",
    [UI_MENU_OPERATION_MODE_DESC] = "Игра считает, что консоль в док-станции или в портативном режиме.",
    [UI_MENU_MODE_DOCKED] = "В док-станции", [UI_MENU_MODE_HANDHELD] = "Портативный",
    [UI_MENU_ASSUME_FOCUS] = "Работать без фокуса",
    [UI_MENU_ASSUME_FOCUS_DESC] = "Включено (по умолчанию): игра идёт, пока вы в другом окне, а клавиатура не "
                                  "действует, пока окно не вернётся на передний план. Выключено: игра встаёт на паузу, "
                                  "когда окно теряет фокус, как на Switch при нажатии Home; прерванная так загрузка "
                                  "может остановиться насовсем.",

    [UI_MENU_VOLUME] = "Громкость", [UI_MENU_VOLUME_DESC] = "Общая громкость игры.",

    [UI_MENU_MOTION] = "Управление движением", [UI_MENU_MOTION_DESC] = "Прицеливание гироскопом контроллера.",
    [UI_MENU_RUMBLE_STRENGTH] = "Сила вибрации",
    [UI_MENU_RUMBLE_STRENGTH_DESC] = "Насколько сильно вибрирует контроллер.",
    [UI_MENU_RUMBLE_CURVE] = "Кривая вибрации",
    [UI_MENU_RUMBLE_CURVE_DESC] = "Чем ниже значение, тем сильнее слабая вибрация.",
    [UI_MENU_RUMBLE_TRIGGERS] = "Вибрация триггеров (Xbox)",
    [UI_MENU_RUMBLE_TRIGGERS_DESC] = "Вибрация и в триггерах контроллера Xbox.",
    [UI_MENU_PAD_BACKEND] = "Драйвер контроллера",
    [UI_MENU_PAD_BACKEND_DESC] = "Какой API Windows читает геймпады (нужен перезапуск). Выберите «Только XInput», если 2.4 ГГц-донгл не определяется.",
    [UI_MENU_PAD_BACKEND_AUTO] = "Автоматически", [UI_MENU_PAD_BACKEND_XINPUT] = "Только XInput",
    [UI_MENU_PAD_BACKEND_ALL] = "Все драйверы",
    [UI_MENU_PAD_LAYOUT] = "Раскладка кнопок",
    [UI_MENU_PAD_LAYOUT_DESC] = "Какая кнопка работает как A. Nintendo: правая, как на Switch. Xbox: нижняя, как "
                                "подписано на контроллере Xbox (крест на контроллере PlayStation). Автоматически: "
                                "Nintendo для контроллеров с подписями Nintendo, Xbox для остальных. Подсказки Xbox: "
                                "A справа, как в Nintendo, а игра показывает надписи Xbox (B вместо A, A вместо B, Y "
                                "вместо X, X вместо Y); подсказки меняются после перезапуска. Буквы записаны в файлах "
                                 "игры, поэтому у кнопки, переназначенной на вкладке управления, на экране остаётся "
                                 "прежняя буква.",
    [UI_MENU_PAD_LAYOUT_AUTO] = "Автоматически", [UI_MENU_PAD_LAYOUT_NINTENDO] = "Nintendo (A справа)",
    [UI_MENU_PAD_LAYOUT_XBOX] = "Xbox (A снизу)", [UI_MENU_PAD_LAYOUT_XBOX_PROMPTS] = "Подсказки Xbox (A справа)",
    [UI_MENU_PAD_LAYOUT_IN_USE] = "сейчас: %s",
    [UI_MENU_PAD_LAYOUT_PROMPTS_MISSING] = "нет файлов подсказок: запустите установку снова",
    [UI_MENU_PAD_LAYOUT_PROMPTS_RESTART] = "подсказки сменятся после перезапуска",
    [UI_MENU_STICK_DEADZONE] = "Мёртвая зона стиков",
    [UI_MENU_STICK_DEADZONE_DESC] = "Насколько нужно отклонить стик геймпада, чтобы игра это заметила. Увеличьте, если персонаж или камера двигаются сами.",
    [UI_MENU_MOUSE_SENS] = "Чувствительность мыши",
    [UI_MENU_MOUSE_SENS_DESC] = "Как быстро мышь поворачивает камеру.",
    [UI_MENU_GROUP_DUALSENSE] = "Поддержка контроллера DualSense",
    [UI_MENU_DUALSENSE] = "Sony DualSense (USB и Bluetooth)",
    [UI_MENU_DUALSENSE_DESC] = "Включает аппаратную тактильную отдачу и адаптивные триггеры контроллера DualSense.",
    [UI_MENU_DUALSENSE_TRIGGERS] = "Адаптивные триггеры",
    [UI_MENU_DUALSENSE_TRIGGERS_DESC] = "Физическое сопротивление и отдача на курках L2/R2.",
    [UI_MENU_DUALSENSE_TRIGGER_STRENGTH] = "Сила сопротивления триггеров",
    [UI_MENU_DUALSENSE_TRIGGER_STRENGTH_DESC] = "Регулирует механическое сопротивление курков.",
    [UI_MENU_DUALSENSE_AUDIO] = "Звук из динамика геймпада",
    [UI_MENU_DUALSENSE_AUDIO_DESC] = "Воспроизводит тактильные звуковые эффекты через встроенный динамик.",
    [UI_MENU_DUALSENSE_VOL] = "Громкость динамика геймпада",
    [UI_MENU_DUALSENSE_VOL_DESC] = "Громкость встроенного динамика DualSense.",
    [UI_MENU_DUALSENSE_HAPTICS] = "Продвинутый виброотклик DualSense",
    [UI_MENU_DUALSENSE_HAPTICS_DESC] = "Высокоточная вибрация через линейные приводы.",
    [UI_MENU_AUDIO_CHANNELS] = "Формат аудиоканалов",
    [UI_MENU_AUDIO_CHANNELS_DESC] = "Стерео, объемный звук 5.1 или автоматический выбор.",
    [UI_MENU_CHANNELS_AUTO] = "Автоматически",
    [UI_MENU_CHANNELS_STEREO] = "Стерео (2.0)",
    [UI_MENU_CHANNELS_51] = "Объемный (5.1)",

    [UI_BINDS_HELP] = "Выберите ячейку и нажмите A или Enter, затем клавишу, кнопку мыши или кнопку контроллера. "
                      "Delete или X очищает ячейку. Занятая клавиша переходит сюда; кнопка контроллера меняется "
                      "местами с той, которую заменяет.",
    [UI_BINDS_COL_KEY1] = "Клавиша 1", [UI_BINDS_COL_KEY2] = "Клавиша 2", [UI_BINDS_COL_PAD] = "Контроллер",
    [UI_BINDS_GROUP_BUTTONS] = "Кнопки", [UI_BINDS_GROUP_MOVE] = "Движение", [UI_BINDS_GROUP_CAMERA] = "Камера",
    [UI_BINDS_PRESS_KEY] = "Нажмите клавишу или кнопку мыши для «%s»",
    [UI_BINDS_PRESS_PAD] = "Нажмите кнопку контроллера для «%s»",
    [UI_BINDS_CANCEL_HINT] = "Esc отменяет, или подождите %d с",
    [UI_BINDS_TAKEN] = "%s: убрано с «%s»", [UI_BINDS_SWAPPED] = "«%s» и «%s» поменялись местами",
    [UI_BINDS_RESET] = "Сбросить все кнопки",
    [UI_BINDS_RESET_DESC] = "Вернуть клавиши и кнопки контроллера по умолчанию. Снова действует раскладка кнопок выше: "
                            "переназначенные кнопки контроллера остаются на своих местах до "
                            "этого сброса.",
    [UI_BIND_A] = "A", [UI_BIND_B] = "B", [UI_BIND_X] = "X", [UI_BIND_Y] = "Y",
    [UI_BIND_LCLICK] = "Нажатие левого стика", [UI_BIND_RCLICK] = "Нажатие правого стика", [UI_BIND_L] = "L",
    [UI_BIND_R] = "R", [UI_BIND_ZL] = "ZL", [UI_BIND_ZR] = "ZR", [UI_BIND_PLUS] = "Плюс", [UI_BIND_MINUS] = "Минус",
    [UI_BIND_LEFT] = "Крестовина влево", [UI_BIND_UP] = "Крестовина вверх", [UI_BIND_RIGHT] = "Крестовина вправо",
    [UI_BIND_DOWN] = "Крестовина вниз",
    [UI_BIND_LSTICK_LEFT] = "Влево", [UI_BIND_LSTICK_UP] = "Вперёд", [UI_BIND_LSTICK_RIGHT] = "Вправо",
    [UI_BIND_LSTICK_DOWN] = "Назад",
    [UI_BIND_RSTICK_LEFT] = "Камера влево", [UI_BIND_RSTICK_UP] = "Камера вверх",
    [UI_BIND_RSTICK_RIGHT] = "Камера вправо", [UI_BIND_RSTICK_DOWN] = "Камера вниз",
    [UI_BIND_DESC_A] = "Взаимодействие, подобрать, поговорить.", [UI_BIND_DESC_B] = "Бег, отмена, назад.",
    [UI_BIND_DESC_X] = "Прыжок.", [UI_BIND_DESC_Y] = "Атака.", [UI_BIND_DESC_LCLICK] = "Присесть.",
    [UI_BIND_DESC_RCLICK] = "Вид от первого лица.", [UI_BIND_DESC_L] = "Способности.",
    [UI_BIND_DESC_R] = "Бросок оружия.", [UI_BIND_DESC_ZL] = "Щит, захват цели.", [UI_BIND_DESC_ZR] = "Лук.",
    [UI_BIND_DESC_PLUS] = "Меню, инвентарь.", [UI_BIND_DESC_MINUS] = "Карта.",
    [UI_BIND_DESC_DPAD] = "Быстрый выбор.",
    [UI_BIND_DESC_MOVE] = "Двигает персонажа, как левый стик. Левый стик контроллера тоже всегда работает.",
    [UI_BIND_DESC_CAMERA] = "Поворачивает камеру, как правый стик. Мышь и правый стик контроллера тоже всегда "
                            "работают.",
    [UI_KEY_SPACE] = "Пробел", [UI_KEY_TAB] = "Tab", [UI_KEY_LSHIFT] = "Левый Shift", [UI_KEY_LCTRL] = "Левый Ctrl",
    [UI_KEY_UP] = "Стрелка вверх", [UI_KEY_DOWN] = "Стрелка вниз", [UI_KEY_LEFT] = "Стрелка влево",
    [UI_KEY_RIGHT] = "Стрелка вправо",
    [UI_KEY_MOUSE_L] = "ЛКМ", [UI_KEY_MOUSE_R] = "ПКМ", [UI_KEY_MOUSE_M] = "СКМ", [UI_KEY_MOUSE_X1] = "Мышь 4",
    [UI_KEY_MOUSE_X2] = "Мышь 5",
    [UI_KEY_ENTER] = "Enter", [UI_KEY_BACKSPACE] = "Backspace", [UI_KEY_RSHIFT] = "Правый Shift",
    [UI_KEY_RCTRL] = "Правый Ctrl", [UI_KEY_LALT] = "Alt", [UI_KEY_CAPSLOCK] = "Caps Lock", [UI_KEY_INSERT] = "Insert",
    [UI_KEY_DELETE] = "Delete", [UI_KEY_HOME] = "Home", [UI_KEY_END] = "End", [UI_KEY_PAGEUP] = "Page Up",
    [UI_KEY_PAGEDOWN] = "Page Down", [UI_KEY_NUM_FMT] = "Num %s",
    [UI_PAD_SOUTH] = "Нижняя кнопка", [UI_PAD_EAST] = "Правая кнопка", [UI_PAD_WEST] = "Левая кнопка",
    [UI_PAD_NORTH] = "Верхняя кнопка", [UI_PAD_LSTICK] = "Левый стик", [UI_PAD_RSTICK] = "Правый стик",
    [UI_PAD_L] = "Левый бампер", [UI_PAD_R] = "Правый бампер", [UI_PAD_START] = "Start", [UI_PAD_BACK] = "Back",
    [UI_PAD_DPAD_LEFT] = "Крестовина влево", [UI_PAD_DPAD_UP] = "Крестовина вверх",
    [UI_PAD_DPAD_RIGHT] = "Крестовина вправо", [UI_PAD_DPAD_DOWN] = "Крестовина вниз", [UI_PAD_ZL] = "Левый курок",
    [UI_PAD_ZR] = "Правый курок",
    [UI_PAD_LPADDLE1] = "Левая задняя кнопка", [UI_PAD_RPADDLE1] = "Правая задняя кнопка",
    [UI_PAD_LPADDLE2] = "Левая задняя кнопка 2", [UI_PAD_RPADDLE2] = "Правая задняя кнопка 2",
    [UI_PAD_CROSS] = "Крест", [UI_PAD_CIRCLE] = "Круг", [UI_PAD_SQUARE] = "Квадрат", [UI_PAD_TRIANGLE] = "Треугольник",

    [UI_MENU_MENU_LANG] = "Язык меню", [UI_MENU_MENU_LANG_DESC] = "Язык этого меню и индикатора.",
    [UI_MENU_MENU_LANG_AUTO] = "Автоматически (из Windows)",

    [UI_MENU_ADV_WARNING] = "Эти настройки нужны для тестов и поиска неполадок. Меняйте их, только если знаете зачем.",
    [UI_MENU_GROUP_SCHED] = "Планирование", [UI_MENU_GROUP_SHADERS] = "Шейдеры и конвейеры",
    [UI_MENU_GROUP_TEXMEM] = "Текстуры и память", [UI_MENU_GROUP_FIXES] = "Исправления графики",
    [UI_MENU_GROUP_VULKAN] = "Vulkan", [UI_MENU_GROUP_DIAG] = "Диагностика",
    [UI_MENU_ASYNC_PREEMPT] = "Вытеснение на виртуальных ядрах",
    [UI_MENU_ASYNC_PREEMPT_DESC] = "Позволяет потоку игры прервать другой поток на том же виртуальном ядре.",
    [UI_MENU_PREEMPT_OFF] = "Выкл.", [UI_MENU_PREEMPT_ON] = "Вкл.", [UI_MENU_PREEMPT_INHERIT] = "Только наследование",
    [UI_MENU_REPLAY_ASYNC] = "Подготовка кадра для GPU в отдельном потоке",
    [UI_MENU_REPLAY_ASYNC_DESC] = "Кадр для GPU готовится в отдельном потоке, а не в потоке игры. Добавляет до одного кадра задержки.",
    [UI_MENU_TIMER_1MS] = "Таймер Windows 1 мс",
    [UI_MENU_TIMER_1MS_DESC] = "Повышает точность системного таймера до 1 мс для ровного темпа кадров.",
    [UI_MENU_PIPE_WAIT] = "Обработка ожидающих отрисовок",
    [UI_MENU_PIPE_WAIT_DESC] = "«По умолчанию» — текущее планирование с отдельным потоком для ожидающих отрисовок; «Старый способ» — прежнее планирование.",
    [UI_MENU_PIPE_WAIT_DEFAULT] = "По умолчанию", [UI_MENU_PIPE_WAIT_DRAW] = "Старый способ",
    [UI_MENU_PIPE_SKIP] = "Пропуск отрисовок при сборке конвейера",
    [UI_MENU_PIPE_SKIP_DESC] = "Какие отрисовки отбрасываются, а не ждут свой конвейер.",
    [UI_MENU_PIPE_SKIP_STRICT] = "Строго", [UI_MENU_PIPE_SKIP_ANY] = "Любые",
    [UI_MENU_PIPE_SKIP_FULLSCREEN] = "Полноэкранные проходы",
    [UI_MENU_LIB_PREBUILD] = "Предсборка библиотек стадий",
    [UI_MENU_LIB_PREBUILD_DESC] = "Заранее собирает библиотеки стадий шейдеров в фоне.",
    [UI_MENU_LIB_PREBUILD_THREADS] = "Потоки предсборки библиотек",
    [UI_MENU_LIB_PREBUILD_THREADS_DESC] = "Сколько потоков занято предсборкой; «Автоматически» — по числу ядер процессора.",
    [UI_MENU_PIPE_PREBUILD] = "Предсборка конвейеров",
    [UI_MENU_PIPE_PREBUILD_DESC] = "Заранее собирает известные конвейеры.",
    [UI_MENU_PREWARM_XLATE] = "Прогрев транслятора",
    [UI_MENU_PREWARM_XLATE_DESC] = "Потоки, которые при запуске переводят известные шейдеры; «Автоматически» — половина потоков процессора, не больше 16.",
    [UI_MENU_GPL] = "Библиотека графических конвейеров",
    [UI_MENU_GPL_DESC] = "Использует расширение Vulkan для библиотек конвейеров; выключите, если драйвер с ним сбоит.",
    [UI_MENU_ASTC] = "Распаковка текстур ASTC", [UI_MENU_ASTC_DESC] = "Где распаковываются сжатые текстуры ASTC.",
    [UI_MENU_ASTC_AUTO] = "Автоматически", [UI_MENU_ASTC_GPU] = "Шейдер GPU", [UI_MENU_ASTC_NATIVE] = "Аппаратно",
    [UI_MENU_ASTC_CPU] = "Процессор",
    [UI_MENU_MEMORY] = "Режим памяти GPU", [UI_MENU_MEMORY_DESC] = "Как память игры передаётся видеокарте.",
    [UI_MENU_MEMORY_AUTO] = "Автоматически", [UI_MENU_MEMORY_IMPORT] = "Импорт", [UI_MENU_MEMORY_MIRROR] = "Зеркало",
    [UI_MENU_MEMORY_VERIFY] = "Проверка",
    [UI_MENU_TEX_ALIAS] = "Наследование содержимого текстур", [UI_MENU_TEX_ALIAS_DESC] = "Новая текстура поверх памяти живой текстуры получает её содержимое, а не пустую.",
    [UI_MENU_TEX_VRAM_PRESSURE] = "Предел памяти текстур", [UI_MENU_TEX_VRAM_PRESSURE_DESC] = "Процент видеопамяти, выше которого освобождённые игрой текстуры удаляются (при повторном использовании загружаются снова). 0 — не удалять.",
    [UI_MENU_ASTC_BC] = "Сжатие ASTC в BC3", [UI_MENU_ASTC_BC_DESC] = "С декодером на GPU: декодированные текстуры ASTC пересжимаются в BC3 и занимают вчетверо меньше видеопамяти. Для видеокарт с 4 ГБ и меньше; текстуры чуть более блочные.",
    [UI_MENU_LOD_GUARD] = "Защита LOD", [UI_MENU_LOD_GUARD_DESC] = "Не даёт объектам мелькать не на своём месте, а дальнему плану — на кадр становиться плоским: ждёт, пока игра допишет данные уровней детализации, и только потом их читает GPU.",
    [UI_MENU_FIX_C0] = "Исправление константного буфера",
    [UI_MENU_FIX_C0_DESC] = "Заполняет зарезервированный драйвером банк констант c0 (размеры хранилищ, размер запуска, размер точки, базовый экземпляр) вместо чтения нулей.",
    [UI_MENU_FIX_ZERO] = "Обнулять новую память GPU",
    [UI_MENU_FIX_ZERO_DESC] = "Новые пулы памяти GPU заполняются нулями, как память Switch.",
    [UI_MENU_BIND_SKIP] = "Пропуск повторных привязок",
    [UI_MENU_BIND_SKIP_DESC] = "Оптимизация: пропускает неизменившиеся привязки.",
    [UI_MENU_SHADER_MEMO] = "Память шейдеров", [UI_MENU_SHADER_MEMO_DESC] = "Оптимизация: запоминает поиск шейдеров.",
    [UI_MENU_PIPE_MEMO] = "Память конвейера", [UI_MENU_PIPE_MEMO_DESC] = "Оптимизация: повторяет конвейер прошлой отрисовки, если её состояние не изменилось.",
    [UI_MENU_TEX_MEMO] = "Память привязок текстур", [UI_MENU_TEX_MEMO_DESC] = "Оптимизация: запоминает дескрипторы текстур между отрисовками.",
    [UI_MENU_DESC_TEMPLATE] = "Шаблоны дескрипторов",
    [UI_MENU_DESC_TEMPLATE_DESC] = "Оптимизация: обновляет дескрипторы пачками.",
    [UI_MENU_PUSH_SKIP] = "Пропуск повторных push-констант",
    [UI_MENU_PUSH_SKIP_DESC] = "Оптимизация: пропускает неизменившиеся push-константы.",
    [UI_MENU_SPLIT_DRAWS] = "Ранняя отправка работы GPU",
    [UI_MENU_SPLIT_DRAWS_DESC] = "Отправляет работу GPU частями через каждые N отрисовок между проходами, чтобы GPU начинал раньше; 0 — выключено.",
    [UI_MENU_VK_VALIDATION] = "Слой проверки",
    [UI_MENU_VK_VALIDATION_DESC] = "Проверяет каждый вызов Vulkan и сильно замедляет игру.",
    [UI_MENU_VK_VALIDATION_MISSING] = "Слой проверки не установлен.",
    [UI_MENU_VK_DYN_VERTEX] = "Динамическое состояние вершин",
    [UI_MENU_VK_DYN_VERTEX_DESC] = "Принудительно включает или выключает динамический ввод вершин; по умолчанию зависит от GPU.",
    [UI_MENU_VK_DYN_A2C] = "Динамический alpha to coverage",
    [UI_MENU_VK_DYN_A2C_DESC] = "Принудительно включает или выключает динамический alpha to coverage. По умолчанию "
                                "выключен на драйвере AMD для RDNA 2 и старше, где с ним персонажи чёрные, и включён "
                                "на остальных.",
    [UI_MENU_VK_SUBGROUP_PIN] = "Фиксировать размер подгруппы",
    [UI_MENU_VK_SUBGROUP_PIN_DESC] = "Фиксирует размер подгруппы шейдера.",
    [UI_MENU_TRACE] = "Журнал производительности", [UI_MENU_TRACE_DESC] = "Пишет время кадров в файл.",
    [UI_MENU_FLIGHT] = "Запись последних кадров (для отчёта о фризе)",
    [UI_MENU_FLIGHT_DESC] = "Хранит короткую историю и сохраняет её, когда кадр подвисает.",
    [UI_MENU_FLIGHT_SPIKE_MS] = "Порог подвисания (мс)",
    [UI_MENU_FLIGHT_SPIKE_MS_DESC] = "Время кадра, которое считается подвисанием.",
    [UI_MENU_INPUT_RECORD] = "Запись ввода",
    [UI_MENU_INPUT_RECORD_DESC] = "Пишет ваш ввод в файл для отчёта об ошибке.",
    [UI_MENU_OPEN_LOG] = "Открыть папку журналов", [UI_MENU_OPEN_LOG_DESC] = "Показывает папку с файлами журнала.",
    [UI_MENU_COPY_INFO] = "Копировать сведения о системе",
    [UI_MENU_COPY_INFO_DESC] = "Копирует в буфер обмена видеокарту, драйвер, процессор, память и изменённые настройки.",
    [UI_MENU_COPY_INFO_DONE] = "Скопировано", [UI_MENU_ACTION_FAILED] = "не получилось",
    [UI_MENU_RESET] = "Сбросить все настройки", [UI_MENU_RESET_DESC] = "Действует на все вкладки.",
    [UI_MENU_RESET_CONFIRM] = "Сбросить все настройки к значениям по умолчанию?", [UI_MENU_RESET_YES] = "Сбросить",
    [UI_MENU_RESET_NO] = "Отмена",

    [UI_MENU_OV_FPS] = "%.0f FPS", [UI_MENU_OV_FRAME_MS] = "%.1f мс", [UI_MENU_OV_GAME_PCT] = "игра %.0f%%",
    [UI_MENU_OV_MAX_MS] = "макс. %.1f мс",
    [UI_MENU_OV_GPU] = "GPU", [UI_MENU_OV_CPU] = "ЦП", [UI_MENU_OV_RAM] = "ОЗУ", [UI_MENU_OV_VRAM] = "Видеопамять",
    [UI_MENU_OV_TEMP] = "Температура", [UI_MENU_OV_POWER] = "Мощность", [UI_MENU_OV_CLOCK] = "Частота",
    [UI_MENU_OV_NONE] = "-",
    [UI_MENU_OV_REPLAY] = "Подготовка кадра для GPU", [UI_MENU_OV_GPU_TIME] = "Занятость GPU за кадр",
    [UI_MENU_OV_PIPE_WAIT] = "Ожидания конвейеров",
    [UI_MENU_OV_SHADER_WAIT] = "Ожидания шейдеров", [UI_MENU_OV_TEX_UPLOADS] = "Загрузки текстур",
    [UI_MENU_OV_FMT_PCT] = "%.0f%%", [UI_MENU_OV_FMT_TEMP] = "%.0f °C", [UI_MENU_OV_FMT_POWER] = "%.0f Вт",
    [UI_MENU_OV_FMT_MHZ] = "%.0f МГц", [UI_MENU_OV_FMT_GB] = "%.1f ГБ", [UI_MENU_OV_FMT_GB_OF] = "/ %.1f ГБ",
    [UI_MENU_OV_GAME_GB] = "игра %.1f ГБ", [UI_MENU_OV_FMT_MS] = "%.2f мс", [UI_MENU_OV_PER_FRAME] = "%.1f за кадр",
    [UI_MENU_OV_WINDOW] = "Окно", [UI_MENU_OV_OUTPUT] = "Изображение игры", [UI_MENU_OV_SCENE] = "3D-сцена",
    [UI_MENU_OV_SCALING] = "Масштабирование", [UI_MENU_OV_LIMIT] = "Лимит кадров", [UI_MENU_OV_PRESENT] = "Вывод кадров",
    [UI_MENU_OV_FMT_SIZE] = "%ux%u", [UI_MENU_OV_FMT_SCENE] = "%ux%u, %.0f%%",
    [UI_MENU_OV_FMT_FSR] = "AMD FSR 1, резкость %d%%", [UI_MENU_OV_SCALE_NONE] = "нет (1:1)",
    [UI_MENU_OV_SCALE_BILINEAR] = "билинейное",
    [UI_MENU_LOW_LATENCY] = "Режим низкой задержки",
    [UI_MENU_LOW_LATENCY_DESC] = "Снижает задержку очереди рендеринга с NVIDIA Reflex, AMD Anti-Lag 2 или Intel XeLL.",
    [UI_MENU_FRAME_GEN] = "Генерация кадров",
    [UI_MENU_FRAME_GEN_DESC] = "Включает генерацию кадров Nodix Super Motion, FSR 3.1 или XeSS.",
};

#define SWKBD_ONLY(name, ...) static const char *const name[UI_TEXT_COUNT] = {SWKBD(__VA_ARGS__)}
SWKBD_ONLY(text_ja, "文字入力", "名前を入力してください", "プレイヤー", "OK", "キャンセル", "コントローラー: A = OK、B = キャンセル");
SWKBD_ONLY(text_fr, "Saisie de texte", "Entrez un nom", "Joueur", "OK", "Annuler", "Manette : A = OK, B = Annuler");
SWKBD_ONLY(text_de, "Texteingabe", "Gib einen Namen ein", "Spieler", "OK", "Abbrechen", "Controller: A = OK, B = Abbrechen");
SWKBD_ONLY(text_it, "Inserimento testo", "Inserisci un nome", "Giocatore", "OK", "Annulla", "Controller: A = OK, B = Annulla");
SWKBD_ONLY(text_es, "Introducir texto", "Introduce un nombre", "Jugador", "Aceptar", "Cancelar",
           "Mando: A = Aceptar, B = Cancelar");
SWKBD_ONLY(text_nl, "Tekstinvoer", "Voer een naam in", "Speler", "OK", "Annuleren", "Controller: A = OK, B = Annuleren");
SWKBD_ONLY(text_pt, "Inserir texto", "Introduz um nome", "Jogador", "OK", "Cancelar", "Comando: A = OK, B = Cancelar");
SWKBD_ONLY(text_zh_hans, "文字输入", "请输入名字", "玩家", "确定", "取消", "手柄：A 确定，B 取消");
SWKBD_ONLY(text_zh_hant, "文字輸入", "請輸入名字", "玩家", "確定", "取消", "手把：A 確定，B 取消");
SWKBD_ONLY(text_ko, "문자 입력", "이름을 입력하세요", "플레이어", "확인", "취소", "컨트롤러: A 확인, B 취소");

static const Row rows[] = {
    {"en", text_en}, {"ja", text_ja}, {"fr", text_fr}, {"de", text_de}, {"it", text_it}, {"es", text_es},
    {"nl", text_nl}, {"pt", text_pt}, {"ru", text_ru}, {"zh-Hans", text_zh_hans}, {"zh-Hant", text_zh_hant},
    {"ko", text_ko},
};

const char *ui_text_lang(const char *code) {
    static const struct { const char *code, *lang; } map[] = {
        {"en-US", "en"}, {"en-GB", "en"}, {"fr-CA", "fr"}, {"es-419", "es"}, {"pt-BR", "pt"},
        {"zh-CN", "zh-Hans"}, {"zh-TW", "zh-Hant"},
    };
    for (size_t i = 0; i < sizeof map / sizeof *map; i++)
        if (!strcmp(code, map[i].code)) return map[i].lang;
    return code;
}

static const Row *find_row(const char *lang) {
    for (size_t i = 0; i < sizeof rows / sizeof *rows; i++)
        if (!strcmp(rows[i].lang, lang)) return &rows[i];
    return NULL;
}

int ui_text_defined(const char *lang, UiTextId id) {
    const Row *r = find_row(lang);
    return (unsigned)id < UI_TEXT_COUNT && r && r->text[id] && *r->text[id];
}

const char *ui_text_in(const char *lang, UiTextId id) {
    if ((unsigned)id >= UI_TEXT_COUNT) return "";
    return ui_text_defined(lang, id) ? find_row(lang)->text[id] : rows[0].text[id];
}

const char *ui_text(UiTextId id) { return ui_text_in(ui_text_lang(ov_language()), id); }

// The menu language, re-read when cfg_version changes. TOTK_MENU_LANG "ru" or "en"; anything else (unset included)
// follows the system UI language: Russian for "ru", "ru-RU", ..., else English.
static const char *resolve_menu_lang(void) {
    const char *v = cfg_value("TOTK_MENU_LANG");
    if (v && !strcmp(v, "ru")) return "ru";
    if (v && !strcmp(v, "en")) return "en";
    const char *sys = plat_ui_language();
    return sys && (!strcmp(sys, "ru") || !strncmp(sys, "ru-", 3)) ? "ru" : "en";
}

const char *menu_text(UiTextId id) {
    static _Atomic(const char *) lang = "en";
    static _Atomic unsigned seen = ~0u;
    unsigned v = cfg_version();
    if (v != atomic_load_explicit(&seen, memory_order_relaxed)) {
        atomic_store_explicit(&lang, resolve_menu_lang(), memory_order_relaxed);
        atomic_store_explicit(&seen, v, memory_order_relaxed);
    }
    return ui_text_in(atomic_load_explicit(&lang, memory_order_relaxed), id);
}
