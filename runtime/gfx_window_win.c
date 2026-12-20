// The Win32 back end of the window (gfx_wsys.h): the window and its message loop on a thread of their own, F11
// fullscreen, the settings TOTK_WINDOW_SIZE and TOTK_FULLSCREEN, the monitor's refresh rate, focus, the Vulkan surface.
// The swapchain and the present are gfx_present.c's. The in-game menu's keyboard and mouse come from the window
// procedure (ui/menu_win.cpp), and so do the game's (input_win.c).
//
// The process is per-monitor DPI aware (totk.manifest): every size here is physical pixels, TOTK_WINDOW_SIZE included,
// and the swapchain matches the screen pixel for pixel. A window moved to a monitor at another display scale keeps its
// client size (WM_GETDPISCALEDSIZE); the menu takes its text size floor from the window's DPI (gfx_window_dpi).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wctype.h>
#include <windows.h>
#include <imm.h>

#include "cfg.h"
#include "flight.h"
#include "fs.h"
#include "game_profile.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "input.h"
#include "input_win.h"
#include "nvn_api.h"
#include "ui/menu.h"
#include "vk.h"
#include "vk_dlss.h"
#include "platform/platform.h"
#include <vulkan/vulkan_win32.h>

// ---- window state
static HWND g_hwnd;
static PlatEvent g_wnd_ready;   // manual-reset: the window thread made the window or gave up
static int g_wnd_failed;
static int g_background;                   // TOTK_BACKGROUND_WINDOW: the window stays behind the user's windows
static int g_fs_pending;                   // window thread: TOTK_FULLSCREEN waits for the first activation
static volatile int32_t g_dpi = USER_DEFAULT_SCREEN_DPI;   // the window's DPI, set by the window thread

HWND gfx_window_handle(void) { return g_hwnd; }

int gfx_window_vk_extensions(const char **out, int max) {
    if (max < 2) return 0;
    out[0] = VK_KHR_SURFACE_EXTENSION_NAME;
    out[1] = VK_KHR_WIN32_SURFACE_EXTENSION_NAME;
    return 2;
}

int gfx_window_vk_presentable(VkInstance inst, VkPhysicalDevice pd, uint32_t family) {
    (void)inst;
    return vkGetPhysicalDeviceWin32PresentationSupportKHR(pd, family) != VK_FALSE;
}

// ---- window thread
#define WND_STYLE WS_OVERLAPPEDWINDOW
#define WM_APP_SETTINGS (WM_APP + 1)
#define WM_APP_FULLSCREEN (WM_APP + 2)   // the fullscreen setting, held back until the window is first activated

static WINDOWPLACEMENT g_saved_place = {sizeof g_saved_place};   // the window behind fullscreen (window thread)
static int g_cur_fs_mode;                                        // 0 = windowed, 1 = fullscreen, 2 = borderless (DWM-safe)
static int g_last_fs_mode = 1;                                   // last non-windowed mode (F11 restore target)
static int g_cur_layered;                                        // 1 when WS_EX_LAYERED + LWA_ALPHA=255 is active

static int is_fullscreen(HWND h) { return !(GetWindowLongW(h, GWL_STYLE) & WS_OVERLAPPEDWINDOW); }

// Case-insensitive wide substring helper for virtual/indirect display driver detection.
static int wstr_contains_ci(const wchar_t *hay, const wchar_t *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = wcslen(needle);
    for (const wchar_t *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && towlower(p[i]) == towlower(needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

// Detects Indirect/Virtual Display Drivers (ParsecVDA, IddCx, VDD, Spacedesk, etc.) where Win11 DWM
// DirectFlip / hardware MPO promotion on a non-layered WS_POPUP fullscreen window can trigger
// dwmcore.dll 0x889800d3 focus crash loops on hybrid multi-GPU systems.
static int monitor_is_virtual_idd(HMONITOR mon, wchar_t *desc_out, size_t desc_cap) {
    static const wchar_t *const kNeedles[] = {
        L"parsec", L"iddcx", L"virtual display", L"indirect display", L"vdd",
        L"sudomaker", L"iddsample", L"spacedesk", L"virtualdesktop", L"usbmmidd", L"mttvdd"
    };
    MONITORINFOEXW mi = {.cbSize = sizeof mi};
    if (!mon || !GetMonitorInfoW(mon, (MONITORINFO *)&mi)) return 0;
    DISPLAY_DEVICEW dd = {.cb = sizeof dd};
    if (EnumDisplayDevicesW(mi.szDevice, 0, &dd, 0)) {
        for (size_t i = 0; i < sizeof kNeedles / sizeof *kNeedles; i++) {
            if (wstr_contains_ci(dd.DeviceString, kNeedles[i]) || wstr_contains_ci(dd.DeviceID, kNeedles[i])) {
                if (desc_out && desc_cap) swprintf(desc_out, desc_cap, L"%ls", dd.DeviceString);
                return 1;
            }
        }
    }
    DISPLAY_DEVICEW ad = {.cb = sizeof ad};
    for (DWORD i = 0; EnumDisplayDevicesW(NULL, i, &ad, 0); i++) {
        if (wcscmp(ad.DeviceName, mi.szDevice) != 0) continue;
        for (size_t k = 0; k < sizeof kNeedles / sizeof *kNeedles; k++) {
            if (wstr_contains_ci(ad.DeviceString, kNeedles[k]) || wstr_contains_ci(ad.DeviceID, kNeedles[k])) {
                if (desc_out && desc_cap) swprintf(desc_out, desc_cap, L"%ls", ad.DeviceString);
                return 1;
            }
        }
        break;
    }
    return 0;
}

static int want_dwm_safe(int mode, HMONITOR mon, int *virtual_hit, wchar_t *vdesc, size_t vcap) {
    if (virtual_hit) *virtual_hit = 0;
    if (mode == 2) return 1;
    if (mode != 1) return 0;
    const char *e = cfg_value("NS2_DWM_SAFE_FULLSCREEN");
    if (e && (!strcmp(e, "1") || !strcmp(e, "true") || !strcmp(e, "on"))) return 1;
    if (e && (!strcmp(e, "0") || !strcmp(e, "false") || !strcmp(e, "off"))) return 0;
    if (monitor_is_virtual_idd(mon, vdesc, vcap)) {
        if (virtual_hit) *virtual_hit = 1;
        return 1;
    }
    return 0;
}

// Applies/clears WS_EX_LAYERED + opaque LWA_ALPHA=255. Disqualifies Win11 DirectFlip/MPO promotion
// while keeping GetClientRect and the Vulkan swapchain pixel-exact.
static void set_dwm_layered(HWND h, int on) {
    LONG_PTR ex = GetWindowLongPtrW(h, GWL_EXSTYLE);
    if (on) {
        if (!(ex & WS_EX_LAYERED)) SetWindowLongPtrW(h, GWL_EXSTYLE, ex | WS_EX_LAYERED);
        SetLayeredWindowAttributes(h, 0, 255, LWA_ALPHA);
        g_cur_layered = 1;
    } else {
        if (ex & WS_EX_LAYERED) SetWindowLongPtrW(h, GWL_EXSTYLE, ex & ~WS_EX_LAYERED);
        g_cur_layered = 0;
    }
}

#define cfg_fullscreen gfx_cfg_fullscreen
#define cfg_window_size gfx_cfg_window_size

unsigned gfx_window_dpi(void) { return (unsigned)plat_cas32(&g_dpi, 0, 0); }

// The outer size of a framed window whose client area is cw x ch. The frame is measured at the window's DPI, or the
// system DPI before the window exists: plain AdjustWindowRect always takes the system DPI, which is wrong on a monitor
// at another display scale.
static void outer_size(HWND h, int cw, int ch, int *ow, int *oh) {
    RECT r = {0, 0, cw, ch};
    AdjustWindowRectExForDpi(&r, WND_STYLE, FALSE, 0, h ? GetDpiForWindow(h) : GetDpiForSystem());
    *ow = r.right - r.left;
    *oh = r.bottom - r.top;
}

// Windows turns the display off and sleeps after the idle timeout, and gamepad input does not count as activity. While
// the window is up and not minimized it holds the display and the system on, as other games do. The state belongs to
// the calling thread, so only the window thread (window_main and wnd_proc) calls this; the process exit releases it.
static void keep_awake(int on) {
    static int cur = -1;
    if (on == cur) return;
    cur = on;
    SetThreadExecutionState(on ? ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED : ES_CONTINUOUS);
}

// Applies display mode 0 = Windowed, 1 = Fullscreen, 2 = Borderless (DWM-Safe).
// Ordering invariant: when DWM-safe is needed, apply WS_EX_LAYERED + LWA_ALPHA=255 BEFORE switching
// to WS_POPUP at rcMonitor so dwmcore.dll never observes a transient DirectFlip-promotable frame.
static void set_window_mode(HWND h, int mode) {
    if (mode < 0 || mode > 2) mode = 0;
    LONG style = GetWindowLongW(h, GWL_STYLE);
    int was_fs = !(style & WS_OVERLAPPEDWINDOW);
    if (mode > 0) {
        HMONITOR mon = MonitorFromWindow(h, MONITOR_DEFAULTTOPRIMARY);
        MONITORINFO mi = {sizeof mi};
        if (!GetMonitorInfoW(mon, &mi)) return;
        if (!was_fs && !GetWindowPlacement(h, &g_saved_place)) return;
        int vhit = 0;
        wchar_t vdesc[128] = L"";
        int dwm_safe = want_dwm_safe(mode, mon, &vhit, vdesc, sizeof vdesc / sizeof vdesc[0]);
        if (vhit) rt_log("gfx: virtual/indirect display detected (%ls) -> engaging DWM-safe fullscreen", vdesc);
        set_dwm_layered(h, dwm_safe);
        if (!was_fs) SetWindowLongW(h, GWL_STYLE, (style & ~WS_OVERLAPPEDWINDOW) | WS_POPUP);
        int mw = mi.rcMonitor.right - mi.rcMonitor.left;
        int mh = mi.rcMonitor.bottom - mi.rcMonitor.top;
        SetWindowPos(h, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top, mw, mh,
                     SWP_NOOWNERZORDER | SWP_FRAMECHANGED | (g_background ? SWP_NOZORDER | SWP_NOACTIVATE : 0));
        g_cur_fs_mode = mode;
        g_last_fs_mode = mode;
        rt_log("gfx: display mode -> %s%s (%dx%d)",
               mode == 2 ? "borderless" : "fullscreen",
               dwm_safe ? " (DWM-safe)" : "", mw, mh);
    } else {
        set_dwm_layered(h, 0);
        if (was_fs) {
            SetWindowLongW(h, GWL_STYLE, (style & ~WS_POPUP) | WND_STYLE);
            if (g_background) g_saved_place.showCmd = SW_SHOWNOACTIVATE;
            SetWindowPlacement(h, &g_saved_place);
            SetWindowPos(h, NULL, 0, 0, 0, 0,
                         SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED |
                             (g_background ? SWP_NOACTIVATE : 0));
        }
        g_cur_fs_mode = 0;
    }
}

// F11: toggle between windowed (0) and the last fullscreen mode (1 or 2).
static void toggle_fullscreen(HWND h) {
    set_window_mode(h, is_fullscreen(h) ? 0 : (g_last_fs_mode ? g_last_fs_mode : 1));
}

// The window size, fullscreen mode, and DWM-safe preference last taken from the settings (window thread).
static char g_applied_size[32];
static char g_applied_dwm[16];
static int g_applied_fs;

static void note_applied(void) {
    snprintf(g_applied_size, sizeof g_applied_size, "%s", cfg_value("TOTK_WINDOW_SIZE"));
    snprintf(g_applied_dwm, sizeof g_applied_dwm, "%s", cfg_value("NS2_DWM_SAFE_FULLSCREEN"));
    g_applied_fs = cfg_fullscreen();
}

// Window thread: the window takes the size and fullscreen state of the settings when they changed. In fullscreen the
// size goes into the placement restored when fullscreen ends.
static void apply_settings(HWND h) {
    int size_changed = strcmp(cfg_value("TOTK_WINDOW_SIZE"), g_applied_size) != 0;
    int dwm_changed = strcmp(cfg_value("NS2_DWM_SAFE_FULLSCREEN"), g_applied_dwm) != 0;
    int fs = cfg_fullscreen();
    int fs_changed = fs != g_applied_fs;
    note_applied();
    if (size_changed) {
        int cw, ch, ow, oh;
        cfg_window_size(&cw, &ch);
        outer_size(h, cw, ch, &ow, &oh);
        if (is_fullscreen(h)) {
            RECT *n = &g_saved_place.rcNormalPosition;
            n->right = n->left + ow;
            n->bottom = n->top + oh;
        } else {
            RECT have;
            if (GetClientRect(h, &have) && (have.right != cw || have.bottom != ch)) {
                if (IsZoomed(h)) ShowWindow(h, SW_RESTORE);
                SetWindowPos(h, NULL, 0, 0, ow, oh, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
    }
    if (fs_changed || (dwm_changed && is_fullscreen(h))) {
        input_cursor_suspend(1);
        set_window_mode(h, fs);
        input_cursor_suspend(0);
    }
}

void gfx_window_apply_settings(void) {
    if (g_hwnd) PostMessageW(g_hwnd, WM_APP_SETTINGS, 0, 0);
}


void gfx_window_request_close(void) {
    if (g_hwnd) PostMessageW(g_hwnd, WM_CLOSE, 0, 0);
}

// ---- refresh rate of the window's monitor (TOTK_FPS_LIMIT=display), measured when the window opens, lands on another
// monitor or the display mode changes (gfx_window_set_refresh keeps it). QueryDisplayConfig gives the exact rational
// rate (59.94, 143.998); EnumDisplaySettings' whole hertz is the fallback.
static HMONITOR g_rate_mon;

static double monitor_rate_hz(HMONITOR mon) {
    MONITORINFOEXW mi = {.cbSize = sizeof mi};
    if (!GetMonitorInfoW(mon, (MONITORINFO *)&mi)) return 0;
    double hz = 0;
    UINT32 np = 0, nm = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &np, &nm) == ERROR_SUCCESS && np && nm) {
        DISPLAYCONFIG_PATH_INFO *paths = calloc(np, sizeof *paths);
        DISPLAYCONFIG_MODE_INFO *modes = calloc(nm, sizeof *modes);
        if (paths && modes && QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &np, paths, &nm, modes, NULL) == ERROR_SUCCESS)
            for (UINT32 i = 0; i < np && !hz; i++) {
                DISPLAYCONFIG_SOURCE_DEVICE_NAME src = {.header = {.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                                                                   .size = sizeof src,
                                                                   .adapterId = paths[i].sourceInfo.adapterId,
                                                                   .id = paths[i].sourceInfo.id}};
                DISPLAYCONFIG_RATIONAL r = paths[i].targetInfo.refreshRate;
                if (DisplayConfigGetDeviceInfo(&src.header) == ERROR_SUCCESS && !wcscmp(src.viewGdiDeviceName, mi.szDevice) &&
                    r.Denominator)
                    hz = (double)r.Numerator / r.Denominator;
            }
        free(paths);
        free(modes);
    }
    DEVMODEW dm = {.dmSize = sizeof dm};
    if (!hz && EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency > 1)
        hz = dm.dmDisplayFrequency;   // 0 and 1 mean the hardware default
    return hz;
}

// Window thread. force: the display mode changed, measure even on the same monitor.
static void refresh_rate_update(HWND h, int force) {
    HMONITOR mon = MonitorFromWindow(h, MONITOR_DEFAULTTOPRIMARY);
    if (!force && mon == g_rate_mon) return;
    g_rate_mon = mon;
    gfx_window_set_refresh(monitor_rate_hz(mon));
}

int gfx_window_monitor_size(int *w, int *h) {
    MONITORINFO mi = {sizeof mi};
    // before the window exists: the primary monitor, where fullscreen starts
    HMONITOR mon = g_hwnd ? MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY)
                          : MonitorFromPoint((POINT){0, 0}, MONITOR_DEFAULTTOPRIMARY);
    if (!GetMonitorInfoW(mon, &mi)) return 0;
    *w = mi.rcMonitor.right - mi.rcMonitor.left;
    *h = mi.rcMonitor.bottom - mi.rcMonitor.top;
    return 1;
}

static LRESULT CALLBACK wnd_proc(HWND h, UINT m, WPARAM w, LPARAM l) {
    LRESULT input_res;
    if (input_window_msg(h, m, w, l, &input_res)) return input_res;
    if (menu_window_msg(h, m, w, l, &input_res)) return input_res;
    switch (m) {
    case WM_KEYDOWN:
        if (w == VK_F11 && !(l & (1 << 30))) {   // bit 30: auto-repeat
            input_cursor_suspend(1);
            toggle_fullscreen(h);
            input_cursor_suspend(0);
            char mbuf[4];
            snprintf(mbuf, sizeof mbuf, "%d", g_cur_fs_mode);
            cfg_set("TOTK_FULLSCREEN", mbuf);   // the menu shows it; the next start keeps it
            cfg_save();
            note_applied();   // what cfg_get reads now (the environment may still override it)
        }
        break;
    case WM_APP_SETTINGS:
        apply_settings(h);
        return 0;
    case WM_APP_FULLSCREEN: {
        int want = cfg_fullscreen();
        if (want && (!is_fullscreen(h) || g_cur_fs_mode != want)) {
            input_cursor_suspend(1);
            set_window_mode(h, want);
            input_cursor_suspend(0);
        }
        return 0;
    }
    case WM_SIZE:
        keep_awake(w != SIZE_MINIMIZED);
        if (w != SIZE_MINIMIZED) gfx_window_mark_dirty();
        refresh_rate_update(h, 0);
        return 0;
    case WM_EXITSIZEMOVE:   // dragged onto another monitor
        refresh_rate_update(h, 0);
        break;
    case WM_DISPLAYCHANGE:
        refresh_rate_update(h, 1);
        if (is_fullscreen(h)) set_window_mode(h, g_cur_fs_mode ? g_cur_fs_mode : 1);
        break;
    case WM_GETDPISCALEDSIZE:   // a framed window keeps its client size in pixels on a monitor at another scale
        if (!is_fullscreen(h) && !IsZoomed(h)) {
            RECT c, r;
            if (GetClientRect(h, &c)) {
                r = (RECT){0, 0, c.right, c.bottom};
                if (AdjustWindowRectExForDpi(&r, WND_STYLE, FALSE, 0, LOWORD(w))) {
                    *(SIZE *)l = (SIZE){r.right - r.left, r.bottom - r.top};
                    return TRUE;
                }
            }
        }
        break;   // DefWindowProc: Windows scales the size with the DPI
    case WM_DPICHANGED: {   // display scale changed, or the window reached a monitor at another scale
        const RECT *s = (const RECT *)l;
        plat_xchg32(&g_dpi, LOWORD(w));
        rt_log("gfx: window DPI %u (%u%%)", LOWORD(w), LOWORD(w) * 100u / USER_DEFAULT_SCREEN_DPI);
        if (is_fullscreen(h)) {   // keep covering the monitor the suggested rect lies on
            HMONITOR mon = MonitorFromRect(s, MONITOR_DEFAULTTONEAREST);
            MONITORINFO mi = {sizeof mi};
            if (GetMonitorInfoW(mon, &mi)) {
                int dwm_safe = want_dwm_safe(g_cur_fs_mode ? g_cur_fs_mode : 1, mon, NULL, NULL, 0);
                if (dwm_safe != g_cur_layered) set_dwm_layered(h, dwm_safe);
                SetWindowPos(h, NULL, mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right - mi.rcMonitor.left,
                             mi.rcMonitor.bottom - mi.rcMonitor.top, SWP_NOZORDER | SWP_NOACTIVATE);
            }
        } else {
            SetWindowPos(h, NULL, s->left, s->top, s->right - s->left, s->bottom - s->top, SWP_NOZORDER | SWP_NOACTIVATE);
        }
        return 0;
    }
    case WM_ACTIVATEAPP: {
        int in = w != 0;
        gfx_window_focus_changed(in);
        if (in && g_fs_pending) {
            g_fs_pending = 0;
            PostMessageW(h, WM_APP_FULLSCREEN, 0, 0);
        }
        return 0;
    }
    case WM_CLOSE:
        gfx_window_closed();
    case WM_ERASEBKGND:
        return 1;
    }
    return DefWindowProcW(h, m, w, l);
}

// Brings the game window to the front. Windows refuses SetForegroundWindow to a process that was not the last to get
// input, which is the case for a game started by a frontend; attaching this thread's input queue to the foreground
// window's thread for the call is the documented way around it. The window is not left topmost.
static void raise_window(HWND h) {
    HWND fg = GetForegroundWindow();
    DWORD me = GetCurrentThreadId(), other = fg ? GetWindowThreadProcessId(fg, NULL) : 0;
    int attached = other && other != me && AttachThreadInput(me, other, TRUE);
    ShowWindow(h, IsIconic(h) ? SW_RESTORE : SW_SHOW);
    BringWindowToTop(h);
    SetForegroundWindow(h);
    SetActiveWindow(h);
    if (attached) AttachThreadInput(me, other, FALSE);
    if (GetForegroundWindow() != h) {   // still refused: a topmost toggle puts it above the others without keeping it there
        SetWindowPos(h, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
        SetWindowPos(h, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
    }
}

static void window_main(void *arg) {
    (void)arg;
    HINSTANCE inst = GetModuleHandleW(NULL);
    // Icon resource 1 of totk.rc (runtime/totk.ico): the title bar, the taskbar button and Alt+Tab.
    WNDCLASSEXW wc = {.cbSize = sizeof wc, .lpfnWndProc = wnd_proc, .hInstance = inst,
                      .hIcon = LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXICON),
                                          GetSystemMetrics(SM_CYICON), LR_SHARED),
                      .hIconSm = LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON),
                                            GetSystemMetrics(SM_CYSMICON), LR_SHARED),
                      .hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_ARROW), .lpszClassName = L"UniversalNS2Window"};
    RegisterClassExW(&wc);
    int cw, ch, ow, oh;
    cfg_window_size(&cw, &ch);
    outer_size(NULL, cw, ch, &ow, &oh);
    // The window opens behind the user's windows without taking focus: it shows the game's blank loading frames for a
    // while, and must not cover what the player works on meanwhile. The game still counts itself in focus until the
    // first WM_ACTIVATEAPP, so loading goes on, and keyboard input waits for the foreground (input_win.c). Its taskbar
    // button flashes until it is brought up, and TOTK_FULLSCREEN waits for that first activation.
    // TOTK_BACKGROUND_WINDOW=1 (test runs): no flashing, never fullscreen at start, and F11 keeps the window's place.
    // TOTK_HEADLESS=1 (automated runs): keep the window completely hidden with zero focus/taskbar flash.
    int headless = cfg_get("TOTK_HEADLESS") && atoi(cfg_get("TOTK_HEADLESS"));
    int background = g_background = headless || (cfg_get("TOTK_BACKGROUND_WINDOW") && atoi(cfg_get("TOTK_BACKGROUND_WINDOW")));
    wchar_t title_w[128];
    const char *dn = game_profile()->display_name;
    swprintf(title_w, sizeof title_w / sizeof title_w[0], L"%hs", (dn && *dn) ? dn : "Universal NS2 Title");
    int start_fs_mode = background ? 0 : cfg_fullscreen();
    int start_fs = start_fs_mode != 0;
    int start_dwm_safe = 0;
    int start_virtual_hit = 0;
    wchar_t start_vdesc[128] = L"";
    int wx = headless ? -32000 : CW_USEDEFAULT, wy = headless ? -32000 : CW_USEDEFAULT, ww = ow, wh = oh;
    DWORD wstyle = WND_STYLE;
    DWORD wex = headless ? (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_LAYERED) : 0;
    if (start_fs) {
        HMONITOR mon = MonitorFromPoint((POINT){0, 0}, MONITOR_DEFAULTTOPRIMARY);
        MONITORINFO mi = {sizeof mi};
        if (GetMonitorInfoW(mon, &mi)) {
            start_dwm_safe = want_dwm_safe(start_fs_mode, mon, &start_virtual_hit, start_vdesc,
                                           sizeof start_vdesc / sizeof start_vdesc[0]);
            if (start_dwm_safe) wex |= WS_EX_LAYERED;
            wstyle = WS_POPUP;
            wx = mi.rcMonitor.left;
            wy = mi.rcMonitor.top;
            ww = mi.rcMonitor.right - mi.rcMonitor.left;
            wh = mi.rcMonitor.bottom - mi.rcMonitor.top;
            // Seed windowed restore placement cleanly for F11 toggle back to windowed.
            int work_w = mi.rcWork.right - mi.rcWork.left;
            int work_h = mi.rcWork.bottom - mi.rcWork.top;
            int rx = mi.rcWork.left + (work_w > ow ? (work_w - ow) / 2 : 0);
            int ry = mi.rcWork.top + (work_h > oh ? (work_h - oh) / 2 : 0);
            g_saved_place.length = sizeof g_saved_place;
            g_saved_place.flags = 0;
            g_saved_place.showCmd = SW_SHOWNORMAL;
            g_saved_place.rcNormalPosition = (RECT){rx, ry, rx + ow, ry + oh};
        } else {
            start_fs = 0;
            start_fs_mode = 0;
        }
    }
    g_hwnd = CreateWindowExW(wex, wc.lpszClassName, title_w, wstyle, wx, wy, ww, wh, NULL,
                             NULL, inst, NULL);
    if (!g_hwnd) {
        rt_log("gfx: CreateWindowEx failed (%lu)", GetLastError());
        g_wnd_failed = 1;
    } else {
        if (start_dwm_safe) {
            SetLayeredWindowAttributes(g_hwnd, 0, 255, LWA_ALPHA);
            g_cur_layered = 1;
        }
        g_cur_fs_mode = start_fs_mode;
        if (start_fs_mode) g_last_fs_mode = start_fs_mode;
        if (start_virtual_hit)
            rt_log("gfx: virtual/indirect display detected (%ls) -> engaging DWM-safe fullscreen", start_vdesc);
        if (start_fs)
            rt_log("gfx: display mode -> %s%s (%dx%d)",
                   start_fs_mode == 2 ? "borderless" : "fullscreen",
                   start_dwm_safe ? " (DWM-safe)" : "", ww, wh);
        // An IME switched on over the game attaches to this window and then shows its candidate window and eats the keys
        // it composes, although there is nothing here to type into (a Chinese IME takes Shift, the B button by default).
        // Detaching the game's window leaves the software keyboard alone: its edit box sits in a window of its own
        // (swkbd_win.c) and gets the IME it needs.
        ImmAssociateContext(g_hwnd, NULL);
        // The frame was measured at the system DPI; the window may have opened on a monitor at another scale.
        plat_xchg32(&g_dpi, (int32_t)GetDpiForWindow(g_hwnd));
        if (headless) {
            outer_size(g_hwnd, cw, ch, &ow, &oh);
            SetLayeredWindowAttributes(g_hwnd, 0, 0, LWA_ALPHA);
            SetWindowPos(g_hwnd, HWND_BOTTOM, -32000, -32000, ow, oh, SWP_NOACTIVATE | SWP_SHOWWINDOW);
            rt_log("gfx: headless invisible offscreen window ready (%dx%d at -32000,-32000, alpha=0)", cw, ch);
        } else if (!start_fs) {
            outer_size(g_hwnd, cw, ch, &ow, &oh);
            SetWindowPos(g_hwnd, HWND_BOTTOM, 0, 0, ow, oh, SWP_NOMOVE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
        } else {
            SetWindowPos(g_hwnd, HWND_TOP, wx, wy, ww, wh, SWP_NOOWNERZORDER | SWP_FRAMECHANGED | SWP_SHOWWINDOW);
        }
        if (!background) {
            g_fs_pending = !start_fs && cfg_fullscreen();
            raise_window(g_hwnd);   // a frontend's player may have no way to reach a window left behind
            FLASHWINFO fw = {.cbSize = sizeof fw, .hwnd = g_hwnd, .dwFlags = FLASHW_TRAY | FLASHW_TIMERNOFG};
            FlashWindowEx(&fw);
            if (g_fs_pending) {
                g_fs_pending = 0;
                PostMessageW(g_hwnd, WM_APP_FULLSCREEN, 0, 0);
            }
        }
        note_applied();
        refresh_rate_update(g_hwnd, 1);
        keep_awake(1);
    }
    plat_event_set(&g_wnd_ready);
    if (g_wnd_failed) return;
    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return;
}

// ---- gfx_wsys.h
// Makes the window on its thread and waits until it is there.
int wsys_open(void) {
    g_wnd_failed = 0;
    plat_event_init(&g_wnd_ready, 1, 0);
    if (!plat_thread_spawn(window_main, NULL, "window", 0)) rt_fatal("gfx: cannot start the window thread");
    plat_event_wait(&g_wnd_ready);
    return !g_wnd_failed;
}

VkSurfaceKHR wsys_surface(VkInstance inst) {
    VkWin32SurfaceCreateInfoKHR si = {.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                                      .hinstance = GetModuleHandleW(NULL), .hwnd = g_hwnd};
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    PFN_vkCreateWin32SurfaceKHR sl_create = (PFN_vkCreateWin32SurfaceKHR)vk_dlss_instance_proc(inst, "vkCreateWin32SurfaceKHR");
    VkResult r = (sl_create ? sl_create : vkCreateWin32SurfaceKHR)(inst, &si, NULL, &surface);
    if (r != VK_SUCCESS) rt_log("gfx: vkCreateWin32SurfaceKHR failed (%d)", (int)r);
    else if (sl_create) rt_log("gfx: Win32 surface created through NVIDIA Streamline (DLSS-G)");
    return r == VK_SUCCESS ? surface : VK_NULL_HANDLE;
}

void wsys_client_size(int *w, int *h) {
    RECT rc = {0};
    GetClientRect(g_hwnd, &rc);
    *w = rc.right, *h = rc.bottom;
}

void *wsys_native_hwnd(void) { return (void *)g_hwnd; }

int wsys_minimized(void) { return IsIconic(g_hwnd) != 0; }

void wsys_resize(int cw, int ch) {
    int ow, oh;
    outer_size(g_hwnd, cw, ch, &ow, &oh);
    SetWindowPos(g_hwnd, NULL, 0, 0, ow, oh, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
}

void wsys_probe_focus(int in) { SendMessageW(g_hwnd, WM_ACTIVATEAPP, in ? TRUE : FALSE, 0); }

void wsys_probe_escape(void) { SendMessageW(g_hwnd, WM_KEYDOWN, VK_ESCAPE, 0); }

int wsys_probe_click(int where) {
    if (where == 0) SendMessageW(g_hwnd, WM_LBUTTONDOWN, MK_LBUTTON, 0);
    else SendMessageW(g_hwnd, WM_MOUSEACTIVATE, (WPARAM)g_hwnd, MAKELPARAM(where == 1 ? HTCLIENT : HTCAPTION, WM_LBUTTONDOWN));
    return 1;
}
