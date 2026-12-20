// The software keyboard's front end for SDL/Linux hosts (swkbd.h). Spawns zenity or kdialog directly (no shell) so
// keyboard typing works on desktop Linux and Steam Deck without touching SDL's main-thread window/event loop from a
// guest thread; falls back to the starting text if neither tool is installed or no display server is active.
// TOTK_SWKBD_TEST=ok|cancel stands for OK / Cancel pressed without opening a dialog.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "cfg.h"
#include "host.h"
#include "swkbd.h"
#include "ui_text.h"

static size_t u16_len(const uint16_t *s, size_t max) {
    size_t n = 0;
    while (n < max && s[n]) n++;
    return n;
}

// Runs argv with stdout captured into out[cap] and stderr discarded.
// Returns: 1 on exit 0 (confirmed), 0 on non-zero exit (cancelled), -1 if executable missing or spawn failed.
static int run_dialog(char *const argv[], char *out, size_t cap) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        if (dup2(pfd[1], STDOUT_FILENO) < 0) _exit(127);
        close(pfd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    size_t off = 0;
    while (off + 1 < cap) {
        ssize_t r = read(pfd[0], out + off, cap - 1 - off);
        if (r > 0) off += (size_t)r;
        else if (r == 0) break;
        else if (errno != EINTR) break;
    }
    out[off] = 0;
    close(pfd[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    if (!WIFEXITED(status)) return -1;
    int code = WEXITSTATUS(status);
    if (code == 127) return -1;
    if (code != 0) return 0;
    while (off > 0 && (out[off - 1] == '\n' || out[off - 1] == '\r')) out[--off] = 0;
    return 1;
}

int text_entry_run(const SwkbdRequest *req, uint16_t *out, size_t cap, size_t *n) {
    const char *test = cfg_get("TOTK_SWKBD_TEST");
    if (test && *test) {
        if (!strcmp(test, "cancel")) { *n = 0; return 0; }
        size_t k = u16_len(req->initial, cap);
        memcpy(out, req->initial, k * 2);
        *n = k;
        return k > 0;
    }
    const char *display = getenv("DISPLAY");
    const char *wayland = getenv("WAYLAND_DISPLAY");
    if ((display && *display) || (wayland && *wayland)) {
        char title_arg[160], text_arg[0x101 * 3 + 16], entry_arg[KB_LIMIT * 3 + 32];
        char prompt_utf8[0x101 * 3 + 1], init_utf8[KB_LIMIT * 3 + 1], reply[KB_LIMIT * 4 + 4];
        const char *title = ui_text(UI_SWKBD_TITLE);
        if (req->prompt[0]) swkbd_utf16_to_utf8(req->prompt, u16_len(req->prompt, 0x100), prompt_utf8, sizeof prompt_utf8);
        else snprintf(prompt_utf8, sizeof prompt_utf8, "%s", ui_text(UI_SWKBD_PROMPT));
        swkbd_utf16_to_utf8(req->initial, u16_len(req->initial, KB_LIMIT), init_utf8, sizeof init_utf8);
        snprintf(title_arg, sizeof title_arg, "--title=%s", title);
        snprintf(text_arg, sizeof text_arg, "--text=%s", prompt_utf8);
        snprintf(entry_arg, sizeof entry_arg, "--entry-text=%s", init_utf8);

        int rc;
        if (req->password) {
            char *const z_argv[] = {"zenity", "--entry", "--hide-text", title_arg, text_arg, entry_arg, NULL};
            rc = run_dialog(z_argv, reply, sizeof reply);
        } else {
            char *const z_argv[] = {"zenity", "--entry", title_arg, text_arg, entry_arg, NULL};
            rc = run_dialog(z_argv, reply, sizeof reply);
        }
        if (rc < 0) {
            if (req->password) {
                char *const k_argv[] = {"kdialog", "--title", (char *)title, "--password", prompt_utf8, NULL};
                rc = run_dialog(k_argv, reply, sizeof reply);
            } else {
                char *const k_argv[] = {"kdialog", "--title", (char *)title, "--inputbox", prompt_utf8, init_utf8, NULL};
                rc = run_dialog(k_argv, reply, sizeof reply);
            }
        }
        if (rc == 0) {
            *n = 0;
            return 0;
        }
        if (rc == 1) {
            *n = swkbd_utf8_to_utf16(reply, out, cap);
            return 1;
        }
    }
    size_t k = u16_len(req->initial, cap);
    memcpy(out, req->initial, k * 2);
    *n = k;
    rt_log("swkbd: no text entry dialog available (install zenity or kdialog): the %s name is taken",
           req->game_initial ? "game's" : "default");
    return k > 0;
}
