// Native stereoscopic 3D: the engine renders the scene once per eye, from two cameras, into two halves of its frame;
// the presenter shows the halves side by side, over/under, or hands them to the Leia runtime of a glasses-free display.
// Nothing is derived from a flat picture or from depth.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { STEREO_OFF, STEREO_SBS, STEREO_OU, STEREO_LEIA } StereoMode;

typedef struct {
    StereoMode mode;       // NS2_STEREO; STEREO_OFF while the LeiaSR display it asks for is not ready
    float depth;           // NS2_STEREO_DEPTH: how far apart infinity is in the two pictures, as a part of their width
    float convergence;     // NS2_STEREO_CONVERGENCE: the distance shown at the screen, times the focus distance
    float ui_depth;        // NS2_STEREO_UI_DEPTH: the same part of the width for the interface; positive is behind the screen
    int swap;              // NS2_STEREO_SWAP
} StereoSettings;
void stereo_settings(StereoSettings *s);

int stereo_supported(void);   // the running game has an engine side here (GAME_QUIRK_UE5_STEREO)
int stereo_leia_chosen(void); // the settings ask for a LeiaSR display, whether or not one is ready
int stereo_active(void);      // the engine renders two eyes now
int stereo_over_under(void);  // ... the right eye's picture is below the left one's, not beside it

// The textures the game presents from (NVNtexture objects, nvnWindowInitialize), and whether a texture receives the
// interface as the player sees it: one of those, or the engine's separate interface layer in HDR.
void stereo_window_textures(int n, const void *const *tex);
int stereo_interface_target(const void *tex);

#ifdef __cplusplus
}
#endif
