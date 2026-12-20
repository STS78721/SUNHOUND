// LeiaSR displays (stereo_leia.h). Their runtime weaves for Direct3D and OpenGL only, so the side-by-side picture goes
// through two textures and two fences shared with a Direct3D 11 device on the same graphics card, all on the GPU.
//
// The runtime is the one the display's owner installed (Acer SpatialLabs, LeiaSR); nothing of it ships with this program.
// Its classes are Microsoft C++ and it has no C interface, so the functions are looked up by their exported names. It
// reports a missing service or display with Microsoft C++ exceptions, which this compiler's runtime does not catch:
// guarded() stops them with structured exception handling, so this file is built with -fms-extensions.
#ifdef _WIN32
#include <windows.h>
#include <d3d11_4.h>
#include <dxgi1_4.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

#include "stereo_leia.h"
#include <vulkan/vulkan_win32.h>
extern "C" {
#include "host.h"
}

namespace {

constexpr DWORD kMsvcException = 0xE06D7363;

template <class F>
bool guarded(F f) {
    __try {
        f();
        return true;
    } __except (GetExceptionCode() == kMsvcException ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

struct Runtime {   // all members of C++ classes: the first argument is the object
    void *(*context_create)(int network_mode);
    void (*context_initialize)(void *ctx);
    void (*context_delete)(void *ctx);
    void *(*lens_create)(void *ctx);
    void *(*weaver_ctor)(void *self, void *ctx, ID3D11Device *, ID3D11DeviceContext *, unsigned w, unsigned h, HWND);
    void (*weaver_dtor)(void *self);
    void (*weaver_input)(void *self, ID3D11ShaderResourceView *);
    bool (*weaver_can)(void *self, unsigned w, unsigned h);
    void (*weaver_weave)(void *self, unsigned w, unsigned h);
};

struct SharedImage {
    ID3D11Texture2D *tex = nullptr;
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
};

struct SharedFence {
    ID3D11Fence *fence = nullptr;
    VkSemaphore sem = VK_NULL_HANDLE;
    uint64_t value = 0;
};

struct {
    std::atomic<int> state{LEIA_IDLE};
    // Without a display, to check everything around the weaving itself. NS2_LEIA_TEST=1: the flat picture shown when
    // the window is not on the 3D display; 2: the weaver is called anyway
    int test = 0;
    std::atomic<int> flat{-1};  // this frame could not be woven; -1 before the first one
    Runtime rt{};
    void *ctx = nullptr, *lens = nullptr;
    alignas(16) unsigned char weaver[4096] = {};   // an exported constructor builds it here; the class is one pointer
    bool weaver_made = false, lens_on = false;
    HWND hwnd = nullptr;

    ID3D11Device5 *dev = nullptr;
    ID3D11DeviceContext4 *dc = nullptr;
    SharedImage in, out;
    ID3D11ShaderResourceView *in_view = nullptr;
    ID3D11RenderTargetView *out_view = nullptr;
    SharedFence to_d3d, to_vk;
    uint32_t w = 0, h = 0;
    int hdr = -1;
} L;

template <class T>
void release(T *&p) {
    if (p) p->Release();
    p = nullptr;
}

int give_up(LeiaState s, const char *why) {
    rt_log("stereo: LeiaSR output unavailable: %s", why);
    L.state.store(s, std::memory_order_release);
    return 0;
}

std::wstring env(const wchar_t *name) {
    wchar_t v[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(name, v, MAX_PATH);
    return n && n < MAX_PATH ? std::wstring(v, n) : std::wstring();
}

HMODULE load(const std::wstring &dir, const wchar_t *name) {   // with its folder searched first for what it needs
    return LoadLibraryExW((dir + L"\\" + name).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}

// Where the installers put it: the registry, then the folders of the known brands.
std::wstring find_runtime() {
    std::wstring dirs[5];
    int n = 0;
    if (std::wstring d = env(L"NS2_LEIA_DIR"); !d.empty()) dirs[n++] = d;
    wchar_t v[MAX_PATH];
    DWORD size = sizeof v;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Dimenco\\Simulated Reality", nullptr, RRF_RT_REG_SZ, nullptr, v,
                     &size) == ERROR_SUCCESS)
        dirs[n++] = std::wstring(v) + L"\\bin";
    if (std::wstring pf = env(L"ProgramFiles"); !pf.empty()) {
        dirs[n++] = pf + L"\\Acer\\SpatialLabs\\Platform\\bin";
        dirs[n++] = pf + L"\\Simulated Reality\\Platform\\bin";
    }
    if (std::wstring pf = env(L"ProgramFiles(x86)"); !pf.empty()) dirs[n++] = pf + L"\\Simulated Reality\\Platform\\bin";
    for (int i = 0; i < n; i++)
        if (GetFileAttributesW((dirs[i] + L"\\SimulatedRealityDirectX.dll").c_str()) != INVALID_FILE_ATTRIBUTES)
            return dirs[i];
    return {};
}

bool load_runtime() {
    std::wstring dir = find_runtime();
    if (dir.empty()) return give_up(LEIA_NO_RUNTIME, "the Leia / SpatialLabs runtime is not installed");
    HMODULE core = load(dir, L"SimulatedRealityCore.dll"), disp = load(dir, L"SimulatedRealityDisplays.dll"),
            dx = load(dir, L"SimulatedRealityDirectX.dll");
    if (!core || !disp || !dx) return give_up(LEIA_NO_RUNTIME, "its libraries do not load");
    auto get = [](HMODULE m, auto &f, const char *name) {
        f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(reinterpret_cast<void *>(GetProcAddress(m, name)));
        if (!f) rt_log("stereo: the Leia runtime lacks %s", name);
        return f != nullptr;
    };
    Runtime &r = L.rt;
    if (!get(core, r.context_create, "?create@SRContext@SR@@SAPEAV12@W4NetworkMode@12@@Z") ||
        !get(core, r.context_initialize, "?initialize@SRContext@SR@@QEAAXXZ") ||
        !get(core, r.context_delete, "?deleteSRContext@SRContext@SR@@SAXPEAV12@@Z") ||
        !get(disp, r.lens_create, "?create@SwitchableLensHint@SR@@SAPEAV12@AEAVSRContext@2@@Z") ||
        !get(dx, r.weaver_ctor,
             "??0PredictingDX11Weaver@SR@@QEAA@AEAVSRContext@1@PEAUID3D11Device@@PEAUID3D11DeviceContext@@IIPEAUHWND__@@@Z") ||
        !get(dx, r.weaver_dtor, "??1PredictingDX11Weaver@SR@@QEAA@XZ") ||
        !get(dx, r.weaver_input, "?setInputFrameBuffer@DX11WeaverBase@SR@@QEAAXPEAUID3D11ShaderResourceView@@@Z") ||
        !get(dx, r.weaver_can, "?canWeave@DX11WeaverBase@SR@@QEAA_NII@Z") ||
        !get(dx, r.weaver_weave, "?weave@DX11WeaverBase@SR@@QEAAXII@Z"))
        return give_up(LEIA_NO_RUNTIME, "its version is not known");
    return true;
}

bool make_device(VkCtx *c) {
    auto factory_fn = reinterpret_cast<HRESULT(WINAPI *)(REFIID, void **)>(
        reinterpret_cast<void *>(GetProcAddress(LoadLibraryW(L"dxgi.dll"), "CreateDXGIFactory1")));
    auto create_fn = reinterpret_cast<PFN_D3D11_CREATE_DEVICE>(
        reinterpret_cast<void *>(GetProcAddress(LoadLibraryW(L"d3d11.dll"), "D3D11CreateDevice")));
    if (!factory_fn || !create_fn || !c->has_ext_mem_win32 || !c->has_ext_sem_win32 || !c->device_luid_valid) return false;
    IDXGIFactory4 *factory = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    LUID luid;
    std::memcpy(&luid, c->device_luid, sizeof luid);
    if (SUCCEEDED(factory_fn(__uuidof(IDXGIFactory4), reinterpret_cast<void **>(&factory))))
        factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1), reinterpret_cast<void **>(&adapter));
    ID3D11Device *dev = nullptr;
    ID3D11DeviceContext *dc = nullptr;
    const D3D_FEATURE_LEVEL want = D3D_FEATURE_LEVEL_11_1;
    if (adapter)
        create_fn(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, &want, 1, D3D11_SDK_VERSION,
                  &dev, nullptr, &dc);
    if (dev) dev->QueryInterface(__uuidof(ID3D11Device5), reinterpret_cast<void **>(&L.dev));
    if (dc) dc->QueryInterface(__uuidof(ID3D11DeviceContext4), reinterpret_cast<void **>(&L.dc));
    release(dc);
    release(dev);
    release(adapter);
    release(factory);
    return L.dev && L.dc;
}

bool share_fence(VkCtx *c, SharedFence &f) {
    if (FAILED(L.dev->CreateFence(0, D3D11_FENCE_FLAG_SHARED, __uuidof(ID3D11Fence), reinterpret_cast<void **>(&f.fence))))
        return false;
    HANDLE handle = nullptr;
    if (FAILED(f.fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &handle))) return false;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    ci.pNext = &type;
    auto import = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(
        vkGetDeviceProcAddr(c->device, "vkImportSemaphoreWin32HandleKHR"));
    bool ok = import && vkCreateSemaphore(c->device, &ci, nullptr, &f.sem) == VK_SUCCESS;
    if (ok) {
        VkImportSemaphoreWin32HandleInfoKHR ii{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        ii.semaphore = f.sem;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;   // Direct3D 11.4 fences are the same kind
        ii.handle = handle;
        ok = import(c->device, &ii) == VK_SUCCESS;
    }
    CloseHandle(handle);
    return ok;
}

bool share_image(VkCtx *c, SharedImage &s, UINT bind) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = L.w;
    td.Height = L.h;
    td.MipLevels = td.ArraySize = td.SampleDesc.Count = 1;
    td.Format = L.hdr ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    td.BindFlags = bind;
    td.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;
    if (FAILED(L.dev->CreateTexture2D(&td, nullptr, &s.tex))) return false;
    IDXGIResource1 *res = nullptr;
    HANDLE handle = nullptr;
    if (SUCCEEDED(s.tex->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void **>(&res))))
        res->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &handle);
    release(res);
    if (!handle) return false;

    constexpr auto kType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
    VkExternalMemoryImageCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    ext.handleTypes = kType;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = &ext;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = L.hdr ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {L.w, L.h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto props_fn = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(
        vkGetDeviceProcAddr(c->device, "vkGetMemoryWin32HandlePropertiesKHR"));
    VkMemoryWin32HandlePropertiesKHR props{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
    bool ok = props_fn && vkCreateImage(c->device, &ci, nullptr, &s.img) == VK_SUCCESS &&
              props_fn(c->device, kType, handle, &props) == VK_SUCCESS;
    if (ok) {
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(c->device, s.img, &req);
        uint32_t types = req.memoryTypeBits & props.memoryTypeBits;
        VkMemoryDedicatedAllocateInfo own{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        own.image = s.img;
        VkImportMemoryWin32HandleInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
        imp.pNext = &own;
        imp.handleType = kType;
        imp.handle = handle;
        VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mi.pNext = &imp;
        mi.allocationSize = req.size;
        mi.memoryTypeIndex = types ? (uint32_t)__builtin_ctz(types) : 0;
        ok = types && vkAllocateMemory(c->device, &mi, nullptr, &s.mem) == VK_SUCCESS &&
             vkBindImageMemory(c->device, s.img, s.mem, 0) == VK_SUCCESS;
    }
    CloseHandle(handle);
    return ok;
}

void free_images(VkCtx *c) {
    release(L.in_view);
    release(L.out_view);
    for (SharedImage *s : {&L.in, &L.out}) {
        if (s->img) vkDestroyImage(c->device, s->img, nullptr);
        if (s->mem) vkFreeMemory(c->device, s->mem, nullptr);
        release(s->tex);
        *s = {};
    }
    L.w = L.h = 0;
}

bool make_images(VkCtx *c, uint32_t w, uint32_t h, int hdr) {
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    if (L.dc) L.dc->ClearState(), L.dc->Flush();
    free_images(c);
    L.w = w, L.h = h, L.hdr = hdr;
    return share_image(c, L.in, D3D11_BIND_SHADER_RESOURCE) &&
           share_image(c, L.out, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE) &&
           SUCCEEDED(L.dev->CreateShaderResourceView(L.in.tex, nullptr, &L.in_view)) &&
           SUCCEEDED(L.dev->CreateRenderTargetView(L.out.tex, nullptr, &L.out_view));
}

// SwitchableLensHint: after the destructor, two getters and start/stop come enable and disable.
void set_lens(bool on) {
    if (!L.lens || L.lens_on == on) return;
    L.lens_on = on;
    guarded([&] { reinterpret_cast<void (*)(void *)>((*reinterpret_cast<void ***>(L.lens))[on ? 5 : 6])(L.lens); });
}

void drop_weaver() {
    if (!L.weaver_made) return;
    L.weaver_made = false;
    guarded([] { L.rt.weaver_dtor(L.weaver); });
}

bool make_weaver(HWND hwnd) {
    drop_weaver();
    std::memset(L.weaver, 0, sizeof L.weaver);
    if (!guarded([&] { L.rt.weaver_ctor(L.weaver, L.ctx, L.dev, L.dc, L.w, L.h, hwnd); })) return false;
    L.weaver_made = true;
    L.hwnd = hwnd;
    return guarded([] { L.rt.weaver_input(L.weaver, L.in_view); });
}

bool start(VkCtx *c) {
    L.test = _wtoi(env(L"NS2_LEIA_TEST").c_str());
    if (!load_runtime()) return false;
    if (!make_device(c) || !share_fence(c, L.to_d3d) || !share_fence(c, L.to_vk))
        return give_up(LEIA_NO_INTEROP, "no Direct3D 11.4 device on this graphics card shares its pictures with Vulkan");
    // 5 connects once and throws when the service is not there. The runtime's mode 0 connects to nothing: it succeeds,
    // but no display is ever found. Its other client modes wait for the service
    if (!guarded([] { L.ctx = L.rt.context_create(5); }) || !L.ctx)
        return give_up(LEIA_NO_SERVICE, "its service (SR Service) does not answer");
    guarded([] { L.lens = L.rt.lens_create(L.ctx); });
    if (!L.lens && !L.test) {
        guarded([] { L.rt.context_delete(L.ctx); });
        L.ctx = nullptr;
        return give_up(LEIA_NO_DISPLAY, "no LeiaSR display is connected");
    }
    return true;
}

void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, uint32_t src, uint32_t dst) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = src;
    b.dstQueueFamilyIndex = dst;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1;
    d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &d);
}

void blit(VkCommandBuffer cb, VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout,
          uint32_t src_w) {
    VkImageBlit r{};   // not a copy: the two may order their channels differently
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.srcOffsets[1] = {(int32_t)src_w, (int32_t)L.h, 1};
    r.dstOffsets[1] = {(int32_t)L.w, (int32_t)L.h, 1};
    vkCmdBlitImage(cb, src, src_layout, dst, dst_layout, 1, &r, src_w == L.w ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
}

}  // namespace

extern "C" {

LeiaState leia_state(void) { return (LeiaState)L.state.load(std::memory_order_acquire); }

int leia_flat(void) { return leia_state() == LEIA_READY && L.flat > 0; }

int leia_begin(VkCtx *c, void *hwnd, uint32_t w, uint32_t h, int hdr) {
    if (leia_state() > LEIA_READY || !hwnd || !w || !h) return 0;
    const bool first = leia_state() == LEIA_IDLE;
    if (first && !start(c)) return 0;
    hdr = hdr != 0;
    if (L.w != w || L.h != h || L.hdr != hdr) {
        drop_weaver();
        if (!make_images(c, w, h, hdr)) return give_up(LEIA_NO_INTEROP, "Direct3D 11 and Vulkan cannot share a picture");
    }
    if ((!L.weaver_made || L.hwnd != hwnd) && !make_weaver((HWND)hwnd))
        return give_up(LEIA_NO_DISPLAY, "its weaver does not start");
    if (first) {   // after the weaver, which adds its eye tracking to the context
        if (!guarded([] { L.rt.context_initialize(L.ctx); })) return give_up(LEIA_NO_SERVICE, "its service does not start");
        rt_log("stereo: LeiaSR output ready (%ux%u%s)", w, h, hdr ? ", HDR" : "");
        L.state.store(LEIA_READY, std::memory_order_release);
    }
    set_lens(true);
    return 1;
}

void leia_end(void) {
    if (leia_state() > LEIA_READY) L.state.store(LEIA_IDLE, std::memory_order_release);   // asked for again: try again
    set_lens(false);
    drop_weaver();
    L.flat = -1;
}

void leia_release(VkCtx *c) {
    leia_end();
    if (L.ctx) guarded([] { L.rt.context_delete(L.ctx); });   // with its lens object
    L.ctx = L.lens = nullptr;
    if (L.dc) L.dc->ClearState(), L.dc->Flush();
    free_images(c);
    for (SharedFence *f : {&L.to_d3d, &L.to_vk}) {
        if (f->sem) vkDestroySemaphore(c->device, f->sem, nullptr);
        release(f->fence);
        *f = {};
    }
    release(L.dc);
    release(L.dev);
    L.state.store(LEIA_IDLE, std::memory_order_release);
}

// Between the two interfaces the pictures stay in GENERAL and belong to the external queue family.
void leia_record_in(VkCommandBuffer cb, VkImage img, VkSemaphore *sem, uint64_t *signal) {
    const uint32_t own = vk_ctx()->gfx_family;
    barrier(cb, L.in.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
    blit(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, L.in.img, VK_IMAGE_LAYOUT_GENERAL, L.w);
    barrier(cb, L.in.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, own, VK_QUEUE_FAMILY_EXTERNAL);
    *sem = L.to_d3d.sem;
    *signal = ++L.to_d3d.value;
}

void leia_weave(VkSemaphore *sem_out, uint64_t *wait) {
    L.dc->Wait(L.to_d3d.fence, L.to_d3d.value);
    const D3D11_VIEWPORT vp = {0, 0, (float)L.w, (float)L.h, 0, 1};
    L.dc->OMSetRenderTargets(1, &L.out_view, nullptr);
    L.dc->RSSetViewports(1, &vp);
    bool can = false;
    const bool ok = guarded([&] {
        can = L.rt.weaver_can(L.weaver, L.w, L.h) || L.test == 2;
        if (can) L.rt.weaver_weave(L.weaver, L.w, L.h);
    });
    static bool said;
    if (!ok && !said) said = true, rt_log("stereo: the LeiaSR weaver reports an error");
    const int flat = !ok || !can;
    if (flat != L.flat)
        rt_log("stereo: LeiaSR %s", flat ? "flat picture: the window is covered or not on the 3D display" : "weaving");
    L.flat = flat;
    ID3D11ShaderResourceView *none = nullptr;
    L.dc->PSSetShaderResources(0, 1, &none);
    L.dc->OMSetRenderTargets(0, nullptr, nullptr);
    L.dc->Signal(L.to_vk.fence, ++L.to_vk.value);   // also after an error: the next command buffer waits for it
    L.dc->Flush();
    *sem_out = L.to_vk.sem;
    *wait = L.to_vk.value;
}

void leia_record_out(VkCommandBuffer cb, VkImage img) {
    const uint32_t own = vk_ctx()->gfx_family;
    const bool flat = L.flat > 0;
    const VkImage from = flat ? L.in.img : L.out.img;   // flat: the left eye's half over the whole window
    barrier(cb, from, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_EXTERNAL, own);
    blit(cb, from, VK_IMAGE_LAYOUT_GENERAL, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, flat ? L.w / 2 : L.w);
    barrier(cb, from, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, own, VK_QUEUE_FAMILY_EXTERNAL);
}

}  // extern "C"

#else   // the display makers' runtime exists for Windows only
#include "stereo_leia.h"
LeiaState leia_state(void) { return LEIA_NO_RUNTIME; }
int leia_flat(void) { return 0; }
int leia_begin(VkCtx *, void *, uint32_t, uint32_t, int) { return 0; }
void leia_end(void) {}
void leia_release(VkCtx *) {}
void leia_record_in(VkCommandBuffer, VkImage, VkSemaphore *, uint64_t *) {}
void leia_weave(VkSemaphore *, uint64_t *) {}
void leia_record_out(VkCommandBuffer, VkImage) {}
#endif
