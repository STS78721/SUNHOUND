use std::ffi::{CStr, c_char, c_void};
use std::io::Read;
use std::process::{Command, Stdio};
use std::ptr;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanAdapter {
    pub name: String,
    pub device_type: u32,
    pub vendor_id: u32,
    pub api_version: u32,
}

impl VulkanAdapter {
    pub fn type_tag(&self) -> &'static str {
        match self.device_type {
            2 => "Discrete",
            1 => "Integrated",
            3 => "Virtual",
            4 => "CPU",
            _ => "GPU",
        }
    }

    pub fn rank(&self) -> u8 {
        match self.device_type {
            2 => 0, // VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
            1 => 1, // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
            3 => 2, // VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU
            0 => 3, // VK_PHYSICAL_DEVICE_TYPE_OTHER
            4 => 4, // VK_PHYSICAL_DEVICE_TYPE_CPU
            _ => 5,
        }
    }

    pub fn display_label(&self) -> String {
        format!("{} ({})", self.name, self.type_tag())
    }
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

// VkPhysicalDeviceProperties is 824 bytes on 64-bit platforms; reading into a large zeroed buffer
// avoids any struct tail mismatch while safely reading the fixed header fields at exact offsets:
//   0x00: apiVersion (u32)
//   0x04: driverVersion (u32)
//   0x08: vendorID (u32)
//   0x0C: deviceID (u32)
//   0x10: deviceType (u32)
//   0x14: deviceName ([c_char; 256])
#[repr(C, align(8))]
struct VkPhysicalDevicePropertiesBuf {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    _tail: [u8; 1024],
}

type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;

type PfnVkCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> i32;
type PfnVkDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
type PfnVkEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> i32;
type PfnVkGetPhysicalDeviceProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDevicePropertiesBuf);

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_SUCCESS: i32 = 0;

/// Dynamically loads Vulkan (`vulkan-1.dll` / `libvulkan.so.1`) in-process and enumerates physical GPUs.
/// Never unloads the Vulkan loader library (avoiding `FreeLibrary` clashes with implicit layers or OpenGL ICDs).
pub fn enumerate_vulkan_adapters_in_process() -> Vec<VulkanAdapter> {
    let candidates: &[&str] = if cfg!(windows) {
        &["vulkan-1.dll"]
    } else if cfg!(target_os = "macos") {
        &["libvulkan.1.dylib", "libMoltenVK.dylib"]
    } else {
        &["libvulkan.so.1", "libvulkan.so"]
    };

    let lib = candidates
        .iter()
        .find_map(|name| unsafe { libloading::Library::new(name).ok() });
    let Some(lib) = lib else {
        return Vec::new();
    };

    unsafe {
        let Ok(vk_create_instance) = lib.get::<PfnVkCreateInstance>(b"vkCreateInstance\0") else {
            return Vec::new();
        };
        let Ok(vk_destroy_instance) = lib.get::<PfnVkDestroyInstance>(b"vkDestroyInstance\0") else {
            return Vec::new();
        };
        let Ok(vk_enum_devices) =
            lib.get::<PfnVkEnumeratePhysicalDevices>(b"vkEnumeratePhysicalDevices\0")
        else {
            return Vec::new();
        };
        let Ok(vk_get_props) =
            lib.get::<PfnVkGetPhysicalDeviceProperties>(b"vkGetPhysicalDeviceProperties\0")
        else {
            return Vec::new();
        };

        let app_name = b"SteelTempleLauncher\0";
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr().cast(),
            application_version: 1,
            p_engine_name: app_name.as_ptr().cast(),
            engine_version: 1,
            api_version: (1u32 << 22) | (1u32 << 12), // Vulkan 1.1
        };

        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };

        let mut instance: VkInstance = ptr::null_mut();
        if vk_create_instance(&create_info, ptr::null(), &mut instance) != VK_SUCCESS
            || instance.is_null()
        {
            return Vec::new();
        }

        let mut count: u32 = 0;
        let mut adapters = Vec::new();
        if vk_enum_devices(instance, &mut count, ptr::null_mut()) == VK_SUCCESS && count > 0 {
            let mut handles = vec![ptr::null_mut(); count as usize];
            if vk_enum_devices(instance, &mut count, handles.as_mut_ptr()) == VK_SUCCESS {
                handles.truncate(count as usize);
                for dev in handles {
                    if dev.is_null() {
                        continue;
                    }
                    let mut props = std::mem::zeroed::<VkPhysicalDevicePropertiesBuf>();
                    vk_get_props(dev, &mut props);
                    props.device_name[255] = 0;
                    let name = CStr::from_ptr(props.device_name.as_ptr())
                        .to_string_lossy()
                        .trim()
                        .to_owned();
                    if !name.is_empty() && !adapters.iter().any(|a: &VulkanAdapter| a.name == name) {
                        adapters.push(VulkanAdapter {
                            name,
                            device_type: props.device_type,
                            vendor_id: props.vendor_id,
                            api_version: props.api_version,
                        });
                    }
                }
            }
        }

        vk_destroy_instance(instance, ptr::null());
        // Intentionally leak the Vulkan loader handle: calling FreeLibrary("vulkan-1.dll") while
        // implicit layers (RTSS, Overwolf, OBS, Nahimic) or shared OpenGL ICDs are present causes
        // 0xC0000005 access violations on Windows.
        std::mem::forget(lib);
        adapters.sort_by_key(|a| (a.rank(), a.name.clone()));
        adapters
    }
}

/// Enumerates Vulkan adapters in an isolated short-lived child process (`current_exe --probe-gpus`)
/// so `vulkan-1.dll` is never loaded into the OpenGL (`eframe`/`glow`) GUI process and a faulty
/// third-party Vulkan implicit layer cannot crash the launcher at startup.
pub fn enumerate_vulkan_adapters() -> Vec<VulkanAdapter> {
    let Ok(exe) = std::env::current_exe() else {
        return Vec::new();
    };
    let mut cmd = Command::new(exe);
    cmd.arg("--probe-gpus")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let Ok(mut child) = cmd.spawn() else {
        return Vec::new();
    };
    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Vec::new();
                }
                let mut out = String::new();
                if let Some(mut stdout) = child.stdout.take() {
                    let _ = stdout.read_to_string(&mut out);
                }
                return serde_json::from_str::<Vec<VulkanAdapter>>(out.trim()).unwrap_or_default();
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Vec::new();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Vec::new();
            }
        }
    }
}
