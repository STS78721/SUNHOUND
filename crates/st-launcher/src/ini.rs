use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

const INI_SECTIONS: &[(&str, &[&str])] = &[
    ("paths", &["exefs", "romfs"]),
    ("graphics", &["resolution", "render_scale", "shadow_scale", "aniso", "fov"]),
    (
        "display",
        &[
            "fullscreen",
            "window_size",
            "output_res",
            "aspect",
            "hud_position",
            "gpu_name",
            "vk_present",
            "upscaler",
            "upscaler_preset",
            "dlss_preset",
            "dlss_model",
            "hdr",
            "hdr_peak",
            "hdr_paper_white",
            "hdr_ui_brightness",
            "dlss5",
            "stereo",
            "stereo_depth",
            "stereo_convergence",
            "stereo_ui_depth",
            "stereo_swap",
            "fsr4_model",
            "sharpness",
            "smaa",
            "frame_gen",
            "fg_mode",
            "fg_mult",
            "reflex",
            "antilag2",
            "xell",
            "framewarp",
            "framewarp_mode",
            "low_latency",
            "perf_overlay",
            "color_preset",
        ],
    ),
    ("frame rate", &["fps_limit"]),
    ("input", &["pad_layout", "stick_deadzone", "lstick_sens", "rstick_sens"]),
    ("audio", &["volume", "audio_channels"]),
    ("language", &["lang", "menu_theme"]),
    ("performance", &["replay_async", "pipe_skip", "pipe_prebuild"]),
];

fn section_for_key(key_lower: &str) -> Option<&'static str> {
    INI_SECTIONS
        .iter()
        .find(|(_, keys)| keys.contains(&key_lower))
        .map(|(sec, _)| *sec)
}

pub fn read_ini_settings(path: &Path) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return values;
    };
    let text = raw.trim_start_matches('\u{feff}');
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with(';') || s.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = s.split_once('=') {
            let clean_v = v
                .split('#')
                .next()
                .unwrap_or("")
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            values.insert(k.trim().to_ascii_lowercase(), clean_v.to_owned());
        }
    }
    values
}

pub fn save_ini_settings(path: &Path, updates: &BTreeMap<String, String>) -> Result<()> {
    let mut lines: Vec<String> = if path.is_file() {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        raw.trim_start_matches('\u{feff}')
            .lines()
            .map(|l| format!("{l}\n"))
            .collect()
    } else {
        Vec::new()
    };

    for (key, raw_value) in updates {
        let k_low = key.trim().to_ascii_lowercase();
        let value = raw_value.trim();

        // Remove key when empty or "auto" for language/gpu_name so clean host auto-detection runs.
        let should_remove = value.is_empty() || (k_low == "lang" && value.eq_ignore_ascii_case("auto"));
        if should_remove {
            lines.retain(|line| {
                let s = line.trim();
                if s.starts_with('#') || s.starts_with(';') || s.starts_with('[') {
                    return true;
                }
                if let Some((k, _)) = s.split_once('=') {
                    return !k.trim().eq_ignore_ascii_case(&k_low);
                }
                true
            });
            continue;
        }

        let sec = section_for_key(&k_low);
        let mut replaced = false;

        if let Some(target_sec) = sec {
            let mut active = String::new();
            for line in &mut lines {
                let s = line.trim();
                if s.starts_with('[') && s.ends_with(']') {
                    active = s[1..s.len() - 1].trim().to_ascii_lowercase();
                    continue;
                }
                if active != target_sec || s.starts_with('#') || s.starts_with(';') {
                    continue;
                }
                if let Some((k, _)) = s.split_once('=')
                    && k.trim().eq_ignore_ascii_case(&k_low)
                {
                    *line = format!("{k_low} = {value}\n");
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                let sec_header = format!("[{target_sec}]");
                if let Some(sec_idx) = lines
                    .iter()
                    .position(|l| l.trim().eq_ignore_ascii_case(&sec_header))
                {
                    lines.insert(sec_idx + 1, format!("{k_low} = {value}\n"));
                } else {
                    if let Some(last) = lines.last()
                        && !last.trim().is_empty()
                    {
                        lines.push("\n".to_owned());
                    }
                    lines.push(format!("[{target_sec}]\n"));
                    lines.push(format!("{k_low} = {value}\n"));
                }
            }
        } else {
            for line in &mut lines {
                let s = line.trim();
                if s.starts_with('#') || s.starts_with(';') || s.starts_with('[') {
                    continue;
                }
                if let Some((k, _)) = s.split_once('=')
                    && k.trim().eq_ignore_ascii_case(&k_low)
                {
                    *line = format!("{k_low} = {value}\n");
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                lines.push(format!("{k_low} = {value}\n"));
            }
        }
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.tmp");
    let content: String = lines.concat();
    fs::write(&tmp, content.as_bytes())
        .with_context(|| format!("failed to write temp ini {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("failed to replace ini {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn ini_roundtrip_and_auto_removal() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("st_launcher_test_{stamp}.ini"));

        let mut updates = BTreeMap::new();
        updates.insert("lang".to_owned(), "ja".to_owned());
        updates.insert("gpu_name".to_owned(), "Test Vulkan GPU".to_owned());
        updates.insert("fullscreen".to_owned(), "1".to_owned());
        updates.insert("vk_present".to_owned(), "fifo".to_owned());
        updates.insert("resolution".to_owned(), "1440".to_owned());
        save_ini_settings(&path, &updates).unwrap();

        let read = read_ini_settings(&path);
        assert_eq!(read.get("lang").map(String::as_str), Some("ja"));
        assert_eq!(read.get("gpu_name").map(String::as_str), Some("Test Vulkan GPU"));
        assert_eq!(read.get("fullscreen").map(String::as_str), Some("1"));
        assert_eq!(read.get("vk_present").map(String::as_str), Some("fifo"));
        assert_eq!(read.get("resolution").map(String::as_str), Some("1440"));

        // Resetting lang to auto and gpu_name to "" removes those keys cleanly.
        let mut reset = BTreeMap::new();
        reset.insert("lang".to_owned(), "auto".to_owned());
        reset.insert("gpu_name".to_owned(), String::new());
        save_ini_settings(&path, &reset).unwrap();

        let read2 = read_ini_settings(&path);
        assert!(!read2.contains_key("lang"));
        assert!(!read2.contains_key("gpu_name"));
        assert_eq!(read2.get("fullscreen").map(String::as_str), Some("1"));

        let _ = fs::remove_file(&path);
    }
}
