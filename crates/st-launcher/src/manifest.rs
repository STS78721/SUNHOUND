use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use egui::Color32;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TitleManifest {
    pub id: String,
    pub short_name: String,
    pub display_name: String,
    pub subtitle: String,
    pub port_version: String,
    #[serde(default)]
    pub display_version: String,
    pub exe_name: String,
    pub ini_name: String,
    #[serde(default)]
    pub env_prefix: String,
    pub title_id: String,
    pub repo_url: String,
    pub expected_json: String,
    #[serde(default)]
    pub alt_expected_jsons: Vec<String>,
    pub patches_file: String,
    pub runtime_lib: String,
    pub modules: Vec<String>,
    #[serde(default)]
    pub nro_prefix: String,
    pub supported_languages: Vec<LanguageEntry>,
    pub theme: ThemeConfig,
    #[serde(default)]
    pub features: FeatureFlags,
    #[serde(default)]
    pub shaders: ShaderPrewarmConfig,
    #[serde(default)]
    pub defaults: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LanguageEntry {
    pub code: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThemeConfig {
    pub accent_hex: String,
    pub accent_secondary_hex: String,
    pub bg_hex: String,
    #[serde(default = "default_panel_hex")]
    pub panel_hex: String,
    #[serde(default = "default_anim_style")]
    pub animation_style: String,
    #[serde(default)]
    pub icon_rel: String,
    #[serde(default)]
    pub banner_rel: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureFlags {
    #[serde(default)]
    pub smaa: bool,
    #[serde(default)]
    pub frame_gen: bool,
    #[serde(default)]
    pub dlss: bool,
    #[serde(default)]
    pub fsr4: bool,
    #[serde(default)]
    pub nis_mako: bool,
    #[serde(default)]
    pub xess: bool,
    #[serde(default)]
    pub upscaler_preset: bool,
    #[serde(default)]
    pub dlss_preset: bool,
    #[serde(default)]
    pub dlss_model: bool,
    /// 6K and 8K internal resolutions
    #[serde(default)]
    pub hires: bool,
    /// HUD position (16:9 area vs screen edges on non-16:9 shapes)
    #[serde(default)]
    pub hud_position: bool,
    #[serde(default)]
    pub hdr: bool,
    #[serde(default)]
    pub dlss5: bool,
    #[serde(default)]
    pub stereo: bool,
    #[serde(default)]
    pub shadow_scale: bool,
    #[serde(default)]
    pub fg_mult: bool,
    #[serde(default)]
    pub reflex: bool,
    #[serde(default)]
    pub antilag2: bool,
    #[serde(default)]
    pub xell: bool,
    #[serde(default)]
    pub framewarp: bool,
    #[serde(default)]
    pub fov: bool,
    #[serde(default)]
    pub render_scale: bool,
    #[serde(default = "default_fps_options")]
    pub fps_options: Vec<String>,
    #[serde(default)]
    pub menu_themes: Vec<LanguageEntry>,
}

impl Default for FeatureFlags {
    fn default() -> Self {
        Self {
            smaa: false,
            frame_gen: false,
            dlss: false,
            fsr4: false,
            nis_mako: false,
            xess: false,
            upscaler_preset: false,
            dlss_preset: false,
            dlss_model: false,
            hires: false,
            hud_position: false,
            hdr: false,
            dlss5: false,
            stereo: false,
            shadow_scale: false,
            fg_mult: false,
            reflex: false,
            antilag2: false,
            xell: false,
            framewarp: false,
            fov: false,
            render_scale: false,
            fps_options: default_fps_options(),
            menu_themes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderPrewarmConfig {
    #[serde(default)]
    pub separate_samplers: bool,
    #[serde(default)]
    pub no_iostore: bool,
    #[serde(default = "default_shader_batch_size")]
    pub batch_size: usize,
    #[serde(default)]
    pub max_code_bytes: Option<usize>,
    #[serde(default = "default_shader_idle_timeout")]
    pub idle_timeout_secs: u64,
    #[serde(default = "default_shader_batch_timeout")]
    pub batch_timeout_secs: u64,
    #[serde(default = "default_true")]
    pub skip_stalled_batches: bool,
    #[serde(default)]
    pub warm_route: Option<String>,
    #[serde(default = "default_warm_route_secs")]
    pub warm_route_secs: u64,
}

impl Default for ShaderPrewarmConfig {
    fn default() -> Self {
        Self {
            separate_samplers: false,
            no_iostore: false,
            batch_size: default_shader_batch_size(),
            max_code_bytes: None,
            idle_timeout_secs: default_shader_idle_timeout(),
            batch_timeout_secs: default_shader_batch_timeout(),
            skip_stalled_batches: true,
            warm_route: None,
            warm_route_secs: default_warm_route_secs(),
        }
    }
}

fn default_warm_route_secs() -> u64 {
    24
}

fn default_shader_batch_size() -> usize {
    500
}

fn default_shader_idle_timeout() -> u64 {
    45
}

fn default_shader_batch_timeout() -> u64 {
    180
}

fn default_true() -> bool {
    true
}

fn default_panel_hex() -> String {
    "#141C28".to_owned()
}

fn default_anim_style() -> String {
    "steeltemple".to_owned()
}

fn default_fps_options() -> Vec<String> {
    vec!["30".to_owned(), "60".to_owned()]
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExpectedManifest {
    #[serde(default)]
    pub title_id: Option<String>,
    #[serde(default)]
    pub display_version: Option<String>,
    #[serde(default)]
    pub linked_modules: Vec<String>,
    pub exefs_sha256: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub bg_deep: Color32,
    pub bg: Color32,
    pub panel: Color32,
    pub raised: Color32,
    pub line: Color32,
    pub line_bright: Color32,
    pub accent: Color32,
    pub accent_secondary: Color32,
    pub text: Color32,
    pub text_soft: Color32,
    pub text_dim: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub bad: Color32,
}

impl TitleManifest {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read title manifest {}", path.display()))?;
        let manifest: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse title manifest {}", path.display()))?;
        manifest.validate_basic()?;
        Ok(manifest)
    }

    pub fn validate_basic(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            bail!("manifest field `id` must not be empty");
        }
        if self.short_name.trim().is_empty() {
            bail!("manifest field `short_name` must not be empty");
        }
        if self.display_name.trim().is_empty() {
            bail!("manifest field `display_name` must not be empty");
        }
        if self.exe_name.trim().is_empty() || self.ini_name.trim().is_empty() {
            bail!("manifest `exe_name` and `ini_name` must not be empty");
        }
        if self.modules.is_empty() {
            bail!("manifest `modules` must list at least one static NSO module");
        }
        if self.supported_languages.is_empty() {
            bail!("manifest `supported_languages` must not be empty");
        }
        if self.supported_languages[0].code != "auto" {
            bail!(
                "manifest `supported_languages[0]` must be `auto` (clean default), found `{}`",
                self.supported_languages[0].code
            );
        }
        let mut seen_lang = BTreeSet::new();
        for lang in &self.supported_languages {
            if lang.code.trim().is_empty() || lang.label.trim().is_empty() {
                bail!("language entry has empty code or label");
            }
            if !seen_lang.insert(lang.code.as_str()) {
                bail!("duplicate supported_languages entry `{}`", lang.code);
            }
        }
        let default_lang = self
            .defaults
            .get("lang")
            .map(String::as_str)
            .unwrap_or("auto");
        if default_lang != "auto" {
            bail!(
                "clean default profile requires defaults.lang = \"auto\", found `{default_lang}`"
            );
        }
        let default_gpu = self
            .defaults
            .get("gpu_name")
            .map(String::as_str)
            .unwrap_or("");
        if !default_gpu.is_empty() {
            bail!(
                "clean default profile requires empty defaults.gpu_name, found `{default_gpu}`"
            );
        }
        // Validate theme colors parse cleanly
        parse_hex_color(&self.theme.accent_hex)?;
        parse_hex_color(&self.theme.accent_secondary_hex)?;
        parse_hex_color(&self.theme.bg_hex)?;
        parse_hex_color(&self.theme.panel_hex)?;
        Ok(())
    }

    pub fn platform_exe_name(&self) -> String {
        if cfg!(windows) {
            self.exe_name.clone()
        } else {
            self.exe_name
                .strip_suffix(".exe")
                .unwrap_or(&self.exe_name)
                .to_owned()
        }
    }

    pub fn env_prefix_resolved(&self) -> String {
        if !self.env_prefix.trim().is_empty() {
            self.env_prefix.clone()
        } else {
            self.short_name.to_uppercase()
        }
    }

    pub fn clean_defaults(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        map.insert("lang".to_owned(), "auto".to_owned());
        map.insert("gpu_name".to_owned(), String::new());
        map.insert("resolution".to_owned(), "original".to_owned());
        map.insert("render_scale".to_owned(), "game".to_owned());
        map.insert("output_res".to_owned(), "1920x1080".to_owned());
        map.insert("window_size".to_owned(), "1920x1080".to_owned());
        map.insert("aspect".to_owned(), "fit".to_owned());
        map.insert("hud_position".to_owned(), "16:9".to_owned());
        map.insert("fullscreen".to_owned(), "0".to_owned());
        map.insert("upscaler".to_owned(), "fsr".to_owned());
        map.insert("sharpness".to_owned(), "80".to_owned());
        map.insert("fg_mode".to_owned(), "off".to_owned());
        map.insert("fg_mult".to_owned(), "2x".to_owned());
        map.insert("xell".to_owned(), "off".to_owned());
        map.insert("vk_present".to_owned(), "fifo".to_owned());
        map.insert("fps_limit".to_owned(), "60".to_owned());
        map.insert("aniso".to_owned(), "16".to_owned());
        map.insert("perf_overlay".to_owned(), "off".to_owned());
        map.insert("color_preset".to_owned(), "default".to_owned());
        map.insert("pad_layout".to_owned(), "auto".to_owned());
        map.insert("stick_deadzone".to_owned(), "8".to_owned());
        map.insert("volume".to_owned(), "100".to_owned());
        map.insert("audio_channels".to_owned(), "stereo".to_owned());
        map.insert("pipe_skip".to_owned(), "fullscreen".to_owned());
        map.insert("pipe_prebuild".to_owned(), "1".to_owned());
        for (k, v) in &self.defaults {
            map.insert(k.to_ascii_lowercase(), v.clone());
        }
        map
    }

    pub fn palette(&self) -> Palette {
        let bg = parse_hex_color(&self.theme.bg_hex).unwrap_or(Color32::from_rgb(12, 22, 34));
        let panel =
            parse_hex_color(&self.theme.panel_hex).unwrap_or_else(|_| blend(bg, Color32::WHITE, 0.08));
        let accent =
            parse_hex_color(&self.theme.accent_hex).unwrap_or(Color32::from_rgb(0, 229, 160));
        let accent_secondary = parse_hex_color(&self.theme.accent_secondary_hex)
            .unwrap_or(Color32::from_rgb(255, 210, 80));

        Palette {
            bg_deep: scale_rgb(bg, 0.62),
            bg,
            panel,
            raised: blend(panel, Color32::WHITE, 0.09),
            line: blend(panel, accent, 0.24),
            line_bright: blend(panel, accent, 0.45),
            accent,
            accent_secondary,
            text: Color32::from_rgb(245, 249, 252),
            text_soft: blend(Color32::from_rgb(218, 232, 240), accent, 0.08),
            text_dim: Color32::from_rgb(148, 172, 184),
            ok: Color32::from_rgb(76, 224, 138),
            warn: Color32::from_rgb(255, 196, 78),
            bad: Color32::from_rgb(246, 114, 102),
        }
    }

    pub fn verify_expected_parity(&self, expected_path: &Path) -> Result<ExpectedManifest> {
        let raw = fs::read_to_string(expected_path)
            .with_context(|| format!("failed to read expected manifest {}", expected_path.display()))?;
        let exp: ExpectedManifest = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse expected manifest {}", expected_path.display()))?;

        let all_exefs_modules: BTreeSet<String> = exp
            .exefs_sha256
            .keys()
            .filter(|k| *k != "rtld" && *k != "main.npdm")
            .cloned()
            .collect();
        let expected_modules: BTreeSet<String> = if !exp.linked_modules.is_empty() {
            let declared: BTreeSet<String> = exp.linked_modules.iter().cloned().collect();
            let unknown: Vec<_> = declared.difference(&all_exefs_modules).cloned().collect();
            if !unknown.is_empty() {
                bail!(
                    "expected manifest `{}` lists linked_modules not present in exefs_sha256: {unknown:?}",
                    expected_path.display()
                );
            }
            declared
        } else {
            all_exefs_modules
        };
        let manifest_modules: BTreeSet<String> = self.modules.iter().cloned().collect();

        if expected_modules != manifest_modules {
            let missing: Vec<_> = expected_modules
                .difference(&manifest_modules)
                .cloned()
                .collect();
            let extra: Vec<_> = manifest_modules
                .difference(&expected_modules)
                .cloned()
                .collect();
            bail!(
                "module parity mismatch between title manifest `{}` and `{}`: missing={missing:?}, extra={extra:?}",
                self.id,
                expected_path.display()
            );
        }

        if let Some(tid) = exp.title_id.as_deref()
            && !tid.eq_ignore_ascii_case(&self.title_id)
        {
            bail!(
                "title_id mismatch: manifest has `{}`, expected json has `{tid}`",
                self.title_id
            );
        }

        Ok(exp)
    }

    pub fn resolve_asset_path(&self, rel: &str, roots: &[PathBuf]) -> Option<PathBuf> {
        if rel.trim().is_empty() {
            return None;
        }
        let rel_path = Path::new(rel);
        if rel_path.is_absolute() && rel_path.is_file() {
            return Some(rel_path.to_path_buf());
        }
        for root in roots {
            let cand = root.join(rel_path);
            if cand.is_file() {
                return Some(cand);
            }
            if let Some(fname) = rel_path.file_name() {
                for sub in ["assets", "launcher/assets", "runtime", "bin"] {
                    let alt = root.join(sub).join(fname);
                    if alt.is_file() {
                        return Some(alt);
                    }
                }
            }
        }
        None
    }

    pub fn language_label<'a>(&'a self, code: &str) -> &'a str {
        let target = if code.trim().is_empty() { "auto" } else { code };
        self.supported_languages
            .iter()
            .find(|l| l.code.eq_ignore_ascii_case(target))
            .map(|l| l.label.as_str())
            .unwrap_or("Auto (System)")
    }
}

pub fn parse_hex_color(hex: &str) -> Result<Color32> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() != 6 {
        bail!("expected 6-digit hex color, got `{hex}`");
    }
    let r = u8::from_str_radix(&s[0..2], 16).with_context(|| format!("invalid red in `{hex}`"))?;
    let g =
        u8::from_str_radix(&s[2..4], 16).with_context(|| format!("invalid green in `{hex}`"))?;
    let b =
        u8::from_str_radix(&s[4..6], 16).with_context(|| format!("invalid blue in `{hex}`"))?;
    Ok(Color32::from_rgb(r, g, b))
}

pub fn blend(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| -> u8 { ((x as f32) * (1.0 - t) + (y as f32) * t).round() as u8 };
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

pub fn scale_rgb(c: Color32, f: f32) -> Color32 {
    let f = f.clamp(0.0, 2.0);
    let s = |v: u8| -> u8 { ((v as f32) * f).clamp(0.0, 255.0).round() as u8 };
    Color32::from_rgb(s(c.r()), s(c.g()), s(c.b()))
}

pub fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hex_and_validates_manifests() {
        assert_eq!(parse_hex_color("#60E244").unwrap(), Color32::from_rgb(0x60, 0xE2, 0x44));
        assert!(parse_hex_color("#123").is_err());

        let titles_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("titles");
        let yatmb = TitleManifest::from_file(&titles_dir.join("yatmb.json")).unwrap();
        assert_eq!(yatmb.modules, vec!["main", "subsdk0", "subsdk1", "subsdk2", "sdk"]);
        assert!(yatmb.supported_languages.iter().all(|l| l.code != "ru"));
        assert!(yatmb.supported_languages.iter().any(|l| l.code == "pt-BR"));

        let sunhound_path = titles_dir.join("sunhound.json");
        if sunhound_path.is_file() {
            let sunhound = TitleManifest::from_file(&sunhound_path).unwrap();
            assert_eq!(
                sunhound.modules,
                vec!["main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "sdk"]
            );
            assert!(sunhound.supported_languages.iter().any(|l| l.code == "ru"));
            assert!(sunhound.supported_languages.iter().any(|l| l.code == "pt"));
        }

        let totkns2_path = titles_dir.join("totkns2.json");
        if totkns2_path.is_file() {
            let totkns2 = TitleManifest::from_file(&totkns2_path).unwrap();
            assert_eq!(totkns2.title_id, "0400F2C0115B6001");
            assert_eq!(totkns2.modules, vec!["main", "subsdk0", "sdk"]);
            assert_eq!(totkns2.supported_languages.len(), 16);
            assert!(totkns2.supported_languages.iter().any(|l| l.code == "ru"));
            assert!(totkns2.supported_languages.iter().any(|l| l.code == "pt-BR"));
            assert_eq!(totkns2.theme.animation_style, "celestial");
            assert!(totkns2.features.dlss_preset);
            assert!(totkns2.features.shadow_scale);
            assert!(totkns2.features.fg_mult);
            assert!(totkns2.features.xess);
            assert!(totkns2.features.upscaler_preset);
        }
    }
}
