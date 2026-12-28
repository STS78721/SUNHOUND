//! `st-shaders` — Universal parallel Rust offline shader scanner, NVN2 Ampere->Maxwell
//! lowerer, and precompile orchestrator for Switch / Switch 2 recompilations.

pub mod containers;
pub mod formats;
pub mod prewarm;

pub use containers::{OverlapReport, ScanOptions, ScanResult, ScanStats, StageCounts, compute_overlap, scan_shaders};
pub use formats::{
    ANS_MAGIC, ANS_PACKED_V1, ANS_PACKED_V2, ANS_REC_V1, ANS_REC_V2, ANS_VERSION_V1,
    ANS_VERSION_V2, CONTROL_SIZE, GfxShaderAnswers, GfxStage, LoweredShader, Nvn2ControlInfo,
    Nvn2LowerOptions, Nvn2RawShader, PRG_HEAD, PRG_MAGIC, PRG_VERSION, PRP_MAGIC, PRP_REC,
    PRP_VERSION, PreparedRecord, ProgramRecord, SeedAnswerRecord, build_code_hash,
    is_nvn2_control, lower_nvn2_to_maxwell, parse_nvn2_control, read_answers_file,
    read_prepared_file, read_programs_file, write_answers_file, write_prepared_file,
    write_programs_file,
};
pub use prewarm::{
    DEFAULT_BATCH_TIMEOUT_SECS, DEFAULT_IDLE_TIMEOUT_SECS, MonitoredRunOutcome,
    PackShaderCacheReport, PrewarmConfig, PrewarmOptions, PrewarmReport, SHADER_PACK_MAGIC,
    WatchdogReason, WatchdogTrip, detect_game_exe, kill_process_tree, pack_shader_cache,
    run_monitored_command, run_prewarm, write_seed_files,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::totksprg::{parse_answers_bytes, parse_programs_bytes};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "st-shaders-unit-{label}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_totksprg_and_totksans_synthetic_roundtrip() {
        let tmp = TempDir::new("synthetic-roundtrip");
        let mut ctl = [0u8; CONTROL_SIZE];
        let code = vec![0xAAu8; 0x100];
        let c1 = vec![0xBBu8; 0x20];
        ctl[0x700..0x704].copy_from_slice(&(0xE0u32).to_le_bytes());
        ctl[0x704..0x708].copy_from_slice(&(0x100u32).to_le_bytes());
        ctl[0x714..0x718].copy_from_slice(&(5u32).to_le_bytes());
        ctl[0x748..0x74C].copy_from_slice(&(64u32).to_le_bytes());
        ctl[0x74C..0x750].copy_from_slice(&(1u32).to_le_bytes());
        ctl[0x750..0x754].copy_from_slice(&(1u32).to_le_bytes());

        let rec = ProgramRecord::new(GfxStage::Cs, ctl, code.clone(), c1.clone(), 0);
        let prg_path = tmp.path().join("seed-programs.bin");
        let written = write_programs_file(&prg_path, std::slice::from_ref(&rec)).unwrap();
        assert_eq!(written, 16 + PRG_HEAD + 0x100 + 0x20);
        let back = read_programs_file(&prg_path).unwrap();
        assert_eq!(back, vec![rec.clone()]);

        let ans = GfxShaderAnswers::default_for_stage(GfxStage::Cs, &ctl, 0);
        assert_eq!(ans.local, [64, 1, 1]);
        assert_eq!(ans.tex_type, [4u8; 32]);
        let ans_rec = SeedAnswerRecord {
            stage: GfxStage::Cs,
            code_hash: rec.code_hash,
            input_id: [0u8; 32],
            answers: ans,
            priority: 1,
        };
        let ans_path = tmp.path().join("seed-answers.bin");
        let ans_written = write_answers_file(&ans_path, std::slice::from_ref(&ans_rec)).unwrap();
        assert_eq!(ans_written, 16 + ANS_REC_V2);
        let ans_back = read_answers_file(&ans_path).unwrap();
        assert_eq!(ans_back, vec![ans_rec]);

        // Also verify v1 TOTKSANS legacy decode upgrades cleanly to v2
        let mut v1_bytes = Vec::new();
        v1_bytes.extend_from_slice(ANS_MAGIC);
        v1_bytes.extend_from_slice(&ANS_VERSION_V1.to_le_bytes());
        v1_bytes.extend_from_slice(&(ANS_REC_V1 as u32).to_le_bytes());
        v1_bytes.extend_from_slice(&(GfxStage::Fs as u32).to_le_bytes());
        v1_bytes.extend_from_slice(&[0x11u8; 32]);
        v1_bytes.extend_from_slice(&[0x22u8; 32]);
        v1_bytes.extend_from_slice(&GfxShaderAnswers::default().pack_v1());
        v1_bytes.push(2); // priority
        let parsed_v1 = parse_answers_bytes(&v1_bytes).unwrap();
        assert_eq!(parsed_v1.len(), 1);
        assert_eq!(parsed_v1[0].stage, GfxStage::Fs);
        assert_eq!(parsed_v1[0].priority, 2);
        assert_eq!(parsed_v1[0].answers.geometry_input, 0);
    }

    #[test]
    fn test_real_yoshi_totksprg_totksans_byte_identical_roundtrip() {
        let prg_path =
            Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\build\yoshi102\shader-programs.bin");
        let ans_path =
            Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\build\yoshi102\shader-answers.bin");
        if !prg_path.is_file() || !ans_path.is_file() {
            eprintln!("SKIPPING Yoshi TOTKSPRG/TOTKSANS roundtrip test: local build files absent");
            return;
        }
        let tmp = TempDir::new("yoshi-rt");

        // Byte-for-byte TOTKSPRG roundtrip + verify build_code_hash on every VS/FS/CS record!
        let orig_prg = fs::read(prg_path).unwrap();
        let progs = parse_programs_bytes(&orig_prg).unwrap();
        assert!(progs.len() >= 2000, "expected >= 2000 Yoshi programs, got {}", progs.len());
        let out_prg_path = tmp.path().join("shader-programs.bin");
        write_programs_file(&out_prg_path, &progs).unwrap();
        let rewritten_prg = fs::read(&out_prg_path).unwrap();
        assert_eq!(
            orig_prg, rewritten_prg,
            "Yoshi shader-programs.bin must round-trip 100% byte-identically"
        );

        // Verify build_code_hash matches runtime's stored code_hash for every single record!
        let orig_ans = fs::read(ans_path).unwrap();
        let answers = parse_answers_bytes(&orig_ans).unwrap();
        let gs_input_by_hash: std::collections::HashMap<[u8; 32], u8> = answers
            .iter()
            .filter(|a| a.stage == GfxStage::Gs)
            .map(|a| (a.code_hash, a.answers.geometry_input))
            .collect();
        for p in &progs {
            let gs_in = if p.stage == GfxStage::Gs {
                *gs_input_by_hash.get(&p.code_hash).unwrap_or(&4)
            } else {
                0
            };
            let recomputed = build_code_hash(p.stage, &p.control, &p.code, &p.c1, gs_in);
            assert_eq!(
                recomputed, p.code_hash,
                "build_code_hash mismatch on Yoshi {:?} shader",
                p.stage
            );
        }

        // Byte-for-byte TOTKSANS v2 roundtrip!
        let out_ans_path = tmp.path().join("shader-answers.bin");
        write_answers_file(&out_ans_path, &answers).unwrap();
        let rewritten_ans = fs::read(&out_ans_path).unwrap();
        assert_eq!(
            orig_ans, rewritten_ans,
            "Yoshi shader-answers.bin must round-trip 100% byte-identically"
        );
    }

    #[test]
    fn test_real_starfox_totksprg_totksans_byte_identical_roundtrip() {
        let prg_path = Path::new(r"C:\Games\Star Fox PC\build\starfox102\shader-programs.bin");
        let ans_path = Path::new(r"C:\Games\Star Fox PC\build\starfox102\shader-answers.bin");
        if !prg_path.is_file() || !ans_path.is_file() {
            eprintln!("SKIPPING Star Fox TOTKSPRG/TOTKSANS roundtrip test: local build files absent");
            return;
        }
        let tmp = TempDir::new("starfox-rt");

        let orig_prg = fs::read(prg_path).unwrap();
        let progs = parse_programs_bytes(&orig_prg).unwrap();
        assert!(progs.len() >= 300, "expected >= 300 Star Fox programs, got {}", progs.len());
        let out_prg_path = tmp.path().join("shader-programs.bin");
        write_programs_file(&out_prg_path, &progs).unwrap();
        assert_eq!(
            orig_prg,
            fs::read(&out_prg_path).unwrap(),
            "Star Fox shader-programs.bin must round-trip 100% byte-identically"
        );

        for p in &progs {
            let recomputed = build_code_hash(p.stage, &p.control, &p.code, &p.c1, 0);
            assert_eq!(
                recomputed, p.code_hash,
                "build_code_hash mismatch on Star Fox {:?} shader",
                p.stage
            );
        }

        let orig_ans = fs::read(ans_path).unwrap();
        let answers = parse_answers_bytes(&orig_ans).unwrap();
        let out_ans_path = tmp.path().join("shader-answers.bin");
        write_answers_file(&out_ans_path, &answers).unwrap();
        assert_eq!(
            orig_ans,
            fs::read(&out_ans_path).unwrap(),
            "Star Fox shader-answers.bin must round-trip 100% byte-identically"
        );
    }

    #[test]
    fn test_nvn2_control_validation_rejects_garbage() {
        assert!(!is_nvn2_control(&[]));
        assert!(!is_nvn2_control(&[0u8; 0x80]));
        let mut ctl = [0u8; 0xE0];
        ctl[0..8].copy_from_slice(&formats::nvn2::NVN2_MAGIC_BYTES);
        assert!(is_nvn2_control(&ctl));
        // code_size == 0 must be rejected
        assert!(parse_nvn2_control(&ctl, None).is_none());
        // valid compute control
        ctl[0x30..0x34].copy_from_slice(&0xE0u32.to_le_bytes());
        ctl[0x38..0x3C].copy_from_slice(&0x100u32.to_le_bytes());
        ctl[0x56] = 5; // CS
        ctl[0x58..0x5C].copy_from_slice(&64u32.to_le_bytes());
        ctl[0x5C..0x60].copy_from_slice(&1u32.to_le_bytes());
        ctl[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        let info = parse_nvn2_control(&ctl, None).expect("valid compute control");
        assert_eq!(info.gfx_stage, GfxStage::Cs);
        assert_eq!(info.control_size, 0xE0);
        assert_eq!(info.code_size, 0x100);
        assert_eq!(info.local_size, [64, 1, 1]);
    }

    #[test]
    fn test_watchdog_kills_hung_idle_process_tree_under_two_seconds() {
        use std::process::Command;
        use std::time::{Duration, Instant};

        // Spawn a deliberately hung child process that produces no output for ~30s
        // (on Windows `cmd /C ping` also spawns a nested child `ping.exe` to verify `/T` tree kill).
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "ping -n 30 127.0.0.1 >nul"]);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sleep");
            c.arg("30");
            c
        };

        let t0 = Instant::now();
        let outcome = run_monitored_command(
            &mut cmd,
            None,
            Some(Duration::from_millis(350)),
            Some(Duration::from_secs(5)),
            false,
            1,
            1,
            42,
        )
        .expect("run_monitored_command");
        let wall = t0.elapsed();

        let trip = outcome
            .tripped
            .expect("idle watchdog must trip on hung child");
        assert_eq!(trip.reason, WatchdogReason::IdleTimeout);
        assert_eq!(trip.shader_count, 42);
        assert!(
            wall < Duration::from_secs(2),
            "watchdog must kill hung child in <2s (took {:?})",
            wall
        );
    }

    #[test]
    fn test_watchdog_kills_chatty_process_at_hard_batch_timeout_under_two_seconds() {
        use std::process::Command;
        use std::time::{Duration, Instant};

        // Spawn a child that keeps printing (defeating idle watchdog) to prove hard wall-clock timeout fires!
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "for /L %i in (1,1,100) do @echo tick %i & ping -n 2 127.0.0.1 >nul"]);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", "i=0; while [ $i -lt 100 ]; do echo tick; sleep 0.2; i=$((i+1)); done"]);
            c
        };

        let t0 = Instant::now();
        let outcome = run_monitored_command(
            &mut cmd,
            None,
            Some(Duration::from_secs(10)),
            Some(Duration::from_millis(600)),
            false,
            1,
            1,
            99,
        )
        .expect("run_monitored_command");
        let wall = t0.elapsed();

        let trip = outcome
            .tripped
            .expect("hard batch timeout must trip even on chatty child");
        assert_eq!(trip.reason, WatchdogReason::HardBatchTimeout);
        assert_eq!(trip.shader_count, 99);
        assert!(
            wall < Duration::from_secs(2),
            "hard batch watchdog must kill child in <2s (took {:?})",
            wall
        );
    }

    #[test]
    fn test_pack_shader_cache_tkspack1_roundtrip_and_merge() {
        let tmp = TempDir::new("pack-shader-cache");
        let cache = tmp.path().join("shader-cache");
        fs::create_dir_all(cache.join("in")).unwrap();

        let h1 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let h2 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        fs::write(cache.join(format!("{h1}.spv")), b"\x03\x02\x23\x07SPIRV1").unwrap();
        fs::write(cache.join(format!("{h1}.res.json")), br#"{"ok":1}"#).unwrap();
        fs::write(cache.join(format!("{h1}.use")), [0xAAu8; 20]).unwrap();
        fs::write(cache.join("in").join(format!("{h1}.in")), b"INPUT1").unwrap();
        // Invalid .use (wrong length) must be skipped
        fs::write(cache.join(format!("{h2}.use")), [0xBBu8; 5]).unwrap();

        let r1 = pack_shader_cache(&cache, false).expect("first pack");
        assert_eq!(r1.total_entries, 4);
        assert_eq!(r1.folded_loose_files, 4);
        assert_eq!(r1.skipped_invalid, 1);
        assert!(r1.pack_path.is_file());
        assert!(!cache.join(format!("{h1}.spv")).exists());
        assert!(!cache.join("in").exists());

        // Verify exact TKSPACK1 layout (runtime/gfx_shader.c)
        let bytes = fs::read(&r1.pack_path).unwrap();
        assert_eq!(&bytes[0..8], SHADER_PACK_MAGIC);
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(count, 4);
        // Entries must be sorted by (kind, name): 1=.spv, 2=.res.json, 3=.use, 4=.in
        for i in 0..4usize {
            let ent = &bytes[16 + i * 48..16 + (i + 1) * 48];
            let kind = u32::from_le_bytes(ent[32..36].try_into().unwrap());
            let size = u32::from_le_bytes(ent[36..40].try_into().unwrap()) as usize;
            let off = u64::from_le_bytes(ent[40..48].try_into().unwrap()) as usize;
            assert_eq!(kind, (i + 1) as u32);
            assert!(off + size <= bytes.len());
        }

        // Incremental merge: add h2.spv and override h1.res.json
        fs::write(cache.join(format!("{h2}.spv")), b"\x03\x02\x23\x07SPIRV2").unwrap();
        fs::write(cache.join(format!("{h1}.res.json")), br#"{"ok":2}"#).unwrap();
        let r2 = pack_shader_cache(&cache, false).expect("merge pack");
        assert_eq!(r2.total_entries, 5);
        assert_eq!(r2.folded_loose_files, 2);
        let bytes2 = fs::read(&r2.pack_path).unwrap();
        assert!(bytes2.windows(8).any(|w| w == br#"{"ok":2}"#));
        assert!(bytes2.windows(6).any(|w| w == b"SPIRV1"));
        assert!(bytes2.windows(6).any(|w| w == b"SPIRV2"));
    }

    #[test]
    fn test_decompress_yaz0_literals_and_backref() {
        // Encode "ABCDABCDABCD" (12 bytes):
        // Group 1: 4 literals ('A','B','C','D') + 1 backref (count=8 -> nib=6, dist=3 -> b1=0x60, b2=0x03)
        // Header byte: 1111_0000 = 0xF0
        let mut raw = Vec::new();
        raw.extend_from_slice(b"Yaz0");
        raw.extend_from_slice(&12u32.to_be_bytes());
        raw.extend_from_slice(&[0u8; 8]);
        raw.push(0xF0);
        raw.extend_from_slice(b"ABCD");
        raw.push(0x60);
        raw.push(0x03);
        let dec = crate::containers::nintendo::decompress_yaz0(&raw).expect("yaz0 decode");
        assert_eq!(dec, b"ABCDABCDABCD");
    }
}
