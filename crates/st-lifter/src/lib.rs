//! `st-lifter`: High-performance Rust AArch64 -> portable C static recompiler for Switch / Switch 2
//! NSO modules with 100% drop-in compatibility with `runtime/cpu.h` and `runtime/simd.h`.

pub mod decode_int;
pub mod decode_simd;
pub mod discover;
pub mod emit;
pub mod flags;
pub mod jumptables;
pub mod layout;
pub mod nso;
pub mod patches;
pub mod regs;

pub use emit::{GENERATED_MARKER, LiftConfig, LiftReport, ModuleReport, run_lift};
pub use layout::{ModuleLayout, NroLayout};
pub use nso::{Module, Nso};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::process::Command;
    use std::time::Instant;

    #[test]
    fn unit_bitmasks_and_decode_int() {
        // ADD X0, X1, #0x10
        let ins = decode_int::lift(0x9100_4020, 0x70_0000_0000).unwrap();
        match ins {
            decode_int::Insn::Op(s) => {
                assert_eq!(s, "c->x[0] = (uint64_t)(c->x[1] + 0x10ull);");
            }
            other => panic!("unexpected: {other:?}"),
        }
        // SUBS XZR, X0, #5 (CMP X0, #5)
        let ins = decode_int::lift(0xF100_141F, 0x70_0000_0000).unwrap();
        match ins {
            decode_int::Insn::Op(s) => {
                assert_eq!(s, "(void)(subs64(c, c->x[0], 0x5ull));");
            }
            other => panic!("unexpected: {other:?}"),
        }
        // RET
        let ins = decode_int::lift(0xD65F_03C0, 0x70_0000_0000).unwrap();
        assert!(matches!(ins, decode_int::Insn::Ret));
        // B.LT +8
        let ins = decode_int::lift(0x5400_004B, 0x70_0000_0100).unwrap();
        match ins {
            decode_int::Insn::Bcond { target, cond } => {
                assert_eq!(target, 0x70_0000_0108);
                assert_eq!(cond, "COND_LT(c)");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn unit_flags_and_regs_passes() {
        let code0 = "(void)(subs64(c, c->x[0], 0x5ull));";
        let code1 = "COND_LT(c)";
        let eff0 = flags::effect(code0).unwrap();
        let eff1 = flags::effect(code1).unwrap();
        assert!(!eff0.reads && eff0.writes == Some(flags::FlagKind::Sub64));
        assert!(eff1.reads && eff1.writes.is_none());

        let fp = flags::plan(
            &[eff0, eff1],
            &[vec![1], vec![]],
            &[false, false],
            &[],
        );
        assert!(fp.used);
        assert!(!fp.entry);
        assert_eq!(
            fp.rewrite(0, code0).unwrap(),
            "(void)(fsub64(&F, c->x[0], 0x5ull));"
        );
        assert_eq!(fp.rewrite(1, code1).unwrap(), "fc_sub64(&F, CC_LT)");

        let texts = vec![
            "    c->x[0] = (uint64_t)(c->x[1] + 0x10ull);".to_string(),
            "    \x00Sreturn;".to_string(),
        ];
        let rp = regs::plan(&texts, &[vec![1], vec![]], &[false, false], 6, regs::CALLEE_SAVED_MASK);
        assert_eq!(rp.decl(), "uint64_t x0 = c->x[0], x1 = c->x[1];");
        assert_eq!(rp.resolve(0, &texts[0]), "    x0 = (uint64_t)(x1 + 0x10ull);");
        assert_eq!(rp.resolve(1, &texts[1]), "    c->x[0] = x0; return;");
    }

    #[test]
    fn unit_layout_format() {
        let mods = vec![
            ModuleLayout {
                name: "main".to_string(),
                base: 0x70_0000_0000,
                size: 0x1234_0000,
            },
            ModuleLayout {
                name: "sdk".to_string(),
                base: 0x70_1240_0000,
                size: 0x0080_0000,
            },
        ];
        let h = layout::format_layout_h(&mods);
        assert!(h.contains("#define MOD_MAIN_BASE 0x7000000000ull"));
        assert!(h.contains("#define MOD_COUNT 2"));
        assert!(h.contains("#define MOD_LIST(X) X(main, MAIN) X(sdk, SDK)"));
    }

    #[test]
    fn verify_discovery_parity_yatmb_and_sunhound() {
        // YATMB exact discovery parity test
        let yatmb_exefs = Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\exefs");
        if yatmb_exefs.is_dir() {
            let expected: &[(&str, usize)] = &[
                ("main", 365_856),
                ("subsdk0", 2_223),
                ("subsdk1", 9_636),
                ("subsdk2", 2_716),
                ("sdk", 47_909),
            ];
            let t0 = Instant::now();
            let mods = layout::layout(yatmb_exefs).unwrap();
            let mut total = 0usize;
            for (name, exp_cnt) in expected {
                let m = mods.iter().find(|x| x.name == *name).unwrap();
                let module = Module::load(&m.name, &yatmb_exefs.join(&m.name), m.base, &[]).unwrap();
                let (starts, stats) = discover::discover(&module).unwrap();
                assert_eq!(
                    starts.len(),
                    *exp_cnt,
                    "YATMB {name} function count mismatch (got {}, expected {exp_cnt})",
                    starts.len()
                );
                assert_eq!(stats.functions, *exp_cnt);
                total += starts.len();
            }
            let elapsed = t0.elapsed().as_secs_f64();
            assert_eq!(total, 428_340);
            eprintln!("YATMB discovery parity PASSED: total={total} in {elapsed:.3}s (Python baseline: 3.47s)");
        }

        // SUNHOUND exact discovery parity test
        let sunhound_exefs = Path::new(r"C:\Games\Star Fox PC\exefs");
        if sunhound_exefs.is_dir() {
            let expected: &[(&str, usize)] = &[
                ("main", 251_590),
                ("subsdk0", 2_035),
                ("subsdk1", 9_972),
                ("subsdk2", 2_157),
                ("subsdk3", 152),
                ("sdk", 45_972),
            ];
            let t0 = Instant::now();
            let mods = layout::layout(sunhound_exefs).unwrap();
            let mut total = 0usize;
            for (name, exp_cnt) in expected {
                let m = mods.iter().find(|x| x.name == *name).unwrap();
                let module = Module::load(&m.name, &sunhound_exefs.join(&m.name), m.base, &[]).unwrap();
                let (starts, stats) = discover::discover(&module).unwrap();
                assert_eq!(
                    starts.len(),
                    *exp_cnt,
                    "SUNHOUND {name} function count mismatch (got {}, expected {exp_cnt})",
                    starts.len()
                );
                assert_eq!(stats.functions, *exp_cnt);
                total += starts.len();
            }
            let elapsed = t0.elapsed().as_secs_f64();
            assert_eq!(total, 311_878);
            eprintln!("SUNHOUND discovery parity PASSED: total={total} in {elapsed:.3}s (Python baseline: 6.21s)");
        }
    }

    #[test]
    fn verify_full_lift_and_clang_compile_smoke() {
        let yatmb_exefs = Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\exefs");
        let sunhound_exefs = Path::new(r"C:\Games\Star Fox PC\exefs");
        let runtime_dir = Path::new(r"C:\Games\DKB PC\Universal-NS2-to-PC-yatmb012\runtime");

        let clang = [
            r"C:\msys64\ucrt64\bin\clang.exe",
            r"C:\Program Files\LLVM\bin\clang.exe",
        ]
        .into_iter()
        .find(|p| Path::new(p).is_file())
        .unwrap_or("clang");

        if yatmb_exefs.is_dir() {
            let tmp_out = std::env::temp_dir().join("st_lifter_verify_yatmb");
            let _ = std::fs::remove_dir_all(&tmp_out);
            let cfg = LiftConfig::new(yatmb_exefs, &tmp_out);
            let report = run_lift(&cfg).unwrap();
            let total_fns: usize = report.modules.iter().map(|m| m.emit_stats.functions).sum();
            let total_unsup: usize = report.modules.iter().map(|m| m.emit_stats.unsupported).sum();
            let total_jt: usize = report.modules.iter().map(|m| m.emit_stats.jump_tables).sum();
            let total_fb: usize = report.modules.iter().map(|m| m.emit_stats.all_label_fallbacks).sum();
            eprintln!(
                "YATMB FULL LIFT: {total_fns} fns, {total_jt} jump tables, {total_fb} fallbacks, {total_unsup} unsupported in {:.2}s (Python baseline: 33.8s)",
                report.total_s
            );
            assert_eq!(total_fns, 428_340);
            assert_eq!(total_unsup, 0, "YATMB must have 0 unsupported instructions");

            // Compile representative chunks with real clang
            if runtime_dir.is_dir() {
                for rel in [
                    r"subsdk2\subsdk2_0000.c",
                    r"subsdk1\subsdk1_0000.c",
                    r"main\main_0000.c",
                    r"main\main_table.c",
                ] {
                    let src = tmp_out.join(rel);
                    let obj = src.with_extension("o");
                    let status = Command::new(clang)
                        .args([
                            "-O1",
                            "-fno-strict-aliasing",
                            "-Wno-return-type",
                            "-Wno-unused-label",
                            "-fvisibility=hidden",
                            "-march=x86-64-v3",
                            "-I",
                            runtime_dir.to_str().unwrap(),
                            "-I",
                            tmp_out.to_str().unwrap(),
                            "-c",
                            src.to_str().unwrap(),
                            "-o",
                            obj.to_str().unwrap(),
                        ])
                        .status()
                        .expect("run clang");
                    assert!(status.success(), "clang failed on {}", src.display());
                    let _ = std::fs::remove_file(&obj);
                }
                eprintln!("YATMB clang compile smoke PASSED (subsdk2_0000.c, subsdk1_0000.c, main_0000.c, main_table.c)");
            }
            let _ = std::fs::remove_dir_all(&tmp_out);
        }

        if sunhound_exefs.is_dir() {
            let tmp_out = std::env::temp_dir().join("st_lifter_verify_sunhound");
            let _ = std::fs::remove_dir_all(&tmp_out);
            let cfg = LiftConfig::new(sunhound_exefs, &tmp_out);
            let report = run_lift(&cfg).unwrap();
            let total_fns: usize = report.modules.iter().map(|m| m.emit_stats.functions).sum();
            let total_unsup: usize = report.modules.iter().map(|m| m.emit_stats.unsupported).sum();
            let total_jt: usize = report.modules.iter().map(|m| m.emit_stats.jump_tables).sum();
            let total_fb: usize = report.modules.iter().map(|m| m.emit_stats.all_label_fallbacks).sum();
            eprintln!(
                "SUNHOUND FULL LIFT: {total_fns} fns, {total_jt} jump tables, {total_fb} fallbacks, {total_unsup} unsupported in {:.2}s (Python baseline: 100.6s)",
                report.total_s
            );
            for m in &report.modules {
                if !m.unsupported_census.is_empty() {
                    eprintln!("  {} unsupported_census: {:?}", m.name, m.unsupported_census);
                }
            }
            assert_eq!(total_fns, 311_878);
            assert!(
                total_unsup <= 16,
                "SUNHOUND unsupported {total_unsup} > 16"
            );

            if runtime_dir.is_dir() {
                for rel in [
                    r"subsdk3\subsdk3_0000.c",
                    r"subsdk0\subsdk0_0000.c",
                    r"main\main_0000.c",
                    r"main\main_table.c",
                ] {
                    let src = tmp_out.join(rel);
                    let obj = src.with_extension("o");
                    let status = Command::new(clang)
                        .args([
                            "-O1",
                            "-fno-strict-aliasing",
                            "-Wno-return-type",
                            "-Wno-unused-label",
                            "-fvisibility=hidden",
                            "-march=x86-64-v3",
                            "-I",
                            runtime_dir.to_str().unwrap(),
                            "-I",
                            tmp_out.to_str().unwrap(),
                            "-c",
                            src.to_str().unwrap(),
                            "-o",
                            obj.to_str().unwrap(),
                        ])
                        .status()
                        .expect("run clang");
                    assert!(status.success(), "clang failed on {}", src.display());
                    let _ = std::fs::remove_file(&obj);
                }
                eprintln!("SUNHOUND clang compile smoke PASSED (subsdk3_0000.c, subsdk0_0000.c, main_0000.c, main_table.c)");
            }
            let _ = std::fs::remove_dir_all(&tmp_out);
        }
    }
}
