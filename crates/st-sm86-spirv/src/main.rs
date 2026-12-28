use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde_json::{Map, Value};
use st_sm86_spirv::protocol::{probe_nvn2_c0, JobConfig};
use st_sm86_spirv::{compile_shader, translate_job_to_dir};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() == 2 && args[1] == "--probe-nvn2-c0" {
        match probe_nvn2_c0() {
            Ok(checks) => {
                println!("probe-nvn2-c0: passed ({checks} checks)");
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("probe-nvn2-c0 failed: {e}");
                std::process::exit(1);
            }
        }
    }

    if args.len() == 2 && args[1] == "--serve" {
        serve_loop();
        return;
    }

    if args.len() == 4 && args[1] == "--bench-in" {
        if let Err(e) = bench_in_dir(Path::new(&args[2]), Path::new(&args[3])) {
            eprintln!("bench-in error: {e:#}");
            std::process::exit(1);
        }
        return;
    }

    if args.len() == 3 && args[1] == "--reopt-dir" {
        if let Err(e) = reopt_dir(Path::new(&args[2])) {
            eprintln!("reopt-dir error: {e:#}");
            std::process::exit(1);
        }
        return;
    }

    if args.len() == 3 {
        match batch_mode(Path::new(&args[1]), Path::new(&args[2])) {
            Ok(bad) => std::process::exit(if bad == 0 { 0 } else { 1 }),
            Err(e) => {
                eprintln!("batch error: {e:#}");
                std::process::exit(1);
            }
        }
    }

    eprintln!("Usage:");
    eprintln!("  st-sm86-spirv --serve");
    eprintln!("  st-sm86-spirv --probe-nvn2-c0");
    eprintln!("  st-sm86-spirv <jobs.json> <outdir>");
    eprintln!("  st-sm86-spirv --bench-in <shader-cache-dir> <outdir>");
    std::process::exit(2);
}

fn serve_loop() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        if line.is_empty() {
            continue;
        }
        let (key, err) = handle_serve_line(&line);
        let reply = match err {
            None => format!("ok {key}\n"),
            Some(msg) => {
                let first_line = msg.lines().next().unwrap_or("unknown error");
                format!("fail {key} {first_line}\n")
            }
        };
        let _ = out.write_all(reply.as_bytes());
        let _ = out.flush();
    }
}

fn handle_serve_line(line: &str) -> (String, Option<String>) {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return ("?".into(), Some(format!("JsonException: {e}"))),
    };
    let Some(req_obj) = req.as_object() else {
        return ("?".into(), Some("InvalidDataException: request must be a JSON object".into()));
    };
    let Some(job_obj) = req_obj.get("job").and_then(|v| v.as_object()) else {
        return ("?".into(), Some("InvalidDataException: missing job object".into()));
    };
    let key = job_obj
        .get("key")
        .and_then(|v| v.as_str())
        .unwrap_or("?")
        .to_string();
    let Some(out_dir) = req_obj.get("out").and_then(|v| v.as_str()) else {
        return (key, Some("InvalidDataException: missing out path".into()));
    };
    match translate_job_to_dir(job_obj, Path::new(out_dir)) {
        Ok(()) => (key, None),
        Err(e) => (key, Some(format!("TranslateException: {e}"))),
    }
}

fn batch_mode(jobs_path: &Path, out_dir: &Path) -> Result<usize> {
    let text = fs::read_to_string(jobs_path)?;
    let jobs: Vec<Map<String, Value>> = serde_json::from_str(&text)?;
    fs::create_dir_all(out_dir)?;

    let ok = AtomicUsize::new(0);
    let bad = AtomicUsize::new(0);
    jobs.par_iter().for_each(|job| {
        let key = job.get("key").and_then(|v| v.as_str()).unwrap_or("?");
        match translate_job_to_dir(job, out_dir) {
            Ok(()) => {
                ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                bad.fetch_add(1, Ordering::Relaxed);
                eprintln!("[fail] {key}: {e}");
            }
        }
    });
    let ok_n = ok.load(Ordering::Relaxed);
    let bad_n = bad.load(Ordering::Relaxed);
    println!("translated {ok_n} ok, {bad_n} failed");
    Ok(bad_n)
}

/// Directly translates every `<shader-cache-dir>/in/*.in` file in parallel into `<out_dir>`.
fn bench_in_dir(cache_dir: &Path, out_dir: &Path) -> Result<()> {
    let in_dir = cache_dir.join("in");
    let mut files: Vec<PathBuf> = fs::read_dir(&in_dir)
        .with_context(|| format!("failed to read {}", in_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("in"))
        .collect();
    files.sort();
    fs::create_dir_all(out_dir)?;

    let t0 = Instant::now();
    let ok = AtomicUsize::new(0);
    let bad = AtomicUsize::new(0);

    files.par_iter().for_each(|p| {
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("?");
        match translate_in_file(p, stem, out_dir) {
            Ok(()) => {
                ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                let n = bad.fetch_add(1, Ordering::Relaxed);
                if n < 20 {
                    eprintln!("[fail] {stem}: {e}");
                }
            }
        }
    });

    let elapsed = t0.elapsed().as_secs_f64();
    let ok_n = ok.load(Ordering::Relaxed);
    let bad_n = bad.load(Ordering::Relaxed);
    println!(
        "bench-in: total={} ok={} fail={} elapsed={:.3}s ({:.1} shaders/s)",
        files.len(),
        ok_n,
        bad_n,
        elapsed,
        (ok_n as f64) / elapsed.max(0.0001)
    );
    Ok(())
}

fn translate_in_file(path: &Path, key: &str, out_dir: &Path) -> Result<()> {
    let data = fs::read(path)?;
    if data.len() < 24 {
        bail!("short .in header");
    }
    let u32_at = |off: usize| u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
    let magic = u32_at(0);
    let _ver = u32_at(4);
    let stage_num = u32_at(8);
    let length = u32_at(12) as usize;
    let c1_len = u32_at(16) as usize;
    let ans_size = u32_at(20) as usize;
    if magic != 0x49534b54 {
        bail!("bad .in magic {magic:#x}");
    }

    let stage_str = match stage_num {
        0 => "vs",
        3 => "gs",
        4 => "ps",
        5 => "cs",
        _ => bail!("unknown stage enum {stage_num}"),
    };

    let ans = &data[24..24 + ans_size];
    let ctl_off = 24 + ans_size;
    let ctl = &data[ctl_off..ctl_off + 0x880];
    let code_off = ctl_off + 0x880;
    let code_full = &data[code_off..code_off + length];
    let c1 = &data[code_off + length..code_off + length + c1_len];

    let skip = if stage_num == 5 { 0usize } else { 0x30usize };
    if code_full.len() <= skip {
        bail!("code shorter than skip");
    }
    let code = &code_full[skip..];

    // Unpack answers matching gfx_shader.c pack_legacy_input_answers / pack_geometry_answers
    let mut job = Map::new();
    job.insert("key".into(), Value::String(key.to_string()));
    job.insert("stage".into(), Value::String(stage_str.to_string()));
    job.insert("c1".into(), Value::String(hex::encode(c1)));

    const TEX_NAMES: [&str; 11] = [
        "", "1d", "1darray", "buffer", "2d", "2darray", "2dms", "2dmsarray", "3d", "cube", "cubearray",
    ];
    const FMT_NAMES: [&str; 40] = [
        "", "R8Unorm", "R8Snorm", "R8Uint", "R8Sint", "R16Float", "R16Unorm", "R16Snorm", "R16Uint", "R16Sint",
        "R32Float", "R32Uint", "R32Sint", "R8G8Unorm", "R8G8Snorm", "R8G8Uint", "R8G8Sint", "R16G16Float",
        "R16G16Unorm", "R16G16Snorm", "R16G16Uint", "R16G16Sint", "R32G32Float", "R32G32Uint", "R32G32Sint",
        "R8G8B8A8Unorm", "R8G8B8A8Snorm", "R8G8B8A8Uint", "R8G8B8A8Sint", "R16G16B16A16Float", "R16G16B16A16Unorm",
        "R16G16B16A16Snorm", "R16G16B16A16Uint", "R16G16B16A16Sint", "R32G32B32A32Float", "R32G32B32A32Uint",
        "R32G32B32A32Sint", "R10G10B10A2Unorm", "R10G10B10A2Uint", "R11G11B10Float",
    ];

    let mut tex_map = Map::new();
    let mut img_map = Map::new();
    let mut attr_map = Map::new();
    let mut fout_map = Map::new();
    for i in 0..32usize {
        let raw_t = ans[i];
        let base_t = (raw_t & 0x3f) as usize;
        if base_t > 0 && base_t < TEX_NAMES.len() {
            let sfx = if (raw_t & 0x80) != 0 { "_uint" } else if (raw_t & 0x40) != 0 { "_sint" } else { "" };
            tex_map.insert(i.to_string(), Value::String(format!("{}{}", TEX_NAMES[base_t], sfx)));
        }
        let raw_i = (ans[32 + i] & 0x3f) as usize;
        if raw_i > 0 && raw_i < TEX_NAMES.len() {
            let fi = ans[64 + i] as usize;
            let f = if fi > 0 && fi < FMT_NAMES.len() { FMT_NAMES[fi] } else { "R8G8B8A8Unorm" };
            img_map.insert(i.to_string(), serde_json::json!({"type": TEX_NAMES[raw_i], "fmt": f}));
        }
        let at = ans[96 + i];
        if at != 0 {
            attr_map.insert(i.to_string(), Value::String(if at == 1 { "sint" } else if at == 2 { "uint" } else { "float" }.into()));
        }
    }
    for i in 0..8usize {
        let ft = ans[128 + i];
        if ft != 0 {
            fout_map.insert(i.to_string(), Value::String(if ft == 1 { "sint" } else if ft == 2 { "uint" } else { "float" }.into()));
        }
    }
    job.insert("tex".into(), Value::Object(tex_map));
    job.insert("img".into(), Value::Object(img_map));
    job.insert("attr".into(), Value::Object(attr_map));
    job.insert("fout".into(), Value::Object(fout_map));

    let local_a = [
        u16::from_le_bytes([ans[136], ans[137]]) as u32,
        u16::from_le_bytes([ans[138], ans[139]]) as u32,
        u16::from_le_bytes([ans[140], ans[141]]) as u32,
    ];
    let shared_off = if stage_num == 3 { 142 } else { 144 };
    let shared_a = u32::from_le_bytes([ans[shared_off], ans[shared_off + 1], ans[shared_off + 2], ans[shared_off + 3]]);
    let nvn2_shared = if &ctl[0x860..0x864] == b"DKC1" {
        u32::from_le_bytes([ctl[0x868], ctl[0x869], ctl[0x86a], ctl[0x86b]])
    } else {
        0
    };
    job.insert("shared".into(), Value::from(shared_a.max(nvn2_shared)));

    if stage_num == 5 {
        let local = if (local_a[0] | local_a[1] | local_a[2]) != 0 {
            local_a
        } else {
            [
                u32::from_le_bytes([ctl[0x748], ctl[0x749], ctl[0x74a], ctl[0x74b]]),
                u32::from_le_bytes([ctl[0x74c], ctl[0x74d], ctl[0x74e], ctl[0x74f]]),
                u32::from_le_bytes([ctl[0x750], ctl[0x751], ctl[0x752], ctl[0x753]]),
            ]
        };
        job.insert("local".into(), serde_json::json!(local));
        if &ctl[0x860..0x864] == b"DKC1" {
            job.insert("storage_candidates_version".into(), Value::from(1));
            job.insert("c0".into(), serde_json::json!([ctl[0x864], ctl[0x865], ctl[0x866], ctl[0x867]]));
            job.insert("c0_version".into(), Value::from(2));
            let roots: Vec<u8> = ctl[0x86c..0x874].to_vec();
            job.insert("c0_roots".into(), serde_json::json!(roots));
        }
    }
    if stage_num == 4 && (ctl[0x718] & 1) != 0 {
        job.insert("early_fragment_tests".into(), Value::Bool(true));
    }
    if stage_num == 3 {
        let gi = ans[147] as usize;
        const GNAMES: [&str; 6] = ["", "points", "lines", "lines_adjacency", "triangles", "triangles_adjacency"];
        let gname = if gi > 0 && gi < GNAMES.len() { GNAMES[gi] } else { "triangles" };
        job.insert("geometry_version".into(), Value::from(1));
        job.insert("gs_input".into(), Value::String(gname.into()));
    }

    if let Ok(sg_str) = env::var("ST_BENCH_SUBGROUP") {
        if let Ok(sg) = sg_str.parse::<u32>() {
            job.insert("subgroup".into(), Value::from(sg));
        }
    }

    let cfg = JobConfig::parse(&job, code)?;
    let compiled = compile_shader(code, &cfg)?;
    fs::write(out_dir.join(format!("{key}.spv")), &compiled.spirv)?;
    fs::write(out_dir.join(format!("{key}.res.json")), serde_json::to_string_pretty(&compiled.res_json)?)?;
    Ok(())
}

fn reopt_dir(dir: &Path) -> Result<()> {
    let t0 = Instant::now();
    let mut files: Vec<PathBuf> = Vec::new();
    for ent in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let p = ent?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("spv") {
            files.push(p);
        }
    }
    let changed = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    files.par_iter().for_each(|p| {
        let Ok(bytes) = fs::read(p) else {
            failed.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let out = st_sm86_spirv::opt::optimize_spirv_bytes(&bytes);
        if out != bytes {
            if fs::write(p, &out).is_ok() {
                changed.fetch_add(1, Ordering::Relaxed);
            } else {
                failed.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    println!(
        "reopt-dir: scanned {} .spv files, updated {} in {:.2} s (failed: {})",
        files.len(),
        changed.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64(),
        failed.load(Ordering::Relaxed)
    );
    Ok(())
}
