pub mod index;
pub mod manifest;
pub mod nup;
pub mod pack;

pub use index::{
    DirectAocIndexResult, DirectNupFileEntry, GENERATED_MARKER, MAX_DIRECT_ZSTD_BYTES,
    ROMFS_INDEX_HEADER_SIZE, ROMFS_INDEX_MAGIC, ROMFS_INDEX_ROW_SIZE, ROMFS_INDEX_V2_HEADER_SIZE,
    ROMFS_INDEX_V2_MAGIC, ROMFS_INDEX_V2_ROW_SIZE, ROMFS_INDEX_V3_HEADER_SIZE,
    ROMFS_INDEX_V3_MAGIC, ROMFS_INDEX_V3_ROW_SIZE, RomfsFileEntry, RomfsIndexResult, RomfsManifest,
    build_romfs_index_bytes, build_romfs_index_v2_bytes, build_romfs_index_v3_bytes,
    extract_nros_from_nup, inspect_v2_index_nup_path, write_aoc_indexes_from_nup,
    write_romfs_config_from_existing_index, write_romfs_config_from_existing_v2_index,
    write_romfs_config_from_existing_v3_index, write_romfs_index, write_romfs_index_from_loose_dir,
    write_romfs_index_from_nup, write_romfs_placeholder,
};
pub use manifest::{
    ExefsVerifyReport, ExpectedManifest, FileVerifyEntry, FileVerifyStatus, nro_to_nso,
    verify_exefs,
};
pub use nup::{
    AocPackStats, BASE_TITLE_ID_MASK, CODEC_RAW, CODEC_ZSTD, ExtractOnly, ExtractOptions,
    ExtractReport, LOWER_TITLE_FAMILY_MASK, NO_DIR, Nup, NupDirRecord, NupFileRecord, NupInfo,
    NupPackageInfo, NupPackageRecord, PackageKind, PackageSelect, TreeExtractStats, TreeKind,
    addon_matches_title, atomic_replace, base_title_id, extract_nup, inspect_nup,
    lower_title_family, safe_name, same_title_family,
};
pub use pack::{PACKED_SOURCE_DESC, PackRomfsReport, ROMFS_ALIGN, pack_romfs};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "st-romfs-test-{}-{}-{seq}",
                label,
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn test_safe_name_and_title_family() {
        assert_eq!(safe_name("main").unwrap(), "main");
        assert_eq!(safe_name("subsdk0").unwrap(), "subsdk0");
        assert!(safe_name("").is_err());
        assert!(safe_name(".").is_err());
        assert!(safe_name("..").is_err());
        assert!(safe_name("a/b").is_err());
        assert!(safe_name("a\\b").is_err());
        assert!(safe_name("C:foo").is_err());
        assert!(safe_name("a\0b").is_err());

        assert!(same_title_family(0x0400_2450_21D2_C000, 0x0400_2450_21D2_C800));
        assert!(!same_title_family(0x0400_2450_21D2_C000, 0x0400_E880_25B1_A000));
    }

    #[test]
    fn test_pack_romfs_roundtrip_and_index_layout() {
        let tmp = TempDir::new("pack-roundtrip");
        let loose = tmp.path().join("loose");
        let packed = tmp.path().join("packed");
        let build = tmp.path().join("build");

        fs::create_dir_all(loose.join("dir_b")).unwrap();
        fs::create_dir_all(loose.join("dir_a")).unwrap();
        // Dotfile must be skipped
        fs::write(loose.join(".listing"), b"ignore me").unwrap();
        fs::write(loose.join("dir_b/.hidden"), b"ignore too").unwrap();
        // Unaligned lengths to exercise 16-byte zero padding
        fs::write(loose.join("dir_a/alpha.txt"), b"hello").unwrap(); // 5 bytes -> padded to 16
        fs::write(loose.join("dir_b/beta.bin"), b"0123456789abcdefX").unwrap(); // 17 bytes -> padded to 32
        fs::write(loose.join("empty.dat"), b"").unwrap(); // 0 bytes
        fs::write(loose.join("root.bin"), b"tail").unwrap(); // 4 bytes

        let pack_report = pack_romfs(&loose, &packed).expect("pack_romfs");
        assert_eq!(pack_report.file_count, 4);
        // Layout:
        // 0..5: dir_a/alpha.txt (pad 11 zeros -> 16)
        // 16..33: dir_b/beta.bin (pad 15 zeros -> 48)
        // 48..48: empty.dat (pad 0 -> 48)
        // 48..52: root.bin
        assert_eq!(pack_report.total_bytes, 52);

        let image_bytes = fs::read(packed.join("romfs.bin")).unwrap();
        assert_eq!(image_bytes.len(), 52);
        assert_eq!(&image_bytes[0..5], b"hello");
        assert_eq!(&image_bytes[5..16], &[0u8; 11]);
        assert_eq!(&image_bytes[16..33], b"0123456789abcdefX");
        assert_eq!(&image_bytes[33..48], &[0u8; 15]);
        assert_eq!(&image_bytes[48..52], b"tail");

        // Verify index.json schema & SHA-256
        let manifest_text = fs::read_to_string(packed.join("index.json")).unwrap();
        assert!(manifest_text.ends_with('\n'));
        let manifest: RomfsManifest = serde_json::from_str(&manifest_text).unwrap();
        assert_eq!(manifest.status, "pass");
        assert_eq!(manifest.source.as_deref(), Some(PACKED_SOURCE_DESC));
        assert_eq!(manifest.romfs_size, 52);
        assert_eq!(manifest.romfs_sha256, pack_report.romfs_sha256);
        assert_eq!(manifest.files[0].path, "dir_a/alpha.txt");
        assert_eq!(manifest.files[0].offset, 0);
        assert_eq!(manifest.files[0].size, 5);
        assert_eq!(manifest.files[1].path, "dir_b/beta.bin");
        assert_eq!(manifest.files[1].offset, 16);
        assert_eq!(manifest.files[1].size, 17);
        assert_eq!(manifest.files[2].path, "empty.dat");
        assert_eq!(manifest.files[2].offset, 48);
        assert_eq!(manifest.files[2].size, 0);
        assert_eq!(manifest.files[3].path, "root.bin");
        assert_eq!(manifest.files[3].offset, 48);
        assert_eq!(manifest.files[3].size, 4);

        // Build romfs-index.bin and romfs_config.h
        let idx_res = write_romfs_index(&packed, &build).expect("write_romfs_index");
        assert_eq!(idx_res.file_count, 4);
        let idx_bytes = fs::read(build.join("romfs-index.bin")).unwrap();
        assert_eq!(&idx_bytes[0..8], ROMFS_INDEX_MAGIC);
        let count = u64::from_le_bytes(idx_bytes[8..16].try_into().unwrap());
        let strings_off = u64::from_le_bytes(idx_bytes[16..24].try_into().unwrap());
        assert_eq!(count, 4);
        assert_eq!(strings_off, 24 + 4 * 24);

        // Verify every row against runtime/romfs.c invariants
        for (i, expected) in manifest.files.iter().enumerate() {
            let row_off = 24 + i * 24;
            let off = u64::from_le_bytes(idx_bytes[row_off..row_off + 8].try_into().unwrap());
            let sz = u64::from_le_bytes(idx_bytes[row_off + 8..row_off + 16].try_into().unwrap());
            let name_off =
                u32::from_le_bytes(idx_bytes[row_off + 16..row_off + 20].try_into().unwrap())
                    as usize;
            let name_len =
                u32::from_le_bytes(idx_bytes[row_off + 20..row_off + 24].try_into().unwrap())
                    as usize;
            assert_eq!(off, expected.offset);
            assert_eq!(sz, expected.size);
            let s_start = strings_off as usize + name_off;
            let s_bytes = &idx_bytes[s_start..s_start + name_len];
            assert_eq!(*s_bytes.last().unwrap(), 0);
            assert_eq!(&s_bytes[..name_len - 1], expected.path.as_bytes());
        }

        let cfg = fs::read_to_string(build.join("romfs_config.h")).unwrap();
        assert!(!cfg.contains('\r'));
        assert!(cfg.contains("#define ROMFS_IMAGE_SIZE 52ull\n"));
        assert!(cfg.contains("#define ROMFS_FILE_COUNT 4ull\n"));
        assert!(cfg.contains(GENERATED_MARKER));

        // Second call must be a no-op (write-if-changed preserves file mtime)
        let idx_mtime_before = fs::metadata(build.join("romfs-index.bin"))
            .unwrap()
            .modified()
            .unwrap();
        let cfg_mtime_before = fs::metadata(build.join("romfs_config.h"))
            .unwrap()
            .modified()
            .unwrap();
        write_romfs_index(&packed, &build).expect("second write_romfs_index");
        assert_eq!(
            fs::metadata(build.join("romfs-index.bin"))
                .unwrap()
                .modified()
                .unwrap(),
            idx_mtime_before
        );
        assert_eq!(
            fs::metadata(build.join("romfs_config.h"))
                .unwrap()
                .modified()
                .unwrap(),
            cfg_mtime_before
        );

        // Placeholder must delete romfs-index.bin and emit ROMFS_MISSING 1
        write_romfs_placeholder(&build).expect("write_romfs_placeholder");
        assert!(!build.join("romfs-index.bin").exists());
        let ph = fs::read_to_string(build.join("romfs_config.h")).unwrap();
        assert!(!ph.contains('\r'));
        assert!(ph.contains("#define ROMFS_MISSING 1\n"));
    }

    #[test]
    fn test_manifest_verify_pass_missing_mismatch() {
        use sha2::{Digest, Sha256};

        let tmp = TempDir::new("manifest-verify");
        let exefs = tmp.path().join("exefs");
        fs::create_dir_all(&exefs).unwrap();
        fs::write(exefs.join("main"), b"main-payload").unwrap();
        fs::write(exefs.join("sdk"), b"wrong-payload").unwrap();

        let main_sha = hex::encode(Sha256::digest(b"main-payload"));
        let sdk_expected = hex::encode(Sha256::digest(b"expected-sdk"));
        let rtld_expected = hex::encode(Sha256::digest(b"missing-rtld"));

        let json = format!(
            r#"{{
                "short_name": "testgame",
                "exefs_sha256": {{
                    "main": "{}",
                    "sdk": "{}",
                    "rtld": "{}"
                }}
            }}"#,
            main_sha.to_uppercase(),
            sdk_expected,
            rtld_expected
        );
        let manifest = ExpectedManifest::from_json_str(&json).unwrap();
        assert_eq!(manifest.static_modules(), vec!["main", "sdk"]);

        let report = verify_exefs(&exefs, &manifest).unwrap();
        assert!(!report.is_ok());
        assert_eq!(report.entries.len(), 3);
        let by_name: std::collections::HashMap<_, _> = report
            .entries
            .iter()
            .map(|e| (e.name.as_str(), e.status))
            .collect();
        assert_eq!(by_name["main"], FileVerifyStatus::Ok);
        assert_eq!(by_name["sdk"], FileVerifyStatus::Mismatch);
        assert_eq!(by_name["rtld"], FileVerifyStatus::Missing);
        assert_eq!(report.failures().count(), 2);
    }

    /// Builds a minimal valid NUP v1 container in memory for deterministic unit testing
    /// (covering RAW, ZSTD, zero-byte files, meta TLV, and base+update overlay).
    fn build_synthetic_nup(
        raw_payload: &[u8],
        zstd_payload: &[u8],
        corrupt_sha: bool,
    ) -> Vec<u8> {
        use sha2::{Digest, Sha256};

        let zstd_compressed = zstd::bulk::compress(zstd_payload, 3).unwrap();

        // String pool: "", "exefs", "romfs", "main", "subsdk0", "empty.bin"
        let mut pool = Vec::new();
        let mut add_str = |s: &str| -> (u32, u32) {
            let off = pool.len() as u32;
            pool.extend_from_slice(s.as_bytes());
            (off, s.len() as u32)
        };
        let s_root = add_str("");
        let s_exefs = add_str("exefs");
        let s_romfs = add_str("romfs");
        let s_main = add_str("main");
        let s_subsdk0 = add_str("subsdk0");
        let s_empty = add_str("empty.bin");

        // Meta TLV block: title name + display version
        let mut meta = Vec::new();
        let title_bytes = b"Synthetic Title";
        meta.extend_from_slice(&nup::META_TITLE_NAME.to_le_bytes());
        meta.extend_from_slice(&0u16.to_le_bytes());
        meta.extend_from_slice(&(title_bytes.len() as u32).to_le_bytes());
        meta.extend_from_slice(title_bytes);
        let ver_bytes = b"1.2.3";
        meta.extend_from_slice(&nup::META_DISPLAY_VERSION.to_le_bytes());
        meta.extend_from_slice(&0u16.to_le_bytes());
        meta.extend_from_slice(&(ver_bytes.len() as u32).to_le_bytes());
        meta.extend_from_slice(ver_bytes);

        // Layout:
        // [0..0x80] superblock
        // [0x80..toc_end] TOC
        // [meta_off..meta_end] meta block
        // [blob_off (16-aligned)..] blobs
        // Dirs: 0=root, 1=exefs (children: main, subsdk0), 2=romfs (children: empty.bin)
        // Files: 0=main (RAW), 1=subsdk0 (ZSTD), 2=empty.bin (0B)
        // Children array: [3, 4, 5] (dir_count=3, so file i is 3+i)
        let dir_count: u64 = 3;
        let file_count: u64 = 3;
        let pkg_count: u32 = 1;
        let children: [u32; 3] = [3, 4, 5];

        let needed = nup::TOC_HEADER_SIZE
            + (pkg_count as usize) * nup::PACKAGE_SIZE
            + (dir_count as usize) * nup::DIR_SIZE
            + (file_count as usize) * nup::FILE_SIZE;
        let pool_off = needed + children.len() * 4;
        let toc_size = pool_off + pool.len();

        let toc_offset = nup::SUPER_SIZE as u64;
        let meta_offset = toc_offset + toc_size as u64;
        let blob_offset = (meta_offset + meta.len() as u64).div_ceil(16) * 16;

        let raw_off = blob_offset;
        let zstd_off = (raw_off + raw_payload.len() as u64).div_ceil(16) * 16;
        let file_size = zstd_off + zstd_compressed.len() as u64;

        let mut toc = Vec::with_capacity(toc_size);
        // TOC header <IIQQQQQ
        toc.extend_from_slice(&nup::TOC_MAGIC.to_le_bytes());
        toc.extend_from_slice(&pkg_count.to_le_bytes());
        toc.extend_from_slice(&dir_count.to_le_bytes());
        toc.extend_from_slice(&file_count.to_le_bytes());
        toc.extend_from_slice(&(pool_off as u64).to_le_bytes());
        toc.extend_from_slice(&(pool.len() as u64).to_le_bytes());
        toc.extend_from_slice(&0u64.to_le_bytes());

        // Package 0 (64 bytes)
        let mut pkg = [0u8; nup::PACKAGE_SIZE];
        pkg[0..8].copy_from_slice(&0x0400_1111_2222_0000u64.to_le_bytes());
        pkg[8..12].copy_from_slice(&0u32.to_le_bytes()); // root_dir
        pkg[12..16].copy_from_slice(&1u32.to_le_bytes()); // exefs_dir
        pkg[16..20].copy_from_slice(&2u32.to_le_bytes()); // romfs_dir
        pkg[20..24].copy_from_slice(&0u32.to_le_bytes()); // version
        pkg[24] = 0; // kind = base
        pkg[25] = 0; // flags
        pkg[32..40].copy_from_slice(&meta_offset.to_le_bytes());
        pkg[40..44].copy_from_slice(&(meta.len() as u32).to_le_bytes());
        toc.extend_from_slice(&pkg);

        // Dir records (3 * 24 bytes)
        let push_dir = |buf: &mut Vec<u8>, name: (u32, u32), first: u32, count: u32| {
            buf.extend_from_slice(&name.0.to_le_bytes());
            buf.extend_from_slice(&name.1.to_le_bytes());
            buf.extend_from_slice(&first.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_dir(&mut toc, s_root, 0, 0);
        push_dir(&mut toc, s_exefs, 0, 2);
        push_dir(&mut toc, s_romfs, 2, 1);

        // File records (3 * 80 bytes)
        let push_file = |buf: &mut Vec<u8>,
                         name: (u32, u32),
                         size: u64,
                         ext_off: u64,
                         ext_size: u64,
                         sha: [u8; 32],
                         codec: u8| {
            buf.extend_from_slice(&name.0.to_le_bytes());
            buf.extend_from_slice(&name.1.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&ext_off.to_le_bytes());
            buf.extend_from_slice(&ext_size.to_le_bytes());
            buf.extend_from_slice(&sha);
            buf.push(codec);
            buf.push(0); // codec_flags
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&[0u8; 12]);
        };

        let mut raw_sha: [u8; 32] = Sha256::digest(raw_payload).into();
        if corrupt_sha {
            raw_sha[0] ^= 0xFF;
        }
        let zstd_sha: [u8; 32] = Sha256::digest(zstd_payload).into();
        let empty_sha: [u8; 32] = Sha256::digest(b"").into();

        push_file(
            &mut toc,
            s_main,
            raw_payload.len() as u64,
            raw_off,
            raw_payload.len() as u64,
            raw_sha,
            CODEC_RAW,
        );
        push_file(
            &mut toc,
            s_subsdk0,
            zstd_payload.len() as u64,
            zstd_off,
            zstd_compressed.len() as u64,
            zstd_sha,
            CODEC_ZSTD,
        );
        push_file(&mut toc, s_empty, 0, 0, 0, empty_sha, CODEC_RAW);

        for c in children {
            toc.extend_from_slice(&c.to_le_bytes());
        }
        toc.extend_from_slice(&pool);
        assert_eq!(toc.len(), toc_size);

        let toc_sha: [u8; 32] = Sha256::digest(&toc).into();

        let mut image = vec![0u8; file_size as usize];
        // Superblock
        image[0..4].copy_from_slice(nup::SUPER_MAGIC);
        image[4..6].copy_from_slice(&(nup::SUPER_SIZE as u16).to_le_bytes());
        image[6..8].copy_from_slice(&1u16.to_le_bytes());
        image[8..16].copy_from_slice(&toc_offset.to_le_bytes());
        image[16..24].copy_from_slice(&(toc_size as u64).to_le_bytes());
        image[24..56].copy_from_slice(&toc_sha);
        image[56..64].copy_from_slice(&blob_offset.to_le_bytes());
        image[64..72].copy_from_slice(&file_size.to_le_bytes());
        image[72..76].copy_from_slice(&pkg_count.to_le_bytes());
        image[76..80].copy_from_slice(&0u32.to_le_bytes());

        image[toc_offset as usize..toc_offset as usize + toc_size].copy_from_slice(&toc);
        image[meta_offset as usize..meta_offset as usize + meta.len()].copy_from_slice(&meta);
        image[raw_off as usize..raw_off as usize + raw_payload.len()].copy_from_slice(raw_payload);
        image[zstd_off as usize..zstd_off as usize + zstd_compressed.len()]
            .copy_from_slice(&zstd_compressed);
        image
    }

    #[test]
    fn test_synthetic_nup_raw_zstd_empty_and_corruption_checks() {
        let tmp = TempDir::new("synthetic-nup");
        let raw_data = b"RAW NSO BINARY DATA 1234567890";
        let zstd_data = b"ZSTD COMPRESSED SUBSDK DATA REPEATED REPEATED REPEATED!!!";

        let valid_bytes = build_synthetic_nup(raw_data, zstd_data, false);
        let nup_path = tmp.path().join("valid.nup");
        fs::write(&nup_path, &valid_bytes).unwrap();

        let info = inspect_nup(&nup_path).expect("inspect synthetic nup");
        assert_eq!(info.packages.len(), 1);
        assert_eq!(info.packages[0].title_name, "Synthetic Title");
        assert_eq!(info.packages[0].display_version, "1.2.3");
        assert_eq!(info.packages[0].exefs_file_count, 2);
        assert_eq!(info.packages[0].romfs_file_count, 1);

        let out = tmp.path().join("extracted");
        let report = extract_nup(&nup_path, &out, &ExtractOptions::default()).unwrap();
        assert_eq!(report.exefs.as_ref().unwrap().extracted_files, 2);
        assert_eq!(report.romfs.as_ref().unwrap().extracted_files, 1);
        assert_eq!(fs::read(out.join("exefs/main")).unwrap(), raw_data);
        assert_eq!(fs::read(out.join("exefs/subsdk0")).unwrap(), zstd_data);
        assert_eq!(fs::read(out.join("romfs/empty.bin")).unwrap(), b"");

        // Corrupt TOC byte -> must reject on open
        let mut bad_toc = valid_bytes.clone();
        bad_toc[nup::SUPER_SIZE + 10] ^= 0x01;
        let bad_toc_path = tmp.path().join("bad_toc.nup");
        fs::write(&bad_toc_path, &bad_toc).unwrap();
        assert!(inspect_nup(&bad_toc_path).is_err());

        // Corrupt file SHA -> must reject on extract when verify_sha256=true, pass when false
        let bad_sha_bytes = build_synthetic_nup(raw_data, zstd_data, true);
        let bad_sha_path = tmp.path().join("bad_sha.nup");
        fs::write(&bad_sha_path, &bad_sha_bytes).unwrap();
        let out_bad = tmp.path().join("out_bad");
        assert!(extract_nup(&bad_sha_path, &out_bad, &ExtractOptions::default()).is_err());
        let no_verify = ExtractOptions {
            verify_sha256: false,
            ..ExtractOptions::default()
        };
        assert!(extract_nup(&bad_sha_path, &out_bad, &no_verify).is_ok());
    }

    #[test]
    fn test_romfs_index_validation_rejects_bad_manifests() {
        let dup = RomfsManifest {
            status: "pass".into(),
            source: None,
            romfs_sha256: "0".repeat(64),
            romfs_size: 16,
            files: vec![
                RomfsFileEntry { path: "a".into(), offset: 0, size: 1 },
                RomfsFileEntry { path: "a".into(), offset: 0, size: 1 },
            ],
        };
        assert!(build_romfs_index_bytes(&dup).is_err());

        let oob = RomfsManifest {
            status: "pass".into(),
            source: None,
            romfs_sha256: "0".repeat(64),
            romfs_size: 10,
            files: vec![RomfsFileEntry { path: "a".into(), offset: 8, size: 4 }],
        };
        assert!(build_romfs_index_bytes(&oob).is_err());

        let bad_path = RomfsManifest {
            status: "pass".into(),
            source: None,
            romfs_sha256: "0".repeat(64),
            romfs_size: 10,
            files: vec![RomfsFileEntry { path: "/abs".into(), offset: 0, size: 1 }],
        };
        assert!(build_romfs_index_bytes(&bad_path).is_err());
    }

    #[test]
    fn test_parity_yoshi_romfs_index_and_exefs() {
        let romfs_packed = Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\romfs_packed");
        let expected_build = Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\build\yoshi102");
        let exefs_dir = Path::new(r"C:\Games\Yoshi and the Mysterious Book PC\exefs");
        let manifest_path =
            Path::new(r"C:\Games\DKB PC\Universal-NS2-to-PC-yatmb012\tools\data\expected-yoshi102.json");

        if !romfs_packed.exists() || !expected_build.exists() || !exefs_dir.exists() || !manifest_path.exists() {
            eprintln!("SKIPPING yoshi parity test: local game files not present");
            return;
        }

        let tmp = TempDir::new("yoshi-parity");
        let idx_res = write_romfs_index(romfs_packed, tmp.path()).expect("write_romfs_index yoshi");
        let got_bin = fs::read(tmp.path().join("romfs-index.bin")).unwrap();
        let exp_bin = fs::read(expected_build.join("romfs-index.bin")).unwrap();
        assert_eq!(got_bin, exp_bin, "yoshi romfs-index.bin must be 100% byte-identical");

        let got_hdr = fs::read(tmp.path().join("romfs_config.h")).unwrap();
        let exp_hdr = fs::read(expected_build.join("romfs_config.h")).unwrap();
        assert_eq!(got_hdr, exp_hdr, "yoshi romfs_config.h must be 100% byte-identical");

        let manifest = ExpectedManifest::from_file(manifest_path).expect("load yoshi manifest");
        let verify = verify_exefs(exefs_dir, &manifest).expect("verify_exefs yoshi");
        assert!(verify.passed, "yoshi ExeFS verification failed: {:?}", verify.entries);

        eprintln!(
            "[PARITY YOSHI] index: {} files, {} bytes in {} ms (100% byte-identical); exefs: {} files, {:.1} MiB verified in {} ms",
            idx_res.file_count,
            idx_res.index_bytes_len,
            idx_res.elapsed_ms,
            verify.entries.len(),
            verify.total_bytes as f64 / (1024.0 * 1024.0),
            verify.elapsed_ms
        );
    }

    #[test]
    fn test_parity_starfox_romfs_index_and_exefs() {
        let romfs_packed = Path::new(r"C:\Games\Star Fox PC\romfs_packed");
        let expected_build = Path::new(r"C:\Games\Star Fox PC\build\starfox102");
        let exefs_dir = Path::new(r"C:\Games\Star Fox PC\exefs");
        let manifest_path =
            Path::new(r"C:\Games\Star Fox PC\sunhound-repo\tools\data\expected-starfox102.json");

        if !romfs_packed.exists() || !expected_build.exists() || !exefs_dir.exists() || !manifest_path.exists() {
            eprintln!("SKIPPING starfox parity test: local game files not present");
            return;
        }

        let tmp = TempDir::new("starfox-parity");
        let idx_res = write_romfs_index(romfs_packed, tmp.path()).expect("write_romfs_index starfox");
        let got_bin = fs::read(tmp.path().join("romfs-index.bin")).unwrap();
        let exp_bin = fs::read(expected_build.join("romfs-index.bin")).unwrap();
        assert_eq!(got_bin, exp_bin, "starfox romfs-index.bin must be 100% byte-identical");

        let got_hdr = fs::read(tmp.path().join("romfs_config.h")).unwrap();
        let exp_hdr = fs::read(expected_build.join("romfs_config.h")).unwrap();
        assert_eq!(got_hdr, exp_hdr, "starfox romfs_config.h must be 100% byte-identical");

        let manifest = ExpectedManifest::from_file(manifest_path).expect("load starfox manifest");
        let verify = verify_exefs(exefs_dir, &manifest).expect("verify_exefs starfox");
        assert!(verify.passed, "starfox ExeFS verification failed: {:?}", verify.entries);

        eprintln!(
            "[PARITY STARFOX] index: {} files, {} bytes in {} ms (100% byte-identical); exefs: {} files, {:.1} MiB verified in {} ms",
            idx_res.file_count,
            idx_res.index_bytes_len,
            idx_res.elapsed_ms,
            verify.entries.len(),
            verify.total_bytes as f64 / (1024.0 * 1024.0),
            verify.elapsed_ms
        );
    }

    #[test]
    fn test_real_nup_wonder_exefs_extract() {
        let nup_path = Path::new(r"C:\Games\Nintendo\Switch 2\ROMS\Super Mario Bros Wonder NS2\Wonder.nup");
        if !nup_path.exists() {
            eprintln!("SKIPPING Wonder.nup test: file not present");
            return;
        }

        let info = inspect_nup(nup_path).expect("inspect Wonder.nup");
        assert!(!info.packages.is_empty());

        let tmp = TempDir::new("wonder-nup");
        let opts = ExtractOptions {
            package: PackageSelect::Base,
            overlay_update: false,
            only: ExtractOnly::ExeFs,
            verify_sha256: true,
            ..ExtractOptions::default()
        };
        let report = extract_nup(nup_path, tmp.path(), &opts).expect("extract Wonder.nup exefs");
        let exefs = report.exefs.as_ref().expect("exefs stats present");
        assert!(exefs.file_count > 0);
        assert_eq!(exefs.skipped_files, 0);
        assert_eq!(exefs.extracted_files, exefs.file_count);
        assert!(tmp.path().join("exefs/main").is_file());

        // Second run must skip all already-valid files
        let report2 = extract_nup(nup_path, tmp.path(), &opts).expect("re-extract Wonder.nup exefs");
        let exefs2 = report2.exefs.as_ref().expect("exefs stats present");
        assert_eq!(exefs2.skipped_files, exefs.file_count);
        assert_eq!(exefs2.extracted_files, 0);

        eprintln!(
            "[NUP WONDER] packages={}, exefs={} files ({:.1} MiB), extract={} ms, skip-verify={} ms",
            info.packages.len(),
            exefs.file_count,
            exefs.total_bytes as f64 / (1024.0 * 1024.0),
            report.elapsed_ms,
            report2.elapsed_ms
        );
    }

    #[test]
    fn test_real_nup_dkb_overlay_update_exefs_extract() {
        let nup_path = Path::new(
            r"C:\Games\Nintendo\Switch 2\ROMS\Donkey Kong Bananza NS2\Donkey Kong Bananza + Update 3.2.0 + DLC.nup",
        );
        if !nup_path.exists() {
            eprintln!("SKIPPING DKB.nup test: file not present");
            return;
        }

        let info = inspect_nup(nup_path).expect("inspect DKB.nup");
        assert!(info.packages.len() >= 2, "expected base + update packages in DKB.nup");

        let tmp = TempDir::new("dkb-nup");
        let opts = ExtractOptions {
            package: PackageSelect::Base,
            overlay_update: true,
            only: ExtractOnly::ExeFs,
            verify_sha256: true,
            ..ExtractOptions::default()
        };
        let report = extract_nup(nup_path, tmp.path(), &opts).expect("extract DKB overlay exefs");
        assert_eq!(report.selected_packages.len(), 2, "expected base + update overlay");
        let exefs = report.exefs.as_ref().expect("exefs stats present");
        assert!(exefs.file_count > 0);
        assert!(tmp.path().join("exefs/main").is_file());

        eprintln!(
            "[NUP DKB OVERLAY] packages={}, selected={:?}, mode={:?}, exefs={} files ({:.1} MiB) in {} ms",
            info.packages.len(),
            report.selected_packages,
            report.mode,
            exefs.file_count,
            exefs.total_bytes as f64 / (1024.0 * 1024.0),
            report.elapsed_ms
        );
    }

    #[test]
    fn test_totkrfs2_direct_nup_index_roundtrip() {
        let tmp = TempDir::new("totkrfs2-direct-nup");
        let nup_path = tmp.path().join("synthetic.nup");
        let out_dir = tmp.path().join("out");
        let relink_dir = tmp.path().join("relink");

        // Synthetic NUP has romfs/empty.bin (RAW, 0B) plus let's test explicit v2 serialization for RAW + ZSTD
        let raw_payload = b"hello direct nup world!";
        let zstd_payload = b"compressed romfs payload repeated repeated repeated repeated!";
        let nup_bytes = build_synthetic_nup(raw_payload, zstd_payload, false);
        fs::write(&nup_path, &nup_bytes).unwrap();

        let res = write_romfs_index_from_nup(&nup_path, &out_dir, None)
            .expect("write_romfs_index_from_nup");
        assert_eq!(res.file_count, 1);
        assert_eq!(res.image_size, nup_bytes.len() as u64);

        let idx_bytes = fs::read(&res.index_path).unwrap();
        assert_eq!(&idx_bytes[0..8], ROMFS_INDEX_V2_MAGIC);
        let embedded = inspect_v2_index_nup_path(&res.index_path).expect("embedded nup path");
        assert!(embedded.is_file());

        let cfg_text = fs::read_to_string(&res.config_path).unwrap();
        assert!(cfg_text.contains(&format!("ROMFS_IMAGE_SIZE {}ull", nup_bytes.len())));
        assert!(cfg_text.contains(&format!("ROMFS_INDEX_SHA256 \"{}\"", res.index_sha256)));
        assert!(cfg_text.contains(&format!("ROMFS_IMAGE_SHA256 \"{}\"", res.image_sha256)));

        // Instant relink validation from existing TOTKRFS2 index
        let relink = write_romfs_config_from_existing_v2_index(&res.index_path, &relink_dir)
            .expect("relink from existing TOTKRFS2 index");
        assert_eq!(relink.file_count, res.file_count);
        assert_eq!(relink.index_sha256, res.index_sha256);
        assert_eq!(relink.image_sha256, res.image_sha256);

        // Verify explicit RAW + ZSTD row layout
        let entries = vec![
            DirectNupFileEntry {
                path: "b/raw.bin".into(),
                offset: 128,
                size: 16,
                stored_size: 16,
                codec: CODEC_RAW,
            },
            DirectNupFileEntry {
                path: "a/zstd.bin".into(),
                offset: 160,
                size: 1024,
                stored_size: 64,
                codec: CODEC_ZSTD,
            },
        ];
        let toc_sha = [0xABu8; 32];
        let v2 = build_romfs_index_v2_bytes("D:/Dumps/game.nup", 4096, &toc_sha, &entries).unwrap();
        assert_eq!(&v2[0..8], b"TOTKRFS2");
        assert_eq!(u64::from_le_bytes(v2[8..16].try_into().unwrap()), 2);
        let str_off = u64::from_le_bytes(v2[16..24].try_into().unwrap()) as usize;
        assert_eq!(str_off, ROMFS_INDEX_V2_HEADER_SIZE + 2 * ROMFS_INDEX_V2_ROW_SIZE);
        // Row 0 must be "a/zstd.bin" (sorted) with codec == 1
        let r0 = ROMFS_INDEX_V2_HEADER_SIZE;
        assert_eq!(u64::from_le_bytes(v2[r0..r0 + 8].try_into().unwrap()), 160);
        assert_eq!(u64::from_le_bytes(v2[r0 + 8..r0 + 16].try_into().unwrap()), 1024);
        assert_eq!(u64::from_le_bytes(v2[r0 + 16..r0 + 24].try_into().unwrap()), 64);
        assert_eq!(v2[r0 + 30], CODEC_ZSTD);
        // Row 1 must be "b/raw.bin" with codec == 0
        let r1 = ROMFS_INDEX_V2_HEADER_SIZE + ROMFS_INDEX_V2_ROW_SIZE;
        assert_eq!(u64::from_le_bytes(v2[r1..r1 + 8].try_into().unwrap()), 128);
        assert_eq!(v2[r1 + 30], CODEC_RAW);
    }

    #[test]
    fn test_trailing_toc_nup_and_unaligned_extents() {
        use sha2::{Digest, Sha256};
        let tmp = TempDir::new("trailing-toc-nup");
        let raw_payload = b"TRAILING TOC RAW FILE 0123456789";
        let zstd_payload = b"ZSTD PAYLOAD AT 4-BYTE ALIGNED OFFSET REPEATED REPEATED!!!";
        let zstd_compressed = zstd::bulk::compress(zstd_payload, 3).unwrap();

        let mut pool = Vec::new();
        let mut add_str = |s: &str| -> (u32, u32) {
            let off = pool.len() as u32;
            pool.extend_from_slice(s.as_bytes());
            (off, s.len() as u32)
        };
        let s_root = add_str("");
        let s_exefs = add_str("exefs");
        let s_romfs = add_str("romfs");
        let s_main = add_str("main");
        let s_data = add_str("data.bin");

        let dir_count: u64 = 3;
        let file_count: u64 = 2;
        let pkg_count: u32 = 1;
        let children: [u32; 2] = [3, 4];

        let needed = nup::TOC_HEADER_SIZE
            + (pkg_count as usize) * nup::PACKAGE_SIZE
            + (dir_count as usize) * nup::DIR_SIZE
            + (file_count as usize) * nup::FILE_SIZE;
        let pool_off = needed + children.len() * 4;
        let toc_size = pool_off + pool.len();

        // Trailing-TOC layout (mirrors Switch 2 BotW v1.9.0 .nup):
        // [0..0x80] superblock
        // [0x80..0x180] dummy stale header/region
        // [0x180..toc_offset] blobs (with 4-byte-aligned zstd extent_offset % 16 == 12!)
        // [toc_offset..file_size] hash-covered TOC at end of file
        let blob_offset: u64 = 0x180;
        let zstd_off: u64 = blob_offset + 12; // 4-byte aligned, NOT 16-byte aligned!
        let raw_off: u64 = zstd_off + zstd_compressed.len() as u64 + 3; // arbitrary offset
        let toc_offset: u64 = raw_off + raw_payload.len() as u64;
        let file_size: u64 = toc_offset + toc_size as u64;

        let mut toc = Vec::with_capacity(toc_size);
        toc.extend_from_slice(&nup::TOC_MAGIC.to_le_bytes());
        toc.extend_from_slice(&pkg_count.to_le_bytes());
        toc.extend_from_slice(&dir_count.to_le_bytes());
        toc.extend_from_slice(&file_count.to_le_bytes());
        toc.extend_from_slice(&(pool_off as u64).to_le_bytes());
        toc.extend_from_slice(&(pool.len() as u64).to_le_bytes());
        toc.extend_from_slice(&0u64.to_le_bytes());

        let mut pkg = [0u8; nup::PACKAGE_SIZE];
        pkg[0..8].copy_from_slice(&0x0400_7EF0_0011_E001u64.to_le_bytes());
        pkg[8..12].copy_from_slice(&0u32.to_le_bytes());
        pkg[12..16].copy_from_slice(&1u32.to_le_bytes());
        pkg[16..20].copy_from_slice(&2u32.to_le_bytes());
        toc.extend_from_slice(&pkg);

        let push_dir = |buf: &mut Vec<u8>, name: (u32, u32), first: u32, count: u32| {
            buf.extend_from_slice(&name.0.to_le_bytes());
            buf.extend_from_slice(&name.1.to_le_bytes());
            buf.extend_from_slice(&first.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_dir(&mut toc, s_root, 0, 0);
        push_dir(&mut toc, s_exefs, 0, 1);
        push_dir(&mut toc, s_romfs, 1, 1);

        let push_file = |buf: &mut Vec<u8>,
                         name: (u32, u32),
                         size: u64,
                         ext_off: u64,
                         ext_size: u64,
                         sha: [u8; 32],
                         codec: u8| {
            buf.extend_from_slice(&name.0.to_le_bytes());
            buf.extend_from_slice(&name.1.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&ext_off.to_le_bytes());
            buf.extend_from_slice(&ext_size.to_le_bytes());
            buf.extend_from_slice(&sha);
            buf.push(codec);
            buf.push(0);
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&[0u8; 12]);
        };
        let zstd_sha: [u8; 32] = Sha256::digest(zstd_payload).into();
        let raw_sha: [u8; 32] = Sha256::digest(raw_payload).into();
        push_file(
            &mut toc,
            s_main,
            zstd_payload.len() as u64,
            zstd_off,
            zstd_compressed.len() as u64,
            zstd_sha,
            CODEC_ZSTD,
        );
        push_file(
            &mut toc,
            s_data,
            raw_payload.len() as u64,
            raw_off,
            raw_payload.len() as u64,
            raw_sha,
            CODEC_RAW,
        );
        for c in children {
            toc.extend_from_slice(&c.to_le_bytes());
        }
        toc.extend_from_slice(&pool);
        assert_eq!(toc.len(), toc_size);

        let toc_sha: [u8; 32] = Sha256::digest(&toc).into();
        let mut image = vec![0u8; file_size as usize];
        image[0..4].copy_from_slice(nup::SUPER_MAGIC);
        image[4..6].copy_from_slice(&(nup::SUPER_SIZE as u16).to_le_bytes());
        image[6..8].copy_from_slice(&1u16.to_le_bytes());
        image[8..16].copy_from_slice(&toc_offset.to_le_bytes());
        image[16..24].copy_from_slice(&(toc_size as u64).to_le_bytes());
        image[24..56].copy_from_slice(&toc_sha);
        image[56..64].copy_from_slice(&blob_offset.to_le_bytes());
        image[64..72].copy_from_slice(&file_size.to_le_bytes());
        image[72..76].copy_from_slice(&pkg_count.to_le_bytes());
        image[76..80].copy_from_slice(&0u32.to_le_bytes());
        image[zstd_off as usize..zstd_off as usize + zstd_compressed.len()]
            .copy_from_slice(&zstd_compressed);
        image[raw_off as usize..raw_off as usize + raw_payload.len()].copy_from_slice(raw_payload);
        image[toc_offset as usize..toc_offset as usize + toc_size].copy_from_slice(&toc);

        let nup_path = tmp.path().join("trailing_toc.nup");
        fs::write(&nup_path, &image).unwrap();

        let info = inspect_nup(&nup_path).expect("trailing-TOC nup must inspect cleanly");
        assert_eq!(info.packages.len(), 1);
        assert_eq!(info.packages[0].exefs_file_count, 1);
        assert_eq!(info.packages[0].romfs_file_count, 1);

        let out = tmp.path().join("extracted");
        extract_nup(&nup_path, &out, &ExtractOptions::default())
            .expect("trailing-TOC nup with 4-byte-aligned zstd extent must extract & verify SHA-256");
        assert_eq!(fs::read(out.join("exefs/main")).unwrap(), zstd_payload);
        assert_eq!(fs::read(out.join("romfs/data.bin")).unwrap(), raw_payload);

        let idx_dir = tmp.path().join("idx");
        let idx = write_romfs_index_from_nup(&nup_path, &idx_dir, None)
            .expect("TOTKRFS2 direct-NUP index from trailing-TOC nup");
        assert_eq!(idx.file_count, 1);
    }
}
