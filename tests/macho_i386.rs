//! Native analysis of 32-bit i386 Mach-O images: the thin executable, a
//! universal file holding it as a slice, and its sweep.
//!
//! The fixture is built in memory: a Mach-O 32 header with `__TEXT`,
//! `__LINKEDIT` and `__PAGEZERO` segments, an `i386` thread entry, a symbol
//! table and `LC_FUNCTION_STARTS`. `_main` at 0x1300 is `mov eax, 42; ret`;
//! `_add` at 0x1310 reads two stack words.

use std::{fs, path::PathBuf, process::Command};

use serde_json::Value;

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}

fn le32(bytes: &mut [u8], at: usize, value: u32) {
    put(bytes, at, &value.to_le_bytes());
}

fn uleb(mut value: u32) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

const VM: usize = 0x1000;
const CODE_OFFSET: usize = 0x300;
const SYMTAB_OFFSET: usize = 0x800;
const STRING_OFFSET: usize = 0x840;
const STARTS_OFFSET: usize = 0x880;
const SIZE: usize = 0x1000;

const MAIN: u32 = 0x1300;
const ADD: u32 = 0x1310;
const CALLER: u32 = 0x1320;

fn program() -> [u8; 0x40] {
    let mut code = [0x90_u8; 0x40];
    // mov eax, 42; ret
    put(&mut code, 0, &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]);
    // mov eax, [esp + 4]; add eax, [esp + 8]; ret
    put(
        &mut code,
        0x10,
        &[0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc3],
    );
    // call next (0x1325); pop eax; push 3; push 2; call add; add esp, 8; ret
    put(&mut code, 0x20, &[0xe8, 0x00, 0x00, 0x00, 0x00, 0x58]);
    put(&mut code, 0x26, &[0x68, 0x03, 0x00, 0x00, 0x00]);
    put(&mut code, 0x2b, &[0x68, 0x02, 0x00, 0x00, 0x00]);
    let next = CALLER as i32 + 0x15;
    let displacement = ADD as i32 - next;
    put(
        &mut code,
        0x30,
        &[
            0xe8,
            displacement as u8,
            (displacement >> 8) as u8,
            (displacement >> 16) as u8,
            (displacement >> 24) as u8,
        ],
    );
    put(&mut code, 0x35, &[0x83, 0xc4, 0x08, 0xc3]);
    code
}

fn segment(
    name: &[u8],
    vmaddr: u32,
    vmsize: u32,
    fileoff: u32,
    filesize: u32,
    maxprot: u32,
    initprot: u32,
    sections: &[(&[u8], &[u8], u32, u32, u32, u32, u32)],
) -> Vec<u8> {
    let mut command = vec![0_u8; 56 + 68 * sections.len()];
    let size = command.len() as u32;
    le32(&mut command, 0, 1); // LC_SEGMENT
    le32(&mut command, 4, size);
    put(&mut command, 8, name);
    le32(&mut command, 24, vmaddr);
    le32(&mut command, 28, vmsize);
    le32(&mut command, 32, fileoff);
    le32(&mut command, 36, filesize);
    le32(&mut command, 40, maxprot);
    le32(&mut command, 44, initprot);
    le32(&mut command, 48, sections.len() as u32);
    for (index, (sectname, segname, addr, size, offset, align, flags)) in
        sections.iter().enumerate()
    {
        let at = 56 + index * 68;
        put(&mut command, at, sectname);
        put(&mut command, at + 16, segname);
        le32(&mut command, at + 32, *addr);
        le32(&mut command, at + 36, *size);
        le32(&mut command, at + 40, *offset);
        le32(&mut command, at + 44, *align);
        le32(&mut command, at + 56, *flags);
    }
    command
}

/// Thin i386 Mach-O executable described by the module comment.
fn macho_i386() -> Vec<u8> {
    let code = program();
    let mut commands = Vec::new();
    commands.extend(segment(b"__PAGEZERO", 0, VM as u32, 0, 0, 0, 0, &[]));
    commands.extend(segment(
        b"__TEXT",
        VM as u32,
        0x400,
        0,
        0x400,
        5,
        5,
        &[(
            b"__text",
            b"__TEXT",
            VM as u32 + CODE_OFFSET as u32,
            code.len() as u32,
            CODE_OFFSET as u32,
            2,
            0x8000_0400,
        )],
    ));
    commands.extend(segment(
        b"__LINKEDIT",
        VM as u32 + 0x400,
        0x1000,
        SYMTAB_OFFSET as u32,
        (SIZE - SYMTAB_OFFSET) as u32,
        1,
        1,
        &[],
    ));

    // LC_SYMTAB: two nlist32 rows.
    let mut string_table = vec![0_u8];
    let mut symbols = Vec::new();
    for (name, address) in [("_main", MAIN), ("_add", ADD), ("_caller", CALLER)] {
        let strx = string_table.len() as u32;
        string_table.extend_from_slice(name.as_bytes());
        string_table.push(0);
        let mut row = vec![0_u8; 12];
        le32(&mut row, 0, strx);
        row[4] = 0x0f; // N_SECT | N_EXT
        row[5] = 1;
        le32(&mut row, 8, address);
        symbols.extend(row);
    }
    let mut symtab = vec![0_u8; 24];
    le32(&mut symtab, 0, 2);
    le32(&mut symtab, 4, 24);
    le32(&mut symtab, 8, SYMTAB_OFFSET as u32);
    le32(&mut symtab, 12, 3);
    le32(&mut symtab, 16, STRING_OFFSET as u32);
    le32(&mut symtab, 20, string_table.len() as u32);
    commands.extend(symtab);

    // LC_UNIXTHREAD, x86_THREAD_STATE32: eip is register index 10.
    let mut thread = vec![0_u8; 80];
    le32(&mut thread, 0, 5);
    le32(&mut thread, 4, 80);
    le32(&mut thread, 8, 1);
    le32(&mut thread, 12, 16);
    for (index, value) in [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (6, 0),
        (7, 0),
        (8, 0),
        (9, 0x202),
        (10, MAIN),
    ] {
        le32(&mut thread, 16 + index * 4, value);
    }
    commands.extend(thread);

    // LC_FUNCTION_STARTS: ULEB128 deltas from the __TEXT base.
    let mut starts = uleb(CODE_OFFSET as u32);
    starts.extend(uleb(ADD - MAIN));
    starts.extend(uleb(CALLER - ADD));
    starts.push(0);
    let mut function_starts = vec![0_u8; 16];
    le32(&mut function_starts, 0, 0x26);
    le32(&mut function_starts, 4, 16);
    le32(&mut function_starts, 8, STARTS_OFFSET as u32);
    le32(&mut function_starts, 12, starts.len() as u32);
    commands.extend(function_starts);

    let mut bytes = vec![0_u8; SIZE];
    le32(&mut bytes, 0, 0xfeed_face);
    le32(&mut bytes, 4, 7); // CPU_TYPE_X86
    le32(&mut bytes, 8, 3); // CPU_SUBTYPE_I386_ALL
    le32(&mut bytes, 12, 2); // MH_EXECUTE
    le32(&mut bytes, 16, 6); // ncmds
    le32(&mut bytes, 20, commands.len() as u32);
    le32(&mut bytes, 24, 0x85);
    put(&mut bytes, 28, &commands);
    put(&mut bytes, CODE_OFFSET, &code);
    put(&mut bytes, SYMTAB_OFFSET, &symbols);
    put(&mut bytes, STRING_OFFSET, &string_table);
    put(&mut bytes, STARTS_OFFSET, &starts);
    bytes
}

/// The same i386 Mach-O as slice 0 of a universal binary.
fn universal_i386() -> Vec<u8> {
    let thin = macho_i386();
    let offset = 0x1000_u32;
    let mut bytes = vec![0_u8; offset as usize];
    bytes[..4].copy_from_slice(&0xcafe_babe_u32.to_be_bytes());
    bytes[4..8].copy_from_slice(&1_u32.to_be_bytes());
    for (index, value) in [7_u32, 3, offset, thin.len() as u32, 12]
        .into_iter()
        .enumerate()
    {
        let at = 8 + index * 4;
        bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }
    bytes.extend(thin);
    bytes
}

struct Store {
    root: PathBuf,
    store: String,
}

impl Store {
    fn new(name: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zword-macho-i386-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("state")).unwrap();
        let store = root.join("store").to_str().unwrap().to_owned();
        Self { root, store }
    }

    fn run(&self, args: &[&str]) -> Value {
        let mut args = args.to_vec();
        args.extend(["--store", &self.store]);
        let output = Command::new(env!("CARGO_BIN_EXE_zword"))
            .args(&args)
            .env("ZWORD_STATE_DIR", self.root.join("state"))
            .output()
            .expect("running zword");
        let stdout = String::from_utf8_lossy(&output.stdout);
        serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
            panic!(
                "zword {args:?}: {error}: {stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            )
        })
    }

    fn write(&self, name: &str, bytes: &[u8]) -> String {
        let path = self.root.join(name);
        fs::write(&path, bytes).unwrap();
        path.to_str().unwrap().to_owned()
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The text of a pinned decompilation, joined by newlines.
fn decompiled_text(store: &Store, id: &str, address: &str, artifact: &str) -> String {
    let mut lines = Vec::new();
    let mut offset = 0_u64;
    loop {
        let offset_text = offset.to_string();
        let page = store.run(&[
            "read-decompilation",
            id,
            address,
            artifact,
            "--offset",
            &offset_text,
            "--limit",
            "128",
        ]);
        let rows = page["lines"]
            .as_array()
            .unwrap_or_else(|| panic!("{address} {artifact}: {page}"));
        lines.extend(
            rows.iter()
                .map(|line| line["text"].as_str().unwrap().to_owned()),
        );
        match page["next_offset"].as_u64() {
            Some(next) if next > offset => offset = next,
            _ => return lines.join("\n"),
        }
    }
}

#[test]
fn thin_macho_i386_decompiles_and_lifts() {
    let store = Store::new("thin");
    let path = store.write("i386.macho", &macho_i386());
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .args(["inspect", &path])
        .env("ZWORD_STATE_DIR", store.root.join("state"))
        .output()
        .expect("running zword inspect");
    let inspect: Value = serde_json::from_slice(&output.stdout).expect("inspect JSON");
    assert_eq!(inspect["image"]["format"], "macho", "{inspect}");
    assert_eq!(inspect["image"]["architecture"], "i386", "{inspect}");

    let main = store.run(&["decompile", &path, "--entry", "--detail", "full"]);
    assert_eq!(main["status"], "complete", "{main}");
    assert_eq!(main["address"], "0x1300", "{main}");
    assert_eq!(main["image_entry"]["address"], "0x1300", "{main}");
    assert_eq!(
        main["pseudocode"],
        "uint64_t main() {\n    return 0x2a;\n}\n"
    );

    let add = store.run(&["decompile", &path, "_add", "--detail", "full"]);
    assert_eq!(add["status"], "complete", "{add}");
    assert_eq!(
        add["pseudocode"],
        "uint64_t add(uint64_t stack_4, uint64_t stack_8) {\n    return *(uint32_t*)(esp + 4) + *(uint32_t*)(esp + 8);\n}\n"
    );

    let caller = store.run(&["decompile", &path, "_caller", "--detail", "full"]);
    assert_eq!(caller["status"], "complete", "{caller}");
    let text = caller["pseudocode"].as_str().unwrap();
    assert!(!text.contains("opaque memory"), "{text}");
    assert!(text.contains("add(2, 3"), "{text}");
}

#[test]
fn universal_macho_i386_slice_opens() {
    let store = Store::new("universal");
    let path = store.write("i386.fat", &universal_i386());
    let answer = store.run(&["decompile", &path, "--entry"]);
    assert_eq!(answer["status"], "complete", "{answer}");
    assert_eq!(
        answer["pseudocode"],
        "uint64_t main() {\n    return 0x2a;\n}\n"
    );

    let imported = store.run(&["import", &path]);
    let parent = imported["binary_id"].as_str().expect("binary id");
    let selected = store.run(&["macho-slice-select", parent, "0"]);
    assert_eq!(selected["status"], "complete", "{selected}");
    let slice_id = selected["binary_id"].as_str().expect("slice binary id");
    let by_id = store.run(&["decompile", slice_id, "0x1310", "--detail", "full"]);
    assert_eq!(by_id["status"], "complete", "{by_id}");
    assert_eq!(by_id["function"]["name"], "_add", "{by_id}");
    assert_eq!(
        by_id["pseudocode"],
        "uint64_t add(uint64_t stack_4, uint64_t stack_8) {\n    return *(uint32_t*)(esp + 4) + *(uint32_t*)(esp + 8);\n}\n"
    );
}

#[test]
fn macho_i386_sweep_reads_function_starts_and_matches_decompile() {
    let store = Store::new("sweep");
    let path = store.write("i386.macho", &macho_i386());
    let prepared = store.run(&["sweep-prepare", &path]);
    let id = prepared["binary_id"].as_str().expect("binary id");
    let sweep = prepared["sweep_id"].as_str().expect("sweep id");
    assert_eq!(prepared["candidate_count"], 3, "{prepared}");

    let page = store.run(&["sweep-page", id, sweep]);
    let entries = page["entries"].as_array().expect("entries");
    assert_eq!(entries.len(), 3, "{page}");
    for entry in entries {
        let evidence = entry["candidate"]["evidence"].as_array().unwrap();
        assert!(
            evidence
                .iter()
                .any(|row| row["kind"] == "macho_function_starts"),
            "{entry}"
        );
    }

    let done = store.run(&["sweep-run", id, sweep, "--all", "--workers", "1"]);
    assert_eq!(done["progress"]["pending"], 0, "{done}");
    assert_eq!(done["progress"]["complete"], 3, "{done}");

    let page = store.run(&["sweep-page", id, sweep]);
    for entry in page["entries"].as_array().expect("entries") {
        let result = &entry["result"];
        let address = format!("{:#x}", result["address"].as_u64().unwrap());
        let status = result["status"].as_str().expect("status");
        assert_eq!(status, "complete", "{entry}");
        let artifact = result["decompilation_artifact_id"]
            .as_str()
            .expect("artifact id");
        let swept = decompiled_text(&store, id, &address, artifact);
        let one = store.run(&["decompile", id, &address]);
        assert_eq!(one["status"], status, "{entry}");
        assert_eq!(
            one["pseudocode"].as_str().unwrap().trim_end(),
            swept.trim_end(),
            "{entry}"
        );
    }
}
