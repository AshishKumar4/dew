//! Native pure-Rust ELF64 CUBIN `.nv.info` parser and `nvdisasm` SASS auditor.

use std::path::Path;
use std::process::Command;

use rime_fs::PrivateTempDir;

use crate::PtxError;

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_CUDA: u16 = 190;

// `.nv.info` attribute formats (`EIFMT_*`).
const EIFMT_NVAL: u8 = 0x01;
const EIFMT_BVAL: u8 = 0x02;
const EIFMT_HVAL: u8 = 0x03;
const EIFMT_SVAL: u8 = 0x04;

// `.nv.info` attribute codes (`EIATTR_*`).
const EIATTR_MAX_THREADS: u8 = 0x05;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_REGCOUNT: u8 = 0x2f;

/// Structured per-kernel resource metadata extracted directly from CUBIN ELF64 `.nv.info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelCubinInfo {
    pub name: String,
    /// True iff the CUBIN contains a non-empty executable `SHT_PROGBITS | SHF_EXECINSTR`
    /// `.text.<name>` section (not merely `.nv.info` resource metadata).
    pub has_text: bool,
    pub registers: u32,
    pub has_regcount: bool,
    pub frame_bytes: u32,
    pub min_stack_bytes: u32,
    pub static_smem_bytes: u32,
    pub max_threads: Option<(u32, u32, u32)>,
}

/// Top-level inspection summary of an assembled CUBIN binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubinInfo {
    pub elf_flags: u32,
    pub kernels: Vec<KernelCubinInfo>,
}

/// Decoded SASS audit findings from `nvdisasm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SassAudit {
    pub local_loads: u32,
    pub local_stores: u32,
    pub uses_tmem: bool,
    pub setmaxnreg_ops: u32,
    pub wgmma_ops: u32,
    pub tcgen05_ops: u32,
}

impl SassAudit {
    pub const fn has_spills(&self) -> bool {
        self.local_loads > 0 || self.local_stores > 0
    }
}

/// Parses an ELF64 CUDA CUBIN directly in Rust to extract `.nv.info` register, frame, stack,
/// thread, and static shared-memory counts.
pub fn inspect_cubin(bytes: &[u8]) -> Result<CubinInfo, PtxError> {
    if bytes.len() < 64 {
        return Err(PtxError::InvalidCubin("file shorter than ELF64 header".into()));
    }
    if &bytes[0..4] != ELF_MAGIC {
        return Err(PtxError::InvalidCubin("missing ELF magic".into()));
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err(PtxError::InvalidCubin(
            "expected 64-bit little-endian ELF".into(),
        ));
    }
    let e_machine = read_u16(bytes, 18)?;
    if e_machine != EM_CUDA {
        return Err(PtxError::InvalidCubin(format!(
            "expected EM_CUDA (190), found e_machine={e_machine}"
        )));
    }
    let e_shoff = read_u64(bytes, 40)? as usize;
    let e_flags = read_u32(bytes, 48)?;
    let e_shentsize = read_u16(bytes, 58)? as usize;
    let e_shnum = read_u16(bytes, 60)? as usize;
    let e_shstrndx = read_u16(bytes, 62)? as usize;

    if e_shentsize < 64 || e_shnum == 0 {
        return Err(PtxError::InvalidCubin("invalid ELF64 section table".into()));
    }
    let sh_table_end = e_shoff
        .checked_add(e_shentsize.saturating_mul(e_shnum))
        .ok_or_else(|| PtxError::InvalidCubin("section table offset overflow".into()))?;
    if sh_table_end > bytes.len() || e_shstrndx >= e_shnum {
        return Err(PtxError::InvalidCubin("section table out of bounds".into()));
    }

    struct Section {
        name_off: usize,
        sh_type: u32,
        sh_flags: u64,
        offset: usize,
        size: usize,
        sh_link: u32,
        sh_info: u32,
        sh_entsize: usize,
    }

    let mut sections = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let base = e_shoff + i * e_shentsize;
        sections.push(Section {
            name_off: read_u32(bytes, base)? as usize,
            sh_type: read_u32(bytes, base + 4)?,
            sh_flags: read_u64(bytes, base + 8)?,
            offset: read_u64(bytes, base + 24)? as usize,
            size: read_u64(bytes, base + 32)? as usize,
            sh_link: read_u32(bytes, base + 40)?,
            sh_info: read_u32(bytes, base + 44)?,
            sh_entsize: read_u64(bytes, base + 56)? as usize,
        });
    }

    let shstr_sec = &sections[e_shstrndx];
    let shstr = slice_checked(bytes, shstr_sec.offset, shstr_sec.size)?;

    fn read_cstr(table: &[u8], off: usize) -> &str {
        if off >= table.len() {
            return "";
        }
        let tail = &table[off..];
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        std::str::from_utf8(&tail[..end]).unwrap_or("")
    }
    let section_name = |off: usize| -> &str { read_cstr(shstr, off) };

    // Parse `.symtab` (`SHT_SYMTAB = 2`) + its linked `.strtab` so global `.nv.info` entries
    // keyed by `(u32 sym_idx, u32 value)` resolve to the exact kernel symbol name.
    const SHT_SYMTAB: u32 = 2;
    let mut sym_names: Vec<String> = Vec::new();
    if let Some(symtab) = sections.iter().find(|s| s.sh_type == SHT_SYMTAB) {
        let entsize = if symtab.sh_entsize >= 24 { symtab.sh_entsize } else { 24 };
        let strtab_bytes = sections
            .get(symtab.sh_link as usize)
            .and_then(|s| slice_checked(bytes, s.offset, s.size).ok())
            .unwrap_or(&[]);
        let sym_bytes = slice_checked(bytes, symtab.offset, symtab.size)?;
        let count = sym_bytes.len() / entsize;
        sym_names.reserve(count);
        for idx in 0..count {
            let st_name = read_u32(sym_bytes, idx * entsize)? as usize;
            sym_names.push(read_cstr(strtab_bytes, st_name).to_string());
        }
    }

    // Map kernel name -> static shared bytes from `.nv.shared.<name>` and `.text.<name>` fallback regs.
    let mut static_smem: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut text_regs: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut kernels: std::collections::BTreeMap<String, KernelCubinInfo> =
        std::collections::BTreeMap::new();

    const SHT_PROGBITS: u32 = 1;
    const SHF_EXECINSTR: u64 = 0x4;

    for sec in &sections {
        let name = section_name(sec.name_off);
        if let Some(kname) = name.strip_prefix(".nv.shared.") {
            static_smem.insert(kname.to_string(), sec.size as u32);
        } else if let Some(kname) = name.strip_prefix(".text.") {
            let is_exec_progbits = sec.sh_type == SHT_PROGBITS
                && (sec.sh_flags & SHF_EXECINSTR) != 0
                && sec.size > 0;
            if is_exec_progbits {
                // Verify the executable text payload lies within the CUBIN buffer.
                let _ = slice_checked(bytes, sec.offset, sec.size)?;
            }
            let regs = sec.sh_info >> 24;
            text_regs.insert(kname.to_string(), regs);
            let entry = kernels.entry(kname.to_string()).or_insert_with(|| KernelCubinInfo {
                name: kname.to_string(),
                has_text: false,
                registers: regs,
                has_regcount: false,
                frame_bytes: 0,
                min_stack_bytes: 0,
                static_smem_bytes: 0,
                max_threads: None,
            });
            if is_exec_progbits {
                entry.has_text = true;
            }
        }
    }

    // Parse BOTH global `.nv.info` (where CUDA 12/13 `ptxas` places symbol-indexed `EIATTR_REGCOUNT`
    // and `EIATTR_FRAME_SIZE`) AND per-kernel `.nv.info.<func>` sections.
    for sec in &sections {
        let name = section_name(sec.name_off);
        let section_kernel = if name == ".nv.info" {
            None
        } else if let Some(kname) = name.strip_prefix(".nv.info.") {
            Some(kname)
        } else {
            continue;
        };
        let data = slice_checked(bytes, sec.offset, sec.size)?;

        let mut pos = 0usize;
        while pos + 4 <= data.len() {
            let fmt = data[pos];
            let attr = data[pos + 1];
            let val_or_len = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            pos += 4;
            match fmt {
                EIFMT_NVAL | EIFMT_BVAL | EIFMT_HVAL => {}
                EIFMT_SVAL => {
                    let sz = val_or_len as usize;
                    if pos + sz > data.len() {
                        break;
                    }
                    let payload = &data[pos..pos + sz];
                    pos += sz;

                    // Resolve target kernel: per-section name first, else symbol table index in payload[0..4].
                    let resolved_name: Option<String> = if let Some(k) = section_kernel {
                        Some(k.to_string())
                    } else if payload.len() >= 8 {
                        let sym_idx = read_u32(payload, 0)? as usize;
                        sym_names
                            .get(sym_idx)
                            .filter(|s| !s.is_empty())
                            .cloned()
                            .or_else(|| {
                                if kernels.len() == 1 {
                                    kernels.keys().next().cloned()
                                } else if kernels.is_empty() {
                                    Some(String::new())
                                } else {
                                    None
                                }
                            })
                    } else {
                        None
                    };

                    let Some(kname) = resolved_name else {
                        continue;
                    };
                    let entry = kernels.entry(kname.clone()).or_insert_with(|| KernelCubinInfo {
                        name: kname.clone(),
                        has_text: false,
                        registers: text_regs.get(&kname).copied().unwrap_or(0),
                        has_regcount: false,
                        frame_bytes: 0,
                        min_stack_bytes: 0,
                        static_smem_bytes: 0,
                        max_threads: None,
                    });

                    match attr {
                        EIATTR_REGCOUNT if payload.len() >= 8 => {
                            entry.registers = entry.registers.max(read_u32(payload, 4)?);
                            entry.has_regcount = true;
                        }
                        EIATTR_FRAME_SIZE if payload.len() >= 8 => {
                            entry.frame_bytes = entry.frame_bytes.max(read_u32(payload, 4)?);
                        }
                        EIATTR_MIN_STACK_SIZE if payload.len() >= 8 => {
                            entry.min_stack_bytes = entry.min_stack_bytes.max(read_u32(payload, 4)?);
                        }
                        EIATTR_MAX_THREADS if payload.len() >= 12 => {
                            entry.max_threads = Some((
                                read_u32(payload, 0)?,
                                read_u32(payload, 4)?,
                                read_u32(payload, 8)?,
                            ));
                        }
                        _ => {}
                    }
                }
                _ => break,
            }
        }
    }

    for (kname, info) in &mut kernels {
        if let Some(&smem) = static_smem.get(kname) {
            info.static_smem_bytes = smem;
        }
    }

    Ok(CubinInfo {
        elf_flags: e_flags,
        kernels: kernels.into_values().collect(),
    })
}

/// Runs `nvdisasm` on a CUBIN binary and extracts structured SASS findings.
pub fn audit_sass(
    cubin: &[u8],
    nvdisasm_path: &Path,
    scratch_dir: &Path,
) -> Result<SassAudit, PtxError> {
    let work_dir =
        PrivateTempDir::new_in(scratch_dir, "dew-disasm").map_err(|err| PtxError::Io {
            path: scratch_dir.display().to_string(),
            source: std::io::Error::other(err.to_string()),
        })?;
    let cubin_path = work_dir.path().join("kernel.cubin");
    std::fs::write(&cubin_path, cubin).map_err(|source| PtxError::Io {
        path: cubin_path.display().to_string(),
        source,
    })?;

    let output = Command::new(nvdisasm_path)
        .arg(&cubin_path)
        .output()
        .map_err(|source| PtxError::ToolSpawn {
            tool: "nvdisasm",
            path: nvdisasm_path.display().to_string(),
            source,
        })?;
    drop(work_dir);
    if !output.status.success() {
        return Err(PtxError::DisasmFailed {
            code: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    let listing = String::from_utf8_lossy(&output.stdout);
    Ok(parse_sass_listing(&listing))
}

/// Scans decoded SASS instruction text for spills and Hopper/Blackwell tensor ops.
pub fn parse_sass_listing(listing: &str) -> SassAudit {
    let mut audit = SassAudit {
        local_loads: 0,
        local_stores: 0,
        uses_tmem: false,
        setmaxnreg_ops: 0,
        wgmma_ops: 0,
        tcgen05_ops: 0,
    };
    for line in listing.lines() {
        let trimmed = line.trim();
        // SASS instruction lines contain an opcode token (possibly preceded by `@P0` predicate).
        for token in trimmed.split_whitespace() {
            let op = token.trim_end_matches(';');
            if op == "LDL" || op.starts_with("LDL.") {
                audit.local_loads += 1;
            } else if op == "STL" || op.starts_with("STL.") {
                audit.local_stores += 1;
            } else if op.starts_with("USETMAXREG") || op.starts_with("SETMAXREG") {
                audit.setmaxnreg_ops += 1;
            } else if op.starts_with("GMMA") || op.starts_with("HGMMA") || op.starts_with("QGMMA") || op.starts_with("WARPGROUP.") {
                audit.wgmma_ops += 1;
            } else if op.starts_with("UTC") || op.starts_with("LDTM") || op.starts_with("STTM") {
                audit.tcgen05_ops += 1;
                audit.uses_tmem = true;
            }
        }
    }
    audit
}

fn slice_checked(bytes: &[u8], off: usize, len: usize) -> Result<&[u8], PtxError> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| PtxError::InvalidCubin("section slice overflow".into()))?;
    bytes
        .get(off..end)
        .ok_or_else(|| PtxError::InvalidCubin("section slice out of bounds".into()))
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, PtxError> {
    let s = slice_checked(bytes, off, 2)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, PtxError> {
    let s = slice_checked(bytes, off, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64, PtxError> {
    let s = slice_checked(bytes, off, 8)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_corrupt_elf_magic() {
        assert!(inspect_cubin(b"NOT_AN_ELF_FILE_AT_ALL").is_err());
    }

    #[test]
    fn inspects_symtab_free_nv_info_only_cubin_and_tracks_has_regcount() {
        let names = b"\0.shstrtab\0.nv.info\0";
        let mut info = Vec::new();
        // EIATTR_REGCOUNT (0x2f) = 168, EIATTR_FRAME_SIZE (0x11) = 344
        for (attr, val) in [(EIATTR_REGCOUNT, 168u32), (EIATTR_FRAME_SIZE, 344u32)] {
            info.extend_from_slice(&[EIFMT_SVAL, attr]);
            info.extend_from_slice(&8u16.to_le_bytes());
            info.extend_from_slice(&0u32.to_le_bytes());
            info.extend_from_slice(&val.to_le_bytes());
        }
        let sections_at = (64 + names.len() + info.len()) as u64;
        let mut elf = Vec::new();
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01");
        elf.extend_from_slice(&[0u8; 9]);
        elf.extend_from_slice(&2u16.to_le_bytes()); // e_type
        elf.extend_from_slice(&EM_CUDA.to_le_bytes()); // e_machine
        elf.extend_from_slice(&1u32.to_le_bytes()); // e_version
        elf.extend_from_slice(&0u64.to_le_bytes()); // e_entry
        elf.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
        elf.extend_from_slice(&sections_at.to_le_bytes()); // e_shoff
        elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
        elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
        elf.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
        elf.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf.extend_from_slice(&3u16.to_le_bytes()); // e_shnum
        elf.extend_from_slice(&1u16.to_le_bytes()); // e_shstrndx
        elf.extend_from_slice(names);
        elf.extend_from_slice(&info);
        let push_shdr = |buf: &mut Vec<u8>, name: u32, ty: u32, off: u64, sz: u64, align: u64| {
            buf.extend_from_slice(&name.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&sz.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&align.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        };
        push_shdr(&mut elf, 0, 0, 0, 0, 0);
        push_shdr(&mut elf, 1, 3, 64, names.len() as u64, 1);
        push_shdr(&mut elf, 11, 0x7000_0000, (64 + names.len()) as u64, info.len() as u64, 4);

        let parsed = inspect_cubin(&elf).unwrap();
        assert_eq!(parsed.kernels.len(), 1);
        assert!(parsed.kernels[0].has_regcount);
        assert_eq!(parsed.kernels[0].registers, 168);
        assert_eq!(parsed.kernels[0].frame_bytes, 344);

        // Mutate the EIATTR_REGCOUNT tag to EIATTR_MIN_STACK_SIZE (0x12) so no regcount exists.
        let mut no_reg = elf;
        let info_start = 64 + names.len();
        no_reg[info_start + 1] = EIATTR_MIN_STACK_SIZE;
        let parsed_no_reg = inspect_cubin(&no_reg).unwrap();
        assert_eq!(parsed_no_reg.kernels.len(), 1);
        assert!(!parsed_no_reg.kernels[0].has_regcount);
        assert_eq!(parsed_no_reg.kernels[0].min_stack_bytes, 168);
        assert_eq!(parsed_no_reg.kernels[0].frame_bytes, 344);
    }

    #[test]
    fn sass_parser_detects_spills_and_tensor_ops() {
        let sample = "/*0010*/ LDL.E R4, [R1+0x8] ;\n/*0020*/ STL.E [R1+0x10], R4 ;\n/*0030*/ UTCMMA.16816 R0 ;\n";
        let audit = parse_sass_listing(sample);
        assert_eq!(audit.local_loads, 1);
        assert_eq!(audit.local_stores, 1);
        assert!(audit.has_spills());
        assert!(audit.uses_tmem);
        assert_eq!(audit.tcgen05_ops, 1);
    }
}
