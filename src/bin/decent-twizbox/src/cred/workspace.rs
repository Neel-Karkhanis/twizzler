//! The credentialed workspace: files held in sealed Twizzler objects.
//!
//! The broker imports a directory into one sealed object per file (see
//! `cred::authority`) and owns the path -> object map
//! ([`crate::cred::broker::Manifest`]). The agent never gets a path from the
//! filesystem, only object ids inside a credential, and reads them through
//! the kernel's capability check.
//!
//! Object layout, shared by the broker (writer) and the agent (reader):
//!
//! - [`FileHeader`] at the object base (offset `NULLPAGE_SIZE`): the length;
//! - the file's bytes at [`FILE_DATA_OFFSET`].
//!
//! Known gap: the *original* files under the imported directory are ordinary
//! filesystem objects with permissive default protections. Sealing the
//! imported copies protects those copies; it does nothing for the originals,
//! which any compartment can still open. The agent's own tools stop using the
//! filesystem in Phase 4, but code that bypasses the tools could still reach
//! the originals.

use std::path::Path;

use anyhow::{Result, bail};
use twizzler::marker::BaseType;
use twizzler_abi::object::NULLPAGE_SIZE;
use walkdir::WalkDir;

use super::caveats::HARD_MAX_BYTES;

/// Where a file's bytes start, object-relative. One page past the header so
/// the header and data never share a page.
pub const FILE_DATA_OFFSET: usize = NULLPAGE_SIZE + 0x1000;

/// Largest file a workspace object holds: the same cap as any credential's
/// `max_bytes`.
pub const MAX_FILE_BYTES: usize = HARD_MAX_BYTES as usize;

/// At most this many files are imported, so a mistaken `--cwd` can't
/// exhaust memory.
pub const MAX_IMPORT_FILES: usize = 2000;

/// Directories never imported (and so never grantable).
const SKIP_DIRS: [&str; 6] = [".git", ".twizbox", "target", "__pycache__", ".venv", "node_modules"];

/// The header at a workspace object's base. `tag` is a random identity the
/// broker stamps in when it creates the object; the caveat routine compares
/// it with the tag in its permission entry, so the agent can't point a
/// permission for one file at a different file's object. Only the routine
/// can write a sealed file, and it never writes the tag.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct FileHeader {
    pub magic: u64,
    pub len: u64,
    pub tag_lo: u64,
    pub tag_hi: u64,
}

pub const FILE_MAGIC: u64 = 0x7477_7a62_6669_6c65; // "twzbfile"
/// Written over `magic` by the caveat routine when it deletes a file; the
/// broker reclaims the object when the task ends.
pub const DELETED_MAGIC: u64 = 0x7477_7a62_6465_6164; // "twzbdead"

impl FileHeader {
    pub fn new(len: u64, tag: u128) -> Self {
        Self { magic: FILE_MAGIC, len, tag_lo: tag as u64, tag_hi: (tag >> 64) as u64 }
    }
}

impl BaseType for FileHeader {
    fn fingerprint() -> u64 {
        FILE_MAGIC
    }
}

/// One file found under the import root.
pub struct ImportFile {
    /// Workspace-relative, '/'-separated.
    pub path: String,
    pub bytes: Vec<u8>,
}

/// Walk `root` and collect every regular file to import. Symlinks are not
/// followed; files larger than [`MAX_FILE_BYTES`] are skipped and reported in
/// the second return value.
pub fn collect_files(root: &Path) -> Result<(Vec<ImportFile>, Vec<String>)> {
    let mut files = Vec::new();
    let mut skipped = Vec::new();
    let root_len = root.components().count();
    let walker = WalkDir::new(root).follow_links(false).into_iter().filter_entry(|entry| {
        // Some Twizzler directories (/tmp, for one) list "." and ".." as entries, which
        // would be walked forever. `components` drops a ".", so its path comes up short.
        let is_dot = entry.path().components().count() != root_len + entry.depth()
            || (entry.depth() > 0 && entry.path().ends_with(".."));
        !is_dot && !(entry.depth() > 0
            && entry.file_type().is_dir()
            && SKIP_DIRS.contains(&entry.file_name().to_string_lossy().as_ref()))
    });
    for entry in walker {
        let entry = entry?;
        if !entry.file_type().is_file() {
            continue;
        }
        let rel = entry.path().strip_prefix(root).unwrap_or(entry.path());
        let path: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let path = path.join("/");
        if path.is_empty() {
            continue;
        }
        if entry.metadata().map(|m| m.len() as usize > MAX_FILE_BYTES).unwrap_or(true) {
            skipped.push(path);
            continue;
        }
        if files.len() >= MAX_IMPORT_FILES {
            bail!("more than {MAX_IMPORT_FILES} files under {}; point --cwd at a smaller directory", root.display());
        }
        let bytes = std::fs::read(entry.path())?;
        files.push(ImportFile { path, bytes });
    }
    Ok((files, skipped))
}
