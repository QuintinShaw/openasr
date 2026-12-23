use super::*;
use rusqlite::OpenFlags;
use std::{
    fs::{self, TryLockError},
    path::Component,
    time::{Duration, Instant},
};
const DB: &str = "archive.sqlite3";
const LOCK: &str = ".archive.lock";

pub(super) fn private_file(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.create_new(true).read(true).write(true).open(path)
}

fn check_parents(root: &Path) -> StoreResult<()> {
    for path in root
        .ancestors()
        .skip(1)
        .filter(|p| !p.as_os_str().is_empty())
    {
        // macOS exposes these system temporary roots through /private.
        #[cfg(target_os = "macos")]
        if path == Path::new("/var") || path == Path::new("/tmp") {
            continue;
        }
        match path.symlink_metadata() {
            Ok(m) if !m.is_dir() || linked(&m) => return Err(Invalid("unsafe archive parent")),
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
            _ => (),
        }
    }
    Ok(())
}
fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.is_file() && meta.nlink() != 1 {
            return true;
        }
    }
    meta.is_symlink()
}
#[cfg(windows)]
fn single_link(path: &Path) -> StoreResult<()> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, FILE_FLAG_OPEN_REPARSE_POINT, GetFileInformationByHandle,
    };
    let file = File::options()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the file handle is live and info is writable for the call.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0
        || info.nNumberOfLinks != 1
    {
        return Err(Invalid("unsafe archive file"));
    }
    Ok(())
}
fn check_dir(path: &Path) -> StoreResult<()> {
    let m = path.symlink_metadata()?;
    if !m.is_dir() || linked(&m) {
        return Err(Invalid("archive directory"));
    }
    Ok(())
}
fn remove(path: &Path) -> StoreResult<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        r => Ok(r?),
    }
}
impl Archive {
    pub(super) fn initialize(root: &Path, read_only: bool) -> StoreResult<Self> {
        if root.file_name().is_none() || root.components().any(|c| c == Component::ParentDir) {
            return Err(Invalid("dedicated directory required"));
        }
        check_parents(root)?;
        if !read_only {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            builder.create(root)?;
        }
        check_dir(root)?;
        let archive = Self {
            root: root.canonicalize()?,
            read_only,
        };
        if read_only {
            archive.connect(false)?;
        } else {
            if !archive.child(DB)?.try_exists()? && !archive.child(LOCK)?.try_exists()? {
                for entry in fs::read_dir(&archive.root)? {
                    if !matches!(entry?.file_name().to_str(), Some(DB | LOCK)) {
                        return Err(Invalid("dedicated directory required"));
                    }
                }
            }
            let _guard = archive.lock()?;
            if !archive.child(DB)?.try_exists()? {
                for entry in fs::read_dir(&archive.root)? {
                    if entry?.file_name() != LOCK {
                        return Err(Invalid("dedicated directory required"));
                    }
                }
                private_file(&archive.child(DB)?)?;
            }
            let mut db = archive.connect(true)?;
            archive.replay(&mut db)?;
            archive.recover(&mut db)?;
        }
        Ok(archive)
    }
    pub(super) fn child(&self, name: &str) -> StoreResult<PathBuf> {
        check_parents(&self.root)?;
        check_dir(&self.root)?;
        let path = self.root.join(name);
        match path.symlink_metadata() {
            Ok(m) if !m.is_file() || linked(&m) => return Err(Invalid("unsafe archive file")),
            #[cfg(windows)]
            Ok(_) => single_link(&path)?,
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
            _ => (),
        }
        Ok(path)
    }
    fn lock(&self) -> StoreResult<File> {
        if self.read_only {
            return Err(Invalid("read-only archive"));
        }
        let guard = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.child(LOCK)?)?;
        let start = Instant::now();
        loop {
            match guard.try_lock() {
                Ok(()) => return Ok(guard),
                Err(TryLockError::WouldBlock) if start.elapsed() < Duration::from_secs(5) => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(io::Error::from(e).into()),
            }
        }
    }
    pub(super) fn connect(&self, write: bool) -> StoreResult<Connection> {
        if write && self.read_only {
            return Err(Invalid("read-only archive"));
        }
        self.child("archive.sqlite3-journal")?;
        for name in ["archive.sqlite3-wal", "archive.sqlite3-shm"] {
            if self.child(name)?.try_exists()? {
                return Err(Invalid("unexpected WAL"));
            }
        }
        let flags = if write {
            OpenFlags::SQLITE_OPEN_READ_WRITE
        } else {
            OpenFlags::SQLITE_OPEN_READ_ONLY
        };
        let db =
            Connection::open_with_flags(self.child(DB)?, flags | OpenFlags::SQLITE_OPEN_NOFOLLOW)?;
        db.busy_timeout(Duration::from_secs(5))?;
        db.execute_batch(
            "PRAGMA trusted_schema=OFF; PRAGMA temp_store=MEMORY; PRAGMA foreign_keys=ON;",
        )?;
        let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        let app: i64 = db.query_row("PRAGMA application_id", [], |r| r.get(0))?;
        let fresh = write
            && version == 0
            && app == 0
            && !db.prepare("SELECT 1 FROM sqlite_schema")?.exists([])?;
        if !fresh && (version != 1 || app != 0x4f415243) {
            return Err(Invalid("archive version"));
        }
        if write {
            db.execute_batch(
                "PRAGMA journal_mode=DELETE; PRAGMA synchronous=EXTRA; PRAGMA secure_delete=ON;",
            )?;
            if fresh {
                db.execute_batch(include_str!("schema.sql"))?;
                return Ok(db);
            }
        } else {
            db.execute_batch("PRAGMA query_only=ON;")?;
        }

        Ok(db)
    }
    pub(super) fn writer(&self) -> StoreResult<(File, Connection)> {
        let guard = self.lock()?;
        let mut db = self.connect(true)?;
        self.replay(&mut db)?;
        Ok((guard, db))
    }
    pub(super) fn update<T>(
        &self,
        f: impl FnOnce(&Connection) -> StoreResult<T>,
    ) -> StoreResult<T> {
        let (_guard, mut db) = self.writer()?;
        let tx = db.transaction()?;
        let result = f(&tx)?;
        tx.commit()?;
        self.replay(&mut db)?;
        Ok(result)
    }
    fn recover(&self, db: &mut Connection) -> StoreResult<()> {
        let mut stmt = db.prepare("SELECT id,start_ms FROM segments WHERE end_ms IS NULL")?;
        let open = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        for (id, start) in open {
            let path = self.audio(&id)?;
            if path.try_exists()? {
                let mut file = File::options().read(true).write(true).open(path)?;
                match file.try_lock() {
                    Ok(()) => (),
                    Err(TryLockError::WouldBlock) => continue,
                    Err(e) => return Err(io::Error::from(e).into()),
                }
                if file.metadata()?.len() > MAX_AUDIO {
                    return Err(Invalid("audio size limit"));
                }
                let samples = codec::recover(&mut file)?;
                if samples > 0 {
                    let end = start
                        .checked_add(samples.div_ceil(16) as i64)
                        .ok_or(Invalid("audio duration"))?;
                    window(start, end)?;
                    file.sync_all()?;
                    self.sync_directory()?;
                    publish(db, &id, end)?;
                    continue;
                }
            }
            db.execute("DELETE FROM segments WHERE id=?", [id])?;
        }
        self.replay(db)
    }
    pub(super) fn sync_directory(&self) -> StoreResult<()> {
        #[cfg(unix)]
        File::open(&self.root)?.sync_all()?;
        Ok(())
    }
    fn replay(&self, db: &mut Connection) -> StoreResult<()> {
        let tx = db.transaction()?;
        let mut changed = false;
        {
            let mut stmt = tx.prepare("SELECT id FROM garbage")?;
            for id in stmt.query_map([], |r| r.get::<_, String>(0))? {
                changed = true;
                remove(&self.audio(&id?)?)?
            }
            let mut days = tx.prepare("SELECT day FROM dirty")?;
            for day in days.query_map([], |r| r.get::<_, String>(0))? {
                changed = true;
                self.markdown(&tx, &day?)?
            }
        }
        if !changed {
            return Ok(());
        }
        self.sync_directory()?;
        tx.execute_batch("DELETE FROM garbage; DELETE FROM dirty;")?;
        tx.commit()?;
        Ok(())
    }
    fn markdown(&self, db: &Connection, day: &str) -> StoreResult<()> {
        if day.len() != 10
            || !day.bytes().enumerate().all(|(i, c)| {
                if i == 4 || i == 7 {
                    c == b'-'
                } else {
                    c.is_ascii_digit()
                }
            })
        {
            return Err(Invalid("archive date"));
        }
        let path = self.child(&format!("{day}.md"))?;
        // Fixed staging name makes stale plaintext discoverable on crash replay.
        let stage = self.child(".day.tmp")?;
        remove(&stage)?;
        let mut stmt = db.prepare(
            "SELECT strftime('%H:%M:%S',start_ms/1000+offset_minutes*60,'unixepoch'),
                    track,session,speaker,text,id
             FROM segments WHERE day=? AND text IS NOT NULL ORDER BY start_ms,id",
        )?;
        let mut rows = stmt.query([day])?;
        let Some(mut row) = rows.next()? else {
            return remove(&path);
        };
        let mut out = io::BufWriter::new(private_file(&stage)?);
        writeln!(out, "# {day}\n")?;
        loop {
            let time: String = row.get(0)?;
            let track: String = row.get(1)?;
            let session: String = row.get(2)?;
            let speaker: Option<String> = row.get(3)?;
            let text: String = row.get(4)?;
            let id: String = row.get(5)?;
            writeln!(
                out,
                "## {time} · {track} · {session} · {}\n\n`{id}`\n",
                speaker.as_deref().unwrap_or("-")
            )?;
            for line in text.lines() {
                writeln!(out, "    {line}")?
            }
            writeln!(out)?;
            let Some(next) = rows.next()? else { break };
            row = next;
        }
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        crate::atomic_file::replace_file_atomically(&stage, &path)?;
        Ok(())
    }
}
