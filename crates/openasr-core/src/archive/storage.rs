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
            archive.markdown_dir()?;
            archive.replay(&mut db)?;
            // A normal second-track open must not briefly exclude new recorders.
            let exclusive = if db
                .prepare("SELECT 1 FROM segments WHERE staged=1")?
                .exists([])?
            {
                archive.try_deletion_guard()?
            } else {
                None
            };
            archive.recover(&mut db, exclusive.is_some())?;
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
    fn lock_file(&self, name: &str) -> StoreResult<File> {
        if self.read_only {
            return Err(Invalid("read-only archive"));
        }
        let path = self.child(name)?;
        match private_file(&path) {
            Ok(file) => Ok(file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(File::options()
                .read(true)
                .write(true)
                .open(self.child(name)?)?),
            Err(e) => Err(e.into()),
        }
    }
    pub(super) fn recording_guard(&self) -> StoreResult<File> {
        let guard = self.lock_file(".recording.lock")?;
        guard.try_lock_shared().map_err(io::Error::from)?;
        Ok(guard)
    }
    fn try_deletion_guard(&self) -> StoreResult<Option<File>> {
        let guard = self.lock_file(".recording.lock")?;
        match guard.try_lock() {
            Ok(()) => Ok(Some(guard)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(e) => Err(io::Error::from(e).into()),
        }
    }
    pub(super) fn deletion_guard(&self) -> StoreResult<File> {
        self.try_deletion_guard()?
            .ok_or(Invalid("archive recording or erasure active"))
    }
    fn lock(&self) -> StoreResult<File> {
        let guard = self.lock_file(LOCK)?;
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
        if !fresh
            && !db
                .prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='anomalies'")?
                .exists([])?
        {
            return Err(Invalid("unsupported archive schema"));
        }
        if write {
            db.execute_batch(
                "PRAGMA journal_mode=DELETE; PRAGMA synchronous=EXTRA; PRAGMA secure_delete=ON;",
            )?;
            if fresh {
                db.execute_batch(concat!(
                    include_str!("schema.sql"),
                    include_str!("queue.sql"),
                    include_str!("frames.sql"),
                    "COMMIT;"
                ))?;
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
    // Caller owns the exclusive recording guard across recovery and publication.
    pub(super) fn reconcile_for_erase(&self) -> StoreResult<()> {
        let (_guard, mut db) = self.writer()?;
        self.recover(&mut db, true)
    }
    pub(super) fn ensure_reconciled(&self) -> StoreResult<()> {
        let db = self.connect(false)?;
        if db
            .prepare("SELECT 1 FROM segments WHERE end_ms IS NULL")?
            .exists([])?
            || self.orphans(&db, false)?
        {
            return Err(Invalid("unresolved audio prevents window erasure"));
        }
        Ok(())
    }
    fn orphans(&self, db: &Connection, record: bool) -> StoreResult<bool> {
        let mut known =
            db.prepare("SELECT 1 FROM segments WHERE id=?1 AND audio AND (?2 OR end_ms IS NULL)")?;
        let mut found = false;
        for entry in fs::read_dir(&self.root)? {
            let name = entry?.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some((id, ext @ ("opus" | "part"))) = name.rsplit_once('.') else {
                continue;
            };
            if check_id(id).is_err() || known.exists(params![id, ext == "opus"])? {
                continue;
            }
            self.child(name)?;
            found = true;
            if record {
                anomaly(db, id, "orphan")?;
            }
        }
        Ok(found)
    }
    fn recover(&self, db: &mut Connection, exclusive: bool) -> StoreResult<()> {
        if exclusive {
            db.execute("DELETE FROM segments WHERE staged=1", [])?;
            self.replay(db)?;
        }
        let mut stmt =
            db.prepare("SELECT id,start_ms,end_ms FROM segments WHERE staged=0 AND audio")?;
        let recordings = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        for (id, start, end) in recordings {
            let sealed = self.audio(&id)?;
            let exists = sealed.try_exists()?;
            if end.is_some() {
                if !exists {
                    let tx = db.transaction()?;
                    anomaly(&tx, &id, "missing")?;
                    tx.execute(
                        "UPDATE jobs SET state='failed',token=NULL,lease_ms=NULL,expires_ms=NULL
                         WHERE segment_id=? AND state NOT IN ('committed','deleted')",
                        [&id],
                    )?;
                    tx.execute("UPDATE segments SET audio=0 WHERE id=?", [&id])?;
                    // A stray .part is not proof of the missing published audio.
                    tx.execute("DELETE FROM garbage WHERE id=?", [&id])?;
                    tx.commit()?;
                }
                continue;
            }
            let part = self.part(&id)?;
            if !part.try_exists()? && !exists {
                anomaly(db, &id, "missing")?;
                db.execute("DELETE FROM segments WHERE id=?", [&id])?;
                continue;
            }
            if exists && part.try_exists()? {
                anomaly(db, &id, "ambiguous")?;
                continue;
            }
            let mut file = File::options().read(true).write(true).open(if exists {
                &sealed
            } else {
                &part
            })?;
            match file.try_lock() {
                Ok(()) => (),
                Err(TryLockError::WouldBlock) => continue,
                Err(e) => return Err(io::Error::from(e).into()),
            }
            if file.metadata()?.len() == 0 {
                drop(file);
                anomaly(db, &id, "empty")?;
                db.execute("DELETE FROM segments WHERE id=?", [&id])?;
                continue;
            }
            let samples =
                match codec::recover(&mut file).and_then(|_| codec::decode_clip(&mut file)) {
                    Ok(pcm) => pcm.len(),
                    Err(ArchiveError::Invalid(_) | ArchiveError::Codec(_)) => {
                        anomaly(db, &id, "undecodable")?;
                        continue;
                    }
                    Err(e) => return Err(e),
                };
            let Some(end) = start
                .checked_add(samples.div_ceil(16) as i64)
                .filter(|&end| window(start, end).is_ok())
            else {
                anomaly(db, &id, "timestamp")?;
                continue;
            };
            anomaly(db, &id, "recovered")?;
            if !exists {
                fs::rename(part, sealed)?;
            }
            self.sync_directory()?;
            publish(db, &id, end)?;
        }
        self.replay(db)?;
        self.orphans(db, true)?;
        Ok(())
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
                let id = id?;
                remove(&self.audio(&id)?)?;
                remove(&self.part(&id)?)?;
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
    /// Recreate daily projections from committed transcripts, never the reverse.
    pub fn rebuild_markdown(&self) -> StoreResult<()> {
        self.update(|tx| {
            tx.execute("INSERT OR IGNORE INTO dirty SELECT day FROM segments WHERE staged=0 AND text IS NOT NULL",[])?;
            Ok(())
        })
    }
    fn markdown_dir(&self) -> StoreResult<PathBuf> {
        let dir = self.root.join("markdown");
        check_parents(&dir)?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&dir) {
            Ok(()) => self.sync_directory()?,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
            Err(e) => return Err(e.into()),
        }
        check_dir(&dir)?;
        Ok(dir)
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
        let _dir = self.markdown_dir()?;
        let path = self.child(&format!("markdown/{day}.md"))?;
        // Fixed staging name makes stale plaintext discoverable on crash replay.
        let stage = self.child(".day.tmp")?;
        remove(&stage)?;
        let mut stmt = db.prepare(
            "SELECT strftime('%H:%M:%S',start_ms/1000+offset_minutes*60,'unixepoch'),
                    track,session,speaker,text,id,start_ms,end_ms,offset_minutes,audio
             FROM segments WHERE staged=0 AND day=? AND text IS NOT NULL ORDER BY start_ms,id",
        )?;
        let mut rows = stmt.query([day])?;
        let Some(mut row) = rows.next()? else {
            remove(&path)?;
            #[cfg(unix)]
            File::open(&_dir)?.sync_all()?;
            return Ok(());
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
            let start: i64 = row.get(6)?;
            let end: i64 = row.get(7)?;
            let offset: i32 = row.get(8)?;
            let audio: bool = row.get(9)?;
            writeln!(
                out,
                "## {time} · {track} · {session} · {}\n\n`{id}` · start_ms={start} end_ms={end} offset_minutes={offset} audio_available={audio}\n",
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
        #[cfg(unix)]
        File::open(&_dir)?.sync_all()?;
        Ok(())
    }
}

fn anomaly(db: &Connection, id: &str, kind: &str) -> StoreResult<()> {
    db.execute(
        "INSERT OR IGNORE INTO anomalies VALUES(?,?)",
        params![id, kind],
    )?;
    Ok(())
}
