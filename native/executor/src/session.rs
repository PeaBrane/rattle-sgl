//! One model invocation per GPU grant. Only an explicit finish exports KV.
use sgl_device::{Backend, Row, VOCAB};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
};

const WIDTH: usize = 16;
const QWEN_PAGES: usize = 80;
const NEMOTRON_LIMIT: usize = 1601;
const PLANES: usize = 56;
const PLANE_BYTES: usize = 2048;
const SLOT_BYTES: usize = PLANES * PLANE_BYTES;
const FILE_BYTES: u64 = (QWEN_PAGES * WIDTH * SLOT_BYTES) as u64;

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Qwen,
    Nemotron,
}

pub(crate) struct Session {
    kind: Kind,
    backend: Box<dyn Backend>,
    file: Option<PathBuf>,
    prefix: usize,
    position: usize,
    pages: Vec<usize>,
    open: bool,
}

impl Session {
    pub(crate) fn new(
        kind: Kind,
        backend: Box<dyn Backend>,
        file: Option<&str>,
    ) -> Result<Self, String> {
        match kind {
            Kind::Qwen => {
                if file.is_none_or(str::is_empty) {
                    return Err("Qwen requires a KV file".into());
                }
                if backend.peer_format() != 2 || backend.peer_size() != WIDTH * SLOT_BYTES {
                    return Err("incompatible Qwen KV storage".into());
                }
            }
            Kind::Nemotron if file.is_some() => {
                return Err("Nemotron requires a cold session".into());
            }
            Kind::Nemotron => {}
        }
        Ok(Self {
            kind,
            backend,
            file: file.map(PathBuf::from),
            prefix: 0,
            position: 0,
            pages: Vec::new(),
            open: true,
        })
    }

    pub(crate) fn step(
        &mut self,
        start: usize,
        pages: Vec<usize>,
        tokens: Vec<u32>,
    ) -> Result<u32, String> {
        // A failed launch may already have changed hybrid state or KV.
        if !std::mem::take(&mut self.open) {
            return Err("closed model session".into());
        }
        let first = self.position == 0;
        let (limit, chunk, vocab) = match self.kind {
            Kind::Qwen => (QWEN_PAGES * WIDTH, 128, VOCAB),
            Kind::Nemotron => (NEMOTRON_LIMIT, if first { 1024 } else { 1 }, 131072),
        };
        if start != self.position && !(first && matches!(self.kind, Kind::Qwen)) {
            return Err("noncontiguous model positions".into());
        }
        let end = start
            .checked_add(tokens.len())
            .ok_or("model span overflow")?;
        if end > limit
            || tokens.is_empty()
            || tokens.len() > chunk
            || tokens.iter().any(|&t| t >= vocab)
        {
            return Err("invalid model tokens or extent".into());
        }
        if pages.len() != end.div_ceil(WIDTH) || !pages.starts_with(&self.pages) {
            return Err("inconsistent model page table".into());
        }
        let mut seen = [false; NEMOTRON_LIMIT.div_ceil(WIDTH)];
        for &page in &pages {
            if page >= limit.div_ceil(WIDTH) || std::mem::replace(&mut seen[page], true) {
                return Err("invalid or aliased model page".into());
            }
        }
        if first {
            self.prefix = start;
            if start > 0 {
                self.transfer(&pages, 0..start, true)?;
            }
        }
        let row = Row {
            rid: 1,
            ticket: end as u64,
            start,
            pages,
            tokens,
        };
        let result = self.backend.forward(0, std::slice::from_ref(&row), &[0])?;
        let &[token] = result.as_slice() else {
            return Err("invalid model prediction count".into());
        };
        if token >= vocab {
            return Err("invalid model prediction".into());
        }
        self.pages = row.pages;
        self.position = end;
        self.open = true;
        Ok(token)
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.open) || self.position == 0 {
            return Err("empty or closed model session".into());
        }
        if self.file.is_some() {
            self.transfer(&self.pages, self.prefix..self.position, false)?;
        }
        Ok(())
    }

    fn transfer(&self, pages: &[usize], span: Range<usize>, restore: bool) -> Result<(), String> {
        let path = self.file.as_deref().ok_or("missing Qwen KV file")?;
        let mut ranges = Vec::new();
        let mut pos = span.start;
        while pos < span.end {
            let within = pos % WIDTH;
            let count = (WIDTH - within).min(span.end - pos);
            ranges.push((pages[pos / WIDTH] * WIDTH + within, count));
            pos += count;
        }
        let len = span.len() * SLOT_BYTES;
        let mut image = if restore {
            vec![0; len]
        } else {
            self.backend.read_kv(&ranges)?
        };
        if image.len() != len {
            return Err("invalid Qwen KV image length".into());
        }
        file_image(
            path,
            &ranges,
            &mut image,
            restore,
            span.start == 0 && !restore,
        )
        .map_err(|e| format!("Qwen KV file: {e}"))?;
        if restore {
            self.backend.write_kv(&ranges, &image)?;
        }
        Ok(())
    }
}

fn file_image(
    path: &Path,
    ranges: &[(usize, usize)],
    mut image: &mut [u8],
    restore: bool,
    create: bool,
) -> io::Result<()> {
    let mut file = File::options()
        .read(restore)
        .write(!restore)
        .create(create)
        .truncate(false)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || !(meta.len() == FILE_BYTES || create && meta.len() == 0) {
        return Err(io::Error::other("invalid backing file"));
    }
    if meta.len() == 0 {
        file.set_len(FILE_BYTES)?;
    }
    // The file is [physical slot][layer K/V], but staging is
    // [range][layer K/V][slot in range]. Preserve slots outside each grant.
    let mut scratch = vec![0; WIDTH * SLOT_BYTES];
    for &(slot, count) in ranges {
        let (planes, rest) = image.split_at_mut(count * SLOT_BYTES);
        image = rest;
        let slots = &mut scratch[..planes.len()];
        file.seek(SeekFrom::Start((slot * SLOT_BYTES) as u64))?;
        if restore {
            file.read_exact(slots)?;
        }
        let (records, _) = slots.as_chunks_mut::<SLOT_BYTES>();
        for (i, plane) in planes.chunks_exact_mut(count * PLANE_BYTES).enumerate() {
            let (chunks, _) = plane.as_chunks_mut::<PLANE_BYTES>();
            for (chunk, record) in chunks.iter_mut().zip(&mut *records) {
                let field = &mut record[i * PLANE_BYTES..(i + 1) * PLANE_BYTES];
                if restore {
                    chunk.copy_from_slice(field);
                } else {
                    field.copy_from_slice(chunk);
                }
            }
        }
        if !restore {
            file.write_all(slots)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    struct Backing(PathBuf);

    impl Backing {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "sgl-session-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Relaxed)
            ));
            std::fs::create_dir(&dir).unwrap();
            Self(dir.join("kv"))
        }

        fn qwen(&self, fake: Fake) -> Session {
            Session::new(Kind::Qwen, Box::new(fake), self.0.to_str()).unwrap()
        }
    }

    impl Drop for Backing {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            let _ = std::fs::remove_dir(self.0.parent().unwrap());
        }
    }

    #[derive(Default)]
    struct Fake {
        import: Vec<(usize, usize)>,
        export: Vec<(usize, usize)>,
        short_export: bool,
        restored: AtomicBool,
        reply: Option<Result<Vec<u32>, String>>,
    }

    fn image(ranges: &[(usize, usize)]) -> Vec<u8> {
        let mut data = Vec::new();
        for &(slot, count) in ranges {
            for plane in 0..PLANES {
                for i in slot..slot + count {
                    let tag = (i * PLANES + plane) as u32;
                    data.extend(tag.to_le_bytes().repeat(PLANE_BYTES / 4));
                }
            }
        }
        data
    }

    impl Backend for Fake {
        fn forward(
            &self,
            device: usize,
            rows: &[Row],
            widths: &[usize],
        ) -> Result<Vec<u32>, String> {
            assert_eq!(device, 0);
            assert_eq!(widths, [0]);
            assert_eq!(rows.len(), 1);
            assert_eq!(self.restored.load(Relaxed), !self.import.is_empty());
            self.reply
                .clone()
                .unwrap_or_else(|| Ok(vec![rows[0].tokens[0]]))
        }
        fn peer_format(&self) -> u64 {
            2
        }
        fn peer_size(&self) -> usize {
            WIDTH * SLOT_BYTES
        }
        fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<(), String> {
            assert!(!self.restored.swap(true, Relaxed));
            assert_eq!(ranges, self.import);
            assert!(bytes == image(ranges));
            Ok(())
        }
        fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
            assert_eq!(ranges, self.export);
            let mut data = image(ranges);
            if self.short_export {
                data.pop();
            }
            Ok(data)
        }
        fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<(), String> {
            unreachable!()
        }
        fn tier(&self, _: bool, _: &[(usize, usize)]) -> Result<(), String> {
            unreachable!()
        }
        fn clear(&self, _: &[(usize, usize)]) -> Result<(), String> {
            unreachable!()
        }
        fn eos(&self, _: u32) -> bool {
            unreachable!()
        }
    }

    #[test]
    fn sparse_slot_file_restores_once_and_commits_only_the_unaligned_suffix() {
        let file = Backing::new();
        let prefix = vec![(79 * WIDTH, 16), (3 * WIDTH, 3)];
        let mut first = file.qwen(Fake {
            export: prefix.clone(),
            ..Fake::default()
        });
        assert_eq!(first.step(0, vec![79, 3], vec![9; 19]).unwrap(), 9);
        assert!(!file.0.exists());
        first.finish().unwrap();
        assert!(first.finish().is_err());
        assert!(first.step(19, vec![79, 3], vec![1]).is_err());
        assert_eq!(file.0.metadata().unwrap().len(), FILE_BYTES);

        let mut second = file.qwen(Fake {
            import: prefix,
            export: vec![(51, 13), (7 * WIDTH, 3)],
            ..Fake::default()
        });
        second.step(19, vec![79, 3], vec![3; 10]).unwrap();
        second.step(29, vec![79, 3, 7], vec![4; 6]).unwrap();
        second.finish().unwrap();

        let mut host = File::open(&file.0).unwrap();
        let mut record = vec![0; SLOT_BYTES];
        for slot in [79 * WIDTH + 15, 50, 51, 63, 114] {
            host.seek(SeekFrom::Start((slot * SLOT_BYTES) as u64))
                .unwrap();
            host.read_exact(&mut record).unwrap();
            assert!(record == image(&[(slot, 1)]));
        }
        host.read_exact(&mut record).unwrap();
        assert!(record.iter().all(|&b| b == 0));
    }

    #[test]
    fn missing_short_or_aborted_cache_is_never_published() {
        let file = Backing::new();
        let mut aborted = file.qwen(Fake::default());
        aborted.step(0, vec![1], vec![3]).unwrap();
        drop(aborted);
        assert!(!file.0.exists());
        assert!(
            file.qwen(Fake::default())
                .step(1, vec![1], vec![3])
                .is_err()
        );
        std::fs::write(&file.0, b"short").unwrap();
        let mut bad = file.qwen(Fake::default());
        assert!(bad.step(1, vec![1], vec![3]).is_err());
        assert!(bad.step(0, vec![1], vec![3]).is_err());
        assert!(bad.finish().is_err());
        assert_eq!(std::fs::read(&file.0).unwrap(), b"short");
    }

    #[test]
    fn incomplete_device_export_closes_the_session_before_creating_a_file() {
        let file = Backing::new();
        let mut s = file.qwen(Fake {
            export: vec![(0, 2)],
            short_export: true,
            ..Fake::default()
        });
        s.step(0, vec![0], vec![1, 2]).unwrap();
        assert!(s.finish().is_err());
        assert!(s.step(2, vec![0], vec![3]).is_err());
        assert!(!file.0.exists());
    }

    #[test]
    fn rejects_invalid_pages_tokens_and_changed_prefix_before_reuse() {
        let file = Backing::new();
        for (pages, tokens) in [
            (vec![80], vec![1]),
            (vec![1, 1], vec![1; 17]),
            (vec![0], vec![1; 17]),
            (vec![0], vec![VOCAB]),
            (vec![0], vec![]),
            ((0..9).collect(), vec![1; 129]),
        ] {
            assert!(file.qwen(Fake::default()).step(0, pages, tokens).is_err());
        }
        let mut s = file.qwen(Fake::default());
        s.step(0, vec![0], vec![1; 16]).unwrap();
        assert!(s.step(16, vec![2, 3], vec![1]).is_err());
        assert!(s.finish().is_err());
        assert!(!file.0.exists());
    }

    fn cold(fake: Fake) -> Session {
        Session::new(Kind::Nemotron, Box::new(fake), None).unwrap()
    }

    #[test]
    fn cold_prefill_then_single_token_decode_until_context_limit() {
        let mut s = cold(Fake::default());
        s.step(0, (0..64).collect(), vec![1; 1024]).unwrap();
        for i in 1024..NEMOTRON_LIMIT {
            s.step(i, (0..=i / WIDTH).collect(), vec![131071]).unwrap();
        }
        assert!(s.step(NEMOTRON_LIMIT, (0..101).collect(), vec![1]).is_err());
        let mut s = cold(Fake::default());
        s.step(0, vec![99], vec![4, 2]).unwrap();
        s.step(2, vec![99], vec![3]).unwrap();
        s.finish().unwrap();
        assert!(s.step(3, vec![99], vec![5]).is_err());
    }

    #[test]
    fn rejects_hybrid_restart_gaps_and_bad_predictions() {
        assert!(cold(Fake::default()).step(1, vec![1], vec![1]).is_err());
        assert!(
            cold(Fake::default())
                .step(0, (0..65).collect(), vec![1; 1025])
                .is_err()
        );
        for (start, tokens) in [
            (0, vec![1]),
            (3, vec![1]),
            (2, vec![1, 2]),
            (2, vec![131072]),
        ] {
            let mut s = cold(Fake::default());
            s.step(0, vec![1], vec![1, 2]).unwrap();
            assert!(s.step(start, vec![1], tokens).is_err());
            assert!(s.step(2, vec![1], vec![1]).is_err());
        }
        for reply in [
            Err("forward failure".into()),
            Ok(vec![]),
            Ok(vec![1, 2]),
            Ok(vec![131072]),
        ] {
            let mut s = cold(Fake {
                reply: Some(reply),
                ..Fake::default()
            });
            assert!(s.step(0, vec![0], vec![1]).is_err());
            assert!(s.finish().is_err());
        }
    }
}
