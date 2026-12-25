use std::fs::File;
#[cfg(not(windows))]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::thread;

use crate::error::{Result, TandemError};
use crate::io::Extent;
use crate::memory::PinnedSlot;

const CONTEXT: &str = "ParallelRead";

pub trait ReadBuffer: Send {
    fn bytes_mut(&mut self) -> &mut [u8];
}

impl ReadBuffer for PinnedSlot {
    fn bytes_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

#[cfg(windows)]
fn read_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    file.seek_read(dst, offset)
}

#[cfg(not(windows))]
fn read_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    file.read_at(dst, offset)
}

pub fn read_exact_at(file: &File, path: &Path, offset: u64, dst: &mut [u8]) -> Result<()> {
    let mut done = 0usize;
    while done < dst.len() {
        let at = offset + done as u64;
        match read_at(file, &mut dst[done..], at) {
            Ok(0) => {
                let left = dst.len() - done;
                return Err(TandemError::invalid_input(
                    CONTEXT,
                    format!("{} ends at {at}, {left} bytes early", path.display()),
                ));
            }
            Ok(n) => done += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(io_error("ReadFile", path, at, &err)),
        }
    }
    Ok(())
}

pub fn io_error(call: &'static str, path: &Path, offset: u64, err: &std::io::Error) -> TandemError {
    TandemError::win32_io(
        call,
        path.display().to_string(),
        offset,
        err.raw_os_error().unwrap_or(0) as u32,
        err.to_string(),
    )
}

pub struct Filled<B> {
    pub extent: usize,
    pub buffer: B,
    pub outcome: Result<()>,
}

pub struct ReadLanes<B> {
    empty: Sender<(usize, B)>,
    filled: Receiver<Filled<B>>,
}

impl<B> ReadLanes<B> {
    pub fn request(&self, extent: usize, buffer: B) -> Result<()> {
        self.empty.send((extent, buffer)).map_err(|_| readers_stopped())
    }

    pub fn next(&self) -> Result<Filled<B>> {
        self.filled.recv().map_err(|_| readers_stopped())
    }
}

pub fn with_readers<B: ReadBuffer, T>(
    path: &Path,
    extents: &[Extent],
    threads: usize,
    drive: impl FnOnce(ReadLanes<B>) -> Result<T>,
) -> Result<T> {
    let readers = (0..threads.max(1))
        .map(|_| File::open(path).map_err(|err| io_error("File::open", path, 0, &err)))
        .collect::<Result<Vec<_>>>()?;
    let (empty, requests) = channel::<(usize, B)>();
    let (done, filled) = channel::<Filled<B>>();
    let requests = Mutex::new(requests);
    thread::scope(|scope| {
        for file in readers {
            let (requests, done) = (&requests, done.clone());
            scope.spawn(move || serve_reads(&file, path, extents, requests, &done));
        }
        drop(done);
        drive(ReadLanes { empty, filled })
    })
}

fn serve_reads<B: ReadBuffer>(
    file: &File,
    path: &Path,
    extents: &[Extent],
    requests: &Mutex<Receiver<(usize, B)>>,
    done: &Sender<Filled<B>>,
) {
    loop {
        let request = requests.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok((extent, mut buffer)) = request else {
            return;
        };
        let outcome = match extents.get(extent) {
            Some(extent) => read_extent(file, path, extent, buffer.bytes_mut()),
            None => Err(TandemError::invalid_input(CONTEXT, format!("no extent {extent}"))),
        };
        if done.send(Filled { extent, buffer, outcome }).is_err() {
            return;
        }
    }
}

fn read_extent(file: &File, path: &Path, extent: &Extent, buffer: &mut [u8]) -> Result<()> {
    let dst = buffer.get_mut(..extent.len).ok_or_else(|| {
        TandemError::invalid_input(CONTEXT, format!("{} bytes do not fit the read buffer", extent.len))
    })?;
    read_exact_at(file, path, extent.offset, dst)
}

fn readers_stopped() -> TandemError {
    TandemError::invalid_input(CONTEXT, "the file reader threads stopped early")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{FileSpan, plan_extents};
    use std::path::PathBuf;

    const SLOT: usize = 64 * 1024;

    impl ReadBuffer for Vec<u8> {
        fn bytes_mut(&mut self) -> &mut [u8] {
            self
        }
    }

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str, bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!("tandem_extents_{name}_{}", std::process::id()));
            std::fs::write(&path, bytes).expect("write temp file");
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len as u64).map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8).collect()
    }

    fn read_all(path: &Path, spans: &[FileSpan], buffers: usize) -> Result<Vec<Vec<u8>>> {
        let extents = plan_extents(spans, SLOT)?;
        with_readers(path, &extents, 3, |lanes| {
            let mut free = vec![vec![0u8; SLOT]; buffers];
            let (mut next, mut out) = (0, vec![Vec::new(); spans.len()]);
            for _ in 0..extents.len() {
                while next < extents.len() && let Some(buffer) = free.pop() {
                    lanes.request(next, buffer)?;
                    next += 1;
                }
                let filled = lanes.next()?;
                filled.outcome?;
                let extent = &extents[filled.extent];
                for index in extent.spans.clone() {
                    let at = (spans[index].offset - extent.offset) as usize;
                    out[index] = filled.buffer[at..at + spans[index].len].to_vec();
                }
                free.push(filled.buffer);
            }
            Ok(out)
        })
    }

    #[test]
    fn parallel_reads_return_the_exact_bytes_of_every_span() {
        let bytes = pattern(1_000_003);
        let file = TempFile::new("exact", &bytes);
        let mut spans = Vec::new();
        let mut offset = 37usize;
        while offset + 60_000 < bytes.len() {
            spans.push(FileSpan { offset: offset as u64, len: 1 + (offset * 7) % 60_000 });
            offset += spans[spans.len() - 1].len + 11;
        }
        spans.push(FileSpan { offset: bytes.len() as u64 - 5, len: 5 });

        let got = read_all(&file.0, &spans, 4).expect("read every span");
        for (span, got) in spans.iter().zip(&got) {
            let start = span.offset as usize;
            assert!(got[..] == bytes[start..start + span.len], "{span:?}");
        }
    }

    #[test]
    fn a_span_past_the_end_of_the_file_is_an_error() {
        let file = TempFile::new("short", &pattern(10_000));
        let spans = [FileSpan { offset: 6_000, len: 4_001 }];

        assert!(read_all(&file.0, &spans, 1).is_err());
    }
}
