//! Reading and writing gauge configurations.

mod binary;
mod bridge;
#[cfg(feature = "hdf5")]
mod hdf5;
mod lime;
mod nersc;

pub use binary::{read_binary, write_binary};
pub use bridge::{read_bridge_text, write_bridge_text};
#[cfg(feature = "hdf5")]
pub use hdf5::{read_hdf5, write_hdf5};
pub use lime::{read_lime, write_ildg, write_scidac};
pub use nersc::{read_nersc, write_nersc};

use crate::kernel::NLinkMatrixReals;
use crate::{Comm, Field, Gauge, Lattice, NDim};
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

#[derive(Debug)]
pub enum IoError {
    /// The file could not be read or written.
    Read(std::io::Error),
    Parse {
        index: usize,
        token: String,
    },
    Count {
        expected: usize,
        found: usize,
    },
    /// The file is not what the format says it should be.
    Format(String),
    /// The file is for another lattice.
    Lattice {
        file: [usize; NDim],
        expected: [usize; NDim],
    },
    /// The data do not have the checksum recorded in the file.
    Checksum {
        recorded: (u32, u32),
        computed: (u32, u32),
    },
    Unsupported(&'static str),
    /// The processes have different files under one name.
    Differs(String),
    /// Rank 0, the process that writes the file, failed; it has the error itself.
    Elsewhere,
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IoError::Read(e) => write!(f, "cannot read or write the file: {e}"),
            IoError::Parse { index, token } => {
                write!(f, "value {index} is not a number: {token:?}")
            }
            IoError::Count { expected, found } => {
                write!(f, "expected {expected} values, found {found}")
            }
            IoError::Format(what) => write!(f, "{what}"),
            IoError::Lattice { file, expected } => {
                write!(f, "the file holds a {file:?} lattice, not {expected:?}")
            }
            IoError::Checksum { recorded, computed } => write!(
                f,
                "checksum mismatch: the file records {:x} {:x}, its data give {:x} {:x}",
                recorded.0, recorded.1, computed.0, computed.1
            ),
            IoError::Unsupported(what) => write!(f, "not supported yet: {what}"),
            IoError::Differs(what) => write!(f, "{what}"),
            IoError::Elsewhere => write!(f, "rank 0 could not write the file"),
        }
    }
}

impl std::error::Error for IoError {}

impl From<std::io::Error> for IoError {
    fn from(e: std::io::Error) -> Self {
        IoError::Read(e)
    }
}

/// Bytes compared of each of three places of a file (`same_on_every_process`).
const COMPARED: u64 = 1 << 16;

/// The length of a file and a checksum of its first, middle and last `COMPARED` bytes.
fn fingerprint(path: &Path) -> std::io::Result<[f64; 2]> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut bytes = Vec::new();
    for start in [
        0,
        (len / 2).saturating_sub(COMPARED / 2),
        len.saturating_sub(COMPARED),
    ] {
        file.seek(SeekFrom::Start(start))?;
        (&mut file).take(COMPARED).read_to_end(&mut bytes)?;
    }
    // 48 bits, which a real holds exactly.
    Ok([len as f64, (crate::numerics::fnv1a(&bytes) >> 16) as f64])
}

/// An error on every process unless all of them find the same file under `path`: nodes may have
/// copies of their own, or an old one. Every process calls it. It compares the lengths and three
/// parts of the file, which tells two configurations apart. A file that no process can read is left
/// to the reader, whose error names the reason.
pub(crate) fn same_on_every_process(path: &Path, comm: &dyn Comm) -> Result<(), IoError> {
    if comm.size() == 1 {
        return Ok(());
    }
    let mut of_rank = vec![0.0; 2 * comm.size()];
    let mine = fingerprint(path).unwrap_or([-1.0; 2]);
    of_rank[2 * comm.rank()..][..2].copy_from_slice(&mine);
    comm.sum(&mut of_rank);
    let of_rank = of_rank.as_chunks::<2>().0;
    let Some(rank) = of_rank.iter().position(|f| *f != of_rank[0]) else {
        return Ok(());
    };
    let path = path.display();
    Err(IoError::Differs(
        match (of_rank[0][0] < 0.0, of_rank[rank][0] < 0.0) {
            (true, _) => format!("{path}: process 0 cannot read it, but process {rank} can"),
            (_, true) => format!("{path}: process {rank} cannot read it, but process 0 can"),
            _ => format!("{path}: process {rank} has another file than process 0"),
        },
    ))
}

/// A file format for gauge configurations.
pub trait GaugeFile {
    /// Read the configuration of the lattice `lat`. Every process makes this call and gets
    /// its part.
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError>;
    /// Write the configuration `u`. Every process makes this call with its part; rank 0
    /// writes the file, and all of them get the same outcome.
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError>;
}

/// The precision of the reals in a binary file. Fields in memory are double precision
/// either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilePrecision {
    Single,
    #[default]
    Double,
}

impl FilePrecision {
    /// Bytes of one real.
    pub fn bytes(self) -> usize {
        match self {
            FilePrecision::Single => 4,
            FilePrecision::Double => 8,
        }
    }
}

/// Plain text, one real per line: the text format of Bridge++.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BridgeText;

impl GaugeFile for BridgeText {
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
        read_bridge_text(path, lat)
    }
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
        write_bridge_text(path, u)
    }
}

/// Binary without a header: the binary format of Bridge++, big-endian double precision.
#[derive(Clone, Copy, Debug, Default)]
pub struct Binary;

impl GaugeFile for Binary {
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
        read_binary(path, lat)
    }
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
        write_binary(path, u)
    }
}

/// The NERSC format: a text header, then the links (see `nersc`). Written as whole matrices
/// in big-endian double precision.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Nersc;

impl GaugeFile for Nersc {
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
        read_nersc(path, lat)
    }
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
        write_nersc(path, u)
    }
}

/// The ILDG format: a LIME container with the records `ildg-format` and
/// `ildg-binary-data`. Written the way QIO writes ILDG files, with the SciDAC records and
/// the checksum next to them. Reading takes the precision from the file.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ildg {
    /// The precision to write in.
    pub precision: FilePrecision,
}

impl GaugeFile for Ildg {
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
        read_lime(path, lat)
    }
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
        write_ildg(path, u, self.precision)
    }
}

/// A lattice-color-matrix record of the SciDAC QIO library: a LIME container with the
/// record `scidac-binary-data`. Reading is the same as for `Ildg`: either kind of binary
/// record is accepted.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scidac {
    /// The precision to write in.
    pub precision: FilePrecision,
}

impl GaugeFile for Scidac {
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
        read_lime(path, lat)
    }
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
        write_scidac(path, u, self.precision)
    }
}

/// One dataset of an HDF5 file; see `hdf5` for its shape.
#[cfg(feature = "hdf5")]
#[derive(Clone, Debug)]
pub(crate) struct Hdf5 {
    /// Name of the dataset in the file.
    pub dataset: String,
}

#[cfg(feature = "hdf5")]
impl Default for Hdf5 {
    fn default() -> Self {
        Self {
            dataset: "gauge".to_string(),
        }
    }
}

#[cfg(feature = "hdf5")]
impl GaugeFile for Hdf5 {
    fn read(&self, path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
        read_hdf5(path, &self.dataset, lat)
    }
    fn write(&self, path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
        write_hdf5(path, &self.dataset, u)
    }
}

/// Reals of one link: a 3x3 complex matrix.
const LINK_REALS: usize = NLinkMatrixReals;

/// Calls `take` with every local site of `lat` and its `site_bytes` bytes in `file`, where the sites
/// of the whole lattice follow one another from `start` on, x fastest. A process reads the layers in
/// z and t that it holds a part of, one time slice at a time, so its memory does not grow with the
/// file.
fn for_local_sites(
    file: &mut (impl Read + Seek),
    start: u64,
    site_bytes: usize,
    lat: &Lattice,
    mut take: impl FnMut(usize, &[u8]),
) -> Result<(), IoError> {
    let [lx, ly, lz, _] = lat.global;
    let mut layers = vec![0u8; lx * ly * lat.local[2] * site_bytes];
    for t in lat.origin[3]..lat.origin[3] + lat.local[3] {
        let first = lx * ly * (lat.origin[2] + lz * t);
        file.seek(SeekFrom::Start(start + (first * site_bytes) as u64))
            .and_then(|_| file.read_exact(&mut layers))
            .map_err(IoError::Read)?;
        for (k, bytes) in layers.chunks_exact(site_bytes).enumerate() {
            if let Some(site) = lat.local_site(lat.global_site_coords(first + k)) {
                take(site, bytes);
            }
        }
    }
    Ok(())
}

/// Where a file is written before it is complete: beside it, so that the rename is atomic.
fn partial(path: &Path) -> std::path::PathBuf {
    let name = path
        .file_name()
        .map_or_else(|| "file".to_string(), |n| n.to_string_lossy().into_owned());
    path.with_file_name(format!(".{name}.partial"))
}

/// Write `bytes` to the file `path` beside it first and rename it when complete, as the gauge
/// files are written (`write_on_root`).
pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let unfinished = partial(path);
    let written =
        std::fs::write(&unfinished, bytes).and_then(|()| std::fs::rename(&unfinished, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&unfinished);
    }
    written
}

/// Write the file `path` on rank 0 from the parts held by all processes. Every process makes
/// this call. The file is written beside `path` (`open` gets that path) and renamed to `path`
/// when it is complete: a run stopped while writing leaves the file of before as it was.
fn write_on_root<W>(
    u: &Field<f64, Gauge>,
    path: &Path,
    open: impl FnOnce(&Path) -> Result<W, IoError>,
    mut slice: impl FnMut(&mut W, usize, &[f64]) -> Result<(), IoError>,
    close: impl FnOnce(W) -> Result<(), IoError>,
) -> Result<(), IoError> {
    let lat = u.lattice();
    let root = lat.comm.rank() == 0;
    let [lx, ly, lz, lt] = lat.global;
    let (local, origin) = (lat.local, lat.origin);
    let site_reals = NDim * LINK_REALS;
    // A line of sites along x on one process: the pieces the slices are made of.
    let line = local[0] * site_reals;

    let unfinished = partial(path);
    let mut out = if root { Some(open(&unfinished)) } else { None };
    let mut whole = if root {
        vec![0.0; lx * ly * lz * site_reals]
    } else {
        Vec::new()
    };
    let mut mine = Vec::with_capacity(local[0] * local[1] * local[2] * site_reals);
    for t in 0..lt {
        mine.clear();
        if (origin[3]..origin[3] + local[3]).contains(&t) {
            for z in 0..local[2] {
                for y in 0..local[1] {
                    for x in 0..local[0] {
                        let site = lat.site([x, y, z, t - origin[3]]);
                        for mu in 0..NDim {
                            mine.extend_from_slice(u.site(mu, site));
                        }
                    }
                }
            }
        }
        let parts = lat.comm.gather(&mine);
        if !root {
            continue;
        }
        for (rank, part) in parts.iter().enumerate() {
            let o = lat.origin_of(rank);
            for (k, piece) in part.chunks_exact(line).enumerate() {
                let (y, z) = (o[1] + k % local[1], o[2] + k / local[1]);
                let first = (o[0] + lx * (y + ly * z)) * site_reals;
                whole[first..first + line].copy_from_slice(piece);
            }
        }
        if let Some(Ok(w)) = &mut out {
            if let Err(e) = slice(w, t, &whole) {
                out = Some(Err(e));
            }
        }
    }

    let outcome = match out {
        None => Ok(()),
        Some(Ok(w)) => close(w).and_then(|()| Ok(std::fs::rename(&unfinished, path)?)),
        Some(Err(e)) => Err(e),
    };
    if root && outcome.is_err() {
        // What was written is of no use; the file of before stays.
        let _ = std::fs::remove_file(&unfinished);
    }
    let mut failed = [f64::from(u8::from(outcome.is_err()))];
    lat.comm.sum(&mut failed);
    match outcome {
        Ok(()) if failed[0] > 0.0 => Err(IoError::Elsewhere),
        outcome => outcome,
    }
}

/// A time in UTC.
pub(crate) struct Calendar {
    /// Days since 1970-01-01.
    pub days: usize,
    pub year: usize,
    /// 1 to 12.
    pub month: usize,
    pub day: usize,
    pub hour: usize,
    pub minute: usize,
    pub second: usize,
}

impl Calendar {
    pub(crate) fn now() -> Self {
        let seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Self::of(seconds as usize)
    }

    /// The time `seconds` after 1970-01-01.
    pub(crate) fn of(seconds: usize) -> Self {
        let (days, rest) = (seconds / 86_400, seconds % 86_400);
        // Days since 1970-01-01 to a date of the Gregorian calendar, counting from 1 March
        // of year 0 in eras of 400 years (146097 days).
        let shifted = days + 719_468;
        let (era, day_of_era) = (shifted / 146_097, shifted % 146_097);
        let year_of_era =
            (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let month_from_march = (5 * day_of_year + 2) / 153;
        let month = (month_from_march + 2) % 12 + 1;
        Self {
            days,
            year: year_of_era + era * 400 + usize::from(month < 3),
            month,
            day: day_of_year - (153 * month_from_march + 2) / 5 + 1,
            hour: rest / 3_600,
            minute: rest / 60 % 60,
            second: rest % 60,
        }
    }
}

#[cfg(test)]
mod calendar_tests {
    use super::Calendar;

    /// Against `date -u -d @seconds`.
    #[test]
    fn a_time_is_that_of_the_calendar() {
        for (seconds, want) in [
            (0, (1970, 1, 1, 0, 0, 0)),
            (951_782_399, (2000, 2, 28, 23, 59, 59)),
            (951_782_400, (2000, 2, 29, 0, 0, 0)),
            (1_798_761_599, (2026, 12, 31, 23, 59, 59)),
        ] {
            let c = Calendar::of(seconds);
            assert_eq!((c.year, c.month, c.day, c.hour, c.minute, c.second), want);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gauge::random_gauge;
    use crate::{local_part, LocalComm};
    use std::path::PathBuf;

    const GLOBAL: [usize; NDim] = [4, 6, 4, 8];
    /// Process grids that split the lattice in every direction, alone and together.
    const GRIDS: [[usize; NDim]; 5] = [
        [2, 1, 1, 1],
        [1, 3, 1, 1],
        [1, 1, 2, 4],
        [2, 3, 1, 2],
        [2, 2, 2, 2],
    ];

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ruttice_io_parts_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// `name` in a directory of its own for `run`: files that hold their own name (the
    /// logical file name of ILDG) are then the same bytes.
    fn scratch_in(run: &str, name: &str) -> PathBuf {
        let path = scratch(run).join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        path
    }

    /// The bytes of a file with the date of the SciDAC record blanked out: it is the time
    /// of writing. The date always has the same length, so nothing else moves.
    fn without_date(path: &Path) -> Vec<u8> {
        let mut bytes = std::fs::read(path).unwrap();
        let find = |b: &[u8], what: &[u8]| b.windows(what.len()).position(|w| w == what);
        if let Some(open) = find(&bytes, b"<date>") {
            let close = open + find(&bytes[open..], b"</date>").unwrap();
            bytes[open..close].fill(b'-');
        }
        bytes
    }

    /// Write the same configuration on one process and on several grids: the files are the
    /// same bytes, and every one of them reads back on another grid as the one-process file
    /// does (for the binary formats this checks the SciDAC checksum as well).
    fn same_file_on_every_grid<F: GaugeFile + Sync>(name: &str, format: &F, bytewise: bool) {
        let whole_lat = Lattice::single_node(GLOBAL);
        let mut whole = random_gauge(&whole_lat, 4242);
        // A negative zero must come through the gather with its sign.
        whole.site_mut(2, 17)[5] = -0.0;
        let reference = scratch_in("1", name);
        format.write(&reference, &whole).unwrap();
        let read_whole = format.read(&reference, &whole_lat).unwrap();

        for grid in GRIDS {
            let [a, b, c, d] = grid;
            let path = scratch_in(&format!("{a}{b}{c}{d}"), name);
            let results = LocalComm::run(GLOBAL, grid, |lat| {
                format
                    .write(&path, &local_part(&whole, &lat))
                    .map_err(|e| e.to_string())
            });
            assert!(
                results.iter().all(Result::is_ok),
                "{name} on {grid:?}: {results:?}"
            );
            if bytewise {
                assert!(
                    without_date(&path) == without_date(&reference),
                    "{name}: the file written on {grid:?} differs from the one of one process"
                );
            }
            // Read back on a grid that splits the lattice differently.
            let other = if grid == [2, 2, 2, 2] {
                [1, 3, 2, 1]
            } else {
                [2, 2, 2, 2]
            };
            LocalComm::run(GLOBAL, other, |lat| {
                let back = format.read(&path, &lat).unwrap();
                let expected = local_part(&read_whole, &lat);
                let same = back
                    .as_slice()
                    .iter()
                    .zip(expected.as_slice())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{name} written on {grid:?}, read on {other:?}");
            });
            let _ = std::fs::remove_file(path);
        }
        let _ = std::fs::remove_file(reference);
    }

    #[test]
    fn bridge_text_on_several_processes() {
        same_file_on_every_grid("bridge", &BridgeText, true);
    }

    #[test]
    fn binary_on_several_processes() {
        same_file_on_every_grid("binary", &Binary, true);
    }

    #[test]
    fn nersc_on_several_processes() {
        same_file_on_every_grid("nersc", &Nersc, true);
    }

    #[test]
    fn ildg_on_several_processes() {
        for (name, precision) in [
            ("ildg_d", FilePrecision::Double),
            ("ildg_f", FilePrecision::Single),
        ] {
            same_file_on_every_grid(name, &Ildg { precision }, true);
        }
        // The logical file name, which Grid's reader asks for.
        let path = scratch("ildg_lfn.lime");
        let u = random_gauge(&Lattice::single_node(GLOBAL), 3);
        Ildg {
            precision: FilePrecision::Double,
        }
        .write(&path, &u)
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let has = |what: &[u8]| bytes.windows(what.len()).any(|w| w == what);
        assert!(has(b"ildg-data-lfn") && has(b"ildg_lfn.lime"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn scidac_on_several_processes() {
        for (name, precision) in [
            ("scidac_d", FilePrecision::Double),
            ("scidac_f", FilePrecision::Single),
        ] {
            same_file_on_every_grid(name, &Scidac { precision }, true);
        }
    }

    #[cfg(feature = "hdf5")]
    #[test]
    fn hdf5_on_several_processes() {
        same_file_on_every_grid("hdf5", &Hdf5::default(), true);
    }

    /// The checksum written on several processes is the one of the data: flipping one bit
    /// of the links makes reading fail.
    #[test]
    fn checksum_written_on_several_processes_guards_the_data() {
        let whole = random_gauge(&Lattice::single_node(GLOBAL), 77);
        let path = scratch("checksum");
        LocalComm::run(GLOBAL, [2, 3, 1, 2], |lat| {
            Scidac::default()
                .write(&path, &local_part(&whole, &lat))
                .unwrap()
        });
        let lat = Lattice::single_node(GLOBAL);
        assert!(Scidac::default().read(&path, &lat).is_ok());
        let mut bytes = std::fs::read(&path).unwrap();
        let name: &[u8] = b"scidac-binary-data";
        let header = bytes.windows(name.len()).position(|w| w == name).unwrap();
        // The data follow the 128 bytes of the name field; flip a bit well inside them.
        bytes[header + 128 + 1000] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            Scidac::default().read(&path, &lat),
            Err(IoError::Checksum { .. })
        ));
        let _ = std::fs::remove_file(path);
    }

    /// A file is complete or not there: written beside its name and renamed when done, so that
    /// a write that fails leaves the file of before as it was, and one that succeeds leaves
    /// nothing beside it.
    #[test]
    fn a_failed_write_leaves_the_file_of_before() {
        let lat = Lattice::single_node(GLOBAL);
        let (old, new) = (random_gauge(&lat, 1), random_gauge(&lat, 2));
        let path = scratch("atomic").join("conf.bin");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        Binary.write(&path, &old).unwrap();
        // The place of the unfinished file taken by a directory: writing fails at the start.
        let unfinished = partial(&path);
        std::fs::create_dir_all(&unfinished).unwrap();
        assert!(Binary.write(&path, &new).is_err());
        assert_eq!(Binary.read(&path, &lat).unwrap().as_slice(), old.as_slice());
        std::fs::remove_dir(&unfinished).unwrap();
        Binary.write(&path, &new).unwrap();
        assert_eq!(Binary.read(&path, &lat).unwrap().as_slice(), new.as_slice());
        assert!(!unfinished.exists());
        let _ = std::fs::remove_file(path);
    }

    /// When rank 0 cannot write, every process returns an error (rank 0 its own), so that
    /// none of them goes on alone.
    #[test]
    fn every_process_hears_that_writing_failed() {
        let whole = random_gauge(&Lattice::single_node(GLOBAL), 5);
        let path = scratch("no_such_directory").join("conf");
        let results = LocalComm::run(GLOBAL, [1, 1, 2, 2], |lat| {
            BridgeText.write(&path, &local_part(&whole, &lat))
        });
        assert!(matches!(results[0], Err(IoError::Read(_))));
        for r in &results[1..] {
            assert!(matches!(r, Err(IoError::Elsewhere)));
        }
    }

    type Writer = fn(&Path, &Field<f64, Gauge>) -> Result<(), IoError>;
    type Reader = fn(&Path, &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError>;

    /// Each process reads its own part of every format, with a cut in every direction once.
    #[test]
    fn several_processes_read_the_links_of_one() {
        let whole = Lattice::single_node([4, 4, 4, 4]);
        let u = crate::gauge::random_gauge(&whole, 11);
        let formats: [(&str, Writer, Reader); 3] = [
            ("text", write_bridge_text, read_bridge_text),
            ("binary", write_binary, read_binary),
            ("nersc", write_nersc, read_nersc),
        ];
        for (name, write, read) in formats {
            let path = std::env::temp_dir()
                .join(format!("ruttice_io_cut_{name}_{}.dat", std::process::id()));
            write(&path, &u).unwrap();
            for grid in [[2, 1, 1, 2], [1, 2, 2, 1]] {
                crate::comm::LocalComm::run([4, 4, 4, 4], grid, |lat| {
                    let part = read(&path, &lat).unwrap();
                    for site in 0..lat.num_sites() {
                        let there = whole.local_site(lat.global_coords(site)).unwrap();
                        for mu in 0..NDim {
                            assert_eq!(part.site(mu, site), u.site(mu, there), "{name}");
                        }
                    }
                });
            }
            let _ = std::fs::remove_file(path);
        }
    }
}
