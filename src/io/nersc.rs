//! The NERSC (Gauge Connection) format: a text header between `BEGIN_HEADER` and `END_HEADER`,
//! then the links, the site outermost with x running fastest, then the direction, then the
//! matrix row by row. `4D_SU3_GAUGE_3x3` holds whole matrices, `4D_SU3_GAUGE` their first two
//! rows. The header's checksum is the sum of the data as 32-bit words.
//!
//! Written from the description of the format; there is no file of another program in the
//! tests.

use super::{
    for_local_sites, same_on_every_process, write_on_root, FilePrecision, IoError, LINK_REALS,
};
use crate::gauge::plaquette;
use crate::{Boundary, Field, Gauge, Lattice, NDim, Stencil};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

const END: &[u8] = b"END_HEADER\n";
/// Bytes in which the header has to end.
const LONGEST_HEADER: u64 = 1 << 20;

fn malformed<T>(what: impl Into<String>) -> Result<T, IoError> {
    Err(IoError::Format(what.into()))
}

/// The third row of an SU(3) matrix from its first two: the conjugate of their cross product.
fn third_row(m: &mut [f64]) {
    let rows: [f64; 12] = m[..12].try_into().expect("two rows");
    let c = |i: usize| (rows[2 * i], rows[2 * i + 1]);
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    for k in 0..3 {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        let (p, q) = (mul(c(i), c(3 + j)), mul(c(j), c(3 + i)));
        m[12 + 2 * k] = p.0 - q.0;
        m[12 + 2 * k + 1] = -(p.1 - q.1);
    }
}

/// Read a gauge configuration in the NERSC format, a process its own part (`for_local_sites`). The
/// checksum is verified when the header has one.
pub fn read_nersc(path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
    same_on_every_process(path, lat.comm.as_ref())?;
    let mut file = BufReader::new(File::open(path).map_err(IoError::Read)?);
    // The header is text of some hundred bytes. A file without its end is another format.
    let mut start = Vec::new();
    (&mut file)
        .take(LONGEST_HEADER)
        .read_to_end(&mut start)
        .map_err(IoError::Read)?;
    let Some(end) = start.windows(END.len()).position(|w| w == END) else {
        return malformed("NERSC: no END_HEADER");
    };
    let header = String::from_utf8_lossy(&start[..end]);
    let value = |key: &str| -> Option<String> {
        header.lines().find_map(|line| {
            let (k, v) = line.split_once('=')?;
            (k.trim() == key).then(|| v.trim().to_string())
        })
    };
    let required = |key: &str| value(key).ok_or(IoError::Format(format!("NERSC: no {key}")));
    let mut dims = [0; NDim];
    for (mu, d) in dims.iter_mut().enumerate() {
        let text = required(&format!("DIMENSION_{}", mu + 1))?;
        *d = text
            .parse()
            .map_err(|_| IoError::Format(format!("NERSC: DIMENSION_{} = {text:?}", mu + 1)))?;
    }
    if dims != lat.global {
        return Err(IoError::Lattice {
            file: dims,
            expected: lat.global,
        });
    }
    let rows = match required("DATATYPE")?.as_str() {
        "4D_SU3_GAUGE_3x3" => 3,
        "4D_SU3_GAUGE" => 2,
        other => return malformed(format!("NERSC: DATATYPE {other:?} is not supported")),
    };
    let (precision, big) = match required("FLOATING_POINT")?.as_str() {
        "IEEE64BIG" => (FilePrecision::Double, true),
        "IEEE64LITTLE" | "IEEE64" => (FilePrecision::Double, false),
        "IEEE32BIG" | "IEEE32" => (FilePrecision::Single, true),
        "IEEE32LITTLE" => (FilePrecision::Single, false),
        other => return malformed(format!("NERSC: FLOATING_POINT {other:?} is not supported")),
    };
    let data = (end + END.len()) as u64;
    let bytes = file.get_ref().metadata().map_err(IoError::Read)?.len() - data;
    let (real, link) = (precision.bytes(), rows * 6);
    let expected = NDim * lat.num_global_sites() * link;
    if bytes != (expected * real) as u64 {
        return Err(IoError::Count {
            expected,
            found: bytes as usize / real,
        });
    }
    let load = |b: &[u8]| -> f64 {
        match (precision, big) {
            (FilePrecision::Double, true) => f64::from_be_bytes(b.try_into().expect("8 bytes")),
            (FilePrecision::Double, false) => f64::from_le_bytes(b.try_into().expect("8 bytes")),
            (FilePrecision::Single, true) => {
                f64::from(f32::from_be_bytes(b.try_into().expect("4 bytes")))
            }
            (FilePrecision::Single, false) => {
                f64::from(f32::from_le_bytes(b.try_into().expect("4 bytes")))
            }
        }
    };
    let mut u = Field::<f64, Gauge>::gauge(lat);
    let num_sites = lat.num_sites();
    let out = u.as_mut_slice();
    // The sum of 32-bit words does not depend on their order: every process adds its own.
    let mut words = 0u32;
    for_local_sites(&mut file, data, NDim * link * real, lat, |site, bytes| {
        for w in bytes.as_chunks::<4>().0 {
            words = words.wrapping_add(match big {
                true => u32::from_be_bytes(*w),
                false => u32::from_le_bytes(*w),
            });
        }
        // The field keeps the direction outermost; the file keeps the site outermost.
        for (mu, bytes) in bytes.chunks_exact(link * real).enumerate() {
            let to = &mut out[LINK_REALS * (site + num_sites * mu)..][..LINK_REALS];
            for (v, b) in to.iter_mut().zip(bytes.chunks_exact(real)) {
                *v = load(b);
            }
            if rows == 2 {
                third_row(to);
            }
        }
    })?;
    if let Some(text) = value("CHECKSUM") {
        let recorded = u32::from_str_radix(text.trim_start_matches("0x"), 16)
            .map_err(|_| IoError::Format(format!("NERSC: CHECKSUM = {text:?}")))?;
        let computed = over_processes(words, lat);
        if recorded != computed {
            return Err(IoError::Checksum {
                recorded: (recorded, 0),
                computed: (computed, 0),
            });
        }
    }
    // The header's averages, checked as Grid checks them: they catch what the checksum does
    // not, such as a byte order guessed wrong where the header has no checksum
    // (`FLOATING_POINT = IEEE32` and `IEEE64` are read as big- and little-endian by some
    // programs, the other way round by others).
    for (key, found, tolerance) in [
        (
            "PLAQUETTE",
            plaquette(&u, &Stencil::nearest(lat, [Boundary::Periodic; NDim])),
            1e-5,
        ),
        ("LINK_TRACE", link_trace(&u), 1e-6),
    ] {
        let Some(text) = value(key) else {
            continue;
        };
        let recorded: f64 = text
            .parse()
            .map_err(|_| IoError::Format(format!("NERSC: {key} = {text:?}")))?;
        // NaN, what garbage often gives, is refused too.
        let off = (found - recorded).abs();
        if off.is_nan() || off >= tolerance {
            return malformed(format!(
                "NERSC: the header has {key} = {recorded}, the links read give {found} \
                 (FLOATING_POINT = {}: is the byte order right?)",
                required("FLOATING_POINT")?
            ));
        }
    }
    Ok(u)
}

/// Re tr U averaged over the links and divided by 3, summed over all processes: the
/// `LINK_TRACE` of the header.
fn link_trace(u: &Field<f64, Gauge>) -> f64 {
    let lat = u.lattice();
    let mut sum = [0.0];
    for mu in 0..NDim {
        for site in 0..lat.num_sites() {
            let m = u.site(mu, site);
            sum[0] += m[0] + m[8] + m[16];
        }
    }
    lat.comm.sum(&mut sum);
    sum[0] / (3 * NDim * lat.num_global_sites()) as f64
}

/// The sum of the `words` of all processes modulo 2³².
fn over_processes(words: u32, lat: &Lattice) -> u32 {
    let mut sums = [f64::from(words)];
    lat.comm.sum(&mut sums);
    (sums[0] % 4294967296.0) as u32
}

/// Write a gauge configuration in the NERSC format: whole matrices, big-endian doubles.
pub fn write_nersc(path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
    let lat = u.lattice();
    // The sum of 32-bit words does not depend on their order: every process adds its own.
    let mut words = 0u32;
    for mu in 0..NDim {
        for site in 0..lat.num_sites() {
            for x in u.site(mu, site) {
                let b = x.to_be_bytes();
                words = words
                    .wrapping_add(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                    .wrapping_add(u32::from_be_bytes([b[4], b[5], b[6], b[7]]));
            }
        }
    }
    let checksum = over_processes(words, lat);
    let link_trace = link_trace(u);
    let plaq = plaquette(u, &Stencil::nearest(lat, [Boundary::Periodic; NDim]));
    let [lx, ly, lz, lt] = lat.global;
    let header = format!(
        "BEGIN_HEADER\nHDR_VERSION = 1.0\nDATATYPE = 4D_SU3_GAUGE_3x3\nSTORAGE_FORMAT = 1.0\n\
         DIMENSION_1 = {lx}\nDIMENSION_2 = {ly}\nDIMENSION_3 = {lz}\nDIMENSION_4 = {lt}\n\
         CHECKSUM = {checksum:x}\nLINK_TRACE = {link_trace:.12}\nPLAQUETTE = {plaq:.12}\n\
         BOUNDARY_1 = PERIODIC\nBOUNDARY_2 = PERIODIC\nBOUNDARY_3 = PERIODIC\n\
         BOUNDARY_4 = PERIODIC\nENSEMBLE_ID = ruttice\nSEQUENCE_NUMBER = 0\n\
         FLOATING_POINT = IEEE64BIG\nEND_HEADER\n"
    );
    write_on_root(
        u,
        path,
        |to| {
            let mut out = BufWriter::new(File::create(to)?);
            out.write_all(header.as_bytes())?;
            Ok(out)
        },
        |out, _, slice| {
            for x in slice {
                out.write_all(&x.to_be_bytes())?;
            }
            Ok(())
        },
        |mut out| Ok(out.flush()?),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gauge::random_gauge;

    #[test]
    fn two_rows_and_single_precision_are_read_and_the_checksum_is_checked() {
        let lat = Lattice::single_node([2, 2, 2, 4]);
        let u = random_gauge(&lat, 97);
        let dir = std::env::temp_dir();
        let whole = dir.join(format!("ruttice_nersc_{}.dat", std::process::id()));
        write_nersc(&whole, &u).unwrap();
        assert_eq!(read_nersc(&whole, &lat).unwrap().as_slice(), u.as_slice());

        // The same links as two rows in single precision, little-endian, written here.
        let mut data = Vec::new();
        for site in 0..lat.num_sites() {
            for mu in 0..NDim {
                for x in &u.site(mu, site)[..12] {
                    data.extend((*x as f32).to_le_bytes());
                }
            }
        }
        let sum = data
            .as_chunks::<4>()
            .0
            .iter()
            .fold(0u32, |s, w| s.wrapping_add(u32::from_le_bytes(*w)));
        let header = |sum: u32| {
            format!(
                "BEGIN_HEADER\nDATATYPE = 4D_SU3_GAUGE\nDIMENSION_1 = 2\nDIMENSION_2 = 2\n\
                 DIMENSION_3 = 2\nDIMENSION_4 = 4\nCHECKSUM = {sum:x}\n\
                 FLOATING_POINT = IEEE32LITTLE\nEND_HEADER\n"
            )
        };
        let two = dir.join(format!("ruttice_nersc_two_{}.dat", std::process::id()));
        std::fs::write(&two, [header(sum).as_bytes(), &data].concat()).unwrap();
        let v = read_nersc(&two, &lat).unwrap();
        let worst = v
            .as_slice()
            .iter()
            .zip(u.as_slice())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-6, "{worst:e}");

        std::fs::write(&two, [header(sum ^ 1).as_bytes(), &data].concat()).unwrap();
        assert!(matches!(
            read_nersc(&two, &lat),
            Err(IoError::Checksum { .. })
        ));
        let _ = std::fs::remove_file(whole);
        let _ = std::fs::remove_file(two);
    }

    /// Without a checksum the header's plaquette catches a byte order read wrong: the same
    /// big-endian data read as big-endian, then labeled little-endian.
    #[test]
    fn the_plaquette_of_the_header_catches_the_wrong_byte_order() {
        let lat = Lattice::single_node([2, 2, 2, 4]);
        let u = random_gauge(&lat, 41);
        let plaq = plaquette(&u, &Stencil::nearest(&lat, [Boundary::Periodic; NDim]));
        let mut data = Vec::new();
        for site in 0..lat.num_sites() {
            for mu in 0..NDim {
                for x in u.site(mu, site) {
                    data.extend((*x as f32).to_be_bytes());
                }
            }
        }
        let file = |order: &str| {
            let header = format!(
                "BEGIN_HEADER\nDATATYPE = 4D_SU3_GAUGE_3x3\nDIMENSION_1 = 2\nDIMENSION_2 = 2\n\
                 DIMENSION_3 = 2\nDIMENSION_4 = 4\nPLAQUETTE = {plaq:.10}\n\
                 FLOATING_POINT = {order}\nEND_HEADER\n"
            );
            let path = std::env::temp_dir().join(format!(
                "ruttice_nersc_order_{order}_{}.dat",
                std::process::id()
            ));
            std::fs::write(&path, [header.as_bytes(), &data].concat()).unwrap();
            path
        };
        let right = file("IEEE32BIG");
        assert!(read_nersc(&right, &lat).is_ok());
        let wrong = file("IEEE32LITTLE");
        let error = read_nersc(&wrong, &lat).err().expect("refused").to_string();
        assert!(error.contains("PLAQUETTE"), "{error}");
        let _ = std::fs::remove_file(right);
        let _ = std::fs::remove_file(wrong);
    }
}
