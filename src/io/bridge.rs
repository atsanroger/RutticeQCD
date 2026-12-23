//! The plain-text format of Bridge++: one real per line.

use super::{same_on_every_process, write_on_root, IoError};
use crate::kernel::NLinkMatrixReals;
use crate::{Field, Gauge, Lattice, NDim};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

/// Read a gauge configuration in the plain-text format used by Bridge++ (one real per
/// line), a line at a time.
pub fn read_bridge_text(path: &Path, lat: &Arc<Lattice>) -> Result<Field<f64, Gauge>, IoError> {
    same_on_every_process(path, lat.comm.as_ref())?;
    let mut file = BufReader::new(File::open(path).map_err(IoError::Read)?);
    let mut u = Field::<f64, Gauge>::gauge(lat);
    let num_sites = lat.num_sites();
    let expected = NDim * lat.num_global_sites() * NLinkMatrixReals;
    let out = u.as_mut_slice();
    // The local site of the global site being read, if this process holds it.
    let mut local = None;
    let mut found = 0;
    let mut line = String::new();
    while file.read_line(&mut line).map_err(IoError::Read)? > 0 {
        for token in line.split_ascii_whitespace() {
            if found < expected {
                // The field keeps the direction outermost; the file keeps the site outermost.
                let (site, mu, c) = (
                    found / (NDim * NLinkMatrixReals),
                    (found / NLinkMatrixReals) % NDim,
                    found % NLinkMatrixReals,
                );
                if mu == 0 && c == 0 {
                    local = lat.local_site(lat.global_site_coords(site));
                }
                let value: f64 = token.parse().map_err(|_| IoError::Parse {
                    index: found,
                    token: token.to_string(),
                })?;
                if let Some(site) = local {
                    out[c + NLinkMatrixReals * (site + num_sites * mu)] = value;
                }
            }
            found += 1;
        }
        line.clear();
    }
    if found != expected {
        return Err(IoError::Count { expected, found });
    }
    Ok(u)
}

/// Write a gauge configuration in the same plain-text format, one real per line, with
/// enough digits that reading it back gives the same bits.
pub fn write_bridge_text(path: &Path, u: &Field<f64, Gauge>) -> Result<(), IoError> {
    write_on_root(
        u,
        path,
        |to| Ok(BufWriter::new(File::create(to)?)),
        |out, _, slice| {
            for x in slice {
                writeln!(out, "{x:.16e}")?;
            }
            Ok(())
        },
        |mut out| Ok(out.flush()?),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_in_field_order_and_checks_count() {
        let lat = Lattice::single_node([2, 2, 2, 2]);
        let n = NDim * 16 * NLinkMatrixReals;
        let dir = std::env::temp_dir();
        let good = dir.join("ruttice_io_test_good.txt");
        let text: String = (0..n)
            .map(|i| format!("{:.14e}\n", i as f64 * 0.5))
            .collect();
        std::fs::write(&good, &text).unwrap();
        let u = read_bridge_text(&good, &lat).unwrap();
        // direction 1, site 3, component 4
        assert_eq!(u.site(1, 3)[4], (3 * 72 + 18 + 4) as f64 * 0.5);

        // Writing and reading back is exact.
        let copy = dir.join("ruttice_io_test_copy.txt");
        let mut v = u;
        for (i, x) in v.as_mut_slice().iter_mut().enumerate() {
            *x = (i as f64 * 0.37).sin() / 3.0;
        }
        write_bridge_text(&copy, &v).unwrap();
        assert_eq!(
            read_bridge_text(&copy, &lat).unwrap().as_slice(),
            v.as_slice()
        );
        let _ = std::fs::remove_file(copy);

        let short = dir.join("ruttice_io_test_short.txt");
        std::fs::write(&short, "1.0\n2.0\n").unwrap();
        assert!(matches!(
            read_bridge_text(&short, &lat),
            Err(IoError::Count { found: 2, .. })
        ));
        let _ = std::fs::remove_file(good);
        let _ = std::fs::remove_file(short);
    }
}
