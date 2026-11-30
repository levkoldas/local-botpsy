use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read, Write};
use std::mem::{MaybeUninit, size_of, size_of_val};
use std::num::NonZeroUsize;
use std::os::unix::ffi::OsStrExt;

use crate::{Error, model::reserved};

const DEFAULT_CAP: NonZeroUsize = NonZeroUsize::new(8).unwrap();
const WORD_BITS: usize = libc::c_ulong::BITS as usize;
const WORD_BYTES: usize = size_of::<libc::c_ulong>();
const INITIAL_WORDS: usize = size_of::<libc::cpu_set_t>() / WORD_BYTES;

/// A CPU worker selection for the calling thread's current affinity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpuWorkers {
    /// The worker count an explicit or automatic request selected.
    pub threads: NonZeroUsize,
    /// The number of logical CPUs allowed by the affinity mask.
    pub logical_cpus: NonZeroUsize,
}

pub(crate) fn workers(requested: Option<NonZeroUsize>) -> Result<CpuWorkers, Error> {
    let mut initial = [MaybeUninit::<libc::c_ulong>::uninit(); INITIAL_WORDS];
    let mut mask = initial.as_mut_slice();
    let mut larger;
    loop {
        let size = size_of_val(mask);
        // SAFETY: the kernel takes a writable, aligned native unsigned-long
        // bitmap of this byte size. PID 0 queries the calling thread.
        let result = unsafe {
            libc::syscall(
                libc::SYS_sched_getaffinity,
                0 as libc::c_long,
                size as libc::c_ulong,
                mask.as_mut_ptr(),
            )
        };
        if result >= 0 {
            let initialized = result as usize;
            if initialized > size || !initialized.is_multiple_of(WORD_BYTES) {
                return Err(Error::CpuDiscovery(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "kernel returned an invalid affinity bitmap length",
                )));
            }
            // SAFETY: Unlike libc's wrapper, the raw syscall returns the
            // number of bytes it wrote. Do not expose the unused capacity.
            let valid = unsafe {
                std::slice::from_raw_parts_mut(
                    mask.as_mut_ptr().cast::<libc::c_ulong>(),
                    initialized / WORD_BYTES,
                )
            };
            return select_workers(
                valid,
                requested,
                std::thread::available_parallelism,
                open_core_list,
            );
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EINVAL) {
            return Err(Error::CpuDiscovery(error));
        }
        let words = mask
            .len()
            .checked_mul(2)
            .filter(|&words| words <= u32::MAX as usize / WORD_BYTES)
            .ok_or_else(|| Error::BackendUnavailable("CPU affinity mask is too large".into()))?;
        larger = reserved("CPU affinity", words)?;
        mask = &mut larger.spare_capacity_mut()[..words];
    }
}

fn open_core_list(cpu: usize) -> io::Result<File> {
    const PREFIX: &str = "/sys/devices/system/cpu/cpu";
    const SUFFIX: &str = "/topology/core_cpus_list";
    const PATH_LEN: usize = PREFIX.len() + (usize::MAX.ilog10() as usize + 1) + SUFFIX.len();
    let mut path = [0; PATH_LEN];
    let mut spare = path.as_mut_slice();
    write!(spare, "{PREFIX}{cpu}{SUFFIX}").expect("CPU topology path fits");
    let used = PATH_LEN - spare.len();
    File::open(OsStr::from_bytes(&path[..used]))
}

fn select_workers<R: Read>(
    mask: &mut [libc::c_ulong],
    requested: Option<NonZeroUsize>,
    available: impl FnOnce() -> io::Result<NonZeroUsize>,
    siblings: impl FnMut(usize) -> io::Result<R>,
) -> Result<CpuWorkers, Error> {
    let logical_cpus = NonZeroUsize::new(mask.iter().map(|word| word.count_ones() as usize).sum())
        .ok_or_else(|| Error::BackendUnavailable("CPU affinity mask is empty".into()))?;
    let threads = match requested {
        Some(requested) if requested > logical_cpus => {
            return Err(Error::CpuWorkerLimit {
                requested,
                available: logical_cpus,
            });
        }
        Some(n) => n,
        None if logical_cpus == NonZeroUsize::MIN => logical_cpus,
        None => {
            let limit = logical_cpus
                .min(DEFAULT_CAP)
                .min(available().map_err(Error::CpuDiscovery)?);
            physical_cores(mask, logical_cpus.get(), limit.get(), siblings).unwrap_or(limit)
        }
    };
    Ok(CpuWorkers {
        threads,
        logical_cpus,
    })
}

fn physical_cores<R: Read>(
    mask: &mut [libc::c_ulong],
    mut remaining: usize,
    limit: usize,
    mut siblings: impl FnMut(usize) -> io::Result<R>,
) -> Option<NonZeroUsize> {
    let mut cores = 0;
    let mut word = 0;
    let mut chunk = [0; 256];
    // Each successful probe clears one core's allowed siblings. Only
    // search the bitmap while we need to distinguish two or more CPUs.
    while remaining > 1 && cores + 1 < limit {
        while mask[word] == 0 {
            word += 1;
        }
        let cpu = word * WORD_BITS + mask[word].trailing_zeros() as usize;
        // On an invalid list, the caller uses the saved logical count
        // and discards this scratch mask, including any partial clears.
        remaining -= clear_siblings(mask, cpu, siblings(cpu).ok()?, &mut chunk)?;
        cores += 1;
    }
    NonZeroUsize::new(cores + usize::from(remaining != 0))
}

fn clear_siblings(
    mask: &mut [libc::c_ulong],
    cpu: usize,
    mut reader: impl Read,
    chunk: &mut [u8],
) -> Option<usize> {
    // Linux emits ordered ASCII decimal singletons or inclusive ranges.
    let mut number: Option<usize> = None;
    let mut start = None;
    let mut previous_end = None;
    let mut contains_cpu = false;
    let mut cleared = 0;
    loop {
        let count = match reader.read(chunk) {
            Ok(0) => return None,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        let bytes = &chunk[..count];
        for (i, &byte) in bytes.iter().enumerate() {
            match byte {
                b'0'..=b'9' => {
                    let digit = usize::from(byte - b'0');
                    number = Some(number.unwrap_or(0).checked_mul(10)?.checked_add(digit)?);
                }
                b'-' if start.is_none() => start = Some(number.take()?),
                b',' | b'\n' => {
                    let end = number.take()?;
                    let first = start.take().unwrap_or(end);
                    if first > end || previous_end.is_some_and(|last| first <= last) {
                        return None;
                    }
                    previous_end = Some(end);
                    contains_cpu |= (first..=end).contains(&cpu);
                    if end >= cpu {
                        cleared += clear_range(mask, first.max(cpu), end);
                    }
                    if byte == b'\n' {
                        // Stop at the end of the record without asking sysfs
                        // to regenerate it for an EOF read. A binary attribute
                        // can include a NUL in the bytes already received.
                        return (contains_cpu && matches!(&bytes[i + 1..], [] | [0]))
                            .then_some(cleared);
                    }
                }
                _ => return None,
            }
        }
    }
}

fn clear_range(mask: &mut [libc::c_ulong], start: usize, end: usize) -> usize {
    let first = start / WORD_BITS;
    let last = end / WORD_BITS;
    let end_word = (last + 1).min(mask.len());
    let Some(words) = mask.get_mut(first..end_word) else {
        return 0;
    };
    let mut cleared = 0;
    for (i, word) in (first..end_word).zip(words) {
        let mut range = libc::c_ulong::MAX;
        if i == first {
            range &= libc::c_ulong::MAX << (start % WORD_BITS);
        }
        if i == last {
            range &= libc::c_ulong::MAX >> (WORD_BITS - 1 - end % WORD_BITS);
        }
        cleared += (*word & range).count_ones() as usize;
        *word &= !range;
    }
    cleared
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(ids: &[usize]) -> Vec<libc::c_ulong> {
        let mut mask = vec![0; ids.iter().max().map_or(0, |cpu| cpu / WORD_BITS + 1)];
        for &cpu in ids {
            mask[cpu / WORD_BITS] |= 1 << (cpu % WORD_BITS);
        }
        mask
    }

    fn unrestricted() -> io::Result<NonZeroUsize> {
        Ok(NonZeroUsize::MAX)
    }

    fn unexpected_probe(cpu: usize) -> io::Result<&'static [u8]> {
        panic!("unexpected topology probe for CPU {cpu}");
    }

    fn counts(selected: Result<CpuWorkers, Error>) -> (usize, usize) {
        let selected = selected.unwrap();
        (selected.threads.get(), selected.logical_cpus.get())
    }

    #[test]
    fn explicit_workers_count_sparse_mask_without_probing_topology() {
        let mut affinity = mask(&[1, 3, 4, 5, 6, 7, 8, 9, 65, 1025]);
        let check = |mask: &mut [libc::c_ulong], threads| {
            select_workers(
                mask,
                NonZeroUsize::new(threads),
                || panic!(),
                unexpected_probe,
            )
        };
        assert_eq!(counts(check(&mut affinity, 10)), (10, 10));
        assert!(matches!(
            check(&mut affinity, 11),
            Err(Error::CpuWorkerLimit { requested, available })
                if requested.get() == 11 && available.get() == 10
        ));
        assert!(matches!(
            check(&mut [], 1),
            Err(Error::BackendUnavailable(_))
        ));
    }

    #[test]
    fn counts_cores_with_allowed_subsets_and_skips_known_siblings() {
        let mut affinity = mask(&[3, 63, 64, 70, 71, 1025]);
        let mut probes = Vec::new();
        let selection = select_workers(&mut affinity, None, unrestricted, |cpu| {
            probes.push(cpu);
            Ok(match cpu {
                3 => "0-3,62-64\n\0",
                70 => "70,1025,2049-2050\n",
                _ => return unexpected_probe(cpu),
            }
            .as_bytes())
        });
        assert_eq!(counts(selection), (3, 6));
        assert_eq!(probes, [3, 70]);
    }

    #[test]
    fn counts_final_core_without_probing_past_sparse_sibling_groups() {
        for (ids, cores) in [
            ([3, 70, 1025, 1026].as_slice(), 2),
            (&[3, 70, 1025, 1026, 2048], 3),
        ] {
            let mut affinity = mask(ids);
            affinity.resize(128, 0);
            let selection = select_workers(&mut affinity, None, unrestricted, |cpu| {
                Ok(match cpu {
                    3 => b"0-3,66-70\n".as_slice(),
                    1025 => b"1024-1027\n",
                    _ => return unexpected_probe(cpu),
                })
            });
            assert_eq!(counts(selection), (cores, ids.len()));
        }
    }

    struct GoneAfterRecord<R>(R);

    impl<R: Read> Read for GoneAfterRecord<R> {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            match self.0.read(dst)? {
                0 => Err(io::ErrorKind::NotFound.into()),
                count => Ok(count),
            }
        }
    }

    #[test]
    fn long_sibling_list_survives_short_reads_and_does_not_require_eof() {
        let list = (4..=998)
            .step_by(2)
            .map(|cpu| cpu.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let selected = select_workers(&mut mask(&[0, 998, 1001]), None, unrestricted, |cpu| {
            assert_eq!(cpu, 0);
            Ok(GoneAfterRecord(
                b"0-"
                    .as_slice()
                    .chain(b"2,".as_slice())
                    .chain(list.as_bytes())
                    .chain(b"\n\0".as_slice()),
            ))
        });
        assert_eq!(counts(selected), (2, 3));
    }

    #[test]
    fn complete_sysfs_record_does_not_require_an_eof_read() {
        for list in [b"0-1\n".as_slice(), b"0-1\n\0"] {
            let selection = select_workers(&mut mask(&[0, 1]), None, unrestricted, |_| {
                Ok(GoneAfterRecord(list))
            });
            assert_eq!(counts(selection), (1, 2));
        }
    }

    #[test]
    fn stops_probing_once_eight_cores_are_known() {
        let mut affinity = mask(&(0..32).collect::<Vec<_>>());
        let mut probes = Vec::new();
        let selection = select_workers(&mut affinity, None, unrestricted, |cpu| {
            assert!(cpu < 14, "unnecessary topology probe for CPU {cpu}");
            probes.push(cpu);
            Ok(io::Cursor::new(format!("{cpu}-{}\n", cpu + 1)))
        });
        assert_eq!(counts(selection), (8, 32));
        assert_eq!(probes, [0, 2, 4, 6, 8, 10, 12]);
    }

    #[test]
    fn quota_caps_automatic_workers_and_stops_topology_probes_early() {
        let ids = [0, 1, 5, 6, 8, 9, 10, 11];
        let available = || Ok(NonZeroUsize::new(2).unwrap());
        let selection = select_workers(&mut mask(&ids), None, available, |cpu| {
            assert_eq!(cpu, 0);
            Ok(b"0-1\n".as_slice())
        });
        assert_eq!(counts(selection), (2, 8));
        assert_eq!(
            counts(select_workers(&mut mask(&ids), None, available, |_| {
                Err::<&[u8], _>(io::ErrorKind::NotFound.into())
            })),
            (2, 8)
        );
        assert_eq!(
            counts(select_workers(
                &mut mask(&[1025, 1026]),
                None,
                || Ok(NonZeroUsize::MIN),
                unexpected_probe
            )),
            (1, 2)
        );
        assert_eq!(
            counts(select_workers(
                &mut mask(&[5]),
                None,
                || panic!(),
                unexpected_probe
            )),
            (1, 1)
        );
    }

    #[test]
    fn unavailable_or_invalid_topology_uses_capped_logical_count() {
        let mut probes = Vec::new();
        let ids = (0..12).collect::<Vec<_>>();
        let selection = select_workers(&mut mask(&ids), None, unrestricted, |cpu| {
            probes.push(cpu);
            if cpu != 0 {
                return Err(io::ErrorKind::NotFound.into());
            }
            Ok(b"0-1\n".as_slice())
        });
        assert_eq!(counts(selection), (8, 12));
        assert_eq!(probes, [0, 2]);

        for list in [
            b"\n".as_slice(),
            b"1-0\n",
            b"1-2\n",
            b"0-1,\n",
            b"0-1,1-2\n",
            b"0-+1\n",
            b"0-1,4-2\n",
            b"0-1,18446744073709551616\n",
            b"0-1",
            b"0-1\0",
            b"0-1\n\xff",
        ] {
            let selection = select_workers(&mut mask(&[0, 1]), None, unrestricted, |_| Ok(list));
            assert_eq!(counts(selection), (2, 2));
        }
    }
}
