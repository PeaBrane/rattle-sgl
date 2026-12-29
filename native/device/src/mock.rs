use crate::{Backend, CPU_PAGES, Dispatch, Layout, MAX_BATCH, Pending, Row};
use std::sync::Mutex;

const CHECKSUM_MODULUS: u32 = 65521;

/// Causal checksum stores matching serving.driver.Mock. Separate device
/// stores make a missed PD handoff observable in the next prediction.
pub struct Mock {
    width: usize,
    stores: Mutex<Stores>,
}

struct Stores {
    gpu: [Vec<u32>; 2],
    host: Vec<Option<Vec<u32>>>,
}

impl Mock {
    /// Use the validated configuration supplied by serve.
    pub fn new(layout: Layout) -> Self {
        assert!(layout.valid(), "invalid mock device layout");
        Self {
            width: layout.width,
            stores: Mutex::new(Stores {
                gpu: std::array::from_fn(|_| vec![0; layout.width * layout.pages]),
                host: vec![None; CPU_PAGES],
            }),
        }
    }
}

struct Completed(Vec<u32>);

impl Pending for Completed {
    fn wait(self: Box<Self>) -> Result<Vec<u32>, String> {
        Ok(self.0)
    }
}

impl Backend for Mock {
    fn submit_forward(&self, plan: &Dispatch) -> Result<Box<dyn Pending>, String> {
        let rows = plan.rows();
        let widths = &[0; MAX_BATCH][..rows.len()];
        Ok(Box::new(Completed(self.forward(0, rows, widths)?)))
    }

    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        let store = &mut self.stores.lock().unwrap().gpu[device];
        let mut out = Vec::with_capacity(rows.len() + widths.iter().sum::<usize>());
        for (row, &draft) in rows.iter().zip(widths) {
            let mut state = match row.start {
                0 => 17,
                n => store[row.slot(self.width, n - 1)],
            };
            for (i, token) in row.tokens.iter().enumerate() {
                state = (state * 257 + token) % CHECKSUM_MODULUS;
                store[row.slot(self.width, row.start + i)] = state;
                if i + draft + 1 >= row.tokens.len() {
                    out.push(97 + state % 26);
                }
            }
        }
        Ok(out)
    }

    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
        let [p, d] = &mut self.stores.lock().unwrap().gpu;
        let (src, dst) = if source == 0 { (p, d) } else { (d, p) };
        for &(slot, count) in ranges {
            dst[slot..slot + count].copy_from_slice(&src[slot..slot + count]);
        }
        Ok(())
    }

    fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
        let store = &self.stores.lock().unwrap().gpu[0];
        let mut bytes = Vec::new();
        for &(slot, count) in ranges {
            let states = store
                .get(slot..)
                .and_then(|tail| tail.get(..count))
                .ok_or("KV range out of bounds")?;
            bytes.extend(states.iter().copied().flat_map(u32::to_le_bytes));
        }
        Ok(bytes)
    }

    fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<(), String> {
        let (words, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err("invalid KV payload length".into());
        }
        let mut states = words.iter().copied().map(u32::from_le_bytes);
        if states.clone().any(|state| state >= CHECKSUM_MODULUS) {
            return Err("invalid KV checksum state".into());
        }

        let store = &mut self.stores.lock().unwrap().gpu[0];
        let mut remaining = words.len();
        for &(slot, count) in ranges {
            if slot > store.len() || count > store.len() - slot {
                return Err("KV range out of bounds".into());
            }
            remaining = remaining
                .checked_sub(count)
                .ok_or("invalid KV payload length")?;
        }
        if remaining != 0 {
            return Err("invalid KV payload length".into());
        }

        // Validate the entire payload before publishing any part of the copy.
        for &(slot, count) in ranges {
            for (dst, state) in store[slot..slot + count].iter_mut().zip(states.by_ref()) {
                *dst = state;
            }
        }
        Ok(())
    }

    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String> {
        let Stores { gpu, host } = &mut *self.stores.lock().unwrap();
        for &(device, cpu) in pages {
            if device >= gpu[0].len() / self.width || cpu >= host.len() {
                return Err("tier page out of bounds".into());
            }
            if restore && host[cpu].is_none() {
                return Err("uninitialized host page".into());
            }
        }
        for &(device, cpu) in pages {
            let a = device * self.width;
            let device_page = &mut gpu[0][a..a + self.width];
            if restore {
                device_page.copy_from_slice(host[cpu].as_ref().unwrap());
            } else {
                host[cpu] = Some(device_page.to_vec());
            }
        }
        Ok(())
    }

    fn peer_format(&self) -> u64 {
        1
    }

    fn peer_size(&self) -> usize {
        self.width * size_of::<u32>()
    }

    fn peer_export(&self, slot: usize) -> Result<Vec<u8>, String> {
        let stores = self.stores.lock().unwrap();
        let page = stores.host.get(slot).ok_or("tier page out of bounds")?;
        let words = page.as_ref().ok_or("uninitialized host page")?;
        Ok(words.iter().copied().flat_map(u32::to_le_bytes).collect())
    }

    fn peer_import(&self, slot: usize, bytes: &[u8]) -> Result<(), String> {
        if slot >= CPU_PAGES || bytes.len() != self.peer_size() {
            return Err("invalid peer page".into());
        }
        let mut page = Vec::with_capacity(self.width);
        for &word in bytes.as_chunks::<4>().0 {
            let state = u32::from_le_bytes(word);
            if state >= CHECKSUM_MODULUS {
                return Err("invalid peer checksum state".into());
            }
            page.push(state);
        }
        self.stores.lock().unwrap().host[slot] = Some(page);
        Ok(())
    }

    fn clear(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        let store = &mut self.stores.lock().unwrap().gpu[0];
        for &(slot, count) in ranges {
            store[slot..slot + count].fill(0);
        }
        Ok(())
    }

    fn eos(&self, _: u32) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::STANDARD;

    fn run(mock: &Mock, device: usize, start: usize, pages: &[usize], tokens: &[u32]) -> Vec<u32> {
        let row = Row {
            rid: 1,
            ticket: 1,
            start,
            pages: pages.to_vec(),
            tokens: tokens.to_vec(),
        };
        mock.forward(device, &[row], &[0]).unwrap()
    }

    #[test]
    fn peer_relocation_matches_recomputation_after_source_reuse() {
        let source = Mock::new(STANDARD);
        let target = Mock::new(STANDARD);
        let tokens: Vec<u32> = (100..121).collect();
        let width = STANDARD.width;
        run(&source, 0, 0, &[3], &tokens[..width]);
        source.tier(false, &[(3, 11)]).unwrap();
        let mut snapshot = source.peer_export(11).unwrap();
        source.clear(&[(3 * width, width)]).unwrap();
        source.tier(false, &[(3, 11)]).unwrap();

        target.peer_import(41, &snapshot).unwrap();
        snapshot.fill(0);
        target.tier(true, &[(17, 41)]).unwrap();
        target.tier(false, &[(17, 23)]).unwrap();
        run(&source, 0, 0, &[5], &tokens[..width]);
        source.tier(false, &[(5, 12)]).unwrap();
        assert_eq!(
            target.peer_export(23).unwrap(),
            source.peer_export(12).unwrap()
        );
        assert_eq!(
            run(&target, 0, width, &[17, 1], &tokens[width..]),
            run(&source, 0, 0, &[5, 6], &tokens)
        );
    }

    #[test]
    fn invalid_peer_page_cannot_publish_or_replace_a_snapshot() {
        let mock = Mock::new(STANDARD);
        let bytes = vec![0; mock.peer_size()];
        assert!(mock.peer_export(0).is_err());
        assert!(mock.peer_export(usize::MAX).is_err());
        assert!(mock.peer_import(CPU_PAGES, &bytes).is_err());
        assert!(mock.peer_import(0, &bytes[1..]).is_err());
        assert!(mock.tier(true, &[(0, 0)]).is_err());
        mock.peer_import(0, &bytes).unwrap();
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 255;
        assert!(mock.peer_import(0, &invalid).is_err());
        assert_eq!(mock.peer_export(0).unwrap(), bytes);
    }

    #[test]
    fn pd_device_one_can_extend_a_transferred_page_by_sixteen_tokens() {
        let mock = Mock::new(STANDARD);
        let tokens: Vec<u32> = (100..133).collect();
        run(&mock, 0, 0, &[7], &tokens[..16]);
        mock.copy(0, &[(7 * 16, 16)]).unwrap();
        assert_eq!(
            run(&mock, 1, 16, &[7, 2], &tokens[16..32]),
            run(&mock, 0, 0, &[4, 5], &tokens[..32])
        );
        assert_eq!(
            run(&mock, 1, 32, &[7, 2, 1], &tokens[32..]),
            run(&mock, 0, 0, &[4, 5, 6], &tokens)
        );
    }

    #[test]
    fn pd_between_workers_preserves_prefix_and_exact_suffix() {
        let prefill = Mock::new(STANDARD);
        let decode = Mock::new(STANDARD);
        let width = STANDARD.width;
        let pages = [7, 2, 11];
        let prefix = width + 3;
        let tokens: Vec<u32> = (100..124).collect();
        run(&prefill, 0, 0, &pages, &tokens[..prefix]);
        run(&decode, 0, 0, &pages, &vec![1; width * pages.len()]);

        let [first, second, unused] = pages.map(|page| page * width);
        let spans = [(first, width), (second, prefix - width)];
        let suffix_start = second + prefix - width;
        let untouched = [(suffix_start, 2 * width - prefix), (unused, width)];
        let decode_before = decode.read_kv(&untouched).unwrap();
        let payload = prefill.read_kv(&spans).unwrap();
        assert_eq!(payload.len(), prefix * prefill.peer_size() / width);
        prefill.tier(false, &[(pages[0], 0)]).unwrap();
        let full_page = prefill.peer_export(0).unwrap();
        assert_eq!(&payload[..prefill.peer_size()], full_page.as_slice());
        decode.write_kv(&spans, &payload).unwrap();
        assert_eq!(decode.read_kv(&untouched).unwrap(), decode_before);

        let expected = run(&prefill, 0, 0, &[6, 8], &tokens);
        assert_eq!(run(&decode, 0, prefix, &pages, &tokens[prefix..]), expected);
        let suffix = [(suffix_start, tokens.len() - prefix)];
        let used_tail = tokens.len() - width;
        let after_suffix = [(second + used_tail, width - used_tail), (unused, width)];
        let prefill_before = prefill.read_kv(&after_suffix).unwrap();
        prefill
            .write_kv(&suffix, &decode.read_kv(&suffix).unwrap())
            .unwrap();
        assert_eq!(prefill.read_kv(&after_suffix).unwrap(), prefill_before);
        assert_eq!(
            prefill
                .read_kv(&[(first, width), (second, used_tail)])
                .unwrap(),
            prefill
                .read_kv(&[(6 * width, width), (8 * width, used_tail)])
                .unwrap(),
        );
    }

    #[test]
    fn invalid_kv_write_preserves_all_slots() {
        let mock = Mock::new(STANDARD);
        let spans = [(3, 1), (5, 1)];
        let before = mock.read_kv(&spans).unwrap();
        let payload = [1, 0, 0, 0, 2, 0, 0, 0];
        assert!(mock.write_kv(&spans, &payload[..4]).is_err());
        assert!(mock.write_kv(&spans, &payload[..7]).is_err());
        assert!(mock.write_kv(&spans[..1], &payload).is_err());
        assert!(mock.write_kv(&[(3, 1), (usize::MAX, 1)], &payload).is_err());
        let invalid = [1, 0, 0, 0, 255, 255, 0, 0];
        assert!(mock.write_kv(&spans, &invalid).is_err());
        assert!(mock.read_kv(&[(usize::MAX, 1)]).is_err());
        assert_eq!(mock.read_kv(&spans).unwrap(), before);
    }
}
