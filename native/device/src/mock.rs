use crate::{Backend, CPU_PAGES, Layout, Row};
use std::sync::Mutex;

/// Causal checksum stores matching serving.driver.Mock. Separate device
/// stores make a missed PD handoff observable in the next prediction.
pub struct Mock {
    width: usize,
    stores: Mutex<Stores>,
}

struct Stores {
    gpu: [Vec<u32>; 2],
    host: Vec<u32>,
}

impl Mock {
    /// Use the validated configuration supplied by serve.
    pub fn new(layout: Layout) -> Self {
        assert!(layout.valid(), "invalid mock device layout");
        Self {
            width: layout.width,
            stores: Mutex::new(Stores {
                gpu: std::array::from_fn(|_| vec![0; layout.width * layout.pages]),
                host: vec![0; CPU_PAGES * crate::STANDARD.width],
            }),
        }
    }
}

impl Backend for Mock {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        let store = &mut self.stores.lock().unwrap().gpu[device];
        let mut out = Vec::with_capacity(rows.len() + widths.iter().sum::<usize>());
        for (row, &draft) in rows.iter().zip(widths) {
            let mut state = match row.start {
                0 => 17,
                n => store[row.slot(self.width, n - 1)],
            };
            for (i, token) in row.tokens.iter().enumerate() {
                state = (state * 257 + token) % 65521;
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

    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String> {
        let Stores { gpu, host } = &mut *self.stores.lock().unwrap();
        for &(device, cpu) in pages {
            let a = device * self.width;
            let b = cpu * self.width;
            let device_page = &mut gpu[0][a..a + self.width];
            let host_page = &mut host[b..b + self.width];
            if restore {
                device_page.copy_from_slice(host_page);
            } else {
                host_page.copy_from_slice(device_page);
            }
        }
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
