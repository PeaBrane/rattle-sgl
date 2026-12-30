use super::super::storage::Storage;
use super::*;
use serde_json::json;
use sgl_cuda::Plane;
use sgl_device::Backend;
use std::{
    io::Write,
    sync::{Arc, Mutex},
};

struct Worker {
    storage: Storage,
    models: Vec<Arc<Mutex<mla::Layer>>>,
    directory: PathBuf,
    log: Mutex<fs::File>,
}

pub(super) fn serve(mode: Mode, cfg: Config, a: &SafeTensors, dir: &Path) -> Result<()> {
    if mode == Mode::Pd && !cfg!(feature = "nixl") {
        return Err("packed PD requires --features nixl".into());
    }
    sgl_device::serve(mode, 0, |layout| {
        let mut models = Vec::new();
        let mut pools = Vec::new();
        for device in 0..if mode == Mode::Pd { 2 } else { 1 } {
            let model = mla::Layer::new(device, cfg, layout, a, false)?;
            model.device.sync()?;
            let plane = Plane {
                device,
                address: model.cache.addr(),
                slot_bytes: SLOT_BYTES,
                bytes: layout.pages * layout.width * SLOT_BYTES,
            };
            pools.push((model.device.context(), model.device.stream(), vec![plane]));
            models.push(Arc::new(Mutex::new(model)));
        }
        // NIXL can retain registered memory even after a failed startup.
        if mode == Mode::Pd {
            for model in &models {
                std::mem::forget(model.clone());
            }
        }
        // SAFETY: the models own the fenced packed planes through drop
        // (process exit for NIXL), and Rattle owns cross-lane exclusion.
        let storage = unsafe { Storage::new_packed(mode, layout, pools)? };
        let log = fs::File::create(dir.join("events.jsonl")).map_err(|e| e.to_string())?;
        Ok(Box::new(Worker {
            storage,
            models,
            directory: dir.to_owned(),
            log: Mutex::new(log),
        }))
    })
}

impl Worker {
    fn record(&self, event: Value) -> Result<()> {
        let mut log = self.log.lock().map_err(|_| "packed trace poisoned")?;
        writeln!(log, "{event}").map_err(|e| e.to_string())
    }
}

impl Backend for Worker {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>> {
        if widths.len() != rows.len() || widths.iter().any(|&w| w != 0) {
            return Err("no speculative MLA slice".into());
        }
        let mut model = self
            .models
            .get(device)
            .ok_or("invalid packed device")?
            .lock()
            .map_err(|_| "packed worker poisoned")?;
        let result = model.execute(rows, &self.directory, true);
        model.device.sync()?;
        let tokens = result?;
        for row in rows {
            self.record(
                json!({"lane":"compute","device":device,"rid":row.rid,"ticket":row.ticket,
                               "start":row.start,"tokens":row.tokens,"pages":row.pages}),
            )?;
        }
        Ok(tokens)
    }

    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<()> {
        self.storage.copy(source, ranges)?;
        self.record(json!({"lane":if source == 0 {"pd"} else {"dp"},"ranges":ranges}))
    }

    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<()> {
        self.storage.tier(restore, pages)?;
        self.record(json!({"lane":if restore {"restore"} else {"spill"},"pages":pages}))
    }

    fn clear(&self, _: &[(usize, usize)]) -> Result<()> {
        Err("no speculative MLA slice".into())
    }
    fn eos(&self, _: u32) -> bool {
        false
    }
}
