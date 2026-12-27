use std::task::Poll;

use nixl_sys::{
    Agent, AgentConfig, MemType, MemoryRegion, NixlDescriptor, NixlError, RegistrationHandle,
    XferDescList, XferOp, XferRequest, XferStatus,
};

use crate::engine::{Backend, Layout, Span};
use crate::{Error, Plane};

fn failed(operation: &'static str) -> impl FnOnce(NixlError) -> Error {
    move |error| Error::Native(operation, error.to_string())
}

// Keep NixlDescriptor private. Public Plane values alone convey no pointer authority.
#[derive(Debug)]
struct Region(Plane);

impl MemoryRegion for Region {
    unsafe fn as_ptr(&self) -> *const u8 {
        self.0.address as *const u8
    }

    fn size(&self) -> usize {
        self.0.bytes
    }
}

impl NixlDescriptor for Region {
    fn mem_type(&self) -> MemType {
        MemType::Vram
    }

    fn device_id(&self) -> u64 {
        self.0.device as u64
    }
}

pub(super) struct Nixl {
    // Rust drops fields in declaration order. Deregister while the agent is alive.
    _registrations: Vec<RegistrationHandle>,
    agent: Agent,
}

impl Nixl {
    pub fn register(layout: &Layout) -> Result<Self, Error> {
        if nixl_sys::is_stub() {
            return Err(Error::Unavailable);
        }

        // Only the serialized caller has entered the source CUDA context.
        // Progress through status polling, with no agent or UCX thread pool.
        let config = AgentConfig {
            enable_prog_thread: false,
            ..Default::default()
        };
        let agent =
            Agent::new_configured("sgl-local-pd", &config).map_err(failed("agent creation"))?;
        let (memory, mut params) = agent
            .get_plugin_params("UCX")
            .map_err(failed("UCX lookup"))?;
        if !memory.iter().any(|kind| matches!(kind, Ok(MemType::Vram))) {
            return Err(Error::Native("UCX lookup", "missing VRAM support".into()));
        }
        // This agent connects only to itself. UCX's self transport cannot
        // monitor a separate peer, so requesting peer failure handling can
        // make startup depend on a network device. Never apply this to peers.
        params
            .set("num_threads", "0")
            .map_err(failed("UCX progress mode"))?;
        params
            .set("ucx_error_handling_mode", "none")
            .map_err(failed("local UCX mode"))?;
        agent
            .create_backend("UCX", &params)
            .map_err(failed("UCX initialization"))?;
        let mut registrations = Vec::new();
        for &plane in layout.pools.iter().flatten() {
            let handle = agent
                .register_memory(&Region(plane), None)
                .map_err(failed("VRAM registration"))?;
            registrations.push(handle);
        }
        Ok(Self {
            _registrations: registrations,
            agent,
        })
    }
}

pub(super) struct Request {
    handle: XferRequest,
    _descriptors: [XferDescList<'static>; 2],
}

impl Backend for Nixl {
    type Request = Request;

    fn prepare(&self, pairs: impl Iterator<Item = [Span; 2]>) -> Result<Request, Error> {
        let list = || XferDescList::new(MemType::Vram).map_err(failed("descriptor list"));
        let mut lists = [list()?, list()?];
        for pair in pairs {
            for (list, span) in lists.iter_mut().zip(pair) {
                list.add_desc(span.address, span.bytes, span.device);
            }
        }
        let handle = self
            .agent
            .create_xfer_req(
                XferOp::Write,
                &lists[0],
                &lists[1],
                &self.agent.name(),
                None,
            )
            .map_err(failed("prepare"))?;
        Ok(Request {
            handle,
            _descriptors: lists,
        })
    }

    fn post(&self, request: &Request) -> Result<Poll<()>, Error> {
        let pending = self
            .agent
            .post_xfer_req(&request.handle, None)
            .map_err(failed("post"))?;
        Ok(if pending {
            Poll::Pending
        } else {
            Poll::Ready(())
        })
    }

    fn poll(&self, request: &Request) -> Result<Poll<()>, Error> {
        let status = self
            .agent
            .get_xfer_status(&request.handle)
            .map_err(failed("poll"))?;
        Ok(match status {
            XferStatus::Success => Poll::Ready(()),
            XferStatus::InProgress => Poll::Pending,
        })
    }
}
