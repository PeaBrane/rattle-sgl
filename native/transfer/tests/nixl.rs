//! Opt-in, weight-free contents check. Use --features nixl --test nixl -- --ignored.
#![cfg(unix)]

use sgl_transfer::{Plane, Transfer};
use std::ffi::{c_char, c_int, c_void};
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::ptr::null_mut;
use std::slice::from_ref;

const SLOTS: usize = 12 * 16;
const WORDS: usize = 512;
const STRIDE: usize = WORDS * size_of::<u32>();
type Handle = *mut c_void;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(name: *const c_char, mode: c_int) -> Handle;
    fn dlsym(handle: Handle, name: *const c_char) -> Handle;
}

fn pattern(tag: u32, plane: usize, i: usize) -> u32 {
    let key = tag * 1_000_000 + i as u32;
    if plane == 0 { key } else { 2 * key + 7 }
}

#[test]
#[ignore = "requires Linux, --features nixl, CUDA-capable UCX and two visible GPUs"]
fn bidirectional_contents() {
    if !cfg!(all(target_os = "linux", feature = "nixl")) {
        panic!("run on Linux with --features nixl");
    }
    // Dynamically resolve driver calls so ordinary CPU tests need no CUDA SDK.
    let lib = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) };
    assert!(!lib.is_null(), "missing libcuda.so.1");
    macro_rules! driver {
        ($name:ident($($ty:ty),*)) => {{
            let name = concat!(stringify!($name), "\0");
            let p = unsafe { dlsym(lib, name.as_ptr().cast()) };
            assert!(!p.is_null(), "missing {}", stringify!($name));
            // SAFETY: signatures below match the 64-bit Driver API. Keep lib loaded.
            unsafe { std::mem::transmute::<Handle, unsafe extern "C" fn($($ty),*) -> i32>(p) }
        }};
    }
    let init = driver!(cuInit(u32));
    let get = driver!(cuDeviceGet(*mut i32, i32));
    let retain = driver!(cuDevicePrimaryCtxRetain(*mut Handle, i32));
    let bind = driver!(cuCtxSetCurrent(Handle));
    let alloc = driver!(cuMemAlloc_v2(*mut u64, usize));
    let upload = driver!(cuMemcpyHtoD_v2(u64, *const c_void, usize));
    let download = driver!(cuMemcpyDtoH_v2(Handle, u64, usize));
    let sync = driver!(cuCtxSynchronize());

    // SAFETY: use distinct device allocations and retain both primary contexts
    // and all allocations until this test process exits, even on error.
    assert_eq!(unsafe { init(0) }, 0);
    let pools = [0, 1].map(|device| {
        let mut ordinal = 0;
        let mut context = null_mut();
        assert_eq!(unsafe { get(&mut ordinal, device as i32) }, 0);
        assert_eq!(unsafe { retain(&mut context, ordinal) }, 0);
        assert_eq!(unsafe { bind(context) }, 0);
        let planes = [0, 1].map(|_| {
            let mut address = 0;
            let bytes = SLOTS * STRIDE;
            assert_eq!(unsafe { alloc(&mut address, bytes) }, 0);
            Plane {
                device,
                address,
                bytes,
                slot_bytes: STRIDE,
            }
        });
        (context, planes)
    });
    let fill = |device: usize, slots: Range<usize>, tag: u32| {
        assert!(slots.start < slots.end && slots.end <= SLOTS);
        let (context, planes) = pools[device];
        assert_eq!(unsafe { bind(context) }, 0);
        for (i, plane) in planes.iter().enumerate() {
            let data: Vec<_> = (slots.start * WORDS..slots.end * WORDS)
                .map(|j| pattern(tag, i, j))
                .collect();
            let dst = plane.address + (slots.start * STRIDE) as u64;
            // SAFETY: the range is inside this plane, with no outstanding copy.
            assert_eq!(
                unsafe { upload(dst, data.as_ptr().cast(), slots.len() * STRIDE) },
                0
            );
            assert_eq!(unsafe { sync() }, 0);
        }
    };
    fill(0, 0..SLOTS, 0);
    fill(1, 0..SLOTS, 1);
    assert_eq!(unsafe { bind(pools[0].0) }, 0);
    // SAFETY: initialization is fenced. A single lane serializes all subsequent
    // access, including readbacks. Never reuse a pool after an uncertain copy.
    let lane = unsafe { Transfer::new(pools[0].1.to_vec(), pools[1].1.to_vec()) }.unwrap();
    let mut lane = ManuallyDrop::new(lane);
    let mut copy = |from: usize, ranges: &[Range<usize>], tags: &[[u32; SLOTS]; 2]| {
        assert_eq!(unsafe { bind(pools[from].0) }, 0);
        lane.copy(from, ranges).unwrap();
        for (device, &(context, planes)) in pools.iter().enumerate() {
            assert_eq!(unsafe { bind(context) }, 0);
            for (i, plane) in planes.iter().enumerate() {
                let mut data = vec![0u32; SLOTS * WORDS];
                // SAFETY: the synchronous read covers exactly one completed plane.
                assert_eq!(
                    unsafe { download(data.as_mut_ptr().cast(), plane.address, plane.bytes) },
                    0
                );
                for (j, word) in data.into_iter().enumerate() {
                    let expected = pattern(tags[device][j / WORDS], i, j);
                    assert_eq!(word, expected, "device {device}, plane {i}, word {j}");
                }
            }
        }
    };
    let mut tags = [[0; SLOTS], [1; SLOTS]];
    tags[1][..128].fill(0);
    copy(0, from_ref(&(0..128)), &tags);
    tags[1][128..157].fill(0);
    copy(0, from_ref(&(128..157)), &tags);

    // Distinguish the page completed on decode from both original copies.
    fill(1, 144..160, 2);
    tags[1][144..160].fill(2);
    tags[0][144..160].fill(2);
    copy(1, from_ref(&(144..160)), &tags);
    tags[0][160..163].fill(1);
    tags[0][177..192].fill(1);
    copy(1, &[177..192, 160..163], &tags);

    // Deregister only on success, under the same context as registration.
    assert_eq!(unsafe { bind(pools[0].0) }, 0);
    let _ = ManuallyDrop::into_inner(lane);
    assert_eq!(unsafe { bind(null_mut()) }, 0);
}
