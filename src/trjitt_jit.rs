//! trjitt JIT backend for `solana-sbpf` (`SBPF_JIT_BACKEND=trjitt`).
//!
//! trjitt is an sBPF JIT written in Lean 4 whose
//! optimizer and native emitters (AArch64, x86-64) are proved against a Lean model of sBPF.
//! This backend loads it at runtime from the shared library named by the `TRJITT_LIB`
//! environment variable (`libleansvm_jit.{dylib,so}`, built by trjitt's `lake build
//! libleansvm_jit`) through its host-embedding C ABI (`include/trjitt_host.h`):
//!
//! - `trjitt_host_compile_with_registries(code, len, entry_pc, sbpf_ver, cfg, sys_keys, sys_n, fn_pairs, fn_n, &prog)`: verify + resolve v0..v2 calls in Lean + optimize + emit;
//! - `trjitt_host_fn_ptr(prog)`: borrow the native entry, falling back to `trjitt_host_exec`
//!   for libraries predating the accessor;
//! - `trjitt_host_free(prog)`.
//!
//! There is no silent fallback: selecting this backend without a loadable `TRJITT_LIB` panics.
//!
//! # Native ABI (`include/trjitt_host.h`, `sizeof(TrjittNativeCtx) == 0x118`)
//!
//! - Fast-path flat region slots cover the four canonical regions (rodata, stack at `MM_STACK_START`,
//!   heap at `MM_HEAP_START`, input at `MM_INPUT_START`) with per-region store views (`*_wptr`/`*_wlen`).
//! - Multi-subregion (`direct_mapping`) and COW mappings are marshaled natively into the trailing
//!   `TrjittExtRegion` descriptor table (`ext_regions_ptr`, `ext_regions_count`) without collapsing
//!   `>= MM_INPUT_START` into a single contiguous buffer.
//! - Compilation honors `Config` (`text_vaddr`, `max_call_depth`, `stack_frame_size`) directly via
//!   `TrjittHostConfig` (no `callx` prefix re-basing).
//! - Cold fault handlers report exact `(fault_vaddr, fault_len, fault_kind)` so `DivideOverflow` vs
//!   `DivideByZero`, `UnsupportedInstruction` vs `CallOutsideTextSegment`, and exact
//!   `AccessViolation` / `StackAccessViolation` details are translated 1:1.

#![allow(clippy::arithmetic_side_effects)]

use std::convert::TryFrom;
use std::ffi::{c_void, CString};
use std::sync::OnceLock;

use crate::{
    ebpf,
    elf::Executable,
    error::{EbpfError, ProgramResult, StableResult},
    memory_region::{AccessType, MemoryMapping, MemoryRegion},
    program::{BuiltinFunction, SBPFVersion},
    vm::{ContextObject, EbpfVm},
};

/// Value written to `registers[11]` when a trjitt execution has no halting pc to report.
pub const UNKNOWN_PC: u64 = u64::MAX;

const EXIT_OK: u32 = 0;
const EXIT_OOC: u32 = 1;
const EXIT_DIV: u32 = 2;
const EXIT_ACCESS_VIOLATION: u32 = 3;
const EXIT_CALL_DEPTH: u32 = 4;
const EXIT_INVALID_CALL: u32 = 5;
const EXIT_OVERRUN: u32 = 6;
const EXIT_SYSCALL_ABORT: u32 = 7;

const FAULT_NONE: u32 = 0;
const FAULT_LOAD_AV: u32 = 1;
const FAULT_STORE_AV: u32 = 2;
const FAULT_STACK_GAP_AV: u32 = 3;
const FAULT_DIV_BY_ZERO: u32 = 4;
const FAULT_DIV_OVERFLOW: u32 = 5;
const FAULT_UNSUPPORTED_INSN: u32 = 6;
// One-shot success hint in fault_kind, consumed by the x64 syscall stub.
const HOST_REGIONS_UNCHANGED: u32 = 1 << 31;

const EXT_REGION_WRITABLE: u32 = 1 << 0;
const EXT_REGION_COW: u32 = 1 << 1;

const HOST_FLAG_EXEC_SEMANTICS: u32 = 1 << 0;

/// `struct TrjittExtRegion` from `include/trjitt_host.h` (`0x20` bytes).
#[repr(C)]
#[derive(Copy, Clone)]
struct TrjittExtRegion {
    vm_addr: u64,
    len: u64,
    host_ptr: *mut u8,
    flags: u32,
    region_index: u32,
}

/// Inline-first buffer for `TrjittExtRegion` descriptors: zero heap allocations and zero
/// stack-zeroing on the common path. The larger frame covers direct mappings
/// with up to 48 subregions before spilling to a Vec.
const EXT_INLINE_CAP: usize = 48;

struct ExtRegionsBuf<const N: usize> {
    inline: [std::mem::MaybeUninit<TrjittExtRegion>; N],
    len: usize,
    spill: Vec<TrjittExtRegion>,
}

impl<const N: usize> ExtRegionsBuf<N> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [const { std::mem::MaybeUninit::uninit() }; N],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }

    #[inline]
    fn inline_slice(&self) -> &[TrjittExtRegion] {
        // SAFETY: `self.inline[..self.len]` is initialized before `self.len` is incremented.
        unsafe {
            std::slice::from_raw_parts(self.inline.as_ptr().cast::<TrjittExtRegion>(), self.len)
        }
    }

    #[inline]
    fn push(&mut self, region: TrjittExtRegion) {
        if self.spill.is_empty() && self.len < N {
            self.inline[self.len].write(region);
            self.len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.reserve(N * 2);
                // SAFETY: `self.inline[..self.len]` is initialized.
                let init = unsafe {
                    std::slice::from_raw_parts(
                        self.inline.as_ptr().cast::<TrjittExtRegion>(),
                        self.len,
                    )
                };
                self.spill.extend_from_slice(init);
            }
            self.spill.push(region);
        }
    }

    #[inline]
    fn as_slice(&self) -> &[TrjittExtRegion] {
        if self.spill.is_empty() {
            self.inline_slice()
        } else {
            &self.spill
        }
    }
}

const _: () = assert!(std::mem::size_of::<TrjittExtRegion>() == 0x20);
const _: () = assert!(std::mem::offset_of!(TrjittExtRegion, vm_addr) == 0x00);
const _: () = assert!(std::mem::offset_of!(TrjittExtRegion, len) == 0x08);
const _: () = assert!(std::mem::offset_of!(TrjittExtRegion, host_ptr) == 0x10);
const _: () = assert!(std::mem::offset_of!(TrjittExtRegion, flags) == 0x18);
const _: () = assert!(std::mem::offset_of!(TrjittExtRegion, region_index) == 0x1C);

/// `struct TrjittHostConfig` from `include/trjitt_host.h` (`0x20` bytes).
#[repr(C)]
struct TrjittHostConfig {
    text_vaddr: u64,
    max_call_depth: u32,
    stack_frame_size: u32,
    enable_stack_frame_gaps: u32,
    flags: u32,
    reserved: u64,
}

const _: () = assert!(std::mem::size_of::<TrjittHostConfig>() == 0x20);
const _: () = assert!(std::mem::offset_of!(TrjittHostConfig, text_vaddr) == 0x00);
const _: () = assert!(std::mem::offset_of!(TrjittHostConfig, max_call_depth) == 0x08);
const _: () = assert!(std::mem::offset_of!(TrjittHostConfig, stack_frame_size) == 0x0C);
const _: () = assert!(std::mem::offset_of!(TrjittHostConfig, enable_stack_frame_gaps) == 0x10);

/// `struct TrjittNativeCtx` from `include/trjitt_host.h` (`0x118` bytes).
#[repr(C)]
struct TrjittNativeCtx {
    regs: [u64; 11],
    cu: i64,
    exit_code: u32,
    syscall_id: u32,
    rodata_ptr: *mut u8,
    rodata_len: u64,
    stack_ptr: *mut u8,
    stack_len: u64,
    heap_ptr: *mut u8,
    heap_len: u64,
    input_ptr: *mut u8,
    input_len: u64,
    rodata_vaddr: u64,
    syscall_trampoline: Option<unsafe extern "C" fn(*mut TrjittNativeCtx) -> i64>,
    user_data: *mut c_void,
    /// Written by the native code on every halt: the pc of the instruction that halted.
    halt_pc: u64,
    /// Store views: the region pointer, and the region length when it is writable, 0 when it is
    /// read-only.
    stack_wptr: *mut u8,
    stack_wlen: u64,
    heap_wptr: *mut u8,
    heap_wlen: u64,
    input_wptr: *mut u8,
    input_wlen: u64,
    /// Extended fault details written on fault (zeroed on entry).
    fault_vaddr: u64,
    fault_len: u32,
    fault_kind: u32,
    /// Optional multi-region `direct_mapping` / COW table (NULL / 0 when unused).
    ext_regions_ptr: *const TrjittExtRegion,
    ext_regions_count: u64,
}

const _: () = assert!(std::mem::size_of::<TrjittNativeCtx>() == 0x118);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, rodata_ptr) == 0x68);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, rodata_vaddr) == 0xA8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, syscall_trampoline) == 0xB0);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, user_data) == 0xB8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, halt_pc) == 0xC0);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, stack_wptr) == 0xC8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, input_wlen) == 0xF0);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, fault_vaddr) == 0xF8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, fault_len) == 0x100);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, fault_kind) == 0x104);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, ext_regions_ptr) == 0x108);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, ext_regions_count) == 0x110);

#[repr(C)]
struct TrjittHostProgram {
    _opaque: [u8; 0],
}

type CompileWithRegistriesFn = unsafe extern "C" fn(
    *const u8,
    u64,
    u64,
    u32,
    *const TrjittHostConfig,
    *const u32,
    u64,
    *const u32,
    u64,
    *mut *mut TrjittHostProgram,
) -> i64;
type CodeLenFn = unsafe extern "C" fn(*const TrjittHostProgram) -> u64;
type CodePtrFn = unsafe extern "C" fn(*const TrjittHostProgram) -> *const u8;
type Entry = unsafe extern "C" fn(*mut TrjittNativeCtx);
type GetEntry = unsafe extern "C" fn(*const TrjittHostProgram) -> Option<Entry>;
type ExecFn = unsafe extern "C" fn(*const TrjittHostProgram, *mut TrjittNativeCtx) -> i64;
type FreeFn = unsafe extern "C" fn(*mut TrjittHostProgram);
type CtxSizeFn = unsafe extern "C" fn() -> u64;

struct TrjittLib {
    compile_with_registries: CompileWithRegistriesFn,
    code_len: CodeLenFn,
    code_ptr: CodePtrFn,
    exec: ExecFn,
    get_entry: Option<GetEntry>,
    exec_semantics: Option<ExecFn>,
    free: FreeFn,
}

static LIB: OnceLock<TrjittLib> = OnceLock::new();

/// `true` when `SBPF_JIT_BACKEND=trjitt` or `SBPF_JIT_BACKEND=trjitt-sem`.
pub fn selected_by_env() -> bool {
    static SELECTED: OnceLock<bool> = OnceLock::new();
    *SELECTED.get_or_init(|| {
        std::env::var("SBPF_JIT_BACKEND")
            .map(|v| {
                let s = v.trim();
                s.eq_ignore_ascii_case("trjitt")
                    || s.eq_ignore_ascii_case("trjitt-sem")
                    || s.eq_ignore_ascii_case("trjitt_sem")
            })
            .unwrap_or(false)
    })
}

/// `true` when `SBPF_JIT_BACKEND=trjitt-sem` (execute formal Lean `Trjitt.Sbpf.runFuel`
/// directly instead of native JIT machine code).
pub fn semantics_mode_by_env() -> bool {
    static SEM: OnceLock<bool> = OnceLock::new();
    *SEM.get_or_init(|| {
        std::env::var("SBPF_JIT_BACKEND")
            .map(|v| {
                let s = v.trim();
                s.eq_ignore_ascii_case("trjitt-sem") || s.eq_ignore_ascii_case("trjitt_sem")
            })
            .unwrap_or(false)
    })
}

unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str, path: &str) -> T {
    let cname = CString::new(name).unwrap();
    let p = libc::dlsym(handle, cname.as_ptr());
    if p.is_null() {
        panic!(
            "trjitt backend: symbol `{}` not found in TRJITT_LIB={}",
            name, path
        );
    }
    std::mem::transmute_copy::<*mut c_void, T>(&p)
}

unsafe fn opt_sym<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).unwrap();
    let p = libc::dlsym(handle, cname.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

fn lib() -> &'static TrjittLib {
    LIB.get_or_init(|| {
        let path = std::env::var("TRJITT_LIB").unwrap_or_else(|_| {
            panic!(
                "SBPF_JIT_BACKEND=trjitt/trjitt-sem requires TRJITT_LIB to name trjitt's \
                 libleansvm_jit shared library"
            )
        });
        let cpath = CString::new(path.clone()).unwrap();
        // SAFETY: loading a shared library; its initializers are the Lean runtime's.
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { std::ffi::CStr::from_ptr(libc::dlerror()) };
            panic!(
                "trjitt backend: dlopen(TRJITT_LIB={}) failed: {:?}",
                path, err
            );
        }
        unsafe {
            let ctx_size: CtxSizeFn = sym(handle, "trjitt_host_ctx_size", &path);
            let size = ctx_size();
            if size != std::mem::size_of::<TrjittNativeCtx>() as u64 {
                panic!(
                    "trjitt backend: TrjittNativeCtx is {} bytes in {}, expected {}",
                    size,
                    path,
                    std::mem::size_of::<TrjittNativeCtx>()
                );
            }
            TrjittLib {
                compile_with_registries: sym(handle, "trjitt_host_compile_with_registries", &path),
                code_len: sym(handle, "trjitt_host_code_len", &path),
                code_ptr: sym(handle, "trjitt_host_code_ptr", &path),
                exec: sym(handle, "trjitt_host_exec", &path),
                get_entry: opt_sym(handle, "trjitt_host_fn_ptr"),
                exec_semantics: opt_sym(handle, "trjitt_host_exec_semantics"),
                free: sym(handle, "trjitt_host_free", &path),
            }
        }
    })
}

/// trjitt's version numbering: 0..3. SBPFv4 differs from v3 only in requiring aligned
/// memory mapping, which is a property of the [`MemoryMapping`], not of the instruction set.
fn map_version(ver: SBPFVersion) -> Option<u32> {
    match ver {
        SBPFVersion::V0 => Some(0),
        SBPFVersion::V1 => Some(1),
        SBPFVersion::V2 => Some(2),
        SBPFVersion::V3 | SBPFVersion::V4 => Some(3),
        SBPFVersion::Reserved => None,
    }
}

/// A program compiled by trjitt to host machine code (or prepared for formal `Sbpf.runFuel`).
pub struct TrjittJitProgram {
    prog: *mut TrjittHostProgram,
    code_ptr: *const u8,
    code_len: usize,
    fn_ptr: Option<Entry>,
    is_semantics: bool,
}

// SAFETY: the compiled program is immutable after compilation and `trjitt_host_exec` only
// reads it; all per-execution state lives in the caller's `TrjittNativeCtx`.
unsafe impl Send for TrjittJitProgram {}
unsafe impl Sync for TrjittJitProgram {}

impl Drop for TrjittJitProgram {
    fn drop(&mut self) {
        // SAFETY: `prog` came from `trjitt_host_compile` and is released exactly once.
        unsafe { (lib().free)(self.prog) }
    }
}

impl std::fmt::Debug for TrjittJitProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrjittJitProgram")
            .field("code_len", &self.code_len)
            .finish()
    }
}

/// Collect sorted flat `u32` registry tables for verified Lean `v0..v2` `CALL_IMM` resolution
/// (`Trjitt.LegacyRegistry.resolveLegacyCalls`). Returns empty zero-alloc vecs on `v3`/`v4`
/// (`static_syscalls`). Raw `.text` bytes are never cloned or mutated in Rust.
fn collect_legacy_registries<C: ContextObject>(executable: &Executable<C>) -> (Vec<u32>, Vec<u32>) {
    if executable.get_sbpf_version().static_syscalls() {
        return (Vec::new(), Vec::new());
    }
    let mut syscall_keys: Vec<u32> = executable
        .get_loader()
        .get_function_registry()
        .keys()
        .collect();
    syscall_keys.sort_unstable();

    let mut func_pairs: Vec<(u32, u32)> = executable
        .get_function_registry()
        .iter()
        .filter_map(|(key, (_, target_pc))| u32::try_from(target_pc).ok().map(|pc| (key, pc)))
        .collect();
    func_pairs.sort_unstable_by_key(|&(k, _)| k);
    let mut func_keys_and_pcs = Vec::with_capacity(func_pairs.len() * 2);
    for (key, target_pc) in func_pairs {
        func_keys_and_pcs.push(key);
        func_keys_and_pcs.push(target_pc);
    }
    (syscall_keys, func_keys_and_pcs)
}

/// Match the C wrapper exactly, including the strict exclusive-end check.
/// Saturating addition rejects a range wrapping through address zero.
#[inline]
fn below_la48(ptr: *const u8, len: u64) -> bool {
    len == 0 || (!ptr.is_null() && (ptr as u64).saturating_add(len) < (1u64 << 47))
}

/// Unaligned mappings usually have four entries. Aligned mappings insert
/// a placeholder in the unused program slot. Any other layout takes the
/// general path, including pending COW and split accounts.
#[inline]
fn fill_canonical(
    ctx: &mut TrjittNativeCtx,
    regions: &[MemoryRegion],
    lower_rodata: bool,
    native: bool,
) -> bool {
    let (ro, stack, heap, input) = match regions {
        [ro, s, h, i] => (ro, s, h, i),
        [a, b, s, h, i] if lower_rodata && b.is_empty() => (a, s, h, i),
        [a, b, s, h, i] if !lower_rodata && a.is_empty() => (b, s, h, i),
        _ => return false,
    };
    let base = if lower_rodata {
        ebpf::MM_RODATA_START
    } else {
        ebpf::MM_BYTECODE_START
    };
    if ro.vm_addr_range().start != base
        || ro.host_buffer().is_mutable()
        || ro.access_violation_handler_payload.is_some()
        || stack.vm_addr_range().start != ebpf::MM_STACK_START
        || heap.vm_addr_range().start != ebpf::MM_HEAP_START
        || input.vm_addr_range().start != ebpf::MM_INPUT_START
        || !stack.host_buffer().is_mutable()
        || !heap.host_buffer().is_mutable()
        || !input.host_buffer().is_mutable()
        || stack.len().max(heap.len()).max(input.len()) > ebpf::MM_REGION_SIZE as usize
    {
        return false;
    }
    let view = |r: &MemoryRegion| {
        let hb = r.host_buffer();
        (hb.ptr().cast::<u8>() as *mut u8, hb.len() as u64)
    };
    let r = view(ro);
    let s = view(stack);
    let h = view(heap);
    let i = view(input);
    if native
        && !(below_la48(r.0, r.1)
            && below_la48(s.0, s.1)
            && below_la48(h.0, h.1)
            && below_la48(i.0, i.1))
    {
        return false;
    }
    ctx.rodata_vaddr = base;
    (ctx.rodata_ptr, ctx.rodata_len) = r;
    (ctx.stack_ptr, ctx.stack_len) = s;
    (ctx.stack_wptr, ctx.stack_wlen) = s;
    (ctx.heap_ptr, ctx.heap_len) = h;
    (ctx.heap_wptr, ctx.heap_wlen) = h;
    (ctx.input_ptr, ctx.input_len) = i;
    (ctx.input_wptr, ctx.input_wlen) = i;
    ctx.ext_regions_ptr = std::ptr::null();
    ctx.ext_regions_count = 0;
    true
}

/// Fill the four flat region slots of `ctx` and the optional multi-region `ext_regions` table
/// from `mapping`. Returns `None` on an invalid native address and `Some(true)` iff any mapped region is a pending read-only COW region
/// (`!writable && access_violation_handler_payload.is_some()`).
///
/// Canonical regions and the first non-COW input header populate the fast flat
/// slots (`rodata`, `stack`, `heap`, `input`). Remaining subregions (`direct_mapping`),
/// slots >= 5, non-base regions, or pending read-only COW regions are marshaled into
/// `ext_regions` without collapsing `>= MM_INPUT_START` into a single buffer.
///
/// Note on `solana-sbpf` COW semantics (`MemoryMapping::map_fast`): a region whose `HostBuffer`
/// is already `Mutable` permits direct stores without invoking the `access_violation_handler`
/// even when `access_violation_handler_payload.is_some()` (e.g. writable `direct_mapping`
/// accounts and post-COW redirected accounts), so `EXT_REGION_WRITABLE` depends strictly on
/// `hb.is_mutable()`.
fn fill_regions<const N: usize>(
    ctx: &mut TrjittNativeCtx,
    ext_regions: &mut ExtRegionsBuf<N>,
    mapping: &MemoryMapping,
    lower_rodata: bool,
    native: bool,
) -> Option<bool> {
    ext_regions.clear();
    if N == 5 && fill_canonical(ctx, mapping.get_regions(), lower_rodata, native) {
        return Some(false);
    }
    ctx.rodata_ptr = std::ptr::null_mut();
    ctx.rodata_len = 0;
    ctx.stack_ptr = std::ptr::null_mut();
    ctx.stack_len = 0;
    ctx.heap_ptr = std::ptr::null_mut();
    ctx.heap_len = 0;
    ctx.input_ptr = std::ptr::null_mut();
    ctx.input_len = 0;
    ctx.stack_wptr = std::ptr::null_mut();
    ctx.stack_wlen = 0;
    ctx.heap_wptr = std::ptr::null_mut();
    ctx.heap_wlen = 0;
    ctx.input_wptr = std::ptr::null_mut();
    ctx.input_wlen = 0;
    ctx.rodata_vaddr = if lower_rodata {
        ebpf::MM_RODATA_START
    } else {
        ebpf::MM_BYTECODE_START
    };

    // Both mapping implementations sort by VM address. Neighbours in the
    // nonempty sequence suffice to detect every split slot. Keep original indices.
    let mut regions = mapping
        .get_regions()
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_empty())
        .peekable();
    let mut previous = u64::MAX;
    let ro_slot = u64::from(!lower_rodata);
    let mut has_cow = false;
    while let Some((i, r)) = regions.next() {
        let start = r.vm_addr_range().start;
        let slot = start >> ebpf::VIRTUAL_ADDRESS_BITS;
        let unique = previous != slot
            && !regions.peek().is_some_and(|(_, next)| {
                next.vm_addr_range().start >> ebpf::VIRTUAL_ADDRESS_BITS == slot
            });
        previous = slot;
        let hb = r.host_buffer();
        let ptr = hb.ptr().cast::<u8>() as *mut u8;
        let len = hb.len() as u64;
        if native && !below_la48(ptr, len) {
            return None;
        }
        let writable = hb.is_mutable();
        let cow = !writable && r.access_violation_handler_payload.is_some();
        has_cow |= cow;
        // The mapping guarantees disjoint ranges. The flat guard checks the
        // header's exact length; later accounts keep their original indices.
        if unique || (start == ebpf::MM_INPUT_START && !cow) {
            if slot == ro_slot
                && !writable
                && !cow
                && (!lower_rodata || start == ebpf::MM_RODATA_START)
            {
                ctx.rodata_ptr = ptr;
                ctx.rodata_len = len;
                ctx.rodata_vaddr = start;
                continue;
            }
            if len <= (1u64 << ebpf::VIRTUAL_ADDRESS_BITS) {
                let flat = match start {
                    ebpf::MM_STACK_START => Some((
                        &mut ctx.stack_ptr,
                        &mut ctx.stack_len,
                        &mut ctx.stack_wptr,
                        &mut ctx.stack_wlen,
                    )),
                    ebpf::MM_HEAP_START => Some((
                        &mut ctx.heap_ptr,
                        &mut ctx.heap_len,
                        &mut ctx.heap_wptr,
                        &mut ctx.heap_wlen,
                    )),
                    ebpf::MM_INPUT_START => Some((
                        &mut ctx.input_ptr,
                        &mut ctx.input_len,
                        &mut ctx.input_wptr,
                        &mut ctx.input_wlen,
                    )),
                    _ => None,
                };
                if let Some((p, l, wp, wl)) = flat {
                    *p = ptr;
                    *l = len;
                    *wp = ptr;
                    *wl = if writable { len } else { 0 };
                    // Pending COW needs a descriptor for stores as well as a flat read view.
                    if !cow {
                        continue;
                    }
                }
            }
        }

        ext_regions.push(TrjittExtRegion {
            vm_addr: start,
            len,
            host_ptr: ptr,
            flags: if writable {
                EXT_REGION_WRITABLE
            } else if cow {
                EXT_REGION_COW
            } else {
                0
            },
            region_index: i as u32,
        });
    }

    let slice = ext_regions.as_slice();
    ctx.ext_regions_ptr = if slice.is_empty() {
        std::ptr::null()
    } else {
        slice.as_ptr()
    };
    ctx.ext_regions_count = slice.len() as u64;
    if native
        && !below_la48(
            ctx.ext_regions_ptr.cast(),
            std::mem::size_of_val(slice) as u64,
        )
    {
        return None;
    }
    Some(has_cow)
}

struct TrampolineState<'a, 'b, C: ContextObject, const N: usize> {
    vm: &'a mut EbpfVm<'b, C>,
    lower_rodata: bool,
    native: bool,
    mapping_version: (u64, u64),
    ext_regions: ExtRegionsBuf<N>,
    /// Error the trampoline decided (unresolved syscall).
    pending: Option<EbpfError>,
}

impl<C: ContextObject, const N: usize> TrampolineState<'_, '_, C, N> {
    /// A syscall may replace arbitrary regions. Recheck redirected buffers before
    /// resuming native code, but leave the descriptors alone on an unchanged epoch.
    /// Returns whether the mapping is unchanged, or None on validation failure.
    fn refresh(&mut self, ctx: &mut TrjittNativeCtx) -> Option<bool> {
        let mapping = self.vm.memory();
        let version = mapping.version();
        if version == self.mapping_version {
            return Some(true);
        }
        if fill_regions(
            ctx,
            &mut self.ext_regions,
            mapping,
            self.lower_rodata,
            self.native,
        )
        .is_none()
        {
            self.pending = Some(EbpfError::JitNotCompiled);
            ctx.exit_code = EXIT_ACCESS_VIOLATION;
            return None;
        }
        self.mapping_version = version;
        Some(false)
    }
}

unsafe extern "C" fn syscall_trampoline<C: ContextObject, const N: usize>(
    ctx_ptr: *mut TrjittNativeCtx,
) -> i64 {
    let ctx = &mut *ctx_ptr;
    let state = &mut *ctx.user_data.cast::<TrampolineState<'_, '_, C, N>>();
    let vm = &mut *state.vm;
    // Pending copy-on-write / access-violation handler dispatch (signaled by non-zero
    // `fault_kind` from `trjitt-sem`; normal syscalls always enter with `FAULT_NONE`).
    if ctx.fault_kind == FAULT_STORE_AV || ctx.fault_kind == FAULT_LOAD_AV {
        let access_type = if ctx.fault_kind == FAULT_STORE_AV {
            AccessType::Store
        } else {
            AccessType::Load
        };
        let due = (vm.previous_instruction_meter as i64 - ctx.cu).max(0) as u64;
        vm.context().consume(due);
        vm.due_insn_count = 0;
        let res = crate::memory_region::map_with_access_violation_handler(
            vm.context(),
            access_type,
            ctx.fault_vaddr,
            ctx.fault_len as u64,
        );
        vm.previous_instruction_meter = vm.context().get_remaining();
        ctx.cu = vm.previous_instruction_meter as i64;
        if state.refresh(ctx).is_none() {
            return EXIT_ACCESS_VIOLATION as i64;
        }
        return match res {
            StableResult::Ok(_) => {
                ctx.fault_vaddr = 0;
                ctx.fault_len = 0;
                ctx.fault_kind = FAULT_NONE;
                ctx.exit_code = EXIT_OK;
                0
            }
            StableResult::Err(err) => {
                state.pending = Some(err);
                ctx.exit_code = EXIT_ACCESS_VIOLATION;
                EXIT_ACCESS_VIOLATION as i64
            }
        };
    }
    let Some((_, (function, _))) = vm
        .loader
        .get_function_registry()
        .lookup_by_key(ctx.syscall_id)
    else {
        state.pending = Some(EbpfError::UnsupportedInstruction);
        ctx.exit_code = EXIT_SYSCALL_ABORT;
        return EXIT_SYSCALL_ABORT as i64;
    };
    let function: BuiltinFunction<C> = function;
    vm.due_insn_count = (vm.previous_instruction_meter as i64 - ctx.cu).max(0) as u64;
    vm.registers[0..11].copy_from_slice(&ctx.regs);
    vm.invoke_function(function);
    vm.due_insn_count = 0;
    ctx.cu = vm.previous_instruction_meter as i64;
    let Some(unchanged) = state.refresh(ctx) else {
        return EXIT_ACCESS_VIOLATION as i64;
    };
    match &state.vm.program_result {
        ProgramResult::Ok(value) => {
            ctx.regs[0] = *value;
            if cfg!(target_arch = "x86_64") && state.native && unchanged {
                ctx.fault_kind = HOST_REGIONS_UNCHANGED;
            }
            0
        }
        ProgramResult::Err(_) => {
            ctx.exit_code = EXIT_SYSCALL_ABORT;
            EXIT_SYSCALL_ABORT as i64
        }
    }
}

impl TrjittJitProgram {
    /// Compile `executable` with trjitt (or prepare formal `Sbpf.runFuel` when
    /// `SBPF_JIT_BACKEND=trjitt-sem`).
    pub fn compile<C: ContextObject>(executable: &Executable<C>) -> Result<Self, EbpfError> {
        let flags = if semantics_mode_by_env() {
            HOST_FLAG_EXEC_SEMANTICS
        } else {
            0
        };
        Self::compile_with_flags(executable, flags)
    }

    /// Explicitly prepare `executable` for direct execution through formal Lean
    /// `Trjitt.Sbpf.runFuel` (`TRJITT_HOST_FLAG_EXEC_SEMANTICS`).
    pub fn compile_semantics<C: ContextObject>(
        executable: &Executable<C>,
    ) -> Result<Self, EbpfError> {
        Self::compile_with_flags(executable, HOST_FLAG_EXEC_SEMANTICS)
    }

    fn compile_with_flags<C: ContextObject>(
        executable: &Executable<C>,
        flags: u32,
    ) -> Result<Self, EbpfError> {
        let lib = lib();
        let is_semantics = (flags & HOST_FLAG_EXEC_SEMANTICS) != 0;
        if is_semantics && lib.exec_semantics.is_none() {
            panic!(
                "SBPF_JIT_BACKEND=trjitt-sem requires `trjitt_host_exec_semantics` in TRJITT_LIB \
                 (rebuild `libleansvm_jit` with Trjitt.ExecSemHost)"
            );
        }
        let ver =
            map_version(executable.get_sbpf_version()).ok_or(EbpfError::UnsupportedInstruction)?;
        let config = executable.get_config();
        let (text_vaddr, text) = executable.get_text_bytes();
        let (syscall_keys, func_keys_and_pcs) = collect_legacy_registries(executable);
        let entry_pc = executable.get_entrypoint_instruction_offset() as u64;
        // solana-sbpf v0.28 removed runtime stack frame guard gaps (Config has no
        // `enable_stack_frame_gaps` field; `interpreter.rs` always bumps `r10` by
        // `config.stack_frame_size` on fixed-frame versions and allocates `stack_frame_size *
        // max_call_depth` contiguous bytes).
        let host_cfg = TrjittHostConfig {
            text_vaddr,
            max_call_depth: u32::try_from(config.max_call_depth)
                .map_err(|_| EbpfError::JitNotCompiled)?,
            stack_frame_size: u32::try_from(config.stack_frame_size)
                .map_err(|_| EbpfError::JitNotCompiled)?,
            enable_stack_frame_gaps: 0,
            flags,
            reserved: 0,
        };
        let sys_ptr = if syscall_keys.is_empty() {
            std::ptr::null()
        } else {
            syscall_keys.as_ptr()
        };
        let func_ptr = if func_keys_and_pcs.is_empty() {
            std::ptr::null()
        } else {
            func_keys_and_pcs.as_ptr()
        };
        let mut prog: *mut TrjittHostProgram = std::ptr::null_mut();
        // SAFETY: `text`, `host_cfg`, `syscall_keys`, and `func_keys_and_pcs` outlive the call;
        // `prog` is an out-parameter. Raw `.text` is passed un-mutated into verified Lean.
        let status = unsafe {
            (lib.compile_with_registries)(
                text.as_ptr(),
                text.len() as u64,
                entry_pc,
                ver,
                &host_cfg,
                sys_ptr,
                syscall_keys.len() as u64,
                func_ptr,
                (func_keys_and_pcs.len() / 2) as u64,
                &mut prog,
            )
        };
        if status != 0 || prog.is_null() {
            eprintln!(
                "trjitt backend: trjitt_host_compile_with_registries returned {}",
                status
            );
            return Err(match status {
                -7..=-2 => EbpfError::UnsupportedInstruction,
                _ => EbpfError::JitNotCompiled,
            });
        }
        let code_len = unsafe { (lib.code_len)(prog) } as usize;
        let code_ptr = unsafe { (lib.code_ptr)(prog) };
        // SAFETY: this handle owns its immutable mapping until Drop. Older libraries
        // and programs prepared for the interpreter use their checked entry points.
        let fn_ptr = if is_semantics {
            None
        } else {
            lib.get_entry.and_then(|get| unsafe { get(prog) })
        };
        Ok(Self {
            prog,
            fn_ptr,
            code_ptr,
            code_len,
            is_semantics,
        })
    }

    /// Length of the emitted host machine code in bytes.
    pub fn machine_code_length(&self) -> usize {
        self.code_len
    }

    /// Read-only slice of the emitted host machine code bytes.
    pub fn machine_code_bytes(&self) -> &[u8] {
        if self.code_ptr.is_null() || self.code_len == 0 {
            &[]
        } else {
            // SAFETY: `self.code_ptr` is mapped RX for `self.code_len` bytes until `Drop`.
            unsafe { std::slice::from_raw_parts(self.code_ptr, self.code_len) }
        }
    }

    /// Bytes of host machine code retained by this program.
    pub fn mem_size(&self) -> usize {
        self.code_len
    }

    /// Execute against `vm`, writing back `vm.registers`, `vm.due_insn_count` and
    /// `vm.program_result`.
    pub(crate) fn invoke<C: ContextObject>(
        &self,
        executable: &Executable<C>,
        vm: &mut EbpfVm<C>,
        registers: [u64; 12],
    ) {
        if vm.memory().get_regions().len() <= 5 {
            self.invoke_sized::<C, 5>(executable, vm, registers)
        } else {
            self.invoke_sized::<C, EXT_INLINE_CAP>(executable, vm, registers)
        }
    }

    // Separate frames keep the large direct-mapping scratch array off the canonical path.
    #[inline(never)]
    fn invoke_sized<C: ContextObject, const N: usize>(
        &self,
        executable: &Executable<C>,
        vm: &mut EbpfVm<C>,
        registers: [u64; 12],
    ) {
        let lower_rodata = executable.get_sbpf_version().enable_lower_rodata_vaddr();
        let mut ctx = TrjittNativeCtx {
            regs: [0; 11],
            cu: vm.previous_instruction_meter as i64,
            exit_code: 0,
            syscall_id: 0,
            rodata_ptr: std::ptr::null_mut(),
            rodata_len: 0,
            stack_ptr: std::ptr::null_mut(),
            stack_len: 0,
            heap_ptr: std::ptr::null_mut(),
            heap_len: 0,
            input_ptr: std::ptr::null_mut(),
            input_len: 0,
            rodata_vaddr: 0,
            syscall_trampoline: Some(syscall_trampoline::<C, N>),
            user_data: std::ptr::null_mut(),
            halt_pc: UNKNOWN_PC,
            stack_wptr: std::ptr::null_mut(),
            stack_wlen: 0,
            heap_wptr: std::ptr::null_mut(),
            heap_wlen: 0,
            input_wptr: std::ptr::null_mut(),
            input_wlen: 0,
            fault_vaddr: 0,
            fault_len: 0,
            fault_kind: FAULT_NONE,
            ext_regions_ptr: std::ptr::null(),
            ext_regions_count: 0,
        };
        ctx.regs.copy_from_slice(&registers[0..11]);
        let mapping_version = vm.memory().version();
        let mut state = TrampolineState {
            vm,
            lower_rodata,
            native: !self.is_semantics,
            mapping_version,
            ext_regions: ExtRegionsBuf::<N>::new(),
            pending: None,
        };
        if (state.native
            && !below_la48((&raw const ctx).cast(), std::mem::size_of_val(&ctx) as u64))
            || fill_regions(
                &mut ctx,
                &mut state.ext_regions,
                state.vm.memory(),
                state.lower_rodata,
                state.native,
            )
            .is_none()
        {
            panic!("trjitt backend: a guest region or the context lies outside the 47-bit range");
        }
        ctx.user_data = (&raw mut state).cast::<c_void>();
        // SAFETY: `ctx` points at live host buffers of the mapping and `state.ext_regions` for
        // the entire native/semantics call; the trampoline only runs while `state` is alive.
        let rc = unsafe {
            if let Some(entry) = self.fn_ptr {
                // The fresh context has zero exit/fault fields. All native ranges were
                // validated at construction and are revalidated on each mapping change.
                entry(&mut ctx);
                i64::from(ctx.exit_code)
            } else if self.is_semantics {
                let exec_sem = lib()
                    .exec_semantics
                    .expect("trjitt-sem: exec_semantics verified at compile time");
                exec_sem(self.prog, &mut ctx)
            } else {
                (lib().exec)(self.prog, &mut ctx)
            }
        };
        let TrampolineState { vm, pending, .. } = state;
        if rc == -10 {
            panic!("trjitt backend: a guest region or the context lies outside the 47-bit range");
        }

        vm.registers[0..11].copy_from_slice(&ctx.regs);
        vm.registers[11] = ctx.halt_pc;
        vm.due_insn_count = (vm.previous_instruction_meter as i64 - ctx.cu).max(0) as u64;
        vm.program_result = match ctx.exit_code {
            EXIT_OK => ProgramResult::Ok(ctx.regs[0]),
            EXIT_OOC => ProgramResult::Err(EbpfError::ExceededMaxInstructions),
            EXIT_DIV => match ctx.fault_kind {
                FAULT_DIV_OVERFLOW => ProgramResult::Err(EbpfError::DivideOverflow),
                FAULT_DIV_BY_ZERO | _ => ProgramResult::Err(EbpfError::DivideByZero),
            },
            EXIT_ACCESS_VIOLATION => {
                // The interpreter reaches an access violation through the mapping's second
                // attempt, which settles the due instructions into the context object.
                let due = vm.due_insn_count;
                vm.context().consume(due);
                vm.previous_instruction_meter = vm.context().get_remaining();
                vm.due_insn_count = 0;
                if let Some(err) = pending {
                    ProgramResult::Err(err)
                } else {
                    let access_type = match ctx.fault_kind {
                        FAULT_STORE_AV => AccessType::Store,
                        FAULT_LOAD_AV | FAULT_STACK_GAP_AV | _ => AccessType::Load,
                    };
                    if ctx.fault_kind != FAULT_NONE && ctx.fault_len > 0 {
                        match vm
                            .memory()
                            .map(access_type, ctx.fault_vaddr, ctx.fault_len as u64)
                        {
                            StableResult::Err(err) => ProgramResult::Err(err),
                            StableResult::Ok(_) => ProgramResult::Err(EbpfError::AccessViolation(
                                access_type,
                                ctx.fault_vaddr,
                                ctx.fault_len as u64,
                                "unknown",
                            )),
                        }
                    } else {
                        ProgramResult::Err(EbpfError::AccessViolation(
                            access_type,
                            ctx.fault_vaddr,
                            ctx.fault_len as u64,
                            "unknown",
                        ))
                    }
                }
            }
            EXIT_CALL_DEPTH => ProgramResult::Err(EbpfError::CallDepthExceeded),
            EXIT_INVALID_CALL => match ctx.fault_kind {
                FAULT_UNSUPPORTED_INSN => ProgramResult::Err(EbpfError::UnsupportedInstruction),
                _ => ProgramResult::Err(EbpfError::CallOutsideTextSegment),
            },
            EXIT_OVERRUN => ProgramResult::Err(EbpfError::ExecutionOverrun),
            EXIT_SYSCALL_ABORT => match pending {
                Some(err) => ProgramResult::Err(err),
                // The builtin already stored its exact `EbpfError::SyscallError`.
                None => std::mem::replace(&mut vm.program_result, ProgramResult::Ok(0)),
            },
            other => panic!("trjitt backend: unknown native exit code {}", other),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::Config;

    fn zeroed_ctx() -> TrjittNativeCtx {
        TrjittNativeCtx {
            regs: [0; 11],
            cu: 0,
            exit_code: 0,
            syscall_id: 0,
            rodata_ptr: std::ptr::null_mut(),
            rodata_len: 0,
            stack_ptr: std::ptr::null_mut(),
            stack_len: 0,
            heap_ptr: std::ptr::null_mut(),
            heap_len: 0,
            input_ptr: std::ptr::null_mut(),
            input_len: 0,
            rodata_vaddr: 0,
            syscall_trampoline: None,
            user_data: std::ptr::null_mut(),
            halt_pc: UNKNOWN_PC,
            stack_wptr: std::ptr::null_mut(),
            stack_wlen: 0,
            heap_wptr: std::ptr::null_mut(),
            heap_wlen: 0,
            input_wptr: std::ptr::null_mut(),
            input_wlen: 0,
            fault_vaddr: 0,
            fault_len: 0,
            fault_kind: FAULT_NONE,
            ext_regions_ptr: std::ptr::null(),
            ext_regions_count: 0,
        }
    }

    #[test]
    fn native_address_bounds() {
        let limit = 1usize << 47;
        assert!(below_la48(std::ptr::null(), 0));
        assert!(!below_la48(std::ptr::null(), 1));
        assert!(below_la48((limit - 2) as *const u8, 1));
        assert!(!below_la48((limit - 2) as *const u8, 2));
        assert!(!below_la48(limit as *const u8, 1));
        assert!(!below_la48(usize::MAX as *const u8, 2));
    }

    #[test]
    fn ext_regions_buf_inline_and_spill() {
        let mut buf = ExtRegionsBuf::<EXT_INLINE_CAP>::new();
        assert!(buf.as_slice().is_empty());
        assert_eq!(buf.spill.capacity(), 0);

        for i in 0..EXT_INLINE_CAP {
            buf.push(TrjittExtRegion {
                vm_addr: ebpf::MM_INPUT_START + (i as u64) * 64,
                len: 64,
                host_ptr: std::ptr::null_mut(),
                flags: EXT_REGION_WRITABLE,
                region_index: i as u32,
            });
        }
        assert_eq!(buf.as_slice().len(), EXT_INLINE_CAP);
        assert_eq!(
            buf.spill.capacity(),
            0,
            "must not heap-allocate within the inline capacity"
        );

        // The next region spills while preserving earlier entries.
        buf.push(TrjittExtRegion {
            vm_addr: ebpf::MM_INPUT_START + (EXT_INLINE_CAP as u64) * 64,
            len: 64,
            host_ptr: std::ptr::null_mut(),
            flags: EXT_REGION_COW,
            region_index: EXT_INLINE_CAP as u32,
        });
        assert_eq!(buf.as_slice().len(), EXT_INLINE_CAP + 1);
        assert_eq!(buf.as_slice()[0].region_index, 0);
        assert_eq!(buf.as_slice()[EXT_INLINE_CAP].flags, EXT_REGION_COW);

        // Reuse after clear uses inline storage again.
        buf.clear();
        assert!(buf.as_slice().is_empty());
        buf.push(TrjittExtRegion {
            vm_addr: ebpf::MM_INPUT_START,
            len: 16,
            host_ptr: std::ptr::null_mut(),
            flags: EXT_REGION_WRITABLE,
            region_index: 7,
        });
        assert_eq!(buf.as_slice().len(), 1);
        assert_eq!(buf.as_slice()[0].region_index, 7);
    }

    #[test]
    fn fill_regions_direct_mapping_writable_payload_and_ro_cow() {
        let ro = [1u8; 64];
        let mut stack = [0u8; 4096];
        let mut heap = [0u8; 1024];
        let hdr = [0u8; 80];
        let mut accts: Vec<Vec<u8>> = (0..10).map(|i| vec![i as u8; 128]).collect();
        let cfg = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };

        // Case 1: 10 writable direct_mapping accounts WITH access_violation_handler_payload = Some(i)
        // (exact layout of `bench_direct_mapping_10x1mb` when `accounts_ro = false`).
        let mut regions_rw = vec![
            MemoryRegion::new(&raw const ro[..], ebpf::MM_RODATA_START),
            MemoryRegion::new(&raw mut stack[..], ebpf::MM_STACK_START),
            MemoryRegion::new(&raw mut heap[..], ebpf::MM_HEAP_START),
            MemoryRegion::new(&raw const hdr[..], ebpf::MM_INPUT_START),
        ];
        let mut cursor = ebpf::MM_INPUT_START + hdr.len() as u64;
        for (i, acct) in accts.iter_mut().enumerate() {
            let mut r = MemoryRegion::new(&raw mut acct[..], cursor);
            r.access_violation_handler_payload = Some(i as u16);
            regions_rw.push(r);
            cursor += acct.len() as u64;
        }
        let mapping_rw = unsafe { MemoryMapping::new(regions_rw, &cfg, SBPFVersion::V3).unwrap() };
        let mut ctx = zeroed_ctx();
        let mut ext = ExtRegionsBuf::<EXT_INLINE_CAP>::new();
        let has_cow = fill_regions(&mut ctx, &mut ext, &mapping_rw, true, true).unwrap();
        assert!(
            !has_cow,
            "already-writable accounts must not be marked pending COW"
        );
        assert_eq!(ext.spill.capacity(), 0, "10 ext regions must stay on stack");
        assert_eq!(ctx.rodata_len, ro.len() as u64);
        assert_eq!(ctx.stack_wlen, stack.len() as u64);
        assert_eq!(ctx.heap_wlen, heap.len() as u64);
        assert_eq!(ctx.input_ptr.cast_const(), hdr.as_ptr());
        assert_eq!(ctx.input_len, hdr.len() as u64);
        assert_eq!(ctx.input_wlen, 0);
        assert_eq!(ctx.ext_regions_count, 10);
        for (i, entry) in ext.as_slice().iter().enumerate() {
            assert_eq!(entry.region_index, i as u32 + 4);
            assert_eq!(
                entry.flags & EXT_REGION_WRITABLE,
                EXT_REGION_WRITABLE,
                "writable direct_mapping account must expose EXT_REGION_WRITABLE"
            );
            assert_eq!(entry.flags & EXT_REGION_COW, 0);
        }

        // Case 2: 10 read-only COW direct_mapping accounts (`accounts_ro = true`).
        let mut regions_cow = vec![
            MemoryRegion::new(&raw const ro[..], ebpf::MM_RODATA_START),
            MemoryRegion::new(&raw mut stack[..], ebpf::MM_STACK_START),
            MemoryRegion::new(&raw mut heap[..], ebpf::MM_HEAP_START),
            MemoryRegion::new(&raw const hdr[..], ebpf::MM_INPUT_START),
        ];
        cursor = ebpf::MM_INPUT_START + hdr.len() as u64;
        for (i, acct) in accts.iter().enumerate() {
            let mut r = MemoryRegion::new(&raw const acct[..], cursor);
            r.access_violation_handler_payload = Some(i as u16);
            regions_cow.push(r);
            cursor += acct.len() as u64;
        }
        let mapping_cow =
            unsafe { MemoryMapping::new(regions_cow, &cfg, SBPFVersion::V3).unwrap() };
        let has_cow2 = fill_regions(&mut ctx, &mut ext, &mapping_cow, true, true).unwrap();
        assert!(
            has_cow2,
            "read-only COW accounts must report has_cow = true"
        );
        assert_eq!(ctx.input_len, hdr.len() as u64);
        assert_eq!(ctx.input_wlen, 0);
        assert_eq!(ctx.ext_regions_count, 10);
        for (i, entry) in ext.as_slice().iter().enumerate() {
            assert_eq!(entry.region_index, i as u32 + 4);
            assert_eq!(entry.flags & EXT_REGION_WRITABLE, 0);
            assert_eq!(entry.flags & EXT_REGION_COW, EXT_REGION_COW);
        }
    }

    #[test]
    fn empty_regions_do_not_split_or_hide_input_slots() {
        let cfg = Config {
            aligned_memory_mapping: false,
            ..Config::default()
        };
        let input = [9u8; 16];
        let tail = [10u8; 8];
        let mut first = MemoryRegion::new(&raw const input[..], ebpf::MM_INPUT_START);
        first.access_violation_handler_payload = Some(1);
        let mut ctx = zeroed_ctx();
        let mut ext = ExtRegionsBuf::<5>::new();
        for split in [true, false] {
            let mut regions = vec![
                first.clone(),
                MemoryRegion::new(&raw const input[..0], ebpf::MM_INPUT_START + 17),
            ];
            if split {
                regions.push(MemoryRegion::new(
                    &raw const tail[..],
                    ebpf::MM_INPUT_START + 18,
                ));
            }
            let mapping = unsafe { MemoryMapping::new(regions, &cfg, SBPFVersion::V3).unwrap() };
            assert_eq!(
                fill_regions(&mut ctx, &mut ext, &mapping, true, true),
                Some(true)
            );
            assert_eq!(ctx.input_len, if split { 0 } else { input.len() as u64 });
            assert_eq!(ctx.input_wlen, 0);
            assert_eq!(ext.as_slice()[0].flags, EXT_REGION_COW);
            if split {
                assert_eq!(ext.as_slice()[1].region_index, 2);
            } else {
                assert_eq!(ctx.ext_regions_count, 1);
            }
        }
    }

    #[test]
    fn collect_legacy_registries_v0_and_v3() {
        use crate::{
            program::{BuiltinProgram, FunctionRegistry},
            test_utils::TestContextObject,
        };
        use std::sync::Arc;

        fn dummy_sys(
            _vm: crate::vm::EncryptedHostAddressToEbpfVm<TestContextObject>,
            _a: u64,
            _b: u64,
            _c: u64,
            _d: u64,
            _e: u64,
        ) {
        }
        fn dummy_cg(_jit: &mut crate::program::JitCompiler<TestContextObject>) {}

        let mut loader = BuiltinProgram::<TestContextObject>::new_loader(Config::default());
        loader
            .register_function("sol_log_", (dummy_sys, dummy_cg))
            .unwrap();
        loader
            .register_function("abort", (dummy_sys, dummy_cg))
            .unwrap();
        let loader = Arc::new(loader);

        let mut fn_reg = FunctionRegistry::default();
        fn_reg
            .register_function(0xdead_beef, "fn_b", 12usize)
            .unwrap();
        fn_reg
            .register_function(0x0000_0042, "fn_a", 4usize)
            .unwrap();
        let exit_insn = [ebpf::EXIT, 0, 0, 0, 0, 0, 0, 0];

        // V0: produces sorted flat u32 syscall keys + sorted (key, target_pc) pairs.
        let exe_v0 = Executable::<TestContextObject>::from_text_bytes(
            &exit_insn,
            loader.clone(),
            SBPFVersion::V0,
            fn_reg,
        )
        .unwrap();
        let (sys_v0, fn_v0) = collect_legacy_registries(&exe_v0);
        let mut expected_sys = vec![
            ebpf::hash_symbol_name(b"sol_log_"),
            ebpf::hash_symbol_name(b"abort"),
        ];
        expected_sys.sort_unstable();
        assert_eq!(sys_v0, expected_sys);
        let mut expected_fn = vec![
            (0x0000_0042u32, 4u32),
            (ebpf::hash_symbol_name(b"entrypoint"), 0u32),
            (0xdead_beefu32, 12u32),
        ];
        expected_fn.sort_unstable_by_key(|&(k, _)| k);
        let expected_fn_flat: Vec<u32> =
            expected_fn.into_iter().flat_map(|(k, p)| [k, p]).collect();
        assert_eq!(fn_v0, expected_fn_flat);

        // V3: static syscalls -> empty zero-alloc registry tables.
        let exe_v3 = Executable::<TestContextObject>::from_text_bytes(
            &exit_insn,
            loader,
            SBPFVersion::V3,
            FunctionRegistry::default(),
        )
        .unwrap();
        let (sys_v3, fn_v3) = collect_legacy_registries(&exe_v3);
        assert!(sys_v3.is_empty() && sys_v3.capacity() == 0);
        assert!(fn_v3.is_empty() && fn_v3.capacity() == 0);
    }
}
