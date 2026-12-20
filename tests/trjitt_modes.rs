//! Set TRJITT_LIB and select the tests matching the library's exports with --ignored.
#![cfg(feature = "trjitt-jit")]

use solana_sbpf::{
    assembler::assemble,
    ebpf,
    elf::Executable,
    error::{EbpfError, ProgramResult},
    memory_region::{MemoryMapping, MemoryRegion},
    program::{BuiltinFunctionDefinition, BuiltinProgram, SBPFVersion},
    test_utils::TestContextObject,
    trjitt_jit::{
        compile_trjitt_batch,
        TrjittCompileMode::{self, Compact, Full, Lazy, Quick, Tiered},
    },
    verifier::RequisiteVerifier,
    vm::{Config, EbpfVm, ExecutionMode},
};
use std::sync::Arc;

type Exe = Executable<TestContextObject>;
const RO: &[u8] = include_bytes!("elfs/rodata_section.so");
const CALL: &[u8] = include_bytes!("elfs/relative_call.so");

fn execute(exe: &Exe, input: &mut [u8], split: bool) -> (u64, ProgramResult) {
    let config = exe.get_config();
    let version = exe.get_sbpf_version();
    let mut stack = vec![0; config.stack_size()];
    let mut heap = [0u8; 128];
    let mut extra = [0u8; 8];
    let mut regions = vec![
        exe.get_ro_region(),
        MemoryRegion::new(&raw mut stack[..], ebpf::MM_STACK_START),
        MemoryRegion::new(&raw mut heap[..], ebpf::MM_HEAP_START),
        MemoryRegion::new(&raw mut *input, ebpf::MM_INPUT_START),
    ];
    if split {
        regions.push(MemoryRegion::new(
            &raw mut extra[..],
            ebpf::MM_INPUT_START + 512,
        ));
    }
    let mut context = TestContextObject::new(1000);
    // SAFETY: all backing buffers are disjoint and live throughout execution.
    context.memory_mapping = unsafe { MemoryMapping::new(regions, config, version).unwrap() };
    let mut vm = EbpfVm::new(exe.get_loader().clone(), version, &mut context, stack.len());
    vm.registers[1] = ebpf::MM_INPUT_START;
    vm.execute_program(exe, &mut ExecutionMode::Jit, &mut [])
}

fn run(exe: &Exe, input: &mut [u8], split: bool) -> (u64, u64) {
    let (cu, result) = execute(exe, input, split);
    (cu, result.unwrap())
}

fn check(exe: &Exe, mode: TrjittCompileMode, value: u64) {
    exe.verify::<RequisiteVerifier>().unwrap();
    let jit = exe.get_compiled_program().unwrap();
    let program = jit.as_trjitt().unwrap();
    assert_eq!(program.compile_mode(), Some(mode));
    if mode == Lazy && cfg!(target_arch = "x86_64") {
        assert_eq!(program.machine_code_length(), 0);
    } else {
        assert!(program.machine_code_length() > 0);
    }
    let mut first = None;
    for call in 1..=10 {
        let (cu, result) = run(exe, &mut [1], false);
        assert_eq!(result, value);
        assert_eq!(cu, *first.get_or_insert(cu));
        let expected = match mode {
            Tiered if call < 8 => Quick,
            Tiered => Full,
            Lazy | Compact if !cfg!(target_arch = "x86_64") => Full,
            other => other,
        };
        assert_eq!(program.active_preset(), Some(expected), "call {}", call);
        assert!(program.machine_code_length() > 0);
    }
}

#[test]
#[ignore = "requires mode-aware trjitt with TRJITT_OPT_PRESET unset"]
fn trjitt_registry_modes() {
    let loader = Arc::new(BuiltinProgram::new_loader(Config {
        trjitt_compile_mode: Tiered,
        ..Config::default()
    }));
    let exe = Exe::from_elf(CALL, loader).unwrap();
    exe.jit_compile_trjitt().unwrap();
    check(&exe, Tiered, 3);
    for mode in [Quick, Full, Compact, Lazy] {
        exe.jit_compile_trjitt_with_mode(mode).unwrap();
        check(&exe, mode, 3);
    }
}

#[test]
#[ignore = "requires mode-aware trjitt with ELF code snapshots"]
fn trjitt_elf_modes_and_batch() {
    let loader = Arc::new(BuiltinProgram::new_loader(Config::default()));
    for mode in [Full, Quick, Tiered, Compact, Lazy] {
        check(
            &Exe::from_elf_trjitt(RO, loader.clone(), mode).unwrap(),
            mode,
            42,
        );
    }
    let legacy: &[u8] = include_bytes!("elfs/rodata_section_sbpfv0.so");
    let items = [
        (CALL, Quick),
        (&[][..], Full),
        (RO, Tiered),
        (CALL, Full),
        (legacy, Quick),
        (RO, Compact),
        (CALL, Lazy),
    ];
    let batch = compile_trjitt_batch(&items, loader.clone()).unwrap();
    assert_eq!(batch.len(), items.len());
    assert!(matches!(batch[1], Err(EbpfError::TrjittCompile(-1))));
    for (i, expected) in [(0, 3), (2, 42), (3, 3), (4, 42), (5, 42), (6, 3)] {
        check(batch[i].as_ref().unwrap(), items[i].1, expected);
    }
    let singleton = compile_trjitt_batch(&[(CALL, Tiered)], loader).unwrap();
    check(singleton[0].as_ref().unwrap(), Tiered, 3);

    // The ELF ABI fixes depth at 64. A custom depth must still stop this call.
    let loader = Arc::new(BuiltinProgram::new_loader(Config {
        max_call_depth: 1,
        ..Config::default()
    }));
    let custom = compile_trjitt_batch(&[(CALL, Quick)], loader).unwrap();
    let exe = custom[0].as_ref().unwrap();
    exe.verify::<RequisiteVerifier>().unwrap();
    assert!(matches!(
        execute(exe, &mut [1], false).1,
        ProgramResult::Err(EbpfError::CallDepthExceeded)
    ));
}

#[test]
#[ignore = "requires a mode-aware library without the batch export"]
fn trjitt_serial_fallback() {
    let loader = Arc::new(BuiltinProgram::new_loader(Config::default()));
    let results = compile_trjitt_batch(&[(RO, Quick), (CALL, Full)], loader).unwrap();
    check(results[0].as_ref().unwrap(), Quick, 42);
    check(results[1].as_ref().unwrap(), Full, 3);
}

#[test]
#[ignore = "requires a library predating explicit presets"]
fn trjitt_legacy() {
    let loader = Arc::new(BuiltinProgram::new_loader(Config::default()));
    let results = compile_trjitt_batch(&[(RO, Full), (RO, Quick), (CALL, Tiered)], loader).unwrap();
    let exe = results[0].as_ref().unwrap();
    check(exe, Full, 42);
    for result in &results[1..] {
        assert!(matches!(result, Err(EbpfError::TrjittConfig(_))));
    }
    assert!(matches!(
        exe.jit_compile_trjitt_with_mode(Quick),
        Err(EbpfError::TrjittConfig(_))
    ));
    check(exe, Full, 42);
}

struct Intercept;
impl BuiltinFunctionDefinition<TestContextObject> for Intercept {
    type Error = std::io::Error;
    fn rust(
        context: &mut TestContextObject,
        _: u64,
        _: u64,
        len: u64,
        _: u64,
        _: u64,
    ) -> Result<u64, Self::Error> {
        if len > 128 {
            // A callback that changes the mapping epoch revokes the inline entry.
            context.memory_mapping.initialize().unwrap();
        }
        Ok(99)
    }
}

#[test]
#[ignore = "requires trjitt_host_enable_inline_mem"]
fn trjitt_inline_mem() {
    for (enabled, split, complete, len) in [
        (false, false, true, 16),
        (true, true, true, 16),
        (true, false, false, 16),
        (true, false, true, 129),
        (true, false, true, 16),
    ] {
        let mut loader = BuiltinProgram::new_loader(Config {
            enabled_sbpf_versions: SBPFVersion::V3..=SBPFVersion::V3,
            trjitt_inline_mem: enabled,
            ..Config::default()
        });
        // Intercept misses so a bypass is observable, including on split mappings.
        loader
            .register_definition::<Intercept>("sol_memset_")
            .unwrap();
        if complete {
            loader
                .register_definition::<Intercept>("sol_memcpy_")
                .unwrap();
            loader
                .register_definition::<Intercept>("sol_memcmp_")
                .unwrap();
        }
        let retry = if len > 128 {
            "mov64 r3, 16\nsyscall sol_memset_\n"
        } else {
            ""
        };
        let exe = assemble(
            &format!(
                "mov64 r2, 55\nmov64 r3, {}\nsyscall sol_memset_\n{}exit",
                len, retry
            ),
            Arc::new(loader),
        )
        .unwrap();
        exe.verify::<RequisiteVerifier>().unwrap();
        exe.jit_compile_trjitt().unwrap();
        let mut input = [0; 160];
        let result = run(&exe, &mut input, split);
        if enabled && !split && complete && len <= 128 {
            assert_eq!(result, (14, 0));
            assert_eq!(input[..len], [55; 16]);
            assert_eq!(input[len..], [0; 144]);
        } else {
            assert_eq!(result.1, 99);
            assert_eq!(input, [0; 160]);
        }
    }
}

#[test]
#[ignore = "requires TRJITT_LIB with TRJITT_EXT_REGION_GROWABLE support"]
fn trjitt_direct_mapping_growable_store() {
    use solana_sbpf::test_utils::run_program;
    use std::{cell::RefCell, rc::Rc};

    let loader = Arc::new(BuiltinProgram::new_loader(Config {
        enabled_sbpf_versions: SBPFVersion::V3..=SBPFVersion::V3,
        ..Config::default()
    }));

    for mode in [Full, Quick, Compact, Lazy] {
        // Positive test: account starts writable at 8 B inside a 16 B reserved backing buffer;
        // store at +0 hits in-bounds writable fast path, store at +8 triggers EXT_REGION_GROWABLE
        // callback to expand region to 16 B and succeeds!
        let grow_ok = assemble(
            "stxdw [r1+0], r1\nmov64 r2, 0x11223344\nstxdw [r1+8], r2\nldxdw r0, [r1+8]\nexit",
            loader.clone(),
        )
        .unwrap();
        grow_ok.verify::<RequisiteVerifier>().unwrap();
        grow_ok.jit_compile_trjitt_with_mode(mode).unwrap();

        let backing = Rc::new(RefCell::new([0u8; 16]));
        let mut region = MemoryRegion::new(&raw mut backing.borrow_mut()[..8], ebpf::MM_INPUT_START);
        region.access_violation_handler_payload = Some(0);
        let copy = backing.clone();
        let mut ctx = TestContextObject::new(100);
        let mut exec_mode = ExecutionMode::Jit;
        let res = run_program(
            &grow_ok,
            &mut ctx,
            vec![region],
            Some(Box::new(move |_, reg, _, _, vaddr, len| {
                let end = vaddr.saturating_sub(ebpf::MM_INPUT_START).saturating_add(len);
                if end <= 16 {
                    // SAFETY: `copy` outlives the mapping in `run_program`.
                    unsafe { reg.redirect(&raw mut copy.borrow_mut()[..16]) };
                }
            })),
            &mut exec_mode,
        )
        .result;
        assert_eq!(res.unwrap(), 0x11223344, "mode={:?}", mode);

        // Negative test: store at +24 exceeds the 16 B reservation; handler leaves region at 8 B,
        // and native JIT must fault cleanly with AccessViolation (never looping!).
        let grow_fail = assemble(
            "mov64 r2, 99\nstxdw [r1+24], r2\nmov64 r0, 1\nexit",
            loader.clone(),
        )
        .unwrap();
        grow_fail.verify::<RequisiteVerifier>().unwrap();
        grow_fail.jit_compile_trjitt_with_mode(mode).unwrap();

        let backing2 = Rc::new(RefCell::new([0u8; 16]));
        let mut region2 =
            MemoryRegion::new(&raw mut backing2.borrow_mut()[..8], ebpf::MM_INPUT_START);
        region2.access_violation_handler_payload = Some(0);
        let copy2 = backing2.clone();
        let mut ctx2 = TestContextObject::new(100);
        let mut exec_mode2 = ExecutionMode::Jit;
        let res_fail = run_program(
            &grow_fail,
            &mut ctx2,
            vec![region2],
            Some(Box::new(move |_, reg, _, _, vaddr, len| {
                let end = vaddr.saturating_sub(ebpf::MM_INPUT_START).saturating_add(len);
                if end <= 16 {
                    unsafe { reg.redirect(&raw mut copy2.borrow_mut()[..16]) };
                }
            })),
            &mut exec_mode2,
        )
        .result;
        assert!(
            matches!(res_fail, ProgramResult::Err(EbpfError::AccessViolation(..))),
            "expected AccessViolation for out-of-reservation store in mode={:?}, got {:?}",
            mode,
            res_fail
        );
    }
}
