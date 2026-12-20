//! Run with TRJITT_LIB set and cargo test --release --test trjitt_overhead -- --ignored --nocapture.
#![cfg(feature = "trjitt-jit")]

use solana_sbpf::{
    assembler::assemble,
    ebpf,
    error::ProgramResult,
    memory_region::{MemoryMapping, MemoryRegion},
    program::{BuiltinProgram, SBPFVersion},
    test_utils::TestContextObject,
    verifier::RequisiteVerifier,
    vm::{CallFrame, Config, EbpfVm, ExecutionMode},
};
use std::{hint::black_box, sync::Arc, time::Instant};

#[test]
#[ignore = "requires the external compiler library"]
fn compile_and_invoke() {
    let config = Config {
        enabled_sbpf_versions: SBPFVersion::V3..=SBPFVersion::V3,
        aligned_memory_mapping: false,
        ..Config::default()
    };
    let loader = Arc::new(BuiltinProgram::new_loader(config.clone()));
    let exe = assemble::<TestContextObject>("ldxdw r0, [r1+0]\nexit", loader.clone()).unwrap();
    exe.verify::<RequisiteVerifier>().unwrap();
    exe.jit_compile_trjitt().unwrap();
    let start = Instant::now();
    for _ in 0..1000 {
        exe.jit_compile_trjitt().unwrap();
    }
    println!("compile_ns={}", start.elapsed().as_nanos() / 1000);

    for count in [1, 21, 40] {
        let mut stack = vec![0u8; config.stack_size()];
        let mut heap = vec![0u8; 32768];
        let mut input = vec![[0u8; 8]; count];
        let mut regions = vec![
            exe.get_ro_region(),
            MemoryRegion::new(&raw mut stack[..], ebpf::MM_STACK_START),
            MemoryRegion::new(&raw mut heap[..], ebpf::MM_HEAP_START),
        ];
        for (i, buf) in input.iter_mut().enumerate() {
            buf[0] = i as u8 + 1;
            regions.push(MemoryRegion::new(
                &raw mut buf[..],
                ebpf::MM_INPUT_START + 17 * i as u64,
            ));
        }
        let mut context = TestContextObject::new(10_000_000);
        let version = exe.get_sbpf_version();
        // SAFETY: backing allocations are disjoint and live until after the VM and mapping.
        context.memory_mapping = unsafe { MemoryMapping::new(regions, &config, version).unwrap() };
        let mut vm = EbpfVm::new(loader.clone(), version, &mut context, config.stack_size());
        let mut frames = vec![CallFrame::default(); config.max_call_depth];
        let mut mode = ExecutionMode::Jit;
        vm.registers[1] = ebpf::MM_INPUT_START + 17 * (count as u64 - 1);
        let mut invoke = || {
            let (cu, result) = vm.execute_program(&exe, &mut mode, &mut frames);
            assert_eq!(cu, 2);
            assert!(matches!(black_box(result), ProgramResult::Ok(v) if v == count as u64));
        };
        invoke();
        let start = Instant::now();
        for _ in 0..500_000 {
            invoke();
        }
        println!(
            "inputs={count} invoke_ns={:.2}",
            start.elapsed().as_nanos() as f64 / 500_000.
        );
    }
}
