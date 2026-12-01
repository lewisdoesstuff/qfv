//! `VICTORY_RECORD_VIEWS=1` (with `VICTORY_SLOT_VIEW=1`; skipped otherwise):
//! the heap sync puts an entry in the record map and its grave takes it out;
//! a buffer view's data stays current for each draw though its entry is made
//! once (a buffer written between two draws is seen by the second). GPU
//! tests: one at a time, with a timeout (`AGENTS.md`).

use super::{HostHeap, record_views};
use crate::host::{WHY_SYNC, compile, host, settle_now};
use windows::Win32::Graphics::Direct3D12::*;

/// The key and map of title slot `slot`'s entry: (entry, found in the map).
fn mapped(heap: &HostHeap, slot: u32, handle: u64) -> (u32, Option<u32>) {
    // SAFETY: a descriptor slot of the test's own.
    let record = unsafe { (handle as *const [u8; 32]).read_unaligned() };
    let (i, g) = record_views::key_of(&record).expect("a view of ours");
    let e = heap.entry_of(slot);
    let en = heap.entries.as_ref().unwrap().lock().unwrap();
    (e, en.map_for_tests().and_then(|m| m.find(i, g)))
}

/// What a child running a `VICTORY_RECORD_VIEWS` test gets
/// (`crate::test_child`) when its own process lacks it.
const VIEWS: [(&str, &str); 2] = [("VICTORY_RECORD_VIEWS", "1"), ("VICTORY_SLOT_VIEW", "1")];

#[test]
fn gpu_the_sync_puts_an_entry_in_the_map_and_its_grave_takes_it_out() {
    if !record_views::on() {
        crate::test_child::run_in_child(
            "record_views",
            &[
                "record_views_tests::gpu_the_sync_puts",
                "record_views_tests::gpu_a_buffer_written",
            ],
            &VIEWS,
            "VICTORY_RECORD_VIEWS is off",
        );
        return;
    }
    let Some(heap) = HostHeap::new(false, 64) else {
        return; // no host GPU
    };
    let saved = crate::host::set_submissions(40, 40);
    let slots = Box::new([[0u8; 32]; 8]);
    let a = slots[5].as_ptr() as u64;
    let (ta, tb) = (
        crate::resource::test_texture(4, 4),
        crate::resource::test_texture(8, 4),
    );
    crate::descriptor::create_srv(std::ptr::null(), ta, std::ptr::null(), a);
    // The sync's look: the entry made for draws and in the map.
    heap.entry_write(5, a, false);
    let (e, found) = mapped(&heap, 5, a);
    assert_ne!(e, 0);
    assert_eq!(found, Some(e), "in the map once the sync named it");
    // SAFETY: as in `mapped`.
    let old = unsafe { (a as *const [u8; 32]).read_unaligned() };
    let (oi, og) = record_views::key_of(&old).unwrap();
    // The title writes another view there: the old entry goes to its grave
    // and stays in the map until a submission begun after has run.
    crate::descriptor::create_srv(std::ptr::null(), tb, std::ptr::null(), a);
    heap.entry_write(5, a, false);
    let (e2, found2) = mapped(&heap, 5, a);
    assert_ne!(e2, e);
    assert_eq!(found2, Some(e2));
    let old_found = |heap: &HostHeap| {
        let en = heap.entries.as_ref().unwrap().lock().unwrap();
        en.map_for_tests().and_then(|m| m.find(oi, og))
    };
    heap.entries_ready();
    assert_eq!(old_found(&heap), Some(e), "kept while a list may read it");
    crate::host::set_submissions(41, 41);
    heap.entries_ready();
    assert_eq!(
        old_found(&heap),
        None,
        "out of the map once its grave is done"
    );
    crate::host::set_submissions(saved.0, saved.1);
}

const READ: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint slot; };
ByteAddressBuffer data : register(t0);
RWByteAddressBuffer outp : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { outp.Store(slot * 4, data.Load(0)); }
"#;

#[test]
fn gpu_a_buffer_written_between_two_draws_is_seen_by_the_second() {
    if !record_views::on() {
        crate::test_child::run_in_child(
            "record_views",
            &[
                "record_views_tests::gpu_the_sync_puts",
                "record_views_tests::gpu_a_buffer_written",
            ],
            &VIEWS,
            "VICTORY_RECORD_VIEWS is off",
        );
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let Some(heap) = HostHeap::new(false, 64) else {
        return;
    };
    let slots = Box::new([[0u8; 32]; 8]);
    let a = slots[3].as_ptr() as u64;
    let buffer = crate::resource::test_buffer(65536);
    // A raw view of the whole buffer (R32_TYPELESS, BUFFER, the default
    // mapping, 16,384 dwords, RAW).
    let desc: [u32; 10] = [27, 1, 0x1688, 0, 0, 0, 16384, 0, 1, 0];
    crate::descriptor::create_srv(std::ptr::null(), buffer, &desc, a);
    heap.entry_write(3, a, false);
    let (e, found) = mapped(&heap, 3, a);
    assert_eq!(found, Some(e));
    let view = crate::descriptor::view(a).expect("the view");
    let (shadow, address, _) = super::buffer_copy(&view).expect("a buffer view's copy");
    let code = compile(READ, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        .expect("the test's shader");
    // SAFETY: the shader's own root signature; plain creation.
    let (root, pso) = unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).unwrap();
        let pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };
    let out = crate::card_compare_tests::Gpu::buffer_on(&host.device, D3D12_HEAP_TYPE_DEFAULT, 256);
    let back =
        crate::card_compare_tests::Gpu::buffer_on(&host.device, D3D12_HEAP_TYPE_READBACK, 256);
    let mut lists = Vec::new();
    // A draw: the table's view made readable as the map's way does, then
    // the view's bytes read into `out[n]`.
    let draw = |n: u32, lists: &mut Vec<crate::host::HostList>| {
        let list = host.new_list().expect("a host list");
        crate::draw::record_view_readable(&list, &heap, 3, a, victory_shader::ResourceType::Srv);
        let va = shadow.gpu(address);
        // SAFETY: an open list; the copy and the output live.
        unsafe {
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list
                .SetComputeRoot32BitConstants(0, 1, [n].as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(1, va);
            list.list
                .SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        lists.push(list);
        settle_now(WHY_SYNC);
    };
    // SAFETY: the buffer's title memory, committed.
    unsafe { (address as *mut u32).write_volatile(0x1111_0001) };
    draw(0, &mut lists);
    // SAFETY: as above.
    unsafe { (address as *mut u32).write_volatile(0x2222_0002) };
    draw(1, &mut lists);
    let list = host.new_list().expect("a host list");
    // SAFETY: an open list; both buffers live.
    unsafe { list.list.CopyBufferRegion(&back, 0, &out, 0, 256) };
    list.close();
    host.execute(&[&list]);
    lists.push(list);
    settle_now(WHY_SYNC);
    let mut m = std::ptr::null_mut();
    // SAFETY: the read-back's mapping.
    let got = unsafe {
        back.Map(0, None, Some(&mut m)).unwrap();
        let v = std::slice::from_raw_parts(m.cast::<u32>(), 2).to_vec();
        back.Unmap(0, None);
        v
    };
    assert_eq!(got, [0x1111_0001, 0x2222_0002]);
}

/// `VICTORY_D1_LITE=1` (with `VICTORY_SLOT_VIEW=1`; skipped otherwise): the
/// sync's entry is made for draws and SLOT_VIEW's table names it; once the
/// title writes another view there and the sync looks again, the table
/// names the new one, made from the record there (what the verify checks).
#[test]
fn gpu_d1_lite_the_sync_makes_the_entry_the_slot_table_names() {
    if !record_views::lite() || record_views::on() {
        crate::test_child::run_self_in_child(
            &[("VICTORY_D1_LITE", "1"), ("VICTORY_SLOT_VIEW", "1")],
            "VICTORY_D1_LITE is off (or VICTORY_RECORD_VIEWS on)",
        );
        return;
    }
    let Some(heap) = HostHeap::new(false, 64) else {
        return; // no host GPU
    };
    let saved = crate::host::set_submissions(40, 40);
    let slots = Box::new([[0u8; 32]; 8]);
    let a = slots[5].as_ptr() as u64;
    let (ta, tb) = (
        crate::resource::test_texture(4, 4),
        crate::resource::test_texture(8, 4),
    );
    crate::descriptor::create_srv(std::ptr::null(), ta, std::ptr::null(), a);
    heap.entry_write(5, a, false);
    heap.entries_ready();
    assert_eq!(heap.entry_shows(5, a), Some((true, true)));
    let e = heap.entry_of(5);
    crate::descriptor::create_srv(std::ptr::null(), tb, std::ptr::null(), a);
    heap.entry_write(5, a, false);
    crate::host::set_submissions(41, 41);
    heap.entries_ready();
    assert_ne!(heap.entry_of(5), e);
    assert_eq!(heap.entry_shows(5, a), Some((true, true)));
    crate::host::set_submissions(saved.0, saved.1);
}
