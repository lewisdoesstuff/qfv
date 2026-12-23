use super::*;

#[test]
fn loaded_rows_survive_placement_without_a_gpu_image() {
    // One row of eight words, as in the 0x14404D956 crash. The
    // descriptor intentionally has no host layout. All data is synthetic.
    let (rows, words) = row_dimensions(13);
    assert_eq!((rows, words), (1, 8));
    let len = (rows * words * 4) as usize;
    let mut placement: Vec<u8> = [0x12345678, ROW_END, 2, 3, 4, 5, 6, 7, 8]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let expected = placement[..len].to_vec();
    let handle = layer::hand_out_loaded(&layer::Loaded {
        texture: 0,
        desc: [0; 14],
        memory: placement.as_ptr() as usize,
        size: placement.len() as u64,
        row_prefix_len: len,
    });
    layer::field_names(handle, true);
    placement.fill(0);
    assert!(layer::memory_start(handle, len).is_none());
    assert!(layer::placed_row_prefix(handle, len + 1).is_none());
    let recovered = rows_memory(handle, len);
    layer::field_names(handle, false);
    assert!(layer::placed_row_prefix(handle, len).is_none());
    assert_eq!(&*recovered, expected.as_slice());
}

#[test]
fn a_short_placement_supplies_only_its_original_words() {
    // The reader stops at ROW_END, so the rest of this eight-word row
    // need not be present. Bytes beyond the allocation must not be read.
    let bytes: Vec<u8> = [42, ROW_END]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let handle = layer::hand_out_loaded(&layer::Loaded {
        texture: 0,
        desc: [0; 14],
        memory: bytes.as_ptr() as usize,
        size: bytes.len() as u64,
        row_prefix_len: 32,
    });
    layer::field_names(handle, true);
    let recovered = rows_memory(handle, 32);
    layer::field_names(handle, false);
    assert_eq!(&*recovered, bytes.as_slice());
}
