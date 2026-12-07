// B4 (VICTORY_VK_GPU_DESC=1): the view heap's buffer descriptors written on
// the card. See gpu.rs for the batch layout and the ordering rules; the
// compiled SPIR-V is gpu_desc_spv.rs (its header has the dxc command).
//
// One invocation per op entry (16 bytes, `uint4`) of a sealed batch:
//
// - TRANSLATE `{slot | 1 << 24, address lo, address hi, len}`: a storage
//   buffer descriptor of `len` bytes at the title address, turned into a
//   card address through the page table (one u64 per 64 KiB title page: the
//   card address of the page's first byte, 0 = not published). Every page of
//   the span must be published and contiguous on the card; otherwise the
//   slot gets the storage null (what a failed resolve writes on the CPU).
//   The descriptor is the verified `FastBufDesc` packing: `lo = card |
//   lo_mask`, `hi = (len - len_sub) as u32 | hi_mask`.
// - NULL `{slot | 2 << 24, kind}`: null `kind` (NullKind order).
// - LITERAL `{slot | 3 << 24, w0, w1, w2}` then PAYLOAD `{4 << 24, w3}`:
//   these 16 bytes, as the CPU made them (a CPU write to a slot whose card
//   write was still pending). The head writes them and clears both entries;
//   the payload's own invocation does nothing.
// - NOP (0): a cancelled op; cleared if it holds anything.
//
// Every invocation clears its entry after use, so the op ring is zero when
// the CPU reuses it (after the batch's timeline value passed).

#define OP_NOP 0u
#define OP_TRANSLATE 1u
#define OP_NULL 2u
#define OP_LITERAL 3u
#define OP_PAYLOAD 4u
#define TYPE_SHIFT 24u
#define SLOT_MASK 0xffffffu
#define PAGE_SHIFT 16u
#define PAGE_ENTRIES (1u << 23)
#define MAX_SPAN_PAGES 64u
#define NULL_KINDS 6u

struct Push {
    uint64_t ops;      // the batch's first op entry
    uint64_t pages;    // the page table
    uint64_t heap;     // binding 0 of the view heap (16 bytes a slot)
    uint64_t nulls;    // NULL_KINDS nulls of 16 bytes
    uint2 lo_mask;     // FastBufDesc::lo_mask (low, high word)
    uint2 hi_mask;     // FastBufDesc::hi_mask
    uint count;        // op entries in the batch
    uint len_sub;      // FastBufDesc::len_sub
    uint storage_null; // NullKind::Storage's index
    uint spare;
};
[[vk::push_constant]] Push p;

uint64_t page_entry(uint64_t page) {
    return vk::RawBufferLoad<uint64_t>(p.pages + 8ull * page, 8);
}

uint4 null_of(uint kind) {
    return vk::RawBufferLoad<uint4>(p.nulls + 16ull * min(kind, NULL_KINDS - 1u), 16);
}

// The storage descriptor of `[address, address + len)`, or the storage
// null when the span is not published whole and contiguous.
uint4 translate(uint64_t address, uint len) {
    if (len == 0u) {
        return null_of(p.storage_null);
    }
    uint64_t first = address >> PAGE_SHIFT;
    uint64_t last = (address + (uint64_t)(len - 1u)) >> PAGE_SHIFT;
    if (last >= (uint64_t)PAGE_ENTRIES || last - first >= (uint64_t)MAX_SPAN_PAGES) {
        return null_of(p.storage_null);
    }
    uint64_t e = page_entry(first);
    if (e == 0ull) {
        return null_of(p.storage_null);
    }
    uint n = (uint)(last - first);
    for (uint k = 1u; k <= n; k++) {
        if (page_entry(first + (uint64_t)k) != e + ((uint64_t)k << PAGE_SHIFT)) {
            return null_of(p.storage_null);
        }
    }
    uint64_t card = e + (address & 0xffffull);
    uint64_t lo_mask = (uint64_t)p.lo_mask.x | ((uint64_t)p.lo_mask.y << 32);
    uint64_t lo = card | lo_mask;
    uint hi_lo = (len - p.len_sub) | p.hi_mask.x;
    return uint4((uint)lo, (uint)(lo >> 32), hi_lo, p.hi_mask.y);
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= p.count) {
        return;
    }
    uint64_t at = p.ops + 16ull * (uint64_t)i;
    uint4 op = vk::RawBufferLoad<uint4>(at, 16);
    uint type = op.x >> TYPE_SHIFT;
    uint slot = op.x & SLOT_MASK;
    if (type == OP_PAYLOAD) {
        return;
    }
    uint4 desc;
    if (type == OP_TRANSLATE) {
        desc = translate((uint64_t)op.y | ((uint64_t)op.z << 32), op.w);
    } else if (type == OP_NULL) {
        desc = null_of(op.y);
    } else if (type == OP_LITERAL) {
        uint4 pay = vk::RawBufferLoad<uint4>(at + 16ull, 16);
        desc = uint4(op.y, op.z, op.w, pay.y);
        vk::RawBufferStore<uint4>(at + 16ull, uint4(0u, 0u, 0u, 0u), 16);
    } else {
        if (any(op != uint4(0u, 0u, 0u, 0u))) {
            vk::RawBufferStore<uint4>(at, uint4(0u, 0u, 0u, 0u), 16);
        }
        return;
    }
    vk::RawBufferStore<uint4>(p.heap + 16ull * (uint64_t)slot, desc, 16);
    vk::RawBufferStore<uint4>(at, uint4(0u, 0u, 0u, 0u), 16);
}
