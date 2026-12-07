// BCPack's entropy stage on the card (B2 Phase 2a): records byte for byte
// as victory_formats::bcpack::decode_lanes makes them on the CPU. See
// bcpack_gpu.rs for the batch layout and the round structure; the compiled
// SPIR-V is bcpack_gpu_spv.rs (its header has the dxc command).
//
// One workgroup of 16 invocations per stream, invocation j the stream's
// rANS lane j (lanes past the layout's 12 or 16 idle). Each round:
//  1. every lane not stalled steps on its own state;
//  2. lanes that want a byte flag it; each counts the wanting lanes before
//     it (`prefix`): lane j takes byte `in + prefix` iff
//     prefix < min(8, len - in), as the CPU's lane-order schedule;
//  3. lanes holding a symbol and not stalled deliver it into the block's
//     record (groupshared, stored whole once the block is complete).
// Every invocation folds the same shared flags, so the loop and the
// barriers stay uniform.

#define LANES 16u
#define HEADER_WORDS 8u
#define BUCKETS 9u
#define MODEL_WORDS 101u // freq 9, start 10, recip lo 9, recip hi 9, window buckets 64
#define AT_START 9u
#define AT_RECIP_LO 19u
#define AT_RECIP_HI 28u
#define AT_BUCKET 37u
#define RANS_LOW 0x1000000u
#define ROUND_BYTES 8u

struct Push {
    uint64_t tables;
    uint64_t input;
    uint64_t output;
    uint64_t spare;
};
[[vk::push_constant]] Push p;

groupshared uint wants[LANES];
groupshared uint delivered[LANES];
// The current block's record (at most 16 lanes x 2 symbols = 32 bytes).
groupshared uint record[8];

uint table(uint i) { return vk::RawBufferLoad<uint>(p.tables + 4ull * i); }
uint in_word(uint i) { return vk::RawBufferLoad<uint>(p.input + 4ull * i); }
uint in_byte(uint at) { return (in_word(at >> 2) >> ((at & 3u) * 8u)) & 0xffu; }

struct Lane {
    uint width;   // symbol bits - 1 at the full alphabet
    uint phase;   // 0 header, 1 length (low byte), 2 length high byte, 3 payload
    bool long_;
    bool reset;
    uint model;
    bool need;
    bool has_latch;
    uint latch;
    bool has_out;
    uint out_;
    bool stalled;
    uint x;
    uint left;
};

// `Lane::step` of bcpack.rs: take the latched byte (header, length or
// payload) and decode at most one symbol.
void step(inout Lane l) {
    if (l.phase != 3u) {
        if (!l.has_latch) {
            return;
        }
        uint b = l.latch;
        l.has_latch = false;
        l.need = true;
        if (l.phase == 0u) {
            // The top two bits shrink the alphabet.
            l.model = ((l.width - (b >> 6)) * 16u + (b & 15u)) & 0xffu;
            l.reset = (b & 0x10u) != 0u;
            l.long_ = (b & 0x20u) != 0u;
            l.left = 0u;
            l.phase = 1u;
        } else if (l.phase == 1u) {
            if (l.long_) {
                l.left = b;
                l.phase = 2u;
            } else {
                l.left = b + 1u;
                l.phase = 3u;
            }
        } else {
            l.left = ((b << 8) | l.left) + 257u;
            l.phase = 3u;
        }
        return;
    }
    uint x = l.x;
    if (x < RANS_LOW && l.has_latch) {
        l.has_latch = false;
        l.left -= 1u;
        x = (x << 8) | l.latch;
    }
    l.need = l.left != 0u && !l.has_latch;
    if (x > RANS_LOW) {
        uint base = l.model * MODEL_WORDS;
        uint slot = x & 0xffffu;
        // The bucket of the slot's 256-slot window, then the starts past it.
        uint window = slot >> 8;
        uint b = (table(base + AT_BUCKET + (window >> 2)) >> ((window & 3u) * 8u)) & 0xffu;
        while (table(base + AT_START + b + 1u) <= slot) {
            b += 1u;
        }
        uint sym;
        uint f;
        uint rem;
        if (b == 0u) {
            // Symbol 0 owns slots 1 .. f[0] - 1.
            sym = 0u;
            f = table(base) - 1u;
            rem = slot - 1u;
        } else {
            // Bucket b holds 2^(b-1) symbols of frequency f[b]; the
            // reciprocal ceil(2^32 / f) divides exactly below 2^16.
            uint offset = slot - table(base + AT_START + b);
            uint64_t recip = (uint64_t)table(base + AT_RECIP_LO + b)
                | ((uint64_t)table(base + AT_RECIP_HI + b) << 32);
            uint q = (uint)(((uint64_t)offset * recip) >> 32);
            f = table(base + b);
            sym = (1u << (b - 1u)) + q;
            rem = offset - q * f;
        }
        l.x = (x >> 16) * f + rem;
        l.has_out = true;
        l.out_ = sym & 0xffu;
    } else if (l.left != 0u) {
        l.x = x;
    } else {
        // The fragment ends; a byte read in this step does not reach the
        // carried state.
        l.phase = 0u;
        l.need = !l.has_latch;
        if (l.reset) {
            l.x = 0u;
        }
    }
}

[numthreads(16, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint j = local.x;
    uint h = group.x * HEADER_WORDS;
    uint src_at = in_word(h);
    uint src_len = in_word(h + 1u);
    uint rec_at = in_word(h + 2u);
    uint blocks = in_word(h + 3u);
    uint widths_lo = in_word(h + 4u);
    uint widths_hi = in_word(h + 5u);
    uint shape = in_word(h + 6u);
    uint result_at = in_word(h + 7u);
    uint lanes = shape & 0xffu;
    uint per = shape >> 8;
    uint stride = lanes * per;
    uint target = blocks * per;
    bool active = j < lanes;
    uint full = (1u << lanes) - 1u;
    uint my_bit = 1u << j;

    Lane l;
    l.width = ((j < 8u ? widths_lo : widths_hi) >> ((j & 7u) * 4u)) & 15u;
    l.phase = 0u;
    l.long_ = false;
    l.reset = false;
    l.model = 0u;
    l.need = true;
    l.has_latch = false;
    l.latch = 0u;
    l.has_out = false;
    l.out_ = 0u;
    l.stalled = false;
    l.x = 0u;
    l.left = 0u;

    if (j < 8u) {
        record[j] = 0u;
    }
    uint pos = 0u;     // symbol rows done (blocks * per in all)
    uint done = 0u;    // lanes that delivered this row
    uint idle = 0u;
    uint in_pos = 0u;
    uint failed = 0u;
    while (pos < target && failed == 0u) {
        // 1. Step.
        if (active && !l.stalled) {
            step(l);
        }
        // 2. Bytes, in lane order.
        bool waiting = l.has_out && (done & my_bit) != 0u;
        bool want = active && l.need && !waiting;
        wants[j] = want ? 1u : 0u;
        GroupMemoryBarrierWithGroupSync();
        uint prefix = 0u;
        uint total = 0u;
        for (uint k = 0u; k < LANES; k++) {
            uint w = wants[k];
            total += w;
            prefix += k < j ? w : 0u;
        }
        uint cap = min(ROUND_BYTES, src_len - in_pos);
        if (want && prefix < cap) {
            l.latch = in_byte(src_at + in_pos + prefix);
            l.has_latch = true;
        }
        l.stalled = (l.need && min(prefix, cap) >= ROUND_BYTES) || waiting;
        // 3. Deliveries into this row of the block's record.
        bool deliver = active && !l.stalled && l.has_out;
        if (deliver) {
            uint at = pos % per + j * per;
            InterlockedOr(record[at >> 2], l.out_ << ((at & 3u) * 8u));
            l.has_out = false;
        }
        delivered[j] = deliver ? 1u : 0u;
        uint taken = min(total, cap);
        in_pos += taken;
        GroupMemoryBarrierWithGroupSync();
        uint mask = 0u;
        for (uint k2 = 0u; k2 < LANES; k2++) {
            mask |= delivered[k2] << k2;
        }
        done |= mask;
        bool moved = mask != 0u;
        if (done == full) {
            pos += 1u;
            if (pos % per == 0u) {
                // The block is whole: its record goes out (stride is a
                // multiple of 4), and the next one starts empty (ordered
                // before the next deliveries by the next round's barrier).
                if (j < stride / 4u) {
                    uint at = rec_at + (pos / per - 1u) * stride + 4u * j;
                    vk::RawBufferStore<uint>(p.output + (uint64_t)at, record[j]);
                    record[j] = 0u;
                }
            }
            done = 0u;
            moved = true;
        }
        idle = (taken > 0u || moved) ? 0u : idle + 1u;
        if (idle > 3u) {
            // The CPU's "the stream ends early or is corrupt".
            failed = 1u;
        }
    }
    if (j == 0u) {
        vk::RawBufferStore<uint>(p.output + 4ull * result_at, failed);
    }
}
