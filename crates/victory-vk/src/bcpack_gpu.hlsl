// BCPack's entropy stage on the card (B2 Phase 2a): records byte for byte
// as victory_formats::bcpack::decode_lanes makes them on the CPU. See
// bcpack_gpu.rs for the batch layout and the round structure; the compiled
// SPIR-V is bcpack_gpu_spv.rs (its header has the dxc command).
//
// One workgroup of 16 invocations per stream, invocation j the stream's
// rANS lane j (lanes past the layout's 12 or 16 idle). Each round:
//  1. every lane not stalled steps on its own state;
//  2. lanes that want a byte set their bit; each counts the wanting lanes
//     before it (`prefix`): lane j takes byte `in + prefix` iff
//     prefix < min(8, len - in), as the CPU's lane-order schedule;
//  3. lanes holding a symbol and not stalled deliver it into the block's
//     record (groupshared, stored whole once the block is complete).
// Every invocation folds the same shared flags, so the loop and the
// barriers stay uniform.
//
// A round is a chain of dependent steps, so everything it reads is in
// shared memory: the models (loaded once per workgroup), a window of the
// stream (refilled every 30-odd rounds), and the round's flags as bit masks.

#define LANES 16u
#define HEADER_WORDS 8u
#define BUCKETS 9u
#define MODELS 128u
#define MODEL_WORDS 37u // freq 9, start 10, recip lo 9, recip hi 9
#define AT_START 9u
#define AT_RECIP_LO 19u
#define AT_RECIP_HI 28u
#define RANS_LOW 0x1000000u
#define ROUND_BYTES 8u
#define WINDOW_WORDS 64u // 256 bytes of the stream

struct Push {
    uint64_t tables;
    uint64_t input;
    uint64_t output;
    uint64_t spare;
};
[[vk::push_constant]] Push p;

// Every model (18.5 KiB).
groupshared uint models[MODELS * MODEL_WORDS];
// Stream bytes [window_at, window_at + 256), as words.
groupshared uint window[WINDOW_WORDS];
// The round's wanting and delivering lanes, one bit each; two of each, by
// the round's parity (one is cleared while the other is in use).
groupshared uint wants[2];
groupshared uint delivered[2];
// The current block's record (at most 16 lanes x 2 symbols = 32 bytes).
groupshared uint record[8];

uint in_word(uint i) { return vk::RawBufferLoad<uint>(p.input + 4ull * i); }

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
        // The last bucket starting at or below the slot (starts rise; past
        // the model's buckets they are 65536).
        uint b = 0u;
        [unroll] for (uint k = 1u; k < BUCKETS; k++) {
            b += models[base + AT_START + k] <= slot ? 1u : 0u;
        }
        uint sym;
        uint f;
        uint rem;
        if (b == 0u) {
            // Symbol 0 owns slots 1 .. f[0] - 1.
            sym = 0u;
            f = models[base] - 1u;
            rem = slot - 1u;
        } else {
            // Bucket b holds 2^(b-1) symbols of frequency f[b]; the
            // reciprocal ceil(2^32 / f) divides exactly below 2^16.
            uint offset = slot - models[base + AT_START + b];
            uint64_t recip = (uint64_t)models[base + AT_RECIP_LO + b]
                | ((uint64_t)models[base + AT_RECIP_HI + b] << 32);
            uint q = (uint)(((uint64_t)offset * recip) >> 32);
            f = models[base + b];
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

// Window words of the stream from `at` (a multiple of 4); words past its
// end read as 0 (never past the input buffer).
void fill_window(uint j, uint src_at, uint src_len, uint at) {
    [unroll] for (uint k = 0u; k < WINDOW_WORDS / LANES; k++) {
        uint i = j + k * LANES;
        uint byte = at + 4u * i;
        window[i] = byte < src_len ? in_word((src_at + byte) >> 2) : 0u;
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
    uint below = my_bit - 1u;

    // The models, four words a load (the table is a whole number of them).
    for (uint i = j; i < MODELS * MODEL_WORDS / 4u; i += LANES) {
        uint4 v = vk::RawBufferLoad<uint4>(p.tables + 16ull * i, 16);
        models[4u * i] = v.x;
        models[4u * i + 1u] = v.y;
        models[4u * i + 2u] = v.z;
        models[4u * i + 3u] = v.w;
    }
    uint window_at = 0u;
    fill_window(j, src_at, src_len, 0u);
    if (j < 8u) {
        record[j] = 0u;
    }
    if (j < 2u) {
        wants[j] = 0u;
        delivered[j] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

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

    uint pos = 0u;     // symbol rows done (blocks * per in all)
    uint done = 0u;    // lanes that delivered this row
    uint idle = 0u;
    uint in_pos = 0u;
    uint failed = 0u;
    uint parity = 0u;
    while (pos < target && failed == 0u) {
        // The round reads at most bytes in_pos .. in_pos + 7: the window
        // moves before they leave it (its last readers passed the previous
        // round's second barrier; this round's first orders the fill).
        if (in_pos + ROUND_BYTES > window_at + 4u * WINDOW_WORDS) {
            window_at = in_pos & ~3u;
            fill_window(j, src_at, src_len, window_at);
        }
        // 1. Step.
        if (active && !l.stalled) {
            step(l);
        }
        // 2. Bytes, in lane order.
        bool waiting = l.has_out && (done & my_bit) != 0u;
        bool want = active && l.need && !waiting;
        if (want) {
            InterlockedOr(wants[parity], my_bit);
        }
        GroupMemoryBarrierWithGroupSync();
        // The other parity's flags were last read before this round's
        // barrier and are next written after the next one.
        if (j == 0u) {
            wants[parity ^ 1u] = 0u;
            delivered[parity ^ 1u] = 0u;
        }
        uint wanting = wants[parity];
        uint prefix = countbits(wanting & below);
        uint total = countbits(wanting);
        uint cap = min(ROUND_BYTES, src_len - in_pos);
        if (want && prefix < cap) {
            uint at = in_pos + prefix - window_at;
            l.latch = (window[at >> 2] >> ((at & 3u) * 8u)) & 0xffu;
            l.has_latch = true;
        }
        l.stalled = (l.need && min(prefix, cap) >= ROUND_BYTES) || waiting;
        // 3. Deliveries into this row of the block's record.
        bool deliver = active && !l.stalled && l.has_out;
        if (deliver) {
            uint at = pos % per + j * per;
            InterlockedOr(record[at >> 2], l.out_ << ((at & 3u) * 8u));
            InterlockedOr(delivered[parity], my_bit);
            l.has_out = false;
        }
        uint taken = min(total, cap);
        in_pos += taken;
        GroupMemoryBarrierWithGroupSync();
        uint mask = delivered[parity];
        parity ^= 1u;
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
