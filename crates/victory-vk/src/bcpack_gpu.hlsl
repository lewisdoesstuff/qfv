// BCPack on the card (B2 Phase 2a/2b): DirectStorage streams into BC1,
// BC3, BC4, BC5, BC6H or BC7 blocks, byte for byte as
// victory_formats::bcpack::decode makes them on the CPU. See bcpack_gpu.rs
// for the batch layout; the compiled SPIR-V is bcpack_gpu_spv.rs (its
// header has the dxc command).
//
// One workgroup of two subgroups of 32 per stream (checked first: otherwise
// the stream fails and the CPU decodes it):
//
// - Subgroup 0, the lane stage (`decode_lanes`): invocation j is the
//   stream's rANS lane j (lanes past the layout's 12 or 16 idle). Each
//   round:
//    1. every lane not stalled steps on its own state;
//    2. the lanes that want a byte are a ballot; each counts the wanting
//       lanes before it (`prefix`): lane j takes byte `in + prefix` iff
//       prefix < min(8, len - in), as the CPU's lane-order schedule;
//    3. lanes holding a symbol and not stalled deliver it into their part
//       of the block's record (a register), and are a second ballot.
//   Every invocation folds the same ballots, so the loop is uniform. All a
//   round reads is in registers or shared memory: the models (loaded once)
//   and a 256-byte window of the stream (refilled every 30-odd rounds).
//   A whole block's record goes into a ring of RING records in shared
//   memory, lane j's symbols in word j.
// - Subgroup 1, the unpack stage (`unpack_records`): a block's endpoints and
//   indices are its residuals plus those of two earlier blocks (up to 255
//   back) or of dictionary entries, at any depth, and BC6H and BC7 cut each
//   sum to the block's own precision, so blocks go one after another. Per
//   block, from the ring: invocation w makes word w of the block's decoded
//   state into a 256-block history in shared memory; then each invocation
//   puts its fields (an index, an endpoint, a header field) at their bit
//   positions, and the block is the subgroup's OR, stored a word an
//   invocation.
//
// The two run side by side, the ring between them: a batch takes about the
// slower stage's time, not the sum. The handover is two counters in shared
// memory (records made, records used), written with a release fence and
// read with an acquire one; a subgroup waits (spins) only when the ring is
// empty or full. Within a subgroup, shared memory is ordered by subgroup
// barriers (OpControlBarrier at subgroup scope), never a workgroup one.
//
// SPEC_MODE 1 runs the lane stage alone and stores the records (the CPU
// unpacks them, or tests compare them); SPEC_MODE 2 feeds the unpack stage
// records from the input instead (its tests, with the shipped tables).
// Failures, as on the CPU: a stream that stalls (four rounds with nothing
// read or delivered: it ends early or is corrupt), BC7's unused control
// code, BC6H's out-of-range mode. The CPU then decodes the stream whole.

#define WAVE 32u
#define LANES 16u
#define HEADER_WORDS 8u
#define BUCKETS 9u
#define MODELS 128u
#define MODEL_WORDS 28u // freq 9, start 10, recip lo 9 (hi: 1 iff freq 1)
#define AT_START 9u
#define AT_RECIP_LO 19u
#define RANS_LOW 0x1000000u
#define ROUND_BYTES 8u
#define WINDOW_WORDS 64u // 256 bytes of the stream
#define RING 32u
#define RING_WORDS 16u
#define SPIN_LIMIT 4194304u

#define UNPACK_LANES 32u
#define U_HEADER_WORDS 8u
#define HISTORY 256u
#define MAX_STATE 29u
#define PLAIN_STATE 10u
#define BC6_STATE 15u
#define BC7_STATE 29u
// The unpack tables (words): see bcpack_gpu.rs `pack_unpack_tables`.
#define U_RANK1 0u
#define U_RANK3A 256u
#define U_RANK3C 320u
#define U_RANK4 576u
#define U_RANK5 640u
#define U_CTRL7 704u
#define U_ANCHOR2 1216u
#define U_ANCHOR3A 1280u
#define U_ANCHOR3B 1344u
#define U_BC7_BITS 1408u
#define U_BC7_INDEX 1416u
#define U_BC6_BITS 1424u
#define U_BC6_CODE 1440u
#define U_BC6_RUNS 1456u
#define U_BC6_RUN_WORDS 32u
#define U_FLAGS 1936u
#define U_BC1_CODE 1937u
#define U_BC4_CODE 1941u
#define U_DICT 1952u

#define MODE_BLOCKS 0u
#define MODE_RECORDS 1u
#define MODE_RECORDS_IN 2u

// The pipeline's format (the driver drops the other formats' code; 0: each
// stream's own, from its header) and what it does (MODE_*).
[[vk::constant_id(0)]] const uint SPEC_BC = 0u;
[[vk::constant_id(1)]] const uint SPEC_MODE = 0u;

struct Push {
    uint64_t tables;  // the models
    uint64_t unpack;  // the unpack tables
    uint64_t input;   // headers and streams (records, MODE_RECORDS_IN)
    uint64_t output;  // result words, then blocks (records, MODE_RECORDS)
    uint headers;     // this dispatch's unpack headers (words into the input)
    uint spare;
};
[[vk::push_constant]] Push p;

// Every model (14 KiB).
groupshared uint models[MODELS * MODEL_WORDS];
// 256 bytes of the stream from `window_at`.
groupshared uint window[WINDOW_WORDS];
// Records between the stages: block b's in slot b % RING, lane j's
// symbols in word j (row r in byte r).
groupshared uint ring[RING * RING_WORDS];
// The last 256 blocks' decoded states.
groupshared uint hist[HISTORY * MAX_STATE];
// Records made, records used, failed, unfit (a subgroup is not 32 lanes).
#define MADE 0u
#define USED 1u
#define FAILED 2u
#define UNFIT 3u
groupshared uint sync_[4];

uint in_word(uint i) { return vk::RawBufferLoad<uint>(p.input + 4ull * i); }

// ---- Ordering -------------------------------------------------------------

// OpControlBarrier: scopes and semantics as constants.
[[vk::ext_instruction(/* OpControlBarrier */ 224)]]
void control_barrier(uint exec, uint mem, uint semantics);

// This subgroup's shared-memory writes before it, visible to its reads after
// (subgroup scope; AcquireRelease | WorkgroupMemory).
void wave_barrier() { control_barrier(3u, 3u, 0x108u); }

uint sync_load(uint k) {
    uint v;
    InterlockedOr(sync_[k], 0u, v);
    return v;
}

void fail() { InterlockedOr(sync_[FAILED], 1u); }

// The subgroup's view of counter k, at least `v` once this returns true
// (`seen` the last value read: no wait while it is enough); false once the
// stream has failed (or the wait ran out: then it fails).
bool wait_for(uint k, uint v, inout uint seen) {
    if (seen >= v) {
        return true;
    }
    for (uint n = 0u; n < SPIN_LIMIT; n++) {
        uint now = 0u;
        uint bad = 0u;
        if (WaveIsFirstLane()) {
            now = sync_load(k);
            bad = sync_load(FAILED);
            // Acquire: what the other subgroup wrote before `now`.
            GroupMemoryBarrier();
        }
        now = WaveReadLaneFirst(now);
        bad = WaveReadLaneFirst(bad);
        if (bad != 0u) {
            return false;
        }
        if (now >= v) {
            seen = now;
            wave_barrier();
            return true;
        }
    }
    fail();
    return false;
}

// Counter k = v, after this subgroup's shared-memory writes and reads.
void publish(uint k, uint v) {
    wave_barrier();
    if (WaveIsFirstLane()) {
        GroupMemoryBarrier();
        uint old;
        InterlockedExchange(sync_[k], v, old);
    }
}

// ---- The lane stage -------------------------------------------------------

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

// floor(a * r / 2^32) for a < 2^16, in 32-bit arithmetic: r = hi 2^16 + lo
// gives a hi 2^16 + a lo, and a hi + (a lo >> 16) < 2^32.
uint mul_hi16(uint a, uint r) {
    return (a * (r >> 16) + ((a * (r & 0xffffu)) >> 16)) >> 16;
}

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
            // reciprocal ceil(2^32 / f) (2^32 only for f = 1) divides
            // exactly below 2^16.
            uint offset = slot - models[base + AT_START + b];
            f = models[base + b];
            uint q = mul_hi16(offset, models[base + AT_RECIP_LO + b])
                + (f == 1u ? offset : 0u);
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

// Word `i` of the stream from byte `at` (a multiple of 4); words past its
// end read as 0 (never past the input buffer).
uint window_word(uint src_at, uint src_len, uint at, uint i) {
    uint byte = at + 4u * i;
    return byte < src_len ? in_word((src_at + byte) >> 2) : 0u;
}

// A whole record from the lane stage: into the ring for the unpack stage,
// or (MODE_RECORDS) stored at `rec_at` of the output. False: the stream has
// failed (stop).
bool hand_over(uint j, uint block, uint mine, uint rec_at, uint stride, uint per,
               inout uint used) {
    if (SPEC_MODE == MODE_RECORDS) {
        // Byte b of the record is lane b / per's row b % per; lane j makes
        // and stores word j.
        if (j < LANES) {
            ring[j] = mine;
        }
        wave_barrier();
        uint word;
        if (per == 1u) {
            uint b = 4u * (j & 3u);
            word = ring[b] | (ring[b + 1u] << 8) | (ring[b + 2u] << 16) | (ring[b + 3u] << 24);
        } else {
            uint b = 2u * (j & 7u);
            word = ring[b] | (ring[b + 1u] << 16);
        }
        wave_barrier();
        if (j < stride / 4u) {
            uint at = rec_at + block * stride + 4u * j;
            vk::RawBufferStore<uint>(p.output + (uint64_t)at, word);
        }
        return true;
    }
    // The slot is free once its last record is used.
    if (block >= RING && !wait_for(USED, block - RING + 1u, used)) {
        return false;
    }
    if (j < LANES) {
        ring[(block % RING) * RING_WORDS + j] = mine;
    }
    publish(MADE, block + 1u);
    return true;
}

// The lane stage of the stream whose lane header is at word `h`.
void lane_stage(uint j, uint h, uint rec_at) {
    uint src_at = in_word(h);
    uint src_len = in_word(h + 1u);
    uint blocks = in_word(h + 3u);
    uint widths_lo = in_word(h + 4u);
    uint widths_hi = in_word(h + 5u);
    uint shape = in_word(h + 6u);
    uint lanes = shape & 0xffu;
    uint per = shape >> 8;
    uint stride = lanes * per;
    bool active = j < lanes;
    uint full = (1u << lanes) - 1u;
    uint my_bit = 1u << j;
    uint below = my_bit - 1u;

    // The models, four words a load (the table is a whole number of them).
    for (uint i = j; i < MODELS * MODEL_WORDS / 4u; i += WAVE) {
        uint4 v = vk::RawBufferLoad<uint4>(p.tables + 16ull * i, 16);
        models[4u * i] = v.x;
        models[4u * i + 1u] = v.y;
        models[4u * i + 2u] = v.z;
        models[4u * i + 3u] = v.w;
    }
    uint window_at = 0u;
    [unroll] for (uint k = 0u; k < WINDOW_WORDS / WAVE; k++) {
        window[j + WAVE * k] = window_word(src_at, src_len, 0u, j + WAVE * k);
    }
    wave_barrier();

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

    uint block = 0u;   // blocks done
    uint row = 0u;     // this block's symbol rows done (of `per`)
    uint mine = 0u;    // this lane's symbols of the block, row r in byte r
    uint done = 0u;    // lanes that delivered this row
    uint idle = 0u;
    uint in_pos = 0u;
    uint used = 0u;    // the unpack stage's records used, as last seen
    while (block < blocks) {
        // The round reads at most bytes in_pos .. in_pos + 7.
        // (Uniform: every invocation has the same `in_pos`.)
        if (in_pos + ROUND_BYTES > window_at + 4u * WINDOW_WORDS) {
            window_at = in_pos & ~3u;
            wave_barrier();
            [unroll] for (uint k = 0u; k < WINDOW_WORDS / WAVE; k++) {
                window[j + WAVE * k] = window_word(src_at, src_len, window_at, j + WAVE * k);
            }
            wave_barrier();
        }
        // 1. Step.
        if (active && !l.stalled) {
            step(l);
        }
        // 2. Bytes, in lane order.
        bool waiting = l.has_out && (done & my_bit) != 0u;
        bool want = active && l.need && !waiting;
        uint wanting = WaveActiveBallot(want).x;
        uint prefix = countbits(wanting & below);
        uint total = countbits(wanting);
        uint cap = min(ROUND_BYTES, src_len - in_pos);
        if (want && prefix < cap) {
            uint at = in_pos + prefix - window_at;
            l.latch = (window[at >> 2] >> ((at & 3u) * 8u)) & 0xffu;
            l.has_latch = true;
        }
        l.stalled = (l.need && min(prefix, cap) >= ROUND_BYTES) || waiting;
        // 3. Deliveries into this row of the block.
        bool deliver = active && !l.stalled && l.has_out;
        if (deliver) {
            mine |= l.out_ << (row * 8u);
            l.has_out = false;
        }
        uint mask = WaveActiveBallot(deliver).x;
        uint taken = min(total, cap);
        in_pos += taken;
        done |= mask;
        bool moved = mask != 0u;
        if (done == full) {
            row += 1u;
            if (row == per) {
                // (Uniform: every invocation folds the same ballots.)
                if (!hand_over(j, block, mine, rec_at, stride, per, used)) {
                    break;
                }
                mine = 0u;
                row = 0u;
                block += 1u;
            }
            done = 0u;
            moved = true;
        }
        idle = (taken > 0u || moved) ? 0u : idle + 1u;
        if (idle > 3u) {
            // The CPU's "the stream ends early or is corrupt".
            fail();
            break;
        }
    }
}

// MODE_RECORDS_IN: the stream's records from the input at byte `rec_at`
// into the ring, as the lane stage would hand them over.
void feed_records(uint j, uint bc, uint blocks, uint rec_at) {
    uint per = (bc == 1u || bc == 4u) ? 1u : 2u;
    uint stride = per == 1u ? 12u : ((bc == 6u || bc == 7u) ? 32u : 24u);
    uint used = 0u;
    for (uint b = 0u; b < blocks; b++) {
        uint mine = 0u;
        if (j < stride / per) {
            uint at = rec_at + b * stride + j * per;
            mine = (in_word(at >> 2) >> ((at & 3u) * 8u)) & (per == 1u ? 0xffu : 0xffffu);
        }
        if (!hand_over(j, b, mine, 0u, stride, per, used)) {
            break;
        }
    }
}

// ---- The unpack stage -----------------------------------------------------

uint U(uint i) { return vk::RawBufferLoad<uint>(p.unpack + 4ull * i); }
uint Ug(uint i) { return U(i); }

uint byte_of(uint w, uint k) { return (w >> (8u * k)) & 0xffu; }

// Per stream.
static uint S;
static uint dict_at;
static uint per_;       // record bytes a ring word holds (1 or 2)
static uint rec_base;   // this block's record in the ring (words)

// Byte k of this block's record: lane k / per's row k % per.
uint sb(uint k) {
    return per_ == 1u ? ring[rec_base + k] & 0xffu : byte_of(ring[rec_base + (k >> 1)], k & 1u);
}

// Word w of the state block i refers to with r (0 none; past the first
// block the dictionary).
uint refw(uint r, uint i, uint w) {
    if (r == 0u) {
        return 0u;
    }
    if (r <= i) {
        return hist[((i - r) & (HISTORY - 1u)) * S + w];
    }
    return Ug(dict_at + (r - i - 1u) * S + w);
}

uint zz(uint v, uint bits) {
    uint mask = (1u << bits) - 1u;
    return ((v >> 1) ^ ((v & 1u) != 0u ? mask : 0u)) & mask;
}

uint spread4(uint v) {
    return (v & 1u) | ((v & 2u) << 1) | ((v & 4u) << 2) | ((v & 8u) << 3);
}

uint interleave(uint a, uint b) { return spread4(a) | (spread4(b) << 1); }

// The endpoint and index references (`references`): x = endpoint, y = index.
uint2 references(bool paired) {
    uint d;
    uint ix;
    if (paired) {
        d = interleave(sb(0u), sb(1u));
        ix = interleave(sb(2u), sb(3u));
    } else {
        d = sb(0u);
        ix = sb(1u);
    }
    uint delta = ((d >> 1) ^ ((d & 1u) != 0u ? 0xffu : 0u)) & 0xffu;
    return uint2((ix + delta) & 0xffu, ix);
}

// ---- BC1, BC3, BC4, BC5 -------------------------------------------------
// State: ep[0..8] in words 0-1, ix[0..32] in words 2-9, a byte each.

// Endpoint k's residual and width.
uint2 plain_ep(uint bc, uint k) {
    if (bc == 1u) {
        uint w = (k == 1u || k == 4u) ? 6u : (k < 6u ? 5u : 0u);
        return uint2(k < 6u ? zz(sb(2u + k), w) : 0u, w);
    } else if (bc == 3u) {
        // Colour lanes carry each channel's two endpoints together.
        uint src = k == 0u ? 14u : k == 1u ? 16u : k == 2u ? 18u : k == 3u ? 15u
            : k == 4u ? 17u : k == 5u ? 19u : k == 6u ? 4u : 5u;
        uint w = (k == 1u || k == 4u) ? 6u : (k < 6u ? 5u : 8u);
        return uint2(zz(sb(src), w), w);
    } else if (bc == 4u) {
        return k < 2u ? uint2(zz(sb(2u + k), 8u), 8u) : uint2(0u, 0u);
    }
    return k < 4u ? uint2(zz(sb(4u + k), 8u), 8u) : uint2(0u, 0u);
}

// 2-bit residuals, a symbol per 2x2 quad (`quads`): position l of 16.
uint quad(uint rank, uint src, uint l) {
    uint row = l >> 2;
    uint col = l & 3u;
    uint q = (row >> 1) * 2u + (col >> 1);
    uint k = (row & 1u) * 2u + (col & 1u);
    return (U(rank + sb(src + q)) >> (2u * k)) & 3u;
}

// 3-bit residuals, a symbol per two pixels (`pairs`): position l.
uint pair_res(uint rank, uint src, uint l) {
    uint v = U(rank + (sb(src + (l >> 1)) & 63u));
    return (l & 1u) != 0u ? (v >> 4) & 7u : v & 7u;
}

// Index p's residual and width.
uint2 plain_ix(uint bc, uint p) {
    if (bc == 1u) {
        return p < 16u ? uint2(quad(U_RANK1, 8u, p), 2u) : uint2(0u, 0u);
    } else if (bc == 3u) {
        return p < 16u ? uint2(pair_res(U_RANK3A, 6u, p), 3u)
            : uint2(quad(U_RANK3C, 20u, p - 16u), 2u);
    } else if (bc == 4u) {
        return p < 16u ? uint2(pair_res(U_RANK4, 4u, p), 3u) : uint2(0u, 0u);
    }
    return uint2(pair_res(U_RANK5, 8u, p), 3u);
}

uint plain_state(uint bc, uint w, uint i, uint2 refs) {
    uint r = refw(w < 2u ? refs.x : refs.y, i, w);
    uint out_ = 0u;
    [unroll] for (uint e = 0u; e < 4u; e++) {
        uint2 rw = w < 2u ? plain_ep(bc, 4u * w + e) : plain_ix(bc, 4u * (w - 2u) + e);
        uint mask = (1u << rw.y) - 1u;
        out_ |= ((rw.x + byte_of(r, e)) & mask) << (8u * e);
    }
    return out_;
}

uint st_ep(uint base, uint k) { return byte_of(hist[base + (k >> 2)], k & 3u); }
uint st_ix(uint base, uint p) { return byte_of(hist[base + 2u + (p >> 2)], p & 3u); }

// ---- Bits into the block being packed (`Bits::put`) ----------------------
// Each invocation puts its fields into its own copy of the 128 bits; the
// block is their OR (`WaveActiveBitOr`).

void or_word(inout uint4 acc, uint word, uint v) {
    acc.x |= word == 0u ? v : 0u;
    acc.y |= word == 1u ? v : 0u;
    acc.z |= word == 2u ? v : 0u;
    acc.w |= word == 3u ? v : 0u;
}

void put(inout uint4 acc, uint pos, uint value, uint n) {
    if (n == 0u || pos >= 128u) {
        return;
    }
    uint v = n >= 32u ? value : value & ((1u << n) - 1u);
    uint word = pos >> 5;
    uint sh = pos & 31u;
    or_word(acc, word, v << sh);
    if (sh != 0u && sh + n > 32u) {
        or_word(acc, word + 1u, v >> (32u - sh));
    }
}

// BC1, BC3, BC4 and BC5 (`bc1_color`, `bc4_alpha`): invocation j's fields.
// An index: j < 16 the first 16, j >= 16 the next (BC3 colour, BC5's second
// channel); endpoints by invocations 0 and 16.
uint4 plain_pack(uint bc, uint base, uint j) {
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    uint q = j & 15u;
    uint p = j;
    // The 16 indices of a BC1 colour half at bit `at`.
    bool color_ix = (bc == 1u && j < 16u) || (bc == 3u && j >= 16u);
    bool alpha_ix = ((bc == 3u || bc == 4u) && j < 16u) || bc == 5u;
    uint at = j < 16u ? 0u : 64u;
    if (color_ix) {
        put(acc, at + 32u + 2u * q, U(U_BC1_CODE + (st_ix(base, p) & 3u)), 2u);
    }
    if (alpha_ix) {
        put(acc, at + 16u + 3u * q, U(U_BC4_CODE + (st_ix(base, p) & 7u)), 3u);
    }
    if (q == 0u) {
        // Endpoints: a colour half's two 5:6:5 words, or an alpha half's
        // two bytes (stored 128 below).
        bool color_ep = (bc == 1u && j == 0u) || (bc == 3u && j == 16u);
        bool alpha_ep = ((bc == 3u || bc == 4u) && j == 0u) || bc == 5u;
        if (color_ep) {
            uint c0 = (st_ep(base, 0u) << 11) | (st_ep(base, 1u) << 5) | st_ep(base, 2u);
            uint c1 = (st_ep(base, 3u) << 11) | (st_ep(base, 4u) << 5) | st_ep(base, 5u);
            put(acc, at, c0 | (c1 << 16), 32u);
        }
        if (alpha_ep) {
            uint e = bc == 3u ? 6u : (j == 0u ? 0u : 2u);
            put(acc, at, (st_ep(base, e) ^ 0x80u) | ((st_ep(base, e + 1u) ^ 0x80u) << 8), 16u);
        }
    }
    return acc;
}

// A byte's even and odd bits as two zigzag 4-bit residuals (`nibbles`).
int zig4(uint u) { return int(u >> 1) ^ -int(u & 1u); }
uint even_bits(uint v) {
    return (v & 1u) | ((v >> 1) & 2u) | ((v >> 2) & 4u) | ((v >> 3) & 8u);
}
int2 nibbles(uint b, bool odd_first) {
    int even = zig4(even_bits(b));
    int odd = zig4(even_bits(b >> 1));
    return odd_first ? int2(odd, even) : int2(even, odd);
}

// `add_index`: both left-aligned to 16 bits at their widths, the sum back
// to `bits` (signed); as a 16-bit pattern.
uint add_index(int cur_, uint bits, uint refv, uint ref_bits) {
    uint a = (bits == 0u || bits > 16u) ? 0u : (((uint)cur_ & 0xffffu) << (16u - bits)) & 0xffffu;
    uint b = (ref_bits == 0u || ref_bits > 16u) ? 0u : ((refv & 0xffffu) << (16u - ref_bits)) & 0xffffu;
    if (bits == 0u) {
        return 0u;
    }
    int sum = (int)(((a + b) & 0xffffu) << 16) >> 16;
    return (uint)(sum >> (16u - bits)) & 0xffffu;
}

uint half16(uint w, uint k) { return (w >> (16u * k)) & 0xffffu; }

// ---- BC7 ----------------------------------------------------------------
// State: word 0 ctrl | index bits << 16 | << 24; rows[3][8] in words 1-12;
// ix[2][16] in words 13-28; 16 bits each.

uint get8(uint packed, uint k) { return (packed >> (8u * k)) & 0xffu; }
uint set8(uint packed, uint k, uint v) {
    return (packed & ~(0xffu << (8u * k))) | ((v & 0xffu) << (8u * k));
}
bool has_pbits(uint mode) {
    return mode == 0u || mode == 1u || mode == 3u || mode == 6u || mode == 7u;
}
// `pbit_slot` (4: none).
uint pbit_slot(uint ctrl, bool fix) {
    uint mode = ctrl & 7u;
    uint rot = (ctrl >> 3) & 3u;
    if (!has_pbits(mode)) {
        return 4u;
    }
    if (rot == 0u) {
        return 0u;
    }
    return fix ? (rot == 1u ? 3u : 0u) : 4u;
}
uint pbit_slot_packed(uint ctrl, bool fix) {
    return fix ? pbit_slot(ctrl, fix) : (has_pbits(ctrl & 7u) ? 0u : 4u);
}
// `bc7_precision`, a byte a channel.
uint bc7_precision(uint ctrl, bool fix) {
    uint mode = ctrl & 7u;
    uint rot = (ctrl >> 3) & 3u;
    uint prec = U(U_BC7_BITS + mode);
    if (rot != 0u) {
        uint a = get8(prec, 3u);
        uint b = get8(prec, rot - 1u);
        prec = set8(set8(prec, 3u, b), rot - 1u, a);
    }
    uint slot = pbit_slot(ctrl, fix);
    if (slot != 4u) {
        prec = set8(prec, slot, get8(prec, slot) + 1u);
    }
    return prec;
}

// The stored residual byte of endpoint row `row`, column c.
uint bc7_stored(uint row, uint c, bool three) {
    if (row == 0u) {
        return c < 6u ? sb(4u + c) : (three ? 0u : sb(4u + c));
    } else if (row == 1u) {
        return c < 6u ? sb(12u + c) : (three ? 0u : sb(12u + c));
    }
    if (c < 2u) {
        return sb(20u + c);
    }
    if (!three || c >= 6u) {
        return 0u;
    }
    // Columns 2-5 of the third row: bytes 10, 11, 18, 19.
    return sb(c < 4u ? 8u + c : 14u + c);
}

struct Bc7Block {
    uint ctrl;
    uint prec;
    uint subsets;
    uint common;
    uint columns;
    uint bits;     // index bits, set 0 | set 1 << 8
    uint rbits;    // the index reference's
};

uint bc7_state(Bc7Block k, uint w, uint i, uint2 refs) {
    if (w == 0u) {
        return k.ctrl | (get8(k.bits, 0u) << 16) | (get8(k.bits, 1u) << 24);
    }
    uint out_ = 0u;
    if (w <= 12u) {
        bool three = k.subsets == 3u;
        uint e = 2u * (w - 1u);
        uint row = e >> 3;
        [unroll] for (uint h = 0u; h < 2u; h++) {
            uint c = (e & 7u) + h;
            uint prec = get8(k.prec, c >> 1);
            if (c < k.columns && prec != 0u && row < k.subsets) {
                uint v = bc7_stored(row, c, three);
                uint residual = (((v >> 1) ^ ((v & 1u) != 0u ? 0xffffu : 0u)) << (16u - prec)) & 0xffffu;
                uint rrow = row < k.common ? row : 0u;
                uint f = rrow * 8u + c;
                uint base = half16(refw(refs.x, i, 1u + (f >> 1)), f & 1u)
                    & ((0xffffu << (16u - prec)) & 0xffffu);
                out_ |= ((base + residual) & 0xffffu) << (16u * h);
            }
        }
        return out_;
    }
    uint f = 2u * (w - 13u);
    uint set = f >> 4;
    uint q = f & 15u;
    uint bits = get8(k.bits, set);
    if (bits == 0u) {
        return 0u;
    }
    uint kk = q >> 2;
    uint b = (q >> 1) & 1u;
    uint o = set == 0u ? 22u + 2u * kk : (kk < 3u ? 12u + 2u * kk : 20u);
    int2 pr = nibbles(sb(o + b), kk < 3u);
    uint rw = refw(refs.y, i, w);
    uint rb = get8(k.rbits, set);
    out_ = add_index(pr.x, bits, half16(rw, 0u), rb) | (add_index(pr.y, bits, half16(rw, 1u), rb) << 16);
    return out_;
}

uint bc7_field(uint base, uint row, uint col, uint prec) {
    uint f = row * 8u + col;
    return half16(hist[base + 1u + (f >> 1)], f & 1u) >> (16u - prec);
}

// Invocation j's fields of the block (`bc7_pack`).
uint4 bc7_pack(uint base, uint j, bool fix) {
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    uint w0 = hist[base];
    uint ctrl = w0 & 0xffffu;
    uint mode = ctrl & 7u;
    uint subsets = (ctrl & 0xffu) >> 6;
    uint part = (ctrl >> 8) & 63u;
    uint rot = (ctrl >> 3) & 3u;
    uint prec = bc7_precision(ctrl, fix);
    uint pslot = pbit_slot_packed(ctrl, fix);
    uint ends = 2u * subsets;
    // The header: mode bits, then partition, rotation, index mode.
    uint head = mode + 1u;
    if (mode == 0u) {
        head += 4u;
    } else if (mode == 1u || mode == 2u || mode == 3u || mode == 7u) {
        head += 6u;
    } else if (mode == 4u) {
        head += 3u;
    } else if (mode == 5u) {
        head += 2u;
    }
    if (j == UNPACK_LANES - 1u) {
        put(acc, 0u, 1u << mode, mode + 1u);
        if (mode == 0u) {
            put(acc, mode + 1u, part, 4u);
        } else if (mode == 1u || mode == 2u || mode == 3u || mode == 7u) {
            put(acc, mode + 1u, part, 6u);
        } else if (mode == 4u) {
            put(acc, mode + 1u, rot, 2u);
            put(acc, mode + 3u, (ctrl >> 5) & 1u, 1u);
        } else if (mode == 5u) {
            put(acc, mode + 1u, rot, 2u);
        }
    }
    // Endpoints, channel by channel in rotated order: invocation 6 o + e.
    uint pos = head;
    [unroll] for (uint o = 0u; o < 4u; o++) {
        uint ch = (rot != 0u && o == 3u) ? rot - 1u : ((rot != 0u && o == rot - 1u) ? 3u : o);
        uint pc = get8(prec, ch);
        if (pc != 0u) {
            uint drop = ch == pslot ? 1u : 0u;
            uint e = j - 6u * o;
            if (j >= 6u * o && e < 6u && e < ends) {
                put(acc, pos + e * (pc - drop),
                    bc7_field(base, e >> 1, 2u * ch + (e & 1u), pc) >> drop, pc - drop);
            }
            pos += ends * (pc - drop);
        }
    }
    // P-bits (invocations 24-29).
    uint ps = pslot == 4u ? 0u : pslot;
    uint pp = get8(prec, ps);
    uint npb = 0u;
    if (mode == 1u) {
        npb = subsets;
        if (j >= 24u && j - 24u < subsets) {
            put(acc, pos + (j - 24u), bc7_field(base, j - 24u, 2u * ps, pp) & 1u, 1u);
        }
    } else if (has_pbits(mode)) {
        npb = ends;
        uint e = j - 24u;
        if (j >= 24u && e < ends) {
            put(acc, pos + e, bc7_field(base, e >> 1, 2u * ps + (e & 1u), pp) & 1u, 1u);
        }
    }
    pos += npb;
    // Indices: set A by invocations 0-15, set B (modes 4 and 5) by 16-31.
    uint a1 = subsets == 2u ? U(U_ANCHOR2 + part) : (subsets == 3u ? U(U_ANCHOR3A + part) : 0u);
    uint a2 = subsets == 3u ? U(U_ANCHOR3B + part) : 0u;
    uint ixbits = w0 >> 16;
    uint seta = mode == 4u ? 1u : 0u;
    uint setb = mode == 4u ? 0u : 1u;
    bool two_sets = mode == 4u || mode == 5u;
    uint q = j & 15u;
    uint set = j < 16u ? seta : setb;
    if (j < 16u || two_sets) {
        uint bits = get8(ixbits, set);
        // Positions before q that are anchors (one bit short each).
        uint shorts = (q > 0u ? 1u : 0u) + (a1 != 0u && a1 < q ? 1u : 0u)
            + (a2 != 0u && a2 != a1 && a2 < q ? 1u : 0u);
        uint all_shorts = 1u + (a1 != 0u ? 1u : 0u) + (a2 != 0u && a2 != a1 ? 1u : 0u);
        uint start = pos;
        if (j >= 16u) {
            start += 16u * get8(ixbits, seta) - all_shorts;
        }
        bool short_ = q == 0u || q == a1 || q == a2;
        uint f = set * 16u + q;
        uint v = half16(hist[base + 13u + (f >> 1)], f & 1u);
        uint n = bits - (short_ ? 1u : 0u);
        if (bits != 0u) {
            put(acc, start + q * bits - shorts, v, n);
        }
    }
    return acc;
}

// ---- BC6H ---------------------------------------------------------------
// State: e[4][3] in words 0-5; mode in word 6; ix[16] in words 7-14.

uint z16(uint v) { return ((v >> 1) ^ ((v & 1u) != 0u ? 0xffffu : 0u)) & 0xffffu; }
uint wide(uint a, uint b) {
    uint out_ = 0u;
    [unroll] for (uint k = 0u; k < 8u; k++) {
        out_ |= (((a >> k) & 1u) << (2u * k)) | (((b >> k) & 1u) << (2u * k + 1u));
    }
    return out_;
}
uint bc6_index_bits(uint mode) {
    return (mode >= 1u && mode <= 10u) ? 3u : ((mode >= 11u && mode <= 14u) ? 4u : 0u);
}
uint shift_of(uint bitsw, uint k) { return 16u - get8(bitsw, k); }

// Endpoint k, channel c of the block (one with residuals of its own).
uint bc6_coded(uint kk, uint c, uint i, uint2 refs, uint bitsw) {
    uint res;
    uint sh;
    if (kk == 0u) {
        res = z16(wide(sb(4u + 2u * c), sb(5u + 2u * c)));
        sh = shift_of(bitsw, 0u);
    } else {
        if (kk == 1u) {
            res = z16(wide(sb(10u + 2u * c), sb(11u + 2u * c)));
        } else if (kk == 2u) {
            res = z16(sb(16u + 2u * c));
        } else {
            res = z16(sb(17u + 2u * c));
        }
        sh = shift_of(bitsw, 1u + c);
    }
    uint f = kk * 3u + c;
    uint r = half16(refw(refs.x, i, f >> 1), f & 1u);
    return ((r + (res << sh)) & 0xffffu) & ((0xffffu << sh) & 0xffffu);
}

// Endpoint k, channel c of the block: one region has endpoint 2 from 0 (at
// channel 0's other-endpoint shift, as the CPU does) and 3 = 1.
uint bc6_ep(uint k, uint c, uint i, uint2 refs, uint bitsw, bool two) {
    if (two || k < 2u) {
        return bc6_coded(k, c, i, refs, bitsw);
    }
    if (k == 3u) {
        return bc6_coded(1u, c, i, refs, bitsw);
    }
    uint e0 = bc6_coded(0u, c, i, refs, bitsw);
    return ((e0 >> shift_of(bitsw, 0u)) << shift_of(bitsw, 1u)) & 0xffffu;
}

uint bc6_state(uint mode, uint w, uint i, uint2 refs) {
    uint bitsw = U(U_BC6_BITS + mode);
    bool two = mode < 11u;
    if (w < 6u) {
        uint f = 2u * w;
        uint lo = bc6_ep(f / 3u, f % 3u, i, refs, bitsw, two);
        uint hi = bc6_ep((f + 1u) / 3u, (f + 1u) % 3u, i, refs, bitsw, two);
        return lo | (hi << 16);
    }
    if (w == 6u) {
        return mode;
    }
    uint k = w - 7u;
    uint bits = bc6_index_bits(mode);
    uint rbits = bc6_index_bits(refw(refs.y, i, 6u));
    uint rw = refw(refs.y, i, w);
    int2 pr = nibbles(sb(22u + k), k < 6u);
    return add_index(pr.x, bits, half16(rw, 0u), rbits) | (add_index(pr.y, bits, half16(rw, 1u), rbits) << 16);
}

uint4 bc6_pack(uint base, uint j, uint part) {
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    uint mode = hist[base + 6u];
    uint bitsw = U(U_BC6_BITS + mode);
    bool two = mode < 11u;
    uint code = U(U_BC6_CODE + mode);
    if (j == UNPACK_LANES - 1u) {
        put(acc, 0u, code & 0xffu, code >> 8);
    }
    uint runs = U_BC6_RUNS + mode * U_BC6_RUN_WORDS;
    uint head = U(runs);
    uint count = head & 0xffu;
    if (j < count) {
        uint r = U(runs + 1u + j);
        uint ch = r & 15u;
        uint ep = (r >> 4) & 15u;
        uint first = (r >> 8) & 0xffu;
        uint len = (r >> 16) & 0xffu;
        uint pos = r >> 24;
        if (ch == 3u) {
            put(acc, pos, part, 5u);
        } else {
            uint f = ep * 3u + ch;
            uint sh = ep == 0u ? shift_of(bitsw, 0u) : shift_of(bitsw, 1u + ch);
            uint field = ((half16(hist[base + (f >> 1)], f & 1u) ^ 0x8000u) >> sh) & 0xffffu;
            put(acc, pos, field >> first, len);
        }
    }
    if (j < 16u) {
        uint bits = bc6_index_bits(mode);
        uint anchor = two ? U(U_ANCHOR2 + part) : 0u;
        bool short_ = j == 0u || j == anchor;
        uint shorts = (j > 0u ? 1u : 0u) + (anchor != 0u && anchor < j ? 1u : 0u);
        uint v = (half16(hist[base + 7u + (j >> 1)], j & 1u) + (1u << (bits - 1u))) & 0xffffu;
        put(acc, (head >> 8) + j * bits - shorts, v, bits - (short_ ? 1u : 0u));
    }
    return acc;
}

// The unpack stage: the stream's records from the ring into its blocks at
// byte `out_at` of the output.
void unpack_stage(uint j, uint bc, uint blocks, uint out_at) {
    bool fix = U(U_FLAGS) != 0u;
    uint words = bc == 1u || bc == 4u ? 2u : 4u;
    bool plain = bc != 6u && bc != 7u;
    per_ = (bc == 1u || bc == 4u) ? 1u : 2u;
    uint made = 0u;   // the lane stage's records made, as last seen
    for (uint i = 0u; i < blocks; i++) {
        if (!wait_for(MADE, i + 1u, made)) {
            break;
        }
        rec_base = (i % RING) * RING_WORDS;
        uint2 refs = references(bc != 1u && bc != 4u);
        uint slot = (i & (HISTORY - 1u)) * S;
        uint state = 0u;
        if (plain) {
            if (j < S) {
                state = plain_state(bc, j, i, refs);
            }
        } else if (bc == 7u) {
            Bc7Block k;
            k.ctrl = U(U_CTRL7 + (((sb(31u) & 15u) << 5) | (sb(30u) & 31u)));
            if (k.ctrl == 0u) {
                fail();   // an unused control code (uniform)
                break;
            }
            k.prec = bc7_precision(k.ctrl, fix);
            k.subsets = (k.ctrl & 0xffu) >> 6;
            uint rctrl = refw(refs.x, i, 0u) & 0xffffu;
            k.common = min(k.subsets, (rctrl & 0xffu) >> 6);
            k.columns = get8(k.prec, 3u) > 0u ? 8u : 6u;
            k.bits = U(U_BC7_INDEX + (k.ctrl & 7u));
            k.rbits = refw(refs.y, i, 0u) >> 16;
            if (j < S) {
                state = bc7_state(k, j, i, refs);
            }
        } else {
            uint mode = (sb(30u) + 1u) & 0xffu;
            if (mode < 1u || mode > 14u) {
                fail();   // (uniform)
                break;
            }
            if (j < S) {
                state = bc6_state(mode, j, i, refs);
            }
        }
        // A block reads states up to 255 back, never the slot it writes;
        // the barrier in the middle of the last block ordered their reads.
        if (j < S) {
            hist[slot + j] = state;
        }
        uint part = bc == 6u ? sb(31u) & 31u : 0u;
        wave_barrier();
        // Every invocation is past the last block's reads of its record:
        // its slot is free.
        if (i > 0u && WaveIsFirstLane()) {
            GroupMemoryBarrier();
            uint old;
            InterlockedExchange(sync_[USED], i, old);
        }
        uint4 acc;
        if (plain) {
            acc = plain_pack(bc, slot, j);
        } else if (bc == 7u) {
            acc = bc7_pack(slot, j, fix);
        } else {
            acc = bc6_pack(slot, j, part);
        }
        uint4 block = WaveActiveBitOr(acc);
        if (j < words) {
            uint v = j == 0u ? block.x : (j == 1u ? block.y : (j == 2u ? block.z : block.w));
            vk::RawBufferStore<uint>(p.output + (uint64_t)(out_at + 4u * words * i + 4u * j), v);
        }
    }
}

// ---- The stream -----------------------------------------------------------

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint t = local.x;
    uint stage = t / WAVE;
    uint j = t % WAVE;
    // The unpack header: records at (bytes), blocks, BC, blocks at (bytes),
    // dictionary at (words), state words, result index, lane header index.
    uint u = p.headers + group.x * U_HEADER_WORDS;
    uint rec_at = in_word(u);
    uint blocks = in_word(u + 1u);
    uint bc = SPEC_BC != 0u ? SPEC_BC : in_word(u + 2u);
    uint out_at = in_word(u + 3u);
    dict_at = in_word(u + 4u);
    S = in_word(u + 5u);
    uint result_at = in_word(u + 6u);
    uint h = in_word(u + 7u) * HEADER_WORDS;
    // Each stage is one subgroup of 32, lane index = invocation index.
    bool fit = WaveActiveCountBits(true) == WAVE && WaveActiveAllTrue(WaveGetLaneIndex() == j);
    if (t < 4u) {
        sync_[t] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (!fit) {
        InterlockedOr(sync_[UNFIT], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (sync_[UNFIT] == 0u) {
        if (stage == 0u) {
            if (SPEC_MODE == MODE_RECORDS_IN) {
                feed_records(j, bc, blocks, rec_at);
            } else {
                lane_stage(j, h, rec_at);
            }
        } else if (SPEC_MODE != MODE_RECORDS) {
            unpack_stage(j, bc, blocks, out_at);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u) {
        uint failed = sync_[FAILED] | sync_[UNFIT];
        vk::RawBufferStore<uint>(p.output + 4ull * result_at, failed != 0u ? 1u : 0u);
    }
}
