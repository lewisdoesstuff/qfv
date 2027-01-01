// Volumetric fog / headlight mist bilateral denoiser (`list/mist.rs`).
// Adapted for Vulkan from Vertex (`2be29bebb`, GPL-3.0-or-later), derived
// from LarpSandwich 0.2.2-beta `shaders/mist.hlsl` (`1df98d1`, GPL-3.0-or-later).
//
// The first light is that ahead of the ground and the walls, the second that
// ahead of a pane of glass in front of them: it goes by how far the pane is,
// and a texel without a pane neither has such light nor lends any. Ahead of
// the sky stand clouds, which do have fine detail: there only what the lamps
// added is evened out, what is there now less what was there before the first
// lamp.

struct Push {
    uint width;
    uint height;
    int reach;     // how far to look, in texels (2 normal, 4 strong)
    float falloff; // how fast what is farther counts less (0.25 normal, 0.09 strong)
    uint before;   // whether first_before and second_before are of this frame
    uint flags;    // bit 0: has_second, bit 1: has_pane
};
[[vk::push_constant]] Push p;

// Farther than any ground, in metres: the sky is at some 12,700,000.
static const float SKY = 1e6;

[[vk::binding(0, 0)]] Texture2D<float4> first_in;
[[vk::binding(1, 0)]] Texture2D<float4> second_in;
[[vk::binding(2, 0)]] Texture2D<float2> depth_in; // green: metres to the surface behind the mist
[[vk::binding(3, 0)]] Texture2D<float4> first_before;
[[vk::binding(4, 0)]] Texture2D<float4> second_before;
[[vk::binding(5, 0)]] Texture2D<float> pane_in;   // metres to the pane; NaN/<=0 where there is none
[[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> first_out;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> second_out;

// By its bits: the compiler takes NaN/Inf for impossible under fast math and
// could drop a value test.
bool number(float v) { return (asuint(v) & 0x7f800000u) != 0x7f800000u; }

float3 good(float3 c) {
    return number(c.x) && number(c.y) && number(c.z) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
}

float metres(float v) { return number(v) ? max(v, 0.01) : 0.01; }

float pane_at(int2 pos) {
    float far = pane_in.Load(int3(pos, 0));
    return number(far) && far > 0.0 ? max(far, 0.01) : 0.0;
}

// Mist ahead of something near is not that ahead of something far: a step in
// depth ends it.
float weight(int x, int y, float there, float here) {
    float apart = abs(there - here) / min(there, here);
    return exp(-p.falloff * float(x * x + y * y) - 4.0 * min(apart, 20.0));
}

// Every texel is read once for a group of 8x8 and as far around it as is looked
// at most (reach <= 4).
#define BLOCK 8
#define MOST 4
#define EDGE 16
groupshared float g_far[EDGE * EDGE];
groupshared float g_pane[EDGE * EDGE];
groupshared float3 g_one[EDGE * EDGE];
groupshared float3 g_two[EDGE * EDGE];
groupshared float3 g_one_before[EDGE * EDGE];
groupshared float3 g_two_before[EDGE * EDGE];

[numthreads(BLOCK, BLOCK, 1)]
void main(uint3 group : SV_GroupID, uint3 inside : SV_GroupThreadID, uint index : SV_GroupIndex) {
    bool has_second = (p.flags & 1u) != 0u;
    bool has_pane = (p.flags & 2u) != 0u;
    bool do_second = has_second && has_pane;

    int2 first = int2(group.xy) * BLOCK - MOST;
    int2 size = int2(int(p.width), int(p.height));

    [unroll]
    for (uint part = 0; part < 4; ++part) {
        uint n = index + part * (BLOCK * BLOCK);
        int2 pos = first + int2(int(n % EDGE), int(n / EDGE));
        bool out_of = any(pos < 0) || any(pos >= size);
        int3 at3 = int3(clamp(pos, int2(0, 0), size - 1), 0);
        g_far[n] = out_of ? 0.0 : metres(depth_in.Load(at3).y);
        g_pane[n] = (do_second && !out_of) ? pane_at(at3.xy) : 0.0;
        g_one[n] = good(first_in.Load(at3).rgb);
        g_two[n] = do_second ? good(second_in.Load(at3).rgb) : float3(0.0, 0.0, 0.0);
        g_one_before[n] = p.before != 0 ? good(first_before.Load(at3).rgb) : float3(0.0, 0.0, 0.0);
        g_two_before[n] = (p.before != 0 && do_second) ? good(second_before.Load(at3).rgb) : float3(0.0, 0.0, 0.0);
    }
    GroupMemoryBarrierWithGroupSync();

    int2 own = int2(inside.xy) + MOST;
    int2 at = first + own;
    if (any(at >= size)) {
        return;
    }

    int middle = own.y * EDGE + own.x;
    float here = g_far[middle];
    float pane = g_pane[middle];
    bool lamps_only = p.before != 0 && here > SKY;

    float4 a = 0.0;
    float4 b = 0.0;
    [loop]
    for (int y = -p.reach; y <= p.reach; ++y) {
        [loop]
        for (int x = -p.reach; x <= p.reach; ++x) {
            int n = middle + y * EDGE + x;
            float there = g_far[n];
            if (there > 0.0) { // (0: past the picture's edge)
                float3 one = g_one[n];
                if (lamps_only) {
                    one = max(one - g_one_before[n], 0.0);
                }
                a += float4(one, 1.0) * weight(x, y, there, here);
                if (pane > 0.0 && g_pane[n] > 0.0) {
                    float3 two = g_two[n];
                    if (lamps_only) {
                        two = max(two - g_two_before[n], 0.0);
                    }
                    b += float4(two, 1.0) * weight(x, y, g_pane[n], pane);
                }
            }
        }
    }

    float3 one_now = a.rgb / a.a;
    float3 two_now = b.rgb / max(b.a, 1e-6);
    if (lamps_only) {
        one_now += g_one_before[middle];
        two_now += g_two_before[middle];
    }

    first_out[at] = float4(one_now, first_in.Load(int3(at, 0)).a);
    if (has_second) {
        float4 two_was = second_in.Load(int3(at, 0));
        second_out[at] = pane > 0.0 ? float4(two_now, two_was.a) : two_was;
    }
}
