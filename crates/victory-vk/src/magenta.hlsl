// VICTORY_VK_MAGENTA_WATCH=1: counts magenta (and pure green) pixels of the
// title's back buffer at every flip, on the card. See magenta.rs for the
// ring and the readback; the compiled SPIR-V is magenta_spv.rs (its header
// has the dxc command).
//
// One invocation per sampled pixel: every `step`-th pixel in x and y (2: a
// 4K source reads 1920x1080), skipping the HUD's top-left box. The wave's
// counts go to the slot's 16 bytes at `base` with one atomic each:
// `{magenta_px, green_px, luma_sum (0..255 a pixel), sampled_px}`. The slot
// is cleared (vkCmdFillBuffer) right before the dispatch.

struct Push {
    uint2 size;  // the source's extent
    uint2 hud;   // the HUD box: pixels with x < hud.x and y < hud.y skipped
    uint base;   // the slot's byte offset in the ring
    uint srgb;   // 1: the view decodes sRGB, so encode back to what is shown
    uint step;   // pixels between samples, both ways
    uint spare;
};
[[vk::push_constant]] Push p;

[[vk::binding(0, 0)]] Texture2D<float4> src;
[[vk::binding(1, 0)]] RWByteAddressBuffer ring;

float3 encode_srgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return select(c <= 0.0031308, lo, hi);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy * p.step;
    bool inside = all(px < p.size) && !(px.x < p.hud.x && px.y < p.hud.y);
    bool magenta = false;
    bool green = false;
    uint luma = 0;
    if (inside) {
        float3 c = src.Load(int3(px, 0)).rgb;
        // NaN reads as black; HDR values past 1 as white.
        c = select(isnan(c), 0.0, c);
        c = clamp(c, 0.0, 1.0);
        if (p.srgb != 0) {
            c = encode_srgb(c);
        }
        magenta = c.r > 0.72 && c.b > 0.58 && c.g < 0.37 && (c.r - c.g) > 0.37
            && (c.b - c.g) > 0.25;
        green = c.g > 0.72 && c.r < 0.37 && c.b < 0.37 && (c.g - c.r) > 0.37
            && (c.g - c.b) > 0.37;
        luma = (uint)(dot(c, float3(0.2126, 0.7152, 0.0722)) * 255.0 + 0.5);
    }
    uint m = WaveActiveCountBits(magenta);
    uint g = WaveActiveCountBits(green);
    uint l = WaveActiveSum(luma);
    uint n = WaveActiveCountBits(inside);
    if (WaveIsFirstLane()) {
        uint old;
        if (m != 0) {
            ring.InterlockedAdd(p.base + 0, m, old);
        }
        if (g != 0) {
            ring.InterlockedAdd(p.base + 4, g, old);
        }
        if (l != 0) {
            ring.InterlockedAdd(p.base + 8, l, old);
        }
        if (n != 0) {
            ring.InterlockedAdd(p.base + 12, n, old);
        }
    }
}
