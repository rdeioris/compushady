// An HDR test card (hdr.py and crates/compushady/examples/hdr.rs): an SDR grey ramp, patches of
// known luminance, colour bars at 1000 nits and a pulsing highlight. It works in nits and encodes
// them for the swapchain's colour space. IMAGE_FORMAT is replaced by the examples with the SPIR-V
// format of the target (rgba8, rgba16f or rgb10_a2).
struct Params
{
    float time;
    uint mode;       // 0 sRGB, 1 scRGB linear, 2 HDR10 PQ
    float sdr_white; // nits of SDR white
    float peak;      // nits of the pulsing highlight
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
[[vk::image_format("IMAGE_FORMAT")]] RWTexture2D<float4> target : register(u0);

static const float PATCHES[7] = { 80.0, 100.0, 200.0, 400.0, 1000.0, 2000.0, 4000.0 };

// SMPTE ST 2084: nits (0 to 10000) to the 0 to 1 signal
float3 pq(float3 nits)
{
    float3 y = pow(saturate(nits / 10000.0), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}

float3 srgb(float3 v)
{
    v = saturate(v);
    return lerp(v * 12.92, 1.055 * pow(v, 1.0 / 2.4) - 0.055, step(0.0031308, v));
}

// linear BT.709 nits to what the swapchain's colour space takes
float3 encode(float3 nits)
{
    if (params.mode == 1)
        return nits / 80.0; // scRGB: 1.0 is 80 nits
    if (params.mode == 2)
    {
        // BT.709 to BT.2020 primaries, then PQ
        float3 wide = float3(dot(nits, float3(0.6274, 0.3293, 0.0433)), dot(nits, float3(0.0691, 0.9195, 0.0114)), dot(nits, float3(0.0164, 0.0880, 0.8956)));
        return pq(wide);
    }
    return srgb(nits / params.sdr_white); // SDR: all above SDR white clips
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
    float3 nits = 0.0;
    if (uv.y < 0.25)
    {
        // SDR ramp: black to SDR white
        nits = uv.x * params.sdr_white;
    }
    else if (uv.y < 0.5)
    {
        // patches of known luminance, on black
        float x = uv.x * 7.0;
        float2 cell = float2(frac(x), (uv.y - 0.25) * 4.0);
        if (all(abs(cell - 0.5) < 0.4))
            nits = PATCHES[min(uint(x), 6)];
    }
    else if (uv.y < 0.75)
    {
        // colour bars at 1000 nits
        uint bar = min(uint(uv.x * 7.0), 6) + 1;
        nits = float3(bar & 1, (bar >> 1) & 1, (bar >> 2) & 1) * 1000.0;
    }
    else
    {
        // a highlight pulsing between SDR white and the peak, on a mid grey
        float2 p = float2((uv.x - 0.5) * float(width) / float(height) * 4.0, (uv.y - 0.875) * 4.0);
        float pulse = 0.5 + 0.5 * sin(params.time * 2.0);
        float glow = exp(-dot(p, p) * 60.0);
        nits = params.sdr_white * 0.18 + glow * lerp(params.sdr_white, params.peak, pulse);
    }
    target[id.xy] = float4(encode(nits), 1.0);
}
