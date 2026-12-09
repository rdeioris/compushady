// Four animated fractals in one compute shader (utils_fractals.rs and utils_fractals.py):
// kind 0 Mandelbrot zoom, 1 Julia with a circling constant, 2 Burning Ship zoom, 3 Newton (z^3 - 1).
// The palette (phase, frequency, offset) comes from the push constants.
struct Params
{
    float time;
    float aspect;
    uint kind;
    float frequency;
    float3 phase;
    float offset;
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);
[[vk::image_format("rgba8")]] RWTexture2D<float4> target : register(u0);

float3 palette(float t)
{
    return 0.5 + 0.5 * cos(6.28318 * (params.phase + t * params.frequency));
}

float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 cdiv(float2 a, float2 b) { return cmul(a, float2(b.x, -b.y)) / dot(b, b); }

// Escape-time fractals: 0 Mandelbrot, 1 Julia, 2 Burning Ship. Returns the smooth count or -1.
float escape(float2 z, float2 c, uint kind)
{
    const uint max_iterations = 256;
    uint i = 0;
    for (; i < max_iterations && dot(z, z) < 256.0; i++)
    {
        if (kind == 2)
            z = abs(z);
        z = cmul(z, z) + c;
    }
    if (i == max_iterations)
        return -1;
    return i + 1 - log2(log2(dot(z, z)) * 0.5);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;
    float2 uv = (float2(tid.xy) / float2(width, height) - 0.5) * 2.0;
    uv.x *= params.aspect;
    float t = params.time;
    float3 color = float3(0, 0, 0);

    if (params.kind == 3)
    {
        // Newton's method on z^3 - 1, rotating; colour by root and iteration count.
        float a = t * 0.2;
        float2 z = mul(float2x2(cos(a), -sin(a), sin(a), cos(a)), uv * (1.2 + 0.4 * sin(t * 0.3)));
        uint i = 0;
        for (; i < 64; i++)
        {
            float2 z2 = cmul(z, z);
            float2 step = cdiv(cmul(z2, z) - float2(1, 0), 3.0 * z2);
            z -= step;
            if (dot(step, step) < 1e-8)
                break;
        }
        float root = atan2(z.y, z.x) / 6.28318 + 0.5;
        color = palette(root + params.offset) * (1.0 - i / 64.0 * 0.9);
    }
    else
    {
        float n;
        if (params.kind == 0)
        {
            float zoom = exp(-3.5 * (1.0 - cos(t * 0.25)));
            n = escape(float2(0, 0), float2(-0.743644, 0.131826) + uv * 1.5 * zoom, 0);
        }
        else if (params.kind == 1)
        {
            float2 c = 0.7885 * float2(cos(t * 0.3), sin(t * 0.3));
            n = escape(uv * 1.3, c, 1);
        }
        else
        {
            float zoom = exp(-3.0 * (1.0 - cos(t * 0.2)));
            n = escape(float2(0, 0), float2(-1.7625, -0.028) + float2(uv.x, -uv.y) * 1.2 * zoom, 2);
        }
        if (n >= 0)
            color = palette(n / 48.0 + t * 0.05 + params.offset);
    }
    target[tid.xy] = float4(color, 1);
}
