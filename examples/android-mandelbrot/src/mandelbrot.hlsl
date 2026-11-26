// Animated Mandelbrot, one thread per pixel.
struct Params
{
    float time;
    float aspect;
    float2 center;
};

[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);

// The surface texture is RGBA8: tell DXC, so the SPIR-V image format matches the view.
[[vk::image_format("rgba8")]] RWTexture2D<float4> target : register(u0);

float3 palette(float t)
{
    return 0.5 + 0.5 * cos(6.28318 * (float3(0.0, 0.33, 0.67) + t));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    target.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    // Zoom in and out exponentially around a point on the set's border.
    float zoom = exp(-3.5 * (1.0 - cos(params.time * 0.25)));
    float2 uv = (float2(tid.xy) / float2(width, height) - 0.5) * 2.0;
    uv.x *= params.aspect;
    float2 c = params.center + uv * 1.5 * zoom;

    const uint max_iterations = 256;
    float2 z = float2(0, 0);
    uint i = 0;
    for (; i < max_iterations && dot(z, z) < 16.0; i++)
        z = float2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;

    float3 color = float3(0, 0, 0);
    if (i < max_iterations)
    {
        // smooth iteration count
        float smooth_i = i + 1 - log2(log2(dot(z, z)) * 0.5);
        color = palette(smooth_i / 48.0 + params.time * 0.05);
    }
    target[tid.xy] = float4(color, 1);
}
