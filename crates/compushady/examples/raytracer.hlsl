// Mandelbulb Observatory: a progressive path tracer in one compute shader.
//
// A morphing Mandelbulb (sphere traced, orbit-trap iridescence) on a floor of matte and
// mirror-polished tiles, orbited by glass and gold spheres and glowing fireflies, under a
// sunset sky. Glass with Fresnel, rough metals, soft sun shadows, depth of field.
// accum keeps the running average; output is the tonemapped frame.

struct Params
{
    float time;
    uint frame;       // frames accumulated since the camera last moved
    uint width;
    uint height;
    float3 cam_pos;
    float blend;      // weight of this frame in the average
    float3 cam_target;
    float aperture;
};

[[vk::push_constant]] ConstantBuffer<Params> p : register(b0);
RWTexture2D<float4> accum : register(u0);
[[vk::image_format("rgba8")]] RWTexture2D<float4> output : register(u1);

static const float PI = 3.14159265;
static const uint MAT_DIFFUSE = 0, MAT_METAL = 1, MAT_GLASS = 2, MAT_EMISSIVE = 3, MAT_BULB = 4;
static const float3 SUN_DIR = normalize(float3(-0.86, 0.13, -0.42));
static const float3 SUN_COLOR = float3(7.0, 3.9, 1.9);

// ---------------------------------------------------------------- random numbers
uint pcg(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
float rnd(inout uint s) { return float(pcg(s)) / 4294967296.0; }
float3 cosine_hemisphere(float3 n, inout uint s)
{
    float a = rnd(s) * 2 * PI, z = rnd(s) * 2 - 1;
    float3 d = float3(sqrt(1 - z * z) * float2(cos(a), sin(a)), z);
    return normalize(n + d);
}
float3 random_in_sphere(inout uint s)
{
    float a = rnd(s) * 2 * PI, z = rnd(s) * 2 - 1, r = pow(rnd(s), 1.0 / 3.0);
    return r * float3(sqrt(1 - z * z) * float2(cos(a), sin(a)), z);
}
float3 hue(float h) { return saturate(abs(frac(h + float3(0, 2.0 / 3, 1.0 / 3)) * 6 - 3) - 1); }

// ---------------------------------------------------------------- scene
struct Hit
{
    float t;
    float3 n;
    uint mat;
    float3 albedo;
    float rough;    // metal roughness / glass ior
};

static const float3 BULB_CENTER = float3(0, 1.35, 0);
static const float BULB_SCALE = 1.05;

float3 rotate_y(float3 v, float a) { float c = cos(a), s = sin(a); return float3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); }

// distance estimate + orbit trap of a power-N Mandelbulb (unit scale)
float2 bulb_de(float3 pos)
{
    float power = 8.0 + 2.0 * sin(p.time * 0.11);
    float3 z = pos;
    float dr = 1, r = 0, trap = 1e9;
    for (int i = 0; i < 9; i++)
    {
        r = length(z);
        if (r > 2) break;
        float theta = acos(clamp(z.y / r, -1, 1)) * power;
        float phi = atan2(z.z, z.x) * power;
        dr = pow(r, power - 1) * power * dr + 1;
        z = pow(r, power) * float3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi)) + pos;
        trap = min(trap, dot(z, z));
    }
    return float2(0.5 * log(r) * r / dr, trap);
}

float2 bulb_world(float3 w)
{
    float3 q = rotate_y(w - BULB_CENTER, p.time * 0.07) / BULB_SCALE;
    float2 d = bulb_de(q);
    return float2(d.x * BULB_SCALE, d.y);
}

void sphere(float3 ro, float3 rd, float3 c, float r, uint mat, float3 albedo, float rough, inout Hit h)
{
    float3 oc = ro - c;
    float b = dot(oc, rd), cc = dot(oc, oc) - r * r, disc = b * b - cc;
    if (disc < 0) return;
    float sq = sqrt(disc);
    float t = -b - sq;
    if (t < 1e-4) t = -b + sq;
    if (t > 1e-4 && t < h.t)
    {
        h.t = t; h.n = (ro + rd * t - c) / r; h.mat = mat; h.albedo = albedo; h.rough = rough;
    }
}

float3 orbiter(uint i)
{
    float a = p.time * (0.23 + 0.05 * i) + i * 2.0944;
    float rr = 2.35 + 0.35 * sin(i * 1.7);
    return float3(rr * cos(a), 0.55 + 0.25 * sin(p.time * 0.5 + i), rr * sin(a));
}

float3 firefly(uint i)
{
    float a = -p.time * (0.6 + 0.07 * i) + i * 1.047;
    float rr = 1.55 + 0.2 * sin(p.time * 0.9 + i * 2.3);
    return BULB_CENTER + float3(rr * cos(a), 0.9 * sin(p.time * 0.7 + i * 1.3), rr * sin(a));
}

Hit trace(float3 ro, float3 rd, bool shadow)
{
    Hit h;
    h.t = 1e9; h.n = 0; h.mat = MAT_DIFFUSE; h.albedo = 0; h.rough = 0;

    // floor: matte tiles alternating with mirror-polished dark metal
    if (rd.y < 0)
    {
        float t = -ro.y / rd.y;
        if (t > 1e-4 && t < h.t)
        {
            float3 q = ro + rd * t;
            h.t = t; h.n = float3(0, 1, 0);
            float radius = length(q.xz);
            if (radius < 6.0)
            {
                // the observatory platform: matte stone tiles and mirror-polished steel
                float2 cell = floor(q.xz * 0.75);
                bool mirror = fmod(abs(cell.x + cell.y), 2) > 0.5;
                h.mat = mirror ? MAT_METAL : MAT_DIFFUSE;
                h.albedo = mirror ? float3(0.55, 0.57, 0.62) : float3(0.82, 0.78, 0.72);
                h.rough = mirror ? 0.04 : 0;
                if (radius > 5.75) { h.mat = MAT_METAL; h.albedo = float3(1.0, 0.72, 0.38); h.rough = 0.2; } // brass rim
            }
            else
            {
                // a dark glossy plain reflecting the dusk
                h.mat = MAT_METAL; h.albedo = float3(0.16, 0.17, 0.22); h.rough = 0.08;
            }
        }
    }

    // orbiting spheres: glass, gold, glass
    sphere(ro, rd, orbiter(0), 0.55, MAT_GLASS, float3(0.95, 0.98, 1.0), 1.5, h);
    sphere(ro, rd, orbiter(1), 0.45, MAT_METAL, float3(1.0, 0.76, 0.33), 0.12, h);
    sphere(ro, rd, orbiter(2), 0.5, MAT_GLASS, float3(0.85, 1.0, 0.92), 1.33, h);

    // fireflies (invisible to shadow rays: they are lights)
    if (!shadow)
    {
        for (uint i = 0; i < 6; i++)
            sphere(ro, rd, firefly(i), 0.06, MAT_EMISSIVE, hue(i / 6.0 + p.time * 0.03) * 22, 0, h);
    }

    // the Mandelbulb, sphere traced inside its bounding sphere
    float3 oc = ro - BULB_CENTER;
    float bound = 1.2 * BULB_SCALE;
    float b = dot(oc, rd), disc = b * b - (dot(oc, oc) - bound * bound);
    if (disc > 0)
    {
        float t = max(-b - sqrt(disc), 0), t_far = min(-b + sqrt(disc), h.t);
        float trap = 0;
        bool hit = false;
        for (int i = 0; i < 180 && t < t_far; i++)
        {
            float2 d = bulb_world(ro + rd * t);
            if (d.x < 0.0004 * (1 + t)) { hit = true; trap = d.y; break; }
            t += d.x * 0.9;
        }
        if (hit)
        {
            float3 q = ro + rd * t;
            float e = 0.0005;
            float3 n = normalize(float3(
                bulb_world(q + float3(e, 0, 0)).x - bulb_world(q - float3(e, 0, 0)).x,
                bulb_world(q + float3(0, e, 0)).x - bulb_world(q - float3(0, e, 0)).x,
                bulb_world(q + float3(0, 0, e)).x - bulb_world(q - float3(0, 0, e)).x));
            h.t = t; h.n = n; h.mat = MAT_BULB;
            // iridescent orbit-trap colouring
            h.albedo = 0.08 + 0.85 * hue(0.62 + 1.1 * sqrt(trap) + p.time * 0.01);
            h.rough = 0.3;
        }
    }
    return h;
}

float3 sky(float3 rd)
{
    float y = rd.y;
    // dusk: a glowing orange band on the horizon fading to deep violet-blue
    float3 horizon = float3(1.25, 0.48, 0.18), mid = float3(0.55, 0.28, 0.42), zenith = float3(0.025, 0.035, 0.11), ground = float3(0.03, 0.02, 0.03);
    float u = saturate(y);
    float3 c = y > 0 ? lerp(lerp(horizon, mid, saturate(u * 5)), zenith, saturate((u - 0.12) * 1.6)) : lerp(horizon * 0.5, ground, saturate(-y * 6));
    float s = saturate(dot(rd, SUN_DIR));
    c += SUN_COLOR * (pow(s, 2400) * 30 + pow(s, 40) * 0.35 + pow(s, 6) * 0.06 * saturate(1 - y * 3));
    return c;
}

// soft sun shadow: the sun is a small disc, jittered per sample
float3 sun_light(float3 pos, float3 n, inout uint s)
{
    float3 l = normalize(SUN_DIR + random_in_sphere(s) * 0.02);
    float ndl = dot(n, l);
    if (ndl <= 0) return 0;
    Hit h = trace(pos + n * 2e-3, l, true);
    if (h.t < 1e8 && h.mat != MAT_GLASS) return 0;
    return SUN_COLOR * ndl * (h.t < 1e8 ? 0.6 : 1.0);
}

float3 radiance(float3 ro, float3 rd, inout uint s)
{
    float3 color = 0, through = 1;
    for (int bounce = 0; bounce < 6; bounce++)
    {
        Hit h = trace(ro, rd, false);
        if (h.t >= 1e8) { color += through * sky(rd); break; }
        float3 pos = ro + rd * h.t;
        float3 n = h.n;

        if (h.mat == MAT_EMISSIVE) { color += through * h.albedo; break; }

        if (h.mat == MAT_GLASS)
        {
            bool inside = dot(rd, n) > 0;
            float3 nn = inside ? -n : n;
            float eta = inside ? h.rough : 1.0 / h.rough;
            float cosi = -dot(rd, nn);
            float r0 = (1 - h.rough) / (1 + h.rough); r0 *= r0;
            float fresnel = r0 + (1 - r0) * pow(1 - cosi, 5);
            float3 refr = refract(rd, nn, eta);
            if (dot(refr, refr) == 0 || rnd(s) < fresnel)
            {
                rd = reflect(rd, nn); ro = pos + nn * 1e-3;
            }
            else
            {
                rd = normalize(refr); ro = pos - nn * 1e-3;
                if (inside) through *= h.albedo;
            }
            continue;
        }

        if (h.mat == MAT_METAL)
        {
            through *= h.albedo;
            rd = normalize(reflect(rd, n) + random_in_sphere(s) * h.rough);
            if (dot(rd, n) <= 0) break;
            ro = pos + n * 1e-3;
            continue;
        }

        // diffuse and the fractal (a glossy diffuse): direct sun + one indirect bounce
        if (h.mat == MAT_BULB && rnd(s) < 0.25)
        {
            through *= h.albedo;
            rd = normalize(reflect(rd, n) + random_in_sphere(s) * h.rough);
            ro = pos + n * 1e-3;
            continue;
        }
        through *= h.albedo;
        color += through * sun_light(pos, n, s) / PI;
        rd = cosine_hemisphere(n, s);
        ro = pos + n * 1e-3;

        // russian roulette after a few bounces
        if (bounce > 2)
        {
            float q = max(through.r, max(through.g, through.b));
            if (rnd(s) > q) break;
            through /= q;
        }
    }
    return color;
}

float3 aces(float3 x)
{
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= p.width || tid.y >= p.height) return;
    uint s = (tid.x * 1973u + tid.y * 9277u + p.frame * 26699u + uint(p.time * 1000.0) * 7919u) | 1u;

    // camera with depth of field focused on the Mandelbulb
    float3 forward = normalize(p.cam_target - p.cam_pos);
    float3 right = normalize(cross(forward, float3(0, 1, 0)));
    float3 up = cross(right, forward);
    float2 uv = (float2(tid.xy) + float2(rnd(s), rnd(s))) / float2(p.width, p.height) * 2 - 1;
    uv.y = -uv.y;
    uv.x *= float(p.width) / p.height;
    float focus = length(p.cam_target - p.cam_pos);
    float3 dir = normalize(forward * 1.7 + right * uv.x + up * uv.y);
    float3 focal = p.cam_pos + dir * focus / dot(dir, forward);
    float a = rnd(s) * 2 * PI, r = sqrt(rnd(s)) * p.aperture;
    float3 origin = p.cam_pos + (right * cos(a) + up * sin(a)) * r;

    float3 c = radiance(origin, normalize(focal - origin), s);
    c = min(c, 24); // clamp fireflies' fireflies

    float3 avg = lerp(accum[tid.xy].rgb, c, p.blend);
    accum[tid.xy] = float4(avg, 1);

    // tonemap, gentle vignette, gamma
    float2 v = float2(tid.xy) / float2(p.width, p.height) - 0.5;
    float3 o = aces(avg * 0.72) * (1 - dot(v, v) * 0.7);
    output[tid.xy] = float4(pow(o, 1 / 2.2), 1);
}
