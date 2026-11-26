// Mandelbulb Observatory, hardware ray tracing edition (DXR 1.1 inline ray queries, SM 6.5).
//
// The scene lives in a TLAS rebuilt every frame by the host:
//   id 0      platform disc (triangles)           mask 1
//   id 1      dark plain around it (triangles)    mask 1
//   id 2..4   orbiting spheres (unit-sphere AABB)  mask 1
//   id 5..10  fireflies (unit-sphere AABB)         mask 2 (lights: invisible to shadow rays)
//   id 11     the Mandelbulb (AABB, sphere traced in object space)  mask 1
// Triangles are resolved by the RT cores; procedural candidates are intersected here.

struct Params
{
    float time;
    uint frame;
    uint width;
    uint height;
    float3 cam_pos;
    float blend;
    float3 cam_target;
    float aperture;
};

[[vk::push_constant]] ConstantBuffer<Params> p : register(b0);
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> accum : register(u0);
[[vk::image_format("rgba8")]] RWTexture2D<float4> output : register(u1);

static const float PI = 3.14159265;
static const uint MAT_DIFFUSE = 0, MAT_METAL = 1, MAT_GLASS = 2, MAT_EMISSIVE = 3, MAT_BULB = 4, MAT_NONE = 99;
static const uint ID_DISC = 0, ID_PLAIN = 1, ID_FIRST_SPHERE = 2, ID_FIRST_FIREFLY = 5, ID_BULB = 11;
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
    return normalize(n + float3(sqrt(1 - z * z) * float2(cos(a), sin(a)), z));
}
float3 random_in_sphere(inout uint s)
{
    float a = rnd(s) * 2 * PI, z = rnd(s) * 2 - 1, r = pow(rnd(s), 1.0 / 3.0);
    return r * float3(sqrt(1 - z * z) * float2(cos(a), sin(a)), z);
}
float3 hue(float h) { return saturate(abs(frac(h + float3(0, 2.0 / 3, 1.0 / 3)) * 6 - 3) - 1); }

// ---------------------------------------------------------------- procedural primitives
// Mandelbulb distance estimate + orbit trap, in the instance's object space (unit scale).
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

// Unit sphere hit with a (non normalized) object space ray; t in world units.
float unit_sphere(float3 o, float3 d, float tmin, float tmax)
{
    float a = dot(d, d), b = dot(o, d), c = dot(o, o) - 1;
    float disc = b * b - a * c;
    if (disc < 0) return -1;
    float sq = sqrt(disc);
    float t = (-b - sq) / a;
    if (t <= tmin) t = (-b + sq) / a;
    return (t > tmin && t < tmax) ? t : -1;
}

// Sphere trace the Mandelbulb inside its bounding sphere; returns (t, trap) or t < 0.
float2 bulb_hit(float3 o, float3 d, float tmin, float tmax)
{
    float dl = length(d);
    float3 dn = d / dl;
    float b = dot(o, dn), disc = b * b - (dot(o, o) - 1.2 * 1.2);
    if (disc < 0) return float2(-1, 0);
    float sq = sqrt(disc);
    float s = max(-b - sq, tmin * dl), s_far = min(-b + sq, tmax * dl);
    for (int i = 0; i < 180 && s < s_far; i++)
    {
        float2 de = bulb_de(o + dn * s);
        if (de.x < 0.0004 * (1 + s)) return float2(s / dl, de.y);
        s += de.x * 0.9;
    }
    return float2(-1, 0);
}

float3 bulb_normal(float3 q)
{
    float e = 0.0005;
    return normalize(float3(
        bulb_de(q + float3(e, 0, 0)).x - bulb_de(q - float3(e, 0, 0)).x,
        bulb_de(q + float3(0, e, 0)).x - bulb_de(q - float3(0, e, 0)).x,
        bulb_de(q + float3(0, 0, e)).x - bulb_de(q - float3(0, 0, e)).x));
}

// ---------------------------------------------------------------- tracing
struct Hit
{
    float t;
    float3 n;
    uint mat;
    float3 albedo;
    float rough;   // metal roughness / glass ior
    uint id;
};

Hit trace(float3 ro, float3 rd, uint mask)
{
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = 1e-4;
    ray.TMax = 1e9;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, mask, ray);

    float3 proc_n = 0;
    float proc_trap = 0;
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        uint id = q.CandidateInstanceID();
        float3 o = q.CandidateObjectRayOrigin();
        float3 d = q.CandidateObjectRayDirection();
        float tmax = q.CommittedStatus() == COMMITTED_NOTHING ? ray.TMax : q.CommittedRayT();
        float3x4 m = q.CandidateObjectToWorld3x4();
        if (id == ID_BULB)
        {
            float2 h = bulb_hit(o, d, ray.TMin, tmax);
            if (h.x > 0)
            {
                q.CommitProceduralPrimitiveHit(h.x);
                proc_n = normalize(mul((float3x3)m, bulb_normal(o + d * h.x)));
                proc_trap = h.y;
            }
        }
        else
        {
            float t = unit_sphere(o, d, ray.TMin, tmax);
            if (t > 0)
            {
                q.CommitProceduralPrimitiveHit(t);
                proc_n = normalize(mul((float3x3)m, o + d * t));
            }
        }
    }

    Hit h;
    h.t = 1e9; h.n = 0; h.mat = MAT_NONE; h.albedo = 0; h.rough = 0; h.id = 0;
    if (q.CommittedStatus() == COMMITTED_NOTHING) return h;

    h.t = q.CommittedRayT();
    h.id = q.CommittedInstanceID();
    float3 pos = ro + rd * h.t;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        h.n = float3(0, 1, 0);
        if (h.id == ID_DISC)
        {
            float2 cell = floor(pos.xz * 0.75);
            bool mirror = fmod(abs(cell.x + cell.y), 2) > 0.5;
            h.mat = mirror ? MAT_METAL : MAT_DIFFUSE;
            h.albedo = mirror ? float3(0.55, 0.57, 0.62) : float3(0.82, 0.78, 0.72);
            h.rough = mirror ? 0.04 : 0;
            if (length(pos.xz) > 5.75) { h.mat = MAT_METAL; h.albedo = float3(1.0, 0.72, 0.38); h.rough = 0.2; }
        }
        else
        {
            h.mat = MAT_METAL; h.albedo = float3(0.16, 0.17, 0.22); h.rough = 0.08;
        }
        return h;
    }

    h.n = proc_n;
    if (h.id == ID_BULB)
    {
        h.mat = MAT_BULB;
        h.albedo = 0.08 + 0.85 * hue(0.62 + 1.1 * sqrt(proc_trap) + p.time * 0.01);
        h.rough = 0.3;
    }
    else if (h.id >= ID_FIRST_FIREFLY)
    {
        h.mat = MAT_EMISSIVE;
        h.albedo = hue((h.id - ID_FIRST_FIREFLY) / 6.0 + p.time * 0.03) * 22;
    }
    else if (h.id == ID_FIRST_SPHERE + 1)
    {
        h.mat = MAT_METAL; h.albedo = float3(1.0, 0.76, 0.33); h.rough = 0.12;
    }
    else
    {
        h.mat = MAT_GLASS;
        h.albedo = h.id == ID_FIRST_SPHERE ? float3(0.95, 0.98, 1.0) : float3(0.85, 1.0, 0.92);
        h.rough = h.id == ID_FIRST_SPHERE ? 1.5 : 1.33;
    }
    return h;
}

float3 sky(float3 rd)
{
    float y = rd.y;
    float3 horizon = float3(1.25, 0.48, 0.18), mid = float3(0.55, 0.28, 0.42), zenith = float3(0.025, 0.035, 0.11), ground = float3(0.03, 0.02, 0.03);
    float u = saturate(y);
    float3 c = y > 0 ? lerp(lerp(horizon, mid, saturate(u * 5)), zenith, saturate((u - 0.12) * 1.6)) : lerp(horizon * 0.5, ground, saturate(-y * 6));
    float s = saturate(dot(rd, SUN_DIR));
    c += SUN_COLOR * (pow(s, 2400) * 30 + pow(s, 40) * 0.35 + pow(s, 6) * 0.06 * saturate(1 - y * 3));
    return c;
}

// Shadow rays only need "is the sun blocked": the traversal stops at the first opaque hit
// (triangles end the search by themselves; procedural hits abort it). Glass spheres let 60% of
// the light through and the search goes on. Mask 1: fireflies cast no shadow.
float sun_visibility(float3 ro, float3 l)
{
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = l;
    ray.TMin = 1e-4;
    ray.TMax = 1e9;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 1, ray);
    float through = 1;
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        uint id = q.CandidateInstanceID();
        float3 o = q.CandidateObjectRayOrigin();
        float3 d = q.CandidateObjectRayDirection();
        if (id == ID_BULB)
        {
            if (bulb_hit(o, d, ray.TMin, ray.TMax).x > 0) { q.Abort(); return 0; }
        }
        else if (unit_sphere(o, d, ray.TMin, ray.TMax) > 0)
        {
            if (id == ID_FIRST_SPHERE + 1) { q.Abort(); return 0; }   // the gold sphere
            through *= 0.6;                                             // glass
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0 : through;
}

float3 sun_light(float3 pos, float3 n, inout uint s)
{
    float3 l = normalize(SUN_DIR + random_in_sphere(s) * 0.02);
    float ndl = dot(n, l);
    if (ndl <= 0) return 0;
    return SUN_COLOR * ndl * sun_visibility(pos + n * 2e-3, l);
}

float3 radiance(float3 ro, float3 rd, inout uint s)
{
    float3 color = 0, through = 1;
    for (int bounce = 0; bounce < 6; bounce++)
    {
        Hit h = trace(ro, rd, 0xff);
        if (h.mat == MAT_NONE) { color += through * sky(rd); break; }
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
            if (dot(refr, refr) == 0 || rnd(s) < fresnel) { rd = reflect(rd, nn); ro = pos + nn * 1e-3; }
            else { rd = normalize(refr); ro = pos - nn * 1e-3; if (inside) through *= h.albedo; }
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

        if (bounce > 2)
        {
            float qq = max(through.r, max(through.g, through.b));
            if (rnd(s) > qq) break;
            through /= qq;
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
    uint s = (tid.x * 1973u + tid.y * 9277u + p.frame * 26699u) | 1u;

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

    float3 c = min(radiance(origin, normalize(focal - origin), s), 24);
    float3 avg = lerp(accum[tid.xy].rgb, c, p.blend);
    accum[tid.xy] = float4(avg, 1);

    float2 v = float2(tid.xy) / float2(p.width, p.height) - 0.5;
    float3 o = aces(avg * 0.72) * (1 - dot(v, v) * 0.7);
    output[tid.xy] = float4(pow(o, 1 / 2.2), 1);
}
