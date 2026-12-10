// 19acd330dacc8f32, pixel (paired with mesh shaders 0a2ea81ca59d6510 / 29f7805ffefc2e63).
// Optimized native SM 6.6 HLSL replacement:
// - Scalarizes non-Sample-adjacent draw-uniform loads via WaveReadLaneFirst.
// - Eliminates duplicate buffer loads (rv_C_0, rv_A_520, rv_A_aa0 +48/+40, rv_A_a00, rv_A_540),
//   eval_decal_layer handle/branch bloat ([loop] + uint3/uint4 packing), and 302 dead locals.
// - Uses min16float for FP16 inputs/math instead of quant_f16 (f16tof32/f32tof16) pairs.
// - Shares decal UV evaluation, wet-curve evaluation (with branchless uint4 batching), tex_1 luma,
//   rain_ripple loop, normal quad-gradient, ONB + tangent quantization, and RGBE encoding.
// - Sinks late-used interpolants/rotations/buffer handles to shrink live-range register pressure.
// - Preserves exact ISG1/OSG1 signatures, interpolation modes, quad ops, and math.

#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0, space0) { uint4 ud[4]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint SHIFT_MASK       = 2097151u;

struct RawView {
    ByteAddressBuffer buf;
    uint base;
};

uint table_entry(uint tbl_base, uint byte_off) {
    return table_lists.Load(((tbl_base + byte_off) >> 5u) << 2u);
}

RawView make_cbv(uint word) {
    RawView v;
    bool in_heap = (word >> 31u) != 0u;
    v.buf = ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
    v.base = in_heap ? (word << 4u) : 0u;
    return v;
}

RawView make_raw(uint word) {
    RawView v;
    bool in_heap = (word >> 31u) != 0u;
    v.buf = ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
    v.base = in_heap ? (word << 4u) : view_shifts.Load(min(word, SHIFT_MASK) << 2u);
    return v;
}

uint  cbv_load1(RawView v, uint off) { return v.buf.Load(v.base + off); }
uint2 cbv_load2(RawView v, uint off) { return v.buf.Load2(v.base + off); }
uint3 cbv_load3(RawView v, uint off) { return v.buf.Load3(v.base + off); }
uint4 cbv_load4(RawView v, uint off) { return v.buf.Load4(v.base + off); }

uint  raw_load1_s(RawView v, uint off) { return v.buf.Load(v.base + off); }
uint2 raw_load2_s(RawView v, uint off) { return v.buf.Load2(v.base + off); }
uint3 raw_load3_s(RawView v, uint off) { return v.buf.Load3(v.base + off); }
uint4 raw_load4_s(RawView v, uint off) { return v.buf.Load4(v.base + off); }

Texture2D<float4> heap_tex2d(uint idx) {
    return ResourceDescriptorHeap[min(idx, VIEW_TITLE_LIMIT)];
}

Texture2D<float4> heap_tex2d_nu(uint idx) {
    return ResourceDescriptorHeap[NonUniformResourceIndex(min(idx, VIEW_TITLE_LIMIT))];
}

Texture2DArray<float4> heap_tex2darr(uint idx) {
    return ResourceDescriptorHeap[min(idx, VIEW_TITLE_LIMIT)];
}

float max_zero(float x) { return x > 0.0f ? x : 0.0f; }
float frac_lt1(float x) { return min(frac(x), asfloat(0x3f7fffffu)); }
float sin_exact(float x, float turns) { return abs(turns) == 0.5f ? 0.0f : sin(x); }
float cos_exact(float x, float turns) { return abs(turns) == 0.25f ? 0.0f : cos(x); }
float fix_inf_sign(float x) { return isinf(x) ? abs(x) : x; }
float sign_sqrt_abs(float x) { return asfloat((asuint(x) & 0x80000000u) | asuint(sqrt(abs(x)))); }

bool nz3(float a, float b, float c) {
    return (abs(a) > 0.0f) || (abs(b) > 0.0f) || (abs(c) > 0.0f);
}

void unpack_rgb_nz(uint packed, out float r, out float g, out float b, out float mask) {
    r = 0.003921569f * float(packed & 255u);
    g = 0.003921569f * float((packed >> 8u) & 255u);
    b = 0.003921569f * float((packed >> 16u) & 255u);
    bool any_nz = nz3(b, g, r);
    r = any_nz ? r : 0.0f;
    g = any_nz ? g : 0.0f;
    b = any_nz ? b : 0.0f;
    mask = any_nz ? 1.0f : 0.0f;
}

float eval_wet_val(float pow_exp, float thresh, uint flag, float log_w) {
    float p = exp2(pow_exp * log_w);
    return (thresh < p) ? ((flag == 0u) ? p : 1.0f) : 0.0f;
}

float eval_wet_curve(float pow_exp, float thresh, RawView rv_a00, uint flag_off, float log_w) {
    float p = exp2(pow_exp * log_w);
    if (thresh < p) {
        return (raw_load1_s(rv_a00, flag_off) == 0u) ? p : 1.0f;
    }
    return 0.0f;
}

float eval_tex1_luma(float3 t, float3 col_s, float3 m, float3 a, float3 p) {
    float g = saturate(exp2(log2(saturate(col_s.y * mad(m.y, t.y, a.y))) * p.y));
    float r = saturate(exp2(log2(saturate(col_s.x * mad(m.x, t.x, a.x))) * p.x));
    float b = saturate(exp2(log2(saturate(col_s.z * mad(m.z, t.z, a.z))) * p.z));
    return saturate((g + r) + b);
}

float2 eval_decal_uv(uint4 hdr, float4 tc0, float2 tc2, float2 tc1) {
    uint tag = hdr.x & 255u;
    float2 b = (tag > 2u) ? ((tag > 3u) ? tc2 : tc1) : ((tag == 1u) ? tc0.xy : tc0.zw);
    return float2(
        mad(b.x, f16tof32(hdr.z), mad(b.y, f16tof32(hdr.z >> 16u), f16tof32(hdr.y))),
        mad(b.x, f16tof32(hdr.w), mad(b.y, f16tof32(hdr.w >> 16u), f16tof32(hdr.y >> 16u)))
    );
}

float2 sample_decal_xy(RawView rv_5c0, uint slot, SamplerState s64, float4 tc0, float2 tc2, float2 tc1, out bool hit) {
    hit = false;
    if (slot != 0u) {
        uint base = slot * 64u;
        uint tex1 = raw_load1_s(rv_5c0, base + 36u);
        if (tex1 != 0u) {
            uint4 hdr = raw_load4_s(rv_5c0, base);
            float2 uv = eval_decal_uv(hdr, tc0, tc2, tc1);
            hit = true;
            return heap_tex2d_nu(tex1 & 0x07ffffffu).Sample(s64, uv).xy;
        }
    }
    return float2(0.0f, 0.0f);
}

float quad_grad_len(float x, float y, float z, float scale_p1) {
    float x0 = QuadReadLaneAt(x, 0u), x1 = QuadReadLaneAt(x, 1u), x2 = QuadReadLaneAt(x, 2u);
    float y0 = QuadReadLaneAt(y, 0u), y1 = QuadReadLaneAt(y, 1u), y2 = QuadReadLaneAt(y, 2u);
    float z0 = QuadReadLaneAt(z, 0u), z1 = QuadReadLaneAt(z, 1u), z2 = QuadReadLaneAt(z, 2u);
    float dx_x = x1 - x0, dx_y = y1 - y0, dx_z = z1 - z0;
    float dy_x = x2 - x0, dy_y = y2 - y0, dy_z = z2 - z0;
    float s2 = mad(dy_z, dy_z, mad(dy_y, dy_y, dy_x * dy_x)) + mad(dx_z, dx_z, mad(dx_y, dx_y, dx_x * dx_x));
    return sqrt(min(0.18f, (0.15915494f * s2) * scale_p1));
}

void quant_tan(float t_u, float t_v, float dither_01, float tan_N, float invN, float d_scale,
               out float q_u, out float q_v, out float abs_qu, out float abs_qv, out float min_q) {
    float dither = mad(dither_01, d_scale, -invN);
    q_u = invN * float(int(tan_N * clamp(mad(1.4142135f, t_u, dither), -1.0f, 1.0f)));
    q_v = invN * float(int(tan_N * clamp(mad(1.4142135f, t_v, dither), -1.0f, 1.0f)));
    abs_qu = abs(q_u);
    abs_qv = abs(q_v);
    min_q = min(abs_qu, abs_qv);
}

void aniso_oct(float3 a_vec, float3 b_u, float3 b_v, float3 n_oct, out float a_oct_w, out float a_oct_z) {
    float a_u = dot(a_vec, b_u);
    float a_v = dot(a_vec, b_v);
    float a_n = dot(a_vec, n_oct);
    float inv_l1 = 1.0f / ((abs(a_v) + a_n) + abs(a_u));
    a_oct_w = mad((a_v - a_u) * 0.5f, inv_l1, 0.5f);
    a_oct_z = mad((a_u + a_v) * 0.5f, inv_l1, 0.5f);
}

float srgb_encode(float c) {
    return (0.0031308f < c) ? mad(exp2(0.41666666f * log2(c)), 1.055f, -0.055f) : (12.92f * c);
}

void voronoi_cell(float2 uv, out uint out_x, out uint out_y) {
    float2 fl = floor(uv);
    float2 fr = float2(frac_lt1(uv.x), frac_lt1(uv.y));
    float best_d2 = 1.0f;
    uint best_x = 0u, best_y = 0u;
    [loop]
    for (int dy = -1; dy <= 1; ++dy) {
        uint cy = uint(float(dy) + fl.y);
        uint hy = (12616645u * (cy & 0xffffffu)) + 1013904223u;
        uint hy_m = 12616645u * (hy & 0xffffffu);
        float off_y = float(dy) - fr.y;
        [loop]
        for (int dx = -1; dx <= 1; ++dx) {
            uint cx = uint(float(dx) + fl.x);
            uint hx = (12616645u * (cx & 0xffffffu)) + 1013904223u;
            uint seed = hy_m + hx;
            uint p1 = (12616645u * (seed & 0xffffffu)) + hy;
            uint x1 = (p1 >> 12u) ^ p1;
            uint p2 = (12616645u * (x1 & 0xffffffu)) + ((seed >> 12u) ^ seed);
            uint p3 = (12616645u * (p2 & 0xffffffu)) + x1;
            float off_x = float(dx) - fr.x;
            float rx = mad(5.9604645e-08f, float((16777215u & p2) ^ (p2 >> 12u)), off_x);
            float ry = mad(5.9604645e-08f, float((16777215u & p3) ^ (p3 >> 12u)), off_y);
            float d2 = mad(rx, rx, ry * ry);
            if (d2 <= best_d2) {
                best_d2 = d2;
                best_x = cx;
                best_y = cy;
            }
        }
    }
    out_x = best_x;
    out_y = best_y;
}

void rain_ripple(float2 uv, float thresh, float density2, uint2 k_1660, out float out_a, out float out_nz, out float out_nx, out float out_ny) {
    uint cx, cy;
    voronoi_cell(uv, cx, cy);
    uint h0 = (12616645u * (cy & 0xffffffu)) + 1013904223u;
    uint h1 = ((h0 & 0xffffffu) * 4910730u) + ((12616645u * (cx & 0xffffffu)) + 1013904223u);
    uint h2 = h1 & 0xffffffu;
    uint h3 = (h2 * 4910730u) + h0;
    uint h4 = (h2 * (h3 & 0xffffffu)) + 3125472906u;
    uint h5 = (h3 >> 12u) ^ h3;
    uint h6 = (h4 >> 12u) ^ h4;
    uint h7 = h6 & 0xffffffu;
    uint h8 = ((h5 & 0xffffffu) * h7) + ((h1 >> 12u) ^ h1);
    uint h9 = h8 & 0xffffffu;
    uint h10 = (h9 * h7) + h5;
    if ((5.9604645e-08f * float(16777215u & h8)) < thresh) {
        float p0 = asfloat(k_1660.x);
        float r_u = 5.9604645e-08f * float(16777215u & h10);
        float r_w = mad(p0, saturate(asfloat(k_1660.y) * density2), 1.0f - p0);
        float ang_i = float(16777215u & ((h9 * (h10 & 0xffffffu)) + h6));
        float z_raw = mad(-r_u, r_w, 1.0f);
        float d2_sq = density2 * density2;
        float denom = mad(r_u * r_w, -1.0f + sqrt(mad(density2, density2, -min(0.0037408713f, d2_sq * 0.5f))), 1.0f);
        float inv_d = 1.0f / denom;
        float ang_t = mad(5.9604645e-08f, ang_i, -trunc(5.9604645e-08f * ang_i));
        float turns = (ang_t == 0.0f) ? ang_t : (ang_t - round(ang_t));
        float rad = turns * 6.2831855f;
        float sin_p = sqrt(saturate(mad(-z_raw, inv_d, 1.0f)));
        out_a = 1.0f;
        out_nz = sqrt(saturate(z_raw * inv_d));
        out_nx = cos_exact(rad, turns) * sin_p;
        out_ny = sin_exact(rad, turns) * sin_p;
    } else {
        out_a = 0.0f;
        out_nz = 1.0f;
        out_nx = 0.0f;
        out_ny = 0.0f;
    }
}

struct DecalLayerState {
    float c0, c1, c2, c3;
    float ov_g, ov_b, ov_r;
    float ox, oy, oz, ow;
    float eb, er, eg;
    float ns, w_s64, w_gate;
};

void eval_decal_layer(
    RawView rv_5c0, uint layer_word, bool is_layer2,
    SamplerState s71, SamplerState s64,
    float4 tc0, float2 tc2, float2 tc1,
    inout DecalLayerState s
) {
    if (layer_word == 0u) return;
    uint base = layer_word * 64u;
    uint4 hdr = raw_load4_s(rv_5c0, base);
    float2 uv = eval_decal_uv(hdr, tc0, tc2, tc1);
    if (!(0.0f < uv.x && uv.x < 1.0f && 0.0f < uv.y && uv.y < 1.0f)) return;

    uint3 texs_u = raw_load3_s(rv_5c0, base + 32u);
    uint u32 = texs_u.x;
    uint tex1 = texs_u.y;
    uint tex2 = texs_u.z;
    float cur_alpha = 0.0f;
    float w_s64 = s.w_s64;
    if (tex1 != 0u) {
        uint4 blk = raw_load4_s(rv_5c0, base + 16u);
        float4 t1 = heap_tex2d_nu(tex1 & 0x07ffffffu).Sample(s71, uv);
        float k48 = asfloat(raw_load1_s(rv_5c0, base + 48u));
        float d0, d1, d2, d3, e0, e1, e2, ea;
        if (abs(k48) > 0.0f) {
            float t1x = 0.003921569f * t1.x;
            float t1y = 0.003921569f * t1.y;
            float t1z = 0.003921569f * t1.z;
            float ky_a = 0.003921569f * float(blk.y >> 24u);
            float kz_a = 0.003921569f * float(blk.z >> 24u);
            float kw_a = 0.003921569f * float(blk.w >> 24u);
            float y0 = t1y * float(blk.z & 255u);
            float y1 = t1y * float((blk.z >> 8u) & 255u);
            float y2 = t1y * float((blk.z >> 16u) & 255u);
            float x0 = (t1x * float(blk.y & 255u)) * ky_a;
            float x1 = (t1x * float((blk.y >> 8u) & 255u)) * ky_a;
            float x2 = (t1x * float((blk.y >> 16u) & 255u)) * ky_a;
            float z0 = t1z * float(blk.w & 255u);
            float z1 = t1z * float((blk.w >> 8u) & 255u);
            float z2 = t1z * float((blk.w >> 16u) & 255u);
            float m0 = 0.003921569f * float(u32 & 255u);
            float m1 = 0.003921569f * float((u32 >> 8u) & 255u);
            float m2 = 0.003921569f * float((u32 >> 16u) & 255u);
            float ky_x = ky_a * t1.x;
            float bx = mad(float((blk.x >> 16u) & 255u), kw_a * t1.z, mad(float((blk.x >> 8u) & 255u), kz_a * t1.y, float(blk.x & 255u) * ky_x));
            float sc = s.oz * s.ns;
            float scw = sc * t1.w;
            d0 = scw * mad(m2, z1 * kw_a, mad(m1, y1 * kz_a, m0 * x1));
            d1 = scw * mad(m2, z0 * kw_a, mad(m1, y0 * kz_a, m0 * x0));
            d2 = (0.003921569f * sc) * (t1.w * bx);
            d3 = scw * mad(m2, z2 * kw_a, mad(m1, y2 * kz_a, m0 * x2));
            e0 = saturate(mad(z0, kw_a, mad(y0, kz_a, x0)) * t1.w);
            e1 = saturate(mad(z1, kw_a, mad(y1, kz_a, x1)) * t1.w);
            e2 = saturate(mad(z2, kw_a, mad(y2, kz_a, x2)) * t1.w);
            ea = saturate(mad(kw_a, t1.z, mad(kz_a, t1.y, ky_x)) * t1.w);
        } else {
            uint k16 = blk.x;
            float wx = t1.x * t1.w, wy = t1.y * t1.w, wz = t1.z * t1.w;
            float m0 = 0.003921569f * float(u32 & 255u);
            d0 = m0 * wy;
            d1 = m0 * wx;
            d2 = (0.003921569f * t1.w) * float(k16 & 255u);
            d3 = m0 * wz;
            e0 = wx; e1 = wy; e2 = wz; ea = t1.w;
        }
        s.c0 += d0; s.c1 += d1; s.c2 += d2; s.c3 += d3;
        cur_alpha = ea;
        float one_m_a = 1.0f - ea;
        uint flag = (hdr.x >> 8u) & 255u;
        if (flag > 1u) { s.oy *= one_m_a; s.ow *= one_m_a; }
        float rem = ((1.0f - s.oy) - s.ow) * s.w_gate;
        w_s64 = rem;
        s.w_s64 = rem;
        s.w_gate = (flag != 0u) ? one_m_a : 1.0f;
        if (flag > 2u) s.ox *= one_m_a;
        s.oz = (flag == 0u) ? rem : (rem * one_m_a);
        s.eb = mad(ea * e2, rem, s.eb);
        s.er = mad(ea * e0, rem, s.er);
        s.eg = mad(ea * e1, rem, s.eg);
        float ns_base = is_layer2 ? (one_m_a * s.ns) : 1.0f;
        s.ns = (flag == 0u) ? (ns_base * one_m_a) : ns_base;
    }
    if (tex2 != 0u) {
        float4 t2 = heap_tex2d_nu(tex2 & 0x07ffffffu).Sample(s64, uv);
        float w = ((tex1 != 0u) ? cur_alpha : t2.w) * w_s64;
        s.ov_g = mad(w, t2.y, s.ov_g);
        s.ov_b = mad(w, t2.z - s.ov_b, s.ov_b);
        s.ov_r = mad(w, t2.x, s.ov_r);
    }
}

struct PSInput {
    noperspective   float4 pos      : SV_Position;
    linear          float4 col0     : COLOR0;
    linear          float4 col1     : COLOR1;
    nointerpolation uint   col3     : COLOR3;
    nointerpolation uint   tc20     : TEXCOORD20;
    nointerpolation uint   is_front : SV_IsFrontFace;
    linear          float4 tc0      : TEXCOORD0;
    linear          float2 tc1      : TEXCOORD1;
    linear          float2 tc2      : TEXCOORD2;
    linear          float3 tc3      : TEXCOORD3;
    linear          float3 tc4      : TEXCOORD4;
    linear          float3 tc13     : TEXCOORD13;
    linear          float4 tc5      : TEXCOORD5;
    linear          float4 tc6      : TEXCOORD6;
    linear          float3 tc10     : TEXCOORD10;
    linear          float4 tc19     : TEXCOORD19;
};

struct PSOutput {
    float4 target0 : SV_Target0;
    float4 target1 : SV_Target1;
    float4 target2 : SV_Target2;
    float4 target3 : SV_Target3;
    float2 target4 : SV_Target4;
    float4 target5 : SV_Target5;
};

PSOutput main(PSInput stage_input) {
    PSOutput stage_output = (PSOutput)0;
    uint tbl_A = ud[2].x;
    uint tbl_B = ud[2].y;
    uint tbl_C = ud[2].z;
    uint mat_off = ud[3].z;
    SamplerState s64 = SamplerDescriptorHeap[64];
    SamplerState s67 = SamplerDescriptorHeap[67];
    SamplerState s71 = SamplerDescriptorHeap[71];
    SamplerState s75 = SamplerDescriptorHeap[75];

    float4 tc0 = stage_input.tc0;
    float2 tc1 = stage_input.tc1;
    float2 tc2 = stage_input.tc2;
    uint v_44 = stage_input.col3;
    uint v_331 = 255u & v_44;
    uint v_333 = (v_44 >> 8u) & 255u;

    uint v_102 = raw_load1_s(make_raw(table_entry(tbl_B, 0x40u)), 20u);
    uint v_176 = cbv_load4(make_cbv(table_entry(tbl_B, 0x140u)), 0u).x;

    RawView rv_A_ac0 = make_raw(table_entry(tbl_A, 0xac0u));
    uint  v_139 = raw_load1_s(rv_A_ac0, mat_off);
    uint3 v_209 = raw_load3_s(rv_A_ac0, mat_off + 12u);
    uint3 v_146 = raw_load3_s(rv_A_ac0, mat_off + 32u);
    uint4 v_131 = raw_load4_s(rv_A_ac0, mat_off + 48u);
    uint  v_158 = raw_load1_s(rv_A_ac0, mat_off + 68u);
    uint4 v_300 = raw_load4_s(rv_A_ac0, mat_off + 72u);

    uint v_132 = v_131.x;
    uint v_151 = v_131.y;
    uint v_219 = v_131.w;
    uint v_147 = v_146.x;
    uint v_217 = v_146.y;
    uint v_149 = v_146.z;
    uint v_210 = v_209.x;
    uint v_212 = v_209.y;
    uint v_214 = v_209.z;
    uint v_301 = v_300.x;
    uint v_303 = v_300.y;
    uint v_305 = v_300.w;

    RawView rv_C_0 = make_cbv(table_entry(tbl_C, 0x0u));
    uint4 v_192 = cbv_load4(rv_C_0, 0u);
    uint  v_193 = WaveReadLaneFirst(v_192.z);
    float v_195_f = asfloat(WaveReadLaneFirst(v_192.w));
    uint  v_199 = cbv_load4(rv_C_0, 16u).y;
    uint4 v_1773 = cbv_load4(rv_C_0, 208u);
    float v_1774 = asfloat(WaveReadLaneFirst(v_1773.x));
    float v_1775 = asfloat(WaveReadLaneFirst(v_1773.y));
    float v_204 = asfloat(WaveReadLaneFirst(cbv_load4(rv_C_0, 240u).y));
    float v_7454 = asfloat(cbv_load4(rv_C_0, 336u).y);

    uint v_216 = v_102 * 48u;
    RawView rv_A_b20 = make_raw(table_entry(tbl_A, 0xb20u));
    uint v_259 = raw_load1_s(rv_A_b20, v_216 + 36u) >> 16u;
    uint v_685 = raw_load1_s(rv_A_b20, v_216 | 12u) >> 16u;

    bool v_260 = (v_199 == 1065353216u);
    float2 uv_main = v_260 ? tc0.xy : tc0.zw;

    float4 v_283 = heap_tex2d(v_132 & 0x07ffffffu).Sample(s75, uv_main);
    float  v_375 = heap_tex2d(v_151 & 0x07ffffffu).Sample(s67, uv_main).w;
    float4 v_379 = heap_tex2d(v_139 & 0x07ffffffu).Sample(s75, uv_main);
    float4 v_388 = heap_tex2d(v_158 & 0x07ffffffu).Sample(s67, uv_main);

    float v_367 = v_195_f * mad(saturate(-0.0019607844f + v_283.x), 2.0f, -1.0f);
    float v_397 = v_195_f * mad(saturate(-0.0019607844f + v_283.y), 2.0f, -1.0f);
    float v_380 = v_379.x, v_382 = v_379.y, v_384 = v_379.z;
    float v_389 = v_388.x, v_390 = v_388.y, v_391 = v_388.z, v_393 = v_388.w;

    bool need_5c0 = ((v_176 & 8192u) == 0u)
                 || (((v_176 & 65556u) != 65556u) && ((v_176 & 131072u) == 0u))
                 || ((v_176 & 16384u) == 0u)
                 || ((v_176 & 4096u) == 0u);
    uint3 b60_row = uint3(0u, 0u, 0u);
    RawView rv_A_5c0;
    rv_A_5c0.buf = ResourceDescriptorHeap[0];
    rv_A_5c0.base = 0u;
    if (need_5c0) {
        b60_row = raw_load3_s(make_raw(table_entry(tbl_B, 0x60u)), v_333 * 16u);
        rv_A_5c0 = make_raw(table_entry(tbl_A, 0x5c0u));
    }

    float v_666 = 0.0f, v_667 = 0.0f;
    if ((v_176 & 8192u) == 0u) {
        bool hit1;
        float2 t1 = sample_decal_xy(rv_A_5c0, b60_row.z >> 16u, s64, tc0, tc2, tc1, hit1);
        float v_542 = hit1 ? mad(t1.x, 2.0f, -1.0f) : 0.0f;
        float v_543 = hit1 ? mad(t1.y, 2.0f, -1.0f) : 0.0f;
        bool hit2;
        float2 t2 = sample_decal_xy(rv_A_5c0, b60_row.x >> 16u, s64, tc0, tc2, tc1, hit2);
        v_666 = hit2 ? mad(2.0f, t2.x, -1.0f + v_542) : v_542;
        v_667 = hit2 ? mad(2.0f, t2.y, -1.0f + v_543) : v_543;
    }

    float v_670 = 1.0f - v_393;
    float v_673 = saturate((1.0f - v_204) - v_375);

    uint v_g1c0 = raw_load1_s(make_raw(table_entry(tbl_A, 0x1c0u)), (v_685 << 5u) | 24u);
    uint v_1768 = raw_load1_s(make_raw(table_entry(tbl_B, 0x100u)), 1024u);
    uint v_1731 = v_259 * 1580u;
    RawView rv_A_a00 = make_raw(table_entry(tbl_A, 0xa00u));
    float v_1749 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 956u));

    RawView rv_A_aa0 = make_raw(table_entry(tbl_A, 0xaa0u));
    uint v_1776 = v_1768 + v_331;
    uint v_1780 = v_1776 * 100u;
    uint4 g_aa0_48 = raw_load4_s(rv_A_aa0, v_1780 + 48u);
    bool is_aa0_bit3 = ((v_g1c0 & 131072u) != 0u) && ((g_aa0_48.x & 8u) != 0u);

    float v_1580 = 0.0f, v_1581 = 0.0f;
    if ((v_176 & 65556u) != 65556u) {
        float v_923 = v_1749 * asfloat(raw_load1_s(rv_A_a00, v_1731 + 484u));
        float4 v_936 = heap_tex2d(v_301 & 0x07ffffffu).Sample(s67, float2(v_923 * tc0.z, v_923 * tc0.w));

        bool v_942 = (v_176 & 65536u) == 0u;
        float v_1311 = 0.0f, v_1312 = 0.0f, v_1313 = 0.0f;
        if (v_942) {
            float v_976 = v_1749 * asfloat(raw_load1_s(rv_A_a00, v_1731 + 488u));
            float3 v_989 = heap_tex2d(v_217 & 0x07ffffffu).Sample(s67, float2(v_976 * tc1.x, v_976 * tc1.y)).xyz;
            float q_col1y = float((min16float)stage_input.col1.y);
            v_1311 = saturate((q_col1y - 0.5f) * 2.0f) * (-0.5f + v_989.z);
            v_1312 = saturate((0.5f - q_col1y) * 2.0f) * (-0.5f + v_989.x);
            v_1313 = saturate((-0.75f + q_col1y) * 4.0f) * (-0.5f + v_989.y);
        }

        float q_col1z = float((min16float)stage_input.col1.z);
        float v_1367 = 0.0f, v_1368 = 0.0f;
        if ((v_176 & 4u) != 0u) {
            float3 v_1008 = heap_tex2d(v_214 & 0x07ffffffu).Sample(s67, tc2).xyz;
            uint2 v_1331 = raw_load2_s(rv_A_a00, v_1731 + 736u);
            uint c0 = v_1331.x;
            uint c1 = v_1331.y;
            v_1368 = (-0.5f + ((c0 == 2u) ? v_1008.z : ((c0 == 1u) ? v_1008.y : v_1008.x))) * saturate((q_col1z - 0.5f) * 2.0f);
            v_1367 = (-0.5f + ((c1 == 2u) ? v_1008.z : ((c1 == 1u) ? v_1008.y : v_1008.x))) * saturate((0.5f - q_col1z) * 2.0f);
        }

        uint3 v_1036 = raw_load3_s(rv_A_a00, v_1731 + 528u);
        uint2 v_1045 = raw_load2_s(rv_A_a00, v_1731 + 496u);
        uint4 v_1052 = raw_load4_s(rv_A_a00, v_1731 + 512u);
        uint4 v_1085 = raw_load4_s(rv_A_a00, v_1731 + 828u);
        uint4 v_1095 = raw_load4_s(rv_A_a00, v_1731 + 844u);
        uint4 v_1168 = raw_load4_s(rv_A_a00, v_1731 + 392u);
        float v_1177 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 352u));

        float f_col1x = float((min16float)stage_input.col1.x);
        float v_1037 = asfloat(v_1036.x);
        float v_1046 = asfloat(v_1045.x);
        float v_1053 = asfloat(v_1052.x);
        float v_1055 = asfloat(v_1052.z);
        float v_1106 = saturate((f_col1x - v_1037) / (asfloat(v_1036.y) - v_1037));
        float v_1113 = saturate((f_col1x - v_1046) / (asfloat(v_1045.y) - v_1046));
        float v_1121 = saturate((f_col1x - v_1055) / (asfloat(v_1052.w) - v_1055));
        float v_1134 = saturate((f_col1x - v_1053) / (asfloat(v_1052.y) - v_1053));

        float v_1206 = asfloat(v_1085.x) * exp2(asfloat(v_1085.y) * log2((v_1106 * v_1106) * mad(v_1106, -2.0f, 3.0f))) * v_936.x;
        float v_1236 = max(asfloat(v_1168.x) * v_1206, v_1177 * (v_936.x * (is_aa0_bit3 ? 0.0f : 1.0f)));
        float v_1246 = asfloat(v_1095.x) * exp2(asfloat(v_1095.y) * log2((v_1134 * v_1134) * mad(v_1134, -2.0f, 3.0f))) * v_936.z;
        float v_1251 = asfloat(v_1095.z) * exp2(asfloat(v_1095.w) * log2((v_1113 * v_1113) * mad(-2.0f, v_1113, 3.0f))) * v_936.z;
        float v_1256 = asfloat(v_1085.z) * exp2(asfloat(v_1085.w) * log2((v_1121 * v_1121) * mad(v_1121, -2.0f, 3.0f))) * v_936.y;
        float v_1261 = asfloat(v_1168.z) * v_1246;
        float v_1267 = asfloat(v_1168.w) * v_1251;
        float v_1273 = asfloat(v_1168.y) * v_1256;

        float v_1386 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 552u));
        uint2 v_1393 = raw_load2_s(rv_A_a00, v_1731 + 440u);
        uint4 v_1401 = raw_load4_s(rv_A_a00, v_1731 + 412u);

        float v_1436 = max(v_1236, asfloat(v_1393.y) * saturate(mad(1.0f - v_382, q_col1z, -v_1386) / (1.0f - v_1386)));
        float v_1450 = mad(asfloat(v_1393.x), v_1367, mad(asfloat(v_1401.x), v_1368, max(v_1436, max(v_1273, v_1261))));
        float v_1457 = saturate(mad(asfloat(v_1401.w), v_1311, mad(asfloat(v_1401.z), v_1313, mad(asfloat(v_1401.y), v_1312, v_1450))));

        float v_1534 = v_1457;
        uint v_787 = 65535u & b60_row.y;
        if (((v_176 & 131072u) == 0u) && (v_787 != 0u)) {
            uint v_788 = v_787 * 64u;
            uint v_1478 = raw_load1_s(rv_A_5c0, v_788 + 36u);
            if (v_1478 != 0u) {
                uint4 hdr = raw_load4_s(rv_A_5c0, v_788);
                float2 uv = eval_decal_uv(hdr, tc0, tc2, tc1);
                float v_1526 = heap_tex2d_nu(v_1478 & 0x07ffffffu).Sample(s64, uv).x;
                v_1534 = saturate(mad(v_1526, 2.0f, -1.0f + v_1457));
            }
        }

        float v_1543 = max(v_1534, v_1267);
        uint2 v_1558 = raw_load2_s(rv_A_a00, v_1731 + 700u);
        float v_1559 = asfloat(v_1558.x);
        float v_1039 = asfloat(v_1036.z);
        v_1580 = v_1039 * v_1267;
        v_1581 = v_1039 * mad(asfloat(v_1558.y) - v_1559, v_1543, v_1559);
    }

    float v_1726 = v_666, v_1727 = v_667, v_1729 = 0.0f, v_1730 = 0.0f;
    if ((v_176 & 16384u) == 0u) {
        uint slot_y = b60_row.y >> 16u;
        if (slot_y != 0u) {
            uint base_y = slot_y * 64u;
            uint tex_y = raw_load1_s(rv_A_5c0, base_y + 36u);
            if (tex_y != 0u) {
                uint4 hdr_y = raw_load4_s(rv_A_5c0, base_y);
                float2 uv_y = eval_decal_uv(hdr_y, tc0, tc2, tc1);
                float3 t_y = heap_tex2d_nu(tex_y & 0x07ffffffu).Sample(s64, uv_y).xyz;
                float v_1700 = saturate((t_y.z - 0.5f) * 2.0f);
                bool v_1707 = (0.9f > v_1700) && (0.1f < v_1700);
                v_1726 = v_1707 ? mad(2.0f, t_y.x, -1.0f + v_666) : v_666;
                v_1727 = v_1707 ? mad(2.0f, t_y.y, -1.0f + v_667) : v_667;
                v_1729 = saturate(t_y.z + t_y.z);
                v_1730 = v_1700;
            }
        }
    }

    bool v_1751 = (v_176 & 512u) != 0u;
    bool v_1752 = !v_1751;
    bool v_2633 = (v_176 & 256u) == 0u;
    bool v_1779 = (v_1775 < 0.0f) || (v_1775 > 0.0f);
    float v_1808 = v_1779 ? v_367 : 0.0f;
    float v_1809 = v_1779 ? v_397 : 0.0f;

    float v_2617 = v_1726, v_2618 = v_1727, v_2619 = v_1808, v_2620 = v_1809;
    float v_2621 = 0.0f, v_2622 = 0.0f, v_2629 = v_1730, v_2630 = 0.0f;

    float2 uv_1853 = float2(0.0f, 0.0f);
    float v_2918 = v_1729, v_2925 = 0.0f;

    if ((v_1752 || v_2633) && ((g_aa0_48.x & 1u) != 0u)) {
        min16float3 q_col0 = (min16float3)stage_input.col0.xyz;
        Texture2D<float4> tex_1 = heap_tex2d(v_149 & 0x07ffffffu);
        uint v_1806 = raw_load1_s(rv_A_aa0, v_1780 + 36u);
        float v_1813 = v_1749 * f16tof32(v_1806);
        uv_1853 = float2(
            mad(0.003921569f, float((v_1806 >> 16u) & 255u), v_1813 * tc0.z),
            mad(0.003921569f, float(v_1806 >> 24u), v_1813 * tc0.w)
        );

        if (v_1752 && (v_1581 < 1.0f)) {
            uint3 v_1902 = raw_load3_s(rv_A_aa0, v_1780 + 24u);
            uint2 v_1922 = raw_load2_s(rv_A_aa0, v_1780 + 64u);
            uint3 v_1932 = raw_load3_s(rv_A_aa0, v_1780 + 80u);
            float3 v_1939 = tex_1.Sample(s67, uv_1853).xyz;
            float v_1958 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 544u));

            float3 m1 = float3(float(v_1902.x & 255u), float((v_1902.x >> 8u) & 255u), float((v_1902.x >> 16u) & 255u));
            float3 a1 = float3(float(v_1902.y & 255u), float((v_1902.y >> 8u) & 255u), float((v_1902.y >> 16u) & 255u));
            float d_r = float(v_1902.z & 255u), d_g = float((v_1902.z >> 8u) & 255u), d_b = float((v_1902.z >> 16u) & 255u);
            float3 p1 = 100.0f / max(0.001f, 0.0015378703f * float3(d_r * d_r, d_g * d_g, d_b * d_b));
            float3 col_s = 0.003921569f * float3(q_col0);

            float v_2134 = saturate(exp2(log2(saturate(col_s.x * mad(m1.x, v_1939.x, a1.x))) * p1.x));
            float v_2124 = saturate(exp2(log2(saturate(col_s.y * mad(m1.y, v_1939.y, a1.y))) * p1.y));
            float v_2146 = saturate(exp2(log2(saturate(col_s.z * mad(m1.z, v_1939.z, a1.z))) * p1.z));
            float v_2199 = saturate((v_2124 + v_2134) + v_2146);

            float v_2187 = f16tof32(g_aa0_48.y);
            float v_2175 = (254.99998f / float((v_1922.x >> 8u) & 255u)) * mad(-0.003921569f, float(v_1922.x & 255u), v_2134);
            float v_2182 = (254.99998f / float((v_1922.y >> 8u) & 255u)) * mad(-0.003921569f, float(v_1922.y & 255u), v_2124);
            float v_2195 = mad(-0.003921569f, float((v_1922.y >> 16u) & 255u), v_2146) * (254.99998f / float(v_1922.y >> 24u));
            float v_2213 = mad(v_2187, v_384, -0.003921569f * float((v_1922.x >> 16u) & 255u)) * (254.99998f / float(v_1922.x >> 24u));
            float v_2239 = saturate(saturate(v_2213) + saturate((saturate(v_2182) + saturate(v_2175)) + saturate(v_2195)));

            float v_2224 = (254.99998f / float((v_1932.x >> 8u) & 255u)) * mad(-0.003921569f, float(v_1932.x & 255u), v_2134);
            float v_2232 = (254.99998f / float((v_1932.y >> 8u) & 255u)) * mad(-0.003921569f, float(v_1932.y & 255u), v_2124);
            float v_2248 = mad(-0.003921569f, float((v_1932.y >> 16u) & 255u), v_2146) * (254.99998f / float(v_1932.y >> 24u));
            float v_2273 = mad(v_2187, v_384, -0.003921569f * float((v_1932.x >> 16u) & 255u)) * (254.99998f / float(v_1932.x >> 24u));
            float v_2277 = saturate(v_2232 * (254.99998f / float((v_1932.z >> 8u) & 255u))) + saturate(v_2224 * (254.99998f / float(v_1932.z & 255u)));
            float v_2298 = saturate(v_2277 + saturate(v_2248 * (254.99998f / float((v_1932.z >> 16u) & 255u))));
            float v_2306 = max(v_2298, saturate(v_2273 * (254.99998f / float(v_1932.z >> 24u))));

            float v_2288 = v_1958 * max(v_1730, v_2239);
            float v_2312 = saturate(v_2288);
            v_2622 = v_2306;
            v_2629 = v_2288;
            v_2630 = v_2312;

            if (asuint(v_2199) != 0u) {
                uint v_2389 = raw_load1_s(rv_A_aa0, v_1780 + 40u);
                float v_2432 = float((v_2389 >> 16u) & 255u);
                float v_2489 = 254.99998f / (float(v_2389 >> 24u) - v_2432);
                float v_2498 = saturate(mad(-0.003921569f, v_2432, v_2199) * v_2489);
                float v_2531 = f16tof32(v_2389);

                if ((131072u & g_aa0_48.x) == 0u) {
                    float v_2345 = max(abs(QuadReadLaneAt(uv_1853.x, 1u) - QuadReadLaneAt(uv_1853.x, 0u)),
                                       abs(QuadReadLaneAt(uv_1853.x, 2u) - QuadReadLaneAt(uv_1853.x, 0u)));
                    float v_2359 = max(abs(QuadReadLaneAt(uv_1853.y, 1u) - QuadReadLaneAt(uv_1853.y, 0u)),
                                       abs(QuadReadLaneAt(uv_1853.y, 2u) - QuadReadLaneAt(uv_1853.y, 0u)));
                    float v_2361 = sqrt(mad(v_2359, v_2359, v_2345 * v_2345));
                    float3 v_2363 = tex_1.Sample(s67, float2(v_2361 + uv_1853.x, uv_1853.y)).xyz;
                    float3 v_2369 = tex_1.Sample(s67, float2(uv_1853.x, v_2361 + uv_1853.y)).xyz;
                    float v_2391 = 1.0f / (0.0001f + v_2361);
                    float v_2486 = eval_tex1_luma(v_2363, col_s, m1, a1, p1);
                    float v_2492 = eval_tex1_luma(v_2369, col_s, m1, a1, p1);
                    float v_2525 = (0.010000001f * v_2391) * (saturate(mad(-0.003921569f, v_2432, v_2492) * v_2489) - v_2498);
                    float v_2530 = (10.0f * (saturate(mad(-0.003921569f, v_2432, v_2486) * v_2489) - v_2498)) * (0.001f * v_2391);
                    v_2617 = mad(v_2530, v_2531, v_1726);
                    v_2618 = mad(v_2525, v_2531, v_1727);
                    v_2619 = mad(v_2530, v_2531, v_1808);
                    v_2620 = mad(v_2525, v_2531, v_1809);
                } else {
                    v_2621 = mad(v_2498, -v_2531, 0.0f);
                }
            }
        }

        if (v_2633 && (v_2630 < 1.0f)) {
            uint3 v_2678 = raw_load3_s(rv_A_aa0, v_1780 + 8u);
            uint v_2696 = raw_load1_s(rv_A_aa0, v_1780 + 72u);
            float v_2719 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 548u));
            bool v_2734 = (g_aa0_48.x & 2u) != 0u;
            float3 samp;
            if (v_2734) {
                samp = tex_1.Sample(s67, uv_1853).xyz;
            } else {
                uint v_1797 = raw_load1_s(rv_A_aa0, v_1780 + 20u);
                float v_1811 = v_1749 * f16tof32(v_1797);
                float2 uv_1844 = float2(
                    mad(0.003921569f, float((v_1797 >> 16u) & 255u), v_1811 * tc0.z),
                    mad(0.003921569f, float(v_1797 >> 24u), v_1811 * tc0.w)
                );
                samp = heap_tex2d(v_303 & 0x07ffffffu).Sample(s67, uv_1844).xyz;
            }

            float f_q70 = float(q_col0.y), f_q71 = float(q_col0.z);
            float v_2662 = f_q71 + f_q70;
            float v_2687 = 0.003921569f * v_2662;
            float v_2689 = 0.003921569f * f_q71;
            float v_2700 = 0.003921569f * f_q70;
            float v_2703 = 1.0f - v_2629;

            float v_2740 = float(v_2678.z & 255u);
            float v_2743 = float((v_2678.z >> 8u) & 255u);
            float v_2746 = float((v_2678.z >> 16u) & 255u);
            float v_2793 = 0.003921569f * mad(float(v_2678.x & 255u), samp.x, float(v_2678.y & 255u));
            float v_2813 = saturate(v_2793 * saturate(mad(-v_2687, float((v_2696 >> 16u) & 255u), float(q_col0.x))));
            float v_2815 = mad(float((v_2678.x >> 8u) & 255u), samp.y, float((v_2678.y >> 8u) & 255u));
            float v_2817 = mad(float((v_2678.x >> 16u) & 255u), samp.z, float((v_2678.y >> 16u) & 255u));
            float v_2854 = log2(saturate(v_2700 * v_2815)) * (100.0f / max(0.001f, 0.0015378703f * (v_2743 * v_2743)));
            float v_2856 = saturate(exp2(log2(v_2813) * (100.0f / max(0.001f, 0.0015378703f * (v_2740 * v_2740)))));
            float v_2861 = log2(saturate(v_2689 * v_2817)) * (100.0f / max(0.001f, 0.0015378703f * (v_2746 * v_2746)));
            float v_2880 = max(v_1729, saturate((saturate(exp2(v_2854)) + v_2856) + saturate(exp2(v_2861))));
            float v_2893 = mad(-0.003921569f, float(v_2696 & 255u), v_2880) * (254.99998f / float((v_2696 >> 8u) & 255u));
            v_2918 = v_2880;
            v_2925 = v_2719 * (saturate(v_2893) * v_2703);
        }
    }

    float v_2932 = (1.0f - v_2629) - v_2925;
    DecalLayerState ds;
    ds.c0 = 0.0f; ds.c1 = 0.0f; ds.c2 = 0.0f; ds.c3 = 0.0f;
    ds.ov_g = 0.0f; ds.ov_b = v_391; ds.ov_r = 0.0f;
    ds.ox = v_1581; ds.oy = v_2629; ds.oz = v_2932; ds.ow = v_2925;
    ds.eb = 0.0f; ds.er = 0.0f; ds.eg = 0.0f;
    ds.ns = 1.0f; ds.w_s64 = v_2932; ds.w_gate = 1.0f;
    if (((v_176 & 4096u) == 0u) && (((65535u & b60_row.z) != 0u) || ((65535u & b60_row.x) != 0u))) {
        [loop]
        for (uint di = 0u; di < 2u; ++di) {
            eval_decal_layer(rv_A_5c0, 65535u & ((di == 0u) ? b60_row.z : b60_row.x), di != 0u, s71, s64, tc0, tc2, tc1, ds);
        }
    }

    RawView rv_A_540 = make_raw(table_entry(tbl_A, 0x540u));
    uint v_4629 = (v_1776 << 1u) + v_1776;
    uint base540 = v_4629 * 76u;

    bool do_tex2_a = (0.0f < ds.oy) && v_1752;
    bool do_tex2_b = (0.0f < ds.ow) && v_2633;
    bool do_tex2_c = (0.0f < ds.oz);

    float v_4613 = ds.ov_g, v_4614 = ds.ov_r, v_4616 = 0.0f;
    float v_4619 = ds.eb, v_4620 = ds.er, v_4621 = ds.eg, v_4622 = 0.0f;
    float v_4751 = v_4613, v_4752 = v_4614, v_4754 = v_4616;
    float v_4755 = v_4619, v_4756 = v_4620, v_4757 = v_4621;

    float v_6660 = ds.c0, v_6661 = ds.c1, v_6662 = ds.c2, v_6663 = ds.c3;
    float v_6664 = v_4751, v_6665 = v_4752, v_6666 = 0.0f, v_6667 = 0.0f;
    float v_6668 = 0.0f, v_6670 = 0.0f, v_6671 = 0.0f, v_6672 = 0.0f, v_6673 = 0.0f;
    uint  v_6669 = 0u, v_6674 = 0u, v_6685 = 0u;
    float v_6675 = v_4754;
    float v_6676 = 0.0f, v_6677 = 0.0f, v_6678 = 0.0f, v_6679 = 0.0f, v_6680 = 0.0f;
    float v_6681 = 1.0f, v_6682 = 1.0f, v_6683 = 1.0f;
    float v_6684 = asfloat(v_193);
    float v_6686 = v_4755, v_6687 = v_4756, v_6688 = v_4757;
    float v_6689 = 0.0f, v_6690 = 0.0f, v_6691 = 0.0f, v_6692 = v_4622;
    uint  v_6693 = 0u;

    if (do_tex2_a || do_tex2_b || do_tex2_c) {
        Texture2DArray<float4> tex_2 = heap_tex2darr(v_147 & 0x07ffffffu);

        if (do_tex2_a) {
            uint3 v_540_r2 = raw_load3_s(rv_A_540, (base540 + 152u) + 16u);
            uint v_4529 = v_540_r2.x, v_4513 = v_540_r2.y, v_4521 = v_540_r2.z;
            float v_4539 = float(v_4529 & 255u), v_4542 = float((v_4529 >> 8u) & 255u), v_4546 = float((v_4529 >> 16u) & 255u);
            float v_4554 = float(v_4521 & 255u), v_4560 = float((v_4521 >> 16u) & 255u);
            float3 v_4573 = tex_2.SampleLevel(s64, float3(saturate(v_380), 0.00390625f * (0.5f + float(v_4513 & 255u)), float((v_4513 >> 8u) & 255u)), 0.0f).xyz;
            float v_4466 = 0.003921569f * ds.oy;
            v_4613 = mad(v_4466, mad(float(v_4521 >> 24u) - v_4560, v_390, v_4560), ds.ov_g);
            v_4614 = mad(v_4466, mad(float((v_4521 >> 8u) & 255u) - v_4554, v_389, v_4554), ds.ov_r);
            v_4616 = (-0.039215688f * ds.oy) * float(g_aa0_48.z >> 24u);
            v_4619 = mad(mad(mad(-0.003921569f, v_4546, v_4573.z), v_2622, 0.003921569f * v_4546), ds.oy, ds.eb);
            v_4620 = mad(mad(mad(-0.003921569f, v_4539, v_4573.x), v_2622, 0.003921569f * v_4539), ds.oy, ds.er);
            v_4621 = mad(mad(mad(-0.003921569f, v_4542, v_4573.y), v_2622, 0.003921569f * v_4542), ds.oy, ds.eg);
            v_4622 = ds.oy * v_2622;
            v_4751 = v_4613; v_4752 = v_4614; v_4754 = v_4616;
            v_4755 = v_4619; v_4756 = v_4620; v_4757 = v_4621;
        }

        if (do_tex2_b) {
            uint v_4654 = raw_load1_s(rv_A_aa0, v_1780 + 76u);
            uint2 v_4680 = raw_load2_s(rv_A_540, (base540 + 76u) + 20u);
            uint v_4681 = v_4680.x, v_4683 = v_4680.y;
            float v_4707 = float(v_4683 & 255u), v_4725 = float((v_4683 >> 16u) & 255u);
            float v_4718 = mad(-0.003921569f, float(v_4654 & 255u), v_2918) * (254.99998f / float((v_4654 >> 8u) & 255u));
            float3 v_4726 = tex_2.SampleLevel(s64, float3(saturate(v_4718), 0.00390625f * (0.5f + float(v_4681 & 255u)), float((v_4681 >> 8u) & 255u)), 0.0f).xyz;
            float v_4659 = 0.003921569f * ds.ow;
            v_4751 = mad(v_4659, mad(float(v_4683 >> 24u) - v_4725, v_390, v_4725), v_4613);
            v_4752 = mad(v_4659, mad(float((v_4683 >> 8u) & 255u) - v_4707, v_389, v_4707), v_4614);
            v_4754 = mad(-0.039215688f * ds.ow, float(g_aa0_48.z >> 24u), v_4616);
            v_4755 = mad(v_4726.z, ds.ow, v_4619);
            v_4756 = mad(v_4726.x, ds.ow, v_4620);
            v_4757 = mad(v_4726.y, ds.ow, v_4621);
        }

        v_6664 = v_4751; v_6665 = v_4752; v_6675 = v_4754;
        v_6686 = v_4755; v_6687 = v_4756; v_6688 = v_4757;
        v_6692 = v_4622;

        if (do_tex2_c) {
        uint v_4790 = g_aa0_48.x;
        float v_4852 = v_382;
        if ((1u == (1u & (v_4790 >> 27u)))) {
            uint4 v_a00_56 = raw_load4_s(rv_A_a00, v_1731 + 56u);
            float v_4826 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 72u));
            float3 tc10 = stage_input.tc10;
            v_4852 = mad(asfloat(v_a00_56.x),
                         mad(v_4826, tc10.z, mad(asfloat(v_a00_56.z), tc10.x, asfloat(v_a00_56.w) * tc10.y)),
                         asfloat(v_a00_56.y));
        }
        float v_4860 = saturate(v_4852);
        uint4 v_540_r0_12 = raw_load4_s(rv_A_540, base540 + 12u);
        uint4 v_540_r0_60 = raw_load4_s(rv_A_540, base540 + 60u);
        uint v_4879 = v_540_r0_12.z;
        uint v_4887 = v_540_r0_12.y;
        float v_4889 = -0.5f + v_4860;
        float v_4901 = float((v_4887 >> 8u) & 255u);
        float3 v_4902 = tex_2.SampleLevel(s64, float3(v_4860, 0.00390625f * (0.5f + float(v_4879 & 255u)), float((v_4879 >> 8u) & 255u)), 0.0f).xyz;

        float v_4908 = 1.0f - ds.ox;
        float v_4929 = 0.003921569f * v_4901;
        float v_4936 = ds.oz * v_4908;
        float v_4943 = 0.003921569f * float(v_4887 & 255u);
        float v_4954 = log2(v_4936);
        float v_4957 = 0.003921569f * float((v_4887 >> 16u) & 255u);
        float v_4964 = saturate(mad(v_4860, -2.0f, 1.0f));
        bool v_4974 = (1u & (v_4790 >> 28u)) != 0u;
        bool v_4976 = nz3(v_4957, v_4943, v_4929);
        float v_4978 = saturate(v_4889 + v_4889);
        float v_4983 = saturate(mad(abs(v_4889), -2.0f, 1.0f));
        float v_4984 = v_4976 ? 0.0f : 1.0f;
        float v_4986 = mad(v_4984, ds.oz, v_4622);

        float v_5012 = eval_wet_curve(
            asfloat(raw_load1_s(rv_A_a00, v_1731 + 100u)),
            asfloat(raw_load1_s(rv_A_a00, v_1731 + 128u)),
            rv_A_a00, v_1731 + 156u, v_4954);

        uint v_5029 = v_540_r0_60.w;
        float v_5038 = float(v_5029 >> 24u);
        float v_5044 = (0.003921569f * v_5012) * v_5038;
        bool v_5045 = (1u & (v_4790 >> 8u)) != 0u;
        float v_5048 = v_5045 ? mad(v_5044, v_4943, ds.c1) : ds.c1;
        float v_5051 = v_5045 ? mad(v_5044, v_4929, ds.c0) : ds.c0;
        float v_5054 = v_5045 ? mad(v_5044, v_4957, ds.c3) : ds.c3;
        bool v_5057 = (1u & (v_4790 >> 30u)) != 0u;
        float v_5059 = v_5057 ? mad(v_5044, v_380, v_5048) : v_5048;
        float v_5062 = v_5057 ? mad(v_5044, v_382, v_5051) : v_5051;
        float v_5065 = v_5057 ? mad(v_5044, v_384, v_5054) : v_5054;

        float v_5170 = v_5062, v_5171 = v_5059, v_5172 = v_5065;
        float v_5175 = v_4929, v_5176 = v_4943, v_5177 = v_4957;
        if ((805306368u & v_4790) != 0u) {
            uint v_5087 = raw_load1_s(rv_A_540, base540 + 4u);
            uint v_5098 = raw_load1_s(rv_A_540, (base540 + 76u) + 4u);
            uint v_5107 = raw_load1_s(rv_A_540, (base540 + 152u) + 4u);
            float v_5145 = 0.003921569f * mad(float(v_5107 & 255u), v_4978, mad(float(v_5098 & 255u), v_4983, float(v_5087 & 255u) * v_4964));
            float v_5150 = 0.003921569f * mad(float((v_5107 >> 8u) & 255u), v_4978, mad(float((v_5098 >> 8u) & 255u), v_4983, float((v_5087 >> 8u) & 255u) * v_4964));
            float v_5154 = 0.003921569f * mad(float((v_5107 >> 16u) & 255u), v_4978, mad(float((v_5098 >> 16u) & 255u), v_4983, float((v_5087 >> 16u) & 255u) * v_4964));
            if ((1u & (v_4790 >> 29u)) != 0u) {
                v_5170 = mad(v_5150, v_5044, v_5062);
                v_5171 = mad(v_5145, v_5044, v_5059);
                v_5172 = mad(v_5154, v_5044, v_5065);
            }
            if (v_4974) { v_5175 = v_5150; v_5176 = v_5145; v_5177 = v_5154; }
        }

        float v_5185 = mad(v_4902.x - v_5176, v_4984, v_5176);
        float v_5186 = mad(v_4902.y - v_5175, v_4984, v_5175);
        float v_5187 = mad(v_4902.z - v_5177, v_4984, v_5177);
        float v_5191 = mad(v_1774, v_380 - v_5185, v_5185);
        float v_5193 = mad(v_1774, v_382 - v_5186, v_5186);
        float v_5195 = mad(v_1774, v_384 - v_5187, v_5187);

        uint v_5197 = 16u & v_4790;
        bool v_5257 = (1024u & v_4790) == 0u;
        uint row0_32 = 0u;
        bool has_row0_32 = false;
        float v_5544 = 0.0f, v_5545 = 0.0f, v_5546 = 0.0f, v_5547 = 0.0f;
        if (v_5197 == 0u) {
            float v_5255 = eval_wet_curve(
                asfloat(raw_load1_s(rv_A_a00, v_1731 + 104u)),
                asfloat(raw_load1_s(rv_A_a00, v_1731 + 132u)),
                rv_A_a00, v_1731 + 160u, v_4954);
            float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f, m0 = 0.0f;
            if (!v_5257) {
                row0_32 = raw_load1_s(rv_A_540, base540 + 32u);
                has_row0_32 = true;
                unpack_rgb_nz(row0_32, b0, g0, r0, m0);
            }
            float v_5513 = r0, v_5514 = g0, v_5515 = b0, v_5516 = m0;
            if (v_4974) {
                uint v_5355 = raw_load1_s(rv_A_540, (base540 + 76u) + 32u);
                uint v_5364 = raw_load1_s(rv_A_540, (base540 + 152u) + 32u);
                float r1, g1, b1, m1_f, r2, g2, b2, m2_f;
                unpack_rgb_nz(v_5355, b1, g1, r1, m1_f);
                unpack_rgb_nz(v_5364, b2, g2, r2, m2_f);
                v_5513 = mad(r2, v_4978, mad(r1, v_4983, r0 * v_4964));
                v_5514 = mad(g2, v_4978, mad(g1, v_4983, g0 * v_4964));
                v_5515 = mad(b2, v_4978, mad(b1, v_4983, b0 * v_4964));
                v_5516 = mad(m2_f, v_4978, mad(m1_f, v_4983, m0 * v_4964));
            }
            v_5544 = v_5516 * v_5255;
            v_5545 = v_5513 * v_5255;
            v_5546 = v_5514 * v_5255;
            v_5547 = v_5515 * v_5255;
        }

        uint v_5565 = v_540_r0_60.y;
        uint v_5831 = v_540_r0_60.z;
        uint v_5904 = v_540_r0_12.w;
        uint v_5912 = v_540_r0_60.x;
        bool v_5928 = (16777216u & v_5912) == 0u;

        float v_5640 = float(v_5565 & 255u);
        float v_5641 = float((v_5565 >> 8u) & 255u);
        float v_5642 = float((v_5565 >> 16u) & 255u);
        float v_5775 = float(v_5565 >> 24u);
        float v_5881 = float((v_5831 >> 16u) & 255u);
        float v_5921 = 0.003921569f * float(v_5904 >> 24u);
        float v_5926 = 0.003921569f * float((v_5904 >> 16u) & 255u);
        float v_6118, v_6121, v_6218, v_6219;
        float v_6154 = 0.003921569f * float(v_5912 & 255u);
        float v_6158 = 0.003921569f * float((v_5912 >> 8u) & 255u);

        if (v_4974) {
            uint3 r1_60 = raw_load3_s(rv_A_540, (base540 + 76u) + 60u);
            uint3 r2_60 = raw_load3_s(rv_A_540, (base540 + 152u) + 60u);
            uint v_5602 = r1_60.y, v_5611 = r2_60.y;
            v_5640 = mad(float(v_5611 & 255u), v_4978, mad(float(v_5602 & 255u), v_4983, v_5640 * v_4964));
            v_5641 = mad(float((v_5611 >> 8u) & 255u), v_4978, mad(float((v_5602 >> 8u) & 255u), v_4983, v_5641 * v_4964));
            v_5642 = mad(float((v_5611 >> 16u) & 255u), v_4978, mad(float((v_5602 >> 16u) & 255u), v_4983, v_5642 * v_4964));
            v_5775 = mad(float(v_5611 >> 24u), v_4978, mad(float(v_5602 >> 24u), v_4983, v_5775 * v_4964));
            v_5881 = mad(float((r2_60.z >> 16u) & 255u), v_4978, mad(float((r1_60.z >> 16u) & 255u), v_4983, v_5881 * v_4964));

            uint v_5972 = raw_load1_s(rv_A_540, (base540 + 76u) + 24u);
            uint v_5980 = r1_60.x;
            uint v_6026 = raw_load1_s(rv_A_540, (base540 + 152u) + 24u);
            uint v_6033 = r2_60.x;

            float v_5944 = 0.003921569f * (v_5928 ? v_5926 : float((v_5912 >> 16u) & 255u));
            float v_5945 = v_5928 ? v_5921 : v_5944;
            float v_5954 = (v_5928 ? v_5926 : v_5944) * v_4964;
            float v_5990 = float((v_5972 >> 16u) & 255u);
            bool v_6004 = (1u & (v_5980 >> 24u)) != 0u;
            float v_6011 = 0.003921569f * (v_6004 ? float((v_5980 >> 16u) & 255u) : v_5990);
            bool v_6055 = (1u & (v_6033 >> 24u)) != 0u;
            float v_6062 = 0.003921569f * (v_6055 ? float((v_6033 >> 16u) & 255u) : asfloat(v_6033));
            float v_6067 = mad(v_6055 ? v_6062 : (0.003921569f * float((v_6026 >> 16u) & 255u)), v_4978, mad(v_6004 ? v_6011 : (0.003921569f * v_5990), v_4983, v_5954));
            float v_6068 = mad(v_6055 ? v_6062 : (0.003921569f * float(v_6026 >> 24u)), v_4978, mad(v_6004 ? v_6011 : (0.003921569f * float(v_5972 >> 24u)), v_4983, v_5945 * v_4964));
            float v_6069 = mad(float(v_6026 & 255u), v_4978, (float(v_5972 & 255u) * v_4983) + (float(v_5904 & 255u) * v_4964));
            float v_6070 = mad(float((v_6026 >> 8u) & 255u), v_4978, (float((v_5972 >> 8u) & 255u) * v_4983) + (float((v_5904 >> 8u) & 255u) * v_4964));
            v_6118 = mad(v_6068 - v_6067, v_390, v_6067);
            v_6121 = mad(0.003921569f * (v_6070 - v_6069), v_389, 0.003921569f * v_6069);
            v_6219 = mad(0.003921569f, mad(float(v_6033 & 255u), v_4978, float(v_5980 & 255u) * v_4983), v_6154 * v_4964);
            v_6218 = mad(0.003921569f, mad(float((v_6033 >> 8u) & 255u), v_4978, float((v_5980 >> 8u) & 255u) * v_4983), v_6158 * v_4964);
        } else {
            float v_6099 = 0.003921569f * (v_5928 ? v_5926 : float((v_5912 >> 16u) & 255u));
            float v_6105 = v_5928 ? v_5926 : v_6099;
            v_6118 = mad((v_5928 ? v_5921 : v_6099) - v_6105, v_390, v_6105);
            float v_5930 = float(v_5904 & 255u);
            v_6121 = 0.003921569f * mad(float((v_5904 >> 8u) & 255u) - v_5930, v_389, v_5930);
            v_6218 = v_6158;
            v_6219 = v_6154;
        }

        uint4 v_5662 = raw_load4_s(rv_A_a00, v_1731 + 108u);
        uint4 v_5675 = raw_load4_s(rv_A_a00, v_1731 + 136u);
        uint4 v_5688 = raw_load4_s(rv_A_a00, v_1731 + 164u);
        float v_5713 = eval_wet_val(asfloat(v_5662.x), asfloat(v_5675.x), v_5688.x, v_4954);
        float v_5815 = eval_wet_val(asfloat(v_5662.y), asfloat(v_5675.y), v_5688.y, v_4954);
        float v_6431 = eval_wet_val(asfloat(v_5662.z), asfloat(v_5675.z), v_5688.z, v_4954);
        float v_6570 = eval_wet_val(asfloat(v_5662.w), asfloat(v_5675.w), v_5688.w, log2(ds.oz));

        float v_5789 = (0.003921569f * v_5775) * v_5713;
        float v_5886 = mad(0.003921569f * v_5881, v_5815, ds.c2);

        uint v_6236 = v_540_r0_12.x;
        uint v_6254 = raw_load1_s(rv_A_540, (base540 + 76u) + 12u);
        uint v_6245 = raw_load1_s(rv_A_540, (base540 + 152u) + 12u);

        min16float3 q_tc3_c = (min16float3)stage_input.tc3.yxz;
        min16float3 q_tc4_c = (min16float3)stage_input.tc4.zyx;
        min16float q_invlen = rsqrt(dot(q_tc3_c, q_tc3_c));
        float v_6348 = max(0.0001f, abs(float(dot(q_tc3_c * q_invlen, q_tc4_c))));
        float v_6362 = max_zero(f16tof32(v_6254 >> 16u));
        float v_6375 = min(f16tof32(v_6245 >> 16u), ((0.0f < f16tof32(v_6245 & 65535u)) ? (1.0f / v_6348) : v_6348) * v_6362);
        float v_6387 = -1.442695f * max_zero(mad(abs(f16tof32(v_6245)), v_6375 - v_6362, v_6362));
        float v_6400 = mad(-1.0f + exp2(v_6387 * f16tof32(v_6236)), ds.oz, 1.0f);
        float v_6403 = mad(-1.0f + exp2(v_6387 * f16tof32(v_6236 >> 16u)), ds.oz, 1.0f);
        float v_6405 = mad(-1.0f + exp2(v_6387 * f16tof32(v_6254)), ds.oz, 1.0f);

        float v_6442 = (0.003921569f * v_6431) * float(v_5029 & 255u);
        float v_6530 = 0.0f, v_6531 = 0.0f, v_6532 = 0.0f, v_6533 = asfloat(v_193);
        uint  v_6534 = 0u;
        float v_6535 = v_5193, v_6536 = v_5191, v_6537 = v_5195;
        if (0.01f < v_6442) {
            uint v_6462 = has_row0_32 ? row0_32 : raw_load1_s(rv_A_540, base540 + 32u);
            float v_6464 = sqrt(v_5191), v_6472 = sqrt(v_5193), v_6476 = sqrt(v_5195);
            float v_6475 = 0.003921569f * float((v_5029 >> 8u) & 255u);
            float v_6509 = (v_5197 != 0u) ? 1.0f : 0.0f;
            v_6532 = mad(v_6509, mad(0.003921569f, float(v_6462 & 255u), -v_6464), v_6464) * v_6442;
            v_6531 = mad(v_6509, mad(0.003921569f, float((v_6462 >> 8u) & 255u), -v_6472), v_6472) * v_6442;
            v_6530 = mad(v_6509, mad(0.003921569f, float((v_6462 >> 16u) & 255u), -v_6476), v_6476) * v_6442;
            v_6533 = mad(0.007843138f, float((v_5029 >> 16u) & 255u), -1.0f);
            v_6534 = 8u;
            v_6535 = v_6475 * v_5193;
            v_6536 = v_6475 * v_5191;
            v_6537 = v_6475 * v_5195;
        }

        uint v_6596 = v_5831 >> 24u;
        float v_6606 = (0.011764707f * v_6570) * float((v_5831 >> 8u) & 255u);
        float v_6608 = mad(mad(0.011764707f, float(v_5831 & 255u), -1.0f), v_6570, 1.0f);
        bool wet_b13 = (1u & (v_4790 >> 13u)) != 0u;
        float v_6643 = ds.ns * ds.oz;

        v_6660 = v_5170;
        v_6661 = v_5171;
        v_6662 = v_5886;
        v_6663 = v_5172;
        v_6664 = mad(v_6118, ds.oz, v_4751);
        v_6665 = mad(ds.oz, v_6121, v_4752);
        v_6666 = (v_6596 != 0u) ? v_4936 : 0.0f;
        v_6667 = wet_b13 ? mad(0.003921569f * ds.oz, float(v_5565 >> 24u), v_5789) : v_5789;
        v_6668 = v_6530;
        v_6669 = (v_5912 >> 27u) & 1u;
        v_6670 = v_6531;
        v_6671 = 0.5f * (-1.0f + v_6608);
        v_6672 = v_6532;
        v_6673 = v_6606;
        v_6674 = v_6596;
        v_6675 = mad(v_6219, ds.oz, v_4754);
        v_6676 = v_5544;
        v_6677 = v_5545;
        v_6678 = v_5546;
        v_6679 = v_5547;
        v_6680 = v_6218 * ds.oz;
        v_6681 = v_6405;
        v_6682 = v_6403;
        v_6683 = v_6400;
        v_6684 = v_6533;
        v_6685 = v_6534;
        v_6686 = mad(v_6643, v_6537, v_4755);
        v_6687 = mad(v_6643, v_6536, v_4756);
        v_6688 = mad(v_6643, v_6535, v_4757);
        v_6689 = 0.003921569f * v_5642;
        v_6690 = 0.003921569f * v_5640;
        v_6691 = 0.003921569f * v_5641;
        v_6692 = v_4986;
        v_6693 = wet_b13 ? v_331 : 0u;
        }
    }

    float v_6952 = 0.0f, v_6953 = 0.0f, v_6954 = 0.0f, v_6955 = 0.0f;
    if ((v_176 & 64u) == 0u) {
        uint v_6713 = g_aa0_48.w;
        uint v_6728 = g_aa0_48.x;
        uint2 v_6719 = raw_load2_s(rv_A_aa0, v_1780);
        uint v_6720 = v_6719.x, v_6730 = v_6719.y;
        uint v_6738 = raw_load1_s(rv_A_aa0, v_1780 + 92u);
        uint2 v_6755 = raw_load2_s(rv_A_a00, v_1731 + 76u);
        float v_6782 = float((min16float)stage_input.col0.w);
        float v_6789 = v_1749 * (0.19607845f * float(v_6738 >> 24u));
        float3 v_6807 = heap_tex2d(v_305 & 0x07ffffffu).Sample(s67, float2(
            mad(v_6789, tc0.z, asfloat(v_6755.x)),
            mad(v_6789, tc0.w, asfloat(v_6755.y))
        )).xyz;
        uint2 v_6816 = raw_load2_s(rv_A_a00, v_1731 + 44u);
        float v_6832 = -asfloat(v_6816.x);
        float v_6818_f = asfloat(v_6816.y);
        float v_6851 = saturate(v_6818_f * mad(v_6832, 1.0f - v_6807.y, 1.0f));
        float v_6867 = saturate((0.003921569f * mad(float(v_6730 & 255u), v_6782, float((v_6730 >> 8u) & 255u))) * v_6851);
        float v_6876 = (0.003921569f * saturate(v_6818_f * mad(v_6832, 1.0f - v_6807.z, 1.0f))) * float((v_6738 >> 16u) & 255u);
        float v_6881 = (0.003921569f * saturate(v_6818_f * mad(v_6832, 1.0f - v_6807.x, 1.0f))) * float((v_6738 >> 8u) & 255u);
        float v_6894 = (((v_6728 >> 21u) & 1u) != 0u ? v_6876 : 0.0f) + (((v_6728 >> 18u) & 1u) != 0u ? v_6881 : 0.0f);
        float v_6898 = (((v_6728 >> 22u) & 1u) != 0u ? v_6876 : 0.0f) + (((v_6728 >> 19u) & 1u) != 0u ? v_6881 : 0.0f);
        float v_6901 = mad(mad(0.007843138f, float((v_6713 >> 8u) & 255u), -1.0f), v_6881, (0.003921569f * mad(float(v_6720 & 255u), v_6782, float((v_6720 >> 8u) & 255u))) * v_6851);
        float v_6917 = (((v_6728 >> 23u) & 1u) != 0u ? v_6876 : 0.0f) + (((v_6728 >> 20u) & 1u) != 0u ? v_6881 : 0.0f);
        v_6952 = clamp(mad(mad(0.007843138f, float(v_6713 >> 24u), -1.0f), v_6876, v_6901), -1.0f, 1.0f);
        v_6953 = (0.039215688f * saturate(v_6898 + (((v_6728 >> 25u) & 1u) != 0u ? v_6867 : 0.0f))) * float((v_6713 >> 16u) & 255u);
        v_6954 = saturate(v_6917 + (((v_6728 >> 26u) & 1u) != 0u ? v_6867 : 0.0f));
        v_6955 = (0.039215688f * saturate(v_6894 + (((v_6728 >> 24u) & 1u) != 0u ? v_6867 : 0.0f))) * float(v_6713 & 255u);
    }

    float v_6964 = max(v_6688, v_6686);
    float v_6968 = min(v_6688, v_6686);
    bool  v_6970 = v_6688 < v_6686;
    uint  v_6987 = g_aa0_48.z;
    float v_6995 = min(v_6687, v_6964);
    float v_7000 = max(v_6687, v_6964);
    float v_7013 = 0.003921569f * ds.oz;
    float v_7016 = v_7000 - min(v_6995, v_6968);
    float v_7036 = mad(v_6995 - v_6968, 1.0f / mad(6.0f, v_7016, 1e-10f), (v_6687 < v_6964) ? (v_6970 ? 0.6666667f : -0.33333334f) : (v_6970 ? -1.0f : 0.0f));
    float v_7043 = float((v_6987 >> 8u) & 255u);
    float v_7045 = float(v_6987 & 255u);
    float v_7053 = v_7016 / (1e-10f + v_7000);
    float v_7059 = float((v_6987 >> 16u) & 255u) * ds.oy;
    float v_7063 = saturate(mad(-(v_7013 * v_6955), v_7045, v_6675));
    float v_7069 = (-0.5f + v_382) * ((1.0f - v_6692) * 2.0f);
    float v_7071_f = abs(v_7036);
    float v_7075 = saturate(mad(v_7013 * v_6953, v_7045, v_6680));
    float v_7081 = v_7043 * ds.ow;
    float v_7085 = v_7045 * ds.oz;
    float v_7093 = saturate(mad(0.003921569f * mad(v_7045, ds.oz, mad(v_7043, ds.ow, v_7059)), v_6954, v_6664));

    uint v_7033_28 = raw_load1_s(rv_A_540, base540 + 28u);
    uint v_7095_28 = raw_load1_s(rv_A_540, (base540 + 152u) + 28u);
    float v_7232, v_7233;
    if (0.0f > v_7069) {
        float v_7105 = saturate(-v_7069);
        float v_7148 = mad(float((v_7033_28 >> 16u) & 255u), ds.ow + ds.oz, float((v_7095_28 >> 16u) & 255u) * ds.oy);
        float v_7152 = mad(-0.003921569f * v_7148, v_7105, 1.0f);
        v_7232 = v_7152 * v_7000;
        v_7233 = mad(-v_7152, 1.0f - v_7053, 1.0f);
    } else {
        float v_7174 = saturate(v_7069);
        float v_7218 = -0.003921569f * mad(float(v_7033_28 >> 24u), ds.ow + ds.oz, float(v_7095_28 >> 24u) * ds.oy);
        float v_7219 = mad(v_7218, v_7174, 1.0f);
        v_7232 = mad(-v_7219, 1.0f - v_7000, 1.0f);
        v_7233 = v_7219 * v_7053;
    }

    float v_7310 = v_7232, v_7311 = v_7233;
    if (abs(v_6952) > 0.0f) {
        float v_7240 = v_7059 + v_7085;
        float v_7293 = mad(float((v_7095_28 >> 8u) & 255u), ds.oy, float((v_7033_28 >> 8u) & 255u) * (ds.oz + ds.ow));
        float v_7298 = mad(-(0.003921569f * v_7293), (0.003921569f * v_6952) * (v_7240 + v_7081), 1.0f);
        v_7310 = mad(-v_7298, 1.0f - v_7232, 1.0f);
        v_7311 = v_7298 * v_7233;
    }

    float v_7339 = mad(-1.0f + saturate(2.0f - abs(mad(6.0f, v_7071_f, -2.0f))), v_7311, 1.0f) * v_7310;
    float v_7344 = mad(-1.0f + saturate(2.0f - abs(mad(6.0f, v_7071_f, -4.0f))), v_7311, 1.0f) * v_7310;
    float v_7349 = mad(-1.0f + saturate(abs(mad(v_7071_f, 6.0f, -3.0f)) - 1.0f), v_7311, 1.0f) * v_7310;

    float v_8271 = v_397, v_8272 = v_367, v_8273 = v_2617, v_8274 = v_2618;
    float v_8275 = v_2619, v_8276 = v_2620, v_8277 = v_2621, v_8278 = v_7093;
    float v_8279 = ds.ov_b, v_8280 = v_6665, v_8281 = v_6668, v_8282 = v_6670, v_8283 = v_6672;
    float v_8284 = v_7339, v_8285 = v_7349, v_8286 = v_7344;
    float v_8287 = v_7063, v_8288 = v_7075, v_8289 = v_6684, v_8290 = ds.oz;
    uint  v_8291 = v_6685;

    if ((v_176 & 4u) == 0u) {
        Texture2DArray<float4> tex_3 = heap_tex2darr(v_210 & 0x07ffffffu);
        float4 v_7402 = raw_load4_s(rv_A_a00, v_1731 + 592u);
        float v_7377_f = asfloat(raw_load1_s(rv_A_a00, v_1731 + 480u));
        float v_7383_u = float(raw_load1_s(rv_A_a00, v_1731 + 712u));

        if (0.0f < (ds.ox + v_1580)) {
            uint4 v_7392 = raw_load4_s(rv_A_a00, v_1731 + 748u);
            uint4 v_7415 = raw_load4_s(rv_A_a00, v_1731 + 324u);
            uint4 v_7424 = raw_load4_s(rv_A_a00, v_1731 + 660u);
            uint2 v_7433 = raw_load2_s(rv_A_a00, v_1731 + 692u);
            float v_7441 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 872u));
            uint2 v_7448 = raw_load2_s(rv_A_a00, v_1731 + 764u);
            float v_7472 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 620u));
            uint3 v_7480 = raw_load3_s(rv_A_a00, v_1731 + 240u);
            float v_7488 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 40u));
            float v_7494 = asfloat(raw_load1_s(rv_A_a00, v_1731 + 200u));
            uint2 v_7511 = raw_load2_s(rv_A_a00, v_1731 + 556u);

            bool v_7514 = v_7454 >= 0.0f;
            float v_7461 = max(ds.ox, v_1580);
            float v_7467 = v_1749 * v_7377_f;
            float v_7499 = v_7467 * tc0.z;
            float v_7503 = v_7467 * tc0.w;
            float slice_3 = round(trunc(v_7514 ? v_7454 : v_7383_u));
            float v_7518_z = heap_tex2darr(v_212 & 0x07ffffffu).Sample(s75, float3(v_7499, v_7503, v_7383_u)).z;
            float2 v_7523 = tex_3.Sample(s75, float3(v_7499, v_7503, slice_3)).xy;

            float v_7536 = saturate((v_7461 - v_7441) / (1.0f - v_7441));
            float v_7537 = v_7536 * v_7536;
            float v_7538 = mad(v_7536, -2.0f, 3.0f);
            v_8287 = saturate(mad(-(v_7488 * v_7537), v_7538, v_7063));
            v_8288 = saturate(mad(v_7494 * v_7537, v_7538, v_7075));

            float v_7396 = asfloat(v_7392.z);
            float v_7566 = saturate((float((min16float)stage_input.col1.x) - (asfloat(v_7392.y) - v_7396)) / v_7396);
            float v_7434 = asfloat(v_7433.x);
            float v_7573 = saturate((v_7461 - v_7434) / (asfloat(v_7433.y) - v_7434));
            float v_7598 = ((v_7566 * v_7566) * mad(v_7566, -2.0f, 3.0f)) * max(asfloat(v_7392.x), v_7472 * v_1580);
            float v_7605 = (v_7573 * v_7573) * mad(v_7573, -2.0f, 3.0f);
            float v_7607 = mad(-asfloat(v_7392.w), v_7598, 1.0f);
            v_8285 = mad(mad(v_7607, asfloat(v_7480.x), -v_7349), v_7605, v_7349);
            v_8284 = mad(mad(v_7607, asfloat(v_7480.y), -v_7339), v_7605, v_7339);
            v_8286 = mad(mad(v_7607, asfloat(v_7480.z), -v_7344), v_7605, v_7344);

            float v_7425 = asfloat(v_7424.x);
            float v_7427 = asfloat(v_7424.z);
            float v_7416 = asfloat(v_7415.x);
            float v_7418 = asfloat(v_7415.z);
            float v_7629 = saturate((v_7461 - v_7425) / (asfloat(v_7424.y) - v_7425));
            float v_7403 = asfloat(v_7402.x);
            float v_7635 = (-0.5f + v_7518_z) * (v_7403 + v_7403);
            v_8280 = mad((v_7629 * v_7629) * mad(asfloat(v_7415.w) - v_7418, v_7635, v_7418 - v_6665), mad(v_7629, -2.0f, 3.0f), v_6665);
            float v_7650 = mad(asfloat(v_7415.y) - v_7416, v_7635, v_7416);
            float v_7664 = saturate((v_7461 - v_7427) / (asfloat(v_7424.w) - v_7427));
            float v_7449 = asfloat(v_7448.x);
            float v_7671 = (v_7664 * v_7664) * mad(v_7598, mad(asfloat(v_7448.y) - v_7449, v_7635, v_7449 - v_7650), v_7650 - v_7093);
            v_8278 = mad(v_7671, mad(v_7664, -2.0f, 3.0f), v_7093);

            float v_7512 = asfloat(v_7511.x);
            float v_7675 = v_1580 - v_7512;
            float v_7676 = 1.0f / (asfloat(v_7511.y) - v_7512);
            float v_7682 = saturate(v_7675 * v_7676);
            float v_7689 = saturate(mad(-v_7675, v_7676, 1.0f));
            v_8277 = mad(-v_7682, v_2621, v_2621);
            v_8272 = v_7689 * v_367;
            v_8271 = v_7689 * v_397;
            v_8275 = v_7689 * v_2619;
            v_8276 = v_7689 * v_2620;

            float v_7405 = asfloat(v_7402.z);
            float v_7404_f = asfloat(v_7402.y);
            float v_7733 = saturate((v_7461 - v_7405) / (asfloat(v_7402.w) - v_7405));
            v_8273 = mad(mad(v_7404_f * mad(v_7523.x, 2.0f, -1.0f), v_7733, -v_2617), v_7461, v_2617);
            v_8279 = mad(v_7682, 1.0f - ds.ov_b, ds.ov_b);
            v_8274 = mad(mad(v_7404_f * mad(v_7523.y, 2.0f, -1.0f), v_7733, -v_2618), v_7461, v_2618);
            v_8290 = (1.0f - v_7461) * ds.oz;

            if (0.0f < v_1580) {
                uint3 v_7772 = raw_load3_s(rv_A_a00, v_1731 + 720u);
                float v_7781 = v_1749 * asfloat(v_7772.z);
                uint3 v_7786 = raw_load3_s(rv_A_a00, v_1731 + 632u);
                float v_7787_f = asfloat(v_7786.x);
                float v_7788 = asfloat(v_7786.y);
                float2 v_7800 = tex_3.Sample(s75, float3(v_7781 * tc0.z, v_7781 * tc0.w, round(trunc(v_7514 ? v_7454 : float(v_7772.x))))).xy;
                float v_7811 = saturate((v_1580 - v_7788) / (asfloat(v_7786.z) - v_7788));
                float v_7818 = v_7787_f * mad(v_7800.x, 2.0f, -1.0f);
                float v_7822 = v_7787_f * mad(v_7800.y, 2.0f, -1.0f);
                v_8271 = mad(v_7822, v_7811, v_8271);
                v_8272 = mad(v_7818, v_7811, v_8272);
                v_8275 = mad(v_7818, v_7811, v_8275);
                v_8276 = mad(v_7822, v_7811, v_8276);
            }
        }

        uint4 v_7863 = raw_load4_s(rv_A_a00, v_1731 + 272u);
        float v_7873 = saturate(asfloat(v_7863.w));
        if ((0.0f < v_7873) && is_aa0_bit3) {
            uint4 v_7942 = raw_load4_s(rv_A_a00, v_1731 + 288u);
            float3 tc10 = stage_input.tc10;
            float v_7947 = tc10.y - asfloat(v_7942.y);
            float v_7948 = tc10.x - asfloat(v_7942.x);
            float v_7949 = tc10.z - asfloat(v_7942.z);
            float v_7956 = mad(-sqrt(mad(v_7949, v_7949, mad(v_7948, v_7948, v_7947 * v_7947))), 1.0f / asfloat(v_7942.w), 1.0f);
            float v_7961 = saturate(3.3333333f * v_7956) * v_7873;
            if (0.0f < v_7961) {
                float v_7864 = asfloat(v_7863.x);
                float v_7865 = asfloat(v_7863.y);
                float v_7866 = asfloat(v_7863.z);
                float v_8017 = v_1749 * v_7377_f;
                float2 v_8028 = tex_3.Sample(s75, float3(v_8017 * tc0.z, v_8017 * tc0.w, round(trunc((v_7454 >= 0.0f) ? v_7454 : v_7383_u)))).xy;
                float v_8039_f = asfloat(v_7402.y);
                float v_8040 = asfloat(v_7402.z);
                float v_8075 = saturate((v_7961 - v_8040) / (asfloat(v_7402.w) - v_8040));
                float v_8051 = mad(v_7864 - v_8285, v_7961, v_8285);
                float v_8053 = mad(v_7865 - v_8284, v_7961, v_8284);
                float v_7997 = mad(v_7866 - v_8286, v_7961, v_8286);

                v_8273 = mad(mad(v_8039_f * mad(v_8028.x, 2.0f, -1.0f), v_8075, -v_8273), v_7961, v_8273);
                v_8274 = mad(mad(v_8039_f * mad(v_8028.y, 2.0f, -1.0f), v_8075, -v_8274), v_7961, v_8274);
                v_8278 = mad(v_7961, 1.0f - v_8278, v_8278);
                v_8280 = mad(-v_7961, v_8280, v_8280);
                v_8290 = saturate(v_8290 - v_7961);

                float v_8123 = eval_wet_curve(
                    asfloat(raw_load1_s(rv_A_a00, v_1731 + 116u)),
                    asfloat(raw_load1_s(rv_A_a00, v_1731 + 144u)),
                    rv_A_a00, v_1731 + 172u, log2(v_7961));
                uint v_8142 = raw_load1_s(rv_A_540, base540 + 72u);
                float v_8154 = (0.003921569f * v_8123) * float(v_8142 & 255u);
                if (0.01f < v_8154) {
                    uint v_8192 = raw_load1_s(rv_A_540, base540 + 32u);
                    float v_8197 = sqrt(v_8051), v_8204 = sqrt(v_8053), v_8213 = sqrt(v_7997);
                    float v_8203 = 0.003921569f * float((v_8142 >> 8u) & 255u);
                    float v_8241 = (1u == (1u & (g_aa0_48.x >> 4u))) ? 1.0f : 0.0f;
                    v_8283 = mad(mad(v_8241, mad(0.003921569f, float(v_8192 & 255u), -v_8197), v_8197), v_8154, v_6672);
                    v_8282 = mad(mad(v_8241, mad(0.003921569f, float((v_8192 >> 8u) & 255u), -v_8204), v_8204), v_8154, v_6670);
                    v_8281 = mad(mad(v_8241, mad(0.003921569f, float((v_8192 >> 16u) & 255u), -v_8213), v_8213), v_8154, v_6668);
                    v_8284 = v_8203 * v_8053;
                    v_8285 = v_8203 * v_8051;
                    v_8286 = v_8203 * v_7997;
                    v_8289 = mad(0.007843138f, float((v_8142 >> 16u) & 255u), -1.0f);
                    v_8291 = 8u;
                } else {
                    v_8284 = v_8053;
                    v_8285 = v_8051;
                    v_8286 = v_7997;
                }
            }
        }
    }

    bool v_8294 = (v_176 & 1024u) == 0u;
    uint  v_8358 = 0u;
    float v_8359 = 1.0f, v_8360 = 0.0f;
    uint  v_8361 = v_8291;
    if (v_8294) {
        bool v_8297 = 0.0f < v_6667;
        if ((0.0f < v_6666) || v_8297) {
            uint v_8303 = v_1768 + v_6693;
            uint v_8324 = raw_load1_s(rv_A_540, (((v_8303 << 1u) + v_8303) * 76u) + 44u);
            float v_8327 = v_1749 * f16tof32(v_8324);
            float2 v_8340 = heap_tex2darr(v_219 & 0x07ffffffu).Sample(s75, float3(v_8327 * tc0.z, v_8327 * tc0.w, float(v_8324 >> 24u))).xy;
            v_8358 = v_8297 ? 1u : 0u;
            v_8359 = mad(v_8340.x, 2.0f, -1.0f);
            v_8360 = mad(v_8340.y, 2.0f, -1.0f);
            v_8361 = v_8297 ? (4u | v_8291) : v_8291;
        }
    }

    RawView rv_A_6e0 = make_raw(table_entry(tbl_A, 0x6e0u));
    float v_10263 = v_8273, v_10264 = v_8274, v_10265 = v_8278;
    uint  v_10266 = v_8361;
    if (((v_176 & 128u) != 0u) && (0.0f < v_6690)) {
        v_10266 = 256u | v_8361;
        float v_8439 = eval_wet_curve(
            asfloat(raw_load1_s(rv_A_a00, v_1731 + 96u)),
            asfloat(raw_load1_s(rv_A_a00, v_1731 + 124u)),
            rv_A_a00, v_1731 + 152u, log2(v_8290));

        float v_8441 = v_6691 * v_6691;
        float v_8443 = mad(v_1749, tc0.w, 256.0f);
        float v_8445 = mad(v_1749, tc0.z, 256.0f);
        uint3 v_rain_6e0 = raw_load3_s(rv_A_6e0, 1656u);
        float v_8462 = asfloat(v_rain_6e0.x);
        uint2 k_1660 = v_rain_6e0.yz;

        float v_8471 = QuadReadLaneAt(v_8443, 1u), v_8472 = QuadReadLaneAt(v_8443, 0u), v_8476 = QuadReadLaneAt(v_8443, 2u);
        float v_8473 = QuadReadLaneAt(v_8445, 1u), v_8474 = QuadReadLaneAt(v_8445, 0u), v_8497 = QuadReadLaneAt(v_8445, 2u);
        float v_8500 = 1.0f / ceil(sqrt(max(1.0f, 7698.0044f / max(0.0001f, v_8441))));
        float v_8509 = 1.0f / v_8500;
        float v_8530 = max((abs(v_8497 - v_8474) + abs(v_8473 - v_8474)) * v_8509, (abs(v_8476 - v_8472) + abs(v_8471 - v_8472)) * v_8509);
        float v_8550 = max_zero(log2(max(0.0001f, v_8462 * v_8530)));
        float v_8556 = (v_6690 * v_6690) * v_6690;
        float v_8559 = v_6689 * v_6689;

        bool v_8561 = 0.0001f > v_8550;
        float v_9130 = 0.0f;
        float v_9134 = 0.0f, v_9137 = 0.0f;
        if (v_8561) {
            v_10265 = v_8278;
        } else {
            float v_9110 = exp2(-v_8550);
            float v_9127 = v_9110 * v_6689;
            v_10265 = sqrt(mad(v_8559 * v_8556, 1.0f - v_9110, v_8278 * v_8278));
            v_9130 = v_9127 * v_9127;
            v_9134 = floor(v_8550);
            v_9137 = frac_lt1(v_8550);
        }

        float v_10245 = 0.0f, v_10246 = 1.0f, v_10247 = 0.0f;
        if (v_8561 || (0.0001f <= v_9130)) {
            uint n_rp = v_8561 ? 1u : 2u;
            float rp_d2 = v_8561 ? v_8559 : v_9130;
            float4 res0 = (float4)0, res1 = (float4)0;
            [loop]
            for (uint rp = 0u; rp < n_rp; ++rp) {
                float r_scale = v_8561 ? v_8509 : (1.0f / (exp2(float(rp) + v_9134) * v_8500));
                float2 r_uv = (rp == 0u) ? float2(v_8445, v_8443) * r_scale : float2(v_8443, v_8445) * r_scale;
                float oa, onz, onx, ony;
                rain_ripple(r_uv, v_8556, rp_d2, k_1660, oa, onz, onx, ony);
                if (rp == 0u) res0 = float4(oa, onz, onx, ony);
                else          res1 = float4(oa, onz, onx, ony);
            }
            if (v_8561) {
                v_10246 = res0.x;
                v_10247 = res0.z;
                v_10245 = res0.w;
            } else {
                float v_10220 = mad(res1.w - res0.w, v_9137, res0.w);
                float v_10224 = mad(res1.z - res0.z, v_9137, res0.z);
                float v_10226 = mad(res1.y - res0.y, v_9137, res0.y);
                float v_10229 = rsqrt(mad(v_10226, v_10226, mad(v_10224, v_10224, v_10220 * v_10220)));
                v_10245 = v_10229 * v_10220;
                v_10246 = (0.5f > v_9137) ? res0.x : res1.x;
                v_10247 = v_10229 * v_10224;
            }
        }
        if (0.0f < v_10246) {
            v_10263 = mad(v_10247, v_8439, v_8273);
            v_10264 = mad(v_10245, v_8439, v_8274);
        }
    }

    // Late-loaded tangent frame (tc5, tc6, tc4, tc3) and rotation (tc6.w)
    min16float4 q_tc5 = (min16float4)stage_input.tc5;
    min16float4 q_tc6 = (min16float4)stage_input.tc6;
    min16float3 q_tc3 = (min16float3)stage_input.tc3.yxz;
    min16float3 q_tc4 = (min16float3)stage_input.tc4.zyx;
    float v_274 = float(q_tc6.w);
    float v_310 = mad(v_274, 0.5f, -trunc(v_274 * 0.5f));
    float turns = (v_310 == 0.0f) ? v_310 : (v_310 - round(v_310));
    float v_338 = turns * 6.2831855f;
    float v_342 = sin_exact(v_338, turns);
    float v_349 = cos_exact(v_338, turns);

    float qf_45 = float(q_tc6.y), qf_47 = float(q_tc6.z), qf_52 = float(q_tc5.w), qf_53 = float(q_tc6.x);
    float v_351 = float(q_tc5.x), v_353 = float(q_tc5.y), v_354 = float(q_tc5.z);
    float qf_76 = float(q_tc4.x), qf_80 = float(q_tc4.y), qf_81 = float(q_tc4.z);

    float v_10327 = 1.0f, v_10328 = 0.0f, v_10329 = 0.0f;
    if (v_8294 && ((0.0f < v_6666) || (0.0f < v_6667))) {
        float v_10278 = v_8360 * qf_52;
        float v_10289 = mad(v_10278, v_349, v_8359 * v_342);
        float v_10291 = mad(v_8359, v_349, -(v_10278 * v_342));
        float v_10298 = mad(v_10291, v_353, v_10289 * qf_45);
        float v_10299 = mad(v_10291, v_351, v_10289 * qf_53);
        float v_10300 = mad(v_10291, v_354, v_10289 * qf_47);
        float v_10304 = rsqrt(mad(v_10300, v_10300, mad(v_10299, v_10299, v_10298 * v_10298)));
        v_10327 = v_10304 * v_10300;
        v_10328 = v_10304 * v_10298;
        v_10329 = v_10304 * v_10299;
    }

    float v_10332 = v_10264 * qf_52;
    float v_10347 = mad(v_10332, v_349, mad(v_10263, v_342, v_8271));
    float v_10362 = mad(v_10263, v_349, -(v_10332 * v_342)) + v_8272;
    bool  v_10373 = 0.0f < v_6662;
    uint  v_10374 = (0.0f < v_6666) ? ((32u < v_6674) ? 98304u : 32768u) : ((0.01f >= v_6673) ? ((v_8358 != 0u) ? v_10266 : (507u & v_10266)) : 2u);
    bool  v_10396 = nz3(v_6661, v_6663, v_6660);
    uint  v_10397 = v_10396 ? 0u : (1u ^ (v_10373 ? 1u : 0u));
    uint  v_10398 = v_10396 ? 64u : (v_10373 ? 33280u : v_10374);
    float v_10399 = sqrt(max(0.0001f, mad(-v_10362, v_10362, mad(-v_10347, v_10347, 1.0f))));
    bool  v_10404 = v_10397 != 0u;
    float v_10408 = v_10404 ? v_8288 : 0.0f;
    float v_10409 = v_10404 ? v_6682 : 1.0f;
    float v_10411 = mad(v_10399, qf_80, mad(v_10362, v_353, v_10347 * qf_45));
    float v_10414 = mad(v_10399, qf_81, mad(v_10362, v_351, v_10347 * qf_53));
    float v_10416 = v_10404 ? v_8287 : 0.0f;
    float v_10418 = mad(v_10399, qf_76, mad(v_10362, v_354, v_10347 * qf_47));
    float v_10421 = v_10404 ? v_6683 : 1.0f;
    float v_10424 = v_10404 ? v_6681 : 1.0f;
    uint  v_10425 = v_10404 ? v_10398 : (99326u & v_10398);

    uint  v_10470 = v_10425;
    float v_10471 = 0.0f, v_10472 = 1.0f, v_10473 = 0.0f;
    if ((0.0f < v_10416) && v_10404) {
        float v_10429 = v_8276 * qf_52;
        float v_10440 = mad(v_10429, v_349, v_8275 * v_342);
        float v_10442 = mad(v_8275, v_349, -(v_10429 * v_342));
        float v_10461 = sqrt(max(0.0001f, mad(-v_10442, v_10442, mad(-v_10440, v_10440, 1.0f))));
        v_10470 = 1u | v_10425;
        v_10471 = mad(v_10461, qf_81, mad(v_10442, v_351, v_10440 * qf_53));
        v_10472 = mad(v_10461, qf_76, mad(v_10442, v_354, v_10440 * qf_47));
        v_10473 = mad(v_10461, qf_80, mad(v_10442, v_353, v_10440 * qf_45));
    }

    uint2 v_10489 = raw_load2_s(rv_A_6e0, 1728u);
    uint4 v_10611 = raw_load4_s(rv_A_6e0, 304u);
    uint2 v_10620 = raw_load2_s(rv_A_6e0, 320u);
    uint  v_10761 = WaveReadLaneFirst(raw_load1_s(rv_A_6e0, 1520u));
    float v_6e0_1568 = asfloat(WaveReadLaneFirst(raw_load1_s(rv_A_6e0, 1568u)));
    uint  v_15200 = WaveReadLaneFirst(raw_load1_s(rv_A_6e0, 1804u));

    float v_10490 = asfloat(WaveReadLaneFirst(v_10489.x));
    float v_10522 = saturate(mad(0.04f, v_8289, 0.04f));
    float v_10552 = fix_inf_sign(1.0f / (asfloat(WaveReadLaneFirst(v_10489.y)) - v_10490));
    float v_10563 = saturate(v_10552 * (max(max(v_8285, v_8284), v_8286) - v_10490));
    float v_10564 = v_10563 * v_10522;
    float v_10565 = -v_10563;
    float v_10571 = saturate(1.0f - v_8280);
    float v_10572 = mad(mad(v_10522, v_10565, v_8284), v_8280, v_10564);
    float v_10573 = mad(mad(v_10522, v_10565, v_8285), v_8280, v_10564);
    float v_10574 = mad(mad(v_10522, v_10565, v_8286), v_8280, v_10564);
    bool  v_10577 = (abs(v_6676) > 0.0f) || nz3(v_6677, v_6678, v_6679);
    float v_10606 = v_10577 ? mad(saturate(1.0f - max(max(v_6679, v_6678), v_6677)) - v_10571, v_6676, v_10571) : v_10571;

    float v_10612 = asfloat(WaveReadLaneFirst(v_10611.x));
    float v_10613 = asfloat(WaveReadLaneFirst(v_10611.y));
    float v_10614 = asfloat(WaveReadLaneFirst(v_10611.z));
    float v_10621 = asfloat(WaveReadLaneFirst(v_10620.x));
    float v_10622 = asfloat(WaveReadLaneFirst(v_10620.y));
    float v_10631 = (v_10577 ? mad(v_6679 - v_10573, v_6676, v_10573) : v_10573) * v_8279;
    float v_10636 = (v_10577 ? mad(v_6678 - v_10572, v_6676, v_10572) : v_10572) * v_8279;
    float v_10641 = (v_10606 * v_8286) * v_8279;
    float v_10646 = (v_10606 * v_8284) * v_8279;
    float v_10651 = (v_10606 * v_8285) * v_8279;
    float v_10656 = (v_10577 ? mad(v_6677 - v_10574, v_6676, v_10574) : v_10574) * v_8279;
    float v_10660 = (v_8277 + 1.0f) * 0.5f;
    float v_10689 = fix_inf_sign(1.0f / (asfloat(WaveReadLaneFirst(v_10611.w)) - v_10614));
    float v_10696 = saturate(v_10689 * (stage_input.pos.w - v_10614));
    float v_10699 = 1.0f - sqrt(abs(v_10621));
    float v_10706 = (v_10621 > 0.0f) ? (1.0f / v_10699) : v_10699;
    float v_10707 = v_10622 - v_10696;
    float v_10713 = v_10707 * v_10706;
    bool  v_10714 = v_10622 > v_10696;
    float v_10723 = 1.0f / (v_10714 ? (v_10713 + v_10696) : v_10713);
    float v_10729 = (v_10714 ? (v_10622 * v_10696) : v_10696) * (v_10714 ? v_10723 : v_10713);
    float v_10744 = v_10714 ? v_10729 : mad((1.0f - v_10622) * (-1.0f + v_10696), 1.0f / ((1.000001f - v_10696) - v_10713), 1.0f);
    float v_10774 = mad(v_10613 - v_10612, saturate(v_10744), v_10612);

    float3 f_tc3 = float3(q_tc3);
    float v_4443 = rsqrt(dot(f_tc3, f_tc3));
    float v_10777 = mad(qf_81, -(f_tc3.y * v_4443), -(qf_80 * (f_tc3.x * v_4443)));
    float v_10780 = mad(-qf_76, f_tc3.z * v_4443, v_10777);
    float v_10816 = v_10774 * (-0.49411765f + v_10660);
    float v_10826 = max(0.17364f, v_10780);

    uint2 v_10809 = raw_load2_s(make_raw(table_entry(tbl_B, 0xc0u)), 68u);
    float v_10827 = float((v_10761 + 19u) & 63u);
    float v_10837 = asfloat(WaveReadLaneFirst(v_10809.x)) * 0.5f;
    float v_10860 = asfloat(WaveReadLaneFirst(v_10809.y)) * 0.5f;
    float v_10841 = frac_lt1(mad(0.06711056f, mad(5.588238f, v_10827, stage_input.pos.x), 0.00583715f * mad(5.588238f, v_10827, stage_input.pos.y)));
    float v_10848 = frac_lt1(52.982918f * v_10841);
    float v_10861 = mad(v_10848, 2.0f, -1.0f);
    float v_10845 = 1.0f / stage_input.tc19.w;
    float v_10853 = stage_input.tc19.x * v_10845;
    float v_10857 = stage_input.tc19.y * v_10845;

    float v_10868 = QuadReadAcrossX(v_673) + v_673;
    float v_10873 = QuadReadAcrossX(v_6662) + v_6662;
    float v_10876 = QuadReadAcrossX(v_10416) + v_10416;
    float v_10883 = QuadReadAcrossX(abs(v_6667)) + abs(v_6667);
    float v_10903 = QuadReadAcrossX(v_6661) + v_6661;
    float v_10921 = QuadReadAcrossX(v_6660) + v_6660;
    float v_10924 = QuadReadAcrossX(v_6663) + v_6663;
    float v_10928 = QuadReadAcrossX(v_6673) + v_6673;
    uint  v_10910 = QuadReadAcrossX(v_6674) + v_6674;

    bool b69 = 0.0f < (v_10868 + QuadReadAcrossY(v_10868));
    bool b71 = 0.0f < (v_10928 + QuadReadAcrossY(v_10928));
    bool b72 = 0.0f < (v_10873 + QuadReadAcrossY(v_10873));
    bool b73 = 0.0f < (v_10876 + QuadReadAcrossY(v_10876));
    bool b74 = 0.0f < (v_10883 + QuadReadAcrossY(v_10883));
    float y_10926 = QuadReadAcrossY(v_10903);
    float y_10931 = QuadReadAcrossY(v_10921);
    float y_10932 = QuadReadAcrossY(v_10924);
    float v_10977 = ((0.0f < (y_10932 + v_10924)) || (0.0f < (y_10931 + v_10921)) || (0.0f < (y_10926 + v_10903))) ? 1.0f : 0.0f;
    bool b76 = v_10910 != (0u - QuadReadAcrossY(v_10910));

    float v_714 = asfloat(WaveReadLaneFirst(raw_load1_s(make_raw(table_entry(tbl_A, 0x640u)), 308u)));
    float v_11059 = v_10408;
    if ((1u & v_10470) != 0u) {
        v_11059 = saturate(quad_grad_len(v_10473, v_10471, v_10472, v_6e0_1568 + 1.0f) + v_10408);
    }

    bool v_11061 = (8u & v_10470) == 0u;
    float v_11139 = v_10265;
    float v_11211 = v_714;
    if (!v_11061 || ((128u & v_10470) == 0u)) {
        float g_n = quad_grad_len(v_10411, v_10414, v_10418, v_6e0_1568 + 1.0f);
        if (v_11061) v_11139 = saturate(g_n + v_10265);
        else         v_11211 = saturate(g_n + v_714);
    }

    float v_11216 = 1.0f - v_11139;
    float v_11219 = 1.0f / ((abs(v_10411) + abs(v_10414)) + abs(v_10418));
    float v_11235 = saturate(v_10418 * -v_11219);
    float v_11238 = -v_11235;
    float v_11243 = mad(2047.5f, mad(v_10414, v_11219, (0.0f <= (v_10414 * v_11219)) ? v_11235 : v_11238), 2047.5f);
    float v_11244 = mad(2047.5f, mad(v_10411, v_11219, (0.0f <= (v_10411 * v_11219)) ? v_11235 : v_11238), 2047.5f);
    uint v_11245 = uint(v_11243);
    uint v_11250 = (uint(v_11244) << 12u) | v_11245;
    float v_11253 = 0.003921569f * float(v_11245 & 255u);
    float v_11263 = 0.003921569f * float((v_11250 >> 8u) & 255u);
    float v_11267 = 0.003921569f * float((v_11250 >> 16u) & 255u);

    bool b0  = (v_10470 & 1u) != 0u;
    bool b1  = (v_10470 & 2u) != 0u;
    bool b2  = (v_10470 & 4u) != 0u;
    bool b3  = (v_10470 & 8u) != 0u;
    bool b6  = (v_10470 & 64u) != 0u;
    bool b9  = (v_10470 & 512u) != 0u;
    bool b15 = (v_10470 & 32768u) != 0u;
    bool b16 = (v_10470 & 65536u) != 0u;
    bool b18 = (v_10470 & 262144u) != 0u;

    bool b80 = b0;

    float v_11369 = (b9 && b72) ? v_6662 : (b69 ? v_673 : ((0u == v_10470) ? 0.5f : 0.0f));
    uint  v_11370 = (b9 && b72) ? (b15 ? 25u : 9u) : (b69 ? 5u : 0u);

    bool need_onb = (b0 && ((b2 && b73 && b74) || (b15 && b73 && b76) || (b1 && b71 && b73)))
                 || (b2 && (b3 || b74)) || (b15 && b76);

    float3 n_oct = float3(0.0f, 0.0f, 0.0f), b_u = float3(0.0f, 0.0f, 0.0f), b_v = float3(0.0f, 0.0f, 0.0f);
    float t_u = 0.0f, t_v = 0.0f;
    if (need_onb) {
        float v_11278 = mad(0.0004884005f, float(v_11250 & 4095u), -1.0f);
        float v_11279 = mad(0.0004884005f, float((v_11250 >> 12u) & 4095u), -1.0f);
        float v_11285 = (1.0f - abs(v_11278)) - abs(v_11279);
        float v_11292 = saturate(-v_11285);
        float v_11293 = -v_11292;
        float v_11297 = ((0.0f <= v_11278) ? v_11293 : v_11292) + v_11278;
        float v_11298 = ((0.0f <= v_11279) ? v_11293 : v_11292) + v_11279;
        float v_11302 = rsqrt(mad(v_11285, v_11285, mad(v_11297, v_11297, v_11298 * v_11298)));
        n_oct = float3(v_11297 * v_11302, v_11298 * v_11302, v_11285 * v_11302);

        float sgn = (0.0f <= n_oct.z) ? 1.0f : -1.0f;
        float inv_zp = 1.0f / (sgn + n_oct.z);
        float t_y = inv_zp * n_oct.y;
        float a_x = n_oct.x * sgn;
        float t_xy = t_y * n_oct.x;
        b_u = float3(mad(t_y, n_oct.y, -sgn), t_xy, n_oct.y);
        b_v = float3(t_xy * sgn, mad(a_x * n_oct.x, inv_zp, -1.0f), a_x);
        float3 t_vec = float3(v_10328, v_10329, v_10327);
        t_u = dot(t_vec, b_u);
        t_v = dot(t_vec, b_v);
    }

    float v_15110 = 0.0f, v_15111_f = 0.0f, v_15112 = 0.0f, v_15113 = v_11369, v_15115 = 0.0f;
    uint  v_15114 = 0u;
    bool  do_rgbe = false;
    uint  rgbe_extra = 0u;
    float col1x_blend = mad(0.49803922f, v_10416, 0.5019608f * float(v_6669 & 255u));

    if (b0 && b2 && b73 && b74) {
        float q_u, q_v, abs_qu, abs_qv, min_q, a_w, a_z;
        quant_tan(t_u, t_v, v_10848, 63.0f, 0.015873017f, 0.031746034f, q_u, q_v, abs_qu, abs_qv, min_q);
        aniso_oct(float3(v_10473, v_10471, v_10472), b_u, b_v, n_oct, a_w, a_z);
        bool v_11491 = abs_qu < abs_qv;
        bool v_11506 = 0.0f > (q_v * q_u);
        uint v_11516 = v_11506 ? 2u : 0u;
        float v_11524 = float((((v_11506 ? !v_11491 : v_11491) ? 1u : 0u) | v_11516) & 255u);
        v_15110 = a_w;
        v_15111_f = a_z;
        v_15112 = mad(0.2509804f, v_11524, 0.24705882f * min_q);
        v_15113 = col1x_blend;
        v_15114 = 13u;
        v_15115 = v_11059;
    } else if (b0 && b15 && b73 && b76) {
        float q_u, q_v, abs_qu, abs_qv, min_q;
        quant_tan(t_u, t_v, v_10848, 255.0f, 0.003921569f, 0.007843138f, q_u, q_v, abs_qu, abs_qv, min_q);
        uint v_11583 = 248u & ((v_6674 << 3u) + 248u);
        uint v_11671 = (0.0f > q_u) ? 2u : 0u;
        uint v_11677 = (0.0f > q_v) ? 4u : 0u;
        float v_11686 = float(((((abs_qu < abs_qv) ? 1u : 0u) | v_11583) | v_11671 | v_11677) & 255u);
        float v_11696 = 0.003921569f * v_11686;
        v_15112 = v_6666;
        if (!b16) {
            v_15110 = v_11059;
            v_15111_f = min_q;
            v_15113 = col1x_blend;
            v_15114 = 14u;
            v_15115 = v_11696;
        } else {
            float v_11716 = mad(v_10848, 0.13333334f, -0.06666667f);
            uint v_11694 = asuint(v_11686);
            float v_11728 = float((v_11694 | v_6669) & 255u);
            float v_11674 = float(v_6669 & 255u);
            float v_11733 = mad(v_10472, n_oct.z, mad(v_10471, n_oct.x, v_10473 * n_oct.y));
            float v_11736 = mad(v_10472, min_q, mad(v_10471, v_11674, v_10473 * asfloat(v_11671)));
            float v_11747 = mad(v_10472, n_oct.y, mad(v_10471, v_11696, v_10473 * asfloat(v_11677)));
            float v_11755 = 1.0f / ((abs(v_11736) + v_11733) + abs(v_11747));
            uint v_11757 = (uint(15.0f * saturate(v_11059 + v_11716)) << 4u) | uint(15.0f * saturate(v_11716 + v_10416));
            v_15110 = mad((v_11736 - v_11747) * 0.5f, v_11755, 0.5f);
            v_15111_f = mad((v_11747 + v_11736) * 0.5f, v_11755, 0.5f);
            v_15113 = 0.003921569f * float(v_11757 & 255u);
            v_15114 = 15u;
            v_15115 = 0.003921569f * v_11728;
        }
    } else if (b0 && b1 && b71 && b73) {
        float a_w, a_z;
        aniso_oct(float3(v_10473, v_10471, v_10472), b_u, b_v, n_oct, a_w, a_z);
        float v_11861 = mad(v_10848, 0.13333334f, -0.06666667f);
        uint v_11906 = (uint(15.0f * saturate(v_10977 + v_11861)) << 4u) | uint(15.0f * saturate(v_11861 + v_10416));
        v_15110 = a_w;
        v_15111_f = a_z;
        v_15112 = 0.33333334f * v_6673;
        v_15113 = 0.003921569f * float(v_11906 & 255u);
        v_15114 = 16u;
        v_15115 = mad(0.49803922f, saturate(v_6671), 0.5019608f * float(v_6669 & 255u));
    } else if (b2 && b3) {
        float q_u, q_v, abs_qu, abs_qv, min_q;
        quant_tan(t_u, t_v, v_10848, 127.0f, 0.007874016f, 0.015748031f, q_u, q_v, abs_qu, abs_qv, min_q);
        bool v_12177 = abs_qu < abs_qv;
        bool v_12187 = 0.0f > (q_v * q_u);
        bool v_12194 = v_12187 ? !v_12177 : v_12177;
        float v_12144 = mad(v_10848, 0.019354839f, -0.009677419f);
        uint v_12258 = uint(31.0f * srgb_encode(saturate(v_12144 + v_8282)));
        uint v_12261 = (v_12258 << 5u) | uint(31.0f * srgb_encode(saturate(v_12144 + v_8283)));
        uint v_12266 = ((uint(31.0f * srgb_encode(saturate(v_12144 + v_8281))) << 10u) | v_12261) >> 8u;
        v_15110 = 0.003921569f * float(v_12266 & 255u);
        v_15111_f = 0.003921569f * float(v_12261 & 255u);
        v_15112 = min_q;
        v_15114 = 18u;
        v_15115 = mad(0.5019608f, v_12194 ? 1.0f : 0.0f, mad(0.24901961f, v_12187 ? -v_6667 : v_6667, 0.24901961f));
    } else if (b1 && b3) {
        v_15110 = 0.33333334f * v_6673;
        v_15111_f = saturate(v_6671);
        v_15112 = 1.0f;
        v_15114 = 20u;
        v_15115 = v_670;
    } else if (b6 && b9 && b72) {
        do_rgbe = true;
        v_15113 = v_6662;
        v_15114 = 23u;
    } else if (b6 && b15 && b76) {
        float q_u, q_v, abs_qu, abs_qv, min_q;
        quant_tan(t_u, t_v, v_10848, 31.0f, 0.032258064f, 0.06451613f, q_u, q_v, abs_qu, abs_qv, min_q);
        uint v_12570 = 7u & (v_6674 - 1u);
        uint v_12782 = ((0.0f > q_u) ? 2u : 0u) | (abs_qu < abs_qv ? 1u : 0u) | ((0.0f > q_v) ? 4u : 0u);
        do_rgbe = true;
        rgbe_extra = (512u & (v_12570 << 8u)) | (1u & v_12570) | (262144u & (v_12570 << 16u));
        v_15113 = mad(0.1254902f, float(v_12782 & 255u), 0.12156863f * min_q);
        v_15114 = 24u;
    } else if (b73 && b80) {
        float v_12902 = 1.0f / ((abs(v_10473) + abs(v_10471)) + abs(v_10472));
        float v_12914 = saturate(v_10472 * -v_12902);
        float v_12955 = -v_12914;
        uint v_12968 = uint(mad(2047.5f, mad(v_10471, v_12902, (0.0f <= (v_10471 * v_12902)) ? v_12914 : v_12955), 2047.5f));
        uint v_12974 = (uint(mad(2047.5f, mad(v_10473, v_12902, (0.0f <= (v_10473 * v_12902)) ? v_12914 : v_12955), 2047.5f)) << 12u) | v_12968;
        v_15110 = 0.003921569f * float((v_12974 >> 16u) & 255u);
        v_15111_f = 0.003921569f * float((v_12974 >> 8u) & 255u);
        v_15112 = v_10977;
        v_15113 = col1x_blend;
        v_15114 = 1u;
        v_15115 = 0.003921569f * float(v_12968 & 255u);
    } else if (b3) {
        v_15110 = v_11211;
        v_15111_f = v_8282;
        v_15112 = v_8283;
        v_15114 = 7u;
        v_15115 = v_8281;
    } else if (b2 && b74) {
        float q_u, q_v, abs_qu, abs_qv, min_q;
        quant_tan(t_u, t_v, v_10848, 127.0f, 0.007874016f, 0.015748031f, q_u, q_v, abs_qu, abs_qv, min_q);
        bool v_13320 = abs_qu < abs_qv;
        bool v_13330 = 0.0f > (q_v * q_u);
        v_15111_f = mad(0.5019608f, (v_13330 ? !v_13320 : v_13320) ? 1.0f : 0.0f, mad(0.24901961f, v_13330 ? -v_6667 : v_6667, 0.24901961f));
        v_15112 = min_q;
        v_15114 = 2u;
    } else if (b1 && b71) {
        v_15110 = 1.0f;
        v_15111_f = 0.33333334f * v_6673;
        v_15112 = 1.0f;
        v_15114 = 3u;
        v_15115 = saturate(v_6671);
    } else if (!b6 && b15 && b76) {
        float q_u, q_v, abs_qu, abs_qv, min_q;
        quant_tan(t_u, t_v, v_10848, 255.0f, 0.003921569f, 0.007843138f, q_u, q_v, abs_qu, abs_qv, min_q);
        uint v_13755 = 248u & ((v_6674 << 3u) + 248u);
        float v_14069 = float(((((abs_qu < abs_qv) ? 1u : 0u) | v_13755) | ((0.0f > q_u) ? 2u : 0u) | ((0.0f > q_v) ? 4u : 0u)) & 255u);
        v_15110 = v_11211;
        v_15111_f = min_q;
        v_15112 = v_6662;
        v_15114 = b16 ? 12u : 11u;
        v_15115 = b16 ? (0.003921569f * float(asuint(v_14069) & 255u)) : (0.003921569f * v_14069);
    } else if (b6) {
        do_rgbe = true;
        v_15114 = 4u;
    } else {
        v_15114 = b18 ? 28u : v_11370;
    }

    if (do_rgbe) {
        float rgbe_scale = asfloat(raw_load1_s(make_raw(table_entry(tbl_A, 0x520u)), 4u));
        float rc = clamp(min(65000.0f, rgbe_scale * v_6660), 0.0f, 65408.0f);
        float gc = clamp(min(65000.0f, rgbe_scale * v_6661), 0.0f, 65408.0f);
        float bc = clamp(min(65000.0f, rgbe_scale * v_6663), 0.0f, 65408.0f);
        uint e_bits = 2139095040u & (125845504u + asuint(max(max(max(1.5258789e-05f, gc), rc), bc)));
        uint packed = ((asuint(asfloat(e_bits) + bc) << 18u) | ((e_bits << 4u) + 268435456u)) | (asuint(asfloat(e_bits) + rc) << 9u);
        uint rgbe = (packed & 4294704128u) | rgbe_extra | (510u & asuint(asfloat(e_bits) + gc));
        v_15110 = 0.003921569f * float(rgbe >> 24u);
        v_15111_f = 0.003921569f * float((rgbe >> 16u) & 255u);
        v_15112 = 0.003921569f * float(rgbe & 255u);
        v_15115 = 0.003921569f * float((rgbe >> 8u) & 255u);
    }

    float v_15120 = ((0u != v_10470) && (0u == v_15114)) ? 0.5f : v_15113;

    float v_15171 = v_10651, v_15172 = v_10646, v_15173 = v_10641;
    float v_15174 = v_10656, v_15175 = v_10636, v_15176 = v_10631;
    if (b0 && b73) {
        float v_15142 = (0.003921569f * (1.0f - v_10421)) * v_10861;
        float v_15146 = (0.003921569f * (1.0f - v_10409)) * v_10861;
        float v_15150 = (0.003921569f * (1.0f - v_10424)) * v_10861;
        v_15171 = saturate(mad(v_10421, v_10651, v_15142));
        v_15172 = saturate(mad(v_10409, v_10646, v_15146));
        v_15173 = saturate(mad(v_10424, v_10641, v_15150));
        v_15174 = saturate(mad(v_10656, v_10424, v_15150));
        v_15175 = saturate(mad(v_10636, v_10409, v_15146));
        v_15176 = saturate(mad(v_10631, v_10421, v_15142));
    }

    float v_15215 = mad(v_10848, 0.007843138f, -0.003921569f);
    float v_15248 = sign_sqrt_abs(v_10816 / (v_10613 * (2.879521f * v_10826)));
    uint v_15309 = ((v_15200 & 2097152u) != 0u && (v_g1c0 & 131072u) != 0u) ? (128u & (g_aa0_48.x << 4u)) : 0u;
    uint v_15317_u = ((v_15200 & 2097152u) == 0u) ? (v_15114 & 255u) : (((v_15114 & 127u) | v_15309) & 255u);

    stage_output.target0.x = v_15171;
    stage_output.target0.y = v_15172;
    stage_output.target0.z = v_15173;
    stage_output.target0.w = 0.003921569f * float(v_15317_u);
    stage_output.target1.x = v_11216;
    stage_output.target1.y = v_11253;
    stage_output.target1.z = v_11263;
    stage_output.target1.w = v_11267;
    stage_output.target2.x = sqrt(1.0f - sqrt(1.0f - v_15176));
    stage_output.target2.y = sqrt(1.0f - sqrt(1.0f - v_15175));
    stage_output.target2.z = sqrt(1.0f - sqrt(1.0f - v_15174));
    stage_output.target2.w = v_15120;
    stage_output.target3.x = saturate(saturate(mad(v_15248, 0.5f, 0.5f)) + v_15215);
    stage_output.target3.y = saturate(v_15215);
    stage_output.target3.z = 0.003921569f * float(v_102 & 255u);
    stage_output.target3.w = 0.003921569f * float((v_102 >> 8u) & 255u);
    stage_output.target4.x = (v_10853 - stage_input.pos.x) + v_10837;
    stage_output.target4.y = (v_10857 - stage_input.pos.y) + v_10860;
    stage_output.target5.x = v_15112;
    stage_output.target5.y = v_15115;
    stage_output.target5.z = v_15111_f;
    stage_output.target5.w = v_15110;
    return stage_output;
}
