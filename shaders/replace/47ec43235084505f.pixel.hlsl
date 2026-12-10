// 47ec43235084505f, pixel (paired with mesh shader 903776ba469c8bac).
// Exact native SM 6.6 HLSL replacement:
// - Eliminates redundant t252/t253/CBV/RawView lookups (hoisted once at earliest dominating scope),
//   WaveReadLaneFirst/IsHelperLane quad-liveness check on uniform c_60/c_90 blend,
//   IsHelperLane quad-liveness check around final discard, dead QuadOp(0) branch,
//   and all legacy_mul / FMax / FMin zero/NaN select bloat.
// - Preserves exact QuadReadLaneAt derivative/SampleGrad ordering before discard and exact
//   bit-level constants, signatures, bindings, and interpolation modes.
// - Uses runtime heap constants: HEAP_VIEW_SLOT=HEAP_VIEW_SLOT, VIEW_TITLE_LIMIT=TITLE_LIMIT,
//   NULL_SLOT=NULL_SLOT, SHIFT_MASK=2097151u, MAX_BYTE=2147483584u.

#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0, space0) { uint4 ud[4]; };

SamplerComparisonState s0 : register(s0, space0);
SamplerState           s1 : register(s1, space0);

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint SHIFT_MASK       = 2097151u;
static const uint MAX_BYTE         = 2147483584u;

struct RawView {
    ByteAddressBuffer buf;
    uint base;
};

uint table_entry(uint tbl_base, uint byte_off) {
    return table_lists.Load(min(((tbl_base + byte_off) >> 5u) << 2u, MAX_BYTE));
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

uint  cbv_load1(RawView v, uint off) { return v.buf.Load(min(v.base + off, MAX_BYTE)); }
uint2 cbv_load2(RawView v, uint off) { return v.buf.Load2(min(v.base + off, MAX_BYTE)); }
uint3 cbv_load3(RawView v, uint off) { return v.buf.Load3(min(v.base + off, MAX_BYTE)); }
uint4 cbv_load4(RawView v, uint off) { return v.buf.Load4(min(v.base + off, MAX_BYTE)); }

uint raw_addr(uint base, uint off) {
    uint at = base + off;
    return min((at < base) ? off : at, MAX_BYTE);
}

uint  raw_load1(RawView v, uint off) { return v.buf.Load(raw_addr(v.base, off)); }
uint2 raw_load2(RawView v, uint off) { return v.buf.Load2(raw_addr(v.base, off)); }
uint3 raw_load3(RawView v, uint off) { return v.buf.Load3(raw_addr(v.base, off)); }
uint4 raw_load4(RawView v, uint off) { return v.buf.Load4(raw_addr(v.base, off)); }

Texture2D<float4> heap_tex2d(uint idx) {
    Texture2D<float4> r = ResourceDescriptorHeap[min(idx, VIEW_TITLE_LIMIT)];
    return r;
}

Texture2DArray<float4> heap_tex2darray(uint idx) {
    Texture2DArray<float4> r = ResourceDescriptorHeap[min(idx, VIEW_TITLE_LIMIT)];
    return r;
}

Texture2D<float4> table_tex2d(uint slot) {
    Texture2D<float4> r = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return r;
}

Texture2DArray<float4> table_tex2darray(uint slot) {
    Texture2DArray<float4> r = ResourceDescriptorHeap[min(slot, NULL_SLOT)];
    return r;
}

float fix_inf_abs(float x) {
    return isinf(x) ? abs(x) : x;
}

float2 turns_sincos(float turns) {
    float rem = turns - trunc(turns);
    float w = rem - round(rem);
    float rad = w * 6.2831854820251465f;
    float s = (abs(w) == 0.5f) ? 0.0f : sin(rad);
    float c = (abs(w) == 0.25f) ? 0.0f : cos(rad);
    return float2(s, c);
}

float srgb_to_linear_ch(float c) {
    return (c > 0.040449999272823334f)
        ? exp2(2.4000000953674316f * log2((c + 0.054999999701976776f) * 0.9478672742843628f))
        : (c * 0.07739938050508499f);
}

float ign_noise(uint frame_idx, float2 xy) {
    float2 p = float(frame_idx) * 5.588237762451172f + xy;
    float n0 = frac(mad(0.0671105608344078f, p.x, 0.005837149918079376f * p.y));
    if (n0 >= 1.0f) {
        n0 = asfloat(0x3f7fffffu);
    }
    float n1 = frac(52.98291778564453f * n0);
    if (n1 >= 1.0f) {
        n1 = asfloat(0x3f7fffffu);
    }
    return n1;
}

struct PSInput {
    noperspective   float4 pos   : SV_Position;
    linear          float4 col1  : COLOR1;
    linear          float2 tc0   : TEXCOORD0;
    linear          float  tc9   : TEXCOORD9;
    linear          float3 tc1   : TEXCOORD1;
    linear          float4 tc4   : TEXCOORD4;
    linear          float3 tc3   : TEXCOORD3;
    linear          float4 col2  : COLOR2;
    linear          float4 tc10  : TEXCOORD10;
    nointerpolation float4 tc17  : TEXCOORD17;
};

struct PSOutput {
    float4 target0 : SV_Target0;
    float4 target1 : SV_Target1;
    float4 target2 : SV_Target2;
    float4 target3 : SV_Target3;
    float2 target4 : SV_Target4;
};

PSOutput main(PSInput stage_input) {
    PSOutput stage_output = (PSOutput)0;

    uint tbl_A   = ud[2].x;
    uint tbl_B   = ud[2].y;
    uint tbl_C   = ud[2].z;
    uint mat_off = ud[3].z;

    RawView rv_A_ac0 = make_raw(table_entry(tbl_A, 0xac0u));
    RawView rv_B_160 = make_cbv(table_entry(tbl_B, 0x160u));
    RawView rv_B_60  = make_raw(table_entry(tbl_B, 0x60u));
    RawView rv_A_b20 = make_raw(table_entry(tbl_A, 0xb20u));
    RawView rv_B_c0  = make_raw(table_entry(tbl_B, 0xc0u));
    RawView rv_C_0   = make_cbv(table_entry(tbl_C, 0u));
    RawView rv_A_640 = make_raw(table_entry(tbl_A, 0x640u));
    RawView rv_A_6e0 = make_raw(table_entry(tbl_A, 0x6e0u));

    uint4 tex_raws0 = raw_load4(rv_A_ac0, mat_off);
    uint2 tex_raws1 = raw_load2(rv_A_ac0, mat_off + 16u);
    uint tex0_slot = tex_raws0.x & 0x07ffffffu;
    uint tex1_slot = tex_raws0.y & 0x07ffffffu;
    uint tex3_slot = tex_raws0.w & 0x07ffffffu;
    uint tex4_slot = tex_raws1.x & 0x07ffffffu;
    uint tex5_slot = tex_raws1.y & 0x07ffffffu;

    uint mat_id      = raw_load1(rv_B_60, 20u);
    uint cluster_raw = raw_load1(rv_A_b20, mat_id * 48u + 36u);
    uint cluster_off = (cluster_raw & 0xffffu) * 76u;

    float3 cam_pos     = asfloat(cbv_load3(rv_B_160, 192u));
    float3 rel_pos_tc3 = stage_input.tc3 - cam_pos;

    float4 b_c0_16 = asfloat(raw_load4(rv_B_c0, 16u));
    float4 b_c0_32 = asfloat(raw_load4(rv_B_c0, 32u));
    float  b_c0_48 = asfloat(raw_load1(rv_B_c0, 48u));
    float4 b_c0_68 = asfloat(raw_load4(rv_B_c0, 68u));

    float2 ndc = float2(
        mad(2.0f * stage_input.pos.x, b_c0_68.z, -1.0f),
        mad(-2.0f * stage_input.pos.y, b_c0_68.w, 1.0f)
    );
    float3 rel_pos_unproj = stage_input.pos.w * float3(
        mad(b_c0_16.x, ndc.x, mad(b_c0_16.y, ndc.y, b_c0_16.z)),
        mad(b_c0_16.w, ndc.x, mad(b_c0_32.x, ndc.y, b_c0_32.y)),
        mad(b_c0_32.z, ndc.x, mad(b_c0_32.w, ndc.y, b_c0_48))
    );

    uint2 a_640_532 = raw_load2(rv_A_640, 532u);
    uint  a_640_504 = raw_load1(rv_A_640, 504u);
    uint  a_640_548 = raw_load1(rv_A_640, 548u);
    float a_640_232 = asfloat(raw_load1(rv_A_640, 232u));
    float a_640_536 = asfloat(a_640_532.y);

    float shadow_val;
    if ((a_640_532.x & 1u) != 0u) {
        float4 a_640_172 = asfloat(raw_load4(rv_A_640, 172u));
        float2 a_640_188 = asfloat(raw_load2(rv_A_640, 188u));
        uint2  a_640_468 = raw_load2(rv_A_640, 468u);

        float2 sh_uv = float2(
            mad(a_640_172.x, rel_pos_tc3.x, a_640_172.w),
            mad(a_640_172.y, rel_pos_tc3.y, a_640_188.x)
        );
        float sh_z = saturate(mad(a_640_172.z, rel_pos_tc3.z, a_640_188.y));
        float sh_sample = table_tex2d(table_entry(tbl_A, 0x1440u)).Sample(s1, sh_uv).x;

        float h0_lo = f16tof32(a_640_468.x & 0xffffu);
        float h0_hi = f16tof32(a_640_468.x >> 16u);
        float h1_lo = f16tof32(a_640_468.y & 0xffffu);
        float h1_hi = f16tof32(a_640_468.y >> 16u);
        float h2_lo = f16tof32(a_640_504 & 0xffffu);

        float inv_span1 = fix_inf_abs(1.0f / (h1_lo - h1_hi));
        float inv_span0 = fix_inf_abs(1.0f / (h0_lo - h2_lo));
        float atten = saturate(inv_span1 * ((sh_z - sh_sample) - h1_hi));
        float exp_v = exp2((-1.4426950216293335f * atten) * h0_hi);
        shadow_val = saturate(inv_span0 * (exp_v - h2_lo));
    } else {
        float3 a_640_148 = asfloat(raw_load3(rv_A_640, 148u));
        float3 a_640_160 = asfloat(raw_load3(rv_A_640, 160u));

        float2 sh_uv = float2(
            mad(a_640_148.x, rel_pos_tc3.x, a_640_160.x),
            mad(a_640_148.y, rel_pos_tc3.y, a_640_160.y)
        );
        float sh_cmp = saturate(mad(a_640_148.z, rel_pos_tc3.z, a_640_160.z));
        shadow_val = table_tex2d(table_entry(tbl_A, 0x1460u)).SampleCmpLevelZero(s0, sh_uv, sh_cmp);
    }

    // Sample surface textures unconditionally before any discard.
    SamplerState s66 = SamplerDescriptorHeap[66];
    SamplerState s67 = SamplerDescriptorHeap[67];
    SamplerState s75 = SamplerDescriptorHeap[75];
    SamplerState s82 = SamplerDescriptorHeap[82];

    float3 tex0 = heap_tex2d(tex0_slot).Sample(s82, stage_input.tc0).xyz;
    float3 tex1 = heap_tex2d(tex1_slot).Sample(s67, stage_input.tc0).xyz;
    float2 tex4 = heap_tex2d(tex4_slot).Sample(s67, stage_input.tc0).xy;
    float2 tex5 = heap_tex2d(tex5_slot).Sample(s75, stage_input.tc0).xy;

    float2 c_20    = asfloat(cbv_load2(rv_C_0, 32u));
    float  c_40_w  = asfloat(cbv_load4(rv_C_0, 64u).w);
    float4 c_50    = asfloat(cbv_load4(rv_C_0, 80u));
    float  c_60_x  = asfloat(cbv_load1(rv_C_0, 96u));
    float  c_70_y  = asfloat(cbv_load2(rv_C_0, 112u).y);
    float  c_80_y  = asfloat(cbv_load2(rv_C_0, 128u).y);
    float2 c_90_zw = asfloat(cbv_load4(rv_C_0, 144u).zw);
    float3 c_a0    = asfloat(cbv_load3(rv_C_0, 160u));
    float3 c_d0_yzw = asfloat(cbv_load4(rv_C_0, 208u).yzw);
    uint4  c_e0_u  = cbv_load4(rv_C_0, 224u);
    float4 c_e0    = asfloat(c_e0_u);
    float3 c_f0    = asfloat(cbv_load3(rv_C_0, 240u));
    float  c_100_z = asfloat(cbv_load3(rv_C_0, 256u).z);

    float4 tc4_h = f16tof32(f32tof16(stage_input.tc4));
    float3 tc1_h = f16tof32(f32tof16(stage_input.tc1));

    float3 T_norm = tc4_h.xyz * rsqrt(dot(tc4_h.xyz, tc4_h.xyz));
    float3 B_raw  = cross(tc4_h.xyz, tc1_h) * tc4_h.w;
    float3 B_norm = B_raw * rsqrt(dot(B_raw, B_raw));
    float3 N_vert = tc1_h * rsqrt(dot(tc1_h, tc1_h));

    float2 rot_uv = stage_input.tc0;
    if (c_e0_u.w != 0u) {
        float2 sc = turns_sincos(c_e0.w * 0.0027777778450399637f);
        rot_uv = float2(
            mad(sc.y, stage_input.tc0.x, -sc.x * stage_input.tc0.y),
            mad(sc.y, stage_input.tc0.y,  sc.x * stage_input.tc0.x)
        );
    }

    float3 detail_n_packed = float3(0.0f, 0.0f, 0.5f);
    if (!((c_d0_yzw.y == 24.0f) && (c_d0_yzw.z == 24.0f))) {
        float detail_strength = (c_e0.x < 0.0f) ? tex1.x : c_e0.x;
        float2 detail_uv = float2(
            (c_d0_yzw.y * stage_input.tc9) * rot_uv.x,
            (c_d0_yzw.z * stage_input.tc9) * rot_uv.y
        );

        float slice_val = c_e0.y;
        if (c_e0.y < 0.0f) {
            uint3 c_110 = cbv_load3(rv_C_0, 272u);
            uint bit_shift = (uint(16.0f * tex1.y) << 1u) & 31u;
            uint slice_bits = ((c_110.x >> bit_shift) & 3u)
                            | (((c_110.y >> bit_shift) & 3u) << 2u)
                            | (((c_110.z >> bit_shift) & 3u) << 4u);
            slice_val = float(slice_bits);
        }
        float slice_idx = round(trunc(slice_val));

        float3 det_sample;
        if (c_e0.z != 0.0f) {
            float u0 = asfloat(QuadReadLaneAt(asuint(detail_uv.x), 0u));
            float u1 = asfloat(QuadReadLaneAt(asuint(detail_uv.x), 1u));
            float u2 = asfloat(QuadReadLaneAt(asuint(detail_uv.x), 2u));
            float v0 = asfloat(QuadReadLaneAt(asuint(detail_uv.y), 0u));
            float v1 = asfloat(QuadReadLaneAt(asuint(detail_uv.y), 1u));
            float v2 = asfloat(QuadReadLaneAt(asuint(detail_uv.y), 2u));
            float2 ddx_uv = float2(u1 - u0, v1 - v0);
            float2 ddy_uv = float2(u2 - u0, v2 - v0);

            float noise_val = table_tex2darray(table_entry(tbl_A, 0x13c0u)).SampleLevel(
                s66, float3(0.02f * detail_uv, 0.0f), 0.0f).x;
            float n8 = 8.0f * noise_val;
            float n_frac = frac(n8);
            if (n_frac >= 1.0f) {
                n_frac = asfloat(0x3f7fffffu);
            }
            float n_floor = floor(n8);
            float off0 = turns_sincos(n_floor * 0.47746482491493225f).x;
            float off1 = turns_sincos((n_floor + 1.0f) * 0.47746482491493225f).x;

            Texture2DArray<float4> det_tex = heap_tex2darray(tex3_slot);
            float3 sA = det_tex.SampleGrad(s75, float3(detail_uv + off0, slice_idx), ddx_uv, ddy_uv).xyz;
            float3 sB = det_tex.SampleGrad(s75, float3(detail_uv + off1, slice_idx), ddx_uv, ddy_uv).xyz;
            float blend_t = saturate(mad(-0.10000000149011612f, (sA.x + sA.y + sA.z) - (sB.x + sB.y + sB.z), n_frac));
            det_sample = mad(sB - sA, blend_t, sA);
        } else {
            det_sample = heap_tex2darray(tex3_slot).Sample(s75, float3(detail_uv, slice_idx)).xyz;
        }

        float2 det_n_xy = (det_sample.xy * 2.0f - 1.0f) * (c_d0_yzw.x * detail_strength);
        detail_n_packed = float3(
            det_n_xy.x,
            det_n_xy.y,
            mad(det_sample.z - 0.5f, detail_strength, 0.5f)
        );
    }

    float c60_blend = saturate(c_60_x + saturate(-c_90_zw.x));
    bool  has_c60   = (c60_blend > 0.0f);

    float detail_mask = saturate(detail_n_packed.z);
    float micro_scale = mad(mad(detail_mask, 2.0f, -1.0f), c_f0.x, 1.0f);
    float3 micro_tex0 = micro_scale * tex0;

    float rough_lo   = mad(c_f0.y, saturate(mad(detail_n_packed.z, -2.0f, 1.0f)), tex4.y);
    float rough_base = saturate(mad(0.5f * saturate(mad(detail_n_packed.z, 2.0f, -1.0f)), c_f0.z, rough_lo));

    float overlay_z;
    if (0.5f > tex1.z) {
        overlay_z = mad(2.0f * tex1.z, detail_n_packed.z, -tex1.z);
    } else {
        float two_one_minus_z = (1.0f - tex1.z) * 2.0f;
        float inv_dn = 1.0f - detail_n_packed.z;
        float top_base = mad(-2.0f * tex1.z, detail_n_packed.z, 1.0f);
        overlay_z = mad(-two_one_minus_z, inv_dn, top_base);
    }
    float c100_overlay = c_100_z * overlay_z;

    float2 tex5_n = tex5 * 2.0f - 1.0f;
    float rnm_k = (2.0f - dot(tex5_n, detail_n_packed.xy)) * 0.5f;
    float2 comb_xy = mad(rnm_k, tex5_n, detail_n_packed.xy);
    float comb_z = sqrt(max(9.999999747378752e-05f, 1.0f - comb_xy.x * comb_xy.x - comb_xy.y * comb_xy.y));
    float2 comb_xy_scaled = (c_70_y != 1.0f) ? (c_70_y * comb_xy) : comb_xy;

    float3 N_raw = T_norm * comb_xy_scaled.x + B_norm * comb_xy_scaled.y + N_vert * comb_z;
    float3 N = N_raw * rsqrt(dot(N_raw, N_raw));

    float3 c_a0_lin = float3(
        srgb_to_linear_ch(c_a0.x),
        srgb_to_linear_ch(c_a0.y),
        srgb_to_linear_ch(c_a0.z)
    );

    float2 a_6e0_304  = asfloat(raw_load2(rv_A_6e0, 304u));
    float4 a_6e0_312  = asfloat(raw_load4(rv_A_6e0, 312u));
    uint   dither_seed = raw_load1(rv_A_6e0, 1520u);
    float2 a_6e0_1728 = asfloat(raw_load2(rv_A_6e0, 1728u));
    float  b_60_0     = asfloat(raw_load1(rv_B_60, 0u));

    float2 map_uv = a_640_536 * (rel_pos_unproj.xy - cam_pos.xy) + 0.5f;
    float  map_val = table_tex2d(table_entry(tbl_A, 0xc40u)).SampleLevel(s66, map_uv, 0.0f).x;

    float3 V_to_cam = -rel_pos_unproj * rsqrt(dot(rel_pos_unproj, rel_pos_unproj));
    float  NdotV    = dot(N, V_to_cam);
    float  fresnel  = saturate(1.0f - NdotV);
    float  f2       = fresnel * fresnel;
    float  f4       = f2 * f2;
    float  f10      = (f4 * f4) * f2;

    float rough_fresnel = f10 * ((c_50.z + 1.0f) * rough_base - rough_base);
    float roughness = rough_base + rough_fresnel;
    if (c_80_y > 0.0f) {
        float3 N0 = asfloat(QuadReadLaneAt(asuint(N), 0u));
        float3 N1 = asfloat(QuadReadLaneAt(asuint(N), 1u));
        float3 N2 = asfloat(QuadReadLaneAt(asuint(N), 2u));
        float3 dNdx = N1 - N0;
        float3 dNdy = N2 - N0;
        float dN_sq = dot(dNdx, dNdx) + dot(dNdy, dNdy);
        float a_6e0_1568 = asfloat(raw_load1(rv_A_6e0, 1568u));
        float spec_aa = sqrt(min(0.18000000715255737f, (0.15915493667125702f * c_80_y) * dN_sq * (a_6e0_1568 + 1.0f)));
        roughness = saturate(roughness + spec_aa);
    }

    float wet_height = saturate(1.5384615659713745f * (tc1_h.z - a_640_232));
    float wet_grad   = c_40_w * ((tex1.z - 0.4941176474094391f) + c100_overlay);
    float wet_f0     = saturate(mad(c_50.w, 0.03999999910593033f, 0.03999999910593033f));
    float wet_h1     = f16tof32(a_640_548 >> 16u);
    float wet_h0     = f16tof32(a_640_548 & 0xffffu);
    float wet_scale  = 0.5039215683937073f - f16tof32(a_640_504 >> 16u);

    float wet_med = max(min(map_val, wet_h0), min(max(map_val, wet_h0), wet_h1));
    float wetness = (b_60_0 <= 0.0f) ? (wet_med * shadow_val * wet_height * wet_scale) : 0.0f;
    float wet_por = saturate(mad(-10.0f, wetness, 1.0f));
    float wet_out = clamp(mad(-wet_por, c_50.y, wetness), -1.0f, 1.0f);

    float3 vcol_tinted = mad(c_90_zw.y, c_a0_lin - stage_input.col1.xyz, stage_input.col1.xyz);
    float3 lit_rgb     = micro_tex0 * vcol_tinted;
    float  lum         = mad(0.07209999859333038f, lit_rgb.z, mad(0.21250000596046448f, lit_rgb.x, 0.715399980545044f * lit_rgb.y));
    float  tint_w      = c_20.x * stage_input.col2.w;
    float3 out_rgb_base = mad(mad(c_20.y * lum, stage_input.col2.xyz, -lit_rgb), tint_w, lit_rgb);

    float d_atten_inv = (a_6e0_312.z > 0.0f)
        ? (1.0f / (1.0f - sqrt(abs(a_6e0_312.z))))
        : (1.0f - sqrt(abs(a_6e0_312.z)));
    float depth_w_raw = fix_inf_abs(1.0f / (a_6e0_312.y - a_6e0_312.x)) * (stage_input.pos.w - a_6e0_312.x);
    float depth_w = saturate(depth_w_raw);
    float depth_num = (a_6e0_312.w - depth_w) * d_atten_inv;
    float depth_t;
    if (a_6e0_312.w > depth_w) {
        depth_t = (a_6e0_312.w * depth_w) / (depth_num + depth_w);
    } else {
        depth_t = mad((1.0f - a_6e0_312.w) * (depth_w - 1.0f), 1.0f / ((1.0000009536743164f - depth_w) - depth_num), 1.0f);
    }
    depth_t = saturate(depth_t);

    float blend_a = mad(a_6e0_304.y - a_6e0_304.x, depth_t, a_6e0_304.x) * (c_50.x + wet_grad);
    float ndotv_clamped = max(0.1736481785774231f, dot(tc1_h, V_to_cam));
    float wet_coat_raw  = blend_a / ((2.879521369934082f * ndotv_clamped) * a_6e0_304.y);
    float wet_coat_signed = asfloat((asuint(wet_coat_raw) & 0x80000000u) | (asuint(sqrt(abs(wet_coat_raw))) & 0x7fffffffu));

    float ign_dither = ign_noise((dither_seed + 19u) & 63u, stage_input.pos.xy);
    float dither_bias = mad(ign_dither, 0.007843137718737125f, -0.003921568859368563f);

    float2 vel = (stage_input.tc10.xy / stage_input.tc10.w - stage_input.pos.xy) + b_c0_68.xy * 0.5f;

    float inv_l1 = 1.0f / (abs(N.x) + abs(N.y) + abs(N.z));
    float oct_fold = saturate(-N.z * inv_l1);
    float oct_x = mad(N.x, inv_l1, (N.x * inv_l1 >= 0.0f) ? oct_fold : -oct_fold);
    float oct_y = mad(N.y, inv_l1, (N.y * inv_l1 >= 0.0f) ? oct_fold : -oct_fold);
    uint  qx = uint(mad(2047.5f, oct_x, 2047.5f));
    uint  qy = uint(mad(2047.5f, oct_y, 2047.5f));
    uint  oct_packed = (qy << 12u) | qx;

    float max_rgb = max(max(out_rgb_base.x, out_rgb_base.y), out_rgb_base.z);
    float mask_t  = saturate(fix_inf_abs(1.0f / (a_6e0_1728.y - a_6e0_1728.x)) * (max_rgb - a_6e0_1728.x));
    float one_minus_tex4x = saturate(1.0f - tex4.x);

    float3 out_rgb = one_minus_tex4x * out_rgb_base;
    float  t2_k = mad(-mask_t, wet_f0, 1.0f);
    float3 out_t2_rgb = sqrt(1.0f - sqrt(float3(
        mad(tex4.x, -mad(-mask_t, wet_f0, out_rgb_base.x), t2_k),
        mad(tex4.x, -mad(-mask_t, wet_f0, out_rgb_base.y), t2_k),
        mad(tex4.x, -mad(-mask_t, wet_f0, out_rgb_base.z), t2_k)
    )));

    float cutout_alpha = 1.0f;
    RawView rv_A_120 = make_raw(table_entry(tbl_A, 0x120u));
    uint a_120_flags = raw_load1(rv_A_120, 40u);
    if ((a_120_flags & 1u) != 0u) {
        RawView rv_A_320 = make_raw(table_entry(tbl_A, 0x320u));
        uint cluster_flags = raw_load1(rv_A_320, cluster_off + 72u);
        if ((cluster_flags & 16u) == 0u) {
            uint vol_count = raw_load1(rv_A_320, cluster_off);
            if (vol_count > 0u) {
                RawView rv_A_8e0 = make_raw(table_entry(tbl_A, 0x8e0u));
                float dist_thresh = max(0.0f, asfloat(raw_load1(rv_A_120, 32u)));

                for (uint idx = 0u; idx < vol_count && idx < 128u; ++idx) {
                    uint vol_idx = raw_load1(rv_A_320, cluster_off + 4u + idx * 4u);
                    uint vol_off = vol_idx * 84u;

                    uint   bitmask_off = raw_load1(rv_A_8e0, vol_off);
                    float3 m_col0      = asfloat(raw_load3(rv_A_8e0, vol_off + 4u));
                    float4 r16         = asfloat(raw_load4(rv_A_8e0, vol_off + 16u));
                    float4 r32         = asfloat(raw_load4(rv_A_8e0, vol_off + 32u));
                    uint4  r48_u       = raw_load4(rv_A_8e0, vol_off + 48u);
                    float4 r48         = asfloat(r48_u);
                    float4 r64         = asfloat(raw_load4(rv_A_8e0, vol_off + 64u));

                    uint3 dim = uint3(
                        r48_u.y & 1023u,
                        (r48_u.y >> 10u) & 1023u,
                        (r48_u.y >> 20u) & 1023u
                    );
                    float3 box_min   = float3(r48.z, r48.w, r64.x);
                    float3 box_max   = float3(r64.y, r64.z, r64.w);
                    float3 cell_size = (box_max - box_min) / float3(dim);

                    float3 d = rel_pos_tc3 - float3(r16.x, r32.x, r48.x);
                    float3 local_pos = float3(
                        dot(float3(m_col0.x, r16.y, r32.y), d),
                        dot(float3(m_col0.y, r16.z, r32.z), d),
                        dot(float3(m_col0.z, r16.w, r32.w), d)
                    );
                    float3 grid_pos = (local_pos - box_min) / cell_size;

                    float dist;
                    if (all(grid_pos >= 0.0f) && all(grid_pos < float3(dim))) {
                        float3 edge_dist = min(float3(dim) - grid_pos, grid_pos) * cell_size;
                        dist = -min(edge_dist.x, min(edge_dist.y, edge_dist.z));
                    } else {
                        float3 clamped = clamp(grid_pos, 0.0f, float3(dim));
                        dist = length((grid_pos - clamped) * cell_size);
                    }

                    if ((bitmask_off != 0xffffffffu) && (dist <= dist_thresh)) {
                        if (dist <= 0.0f) {
                            int3 cell = int3(floor(grid_pos));
                            float softness = asfloat(raw_load1(rv_A_120, 12u));
                            float occ_sum = 0.0f;
                            float tot_sum = 0.0f;
                            for (int dx = -1; dx <= 1; ++dx) {
                                for (int dy = -1; dy <= 1; ++dy) {
                                    for (int dz = -1; dz <= 1; ++dz) {
                                        int3 vc = cell + int3(dx, dy, dz);
                                        float3 delta = (float3(vc) + 0.5f) - grid_pos;
                                        float arg = saturate(-0.6666666865348816f * (length(delta) - 1.5f));
                                        float lg = log2(arg);
                                        float w = exp2((softness == 0.0f || lg == 0.0f) ? 0.0f : softness * lg);
                                        if (all(uint3(vc) < dim)) {
                                            uint bit_idx = (uint(vc.z) * dim.y + uint(vc.y)) * dim.x + uint(vc.x);
                                            uint word = raw_load1(rv_A_ac0, bitmask_off + ((bit_idx >> 3u) & 536870908u));
                                            if ((word & (1u << (bit_idx & 31u))) != 0u) {
                                                occ_sum += w;
                                            }
                                        }
                                        tot_sum += w;
                                    }
                                }
                            }
                            cutout_alpha = 1.0f - occ_sum / tot_sum;
                        }
                        break;
                    }
                }
            }
        }
    }

    RawView rv_B_20 = make_raw(table_entry(tbl_B, 0x20u));
    uint b_20_32 = raw_load1(rv_B_20, 32u);
    float alpha_val = cutout_alpha * stage_input.tc17.x;
    float dither_thresh = (b_20_32 != 0u) ? (1.0f - alpha_val) : alpha_val;
    float cut_ign = ign_noise((dither_seed + 9u) & 63u, stage_input.pos.xy);
    if (cut_ign > dither_thresh) {
        discard;
        return stage_output;
    }

    stage_output.target0 = float4(out_rgb, has_c60 ? 0.019607843831181526f : 0.0f);
    stage_output.target1 = float4(
        1.0f - roughness,
        float(oct_packed & 255u) * 0.003921568859368563f,
        float((oct_packed >> 8u) & 255u) * 0.003921568859368563f,
        float((oct_packed >> 16u) & 255u) * 0.003921568859368563f
    );
    stage_output.target2 = float4(out_t2_rgb, has_c60 ? c60_blend : 0.5f);
    stage_output.target3 = float4(
        saturate(saturate(wet_coat_signed * 0.5f + 0.5f) + dither_bias),
        saturate(dither_bias + wet_out),
        float(mat_id & 255u) * 0.003921568859368563f,
        float((mat_id >> 8u) & 255u) * 0.003921568859368563f
    );
    stage_output.target4 = vel;
    return stage_output;
}
