// d9fcb8a4425fc59b, pixel (paired with mesh shader df4b2c7798c14c90).
// Exact native SM 6.6 HLSL replacement:
// - Eliminates redundant t252/t253/CBV/RawView lookups (hoisted once at earliest dominating scope),
//   WaveActiveBallot/FirstbitLo/WaveReadLaneAt on uniform jitter, duplicate IGN dither calculation,
//   duplicate c_b0 (offset 176) load, and all legacy_mul / FMax / FMin zero/NaN select bloat.
// - Preserves exact quad-liveness ordering around CalculateLevelOfDetail, texture sampling,
//   QuadReadLaneAt normal derivatives, and discard.
// - Reads camera-relative offset from tbl_B + 0x140u (unlike sibling 43fc2af1f70920f1 at 0x120u).
// - Uses runtime heap constants: HEAP_VIEW_SLOT=HEAP_VIEW_SLOT, VIEW_TITLE_LIMIT=TITLE_LIMIT,
//   NULL_SLOT=NULL_SLOT, SHIFT_MASK=2097151u, MAX_BYTE=2147483584u.

#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0, space0) { uint4 ud[4]; };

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
uint4 cbv_load4(RawView v, uint off) { return v.buf.Load4(min(v.base + off, MAX_BYTE)); }

uint raw_addr(uint base, uint off) {
    uint at = base + off;
    return min((at < base) ? off : at, MAX_BYTE);
}

uint  raw_load1(RawView v, uint off) { return v.buf.Load(raw_addr(v.base, off)); }
uint2 raw_load2(RawView v, uint off) { return v.buf.Load2(raw_addr(v.base, off)); }
uint3 raw_load3(RawView v, uint off) { return v.buf.Load3(raw_addr(v.base, off)); }

Texture2D<float4> heap_tex2d(uint idx) {
    Texture2D<float4> r = ResourceDescriptorHeap[min(idx, VIEW_TITLE_LIMIT)];
    return r;
}

bool quad_any(bool cond) {
    uint b = cond ? 1u : 0u;
    uint m = b
        | QuadReadLaneAt(b, 0u)
        | QuadReadLaneAt(b, 1u)
        | QuadReadLaneAt(b, 2u)
        | QuadReadLaneAt(b, 3u);
    return m != 0u;
}

struct PSInput {
    linear          float  clip0    : SV_ClipDistance0;
    noperspective   float4 pos      : SV_Position;
    nointerpolation uint4  tc0      : TEXCOORD0;
    linear          float4 tc1      : TEXCOORD1;
    linear          float4 tc2      : TEXCOORD2;
    linear          float2 tc4      : TEXCOORD4;
    linear          float2 tc5      : TEXCOORD5;
    linear          float3 tc6      : TEXCOORD6;
    linear          float  tc7      : TEXCOORD7;
    nointerpolation uint   is_front : SV_IsFrontFace;
    linear          float3 bary     : SV_Barycentrics;
};

struct PSOutput {
    float4 target0 : SV_Target0;
    float4 target1 : SV_Target1;
    float2 target2 : SV_Target2;
};

PSOutput main(PSInput stage_input) {
    PSOutput stage_output = (PSOutput)0;

    uint tbl_A   = ud[2].x;
    uint tbl_B   = ud[2].y;
    uint tbl_C   = ud[2].z;
    uint mat_off = ud[3].z;

    RawView rv_A_6e0 = make_raw(table_entry(tbl_A, 0x6e0u));
    uint dither_seed = raw_load1(rv_A_6e0, 1520u);

    uint frame_idx = (dither_seed + 9u) & 63u;
    float2 p_ign = float(frame_idx) * 5.588237762451172f + stage_input.pos.xy;
    float ign0 = frac(mad(0.0671105608344078f, p_ign.x, 0.005837149918079376f * p_ign.y));
    if (ign0 >= 1.0f) {
        ign0 = asfloat(0x3f7fffffu);
    }
    float ign1 = frac(52.98291778564453f * ign0);
    if (ign1 >= 1.0f) {
        ign1 = asfloat(0x3f7fffffu);
    }

    float thresh1 = f16tof32(stage_input.tc0.y >> 16u);
    bool alive = !(ign1 > (thresh1 * thresh1));
    if (!quad_any(alive && !IsHelperLane())) {
        discard;
        return stage_output;
    }

    RawView rv_C_0 = make_cbv(table_entry(tbl_C, 0u));
    uint c_c0_z = cbv_load4(rv_C_0, 192u).z;

    float fade = 1.0f;
    if (c_c0_z != 0u) {
        float2 fade_params = asfloat(raw_load2(rv_A_6e0, 1512u));
        fade = saturate(fade_params.y * (stage_input.pos.w - fade_params.x));
    }
    alive = alive && !(ign1 > fade);
    if (!quad_any(alive && !IsHelperLane())) {
        discard;
        return stage_output;
    }

    // Unpack octahedral normal from tc0.z (2x f16 in [0, 1] -> [-1, 1]).
    float oct_x = mad(f16tof32(stage_input.tc0.z & 0xffffu), 2.0f, -1.0f);
    float oct_y = mad(f16tof32(stage_input.tc0.z >> 16u), 2.0f, -1.0f);
    float oct_z = 1.0f - abs(oct_x) - abs(oct_y);
    float oct_fold_vert = saturate(-oct_z);
    float2 oct_xy_vert = float2(
        oct_x + ((oct_x >= 0.0f) ? -oct_fold_vert : oct_fold_vert),
        oct_y + ((oct_y >= 0.0f) ? -oct_fold_vert : oct_fold_vert)
    );
    float3 N_vert = float3(oct_xy_vert.x, oct_xy_vert.y, oct_z);
    N_vert *= rsqrt(dot(N_vert, N_vert));

    float4 t1_f16 = f16tof32(f32tof16(stage_input.tc1));
    float4 t2_f16 = f16tof32(f32tof16(stage_input.tc2));

    RawView rv_A_ac0 = make_raw(table_entry(tbl_A, 0xac0u));
    RawView rv_B_80  = make_raw(table_entry(tbl_B, 0x80u));
    RawView rv_A_9e0 = make_raw(table_entry(tbl_A, 0x9e0u));
    RawView rv_B_140 = make_raw(table_entry(tbl_B, 0x140u));
    RawView rv_A_640 = make_raw(table_entry(tbl_A, 0x640u));

    uint3 tex_raws = raw_load3(rv_A_ac0, mat_off);
    Texture2D<float4> tex0_res = heap_tex2d(tex_raws.x & 0x07ffffffu);
    Texture2D<float4> tex1_res = heap_tex2d(tex_raws.y & 0x07ffffffu);
    Texture2D<float4> tex2_res = heap_tex2d(tex_raws.z & 0x07ffffffu);

    SamplerState s82 = SamplerDescriptorHeap[82];
    SamplerState s67 = SamplerDescriptorHeap[67];
    float lod = tex0_res.CalculateLevelOfDetail(s82, stage_input.tc5);
    bool lod_le_zero = (0.0f >= lod);

    float2 tex2_xy   = tex2_res.Sample(s67, stage_input.tc5).xy;
    float3 tex1_xyz  = tex1_res.Sample(s67, stage_input.tc5).xyz;
    float4 tex0_xyzw = tex0_res.Sample(s82, stage_input.tc5);

    float2 jitter  = asfloat(raw_load2(rv_B_80, 68u));
    float  inv_tc7 = 1.0f / stage_input.tc7;
    float2 vel     = (stage_input.tc4 * inv_tc7 - stage_input.pos.xy) + jitter * 0.5f;

    float  c_20_w   = asfloat(cbv_load4(rv_C_0, 32u).w);
    float  b_sign   = f16tof32(stage_input.tc0.w >> 16u);
    float3 T_scaled = t2_f16.xyz * c_20_w;
    float3 B_scaled = cross(t2_f16.xyz, t1_f16.xyz) * b_sign * c_20_w;

    float2 n_xy   = tex2_xy * 2.0f - 1.0f;
    float  n_z_sq = max(9.999999747378752e-05f, 1.0f - n_xy.y * n_xy.y - n_xy.x * n_xy.x);
    float  n_z    = asfloat(532487669 + (asint(n_z_sq) >> 1));
    float  front_sign = (stage_input.is_front != 0u) ? 1.0f : -1.0f;
    float3 N_detail   = mad(n_z, front_sign * t1_f16.xyz, mad(T_scaled, n_xy.x, B_scaled * n_xy.y));

    float  a_9e0_24 = asfloat(raw_load1(rv_A_9e0, 24u));
    uint   a_9e0_0  = raw_load1(rv_A_9e0, 0u);
    float4 c_b0     = asfloat(cbv_load4(rv_C_0, 176u));
    float  blend_w  = saturate(t1_f16.w + ((a_9e0_24 >= 0.0f) ? a_9e0_24 : c_b0.x));
    float3 N_blend  = mad(blend_w, N_vert - N_detail, N_detail);
    float3 N        = N_blend * rsqrt(dot(N_blend, N_blend));

    float  c_100_x = asfloat(cbv_load4(rv_C_0, 256u).x);
    float3 V_rel   = asfloat(raw_load3(rv_B_140, 192u)) + stage_input.tc6;
    float3 V       = V_rel * rsqrt(dot(V_rel, V_rel));
    float  NdotV   = -dot(N, V);
    float  fresnel = saturate(1.0f - NdotV);
    float  f2      = fresnel * fresnel;
    float  f4      = f2 * f2;
    float  f10     = (f4 * f4) * f2;
    float  rough0  = saturate(t2_f16.w + tex1_xyz.y);
    float  rough_base = mad(f10, (c_100_x + 1.0f) * rough0 - rough0, rough0);

    float3 vcol_rgb = float3(
        f16tof32(stage_input.tc0.x & 0xffffu),
        f16tof32(stage_input.tc0.x >> 16u),
        f16tof32(stage_input.tc0.y & 0xffffu)
    );

    bool flag_b0 = (a_9e0_0 & 1u) != 0u;
    float3 out_rgb;
    if (flag_b0 && (asuint(c_b0.w) != 0u)) {
        float lum = mad(0.07209999859333038f, tex0_xyzw.z, mad(0.21250000596046448f, tex0_xyzw.x, 0.715399980545044f * tex0_xyzw.y));
        float tint_t = saturate((16.0f * c_b0.w) * lum);
        out_rgb = mad(mad(tint_t, vcol_rgb, -tex0_xyzw.xyz), tex1_xyz.z, tex0_xyzw.xyz);
    } else {
        out_rgb = mad(c_b0.w, vcol_rgb - 1.0f, 1.0f) * tex0_xyzw.xyz;
    }

    float a_640_628 = asfloat(raw_load1(rv_A_640, 628u));
    float alpha_cut = saturate(c_b0.z * tex0_xyzw.w * a_640_628);
    if (alive) {
        if (lod_le_zero) {
            alive = !(ign1 > 2.0f * alpha_cut);
        } else {
            float a_640_12 = asfloat(raw_load1(rv_A_640, 12u));
            alive = !(a_640_12 > alpha_cut);
        }
    }

    // Compute quad normal derivatives before discard so all quad lanes remain active.
    float3 N0 = asfloat(QuadReadLaneAt(asuint(N), 0u));
    float3 N1 = asfloat(QuadReadLaneAt(asuint(N), 1u));
    float3 N2 = asfloat(QuadReadLaneAt(asuint(N), 2u));

    if (!alive) {
        discard;
        return stage_output;
    }

    float3 dNdx = N1 - N0;
    float3 dNdy = N2 - N0;
    float dN_sq = dot(dNdx, dNdx) + dot(dNdy, dNdy);
    float a_6e0_1568 = asfloat(raw_load1(rv_A_6e0, 1568u));
    float spec_aa = sqrt(min(0.18000000715255737f, (0.15915493667125702f * dN_sq) * (a_6e0_1568 + 1.0f)));

    float inv_l1 = 1.0f / (abs(N.x) + abs(N.y) + abs(N.z));
    float oct_fold = saturate(-N.z * inv_l1);
    float2 oct_xy = float2(
        mad(N.x, inv_l1, (N.x * inv_l1 >= 0.0f) ? oct_fold : -oct_fold),
        mad(N.y, inv_l1, (N.y * inv_l1 >= 0.0f) ? oct_fold : -oct_fold)
    ) * 0.5f + 0.5f;

    stage_output.target0 = float4(out_rgb, saturate(1.0f - (rough_base + spec_aa)));
    stage_output.target1 = float4(oct_xy.x, oct_xy.y, 1.0f - tex1_xyz.x, 0.0f);
    stage_output.target2 = vel;
    return stage_output;
}
