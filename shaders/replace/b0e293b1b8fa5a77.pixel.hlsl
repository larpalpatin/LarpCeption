// b0e293b1b8fa5a77, pixel (paired with mesh shader fe660f2d6d57de76).
// Exact native SM 6.6 HLSL replacement:
// - Eliminates WaveReadLaneFirst and redundant quad-sum on uniform wetness mask,
//   IsHelperLane/QuadReadLaneAt quad-liveness check around discard, redundant t252/t253/CBV/RawView
//   lookups (hoisted once at earliest dominating scope), count_iteration counters, and all
//   legacy_mul / FMax / FMin / rcp-isinf zero/NaN select bloat.
// - Preserves exact QuadReadLaneAt ordering for SampleGrad UV derivatives and Specular AA normal
//   derivatives before discard, and exact bit-level constants, signatures, and interpolation modes.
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

Texture2DArray<float4> heap_tex2d_array(uint idx) {
    Texture2DArray<float4> r = ResourceDescriptorHeap[min(idx, VIEW_TITLE_LIMIT)];
    return r;
}

float sin_turns(float turns) {
    float r = turns - trunc(turns);
    float t = (r == 0.0f) ? r : (r - round(r));
    return (abs(t) == 0.5f) ? 0.0f : sin(t * 6.2831854820251465f);
}

float ign_noise(float2 pos_xy, uint frame_idx) {
    float2 p = float(frame_idx) * 5.588237762451172f + pos_xy;
    float ign0 = frac(mad(0.0671105608344078f, p.x, 0.005837149918079376f * p.y));
    if (ign0 >= 1.0f) {
        ign0 = asfloat(0x3f7fffffu);
    }
    float ign1 = frac(52.98291778564453f * ign0);
    if (ign1 >= 1.0f) {
        ign1 = asfloat(0x3f7fffffu);
    }
    return ign1;
}

float3 srgb_to_linear(float3 c) {
    float3 lo = c * 0.07739938050508499f;
    float3 hi = exp2(2.4000000953674316f * log2((c + 0.054999999701976776f) * 0.9478673338890076f));
    return float3(
        (c.x > 0.040449999272823334f) ? hi.x : lo.x,
        (c.y > 0.040449999272823334f) ? hi.y : lo.y,
        (c.z > 0.040449999272823334f) ? hi.z : lo.z
    );
}

struct PSInput {
    noperspective   float4 pos  : SV_Position;
    linear          float4 col1 : COLOR1;
    linear          float2 tc0  : TEXCOORD0;
    linear          float  tc9  : TEXCOORD9;
    linear          float3 tc1  : TEXCOORD1;
    linear          float4 tc4  : TEXCOORD4;
    linear          float3 tc3  : TEXCOORD3;
    linear          float4 col2 : COLOR2;
    linear          float4 tc10 : TEXCOORD10;
    nointerpolation float4 tc17 : TEXCOORD17;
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
    RawView rv_B_1a0 = make_cbv(table_entry(tbl_B, 0x1a0u));
    RawView rv_B_60  = make_raw(table_entry(tbl_B, 0x60u));
    RawView rv_B_e0  = make_raw(table_entry(tbl_B, 0xe0u));
    RawView rv_C_0   = make_cbv(table_entry(tbl_C, 0u));
    RawView rv_A_640 = make_raw(table_entry(tbl_A, 0x640u));
    RawView rv_A_6e0 = make_raw(table_entry(tbl_A, 0x6e0u));
    RawView rv_A_120 = make_raw(table_entry(tbl_A, 0x120u));
    RawView rv_B_20  = make_raw(table_entry(tbl_B, 0x20u));

    uint4 mat_t0 = raw_load4(rv_A_ac0, mat_off);
    uint2 mat_t1 = raw_load2(rv_A_ac0, mat_off + 16u);
    uint tex0_slot = mat_t0.x & 0x07ffffffu;
    uint tex1_slot = mat_t0.y & 0x07ffffffu;
    uint texw_slot = mat_t0.w & 0x07ffffffu;
    uint tex4_slot = mat_t1.x & 0x07ffffffu;
    uint tex5_slot = mat_t1.y & 0x07ffffffu;

    // Unpack f16-quantized TBN vectors and reconstruct tangent/bitangent/normal basis.
    float3 t1_f16 = f16tof32(f32tof16(stage_input.tc1));
    float4 t4_f16 = f16tof32(f32tof16(stage_input.tc4));
    float3 B_raw  = cross(t4_f16.xyz, t1_f16) * t4_f16.w;
    float3 T      = t4_f16.xyz * rsqrt(dot(t4_f16.xyz, t4_f16.xyz));
    float3 B      = B_raw * rsqrt(dot(B_raw, B_raw));
    float3 N_vert = t1_f16 * rsqrt(dot(t1_f16, t1_f16));

    // Reconstruct camera-relative world position from SV_Position.
    float3 cam_pos = asfloat(cbv_load3(rv_B_1a0, 192u));
    float3 pos_rel = stage_input.tc3 - cam_pos;

    float4 e0_r16 = asfloat(raw_load4(rv_B_e0, 16u));
    float4 e0_r32 = asfloat(raw_load4(rv_B_e0, 32u));
    float  e0_r48 = asfloat(raw_load1(rv_B_e0, 48u));
    float4 e0_r68 = asfloat(raw_load4(rv_B_e0, 68u));

    float ndc_x = mad(2.0f * stage_input.pos.x, e0_r68.z, -1.0f);
    float ndc_y = mad(-2.0f * stage_input.pos.y, e0_r68.w, 1.0f);
    float3 cam_rel = stage_input.pos.w * float3(
        mad(e0_r16.x, ndc_x, mad(ndc_y, e0_r16.y, e0_r16.z)),
        mad(e0_r16.w, ndc_x, mad(ndc_y, e0_r32.x, e0_r32.y)),
        mad(e0_r32.z, ndc_x, mad(ndc_y, e0_r32.w, e0_r48))
    );

    // Shadow / attenuation projection sample.
    uint2 a_640_532 = raw_load2(rv_A_640, 532u);
    float shadow_atten;
    if ((a_640_532.x & 1u) != 0u) {
        float4 a172 = asfloat(raw_load4(rv_A_640, 172u));
        float2 a188 = asfloat(raw_load2(rv_A_640, 188u));
        uint2  a468 = raw_load2(rv_A_640, 468u);
        uint   a504 = raw_load1(rv_A_640, 504u);

        float2 s_uv = float2(mad(a172.x, pos_rel.x, a172.w), mad(a172.y, pos_rel.y, a188.x));
        float  s_z  = saturate(mad(a172.z, pos_rel.z, a188.y));
        float  s_val = heap_tex2d(table_entry(tbl_A, 0x1440u)).Sample(s1, s_uv).x;

        float lo_y = f16tof32(a468.y >> 16u);
        float hi_y = f16tof32(a468.y & 0xffffu);
        float t    = saturate(((s_z - s_val) - lo_y) / (hi_y - lo_y));
        float e    = exp2((-1.4426950216293335f * t) * f16tof32(a468.x >> 16u));
        float lo_x = f16tof32(a504 & 0xffffu);
        float hi_x = f16tof32(a468.x & 0xffffu);
        shadow_atten = saturate((e - lo_x) / (hi_x - lo_x));
    } else {
        float  a148 = asfloat(raw_load1(rv_A_640, 148u));
        float  a152 = asfloat(raw_load1(rv_A_640, 152u));
        float  a156 = asfloat(raw_load1(rv_A_640, 156u));
        float  a160 = asfloat(raw_load1(rv_A_640, 160u));
        float2 a164 = asfloat(raw_load2(rv_A_640, 164u));

        float2 s_uv  = float2(mad(a148, pos_rel.x, a160), mad(a152, pos_rel.y, a164.x));
        float  s_cmp = saturate(mad(a156, pos_rel.z, a164.y));
        shadow_atten = heap_tex2d(table_entry(tbl_A, 0x1460u)).SampleCmpLevelZero(s0, s_uv, s_cmp);
    }

    // Load material/environment constants from rv_C_0.
    float2 c_20    = asfloat(cbv_load2(rv_C_0, 32u));
    float  c_40w   = asfloat(cbv_load4(rv_C_0, 64u).w);
    float4 c_50    = asfloat(cbv_load4(rv_C_0, 80u));
    float  c_60x   = asfloat(cbv_load4(rv_C_0, 96u).x);
    float  c_70y   = asfloat(cbv_load4(rv_C_0, 112u).y);
    float  c_80y   = asfloat(cbv_load4(rv_C_0, 128u).y);
    float2 c_90zw  = asfloat(cbv_load4(rv_C_0, 144u).zw);
    float3 c_a0    = asfloat(cbv_load3(rv_C_0, 160u));
    float3 c_d0yzw = asfloat(cbv_load4(rv_C_0, 208u).yzw);
    uint4  c_e0_u  = cbv_load4(rv_C_0, 224u);
    float4 c_e0    = asfloat(c_e0_u);
    float3 c_f0    = asfloat(cbv_load3(rv_C_0, 240u));
    float  c_100z  = asfloat(cbv_load4(rv_C_0, 256u).z);

    // Base material texture samples (before any discard).
    SamplerState s66 = SamplerDescriptorHeap[66];
    SamplerState s67 = SamplerDescriptorHeap[67];
    SamplerState s75 = SamplerDescriptorHeap[75];
    SamplerState s82 = SamplerDescriptorHeap[82];

    float3 tex0 = heap_tex2d(tex0_slot).Sample(s82, stage_input.tc0).xyz;
    float3 tex1 = heap_tex2d(tex1_slot).Sample(s67, stage_input.tc0).xyz;
    float2 tex4 = heap_tex2d(tex4_slot).Sample(s67, stage_input.tc0).xy;
    float2 tex5 = heap_tex2d(tex5_slot).Sample(s75, stage_input.tc0).xy;

    // Optional detail UV rotation.
    float2 uv_rot = stage_input.tc0;
    if (c_e0_u.w != 0u) {
        float turns = c_e0.w * 0.0027777778450399637f;
        float r = turns - trunc(turns);
        float t = (r == 0.0f) ? r : (r - round(r));
        float rad = t * 6.2831854820251465f;
        float s = (abs(t) == 0.5f) ? 0.0f : sin(rad);
        float c = (abs(t) == 0.25f) ? 0.0f : cos(rad);
        uv_rot = float2(
            mad(c, stage_input.tc0.x, -s * stage_input.tc0.y),
            mad(c, stage_input.tc0.y,  s * stage_input.tc0.x)
        );
    }

    // Detail texture array layer (with optional stochastic bombing).
    float2 det_nb_nt = float2(0.0f, 0.0f);
    float  det_b     = 0.5f;
    if (!(c_d0yzw.y == 24.0f && c_d0yzw.z == 24.0f)) {
        float detail_mask = (c_e0.x < 0.0f) ? tex1.x : c_e0.x;
        float2 uv_tile = uv_rot * (c_d0yzw.yz * stage_input.tc9);

        float slice_f = c_e0.y;
        if (c_e0.y < 0.0f) {
            uint3 c_110 = cbv_load3(rv_C_0, 272u);
            uint sh = (uint(16.0f * tex1.y) << 1u) & 31u;
            uint packed = ((c_110.x >> sh) & 3u)
                        | (((c_110.y >> sh) & 3u) << 2u)
                        | (((c_110.z >> sh) & 3u) << 4u);
            slice_f = float(packed);
        }
        float slice = trunc(slice_f);

        Texture2DArray<float4> tex_arr = heap_tex2d_array(texw_slot);
        float3 arr_sample;
        if (c_e0.z == 0.0f) {
            arr_sample = tex_arr.Sample(s75, float3(uv_tile, slice)).xyz;
        } else {
            float2 uv_x0 = asfloat(QuadReadLaneAt(asuint(uv_tile), 0u));
            float2 uv_x1 = asfloat(QuadReadLaneAt(asuint(uv_tile), 1u));
            float2 uv_x2 = asfloat(QuadReadLaneAt(asuint(uv_tile), 2u));
            float2 duv_dx = float2(uv_x1.x - uv_x0.x, uv_x1.y - uv_x0.y);
            float2 duv_dy = float2(uv_x2.x - uv_x0.x, uv_x2.y - uv_x0.y);

            float noise_r = heap_tex2d_array(table_entry(tbl_A, 0x13c0u)).SampleLevel(
                s66, float3(uv_tile * 0.019999999552965164f, 0.0f), 0.0f).x;
            float n8 = 8.0f * noise_r;
            float n_frac = frac(n8);
            if (n_frac >= 1.0f) {
                n_frac = asfloat(0x3f7fffffu);
            }
            float n_floor = floor(n8);
            float off0 = sin_turns(n_floor * 0.47746482491493225f);
            float off1 = sin_turns((n_floor + 1.0f) * 0.47746482491493225f);

            float3 s0_rgb = tex_arr.SampleGrad(s75, float3(uv_tile + off0, slice), duv_dx, duv_dy).xyz;
            float3 s1_rgb = tex_arr.SampleGrad(s75, float3(uv_tile + off1, slice), duv_dx, duv_dy).xyz;
            float sum_diff = (s0_rgb.x + s0_rgb.y + s0_rgb.z) - (s1_rgb.x + s1_rgb.y + s1_rgb.z);
            float blend = saturate(mad(-0.10000000149011612f, sum_diff, n_frac));
            arr_sample = mad(s1_rgb - s0_rgb, blend, s0_rgb);
        }

        float detail_w = c_d0yzw.x * detail_mask;
        det_nb_nt = detail_w * (arr_sample.xy * 2.0f - 1.0f);
        det_b     = mad(arr_sample.z - 0.5f, detail_mask, 0.5f);
    }

    // Blend detail into albedo, roughness, overlay mask, and reoriented normal.
    float det_b_sat = saturate(det_b);
    float det_mul   = mad(mad(det_b_sat, 2.0f, -1.0f), c_f0.x, 1.0f);
    float3 mod_tex0 = det_mul * tex0;

    float rough_mid = saturate(mad(
        0.5f * saturate(mad(det_b, 2.0f, -1.0f)),
        c_f0.z,
        mad(c_f0.y, saturate(mad(det_b, -2.0f, 1.0f)), tex4.y)
    ));

    float det_overlay_lo = mad(2.0f * tex1.z, det_b, -tex1.z);
    float det_overlay_hi = mad(-(2.0f * (1.0f - tex1.z)), 1.0f - det_b, mad(-2.0f * tex1.z, det_b, 1.0f));
    float det_overlay    = mad(det_overlay_hi, (tex1.z >= 0.5f) ? 1.0f : 0.0f, det_overlay_lo);
    float wet_cavity     = c_100z * det_overlay;

    float2 base_tb = tex5.yx * 2.0f - 1.0f; // base_tb.x = tex5.y (B), base_tb.y = tex5.x (T)
    float  rnm_mix = (2.0f - (base_tb.y * det_nb_nt.y + base_tb.x * det_nb_nt.x)) * 0.5f;
    float2 n_tb    = mad(rnm_mix, base_tb, det_nb_nt);
    float  n_z     = sqrt(max(9.999999747378752e-05f, 1.0f - n_tb.x * n_tb.x - n_tb.y * n_tb.y));
    float2 n_tb_s  = (c_70y != 1.0f) ? (c_70y * n_tb) : n_tb;
    float3 N_raw   = n_tb_s.y * T + n_tb_s.x * B + n_z * N_vert;
    float3 N       = N_raw * rsqrt(dot(N_raw, N_raw));

    // Quad normal derivatives before discard so helper lanes remain valid.
    float3 N0 = asfloat(QuadReadLaneAt(asuint(N), 0u));
    float3 N1 = asfloat(QuadReadLaneAt(asuint(N), 1u));
    float3 N2 = asfloat(QuadReadLaneAt(asuint(N), 2u));

    // Tint and color mixing.
    float3 c_a0_lin = srgb_to_linear(c_a0);
    float3 base_rgb = mad(c_90zw.y, c_a0_lin - stage_input.col1.xyz, stage_input.col1.xyz) * mod_tex0;
    float  lum      = mad(0.07209999859333038f, base_rgb.z, mad(0.21250000596046448f, base_rgb.x, 0.715399980545044f * base_rgb.y));
    float  tint_w   = c_20.x * stage_input.col2.w;
    float3 tinted_rgb = mad(mad(c_20.y * lum, stage_input.col2.xyz, -base_rgb), tint_w, base_rgb);

    // View vector, Fresnel roughness, and puddle/wetness delta.
    float3 V_neg = -cam_rel * rsqrt(dot(cam_rel, cam_rel));
    float  NdotV = dot(N, V_neg);
    float  fres  = saturate(1.0f - NdotV);
    float  f2    = fres * fres;
    float  f4    = f2 * f2;
    float  f10   = (f4 * f4) * f2;
    float  rough_base = mad(f10, (c_50.z + 1.0f) * rough_mid - rough_mid, rough_mid);

    float wetness_mask = saturate(c_60x - c_90zw.x);
    bool  wetness_active = wetness_mask > 0.0f;

    float a_6e0_1568 = asfloat(raw_load1(rv_A_6e0, 1568u));
    float roughness = rough_base;
    if (c_80y > 0.0f) {
        float3 dNdx = N1 - N0;
        float3 dNdy = N2 - N0;
        float  dN_sq = dot(dNdx, dNdx) + dot(dNdy, dNdy);
        float  spec_aa = sqrt(min(0.18000000715255737f, (0.15915493667125702f * c_80y * dN_sq) * (a_6e0_1568 + 1.0f)));
        roughness = saturate(rough_base + spec_aa);
    }

    // Wetness / rain puddle accumulation.
    float4 a_6e0_312 = asfloat(raw_load4(rv_A_6e0, 312u));
    float  a_6e0_308 = asfloat(raw_load1(rv_A_6e0, 308u));
    float  a_6e0_304 = asfloat(raw_load1(rv_A_6e0, 304u));
    uint   dither_seed = raw_load1(rv_A_6e0, 1520u);

    float  a_640_232 = asfloat(raw_load1(rv_A_640, 232u));
    uint   a_640_548 = raw_load1(rv_A_640, 548u);
    uint   a_640_468_x = raw_load1(rv_A_640, 468u);
    float  b_60_0    = asfloat(raw_load1(rv_B_60, 0u));

    float2 wet_uv = (cam_rel.xy - cam_pos.xy) * asfloat(a_640_532.y) + 0.5f;
    float  wet_tex = heap_tex2d(table_entry(tbl_A, 0xc40u)).SampleLevel(s66, wet_uv, 0.0f).x;
    float  wet_lo  = f16tof32(a_640_548 & 0xffffu);
    float  wet_hi  = f16tof32(a_640_548 >> 16u);
    float  wet_clamped = max(min(wet_tex, wet_lo), min(max(wet_tex, wet_lo), wet_hi));

    float  wet_height = saturate(1.5384615659713745f * (tex1.z - a_640_232));
    float  wet_scale  = 0.5039215683937073f - f16tof32(a_640_468_x >> 16u);
    float  rain_wet   = (b_60_0 <= 0.0f) ? (wet_clamped * shadow_atten * wet_height * wet_scale) : 0.0f;
    float  wet_delta  = clamp(mad(-saturate(mad(-10.0f, rain_wet, 1.0f)), c_50.y, rain_wet), -1.0f, 1.0f);

    float  wet_sum   = c_50.x + c_40w * ((tex1.z - 0.4941176474094391f) + wet_cavity);

    // Distance curve for target3.x.
    float depth_t = saturate((stage_input.pos.w - a_6e0_312.x) / (a_6e0_312.y - a_6e0_312.x));
    float z_sqrt  = sqrt(abs(a_6e0_312.z));
    float z_bias  = (a_6e0_312.z > 0.0f) ? (1.0f / (1.0f - z_sqrt)) : (1.0f - z_sqrt);
    float e_bias  = (a_6e0_312.w - depth_t) * z_bias;
    float curve_val = (a_6e0_312.w > depth_t)
        ? ((a_6e0_312.w * depth_t) / (e_bias + depth_t))
        : mad((1.0f - a_6e0_312.w) * (depth_t - 1.0f), 1.0f / ((1.0000009536743164f - depth_t) - e_bias), 1.0f);
    float curve_t = saturate(curve_val);

    float ndotv_v_clamped = max(0.17364000380039215f, dot(N_vert, V_neg));
    float target3_den = 2.879520893096924f * ndotv_v_clamped * a_6e0_308;
    float target3_num = mad(a_6e0_308 - a_6e0_304, curve_t, a_6e0_304) * wet_sum;
    float target3_ratio = target3_num / target3_den;
    float target3_signed = asfloat((asuint(target3_ratio) & 0x80000000u) | (asuint(sqrt(abs(target3_ratio))) & 0x7fffffffu));

    float dither_255 = mad(ign_noise(stage_input.pos.xy, (dither_seed + 19u) & 63u), 0.007843137718737125f, -0.003921568859368563f);
    float target3_x = saturate(mad(target3_signed, 0.5f, 0.5f) + dither_255);
    float target3_y = saturate(wet_delta + dither_255);

    // 24-bit octahedral normal packing (12-bit X + 12-bit Y -> 3x 8-bit channels).
    float  inv_l1   = 1.0f / (abs(N.x) + abs(N.y) + abs(N.z));
    float  oct_fold = saturate(-N.z * inv_l1);
    float2 oct_n    = float2(
        mad(N.x, inv_l1, (N.x * inv_l1 >= 0.0f) ? oct_fold : -oct_fold),
        mad(N.y, inv_l1, (N.y * inv_l1 >= 0.0f) ? oct_fold : -oct_fold)
    );
    uint oct_x_u12  = uint(mad(2047.5f, oct_n.x, 2047.5f));
    uint oct_y_u12  = uint(mad(2047.5f, oct_n.y, 2047.5f));
    uint oct_packed = (oct_y_u12 << 12u) | oct_x_u12;

    // Specular reflectance (target2.xyz) and diffuse albedo (target0.xyz).
    float2 a_6e0_1728 = asfloat(raw_load2(rv_A_6e0, 1728u));
    float  max_rgb    = max(tinted_rgb.x, max(tinted_rgb.y, tinted_rgb.z));
    float  max_rgb_t  = saturate((max_rgb - a_6e0_1728.x) / (a_6e0_1728.y - a_6e0_1728.x));
    float  f0_dielec  = saturate(mad(c_50.w, 0.03999999910593033f, 0.03999999910593033f));
    float  f0_t       = f0_dielec * max_rgb_t;
    float3 spec_one_minus = mad(tex4.x, -(tinted_rgb - f0_t), 1.0f - f0_t);
    float3 target2_rgb    = sqrt(1.0f - sqrt(spec_one_minus));
    float3 target0_rgb    = (1.0f - tex4.x) * tinted_rgb;

    // Material ID & velocity.
    uint mat_id = raw_load1(rv_B_60, 20u);
    float2 vel = (stage_input.tc10.xy / stage_input.tc10.w - stage_input.pos.xy) + e0_r68.xy * 0.5f;

    // Voxel volume cutout.
    uint a_120_flags = raw_load1(rv_A_120, 40u);
    float cutout_alpha = 1.0f;
    if ((a_120_flags & 1u) != 0u) {
        RawView rv_A_b20 = make_raw(table_entry(tbl_A, 0xb20u));
        RawView rv_A_320 = make_raw(table_entry(tbl_A, 0x320u));
        uint cluster_raw   = raw_load1(rv_A_b20, mat_id * 48u + 36u);
        uint cluster_off   = (cluster_raw & 0xffffu) * 76u;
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

                    float3 d = pos_rel - float3(r16.x, r32.x, r48.x);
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

    // Final alpha dither & discard.
    uint  b_20_32       = raw_load1(rv_B_20, 32u);
    float ign_9         = ign_noise(stage_input.pos.xy, (dither_seed + 9u) & 63u);
    float alpha_prod    = cutout_alpha * stage_input.tc17.x;
    float dither_thresh = (b_20_32 != 0u) ? (1.0f - alpha_prod) : alpha_prod;

    if (ign_9 > dither_thresh) {
        discard;
        return stage_output;
    }

    stage_output.target0 = float4(target0_rgb, wetness_active ? 0.019607843831181526f : 0.0f);
    stage_output.target1 = float4(
        1.0f - roughness,
        float(oct_packed & 255u) * 0.003921568859368563f,
        float((oct_packed >> 8u) & 255u) * 0.003921568859368563f,
        float((oct_packed >> 16u) & 255u) * 0.003921568859368563f
    );
    stage_output.target2 = float4(target2_rgb, wetness_active ? wetness_mask : 0.5f);
    stage_output.target3 = float4(
        target3_x,
        target3_y,
        float(mat_id & 255u) * 0.003921568859368563f,
        float((mat_id >> 8u) & 255u) * 0.003921568859368563f
    );
    stage_output.target4 = vel;
    return stage_output;
}
