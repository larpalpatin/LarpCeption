// 6318f669e4f17d65, pixel: fullscreen post-process / color-grading / tonemap pass
// (paired with vertex shader 7affbd5bbaa830f3).
// Exact native SM 6.6 HLSL replacement:
// - Eliminates all 12 WaveReadLaneFirst/IsHelperLane ops (all operands are uniform CBVs/literal texels).
// - Eliminates all legacy_mul (a == 0 || b == 0) select bloat and FMax/FMin/med3 NaN/zero select bloat.
// - Hoists t252/t253/CBV/texture/raw-view lookups once at earliest dominating scope and shares the
//   cb+0x250..0x280 falloff calculation between the cb+0x50 overlay and cb+0x260 tint passes.
// - Uses runtime heap constants: HEAP_VIEW_SLOT=HEAP_VIEW_SLOT, VIEW_TITLE_LIMIT=TITLE_LIMIT, NULL_SLOT=NULL_SLOT,
//   SHIFT_MASK=2097151u, MAX_BYTE=2147483584u.

#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);
SamplerState s2 : register(s2, space0);

static const uint SHIFT_MASK       = 2097151u;
static const uint MAX_BYTE         = 2147483584u;

struct RawView {
    ByteAddressBuffer buf;
    uint base;
};

uint table_word(uint tbl_ptr, uint byte_off) {
    return table_lists.Load(min(((tbl_ptr + byte_off) >> 5u) << 2u, MAX_BYTE));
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
    v.base = in_heap ? (word << 4u) : view_shifts.Load(min(min(word, SHIFT_MASK) << 2u, MAX_BYTE));
    return v;
}

uint  cbv_load1(RawView v, uint off) { return v.buf.Load(min(v.base + off, MAX_BYTE)); }
uint4 cbv_load4(RawView v, uint off) { return v.buf.Load4(min(v.base + off, MAX_BYTE)); }
float  cbv_f1(RawView v, uint off) { return asfloat(cbv_load1(v, off)); }
float4 cbv_f4(RawView v, uint off) { return asfloat(cbv_load4(v, off)); }

uint raw_addr(uint base, uint off) {
    uint at = base + off;
    return min((at < base) ? off : at, MAX_BYTE);
}

uint  raw_load1(RawView v, uint off) { return v.buf.Load(raw_addr(v.base, off)); }
uint4 raw_load4(RawView v, uint off) { return v.buf.Load4(raw_addr(v.base, off)); }

Buffer<float4>         heap_buf(uint word)      { Buffer<float4>         r = ResourceDescriptorHeap[min(word, NULL_SLOT)]; return r; }
Texture1D<float4>      heap_tex1d(uint word)    { Texture1D<float4>      r = ResourceDescriptorHeap[min(word, NULL_SLOT)]; return r; }
Texture2D<float4>      heap_tex2d(uint word)    { Texture2D<float4>      r = ResourceDescriptorHeap[min(word, NULL_SLOT)]; return r; }
Texture3D<float4>      heap_tex3d(uint word)    { Texture3D<float4>      r = ResourceDescriptorHeap[min(word, NULL_SLOT)]; return r; }
Texture2DArray<float4> heap_tex2darr(uint word) { Texture2DArray<float4> r = ResourceDescriptorHeap[min(word, NULL_SLOT)]; return r; }

float  max_zero(float x)   { return (x > 0.0f) ? x : 0.0f; }
float3 max_zero3(float3 v) { return float3(max_zero(v.x), max_zero(v.y), max_zero(v.z)); }
float  med3(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }

float adapt_curve(float lum_val, bool use_b0, float4 c400, float4 c380, float c390_x,
                  float4 c3f0, Texture1D<float4> tex_b1c0) {
    float v;
    if (use_b0) {
        v = log2(c400.x / max(9.999999974752427e-07f, lum_val));
        float adj = (asuint(c400.w) == 0u)
            ? med3(tex_b1c0.SampleLevel(s1, (med3(v, c3f0.x, c3f0.y) - c3f0.x) / (c3f0.y - c3f0.x), 0.0f).x, c3f0.z, c3f0.w)
            : c400.z;
        v = mad(c400.y, adj, v);
    } else {
        float l = log2(c380.w + lum_val);
        v = mad(c380.y, 0.6931471824645996f * l, c380.z + mad(c390_x, l, -10.0f));
    }
    return v;
}

float adapt_shape(float x, float4 c420) {
    float m = med3(x, c420.x, c420.y);
    float sgn = (m > 0.0f) ? 1.0f : ((m < 0.0f) ? -1.0f : 0.0f);
    float shifted = c420.z + mad(c420.w * abs(m), sgn, m);
    return med3(shifted, c420.x, c420.y);
}

float eval_curve(float x, float4 c530, float2 c540, float2 c500_yz, Texture1D<float4> lut) {
    if (x < c530.x) return mad(c540.x, x - c530.x, c530.z);
    if (x > c530.y) return mad(c540.y, x - c530.y, c530.w);
    return lut.SampleLevel(s1, mad(c500_yz.x, x, c500_yz.y), 0.0f).x;
}

struct PSInput {
    noperspective float4 pos : SV_Position;
    linear        float4 tc0 : TEXCOORD0;
    linear        float  tc1 : TEXCOORD1;
};

struct PSOutput {
    float4 target0 : SV_Target0;
};

PSOutput main(PSInput stage_input) {
    uint tbl_a = ud[2].x;
    uint tbl_b = ud[2].y;
    float2 uv = stage_input.tc0.xy;
    float tc0_z = stage_input.tc0.z;
    float tc1 = stage_input.tc1;

    RawView cb = make_cbv(table_word(tbl_b, 1344u));
    Texture2D<float4> tex_b80 = heap_tex2d(table_word(tbl_b, 128u));
    Texture2DArray<float4> tex_a2a0 = heap_tex2darr(table_word(tbl_a, 672u));
    uint dither_layer = raw_load1(make_raw(table_word(tbl_a, 192u)), 1520u) & 31u;

    float4 cb_510 = cbv_f4(cb, 1296u);
    bool flag_514 = asuint(cb_510.y) != 0u;

    float4 cb_310 = cbv_f4(cb, 784u);
    float4 cb_290 = cbv_f4(cb, 656u);
    float4 cb_2a0 = cbv_f4(cb, 672u);
    float4 cb_2b0 = cbv_f4(cb, 688u);
    float4 cb_2c0 = cbv_f4(cb, 704u);

    float3 main_tex = heap_tex2d(table_word(tbl_b, 1216u)).Sample(s1, uv).xyz;
    float4 overlay_tex = heap_tex2d(table_word(tbl_b, 320u)).SampleLevel(s2, uv, 0.0f);
    float3 col_pre = mad(1.0f - overlay_tex.w, main_tex, overlay_tex.xyz);

    float  cb_320_x = cbv_f1(cb, 800u);
    float3 tex2 = tex_b80.Load(int3(2, 0, 0)).xyz;
    float4 cb_2d0 = cbv_f4(cb, 720u);
    float4 cb_2e0 = cbv_f4(cb, 736u);
    float4 cb_2f0 = cbv_f4(cb, 752u);
    float4 cb_300 = cbv_f4(cb, 768u);

    // Y-axis screen color grade
    float y_w0 = saturate(cb_290.w + saturate(cb_2c0.y * uv.y));
    float y_w1 = saturate(saturate(cb_2c0.x * saturate(uv.y - cb_2a0.w)) - cb_2b0.w);
    float3 c_y0   = max(cb_320_x, mad(cb_2c0.z, tex2.x, cb_290.xyz));
    float3 c_ymid = max(cb_320_x, mad(cb_2c0.w, tex2.y, cb_2a0.xyz));
    float3 c_y1   = max(cb_320_x, mad(cb_2d0.x, tex2.z, cb_2b0.xyz));
    float3 mid_y  = mad(cb_310.z, mad(c_y1 + c_y0, 0.5f, -c_ymid), c_ymid);
    float3 lo_y   = mad(mid_y - c_y0, y_w0, c_y0);
    float3 hi_y   = mad(c_y1 - mid_y, y_w1, mid_y);
    float3 grade_y = mad(hi_y - lo_y, uv.y, lo_y);

    // X-axis screen color grade
    float3 tex3 = tex_b80.Load(int3(3, 0, 0)).xyz;
    float x_w0 = saturate(cb_2e0.x + saturate(cb_300.z * uv.x));
    float x_w1 = saturate(saturate(cb_300.y * saturate(uv.x - cb_2f0.x)) - cb_300.x);
    float3 c_x0   = max(cb_320_x, mad(cb_310.y, tex3.z, cb_2f0.yzw));
    float3 c_xmid = max(cb_320_x, mad(cb_300.w, tex3.x, cb_2d0.yzw));
    float3 c_x1   = max(cb_320_x, mad(cb_310.x, tex3.y, cb_2e0.yzw));
    float3 mid_x  = mad(cb_310.w, mad(c_x0 + c_xmid, 0.5f, -c_x1), c_x1);
    float3 lo_x   = mad(mid_x - c_xmid, x_w0, c_xmid);
    float3 hi_x   = mad(c_x0 - mid_x, x_w1, mid_x);
    float3 grade_x = mad(hi_x - lo_x, uv.x, lo_x);

    float3 col = col_pre * grade_y * grade_x;

    // Shared falloff for cb+0x50 overlay and cb+0x260 tint
    float4 cb_80  = cbv_f4(cb, 80u);
    float4 cb_608 = cbv_f4(cb, 608u);
    bool has_608w = asuint(cb_608.w) != 0u;
    float falloff_w = 0.0f;
    if (has_608w) {
        float4 cb_592 = cbv_f4(cb, 592u);
        float4 cb_624 = cbv_f4(cb, 624u);
        float4 cb_640 = cbv_f4(cb, 640u);
        float2 d = uv - cb_592.xy;
        float qx = mad(cb_624.y, d.y, cb_624.x * d.x) * cb_592.z;
        float qy = mad(cb_624.w, d.y, cb_624.z * d.x) * cb_592.w;
        float s = max_zero(cb_640.w * mad(qx, qx, mad(qy, qy, -cb_640.x)));
        float w = (1.0f > s)
            ? (1.0f - exp2(-10.0f * s))
            : (0.9980499744415283f + (((s - 1.0f) > 0.0f) ? exp2(10.0f * (s - 2.0f)) : 0.0f));
        falloff_w = cb_608.w * w;
    }

    if (asuint(cb_80.x) != 0u) {
        float blend_80 = saturate(mad(has_608w ? saturate(falloff_w) : 0.0f, cb_80.y, cb_80.x));
        float3 tex_b480 = heap_tex2d(table_word(tbl_b, 1152u)).Sample(s1, uv).xyz;
        col = mad(tex_b480 - col, blend_80, col);
    }

    float exposure = asfloat(raw_load1(make_raw(table_word(tbl_a, 128u)), 0u));
    col *= exposure;
    float lum = mad(0.07209999859333038f, col.z, mad(0.21250000596046448f, col.x, 0.715399980545044f * col.y));

    if (has_608w) {
        col = mad(mad(cb_608.xyz, col, -col), falloff_w, col);
    }

    uint2 upos = uint2(stage_input.pos.xy) & 63u;
    float d_raw = 0.0f;

    // Tonemap + 3D LUT (flag_514) or analytical filmic curve (adap sunk here)
    float3 col_tm;
    if (flag_514) {
        float4 cb_3c0 = cbv_f4(cb, 960u);
        float scale_3c0 = 1.0f;
        if (asuint(cb_3c0.x) != 0u) {
            float2 tex4 = tex_b80.Load(int3(4, 0, 0)).yz;
            float cb_3d0_x = cbv_f1(cb, 976u);
            float log_tc0z = log2(tc0_z);
            float log_lum = log2(9.99999993922529e-09f + lum);
            float log_t4y = log2(9.99999993922529e-09f + tex4.x);
            float log_t4z = log2(9.99999993922529e-09f + tex4.y);
            float u_z = mad(0.96875f * (log_lum - log_t4y), 1.0f / max(9.99999993922529e-09f, log_t4z - log_t4y), 0.015625f);
            float2 s3d = heap_tex3d(table_word(tbl_b, 1184u)).Sample(s1, float3(uv, u_z)).xy;
            float s2d  = heap_tex2d(table_word(tbl_b, 928u)).Sample(s1, uv).x;
            float ratio = (0.0010000000474974513f > s3d.y) ? s2d : (s3d.x / s3d.y);
            float m = mad(cb_3d0_x, s2d - ratio, ratio + log_tc0z);
            float t_pos = 2.473931074142456f + m;
            float slope = (t_pos > 0.0f) ? cb_3c0.z : cb_3c0.y;
            float sum_log = log_tc0z + log_lum;
            scale_3c0 = exp2(mad(slope, t_pos, mad(cb_3c0.w, sum_log - m, -2.473931074142456f - sum_log)));
        }

        float2 cb_40 = cbv_f4(cb, 64u).xy;
        float3 cb_520_xyz = cbv_f4(cb, 1312u).xyz;
        d_raw = mad(tex_a2a0.Load(int4(upos.x, upos.y, dither_layer, 0)).x, 2.0f, -1.0f);
        float2 uv_b4e0 = uv;
        if (asuint(cb_40.y) != 0u) {
            float2 cb_b520_40 = asfloat(cbv_load4(make_cbv(table_word(tbl_b, 1312u)), 64u).xy);
            float d1 = mad(tex_a2a0.Load(int4(upos.y, upos.x, dither_layer, 0)).x, 2.0f, -1.0f);
            uv_b4e0 = mad(cb_b520_40 * cb_40.y, float2(d_raw, d1), uv);
        }
        float3 tex_b4e0 = heap_tex2d(table_word(tbl_b, 1248u)).Sample(s2, uv_b4e0).xyz * exposure;
        float3 c = max_zero3(mad(cb_40.x, tex_b4e0, scale_3c0 * col) * tc0_z);

        if (asuint(cb_520_xyz.y) != 0u) {
            c = cb_520_xyz.x * exp2(cb_510.w * log2(c / cb_520_xyz.x));
        }

        float4 cb_500 = cbv_f4(cb, 1280u);
        if (asuint(cb_500.x) != 0u) {
            float4 cb_530 = cbv_f4(cb, 1328u);
            float2 cb_540 = cbv_f4(cb, 1344u).xy;
            Texture1D<float4> tex_b2c0 = heap_tex1d(table_word(tbl_b, 704u));
            c.x = eval_curve(c.x, cb_530, cb_540, cb_500.yz, tex_b2c0);
            c.y = eval_curve(c.y, cb_530, cb_540, cb_500.yz, tex_b2c0);
            c.z = eval_curve(c.z, cb_530, cb_540, cb_500.yz, tex_b2c0);
        }

        float3 lut_uv = mad(0.06926407665014267f, log2(0.00310505204834044f + c), 0.592205286026001f);
        float3 lut0 = heap_tex3d(table_word(tbl_b, 576u)).SampleLevel(s1, lut_uv, 0.0f).xyz;

        RawView raw_b60 = make_raw(table_word(tbl_b, 96u));
        if (asint(raw_load1(raw_b60, 0u)) >= 1) {
            float4 cb_0 = cbv_f4(cb, 0u);
            float depth_sample = heap_tex2d(table_word(tbl_b, 1024u)).SampleLevel(s0, uv, 0.0f).x;
            float lin_depth = cb_0.z / ((cb_0.w + 1.0f) - depth_sample);

            float3 uv1 = mad(0.9696969985961914f, lut0, 0.01515151560306549f);
            float3 lut1 = heap_tex3d(table_word(tbl_b, 768u)).SampleLevel(s1, uv1, 0.0f).xyz;
            float4 b60_10 = asfloat(raw_load4(raw_b60, 16u));
            float4 b60_20 = asfloat(raw_load4(raw_b60, 32u));
            float2 b60_30 = asfloat(raw_load4(raw_b60, 48u).xy);

            float w1_lo = saturate((lin_depth - b60_10.x) * b60_10.y);
            float w1_hi = saturate(1.0f - b60_10.w * (lin_depth - b60_10.z));
            float w1 = saturate(((b60_10.z > lin_depth) ? w1_lo : w1_hi) + b60_20.x);
            float3 m1 = mad(lut1 - lut0, w1, lut0);

            float3 uv2 = mad(0.9696969985961914f, m1, 0.01515151560306549f);
            float3 lut2 = heap_tex3d(table_word(tbl_b, 192u)).SampleLevel(s1, uv2, 0.0f).xyz;
            float3 tex_b460_rgb = heap_tex2d(table_word(tbl_b, 1120u)).Sample(s1, uv).xyz;
            float lum_b460 = mad(0.0722000002861023f, tex_b460_rgb.z, mad(0.2125999927520752f, tex_b460_rgb.x, 0.7152000069618225f * tex_b460_rgb.y));

            float w2_lo = saturate((lin_depth - b60_20.y) * b60_20.z);
            float w2_hi = saturate(1.0f - b60_30.x * (lin_depth - b60_20.w));
            float w2 = saturate(((b60_20.w > lin_depth) ? w2_lo : w2_hi) + b60_30.y);
            lut0 = mad((lut2 - m1) * w2, lum_b460, m1);
        }

        float inv_z = 1.0f / cb_520_xyz.z;
        float3 uv3 = mad(
            (cb_520_xyz.z - 1.0f) * inv_z,
            mad(0.0714285746216774f, log2(mad(0.18000000715255737f, exp2(14.0f * (-0.4183773100376129f + lut0)), 1.0000000116860974e-07f)), 0.5950866937637329f),
            0.5f * inv_z
        );
        col_tm = heap_tex3d(table_word(tbl_b, 992u)).SampleLevel(s1, uv3, 0.0f).xyz;
    } else {
        bool   cb_410 = cbv_load1(cb, 1040u) != 0u;
        float2 ae = cb_410 ? heap_buf(table_word(tbl_b, 0u)).Load(0u).xy : cbv_f4(cb, 992u).zw;
        float ae_x = saturate(ae.x);
        float ae_y = saturate(ae.y);
        float adap = tc0_z;
        if ((asuint(ae_x) | asuint(ae_y)) != 0u) {
            float4 c400 = 0.0f;
            float4 c380 = 0.0f;
            float  c390_x = 0.0f;
            Texture1D<float4> tex_b1c0 = heap_tex1d(NULL_SLOT);
            if (cb_410) {
                c400 = cbv_f4(cb, 1024u);
                if (asuint(c400.w) == 0u) {
                    tex_b1c0 = heap_tex1d(table_word(tbl_b, 448u));
                }
            } else {
                c380 = cbv_f4(cb, 896u);
                c390_x = cbv_f1(cb, 912u);
            }

            float3 tex_b100 = heap_tex2d(table_word(tbl_b, 256u)).Sample(s1, uv).xyz * exposure;
            float3 cb_430 = cbv_f4(cb, 1072u).xyz;
            float lum_b100 = mad(0.07209999859333038f, tex_b100.z, mad(0.21250000596046448f, tex_b100.x, 0.715399980545044f * tex_b100.y));
            float lum_clamped = med3(lum_b100, cb_430.y, cb_430.z);

            float4 c3f0 = cbv_f4(cb, 1008u);
            float4 c420 = cbv_f4(cb, 1056u);

            float v0 = adapt_shape(adapt_curve(lum_clamped, cb_410, c400, c380, c390_x, c3f0, tex_b1c0), c420);
            float a0 = mad(ae_x, v0 - tc1, tc1);

            float v1 = adapt_shape(adapt_curve(lum, cb_410, c400, c380, c390_x, c3f0, tex_b1c0), c420);
            adap = exp2(mad(ae_y, v1 - a0, a0));
        }

        Buffer<float4> buf_b20 = heap_buf(table_word(tbl_b, 32u));
        float3 tm0 = buf_b20.Load(0).xyz;
        float4 tm1 = buf_b20.Load(1);
        float3 c = max_zero3(col * adap);
        float3 num = mad(mad(c, tm0.x, tm1.x), c, tm1.y);
        float3 den = mad(mad(c, tm0.x, tm0.y), c, tm1.z);
        col_tm = saturate(mad(num, 1.0f / den, -tm1.w) * tm0.z);
        d_raw = mad(tex_a2a0.Load(int4(upos.x, upos.y, dither_layer, 0)).x, 2.0f, -1.0f);
    }

    float4 cb_220 = cbv_f4(cb, 544u);
    if (asuint(cb_220.w) != 0u) {
        float4 cb_210 = cbv_f4(cb, 528u);
        float4 cb_230 = cbv_f4(cb, 560u);
        float4 cb_240 = cbv_f4(cb, 576u);
        float2 d = uv - cb_210.xy;
        float qx = mad(cb_230.y, d.y, cb_230.x * d.x) * cb_210.z;
        float qy = mad(cb_230.w, d.y, cb_230.z * d.x) * cb_210.w;
        float vig_u = saturate(mad(qx, qx, mad(qy, qy, -cb_240.x)) * cb_240.w);
        float vig_w = cb_220.w * heap_tex1d(table_word(tbl_b, 160u)).Sample(s1, vig_u).w;
        bool hdr_out = cb_240.z > 1.0f;
        float3 base_c = hdr_out ? (col_tm / (cb_240.z + col_tm)) : col_tm;
        float3 tgt_c  = hdr_out ? clamp(cb_220.xyz, 0.0f, 0.5f) : cb_220.xyz;
        float3 blended = mad(tgt_c - base_c, vig_w, base_c);
        col_tm = hdr_out ? ((cb_240.z * blended) / max(9.999999974752427e-07f, 1.0f - blended)) : blended;
    }

    RawView cb_b500 = make_cbv(table_word(tbl_b, 1280u));
    if (!flag_514) {
        float  b500_20w = asfloat(cbv_load4(cb_b500, 32u).w);
        float3 b500_30  = asfloat(cbv_load4(cb_b500, 48u).xyz);
        col_tm = select(
            0.0031308000907301903f > col_tm,
            b500_20w * col_tm,
            mad(exp2(b500_30.x * log2(col_tm)), b500_30.y, -b500_30.z)
        );
    }

    // Color adjustment matrix & highlight desaturation
    float4 cb_450 = cbv_f4(cb, 1104u);
    float2 cb_460 = cbv_f4(cb, 1120u).xy;
    float4 cb_480 = cbv_f4(cb, 1152u);

    float3 c1;
    c1.x = mad(0.1606999933719635f,  col_tm.z, mad(0.32440000772476196f, col_tm.y, 0.5149000287055969f  * col_tm.x));
    c1.y = mad(0.06419999897480011f, col_tm.z, mad(0.6704000234603882f,  col_tm.y, 0.2653999924659729f  * col_tm.x));
    c1.z = mad(0.8503999710083008f,  col_tm.z, mad(0.12479999661445618f, col_tm.y, 0.024800000712275505f * col_tm.x));
    float m_y = max_zero(c1.y);
    float m_z = max_zero(c1.z);
    float factor = mad(mad(m_z + m_y, 1.0f / max(0.009999999776482582f, c1.x), 1.0f), 1.3300000429153442f, -1.6799999475479126f) * m_y;
    float lum_inv = 0.03999999910593033f / (0.03999999910593033f + lum);
    float lum_w = saturate(mad(lum_inv, cb_460.x, cb_460.y));
    float3 c_adj = mad(mad(cb_450.w * factor, cb_450.xyz, -col_tm), lum_w, col_tm);

    if (asuint(cb_480.w) != 0u) {
        float4 cb_490 = cbv_f4(cb, 1168u);
        float2 uv_b420 = float2(
            mad(cb_480.z * (uv.x - 0.5f), 1.0f / mad(cb_490.z - cb_490.w, uv.y, cb_490.w), 0.5f - cb_480.x),
            mad(cb_480.z * (uv.y - 0.5f), 1.0f / mad(cb_490.y - cb_490.x, uv.x, cb_490.x), 0.5f - cb_480.y)
        );
        float3 tex_b420 = heap_tex2d(table_word(tbl_b, 1056u)).Sample(s1, uv_b420).xyz;
        c_adj = mad(cb_480.w, tex_b420 - c_adj, c_adj);
    }

    bool flag_b500 = cbv_load4(cb_b500, 0u).w == 0u;
    float3 cb_180 = cbv_f4(cb, 384u).xyz;
    float alpha = mad(0.07209999859333038f, c_adj.z, mad(0.21250000596046448f, c_adj.x, 0.715399980545044f * c_adj.y));

    PSOutput stage_output;
    if (flag_b500) {
        stage_output.target0 = float4(saturate(mad(cb_180, d_raw, c_adj)), saturate(alpha));
    } else {
        float sgn_d = (d_raw > 0.0f) ? 1.0f : ((d_raw < 0.0f) ? -1.0f : 0.0f);
        float d_val = (1.0f - sqrt(1.0f - abs(d_raw))) * sgn_d;
        stage_output.target0 = float4(mad(cb_180, d_val, c_adj), alpha);
    }
    return stage_output;
}
