// Native SM 6.6 pixel shader replacement for 59b1ba494f18c894
// Preserves exact ISG1/OSG1 signatures, bindings, quad/helper-lane semantics,
// eliminates Wave64 waterfalls/ballots, count_iteration 128 guards, f16 upper-16
// VGPR packing, and duplicate t252/t253/scalar buffer loads.

#include "view_heap_layout.hlsli"
static const uint SHIFT_MASK       = 2097151u;

cbuffer UserData : register(b0, space0) {
    uint4 ud[3];
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

struct PSInput {
    noperspective centroid float4 pos    : SV_Position;
    linear                 float4 tc1    : TEXCOORD1;
    linear                 float4 color1 : COLOR1;
    linear                 float4 tc2    : TEXCOORD2;
    linear                 float4 tc3    : TEXCOORD3;
    linear                 float4 tc4    : TEXCOORD4;
    linear                 float4 tc5    : TEXCOORD5;
    linear                 float3 tc6    : TEXCOORD6;
    nointerpolation        float4 tc7    : TEXCOORD7;
    nointerpolation        uint3  tc8    : TEXCOORD8;
    nointerpolation        float4 tc9    : TEXCOORD9;
    linear                 float3 bary   : SV_Barycentrics;
};

struct PSOutput {
    float4 target0 : SV_Target0;
    float4 target1 : SV_Target1;
    float2 target2 : SV_Target2;
    float  depth   : SV_DepthLessEqual;
};

struct RawView {
    ByteAddressBuffer buf;
    uint base;
};

uint table_entry(uint tbl_base, uint byte_off) {
    return table_lists.Load(((tbl_base + byte_off) >> 5u) << 2u);
}

RawView make_raw(uint word) {
    RawView v;
    bool in_heap = (word >> 31u) != 0u;
    v.buf = ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
    v.base = in_heap ? (word << 4u) : view_shifts.Load(min(word, SHIFT_MASK) << 2u);
    return v;
}

bool quad_any(bool cond) {
    uint bits = cond ? 1u : 0u;
    bits |= QuadReadAcrossX(bits);
    bits |= QuadReadAcrossY(bits);
    return bits != 0u;
}

float quant_f16(float x) {
    return f16tof32(f32tof16(x));
}

void decode_layer_sample(
    float4 t0, float3 t1, float4 t2, float y0_0, float tc6_y, RawView rv_y224,
    out float3 out_n, out float3 out_rgb, out float out_ao, out float out_rough, out float out_spec
) {
    float3 n = mad(t1, 2.0f, -1.0f);
    float n_l1 = abs(n.x) + abs(n.y) + abs(n.z);
    n *= rsqrt(dot(n, n));
    if (n_l1 < f16tof32(1678u)) {
        n = asfloat(rv_y224.buf.Load3(rv_y224.base + 160u));
    }
    float3 ycbcr = float3(t0.z, t2.x - 0.501960814f, t2.y - 0.501960814f);
    float tmp = mad(ycbcr.y, -0.342999995f, ycbcr.x);
    out_rgb = saturate(float3(
        mad(ycbcr.z, 1.39999998f, ycbcr.x),
        mad(ycbcr.z, -0.711000025f, tmp),
        mad(ycbcr.y, 1.76499999f, tmp)
    ));
    out_n = n;
    out_ao = saturate(t0.y * y0_0);
    out_rough = t0.x + tc6_y;
    out_spec = out_ao * out_rough;
}

PSOutput main(PSInput input) {
    PSOutput output = (PSOutput)0;

    uint obj_idx = uint(input.tc9.x);
    uint obj_base = obj_idx * 64u;
    uint mat_idx = uint(int(5.0f * input.tc9.x));

    RawView rv_x480 = make_raw(table_entry(ud[2].x, 480u));

    uint3 slots = rv_x480.buf.Load3(rv_x480.base + mat_idx * 4u);
    Texture2D<float4> tex0 = ResourceDescriptorHeap[NonUniformResourceIndex(min(slots.x, VIEW_TITLE_LIMIT))];
    Texture2D<float4> tex1 = ResourceDescriptorHeap[NonUniformResourceIndex(min(slots.y, VIEW_TITLE_LIMIT))];
    Texture2D<float4> tex2 = ResourceDescriptorHeap[NonUniformResourceIndex(min(slots.z, VIEW_TITLE_LIMIT))];

    float w0 = quant_f16(input.tc7.x);
    float w1 = quant_f16(input.tc7.y);
    float w2 = quant_f16(input.tc7.z);

    float bias0 = mad(quant_f16(1.0f - w0), 3.0f, 1.0f);
    float2 tile0 = float2(input.tc8.x & 7u, input.tc8.x >> 3u);
    float2 uv0 = (saturate(input.tc3.xy) + tile0) * 0.125f;
    float2 samp0 = tex0.SampleBias(s0, uv0, bias0).xy;

    float2 samp1 = 0.0f;
    float2 tile1 = float2(input.tc8.y & 7u, input.tc8.y >> 3u);
    if (0.0f < w1) {
        float bias1 = mad(quant_f16(1.0f - w1), 3.0f, 1.0f);
        float2 uv1 = (saturate(input.tc4.xy) + tile1) * 0.125f;
        samp1 = tex0.SampleBias(s0, uv1, bias1).xy;
    }

    float2 samp2 = 0.0f;
    float2 tile2 = float2(input.tc8.z & 7u, input.tc8.z >> 3u);
    if (0.0f < w2) {
        float bias2 = mad(quant_f16(1.0f - w2), 3.0f, 1.0f);
        float2 uv2 = (saturate(input.tc5.xy) + tile2) * 0.125f;
        samp2 = tex0.SampleBias(s0, uv2, bias2).xy;
    }

    float w_total = mad(w2, samp2.y, mad(w0, samp0.y, w1 * samp1.y));
    bool layer_alive = (quant_f16(w_total) != 0.0f);
    if (!quad_any(layer_alive && !IsHelperLane())) {
        discard;
        return output;
    }

    float t2 = samp2.y * (0.5f - samp2.x);
    float t0 = samp0.y * (0.5f - samp0.x);
    float t1 = samp1.y * (0.5f - samp1.x);
    float blend_num = mad(w2, t2, mad(w0, t0, w1 * t1));
    float blend_den = w_total + f16tof32(1678u);
    float blend_t = clamp(blend_num * (2.0f / blend_den), -1.0f, 1.0f);

    float2 cuv0 = (saturate(mad(blend_t, input.tc3.zw - input.tc3.xy, input.tc3.xy)) + tile0) * 0.125f;
    float4 c0_t0 = tex0.Sample(s0, cuv0);
    float3 c0_t1 = tex1.Sample(s0, cuv0).xyz;
    float4 c0_t2 = tex2.Sample(s0, cuv0);

    RawView rv_y0 = make_raw(table_entry(ud[2].y, 0u));
    float y0_0 = quant_f16(asfloat(rv_y0.buf.Load(rv_y0.base)));
    RawView rv_y224 = make_raw(table_entry(ud[2].y, 224u));

    float3 acc_n, acc_rgb;
    float acc_ao, c0_rough, acc_spec;
    decode_layer_sample(c0_t0, c0_t1, c0_t2, y0_0, input.tc6.y, rv_y224, acc_n, acc_rgb, acc_ao, c0_rough, acc_spec);
    float2 acc_t2zw = c0_t2.zw;
    float acc_t0w = c0_t0.w;

    if (0.0f < input.tc7.y) {
        float2 cuv1 = (saturate(mad(blend_t, input.tc4.zw - input.tc4.xy, input.tc4.xy)) + tile1) * 0.125f;
        float4 c1_t0 = tex0.Sample(s0, cuv1);
        float3 c1_t1 = tex1.Sample(s0, cuv1).xyz;
        float4 c1_t2 = tex2.Sample(s0, cuv1);

        float3 n1, c1_rgb;
        float c1_ao, c1_rough, c1_spec;
        decode_layer_sample(c1_t0, c1_t1, c1_t2, y0_0, input.tc6.y, rv_y224, n1, c1_rgb, c1_ao, c1_rough, c1_spec);

        acc_n = mad(w0, acc_n, n1 * w1);
        acc_rgb = mad(w0, acc_rgb, c1_rgb * w1);
        acc_ao = mad(w0, acc_ao, c1_ao * w1);
        acc_spec = mad(w0, acc_spec, (c1_rough * w1) * c1_ao);
        acc_t2zw = mad(w0, acc_t2zw, c1_t2.zw * w1);
        acc_t0w = mad(w0, acc_t0w, c1_t0.w * w1);
    }

    if (0.0f < input.tc7.z) {
        float2 cuv2 = (saturate(mad(blend_t, input.tc5.zw - input.tc5.xy, input.tc5.xy)) + tile2) * 0.125f;
        float4 c2_t0 = tex0.Sample(s0, cuv2);
        float3 c2_t1 = tex1.Sample(s0, cuv2).xyz;
        float4 c2_t2 = tex2.Sample(s0, cuv2);

        float3 n2, c2_rgb;
        float c2_ao, c2_rough, c2_spec;
        decode_layer_sample(c2_t0, c2_t1, c2_t2, y0_0, input.tc6.y, rv_y224, n2, c2_rgb, c2_ao, c2_rough, c2_spec);

        acc_n = mad(w2, n2, acc_n);
        acc_rgb = mad(w2, c2_rgb, acc_rgb);
        acc_ao = mad(w2, c2_ao, acc_ao);
        acc_spec = mad(w2 * c2_rough, c2_ao, acc_spec);
        acc_t2zw = mad(w2, c2_t2.zw, acc_t2zw);
        acc_t0w = mad(w2, c2_t0.w, acc_t0w);
    }

    float inv_ao = 1.0f / (f16tof32(1678u) + acc_ao);

    RawView rv_x6080 = make_raw(table_entry(ud[2].x, 6080u));
    float4 x6080_32 = asfloat(rv_x6080.buf.Load4(rv_x6080.base + 32u));
    float2 x6080_48 = asfloat(rv_x6080.buf.Load2(rv_x6080.base + 48u));

    RawView rv_x1760 = make_raw(table_entry(ud[2].x, 1760u));
    uint x1760_1520 = rv_x1760.buf.Load(rv_x1760.base + 1520u);

    float turns_raw = input.tc2.y * 0.159154937f;
    float turns_f = turns_raw - trunc(turns_raw);
    float turns = (turns_f == 0.0f) ? turns_f : (turns_f - round(turns_f));
    float rad = turns * 6.28318548f;
    float sin_a = (abs(turns) == 0.5f) ? 0.0f : sin(rad);
    float cos_a = (abs(turns) == 0.25f) ? 0.0f : cos(rad);
    float2 rot_n = float2(acc_n.x * cos_a - acc_n.y * sin_a, acc_n.x * sin_a + acc_n.y * cos_a);

    float k_ao = saturate((input.tc2.x - x6080_48.x) * x6080_48.y);
    float3 rgb = acc_rgb * mad(x6080_32.xyz - 1.0f, k_ao, 1.0f);
    float spec_norm = acc_spec * inv_ao;
    float spec_z = mad(x6080_32.w, k_ao, acc_t2zw.y);

    RawView rv_x0 = make_raw(table_entry(ud[2].x, 0u));
    float3 obj_w36_44 = asfloat(rv_x0.buf.Load3(rv_x0.base + obj_base + 36u));

    float op_ao = 2.0f * saturate(acc_ao - obj_w36_44.x);
    float opacity = obj_w36_44.y * op_ao * (1.0f - input.color1.w);

    float2 p_scaled = floor(input.pos.xy) * 0.333333343f;
    float2 p_frac = min(frac(abs(p_scaled)), 0.99999994f);
    p_frac.x = (p_scaled.x >= -p_scaled.x) ? p_frac.x : -p_frac.x;
    p_frac.y = (p_scaled.y >= -p_scaled.y) ? p_frac.y : -p_frac.y;
    int dither_idx = int(mad(9.0f, p_frac.y, 3.0f * p_frac.x));
    uint dither_val = x1760_1520 + uint(dither_idx);
    uint dither_rem = dither_val - 9u * (dither_val / 9u);
    float dither_cut = (dither_rem != 0u)
        ? (0.100000001f * float((407331666u >> ((dither_rem * 4u + 28u) & 28u)) & 15u))
        : 0.899999976f;
    bool lane_alive = layer_alive && !((1.0f - dither_cut) > opacity);
    if (!quad_any(lane_alive && !IsHelperLane())) {
        discard;
        return output;
    }

    float3 n_final = float3(rot_n.x, rot_n.y, acc_n.z);
    float spec_final = spec_norm;
    if (0.0f < obj_w36_44.z) {
        Texture2D<float4> tex_y192 = ResourceDescriptorHeap[min(table_entry(ud[2].y, 192u), VIEW_TITLE_LIMIT)];
        float2 s_det = tex_y192.SampleLevel(s1, input.tc2.zw, 0.0f).xy;
        float2 w48 = asfloat(rv_x0.buf.Load2(rv_x0.base + obj_base + 48u));

        float sx0 = QuadReadLaneAt(s_det.x, 0u);
        float sx1 = QuadReadLaneAt(s_det.x, 1u);
        float sx2 = QuadReadLaneAt(s_det.x, 2u);
        float sy0 = QuadReadLaneAt(s_det.y, 0u);
        float sy1 = QuadReadLaneAt(s_det.y, 1u);
        float sy2 = QuadReadLaneAt(s_det.y, 2u);

        float dsx_x = sx1 - sx0;
        float dsx_y = sx2 - sx0;
        float dsy_x = sy1 - sy0;
        float dsy_y = sy2 - sy0;

        float cur_4x = saturate(spec_z * 4.0f);
        float2 s_scaled = s_det * (obj_w36_44.z * cur_4x);
        float3 n_pert = float3(
            mad(dsx_x + dsx_y, w48.y, rot_n.x),
            mad(dsy_x + dsy_y, w48.y, rot_n.y),
            acc_n.z
        );
        n_final = n_pert * rsqrt(dot(n_pert, n_pert));
        spec_final = mad(s_scaled.x - s_scaled.y, w48.x, spec_norm);
    }

    if (!lane_alive) {
        discard;
        return output;
    }

    uint obj_w24 = rv_x0.buf.Load(rv_x0.base + obj_base + 24u);
    if (obj_w24 > 16777215u) {
        float luma = mad(rgb.g, 0.715399981f, mad(rgb.r, 0.212500006f, rgb.b * 0.0720999986f));
        rgb = mad(luma * input.color1.xyz - rgb, acc_t0w, rgb);
    }

    float oct_inv = 1.0f / (abs(n_final.x) + abs(n_final.y) + abs(n_final.z));
    float2 oct = n_final.xy * oct_inv;
    if (0.0f >= n_final.z) {
        oct = float2(
            (1.0f - abs(oct.y)) * (oct.x >= 0.0f ? 1.0f : -1.0f),
            (1.0f - abs(oct.x)) * (oct.y >= 0.0f ? 1.0f : -1.0f)
        );
    }

    RawView rv_y128 = make_raw(table_entry(ud[2].y, 128u));
    float2 y128_8 = asfloat(rv_y128.buf.Load2(rv_y128.base + 8u));
    float2 y128_68 = asfloat(rv_y128.buf.Load2(rv_y128.base + 68u));
    float x1760_1324 = asfloat(rv_x1760.buf.Load(rv_x1760.base + 1324u));

    float z_eye = mad(spec_final, input.tc7.w, input.tc2.x);
    float depth_val = min(x1760_1324 * mad(-y128_8.x, 1.0f / z_eye, y128_8.y + 1.0f), input.pos.z);

    float inv_tc1w = 1.0f / input.tc1.w;
    float2 motion = mad(y128_68, 0.5f, mad(input.tc1.xy, inv_tc1w, -input.pos.xy));

    output.target0 = float4(rgb, acc_t2zw.x);
    output.target1 = float4(mad(oct, 0.5f, 0.5f), spec_z, 0.0f);
    output.target2 = motion;
    output.depth = depth_val;
    return output;
}
