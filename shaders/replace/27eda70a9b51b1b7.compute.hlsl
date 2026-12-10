// Optimized replacement for 27eda70a9b51b1b7.compute (DDGI filter: drop 11 64-bit divs, wave-uniform vis skip),
// ported from ReVIctory (ee7e9e4ab2) to CNF-Larp-shader's Wave32 native ABI:
// 1. Eliminates all 11 emulated 35-instruction 64-bit integer divisions, including 3 inside the 7x7x7 inner loop.
// 2. Replaces 8 octahedral 3x3 border-wrap 64-bit divisions with 2-instruction edge tests.
// 3. Hoists neighbor X/Y world positions and 3D Gaussian weights out of inner loops.
// 4. Native [WaveSize(32)] [numthreads(8, 4, 1)] (32 threads = 1 NVIDIA warp).

#include "view_heap_layout.hlsli"

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

cbuffer UserData : register(b0, space0) {
    uint4 ud[2];
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

uint list_word(uint table, uint b) {
    return table_lists.Load(((table + b) >> 5u) << 2u);
}

uint view_shift(uint e) {
    return view_shifts.Load(min(min(e, 2097151u) << 2u, MAX_BYTE));
}

struct Raw {
    uint slot;
    uint shift;
};

Raw raw_view(uint e) {
    Raw r;
    bool placed = (e >> 31u) != 0u;
    r.slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    r.shift = placed ? (e << 4u) : view_shift(e);
    return r;
}

uint raw_at(Raw r, uint off) {
    uint a = off + r.shift;
    return (min(a < r.shift ? off : a, MAX_BYTE) >> 2u) << 2u;
}

static const float W_3D[4] = { 1.0f, 0.9f, 0.75f, 0.45f };

void oct_wrap_1d(int coord, int n, out uint parity, out uint w, out uint inv_w) {
    if (coord < 0) {
        parity = 1u;
        w = uint(n - 1);
        inv_w = 0u;
    } else if (coord >= n) {
        parity = 1u;
        w = 0u;
        inv_w = uint(n - 1);
    } else {
        parity = 0u;
        w = uint(coord);
        inv_w = uint(n - 1 - coord);
    }
}

float2 oct_encode_ea(float dx, float dy, float dz) {
    float ax = abs(dx);
    float ay = abs(dy);
    float t = min(ax, ay) / (max(ax, ay) + asfloat(0x1F800000u));

    float p = asfloat(0xBCCDF082u) * t + asfloat(0x3D2BA368u);
    p = p * t + asfloat(0x3DB4962Eu);
    p = p * t + asfloat(0xBE7D450Eu);
    p = p * t + asfloat(0x3BC9C25Au);
    p = p * t + asfloat(0x3F22DFBEu);

    float phi_norm = (ax < ay)
        ? (asfloat(0x3F7FFFBCu) - p * t)
        : (p * t + asfloat(0x36887C4Bu));

    float r = sqrt(1.0f - abs(dz));
    float u = r * phi_norm;
    float v = r - u;

    float ex = (dz < 0.0f) ? (1.0f - u) : v;
    float ey = (dz < 0.0f) ? (1.0f - v) : u;

    ex = asfloat(asuint(ex) ^ (asuint(dx) & 0x80000000u));
    ey = asfloat(asuint(ey) ^ (asuint(dy) & 0x80000000u));
    return float2(ex * 0.5f + 0.5f, ey * 0.5f + 0.5f);
}

uint pack_rgbe9995(float3 rgb) {
    float r = clamp(rgb.x, 0.0f, 65408.0f);
    float g = clamp(rgb.y, 0.0f, 65408.0f);
    float b = clamp(rgb.z, 0.0f, 65408.0f);
    float m = max(max(asfloat(0x37800000u), r), max(g, b));
    uint shared_exp = (asuint(m) + 125845504u) & 0x7F800000u;
    float bias = asfloat(shared_exp);
    uint ri = asuint(bias + r) & 511u;
    uint gi = asuint(bias + g);
    uint bi = asuint(bias + b);
    return ((shared_exp << 4u) + 268435456u) | (bi << 18u) | (gi << 9u) | ri;
}

void write_probe_with_border(
    RWTexture2D<float4> uav,
    uint bx, uint by, uint n, uint tx, uint ty,
    float4 val
) {
    uint nm1 = n - 1u;
    uav[uint2(bx + 1u + tx, by + 1u + ty)] = val;
    if (tx == 0u) {
        uav[uint2(bx, by + n - ty)] = val;
        if (ty == 0u) {
            uav[uint2(bx + n + 1u, by + n + 1u)] = val;
        }
        if (ty == nm1) {
            uav[uint2(bx + n + 1u, by)] = val;
        }
    }
    if (ty == 0u) {
        uav[uint2(bx + n - tx, by)] = val;
    }
    if (tx == nm1) {
        uav[uint2(bx + n + 1u, by + n - ty)] = val;
        if (ty == nm1) {
            uav[uint2(bx, by)] = val;
        }
        if (ty == 0u) {
            uav[uint2(bx, by + n + 1u)] = val;
        }
    }
    if (ty == nm1) {
        uav[uint2(bx + n - tx, by + n + 1u)] = val;
    }
}

[WaveSize(32)]
[numthreads(8, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint t0 = ud[1].x;
    uint t1 = ud[1].y;
    uint group_x = gid.x + ud[1].z;

    Raw cb_grid_r = raw_view(list_word(t0, 640u));
    ByteAddressBuffer cb_grid = ResourceDescriptorHeap[cb_grid_r.slot];
    Buffer<float4> buf_probe_state = ResourceDescriptorHeap[min(list_word(t0, 1184u), NULL_SLOT)];
    Texture2D<float4> tex_exp = ResourceDescriptorHeap[min(list_word(t0, 1888u), NULL_SLOT)];

    Buffer<float4> buf_active = ResourceDescriptorHeap[min(list_word(t1, 0u), NULL_SLOT)];
    Texture2D<float4> tex_depth = ResourceDescriptorHeap[min(list_word(t1, 64u), NULL_SLOT)];
    Texture2D<float4> tex_rad = ResourceDescriptorHeap[min(list_word(t1, 96u), NULL_SLOT)];
    Raw cb_filter_r = raw_view(list_word(t1, 192u));
    ByteAddressBuffer cb_filter = ResourceDescriptorHeap[cb_filter_r.slot];

    uint2 dims_xz = cb_grid.Load2(raw_at(cb_grid_r, 1032u));
    uint dimX = dims_xz.x;
    uint dimZ = dims_xz.y;
    uint dimXZ = dimX * dimZ;
    uint N = cb_grid.Load(raw_at(cb_grid_r, 1416u));
    int Ni = int(N);

    uint tiles_per_probe = (N * N) >> 5u;
    uint active_idx = group_x / tiles_per_probe;
    uint tile_in_probe = group_x - active_idx * tiles_per_probe;
    uint tiles_x = N >> 3u;
    uint tile_y = tile_in_probe / tiles_x;
    uint tile_x = tile_in_probe - tile_y * tiles_x;

    uint tx = (tile_x << 3u) + ltid.x;
    uint ty = (tile_y << 2u) + ltid.y;

    uint2 active_val = asuint(buf_active[min(active_idx, MAX_ELEMENT)].xy);
    uint w0 = WaveReadLaneFirst(active_val.x);
    uint w1 = WaveReadLaneFirst(active_val.y);
    uint probe_lin = w0 & 0x0FFFFFFFu;
    uint cascade = w0 >> 29u;
    uint atlas_y = w1 >> 7u;
    uint atlas_x = w1 & 127u;

    uint gx = probe_lin / dimXZ;
    uint rem_yz = probe_lin - gx * dimXZ;
    uint gy = rem_yz / dimZ;
    uint gz = rem_yz - gy * dimZ;

    float4 orig_hxy = asfloat(cb_grid.Load4(raw_at(cb_grid_r, 1040u + (cascade << 4u))));
    float half_z = asfloat(cb_grid.Load(raw_at(cb_grid_r, 1132u + (cascade << 4u))));

    float inv_dimX = 1.0f / float(dimX);
    float inv_dimZ = 1.0f / float(dimZ);
    float inv_N = 1.0f / float(N);

    float px_scale = orig_hxy.w * (2.0f * inv_dimX);
    float px_bias_x = orig_hxy.x + orig_hxy.w * (inv_dimX - 1.0f);
    float px_bias_y = orig_hxy.y + orig_hxy.w * (inv_dimX - 1.0f);
    float pz_scale = half_z * (2.0f * inv_dimZ);
    float pz_bias = orig_hxy.z + half_z * (inv_dimZ - 1.0f);

    float3 probe_pos = float3(
        float(gx) * px_scale + px_bias_x,
        float(gy) * px_scale + px_bias_y,
        float(gz) * pz_scale + pz_bias
    );

    // Equal-area octahedral decode for (tx, ty).
    float u = (float(tx) + 0.5f) * (2.0f * inv_N) - 1.0f;
    float v = (float(ty) + 0.5f) * (2.0f * inv_N) - 1.0f;
    float sd = 1.0f - abs(u) - abs(v);
    float r = 1.0f - abs(sd);
    float phi = (r != 0.0f) ? (((abs(v) - abs(u)) / r + 1.0f) * 0.785398185f) : 0.0f;
    float s_phi, c_phi;
    sincos(phi, s_phi, c_phi);
    float dx_dir = (u < 0.0f) ? -abs(c_phi) : abs(c_phi);
    float dy_dir = (v < 0.0f) ? -abs(s_phi) : abs(s_phi);
    float rad_xy = r * sqrt(2.0f - r * r);
    float3 dir = float3(
        dx_dir * rad_xy,
        dy_dir * rad_xy,
        (sd < 0.0f) ? -abs(1.0f - r * r) : abs(1.0f - r * r)
    );

    uint rad_bx = atlas_x * N;
    uint rad_by = atlas_y * N;
    uint pad_bx = atlas_x * (N + 2u);
    uint pad_by = atlas_y * (N + 2u);

    float hit_dist = tex_depth.Load(int3(pad_bx + 1u + tx, pad_by + 1u + ty, 0)).x;
    float clamp_dist = max(abs(hit_dist), 0.001f);
    float3 hit_pos = probe_pos + clamp_dist * dir;

    uint cascade_stride = cb_filter.Load(raw_at(cb_filter_r, 16u));
    uint4 filter_cfg = cb_filter.Load4(raw_at(cb_filter_r, 304u));
    int radius = min(int(filter_cfg.x & 0xFFFFu), 3);
    uint pack_rgbe = filter_cfg.z;

    uint cascade_base = cascade * cascade_stride;
    uint probe_meta = WaveReadLaneFirst(asuint(buf_probe_state[min(cascade_base + probe_lin, MAX_ELEMENT)].x));
    uint probe_group = (probe_meta >> 17u) & 4095u;
    uint probe_flags = probe_meta >> 29u;

    // 3x3 octahedral filter on current probe (zero integer divisions).
    uint py_m1, wy_m1, iwy_m1;
    uint py_0,  wy_0,  iwy_0;
    uint py_p1, wy_p1, iwy_p1;
    oct_wrap_1d(int(ty) - 1, Ni, py_m1, wy_m1, iwy_m1);
    oct_wrap_1d(int(ty),     Ni, py_0,  wy_0,  iwy_0);
    oct_wrap_1d(int(ty) + 1, Ni, py_p1, wy_p1, iwy_p1);

    float3 oct_rgb = tex_rad.Load(int3(rad_bx + tx, rad_by + ty, 0)).xyz;
    float oct_w = 1.0f;

    [unroll]
    for (int ox = -1; ox <= 1; ++ox) {
        uint px_p, wx_p, iwx_p;
        oct_wrap_1d(int(tx) + ox, Ni, px_p, wx_p, iwx_p);
        float w_ox = (ox == 0) ? 1.0f : 0.25f;
        float w_edge = 0.25f * w_ox;

        {
            bool flip = ((px_p ^ py_m1) & 1u) != 0u;
            uint sx = rad_bx + (flip ? iwx_p : wx_p);
            uint sy = rad_by + (flip ? iwy_m1 : wy_m1);
            oct_rgb += w_edge * tex_rad.Load(int3(sx, sy, 0)).xyz;
            oct_w += w_edge;
        }
        if (ox != 0) {
            bool flip = ((px_p ^ py_0) & 1u) != 0u;
            uint sx = rad_bx + (flip ? iwx_p : wx_p);
            uint sy = rad_by + (flip ? iwy_0 : wy_0);
            oct_rgb += w_ox * tex_rad.Load(int3(sx, sy, 0)).xyz;
            oct_w += w_ox;
        }
        {
            bool flip = ((px_p ^ py_p1) & 1u) != 0u;
            uint sx = rad_bx + (flip ? iwx_p : wx_p);
            uint sy = rad_by + (flip ? iwy_p1 : wy_p1);
            oct_rgb += w_edge * tex_rad.Load(int3(sx, sy, 0)).xyz;
            oct_w += w_edge;
        }
    }

    float3 base_rgb = oct_rgb / oct_w;

    float4 exp_cfg = asfloat(cb_filter.Load4(raw_at(cb_filter_r, 176u)));
    float2 exp_ab;
    if (probe_group != 0u) {
        exp_ab = exp_cfg.zw;
    } else if ((probe_flags & 4u) != 0u) {
        exp_ab = asfloat(cb_filter.Load2(raw_at(cb_filter_r, 192u)));
    } else {
        exp_ab = exp_cfg.xy;
    }

    float exp_scale = tex_exp.Load(int3(0, 0, 0)).x * exp_ab.x + exp_ab.y;
    const float3 LUMA_W = float3(asfloat(0x3E59999Au), asfloat(0x3F372474u), asfloat(0x3D93A92Au));
    float w0_tone = 1.0f / (dot(base_rgb, LUMA_W) * exp_scale + 1.0f);

    float3 accum_c = base_rgb * w0_tone;
    float accum_wt = w0_tone;

    // 3D spatial neighborhood filter (zero divisions inside loop).
    if (hit_dist > 0.0f && radius >= 0) {
        float cos_bias = asfloat(cb_filter.Load(raw_at(cb_filter_r, 96u)));
        Buffer<float4> buf_nmeta = ResourceDescriptorHeap[min(list_word(t1, 32u), NULL_SLOT)];

        float inv_step = 1.0f / (clamp_dist * inv_N + 1.0f);
        float cos_min = cos_bias * inv_step;
        float inv_range = 1.0f / (1.0f - cos_min);
        if (isinf(inv_range)) {
            inv_range = abs(inv_range);
        }

        float Nf = float(N);
        uint Nm1 = N - 1u;

        [loop]
        for (int dx = -radius; dx <= radius; ++dx) {
            int nx = int(gx) + dx;
            if (uint(nx) >= dimX) {
                continue;
            }
            float pos_nx = float(nx) * px_scale + px_bias_x;
            float wx = W_3D[abs(dx)];
            uint base_x_lin = uint(nx) * dimXZ;

            [loop]
            for (int dy = -radius; dy <= radius; ++dy) {
                int ny = int(gy) + dy;
                if (uint(ny) >= dimX) {
                    continue;
                }
                float pos_ny = float(ny) * px_scale + px_bias_y;
                float wxy = wx * W_3D[abs(dy)];
                uint base_xy_lin = base_x_lin + uint(ny) * dimZ;

                [loop]
                for (int dz = -radius; dz <= radius; ++dz) {
                    int nz = int(gz) + dz;
                    if (uint(nz) >= dimZ || ((dx | dy | dz) == 0)) {
                        continue;
                    }

                    uint n_meta = WaveReadLaneFirst(asuint(buf_nmeta[min(cascade_base + base_xy_lin + uint(nz), MAX_ELEMENT)].x));
                    uint n_group = (n_meta >> 17u) & 4095u;
                    uint n_flags = n_meta >> 29u;
                    if (n_meta == 0xFFFFFFFFu
                        || (n_flags & 1u) != 0u
                        || n_group != probe_group
                        || ((n_flags ^ probe_flags) & 4u) != 0u) {
                        continue;
                    }

                    float pos_nz = float(nz) * pz_scale + pz_bias;
                    float3 n_pos = float3(pos_nx, pos_ny, pos_nz);

                    // Wave-uniform visibility test between current probe and neighbor probe:
                    // if occluded, skip all per-lane octahedral encode + depth/radiance loads.
                    float3 vec_n = n_pos - probe_pos;
                    float dist_n_sq = dot(vec_n, vec_n);
                    float inv_dist_n = rsqrt(dist_n_sq);
                    float dist_n = dist_n_sq * inv_dist_n;
                    float3 dir_n = vec_n * inv_dist_n;

                    float2 uv_vis = oct_encode_ea(dir_n.x, dir_n.y, dir_n.z);
                    uint v_tx = uint(uv_vis.x * Nf);
                    uint v_ty = uint(uv_vis.y * Nf);
                    float cur_vis = tex_depth.Load(int3(pad_bx + 1u + v_tx, pad_by + 1u + v_ty, 0)).x;
                    if (!(cur_vis > dist_n)) {
                        continue;
                    }

                    uint n_ax = n_meta & 127u;
                    uint n_ay = (n_meta >> 7u) & 1023u;

                    float3 vec_hit = hit_pos - n_pos;
                    float3 dir_hit = vec_hit * rsqrt(dot(vec_hit, vec_hit));

                    float2 uv_hit = oct_encode_ea(dir_hit.x, dir_hit.y, dir_hit.z);
                    uint n_tx = min(uint(uv_hit.x * Nf), Nm1);
                    uint n_ty = min(uint(uv_hit.y * Nf), Nm1);

                    float n_depth = tex_depth.Load(int3(n_ax * (N + 2u) + 1u + n_tx, n_ay * (N + 2u) + 1u + n_ty, 0)).x;
                    if (n_depth > 0.0f) {
                        float3 n_rad = tex_rad.Load(int3(n_ax * N + n_tx, n_ay * N + n_ty, 0)).xyz;
                        float3 est_vec = vec_n + n_depth * dir_hit;
                        float3 est_dir = est_vec * rsqrt(dot(est_vec, est_vec));
                        float cos_a = dot(est_dir, dir);
                        float w_ang = saturate((cos_a - cos_min) * inv_range);
                        float w_spatial = wxy * W_3D[abs(dz)] * w_ang;
                        float w_final = w_spatial / (dot(n_rad, LUMA_W) * exp_scale + 1.0f);
                        accum_wt += w_final;
                        accum_c += n_rad * w_final;
                    }
                }
            }
        }
    }

    float3 out_rgb = (accum_wt > 0.0f) ? (accum_c / accum_wt) : accum_c;

    if (pack_rgbe != 0u) {
        RWTexture2D<float4> uav_rgbe = ResourceDescriptorHeap[min(list_word(t1, 160u), NULL_SLOT)];
        float f_p = asfloat(pack_rgbe9995(out_rgb));
        write_probe_with_border(uav_rgbe, pad_bx, pad_by, N, tx, ty, float4(f_p, f_p, f_p, f_p));
    } else {
        RWTexture2D<float4> uav_rgba = ResourceDescriptorHeap[min(list_word(t1, 128u), NULL_SLOT)];
        write_probe_with_border(uav_rgba, pad_bx, pad_by, N, tx, ty, float4(out_rgb, 0.0f));
    }
}
