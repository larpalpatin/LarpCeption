// Optimized replacement for 2809db6c31de483d.compute (CS_GenerateRayBinOffsets),
// ported from ReVIctory (30da7f9b80) to CNF-Larp-shader's Wave32 native ABI:
// 1. Coalesces up to 8 per-element WaveActiveSum + global InterlockedAdd + WavePrefixSum
//    round-trips per wave into ONE single WaveActiveSum + ONE InterlockedAdd + ONE WavePrefixSum
//    per wave.
// 2. Replaces emulated WaveActiveBallot + FirstbitLo leader election with native WaveIsFirstLane().
// 3. Eliminates translated 4096-iteration loop safety counters and redundant handle lookups.
// 4. Native [WaveSize(32)] [numthreads(64, 1, 1)]: each 32-lane host wave reserves its own atomic
//    chunk range independently via gtid.x thread indexing + ud[1].z (Other(260)) group offset.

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

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint group_x = gid.x + ud[1].z;
    uint tid = (group_x << 6u) + gtid.x;
    uint base = ud[1].y;

    Raw params_r = raw_view(list_word(base, 128u));
    ByteAddressBuffer params = ResourceDescriptorHeap[params_r.slot];
    uint2 dims = params.Load2(raw_at(params_r, 144u));
    if (tid >= dims.x * dims.y) {
        return;
    }

    uint stride = params.Load(raw_at(params_r, 500u));
    Buffer<float4> srv_counts = ResourceDescriptorHeap[min(list_word(base, 0u), NULL_SLOT)];
    RWBuffer<float4> uav_chunks = ResourceDescriptorHeap[min(list_word(base, 32u), NULL_SLOT)];
    Raw counter_r = raw_view(list_word(base, 64u));
    RWByteAddressBuffer uav_counter = ResourceDescriptorHeap[counter_r.slot];
    RWBuffer<float4> uav_offsets = ResourceDescriptorHeap[min(list_word(base, 96u), NULL_SLOT)];

    uint cell_base = (tid * stride) << 15u;
    uint idx_base = tid << 3u;

    uint cnt[8];
    uint prefix[8];
    uint chunks[8];
    uint running = 0u;
    uint total_chunks = 0u;

    [unroll]
    for (uint j = 0u; j < 8u; ++j) {
        uint elem = min(idx_base + j, MAX_ELEMENT);
        uint c = asuint(srv_counts[elem].x);
        float f_run = asfloat(running);
        uav_offsets[elem] = float4(f_run, f_run, f_run, f_run);
        cnt[j] = c;
        prefix[j] = running;
        uint n = (c + 31u) >> 5u;
        chunks[j] = n;
        total_chunks += n;
        running += c;
    }

    uint wave_total = WaveActiveSum(total_chunks);
    if (wave_total == 0u) {
        return;
    }

    uint wave_base = 0u;
    if (WaveIsFirstLane()) {
        uav_counter.InterlockedAdd(raw_at(counter_r, 0u), wave_total, wave_base);
    }
    uint out_idx = WaveReadLaneFirst(wave_base) + WavePrefixSum(total_chunks);

    if (total_chunks == 0u) {
        return;
    }

    [unroll]
    for (uint j = 0u; j < 8u; ++j) {
        uint n = chunks[j];
        if (n != 0u) {
            uint last_tag = cnt[j] << 27u;
            uint base_val = cell_base + prefix[j];
            uint last_k = n - 1u;
            [loop]
            for (uint k = 0u; k < n; ++k) {
                uint packed = ((base_val + (k << 5u)) & 0x07FFFFFFu) | ((k == last_k) ? last_tag : 0u);
                float f_packed = asfloat(packed);
                uav_chunks[min(out_idx, MAX_ELEMENT)] = float4(f_packed, f_packed, f_packed, f_packed);
                out_idx += 1u;
            }
        }
    }
}
