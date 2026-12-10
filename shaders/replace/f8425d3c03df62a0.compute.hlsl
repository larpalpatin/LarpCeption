// larp-build: -enable-16bit-types
// f8425d3c03df62a0.compute: compute_graph_ops CS_MatMulAlignedOperation, hand-written with native fp16
// rwbench (calcr/rwbench, manifest progs/f8425d3c03df62a0.toml) 2026-12-09, RTX 4090: exact vs 2p on main 256^3, ragged
// 200x100x192, chunk (K 600, chunk 2), empty chunk, big (range 60, overflow to inf/NaN); edge-lane check PASS;
// 2p deterministic. Console reference (gfx10i, main): 2p and this both 2 dwords off (f32 fma then round).
// Card time main 4x4 groups: 2p 273.4 us, this 17.4 us (empty 1.0). SASS 7528 -> 568, regs 128 -> 47.
// (needs -enable-16bit-types).
//
// What the title computes (console ISA, read 2026-12-09):
//   C[M x N] += A[M x K] * B[K x N], all half, row-major, accessed as half4 elements of typed buffers
//   (A table entry 2, B entry 0, C entry 1; our translation binds them as uint4 views holding f16 bits).
//   Record at +16: M, K, N, chunk. This dispatch adds the k range [chunk*256, min(chunk*256 + 256, K)).
//   Record dwords 0/1/2: C/A/B element offsets in units of 8 halves.
//   Group 16x16 = one 64x64 tile of C (rows: group x, columns: group y); a thread owns 4 rows x 4 columns.
//   K in steps of 64 through LDS: A tile 64 rows x 64 k, B tile 64 k x 64 columns; out-of-range half4s load 0.
//   Per 4 k (k0..k3), per output, in f16 with the console's order and roundings:
//       acc = (fma(a0, b0, a1*b1) + fma(a2, b2, a3*b3)) + acc
//   (v_pk_mul_f16 / v_pk_fma_f16 / v_add_f16 hi+lo / v_add_f16), then C = C + acc (v_pk_add_f16) where
//   row < M and column < N (column groups of 4 are aligned).
// Our translation (2p) emulates each f16 op as an f32 op plus an integer round-to-nearest-even (about 20
// instructions each). h2: the same f32 op, then one hardware f32 -> f16 conversion (RNE), all `precise` so no
// compiler or driver may reorder or fuse (h1, plain half math, came back reassociated: 9,479 of 65,536 equal).
// f16 add and mul through f32 equal the native f16 op (24 >= 2 * 11 + 2 bits: double rounding is innocuous);
// the fma (exact f32 product + addend, rounded in f32, then to f16) is 2p's, which can round twice where the
// console rounds once (2 of 65,536 outputs in the main case, 2p and console-order simulation).
// Descriptor and record fetches, the null-descriptor path and the index clamps are kept as 2p has them.
#include "view_heap_layout.hlsli"
ByteAddressBuffer _21 : register(t252, space1);
cbuffer _26_28 : register(b0, space0)
{
    float4 _28_m0[2] : packoffset(c0);
};

static uint _115;
groupshared uint2 sA[1024];   // A tile: [row 0..63][k/4 0..15], half4 as uint2
groupshared uint2 sB[1024];   // B tile: [k 0..63][column/4 0..15]

uint heapIndex(uint tableBase, uint entry)
{
    return min(_21.Load<uint>(min((((tableBase + entry * 32u) >> 5u) << 2u), 2147483584u)), NULL_SLOT);
}

half4 h4(uint4 v) { return asfloat16(uint16_t4(v)); }
uint2 pk(uint4 v) { return uint2((v.x & 0xffffu) | (v.y << 16u), (v.z & 0xffffu) | (v.w << 16u)); }
half4 uh(uint2 p) { return asfloat16(uint16_t4(uint16_t(p.x), uint16_t(p.x >> 16u), uint16_t(p.y), uint16_t(p.y >> 16u))); }

// one 4-k step for 4 columns, the console's order: acc = (fma(a0, b0, a1*b1) + fma(a2, b2, a3*b3)) + acc
half4 step4(float4 a, float4 b0, float4 b1, float4 b2, float4 b3, half4 acc)
{
    precise float4 p1 = a.y * b1;                    // exact in f32
    precise float4 p3 = a.w * b3;
    precise float4 lo = a.x * b0 + (float4)(half4)p1; // a.x * b0 exact; one f32 rounding = f32 fma
    precise float4 hi = a.z * b2 + (float4)(half4)p3;
    precise float4 s = (float4)(half4)lo + (float4)(half4)hi;
    precise float4 t = (float4)(half4)s + (float4)acc;
    return (half4)t;
}

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint tb = asuint(_28_m0[1u]).x;
    uint rv = _21.Load<uint>(min((((tb + 96u) >> 5u) << 2u), 2147483584u));
    bool nul = (rv >> 31u) != 0u;
    uint ro = nul ? (rv << 4u) : 0u;
    uint rh = min(nul ? HEAP_VIEW_SLOT : rv, NULL_SLOT);
    ByteAddressBuffer rec = ResourceDescriptorHeap[rh];
    uint4 dims = rec.Load4(((ro + 16u) >> 2u) * 4);
    uint M = dims.x, K = dims.y, N = dims.z;
    uint kb0 = dims.w << 8u;
    uint kend = min(kb0 + 256u, K);
    uint offC = rec.Load<uint>((ro >> 2u) * 4) << 3u;
    uint offA = rec.Load<uint>(((ro >> 2u) + 1u) * 4) << 3u;
    uint offB = rec.Load<uint>(((ro >> 2u) + 2u) * 4) << 3u;

    uint lx = lid.x, ly = lid.y;
    uint m0 = (gid.x << 6u) + (ly << 2u);   // this thread's 4 rows
    uint n0 = (gid.y << 6u) + (lx << 2u);   // this thread's 4 columns

    half4 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    if (kb0 < kend)
    {
        RWBuffer<uint4> Av = ResourceDescriptorHeap[heapIndex(tb, 2u)];
        RWBuffer<uint4> Bv = ResourceDescriptorHeap[heapIndex(tb, 0u)];
        for (uint kb = kb0; kb < kend; kb += 64u)
        {
            // A: rows m0+j, k kb+lx*4..+3 -> sA[(ly*4+j)*16 + lx]
            uint ka = kb + (lx << 2u);
            [unroll] for (uint j = 0u; j < 4u; j++)
            {
                uint r = m0 + j;
                uint2 v = 0u;
                if (!((K <= ka) || (M <= r)))
                    v = pk(Av[min((ka + K * r + offA) >> 2u, 134217727u)]);
                sA[(((ly << 2u) + j) << 4u) + lx] = v;
            }
            // B: k rows kb+ly*4+j, columns n0..n0+3 -> sB[(ly*4+j)*16 + lx]
            [unroll] for (uint j2 = 0u; j2 < 4u; j2++)
            {
                uint k = kb + (ly << 2u) + j2;
                uint2 v = 0u;
                if (!((K <= k) || (N <= n0)))
                    v = pk(Bv[min((k * N + n0 + offB) >> 2u, 134217727u)]);
                sB[(((ly << 2u) + j2) << 4u) + lx] = v;
            }
            GroupMemoryBarrierWithGroupSync();
            [loop] for (uint kq = 0u; kq < 16u; kq++)
            {
                uint kk = kq << 2u;
                float4 b0 = uh(sB[((kk + 0u) << 4u) + lx]);
                float4 b1 = uh(sB[((kk + 1u) << 4u) + lx]);
                float4 b2 = uh(sB[((kk + 2u) << 4u) + lx]);
                float4 b3 = uh(sB[((kk + 3u) << 4u) + lx]);
                acc0 = step4(uh(sA[(((ly << 2u) + 0u) << 4u) + kq]), b0, b1, b2, b3, acc0);
                acc1 = step4(uh(sA[(((ly << 2u) + 1u) << 4u) + kq]), b0, b1, b2, b3, acc1);
                acc2 = step4(uh(sA[(((ly << 2u) + 2u) << 4u) + kq]), b0, b1, b2, b3, acc2);
                acc3 = step4(uh(sA[(((ly << 2u) + 3u) << 4u) + kq]), b0, b1, b2, b3, acc3);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (N <= n0)
        return;
    RWBuffer<uint4> Cv = ResourceDescriptorHeap[heapIndex(tb, 1u)];
    half4 acc[4] = { acc0, acc1, acc2, acc3 };
    [unroll] for (uint i = 0u; i < 4u; i++)
    {
        uint r = m0 + i;
        if (r < M)
        {
            uint ci = min((offC + (N * r + n0)) >> 2u, 134217727u);
            precise float4 cs = (float4)h4(Cv[ci]) + (float4)acc[i];
            half4 c = (half4)cs;
            Cv[ci] = uint4(asuint16(c));
        }
    }
}
