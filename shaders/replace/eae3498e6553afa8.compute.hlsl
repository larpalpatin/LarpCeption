// eae3498e6553afa8, compute: cascadeshadows_classify CS_CalcRasterClassificationListCounts (per group of 1024
// items: per class c < 25, the number of valid items whose class mask has bit c; slot 0 stores the 25 totals).
// Hand rewrite (2026-12-09), from our translation decompiled (ay88/from_translation.py, loads fused):
//   - the console emulates 64-lane waves through groupshared: per-wave counts, a serial prefix scan by slot 0,
//     about 1700 group barriers. Only the 25 totals leave the program, so here: one ballot count per wave and class,
//     summed with groupshared atomics into _38[800 + c] (zeroed at entry), one barrier, the same 25 stores;
//   - the 800-dword groupshared clear (only fed the scan) is gone;
//   - raw-offset wrap guards, legacy 0*x guards and the -0 < +0 max/min dropped (rewrite step 1).
// Slot 0 holds the group's lowest item; count and screen bounds both cut from the top, so slot 0 is valid
// whenever any item is (the store condition is unchanged: _398).
// Checked: card (RTX 4090) bit-equal to our translation (2p, o2pbase-r2): 2 random seeds (15 groups), a partial
// count (groups 5+ empty, group 4 partial), an all-invalid count (nothing written), 1500 groups (27k dwords).
// Card time: 15 groups 169 -> 4.1 us; 1500 groups 2018 -> 34.8 us.
#include "view_heap_layout.hlsli"
static bool _3702;
static uint _3720;

ByteAddressBuffer _24 : register(t252, space1);
ByteAddressBuffer _28 : register(t253, space1);
cbuffer _32_34 : register(b0, space0)
{
    float4 _34_m0[2] : packoffset(c0);
};


static uint3 gl_WorkGroupID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
};

groupshared uint _38[961];

ByteAddressBuffer heap_10(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer heap_20(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float> heap_15(uint i) { RWBuffer<float> r = ResourceDescriptorHeap[i]; return r; }

void comp_main()
{
    uint4 _51 = asuint(_34_m0[1u]);
    uint _53 = gl_WorkGroupID.x + _51.z;
    _38[928u] = 0u;
    _38[800u + (WaveGetLaneIndex() % 25u)] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint _65;
    InterlockedAdd(_38[928u], (WaveGetLaneIndex() == 0u) ? 32u : 0u, _65);
    uint _66 = WaveReadLaneFirst(_65);
    uint _69 = (_66 + WaveGetLaneIndex()) % 1024u;
    uint _71 = _51.y;
    uint _74 = (_53 << 10u) + _69;
    uint _88 = asuint(asfloat(_24.Load<uint>((min((((_71 + 96u) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    bool _91 = (_88 >> 31u) != 0u;
    uint _97 = min((_91 ? HEAP_VIEW_SLOT : _88), NULL_SLOT);
    uint _101 = (_91 ? (_88 << 4u) : 0u) >> 2u;
    float3 _112 = asfloat(heap_10(_97).Load3(_101 * 4));
    uint _116 = asuint(_112.y);
    uint _118 = asuint(_112.z);
    precise float _121 = 1.0f / float(_118);
    precise float _123 = 4294966784.0f * _121;
    uint _129 = WaveReadLaneFirst(uint(_123));
    uint _143 = uint((uint64_t(_74) * uint64_t(_129 + uint((uint64_t(_129) * uint64_t((-_118) * _129)) >> 32ull))) >> 32ull);
    uint _145 = _74 - (_143 * _118);
    bool _146 = _118 <= _145;
    uint _148 = _146 ? (_145 - _118) : _145;
    bool _149 = _118 <= _148;
    uint _154 = _146 ? (1u + _143) : _143;
    uint _156 = 1u + _154;
    uint _165 = asuint(asfloat(_24.Load<uint>((min(((_71 >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    bool _167 = (_165 >> 31u) != 0u;
    uint _170 = min((_167 ? HEAP_VIEW_SLOT : _165), NULL_SLOT);
    uint _181 = _167 ? (_165 << 4u) : asuint(asfloat(_28.Load<uint>((min((min(_165, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    uint _182 = 68u + _181;
    uint _191 = 72u + _181;
    bool _205 = (asfloat(heap_10(_170).Load<uint>((_191 >> 2u) * 4 + 0)) > float((_149 ? _156 : _154) << 4u)) ? (!(asfloat(heap_10(_170).Load<uint>((_182 >> 2u) * 4 + 0)) > float((_149 ? (_148 - _118) : _148) << 4u))) : true;
    bool _207 = !_205;
    bool _208 = WaveActiveAnyTrue(_207);
    uint _213 = _66 + WaveGetLaneIndex();
    uint _215 = 929u + (_213 >> 5u);
    uint _217 = _213 & 63u;
    uint _222 = 896u + ((_213 >> 6u) << 1u);
    uint _252;
    uint _253;
    if ((_116 > _74) ? _205 : true)
    {
        _252 = 0u;
        _253 = 0u;
    }
    else
    {
        uint _228 = _207 ? ((_116 << 1u) + _74) : 0u;
        uint _229 = _207 ? 4294967295u : 0u;
        uint _3717;
        uint _3718;
        if (!(!_208))
        {
            _3717 = _207 ? asuint(heap_15(min(asuint(asfloat(_24.Load<uint>((min((((_51.x + 1920u) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0))), NULL_SLOT))[min(_228, 134217727u)].xxxx.x) : 0u;
            _3718 = _229;
        }
        else
        {
            _3717 = _228;
            _3718 = _229;
        }
        _252 = _3717;
        _253 = _3718;
    }
    bool _254 = 4294967295u == _253;
    bool _255 = !_254;
    bool _256 = !_255;
    _38[_215] = uint(WaveActiveAnyTrue(_256));
    GroupMemoryBarrierWithGroupSync();
    uint _262 = 929u + ((_215 - 929u) ^ 1u);
    uint _263 = _38[_215];
    uint _265 = _38[_262];
    GroupMemoryBarrierWithGroupSync();
    if (!((_263 | _265) != 0u))
    {
        return;
    }
    else
    {
        bool _269 = _254 && _256;
        uint _270 = _269 ? 4294967295u : _253;
        uint _272 = _269 ? (1u & _252) : _156;
        uint _273 = _269 ? 4294967295u : _74;
        bool _274 = 1u == _272;
        bool _275 = _274 ? _255 : true;
        bool _276 = _275 || _255;
        bool _277 = !_276;
        bool _281 = _274 && _254;
        bool _282 = _281 && _277;
        uint _303 = _282 ? (1u & (_282 ? (_252 >> 11u) : 0u)) : _272;
        uint _308 = _282 ? (1u & (_282 ? (_252 >> 13u) : 0u)) : 0u;
        uint _311 = _282 ? (2u & _252) : _270;
        bool _312 = 1u == _303;
        uint _315 = _282 ? (1024u & _252) : _273;
        bool _317 = 0u == _311;
        bool _320 = !((_317 ? _275 : true) || _276);
        bool _321 = _312 && _281;
        bool _323 = (_317 && _321) && _320;
        bool _325 = (0u != (_282 ? ((_252 & 16u) | ((asuint(_112.x) >> 8u) & 1u)) : _272)) && ((0u == (_282 ? (512u & _252) : _273)) && _281);
        bool _329 = (1u == (_282 ? (1u & (_282 ? (_252 >> 10u) : _270)) : _270)) && _281;
        uint _332 = _323 ? (_329 ? 15u : (_323 ? (_325 ? 12u : 10u) : _315)) : _315;
        bool _333 = _312 ? false : _281;
        bool _336 = (_317 && _333) && _320;
        uint _340 = _336 ? (_329 ? 6u : (_336 ? (_325 ? 3u : 1u) : _332)) : _332;
        bool _343 = !((_317 || _275) || _276);
        uint _347 = ((_317 ? false : _281) && _343) ? (_340 >> 8u) : _340;
        bool _349 = (_317 ? false : _321) && _343;
        uint _352 = _349 ? (_329 ? 14u : 11u) : _311;
        uint _357 = _349 ? (_325 ? _352 : (_349 ? (9u | _347) : _347)) : _347;
        bool _359 = (_317 ? false : _333) && _343;
        uint _361 = _359 ? (_329 ? 5u : 2u) : _352;
        uint _363 = _359 ? (_325 ? _361 : _357) : _357;
        uint _364 = _282 ? 4294967295u : _361;
        bool _366 = ((0u != (_282 ? (8196u & _252) : _273)) && _281) && _277;
        uint _372 = _366 ? (((_366 ? (_252 >> 6u) : _252) & 1u) | 18u) : _252;
        uint _377 = _366 ? (((1u == _308) && _281) ? (_366 ? (2u + _372) : _364) : _372) : _364;
        uint _385 = _269 ? (((int(4294967295u) < int(_363)) && _254) ? (_269 ? (1u << (_363 & 31u)) : _372) : 0u) : _372;
        bool _386 = 0u == _69;
        uint _390 = _269 ? ((1u << (_377 & 31u)) | _385) : _363;
        uint _393 = _269 ? (((int(4294967295u) < int(_377)) && _254) ? _390 : _385) : _372;
        bool _394 = _386 ? _255 : true;
        bool _397 = _386 && _254;
        bool _398 = _397 && (!(_394 || _255));
        uint _399 = _398 ? 1024u : _390;
        uint _400 = _398 ? 2048u : _377;
        uint _402 = _398 ? 3072u : _303;
        uint _404 = _398 ? 0u : _308;
        // rewrite (2026-12-09): the console counts, per class c < 25, the valid items (_254) with bit c of _393;
        // it emulates 64-lane waves through groupshared (per-wave counts, a serial scan by slot 0, ~1700 barriers)
        // and slot 0 stores the 25 totals when its own item is valid (_398). Here: one ballot count per wave and
        // class into groupshared _38[800 + c] (zeroed at entry), one barrier, the same 25 stores.
        [unroll] for (uint c = 0u; c < 25u; c++)
        {
            uint wn = countbits(WaveActiveBallot(_254 && (((_393 >> c) & 1u) != 0u)).x);
            if (WaveIsFirstLane() && (wn != 0u)) { InterlockedAdd(_38[800u + c], wn); }
        }
        GroupMemoryBarrierWithGroupSync();
        if (_398)
        {
            uint _3341 = asuint(asfloat(_24.Load<uint>((min((((_71 + 64u) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
            uint _3353 = ((_3341 >> 31u) != 0u) ? (_3341 << 4u) : asuint(asfloat(_28.Load<uint>((min((min(_3341, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
            uint _3357 = min(_3341, NULL_SLOT);
            uint ob = (_53 * 100u) + _3353;
            [unroll] for (uint c = 0u; c < 25u; c++) { heap_20(_3357).Store<uint>((min(ob + (c << 2u), 2147483584u) >> 2u) * 4 + 0, _38[800u + c]); }
        }
    }
}

[numthreads(1024, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    comp_main();
}
