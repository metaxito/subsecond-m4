// DFlash2 overlay drafter kernels for Qwen4-35B-A3B (5-layer Qwen3 SWA-2048 + 2-tap dynamic conv).
#include <metal_stdlib>
using namespace metal;
#include "common.metal"

// 0. GPU-side exact acceptance + next-draft anchor setup (1 TG, 32 threads).
// gpu_acc layout: [0]=a, [1]=j=a+1, [2]=nt=amax_i[a], [3]=new_df2_ctx_pos, [4..19]=g[0..MV-1].
struct Df2AccArgs { uint E, B, df2_ctx_pos, df2_mask_id; };
kernel void df2_gpu_accept(device const uint* v_ids [[buffer(0)]],
                           device const uint* amax_i [[buffer(1)]],
                           device uint* gpu_acc [[buffer(2)]],
                           device uint* df2_ids [[buffer(3)]],
                           constant Df2AccArgs& a [[buffer(4)]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (tid == 0u) {
    const uint MV = a.E + 1u;
    for (uint r = 0u; r < MV; r++) gpu_acc[4u + r] = amax_i[r];
    uint acc = 0u;
    while (acc < a.E && v_ids[acc + 1u] == amax_i[acc]) acc++;
    const uint j = acc + 1u;
    const uint nt = amax_i[acc];
    gpu_acc[0] = acc;
    gpu_acc[1] = j;
    gpu_acc[2] = nt;
    gpu_acc[3] = a.df2_ctx_pos + j;
    df2_ids[0] = nt;
    for (uint i = 1u; i < a.B; i++) df2_ids[i] = a.df2_mask_id;
  }
}

// 1. Capture completed target layer residual averaged over HC streams: taps[tap_idx, row0+r, c] = mean_s(h[r, s, c]).
// Grid: (M, 1, 1), TG: 256 threads.
struct Df2TapArgs { uint H, HC, MP, tap_idx, row0; };
kernel void df2_tap_mean(device const float* h [[buffer(0)]],
                         device float* taps [[buffer(1)]],
                         constant Df2TapArgs& a [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]]) {
  const uint W = a.H * a.HC;
  const float inv = 1.0f / float(a.HC);
  device const float* hr = h + size_t(r) * W;
  device float* dst = taps + (size_t(a.tap_idx) * a.MP + a.row0 + r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    float s = 0.0f;
    for (uint k = 0u; k < a.HC; k++) s += hr[size_t(k) * a.H + c];
    dst[c] = s * inv;
  }
}

// 2. Concatenate N_TAPS captured target layers into bf16 matmul fragment [n_commit, N_TAPS * H] for df2.fc.
// Grid: (n_commit, 1, 1), TG: 256 threads.
struct Df2CatArgs { uint H, MP, n_taps, row0, use_acc; };
kernel void df2_cat_taps(device const float* taps [[buffer(0)]],
                         device bfloat* out_frag [[buffer(1)]],
                         constant Df2CatArgs& a [[buffer(2)]],
                         device const uint* gpu_acc [[buffer(3)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint tpg [[threads_per_threadgroup]]) {
  if (a.use_acc && r >= gpu_acc[1]) return;
  const uint K = a.n_taps * a.H;
  const uint src_r = a.row0 + r;
  for (uint t = 0u; t < a.n_taps; t++) {
    device const float* src = taps + (size_t(t) * a.MP + src_r) * a.H;
    const uint k0 = t * a.H;
    for (uint c = tid; c < a.H; c += tpg) {
      out_frag[frag_off(r, k0 + c, K)] = bfloat(src[c]);
    }
  }
}

// 3. Target token embedding lookup (raw bf16 -> f32) for [anchor, mask, ..., mask].
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2EmbArgs { uint H; };
kernel void df2_embed(device const bfloat* emb [[buffer(0)]],
                      device const uint* ids [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant Df2EmbArgs& a [[buffer(3)]],
                      uint r [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint tpg [[threads_per_threadgroup]]) {
  device const bfloat* src = emb + size_t(ids[r]) * a.H;
  device float* dst = out + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) dst[c] = float(src[c]);
}

// 3b. Fused df2_embed + layer-0 RMSNorm (bit-identical to df2_embed followed by df2_rms).
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2EmbRmsArgs { uint H; float eps; };
kernel void df2_embed_rms(device const bfloat* emb [[buffer(0)]],
                          device const uint* ids [[buffer(1)]],
                          device const float* norm_w [[buffer(2)]],
                          device float* out_h [[buffer(3)]],
                          device float* out_f32 [[buffer(4)]],
                          device bfloat* out_frag [[buffer(5)]],
                          constant Df2EmbRmsArgs& a [[buffer(6)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tpg [[threads_per_threadgroup]]) {
  device const bfloat* src = emb + size_t(ids[r]) * a.H;
  device float* dst = out_h + size_t(r) * a.H;
  threadgroup float sm[8];
  float s2 = 0.0f;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(src[c]);
    dst[c] = v;
    s2 += v * v;
  }
  s2 = simd_sum(s2);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += sm[i];
    sm[0] = rsqrt(tot / float(a.H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  device float* yr = out_f32 + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(bfloat(dst[c] * inv * norm_w[c]));
    yr[c] = v;
    out_frag[frag_off(r, c, a.H)] = bfloat(v);
  }
}

// 4. Qwen3 RMSNorm (w[c], not 1 + w[c]) writing optional f32 and/or bf16 frag.
// Grid: (M, 1, 1), TG: 256 threads.
struct Df2RmsArgs { uint H, row_off, write_f32, write_frag; float eps; uint use_acc; };
kernel void df2_rms(device const float* x [[buffer(0)]],
                    device const float* w [[buffer(1)]],
                    device float* y_f32 [[buffer(2)]],
                    device bfloat* y_frag [[buffer(3)]],
                    constant Df2RmsArgs& a [[buffer(4)]],
                    device const uint* gpu_acc [[buffer(5)]],
                    uint r [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint tpg [[threads_per_threadgroup]]) {
  if (a.use_acc && r >= gpu_acc[1]) return;
  device const float* xr = x + size_t(a.row_off + r) * a.H;
  threadgroup float sm[8];
  float s2 = 0.0f;
  for (uint c = tid; c < a.H; c += tpg) { const float v = xr[c]; s2 += v * v; }
  s2 = simd_sum(s2);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += sm[i];
    sm[0] = rsqrt(tot / float(a.H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  device float* yr = y_f32 + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(bfloat(xr[c] * inv * w[c]));
    if (a.write_f32) yr[c] = v;
    if (a.write_frag) y_frag[frag_off(r, c, a.H)] = bfloat(v);
  }
}

// 5. Grouped 2-tap dynamic causal convolution within each B-token draft block.
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2ConvArgs { uint H, group_size, stage, B; };
kernel void df2_conv(device const float* x [[buffer(0)]],
                     device const float* dyn [[buffer(1)]],
                     device const float* base [[buffer(2)]],
                     device const float* res [[buffer(3)]],
                     device float* out_f32 [[buffer(4)]],
                     device bfloat* out_frag [[buffer(5)]],
                     constant Df2ConvArgs& a [[buffer(6)]],
                     uint r [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint tpg [[threads_per_threadgroup]]) {
  const uint G = a.H / a.group_size;
  const uint dyn_stride = 4u * G;
  const uint r_blk = r % a.B;
  device const float* dr = dyn + size_t(r) * dyn_stride + size_t(a.stage) * (2u * G);
  device const float* b0 = base + size_t(a.stage) * (2u * a.H);
  device const float* b1 = b0 + a.H;
  device const float* x0 = x + size_t(r) * a.H;
  device const float* x1 = (r_blk > 0u) ? (x + size_t(r - 1u) * a.H) : x0;
  device const float* rr = res + size_t(r) * a.H;
  device float* yr = out_f32 + size_t(r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    const uint g = c / a.group_size;
    const float v0 = x0[c];
    const float v1 = (r_blk > 0u) ? x1[c] : 0.0f;
    const float y = (b0[c] + dr[g]) * v0 + (b1[c] + dr[G + g]) * v1;
    if (a.stage == 0u) out_frag[frag_off(r, c, a.H)] = bfloat(y);
    else yr[c] = rr[c] + y;
  }
}

// 5b. Fused stage-1 conv + residual add + next RMSNorm (bit-identical to df2_conv(stage=1) followed by df2_rms).
// Supports both full-block norms (rms_row_off=0, rms_rows=B) and final norm (rms_row_off=1, rms_rows=gamma).
// Grid: (B, 1, 1), TG: 256 threads.
struct Df2Conv1RmsArgs { uint H, group_size, B, rms_row_off, rms_rows, write_f32, write_frag; float eps; };
kernel void df2_conv1_rms(device const float* x [[buffer(0)]],
                          device const float* dyn [[buffer(1)]],
                          device const float* base [[buffer(2)]],
                          device float* h_io [[buffer(3)]],
                          device const float* norm_w [[buffer(4)]],
                          device float* y_f32 [[buffer(5)]],
                          device bfloat* y_frag [[buffer(6)]],
                          constant Df2Conv1RmsArgs& a [[buffer(7)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tpg [[threads_per_threadgroup]]) {
  const uint G = a.H / a.group_size;
  const uint dyn_stride = 4u * G;
  const uint r_blk = r % a.B;
  device const float* dr = dyn + size_t(r) * dyn_stride + 2u * G;
  device const float* b0 = base + 2u * a.H;
  device const float* b1 = b0 + a.H;
  device const float* x0 = x + size_t(r) * a.H;
  device const float* x1 = (r_blk > 0u) ? (x + size_t(r - 1u) * a.H) : x0;
  device float* hr = h_io + size_t(r) * a.H;

  threadgroup float sm[8];
  float s2 = 0.0f;
  for (uint c = tid; c < a.H; c += tpg) {
    const uint g = c / a.group_size;
    const float v0 = x0[c];
    const float v1 = (r_blk > 0u) ? x1[c] : 0.0f;
    const float y = (b0[c] + dr[g]) * v0 + (b1[c] + dr[G + g]) * v1;
    const float hv = hr[c] + y;
    hr[c] = hv;
    s2 += hv * hv;
  }
  if (r < a.rms_row_off || r >= a.rms_row_off + a.rms_rows) return;
  s2 = simd_sum(s2);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += sm[i];
    sm[0] = rsqrt(tot / float(a.H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  const uint out_r = r - a.rms_row_off;
  device float* yr = y_f32 + size_t(out_r) * a.H;
  for (uint c = tid; c < a.H; c += tpg) {
    const float v = float(bfloat(hr[c] * inv * norm_w[c]));
    if (a.write_f32) yr[c] = v;
    if (a.write_frag) y_frag[frag_off(out_r, c, a.H)] = bfloat(v);
  }
}

// 6. Context KV cache write: k_norm + NeoX RoPE -> ring buffer [cap, nkv, hd] (bf16).
// Grid: (n_commit, nkv, 1), TG: 128 threads (hd == 128).
struct Df2KvArgs { uint nkv, hd, pos0, cap; float eps, rope_theta; uint use_acc; };
kernel void df2_kv_ctx(device const float* kv_ctx [[buffer(0)]],
                       device const float* k_norm [[buffer(1)]],
                       device bfloat* k_cache [[buffer(2)]],
                       device bfloat* v_cache [[buffer(3)]],
                       constant Df2KvArgs& a [[buffer(4)]],
                       device const uint* gpu_acc [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, h = tg.y;
  if (a.use_acc && row >= gpu_acc[1]) return;
  const uint kv_dim = a.nkv * a.hd;
  device const float* kr = kv_ctx + size_t(row) * (2u * kv_dim) + h * a.hd;
  device const float* vr = kv_ctx + size_t(row) * (2u * kv_dim) + kv_dim + h * a.hd;

  threadgroup float sm[4];
  threadgroup float kn[128];
  const float x = kr[tid];
  float s2 = simd_sum(x * x);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) sm[0] = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / float(a.hd) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  kn[tid] = x * sm[0] * k_norm[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_d = a.hd >> 1;
  const uint d = tid % half_d;
  const float freq = float(a.pos0 + row) * pow(a.rope_theta, -float(2u * d) / float(a.hd));
  const float cs = cos(freq), sn = sin(freq);
  const float k_rot = (tid < half_d) ? (kn[d] * cs - kn[d + half_d] * sn)
                                     : (kn[d + half_d] * cs + kn[d] * sn);
  const uint slot = (a.pos0 + row) % a.cap;
  const size_t out_off = (size_t(slot) * a.nkv + h) * a.hd + tid;
  k_cache[out_off] = bfloat(k_rot);
  v_cache[out_off] = bfloat(vr[tid]);
}

// 7. Draft block QKV norm + NeoX RoPE -> Q [B, nh, hd] (f32), K_blk/V_blk [B, nkv, hd] (bf16).
// Grid: (B, nh + nkv, 1), TG: 128 threads (hd == 128).
struct Df2QkvArgs { uint nh, nkv, hd, pos0; float eps, rope_theta; uint use_acc; };
kernel void df2_qkv_rope(device const float* qkv [[buffer(0)]],
                         device const float* q_norm [[buffer(1)]],
                         device const float* k_norm [[buffer(2)]],
                         device float* Q_out [[buffer(3)]],
                         device bfloat* K_out [[buffer(4)]],
                         device bfloat* V_out [[buffer(5)]],
                         constant Df2QkvArgs& a [[buffer(6)]],
                         device const uint* gpu_acc [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, idx = tg.y;
  const uint pos0 = a.use_acc ? gpu_acc[3] : a.pos0;
  const uint q_dim = a.nh * a.hd, kv_dim = a.nkv * a.hd;
  const uint tot_dim = q_dim + 2u * kv_dim;
  const bool is_q = (idx < a.nh);
  const uint h = is_q ? idx : (idx - a.nh);
  device const float* src = qkv + size_t(row) * tot_dim + (is_q ? (h * a.hd) : (q_dim + h * a.hd));
  device const float* nw = is_q ? q_norm : k_norm;

  threadgroup float sm[4];
  threadgroup float xn[128];
  const float x = src[tid];
  float s2 = simd_sum(x * x);
  if ((tid & 31u) == 0u) sm[tid >> 5] = s2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) sm[0] = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / float(a.hd) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  xn[tid] = x * sm[0] * nw[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_d = a.hd >> 1;
  const uint d = tid % half_d;
  const float freq = float(pos0 + row) * pow(a.rope_theta, -float(2u * d) / float(a.hd));
  const float cs = cos(freq), sn = sin(freq);
  const float rot = (tid < half_d) ? (xn[d] * cs - xn[d + half_d] * sn)
                                   : (xn[d + half_d] * cs + xn[d] * sn);
  if (is_q) {
    Q_out[(size_t(row) * a.nh + h) * a.hd + tid] = rot;
  } else {
    K_out[(size_t(row) * a.nkv + h) * a.hd + tid] = bfloat(rot);
    device const float* vsrc = qkv + size_t(row) * tot_dim + q_dim + kv_dim + h * a.hd;
    V_out[(size_t(row) * a.nkv + h) * a.hd + tid] = bfloat(vsrc[tid]);
  }
}

// 8a. Non-causal SWA-2048 Block Attention (4 Q heads per TG, supports any G = nh/nkv divisible by 4).
// Grid: (B, nh / 4, 1), TG: 128 threads (4 simdgroups).
struct Df2AttnArgs { uint B, nh, nkv, hd, ctx_len, cap, window, n_splits, use_acc; };
kernel void df2_attn(device const float4* Q [[buffer(0)]],
                     device const bfloat4* K_ctx [[buffer(1)]],
                     device const bfloat4* V_ctx [[buffer(2)]],
                     device const bfloat4* K_blk [[buffer(3)]],
                     device const bfloat4* V_blk [[buffer(4)]],
                     device bfloat* out_frag [[buffer(5)]],
                     constant Df2AttnArgs& a [[buffer(6)]],
                     device const uint* gpu_acc [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, qg = tg.y;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint h0 = qg * 4u;
  const uint kvh = h0 / (a.nh / a.nkv);
  const uint ctx_len = a.use_acc ? gpu_acc[3] : a.ctx_len;
  const uint q_abs = ctx_len + row;
  const uint t_start = (q_abs + 1u > a.window) ? (q_abs + 1u - a.window) : 0u;
  const float scale = rsqrt(float(a.hd));
  const size_t q_base = size_t(row) * a.nh + h0;
  const float4 q0 = Q[(q_base + 0u) * 32u + lane] * scale;
  const float4 q1 = Q[(q_base + 1u) * 32u + lane] * scale;
  const float4 q2 = Q[(q_base + 2u) * 32u + lane] * scale;
  const float4 q3 = Q[(q_base + 3u) * 32u + lane] * scale;

  float m0 = -1e30f, l0 = 0.0f; float4 o0 = float4(0.0f);
  float m1 = -1e30f, l1 = 0.0f; float4 o1 = float4(0.0f);
  float m2 = -1e30f, l2 = 0.0f; float4 o2 = float4(0.0f);
  float m3 = -1e30f, l3 = 0.0f; float4 o3 = float4(0.0f);

  for (uint t = t_start + sg; t < ctx_len; t += 4u) {
    const uint sl = t % a.cap;
    const size_t kv_off = (size_t(sl) * a.nkv + kvh) * 32u + lane;
    const float4 k4 = float4(K_ctx[kv_off]);
    const float4 v4 = float4(V_ctx[kv_off]);
    { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
    { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
    { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
    { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
  }
  for (uint j = sg; j <= row; j += 4u) {
    const size_t kv_off = (size_t(j) * a.nkv + kvh) * 32u + lane;
    const float4 k4 = float4(K_blk[kv_off]);
    const float4 v4 = float4(V_blk[kv_off]);
    { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
    { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
    { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
    { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
  }

  threadgroup float sm_m[4][4], sm_l[4][4];
  threadgroup float4 sm_o[4][4][32];
  if (lane == 0u) {
    sm_m[0][sg] = m0; sm_l[0][sg] = l0;
    sm_m[1][sg] = m1; sm_l[1][sg] = l1;
    sm_m[2][sg] = m2; sm_l[2][sg] = l2;
    sm_m[3][sg] = m3; sm_l[3][sg] = l3;
  }
  sm_o[0][sg][lane] = o0;
  sm_o[1][sg][lane] = o1;
  sm_o[2][sg][lane] = o2;
  sm_o[3][sg][lane] = o3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint qh = h0 + sg;
  float mm = max(max(sm_m[sg][0], sm_m[sg][1]), max(sm_m[sg][2], sm_m[sg][3]));
  float ll = 0.0f;
  float4 oo = float4(0.0f);
  for (uint s = 0u; s < 4u; s++) {
    const float w = (sm_l[sg][s] > 0.0f) ? exp(sm_m[sg][s] - mm) : 0.0f;
    ll += sm_l[sg][s] * w;
    oo += sm_o[sg][s][lane] * w;
  }
  const float4 out4 = oo / max(ll, 1e-30f);
  const uint K_tot = a.nh * a.hd;
  const uint k0 = qh * a.hd + lane * 4u;
  out_frag[frag_off(row, k0 + 0u, K_tot)] = bfloat(out4.x);
  out_frag[frag_off(row, k0 + 1u, K_tot)] = bfloat(out4.y);
  out_frag[frag_off(row, k0 + 2u, K_tot)] = bfloat(out4.z);
  out_frag[frag_off(row, k0 + 3u, K_tot)] = bfloat(out4.w);
}

// 8b. Split-K SWA-2048 Block Attention for ctx_len > 128. Grid: (B, nh / 4, n_splits), TG: 128 threads.
kernel void df2_attn_split(device const float4* Q [[buffer(0)]],
                           device const bfloat4* K_ctx [[buffer(1)]],
                           device const bfloat4* V_ctx [[buffer(2)]],
                           device const bfloat4* K_blk [[buffer(3)]],
                           device const bfloat4* V_blk [[buffer(4)]],
                           device float* part_out [[buffer(5)]],
                           constant Df2AttnArgs& a [[buffer(6)]],
                           device const uint* gpu_acc [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, qg = tg.y, sp = tg.z;
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint h0 = qg * 4u;
  const uint kvh = h0 / (a.nh / a.nkv);
  const uint ctx_len = a.use_acc ? gpu_acc[3] : a.ctx_len;
  const uint q_abs = ctx_len + row;
  const uint t_start = (q_abs + 1u > a.window) ? (q_abs + 1u - a.window) : 0u;
  const uint total_ctx = (ctx_len > t_start) ? (ctx_len - t_start) : 0u;
  const uint chunk = (total_ctx + a.n_splits - 1u) / a.n_splits;
  const uint t0 = t_start + sp * chunk;
  const uint t1 = min(ctx_len, t0 + chunk);

  const float scale = rsqrt(float(a.hd));
  const size_t q_base = size_t(row) * a.nh + h0;
  const float4 q0 = Q[(q_base + 0u) * 32u + lane] * scale;
  const float4 q1 = Q[(q_base + 1u) * 32u + lane] * scale;
  const float4 q2 = Q[(q_base + 2u) * 32u + lane] * scale;
  const float4 q3 = Q[(q_base + 3u) * 32u + lane] * scale;

  float m0 = -1e30f, l0 = 0.0f; float4 o0 = float4(0.0f);
  float m1 = -1e30f, l1 = 0.0f; float4 o1 = float4(0.0f);
  float m2 = -1e30f, l2 = 0.0f; float4 o2 = float4(0.0f);
  float m3 = -1e30f, l3 = 0.0f; float4 o3 = float4(0.0f);

  for (uint t = t0 + sg; t < t1; t += 4u) {
    const uint sl = t % a.cap;
    const size_t kv_off = (size_t(sl) * a.nkv + kvh) * 32u + lane;
    const float4 k4 = float4(K_ctx[kv_off]);
    const float4 v4 = float4(V_ctx[kv_off]);
    { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
    { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
    { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
    { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
  }
  if (sp == 0u) {
    for (uint j = sg; j <= row; j += 4u) {
      const size_t kv_off = (size_t(j) * a.nkv + kvh) * 32u + lane;
      const float4 k4 = float4(K_blk[kv_off]);
      const float4 v4 = float4(V_blk[kv_off]);
      { const float s = simd_sum(dot(q0, k4)); const float mn = max(m0, s); const float al = (l0 > 0.0f) ? exp(m0 - mn) : 0.0f; const float p = exp(s - mn); o0 = fma(p, v4, o0 * al); l0 = l0 * al + p; m0 = mn; }
      { const float s = simd_sum(dot(q1, k4)); const float mn = max(m1, s); const float al = (l1 > 0.0f) ? exp(m1 - mn) : 0.0f; const float p = exp(s - mn); o1 = fma(p, v4, o1 * al); l1 = l1 * al + p; m1 = mn; }
      { const float s = simd_sum(dot(q2, k4)); const float mn = max(m2, s); const float al = (l2 > 0.0f) ? exp(m2 - mn) : 0.0f; const float p = exp(s - mn); o2 = fma(p, v4, o2 * al); l2 = l2 * al + p; m2 = mn; }
      { const float s = simd_sum(dot(q3, k4)); const float mn = max(m3, s); const float al = (l3 > 0.0f) ? exp(m3 - mn) : 0.0f; const float p = exp(s - mn); o3 = fma(p, v4, o3 * al); l3 = l3 * al + p; m3 = mn; }
    }
  }

  threadgroup float sm_m[4][4], sm_l[4][4];
  threadgroup float4 sm_o[4][4][32];
  if (lane == 0u) {
    sm_m[0][sg] = m0; sm_l[0][sg] = l0;
    sm_m[1][sg] = m1; sm_l[1][sg] = l1;
    sm_m[2][sg] = m2; sm_l[2][sg] = l2;
    sm_m[3][sg] = m3; sm_l[3][sg] = l3;
  }
  sm_o[0][sg][lane] = o0;
  sm_o[1][sg][lane] = o1;
  sm_o[2][sg][lane] = o2;
  sm_o[3][sg][lane] = o3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint qh = h0 + sg;
  float mm = max(max(sm_m[sg][0], sm_m[sg][1]), max(sm_m[sg][2], sm_m[sg][3]));
  float ll = 0.0f;
  float4 oo = float4(0.0f);
  for (uint s = 0u; s < 4u; s++) {
    const float w = (sm_l[sg][s] > 0.0f) ? exp(sm_m[sg][s] - mm) : 0.0f;
    ll += sm_l[sg][s] * w;
    oo += sm_o[sg][s][lane] * w;
  }
  device float* dst = part_out + ((size_t(row) * a.nh + qh) * a.n_splits + sp) * 130u;
  dst[lane * 4u + 0u] = oo.x;
  dst[lane * 4u + 1u] = oo.y;
  dst[lane * 4u + 2u] = oo.z;
  dst[lane * 4u + 3u] = oo.w;
  if (lane == 0u) { dst[128u] = mm; dst[129u] = ll; }
}

// 8c. Reduce n_splits partials -> out_frag [B, nh * hd]. Grid: (B, nh, 1), TG: 32 threads.
kernel void df2_attn_reduce(device const float* part_out [[buffer(0)]],
                            device bfloat* out_frag [[buffer(1)]],
                            constant Df2AttnArgs& a [[buffer(2)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, qh = tg.y;
  device const float* base = part_out + (size_t(row) * a.nh + qh) * a.n_splits * 130u;
  float mm = -1e30f;
  for (uint sp = 0u; sp < a.n_splits; sp++) {
    if (base[sp * 130u + 129u] > 0.0f) mm = max(mm, base[sp * 130u + 128u]);
  }
  float ll = 0.0f;
  float4 oo = float4(0.0f);
  for (uint sp = 0u; sp < a.n_splits; sp++) {
    const float ls = base[sp * 130u + 129u];
    if (ls <= 0.0f) continue;
    const float w = exp(base[sp * 130u + 128u] - mm);
    ll += ls * w;
    const float4 v4 = float4(base[sp * 130u + lane * 4u + 0u], base[sp * 130u + lane * 4u + 1u],
                             base[sp * 130u + lane * 4u + 2u], base[sp * 130u + lane * 4u + 3u]);
    oo = fma(w, v4, oo);
  }
  const float4 out4 = oo / max(ll, 1e-30f);
  const uint K_tot = a.nh * a.hd;
  const uint k0 = qh * a.hd + lane * 4u;
  out_frag[frag_off(row, k0 + 0u, K_tot)] = bfloat(out4.x);
  out_frag[frag_off(row, k0 + 1u, K_tot)] = bfloat(out4.y);
  out_frag[frag_off(row, k0 + 2u, K_tot)] = bfloat(out4.z);
  out_frag[frag_off(row, k0 + 3u, K_tot)] = bfloat(out4.w);
}

// 9a. Exact Top-16 over V_valid logits (Stage 1: Grid (rows, n_blk, 1), TG 256).
struct Df2TopkArgs { uint V_valid, V_pad, mapped, n_blk; };
kernel void df2_topk16_p1(device const float* logits [[buffer(0)]],
                          device float* part_v [[buffer(1)]],
                          device uint* part_i [[buffer(2)]],
                          constant Df2TopkArgs& a [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, blk = tg.y;
  device const float* lr = logits + size_t(row) * a.V_pad;
  const uint stride = a.n_blk * 256u;
  float lv[16];
  uint li[16];
  uint n = 0u;
  for (uint v = blk * 256u + tid; v < a.V_valid && n < 16u; v += stride) {
    lv[n] = lr[v];
    li[n] = v;
    n++;
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8];
  const size_t out_base = (size_t(row) * a.n_blk + blk) * 16u;
  for (uint k = 0u; k < 16u; k++) {
    float bv = -1e30f; uint bi = 0xFFFFFFFFu; uint bj = 16u;
    for (uint j = 0u; j < n; j++) {
      if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bj = j; }
    }
    float sv = bv; uint si = bi;
    for (ushort d = 16; d > 0; d >>= 1) {
      const float ov = simd_shuffle_down(sv, d);
      const uint oi = simd_shuffle_down(si, d);
      if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; }
    }
    if ((tid & 31u) == 0u) { sm_v[tid >> 5] = sv; sm_i[tid >> 5] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float fv = sm_v[0]; uint fi = sm_i[0];
      for (uint s = 1u; s < 8u; s++) {
        if (sm_v[s] > fv || (sm_v[s] == fv && sm_i[s] < fi)) { fv = sm_v[s]; fi = sm_i[s]; }
      }
      sm_v[0] = fv; sm_i[0] = fi;
      part_v[out_base + k] = fv;
      part_i[out_base + k] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bj < n && bi == sm_i[0]) lv[bj] = -1e30f;
  }
}

// 9b. Exact Top-16 Stage 2: merge n_blk x 16 partials -> [rows, 16] (maps through sub_ids if mapped).
kernel void df2_topk16_p2(device const float* part_v [[buffer(0)]],
                          device const uint* part_i [[buffer(1)]],
                          device float* top_v [[buffer(2)]],
                          device uint* top_i [[buffer(3)]],
                          device const uint* sub_ids [[buffer(4)]],
                          constant Df2TopkArgs& a [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint n_in = a.n_blk * 16u;
  const size_t in_base = size_t(row) * n_in;
  float lv[4];
  uint li[4];
  uint n = 0u;
  for (uint idx = tid; idx < n_in && n < 4u; idx += 256u) {
    lv[n] = part_v[in_base + idx];
    li[n] = part_i[in_base + idx];
    n++;
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8];
  const size_t out_base = size_t(row) * 16u;
  for (uint k = 0u; k < 16u; k++) {
    float bv = -1e30f; uint bi = 0xFFFFFFFFu; uint bj = 4u;
    for (uint j = 0u; j < n; j++) {
      if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bj = j; }
    }
    float sv = bv; uint si = bi;
    for (ushort d = 16; d > 0; d >>= 1) {
      const float ov = simd_shuffle_down(sv, d);
      const uint oi = simd_shuffle_down(si, d);
      if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; }
    }
    if ((tid & 31u) == 0u) { sm_v[tid >> 5] = sv; sm_i[tid >> 5] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float fv = sm_v[0]; uint fi = sm_i[0];
      for (uint s = 1u; s < 8u; s++) {
        if (sm_v[s] > fv || (sm_v[s] == fv && sm_i[s] < fi)) { fv = sm_v[s]; fi = sm_i[s]; }
      }
      sm_v[0] = fv; sm_i[0] = fi;
      top_v[out_base + k] = fv;
      top_i[out_base + k] = (a.mapped && fi < a.V_valid) ? sub_ids[fi] : fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bj < n && bi == sm_i[0]) lv[bj] = -1e30f;
  }
}

static inline ulong df2_mix64(ulong v) {
  v += 0x9E3779B97F4A7C15ul;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ul;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBul;
  return v ^ (v >> 31);
}
static inline float df2_gumbel(uint s0, uint s1, uint pos, uint tok) {
  ulong h = df2_mix64((ulong(s1) << 32) | ulong(s0));
  h = df2_mix64(h ^ (ulong(pos) * 0x9E3779B97F4A7C15ul + ulong(tok)));
  const float u = clamp(float(h >> 40) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
  return -log(-log(u));
}

// The target's decode sampling noise (ops.metal sample_rows / sample_merge), bit for bit: drafting with the same
// noise as the verify makes a draft land whenever the selector ranks the target's own perturbed winner first.
static inline float df2_gumbel_target(uint s0, uint s1, uint pos, uint t) {
  const ulong seed = (ulong(s1) << 32) | ulong(s0);
  const ulong h = df2_mix64(seed ^ df2_mix64(ulong(pos) * 0x9E3779B97F4A7C15ul ^ (ulong(t) << 1)));
  const float u = (float((h >> 41) & 0x7FFFFFul) + 0.5f) / 8388608.0f;
  return -log(-log(u));
}

// 10. DFlash2 Candidate Path Selector (rank=256, top_k=16, greedy + coupled Gumbel-max).
// Grid: (1, 1, 1), TG: 256 threads.
struct Df2SelArgs { uint gamma, anchor_tok, pos0, seed0, seed1; float inv_temp, softcap; uint coupled; float scale; uint use_acc; };
kernel void df2_select(device const float* unary [[buffer(0)]],
                       device const uint* cand_ids [[buffer(1)]],
                       device const float* h_sel [[buffer(2)]],
                       device const bfloat* pred_cb [[buffer(3)]],
                       device const bfloat* succ_cb [[buffer(4)]],
                       device uint* draft_out [[buffer(5)]],
                       constant Df2SelArgs& a [[buffer(6)]],
                       device float* sel_dbg [[buffer(7)]],  // [p][17]: 16 selector scores, then the pick
                       device const uint* gpu_acc [[buffer(8)]],
                       device const float* bias [[buffer(9)]],  // per token id: the request's penalty on its logit
                       uint tid [[thread_index_in_threadgroup]]) {
  // 8 simdgroups process 8 candidates in parallel (2 iterations for 16 candidates); each lane handles 8 dims via bfloat4.
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint d0 = lane * 8u;
  threadgroup float scores[16];
  threadgroup uint prev_tok;
  if (tid == 0u) prev_tok = a.use_acc ? gpu_acc[2] : a.anchor_tok;
  const uint pos0 = a.use_acc ? (gpu_acc[3] + 1u) : a.pos0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;
  for (uint p = 0u; p < a.gamma; p++) {
    const uint pt = prev_tok;
    device const bfloat4* pr = (device const bfloat4*)(pred_cb + size_t(pt) * 256u + d0);
    device const float4* hs = (device const float4*)(h_sel + size_t(p) * 256u + d0);
    const float4 ph0 = float4(pr[0]) * hs[0];
    const float4 ph1 = float4(pr[1]) * hs[1];
    for (uint it = 0u; it < 2u; it++) {
      const uint k = sg + it * 8u;
      const uint cid = cand_ids[size_t(p) * 16u + k];
      device const bfloat4* sr = (device const bfloat4*)(succ_cb + size_t(cid) * 256u + d0);
      const float prod = simd_sum(dot(ph0, float4(sr[0])) + dot(ph1, float4(sr[1])));
      if (lane == 0u) {
        float sc = unary[size_t(p) * 16u + k] + prod;
        if (a.softcap > 0.0f) sc = tanh(sc * inv_cap) * a.softcap;
        scores[k] = sc - bias[cid] / a.scale;  // the pick scales the score back up by a.scale
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float mx = -1e30f;
      uint pick = 0u;
      if (a.inv_temp > 0.0f) {
        for (uint k = 0u; k < 16u; k++) {
          const uint ct = cand_ids[size_t(p) * 16u + k];
          const float g = scores[k] * a.scale * a.inv_temp + (a.coupled ? df2_gumbel_target(a.seed0, a.seed1, pos0 + p, ct)
                                                              : df2_gumbel(a.seed0, a.seed1, pos0 + p, ct));
          if (g > mx) { mx = g; pick = k; }
        }
      } else {
        for (uint k = 0u; k < 16u; k++) {
          if (scores[k] > mx) { mx = scores[k]; pick = k; }
        }
      }
      const uint tok = cand_ids[size_t(p) * 16u + pick];
      for (uint k = 0u; k < 16u; k++) sel_dbg[p * 17u + k] = scores[k];
      sel_dbg[p * 17u + 16u] = float(pick);
      draft_out[p] = tok;
      prev_tok = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 8d. Block attention on 8x8 f16 MMA (2026-12-14, audit 8.5): one TG per (kv head, split) for all 8 rows x 8 heads,
// K/V staged once per TG (padded rows, register prefetch). Writes df2_attn_split's partials (df2_attn_reduce).
// Grid (nkv, n_splits), 256 threads. Needs B == 8, nh == 8 nkv, hd == 128, cap % 32 == 0.
static inline uint4 bf8_to_h8(uint4 v) {
  uint4 o;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; i++) {
    const uint w = v[i];
    const half2 h = half2(as_type<float>(w << 16), as_type<float>(w & 0xFFFF0000u));
    o[i] = as_type<uint>(h);
  }
  return o;
}
kernel void df2_attn_mma(device const float* Q [[buffer(0)]],
                         device const uint4* K_ctx [[buffer(1)]],
                         device const uint4* V_ctx [[buffer(2)]],
                         device const uint4* K_blk [[buffer(3)]],
                         device const uint4* V_blk [[buffer(4)]],
                         device float* part_out [[buffer(5)]],
                         constant Df2AttnArgs& a [[buffer(6)]],
                         device const uint* gpu_acc [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint HD = 128u, R = 8u, CT = 32u;    // CT tokens per chunk
  constexpr uint U4 = HD * 2u / 16u;              // uint4 per token row (16)
  constexpr uint U4P = U4 + 1u, HP = HD + 8u;    // padded row (17 uint4 = 136 bf16): no bank conflicts
  const uint kvh = tg.x, sp = tg.y;
  const uint qh = kvh * 8u + sg;
  const uint ctx_len = a.use_acc ? gpu_acc[3] : a.ctx_len;
  const uint qid = lane / 4u;
  const uint fm = (qid & 4u) + (lane / 2u) % 4u;
  const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
  const uint t_start_row = (ctx_len + fm + 1u > a.window) ? (ctx_len + fm + 1u - a.window) : 0u;
  const uint t_lo = (ctx_len + 1u > a.window) ? (ctx_len + 1u - a.window) : 0u;
  const uint t_lo32 = t_lo & ~(CT - 1u);
  const uint n_ch = (ctx_len > t_lo32) ? (ctx_len - t_lo32 + CT - 1u) / CT : 0u;
  const uint per = (n_ch + a.n_splits - 1u) / a.n_splits;
  const uint c0 = sp * per, c1 = min(n_ch, c0 + per);
  const bool do_blk = sp == 0u;
  const uint n_iter = (c1 > c0 ? c1 - c0 : 0u) + (do_blk ? 1u : 0u);

  threadgroup uint4 kvs[2 * CT * U4P];            // [K chunk | V chunk], 17 KB
  threadgroup half ps[8][R][CT];
  threadgroup half* qs = (threadgroup half*)kvs;   // [8 heads][8 rows][128]
  const float scale = rsqrt(float(HD));
  for (uint i = lane; i < R * HD; i += 32u) {
    const uint r = i / HD, d = i % HD;
    qs[(sg * R + r) * HP + d] = half(Q[(size_t(r) * a.nh + qh) * HD + d] * scale);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_matrix<half, 8, 8> qm[16];
  #pragma clang loop unroll(full)
  for (uint k = 0; k < 16u; k++) simdgroup_load(qm[k], qs + sg * R * HP + k * 8u, HP);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint kv_row = a.nkv * U4;                 // uint4 per cache slot
  auto load_chunk = [&](uint it, thread uint4* rg) {
    const bool blk = do_blk && it == n_iter - 1u;
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 2u; q++) {
      const uint idx = tid + q * 256u, tok = idx / U4, part = idx % U4;
      if (blk) {
        const bool ok = tok < R;
        rg[q] = ok ? K_blk[size_t(tok) * kv_row + kvh * U4 + part] : uint4(0u);
        rg[2u + q] = ok ? V_blk[size_t(tok) * kv_row + kvh * U4 + part] : uint4(0u);
      } else {
        const uint t = t_lo32 + (c0 + it) * CT + tok;
        const size_t off = size_t(t % a.cap) * kv_row + kvh * U4 + part;
        rg[q] = K_ctx[off];
        rg[2u + q] = V_ctx[off];
      }
    }
  };

  simdgroup_matrix<float, 8, 8> om[16];
  #pragma clang loop unroll(full)
  for (uint k = 0; k < 16u; k++) om[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  float m_run = -1e30f, l_run = 0.0f;

  uint4 rg[4];
  if (n_iter > 0u) load_chunk(0u, rg);
  threadgroup const half* ks = (threadgroup const half*)kvs;
  threadgroup const half* vs = ks + CT * HP;
  for (uint it = 0; it < n_iter; it++) {
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 2u; q++) {
      const uint idx = tid + q * 256u, so = (idx / U4) * U4P + idx % U4;
      kvs[so] = bf8_to_h8(rg[q]);
      kvs[CT * U4P + so] = bf8_to_h8(rg[2u + q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (it + 1u < n_iter) load_chunk(it + 1u, rg);
    const bool blk = do_blk && it == n_iter - 1u;
    const uint t_abs0 = t_lo32 + (c0 + it) * CT;

    simdgroup_matrix<float, 8, 8> s[4];
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4u; n++) s[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 16u; k++) {
      #pragma clang loop unroll(full)
      for (uint n = 0; n < 4u; n++) {
        simdgroup_matrix<half, 8, 8> kt;
        simdgroup_load(kt, ks + (n * 8u) * HP + k * 8u, HP, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s[n], qm[k], kt, s[n]);
      }
    }
    float sv[8];
    bool vv[8];
    float mx = -1e30f;
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4u; n++) {
      thread auto& se = s[n].thread_elements();
      #pragma clang loop unroll(full)
      for (uint e = 0; e < 2u; e++) {
        const uint c = n * 8u + fn + e;
        bool v;
        if (blk) v = c <= fm;
        else { const uint t = t_abs0 + c; v = t >= t_start_row && t < ctx_len; }
        vv[n * 2u + e] = v;
        sv[n * 2u + e] = v ? se[e] : -1e30f;
        mx = max(mx, sv[n * 2u + e]);
      }
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 8));
    const float m_new = max(m_run, mx);
    float psum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4u; n++)
      #pragma clang loop unroll(full)
      for (uint e = 0; e < 2u; e++) {
        const float p = vv[n * 2u + e] ? exp(sv[n * 2u + e] - m_new) : 0.0f;
        psum += p;
        ps[sg][fm][n * 8u + fn + e] = half(p);
      }
    psum += simd_shuffle_xor(psum, 1);
    psum += simd_shuffle_xor(psum, 8);
    const float al = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
    l_run = l_run * al + psum;
    m_run = m_new;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<half, 8, 8> pm[4];
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4u; n++) simdgroup_load(pm[n], &ps[sg][0][n * 8u], CT);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 16u; k++) {
      thread auto& oe = om[k].thread_elements();
      oe[0] *= al;
      oe[1] *= al;
    }
    #pragma clang loop unroll(full)
    for (uint n = 0; n < 4u; n++) {
      #pragma clang loop unroll(full)
      for (uint k = 0; k < 16u; k++) {
        simdgroup_matrix<half, 8, 8> vt;
        simdgroup_load(vt, vs + (n * 8u) * HP + k * 8u, HP);
        simdgroup_multiply_accumulate(om[k], pm[n], vt, om[k]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* dst = part_out + ((size_t(fm) * a.nh + qh) * a.n_splits + sp) * 130u;
  #pragma clang loop unroll(full)
  for (uint k = 0; k < 16u; k++) {
    thread auto& oe = om[k].thread_elements();
    dst[k * 8u + fn] = oe[0];
    dst[k * 8u + fn + 1u] = oe[1];
  }
  if (fn == 0u) { dst[128u] = m_run; dst[129u] = l_run; }
}

// 9c. Exact top-16 v2 (2026-12-14): same order and outputs as p1/p2 (value desc, index asc); register sort per
// thread, simdgroup butterfly pops, 8 x 16 merge. p1 91.6 -> 34.1 us for 7 x 32768.
static inline bool tk_better(float av, uint ai, float bv, uint bi) { return av > bv || (av == bv && ai < bi); }
template <uint NV>
static inline void tk_sort(thread float* v, thread uint* ix) {
#pragma clang loop unroll(full)
  for (uint i = 0; i < NV; i++) {
#pragma clang loop unroll(full)
    for (uint j = 0; j + 1u < NV - i; j++) {
      if (tk_better(v[j + 1u], ix[j + 1u], v[j], ix[j])) {
        const float tv = v[j]; v[j] = v[j + 1u]; v[j + 1u] = tv;
        const uint ti = ix[j]; ix[j] = ix[j + 1u]; ix[j + 1u] = ti;
      }
    }
  }
}
template <uint NV>
static inline void tk_pop16(thread float* v, thread uint* ix, ushort lane, thread float& ov, thread uint& oi) {
  ov = -1e30f; oi = 0xFFFFFFFFu;
  for (uint k = 0; k < 16u; k++) {
    float bv = v[0]; uint bi = ix[0];
#pragma clang loop unroll(full)
    for (ushort d = 1; d < 32; d <<= 1) {
      const float xv = simd_shuffle_xor(bv, d);
      const uint xi = simd_shuffle_xor(bi, d);
      if (tk_better(xv, xi, bv, bi)) { bv = xv; bi = xi; }
    }
    if (lane == k) { ov = bv; oi = bi; }
    if (bi != 0xFFFFFFFFu && ix[0] == bi) {
#pragma clang loop unroll(full)
      for (uint j = 0; j + 1u < NV; j++) { v[j] = v[j + 1u]; ix[j] = ix[j + 1u]; }
      v[NV - 1u] = -1e30f; ix[NV - 1u] = 0xFFFFFFFFu;
    }
  }
}
static inline void tk_merge8(threadgroup float* sv, threadgroup uint* si, ushort sg, ushort lane, float ov, uint oi,
                             thread float& fv, thread uint& fi) {
  if (lane < 16u) { sv[sg * 16u + lane] = ov; si[sg * 16u + lane] = oi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fv = -1e30f; fi = 0xFFFFFFFFu;
  if (sg != 0u) return;
  float v[4]; uint ix[4];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4u; j++) { v[j] = sv[lane * 4u + j]; ix[j] = si[lane * 4u + j]; }  // (sg = lane / 4) list, already sorted
  tk_pop16<4>(v, ix, lane, fv, fi);
}

kernel void df2_topk16_p1v2(device const float* logits [[buffer(0)]],
                            device float* part_v [[buffer(1)]],
                            device uint* part_i [[buffer(2)]],
                            constant Df2TopkArgs& a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint NV = 8u;
  const uint row = tg.x, blk = tg.y;
  device const float* lr = logits + size_t(row) * a.V_pad;
  const uint stride = a.n_blk * 256u;
  float v[NV]; uint ix[NV];
#pragma clang loop unroll(full)
  for (uint j = 0; j < NV; j++) {
    const uint vi = blk * 256u + tid + j * stride;
    const bool ok = vi < a.V_valid;
    v[j] = ok ? lr[vi] : -1e30f;
    ix[j] = ok ? vi : 0xFFFFFFFFu;
  }
  tk_sort<NV>(v, ix);
  float ov; uint oi;
  tk_pop16<NV>(v, ix, lane, ov, oi);
  threadgroup float sv[128];
  threadgroup uint si[128];
  float fv; uint fi;
  tk_merge8(sv, si, sg, lane, ov, oi, fv, fi);
  if (sg == 0u && lane < 16u) {
    const size_t out_base = (size_t(row) * a.n_blk + blk) * 16u;
    part_v[out_base + lane] = fv;
    part_i[out_base + lane] = fi;
  }
}

kernel void df2_topk16_p2v2(device const float* part_v [[buffer(0)]],
                            device const uint* part_i [[buffer(1)]],
                            device float* top_v [[buffer(2)]],
                            device uint* top_i [[buffer(3)]],
                            device const uint* sub_ids [[buffer(4)]],
                            constant Df2TopkArgs& a [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint NV = 4u;
  const uint n_in = a.n_blk * 16u;
  const size_t in_base = size_t(row) * n_in;
  float v[NV]; uint ix[NV];
#pragma clang loop unroll(full)
  for (uint j = 0; j < NV; j++) {
    const uint idx = tid + j * 256u;
    const bool ok = idx < n_in;
    v[j] = ok ? part_v[in_base + idx] : -1e30f;
    ix[j] = ok ? part_i[in_base + idx] : 0xFFFFFFFFu;
  }
  tk_sort<NV>(v, ix);
  float ov; uint oi;
  tk_pop16<NV>(v, ix, lane, ov, oi);
  threadgroup float sv[128];
  threadgroup uint si[128];
  float fv; uint fi;
  tk_merge8(sv, si, sg, lane, ov, oi, fv, fi);
  if (sg == 0u && lane < 16u) {
    top_v[size_t(row) * 16u + lane] = fv;
    top_i[size_t(row) * 16u + lane] = (a.mapped && fi < a.V_valid) ? sub_ids[fi] : fi;
  }
}
