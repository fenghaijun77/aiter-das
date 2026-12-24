// SPDX-License-Identifier: MIT

#include "moe_c_w4a8.h"

#include <ATen/cuda/CUDAContext.h>
#include <optional>
#include <torch/all.h>

#include "moe_wna16_utils.h"
#include "moe_w4a8_opt.h"

#include <cstdlib>
#include <cstring>
#include "moe_w4a8_gfx936.h"

// Restrict this specialization to the contiguous top-8 channelwise Marlin
// layout. Other weights, tuning modes and graph capture keep the kernel map.
static bool try_gfx936_prefill(
    const GemmParams_w4a8<char, bhalf_t>& p,
    const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& y,
    const torch::Tensor& sx, const torch::Tensor& sw,
    const std::optional<torch::Tensor>& prob, const torch::Tensor& ids,
    const torch::Tensor& experts, const torch::Tensor& count, int64_t mode) {
  if (y.dim() != 3 || y.size(0) < 8192 || y.size(0) > 32768 ||
      y.size(1) != 8 || p.real_topk != 8) {
    return false;
  }
  const char* flag = std::getenv("AITER_GFX936_W4A8_PREFILL");
  if (!flag || std::strcmp(flag, "1") != 0) return false;
  const bool up = !prob.has_value();
  const auto rows = y.size(0);
  const int channels = up ? 1024 : 2048;
  const int k = up ? 2048 : 512;
  int bm;
  if (up) {
    if (mode == 11204102 || mode == 11204104) bm = 64;
    else if (mode == 11202102 || mode == 11202104) bm = 32;
    else return false;
  } else {
    if (mode == 21004104) bm = 64;
    else if (mode == 21102202) bm = 32;
    else return false;
  }
  auto aligned = [&](const torch::Tensor& t) {
    return t.is_cuda() && t.device() == x.device() && t.is_contiguous() &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  if (p.top_k != (up ? 8 : 1) || y.size(2) != channels ||
      x.dim() != 2 || x.size(0) != (up ? rows : rows * 8) || x.size(1) != k ||
      w.dim() != 3 || w.size(0) != 256 || w.size(1) != channels || w.size(2) != k / 2 ||
      sx.numel() != x.size(0) || sw.numel() != 256 * channels ||
      sx.scalar_type() != at::kFloat || sw.scalar_type() != at::kFloat ||
      ids.dim() != 1 || ids.numel() < rows * 8 || count.numel() != 1 ||
      experts.numel() * bm < ids.numel() ||
      !aligned(x) || !aligned(w) || !aligned(y) || !aligned(sx) || !aligned(sw) ||
      !aligned(ids) || !aligned(experts) || !aligned(count) ||
      (!up && (!aligned(*prob) || prob->numel() != rows * 8))) {
    return false;
  }
  const auto* props = at::cuda::getCurrentDeviceProperties();
  if (std::strncmp(props->gcnArchName, "gfx936", 6) != 0 ||
      (props->gcnArchName[6] && props->gcnArchName[6] != ':')) {
    return false;
  }
  hipStream_t stream = at::cuda::getCurrentHIPStream();
  hipStreamCaptureStatus status;
  if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
      status != hipStreamCaptureStatusNone) {
    return false;
  }
  if (bm == 64) {
    moe_w4a8_gfx936::launch<64>(p, stream);
  } else {
    moe_w4a8_gfx936::launch<32>(p, stream);
  }
  const auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, "gfx936 W4A8 launch: ", hipGetErrorString(error));
  return true;
}

template <typename scalar_t>
static inline bool dispatch_w4a8_kernel_map(
    const std::unordered_map<int, KernelFunc_w4a8<scalar_t>>& kernel_map,
    int64_t mode,
    const GemmParams_w4a8<char, scalar_t>& params) {
  auto it = kernel_map.find(mode);
  if (it == kernel_map.end()) {
    return false;
  }
  it->second(params);
  return true;
}

template <typename scalar_t>
static GemmParams_w4a8<char, scalar_t> make_w4a8_params(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    const float* topk_weights_ptr,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t delta) {
  const int size_m = input.size(0);
  const int size_k = input.size(1);
  const int stride_asm = a_scale.stride(0);
  const int stride_ask = a_scale.stride(1);
  const int stride_bse = b_scale.stride(0);
  const int stride_bsn = b_scale.stride(1);
  const int stride_bsk = b_scale.stride(2);
  const uint32_t real_topk = delta;
  constexpr int num_pad = 0;
  constexpr bool is_marlin = true;
  torch::Tensor output_alias = output.alias();

  return GemmParams_w4a8<char, scalar_t>(
      reinterpret_cast<const char*>(input.data_ptr<int8_t>()),
      reinterpret_cast<const char*>(b_qweight.data_ptr<int8_t>()),
      reinterpret_cast<scalar_t*>(output_alias.data_ptr()),
      reinterpret_cast<float*>(a_scale.data_ptr()),
      reinterpret_cast<float*>(b_scale.data_ptr()),
      topk_weights_ptr,
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_pad,
      num_tokens_post_pad.data_ptr<int32_t>(),
      size_m,
      stride_bse,
      size_k,
      stride_asm,
      stride_ask,
      stride_bse,
      stride_bsn,
      stride_bsk,
      sorted_token_ids.size(0),
      top_k,
      real_topk,
      is_marlin);
}

template <typename scalar_t>
static void moe_c_moe_gemm_marlin_w4a8_impl(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    std::optional<torch::Tensor> topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t mode,
    int64_t delta,
    int64_t config_m) {
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Char,
              "w4a8 requires int8 activation input");

  const bool first_stage = !topk_weights.has_value();
  TORCH_CHECK(mode >= 10000000 && mode < 30000000,
              "unsupported W4A8 mode encoding: ", mode);
  TORCH_CHECK(mode / 10000000 == (first_stage ? 1 : 2),
              "W4A8 mode stage does not match GEMM stage: ", mode);
  TORCH_CHECK((mode / 1000000) % 10 == 1,
              "W4A8 requires moe_align mode: ", mode);
  const bool is_decode = (mode / 100000) % 10 == 0;
  const bool gemm1_n256_layout = b_scale.stride(0) == 256;
  const float* topk_weights_ptr =
      topk_weights.has_value() ? topk_weights.value().data_ptr<float>() : nullptr;

  auto params = make_w4a8_params<scalar_t>(
      input,
      b_qweight,
      output,
      a_scale,
      b_scale,
      topk_weights_ptr,
      sorted_token_ids,
      expert_ids,
      num_tokens_post_pad,
      top_k,
      delta);

  if constexpr (std::is_same_v<scalar_t, bhalf_t>) {
    if (try_gfx936_prefill(params, input, b_qweight, output, a_scale, b_scale,
                           topk_weights, sorted_token_ids, expert_ids, num_tokens_post_pad, mode)) {
      return;
    }
  }

  bool launched = false;
  if (first_stage) {
    if (is_decode) {
      launched = dispatch_w4a8_kernel_map(
          kernel_maps_gemm1_decode_w4a8<scalar_t>, mode, params);
      TORCH_CHECK(launched, "unsupported w4a8 GEMM1 decode kernel mode: ", mode);
      return;
    }

    if (gemm1_n256_layout) {
      launched = dispatch_w4a8_kernel_map(
          kernel_maps_gemm1_prefill_w4a8_gemm1n256<scalar_t>, mode, params);
      TORCH_CHECK(launched,
                  "unsupported w4a8 GEMM1N256 prefill kernel mode: ",
                  mode);
      return;
    }

    launched = dispatch_w4a8_kernel_map(
        kernel_maps_gemm1_prefill_w4a8<scalar_t>, mode, params);
    TORCH_CHECK(launched, "unsupported w4a8 GEMM1 prefill kernel mode: ", mode);
    return;
  }

  if (is_decode) {
    launched = dispatch_w4a8_kernel_map(
        kernel_maps_gemm2_decode_w4a8<scalar_t>, mode, params);
    TORCH_CHECK(launched, "unsupported w4a8 GEMM2 decode kernel mode: ", mode);
    return;
  }

  launched = dispatch_w4a8_kernel_map(
      kernel_maps_gemm2_prefill_w4a8<scalar_t>, mode, params);
  TORCH_CHECK(launched, "unsupported w4a8 GEMM2 prefill kernel mode: ", mode);
}

torch::Tensor moe_c_moe_gemm_marlin_w4a8(torch::Tensor input,
                                         torch::Tensor b_qweight,
                                         torch::Tensor output,
                                         torch::Tensor a_scale,
                                         torch::Tensor b_scale,
                                         std::optional<torch::Tensor> topk_weights,
                                         torch::Tensor sorted_token_ids,
                                         torch::Tensor expert_ids,
                                         torch::Tensor num_tokens_post_pad,
                                         int64_t top_k,
                                         int64_t mode,
                                         int64_t delta,
                                         int64_t size_m) {
  if (output.scalar_type() == at::ScalarType::BFloat16) {
    moe_c_moe_gemm_marlin_w4a8_impl<bhalf_t>(
        input,
        b_qweight,
        output,
        a_scale,
        b_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        top_k,
        mode,
        delta,
        size_m);
    return output;
  }

  if (output.scalar_type() == at::ScalarType::Half) {
    moe_c_moe_gemm_marlin_w4a8_impl<half>(
        input,
        b_qweight,
        output,
        a_scale,
        b_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        top_k,
        mode,
        delta,
        size_m);
    return output;
  }

  TORCH_CHECK(false, "w4a8 only supports fp16/bf16 output");
}
