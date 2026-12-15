/*
 * Standalone read-only per-Gaussian pixel-exact importance scorer for Geometry-GS.
 *
 * Reuses the exact tile-sorted buffers (geomBuffer, binningBuffer, imgBuffer) produced
 * by the unmodified diff_gaussian_rasterization._C.rasterize_gaussians forward pass.
 * Never modifies original forward/backward rendering kernels, preserving bit-exact
 * baseline reproducibility and 0% inference FPS overhead.
 *
 * For each rendered Gaussian i, computes exact zero-variance per-view statistics:
 *   - w_sum[i]      = sum_p w_{p,i}
 *   - w_sq_sum[i]   = sum_p w_{p,i}^2
 *   - w_peak[i]     = max_p w_{p,i}
 *   - d_l1[i]       = sum_p w_{p,i} * ||c_i - C_behind,i(p)||_1
 *   - d_l2[i]       = sum_p w_{p,i}^2 * ||c_i - C_behind,i(p)||_2^2
 *   - d_peak[i]     = max_p (w_{p,i} * ||c_i - C_behind,i(p)||_2)
 *   - hole_l1[i]    = sum_p w_{p,i} * (1 - A_behind,i(p))
 *   - hit_pixels[i] = sum_p 1[w_{p,i} > 0]
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cmath>
#include <tuple>

namespace cg = cooperative_groups;

namespace {

constexpr int BLOCK_X = 16;
constexpr int BLOCK_Y = 16;
constexpr int BLOCK_SIZE = BLOCK_X * BLOCK_Y;
constexpr int NUM_CHANNELS = 3;

template <typename T>
inline void obtain_aligned(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment) {
    const std::size_t offset =
        (reinterpret_cast<std::uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
    ptr = reinterpret_cast<T*>(offset);
    chunk = reinterpret_cast<char*>(ptr + count);
}

__device__ __forceinline__ void atomicMaxFloatNonNeg(float* addr, float val) {
    if (val > 0.0f && isfinite(val)) {
        atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
    }
}

template <uint32_t C>
__global__ void __launch_bounds__(BLOCK_SIZE)
scoreGaussiansFromBuffersCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W,
    int H,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    float* __restrict__ out_w_sum,
    float* __restrict__ out_w_sq_sum,
    float* __restrict__ out_w_peak,
    float* __restrict__ out_d_l1,
    float* __restrict__ out_d_l2,
    float* __restrict__ out_d_peak,
    float* __restrict__ out_hole_l1,
    float* __restrict__ out_hit_pixels)
{
    auto block = cg::this_thread_block();
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { static_cast<float>(pix.x), static_cast<float>(pix.y) };

    const bool inside = (pix.x < static_cast<uint32_t>(W)) && (pix.y < static_cast<uint32_t>(H));
    const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int total_in_tile = static_cast<int>(range.y - range.x);
    const int rounds = (total_in_tile + BLOCK_SIZE - 1) / BLOCK_SIZE;

    const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0u;
    const float T_final = inside ? final_Ts[pix_id] : 0.0f;
    float T = T_final;
    uint32_t contributor = static_cast<uint32_t>(total_in_tile);
    bool done = (!inside) || (last_contributor == 0u);

    float accum_color[C];
    for (uint32_t ch = 0; ch < C; ch++) {
        accum_color[ch] = bg_color[ch];
    }
    float accum_alpha = 0.0f;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float collected_colors[C * BLOCK_SIZE];

    int toDo = total_in_tile;
    for (int r = 0; r < rounds; r++, toDo -= BLOCK_SIZE) {
        block.sync();
        const int progress = r * BLOCK_SIZE + static_cast<int>(block.thread_rank());
        if (range.x + static_cast<uint32_t>(progress) < range.y) {
            const int coll_id = static_cast<int>(point_list[range.y - static_cast<uint32_t>(progress) - 1u]);
            collected_id[block.thread_rank()] = coll_id;
            collected_xy[block.thread_rank()] = points_xy_image[coll_id];
            collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
            for (uint32_t ch = 0; ch < C; ch++) {
                collected_colors[ch * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + ch];
            }
        }
        block.sync();

        const int batch_n = (toDo < BLOCK_SIZE) ? toDo : BLOCK_SIZE;
        for (int j = 0; !done && j < batch_n; j++) {
            contributor--;

            const float2 xy = collected_xy[j];
            const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            const float4 con_o = collected_conic_opacity[j];
            const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f) {
                continue;
            }

            const float G = expf(power);
            const float alpha = fminf(0.99f, con_o.w * G);
            if (alpha < 1.0f / 255.0f) {
                continue;
            }

            if (contributor < last_contributor) {
                T = T / (1.0f - alpha);
                const float w = alpha * T;
                const int global_id = collected_id[j];

                float l1_dc = 0.0f;
                float l2_dc_sq = 0.0f;
                for (uint32_t ch = 0; ch < C; ch++) {
                    const float c = collected_colors[ch * BLOCK_SIZE + j];
                    const float dc = c - accum_color[ch];
                    l1_dc += fabsf(dc);
                    l2_dc_sq += dc * dc;
                }

                const float d_l1_val = w * l1_dc;
                const float d_l2_val = (w * w) * l2_dc_sq;
                const float d_peak_val = w * sqrtf(l2_dc_sq);
                const float hole_val = w * (1.0f - accum_alpha);

                atomicAdd(&out_w_sum[global_id], w);
                atomicAdd(&out_w_sq_sum[global_id], w * w);
                atomicMaxFloatNonNeg(&out_w_peak[global_id], w);
                atomicAdd(&out_d_l1[global_id], d_l1_val);
                atomicAdd(&out_d_l2[global_id], d_l2_val);
                atomicMaxFloatNonNeg(&out_d_peak[global_id], d_peak_val);
                atomicAdd(&out_hole_l1[global_id], hole_val);
                atomicAdd(&out_hit_pixels[global_id], 1.0f);
            }

            // Always update behind-accumulators (including splats behind the forward early-stop
            // threshold) so deleting an opaque front splat accurately exposes what lies behind it.
            for (uint32_t ch = 0; ch < C; ch++) {
                const float c = collected_colors[ch * BLOCK_SIZE + j];
                accum_color[ch] = alpha * c + (1.0f - alpha) * accum_color[ch];
            }
            accum_alpha = alpha + (1.0f - alpha) * accum_alpha;
        }
    }
}

}  // namespace

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
score_gaussians_from_buffers_cuda(
    const torch::Tensor& background,
    const torch::Tensor& colors,
    const torch::Tensor& geomBuffer,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imgBuffer,
    int image_height,
    int image_width,
    int num_points,
    int num_rendered)
{
    TORCH_CHECK(background.is_cuda() && background.dtype() == torch::kFloat32 && background.numel() == NUM_CHANNELS,
                "background must be a CUDA float32 tensor of 3 elements.");
    TORCH_CHECK(colors.is_cuda() && colors.dtype() == torch::kFloat32 && colors.dim() == 2 &&
                colors.size(0) == num_points && colors.size(1) == NUM_CHANNELS,
                "colors must be a CUDA float32 tensor of shape [P, 3].");
    TORCH_CHECK(geomBuffer.is_cuda() && binningBuffer.is_cuda() && imgBuffer.is_cuda(),
                "Rasterizer state buffers must reside on CUDA.");

    auto f32_opts = colors.options().dtype(torch::kFloat32);
    torch::Tensor out_w_sum = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_w_sq_sum = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_w_peak = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_d_l1 = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_d_l2 = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_d_peak = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_hole_l1 = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_hit_pixels = torch::zeros({num_points}, f32_opts);

    if (num_points <= 0 || num_rendered <= 0 || image_height <= 0 || image_width <= 0) {
        return std::make_tuple(
            out_w_sum, out_w_sq_sum, out_w_peak,
            out_d_l1, out_d_l2, out_d_peak,
            out_hole_l1, out_hit_pixels);
    }

    auto bg_c = background.contiguous();
    auto colors_c = colors.contiguous();
    auto geom_c = geomBuffer.contiguous();
    auto bin_c = binningBuffer.contiguous();
    auto img_c = imgBuffer.contiguous();

    // Unpack GeometryState prefix matching CudaRasterizer::GeometryState::fromChunk exactly:
    //   depths[P], clamped[3P], internal_radii[P], means2D[P], cov3D[6P], conic_opacity[P]
    char* g_base = reinterpret_cast<char*>(geom_c.data_ptr());
    char* g_ptr = g_base;
    float* g_depths = nullptr;
    bool* g_clamped = nullptr;
    int* g_internal_radii = nullptr;
    float2* g_means2D = nullptr;
    float* g_cov3D = nullptr;
    float4* g_conic_opacity = nullptr;
    const std::size_t P = static_cast<std::size_t>(num_points);
    obtain_aligned(g_ptr, g_depths, P, 128);
    obtain_aligned(g_ptr, g_clamped, P * 3, 128);
    obtain_aligned(g_ptr, g_internal_radii, P, 128);
    obtain_aligned(g_ptr, g_means2D, P, 128);
    obtain_aligned(g_ptr, g_cov3D, P * 6, 128);
    obtain_aligned(g_ptr, g_conic_opacity, P, 128);
    TORCH_CHECK(static_cast<std::size_t>(g_ptr - g_base) <= static_cast<std::size_t>(geom_c.nbytes()),
                "geomBuffer too small for unpacked GeometryState prefix.");

    // Unpack ImageState matching CudaRasterizer::ImageState::fromChunk exactly:
    //   accum_alpha[H*W], n_contrib[H*W], ranges[H*W]
    char* i_base = reinterpret_cast<char*>(img_c.data_ptr());
    char* i_ptr = i_base;
    float* i_accum_alpha = nullptr;
    uint32_t* i_n_contrib = nullptr;
    uint2* i_ranges = nullptr;
    const std::size_t N_pix = static_cast<std::size_t>(image_height) * static_cast<std::size_t>(image_width);
    obtain_aligned(i_ptr, i_accum_alpha, N_pix, 128);
    obtain_aligned(i_ptr, i_n_contrib, N_pix, 128);
    obtain_aligned(i_ptr, i_ranges, N_pix, 128);
    TORCH_CHECK(static_cast<std::size_t>(i_ptr - i_base) <= static_cast<std::size_t>(img_c.nbytes()),
                "imgBuffer too small for unpacked ImageState.");

    // Unpack BinningState prefix matching CudaRasterizer::BinningState::fromChunk exactly:
    //   point_list[R]
    char* b_base = reinterpret_cast<char*>(bin_c.data_ptr());
    char* b_ptr = b_base;
    uint32_t* b_point_list = nullptr;
    const std::size_t R = static_cast<std::size_t>(num_rendered);
    obtain_aligned(b_ptr, b_point_list, R, 128);
    TORCH_CHECK(static_cast<std::size_t>(b_ptr - b_base) <= static_cast<std::size_t>(bin_c.nbytes()),
                "binningBuffer too small for unpacked BinningState point_list.");

    const dim3 tile_grid(
        (static_cast<unsigned int>(image_width) + BLOCK_X - 1u) / BLOCK_X,
        (static_cast<unsigned int>(image_height) + BLOCK_Y - 1u) / BLOCK_Y,
        1u);
    const dim3 block(BLOCK_X, BLOCK_Y, 1u);

    scoreGaussiansFromBuffersCUDA<NUM_CHANNELS><<<tile_grid, block>>>(
        i_ranges,
        b_point_list,
        image_width,
        image_height,
        bg_c.data_ptr<float>(),
        g_means2D,
        g_conic_opacity,
        colors_c.data_ptr<float>(),
        i_accum_alpha,
        i_n_contrib,
        out_w_sum.data_ptr<float>(),
        out_w_sq_sum.data_ptr<float>(),
        out_w_peak.data_ptr<float>(),
        out_d_l1.data_ptr<float>(),
        out_d_l2.data_ptr<float>(),
        out_d_peak.data_ptr<float>(),
        out_hole_l1.data_ptr<float>(),
        out_hit_pixels.data_ptr<float>());

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "scoreGaussiansFromBuffersCUDA launch failed: ", cudaGetErrorString(err));

    return std::make_tuple(
        out_w_sum, out_w_sq_sum, out_w_peak,
        out_d_l1, out_d_l2, out_d_peak,
        out_hole_l1, out_hit_pixels);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "score_gaussians_from_buffers",
        &score_gaussians_from_buffers_cuda,
        "Compute exact zero-variance per-Gaussian pixel importance from rasterizer state buffers.");
}
