/*
 * Standalone read-only per-Gaussian pixel-exact footprint structure integrator for Geometry-GS.
 *
 * Reuses the exact tile-sorted buffers (geomBuffer, binningBuffer, imgBuffer) produced
 * by the unmodified diff_gaussian_rasterization._C.rasterize_gaussians forward pass.
 * Never modifies original forward/backward rendering kernels, preserving bit-exact
 * baseline reproducibility and 0% inference FPS overhead.
 *
 * For each rendered Gaussian i, integrates pixel-space structure maps (a_img, a_depth, a_comb)
 * weighted by exact front-to-back alpha-blending visibility weight w_{p,i} = alpha_{p,i} * T_{p,i}:
 *   - w_sum[i]       = sum_p w_{p,i}
 *   - a_img_sum[i]   = sum_p w_{p,i} * a_img(p)
 *   - a_depth_sum[i] = sum_p w_{p,i} * a_depth(p)
 *   - a_comb_sum[i]  = sum_p w_{p,i} * a_comb(p)
 *   - hit_pixels[i]  = sum_p 1[w_{p,i} > 0]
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

template <typename T>
inline void obtain_aligned(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment) {
    const std::size_t offset =
        (reinterpret_cast<std::uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
    ptr = reinterpret_cast<T*>(offset);
    chunk = reinterpret_cast<char*>(ptr + count);
}

__global__ void __launch_bounds__(BLOCK_SIZE)
integrateFootprintStructureCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W,
    int H,
    const float2* __restrict__ points_xy_image,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ pix_a_img,
    const float* __restrict__ pix_a_depth,
    const float* __restrict__ pix_a_comb,
    float* __restrict__ out_w_sum,
    float* __restrict__ out_a_img_sum,
    float* __restrict__ out_a_depth_sum,
    float* __restrict__ out_a_comb_sum,
    float* __restrict__ out_hit_pixels)
{
    auto block = cg::this_thread_block();
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    const uint32_t pix_id = static_cast<uint32_t>(W) * pix.y + pix.x;
    const float2 pixf = { static_cast<float>(pix.x), static_cast<float>(pix.y) };

    const bool inside = (pix.x < static_cast<uint32_t>(W)) && (pix.y < static_cast<uint32_t>(H));
    bool done = !inside;

    const float v_img = inside ? pix_a_img[pix_id] : 0.0f;
    const float v_depth = inside ? pix_a_depth[pix_id] : 0.0f;
    const float v_comb = inside ? pix_a_comb[pix_id] : 0.0f;

    const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int total_in_tile = static_cast<int>(range.y - range.x);
    const int rounds = (total_in_tile + BLOCK_SIZE - 1) / BLOCK_SIZE;

    float T = 1.0f;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];

    int toDo = total_in_tile;
    for (int r = 0; r < rounds; r++, toDo -= BLOCK_SIZE) {
        // Early exit if every thread in block has terminated
        const int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE) {
            break;
        }

        const int progress = r * BLOCK_SIZE + static_cast<int>(block.thread_rank());
        if (range.x + static_cast<uint32_t>(progress) < range.y) {
            const int coll_id = static_cast<int>(point_list[range.x + static_cast<uint32_t>(progress)]);
            collected_id[block.thread_rank()] = coll_id;
            collected_xy[block.thread_rank()] = points_xy_image[coll_id];
            collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
        }
        block.sync();

        const int batch_n = (toDo < BLOCK_SIZE) ? toDo : BLOCK_SIZE;
        for (int j = 0; !done && j < batch_n; j++) {
            const float2 xy = collected_xy[j];
            const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            const float4 con_o = collected_conic_opacity[j];
            const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f) {
                continue;
            }

            const float alpha = fminf(0.99f, con_o.w * expf(power));
            if (alpha < 1.0f / 255.0f) {
                continue;
            }

            const float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done = true;
                continue;
            }

            const float w = alpha * T;
            const int global_id = collected_id[j];

            atomicAdd(&out_w_sum[global_id], w);
            atomicAdd(&out_a_img_sum[global_id], w * v_img);
            atomicAdd(&out_a_depth_sum[global_id], w * v_depth);
            atomicAdd(&out_a_comb_sum[global_id], w * v_comb);
            atomicAdd(&out_hit_pixels[global_id], 1.0f);

            T = test_T;
        }
    }
}

}  // namespace

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
integrate_footprint_structure_cuda(
    const torch::Tensor& pix_a_img,
    const torch::Tensor& pix_a_depth,
    const torch::Tensor& pix_a_comb,
    const torch::Tensor& geomBuffer,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imgBuffer,
    int image_height,
    int image_width,
    int num_points,
    int num_rendered)
{
    TORCH_CHECK(pix_a_img.is_cuda() && pix_a_img.dtype() == torch::kFloat32 &&
                pix_a_img.dim() == 2 && pix_a_img.size(0) == image_height && pix_a_img.size(1) == image_width,
                "pix_a_img must be CUDA float32 [H, W].");
    TORCH_CHECK(pix_a_depth.is_cuda() && pix_a_depth.dtype() == torch::kFloat32 &&
                pix_a_depth.dim() == 2 && pix_a_depth.size(0) == image_height && pix_a_depth.size(1) == image_width,
                "pix_a_depth must be CUDA float32 [H, W].");
    TORCH_CHECK(pix_a_comb.is_cuda() && pix_a_comb.dtype() == torch::kFloat32 &&
                pix_a_comb.dim() == 2 && pix_a_comb.size(0) == image_height && pix_a_comb.size(1) == image_width,
                "pix_a_comb must be CUDA float32 [H, W].");
    TORCH_CHECK(geomBuffer.is_cuda() && binningBuffer.is_cuda() && imgBuffer.is_cuda(),
                "Rasterizer state buffers must reside on CUDA.");

    auto f32_opts = pix_a_img.options().dtype(torch::kFloat32);
    torch::Tensor out_w_sum = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_a_img_sum = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_a_depth_sum = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_a_comb_sum = torch::zeros({num_points}, f32_opts);
    torch::Tensor out_hit_pixels = torch::zeros({num_points}, f32_opts);

    if (num_points <= 0 || num_rendered <= 0 || image_height <= 0 || image_width <= 0) {
        return std::make_tuple(
            out_w_sum, out_a_img_sum, out_a_depth_sum, out_a_comb_sum, out_hit_pixels);
    }

    auto img_map_c = pix_a_img.contiguous();
    auto dep_map_c = pix_a_depth.contiguous();
    auto cmb_map_c = pix_a_comb.contiguous();
    auto geom_c = geomBuffer.contiguous();
    auto bin_c = binningBuffer.contiguous();
    auto img_c = imgBuffer.contiguous();

    // Unpack GeometryState prefix matching CudaRasterizer::GeometryState::fromChunk exactly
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

    // Unpack ImageState matching CudaRasterizer::ImageState::fromChunk exactly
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

    // Unpack BinningState prefix matching CudaRasterizer::BinningState::fromChunk exactly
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

    integrateFootprintStructureCUDA<<<tile_grid, block>>>(
        i_ranges,
        b_point_list,
        image_width,
        image_height,
        g_means2D,
        g_conic_opacity,
        img_map_c.data_ptr<float>(),
        dep_map_c.data_ptr<float>(),
        cmb_map_c.data_ptr<float>(),
        out_w_sum.data_ptr<float>(),
        out_a_img_sum.data_ptr<float>(),
        out_a_depth_sum.data_ptr<float>(),
        out_a_comb_sum.data_ptr<float>(),
        out_hit_pixels.data_ptr<float>());

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "integrateFootprintStructureCUDA launch failed: ", cudaGetErrorString(err));

    return std::make_tuple(
        out_w_sum, out_a_img_sum, out_a_depth_sum, out_a_comb_sum, out_hit_pixels);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "integrate_footprint_structure",
        &integrate_footprint_structure_cuda,
        "Integrate pixel-space 1D structure maps over exact Gaussian rendering footprints.");
}
