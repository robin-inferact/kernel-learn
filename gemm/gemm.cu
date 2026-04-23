/***************************************************************************************************
 * A CUDA-native GEMM kernel based on 5th gen tensor cores.
 * 
 * It does not use pipelining, or anything fancy; it just performs the minimum necessary to be able
 * to use cp.async and tcgen05.mma. It also doesn't use any helpers for calculating what to pass to
 * these instructions. The only helpers it uses is some CuTe shapes and layouts, but very minimally
 * (no tiling calculations or multidimensional layouts).
 **************************************************************************************************/

#include <cccl/cuda/barrier>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/ptx>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <new>
#include <random>
#include <utility>
#include <vector>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/algorithm/clear.hpp>
#include <cute/algorithm/axpby.hpp>
#include <cute/util/debug.hpp>

// For reference implementation
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/layout/matrix.h>


using namespace cute;

#define CUDA_CHECK(expr)                                                                                  \
  do                                                                                                      \
  {                                                                                                       \
    cudaError_t error__ = (expr);                                                                         \
    if (error__ != cudaSuccess)                                                                           \
    {                                                                                                     \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error__)); \
      std::exit(EXIT_FAILURE);                                                                            \
    }                                                                                                     \
  } while (0)

#define CU_CHECK(expr)                                              \
  do                                                                \
  {                                                                 \
    CUresult result__ = (expr);                                     \
    if (result__ != CUDA_SUCCESS)                                   \
    {                                                               \
      const char *name__ = nullptr;                                 \
      const char *message__ = nullptr;                              \
      cuGetErrorName(result__, &name__);                            \
      cuGetErrorString(result__, &message__);                       \
      std::fprintf(stderr, "CUDA driver error at %s:%d: %s (%s)\n", \
                   __FILE__, __LINE__,                              \
                   name__ ? name__ : "unknown",                     \
                   message__ ? message__ : "no message");           \
      std::exit(EXIT_FAILURE);                                      \
    }                                                               \
  } while (0)

// A, B, and out matrix are in bfloat16_t.
using iotype = cutlass::bfloat16_t;
// Accumulation in tensor memory is in float32.
using acctype = float;

template <class OutLayout, class InShape, class MmaShape, class TmaShape, class SmemLayoutA, class SmemLayoutB>
__global__ void gemm_kernel(
    // Tensormaps A and B for doing TMA copy only. These are NOT used for MMA.
    const CUtensorMap *tensor_map_a,
    const CUtensorMap *tensor_map_b,
    // Pointers for A, B, and output matrices.
    const iotype *matrix_a,
    const iotype *matrix_b,
    iotype *matrix_out,
    // The out matrix layout, basically (M, N):(N, 1)
    const OutLayout &out_layout,
    // Input shape (M, N, K).
    const InShape &in_shape,
    // MMA tile shape, e.g. (128, 256, 16) - the unit of tensor multiplication
    const MmaShape &mma_shape,
    // TMA tile shape, e.g. (128, 256, 64) - the unit of one cp.async copy from gmem to smem
    const TmaShape &tma_shape,
    // Shared memory layouts for A and B
    // For A it's (TMA K tile, TMA M tile):(1, TMA K tile)
    // for B it's (TMA K tile, TMA N tile):(1, TMA K tile)
    const SmemLayoutA &smem_layout_a,
    const SmemLayoutB &smem_layout_b)
{
  // This means 'mbarrier' in ptx.
  using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

  alignas(128) __shared__ iotype tile_a[cosize_v<SmemLayoutA>];
  alignas(128) __shared__ iotype tile_b[cosize_v<SmemLayoutB>];
  alignas(16) __shared__ unsigned char cp_async_barrier_storage[sizeof(BlockBarrier)];
  alignas(16) __shared__ unsigned char mma_commit_barrier_storage[sizeof(BlockBarrier)];
  alignas(8) __shared__ uint32_t tmem_addr_storage;

  int warp_id = threadIdx.x >> 5;
  if (warp_id == 0)
  {
    // This alloc has to be done by a whole warp, not a single thread.
    cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem_addr_storage, 512);
  }
  auto *cp_async_barrier = new (cp_async_barrier_storage) BlockBarrier;
  auto *mma_commit_barrier = new (mma_commit_barrier_storage) BlockBarrier;
  if (threadIdx.x == 0)
  {
    init(cp_async_barrier, 1);
    init(mma_commit_barrier, 1);
  }
  // This synchronization is for the tcgen05_alloc and the barrier initializations;
  // this ensures all threads see all of these.
  __syncthreads();
  uint32_t tmem_addr = tmem_addr_storage;

  // Calculate the number of TMA K tiles along the K dimension.
  constexpr int num_k_tiles = decltype(size<2>(in_shape) / size<2>(tma_shape))::value;

  // Do TMA and MMA in only one thread because these instructions only need one thread.
  if (threadIdx.x == 0)
  {
    // First MMA does not accumulate (D = A * B), the rest does (D += A * B).
    bool accumulate = false;
    for (int i = 0; i < num_k_tiles; i++)
    {
      // Arrive at the cp.async barrier, marking the barrier ready except waiting for this many
      // bytes to be copied (tx-count in mbarrier terms). We then issue the two asynchronous copies,
      // who will then perform complete-tx on the mbarrier with the number of bytes copied.
      // We then wait on the barrier to ensure the copies have completed.
      //
      // In a real implementation this would be put into a pipeline (with multiple smem tile slots)
      // but we're just doing the bare minimal here - copy into smem and wait.
      //
      // When we do cp.async, we give the instruction a tensormap. See the launcher code for what the
      // tensormap encodes, but essentially the only things the tensor map does NOT encode are:
      // target shared memory address, and starting coordinate of the gmem tensor to copy from.
      auto token = cuda::device::barrier_arrive_tx(*cp_async_barrier, 1, sizeof(tile_a) + sizeof(tile_b));
      cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared(
          tile_a,
          tensor_map_a,
          i * size<2>(tma_shape),
          blockIdx.x * size<0>(tma_shape),
          *cp_async_barrier);
      cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared(
          tile_b,
          tensor_map_b,
          i * size<2>(tma_shape),
          blockIdx.y * size<1>(tma_shape),
          *cp_async_barrier);
      cp_async_barrier->wait(std::move(token));

      // Construct the two MMA descriptors to give the tcgen05.mma.
      // Each descriptor has the following:
      //   start_address: the smem address of the tile >> 4
      //   leading_byte_offset: for swizzled layouts, this is ignored, so just set to 0.
      //   stride_byte_offset: the number of bytes from one row of the smem tile to 8 rows later, >> 4.
      //                       so in our case that is the TMA K tile size * element size * 8, then >> 4.
      //   layout_type: 2 is 128B swizzle. 4 is 64B swizzle. 6 is 32B swizzle.
      //
      // VERY IMPORTANT: swizzle type must match that in the tensormap. The easy way to do this is just
      // match the number of bytes used by the swizzle with the number of bytes per row in the TMA.
      // Here we use TMA K = 64 so 64 * 2B = 128B and use 128B swizzle. If you don't do this then you'll
      // have a hard time. Also don't use SWIZZLE_NONE! It's actually worse because that is an
      // interleaved layout and that requires a 3D tensor to setup on the TMA side.
      cute::UMMA::SmemDescriptor a_desc = {};
      a_desc.version_ = 1;
      a_desc.start_address_ = cast_smem_ptr_to_uint(tile_a) >> 4;
      a_desc.leading_byte_offset_ = 0;
      a_desc.stride_byte_offset_ = (size<2>(tma_shape) * sizeof(iotype) * 8) >> 4;
      a_desc.layout_type_ = 2;

      cute::UMMA::SmemDescriptor b_desc = {};
      b_desc.version_ = 1;
      b_desc.start_address_ = cast_smem_ptr_to_uint(tile_b) >> 4;
      b_desc.leading_byte_offset_ = 0;
      b_desc.stride_byte_offset_ = (size<2>(tma_shape) * sizeof(iotype) * 8) >> 4;
      b_desc.layout_type_ = 2;

      // Set up instruction descriptor for the MMA.
      // C format is 1 if it's float32 otherwise 0. A and B format are 1 if bfloat16 or 0 if float16.
      // N and M dimensions require shifting by 3 and 4.
      cute::UMMA::InstrDescriptor idesc = {};
      if (std::is_same_v<acctype, float>)
      {
        idesc.c_format_ = 1;
      }
      if (std::is_same_v<iotype, cutlass::bfloat16_t>)
      {
        idesc.a_format_ = 1;
        idesc.b_format_ = 1;
      }
      idesc.n_dim_ = size<1>(mma_shape) >> 3;
      idesc.m_dim_ = size<0>(mma_shape) >> 4;

      // Do multiple MMAs because a single TMA can contain more than 1 MMA.
      // In this case we do 4.
      for (int j = 0; j < size<2>(tma_shape) / size<2>(mma_shape); j++)
      {
        cuda::ptx::tcgen05_mma(
            cuda::ptx::kind_f16,
            cuda::ptx::cta_group_1,
            tmem_addr,
            a_desc.desc_,
            b_desc.desc_,
            idesc.desc_,
            {0, 0, 0, 0},
            accumulate);
        accumulate = true;
        // The next MMA needs to have its address offset by an MMA K tile.
        // >> 4 because the bitfield requires doing so.
        a_desc.start_address_ += (size<2>(mma_shape) * sizeof(iotype)) >> 4;
        b_desc.start_address_ += (size<2>(mma_shape) * sizeof(iotype)) >> 4;
      }
    }
    // This is important! MMA operations are asynchronous even though it doesn't say so,
    // so we need a commit with a barrier wait after, to make sure the MMA results are
    // ready before we copy them out.
    cuda::ptx::tcgen05_commit(cuda::ptx::cta_group_1,
      cuda::device::barrier_native_handle(*mma_commit_barrier));
  }

  // Have all threads wait on the MMA commit barrier.
  mma_commit_barrier->wait(0);

  uint32_t copy_buffer[64];

  // Calculate output matrix tile position.
  iotype *matrix_out_start = matrix_out + out_layout(
    blockIdx.x * size<0>(tma_shape), blockIdx.y * size<1>(tma_shape));

  // TMEM loading is subject to warp access restrictions. A warp W can only access lanes
  // from (W % 4)*32 to (W % 4 + 1)*32. So we need all four warpgroups to do this loading.
  // Each warp will collectively issue a tcgen05.ld. We use 32x32b to load all 32
  // lanes that the warp has access to, and load 64 numbers at once. We can do up to 128
  // so this is probably a matter of tuning.
  //
  // In this case, we do this loop 4 times. Each time, each warp loads 32 lanes and 64
  // columns of the tmem. So each loop loads 128 lanes and 64 columns of tmem. The
  // next one loads the next 64 columns, etc.
  int warpid_in_warpgroup = warp_id % 4;
  for (int i = 0; i < size<1>(mma_shape) / 64; i++)
  {
    cuda::ptx::tcgen05_ld_32x32b(copy_buffer, tmem_addr + (warpid_in_warpgroup * 32 << 16) + (i * 64));
    for (int j = 0; j < 64; j++)
    {
      // We convert each element to bfloat16 and write it out to gmem.
      // Ideally we would write this to smem instead and issue another cp.async from smem to gmem.
      iotype *out_ele = matrix_out_start + threadIdx.x * size<0>(out_layout.stride()) + (i * 64 + j) * size<1>(out_layout.stride());
      *out_ele = static_cast<iotype>(cuda::std::bit_cast<acctype>(copy_buffer[j]));
    }
  }

  // Make sure all threads finished copying from tmem. Then deallocate the tmem.
  __syncthreads();
  if ((threadIdx.x >> 5) == 0)
  {
    cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem_addr_storage, 512);
  }
}

void check_device_support()
{
  int device = 0;
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  if (props.major < 9)
  {
    std::fprintf(stderr, "This example requires SM90+ for Tensor Memory Accelerator support.\n");
    std::exit(EXIT_FAILURE);
  }
}

int main()
{
  check_device_support();

  CUDA_CHECK(cudaSetDevice(0));
  CU_CHECK(cuInit(0));

  int inM = 1024;
  auto inN = _4096();
  auto inK = _2048();

  auto in_shape = make_shape(inM, inN, inK);
  auto mma_tile_shape = make_shape(_128(), _256(), _16());
  auto tma_tile_shape = make_shape(_128(), _256(), _64());

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Initialize matrices with random values.
  std::vector<iotype> matrix_a(inM * inK);
  std::vector<iotype> matrix_b(inN * inK);
  for (int i = 0; i < inM; i++)
  {
    for (int j = 0; j < inK; j++)
    {
      matrix_a[i * inK + j] = static_cast<iotype>(dist(rng));
      // matrix_a[i * inK + j] = static_cast<iotype>(i / 128 * 8 + j / 64);
      // matrix_a[i * inK + j] = static_cast<iotype>(i == j ? i : 0);
    }
  }
  for (int i = 0; i < inN; i++)
  {
    for (int j = 0; j < inK; j++)
    {
      matrix_b[i * inK + j] = static_cast<iotype>(dist(rng));
      // matrix_b[i * inK + j] = static_cast<iotype>(i / 256 * 8 + j / 64);
      // matrix_b[i * inK + j] = static_cast<iotype>(i == j ? i : 0);
    }
  }

  iotype *device_matrix_a = nullptr;
  iotype *device_matrix_b = nullptr;
  CUDA_CHECK(cudaMalloc(&device_matrix_a, matrix_a.size() * sizeof(iotype)));
  CUDA_CHECK(cudaMemcpy(device_matrix_a,
                        matrix_a.data(),
                        matrix_a.size() * sizeof(iotype),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&device_matrix_b, matrix_b.size() * sizeof(iotype)));
  CUDA_CHECK(cudaMemcpy(device_matrix_b,
                        matrix_b.data(),
                        matrix_b.size() * sizeof(iotype),
                        cudaMemcpyHostToDevice));
  iotype *device_matrix_c = nullptr;
  CUDA_CHECK(cudaMalloc(&device_matrix_c, inM * inN * sizeof(iotype)));
  auto out_matrix_layout = make_layout(make_shape(inM, inN), make_stride(inN, _1()));

  // Tensormap: this is used for cp.async, NOT tcgen05.mma.
  //
  // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7
  //
  // There's a global memory part and a shared memory part. The global memory has
  // to have the first stride as 1, and it doesn't even take the first stride as input.
  // So we lead with the K dimension and then M.
  //
  // Then the shared memory part - it only takes in the dimension, not the stride.
  //
  // Element stride is something unintuitive, it's not the stride, but how many elements
  // in each dimension to step each time, so can be used to take, e.g. one row per two rows.
  // We don't do that so leave that as all ones.
  //
  // Interleave is none because we're using swizzling instead. If we don't use swizzle,
  // we'd have to interleave in MMA but interleaving requires a 3D tensor here so that's
  // complicated, so just don't interleave.
  //
  // Swizzling seems to require that the swizzling size matches the leading dimension of
  // the tensor, so if we have K = 64 with bfloat16 type then swizzling has to be 128B.
  alignas(64) CUtensorMap tensormap_a{};
  const cuuint64_t global_dim_a[2] = {
      static_cast<cuuint64_t>(inK),
      static_cast<cuuint64_t>(inM),
  };
  const cuuint64_t global_stride_a[1] = {
      static_cast<cuuint64_t>(inK * sizeof(iotype)),
  };
  const cuuint32_t box_dim_a[2] = {
      static_cast<cuuint32_t>(size<2>(tma_tile_shape)),
      static_cast<cuuint32_t>(size<0>(tma_tile_shape)),
  };
  const cuuint32_t element_stride[2] = {1u, 1u};

  CU_CHECK(cuTensorMapEncodeTiled(
      &tensormap_a,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      device_matrix_a,
      global_dim_a,
      global_stride_a,
      box_dim_a,
      element_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

  CUtensorMap *device_tensormap_a = nullptr;
  CUDA_CHECK(cudaMalloc(&device_tensormap_a, sizeof(CUtensorMap)));
  CUDA_CHECK(cudaMemcpy(device_tensormap_a,
                        &tensormap_a,
                        sizeof(CUtensorMap),
                        cudaMemcpyHostToDevice));

  auto smem_layout_a = make_layout(select<2, 0>(tma_tile_shape));

  alignas(64) CUtensorMap tensormap_b{};
  const cuuint64_t global_dim_b[2] = {
      static_cast<cuuint64_t>(inK),
      static_cast<cuuint64_t>(inN),
  };
  const cuuint64_t global_stride_b[1] = {
      static_cast<cuuint64_t>(inK * sizeof(iotype)),
  };
  const cuuint32_t box_dim_b[2] = {
      static_cast<cuuint32_t>(size<2>(tma_tile_shape)),
      static_cast<cuuint32_t>(size<1>(tma_tile_shape)),
  };

  CU_CHECK(cuTensorMapEncodeTiled(
      &tensormap_b,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      device_matrix_b,
      global_dim_b,
      global_stride_b,
      box_dim_b,
      element_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

  CUtensorMap *device_tensormap_b = nullptr;
  CUDA_CHECK(cudaMalloc(&device_tensormap_b, sizeof(CUtensorMap)));
  CUDA_CHECK(cudaMemcpy(device_tensormap_b,
                        &tensormap_b,
                        sizeof(CUtensorMap),
                        cudaMemcpyHostToDevice));

  auto smem_layout_b = make_layout(select<2, 1>(tma_tile_shape));

  auto grid_shape = ceil_div(in_shape, tma_tile_shape);
  dim3 grid(size<0>(grid_shape), size<1>(grid_shape), 1);

  gemm_kernel<<<grid, 128>>>(
      device_tensormap_a,
      device_tensormap_b,
      device_matrix_a,
      device_matrix_b,
      device_matrix_c,
      out_matrix_layout,
      in_shape,
      mma_tile_shape,
      tma_tile_shape,
      smem_layout_a,
      smem_layout_b);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  /* BEGIN cutlass reference kernel invocation */
  std::vector<iotype> kernel_matrix_c(inM * inN);
  std::vector<iotype> reference_matrix_c(inM * inN);
  iotype *device_reference_matrix_c = nullptr;
  CUDA_CHECK(cudaMalloc(&device_reference_matrix_c,
                        reference_matrix_c.size() * sizeof(iotype)));

  using ReferenceGemm = cutlass::gemm::device::Gemm<
      iotype, cutlass::layout::RowMajor,
      iotype, cutlass::layout::ColumnMajor,
      iotype, cutlass::layout::RowMajor,
      acctype,
      cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80>;

  ReferenceGemm reference_gemm;

  cutlass::Status status = reference_gemm({{inM, static_cast<int>(inN), static_cast<int>(inK)},
                                           {device_matrix_a, static_cast<int>(inK)},
                                           {device_matrix_b, static_cast<int>(inK)},
                                           {device_reference_matrix_c, static_cast<int>(inN)},
                                           {device_reference_matrix_c, static_cast<int>(inN)},
                                           {acctype(1), acctype(0)}});

  if (status != cutlass::Status::kSuccess)
  {
    std::fprintf(stderr, "CUTLASS GEMM launch failed: %d\n", int(status));
    std::exit(EXIT_FAILURE);
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(kernel_matrix_c.data(),
                        device_matrix_c,
                        kernel_matrix_c.size() * sizeof(iotype),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(reference_matrix_c.data(),
                        device_reference_matrix_c,
                        reference_matrix_c.size() * sizeof(iotype),
                        cudaMemcpyDeviceToHost));

  int mismatch_count = 0;
  float max_abs_diff = 0.0f;
  int max_abs_diff_row = 0;
  int max_abs_diff_col = 0;
  for (int row = 0; row < inM; ++row)
  {
    for (int col = 0; col < inN; ++col)
    {
      int idx = row * int(inN) + col;
      float kernel_value = static_cast<float>(kernel_matrix_c[idx]);
      float reference_value = static_cast<float>(reference_matrix_c[idx]);
      float abs_diff = std::fabs(kernel_value - reference_value);
      if (abs_diff != 0.0f)
      {
        ++mismatch_count;
      }
      if (abs_diff > max_abs_diff)
      {
        max_abs_diff = abs_diff;
        max_abs_diff_row = row;
        max_abs_diff_col = col;
      }
    }
  }

  std::printf("Comparison against CUTLASS reference:\n");
  std::printf("  mismatches: %d / %d\n", mismatch_count, inM * int(inN));
  std::printf("  max_abs_diff: %.6f at (%d, %d)\n",
              max_abs_diff,
              max_abs_diff_row,
              max_abs_diff_col);

  constexpr int print_rows = 8;
  constexpr int print_cols = 8;
  std::printf("Top-left %dx%d of device_matrix_c:\n", print_rows, print_cols);
  for (int row = 0; row < print_rows; ++row)
  {
    for (int col = 0; col < print_cols; ++col)
    {
      std::printf("%9.3f ", static_cast<float>(kernel_matrix_c[row * int(inN) + col]));
    }
    std::printf("\n");
  }

  std::printf("Top-left %dx%d of device_reference_matrix_c:\n", print_rows, print_cols);
  for (int row = 0; row < print_rows; ++row)
  {
    for (int col = 0; col < print_cols; ++col)
    {
      std::printf("%9.3f ", static_cast<float>(reference_matrix_c[row * int(inN) + col]));
    }
    std::printf("\n");
  }

  /* END cutlass refernce kernel invocation */

  CUDA_CHECK(cudaFree(device_tensormap_a));
  CUDA_CHECK(cudaFree(device_tensormap_b));
  CUDA_CHECK(cudaFree(device_matrix_a));
  CUDA_CHECK(cudaFree(device_matrix_b));
  CUDA_CHECK(cudaFree(device_matrix_c));
  CUDA_CHECK(cudaFree(device_reference_matrix_c));
  return 0;
}
