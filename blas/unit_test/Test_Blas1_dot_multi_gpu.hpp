// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <KokkosBlas1_dot.hpp>
#include <KokkosKernels_TestUtils.hpp>
#if defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS) || defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <KokkosBlas_tpl_spec.hpp>
#endif

// Runs KokkosBlas::dot (cuBLAS/rocBLAS TPL when enabled) on an execution space
// instance bound to each available device, while a different device is
// current, and checks that the right per-device handle is used.
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
namespace Test {

TEST_F(TestCategory, blas1_dot_multi_gpu) {
#if defined(KOKKOS_ENABLE_SYCL)
  // Kokkos::SYCL only accepts Level Zero devices on Intel GPUs.
  std::vector<sycl::device> sycl_devices;
  for (const auto& dev : sycl::device::get_devices(sycl::info::device_type::gpu))
    if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) sycl_devices.push_back(dev);
  int num_devices = static_cast<int>(sycl_devices.size());
#else
  int num_devices     = Kokkos::num_devices();
#endif
  if (num_devices < 2) GTEST_SKIP() << "Requires at least 2 devices";

  std::vector<Kokkos::DefaultExecutionSpace> execs(num_devices);

  // Restore the originally active device so later tests are unaffected.
#if defined(KOKKOS_ENABLE_CUDA)
  int original_device = 0;
  ASSERT_EQ(cudaGetDevice(&original_device), cudaSuccess);
#elif defined(KOKKOS_ENABLE_HIP)
  int original_device = 0;
  ASSERT_EQ(hipGetDevice(&original_device), hipSuccess);
#endif

#if defined(KOKKOS_ENABLE_CUDA)
  std::vector<cudaStream_t> streams(num_devices);
  for (int d = 0; d < num_devices; ++d) {
    ASSERT_EQ(cudaSetDevice(d), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&streams[d]), cudaSuccess);
    execs[d] = Kokkos::DefaultExecutionSpace(streams[d]);
  }
#elif defined(KOKKOS_ENABLE_HIP)
  std::vector<hipStream_t> streams(num_devices);
  for (int d = 0; d < num_devices; ++d) {
    ASSERT_EQ(hipSetDevice(d), hipSuccess);
    ASSERT_EQ(hipStreamCreate(&streams[d]), hipSuccess);
    execs[d] = Kokkos::DefaultExecutionSpace(streams[d]);
  }
#elif defined(KOKKOS_ENABLE_SYCL)
  // One in-order queue per device; SYCL has no notion of a "current" device.
  for (int d = 0; d < num_devices; ++d) {
    execs[d] = Kokkos::SYCL(sycl::queue(sycl_devices[d], sycl::property::queue::in_order()));
  }
#endif

  constexpr int N = 1000;
  for (int d = 0; d < num_devices; ++d) {
#if defined(KOKKOS_ENABLE_CUDA)
    // Make a *different* device current to verify that the library selects the
    // device of the execution space instance, not the active one.
    ASSERT_EQ(cudaSetDevice((d + 1) % num_devices), cudaSuccess);

    ASSERT_EQ(execs[d].cuda_device(), d);
    ASSERT_EQ(cudaSetDevice((d + 1) % num_devices), cudaSuccess);
#elif defined(KOKKOS_ENABLE_HIP)
    // Make a *different* device current to verify that the library selects the
    // device of the execution space instance, not the active one.
    ASSERT_EQ(hipSetDevice((d + 1) % num_devices), hipSuccess);
    ASSERT_EQ(execs[d].hip_device(), d);
    ASSERT_EQ(hipSetDevice((d + 1) % num_devices), hipSuccess);
#elif defined(KOKKOS_ENABLE_SYCL)
    ASSERT_TRUE(execs[d].sycl_queue().get_device() == sycl_devices[d]);
#endif

    using view_t = Kokkos::View<double*, Kokkos::DefaultMemorySpace>;
    using res_t  = Kokkos::View<double, Kokkos::DefaultMemorySpace>;
    view_t x(Kokkos::view_alloc(execs[d], "x"), N), y(Kokkos::view_alloc(execs[d], "y"), N);
    res_t r(Kokkos::view_alloc(execs[d], "r"));
    Kokkos::deep_copy(execs[d], x, 2.0);
    Kokkos::deep_copy(execs[d], y, 3.0);

    KokkosBlas::dot(execs[d], r, x, y);
    execs[d].fence();

    double result = 0;
    Kokkos::deep_copy(execs[d], result, r);
    execs[d].fence();
    EXPECT_DOUBLE_EQ(result, 6.0 * N) << "device " << d;

#if defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
    int current = -1;
    ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
    EXPECT_EQ(current, d) << "cuBLAS singleton must make the stream's device current";

    // Distinct devices must use distinct handles; same device the same one.
    auto& h0 = KokkosBlas::Impl::CudaBlasSingleton::singleton(d);
    EXPECT_EQ(&h0, &KokkosBlas::Impl::CudaBlasSingleton::singleton(d));
    if (d > 0) EXPECT_NE(&h0, &KokkosBlas::Impl::CudaBlasSingleton::singleton(0));
#elif defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
    int current = -1;
    ASSERT_EQ(hipGetDevice(&current), hipSuccess);
    EXPECT_EQ(current, d) << "rocBLAS singleton must make the stream's device current";

    // Distinct devices must use distinct handles; same device the same one.
    auto& h0 = KokkosBlas::Impl::RocBlasSingleton::singleton(d);
    EXPECT_EQ(&h0, &KokkosBlas::Impl::RocBlasSingleton::singleton(d));
    if (d > 0) EXPECT_NE(&h0, &KokkosBlas::Impl::RocBlasSingleton::singleton(0));
#endif
  }
  execs.clear();
#if defined(KOKKOS_ENABLE_CUDA)
  for (int d = 0; d < num_devices; ++d) {
    ASSERT_EQ(cudaSetDevice(d), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(streams[d]), cudaSuccess);
  }
  ASSERT_EQ(cudaSetDevice(original_device), cudaSuccess);
#elif defined(KOKKOS_ENABLE_HIP)
  for (int d = 0; d < num_devices; ++d) {
    ASSERT_EQ(hipSetDevice(d), hipSuccess);
    ASSERT_EQ(hipStreamDestroy(streams[d]), hipSuccess);
  }
  ASSERT_EQ(hipSetDevice(original_device), hipSuccess);
#endif
}

}  // namespace Test
#endif
