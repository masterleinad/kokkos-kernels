// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS_ROCM_TPL_HPP_
#define KOKKOSBLAS_ROCM_TPL_HPP_

#if defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <KokkosBlas_tpl_spec.hpp>

#include <atomic>

namespace KokkosBlas {
namespace Impl {

RocBlasSingleton::RocBlasSingleton(int device) {
  KOKKOSKERNELS_IMPL_HIP_SAFE_CALL(hipSetDevice(device));
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_create_handle(&handle));
}

RocBlasSingleton::~RocBlasSingleton() { rocblas_destroy_handle(handle); }

namespace {
// Trivially destructible state, so that it stays valid for finalize hooks that run from atexit
// after static destructors. Handles are freed in a Kokkos finalize hook.
constexpr int max_rocblas_devices = 64;
std::atomic<RocBlasSingleton*> rocblas_handles[max_rocblas_devices];
std::atomic<bool> rocblas_hook_registered{false};

void destroy_rocblas_handles() {
  for (auto& h : rocblas_handles) delete h.exchange(nullptr);
}
}  // namespace

RocBlasSingleton& RocBlasSingleton::singleton(int device) {
  if (device < 0 || device >= max_rocblas_devices) Kokkos::abort("ROCBLAS: device id out of range\n");
  // rocBLAS calls must be issued with the handle's device being current.
  KOKKOSKERNELS_IMPL_HIP_SAFE_CALL(hipSetDevice(device));
  RocBlasSingleton* p = rocblas_handles[device].load();
  if (p == nullptr) {
    auto* created = new RocBlasSingleton(device);
    if (rocblas_handles[device].compare_exchange_strong(p, created)) {
      p = created;
      if (!rocblas_hook_registered.exchange(true)) Kokkos::push_finalize_hook(destroy_rocblas_handles);
    } else {
      delete created;  // another thread won the race; p now holds its handle
    }
  }
  return *p;
}

RocBlasSingleton& RocBlasSingleton::singleton() {
  int device = 0;
  KOKKOSKERNELS_IMPL_HIP_SAFE_CALL(hipGetDevice(&device));
  return singleton(device);
}

bool RocBlasSingleton::is_initialized() {
  for (auto& h : rocblas_handles)
    if (h.load() != nullptr) return true;
  return false;
}

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // defined (KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)

#endif  // KOKKOSBLAS_ROCM_TPL_HPP_
