#include "context.h"
#include "execution.cuh"

#include <cstdlib>
#include <string_view>

namespace BioFVM
{
thread_local const ExecutionSpace* peer_execution = nullptr;

void initialize_execution()
{
    // Kokkos cannot be reinitialized after finalize. Python can invoke the
    // engine repeatedly, or embed it in a process that already owns Kokkos.
    struct Runtime
    {
        bool owner = !Kokkos::is_initialized();
        Runtime()
        {
            if (Kokkos::is_finalized())
                throw std::runtime_error("Kokkos has already been finalized");
            if (!owner)
                return;
            Kokkos::InitializationSettings settings;
#ifdef KOKKOS_ENABLE_SYCL
            const auto* requested = std::getenv("PHYSICELL_SYCL_DEVICE");
            const std::string_view target = requested ? requested : "gpu";
            if (target != "gpu" && target != "cpu")
                throw std::invalid_argument("PHYSICELL_SYCL_DEVICE must be gpu or cpu");
            const auto devices = sycl::device::get_devices();
            const auto selected = std::find_if(devices.begin(), devices.end(), [target](const sycl::device& d) {
                return target == "cpu" ? d.is_cpu() :
                    d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                    d.get_info<sycl::info::device::vendor_id>() == 0x8086;
            });
            if (selected == devices.end())
                throw std::runtime_error("No matching SYCL device. Check sycl-ls and ONEAPI_DEVICE_SELECTOR");
            if (!selected->has(sycl::aspect::fp64) || !selected->has(sycl::aspect::atomic64) ||
                !selected->has(sycl::aspect::usm_device_allocations) || !selected->has(sycl::aspect::usm_host_allocations))
                throw std::runtime_error("SYCL requires FP64, atomic64, and device and host USM");
            settings.set_device_id(static_cast<int>(selected - devices.begin()));
#endif
            Kokkos::initialize(settings);
        }
        ~Runtime()
        {
            if (owner && !Kokkos::is_finalized())
                Kokkos::finalize();
        }
    };
    static Runtime runtime;
}

void prepare_standalone_context() { initialize_execution(); }

void gpu_finish_pending_work()
{
    if (Kokkos::is_initialized() && !Kokkos::is_finalized())
        Kokkos::fence("PhysiCell run complete");
}

void gpu_release_standalone_context() { gpu_finish_pending_work(); }
} // namespace BioFVM
