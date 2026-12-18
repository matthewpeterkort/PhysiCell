#include "context.h"
#include "execution.h"

namespace BioFVM
{
void initialize_backend();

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
            initialize_backend();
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
