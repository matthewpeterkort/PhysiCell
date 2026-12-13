#pragma once

namespace BioFVM
{
void prepare_standalone_context();
void gpu_finish_pending_work();
void gpu_release_standalone_context();
}
