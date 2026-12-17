#include "gpu/execution.h"

// The resident population is private to this translation unit. Field transfers
// and diffusion are linked separately and shared with the component tests.
#include "simulation/population/setup.h"
#include "simulation/population/observation.h"
#include "simulation/population/snapshot.h"
#include "simulation/population/timestep.h"
#include "simulation/population/checkpoint.h"
