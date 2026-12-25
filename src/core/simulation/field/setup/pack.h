#pragma once

#include "simulation/field/device.h"

namespace BioFVM
{
gpu_solver_params resident_diffusion_parameters(const Microenvironment& field, double dt);
Device_Field prepare_device_field(const Microenvironment& field, double dt, unsigned int devices);
}
