// Compatibility path: the CUDA fixed-pool adapter belongs to the CUDA device plugin.
// New builds add -Iplugins/devices/cuda/native/include alongside -Iplatform/native/include.
#pragma once
#include "../../../plugins/devices/cuda/native/include/muxrt/cuda_fixed_pool.hpp"
