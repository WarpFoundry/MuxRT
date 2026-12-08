// Compatibility path: the CUDA fixed-pool adapter belongs to the CUDA device plugin.
// New builds add -Isrc/plugins/devices/cuda/native/include alongside -Isrc/platform/native/include.
#pragma once
#include "../../../plugins/devices/cuda/native/include/muxrt/cuda_fixed_pool.hpp"
