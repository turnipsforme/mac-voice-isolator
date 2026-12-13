// C API of Engine/hush-core (NVIDIA Real-time RE-USE). See Engine/hush-core/src/ffi.rs.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct ReuseEngine ReuseEngine;

ReuseEngine *reuse_create(const char *model_path, uint32_t layers, uint32_t sample_rate, uint32_t threads);
void reuse_destroy(ReuseEngine *engine);
const float *reuse_process(ReuseEngine *engine, const float *input, size_t count, size_t *out_count);
uint32_t reuse_latency(const ReuseEngine *engine);
uint32_t reuse_worker_threads(const ReuseEngine *engine);
void reuse_reset(ReuseEngine *engine);
