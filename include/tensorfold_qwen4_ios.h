#ifndef TENSORFOLD_QWEN4_IOS_H
#define TENSORFOLD_QWEN4_IOS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TfQwen4Handle TfQwen4Handle;

typedef struct {
    char device_name[128];
    char arch_name[64];
    uint32_t gpu_generation;
    uint32_t has_tensor_units;
    uint32_t has_metal4;
    int32_t os_major;
    int32_t os_minor;
    int32_t os_patch;
    uint64_t recommended_max_working_set;
    uint64_t max_buffer_length;
    uint64_t current_allocated_size;
    uint64_t physical_memory;
    uint64_t proc_available_memory;
    uint64_t phys_footprint;
    uint32_t shaders_passed;
    uint32_t shaders_total;
    double shader_compile_ms;
    char shader_report[2048];
} TfIosDeviceInfo;

typedef struct {
    uint64_t target_mb;
    uint64_t allocated_mb;
    uint64_t metal_allocated_at_peak;
    uint64_t proc_available_before;
    uint64_t proc_available_at_peak;
    uint64_t proc_available_after;
    uint64_t phys_footprint_at_peak;
    uint32_t stopped_by_headroom;
    uint32_t stopped_by_alloc_fail;
} TfIosMemoryRampResult;

typedef struct {
    uint64_t file_size_bytes;
    double ple_4kb_avg_us;
    double ple_4kb_iops;
    double expert_768kb_avg_ms;
    double expert_768kb_mb_s;
    int32_t status;
    char error_msg[256];
} TfIosNvmeBenchResult;

typedef struct {
    const char *model_dir;
    uint32_t context_len;
    uint32_t max_batch_rows;
    uint32_t expert_cache_mb; /* 0 = auto from os_proc_available_memory */
    uint32_t use_q8_backbone; /* 1 = enable OTF Q8 decode backbone when BF16 */
    uint32_t pread_mode;      /* 1 = zero-VA pread() for PLE/embed/experts */
} TfQwen4OpenParams;

typedef struct {
    const char *prompt;
    const char *system_prompt;
    uint32_t max_new_tokens;
    float temperature;
    float top_p;
    uint32_t top_k;
    float presence_penalty;
    uint32_t enable_thinking;
    uint32_t raw_prompt;
    uint64_t seed;
} TfQwen4GenParams;

typedef struct {
    const uint8_t *rgb;
    uint32_t width;
    uint32_t height;
    uint32_t max_tokens; /* 0 = default (256) */
} TfQwen4Image;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    double prefill_ms;
    double decode_ms;
    double prefill_tok_s;
    double decode_tok_s;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    double expert_io_ms;
    uint64_t ple_reads;
    double ple_io_ms;
    uint64_t metal_allocated_bytes;
    uint64_t proc_available_bytes;
    uint64_t phys_footprint_bytes;
} TfQwen4GenStats;

typedef struct {
    uint64_t metal_allocated_bytes;
    uint64_t proc_available_bytes;
    uint64_t phys_footprint_bytes;
    uint64_t expert_cache_slots_used;
    uint64_t expert_cache_slots_total;
    uint64_t expert_cache_bytes;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint32_t resident_all_experts;
    uint32_t context_capacity;
    uint32_t current_pos;
} TfQwen4MemoryStats;

/* Return non-zero from token callback to cancel generation early. */
typedef int (*TfTokenCallback)(
    const char *utf8_bytes,
    size_t utf8_len,
    uint32_t token_id,
    uint32_t is_thinking,
    void *user_ctx
);

typedef void (*TfLoadProgressCallback)(
    const char *stage,
    float progress_0_to_1,
    const char *detail,
    void *user_ctx
);

int tf_ios_probe_device(TfIosDeviceInfo *out_info, int compile_shaders);
int tf_ios_probe_memory_ramp(
    uint64_t max_mb,
    uint64_t min_headroom_mb,
    TfIosMemoryRampResult *out_result
);
int tf_ios_probe_nvme_pread(
    const char *scratch_dir,
    uint32_t size_mb,
    TfIosNvmeBenchResult *out_result
);

int tf_qwen4_open(
    const TfQwen4OpenParams *params,
    TfLoadProgressCallback progress_cb,
    void *progress_ctx,
    TfQwen4Handle **out_handle,
    char *err_buf,
    size_t err_cap
);

int tf_qwen4_generate(
    TfQwen4Handle *handle,
    const TfQwen4GenParams *params,
    TfTokenCallback token_cb,
    void *token_ctx,
    TfQwen4GenStats *out_stats,
    char *err_buf,
    size_t err_cap
);

int tf_qwen4_generate_multimodal(
    TfQwen4Handle *handle,
    const TfQwen4GenParams *params,
    const TfQwen4Image *images,
    uint32_t image_count,
    uint32_t reset_state,
    TfTokenCallback token_cb,
    void *token_ctx,
    TfQwen4GenStats *out_stats,
    char *err_buf,
    size_t err_cap
);

int tf_qwen4_has_vision(TfQwen4Handle *handle);
void tf_qwen4_set_status_cb(TfQwen4Handle *handle, TfLoadProgressCallback cb, void *ctx);
void tf_qwen4_suspend_cache(TfQwen4Handle *handle);
int tf_qwen4_resume_cache(TfQwen4Handle *handle);
int tf_qwen4_reset(TfQwen4Handle *handle);
int tf_qwen4_stats(TfQwen4Handle *handle, TfQwen4MemoryStats *out_stats);
void tf_qwen4_close(TfQwen4Handle *handle);

#ifdef __cplusplus
}
#endif

#endif /* TENSORFOLD_QWEN4_IOS_H */
