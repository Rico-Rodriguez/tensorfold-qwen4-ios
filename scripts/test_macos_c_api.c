#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tensorfold_qwen4_ios.h"

static void on_progress(const char *stage, float pct, const char *detail, void *ctx) {
    (void)ctx;
    fprintf(stderr, "[load %3.0f%%] %s: %s\n", pct * 100.0f, stage, detail);
}

static int on_token(const char *bytes, size_t len, uint32_t tok_id, uint32_t is_think, void *ctx) {
    (void)tok_id;
    (void)is_think;
    (void)ctx;
    fwrite(bytes, 1, len, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_dir> [expert_cache_mb] [max_new_tokens] [prompt]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    uint32_t cache_mb = (argc >= 3) ? (uint32_t)atoi(argv[2]) : 2048;
    uint32_t max_new = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 64;
    const char *prompt = (argc >= 5) ? argv[4] : "In two concise sentences, explain what Mixture of Experts is.";

    TfIosDeviceInfo dev;
    if (tf_ios_probe_device(&dev, 0) == 0) {
        fprintf(stderr, "Device: %s (%s, gen %u, NAX=%u, Metal4=%u, ws=%.2f GiB)\n",
                dev.device_name, dev.arch_name, dev.gpu_generation,
                dev.has_tensor_units, dev.has_metal4,
                (double)dev.recommended_max_working_set / (1024.0 * 1024.0 * 1024.0));
    }

    TfQwen4OpenParams op;
    memset(&op, 0, sizeof(op));
    op.model_dir = dir;
    op.context_len = 4096;
    op.max_batch_rows = 128;
    op.expert_cache_mb = cache_mb;
    op.use_q8_backbone = 0;
    op.pread_mode = 1;

    TfQwen4Handle *h = NULL;
    char err[512] = {0};
    int rc = tf_qwen4_open(&op, on_progress, NULL, &h, err, sizeof(err));
    if (rc != 0 || !h) {
        fprintf(stderr, "tf_qwen4_open failed (%d): %s\n", rc, err);
        return 1;
    }

    TfQwen4MemoryStats ms;
    tf_qwen4_stats(h, &ms);
    fprintf(stderr, "Loaded! Metal=%.2f GiB | Footprint=%.2f GiB | ResidentAll=%u | CacheSlots=%llu/%llu (%.2f GiB)\n",
            (double)ms.metal_allocated_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)ms.phys_footprint_bytes / (1024.0 * 1024.0 * 1024.0),
            ms.resident_all_experts,
            (unsigned long long)ms.expert_cache_slots_used,
            (unsigned long long)ms.expert_cache_slots_total,
            (double)ms.expert_cache_bytes / (1024.0 * 1024.0 * 1024.0));

    TfQwen4GenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.prompt = prompt;
    gp.max_new_tokens = max_new;
    gp.temperature = 0.0f;
    gp.top_p = 1.0f;
    gp.top_k = 1;
    gp.enable_thinking = 0;
    gp.seed = 42;

    TfQwen4GenStats gs;
    fprintf(stderr, "\n--- Output ---\n");
    rc = tf_qwen4_generate(h, &gp, on_token, NULL, &gs, err, sizeof(err));
    fprintf(stderr, "\n--- End ---\n");
    if (rc != 0) {
        fprintf(stderr, "tf_qwen4_generate failed (%d): %s\n", rc, err);
        tf_qwen4_close(h);
        return 1;
    }

    unsigned long long tot = gs.expert_cache_hits + gs.expert_cache_misses;
    double hit_pct = tot ? (100.0 * (double)gs.expert_cache_hits / (double)tot) : 100.0;
    fprintf(stderr, "Stats: prefill=%u tok (%.1f tok/s, %.0f ms) | decode=%u tok (%.1f tok/s, %.0f ms) | cache=%llu/%llu hits (%.1f%%, io=%.0f ms) | Metal=%.2f GiB\n",
            gs.prompt_tokens, gs.prefill_tok_s, gs.prefill_ms,
            gs.generated_tokens, gs.decode_tok_s, gs.decode_ms,
            (unsigned long long)gs.expert_cache_hits, tot, hit_pct, gs.expert_io_ms,
            (double)gs.metal_allocated_bytes / (1024.0 * 1024.0 * 1024.0));

    tf_qwen4_close(h);
    return 0;
}
