/* Load model once, process a clip N times; report ms/frame and realtime factor. */
#include "localvqe.h"
#include "npy.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: bench model mic.npy ref.npy [iters]\n"); return 2; }
    int iters = argc > 4 ? atoi(argv[4]) : 5;
    int64_t nm, nr;
    float *mic = npy_load_f32(argv[2], &nm);
    float *ref = npy_load_f32(argv[3], &nr);
    if (!mic || !ref) return 1;
    int64_t n = nm < nr ? nm : nr;
    localvqe_ctx *ctx = localvqe_new(argv[1]);
    if (!ctx) return 1;
    int hop = localvqe_hop_length(ctx);
    int64_t frames = n / hop;
    float *out = malloc((size_t)n * sizeof(float));

    localvqe_process_f32(ctx, mic, ref, (int)n, out);  /* warm up */

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) localvqe_process_f32(ctx, mic, ref, (int)n, out);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double per_clip = sec / iters;
    double audio_sec = (double)n / 16000.0;
    printf("%lld frames x %d iters: %.3f s total, %.4f s/clip, %.3f ms/frame, %.2fx realtime\n",
           (long long)(frames * iters), iters, sec, per_clip,
           per_clip / frames * 1000.0, audio_sec / per_clip);
    localvqe_free(ctx); free(mic); free(ref); free(out);
    return 0;
}
