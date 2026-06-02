/*
 * End-to-end regression test against the reference engine's committed fixture.
 *
 *   test_regression <model.gguf> <regression_input.f32> <expected.out.f32>
 *
 * Input is 32000 raw LE float32 (16000 mic, then 16000 ref); expected is
 * 16000 LE float32. Passes if max abs diff < 1e-2 (the reference's own
 * tolerance). Exits 77 (skip) if any path is missing.
 */
#include "localvqe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 16000

static float *read_f32(const char *path, long expect) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    float *b = (float *)malloc((size_t)expect * sizeof(float));
    long got = (long)fread(b, sizeof(float), (size_t)expect, f);
    fclose(f);
    if (got != expect) { free(b); return NULL; }
    return b;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: test_regression model input.f32 expected.f32\n"); return 77; }
    float *in = read_f32(argv[2], 2 * N);
    float *exp = read_f32(argv[3], N);
    if (!in || !exp) { fprintf(stderr, "fixture missing/short -> skip\n"); return 77; }

    localvqe_ctx *ctx = localvqe_new(argv[1]);
    if (!ctx) { fprintf(stderr, "model load failed -> skip\n"); return 77; }

    float *out = (float *)calloc(N, sizeof(float));
    if (localvqe_process_f32(ctx, in, in + N, N, out) != 0) {
        fprintf(stderr, "process failed: %s\n", localvqe_last_error(ctx));
        return 1;
    }
    double maxd = 0, sumsq = 0, refsq = 0;
    for (int i = 0; i < N; i++) {
        double d = fabs((double)out[i] - exp[i]);
        if (d > maxd) maxd = d;
        sumsq += d * d; refsq += (double)exp[i] * exp[i];
    }
    double reldiff = sqrt(sumsq / (refsq + 1e-30));
    printf("regression: max_abs_diff=%.3e reldiff=%.3e (tol max<1e-2)\n", maxd, reldiff);
    localvqe_free(ctx); free(in); free(exp); free(out);
    int ok = maxd < 1e-2;
    printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
