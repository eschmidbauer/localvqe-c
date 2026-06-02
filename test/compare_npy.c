/* Compare two float32 .npy files: prints max/mean abs diff and correlation. */
#include "npy.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: compare_npy a.npy b.npy [max_tol]\n"); return 2; }
    float tol = argc > 3 ? (float)atof(argv[3]) : 1e-3f;
    int64_t na, nb;
    float *a = npy_load_f32(argv[1], &na);
    float *b = npy_load_f32(argv[2], &nb);
    if (!a || !b) return 2;
    int64_t n = na < nb ? na : nb;
    if (na != nb) fprintf(stderr, "WARN: lengths differ (%lld vs %lld), comparing %lld\n",
                          (long long)na, (long long)nb, (long long)n);
    double maxd = 0, sumd = 0, sa = 0, sb = 0, sab = 0, saa = 0, sbb = 0;
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > maxd) maxd = d;
        sumd += d;
        sa += a[i]; sb += b[i]; sab += (double)a[i] * b[i];
        saa += (double)a[i] * a[i]; sbb += (double)b[i] * b[i];
    }
    double mean = sumd / n;
    double cov = sab / n - (sa / n) * (sb / n);
    double va = saa / n - (sa / n) * (sa / n);
    double vb = sbb / n - (sb / n) * (sb / n);
    double corr = cov / (sqrt(va * vb) + 1e-30);
    printf("n=%lld max_abs_diff=%.3e mean_abs_diff=%.3e corr=%.6f\n",
           (long long)n, maxd, mean, corr);
    free(a); free(b);
    int ok = maxd <= tol;
    printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
