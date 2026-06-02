/* Smoke test: load the model, print hparams, sanity-check a few tensors. */
#include "model.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] :
        getenv("LOCALVQE_MODEL");
    if (!path) {
        fprintf(stderr, "usage: test_load <model.gguf>  (or set LOCALVQE_MODEL)\n");
        return 77;  /* skip */
    }
    lv_model m;
    if (lv_model_load(path, &m, 1) != 0) { fprintf(stderr, "load failed\n"); return 1; }

    int fail = 0;
    struct { const char *name; int64_t ne0, ne1, ne2, ne3; } expect[] = {
        { "encoder.conv.weight", 512, 1, 512, 1 },
        { "decoder.linear.weight", 512, 512, 1, 1 },
        { "mic_enc1.conv.weight", 4, 4, 2, 32 },
        { "bottleneck.input_proj.weight", 320, 162, 1, 1 },
        { "mask.v_real", 3, 1, 1, 1 },
    };
    for (size_t i = 0; i < sizeof(expect) / sizeof(expect[0]); i++) {
        lv_tensor *t = lv_model_weight(&m, expect[i].name);
        if (!t) { fprintf(stderr, "MISSING %s\n", expect[i].name); fail = 1; continue; }
        if (t->ne[0] != expect[i].ne0 || t->ne[1] != expect[i].ne1 ||
            t->ne[2] != expect[i].ne2 || t->ne[3] != expect[i].ne3) {
            fprintf(stderr, "SHAPE %s: got (%lld,%lld,%lld,%lld)\n", expect[i].name,
                    (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
            fail = 1;
        }
    }
    if (m.n_tensors < 100) { fprintf(stderr, "too few tensors: %d\n", m.n_tensors); fail = 1; }
    lv_model_free(&m);
    printf(fail ? "FAIL\n" : "OK\n");
    return fail;
}
