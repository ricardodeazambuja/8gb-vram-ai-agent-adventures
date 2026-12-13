// Phase 1.1: read bandwidth of system RAM, by thread count.
// Build: gcc -O3 -march=native -fopenmp membw.c -o membw     Run: ./membw [MiB=2048] [reps=5]
// Each thread sums its own slice of a buffer much bigger than the 9 MiB L3, with AVX2 loads.
// Prints, per thread count, the best and median GB/s (10^9 bytes/s) over reps.
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    size_t mib = argc > 1 ? atol(argv[1]) : 2048;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    size_t n = mib * 1024 * 1024 / sizeof(float);
    float *buf = aligned_alloc(64, n * sizeof(float));
    memset(buf, 1, n * sizeof(float));   // fault every page in before timing
    int maxt = omp_get_max_threads();
    volatile float sink = 0;
    for (int t = 1; t <= maxt; t++) {
        double gbs[64];
        for (int r = 0; r < reps; r++) {
            double t0 = now();
            float total = 0;
#pragma omp parallel num_threads(t) reduction(+ : total)
            {
                int id = omp_get_thread_num();
                size_t lo = n * id / t, hi = n * (id + 1) / t;
                lo = (lo + 63) & ~(size_t)63; hi &= ~(size_t)63;
                __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                for (size_t i = lo; i < hi; i += 32) {
                    a0 = _mm256_add_ps(a0, _mm256_load_ps(buf + i));
                    a1 = _mm256_add_ps(a1, _mm256_load_ps(buf + i + 8));
                    a2 = _mm256_add_ps(a2, _mm256_load_ps(buf + i + 16));
                    a3 = _mm256_add_ps(a3, _mm256_load_ps(buf + i + 24));
                }
                float o[8]; _mm256_storeu_ps(o, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                for (int k = 0; k < 8; k++) total += o[k];
            }
            double dt = now() - t0;
            sink += total;
            gbs[r] = n * sizeof(float) / dt / 1e9;
        }
        qsort(gbs, reps, sizeof(double), cmp);
        printf("threads %2d  best %6.2f  median %6.2f GB/s\n", t, gbs[reps - 1], gbs[reps / 2]);
        fflush(stdout);
    }
    return sink == 12345.0f;
}
