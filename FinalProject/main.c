#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <malloc.h>
#include <stdint.h>
#include <windows.h>
#include <string.h>
#include <time.h>
#include "kmeans.h"

// gaussian generator parameters
#define PI 3.14159265358979323846
#define BLOB_RADIUS 100.0
#define BLOB_STDDEV 10.0


// asm test cases
void xmmkernel(void);
void ymmkernel(void);


int validate_data(const KMeansData* data); //validate input data
int allocate_arrays(KMeansData* data); //validate X[] and Y[]
void free_arrays(KMeansData* data); //free X[] and Y[]

double random_float(void); //uniform (0,1) from xorshift32
void rng_seed(unsigned int seed); //seeds our own PRNG (pseudo-random number generator)
void random_pair(double* num1, double* num2); //box-muller transform generates the gaussian pair
void generate_data(KMeansData* data); //guassian blob coords
int boundary_tests(const KMeansData* base_data); //boundary tests: 7, 1003, 1005

typedef struct {
    double mean;
    double median;
    double stddev;
    double min;
} TimingStats;

void initialize_centroids(const KMeansData* data, float* centroid_X, float* centroid_Y); //centroids for X and Y
void timer_init(void); //caches the QPC (QueryPerformanceCounter) frequency once
int benchmark_kmeans(const KMeansData* data, AssignFn assign,
    float* centroid_X, float* centroid_Y, int* labels, float* min_d2,
    ClusterSums* sums, int runs, TimingStats* stats); //1 warm-up + `runs` timed runs
int benchmark_assign(const KMeansData* data, AssignFn assign,
    float* centroid_X, float* centroid_Y, int* labels, float* min_d2,
    int calls, int runs, TimingStats* stats); //times ONLY the assignment step
int measure_bandwidth(size_t bytes, int runs, double* best_gbps, double* mean_gbps); //copy test (GB/s)

DWORD_PTR pin_core(DWORD core); //pinned core
int run_sweep(int max_n, int reps); //N x K sweep -> CSV (run with --sweep)
int empty_cluster_experiment(void); //Policy A vs Policy B: events, cost, and inertia

//FOR TESTING
//known-answer tests for the C baseline
static void run_tests(void) {
    printf("-------------------------------------------------\n");
    printf("TESTS\n");

    //Test 1: README hand-worked example with the real rule (first K points = starting centroids)
    {
        float X[] = { 1.0f, 1.5f, 1.2f, 8.0f, 9.0f, 8.5f };
        float Y[] = { 1.0f, 2.0f, 0.8f, 8.0f, 9.5f, 9.0f };
        float cx[] = { X[0], X[1] };
        float cy[] = { Y[0], Y[1] };
        int labels[6];
        float d2[6];
        KMeansData d = { 0 };
        d.X = X; d.Y = Y; d.N = 6; d.K = 2;
        d.MAX_ITER = 100; d.TOL = 0.001f; d.FIXED_ITERS = 0;

        ClusterSums sums;
        KMeansResult r;
        cluster_sums_init(d.K, &sums);
        int run_ok = kmeans(&d, assign_c, cx, cy, labels, d2, &sums, &r, d.EMPTY_POLICY);
        compute_inertia(&d, assign_c, cx, cy, labels, d2, &r.inertia);
        cluster_sums_free(&sums);

        int ok = run_ok && r.converged && r.iterations == 3 && r.empty_events == 0 &&
            labels[0] == 0 && labels[1] == 0 && labels[2] == 0 &&
            labels[3] == 1 && labels[4] == 1 && labels[5] == 1 &&
            fabsf(cx[0] - 1.2333f) < 1e-3f && fabsf(cy[0] - 1.2667f) < 1e-3f &&
            fabsf(cx[1] - 8.5f) < 1e-3f && fabsf(cy[1] - 8.8333f) < 1e-3f &&
            fabs(r.inertia - 2.62) < 1e-3;
        printf("Test 1 (hand-worked example, converges): %s\n", ok ? "PASS" : "FAIL");
    }

    //Test 2: first 3 points identical, K = 3, one iteration -> clusters 1 and 2 stay empty
    {
        float X[] = { 1, 1, 1, 5, 6, 7, 8, 9 };
        float Y[] = { 1, 1, 1, 5, 6, 7, 8, 9 };
        float cx[] = { 1, 1, 1 };
        float cy[] = { 1, 1, 1 };
        int labels[8];
        float d2[8];
        KMeansData d = { 0 };
        d.X = X; d.Y = Y; d.N = 8; d.K = 3;
        d.MAX_ITER = 100; d.TOL = 0.0f; d.FIXED_ITERS = 1;

        ClusterSums sums;
        KMeansResult r;
        cluster_sums_init(d.K, &sums);
        int run_ok = kmeans(&d, assign_c, cx, cy, labels, d2, &sums, &r, d.EMPTY_POLICY);
        cluster_sums_free(&sums);

        int all_zero = 1;
        for (int i = 0; i < 8; i++) if (labels[i] != 0) all_zero = 0;

        //clusters 1 and 2 are empty and keep their old position (Policy A)
        int ok = run_ok && all_zero && r.iterations == 1 && r.empty_events == 2 &&
            cx[1] == 1.0f && cx[2] == 1.0f;
        printf("Test 2 (duplicate points / empty clusters): %s\n", ok ? "PASS" : "FAIL");
    }

    //Test 3: fixed mode runs exactly FIXED_ITERS iterations and never reports converged
    {
        float X[] = { 1.0f, 1.5f, 1.2f, 8.0f, 9.0f, 8.5f };
        float Y[] = { 1.0f, 2.0f, 0.8f, 8.0f, 9.5f, 9.0f };
        float cx[] = { X[0], X[1] };
        float cy[] = { Y[0], Y[1] };
        int labels[6];
        float d2[6];
        KMeansData d = { 0 };
        d.X = X; d.Y = Y; d.N = 6; d.K = 2;
        d.MAX_ITER = 100; d.TOL = 0.0f; d.FIXED_ITERS = 10;

        ClusterSums sums;
        KMeansResult r;
        cluster_sums_init(d.K, &sums);
        int run_ok = kmeans(&d, assign_c, cx, cy, labels, d2, &sums, &r, d.EMPTY_POLICY);
        cluster_sums_free(&sums);

        int ok = run_ok && r.iterations == 10 && r.converged == 0;
        printf("Test 3 (fixed iterations): %s\n", ok ? "PASS" : "FAIL");
    }

    //Test 4: Policy B on the duplicate-point dataset -> empty clusters relocate to the farthest points
    {
        float X[] = { 1, 1, 1, 5, 6, 7, 8, 9 };
        float Y[] = { 1, 1, 1, 5, 6, 7, 8, 9 };
        float cx[] = { 1, 1, 1 };
        float cy[] = { 1, 1, 1 };
        int labels[8];
        float d2[8];
        KMeansData d = { 0 };
        d.X = X; d.Y = Y; d.N = 8; d.K = 3;
        d.MAX_ITER = 100; d.TOL = 0.0f; d.FIXED_ITERS = 1;
        d.EMPTY_POLICY = EMPTY_POLICY_B;

        ClusterSums sums;
        KMeansResult r;
        cluster_sums_init(d.K, &sums);
        int run_ok = kmeans(&d, assign_c, cx, cy, labels, d2, &sums, &r, d.EMPTY_POLICY);
        cluster_sums_free(&sums);

        int ok = run_ok && r.empty_events == 2 &&
            fabsf(cx[0] - 4.75f) < 1e-3f && fabsf(cy[0] - 4.75f) < 1e-3f &&
            cx[1] == 9.0f && cy[1] == 9.0f &&
            cx[2] == 8.0f && cy[2] == 8.0f;
        printf("Test 4 (Policy B relocation): %s\n", ok ? "PASS" : "FAIL");
    }
    //Test 5: five-point example from Nielsen and Nock [9] (n = 5, K = 3).
    //Starting centroids are set by hand to p3, p4, p5. The second assignment leaves
    //cluster 1 empty. Policy A keeps its centroid; Policy B moves it to the farthest
    //point. Points 0 and 2 tie at d2 = 0.2118, so the lowest index (point 0) wins.
    for (int policy = 0; policy <= 1; policy++) {
        float X[] = { 0.0f, 0.25f, 0.03f, 0.66f, 0.6f };
        float Y[] = { 0.0f, 0.19f, 0.92f, 0.79f, 0.85f };
        float cx[] = { 0.03f, 0.66f, 0.6f };
        float cy[] = { 0.92f, 0.79f, 0.85f };
        int labels[5];
        float d2[5];
        KMeansData d = { 0 };
        d.X = X; d.Y = Y; d.N = 5; d.K = 3;
        d.MAX_ITER = 100; d.TOL = 0.0f; d.FIXED_ITERS = 2;
        d.EMPTY_POLICY = policy;

        ClusterSums sums;
        KMeansResult r;
        cluster_sums_init(d.K, &sums);
        int run_ok = kmeans(&d, assign_c, cx, cy, labels, d2, &sums, &r, d.EMPTY_POLICY);
        cluster_sums_free(&sums);

        //second assignment: labels 0 0 0 2 2, cluster 1 empty
        int labels_ok = labels[0] == 0 && labels[1] == 0 && labels[2] == 0 &&
            labels[3] == 2 && labels[4] == 2;

        //cluster 0 and 2 are the means of their points in both policies
        int means_ok = fabsf(cx[0] - 0.0933f) < 1e-3f && fabsf(cy[0] - 0.37f) < 1e-3f &&
            fabsf(cx[2] - 0.63f) < 1e-3f && fabsf(cy[2] - 0.82f) < 1e-3f;

        //cluster 1: A keeps (0.455, 0.49), B relocates to point 0 = (0, 0)
        int empty_ok = (policy == 0)
            ? (fabsf(cx[1] - 0.455f) < 1e-3f && fabsf(cy[1] - 0.49f) < 1e-3f)
            : (fabsf(cx[1] - 0.0f) < 1e-3f && fabsf(cy[1] - 0.0f) < 1e-3f);

        int ok = run_ok && r.iterations == 2 && r.empty_events == 1 &&
            labels_ok && means_ok && empty_ok;
        printf("Test 5 (five-point example, Policy %c): %s\n", policy == 0 ? 'A' : 'B', ok ? "PASS" : "FAIL");
    }
    printf("-------------------------------------------------\n\n");
}

int main(int argc, char** argv) {
    run_tests(); //run small tests to verify correctness

    //sweep mode: FinalProject.exe --sweep [max_N] [reps]
    if (argc > 1 && strcmp(argv[1], "--sweep") == 0) {
        int max_n = (argc > 2) ? atoi(argv[2]) : 0; //optional cap on N (0 = no cap)
        int reps = (argc > 3) ? atoi(argv[3]) : 3;  //repeats of the whole grid (default 3)
        timer_init();
        return run_sweep(max_n, reps) ? 0 : 1;
    }

    //fill with temp values for now
    KMeansData data = { 0 };

    data.X = NULL;
    data.Y = NULL;

    data.N = 1024;
    data.K = 4;

    data.MAX_ITER = 100;
    data.TOL = 0.001f;

    data.SEED = 67;
    rng_seed(data.SEED);
    timer_init();

    data.EMPTY_POLICY = EMPTY_POLICY_A;
    data.FIXED_ITERS = 0;


    //validate data
    printf("--------------------------------------\n");
    printf("1. Input Validation\n");
    if (!validate_data(&data)) {
        return 1;
    }
    printf("Input is valid.\n");
    printf("--------------------------------------\n\n");


    //allocate arrays
    printf("--------------------------------------\n");
    printf("2. X[] and Y[]\n");

    if (!allocate_arrays(&data)) {
        return 1;
    }

    printf("Points: %d\n", data.N);
    printf("X Address: %p\n", (void*)data.X);
    printf("Y Address: %p\n", (void*)data.Y);
    printf("--------------------------------------\n\n");


    //generate gaussian blobs and centroids
    printf("--------------------------------------\n");
    printf("3. Data Generation and Centroids\n");

    rng_seed(data.SEED);
    generate_data(&data);
    float* centroid_X = (float*)malloc(data.K * sizeof(float));
    float* centroid_Y = (float*)malloc(data.K * sizeof(float));

    if (centroid_X == NULL || centroid_Y == NULL) {
        printf("Centroid allocation failed.\n");

        free(centroid_X);
        free(centroid_Y);
        free_arrays(&data);

        return 1;
    }

    initialize_centroids(&data, centroid_X, centroid_Y);

    //test 5 points
    printf("\nGenerated Points:\n");

    for (int i = 0; i < 5; i++) {
        printf("Point %d: X = %.2f, Y = %.2f\n",
            i, data.X[i], data.Y[i]);
    }

    //initial centroids
    printf("\nInitial Centroids:\n");

    for (int i = 0; i < data.K; i++) {
        printf("Centroid %d: X = %.2f, Y = %.2f\n",
            i, centroid_X[i], centroid_Y[i]);
    }
    printf("--------------------------------------\n\n");


    printf("--------------------------------------\n");

    //pin thread to core 0
    printf("4. Pinning thread to CPU Core 0\n");
    DWORD_PTR old_affinity = pin_core(0);

    if (old_affinity == 0) {
        printf("Failed to pin.\n");
        return 1;
    }
    printf("Successfully pinned.\n");
    printf("--------------------------------------\n\n");


    //allocate labels and smallest distances (32-byte aligned for the kernels)
    int* labels = (int*)_aligned_malloc(data.N * sizeof(int), 32);
    float* min_d2 = (float*)_aligned_malloc(data.N * sizeof(float), 32);
    ClusterSums sums = { 0 };
    KMeansResult result = { 0 };
    int exit_code = 1;

    if (labels == NULL || min_d2 == NULL) {
        printf("Label allocation failed.\n");
        goto cleanup;
    }

    if (!cluster_sums_init(data.K, &sums)) {
        printf("Cluster sums allocation failed.\n");
        goto cleanup;
    }

    //k-means clustering
    printf("--------------------------------------\n");
    printf("5. Sequential C K-Means\n");

    if (!kmeans(&data, assign_c, centroid_X, centroid_Y, labels, min_d2, &sums, &result, data.EMPTY_POLICY)) {
        printf("K-means failed.\n");
        goto cleanup;
    }

    //inertia is computed outside the timed region
    if (!compute_inertia(&data, assign_c, centroid_X, centroid_Y, labels, min_d2, &result.inertia)) {
        printf("Inertia failed.\n");
        goto cleanup;
    }

    printf("Iterations: %d\n", result.iterations);
    printf("Converged: %d\n", result.converged);
    printf("Empty-cluster events: %d\n", result.empty_events);
    printf("Inertia: %.4f\n", result.inertia);

    //print first 10 labels
    for (int i = 0; i < 10 && i < data.N; i++) {
        printf("Point %d : Cluster %d\n", i, labels[i]);
    }
    printf("--------------------------------------\n");

    //final centroids
    printf("--------------------------------------\n");
    printf("6. Final Centroids\n");

    for (int i = 0; i < data.K; i++) {
        printf("Centroid %d: X = %.2f, Y = %.2f\n",
            i, centroid_X[i], centroid_Y[i]);
    }
    printf("--------------------------------------\n\n");

    // XMM vs C check (assign_xmm / xmm_vs_c_check live in kmeans.c)
    xmm_vs_c_check(&data, labels, centroid_X, centroid_Y, &result, &sums);

    // YMM vs C check (assign_ymm / ymm_vs_c_check live in kmeans.c)
    ymm_vs_c_check(&data, labels, centroid_X, centroid_Y, &result, &sums);

    // Auto Vectorized C vs C check (assign_autovec / autovec_vs_c_check in kmeans.c)
    autovec_vs_c_check(&data, labels, centroid_X, centroid_Y, &result, &sums);

    // run boundary size tests (on failure, still run cleanup below)
    if (!boundary_tests(&data)) {
        printf("Boundary tests failed.\n");
        goto cleanup;
    }

    //timing: C vs XMM vs YMM, same data and same starting centroids
    {
        KMeansData td = data;
        td.FIXED_ITERS = 100;   //timing mode: exactly this many iterations
        td.TOL = 0.0f;

        const char* names[4] = { "C", "XMM", "YMM", "AUTOVEC" };
        double ideal[4] = { 1.0, 4.0, 8.0, 8.0 };
        AssignFn fns[4] = { assign_c, assign_xmm, assign_ymm, assign_autovec };
        TimingStats whole[4], only[4];

        int calls = (1 << 22) / td.N;   //keeps the work per timed run about the same
        if (calls < 1) calls = 1;

        printf("---------------------------------------------------------------------------\n");
        printf("7. Timing: C vs XMM vs YMM vs Auto Vectorized C (N = %d, K = %d, 30 runs)\n", td.N, td.K);

        for (int v = 0; v < 4; v++) {
            if (!benchmark_kmeans(&td, fns[v], centroid_X, centroid_Y, labels, min_d2,
                &sums, 30, &whole[v]) ||
                !benchmark_assign(&td, fns[v], centroid_X, centroid_Y, labels, min_d2,
                    calls, 30, &only[v])) {
                printf("Benchmark failed for %s.\n", names[v]);
                goto cleanup;
            }
        }

        printf("\nWhole run (assignment + update), %d iterations\n", td.FIXED_ITERS);
        printf("%-8s %10s %10s %10s %10s %9s\n",
            "Version", "Mean ms", "Median ms", "StdDev ms", "Min ms", "Speedup");
        for (int v = 0; v < 4; v++) {
            printf("%-8s %10.3f %10.3f %10.3f %10.3f %8.2fx\n", names[v],
                whole[v].mean, whole[v].median, whole[v].stddev, whole[v].min,
                whole[0].mean / whole[v].mean);
        }

        printf("\nAssignment step only (one call)\n");
        printf("%-8s %10s %10s %9s %11s\n",
            "Version", "Mean ms", "Min ms", "Speedup", "Efficiency");
        for (int v = 0; v < 4; v++) {
            double speedup = only[0].mean / only[v].mean;
            printf("%-8s %10.4f %10.4f %8.2fx %10.0f%%\n", names[v],
                only[v].mean, only[v].min, speedup, 100.0 * speedup / ideal[v]);
        }
        printf("---------------------------------------------------------------------------\n\n");
    }

    //memory bandwidth ceiling (single thread, copy)
    {
        double best_gbps, mean_gbps;

        printf("--------------------------------------------------------------\n");
        printf("8. Memory Bandwidth (copy, 256 MB, 10 runs)\n");

        if (!measure_bandwidth((size_t)256 << 20, 10, &best_gbps, &mean_gbps)) {
            printf("Bandwidth test failed.\n");
            goto cleanup;
        }

        printf("Best: %.2f GB/s\n", best_gbps);
        printf("Mean: %.2f GB/s\n", mean_gbps);
        printf("--------------------------------------------------------------\n\n");
    }

    //empty-cluster experiment: Policy A vs Policy B (event counts, Policy B cost, inertia)
    if (!empty_cluster_experiment()) {
        printf("Empty-cluster experiment failed.\n");
        goto cleanup;
    }

    // Test asm
    // xmmkernel();
    // ymmkernel();

    exit_code = 0;

cleanup:
    cluster_sums_free(&sums);
    _aligned_free(labels);
    _aligned_free(min_d2);
    free(centroid_X);
    free(centroid_Y);
    free_arrays(&data);

    SetThreadAffinityMask(GetCurrentThread(), old_affinity); //restore old cpu affinity

    return exit_code;
}

// validate internal inputs
int validate_data(const KMeansData* data)
{
    //check if data exists
    if (data == NULL) {
        printf("Invalid data structure.\n");
        return 0;
    }

    //verify N and K
    if (data->N < 1 || data->K < 1) {
        printf("N and K must be positive.\n");
        return 0;
    }

    if (data->N < data->K) {
        printf("N must be greater than or equal to K.\n");
        return 0;
    }

    //verify iterations
    if (data->MAX_ITER < 1) {
        printf("MAX_ITER must be positive.\n");
        return 0;
    }

    if (data->FIXED_ITERS < 0) {
        printf("FIXED_ITERS cannot be negative.\n");
        return 0;
    }

    //verify tolerance
    if (!isfinite(data->TOL) || data->TOL < 0.0f) {
        printf("TOL must be a finite non-negative value.\n");
        return 0;
    }

    //check policy
    if (data->EMPTY_POLICY != EMPTY_POLICY_A && data->EMPTY_POLICY != EMPTY_POLICY_B) {
        printf("Invalid empty cluster policy.\n");
        return 0;
    }

    return 1;
}


//allocate X[] and Y[]
int allocate_arrays(KMeansData* data) {
    size_t bytes;

    if (data == NULL || data->N < 1) {
        return 0;
    }

    //get and verify allocation size
    bytes = (size_t)data->N * sizeof(float);

    if (bytes / sizeof(float) != (size_t)data->N) {
        printf("Array size is too large.\n");
        return 0;
    }

    //32 byte aligned
    data->X = (float*)_aligned_malloc(bytes, 32);
    data->Y = (float*)_aligned_malloc(bytes, 32);

    //verify allocation
    if (data->X == NULL || data->Y == NULL) {
        printf("Memory allocation failed.\n");

        _aligned_free(data->X);
        _aligned_free(data->Y);

        data->X = NULL;
        data->Y = NULL;

        return 0;
    }

    return 1;
}

//free X[] and Y[]
void free_arrays(KMeansData* data) {

    _aligned_free(data->X);
    _aligned_free(data->Y);

    data->X = NULL;
    data->Y = NULL;
}

//xorshift32 PRNG (Marsaglia, 2003)
//same seed gives the same data on any compiler
static unsigned int rng_state = 1;

//uniform in (0, 1), never exactly 0 or 1 (safe for log in box-muller)
double random_float(void) {
    unsigned int x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return ((double)x + 0.5) / 4294967296.0;
}

void rng_seed(unsigned int seed) {
    rng_state = seed * 2654435761u; //spread small seeds across the 32 bits
    if (rng_state == 0) rng_state = 1;//state must never be 0
    for (int i = 0; i < 16; i++) random_float(); //discard the first few outputs
}

//normally distributed random pairs using box-muller transform
//REF: https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform
void random_pair(double* num1, double* num2) {

    double u1 = random_float();
    double u2 = random_float();

    double radius = sqrt(-2.0 * log(u1));
    double angle = 2.0 * PI * u2;

    *num1 = radius * cos(angle);
    *num2 = radius * sin(angle);
}

//generate gaussian blob coords
void generate_data(KMeansData* data) {

    for (int i = 0; i < data->N; i++) {

        int cluster = i % data->K;

        //calculate cluster center
        double angle = 2.0 * PI * cluster / data->K;

        double center_x = BLOB_RADIUS * cos(angle);
        double center_y = BLOB_RADIUS * sin(angle);

        //box-muller
        double random_x, random_y;
        random_pair(&random_x, &random_y);

        //final coords
        data->X[i] = (float)(center_x + random_x * BLOB_STDDEV);
        data->Y[i] = (float)(center_y + random_y * BLOB_STDDEV);
    }
}

//initialize X and Y centroids
void initialize_centroids(const KMeansData* data, float* centroid_X, float* centroid_Y) {
    for (int i = 0; i < data->K; i++) {

        centroid_X[i] = data->X[i];
        centroid_Y[i] = data->Y[i];
    }
}

static double g_ms_per_tick = 0.0;

//call once at startup (the frequency never changes while the program runs)
void timer_init(void) {
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    g_ms_per_tick = 1000.0 / (double)frequency.QuadPart;
}

static int compare_double(const void* a, const void* b) {
    double x = *(const double*)a;
    double y = *(const double*)b;
    return (x > y) - (x < y);
}

//times kmeans() for one assignment version
//1 warm-up run, then `runs` timed runs; Centroids are reset to the first K
//points before every run, and the reset is outside the timer
//only timing mode is allowed (FIXED_ITERS > 0, TOL = 0) so every version does identical work
int benchmark_kmeans(const KMeansData* data, AssignFn assign,
    float* centroid_X, float* centroid_Y, int* labels, float* min_d2,
    ClusterSums* sums, int runs, TimingStats* stats) {

    if (data == NULL || assign == NULL || stats == NULL || runs < 1) {
        return 0;
    }

    if (data->FIXED_ITERS < 1 || data->TOL != 0.0f) {
        printf("Timing needs FIXED_ITERS > 0 and TOL = 0.\n");
        return 0;
    }

    double* times = (double*)malloc(runs * sizeof(double));
    if (times == NULL) {
        return 0;
    }

    KMeansResult result;

    //warm-up run (not timed)
    //loads caches and touches every page
    initialize_centroids(data, centroid_X, centroid_Y);
    if (!kmeans(data, assign, centroid_X, centroid_Y, labels, min_d2, sums, &result, data->EMPTY_POLICY)) {
        free(times);
        return 0;
    }

    for (int r = 0; r < runs; r++) {

        initialize_centroids(data, centroid_X, centroid_Y); //reset, not timed

        LARGE_INTEGER start, end;
        QueryPerformanceCounter(&start);
        int ok = kmeans(data, assign, centroid_X, centroid_Y, labels, min_d2, sums, &result, data->EMPTY_POLICY);
        QueryPerformanceCounter(&end);

        if (!ok) {
            free(times);
            return 0;
        }

        times[r] = (double)(end.QuadPart - start.QuadPart) * g_ms_per_tick;
    }

    //statistics
    double sum = 0.0;
    double min = times[0];
    for (int r = 0; r < runs; r++) {
        sum += times[r];
        if (times[r] < min) min = times[r];
    }
    double mean = sum / runs;

    double var = 0.0;
    for (int r = 0; r < runs; r++) {
        var += (times[r] - mean) * (times[r] - mean);
    }

    qsort(times, runs, sizeof(double), compare_double);

    stats->mean = mean;
    stats->min = min;
    stats->stddev = (runs > 1) ? sqrt(var / (runs - 1)) : 0.0;
    stats->median = (runs % 2 == 1) ? times[runs / 2]
        : (times[runs / 2 - 1] + times[runs / 2]) / 2.0;

    free(times);
    return 1;
}

//mean, median, standard deviation and minimum of `runs` times (sorts `times`)
static void fill_stats(double* times, int runs, TimingStats* stats) {
    double sum = 0.0;
    double min = times[0];
    for (int r = 0; r < runs; r++) {
        sum += times[r];
        if (times[r] < min) min = times[r];
    }
    double mean = sum / runs;

    double var = 0.0;
    for (int r = 0; r < runs; r++) {
        var += (times[r] - mean) * (times[r] - mean);
    }

    qsort(times, runs, sizeof(double), compare_double);

    stats->mean = mean;
    stats->min = min;
    stats->stddev = (runs > 1) ? sqrt(var / (runs - 1)) : 0.0;
    stats->median = (runs % 2 == 1) ? times[runs / 2]
        : (times[runs / 2 - 1] + times[runs / 2]) / 2.0;
}

//times ONLY the assignment step. Each timed run makes `calls` calls and the result is
//the time of one call (ms). Centroids stay at the first K points, so every version
//does identical work. 1 untimed warm-up run first.
int benchmark_assign(const KMeansData* data, AssignFn assign,
    float* centroid_X, float* centroid_Y, int* labels, float* min_d2,
    int calls, int runs, TimingStats* stats) {

    if (data == NULL || assign == NULL || stats == NULL || calls < 1 || runs < 1) {
        return 0;
    }

    double* times = (double*)malloc(runs * sizeof(double));
    if (times == NULL) {
        return 0;
    }

    initialize_centroids(data, centroid_X, centroid_Y);

    //warm-up (not timed)
    for (int c = 0; c < calls; c++) {
        if (!assign(data, centroid_X, centroid_Y, labels, min_d2)) {
            free(times);
            return 0;
        }
    }

    for (int r = 0; r < runs; r++) {
        LARGE_INTEGER start, end;
        QueryPerformanceCounter(&start);
        for (int c = 0; c < calls; c++) {
            assign(data, centroid_X, centroid_Y, labels, min_d2);
        }
        QueryPerformanceCounter(&end);

        times[r] = (double)(end.QuadPart - start.QuadPart) * g_ms_per_tick / calls;
    }

    fill_stats(times, runs, stats);
    free(times);
    return 1;
}

//single-thread copy bandwidth in GB/s (read + write bytes, STREAM-style)
//bytes must be much larger than the last-level cache (e.g. 256 MB)
int measure_bandwidth(size_t bytes, int runs, double* best_gbps, double* mean_gbps) {

    if (best_gbps == NULL || mean_gbps == NULL || runs < 1 || bytes == 0) {
        return 0;
    }

    char* src = (char*)_aligned_malloc(bytes, 32);
    char* dst = (char*)_aligned_malloc(bytes, 32);

    if (src == NULL || dst == NULL) {
        _aligned_free(src);
        _aligned_free(dst);
        return 0;
    }

    //touch both buffers once so page faults are not measured
    memset(src, 1, bytes);
    memset(dst, 0, bytes);

    //warm-up copy (not timed)
    memcpy(dst, src, bytes);

    double best = 0.0;
    double total = 0.0;

    for (int r = 0; r < runs; r++) {

        LARGE_INTEGER start, end;
        QueryPerformanceCounter(&start);
        memcpy(dst, src, bytes);
        QueryPerformanceCounter(&end);

        double seconds = (double)(end.QuadPart - start.QuadPart) * g_ms_per_tick / 1000.0;
        double gbps = (2.0 * (double)bytes) / seconds / 1e9; //read + write bytes

        total += gbps;
        if (gbps > best) best = gbps;
    }

    //read a byte back so the copies cannot be optimized away
    volatile char sink = dst[bytes - 1];
    (void)sink;

    *best_gbps = best;
    *mean_gbps = total / runs;

    _aligned_free(src);
    _aligned_free(dst);
    return 1;
}

//pin thread to specific core
DWORD_PTR pin_core(DWORD core) {

    SYSTEM_INFO system_info;
    GetSystemInfo(&system_info);

    if (core >= system_info.dwNumberOfProcessors) {
        printf("Invalid core number.\n");
        return 0;
    }

    DWORD_PTR mask = ((DWORD_PTR)1 << core);
    return SetThreadAffinityMask(GetCurrentThread(), mask);
}


int boundary_tests(const KMeansData* base_data) {

    int boundarySizes[] = { 7, 1003, 1005 };
    int boundaryCount = sizeof(boundarySizes) / sizeof(boundarySizes[0]);
    int all_ok = 1; //stays 1 only if every size passes every check

    printf("==================================================\n");
    printf("BOUNDARY SIZE TESTS\n");
    printf("==================================================\n");

    for (int b = 0; b < boundaryCount; b++) {

        //initialize data for each boundary size
        KMeansData data = *base_data;
        data.N = boundarySizes[b];
        data.X = NULL;
        data.Y = NULL;
        data.FIXED_ITERS = 0;

        int* labels = NULL;
        float* min_d2 = NULL;
        float* centroid_X = NULL;
        float* centroid_Y = NULL;

        ClusterSums sums = { 0 };
        KMeansResult result = { 0 };

        int sums_initialized = 0;
        int test_ok = 1;

        printf("\n--------------------------------------\n");
        printf("Boundary Test: N = %d, K = %d\n", data.N, data.K);
        printf("--------------------------------------\n");

        //allocate memory
        if (!allocate_arrays(&data)) {
            test_ok = 0;
            goto free_memory;
        }

        // generate data
        rng_seed(data.SEED);
        generate_data(&data);

        //centroids
        centroid_X = (float*)malloc(data.K * sizeof(float));
        centroid_Y = (float*)malloc(data.K * sizeof(float));

        //labels and distances
        labels = (int*)_aligned_malloc(data.N * sizeof(int), 32);
        min_d2 = (float*)_aligned_malloc(data.N * sizeof(float), 32);

        if (centroid_X == NULL || centroid_Y == NULL ||
            labels == NULL || min_d2 == NULL) {
            printf("Boundary test allocation failed.\n");
            test_ok = 0;
            goto free_memory;
        }

        if (!cluster_sums_init(data.K, &sums)) {
            printf("Cluster sums allocation failed.\n");
            test_ok = 0;
            goto free_memory;
        }

        sums_initialized = 1;

        //initialize centroids using the first K points
        initialize_centroids(&data, centroid_X, centroid_Y);

        //run C baseline
        if (!kmeans(&data, assign_c, centroid_X, centroid_Y,
            labels, min_d2, &sums, &result, data.EMPTY_POLICY)) {
            printf("C K-means failed.\n");
            test_ok = 0;
            goto free_memory;
        }

        if (!compute_inertia(&data, assign_c, centroid_X, centroid_Y,
            labels, min_d2, &result.inertia)) {
            printf("C inertia calculation failed.\n");
            test_ok = 0;
            goto free_memory;
        }

        printf("C baseline completed.\n");

        //call the 3 implementations; each returns 1 only if its labels match C exactly
        //(all three always run so every result is printed)
        {
            int xmm_ok = xmm_vs_c_check(&data, labels, centroid_X, centroid_Y, &result, &sums);
            int ymm_ok = ymm_vs_c_check(&data, labels, centroid_X, centroid_Y, &result, &sums);
            int auto_ok = autovec_vs_c_check(&data, labels, centroid_X, centroid_Y, &result, &sums);

            if (!xmm_ok || !ymm_ok || !auto_ok) {
                test_ok = 0;
            }
        }

    free_memory:
        if (sums_initialized) {
            cluster_sums_free(&sums);
        }

        _aligned_free(labels);
        _aligned_free(min_d2);

        free(centroid_X);
        free(centroid_Y);

        free_arrays(&data);

        if (!test_ok) {
            printf("Boundary test FAILED for N = %d.\n", boundarySizes[b]);
            all_ok = 0; //keep going so the remaining sizes are still reported
        }
        else {
            printf("Boundary test passed for N = %d.\n", boundarySizes[b]);
        }
    }

    printf("\n==================================================\n");
    printf("Boundary Size Tests: %s\n", all_ok ? "PASS" : "FAIL");
    printf("==================================================\n\n");

    return all_ok;
}

//SWEEP: N x K grid, repeated, written to CSV files (never overwritten: each run is time-stamped)
//run with:  FinalProject.exe --sweep [max_N] [reps]
//   max_N = skip every N larger than this (0 = no cap)     reps = repeats of the whole grid (default 3, max 5)
//writes:    sweep_<build>_<stamp>_runs.csv    one row per repeat, version and cell
//           sweep_<build>_<stamp>.csv         the median over the repeats (for the report)
#if defined(_DEBUG)
#define SWEEP_BUILD "Debug"
#define SWEEP_ITER_BUDGET 16777216.0   //2^24 distance evaluations per clustering run (Debug is slower, so less work)
#define SWEEP_RUN_BUDGET  268435456.0  //2^28 total distance evaluations across the timed runs
#elif defined(__AVX2__)
#define SWEEP_BUILD "AutoVectorized-AVX2"
#define SWEEP_ITER_BUDGET 134217728.0  //2^27
#define SWEEP_RUN_BUDGET  2147483648.0 //2^31
#else
#define SWEEP_BUILD "Release"
#define SWEEP_ITER_BUDGET 134217728.0  //2^27
#define SWEEP_RUN_BUDGET  2147483648.0 //2^31
#endif

#define SWEEP_MIN_ITERS 5
#define SWEEP_MAX_ITERS 100
#define SWEEP_MIN_RUNS 5
#define SWEEP_MAX_RUNS 30
#define SWEEP_ASSIGN_BUDGET 16777216.0 //2^24 distance evaluations per timed assignment-only run
#define SWEEP_DEFAULT_REPS 3
#define SWEEP_MAX_REPS 5

//the numbers stored for one version in one cell
enum {
    C_WMEAN, C_WMED, C_WSTD, C_WMIN,     //whole run (ms)
    C_AMEAN, C_AMED, C_ASTD, C_AMIN,     //one assignment call (ms)
    C_WSPD, C_ASPD,                      //speedup vs C, from the medians (whole run, assignment only)
    C_MPTS,                              //million points assigned per second (whole run, median)
    C_INERTIA, C_MISMATCH, C_CDIFF,      //final inertia, labels that differ from C, max centroid difference
    C_COUNT
};

typedef struct {
    int active;  //1 if this cell is part of the sweep (N <= max_N)
    int ok;      //1 if the cell ran to the end
    int N, K, iters, runs, calls;
    double col[4][C_COUNT]; //[version][column]; version 0 = C, 1 = XMM, 2 = YMM, 3 = AUTOVEC
} SweepCell;

static const char* SWEEP_HEADER =
"build,N,K,iters,runs,assign_calls,rep,version,"
"whole_mean_ms,whole_median_ms,whole_std_ms,whole_min_ms,"
"assign_mean_ms,assign_median_ms,assign_std_ms,assign_min_ms,"
"whole_speedup,assign_speedup,mpts_per_s,"
"inertia,label_mismatches,max_centroid_diff,valid\n";

//how much work each (N, K) cell gets. Every version in a cell uses the same values.
//iters = FIXED_ITERS, runs = timed runs (plus 1 untimed warm-up), calls = assignment calls per timed run
static void sweep_plan(int N, int K, int* iters, int* runs, int* calls) {
    double evals = (double)N * (double)K; //distance evaluations in one assignment step

    int it = (int)(SWEEP_ITER_BUDGET / evals);
    if (it < SWEEP_MIN_ITERS) it = SWEEP_MIN_ITERS;
    if (it > SWEEP_MAX_ITERS) it = SWEEP_MAX_ITERS;

    int r = (int)(SWEEP_RUN_BUDGET / (evals * (double)it));
    if (r < SWEEP_MIN_RUNS) r = SWEEP_MIN_RUNS;
    if (r > SWEEP_MAX_RUNS) r = SWEEP_MAX_RUNS;

    int c = (int)(SWEEP_ASSIGN_BUDGET / evals);
    if (c < 1) c = 1;

    *iters = it;
    *runs = r;
    *calls = c;
}

static FILE* sweep_open(const char* path) {
    FILE* f = NULL;
#ifdef _MSC_VER
    if (fopen_s(&f, path, "w") != 0) {
        f = NULL;
    }
#else
    f = fopen(path, "w");
#endif
    return f;
}

//yyyymmdd_hhmmss, so a new sweep never overwrites an older CSV
static void sweep_stamp(char* out, size_t n) {
    time_t t = time(NULL);
    struct tm tmv;
#ifdef _MSC_VER
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    strftime(out, n, "%Y%m%d_%H%M%S", &tmv);
}

//median of n values (n is small, so insertion sort); sorts v
static double sweep_median(double* v, int n) {
    for (int i = 1; i < n; i++) {
        double x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = x;
    }
    return (n % 2 == 1) ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

//largest |a - b| over the K centroids (both coordinates)
static double sweep_max_diff(const float* ax, const float* ay,
    const float* bx, const float* by, int K) {
    double m = 0.0;
    for (int i = 0; i < K; i++) {
        double dx = fabs((double)ax[i] - (double)bx[i]);
        double dy = fabs((double)ay[i] - (double)by[i]);
        if (dx > m) m = dx;
        if (dy > m) m = dy;
    }
    return m;
}

static void sweep_write_row(FILE* f, const SweepCell* c, int v, const char* rep, const char* name) {
    const double* x = c->col[v];
    fprintf(f, "%s,%d,%d,%d,%d,%d,%s,%s,"
        "%.6f,%.6f,%.6f,%.6f,"
        "%.8f,%.8f,%.8f,%.8f,"
        "%.4f,%.4f,%.2f,"
        "%.4f,%d,%.6g,%d\n",
        SWEEP_BUILD, c->N, c->K, c->iters, c->runs, c->calls, rep, name,
        x[C_WMEAN], x[C_WMED], x[C_WSTD], x[C_WMIN],
        x[C_AMEAN], x[C_AMED], x[C_ASTD], x[C_AMIN],
        x[C_WSPD], x[C_ASPD], x[C_MPTS],
        x[C_INERTIA], (int)x[C_MISMATCH], x[C_CDIFF], x[C_MISMATCH] == 0.0 ? 1 : 0);
}

static int sweep_labels_match(const SweepCell* c) {
    return c->col[1][C_MISMATCH] == 0.0 && c->col[2][C_MISMATCH] == 0.0 && c->col[3][C_MISMATCH] == 0.0;
}

static void sweep_print_line(const char* tag, const SweepCell* c) {
    printf("%s N = %-9d K = %-2d (iters %3d, runs %2d)  whole: XMM %.2fx YMM %.2fx AUTO %.2fx | "
        "assign: XMM %.2fx YMM %.2fx AUTO %.2fx | %s\n",
        tag, c->N, c->K, c->iters, c->runs,
        c->col[1][C_WSPD], c->col[2][C_WSPD], c->col[3][C_WSPD],
        c->col[1][C_ASPD], c->col[2][C_ASPD], c->col[3][C_ASPD],
        sweep_labels_match(c) ? "labels match C" : "LABEL MISMATCH");
}

//runs one (N, K) cell once: validity check for every version, then timing. Returns 1 if it ran to the end.
static int sweep_run_cell(int N, int K, const AssignFn fns[4], const char* names[4], SweepCell* out) {

    //all declarations first so the gotos below never jump over one
    int iters, runs, calls;
    KMeansData d = { 0 };
    int* labels = NULL;
    int* c_labels = NULL;
    float* min_d2 = NULL;
    float* cx = NULL;
    float* cy = NULL;
    float* c_cx = NULL;
    float* c_cy = NULL;
    ClusterSums sums = { 0 };
    int sums_ready = 0;
    int ok = 0;
    TimingStats whole[4], only[4];
    double inertia[4] = { 0 };
    double cdiff[4] = { 0 };
    int mismatch[4] = { 0 };

    sweep_plan(N, K, &iters, &runs, &calls);

    d.N = N;
    d.K = K;
    d.MAX_ITER = 100;
    d.TOL = 0.0f;
    d.SEED = 67;
    d.EMPTY_POLICY = EMPTY_POLICY_A;
    d.FIXED_ITERS = iters;

    if (!allocate_arrays(&d)) {
        printf("N = %d, K = %d: allocation failed, cell skipped.\n", N, K);
        goto done;
    }

    labels = (int*)_aligned_malloc((size_t)N * sizeof(int), 32);
    c_labels = (int*)_aligned_malloc((size_t)N * sizeof(int), 32);
    min_d2 = (float*)_aligned_malloc((size_t)N * sizeof(float), 32);
    cx = (float*)malloc(K * sizeof(float));
    cy = (float*)malloc(K * sizeof(float));
    c_cx = (float*)malloc(K * sizeof(float));
    c_cy = (float*)malloc(K * sizeof(float));

    if (!labels || !c_labels || !min_d2 || !cx || !cy || !c_cx || !c_cy ||
        !cluster_sums_init(K, &sums)) {
        printf("N = %d, K = %d: allocation failed, cell skipped.\n", N, K);
        goto done;
    }
    sums_ready = 1;

    rng_seed(d.SEED);
    generate_data(&d);

    //validity: every version runs the same fixed-iteration clustering and must
    //reproduce the labels of C exactly (labels come from the final inertia pass)
    for (int v = 0; v < 4; v++) {
        KMeansResult res;

        initialize_centroids(&d, cx, cy);
        if (!kmeans(&d, fns[v], cx, cy, labels, min_d2, &sums, &res, d.EMPTY_POLICY) ||
            !compute_inertia(&d, fns[v], cx, cy, labels, min_d2, &inertia[v])) {
            printf("N = %d, K = %d: %s clustering failed, cell skipped.\n", N, K, names[v]);
            goto done;
        }

        if (v == 0) {
            memcpy(c_labels, labels, (size_t)N * sizeof(int));
            memcpy(c_cx, cx, K * sizeof(float));
            memcpy(c_cy, cy, K * sizeof(float));
        }
        else {
            int bad = 0;
            for (int i = 0; i < N; i++) {
                if (labels[i] != c_labels[i]) bad++;
            }
            mismatch[v] = bad;
            cdiff[v] = sweep_max_diff(cx, cy, c_cx, c_cy, K);
        }
    }

    //timing
    for (int v = 0; v < 4; v++) {
        if (!benchmark_kmeans(&d, fns[v], cx, cy, labels, min_d2, &sums, runs, &whole[v]) ||
            !benchmark_assign(&d, fns[v], cx, cy, labels, min_d2, calls, runs, &only[v])) {
            printf("N = %d, K = %d: %s benchmark failed, cell skipped.\n", N, K, names[v]);
            goto done;
        }
    }

    out->N = N;
    out->K = K;
    out->iters = iters;
    out->runs = runs;
    out->calls = calls;

    for (int v = 0; v < 4; v++) {
        double* x = out->col[v];
        x[C_WMEAN] = whole[v].mean;  x[C_WMED] = whole[v].median;
        x[C_WSTD] = whole[v].stddev; x[C_WMIN] = whole[v].min;
        x[C_AMEAN] = only[v].mean;   x[C_AMED] = only[v].median;
        x[C_ASTD] = only[v].stddev;  x[C_AMIN] = only[v].min;
        x[C_WSPD] = whole[0].median / whole[v].median;
        x[C_ASPD] = only[0].median / only[v].median;
        x[C_MPTS] = ((double)N * (double)iters) / (whole[v].median * 1000.0); //million points assigned per second
        x[C_INERTIA] = inertia[v];
        x[C_MISMATCH] = (double)mismatch[v];
        x[C_CDIFF] = cdiff[v];
    }
    ok = 1;

done:
    if (sums_ready) cluster_sums_free(&sums);
    _aligned_free(labels);
    _aligned_free(c_labels);
    _aligned_free(min_d2);
    free(cx);
    free(cy);
    free(c_cx);
    free(c_cy);
    free_arrays(&d);
    return ok;
}

//returns 1 if every cell ran in every repeat and every version matched C exactly, otherwise 0
int run_sweep(int max_n, int reps) {
    static const int sizes[] = { 1024, 8192, 65536, 1048576, 16777216 }; //2^10, 2^13, 2^16, 2^20, 2^24
    static const int ks[] = { 4, 8, 16, 32 };
    static const char* names[4] = { "C", "XMM", "YMM", "AUTOVEC" };
    AssignFn fns[4] = { assign_c, assign_xmm, assign_ymm, assign_autovec };

    int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    int nks = (int)(sizeof(ks) / sizeof(ks[0]));
    int ncells = nsizes * nks;

    if (reps < 1) reps = SWEEP_DEFAULT_REPS;
    if (reps > SWEEP_MAX_REPS) reps = SWEEP_MAX_REPS;

    char stamp[32], path_runs[128], path_merged[128];
    sweep_stamp(stamp, sizeof(stamp));
    snprintf(path_runs, sizeof(path_runs), "sweep_%s_%s_runs.csv", SWEEP_BUILD, stamp);
    snprintf(path_merged, sizeof(path_merged), "sweep_%s_%s.csv", SWEEP_BUILD, stamp);

    SweepCell* res = (SweepCell*)calloc((size_t)reps * (size_t)ncells, sizeof(SweepCell));
    if (res == NULL) {
        printf("Sweep allocation failed.\n");
        return 0;
    }

    DWORD_PTR old_affinity = pin_core(0);
    if (old_affinity == 0) {
        printf("Failed to pin.\n");
        free(res);
        return 0;
    }

    FILE* runs_csv = sweep_open(path_runs);
    if (runs_csv == NULL) {
        printf("Could not open %s for writing.\n", path_runs);
        SetThreadAffinityMask(GetCurrentThread(), old_affinity);
        free(res);
        return 0;
    }
    fputs(SWEEP_HEADER, runs_csv);
    fflush(runs_csv);

    printf("--------------------------------------------------------------\n");
    printf("SWEEP (%s), %d repeat(s) of the whole grid\n", SWEEP_BUILD, reps);
    printf("Per-repeat rows: %s\n", path_runs);
    printf("Median over repeats: %s\n", path_merged);
    printf("Speedups are median-based, versus C in the same cell.\n");
    printf("--------------------------------------------------------------\n");

    int bad = 0;

    for (int rep = 0; rep < reps; rep++) {
        for (int ci = 0; ci < ncells; ci++) {

            int N = sizes[ci / nks];
            int K = ks[ci % nks];
            SweepCell* cell = &res[(size_t)rep * ncells + ci];

            if (max_n > 0 && N > max_n) {
                continue;
            }
            cell->active = 1;

            cell->ok = sweep_run_cell(N, K, fns, names, cell);

            if (!cell->ok) {
                continue;
            }

            char rep_label[16], tag[24];
            snprintf(rep_label, sizeof(rep_label), "%d", rep + 1);
            snprintf(tag, sizeof(tag), "[rep %d/%d]", rep + 1, reps);

            for (int v = 0; v < 4; v++) {
                sweep_write_row(runs_csv, cell, v, rep_label, names[v]);
            }
            fflush(runs_csv);
            sweep_print_line(tag, cell);
        }
    }
    fclose(runs_csv);

    //median over the repeats, one row per version and cell
    FILE* merged_csv = sweep_open(path_merged);
    if (merged_csv == NULL) {
        printf("Could not open %s for writing.\n", path_merged);
        SetThreadAffinityMask(GetCurrentThread(), old_affinity);
        free(res);
        return 0;
    }
    fputs(SWEEP_HEADER, merged_csv);

    printf("--------------------------------------------------------------\n");
    printf("MEDIAN OF %d REPEAT(S)\n", reps);
    printf("--------------------------------------------------------------\n");

    for (int ci = 0; ci < ncells; ci++) {

        const SweepCell* first = &res[ci];
        if (!first->active) {
            continue;
        }

        int all_ok = 1;
        for (int rep = 0; rep < reps; rep++) {
            if (!res[(size_t)rep * ncells + ci].ok) all_ok = 0;
        }
        if (!all_ok) {
            printf("N = %d, K = %d: did not finish in every repeat.\n", sizes[ci / nks], ks[ci % nks]);
            bad++;
            continue;
        }

        SweepCell m = *first;
        for (int v = 0; v < 4; v++) {
            for (int c = 0; c < C_COUNT; c++) {
                double vals[SWEEP_MAX_REPS];
                for (int rep = 0; rep < reps; rep++) {
                    vals[rep] = res[(size_t)rep * ncells + ci].col[v][c];
                }

                if (c == C_MISMATCH || c == C_CDIFF) {
                    //never hide a bad repeat: take the worst one
                    double worst = vals[0];
                    for (int rep = 1; rep < reps; rep++) {
                        if (vals[rep] > worst) worst = vals[rep];
                    }
                    m.col[v][c] = worst;
                }
                else {
                    m.col[v][c] = sweep_median(vals, reps);
                }
            }
            sweep_write_row(merged_csv, &m, v, "median", names[v]);
        }
        fflush(merged_csv);
        sweep_print_line("[median]", &m);

        if (!sweep_labels_match(&m)) bad++;
    }
    fclose(merged_csv);

    SetThreadAffinityMask(GetCurrentThread(), old_affinity);
    free(res);

    printf("--------------------------------------------------------------\n");
    printf("Sweep done: %d cell(s) with a problem.\n", bad);
    printf("Files: %s and %s\n", path_merged, path_runs);
    printf("--------------------------------------------------------------\n\n");

    return bad == 0;
}

//EMPTY-CLUSTER EXPERIMENT: Policy A vs Policy B
//Measures empty-cluster event counts, extra runtime cost of Policy B, and inertia
int empty_cluster_experiment(void) {
    const int N = 65536;
    const int K = 16;
    const int RUNS = 30;
    const int FIXED_ITERS = 20;

    const char* names[4] = { "C", "XMM", "YMM", "AUTOVEC" };
    AssignFn fns[4] = { assign_c, assign_xmm, assign_ymm, assign_autovec };

    KMeansData d = { 0 };
    d.N = N;
    d.K = K;
    d.MAX_ITER = 100;
    d.TOL = 0.001f;
    d.SEED = 67;

    int ok = 0;
    int* labels = NULL;
    float* min_d2 = NULL;
    float* cx = NULL;
    float* cy = NULL;
    ClusterSums sums = { 0 };
    int sums_ready = 0;

    if (!allocate_arrays(&d)) return 0;

    labels = (int*)_aligned_malloc((size_t)N * sizeof(int), 32);
    min_d2 = (float*)_aligned_malloc((size_t)N * sizeof(float), 32);
    cx = (float*)malloc(K * sizeof(float));
    cy = (float*)malloc(K * sizeof(float));

    if (!labels || !min_d2 || !cx || !cy || !cluster_sums_init(K, &sums)) {
        goto done;
    }
    sums_ready = 1;

    //Generate K Gaussian blobs, then collapse the first K points (initial centroids)
    //to Point 0 so iteration 1 assigns all N points to Cluster 0 (forcing K-1 empty clusters)
    rng_seed(d.SEED);
    generate_data(&d);
    for (int j = 1; j < K; j++) {
        d.X[j] = d.X[0];
        d.Y[j] = d.Y[0];
    }

    printf("-----------------------------------------------------------------------\n");
    printf("9. Empty-Cluster Experiment: Policy A vs Policy B (N = %d, K = %d)\n", N, K);
    printf("-----------------------------------------------------------------------\n");

    //Part 1: Convergence behavior & Inertia effect (TOL = 0.001, MAX_ITER = 100)
    printf("\n[A] Convergence & Inertia Effect (TOL = %.3f, MAX_ITER = %d)\n", d.TOL, d.MAX_ITER);
    printf("%-8s %-8s %10s %10s %14s %16s\n",
        "Version", "Policy", "Iters", "Converged", "Empty Events", "Final Inertia");

    for (int p = 0; p <= 1; p++) {
        int policy = (p == 0) ? EMPTY_POLICY_A : EMPTY_POLICY_B;
        const char* plabel = (p == 0) ? "Policy A" : "Policy B";

        for (int v = 0; v < 4; v++) {
            KMeansResult res = { 0 };
            initialize_centroids(&d, cx, cy);

            if (!kmeans(&d, fns[v], cx, cy, labels, min_d2, &sums, &res, policy) ||
                !compute_inertia(&d, fns[v], cx, cy, labels, min_d2, &res.inertia)) {
                goto done;
            }

            printf("%-8s %-8s %10d %10d %14d %16.2f\n",
                names[v], plabel, res.iterations, res.converged, res.empty_events, res.inertia);
        }
    }

    //Part 2: Runtime Cost of Policy B Relocation (FIXED_ITERS = 20, TOL = 0, 30 runs)
    //Identical iteration count so the time difference isolates Policy B's farthest-point scans
    d.FIXED_ITERS = FIXED_ITERS;
    d.TOL = 0.0f;

    printf("\n[B] Runtime Cost of Policy B (FIXED_ITERS = %d, %d runs)\n", FIXED_ITERS, RUNS);
    printf("%-8s %12s %12s %12s %11s\n",
        "Version", "Policy A ms", "Policy B ms", "Extra ms", "Overhead %");

    for (int v = 0; v < 4; v++) {
        TimingStats statA, statB;

        d.EMPTY_POLICY = EMPTY_POLICY_A;
        if (!benchmark_kmeans(&d, fns[v], cx, cy, labels, min_d2, &sums, RUNS, &statA)) {
            goto done;
        }

        d.EMPTY_POLICY = EMPTY_POLICY_B;
        if (!benchmark_kmeans(&d, fns[v], cx, cy, labels, min_d2, &sums, RUNS, &statB)) {
            goto done;
        }

        double extra_ms = statB.median - statA.median;
        double overhead_pct = (statA.median > 0.0) ? (100.0 * extra_ms / statA.median) : 0.0;

        printf("%-8s %12.3f %12.3f %+12.3f %+10.2f%%\n",
            names[v], statA.median, statB.median, extra_ms, overhead_pct);
    }

    printf("-----------------------------------------------------------------------\n\n");
    ok = 1;

done:
    if (sums_ready) cluster_sums_free(&sums);
    _aligned_free(labels);
    _aligned_free(min_d2);
    free(cx);
    free(cy);
    free_arrays(&d);
    return ok;
}