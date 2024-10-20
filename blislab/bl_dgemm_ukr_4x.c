#include "bl_dgemm_ukr_4x.h"

void my_dgemm_ukr_2reg_4x4( const int    K,
                            const int    M,
                            const int    N,
                            const double * restrict A,
                            const double * restrict B,
                            double * restrict C,
                            const unsigned long long ldc, 
                            aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); 
    const uint64_t vl = svcntd(); // Vector length

    for (int i = 0; i < M; i += 4) {
        // Determine how many rows are left (up to 4)
        int rows = (i + 4 <= M) ? 4 : (M - i);

        for (int j = 0; j < N; j += vl) {
            // Predicate for column boundaries
            svbool_t predj = svwhilelt_b64((uint64_t)j, (uint64_t)N);

            // Initialize accumulators for up to 4 rows
            svfloat64_t acc0 = svdup_f64(0.0);
            svfloat64_t acc1 = svdup_f64(0.0);
            svfloat64_t acc2 = svdup_f64(0.0);
            svfloat64_t acc3 = svdup_f64(0.0);

            // Load existing values of C if within bounds
            if (__builtin_expect(rows > 0, 1)) acc0 = svld1(predj, &C[(i + 0) * ldc + j]);
            if (__builtin_expect(rows > 1, 1)) acc1 = svld1(predj, &C[(i + 1) * ldc + j]);
            if (__builtin_expect(rows > 2, 0)) acc2 = svld1(predj, &C[(i + 2) * ldc + j]);
            if (__builtin_expect(rows > 3, 0)) acc3 = svld1(predj, &C[(i + 3) * ldc + j]);

            for (int k = 0; k < K; ++k) {
                // Load scalar elements from A and broadcast
                double a0 = (rows > 0) ? A[k * M + (i + 0)] : 0.0;
                double a1 = (rows > 1) ? A[k * M + (i + 1)] : 0.0;
                double a2 = (rows > 2) ? A[k * M + (i + 2)] : 0.0;
                double a3 = (rows > 3) ? A[k * M + (i + 3)] : 0.0;

                svfloat64_t a0_vec = svdup_f64(a0);
                svfloat64_t a1_vec = svdup_f64(a1);
                svfloat64_t a2_vec = svdup_f64(a2);
                svfloat64_t a3_vec = svdup_f64(a3);

                // Load vector elements from B
                svfloat64_t b_vec = svld1(predj, &B[k * N + j]);

                // Multiply-accumulate
                if (__builtin_expect(rows > 0, 1)) acc0 = svmla_x(predj, acc0, a0_vec, b_vec);
                if (__builtin_expect(rows > 1, 1)) acc1 = svmla_x(predj, acc1, a1_vec, b_vec);
                if (__builtin_expect(rows > 2, 0)) acc2 = svmla_x(predj, acc2, a2_vec, b_vec);
                if (__builtin_expect(rows > 3, 0)) acc3 = svmla_x(predj, acc3, a3_vec, b_vec);
            }

            // Store results back to C if within bounds
            if (__builtin_expect(rows > 0, 1)) svst1(predj, &C[(i + 0) * ldc + j], acc0);
            if (__builtin_expect(rows > 1, 1)) svst1(predj, &C[(i + 1) * ldc + j], acc1);
            if (__builtin_expect(rows > 2, 0)) svst1(predj, &C[(i + 2) * ldc + j], acc2);
            if (__builtin_expect(rows > 3, 0)) svst1(predj, &C[(i + 3) * ldc + j], acc3);
        }
    }
}

void my_dgemm_ukr_2reg_4x8( const int    K,
                            const int    M,
                            const int    N,
                            const double * restrict A,
                            const double * restrict B,
                            double * restrict C,
                            const unsigned long long ldc, 
                            aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); 
    const uint64_t vl = svcntd(); // Vector length

    for (int i = 0; i < M; i += 4) {
        // Determine how many rows are left (up to 4)
        int rows = (i + 4 <= M) ? 4 : (M - i);

        for (int j = 0; j < N; j += 2 * vl) {
            // Predicate for column boundaries
            svbool_t predj1 = svwhilelt_b64((uint64_t)j + vl, (uint64_t)N);
            svbool_t predj0 = svptest_first(all_active, predj1) ? 
                                all_active : svwhilelt_b64((__uint64_t)j , (__uint64_t)N);
            // Initialize accumulators for up to 4 rows, two sets for 4x8
            svfloat64_t acc0 = svdup_f64(0.0);
            svfloat64_t acc1 = svdup_f64(0.0);
            svfloat64_t acc2 = svdup_f64(0.0);
            svfloat64_t acc3 = svdup_f64(0.0);
            svfloat64_t acc4 = svdup_f64(0.0);
            svfloat64_t acc5 = svdup_f64(0.0);
            svfloat64_t acc6 = svdup_f64(0.0);
            svfloat64_t acc7 = svdup_f64(0.0);

            // Load existing values of C if within bounds
            if (__builtin_expect(rows > 0, 1)) {
                acc0 = svld1(predj0, &C[(i + 0) * ldc + j]);
                acc4 = svld1(predj1, &C[(i + 0) * ldc + j + vl]);
            }
            if (__builtin_expect(rows > 1, 1)) {
                acc1 = svld1(predj0, &C[(i + 1) * ldc + j]);
                acc5 = svld1(predj1, &C[(i + 1) * ldc + j + vl]);
            }
            if (__builtin_expect(rows > 2, 0)) {
                acc2 = svld1(predj0, &C[(i + 2) * ldc + j]);
                acc6 = svld1(predj1, &C[(i + 2) * ldc + j + vl]);
            }
            if (__builtin_expect(rows > 3, 0)) {
                acc3 = svld1(predj0, &C[(i + 3) * ldc + j]);
                acc7 = svld1(predj1, &C[(i + 3) * ldc + j + vl]);
            }

            for (int k = 0; k < K; ++k) {
                // Load scalar elements from A and broadcast


                // Load two vector elements from B (for 8 columns)
                svfloat64_t b_vec0 = svld1(predj0, &B[k * N + j]);
                svfloat64_t b_vec1 = svld1(predj1, &B[k * N + j + vl]);

                double a0 = (rows > 0) ? A[k * M + (i + 0)] : 0.0;
                svfloat64_t a0_vec = svdup_f64(a0);
                if (__builtin_expect(rows > 0, 1)) {
                    acc0 = svmla_x(predj0, acc0, a0_vec, b_vec0);
                    acc4 = svmla_x(predj1, acc4, a0_vec, b_vec1);
                }

                double a1 = (rows > 1) ? A[k * M + (i + 1)] : 0.0;
                svfloat64_t a1_vec = svdup_f64(a1);
                if (__builtin_expect(rows > 1, 1)) {
                    acc1 = svmla_x(predj0, acc1, a1_vec, b_vec0);
                    acc5 = svmla_x(predj1, acc5, a1_vec, b_vec1);
                }
                double a2 = (rows > 2) ? A[k * M + (i + 2)] : 0.0;
                svfloat64_t a2_vec = svdup_f64(a2);

                if (__builtin_expect(rows > 2, 0)) {
                    acc2 = svmla_x(predj0, acc2, a2_vec, b_vec0);
                    acc6 = svmla_x(predj1, acc6, a2_vec, b_vec1);
                }
                double a3 = (rows > 3) ? A[k * M + (i + 3)] : 0.0;
                svfloat64_t a3_vec = svdup_f64(a3);
                if (__builtin_expect(rows > 3, 0)) {
                    acc3 = svmla_x(predj0, acc3, a3_vec, b_vec0);
                    acc7 = svmla_x(predj1, acc7, a3_vec, b_vec1);
                }
            }

            // Store results back to C if within bounds (two sets for 8 columns)
            if (__builtin_expect(rows > 0, 1)) {
                svst1(predj0, &C[(i + 0) * ldc + j], acc0);
                svst1(predj1, &C[(i + 0) * ldc + j + vl], acc4);
            }
            if (__builtin_expect(rows > 1, 1)) {
                svst1(predj0, &C[(i + 1) * ldc + j], acc1);
                svst1(predj1, &C[(i + 1) * ldc + j + vl], acc5);
            }
            if (__builtin_expect(rows > 2, 0)) {
                svst1(predj0, &C[(i + 2) * ldc + j], acc2);
                svst1(predj1, &C[(i + 2) * ldc + j + vl], acc6);
            }
            if (__builtin_expect(rows > 3, 0)) {
                svst1(predj0, &C[(i + 3) * ldc + j], acc3);
                svst1(predj1, &C[(i + 3) * ldc + j + vl], acc7);
            }
        }
    }
}

void my_dgemm_ukr_2reg_4x12( const int    K,
                             const int    M,
                             const int    N,
                             const double * restrict A,
                             const double * restrict B,
                             double * restrict C,
                             const unsigned long long ldc, 
                             aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); 
    const uint64_t vl = svcntd(); // Vector length

    for (int i = 0; i < M; i += 4) {
        // Determine how many rows are left (up to 4)
        int rows = (i + 4 <= M) ? 4 : (M - i);

        for (int j = 0; j < N; j += 3 * vl) {
            // Predicates for column boundaries
            svbool_t predj2 = svwhilelt_b64((uint64_t)j + 2 * vl, (uint64_t)N);

            svbool_t predj1 = svwhilelt_b64((uint64_t)j + vl, (uint64_t)N);
            svbool_t predj0 = svptest_first(all_active, predj1) ? 
                                all_active : svwhilelt_b64((__uint64_t)j , (__uint64_t)N);

            // Initialize accumulators for up to 4 rows, three sets for 4x12
            svfloat64_t acc0 = svdup_f64(0.0);
            svfloat64_t acc4 = svdup_f64(0.0);
            svfloat64_t acc8 = svdup_f64(0.0);

            // Load existing values of C if within bounds
            if (__builtin_expect(rows > 0, 1)) {
                acc0 = svld1(predj0, &C[(i + 0) * ldc + j]);
                acc4 = svld1(predj1, &C[(i + 0) * ldc + j + vl]);
                acc8 = svld1(predj2, &C[(i + 0) * ldc + j + 2 * vl]);
            }
            svfloat64_t acc1 = svdup_f64(0.0);
            svfloat64_t acc5 = svdup_f64(0.0);
            svfloat64_t acc9 = svdup_f64(0.0);

            if (__builtin_expect(rows > 1, 1)) {
                acc1 = svld1(predj0, &C[(i + 1) * ldc + j]);
                acc5 = svld1(predj1, &C[(i + 1) * ldc + j + vl]);
                acc9 = svld1(predj2, &C[(i + 1) * ldc + j + 2 * vl]);
            }
            svfloat64_t acc2 = svdup_f64(0.0);
            svfloat64_t acc6 = svdup_f64(0.0);
            svfloat64_t acc10 = svdup_f64(0.0);

            if (__builtin_expect(rows > 2, 0)) {
                acc2 = svld1(predj0, &C[(i + 2) * ldc + j]);
                acc6 = svld1(predj1, &C[(i + 2) * ldc + j + vl]);
                acc10 = svld1(predj2, &C[(i + 2) * ldc + j + 2 * vl]);
            }
            svfloat64_t acc3 = svdup_f64(0.0);
            svfloat64_t acc7 = svdup_f64(0.0);
            svfloat64_t acc11 = svdup_f64(0.0);

            if (__builtin_expect(rows > 3, 0)) {
                acc3 = svld1(predj0, &C[(i + 3) * ldc + j]);
                acc7 = svld1(predj1, &C[(i + 3) * ldc + j + vl]);
                acc11 = svld1(predj2, &C[(i + 3) * ldc + j + 2 * vl]);
            }

            for (int k = 0; k < K; ++k) {
                svbool_t pg = svwhilelt_b64(i, M);

                svfloat64_t a_vec = svld1(pg, &A[k * M + i]);

                svfloat64_t a0_vec = svdup_lane_f64(a_vec, 0);
                svfloat64_t a1_vec = svdup_lane_f64(a_vec, 1);
                svfloat64_t a2_vec = svdup_lane_f64(a_vec, 2);
                svfloat64_t a3_vec = svdup_lane_f64(a_vec, 3);

                svfloat64_t b_vec0 = svld1(predj0, &B[k * N + j]);
                svfloat64_t b_vec1 = svld1(predj1, &B[k * N + j + vl]);
                svfloat64_t b_vec2 = svld1(predj2, &B[k * N + j + 2 * vl]);

                // Multiply-accumulate for three sets of 4 columns (12 columns total)
                if (__builtin_expect(rows > 0, 1)) {
                    acc0 = svmla_x(predj0, acc0, a0_vec, b_vec0);
                    acc4 = svmla_x(predj1, acc4, a0_vec, b_vec1);
                    acc8 = svmla_x(predj2, acc8, a0_vec, b_vec2);
                }
                if (__builtin_expect(rows > 1, 1)) {
                    acc1 = svmla_x(predj0, acc1, a1_vec, b_vec0);
                    acc5 = svmla_x(predj1, acc5, a1_vec, b_vec1);
                    acc9 = svmla_x(predj2, acc9, a1_vec, b_vec2);
                }
                if (__builtin_expect(rows > 2, 0)) {
                    acc2 = svmla_x(predj0, acc2, a2_vec, b_vec0);
                    acc6 = svmla_x(predj1, acc6, a2_vec, b_vec1);
                    acc10 = svmla_x(predj2, acc10, a2_vec, b_vec2);
                }
                if (__builtin_expect(rows > 3, 0)) {
                    acc3 = svmla_x(predj0, acc3, a3_vec, b_vec0);
                    acc7 = svmla_x(predj1, acc7, a3_vec, b_vec1);
                    acc11 = svmla_x(predj2, acc11, a3_vec, b_vec2);
                }
            }

            // Store results back to C if within bounds (three sets for 12 columns)
            if (__builtin_expect(rows > 0, 1)) {
                svst1(predj0, &C[(i + 0) * ldc + j], acc0);
                svst1(predj1, &C[(i + 0) * ldc + j + vl], acc4);
                svst1(predj2, &C[(i + 0) * ldc + j + 2 * vl], acc8);
            }
            if (__builtin_expect(rows > 1, 1)) {
                svst1(predj0, &C[(i + 1) * ldc + j], acc1);
                svst1(predj1, &C[(i + 1) * ldc + j + vl], acc5);
                svst1(predj2, &C[(i + 1) * ldc + j + 2 * vl], acc9);
            }
            if (__builtin_expect(rows > 2, 0)) {
                svst1(predj0, &C[(i + 2) * ldc + j], acc2);
                svst1(predj1, &C[(i + 2) * ldc + j + vl], acc6);
                svst1(predj2, &C[(i + 2) * ldc + j + 2 * vl], acc10);
            }
            if (__builtin_expect(rows > 3, 0)) {
                svst1(predj0, &C[(i + 3) * ldc + j], acc3);
                svst1(predj1, &C[(i + 3) * ldc + j + vl], acc7);
                svst1(predj2, &C[(i + 3) * ldc + j + 2 * vl], acc11);
            }
        }
    }
}

void my_dgemm_ukr_2reg_4x8_o(const int K,
                           const int M,
                           const int N,
                           const double *restrict A,
                           const double *restrict B,
                           double *restrict C,
                           const unsigned long long ldc,
                           aux_t *data)
{
    const svbool_t all_active = svptrue_b64();
    const uint64_t vl = svcntd(); // Vector length in double-precision elements

    for (int i = 0; i < M; i += 4)
    {
        // Determine the number of remaining rows (up to 4)
        int rows = (i + 4 <= M) ? 4 : (M - i);

        for (int j = 0; j < N; j += 2 * vl)
        {
            // Predicates for handling column boundaries
            svbool_t predj0 = svwhilelt_b64((uint64_t)j, (uint64_t)N);
            svbool_t predj1 = svwhilelt_b64((uint64_t)(j + vl), (uint64_t)N);

            // Initialize accumulators for up to 4 rows and 8 columns
            svfloat64_t acc0 = svdup_f64(0.0);
            svfloat64_t acc1 = svdup_f64(0.0);
            svfloat64_t acc2 = svdup_f64(0.0);
            svfloat64_t acc3 = svdup_f64(0.0);
            svfloat64_t acc4 = svdup_f64(0.0);
            svfloat64_t acc5 = svdup_f64(0.0);
            svfloat64_t acc6 = svdup_f64(0.0);
            svfloat64_t acc7 = svdup_f64(0.0);

            // Load existing values from matrix C
            if (rows > 0)
            {
                acc0 = svld1(predj0, &C[(i + 0) * ldc + j]);
                acc4 = svld1(predj1, &C[(i + 0) * ldc + j + vl]);
            }
            if (rows > 1)
            {
                acc1 = svld1(predj0, &C[(i + 1) * ldc + j]);
                acc5 = svld1(predj1, &C[(i + 1) * ldc + j + vl]);
            }
            if (rows > 2)
            {
                acc2 = svld1(predj0, &C[(i + 2) * ldc + j]);
                acc6 = svld1(predj1, &C[(i + 2) * ldc + j + vl]);
            }
            if (rows > 3)
            {
                acc3 = svld1(predj0, &C[(i + 3) * ldc + j]);
                acc7 = svld1(predj1, &C[(i + 3) * ldc + j + vl]);
            }

            // Loop over K dimension
            for (int k = 0; k < K; ++k)
            {
                // Load and broadcast elements from matrix A
                double a0 = (rows > 0) ? A[k * M + (i + 0)] : 0.0;
                double a1 = (rows > 1) ? A[k * M + (i + 1)] : 0.0;
                double a2 = (rows > 2) ? A[k * M + (i + 2)] : 0.0;
                double a3 = (rows > 3) ? A[k * M + (i + 3)] : 0.0;

                svfloat64_t a0_vec = svdup_f64(a0);
                svfloat64_t a1_vec = svdup_f64(a1);
                svfloat64_t a2_vec = svdup_f64(a2);
                svfloat64_t a3_vec = svdup_f64(a3);

                // Load vectors from matrix B
                svfloat64_t b_vec0 = svld1(predj0, &B[k * N + j]);
                svfloat64_t b_vec1 = svld1(predj1, &B[k * N + j + vl]);

                // Perform fused multiply-add operations
                if (rows > 0)
                {
                    acc0 = svmla_x(predj0, acc0, a0_vec, b_vec0);
                    acc4 = svmla_x(predj1, acc4, a0_vec, b_vec1);
                }
                if (rows > 1)
                {
                    acc1 = svmla_x(predj0, acc1, a1_vec, b_vec0);
                    acc5 = svmla_x(predj1, acc5, a1_vec, b_vec1);
                }
                if (rows > 2)
                {
                    acc2 = svmla_x(predj0, acc2, a2_vec, b_vec0);
                    acc6 = svmla_x(predj1, acc6, a2_vec, b_vec1);
                }
                if (rows > 3)
                {
                    acc3 = svmla_x(predj0, acc3, a3_vec, b_vec0);
                    acc7 = svmla_x(predj1, acc7, a3_vec, b_vec1);
                }
            }

            // Store the results back to matrix C
            if (rows > 0)
            {
                svst1(predj0, &C[(i + 0) * ldc + j], acc0);
                svst1(predj1, &C[(i + 0) * ldc + j + vl], acc4);
            }
            if (rows > 1)
            {
                svst1(predj0, &C[(i + 1) * ldc + j], acc1);
                svst1(predj1, &C[(i + 1) * ldc + j + vl], acc5);
            }
            if (rows > 2)
            {
                svst1(predj0, &C[(i + 2) * ldc + j], acc2);
                svst1(predj1, &C[(i + 2) * ldc + j + vl], acc6);
            }
            if (rows > 3)
            {
                svst1(predj0, &C[(i + 3) * ldc + j], acc3);
                svst1(predj1, &C[(i + 3) * ldc + j + vl], acc7);
            }
        }
    }
}
