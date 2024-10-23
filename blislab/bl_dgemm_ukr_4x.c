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
            svfloat64_t acc4 = svdup_f64(0.0);
            // Load existing values of C if within bounds
            if (__builtin_expect(rows > 0, 1)) {
                acc0 = svld1(predj0, &C[(i + 0) * ldc + j]);
                acc4 = svld1(predj1, &C[(i + 0) * ldc + j + vl]);
            }
            
            svfloat64_t acc1 = svdup_f64(0.0);
            svfloat64_t acc5 = svdup_f64(0.0);
            if (__builtin_expect(rows > 1, 1)) {
                acc1 = svld1(predj0, &C[(i + 1) * ldc + j]);
                acc5 = svld1(predj1, &C[(i + 1) * ldc + j + vl]);
            }
            svfloat64_t acc2 = svdup_f64(0.0);
            svfloat64_t acc6 = svdup_f64(0.0);

            if (__builtin_expect(rows > 2, 0)) {
                acc2 = svld1(predj0, &C[(i + 2) * ldc + j]);
                acc6 = svld1(predj1, &C[(i + 2) * ldc + j + vl]);
            }
            svfloat64_t acc3 = svdup_f64(0.0);
            svfloat64_t acc7 = svdup_f64(0.0);
            if (__builtin_expect(rows > 3, 0)) {
                acc3 = svld1(predj0, &C[(i + 3) * ldc + j]);
                acc7 = svld1(predj1, &C[(i + 3) * ldc + j + vl]);
            }

            for (int k = 0; k < K; ++k) {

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

void my_dgemm_ukr_2reg_hybrid( int    K,
                               int    M,
                               int    N,
                               const double * restrict B,
                               const double * restrict A,
                               double * restrict C,
                               unsigned long long ldc, 
                               aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64();  // Predicate for all active elements
    const uint64_t vl = svcntd();               // Vector length (SVE lanes)

    // Shuffle indices used for reordering in _bf
    const __uint64_t shf_idx_2[4] = {1, 0, 3, 2};
    const svbool_t shf_pred = svwhilelt_b64_u64(0, 4);
    const svuint64_t shf_0x5 = svld1(shf_pred, shf_idx_2);
    
    const __uint64_t shf_idx_1[4] = {2, 3, 0, 1};
    const svuint64_t shf_0x1 = svld1(shf_pred, shf_idx_1);

    // Predicates for index swaps in _bf
    svbool_t usfh_123 = svwhilelt_b64(1, 4);
    svbool_t usfh_3 = svwhilelt_b64(3, 4);
    const svbool_t usfh_12 = sveor_b_z(svptrue_b64(), usfh_123, usfh_3);
    const svbool_t usfh_23 = svnot_b_z(svptrue_b64(), svwhilelt_b64(2, 4));

    for (int i = 0; i < M; i += 4) {
        // Determine how many rows are left (up to 4)
        int rows = (i + 4 <= M) ? 4 : (M - i);

        if (__builtin_expect(rows > 3, 1)) {
            // Use _bf method logic when rows > 3
            for (int j = 0; j < N; j += vl) {  
                
                const svbool_t predj = svwhilelt_b64((__uint64_t)j, (__uint64_t)N);

                svfloat64_t acc0 = svdup_f64(0.0), acc1 = svdup_f64(0.0);
                svfloat64_t acc2 = svdup_f64(0.0), acc3 = svdup_f64(0.0);

                // Load C values into accumulators
                acc0 = svld1(predj, &C[i * ldc + j]);
                acc1 = svld1(predj, &C[(i + 1) * ldc + j]);
                acc2 = svld1(predj, &C[(i + 2) * ldc + j]);
                acc3 = svld1(predj, &C[(i + 3) * ldc + j]);

                for (int k = 0; k < K; ++k) {
                    svfloat64_t acc00_11_22_33 = svdup_f64(0);
                    svfloat64_t acc20_31_02_13 = svdup_f64(0);
                    svfloat64_t acc30_21_12_03 = svdup_f64(0);
                    svfloat64_t acc10_01_32_23 = svdup_f64(0);

                    const svfloat64_t a = svld1(predj, &A[k * N + j]); 
                    svfloat64_t b = svld1(predj, &B[k * M + i]); 

                    acc00_11_22_33 = svmla_f64_m(predj, acc00_11_22_33, a, b);

                    // b << 64 * 2, form {0 1 2 3} to {2 3 0 1}
                    b = svtbl(b, shf_0x1);

                    acc20_31_02_13 = svmla_f64_m(predj, acc20_31_02_13, a, b);

                    // Shuffle b, form {2 3 1 0} to {3 2 1 0}
                    b = svtbl(b, shf_0x5);

                    acc30_21_12_03 = svmla_f64_m(predj, acc30_21_12_03, a, b);

                    // b << 64 * 2, from {3 2 1 0} to {2 1 4 3}
                    b = svtbl(b, shf_0x1);

                    acc10_01_32_23 = svmla_f64_m(predj, acc10_01_32_23, a, b);

                    // Swap acc00_11_22_33 and acc10_01_32_23 using usfh_12
                    svfloat64_t temp = svsel_f64(usfh_12, acc00_11_22_33, acc10_01_32_23);
                    acc10_01_32_23 = svsel_f64(usfh_12, acc10_01_32_23, acc00_11_22_33);
                    acc00_11_22_33 = temp;
                    
                    // Swap acc20_31_02_13 and acc30_21_12_03 using usfh_12
                    temp = svsel_f64(usfh_12, acc20_31_02_13, acc30_21_12_03);
                    acc30_21_12_03 = svsel_f64(usfh_12, acc30_21_12_03, acc20_31_02_13);
                    acc20_31_02_13 = temp;
                    
                    // Swap acc00_11_22_33 and acc30_21_12_03 using usfh_23
                    temp = svsel_f64(usfh_23, acc00_11_22_33, acc30_21_12_03);
                    acc30_21_12_03 = svsel_f64(usfh_23, acc30_21_12_03, acc00_11_22_33);
                    acc00_11_22_33 = temp;
                    
                    // Swap acc20_31_02_13 and acc10_01_32_23 using usfh_23
                    temp = svsel_f64(usfh_23, acc20_31_02_13, acc10_01_32_23);
                    acc10_01_32_23 = svsel_f64(usfh_23, acc10_01_32_23, acc20_31_02_13);
                    acc20_31_02_13 = temp;
                    
                    // Update accumulators
                    acc0 = svadd_f64_m(predj, acc0, acc20_31_02_13 );
                    acc1 = svadd_f64_m(predj, acc1, acc30_21_12_03);
                    acc2 = svadd_f64_m(predj, acc2, acc00_11_22_33);
                    acc3 = svadd_f64_m(predj, acc3, acc10_01_32_23);
                }

                // Store results back into C
                svst1(predj, &C[i * ldc + j], acc0);
                svst1(predj, &C[(i + 1) * ldc + j], acc1);
                svst1(predj, &C[(i + 2) * ldc + j], acc2);
                svst1(predj, &C[(i + 3) * ldc + j], acc3);
            }
        } else {
            // Use _4x8 method logic when rows <= 3
            for (int j = 0; j < N; j += 2 * vl) {
                svbool_t predj1 = svwhilelt_b64((uint64_t)j + vl, (uint64_t)N);
                svbool_t predj0 = svptest_first(all_active, predj1) ? 
                                    all_active : svwhilelt_b64((__uint64_t)j, (__uint64_t)N);

                svfloat64_t acc0 = svdup_f64(0.0), acc4 = svdup_f64(0.0);
                if (__builtin_expect(rows > 0, 1)) {
                    acc0 = svld1(predj0, &C[(i + 0) * ldc + j]);
                    acc4 = svld1(predj1, &C[(i + 0) * ldc + j + vl]);
                }

                svfloat64_t acc1 = svdup_f64(0.0), acc5 = svdup_f64(0.0);
                if (__builtin_expect(rows > 1, 1)) {
                    acc1 = svld1(predj0, &C[(i + 1) * ldc + j]);
                    acc5 = svld1(predj1, &C[(i + 1) * ldc + j + vl]);
                }

                svfloat64_t acc2 = svdup_f64(0.0), acc6 = svdup_f64(0.0);
                if (__builtin_expect(rows > 2, 0)) {
                    acc2 = svld1(predj0, &C[(i + 2) * ldc + j]);
                    acc6 = svld1(predj1, &C[(i + 2) * ldc + j + vl]);
                }

                for (int k = 0; k < K; ++k) {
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
                }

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
            }
        }
    }
}
