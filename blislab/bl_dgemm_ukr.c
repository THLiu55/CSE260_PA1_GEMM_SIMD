#include "bl_config.h"
#include "bl_dgemm_kernel.h"
#include "bl_dgemm.h"

#include "bl_dgemm_ukr_4x.h"

#include <arm_sve.h>

#define a(i, j, ld) a[ (i)*(ld) + (j) ]
#define b(i, j, ld) b[ (i)*(ld) + (j) ]
#define c(i, j, ld) c[ (i)*(ld) + (j) ]

//
// C-based micorkernel
//
void bl_dgemm_ukr( int    k,
		   int    m,
                   int    n,
                   double *a,
                   double *b,
                   double *c,
                   unsigned long long ldc,
                   aux_t* data )
{
    int l, j, i;

    for ( l = 0; l < k; ++l )
    {                 
        for ( j = 0; j < n; ++j )
        { 
            for ( i = 0; i < m; ++i )
            { 
	      // ldc is used here because a[] and b[] are not packed by the
	      // starter code
	      // cse260 - you can modify the leading indice to DGEMM_NR and DGEMM_MR as appropriate
	      //
	      c( i, j, ldc ) += a( i, l, ldc) * b( l, j, ldc );   
            }
        }
    }

}


// cse260
// you can put your optimized kernels here
// - put the function prototypes in bl_dgemm_kernel.h
// - define BL_MICRO_KERNEL appropriately in bl_config.h
//

void my_dgemm_ukr( int    K,
                   int    M,
                   int    N,
                   const double * restrict A,
                   const double * restrict B,
                   const double * restrict C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    my_dgemm_ukr_2reg_4x8( K, M, N, A, B, C, ldc, data); 
}

void my_dgemm_ukr_naive( int    K,
                   int    M,
                   int    N,
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    int l, j, i;

    for (i = 0; i < M; i++) {
        for (j = 0; j < N; j++) {
            for (l = 0; l < K; l++) {
                C[i * ldc + j] += A[l *M + i] * B[l * N + j];
            }
        }
    }
}

void my_dgemm_ukr_naive_outer( int    K,
                   int    M,
                   int    N,
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    int l, j, i;
    for (l = 0; l < K; l++) {
        for (i = 0; i < M; i++) {
            for (j = 0; j < N; j++) {
                C[i * ldc + j] += A[l *M + i] * B[l * N + j];
            }
        }
    }
}

void my_dgemm_ukr_sve( int    K,
                   int    M,
                   int    N,
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j += svcntd()) {
            const svbool_t pg = svwhilelt_b64(j, N);
            svfloat64_t acc = svld1(pg, &C[i * ldc + j]);

            for (int k = 0; k < K; k++) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                const svfloat64_t b = svld1(pg, &B[k * N + j]);
                acc = svmla_x(pg, acc, a, b);
            }
            svst1(pg, &C[i * ldc + j], acc);
        }
    }
}


void my_dgemm_ukr_2reg( const int    K,
                   const int    M,
                   const int    N,
                   const double * restrict A,
                   const double * restrict B,
                   const double * restrict C,
                   const unsigned long long ldc, 
                   aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); 
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 8) {
            svbool_t predj1 = svwhilelt_b64((__uint64_t)(j + svcntd()), (__uint64_t)N); 
            svbool_t predj0 =  svwhilelt_b64((__uint64_t)j, (__uint64_t)N);
            svfloat64_t acc1 = svld1(predj1, &C[i * ldc + j + svcntd()]);
            svfloat64_t acc0 = svld1(predj0, &C[i * ldc + j]);
            for (int k = 0; k < K; ++k) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                const svfloat64_t b0 = svld1(all_active, &B[k * N + j]);
                const svfloat64_t b1 = svld1(all_active, &B[k * N + j + 4]);
                acc0 = svmla_x(predj0, acc0, a, b0);
                acc1 = svmla_x(predj1, acc1, a, b1);
            }
            svst1(predj0, &C[i * ldc + j], acc0);
            svst1(predj1, &C[i * ldc + j + 4], acc1);
        }
    }
}

#include <stdbool.h>
void my_dgemm_ukr_2reg_bf( int    K,
                           int    M,
                           int    N,
                           const double * restrict B,
                           const double * restrict A,
                           const double * restrict C,
                           unsigned long long ldc, 
                           aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64();  // Predicate for all active elements
    
    // refer from https://piazza.com/class/m1gqb1f5ndn492/post/70
    const __uint64_t shf_idx_2[4] = {1, 0, 3, 2};
    const svbool_t shf_pred = svwhilelt_b64_u64(0, 4);
    const svuint64_t shf_0x5 = svld1(shf_pred, shf_idx_2);
    
    const __uint64_t shf_idx_1[4] = {2, 3, 0, 1};
    const svuint64_t shf_0x1 = svld1(shf_pred, shf_idx_1);

    // Create a predicate for index 1 or 2
    svbool_t usfh_123 = svwhilelt_b64(1, 4);
    svbool_t usfh_3 = svwhilelt_b64(3, 4);
    const svbool_t usfh_12 = sveor_b_z(svptrue_b64(), usfh_123, usfh_3);
    const svbool_t usfh_23 = svnot_b_z(svptrue_b64(), svwhilelt_b64(2, 4));

    uint64_t lanes = svcntd();  // Number of 64-bit lanes
    uint64_t arr[lanes];

    for (int i = 0; i < M; i += svcntd()) {
        for (int j = 0; j < N; j += svcntd()) {  
            
            const svbool_t predj = svwhilelt_b64((__uint64_t)j, (__uint64_t)N);

            svfloat64_t acc0 = svld1(predj, &C[i * ldc + j]);
            svfloat64_t acc1 = svld1(predj, &C[(i + 1) * ldc + j]);
            svfloat64_t acc2 = svld1(predj, &C[(i + 2) * ldc + j]);
            svfloat64_t acc3 = svld1(predj, &C[(i + 3) * ldc + j]);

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

                // shuffle b, form {2 3 1 0} to {3 2 1 0}
                b = svtbl(b, shf_0x5);

                acc30_21_12_03 = svmla_f64_m(predj, acc30_21_12_03, a, b);

                // b << 64 * 2, from {3 2 1 0} to {2 1 4 3}
                b = svtbl(b, shf_0x1);

                acc10_01_32_23 = svmla_f64_m(predj, acc10_01_32_23, a, b);

                // 0->0 1->2 2->3 3->1
                // svuint64_t c0 = svreinterpret_u64_f64(acc00_11_22_33);
                // unshuffle swap1 
                // c0 = sveor_u64_m(usfh_12, c0, c3); // R1'

                // reinterpret back
                // svfloat64_t c0_f = svreinterpret_f64_u64(c0);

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
            // svst1(predj, &C[i * ldc + j], acc0);
            svst1(predj, &C[i * ldc + j], acc0);
            svst1(predj, &C[(i + 1) * ldc + j], acc1);
            svst1(predj, &C[(i + 2) * ldc + j], acc2);
            svst1(predj, &C[(i + 3) * ldc + j], acc3);
        }
    
}
}

void my_dgemm_ukr_4reg( int    K,
                   int    M,
                   int    N,
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); 
    const __uint64_t vl = svcntd();
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 16) {
            // unlikely
            if (__builtin_expect(j + 16 > N, 0)) {
                svbool_t predj3 = svwhilelt_b64((__uint64_t)(j + 3 * vl), (__uint64_t) N); 
                svbool_t predj2 =  svptest_first(all_active, predj3) ? all_active : svwhilelt_b64((__uint64_t)(j + 2 * vl), (__uint64_t)N);
                svbool_t predj1 =  svptest_first(all_active, predj2) ? all_active : svwhilelt_b64((__uint64_t)(j + 1 * vl), (__uint64_t)N);
                svbool_t predj0 =  svptest_first(all_active, predj1) ? all_active : svwhilelt_b64((__uint64_t)(j + 0 * vl), (__uint64_t)N);
                svfloat64_t acc3 = svld1(predj3, &C[i * ldc + j + 12]);
                svfloat64_t acc2 = svld1(predj2, &C[i * ldc + j + 8]);
                svfloat64_t acc1 = svld1(predj1, &C[i * ldc + j + 4]);
                svfloat64_t acc0 = svld1(predj0, &C[i * ldc + j]);
                for (int k = 0; k < K; ++k) {
                    const svfloat64_t a = svdup_f64(A[k * M + i]);
                    const svfloat64_t b0 = svld1(all_active, &B[k * N + j]);
                    const svfloat64_t b1 = svld1(all_active, &B[k * N + j + 4]);
                    acc0 = svmla_x(predj0, acc0, a, b0);
                    const svfloat64_t b2 = svld1(predj2, &B[k * N + j + 8]);
                    acc1 = svmla_x(predj1, acc1, a, b1);
                    const svfloat64_t b3 = svld1(predj3, &B[k * N + j + 12]);                    
                    acc2 = svmla_x(predj2, acc2, a, b2);
                    acc3 = svmla_x(predj3, acc3, a, b3);
                }
                svst1(predj3, &C[i * ldc + j + 12], acc3);
                svst1(predj2, &C[i * ldc + j + 8], acc2);
                svst1(predj1, &C[i * ldc + j + 4], acc1);
                svst1(predj0, &C[i * ldc + j], acc0);

            } else {
                svfloat64_t acc3 = svld1(all_active, &C[i * ldc + j + 12]);
                svfloat64_t acc2 = svld1(all_active, &C[i * ldc + j + 8]);
                svfloat64_t acc1 = svld1(all_active, &C[i * ldc + j + 4]);
                svfloat64_t acc0 = svld1(all_active, &C[i * ldc + j]);
                for (int k = 0; k < K; ++k) {
                    const svfloat64_t a = svdup_f64(A[k * M + i]);
                    const svfloat64_t b0 = svld1(all_active, &B[k * N + j]);
                    const svfloat64_t b1 = svld1(all_active, &B[k * N + j + 4]);
                    acc0 = svmla_x(all_active, acc0, a, b0);
                    const svfloat64_t b2 = svld1(all_active, &B[k * N + j + 8]);
                    acc1 = svmla_x(all_active, acc1, a, b1);
                    const svfloat64_t b3 = svld1(all_active, &B[k * N + j + 12]);
                    acc2 = svmla_x(all_active, acc2, a, b2);
                    acc3 = svmla_x(all_active, acc3, a, b3);
                }
                svst1(all_active, &C[i * ldc + j + 12], acc3);
                svst1(all_active, &C[i * ldc + j + 8], acc2);
                svst1(all_active, &C[i * ldc + j + 4], acc1);
                svst1(all_active, &C[i * ldc + j], acc0);
            }
        }
    }
}


#define INIT_ACC(offset) svfloat64_t acc##offset = svld1(predj##offset, &C[i * ldc + j + offset * svcntd()]);

#define FETCH_B(offset) const svfloat64_t b##offset = svld1(predj##offset, &B[k * N + j + offset * svcntd()]); 
#define CAL_B(offset)   acc##offset = svmla_x(predj##offset, acc##offset, a, b##offset);

#define SAVE_C(offset) svst1(predj##offset, &C[i * ldc + j + offset * svcntd()], acc##offset);


inline void my_dgemm_ukr_8reg(
    const int    K,
    const int    M,
    const int    N,
    const float64_t * restrict A,
    const float64_t * restrict B,
    const float64_t * restrict C,
    const unsigned long long ldc, 
    aux_t* data ) 
{
    const int VL = svcntd();  // Vector length for double-precision elements
    const svbool_t all_active = svptrue_b64(); 

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 8 * VL) {
            // Unlikely branch to handle tail cases
            if (__builtin_expect(j + 8 * VL > N, 0)){

                    svbool_t pred7 = svwhilelt_b64((uint64_t)(j + 7 * VL), (uint64_t)N); 
                    svbool_t pred6 = svwhilelt_b64((uint64_t)(j + 6 * VL), (uint64_t)N);
                    svbool_t pred5 = svwhilelt_b64((uint64_t)(j + 5 * VL), (uint64_t)N);
                    svbool_t pred4 = svwhilelt_b64((uint64_t)(j + 4 * VL), (uint64_t)N);
                    svbool_t pred3 = svwhilelt_b64((uint64_t)(j + 3 * VL), (uint64_t)N);
                    svbool_t pred2 = svwhilelt_b64((uint64_t)(j + 2 * VL), (uint64_t)N);
                    svbool_t pred1 = svwhilelt_b64((uint64_t)(j + 1 * VL), (uint64_t)N);
                    svbool_t pred0 = svwhilelt_b64((uint64_t)(j + 0 * VL), (uint64_t)N);
                    register svfloat64_t acc0 = svld1(pred0, &C[i * ldc + j + 0 * VL]);
                    register svfloat64_t acc1 = svld1(pred1, &C[i * ldc + j + 1 * VL]);
                    register svfloat64_t acc2 = svld1(pred2, &C[i * ldc + j + 2 * VL]);
                    register svfloat64_t acc3 = svld1(pred3, &C[i * ldc + j + 3 * VL]);
                    register svfloat64_t acc4 = svld1(pred4, &C[i * ldc + j + 4 * VL]);
                    register svfloat64_t acc5 = svld1(pred5, &C[i * ldc + j + 5 * VL]);
                    register svfloat64_t acc6 = svld1(pred6, &C[i * ldc + j + 6 * VL]);
                    register svfloat64_t acc7 = svld1(pred7, &C[i * ldc + j + 7 * VL]);
                    register svfloat64_t a, b0, b1, b2, b3, b4, b5, b6, b7;
                    for (int k = 0; k < K; ++k) {
                        a = svdup_f64(A[k * M + i]);

                        const float64_t* b_ptr = &B[k * N + j];
                        b0 = svld1(all_active, b_ptr + 0 * VL);
                        b1 = svld1(all_active, b_ptr + 1 * VL);
                        acc0 = svmla_f64_x(pred0, acc0, a, b0);
                        b2 = svld1(all_active, b_ptr + 2 * VL);
                        acc1 = svmla_f64_x(pred1, acc1, a, b1);
                        b3 = svld1(all_active, b_ptr + 3 * VL);
                        acc2 = svmla_f64_x(pred2, acc2, a, b2);
                        b4 = svld1(all_active, b_ptr + 4 * VL);
                        acc3 = svmla_f64_x(pred3, acc3, a, b3);
                        b5 = svld1(all_active, b_ptr + 5 * VL);
                        acc4 = svmla_f64_x(pred4, acc4, a, b4);
                        b6 = svld1(all_active, b_ptr + 6 * VL);
                        acc5 = svmla_f64_x(pred5, acc5, a, b5);
                        b7 = svld1(all_active, b_ptr + 7 * VL);
                        acc6 = svmla_f64_x(pred6, acc6, a, b6);
                        acc7 = svmla_f64_x(pred7, acc7, a, b7);
                    }
                    svst1(pred0, &C[i * ldc + j + 0 * VL], acc0);
                    svst1(pred1, &C[i * ldc + j + 1 * VL], acc1);
                    svst1(pred2, &C[i * ldc + j + 2 * VL], acc2);
                    svst1(pred3, &C[i * ldc + j + 3 * VL], acc3);
                    svst1(pred4, &C[i * ldc + j + 4 * VL], acc4);
                    svst1(pred5, &C[i * ldc + j + 5 * VL], acc5);
                    svst1(pred6, &C[i * ldc + j + 6 * VL], acc6);
                    svst1(pred7, &C[i * ldc + j + 7 * VL], acc7);
                
            } else {
                // Main loop body with 8 accumulators
                register svfloat64_t acc0 = svld1(all_active, &C[i * ldc + j + 0 * VL]);
                register svfloat64_t acc1 = svld1(all_active, &C[i * ldc + j + 1 * VL]);
                register svfloat64_t acc2 = svld1(all_active, &C[i * ldc + j + 2 * VL]);
                register svfloat64_t acc3 = svld1(all_active, &C[i * ldc + j + 3 * VL]);
                register svfloat64_t acc4 = svld1(all_active, &C[i * ldc + j + 4 * VL]);
                register svfloat64_t acc5 = svld1(all_active, &C[i * ldc + j + 5 * VL]);
                register svfloat64_t acc6 = svld1(all_active, &C[i * ldc + j + 6 * VL]);
                register svfloat64_t acc7 = svld1(all_active, &C[i * ldc + j + 7 * VL]);
                register svfloat64_t a, b0, b1, b2, b3, b4, b5, b6, b7;
                for (int k = 0; k < K; ++k) {
                    a = svdup_f64(A[k * M + i]);
                    const float64_t* b_ptr = &B[k * N + j];
                    b0 = svld1(all_active, b_ptr + 0 * VL);
                    b1 = svld1(all_active, b_ptr + 1 * VL);
                    acc0 = svmla_f64_x(all_active, acc0, a, b0);
                    b2 = svld1(all_active, b_ptr + 2 * VL);
                    acc1 = svmla_f64_x(all_active, acc1, a, b1);
                    b3 = svld1(all_active, b_ptr + 3 * VL);
                    acc2 = svmla_f64_x(all_active, acc2, a, b2);
                    b4 = svld1(all_active, b_ptr + 4 * VL);
                    acc3 = svmla_f64_x(all_active, acc3, a, b3);
                    b5 = svld1(all_active, b_ptr + 5 * VL);
                    acc4 = svmla_f64_x(all_active, acc4, a, b4);
                    b6 = svld1(all_active, b_ptr + 6 * VL);
                    acc5 = svmla_f64_x(all_active, acc5, a, b5);
                    b7 = svld1(all_active, b_ptr + 7 * VL);
                    acc6 = svmla_f64_x(all_active, acc6, a, b6);
                    acc7 = svmla_f64_x(all_active, acc7, a, b7);
                }
                svst1(all_active, &C[i * ldc + j + 0 * VL], acc0);
                svst1(all_active, &C[i * ldc + j + 1 * VL], acc1);
                svst1(all_active, &C[i * ldc + j + 2 * VL], acc2);
                svst1(all_active, &C[i * ldc + j + 3 * VL], acc3);
                svst1(all_active, &C[i * ldc + j + 4 * VL], acc4);
                svst1(all_active, &C[i * ldc + j + 5 * VL], acc5);
                svst1(all_active, &C[i * ldc + j + 6 * VL], acc6);
                svst1(all_active, &C[i * ldc + j + 7 * VL], acc7);
            }
        }
    }
}

void my_dgemm_ukr_4reg_m( int    K,
                   int    M,
                   int    N,
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); // 全激活掩码

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 4 * svcntd()) {

            svbool_t predj3 = svwhilelt_b64((__uint64_t)(j + 3 * svcntd()), (__uint64_t)N);
            svbool_t predj2 = svptest_first(all_active, predj3)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 2 * svcntd()), (__uint64_t)N);
            svbool_t predj1 = svptest_first(all_active, predj2)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 1 * svcntd()), (__uint64_t)N); 
            svbool_t predj0 = svptest_first(all_active, predj1)
                                ? all_active : svwhilelt_b64((__uint64_t)j, (__uint64_t)N);

            INIT_ACC(3); INIT_ACC(2); INIT_ACC(1); INIT_ACC(0);


            for (int k = 0; k < K; ++k) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                FETCH_B(0); FETCH_B(1); FETCH_B(2); FETCH_B(3);
                CAL_B(0); CAL_B(1); CAL_B(2); CAL_B(3);
            }
            SAVE_C(0); SAVE_C(1); SAVE_C(2); SAVE_C(3);  
        }
    }
}


void my_dgemm_ukr_16reg(
    int    K,
    int    M,
    int    N,
    float64_t *A,
    float64_t *B,
    float64_t *C,
    unsigned long long ldc, 
    aux_t* data ) 
{
    const int VL = svcntd();  
    const svbool_t all_active = svptrue_b64(); 

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 16 * VL) {
            if (__builtin_expect(j + 16 * VL > N, 0)) {
                svbool_t pred0 = svwhilelt_b64((uint64_t)(j + 0 * VL), (uint64_t)N);
                svbool_t pred1 = svwhilelt_b64((uint64_t)(j + 1 * VL), (uint64_t)N);
                svbool_t pred2 = svwhilelt_b64((uint64_t)(j + 2 * VL), (uint64_t)N);
                svbool_t pred3 = svwhilelt_b64((uint64_t)(j + 3 * VL), (uint64_t)N);
                svbool_t pred4 = svwhilelt_b64((uint64_t)(j + 4 * VL), (uint64_t)N);
                svbool_t pred5 = svwhilelt_b64((uint64_t)(j + 5 * VL), (uint64_t)N);
                svbool_t pred6 = svwhilelt_b64((uint64_t)(j + 6 * VL), (uint64_t)N);
                svbool_t pred7 = svwhilelt_b64((uint64_t)(j + 7 * VL), (uint64_t)N);
                svbool_t pred8 = svwhilelt_b64((uint64_t)(j + 8 * VL), (uint64_t)N);
                svbool_t pred9 = svwhilelt_b64((uint64_t)(j + 9 * VL), (uint64_t)N);
                svbool_t pred10 = svwhilelt_b64((uint64_t)(j + 10 * VL), (uint64_t)N);
                svbool_t pred11 = svwhilelt_b64((uint64_t)(j + 11 * VL), (uint64_t)N);
                svbool_t pred12 = svwhilelt_b64((uint64_t)(j + 12 * VL), (uint64_t)N);
                svbool_t pred13 = svwhilelt_b64((uint64_t)(j + 13 * VL), (uint64_t)N);
                svbool_t pred14 = svwhilelt_b64((uint64_t)(j + 14 * VL), (uint64_t)N);
                svbool_t pred15 = svwhilelt_b64((uint64_t)(j + 15 * VL), (uint64_t)N);

                svfloat64_t acc0 = svld1(pred0, &C[i * ldc + j + 0 * VL]);
                svfloat64_t acc1 = svld1(pred1, &C[i * ldc + j + 1 * VL]);
                svfloat64_t acc2 = svld1(pred2, &C[i * ldc + j + 2 * VL]);
                svfloat64_t acc3 = svld1(pred3, &C[i * ldc + j + 3 * VL]);
                svfloat64_t acc4 = svld1(pred4, &C[i * ldc + j + 4 * VL]);
                svfloat64_t acc5 = svld1(pred5, &C[i * ldc + j + 5 * VL]);
                svfloat64_t acc6 = svld1(pred6, &C[i * ldc + j + 6 * VL]);
                svfloat64_t acc7 = svld1(pred7, &C[i * ldc + j + 7 * VL]);
                svfloat64_t acc8 = svld1(pred8, &C[i * ldc + j + 8 * VL]);
                svfloat64_t acc9 = svld1(pred9, &C[i * ldc + j + 9 * VL]);
                svfloat64_t acc10 = svld1(pred10, &C[i * ldc + j + 10 * VL]);
                svfloat64_t acc11 = svld1(pred11, &C[i * ldc + j + 11 * VL]);
                svfloat64_t acc12 = svld1(pred12, &C[i * ldc + j + 12 * VL]);
                svfloat64_t acc13 = svld1(pred13, &C[i * ldc + j + 13 * VL]);
                svfloat64_t acc14 = svld1(pred14, &C[i * ldc + j + 14 * VL]);
                svfloat64_t acc15 = svld1(pred15, &C[i * ldc + j + 15 * VL]);

                for (int k = 0; k < K; ++k) {
                    const svfloat64_t a = svdup_f64(A[k * M + i]);

                    const float64_t* b_ptr = &B[k * N + j];
                    svfloat64_t b0 = svld1(pred0, b_ptr + 0 * VL);
                    svfloat64_t b1 = svld1(pred1, b_ptr + 1 * VL);
                    svfloat64_t b2 = svld1(pred2, b_ptr + 2 * VL);
                    svfloat64_t b3 = svld1(pred3, b_ptr + 3 * VL);
                    svfloat64_t b4 = svld1(pred4, b_ptr + 4 * VL);
                    svfloat64_t b5 = svld1(pred5, b_ptr + 5 * VL);
                    svfloat64_t b6 = svld1(pred6, b_ptr + 6 * VL);
                    svfloat64_t b7 = svld1(pred7, b_ptr + 7 * VL);
                    svfloat64_t b8 = svld1(pred8, b_ptr + 8 * VL);
                    svfloat64_t b9 = svld1(pred9, b_ptr + 9 * VL);
                    svfloat64_t b10 = svld1(pred10, b_ptr + 10 * VL);
                    svfloat64_t b11 = svld1(pred11, b_ptr + 11 * VL);
                    svfloat64_t b12 = svld1(pred12, b_ptr + 12 * VL);
                    svfloat64_t b13 = svld1(pred13, b_ptr + 13 * VL);
                    svfloat64_t b14 = svld1(pred14, b_ptr + 14 * VL);
                    svfloat64_t b15 = svld1(pred15, b_ptr + 15 * VL);

                    acc0 = svmla_f64_m(pred0, acc0, a, b0);
                    acc1 = svmla_f64_m(pred1, acc1, a, b1);
                    acc2 = svmla_f64_m(pred2, acc2, a, b2);
                    acc3 = svmla_f64_m(pred3, acc3, a, b3);
                    acc4 = svmla_f64_m(pred4, acc4, a, b4);
                    acc5 = svmla_f64_m(pred5, acc5, a, b5);
                    acc6 = svmla_f64_m(pred6, acc6, a, b6);
                    acc7 = svmla_f64_m(pred7, acc7, a, b7);
                    acc8 = svmla_f64_m(pred8, acc8, a, b8);
                    acc9 = svmla_f64_m(pred9, acc9, a, b9);
                    acc10 = svmla_f64_m(pred10, acc10, a, b10);
                    acc11 = svmla_f64_m(pred11, acc11, a, b11);
                    acc12 = svmla_f64_m(pred12, acc12, a, b12);
                    acc13 = svmla_f64_m(pred13, acc13, a, b13);
                    acc14 = svmla_f64_m(pred14, acc14, a, b14);
                    acc15 = svmla_f64_m(pred15, acc15, a, b15);
                }

                svst1(pred0, &C[i * ldc + j + 0 * VL], acc0);
                svst1(pred1, &C[i * ldc + j + 1 * VL], acc1);
                svst1(pred2, &C[i * ldc + j + 2 * VL], acc2);
                svst1(pred3, &C[i * ldc + j + 3 * VL], acc3);
                svst1(pred4, &C[i * ldc + j + 4 * VL], acc4);
                svst1(pred5, &C[i * ldc + j + 5 * VL], acc5);
                svst1(pred6, &C[i * ldc + j + 6 * VL], acc6);
                svst1(pred7, &C[i * ldc + j + 7 * VL], acc7);
                svst1(pred8, &C[i * ldc + j + 8 * VL], acc8);
                svst1(pred9, &C[i * ldc + j + 9 * VL], acc9);
                svst1(pred10, &C[i * ldc + j + 10 * VL], acc10);
                svst1(pred11, &C[i * ldc + j + 11 * VL], acc11);
                svst1(pred12, &C[i * ldc + j + 12 * VL], acc12);
                svst1(pred13, &C[i * ldc + j + 13 * VL], acc13);
                svst1(pred14, &C[i * ldc + j + 14 * VL], acc14);
                svst1(pred15, &C[i * ldc + j + 15 * VL], acc15);

            } else {
                // 主要循环体处理，使用16个累加器
                svfloat64_t acc0 = svld1(all_active, &C[i * ldc + j + 0 * VL]);
                svfloat64_t acc1 = svld1(all_active, &C[i * ldc + j + 1 * VL]);
                svfloat64_t acc2 = svld1(all_active, &C[i * ldc + j + 2 * VL]);
                svfloat64_t acc3 = svld1(all_active, &C[i * ldc + j + 3 * VL]);
                svfloat64_t acc4 = svld1(all_active, &C[i * ldc + j + 4 * VL]);
                svfloat64_t acc5 = svld1(all_active, &C[i * ldc + j + 5 * VL]);
                svfloat64_t acc6 = svld1(all_active, &C[i * ldc + j + 6 * VL]);
                svfloat64_t acc7 = svld1(all_active, &C[i * ldc + j + 7 * VL]);
                svfloat64_t acc8 = svld1(all_active, &C[i * ldc + j + 8 * VL]);
                svfloat64_t acc9 = svld1(all_active, &C[i * ldc + j + 9 * VL]);
                svfloat64_t acc10 = svld1(all_active, &C[i * ldc + j + 10 * VL]);
                svfloat64_t acc11 = svld1(all_active, &C[i * ldc + j + 11 * VL]);
                svfloat64_t acc12 = svld1(all_active, &C[i * ldc + j + 12 * VL]);
                svfloat64_t acc13 = svld1(all_active, &C[i * ldc + j + 13 * VL]);
                svfloat64_t acc14 = svld1(all_active, &C[i * ldc + j + 14 * VL]);
                svfloat64_t acc15 = svld1(all_active, &C[i * ldc + j + 15 * VL]);

                for (int k = 0; k < K; ++k) {
                    const svfloat64_t a = svdup_f64(A[k * M + i]);

                    const float64_t* b_ptr = &B[k * N + j];
                    svfloat64_t b0 = svld1(all_active, b_ptr + 0 * VL);
                    svfloat64_t b1 = svld1(all_active, b_ptr + 1 * VL);
                    svfloat64_t b2 = svld1(all_active, b_ptr + 2 * VL);
                    svfloat64_t b3 = svld1(all_active, b_ptr + 3 * VL);
                    svfloat64_t b4 = svld1(all_active, b_ptr + 4 * VL);
                    svfloat64_t b5 = svld1(all_active, b_ptr + 5 * VL);
                    svfloat64_t b6 = svld1(all_active, b_ptr + 6 * VL);
                    svfloat64_t b7 = svld1(all_active, b_ptr + 7 * VL);
                    svfloat64_t b8 = svld1(all_active, b_ptr + 8 * VL);
                    svfloat64_t b9 = svld1(all_active, b_ptr + 9 * VL);
                    svfloat64_t b10 = svld1(all_active, b_ptr + 10 * VL);
                    svfloat64_t b11 = svld1(all_active, b_ptr + 11 * VL);
                    svfloat64_t b12 = svld1(all_active, b_ptr + 12 * VL);
                    svfloat64_t b13 = svld1(all_active, b_ptr + 13 * VL);
                    svfloat64_t b14 = svld1(all_active, b_ptr + 14 * VL);
                    svfloat64_t b15 = svld1(all_active, b_ptr + 15 * VL);

                    acc0 = svmla_f64_x(all_active, acc0, a, b0);
                    acc1 = svmla_f64_x(all_active, acc1, a, b1);
                    acc2 = svmla_f64_x(all_active, acc2, a, b2);
                    acc3 = svmla_f64_x(all_active, acc3, a, b3);
                    acc4 = svmla_f64_x(all_active, acc4, a, b4);
                    acc5 = svmla_f64_x(all_active, acc5, a, b5);
                    acc6 = svmla_f64_x(all_active, acc6, a, b6);
                    acc7 = svmla_f64_x(all_active, acc7, a, b7);
                    acc8 = svmla_f64_x(all_active, acc8, a, b8);
                    acc9 = svmla_f64_x(all_active, acc9, a, b9);
                    acc10 = svmla_f64_x(all_active, acc10, a, b10);
                    acc11 = svmla_f64_x(all_active, acc11, a, b11);
                    acc12 = svmla_f64_x(all_active, acc12, a, b12);
                    acc13 = svmla_f64_x(all_active, acc13, a, b13);
                    acc14 = svmla_f64_x(all_active, acc14, a, b14);
                    acc15 = svmla_f64_x(all_active, acc15, a, b15);
                }

                svst1(all_active, &C[i * ldc + j + 0 * VL], acc0);
                svst1(all_active, &C[i * ldc + j + 1 * VL], acc1);
                svst1(all_active, &C[i * ldc + j + 2 * VL], acc2);
                svst1(all_active, &C[i * ldc + j + 3 * VL], acc3);
                svst1(all_active, &C[i * ldc + j + 4 * VL], acc4);
                svst1(all_active, &C[i * ldc + j + 5 * VL], acc5);
                svst1(all_active, &C[i * ldc + j + 6 * VL], acc6);
                svst1(all_active, &C[i * ldc + j + 7 * VL], acc7);
                svst1(all_active, &C[i * ldc + j + 8 * VL], acc8);
                svst1(all_active, &C[i * ldc + j + 9 * VL], acc9);
                svst1(all_active, &C[i * ldc + j + 10 * VL], acc10);
                svst1(all_active, &C[i * ldc + j + 11 * VL], acc11);
                svst1(all_active, &C[i * ldc + j + 12 * VL], acc12);
                svst1(all_active, &C[i * ldc + j + 13 * VL], acc13);
                svst1(all_active, &C[i * ldc + j + 14 * VL], acc14);
                svst1(all_active, &C[i * ldc + j + 15 * VL], acc15);
            }
        }
    }
}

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
