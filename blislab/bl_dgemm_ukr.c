#include "bl_config.h"
#include "bl_dgemm_kernel.h"
#include "bl_dgemm.h"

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

// static void my_dgemm_ukr_sve( int    k,
//                    int    m,
//                    int    n,
//                    double *a,
//                    double *b,
//                    double *c,
//                    unsigned long long ldc, 
//                    aux_t* data ) 
// {   
//     int l, j, i;
//     for ()
// }

void my_dgemm_ukr( int    K,
                   int    M,
                   int    N,
                   const double * restrict A,
                   const double * restrict B,
                   const double * restrict C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    my_dgemm_ukr_2reg_bf( K, M, N, A, B, C, ldc, data); 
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


void my_dgemm_ukr_2reg( int    K,
                   int    M,
                   int    N,
                   const double * restrict A,
                   const double * restrict B,
                   const double * restrict C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    // all active to show initialize a pred
    const svbool_t all_active = svptrue_b64(); 

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 2 * svcntd()) {
            
            svbool_t predj1 = svwhilelt_b64((__uint64_t)(j + svcntd()), (__uint64_t)N); 
            svbool_t predj0 =  svptest_first(all_active, predj1)
                                ? all_active : svwhilelt_b64((__uint64_t)j, (__uint64_t)N);
            svfloat64_t acc1 = svld1(predj1, &C[i * ldc + j + svcntd()]);
            svfloat64_t acc0 = svld1(predj0, &C[i * ldc + j]);

            for (int k = 0; k < K; ++k) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                
                const svfloat64_t b0 = svld1(predj0, &B[k * N + j]);
                
                const svfloat64_t b1 = svld1(predj1, &B[k * N + j + svcntd()]);

                acc0 = svmla_x(predj0, acc0, a, b0);
                acc1 = svmla_x(predj1, acc1, a, b1);
            }
            
            svst1(predj0, &C[i * ldc + j], acc0);
            svst1(predj1, &C[i * ldc + j + svcntd()], acc1);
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

    // For usfh_12
    svuint64_t ones = svdup_u64_z(usfh_12, 1);  // Active lanes have value 1
    svst1_u64(svptrue_b64(), arr, ones);
    printf("usfh_12 predicate per lane:\n");
    for (uint64_t i = 0; i < lanes; i++) {
        printf(" %llu ", arr[i]);
    }
    printf("\n");

    // For usfh_23
    ones = svdup_u64_z(usfh_23, 1);  // Active lanes have value 1
    svst1_u64(svptrue_b64(), arr, ones);
    printf("usfh_23 predicate per lane:\n");
    for (uint64_t i = 0; i < lanes; i++) {
        printf(" %llu ", arr[i]);
    }
    printf("\n");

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

                const svfloat64_t a = svld1(predj, &A[k * M + j]); 
                svfloat64_t b = svld1(predj, &B[k * N + j]); 

                printf("original\n");
                double *a_ptr = (double*)&a;
                double *b_ptr = (double*)&b;
                printf("a: %f %f %f %f\n", a_ptr[0], a_ptr[1], a_ptr[2], a_ptr[3]);
                printf("b: %f %f %f %f\n", b_ptr[0], b_ptr[1], b_ptr[2], b_ptr[3]);

                acc00_11_22_33 = svmla_f64_m(predj, acc00_11_22_33, a, b);

                // b << 64 * 2, form {0 1 2 3} to {2 3 0 1}
                b = svtbl(b, shf_0x1);

                printf("after shuffle_1\n");
                b_ptr = (double*)&b;
                printf("b: %f %f %f %f\n", b_ptr[0], b_ptr[1], b_ptr[2], b_ptr[3]);

                acc20_31_02_13 = svmla_f64_m(predj, acc20_31_02_13, a, b);

                // shuffle b, form {2 3 1 0} to {3 2 1 0}
                b = svtbl(b, shf_0x5);

                printf("after shuffle_2\n");
                b_ptr = (double*)&b;
                printf("b: %f %f %f %f\n", b_ptr[0], b_ptr[1], b_ptr[2], b_ptr[3]);

                acc30_21_12_03 = svmla_f64_m(predj, acc30_21_12_03, a, b);

                // b << 64 * 2, from {3 2 1 0} to {2 1 4 3}
                b = svtbl(b, shf_0x1);

                printf("after shuffle_3\n");
                b_ptr = (double*)&b;
                printf("b: %f %f %f %f\n", b_ptr[0], b_ptr[1], b_ptr[2], b_ptr[3]);

                acc10_01_32_23 = svmla_f64_m(predj, acc10_01_32_23, a, b);

                // print out the value of acc00_11_22_33
                double *acc00_11_22_33_ptr = (double*)&acc00_11_22_33;
                double *acc10_01_32_23_ptr = (double*)&acc10_01_32_23;
                double *acc20_31_02_13_ptr = (double*)&acc20_31_02_13;
                double *acc30_21_12_03_ptr = (double*)&acc30_21_12_03;

                printf("acc00_11_22_33: %f %f %f %f\n", acc00_11_22_33_ptr[0], acc00_11_22_33_ptr[1], acc00_11_22_33_ptr[2], acc00_11_22_33_ptr[3]);
                printf("acc20_31_02_13: %f %f %f %f\n", acc20_31_02_13_ptr[0], acc20_31_02_13_ptr[1], acc20_31_02_13_ptr[2], acc20_31_02_13_ptr[3]);
                printf("acc30_21_12_03: %f %f %f %f\n", acc30_21_12_03_ptr[0], acc30_21_12_03_ptr[1], acc30_21_12_03_ptr[2], acc30_21_12_03_ptr[3]);
                printf("acc10_01_32_23: %f %f %f %f\n", acc10_01_32_23_ptr[0], acc10_01_32_23_ptr[1], acc10_01_32_23_ptr[2], acc10_01_32_23_ptr[3]);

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
acc2 = svadd_f64_m(predj, acc2, acc20_31_02_13);
acc3 = svadd_f64_m(predj, acc3, acc10_01_32_23);
    

                double * acc0_p = (double*)&acc0;
                double * acc1_p = (double*)&acc1;
                double * acc2_p = (double*)&acc2;
                double * acc3_p = (double*)&acc3;

                printf("acc0: %f %f %f %f\n", acc0_p[0], acc0_p[1], acc0_p[2], acc0_p[3]);
                printf("acc1: %f %f %f %f\n", acc1_p[0], acc1_p[1], acc1_p[2], acc1_p[3]);
                printf("acc2: %f %f %f %f\n", acc2_p[0], acc2_p[1], acc2_p[2], acc2_p[3]);
                printf("acc3: %f %f %f %f\n", acc3_p[0], acc3_p[1], acc3_p[2], acc3_p[3]);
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

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 4 * svcntd()) {

            svbool_t predj3 = svwhilelt_b64((__uint64_t)(j + 3 *svcntd()), (__uint64_t)N); 
            svbool_t predj2 =  svptest_first(all_active, predj3)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 2 * svcntd()), (__uint64_t)N);
            svbool_t predj1 = svptest_first(all_active, predj2)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 1 * svcntd()), (__uint64_t)N); 
            svbool_t predj =  svptest_first(all_active, predj1)
                                ? all_active : svwhilelt_b64((__uint64_t)j, (__uint64_t)N);
            
            svfloat64_t acc3 = svld1(predj3, &C[i * ldc + j + 3 * svcntd()]);
            svfloat64_t acc2 = svld1(predj2, &C[i * ldc + j + 2 * svcntd()]);
            svfloat64_t acc1 = svld1(predj1, &C[i * ldc + j + svcntd()]);
            svfloat64_t acc0 = svld1(predj, &C[i * ldc + j]);

            for (int k = 0; k < K; ++k) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                
                const svfloat64_t b0 = svld1(predj, &B[k * N + j]);
                const svfloat64_t b1 = svld1(predj1, &B[k * N + j + svcntd()]);
                const svfloat64_t b2 = svld1(predj1, &B[k * N + j + 2 * svcntd()]);
                const svfloat64_t b3 = svld1(predj1, &B[k * N + j + 3 * svcntd()]);

                acc0 = svmla_x(predj, acc0, a, b0);
                acc1 = svmla_x(predj1, acc1, a, b1);
                acc2 = svmla_x(predj2, acc2, a, b2);
                acc3 = svmla_x(predj3, acc3, a, b3);
            }

            svst1(predj, &C[i * ldc + j], acc0);
            svst1(predj1, &C[i * ldc + j + svcntd()], acc1);
            svst1(predj2, &C[i * ldc + j + 2 * svcntd()], acc2);
            svst1(predj3, &C[i * ldc + j + 3 * svcntd()], acc3);
        }
    }
}


#define INIT_ACC(offset) svfloat64_t acc##offset = svld1(predj##offset, &C[i * ldc + j + offset * svcntd()]);

#define FETCH_B(offset) const svfloat64_t b##offset = svld1(predj##offset, &B[k * N + j + offset * svcntd()]); 
#define CAL_B(offset)   acc##offset = svmla_x(predj##offset, acc##offset, a, b##offset);

#define SAVE_C(offset) svst1(predj##offset, &C[i * ldc + j + offset * svcntd()], acc##offset);

void my_dgemm_ukr_8reg( int    K,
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
        for (int j = 0; j < N; j += 8 * svcntd()) {

            svbool_t predj7 = svwhilelt_b64((__uint64_t)(j + 7 *svcntd()), (__uint64_t)N); 
            svbool_t predj6 = svptest_first(all_active, predj7)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 6 * svcntd()), (__uint64_t)N);
            svbool_t predj5 = svptest_first(all_active, predj6)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 5 * svcntd()), (__uint64_t)N); 
            svbool_t predj4 = svptest_first(all_active, predj5)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 4 * svcntd()), (__uint64_t)N);
            svbool_t predj3 = svptest_first(all_active, predj4)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 3 * svcntd()), (__uint64_t)N);
            svbool_t predj2 = svptest_first(all_active, predj3)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 2 * svcntd()), (__uint64_t)N);
            svbool_t predj1 = svptest_first(all_active, predj2)
                                ? all_active : svwhilelt_b64((__uint64_t)(j + 1 * svcntd()), (__uint64_t)N); 
            svbool_t predj0 = svptest_first(all_active, predj1)
                                ? all_active : svwhilelt_b64((__uint64_t)j, (__uint64_t)N);

            INIT_ACC(7); INIT_ACC(6); INIT_ACC(5); INIT_ACC(4);
            INIT_ACC(3); INIT_ACC(2); INIT_ACC(1); INIT_ACC(0);


            for (int k = 0; k < K; ++k) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                FETCH_B(0); FETCH_B(1); FETCH_B(2); FETCH_B(3);
                FETCH_B(4); FETCH_B(5); FETCH_B(6); FETCH_B(7);
                
                CAL_B(0); CAL_B(1); CAL_B(2); CAL_B(3);
                CAL_B(4); CAL_B(5); CAL_B(6); CAL_B(7);

            }
            SAVE_C(0); SAVE_C(1); SAVE_C(2); SAVE_C(3);  
            SAVE_C(4); SAVE_C(5); SAVE_C(6); SAVE_C(7);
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