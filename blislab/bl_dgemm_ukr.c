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
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    my_dgemm_ukr_4reg( K, M, N, A, B, C, ldc, data); 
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
                   float64_t *A,
                   float64_t *B,
                   float64_t *C,
                   unsigned long long ldc, 
                   aux_t* data ) 
{
    const svbool_t all_active = svptrue_b64(); // 全激活掩码

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; j += 2 * svcntd()) {
            
            svbool_t predj1 = svwhilelt_b64((__uint64_t)(j + svcntd()), (__uint64_t)N); 
            svbool_t predj =  svptest_first(all_active, predj1)
                                ? all_active : svwhilelt_b64((__uint64_t)j, (__uint64_t)N);
            svfloat64_t acc1 = svld1(predj1, &C[i * ldc + j + svcntd()]);
            svfloat64_t acc0 = svld1(predj, &C[i * ldc + j]);

            for (int k = 0; k < K; ++k) {
                const svfloat64_t a = svdup_f64(A[k * M + i]);
                
                const svfloat64_t b0 = svld1(predj, &B[k * N + j]);
                const svfloat64_t b1 = svld1(predj1, &B[k * N + j + svcntd()]);

                acc0 = svmla_x(predj, acc0, a, b0);
                acc1 = svmla_x(predj1, acc1, a, b1);
            }
            
            svst1(predj, &C[i * ldc + j], acc0);
            svst1(predj1, &C[i * ldc + j + svcntd()], acc1);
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
    const svbool_t all_active = svptrue_b64(); // 全激活掩码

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