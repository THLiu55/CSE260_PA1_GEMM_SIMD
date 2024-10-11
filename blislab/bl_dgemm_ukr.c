#include "bl_config.h"
#include "bl_dgemm_kernel.h"
#include "bl_dgemm.h"

#include <arm_sve.h>

#include<assert.h>
#include<stdio.h>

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
    // int l, j, i;
    // for (l = 0; l < k; l++) {
    //     for (i = 0; i < m; i++) {
    //         for (j = 0; j < n; j++) {
    //             c[i * ldc + j] += a[l * m + i] * b[l * n + j];
    //         }
    //     }
    // }
    my_dgemm_ukr_sve( K, M, N, A, B, C, ldc, data); 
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