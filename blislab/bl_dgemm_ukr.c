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
    // int l, j, i;
    // for (l = 0; l < k; l++) {
    //     for (i = 0; i < m; i++) {
    //         for (j = 0; j < n; j++) {
    //             c[i * ldc + j] += a[l * m + i] * b[l * n + j];
    //         }
    //     }
    // }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j += min(svcnth(), N)) {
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