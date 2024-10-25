#ifndef BL_DGEMM_UKR_4X_H
#define BL_DGEMM_UKR_4X_H

#include "bl_config.h"

#include "bl_dgemm_kernel.h"
#include "bl_dgemm.h"

#include <arm_sve.h>

void my_dgemm_ukr_2reg_4x4( const int    K,
                             const int    M,
                             const int    N,
                             const double * restrict A,
                             const double * restrict B,
                             double * restrict C,
                             const unsigned long long ldc, 
                             aux_t* data );

void my_dgemm_ukr_2reg_4x8( const int    K,
                             const int    M,
                             const int    N,
                             const double * restrict A,
                             const double * restrict B,
                             double * restrict C,
                             const unsigned long long ldc, 
                             aux_t* data );

void my_dgemm_ukr_2reg_4x12( const int    K,
                             const int    M,
                             const int    N,
                             const double * restrict A,
                             const double * restrict B,
                             double * restrict C,
                             const unsigned long long ldc, 
                             aux_t* data );
void my_dgemm_ukr_2reg_hybrid( const int    K,
                             const int    M,
                             const int    N,
                             const double * restrict A,
                             const double * restrict B,
                             double * restrict C,
                             const unsigned long long ldc, 
                             aux_t* data );

void my_dgemm_ukr_2reg_4x16( const int    K,
                                const int    M,
                                const int    N,
                                const double * restrict A,
                                const double * restrict B,
                                double * restrict C,
                                const unsigned long long ldc, 
                                aux_t* data );

#endif