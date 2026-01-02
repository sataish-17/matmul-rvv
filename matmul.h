#ifndef MATMUL_H_
#define MATMUL_H_
#include <stdio.h>
#include <stdlib.h>
#include <riscv_vector.h>

void matmul_scalar(int* a, int* b, int* c, int rows, int cols) {
    int var1 = 0, var2 = 0;

    for (int i = 0; i < rows; i++) {
        for(int j = 0; j < cols; j++) {
            for(int k = 0; k < rows; k++) {
                var1 = *(a + k + (cols*i));
                var2 = *(b + k + (cols*j)); 
                *(c + j + (i*cols)) += (var1*var2);
            }
        }
    }
                               
}

void matmul_vec_vmul_vadd_single_reduce_m1(int* a, int* b, int* c, size_t n) {
    size_t vl; // Vector Length (how many elements to process in this iteration)
    int i = 0, j = 0, k = 0;
    int LMUL = 1;
    int* inner_a;
    int* inner_b;
    
    while(i < n) {
        while(j < n) {
            inner_a = a;
            inner_b = b;
            vint32m1_t vc = __riscv_vmv_v_x_i32m1(0, vl); 
            while(k < (n/(8*LMUL))) {
                vl = __riscv_vsetvl_e32m1(n);

                vint32m1_t va = __riscv_vle32_v_i32m1(inner_a, vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1(inner_b, vl);
                
                vint32m1_t vtemp = __riscv_vmul_vv_i32m1(va, vb, vl);
                vc = __riscv_vadd_vv_i32m1(vc, vtemp, vl);
                inner_a = inner_a + 8*LMUL;
                inner_b = inner_b + 8*LMUL;
                k++;
                
            }
            k = 0;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vd = __riscv_vredsum_vs_i32m1_i32m1(vc, zero, vl);
            int result = __riscv_vmv_x_s_i32m1_i32(vd);
            *(c + j + (i*n)) = result;
            b = b + n;
            j++;
        }
        b = b - (j*n);
        j = 0;
        a = a + n;
        i++;        
    }
    
} 

void matmul_vec_vmul_vadd_single_reduce_m2(int* a, int* b, int* c, size_t n) {
    size_t vl; // Vector Length (how many elements to process in this iteration)
    int i = 0, j = 0, k = 0;
    int LMUL = 2;
    int* inner_a;
    int* inner_b;
    
    while(i < n) {
        while(j < n) {
            inner_a = a;
            inner_b = b;
            vint32m2_t vc = __riscv_vmv_v_x_i32m2(0, vl);
            while(k < (n/(8*LMUL))) {
                vl = __riscv_vsetvl_e32m2(n);

                vint32m2_t va = __riscv_vle32_v_i32m2(inner_a, vl);
                vint32m2_t vb = __riscv_vle32_v_i32m2(inner_b, vl);
                
                vint32m2_t vtemp = __riscv_vmul_vv_i32m2(va, vb, vl);
                vc = __riscv_vadd_vv_i32m2(vc, vtemp, vl);
                inner_a = inner_a + 8*LMUL; 
                inner_b = inner_b + 8*LMUL;
                k++;
                
            }
            k = 0;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vd = __riscv_vredsum_vs_i32m2_i32m1(vc, zero, vl);
            int result = __riscv_vmv_x_s_i32m1_i32(vd);
            *(c + j + (i*n)) = result;
            b = b + n;
            j++;
        }
        b = b - (j*n);
        j = 0;
        a = a + n;
        i++;        
    }
    
} 

void matmul_vec_vmul_vadd_single_reduce_m4(int* a, int* b, int* c, size_t n) {
    size_t vl; // Vector Length (how many elements to process in this iteration)
    int i = 0, j = 0, k = 0;
    int LMUL = 4;
    int* inner_a;
    int* inner_b;
    
    while(i < n) {
        while(j < n) {
            inner_a = a;
            inner_b = b;
            vint32m4_t vc = __riscv_vmv_v_x_i32m4(0, vl);
            while(k < (n/(8*LMUL))) {
                vl = __riscv_vsetvl_e32m4(n); 

                vint32m4_t va = __riscv_vle32_v_i32m4(inner_a, vl);
                vint32m4_t vb = __riscv_vle32_v_i32m4(inner_b, vl);
                
                vint32m4_t vtemp = __riscv_vmul_vv_i32m4(va, vb, vl);
                vc = __riscv_vadd_vv_i32m4(vc, vtemp, vl);
                inner_a = inner_a + 8*LMUL;
                inner_b = inner_b + 8*LMUL;
                k++;
                
            }
            k = 0;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vd = __riscv_vredsum_vs_i32m4_i32m1(vc, zero, vl);
            int result = __riscv_vmv_x_s_i32m1_i32(vd);
            *(c + j + (i*n)) = result;
            b = b + n;
            j++;
        }
        b = b - (j*n);
        j = 0;
        a = a + n;
        i++;        
    }
    
}

//__riscv_vmacc_vv_i32m1

void matmul_vec_vmacc_m1(int* a, int* b, int* c, size_t n) {
    size_t vl; // Vector Length (how many elements to process in this iteration)
    int i = 0, j = 0, k = 0;
    int LMUL = 1;
    int* inner_a;
    int* inner_b;
    
    while(i < n) {
        while(j < n) {
            inner_a = a;
            inner_b = b;
            vint32m1_t vc = __riscv_vmv_v_x_i32m1(0, vl); 
            while(k < (n/(8*LMUL))) {
                vl = __riscv_vsetvl_e32m1(n);

                vint32m1_t va = __riscv_vle32_v_i32m1(inner_a, vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1(inner_b, vl);   
                vc = __riscv_vmacc_vv_i32m1(vc, va, vb, vl);
                inner_a = inner_a + 8*LMUL;
                inner_b = inner_b + 8*LMUL;
                k++;
                
            }
            k = 0;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vd = __riscv_vredsum_vs_i32m1_i32m1(vc, zero, vl);
            int result = __riscv_vmv_x_s_i32m1_i32(vd);
            *(c + j + (i*n)) = result;
            b = b + n;
            j++;
        }
        b = b - (j*n);
        j = 0;
        a = a + n;
        i++;        
    }
    
} 

void matmul_vec_vmacc_m2(int* a, int* b, int* c, size_t n) {
    size_t vl; // Vector Length (how many elements to process in this iteration)
    int i = 0, j = 0, k = 0;
    int LMUL = 2;
    int* inner_a;
    int* inner_b;
    
    while(i < n) {
        while(j < n) {
            inner_a = a;
            inner_b = b;
            vint32m2_t vc = __riscv_vmv_v_x_i32m2(0, vl); 
            while(k < (n/(8*LMUL))) {
                vl = __riscv_vsetvl_e32m2(n);

                vint32m2_t va = __riscv_vle32_v_i32m2(inner_a, vl);
                vint32m2_t vb = __riscv_vle32_v_i32m2(inner_b, vl);   
                vc = __riscv_vmacc_vv_i32m2(vc, va, vb, vl);
                inner_a = inner_a + 8*LMUL; 
                inner_b = inner_b + 8*LMUL;
                k++;
                
            }
            k = 0;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vd = __riscv_vredsum_vs_i32m2_i32m1(vc, zero, vl);
            int result = __riscv_vmv_x_s_i32m1_i32(vd);
            *(c + j + (i*n)) = result;
            b = b + n;
            j++;
        }
        b = b - (j*n);
        j = 0;
        a = a + n;
        i++;        
    }
    
}

void matmul_vec_vmacc_m4(int* a, int* b, int* c, size_t n) {
    size_t vl; // Vector Length (how many elements to process in this iteration)
    int i = 0, j = 0, k = 0;
    int LMUL = 4;
    int* inner_a;
    int* inner_b;
    
    while(i < n) {
        while(j < n) {
            inner_a = a;
            inner_b = b;
            vint32m4_t vc = __riscv_vmv_v_x_i32m4(0, vl); 
            while(k < (n/(8*LMUL))) {
                vl = __riscv_vsetvl_e32m4(n);

                vint32m4_t va = __riscv_vle32_v_i32m4(inner_a, vl);
                vint32m4_t vb = __riscv_vle32_v_i32m4(inner_b, vl);   
                vc = __riscv_vmacc_vv_i32m4(vc, va, vb, vl);
                inner_a = inner_a + 8*LMUL;
                inner_b = inner_b + 8*LMUL;
                k++;
                
            }
            k = 0;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vd = __riscv_vredsum_vs_i32m4_i32m1(vc, zero, vl);
            int result = __riscv_vmv_x_s_i32m1_i32(vd);
            *(c + j + (i*n)) = result;
            b = b + n;
            j++;
        }
        b = b - (j*n);
        j = 0;
        a = a + n;
        i++;        
    }
    
}

/*
A: (M x K)
| 1 | 2 | 3 | 4 |
| 5 | 6 | 7 | 8 |
| 9 | 10 | 11 | 12 |
| 13 | 14 | 15 | 16 |

B: (N x K)
| 1 | 2 | 3 | 4 |
| 5 | 6 | 7 | 8 |
| 9 | 10 | 11 | 12 |
| 13 | 14 | 15 | 16 |


M0 = 2, N0 = 2, K0 = 1

i = 0, j = 0, k = 0
while (i < M)
    a = &A[i * K] 
    j = 0
    while (j < N)
        b = &B[j * K]
        vd1 = 0
        vd2 = 0
        k = 0
        while (k < K)
            a1 = a[i + k]
            a2 = a[i + k + K] 
            vb = b[j + k, K]  
            vd1 += a1 x vb
            vd2 += a2 x vb
            k++
        store vd1 in C[i * N + j]
            store vd2 in C[i * N + j + N]
        j += N0
    i += M0 
*/ 

void matmul_vec_vmacc_op_m4(int* a, int* b, int* c, size_t n) {
    int M = n, N = n, K = n;
    int M0 = 4, N0 = 32, K0 = 1; 
    int i = 0, j = 0, k = 0;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int* inner_a;
    int* inner_b;
    
    while(i < M) {
        inner_a = a + i*K; 
        j = 0;
        while(j < N) {
            inner_b = b + j*k;
            vint32m4_t vd0 = __riscv_vmv_v_x_i32m4(0, N0);
            vint32m4_t vd1 = __riscv_vmv_v_x_i32m4(0, N0); 
            vint32m4_t vd2 = __riscv_vmv_v_x_i32m4(0, N0);
            vint32m4_t vd3 = __riscv_vmv_v_x_i32m4(0, N0); 
            k = 0;
            while (k < K) {
                a0 = *(inner_a + k);
                a1 = *(inner_a + k + K);
                a2 = *(inner_a + k + 2*K);
                a3 = *(inner_a + k + 3*K);

                vint32m4_t vb = __riscv_vlse32_v_i32m4((inner_b + k), K*4, N0);

                vd0 = __riscv_vmacc_vx_i32m4(vd0, a0, vb, N0);
                vd1 = __riscv_vmacc_vx_i32m4(vd1, a1, vb, N0);
                vd2 = __riscv_vmacc_vx_i32m4(vd2, a2, vb, N0);
                vd3 = __riscv_vmacc_vx_i32m4(vd3, a3, vb, N0);

                k++;
            }
            __riscv_vse32_v_i32m4((c + i*N + j), vd0, N0);
            __riscv_vse32_v_i32m4((c + i*N + j + N), vd1, N0);
            __riscv_vse32_v_i32m4((c + i*N + j + 2*N), vd2, N0);
            __riscv_vse32_v_i32m4((c + i*N + j + 3*N), vd3, N0);

            j += N0;
        }
        i += M0;
    }
}

void matmul_vec_vmacc_op_m4_pack(int* a, int* b, int* c, size_t n) {
    int M = n, N = n, K = n;
    int M0 = 4, N0 = 32, K0 = 1;
    int i = 0, j = 0, k = 0;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int* inner_a;
    int* inner_b;

    while(i < M) {
        inner_a = a + i*K;
        j = 0;
        while(j < N) {
            inner_b = b + j*k;
            vint32m4_t vd0 = __riscv_vmv_v_x_i32m4(0, N0);
            vint32m4_t vd1 = __riscv_vmv_v_x_i32m4(0, N0);
            vint32m4_t vd2 = __riscv_vmv_v_x_i32m4(0, N0);
            vint32m4_t vd3 = __riscv_vmv_v_x_i32m4(0, N0);
            k = 0;
            while (k < K) {
                a0 = *(inner_a + k);
                a1 = *(inner_a + k + K);
                a2 = *(inner_a + k + 2*K);
                a3 = *(inner_a + k + 3*K);

                vint32m4_t vb = __riscv_vle32_v_i32m4((inner_b + k), N0);

                vd0 = __riscv_vmacc_vx_i32m4(vd0, a0, vb, N0);
                vd1 = __riscv_vmacc_vx_i32m4(vd1, a1, vb, N0);
                vd2 = __riscv_vmacc_vx_i32m4(vd2, a2, vb, N0);
                vd3 = __riscv_vmacc_vx_i32m4(vd3, a3, vb, N0);

                k++;
            }
            __riscv_vse32_v_i32m4((c + i*N + j), vd0, N0);
            __riscv_vse32_v_i32m4((c + i*N + j + N), vd1, N0);
            __riscv_vse32_v_i32m4((c + i*N + j + 2*N), vd2, N0);
            __riscv_vse32_v_i32m4((c + i*N + j + 3*N), vd3, N0);

            j += N0;
        }
        i += M0;
    }
}
#endif  // MATMUL_H_
