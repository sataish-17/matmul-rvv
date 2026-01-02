#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#define FLUSH_SIZE (10 * 1024 * 1024)
#define DIM 4096
#include "matmul.h" 
#include <riscv_vector.h>

void flush_cache_by_eviction(volatile uint8_t *buf, size_t size) {
    const size_t cache_line = 64;   // assume 64B cache line (safe default)

    for (size_t i = 0; i < size; i += cache_line) {
        buf[i] += 1;   // touch each cache line
    }

    // Prevent compiler from reordering
    asm volatile("" ::: "memory");
}

//(No_of_column_totxRow_Num) + Col_Num + baseptr 
void print_mat_to_file(const char *filename, int *a, int rows, int cols) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        perror("fopen");
        return;
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            fprintf(f, "|%d|", a[j + i * cols]);
        }
        fprintf(f, "\n");   // new line per row
    }

    fclose(f);
}

int main (int argc, char** argv) {
    printf("Benchmarking for DIM: %d\n", atoi(argv[1]));
    uint8_t *flush_buf = malloc(FLUSH_SIZE);
    int rows = atoi(argv[1]), cols = atoi(argv[1]);
    const size_t N = atoi(argv[1]);


    int *mat_A = (int *)malloc(rows * cols * sizeof(int));
    int *mat_B = (int *)malloc(rows * cols * sizeof(int));
    int *mat_C = (int *)malloc(rows * cols * sizeof(int));
    int *mat_D = (int *)malloc(rows * cols * sizeof(int));

    for (int j = 0; j < rows; j++)  {
        for (int i = 0; i < cols; i++) {
            *(mat_A + i + (cols*j)) = 1;
        }
    }

    for (int j = 0; j < rows; j++)  {
        for (int i = 0; i < cols; i++) {
            *(mat_B + i + (cols*j)) = 1;
        }
    }
    
    for (int j = 0; j < rows; j++)  {
        for (int i = 0; i < cols; i++) {
            *(mat_C + i + (cols*j)) = 0;
        }
    }

    for (int j = 0; j < rows; j++)  {
        for (int i = 0; i < cols; i++) {
            *(mat_D + i + (cols*j)) = 0;
        }
    }
    
    struct timespec start, end;   
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmul_vadd_single_reduce_m1(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    double matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul vector implementation with LMUL equal to 1 [Separate vadd and vmul]: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmul_vadd_single_reduce_m2(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul vector implementation with LMUL equal to 2 [Separate vadd and vmul]: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmul_vadd_single_reduce_m4(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul vector implementation with LMUL equal to 4 [Separate vadd and vmul]: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmacc_m1(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul vector implementation with LMUL equal to 1 [vmacc]: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmacc_m2(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul vector implementation with LMUL equal to 2 [vmacc]: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmacc_m4(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul vector implementation with LMUL equal to 4 [vmacc]: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmacc_op_m4(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for outer product approach matmul vector implementation with LMUL equal to 4: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_vec_vmacc_op_m4_pack(mat_A, mat_B, mat_D, N);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for outer product approach matmul vector implementation with LMUL equal to 4 and data packed contigously: %f seconds\n", matmul_time);
    clock_gettime(CLOCK_MONOTONIC, &start);
    matmul_scalar(mat_A, mat_B, mat_C, rows, cols);
    clock_gettime(CLOCK_MONOTONIC, &end);
    flush_cache_by_eviction(flush_buf, FLUSH_SIZE);
    matmul_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Time for matmul scalar implementation: %f seconds\n", matmul_time);
    print_mat_to_file("result.txt", mat_D, rows, cols);
    return 0;
}
