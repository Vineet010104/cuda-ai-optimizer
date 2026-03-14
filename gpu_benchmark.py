import numpy as np
from numba import cuda
import time

@cuda.jit
def vector_add(a, b, c):
    i = cuda.grid(1)
    if i < a.size:
        c[i] = a[i] + b[i]

def run_gpu_test():

    n = 1000000

    a = np.random.rand(n)
    b = np.random.rand(n)

    c = np.zeros(n)

    start = time.time()

    threads_per_block = 256
    blocks = (n + threads_per_block - 1) // threads_per_block

    vector_add[blocks, threads_per_block](a, b, c)

    cuda.synchronize()

    gpu_time = time.time() - start

    return gpu_time
