## Kernel Design
### Theoretical Peak Calculation
From [link](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#maximize-instruction-throughput) we know that the 7.x compute capability GPU has 32-bits multiply accumulate throughput of 64 floating point operations per cycle. And since there are 64 SM on the GPU, operating at 1.62 GHz, the theoretical throughput of matrix multiply is 3.732 TFLOPS (assuming compute bound). Our fastgemm implementation tries to get close to this number.

### Kernel Parameters
Given a Matrix Multiply operation as follow:

And since there are maximum 256 registers available for compute per thread, we have: 256 > mn + nk + kn 
. Furthermore, since each processor is capable of producing 64 outputs, we have: mn > 64

With these constraints, we select m,n,k to be:
