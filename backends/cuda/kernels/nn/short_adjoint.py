"""FP32 short reduction for the right operand of a matrix product."""

SHORT_ADJOINT = """
__global__ void short_adjoint(@ARGS_DEF) {
    @PRECALC
    int col = blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= in0_shape1) return;
    float sum = 0.0f;
    for (int i = 0; i < in0_shape0; ++i)
        sum = __fmaf_rn(@in0(i,row), @in1(i,col), sum);
    @out(row,col) = sum;
}
dim3 grid((in0_shape1 + 127) / 128, in1_shape1);
short_adjoint<<<grid,128>>>(@ARGS);
"""
