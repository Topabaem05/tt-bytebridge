"""Recognize one explicitly bounded CUDA C idiom. No CUDA compilation or execution."""

import re

from .program import require

ADD = b'extern "C" __global__ void add(const float*x,const float*y,float*z,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)z[i]=x[i]+y[i];}'
TOKEN = re.compile(rb'[A-Za-z_][A-Za-z0-9_]*|"C"|[^ \t\n\r]')


def compile_cuda(source):
    """Return one byte for a contiguous x[i] op y[i] kernel in the documented form."""
    if isinstance(source, str):
        source = source.encode("ascii")
    require(
        isinstance(source, bytes) and 0 < len(source) <= 4096 and source.isascii(),
        "Bounded ASCII required",
    )
    tokens = TOKEN.findall(source)
    for op in (b"+", b"-", b"*"):
        if tokens == TOKEN.findall(ADD.replace(b"+y", op + b"y")):
            return op
    raise ValueError("Expected the add.cu kernel with +, - or * and identical identifiers")
