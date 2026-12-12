"""Matched graph replay with explicit compiler-policy trials."""
import os
import torch
policy=os.environ.get('VA_FULLSTACK_POLICY','autotune')
if policy=='norms':os.environ['ALPHABET_COMPILER_FEATURES']='inductor_norms'
import suite
from va_v10_verify import replay
if policy=='autotune':
    original=suite.Even42TrainingCudaGraph
    suite.Even42TrainingCudaGraph=lambda *a,**kw:original(*a,**kw,max_autotune=True)
if policy=='aggressive':
    torch._inductor.config.aggressive_fusion=True
    torch._inductor.config.epilogue_fusion=True
    torch._inductor.config.triton.tiling_prevents_pointwise_fusion=False
    torch._inductor.config.triton.tiling_prevents_reduction_fusion=False
replay(os.environ.get('VA_BENCH_VARIANT','VA-V10-Trig-ResInit'),int(os.environ.get('VA_PROFILE_REPEATS','1')))
