"""Compare old and selected grouped adjoint machine code with identical B2048 inputs."""
from pathlib import Path
import json
import statistics
import subprocess
import sys


def run_isolated(root):
    output = root / "surgical-probe.json"
    subprocess.run([sys.executable, __file__, str(output)], check=True, timeout=125)
    return json.loads(output.read_text())


def measure(output):
    import torch
    from alphabet import softball_lindblad_unified_flash as u
    from alphabet.tiled_swiglu_rmsnorm import _swiglu_vec2d_kernel as activation
    import triton

    def timing(fn):
        for _ in range(3):
            fn()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
        events[0].record()
        for event in events[1:]:
            fn()
            event.record()
        events[-1].synchronize()
        samples = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        return {"median_ms": statistics.median(samples), "samples_ms": samples}

    torch.manual_seed(501)
    side = 14
    x = torch.randn((2048, side, side, 128), device="cuda", dtype=torch.bfloat16) * .12
    axes = [torch.randn((32, 9, 2), device="cuda") * .12 for _ in range(2)]
    dy = torch.randn_like(u.flash_grouped_readout(x, *axes, False, True))
    original = u._module
    tiles = {}
    outputs = []
    for narrow in (False, True):
        def launch(use_narrow=narrow, drive=x, poles=axes, upstream=dy):
            u._module = lambda *args: original(*args[:-2], use_narrow, True)
            return u._grouped_backward(drive, *poles, upstream, False, True)
        try:
            outputs.append(launch())
            tiles["selected" if narrow else "old"] = timing(launch)
        finally:
            u._module = original
    tiles["max_abs"] = [float((a.float()-b.float()).abs().max()) for a,b in zip(*outputs)]
    del launch, x, axes, dy, outputs
    tests = {}
    for h, side in ((296,56),(332,28),(370,14),(592,7)):
        rows = 2048 * side * side
        pad = (-2*h) % 8
        x = torch.randn((rows,2*h+pad),device="cuda",dtype=torch.bfloat16)
        g = torch.randn((rows,h),device="cuda",dtype=torch.bfloat16)
        wide = x.numel() >= 2**31
        outs = []
        vals = {}
        for tile in (8,4):
            y = torch.empty_like(x)
            def call(joint=x, gradient=g, result=y):
                return activation[(triton.cdiv(rows,tile),triton.cdiv(h,512))](
                    joint,gradient,result,rows,h,tile,512,True,wide,wide and not pad,pad,
                    num_warps=4,enable_fp_fusion=False)
            vals[str(tile)] = timing(call)
            outs.append(y)
        vals["bf16_exact"] = torch.equal(*outs)
        tests[str(h)] = vals
        del call,x,g,y,outs
    output.write_text(json.dumps({"tile":tiles,"activation":tests}))


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
