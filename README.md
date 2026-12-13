# VA v1

This standalone CUDA training tree targets PyTorch 2.9.1, torchvision and Triton 3.5.1 on Linux. Run from the repository root in the existing CUDA environment. Set CUDA_VISIBLE_DEVICES and the shared cache directories before starting. The native libraries need to be built once on the remote host.

```bash
source h200/va_v1/env.sh
df -h .
python -m va_v10_build --output-dir build/v103 --architectures 86,89,90,90a
mkdir -p run
python -u -m va_v1.train --help
python -u -m va_v1.train --model VA-Nano --dataset in100 --synthetic --preflight --steps 20 --batch-size 32 --micro-batch-size 8 --output-dir run/check --hook-module va_v1.hook_test
```

For real data supply matching ImageFolder train and val directories via --data-root. The global batch must be divisible by microbatch times world size. Use a separate output directory for each topology. Resume only from trusted files. The latest and best checkpoints are trainable RAW states. The final clean fold is for evaluation in memory. Health metrics sample 4,096 clean training images and probe S4.2 on the first four rank-local examples.

The launcher can import an optional Python module via VA_HOOK_MODULE or --hook-module. Only rank zero invokes should_stop(), on_checkpoint_saved(path, kind, epoch) and on_epoch_end(metrics). The hook must not modify model state or RNG. Stop checks return a Boolean and a reason string.

The graph replays into persistent gradient buffers. DDP captures under no_sync and the optimizer boundary averages the accumulated gradients and running moments together. Decay is per optimizer update. Live normalization still uses local microbatch moments. Full-batch parameter parity is not guaranteed.
