"""Compile both Quadrature Coupling libraries and audit every CUDA entry."""

import fcntl, hashlib, tempfile
import argparse, csv, json, re, subprocess, os, shutil
from pathlib import Path


def resource_rows(log, module):
    text = Path(log).read_text()
    rows = []
    pattern = r"Compiling entry function '([^']+)' for '(sm_[0-9]+a?)'"
    matches = list(re.finditer(pattern, text))
    for index, match in enumerate(matches):
        body = text[
            match.end() : matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        ]
        name, arch = match.groups()
        own = body.split("Function properties for " + name, 1)[-1].split(
            "ptxas info    : Function properties for ", 1
        )[0]
        reg = re.search(r"Used ([0-9]+) registers", own)
        if reg is None:
            raise RuntimeError(f"Missing register count: {name}")

        def maximum(pattern):
            return max((int(v) for v in re.findall(pattern, own)), default=0)

        rows.append(
            dict(
                module=module,
                architecture=arch,
                entry=name,
                registers=int(reg.group(1)),
                shared_bytes=maximum(r"([0-9]+) bytes smem"),
                stack_bytes=maximum(r"([0-9]+) bytes stack frame"),
                spill_store_bytes=maximum(r"([0-9]+) bytes spill stores"),
                spill_load_bytes=maximum(r"([0-9]+) bytes spill loads"),
            )
        )
    if not rows:
        raise RuntimeError(f"No entries parsed: {log}")
    return rows


def nvcc_path():
    return os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def targets(nvcc, requested=None):
    # Some toolkits omit accelerated variants from --list-gpu-code.
    # Probe both forms, so a newer toolkit can add targets without a table.
    if requested:
        candidates = [a.strip().removeprefix("sm_") for a in requested.split(",")]
    else:
        codes = subprocess.check_output([nvcc, "--list-gpu-code"], text=True)
        candidates = [
            n + suffix
            for n in sorted(set(re.findall(r"sm_([0-9]+)", codes)), key=int)
            if int(n) >= 86
            for suffix in ("", "a")
        ]
    result = []
    for arch in candidates:
        if not re.fullmatch(r"[0-9]+a?", arch):
            raise ValueError(f"Invalid architecture {arch}")
        probe = subprocess.run(
            [
                nvcc,
                "--dryrun",
                "-arch=sm_" + arch,
                "-x",
                "cu",
                "-c",
                os.devnull,
                "-o",
                os.devnull,
            ],
            capture_output=True,
        )
        if not probe.returncode:
            result.append(arch)
        elif requested:
            raise ValueError(probe.stderr.decode())
    if not result:
        raise RuntimeError("No supported CUDA targets")
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nvcc", default=nvcc_path())
    parser.add_argument("--architectures", default=None)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    archs = targets(args.nvcc, args.architectures)
    sources = [
        Path(__file__),
        *source.glob("*.cu"),
        *source.glob("*.cuh"),
        source.parent / "va_v1" / "build_input.py",
        source.parent / "va_v1" / "imagenet_uint8_bicubic.cpp",
    ]
    key = dict(
        architectures=archs,
        sources={p.name: digest(p) for p in sources},
        nvcc=subprocess.check_output([args.nvcc, "--version"], text=True),
        cxx=subprocess.check_output([os.getenv("CXX", "c++"), "--version"], text=True),
        cpu=next(
            (
                v
                for v in Path("/proc/cpuinfo").read_text().splitlines()
                if v.startswith(("flags", "Features"))
            ),
            "",
        ),
    )
    manifest = dest / "build_manifest.json"
    files = [
        "va_v10_serial.so",
        "va_v10_quadrature.so",
        "imagenet_uint8_bicubic.so",
        "compiler_resources.csv",
    ]
    with (dest / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            saved = json.loads(manifest.read_text())
            if (
                saved["key"] == key
                and saved["spills"] == 0
                and all(
                    (dest / f).stat().st_size and saved["hashes"][f] == digest(dest / f)
                    for f in files
                )
            ):
                print("Verified native cache", archs, flush=True)
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            args.output_dir = Path(scratch)
            compile_all(args, source, archs)
            receipt = args.output_dir / manifest.name
            receipt.write_text(
                json.dumps(
                    dict(
                        key=key,
                        spills=0,
                        hashes={f: digest(args.output_dir / f) for f in files},
                    ),
                    indent=2,
                )
            )
            for f in args.output_dir.iterdir():
                if f != receipt:
                    os.replace(f, dest / f.name)
            os.replace(receipt, manifest)


def compile_all(args, source, archs):
    rows = []
    from va_v1.build_input import build_input

    build_input(args.output_dir)
    for module in ("va_v10_quadrature", "va_v10_serial"):
        log = args.output_dir / (module + ".ptxas.log")
        command = [
            args.nvcc,
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-shared",
            "-Xcompiler=-fPIC",
            "-Xptxas=-v",
        ]
        for arch in archs:
            command += ["-gencode", f"arch=compute_{arch},code=sm_{arch}"]
        command += [
            str(source / (module + ".cu")),
            "-o",
            str(args.output_dir / (module + ".so")),
        ]
        with log.open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        rows += resource_rows(log, module)
    path = args.output_dir / "compiler_resources.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    spills = [
        row for row in rows if row["spill_store_bytes"] or row["spill_load_bytes"]
    ]
    print(
        json.dumps(
            dict(
                entries=len(rows),
                architectures=sorted({row["architecture"] for row in rows}),
                spilling_entries=len(spills),
                csv=str(path),
            )
        ),
        flush=True,
    )
    for module in ("va_v10_quadrature", "va_v10_serial"):
        if {row["architecture"] for row in rows if row["module"] == module} != {
            "sm_" + a for a in archs
        }:
            raise RuntimeError("Missing compiler targets")
    if spills:
        raise RuntimeError(f"{len(spills)} entries have register spills")


if __name__ == "__main__":
    main()
