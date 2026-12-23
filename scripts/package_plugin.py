#!/usr/bin/env python3
"""Package lmflow-tts plugin shared library + bundled sherpa-onnx/ORT runtime deps."""
import argparse
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path


def copy_with_symlinks(src: Path, dst: Path) -> None:
    if src.is_symlink():
        target = os.readlink(src)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(target, dst)
    else:
        shutil.copy2(src, dst)


def stage_sherpa_deps(sherpa_lib_dir: Path, deps_dir: Path, target_os: str) -> None:
    if not sherpa_lib_dir.is_dir():
        return
    deps_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(sherpa_lib_dir.iterdir()):
        name = item.name
        if "cxx-api" in name:
            continue
        if target_os == "linux":
            if ".so" in name and (name.startswith("libsherpa-onnx") or name.startswith("libonnxruntime")):
                copy_with_symlinks(item, deps_dir / name)
        elif target_os == "macos":
            if name.endswith(".dylib") and (name.startswith("libsherpa-onnx") or name.startswith("libonnxruntime")):
                copy_with_symlinks(item, deps_dir / name)
        elif target_os == "windows":
            if name.lower().endswith(".dll"):
                copy_with_symlinks(item, deps_dir / name)


def fix_rpath(plugin_path: Path, deps_dir: Path, target_os: str) -> None:
    if target_os == "linux":
        patchelf = shutil.which("patchelf")
        if patchelf:
            subprocess.run(
                [patchelf, "--set-rpath", "$ORIGIN/deps:$ORIGIN", str(plugin_path)],
                check=True,
            )
            if deps_dir.is_dir():
                for dep in deps_dir.iterdir():
                    if not dep.is_symlink() and ".so" in dep.name:
                        subprocess.run(
                            [patchelf, "--set-rpath", "$ORIGIN", str(dep)],
                            check=False,
                        )
    elif target_os == "macos":
        subprocess.run(
            ["install_name_tool", "-add_rpath", "@loader_path/deps", str(plugin_path)],
            check=False,
        )
        subprocess.run(
            ["install_name_tool", "-add_rpath", "@loader_path", str(plugin_path)],
            check=False,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--sherpa-root", default="")
    ap.add_argument("--target", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent

    if args.target.startswith("linux"):
        target_os = "linux"
        plugin_name = "liblmflow_tts.so"
    elif args.target.startswith("macos"):
        target_os = "macos"
        plugin_name = "liblmflow_tts.dylib"
    elif args.target.startswith("windows"):
        target_os = "windows"
        plugin_name = "lmflow_tts.dll"
    else:
        raise ValueError(f"unsupported target {args.target}")

    candidates = [
        build_dir / plugin_name,
        build_dir / "Release" / plugin_name,
        build_dir / f"lib{plugin_name}",
    ]
    plugin_src = next((p for p in candidates if p.exists()), None)
    if plugin_src is None:
        raise FileNotFoundError(f"Could not locate {plugin_name} in {build_dir}")

    pkg_stem = f"lmflow-tts-{args.version}-{args.target}"
    stage = out_dir / pkg_stem
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    plugin_dst = stage / plugin_src.name
    shutil.copy2(plugin_src, plugin_dst)
    shutil.copy2(repo_root / "plugin.yaml", stage / "plugin.yaml")
    shutil.copy2(repo_root / "README.md", stage / "README.md")
    shutil.copy2(repo_root / "LICENSE", stage / "LICENSE")
    shutil.copytree(repo_root / "pipelines", stage / "pipelines")

    deps_dir = stage / ("deps" if target_os != "windows" else ".")
    if args.sherpa_root:
        sherpa_lib = Path(args.sherpa_root) / ("bin" if target_os == "windows" else "lib")
        if not sherpa_lib.is_dir():
            sherpa_lib = Path(args.sherpa_root) / "lib"
        stage_sherpa_deps(sherpa_lib, deps_dir, target_os)

    fix_rpath(plugin_dst, deps_dir, target_os)

    if target_os == "windows":
        archive = out_dir / f"{pkg_stem}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out_dir))
    else:
        archive = out_dir / f"{pkg_stem}.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(stage, arcname=pkg_stem)

    shutil.rmtree(stage)
    print(f"Packaged: {archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
