#!/usr/bin/env python3
"""Package lmflow-tts plugin shared library + bundled sherpa-onnx/ORT runtime deps + plugin.json."""
import argparse
import json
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
        os.chmod(dst, 0o755)


def stage_sherpa_deps(sherpa_lib_dir: Path, deps_dir: Path, target_os: str) -> list[str]:
    bundled: list[str] = []
    if not sherpa_lib_dir.is_dir():
        return bundled
    deps_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(sherpa_lib_dir.iterdir()):
        name = item.name
        if "cxx-api" in name:
            continue
        matched = False
        if target_os == "linux":
            matched = ".so" in name and (
                name.startswith("libsherpa-onnx") or name.startswith("libonnxruntime")
            )
        elif target_os == "macos":
            matched = name.endswith(".dylib") and (
                name.startswith("libsherpa-onnx") or name.startswith("libonnxruntime")
            )
        elif target_os == "windows":
            matched = name.lower().endswith(".dll")
        if matched:
            copy_with_symlinks(item, deps_dir / name)
            bundled.append(name)
    return bundled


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
        subprocess.run(["codesign", "--force", "--sign", "-", str(plugin_path)], check=False)
        if deps_dir.is_dir():
            for dep in deps_dir.iterdir():
                if not dep.is_symlink() and dep.name.endswith(".dylib"):
                    subprocess.run(["codesign", "--force", "--sign", "-", str(dep)], check=False)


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

    tag = args.version if args.version.startswith("v") else f"v{args.version}"
    semver = tag.lstrip("v")
    pkg_stem = f"lmflow-tts-{tag}-{args.target}"
    stage = out_dir / pkg_stem
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    plugin_dst = stage / plugin_src.name
    shutil.copy2(plugin_src, plugin_dst)
    os.chmod(plugin_dst, 0o755)
    shutil.copy2(repo_root / "plugin.yaml", stage / "plugin.yaml")
    shutil.copy2(repo_root / "README.md", stage / "README.md")
    shutil.copy2(repo_root / "LICENSE", stage / "LICENSE")
    shutil.copytree(repo_root / "pipelines", stage / "pipelines")

    deps_dir = stage / ("deps" if target_os != "windows" else ".")
    bundled_deps: list[str] = []
    if args.sherpa_root:
        root = Path(args.sherpa_root)
        if target_os == "windows":
            for cand in (root / "lib", root / "bin"):
                for dep in stage_sherpa_deps(cand, deps_dir, target_os):
                    if dep not in bundled_deps:
                        bundled_deps.append(dep)
        else:
            bundled_deps = stage_sherpa_deps(root / "lib", deps_dir, target_os)

    fix_rpath(plugin_dst, deps_dir, target_os)

    meta = {
        "schema_version": 1,
        "name": "lmflow-tts",
        "version": semver,
        "tag": tag,
        "repo": "lmflow-ai/lmflow-tts",
        "target": args.target,
        "kind": "shared_plugin",
        "entrypoint": plugin_dst.name,
        "core_abi": 6,
        "plugin_abi": 3,
        "kernels": ["TtsSynthesize", "TextStreamSource", "WavAudioSink"],
        "bundled_deps": bundled_deps,
    }
    (stage / "plugin.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if target_os == "windows":
        archive = out_dir / f"{pkg_stem}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out_dir).as_posix())
    else:
        archive = out_dir / f"{pkg_stem}.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(stage, arcname=pkg_stem)

    shutil.rmtree(stage)
    print(f"Packaged: {archive} (bundled_deps={bundled_deps})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
