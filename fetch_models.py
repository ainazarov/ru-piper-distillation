"""Download and verify the inference voice, optional checkpoint and public warm start."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


TAG = "v1.0"
HF = "https://huggingface.co"
VOICE = f"{HF}/rhasspy/piper-voices/resolve/b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx"
WARM_START = f"{HF}/datasets/rhasspy/piper-checkpoints/resolve/4ebfd2ed5d063846ae62b6f92b855f719a2b3d53/ru/ru_RU/denis/medium/epoch%3D1999-step%3D92000.ckpt"
PUBLIC = {"base.onnx": VOICE, "base.onnx.json": VOICE + ".json", "base.ckpt": WARM_START}
SHA256 = {
    "voice.onnx": "1f1092ae5355dab8f78c8fbb6ef395a6e0cb768e3ee04a147683a608792dc0f6",
    "voice.onnx.json": "c8e3e823313d58b9fe4c398ad10049e712aa012cd47a5ca98486139e2879dff8",
    "voice.ckpt": "738c53eeef3623ff36dbe716f8eb0f770f17dfbf2dfdd76d6c32e59c99ac9c12",
    "base.onnx": "879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841",
    "base.onnx.json": "5891b94580ae739a8cdc5d17591db6800333f85164d13599aca893883d99b9eb",
    "base.ckpt": "506e7c9b25d0b8872f30dc7f97bdde4625079c4628d4771d18d0c82a51e8e73c",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def request(url, token=None, accept="application/octet-stream"):
    req = Request(url, headers={"Accept": accept, "User-Agent": "ru-piper-distillation"})
    if token:
        # Signed storage redirects receive no GitHub credential.
        req.add_unredirected_header("Authorization", "Bearer " + token)
    return urlopen(req, timeout=120)


def download(url, dest, token=None):
    with request(url, token) as response, dest.open("wb") as stream:
        shutil.copyfileobj(response, stream, length=1 << 20)


def repository_slug(value):
    value = value.strip()
    if "://" in value:
        remote = urlsplit(value)
        if remote.hostname not in {"github.com", "ssh.github.com"}:
            return None
        value = remote.path
    else:
        value = re.sub(r"^(?:(?:git@)?(?:ssh\.)?github\.com:|github\.com/)", "", value, flags=re.I)
    value = value.strip("/").removesuffix(".git")
    if re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", value) and value.split("/")[1] not in {".", ".."}:
        return value
    return None


def resolve_repository(override, checkout, cli):
    supplied = override or os.environ.get("GH_REPO")
    if supplied:
        repo = repository_slug(supplied)
        if not repo:
            raise RuntimeError("Use a GitHub OWNER/REPOSITORY with --repo or GH_REPO.")
        return repo
    if (checkout / ".git").exists():
        git = shutil.which("git")
        commands = []
        if git:
            commands.append([git, "config", "--get", "remote.origin.url"])
        if cli:
            commands.append([cli, "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"])
        for command in commands:
            result = subprocess.run(command, cwd=checkout, capture_output=True, text=True)
            repo = repository_slug(result.stdout) if result.returncode == 0 else None
            if repo:
                return repo
    raise RuntimeError("Select the release repository using --repo OWNER/REPOSITORY or set GH_REPO.")


def fetch_release(names, folder, override):
    if not names:
        return
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    cli = shutil.which("gh")
    repo = resolve_repository(override, Path(__file__).resolve().parent, cli)
    try:
        for name in names:
            download(f"https://github.com/{repo}/releases/download/{TAG}/{name}", folder / name)
        return
    except HTTPError as error:
        if error.code not in {401, 403, 404} or not (token or cli):
            raise

    api = f"https://api.github.com/repos/{repo}/releases"
    if token:
        try:
            with request(f"{api}/tags/{TAG}", token, "application/vnd.github+json") as response:
                assets = {item["name"]: item["id"] for item in json.load(response)["assets"]}
            for name in names:
                if name not in assets:
                    raise RuntimeError(f"Release {TAG} does not contain {name}")
                download(f"{api}/assets/{int(assets[name])}", folder / name, token)
            return
        except URLError:
            if not cli:
                raise
    command = [cli, "release", "download", TAG, "--repo", repo, "--dir", str(folder), "--clobber"]
    for name in names:
        command += ["--pattern", name]
    subprocess.run(command, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", help="GitHub OWNER/REPOSITORY; defaults to GH_REPO or the checkout's repository")
    p.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent / "models")
    p.add_argument("--checkpoint", action="store_true", help="Also fetch the selected trainable weights")
    p.add_argument("--base", action="store_true", help="Also fetch the public unadapted inference voice")
    p.add_argument("--base-checkpoint", action="store_true", help="Also fetch the public warm-start weights and voice")
    p.add_argument("--verify-only", action="store_true", help="Verify the selected local files without downloading")
    args = p.parse_args()
    names = ["voice.onnx", "voice.onnx.json"]
    if args.checkpoint:
        names.append("voice.ckpt")
    if args.base or args.base_checkpoint:
        names.extend(("base.onnx", "base.onnx.json"))
    if args.base_checkpoint:
        names.append("base.ckpt")
    folder = args.models_dir.resolve()
    missing = [n for n in names if not (folder / n).is_file() or digest(folder / n) != SHA256[n]]
    if missing and args.verify_only:
        p.exit(1, "Missing or incorrect SHA-256: " + ", ".join(missing) + "\n")
    if missing:
        folder.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".fetch-") as stage:
            tmp = Path(stage)
            fetch_release([n for n in missing if n not in PUBLIC], tmp, args.repo)
            for name in missing:
                if name in PUBLIC:
                    download(PUBLIC[name], tmp / name)
                if digest(tmp / name) != SHA256[name]:
                    raise RuntimeError(f"SHA-256 mismatch for {name}")
            for name in missing:
                (tmp / name).replace(folder / name)
    for name in names:
        print(f"{SHA256[name]}  {name}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
