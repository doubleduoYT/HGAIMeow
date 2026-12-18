"""Create a GitHub pre-release for a trained model, or download assets from one.

Uses only the REST API (urllib, no gh CLI), so it runs in Colab with a token
from Colab secrets (GITHUB_TOKEN or GH_TOKEN).

    python scripts/github_release.py create --tag v11.1.0-colab-pi-1 \
        --notes notes.md checkpoints/hgai11_int8.npz checkpoints/hgai11_fp16.pt ...
    python scripts/github_release.py download --tag v11.1.0-colab-pi-1 --dest restore/

Safety rules:
* `create` never touches an existing tag or release (v10, v11.0.0-github-run2, ...):
  it stops with exit code 2. Pick a new tag instead.
* Every release is a pre-release. Promoting one to a normal release is a manual
  step on GitHub after the model is approved (see hgai11/status.py).
* SHA256SUMS is always uploaded with the assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
DEFAULT_REPO = "doubleduoYT/HGAIMeow"


class ReleaseError(RuntimeError):
    pass


def _token() -> str:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not tok:
        try:  # Colab secrets
            from google.colab import userdata  # type: ignore
            tok = userdata.get("GITHUB_TOKEN")
        except Exception:
            tok = None
    if not tok:
        raise ReleaseError("set GITHUB_TOKEN (Colab: Secrets panel, name GITHUB_TOKEN)")
    return tok


def _call(method, url, token, body=None, data=None, ctype="application/json", accept="application/vnd.github+json"):
    headers = {"Authorization": f"Bearer {token}", "Accept": accept,
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "hgaim-release"}
    if body is not None:
        data = json.dumps(body).encode()
    if data is not None:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw and accept.endswith("json") else raw)
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sums(files, out) -> Path:
    out = Path(out)
    out.write_text("".join(f"{sha256(f)}  {Path(f).name}\n" for f in files))
    return out


def get_release(repo, tag, token):
    code, body = _call("GET", f"{API}/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}", token)
    return body if code == 200 else None


def tag_exists(repo, tag, token) -> bool:
    code, _ = _call("GET", f"{API}/repos/{repo}/git/ref/tags/{urllib.parse.quote(tag)}", token)
    return code == 200 or get_release(repo, tag, token) is not None


def create(repo, tag, files, *, notes="", name=None, target="ccr-f27b1a57-lk8ug6", token=None, dry_run=False):
    files = [Path(f) for f in files]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise ReleaseError(f"missing files: {missing}")
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise ReleaseError("two assets share a file name")
    sums = write_sums(files, files[0].parent / "SHA256SUMS")
    plan = {"repo": repo, "tag": tag, "prerelease": True, "target": target,
            "assets": [{"name": f.name, "bytes": f.stat().st_size} for f in files] + [{"name": "SHA256SUMS"}]}
    if dry_run:
        return plan | {"dry_run": True}
    token = token or _token()
    if tag_exists(repo, tag, token):
        raise ReleaseError(f"tag {tag} already exists; existing releases are never modified. Choose a new tag.")
    code, rel = _call("POST", f"{API}/repos/{repo}/releases", token,
                      body={"tag_name": tag, "target_commitish": target, "name": name or tag,
                            "body": notes, "prerelease": True, "draft": False})
    if code != 201:
        raise ReleaseError(f"create release failed ({code}): {rel[:300] if isinstance(rel, bytes) else rel}")
    uploaded = []
    for f in files + [sums]:
        url = f"{UPLOADS}/repos/{repo}/releases/{rel['id']}/assets?name={urllib.parse.quote(f.name)}"
        code, body = _call("POST", url, token, data=f.read_bytes(), ctype="application/octet-stream")
        if code != 201:
            raise ReleaseError(f"upload {f.name} failed ({code}); the release {tag} exists with partial assets")
        uploaded.append(f.name)
        print(f"uploaded {f.name}", file=sys.stderr)
    return plan | {"url": rel.get("html_url"), "uploaded": uploaded}


def download(repo, tag, dest, names=None, token=None):
    token = token or _token()
    rel = get_release(repo, tag, token)
    if rel is None:
        raise ReleaseError(f"no release {tag}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for asset in rel.get("assets", []):
        if names and asset["name"] not in names and asset["name"] != "SHA256SUMS":
            continue
        code, data = _call("GET", f"{API}/repos/{repo}/releases/assets/{asset['id']}", token,
                           accept="application/octet-stream")
        if code != 200:
            raise ReleaseError(f"download {asset['name']} failed ({code})")
        (dest / asset["name"]).write_bytes(data)
        got.append(asset["name"])
    sums = dest / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text().splitlines():
            digest, name = line.split(None, 1)
            p = dest / name.strip()
            if p.exists() and sha256(p) != digest:
                raise ReleaseError(f"checksum mismatch: {name}")
    return {"tag": tag, "dest": str(dest), "files": got}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--repo", default=DEFAULT_REPO)
    c.add_argument("--tag", required=True)
    c.add_argument("--name")
    c.add_argument("--notes", help="markdown file with release notes")
    c.add_argument("--target", default="ccr-f27b1a57-lk8ug6")
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("files", nargs="+")
    d = sub.add_parser("download")
    d.add_argument("--repo", default=DEFAULT_REPO)
    d.add_argument("--tag", required=True)
    d.add_argument("--dest", required=True)
    d.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "create":
            notes = Path(a.notes).read_text(encoding="utf-8") if a.notes else ""
            res = create(a.repo, a.tag, a.files, notes=notes, name=a.name, target=a.target, dry_run=a.dry_run)
        else:
            res = download(a.repo, a.tag, a.dest, a.only)
    except ReleaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
