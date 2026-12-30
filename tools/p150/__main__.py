"""Package only the fixed rows for an offline experiment. No cloud management."""

import argparse
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .kit import (
    MAX_READ,
    PIN_FILE,
    TRIAL_FILE,
    TRIAL_SHA,
    WEIGHT_BYTES,
    check,
    digest,
    files,
    payload,
    validate_bytes,
    validate_pins,
    verify_zip,
)

ROOT = Path(__file__).resolve().parents[2]


class Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        allowed = {"huggingface.co", "hf.co"}
        check(
            target.scheme == "https"
            and target.hostname
            and any(target.hostname == h or target.hostname.endswith("." + h) for h in allowed),
            "Unexpected redirect",
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_response(response, item):
    n = item["size"]
    check(0 < n <= MAX_READ, "Size limit")
    if "offset" in item:
        start = item["offset"]
        check(0 <= start <= item["total"] - n, "Range outside shard")
        expected = f"bytes {start}-{start + n - 1}/{item['total']}"
        check(
            response.status == 206 and response.headers.get("Content-Range") == expected,
            "Server did not honor the byte range",
        )
    else:
        check(response.status == 200 and n <= 16 * 1024, "Expected a small license file")
    check(response.headers.get("Content-Encoding", "identity") == "identity", "Encoded response")
    check(int(response.headers.get("Content-Length", n)) == n, "Unexpected response size")
    return validate_bytes(response.read(n + 1), item)


def fetch(spec, name, row):
    model = spec["models"][row.get("key", "triolet")]
    f = row["file"] if "file" in row else name.split("-")[-1]
    url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**model) + f
    headers = {"Accept-Encoding": "identity", "User-Agent": "tt-bytebridge-p150/1"}
    if "offset" in row:
        a, n = row["offset"], row["size"]
        headers["Range"] = f"bytes={a}-{a + n - 1}"
        url += f"?slice={a}-{n}&attempt=0"
    try:
        with build_opener(Redirects).open(Request(url, headers=headers), timeout=30) as response:
            return read_response(response, row)
    except HTTPError as exc:
        exc.close()
        raise ValueError(f"HTTP {exc.code} fetching {name}") from None
    except (URLError, OSError):
        raise ValueError("Unable to fetch " + name) from None


def local_file(path, row):
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size == row["size"],
        "Missing or incorrectly sized " + path.name,
    )
    with path.open("rb") as handle:
        return validate_bytes(handle.read(row["size"] + 1), row)


def build(spec, dest, local):
    check(
        dest.suffix == ".pyz" and not dest.exists() and not dest.is_symlink(), "Use a new .pyz file"
    )
    data = {
        "tools/__init__.py": b"",
        "__main__.py": b"from tools.p150.runner import main\nmain()\n",
        "NOTICE": (ROOT / "NOTICE").read_bytes()
        + (
            b"\nPrivate numerical test only. Do not redistribute this archive.\n"
            b"Unmodified partial rows from LISNlab/Triolet-1.7B (see terms/Triolet-LICENSE and "
            b"terms/Triolet-NOTICE) and allenai/DR-Tulu2-4B (Apache-2.0, see LICENSE).\n"
            b"Source revisions and row ranges are recorded in tools/p150/pins.json.\n"
        ),
    }
    for name, row in files(spec):
        data[name] = local_file(local / name, row) if local is not None else fetch(spec, name, row)
    for name in payload(spec) - data.keys():
        data[name] = (ROOT / name).read_bytes()
    check(digest(data[TRIAL_FILE]) == TRIAL_SHA, "Reference drift")
    data["digests.json"] = json.dumps(
        {f: digest(b) for f, b in data.items()}, sort_keys=True
    ).encode()
    out = io.BytesIO()
    with ZipFile(out, "w") as z:
        for name, blob in sorted(data.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            z.writestr(info, blob, compress_type=ZIP_DEFLATED, compresslevel=4)
    with dest.open("xb") as handle:
        handle.write(out.getvalue())
    _, _, sha = verify_zip(dest)
    print(f"Private package {dest} ({dest.stat().st_size} bytes) SHA256 {sha}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    cmds.add_parser("plan", help="Show the pinned samples without network access")
    package = cmds.add_parser("build", help="Write a new private offline zipapp")
    package.add_argument("dest", type=Path)
    mode = package.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--fetch", action="store_true", help="Request only pinned rows and two license files"
    )
    mode.add_argument("--local", type=Path, help="Use existing data/ and terms/ folders")
    args = p.parse_args()
    spec = validate_pins((ROOT / PIN_FILE).read_bytes())
    if args.command == "plan":
        for key, model in spec["models"].items():
            rows = [r for r in spec["rows"].values() if r["key"] == key]
            print(
                model["repo"],
                model["revision"],
                len(rows),
                "ranges",
                sum(r["size"] for r in rows),
                "bytes",
            )
        print(WEIGHT_BYTES, "weight bytes plus two license files. Component checks only.")
    else:
        build(spec, args.dest, args.local)


if __name__ == "__main__":
    main()
