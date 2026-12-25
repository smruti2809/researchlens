"""
Upload every PDF in a folder to a running ResearchLens server.

Start the server first (uvicorn main:app), then from backend/:

    python -m evaluation.bulk_upload C:\\project\\researchlens\\sample_papers --user smruti

It asks for your password (not shown, not stored), uploads each PDF once,
skips files you already uploaded (409), and prints a summary of what was
extracted from each paper so you can spot bad extractions quickly.
"""
from __future__ import annotations

import argparse
import getpass
import sys
import time
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="Folder containing PDF files")
    parser.add_argument("--user", required=True, help="Your ResearchLens username")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()

    folder = Path(args.folder)
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        print(f"No .pdf files in {folder}")
        return 1

    http = httpx.Client(base_url=args.url, timeout=300)
    try:
        r = http.post("/auth/login", data={"username": args.user, "password": getpass.getpass("Password: ")})
    except httpx.ConnectError:
        print(f"Cannot reach {args.url}. Start the server first: uvicorn main:app")
        return 2
    if r.status_code != 200:
        print(f"Login failed ({r.status_code}): {r.json().get('detail')}")
        return 1
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

    done = skipped = failed = 0
    print(f"\nUploading {len(pdfs)} PDFs from {folder}\n")
    for i, pdf in enumerate(pdfs, 1):
        while True:
            start = time.time()
            with pdf.open("rb") as f:
                r = http.post("/upload", headers=headers, files={"file": (pdf.name, f, "application/pdf")})
            if r.status_code == 429:  # upload rate limit: wait and retry
                wait = int(r.headers.get("Retry-After", "10"))
                print(f"        rate limit reached, waiting {wait} s...")
                time.sleep(wait)
                continue
            break
        label = f"[{i:>3}/{len(pdfs)}] {pdf.name[:45]:<45}"
        if r.status_code == 200:
            done += 1
            f = r.json()["structured_fields"]
            print(f"{label} ok ({time.time() - start:.0f} s)  year={f.get('year')}  "
                  f"methods={f.get('methods', [])[:3]}  datasets={f.get('datasets', [])[:3]}")
        elif r.status_code == 409:
            skipped += 1
            print(f"{label} already uploaded, skipped")
        else:
            failed += 1
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = f"server error {r.status_code}"
            print(f"{label} FAILED: {detail}")

    total = len(http.get("/papers", headers=headers).json())
    print(f"\n{done} uploaded, {skipped} skipped (duplicates), {failed} failed. You now have {total} papers.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
