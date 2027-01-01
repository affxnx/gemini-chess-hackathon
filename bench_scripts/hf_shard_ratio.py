#!/usr/bin/env python3
"""Measure zstd decompression ratio of a linrock S2 bullet shard via HTTP Range.

Determines how many decompressed shards fit on a Colab disk (which caps the
training data volume the notebook can assemble).
"""
from __future__ import annotations

import urllib.request

import zstandard as zstd

URL = (
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/"
    "S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst"
)


def main():
    nbytes = 128 * 1024 * 1024
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
        total = r.headers.get("Content-Range", "?/?")
    print(f"fetched {len(data)/1e6:.1f} MB, content-range={total}")

    dctx = zstd.ZstdDecompressor()
    out = dctx.stream_reader(data, read_across_frames=True)
    produced = 0
    chunk = 1 << 22
    try:
        while True:
            buf = out.read(chunk)
            if not buf:
                break
            produced += len(buf)
    except Exception as e:  # truncated frame ends here
        print("  (stream ended)", type(e).__name__, e)

    print(f"decompressed {produced/1e6:.1f} MB from {len(data)/1e6:.1f} MB compressed "
          f"-> ratio {produced/len(data):.2f}x")
    print(f"positions in this slice: {produced // 32:,}")
    # Extrapolate to a whole 9.0 GB shard
    shard_c = 9.0e9
    est_d = shard_c * produced / len(data)
    print(f"extrapolated shard decompressed size: {est_d/1e9:.1f} GB "
          f"({est_d/32/1e9:.2f} B positions)")


if __name__ == "__main__":
    main()
