#!/usr/bin/env python3
"""Inspect Gufo v2 manifests and verify NemoChonk's split cache geometry/sharing."""
import argparse
from pathlib import Path
from collections import Counter

def parse(path):
    data = memoryview(path.read_bytes())
    at = 0
    def take(n):
        nonlocal at
        v = data[at:at+n]
        if len(v) != n:
            raise ValueError(f"truncated manifest {path}")
        at += n
        return v
    def num(n):
        return int.from_bytes(take(n), "little")
    def payload():
        return (take(16).hex(), num(8), num(8))
    def optional():
        return payload() if num(1) else None
    assert bytes(take(8)) == b"GUFOMNF2"
    assert num(4) == 2
    id, lineage = num(8), num(8)
    digest = take(32).hex()
    take(5)
    take(num(4))
    tokens = num(4)
    take(tokens * 4)
    components = {}
    for _ in range(num(4)):
        cid, layout, kind = num(4), num(4), num(1)
        row_bytes, chunk_rows, state_bytes, rows = (num(8) for _ in range(4))
        chunks = [payload() for _ in range(num(4))]
        tail, private = optional(), optional()
        components[cid] = (kind, row_bytes, chunk_rows, state_bytes, rows,
                           chunks, tail, private)
    assert at == len(data)-8
    return id, lineage, digest, tokens, components

def inspect(root, require_sharing):
    manifests = [parse(p) for p in (root/"v2"/"manifests").glob("*.bin")]
    references = Counter()
    sizes = {}
    old = 0
    split = 0
    for id, lineage, digest, tokens, components in sorted(manifests):
        if len(components) == 1:
            old += 1
            continue
        split += 1
        private_count, append_count, total = 0, 0, 0
        for kind, row, chunk_rows, state, rows, chunks, tail, private in components.values():
            if kind == 1:
                private_count += 1
                assert row == chunk_rows == 0 and not chunks and not tail
                assert private and private[1] == state and state < 40 * 2**20
                assert rows == tokens
            else:
                append_count += 1
                assert kind == 0 and row in (528,132) and chunk_rows == 1024
                assert state == 0 and private is None
                assert rows in (tokens,max(0,tokens-1))
                assert len(chunks) == rows//chunk_rows
                assert all(c[1] == row*chunk_rows for c in chunks)
                assert (tail[1] if tail else 0) == rows%chunk_rows*row
            for p, directory in [(c,"chunks") for c in chunks]+[(p,"private") for p in (tail,private) if p]:
                file, size, checksum = p
                key = (directory,file)
                assert sizes.setdefault(key,size) == size
                assert (root/"v2"/directory/(file+".bin")).stat().st_size == size
                references[key] += 1
                total += size
        assert private_count == 1 and append_count in (16,18)
        print(f"checkpoint {id}: {tokens} tokens, {append_count} append components, {total/2**20:.2f} MiB logical")
    repeated = sum(1 for (k,v) in references.items() if k[0]=="chunks" and v>1)
    unique = sum(sizes.values())
    logical = sum(sizes[k]*n for k,n in references.items())
    print(f"{split} split checkpoints, {old} legacy; {repeated} shared chunks; "
          f"{unique/2**20:.2f} MiB unique vs {logical/2**20:.2f} MiB logical")
    assert split > 0, "no split checkpoints"
    if require_sharing:
        assert repeated > 0, "no shared chunk references"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-sharing", action="store_true")
    args = parser.parse_args()
    inspect(args.root,args.require_sharing)
