"""
Worker functions for heatmap_explorer.py.

Must live in a real module file (not inside a marimo cell) so that
ProcessPoolExecutor can pickle them by module path.
"""

import gzip
from pathlib import Path


def export_one(src_str: str, wanted_list: list, out_str: str) -> tuple[str, int]:
    """
    Read one source FASTQ (plain or .gz) and write matching reads to out_str.

    Args:
        src_str:     Path to the source FASTQ file.
        wanted_list: List of 0-based read indices to extract.
        out_str:     Path to the output FASTQ file.

    Returns:
        (basename, n_written)
    """
    wanted = set(wanted_list)
    opener = gzip.open if src_str.endswith(".gz") else open
    written = 0
    with opener(src_str, "rt") as fh, open(out_str, "w") as out:
        n = 0
        while wanted:
            hdr = fh.readline()
            if not hdr:
                break
            seq  = fh.readline()
            plus = fh.readline()
            qual = fh.readline()
            if n in wanted:
                out.write(hdr)
                out.write(seq)
                out.write(plus)
                out.write(qual)
                wanted.discard(n)
                written += 1
            n += 1
    return Path(src_str).name, written