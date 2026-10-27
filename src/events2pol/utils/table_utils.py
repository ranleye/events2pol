"""Generic sorting/table-formatting helpers shared by diagnostic/report scripts."""
import os
import re


def natural_sort_key(path):
    """
    Sorts filenames with embedded numbers numerically rather than lexically (e.g. HPF_0 < HPF_25
    < HPF_100, not HPF_0 < HPF_100 < HPF_25). Each token is tagged (0, str) or (1, int) so tuples
    of differing structure across filenames never compare a str against an int.
    """
    tokens = re.split(r'(\d+)', os.path.basename(path))
    return [(1, int(tok)) if tok.isdigit() else (0, tok) for tok in tokens]


def format_cell(v):
    if isinstance(v, float):
        return f'{v:.4g}'
    return str(v)


def print_table(rows, columns):
    """
    Prints rows as a fixed-width table.

    columns: list of (key, header) tuples -- key is looked up in each row dict, header is the
    printed column title.
    """
    headers = [header for _, header in columns]
    col_widths = [max(len(header), 10) for header in headers]
    fmt = '  '.join(f'{{:<{w}}}' for w in col_widths)
    print(fmt.format(*headers))
    for row in rows:
        print(fmt.format(*[format_cell(row[key]) for key, _ in columns]))
