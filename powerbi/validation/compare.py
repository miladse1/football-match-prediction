"""Compare DAX results (tab-separated, copied from DAX query view) with SQL results (CSV).

Usage: python compare.py dax.tsv sql.csv <number of key columns>
"""

import csv
import re
import sys

dax_path, sql_path, n_keys = sys.argv[1], sys.argv[2], int(sys.argv[3])
dax = list(csv.reader(open(dax_path, encoding="utf-8"), delimiter="\t"))
sql = list(csv.reader(open(sql_path, encoding="utf-8")))
names = [re.sub(r".*\[(.*)\]", r"\1", name) for name in dax[0]]
sql_index = {tuple(row[:n_keys]): dict(zip(sql[0], row)) for row in sql[1:]}


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-4  # Databricks rounds decimal averages to 5 places
    except ValueError:
        return a.strip() == b.strip()


cells, differences, seen = 0, [], set()
for row in dax[1:]:
    key = tuple(row[:n_keys])
    seen.add(key)
    for name, value in list(zip(names, row))[n_keys:]:
        cells += 1
        expected = sql_index.get(key, {}).get(name)
        if expected is None or not same(value, expected):
            differences.append((key, name, value, expected))

missing = set(sql_index) - seen
print(f"{len(seen)} rows, {cells} values compared, {len(differences)} differences, {len(missing)} rows missing")
for difference in differences[:20]:
    print(difference)
sys.exit(bool(differences or missing))
