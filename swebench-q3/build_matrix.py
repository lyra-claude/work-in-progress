"""Build the compact submissions x 500 resolved matrix + metadata CSV.

Sources per submission dir under evaluation/verified/ in SWE-bench/experiments:
  results/results.json  ('resolved' list of instance IDs), or
  per_instance_details.json ({instance_id: {'resolved': bool, ...}}) for
  mini-SWE-agent (bash-only) submissions that ship no results.json.
Metadata from metadata.yaml or metadata.yml.
Usage: python build_matrix.py <experiments/evaluation/verified> <verified_ids.txt> <outdir>
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import yaml

root, idfile, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ids = [l.strip() for l in idfile.read_text().splitlines() if l.strip()]
idx = {k: i for i, k in enumerate(ids)}
rows, meta, log = [], [], []
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    rj, pj = d / "results/results.json", d / "per_instance_details.json"
    resolved, src = None, None
    if rj.exists():
        resolved, src = set(json.loads(rj.read_text()).get("resolved", [])), "results.json"
    if pj.exists():
        pd = json.loads(pj.read_text())
        pres = {k for k, v in pd.items() if v.get("resolved")}
        if resolved is not None and pres != resolved:
            log.append(f"{d.name}: results.json vs per_instance disagree ({len(resolved)} vs {len(pres)}); using results.json")
        elif resolved is None:
            resolved, src = pres, "per_instance_details.json"
    if resolved is None:
        log.append(f"{d.name}: no per-instance results; EXCLUDED"); continue
    extra = resolved - set(idx)
    if extra:
        log.append(f"{d.name}: {len(extra)} resolved IDs not in Verified-500; ignored")
    mf = d / "metadata.yaml" if (d / "metadata.yaml").exists() else d / "metadata.yml"
    tags = (yaml.safe_load(mf.read_text()) or {}).get("tags", {}) if mf.exists() else {}
    tags = tags or {}
    y = np.zeros(len(ids), dtype=np.uint8)
    for k in resolved & set(idx):
        y[idx[k]] = 1
    rows.append(y)
    meta.append(dict(submission=d.name, model_org=tags.get("model_org") or "",
                     model_display=tags.get("model_display") or "", agent_org=tags.get("agent_org") or "",
                     checked=tags.get("checked"), resolve_count=int(y.sum()), source=src,
                     metadata_file=mf.name if mf.exists() else ""))
M = np.array(rows)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "matrix.npz", Y=M, instance_ids=np.array(ids), submissions=np.array([m["submission"] for m in meta]))
with open(out / "metadata.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)
(out / "build_log.txt").write_text("\n".join(log) + "\n")
print(M.shape); print("\n".join(log))
