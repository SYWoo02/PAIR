import os
import csv
import gzip
import json
import time
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

V3 = Path(os.environ["V3"])
RUN = Path(os.environ["IDIST_RUN"])
SEQ = Path(os.environ["SEQ"])

OUT = (
    V3 / "outputs"
    / "08e1_idist_component_analysis"
    / ("run_" + time.strftime("%Y%m%dT%H%M%S")
       + "_" + str(os.getpid()))
)

OUT.mkdir(parents=True, exist_ok=False)
print("OUTPUT_DIR", OUT, flush=True)

def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

# ==========================================
# 1. Input verification
# ==========================================

for folder in [RUN, SEQ]:
    summary = json.loads(
        (folder / "summary.json").read_text()
    )

    for name, expected in summary["output_hashes"].items():
        require(
            sha(folder / name) == expected,
            f"Hash mismatch: {name}"
        )

mapping = read(
    SEQ / "sequence_pair_mapping.csv"
)

pairs = {
    r["physical_pair_candidate_id"]: r
    for r in mapping
}

require(len(pairs) == 4682, "Pair count mismatch")

registry = read(
    RUN / "nai_interface_registry.csv"
)

nai_status = read(
    RUN / "nai_embedding_status.csv"
)

ppi_status = read(
    RUN / "ppiref_embedding_status.csv"
)

require(len(registry) == 6111, "NAI instance count")
require(len(nai_status) == 6111, "NAI status count")
require(len(ppi_status) == 51529, "PPIRef status count")

status = {
    r["interface_id"]: r
    for r in nai_status
}

require(
    len(status) == len(nai_status),
    "Duplicate NAI status ID"
)

require(
    set(status) == {
        r["interface_id"] for r in registry
    },
    "NAI status mapping mismatch"
)

# ==========================================
# 2. Embedding failure analysis
# ==========================================

failure_summary = {}

for name, rows in [
    ("NAI", nai_status),
    ("PPIRef", ppi_status)
]:

    failed = [
        r for r in rows
        if r["status"] != "PASS"
    ]

    reasons = Counter(
        r["error"] for r in failed
    )

    failure_summary[name] = {
        "failed": len(failed),
        "error_counts": dict(reasons)
    }

    print(
        "EMBEDDING_FAILURES",
        name,
        json.dumps(
            failure_summary[name],
            ensure_ascii=False
        ),
        flush=True
    )

    write(
        OUT / f"{name}_embedding_failures.csv",
        failed,
        ["interface_id", "status", "error"]
    )

# ==========================================
# 3. Physical pair embedding coverage
# ==========================================

pair_instances = defaultdict(list)

for r in registry:

    pid = r["physical_pair_candidate_id"]

    require(pid in pairs, "Unknown pair ID")

    pair_instances[pid].append(
        status[r["interface_id"]]["status"]
    )

coverage = []

for pid, r in sorted(pairs.items()):

    states = pair_instances[pid]

    require(bool(states), "Missing pair instances")

    total = len(states)
    passed = states.count("PASS")
    failed = total - passed

    if passed == total:
        state = "COMPLETE"
    elif passed == 0:
        state = "TOTAL_FAILURE"
    else:
        state = "PARTIAL_FAILURE"

    coverage.append({
        "physical_pair_candidate_id": pid,
        "pdb_id": r["pdb_id"],
        "final_status": r["final_status"],
        "high_confidence": r["high_confidence"],
        "instances": total,
        "passed": passed,
        "failed": failed,
        "embedding_coverage_status": state
    })

write(
    OUT / "pair_embedding_coverage.csv",
    coverage,
    list(coverage[0])
)

coverage_counts = Counter(
    r["embedding_coverage_status"]
    for r in coverage
)

coverage_by_cohort = Counter(
    (
        r["final_status"],
        r["high_confidence"],
        r["embedding_coverage_status"]
    )
    for r in coverage
)

print(
    "PAIR_EMBEDDING_COVERAGE",
    dict(coverage_counts),
    flush=True
)

for k, n in sorted(coverage_by_cohort.items()):
    print("COVERAGE_BY_COHORT", *k, n)

# ==========================================
# 4. Union-find
# ==========================================

class UnionFind:

    def __init__(self, nodes):
        self.parent = {x: x for x in nodes}
        self.size = {x: 1 for x in nodes}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[
                self.parent[x]
            ]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a = self.find(a)
        b = self.find(b)

        if a == b:
            return

        if self.size[a] < self.size[b]:
            a, b = b, a

        self.parent[b] = a
        self.size[a] += self.size[b]

    def components(self):
        groups = defaultdict(list)

        for x in self.parent:
            groups[self.find(x)].append(x)

        return sorted(
            [sorted(g) for g in groups.values()],
            key=lambda g: (-len(g), g[0])
        )

# ==========================================
# 5. iDist component sensitivity
# ==========================================

edges = read(
    RUN / "nai_pair_edges.csv.gz"
)

edges = [
    (
        r["pair_a"],
        r["pair_b"],
        float(r["distance"])
    )
    for r in edges
]

for a, b, d in edges:
    require(
        a in pairs and b in pairs,
        "Unknown edge endpoint"
    )
    require(
        a != b and 0 <= d <= 0.05,
        "Invalid edge"
    )

expected_counts = json.loads(
    (RUN / "summary.json").read_text()
)["nai_pair_edges"]

results = {}
component_rows = []
member_rows = []

for threshold in [0.03, 0.04, 0.05]:

    uf = UnionFind(pairs)
    edge_count = 0

    for a, b, d in edges:

        if d <= threshold:
            uf.union(a, b)
            edge_count += 1

    require(
        edge_count == expected_counts[str(threshold)],
        "Edge count mismatch"
    )

    components = uf.components()

    sizes = [len(c) for c in components]

    for rank, members in enumerate(
        components, 1
    ):

        cid = f"IDIST_{threshold:.2f}_{rank:05d}"

        curated = sum(
            pairs[p]["final_status"] == "CANDIDATE"
            for p in members
        )

        high = sum(
            pairs[p]["high_confidence"] == "1"
            for p in members
        )

        component_rows.append({
            "threshold": threshold,
            "component_id": cid,
            "rank": rank,
            "physical_pairs": len(members),
            "curated_pairs": curated,
            "high_confidence_pairs": high,
            "hold_pairs": len(members) - curated
        })

        for p in members:
            member_rows.append({
                "threshold": threshold,
                "component_id": cid,
                "physical_pair_candidate_id": p
            })

    largest = components[0]

    results[str(threshold)] = {
        "edges": edge_count,
        "components": len(components),
        "singletons": sizes.count(1),
        "largest_component": sizes[0],
        "largest_fraction": sizes[0] / len(pairs),
        "top10_component_sizes": sizes[:10],
        "largest_component_curated": sum(
            pairs[p]["final_status"] == "CANDIDATE"
            for p in largest
        ),
        "largest_component_high_confidence": sum(
            pairs[p]["high_confidence"] == "1"
            for p in largest
        )
    }

    print(
        "IDIST_COMPONENTS",
        threshold,
        json.dumps(results[str(threshold)]),
        flush=True
    )

write(
    OUT / "component_statistics.csv",
    component_rows,
    list(component_rows[0])
)

write(
    OUT / "component_membership.csv",
    member_rows,
    list(member_rows[0])
)

# ==========================================
# 6. Summary
# ==========================================

summary = {
    "stage": "V3-08E1_IDIST_COMPONENT_ANALYSIS",
    "physical_pairs": len(pairs),
    "failure_summary": failure_summary,
    "pair_embedding_coverage": dict(coverage_counts),
    "coverage_by_cohort": [
        {
            "final_status": k[0],
            "high_confidence": k[1],
            "embedding_coverage_status": k[2],
            "count": n
        }
        for k, n in sorted(coverage_by_cohort.items())
    ],
    "idist_component_sensitivity": results,
    "missing_embeddings_recovered": False,
    "integrated_sequence_clustering_completed": False,
    "split_completed": False,
    "training_eligibility_modified": False,
    "input_summary_hashes": {
        "idist": sha(RUN / "summary.json"),
        "sequence": sha(SEQ / "summary.json")
    },
    "output_hashes": {
        p.name: sha(p)
        for p in OUT.iterdir()
        if p.is_file()
    }
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(
    {
        k: v for k, v in summary.items()
        if k != "output_hashes"
    },
    indent=2
))

print("V3-08E1_COMPUTATION_COMPLETE")
