"""Check the published fold-1 test CSV against the scored split and scorecard.

    python3 tools/check_test_read.py   # needs NumPy, no weights, audio or training caches

Recomputes the point estimates, recordist bootstrap and spreads from the saved predictions, using counts and
sums over (recordist, species) instead of resampling whole rows. Values in the CSV carry four decimal places;
the scorecard rounds point estimates and interval ends to three. The checks allow the sum of those roundings.
Across-outing correlations need predictions from the place/date/hour control, which the CSV does not hold.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/final_test"
sys.path.insert(0, str(ROOT / "data"))
from create_splits import people  # noqa: E402

MODELS = ("B1", "B2", "TW23")
CRICKETS = {"Gryllidae", "Trigonidiidae", "Gryllotalpidae"}
BANDS = [(-np.inf, 12, "<12"), (12, 16, "12-16"), (16, 20, "16-20"), (20, 24, "20-24"),
         (24, 28, "24-28"), (28, 32, "28-32"), (32, np.inf, ">=32")]


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def unique(rows, name):
    by = {r["recording_id"]: r for r in rows}
    need(len(by) == len(rows), f"{name} repeats a recording")
    return by


def verify_rows(rows, scored, splits, records):
    """Test membership, metadata and one-to-one mapping of recordist codes to the split's people."""
    pred = unique(rows, "test prediction table")
    score = unique(scored, "scored split")
    split = unique(splits, "split")
    raw = unique(records, "records")
    want = {k for k, r in score.items() if r["split"] == "test"}
    need(set(pred) == want, "prediction ids differ from the scored test split")
    labels = people({r["recordist"] for r in records if r["eligible"] == "True"}, quiet=True)
    by_code, by_person, sides = defaultdict(set), defaultdict(set), defaultdict(set)
    for rid, r in pred.items():
        need(rid in raw and rid in split and split[rid]["split"] == "test", f"{rid}: not a test recording")
        source = raw[rid]
        need(r["y"] and float(r["y"]) == float(source["temperature_c"]), f"{rid}: temperature label differs")
        need(all(r[k] == source[k] for k in ("species", "genus", "family")), f"{rid}: taxonomy differs")
        need(np.isfinite([float(r[k]) for k in ("y", *MODELS)]).all(), f"{rid}: non-finite temperature")
        rank, probability = int(r["rank_true_species"]), float(r["NZ4_top1_probability"])
        need(0 <= rank < 203 and 0 <= probability <= 1, f"{rid}: invalid rank or probability")
        need((rank == 0) == (r["species"] == r["NZ4_top1"]), f"{rid}: rank and name disagree")
        person = labels[source["recordist"]]
        by_code[r["recordist"]].add(person)
        by_person[person].add(r["recordist"])
    need(all(len(v) == 1 for v in by_code.values()) and all(len(v) == 1 for v in by_person.values()),
         "recordist code and person labels differ")
    for rid, r in split.items():
        if r["split"] in {"train", "val", "test"}:
            sides[labels[raw[rid]["recordist"]]].add(r["split"])
    need(all(len(v) == 1 for v in sides.values()), "a person appears on more than one side of fold-1")


def codes(rows, field):
    labels = {}
    return np.array([labels.setdefault(r[field], len(labels)) for r in rows], dtype=int)


def sums(values, ri, si, nr, ns):
    out = np.zeros((nr, ns))
    np.add.at(out, (ri, si), values)
    return out


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def mean_present(a, b):
    """The mean over the nonempty species of their means, for each draw."""
    return divide(divide(a, b).sum(axis=1), (b != 0).sum(axis=1))


def estimates(rows, n_boot):
    ri, si = codes(rows, "recordist"), codes(rows, "species")
    nr, ns = ri.max() + 1, si.max() + 1
    agg = lambda x: sums(x, ri, si, nr, ns)  # noqa: E731
    count = agg(np.ones(len(rows)))
    # The first row gives the point estimate; the remaining rows give counts of each recordist in each draw.
    rng = np.random.default_rng(0)
    draws = rng.integers(0, nr, size=(n_boot, nr))
    weights = np.vstack((np.ones(nr), np.stack([np.bincount(d, minlength=nr) for d in draws])))
    n = weights @ count
    y = np.array([float(r["y"]) for r in rows])
    sy, sy2 = weights @ agg(y), weights @ agg(y * y)
    keep = n >= 3
    var = np.where(keep, sy2 - divide(sy * sy, n), 0).sum(axis=1)

    def means(vals):
        per_cell = agg(vals)
        per_species = weights @ per_cell
        return ((per_species.sum(axis=1) / n.sum(axis=1)),
                mean_present(per_species, n),
                weights @ (per_cell.sum(axis=1) / count.sum(axis=1)) / nr)

    temperature = {}
    for m in MODELS:
        p = np.array([float(r[m]) for r in rows])
        pooled, species, recordist = means(np.abs(p - y))
        sp, syp = weights @ agg(p), weights @ agg(y * p)
        cov = np.where(keep, syp - divide(sy * sp, n), 0).sum(axis=1)
        slope = np.divide(cov, var, out=np.full_like(cov, np.nan), where=var > 1e-9)
        temperature[m] = dict(pooled_mae=pooled, species_mae=species, recordist_mae=recordist,
                              within_species_slope=slope)
    temperature["delta"] = {f"TW23 - {m}": {k: v - temperature[m][k] for k, v in temperature["TW23"].items()}
                            for m in ("B2", "B1")}
    ranks = np.array([int(r["rank_true_species"]) for r in rows])
    top1, species_top1, recordist_top1 = means(ranks == 0)
    naming = {"NZ4": dict(top1=top1, species_top1=species_top1, recordist_top1=recordist_top1,
                           top5=means(ranks < 5)[0])}
    return temperature, naming


def intervals(v):
    low, high = np.nanpercentile(v[1:], (2.5, 97.5))
    return {"value": v[0], "ci": [low, high]}


def spread(v):
    return dict(units=len(v), best=min(v), p10=np.percentile(v, 10), median=np.median(v), worst=max(v))


def grouped(rows, field, values, minimum):
    groups = defaultdict(list)
    for r, v in zip(rows, values):
        groups[r[field]].append(v)
    return [np.mean(v) for v in groups.values() if len(v) >= minimum]


def spreads(rows):
    hit = [int(r["rank_true_species"]) == 0 for r in rows]
    named = grouped(rows, "species", hit, 5)
    out = {"naming_per_species_5plus": spread(named),
           "naming_per_species_20plus": spread(grouped(rows, "species", hit, 20)),
           "naming_species_at_85_5plus": sum(v >= 0.85 for v in named)}
    y = np.array([float(r["y"]) for r in rows])
    err = {m: np.array([float(r[m]) for r in rows]) - y for m in MODELS}
    for label in ("recordist", "species"):
        out[f"temperature_per_{label}_5plus"] = {m: spread(grouped(rows, label, np.abs(e), 5))
                                                for m, e in err.items()}
    out["TW23_error_quantiles"] = {str(q): np.percentile(np.abs(err["TW23"]), q) for q in (50, 75, 90, 95, 100)}
    out["bands"] = []
    for lo, hi, label in BANDS:
        keep = (y >= lo) & (y < hi)
        if keep.any():
            out["bands"].append({"band": label, "recordings": int(keep.sum()),
                                 "recordists": len({r["recordist"] for r, k in zip(rows, keep) if k}),
                                 **{m: np.abs(e[keep]).mean() for m, e in err.items()},
                                 "TW23_signed": err["TW23"][keep].mean()})
    return out


class Check:
    def __init__(self):
        self.n = 0
        self.errors = []

    def compare(self, got, want, path, tol):
        if isinstance(got, dict):
            for k, v in got.items():
                self.compare(v, want[k], f"{path}/{k}", tol)
        elif isinstance(got, list):
            need(len(got) == len(want), f"{path}: different list length")
            for i, (g, w) in enumerate(zip(got, want)):
                self.compare(g, w, f"{path}/{i}", tol)
        else:
            self.n += 1
            if isinstance(got, (float, np.floating)):
                ok = abs(got - want) <= tol if want is not None else not np.isfinite(got)
            else:
                ok = got == want
            if not ok:
                self.errors.append(f"{path}: {got} vs {want}")


def check_scores(rows, score):
    largest = Counter(r["recordist"] for r in rows).most_common(1)[0]
    subsets = {"all": rows, "without the largest recordist": [r for r in rows if r["recordist"] != largest[0]],
               "crickets": [r for r in rows if r["family"] in CRICKETS],
               "tree crickets": [r for r in rows if r["genus"] == "Oecanthus"],
               "katydids": [r for r in rows if r["family"] == "Tettigoniidae"],
               "grasshoppers": [r for r in rows if r["family"] == "Acrididae"]}
    check = Check()
    check.compare(largest[1], score["largest_recordist_recordings"], "largest", 0)
    need(score["boot"] == 2000 and score["boot_unit"] == "recordist", "bootstrap protocol differs")
    for name, sub in subsets.items():
        temperature, naming = estimates(sub, score["boot"])
        want = score[name]
        check.compare({"n_recordings": len(sub), "n_recordists": len({r["recordist"] for r in sub}),
                       "n_species": len({r["species"] for r in sub})}, want, name, 0)
        t = {m: {k: intervals(v) for k, v in got.items()} for m, got in temperature.items() if m != "delta"}
        t["delta"] = {m: {k: intervals(v) for k, v in got.items()} for m, got in temperature["delta"].items()}
        check.compare(t, want["temperature"], name + "/temperature", 0.0007)
        if "naming" in want:
            check.compare({m: {k: intervals(v) for k, v in got.items()} for m, got in naming.items()},
                          want["naming"], name + "/naming", 0.00051)
    check.compare(spreads(rows), score["spread"], "spread", 0.000051)
    return check


def main():
    rows = table(HERE / "test_predictions.csv")
    score = json.loads((HERE / "scores.json").read_text())
    verify_rows(rows, table(ROOT / "data/splits/scored/exp1_fold1.csv"),
                table(ROOT / "data/splits/exp1_fold1.csv"), table(ROOT / "data/records.csv"))
    result = check_scores(rows, score)
    for e in result.errors:
        print(e, file=sys.stderr)
    print(f"{len(rows)} scored test recordings; {result.n - len(result.errors)}/{result.n} scorecard values match")
    print("Across-outing correlations not checked: the CSV lacks the control's predictions.")
    return bool(result.errors)


if __name__ == "__main__":
    sys.exit(main())
