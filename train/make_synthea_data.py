"""
Synthea EHR-to-NLI dataset builder for VeriFact Milestone 4.

Reads real Synthea CSV exports (patients, encounters, conditions, medications,
observations, procedures) from --synthea_dir and builds:
  1. Encounter-level clinical premise notes grounded 100% in actual Synthea rows.
  2. Balanced 3-way NLI pairs (ENTAILED, CONTRADICTED, UNSUPPORTED) derived strictly
     from those Synthea records (including dosage perturbations, stopped-medication
     traps, lab-value shifts, and cross-patient unsupported entities).
  3. Patient-level train/val split so no patient leaks across splits.

Benchmark drugs from benchmarks/benchmark_m3.py are excluded so the 40-claim
evaluation remains strictly held-out on unseen drug names.

Usage:
    python train/make_synthea_data.py --synthea_dir data/synthea --out data
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Disjointness guard: never emit claims containing benchmark drugs
BENCH_DRUGS = {
    "metoprolol", "aspirin", "atorvastatin", "prednisone", "ceftriaxone", "ciprofloxacin",
    "insulin", "glargine", "lispro", "clopidogrel", "alteplase", "warfarin", "metformin",
    "vancomycin", "semaglutide", "amiodarone", "solu-medrol", "duoneb",
}

DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(MG|MCG|G|ML|UNT|MEQ|%)\b", re.IGNORECASE)


def contains_bench_drug(text: str) -> bool:
    low = text.lower()
    return any(d in low for d in BENCH_DRUGS)


def clean_snomed(text: str) -> str:
    return re.sub(r"\s*\((disorder|finding|procedure|situation|regime/therapy)\)\s*$", "", text.strip(), flags=re.I)


def parse_date(dt_str: str) -> str:
    return dt_str[:10] if dt_str else ""


def calc_age(birthdate: str, ref_date: str) -> Optional[int]:
    if not birthdate or not ref_date:
        return None
    try:
        b = datetime.strptime(birthdate[:10], "%Y-%m-%d")
        r = datetime.strptime(ref_date[:10], "%Y-%m-%d")
        return max(0, (r - b).days // 365)
    except ValueError:
        return None


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def perturb_med_dose(med_desc: str, rng: random.Random) -> Optional[str]:
    """Perturb a numeric dosage in a real RxNorm medication string."""
    m = DOSE_RE.search(med_desc)
    if not m:
        return None
    orig_val = float(m.group(1))
    unit = m.group(2)
    factor = rng.choice([0.25, 0.5, 2.0, 4.0])
    new_val = orig_val * factor
    if new_val == orig_val or new_val <= 0:
        new_val = orig_val + 10.0
    new_str = str(int(new_val)) if new_val.is_integer() else f"{new_val:.2f}".rstrip("0").rstrip(".")
    return med_desc[:m.start()] + f"{new_str} {unit}" + med_desc[m.end():]


def perturb_numeric(val_str: str, rng: random.Random) -> Optional[str]:
    try:
        orig = float(val_str)
    except ValueError:
        return None
    factor = rng.choice([0.5, 0.7, 1.4, 2.0])
    new_val = orig * factor
    if abs(new_val - orig) < 1e-6:
        new_val = orig + 5.0
    if "." in val_str:
        dec = min(2, len(val_str.split(".")[1]))
        return f"{new_val:.{dec}f}"
    return str(int(round(new_val)))


def build_synthea_dataset(
    synthea_dir: Path,
    max_encounters: int = 2500,
    seed: int = 13,
    val_frac: float = 0.15,
) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)

    patients = {r["Id"]: r for r in load_csv(synthea_dir / "patients.csv")}
    encounters = load_csv(synthea_dir / "encounters.csv")
    meds_by_enc = defaultdict(list)
    conds_by_enc = defaultdict(list)
    obs_by_enc = defaultdict(list)
    procs_by_enc = defaultdict(list)

    all_med_descs = set()
    all_cond_descs = set()
    all_proc_descs = set()
    all_obs_samples = []

    for r in load_csv(synthea_dir / "medications.csv"):
        if contains_bench_drug(r["DESCRIPTION"]):
            continue
        meds_by_enc[r["ENCOUNTER"]].append(r)
        all_med_descs.add(r["DESCRIPTION"].strip())

    for r in load_csv(synthea_dir / "conditions.csv"):
        desc = clean_snomed(r["DESCRIPTION"])
        if not desc or contains_bench_drug(desc):
            continue
        conds_by_enc[r["ENCOUNTER"]].append({**r, "CLEAN_DESC": desc})
        all_cond_descs.add(desc)

    for r in load_csv(synthea_dir / "observations.csv"):
        if r["CATEGORY"] not in ("laboratory", "vital-signs"):
            continue
        if r["TYPE"] != "numeric" or not r["VALUE"]:
            continue
        obs_by_enc[r["ENCOUNTER"]].append(r)
        if len(all_obs_samples) < 2000:
            all_obs_samples.append((r["DESCRIPTION"].strip(), r["VALUE"].strip(), r["UNITS"].strip()))

    for r in load_csv(synthea_dir / "procedures.csv"):
        desc = clean_snomed(r["DESCRIPTION"])
        if not desc or contains_bench_drug(desc):
            continue
        procs_by_enc[r["ENCOUNTER"]].append({**r, "CLEAN_DESC": desc})
        all_proc_descs.add(desc)

    med_pool = sorted(all_med_descs)
    cond_pool = sorted(all_cond_descs)
    proc_pool = sorted(all_proc_descs)

    # Filter encounters with meaningful clinical content
    rich_encounters = [
        e for e in encounters
        if (len(meds_by_enc[e["Id"]]) >= 1 or len(conds_by_enc[e["Id"]]) >= 1)
        and (len(obs_by_enc[e["Id"]]) + len(procs_by_enc[e["Id"]]) + len(meds_by_enc[e["Id"]]) >= 2)
    ]
    rng.shuffle(rich_encounters)
    rich_encounters = rich_encounters[:max_encounters]

    # Patient-level split to guarantee zero patient leakage
    patient_ids = sorted({e["PATIENT"] for e in rich_encounters})
    rng.shuffle(patient_ids)
    n_val_patients = max(1, int(len(patient_ids) * val_frac))
    val_patients = set(patient_ids[:n_val_patients])

    enc_class_alternatives = ["inpatient", "ambulatory", "outpatient", "emergency", "urgentcare", "snf"]

    train_rows, val_rows = [], []

    for enc in rich_encounters:
        eid = enc["Id"]
        pid = enc["PATIENT"]
        pat = patients.get(pid, {})
        age = calc_age(pat.get("BIRTHDATE", ""), enc["START"])
        gender = "female" if pat.get("GENDER") == "F" else "male" if pat.get("GENDER") == "M" else "patient"
        enc_class = enc["ENCOUNTERCLASS"].strip()
        enc_desc = clean_snomed(enc["DESCRIPTION"])
        start_d = parse_date(enc["START"])
        stop_d = parse_date(enc["STOP"])

        meds = meds_by_enc[eid][:6]
        conds = conds_by_enc[eid][:5]
        obs = obs_by_enc[eid][:6]
        procs = procs_by_enc[eid][:4]

        # Build clinical premise purely from Synthea fields
        parts = []
        age_str = f"{age}-year-old " if age is not None else ""
        parts.append(
            f"{age_str}{gender} seen for {enc_class} encounter ({enc_desc}) from {start_d} to {stop_d}."
        )
        if enc.get("REASONDESCRIPTION"):
            parts.append(f"Primary encounter reason: {clean_snomed(enc['REASONDESCRIPTION'])}.")

        if conds:
            parts.append("Diagnoses documented: " + "; ".join(c["CLEAN_DESC"] for c in conds) + ".")

        active_meds = []
        stopped_meds = []
        for m in meds:
            m_desc = m["DESCRIPTION"].strip()
            m_start = parse_date(m["START"])
            m_stop = parse_date(m["STOP"])
            reason = f" for {clean_snomed(m['REASONDESCRIPTION'])}" if m.get("REASONDESCRIPTION") else ""
            if m_stop and m_stop <= stop_d:
                stopped_meds.append((m_desc, m_start, m_stop, reason))
            else:
                active_meds.append((m_desc, m_start, reason))

        if active_meds:
            med_strs = [f"{d} (started {s}{r})" for d, s, r in active_meds]
            parts.append("Active medications: " + "; ".join(med_strs) + ".")
        if stopped_meds:
            stop_strs = [f"{d} (discontinued on {st}{r})" for d, _, st, r in stopped_meds]
            parts.append("Discontinued medications: " + "; ".join(stop_strs) + ".")

        if obs:
            obs_strs = [
                f"{o['DESCRIPTION'].strip()} {o['VALUE'].strip()} {o['UNITS'].strip()}".strip()
                for o in obs
            ]
            parts.append("Clinical observations and labs: " + "; ".join(obs_strs) + ".")

        if procs:
            parts.append("Procedures performed: " + "; ".join(p["CLEAN_DESC"] for p in procs) + ".")

        premise = " ".join(parts)
        if contains_bench_drug(premise):
            continue

        # Generate grounded ENTAILED, CONTRADICTED, UNSUPPORTED claims
        pairs = []

        # --- ENTAILED ---
        ent_candidates = []
        for d, _, _ in active_meds:
            ent_candidates.append(f"The patient was prescribed {d}.")
        for d, _, st, _ in stopped_meds:
            ent_candidates.append(f"{d} was discontinued on {st}.")
        for c in conds:
            ent_candidates.append(f"The patient has a documented diagnosis of {c['CLEAN_DESC']}.")
        for o in obs:
            u = f" {o['UNITS'].strip()}" if o["UNITS"].strip() else ""
            ent_candidates.append(f"The recorded {o['DESCRIPTION'].strip()} was {o['VALUE'].strip()}{u}.")
        for p in procs:
            ent_candidates.append(f"The patient underwent {p['CLEAN_DESC']}.")
        ent_candidates.append(f"This was a {enc_class} clinical encounter.")

        rng.shuffle(ent_candidates)
        for h in ent_candidates[:2]:
            pairs.append(("ENTAILED", h))

        # --- CONTRADICTED ---
        con_candidates = []
        for d, _, _ in active_meds:
            perturbed = perturb_med_dose(d, rng)
            if perturbed and perturbed != d:
                con_candidates.append(f"The patient was prescribed {perturbed}.")
            con_candidates.append(f"{d} was discontinued during this encounter.")
        for d, _, _, _ in stopped_meds:
            con_candidates.append(f"The patient was continued on {d} as an active medication.")
        for o in obs:
            nv = perturb_numeric(o["VALUE"].strip(), rng)
            if nv and nv != o["VALUE"].strip():
                u = f" {o['UNITS'].strip()}" if o["UNITS"].strip() else ""
                con_candidates.append(f"The recorded {o['DESCRIPTION'].strip()} was {nv}{u}.")
        other_classes = [c for c in enc_class_alternatives if c != enc_class]
        if other_classes:
            con_candidates.append(f"This was a {rng.choice(other_classes)} clinical encounter.")

        rng.shuffle(con_candidates)
        for h in con_candidates[:2]:
            pairs.append(("CONTRADICTED", h))

        # --- UNSUPPORTED ---
        enc_med_set = {m["DESCRIPTION"].strip() for m in meds}
        enc_cond_set = {c["CLEAN_DESC"] for c in conds}
        enc_proc_set = {p["CLEAN_DESC"] for p in procs}
        enc_obs_set = {o["DESCRIPTION"].strip() for o in obs}

        uns_candidates = []
        for _ in range(3):
            if med_pool:
                rm = rng.choice(med_pool)
                if rm not in enc_med_set:
                    uns_candidates.append(f"The patient was prescribed {rm}.")
            if cond_pool:
                rc = rng.choice(cond_pool)
                if rc not in enc_cond_set:
                    uns_candidates.append(f"The patient has a documented diagnosis of {rc}.")
            if proc_pool:
                rp = rng.choice(proc_pool)
                if rp not in enc_proc_set:
                    uns_candidates.append(f"The patient underwent {rp}.")
            if all_obs_samples:
                ro_desc, ro_val, ro_unit = rng.choice(all_obs_samples)
                if ro_desc not in enc_obs_set:
                    u = f" {ro_unit}" if ro_unit else ""
                    uns_candidates.append(f"The recorded {ro_desc} was {ro_val}{u}.")

        rng.shuffle(uns_candidates)
        seen_uns = set()
        for h in uns_candidates:
            if h not in seen_uns and len(seen_uns) < 2:
                seen_uns.add(h)
                pairs.append(("UNSUPPORTED", h))

        target = val_rows if pid in val_patients else train_rows
        for label, hyp in pairs:
            if not contains_bench_drug(hyp):
                target.append({
                    "note_id": f"synthea_{eid[:8]}",
                    "patient_id": pid,
                    "premise": premise,
                    "hypothesis": hyp,
                    "label": label,
                })

    rng.shuffle(train_rows)
    return train_rows, val_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthea_dir", default="data/synthea", help="Directory containing Synthea CSV files")
    ap.add_argument("--max_encounters", type=int, default=2500)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    train_rows, val_rows = build_synthea_dataset(
        synthea_dir=Path(a.synthea_dir),
        max_encounters=a.max_encounters,
        seed=a.seed,
        val_frac=a.val_frac,
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} pairs  {dict(Counter(r['label'] for r in rows))}")

    print("\nSample Synthea-derived pairs:")
    rng = random.Random(a.seed)
    for r in rng.sample(train_rows, min(5, len(train_rows))):
        print(f"  [{r['label']}] {r['hypothesis']}")
    print(f"\nWrote {out}/train.jsonl and {out}/val.jsonl")


if __name__ == "__main__":
    main()
