"""Independent recomputation of key results from the raw ZIP, without any notebook code."""
import csv, io, json, zipfile, hashlib, statistics, datetime, collections, itertools
from pathlib import Path
R = lambda n: json.loads(Path(f"results/{n}.json").read_text())
z = zipfile.ZipFile("data/gmp_data_2026-09-28_17-28-57.csv.zip")
f = io.TextIOWrapper(z.open("gmp_data_2026-09-28_17-28-57.csv"), encoding="utf-8", newline="")
rd = csv.reader(f); H = next(rd); pos = {c: i for i, c in enumerate(H)}
G = ["GAD7_nervous","GAD7_worry","GAD7_self_control","GAD7_relax","GAD7_restless","GAD7_irritable","GAD7_afraid"]
LV = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
IMP = {"Not difficult at all": 0, "Somewhat difficult": 1, "Very difficult": 2, "Extremely difficult": 3}
import pandas as pd
dd = pd.read_excel("data/Global_Mind_Data_Dictionary.xlsx", sheet_name="Data Dictionary", dtype=str)
mhq = list(dict.fromkeys(dd.loc[dd["Question"].fillna("").str.startswith("Assess your:"), "Column Name (NEW)"]))
n = 0; never = 0; resp = []
for row in rd:
    n += 1
    vals = [row[pos[c]] for c in G]
    if all(v == "N/A" for v in vals): never += 1; continue
    resp.append(row)
ok = []
def check(name, mine, theirs, tol=1e-9):
    good = (abs(mine - theirs) <= tol) if isinstance(mine, float) else mine == theirs
    ok.append(good); print(f"{'OK ' if good else 'XX '} {name}: independent={mine} notebook={theirs}")
check("records", n, R("archive_summary")["records"])
check("never shown", never, R("gad7_scoring")["zeros_vs_missing"]["all seven 'N/A' (never shown): no total"])
check("respondents", len(resp), 4421)
tot = [sum(LV[r[pos[c]]] for c in G) for r in resp]
check("observed zeros", sum(t == 0 for t in tot), R("gad7_scoring")["zeros_vs_missing"]["all seven 'Not at all': observed total 0"])
imp_na = [r[pos["GAD7_impact"]] == "N/A" for r in resp]
check("impact skipped exactly when total 0", all((t == 0) == s for t, s in zip(tot, imp_na)), True)
ex = collections.Counter(r[pos["exercise_freq"]] for r in resp)
check("exercise aliases among respondents", ex["Everyday"] + ex["Several days a week"], R("naive_load")["exercise answers rejected by a strict lookup (GAD-7 respondents)"][0])
# quality flags, independently
sd_flag = [statistics.pstdev([int(r[pos[c]]) for c in mhq]) < 0.2 for r in resp]
def secs(r):
    a = datetime.datetime.strptime(r[pos["start_date_utc"]], "%Y-%m-%d %H:%M:%S"); b = datetime.datetime.strptime(r[pos["submit_data_utc"]], "%Y-%m-%d %H:%M:%S")
    return (b - a).total_seconds()
fast = [secs(r) < 420 for r in resp]; und = [r[pos["understanding"]] == "No" for r in resp]
q = R("quality_flags")
check("MHQ items found", len(mhq), 47)
check("low spread", sum(sd_flag), q["flagged: low spread (SD < 0.2)"]); check("fast", sum(fast), q["flagged: fast (under 7 minutes)"])
check("not understood", sum(und), q["flagged: did not understand"])
anyf = [a or b or c for a, b, c in zip(sd_flag, fast, und)]
check("flagged any", sum(anyf), q["flagged by at least one rule"]); check("flagged >1", sum((a + b + c) > 1 for a, b, c in zip(sd_flag, fast, und)), q["flagged by more than one rule"])
# split, independently
recs = []
for r, t, flag in zip(resp, tot, anyf):
    key = r[pos["start_date_utc"]] + " | " + r[pos["time_to_complete"]]
    rid = r[pos["Repeat identifier"]]; g = rid if rid != "N/A" else key
    h = int(hashlib.sha256(("cs156-a2|" + g).encode()).hexdigest(), 16) % 100
    recs.append({"key": key, "group": g, "h": h, "part": "reserved" if h < 20 else "development", "cal": 20 <= h < 40, "T": t, "primary": not flag,
                 "Q": r[pos["sleep_quality"]], "A": r[pos["sleep_freq"]], "E": {"Everyday": "Every day", "Several days a week": "Few days a week"}.get(r[pos["exercise_freq"]], r[pos["exercise_freq"]]), "S": r[pos["social_freq"]]})
df = pd.DataFrame(recs)
ss = {d["partition"]: d for d in R("split_summary")["table"]}
check("reserved records", int((df.part == "reserved").sum()), ss["reserved"]["records"])
check("development records", int((df.part == "development").sum()), ss["development"]["records"])
check("reserved groups", df[df.part == "reserved"].group.nunique(), ss["reserved"]["groups"])
check("calibration records", int(df.cal.sum()), ss["development"]["conformal_calibration_records"])
man = df[["key", "group", "h", "part", "cal"]].sort_values("key")
text = "record_key,group_key,hash_mod_100,partition,conformal_calibration\n" + "".join(
    f'{k},{g},{h},{p},{c}\n' for k, g, h, p, c in man.itertuples(index=False))
check("manifest SHA-256 (rebuilt from scratch)", hashlib.sha256(text.encode()).hexdigest(), R("split_summary")["manifest_sha256"])
check("primary cohort", int(df.primary.sum()), R("cohort_flow")["primary_cohort"])
dev = df[(df.part == "development") & df.primary]
check("dev primary records", len(dev), 3417)
o = R("ch6_outcome_distribution")["summary"]
check("dev mean", round(dev["T"].mean(), 2), float(o["mean"])); check("dev median", float(dev["T"].median()), float(o["median"]))
check("dev share 0", round((dev["T"] == 0).mean(), 4), float(o["share with total 0"]))
grad = pd.read_csv("results/ch6_gradients.csv")
for col, f_ in [("Q", "sleep_quality"), ("A", "sleep_freq"), ("E", "exercise_freq"), ("S", "social_freq")]:
    mine = dev.groupby(col)["T"].mean(); theirs = grad[grad.factor == f_].set_index("level")["mean"]
    theirs.index = theirs.index.astype(str)
    check(f"gradient means {f_}", max(abs(mine[k] - theirs[k]) for k in theirs.index) < 1e-12, True)
enough = df.A.isin(["All of the time", "Most of the time"])
check("discordant whole cohort", (int((enough & df.Q.isin(["1","2","3"])).sum()), int((~enough & df.Q.isin(["7","8","9"])).sum())), (209, 208))
denough = dev.A.isin(["All of the time", "Most of the time"])
check("discordant dev", (int((denough & dev.Q.isin(["1","2","3"])).sum()), int((~denough & dev.Q.isin(["7","8","9"])).sum())), tuple(R("ch6_sleep_grid")["discordant_development_primary"].values()))
ps = df.groupby(["Q","A","E","S"]).size(); check("whole cohort profiles / 20+", (len(ps), int((ps >= 20).sum())), (570, 49))
dps = dev.groupby(["Q","A","E","S"]).size(); check("dev profiles / singletons", (len(dps), int((dps == 1).sum())), (544, 103))
# ceiling, independently via pandas variance
dev = dev.assign(p=dev.Q + dev.A + dev.E + dev.S)
within = dev.groupby("p")["T"].apply(lambda s: ((s - s.mean()) ** 2).sum()).sum()
c8 = R("ch8_ceiling")
check("plug-in ceiling", round(1 - within / ((dev["T"] - dev["T"].mean()) ** 2).sum(), 10), round(c8["plug_in"], 10))
check("corrected ceiling", round(1 - (within / (len(dev) - dev.p.nunique())) / dev["T"].var(ddof=1), 10), round(c8["corrected"], 10))
# floor and lookup MAE from the saved folds, independently
folds = pd.read_parquet("results/folds.parquet"); folds = folds[folds.record_key.isin(dev.key)]
d = dev.set_index("key"); errs_f, errs_c = collections.defaultdict(list), collections.defaultdict(list); meds = set()
for (rep, k), part in folds.groupby(["repeat", "outer_fold"]):
    tr = d.loc[folds[(folds.repeat == rep) & (folds.outer_fold != k)].record_key]; te = d.loc[part.record_key]
    med = float(tr["T"].median()); meds.add(med); pm = tr.groupby("p")["T"].median()
    for key, row in te.iterrows():
        errs_f[key].append(abs(row["T"] - med))
        if row["p"] in pm.index: errs_c[key].append((abs(row["T"] - med), abs(row["T"] - pm[row["p"]])))
b = R("ch8_bracket")
check("training medians", sorted(meds), [5.0])
check("floor MAE all", round(sum(sum(v) / len(v) for v in errs_f.values()) / len(errs_f), 10), round(b["floor_all"]["estimate"], 10))
check("lookup MAE matched", round(sum(sum(x[1] for x in v) / len(v) for v in errs_c.values()) / len(errs_c), 10), round(b["lookup_matched"]["estimate"], 10))
# optimistic side of the MAE bracket: each matched record against its profile's median among the matched records
mt = d.loc[sorted(errs_c)]; by_p = collections.defaultdict(list)
for t, p in zip(mt["T"], mt["p"]): by_p[p].append(t)
check("optimistic in-sample MAE matched", round(sum(abs(t - statistics.median(by_p[p])) for t, p in zip(mt["T"], mt["p"])) / len(mt), 10),
      round(b["optimistic_in_sample_matched"], 10))
check("folds never split a group", int(folds.groupby(["repeat", "group_key"]).outer_fold.nunique().max()), 1)
check("no reserved key in folds", bool(folds.record_key.isin(df[df.part == "reserved"].key).any()), False)
print(f"\n{sum(ok)} of {len(ok)} independent checks agree with the notebook.")
