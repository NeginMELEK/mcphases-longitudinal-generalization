#!/usr/bin/env python3
r"""Offline, aggregate-only POST HOC mcPHASES reviewer sensitivity analysis.

Run --self-test first. Then run on the user's own computer:
  python mcphases_revision_sensitivity.py --data "D:\New paper\mcphases" \
    --frozen "D:\New paper\frozen_analysis_20261008_192018"

Requires the unchanged bundled mcphases_frozen_analysis.py and its dependencies.
Does NOT call the original main(), refit the original core model, regenerate
confirmatory Round-2 predictions, overwrite previous results, or access a network.

New analysis fixed before execution: Ridge using HR median/IQR only; the EXACT
original HR+steps seven-prior-day eligible rows; original weights/preprocessing,
five participant-grouped folds, alpha grid, selection objective and tie rule.
All four final HR-only pipelines freeze before any Round-2 scoring. No model or
feature choice depends on Round 2. All new analyses and 95% CIs are exploratory.

R1 core and feature-free OOF MAEs are read from retained aggregate outputs.
Fold-specific median and log-intercept constants are computed from R1 fold
training data only. New HR-only OOF scores are DEVELOPMENT diagnostics: the
same CV selects alpha, so these are not nested/unbiased internal validation.

Old core row predictions were not retained. Therefore paired CIs comparing the
old core with HR-only cannot be recovered here: only matched-row POINT changes
are exported. Never infer such differences from marginal confidence intervals.

Only aggregate CSVs, code, settings and file hashes leave RAM. No participant
IDs, per-person tables, hormone trajectories, predictions or fitted models are
saved. The raw dataset and all previous outputs are read-only.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import warnings
import zipfile

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

SOURCE_SHA256 = "ad8f7bd2962688219842d34a3dc35994dc29434f2164a3ff15bd17b634a0bfb7"
SEED = 20261008
NBOOT = 10000
HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "mcphases_frozen_analysis.py"


class RevisionStop(Exception):
    """Only fixed, non-participant-bearing error messages use this type."""


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_original():
    if not MODULE_PATH.is_file() or sha256(MODULE_PATH) != SOURCE_SHA256:
        raise RevisionStop("Bundled original module is missing or changed. Re-extract the supplied ZIP.")
    spec = importlib.util.spec_from_file_location("mcphases_original_readonly", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load_original()
np, pd = F.np, F.pd


class Reference:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.z = None
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self.z = zipfile.ZipFile(self.path)
        elif not self.path.is_dir():
            raise RevisionStop("Completed frozen-analysis folder/ZIP was not found. Check --frozen.")

    def raw(self, name):
        if self.z:
            matches = [n for n in self.z.namelist() if not n.endswith("/") and Path(n).name == name]
            if len(matches) != 1:
                raise RevisionStop("A required reference file is missing or ambiguous.")
            return self.z.read(matches[0])
        p = self.path / name
        if not p.is_file():
            raise RevisionStop("A required file is missing from the completed frozen-analysis folder.")
        return p.read_bytes()

    def csv(self, name):
        return pd.read_csv(io.BytesIO(self.raw(name)))

    def manifest(self):
        return json.loads(self.raw("run_manifest.json"))

    def snapshot(self):
        if self.z:
            return {self.path.name: sha256(self.path)}
        return {str(p.relative_to(self.path)): sha256(p)
                for p in sorted(self.path.rglob("*")) if p.is_file()}

    def close(self):
        if self.z:
            self.z.close()


def csv_out(rows, path):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    forbidden = {"id", "_id", "_r", "_d", "participant_id", "subject_id", "y",
                 "prediction", "predictions", "pred", "timestamp", "day_in_study"}
    if any(str(c).lower() in forbidden for c in df.columns):
        raise RevisionStop("Aggregate-output guard rejected a row-level column.")
    F.atomic_csv(df, Path(path))


def selected_row(df, experiment, target, variant):
    selected = df["selected"].astype(str).str.lower().isin(["true", "1"])
    at = ((df.experiment == experiment) & (df.target == target) &
          (df.variant == variant) & selected)
    if int(at.sum()) != 1:
        raise RevisionStop("The reference does not contain one selected setting per required analysis.")
    return df.loc[at].iloc[0]


def log_intercept(y, ids):
    p = float(np.maximum(0.0, np.expm1(np.average(np.log1p(y), weights=F.weights(ids)))))
    if not np.isfinite(p):
        raise RevisionStop("Nonfinite training-derived intercept.")
    return p


def fold_constants(train, mapping):
    ids = train._id.to_numpy()
    y = train.y.to_numpy(float)
    fold = np.array([mapping[p] for p in ids])
    preds = {"constant_median": np.full(len(y), np.nan),
             "intercept_only_log": np.full(len(y), np.nan)}
    counts = []
    for k in range(5):
        tr, va = fold != k, fold == k
        if not tr.any() or not va.any() or set(ids[tr]) & set(ids[va]):
            raise RevisionStop("Invalid or overlapping participant-grouped fold.")
        preds["constant_median"][va] = F.wmedian(y[tr], ids[tr])
        preds["intercept_only_log"][va] = log_intercept(y[tr], ids[tr])
        counts.append(dict(fold=k, train_days=int(tr.sum()), validation_days=int(va.sum()),
                           train_participants=len(set(ids[tr])),
                           validation_participants=len(set(ids[va])), participant_overlap=0))
    if not all(np.isfinite(p).all() for p in preds.values()):
        raise RevisionStop("Incomplete R1 baseline OOF predictions.")
    return preds, counts


def metric_rows(data, predictions, stage, experiment, target, nboot=NBOOT):
    ids, y = data._id.to_numpy(), data.y.to_numpy(float)
    n = len(set(ids))
    mult = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=nboot)
    rows, stats, boots = [], {}, {}
    for name, pred in predictions.items():
        pred = np.asarray(pred, dtype=float)
        if len(pred) != len(y) or not np.isfinite(pred).all() or (pred < 0).any():
            raise RevisionStop("Invalid prediction in aggregate evaluation.")
        summary = F.summaries(y, pred, ids)
        point = F.from_summaries(summary, np.ones((1, n)))
        boot = F.from_summaries(summary, mult)
        stats[name], boots[name] = point, boot
        for metric, value in point.items():
            lo, hi, valid = F.interval(boot[metric], .95)
            rows.append(dict(stage=stage, experiment=experiment, target=target, estimator=name,
                             metric=metric, value=float(value[0]), CI_level=.95, CI_low=lo,
                             CI_high=hi, valid_bootstrap_draws=valid,
                             participants=n, days=len(y), analysis_role="posthoc_descriptive"))
        corrs = summary[:, 8]
        corrs = corrs[np.isfinite(corrs)]
        for metric, value in [("Spearman_included_participants", len(corrs)),
                              ("Spearman_excluded_participants", n - len(corrs)),
                              ("median_within_participant_Spearman", float(np.median(corrs)) if len(corrs) else np.nan)]:
            rows.append(dict(stage=stage, experiment=experiment, target=target, estimator=name,
                             metric=metric, value=float(value), participants=n, days=len(y),
                             analysis_role="posthoc_descriptive"))
    comparisons = []
    if "HR_only_Ridge" in predictions:
        for base in ["constant_median", "intercept_only_log"]:
            diff = boots[base]["PB_MAE"] - boots["HR_only_Ridge"]["PB_MAE"]
            lo, hi, valid = F.interval(diff, .95)
            improvement = float(stats[base]["PB_MAE"][0] - stats["HR_only_Ridge"]["PB_MAE"][0])
            comparisons.append(dict(stage=stage, experiment=experiment, target=target,
                                    comparison=base + "_minus_HR_only_MAE", improvement=improvement,
                                    CI_level=.95, CI_low=lo, CI_high=hi,
                                    valid_bootstrap_draws=valid, participants=n, days=len(y),
                                    inference="exploratory; conditional on fitted pipelines"))
    return rows, comparisons


def make_cohorts(targets, members, daily):
    only = members["R1"] - members["R2"]
    roster_ok = (len(members["R1"]) == 42 and len(members["R2"]) == 20 and
                 len(members["R1"] & members["R2"]) == 20 and len(only) == 22)
    counts, cohorts, hist = [], {}, {}
    for target, data in targets.items():
        a = F.histories(daily, data, F.DAILY_CORE)
        keep = np.isfinite(a).all(axis=(1, 2))
        cohorts[target], hist[target] = data.loc[keep].reset_index(drop=True), a[keep]
        for label, rr, ids, ndays, npeople in [
            ("R1_all", "R1", members["R1"], 2981 if target == "LH" else 2980, 41),
            ("R2_all", "R2", members["R2"], 1677, 20),
            ("R1_only", "R1", only, 1451, 22)]:
            d = cohorts[target]
            d = d[(d._r == rr) & d._id.isin(ids)]
            passed = len(d) == ndays and d._id.nunique() == npeople
            counts.append(dict(target=target, cohort=label, days=len(d), participants=d._id.nunique(),
                               expected_days=ndays, expected_participants=npeople,
                               count_gate="PASS" if passed else "FAIL"))
    return cohorts, hist, counts, roster_ok


def require_count_gate(counts, roster_ok):
    if not roster_ok or len(counts) != 6 or any(r["count_gate"] != "PASS" for r in counts):
        raise RevisionStop("Original eligibility/membership counts do not match. No new model fitted.")


def distribution_rows(targets, cohorts):
    rows = []
    for population, tables in [("unique_valid_observed_days", targets), ("frozen_core_eligible_days", cohorts)]:
        for target, data in tables.items():
            for rr in ["R1", "R2"]:
                a = data[data._r == rr]
                y = a.y.to_numpy(float)
                if not len(y):
                    continue
                q = np.quantile(y, [.01, .05, .25, .5, .75, .95, .99])
                rows.append(dict(population=population, target=target, round=rr,
                                 unit="mIU/mL" if target == "LH" else "ng/mL",
                                 days=len(y), participants=a._id.nunique(), zeros=int((y == 0).sum()),
                                 mean=float(y.mean()), SD=float(y.std(ddof=1)),
                                 PB_mean=F.pbmean(y, a._id.to_numpy()), minimum=float(y.min()),
                                 maximum=float(y.max()), **dict(zip(["p01", "p05", "p25", "median", "p75", "p95", "p99"], q))))
    return rows


def fit_hr_only(X, train, mapping):
    from sklearn.exceptions import ConvergenceWarning
    ids, y = train._id.to_numpy(), train.y.to_numpy(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model, cv = F.train(X, y, ids, mapping)
        fold = np.array([mapping[p] for p in ids])
        oof = np.full(len(y), np.nan)
        # Only the NEW HR-only model is refitted to reconstruct its selected OOF.
        for k in range(5):
            tr, va = fold != k, fold == k
            if set(ids[tr]) & set(ids[va]):
                raise RevisionStop("Participant overlap in HR-only OOF reconstruction.")
            oof[va] = F.Pipeline(model.alpha).fit(X[tr], y[tr], ids[tr]).predict(X[va])
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RevisionStop("HR-only convergence warning; analysis incomplete and stopped.")
    chosen = [r for r in cv if r["selected"]]
    if (len(chosen) != 1 or not np.isfinite(oof).all() or
            not np.isclose(F.pbmae(y, oof, ids), chosen[0]["R1_grouped_OOF_PB_MAE"], rtol=1e-10, atol=1e-10)):
        raise RevisionStop("HR-only selected OOF score could not be reproduced.")
    diagnostics = dict(status="COMPLETE", candidate_count=len(cv), fitting_calls=5 * len(cv) + 1 + 5,
                       warning_count=len(caught), warning_categories=";".join(sorted({w.category.__name__ for w in caught})))
    return model, cv, oof, diagnostics


def prepare_jobs(cohorts, history, members, reference_cv, reference_models):
    only = members["R1"] - members["R2"]
    maps = {"temporal": F.foldmap(members["R1"]), "independent": F.foldmap(only)}
    jobs, foldrows, existing, pointcomps = {}, [], [], []
    for experiment in ["temporal", "independent"]:
        for target in ["LH", "E3G"]:
            data = cohorts[target]
            X, missing = F.features(history[target], F.DAILY_CORE, 7)
            hrcols = [c for c in X if c.startswith(("hr_median_", "hr_iqr_"))]
            if X.shape[1] != 36 or len(hrcols) != 24 or not all(X[c].nunique() == 1 for c in missing):
                raise RevisionStop("Original complete-history feature schema was not reproduced.")
            mask = (data._r == "R1") & (data._id.isin(only) if experiment == "independent" else True)
            testmask = data._r == "R2"
            train, test = data[mask].reset_index(drop=True), data[testmask].reset_index(drop=True)
            if experiment == "independent" and set(train._id) & set(test._id):
                raise RevisionStop("Participant-independent training/test overlap.")
            constants, counts = fold_constants(train, maps[experiment])
            foldrows.extend(dict(experiment=experiment, target=target, **r) for r in counts)
            core = selected_row(reference_cv, experiment, target, "core7")
            intercept = selected_row(reference_cv, experiment, target, "missingness_only")
            computed_intercept = F.pbmae(train.y.to_numpy(float), constants["intercept_only_log"], train._id.to_numpy())
            if not np.isclose(computed_intercept, float(intercept.R1_grouped_OOF_PB_MAE), rtol=1e-8, atol=1e-7):
                raise RevisionStop("R1 intercept OOF reference mismatch. No new model fitted.")
            selected = reference_models[(reference_models.experiment == experiment) & (reference_models.target == target)]
            if len(selected) != 1:
                raise RevisionStop("Missing completed core settings.")
            baseline = F.wmedian(train.y.to_numpy(float), train._id.to_numpy())
            # Original aggregate CSVs retain ten significant digits.
            if not np.isclose(baseline, float(selected.iloc[0].baseline_median), rtol=1e-8, atol=1e-7):
                raise RevisionStop("Original training-median baseline mismatch. No new model fitted.")
            for estimator, score, alpha in [("completed_core_Ridge", float(core.R1_grouped_OOF_PB_MAE), float(core.alpha)),
                                            ("completed_intercept_only_log", float(intercept.R1_grouped_OOF_PB_MAE), float(intercept.alpha))]:
                existing.append(dict(experiment=experiment, target=target, estimator=estimator,
                                     R1_grouped_OOF_PB_MAE=score, selected_alpha=alpha,
                                     interpretation="development/tuning OOF; not unbiased nested validation",
                                     row_predictions_retained=False))
            for name, pred in constants.items():
                score = F.pbmae(train.y.to_numpy(float), pred, train._id.to_numpy())
                pointcomps.append(dict(experiment=experiment, target=target,
                                      comparison=name + "_minus_completed_core_MAE",
                                      improvement=score - float(core.R1_grouped_OOF_PB_MAE),
                                      CI_status="UNAVAILABLE_original_core_OOF_row_predictions_not_retained",
                                      interpretation="descriptive point comparison only"))
            jobs[(experiment, target)] = dict(train=train, test=test, Xtrain=X.loc[mask, hrcols].to_numpy(float),
                                              Xtest=X.loc[testmask, hrcols].to_numpy(float),
                                              baseline=baseline,
                                              intercept=log_intercept(train.y.to_numpy(float), train._id.to_numpy()),
                                              constants=constants, mapping=maps[experiment], columns=hrcols)
    return jobs, foldrows, existing, pointcomps


def old_metric(reference, experiment, target, metric):
    filename = "06_confirmatory_metrics.csv" if experiment == "temporal" else "07_participant_independent_metrics.csv"
    table = reference.csv(filename)
    a = table[(table.target == target) & (table.estimator == "ridge") & (table.metric == metric)]
    if len(a) != 1:
        raise RevisionStop("Required saved Ridge metric not found.")
    return a.iloc[0]


def execute(args):
    root = args.data.resolve()
    if not root.is_dir():
        raise RevisionStop("Local mcPHASES directory was not found. Check --data.")
    refpath = args.frozen or root.parent / "frozen_analysis_20261008_192018"
    if not Path(refpath).exists() and Path(str(refpath) + ".zip").is_file():
        refpath = Path(str(refpath) + ".zip")
    reference = Reference(refpath)
    out = (args.out or root.parent / ("revision_sensitivity_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    if (out.exists() or out == root or root in out.parents or out == reference.path or
            reference.path in out.parents or out in reference.path.parents):
        reference.close()
        raise RevisionStop("Output must be a NEW directory outside raw data and previous results.")
    out.mkdir(parents=True)
    metadata = dict(status="STARTED", analysis_role="posthoc_reviewer_sensitivity",
                    seed=SEED, bootstrap_draws=NBOOT, alpha_grid=F.ALPHAS.tolist(),
                    eligibility="unchanged original HR+steps seven-prior-day core population",
                    features="HR median and HR IQR only; original 24 HR feature columns",
                    R1_evaluation="tuning OOF diagnostics; not nested or unbiased performance",
                    original_core_refitted=False, original_R2_predictions_regenerated=False,
                    participant_level_exports=False, R2_used_for_tuning=False,
                    new_script_sha256=sha256(Path(__file__)), original_module_sha256=SOURCE_SHA256,
                    versions={p: importlib.metadata.version(p) for p in ["duckdb", "numpy", "pandas", "scipy", "scikit-learn"]},
                    python=sys.version.split()[0], preregistered=False)
    F.atomic_json(metadata, out / "run_manifest.json")
    con = None
    try:
        original_manifest = reference.manifest()
        if (original_manifest.get("status") not in ["COMPLETE", "CORE_COMPLETE_SOME_EXTENSIONS_NOT_ASSESSED"] or
                original_manifest.get("script_sha256") != SOURCE_SHA256):
            raise RevisionStop("Reference is incomplete or does not match the approved original module.")
        if (original_manifest.get("seed") != SEED or original_manifest.get("bootstrap_draws") != NBOOT or
                original_manifest.get("alpha_grid") != F.ALPHAS.tolist()):
            raise RevisionStop("Reference seed, bootstrap count or alpha grid differs from the frozen settings.")
        ref_snapshot = reference.snapshot()
        metadata["reference_versions"] = original_manifest.get("versions", {})
        metadata["runtime_versions_match_reference"] = metadata["versions"] == metadata["reference_versions"]
        paths = collections.defaultdict(list)
        for p in root.rglob("*"):
            if p.is_file() and p.name.lower().endswith((".csv", ".csv.gz")):
                paths[F.stem(p)].append(p)
        original_fp = reference.csv("00_input_file_fingerprints.csv")
        fingerprints = []
        for table in ["hormones_and_selfreport", "heart_rate", "steps"]:
            if len(paths.get(table, [])) != 1:
                raise RevisionStop("A required raw table is missing or ambiguous.")
            p = paths[table][0]
            expected = original_fp[original_fp.table == table]
            digest = sha256(p)
            if len(expected) != 1 or digest != str(expected.iloc[0].sha256):
                raise RevisionStop("A raw input differs from the completed analysis. No new model fitted.")
            fingerprints.append(dict(table=table, bytes=p.stat().st_size, sha256=digest))
        csv_out(fingerprints, out / "00_input_file_fingerprints.csv")
        con = F.connect(args.memory_limit, args.threads)
        targets, members, integrity = F.hormones(con, paths)
        hr, hq = F.wearable(con, paths, "heart_rate")
        steps, sq = F.wearable(con, paths, "steps")
        daily = hr.merge(steps, on=["_id", "_r", "_d"], how="outer", validate="one_to_one")
        cohorts, history, counts, roster_ok = make_cohorts(targets, members, daily)
        csv_out(counts, out / "01_eligibility_counts.csv")
        csv_out(hq + sq, out / "02_cleaning_aggregates.csv")
        csv_out(integrity, out / "03_target_integrity.csv")
        require_count_gate(counts, roster_ok)
        csv_out(distribution_rows(targets, cohorts), out / "04_hormone_distributions.csv")
        jobs, foldrows, existing, corepoints = prepare_jobs(
            cohorts, history, members, reference.csv("11_all_R1_cross_validation.csv"),
            reference.csv("05_frozen_core_models.csv"))
        csv_out(existing, out / "05_R1_completed_core_reference.csv")
        csv_out(corepoints, out / "06_R1_core_baseline_point_comparisons.csv")
        csv_out(foldrows, out / "07_R1_fold_aggregate_counts.csv")
        metadata["status"] = "ALL_COUNT_INPUT_AND_R1_REFERENCE_GATES_PASS_BEFORE_NEW_FITS"
        F.atomic_json(metadata, out / "run_manifest.json")
        cvrows, settings, diagnostics = [], [], []
        for (experiment, target), j in jobs.items():
            print("Fitting post hoc HR-only Ridge using R1: " + experiment + " / " + target, flush=True)
            model, cv, oof, diag = fit_hr_only(j["Xtrain"], j["train"], j["mapping"])
            j["model"], j["oof"] = model, oof
            cvrows.extend(dict(experiment=experiment, target=target, variant="HR_only_7day", **r) for r in cv)
            settings.append(dict(experiment=experiment, target=target, alpha=model.alpha,
                                 train_days=len(j["train"]), train_participants=j["train"]._id.nunique(),
                                 test_days=len(j["test"]), test_participants=j["test"]._id.nunique(),
                                 features=len(j["columns"]), baseline_median=j["baseline"],
                                 intercept_only_log=j["intercept"], analysis_role="posthoc_sensitivity"))
            diagnostics.append(dict(experiment=experiment, target=target, **diag))
        csv_out(cvrows, out / "08_R1_HR_only_cross_validation.csv")
        csv_out(settings, out / "09_frozen_HR_only_settings.csv")
        csv_out(diagnostics, out / "10_fit_diagnostics.csv")
        metadata["status"] = "ALL_FOUR_HR_ONLY_PIPELINES_FROZEN_BEFORE_R2_SCORING"
        metadata["all_final_HR_only_models_frozen_before_R2_scoring"] = True
        F.atomic_json(metadata, out / "run_manifest.json")
        r1metrics, r1comparisons, r2metrics, r2comparisons, compact, corechanges = [], [], [], [], [], []
        for (experiment, target), j in jobs.items():
            preds1 = dict(j["constants"], HR_only_Ridge=j["oof"])
            mr, cr = metric_rows(j["train"], preds1, "R1_tuning_OOF", experiment, target, nboot=NBOOT)
            r1metrics.extend(mr)
            r1comparisons.extend(cr)
            pred = j["model"].predict(j["Xtest"])
            preds2 = {"HR_only_Ridge": pred,
                      "constant_median": np.full(len(pred), j["baseline"]),
                      "intercept_only_log": np.full(len(pred), j["intercept"])}
            mr, cr = metric_rows(j["test"], preds2, "R2_frozen_test", experiment, target, nboot=NBOOT)
            r2metrics.extend(mr)
            r2comparisons.extend(cr)
            ref_filename = "06_confirmatory_metrics.csv" if experiment == "temporal" else "07_participant_independent_metrics.csv"
            saved = reference.csv(ref_filename)
            saved_intercept = reference.csv("08_secondary_metrics.csv")
            # Constants must reproduce the already completed test baselines.
            for metric in ["PB_MAE", "PB_RMSE", "PB_log1p_MAE", "PB_signed_bias"]:
                new = next(r["value"] for r in mr if r["estimator"] == "constant_median" and r["metric"] == metric)
                old = saved[(saved.target == target) & (saved.estimator == "constant_median") & (saved.metric == metric)]
                if len(old) != 1 or not np.isclose(new, float(old.iloc[0].value), rtol=1e-8, atol=1e-7):
                    raise RevisionStop("Saved R2 baseline was not reproduced; sensitivity run is invalid.")
                intercept_value = next(r["value"] for r in mr if r["estimator"] == "intercept_only_log" and r["metric"] == metric)
                old_intercept = saved_intercept[(saved_intercept.experiment == experiment) &
                                               (saved_intercept.target == target) &
                                               (saved_intercept.variant == "missingness_only") &
                                               (saved_intercept.estimator == "ridge") &
                                               (saved_intercept.metric == metric)]
                if len(old_intercept) != 1 or not np.isclose(intercept_value, float(old_intercept.iloc[0].value), rtol=1e-8, atol=1e-7):
                    raise RevisionStop("Saved R2 intercept-only comparator was not reproduced; sensitivity run is invalid.")
            oldmae = old_metric(reference, experiment, target, "PB_MAE")
            newmae = next(r["value"] for r in mr if r["estimator"] == "HR_only_Ridge" and r["metric"] == "PB_MAE")
            corechanges.append(dict(experiment=experiment, target=target,
                                    completed_core_PB_MAE=float(oldmae.value), HR_only_PB_MAE=newmae,
                                    core_minus_HR_only_MAE=float(oldmae.value) - newmae,
                                    CI_status="UNAVAILABLE_original_core_row_predictions_not_retained",
                                    interpretation="matched-row point change; do not infer significance"))
            for name in preds2:
                mm = {r["metric"]: r for r in mr if r["estimator"] == name}
                compact.append(dict(experiment=experiment, target=target, estimator=name,
                                    PB_MAE=mm["PB_MAE"]["value"],
                                    PB_MAE_CI_level=.95,
                                    PB_MAE_CI_low=mm["PB_MAE"]["CI_low"], PB_MAE_CI_high=mm["PB_MAE"]["CI_high"],
                                    PB_RMSE=mm["PB_RMSE"]["value"], PB_log1p_MAE=mm["PB_log1p_MAE"]["value"],
                                    PB_signed_bias=mm["PB_signed_bias"]["value"],
                                    calibration_intercept=mm["calibration_intercept"]["value"],
                                    calibration_slope=mm["calibration_slope"]["value"],
                                    mean_within_participant_Spearman=mm["mean_within_participant_Spearman"]["value"],
                                    participants=j["test"]._id.nunique(), days=len(j["test"]),
                                    analysis_role="posthoc_sensitivity_or_comparator"))
            mm = {m: old_metric(reference, experiment, target, m) for m in
                  ["PB_RMSE", "PB_log1p_MAE", "PB_signed_bias", "calibration_intercept", "calibration_slope", "mean_within_participant_Spearman"]}
            compact.append(dict(experiment=experiment, target=target, estimator="completed_Ridge_HR_steps",
                                PB_MAE=float(oldmae.value), PB_MAE_CI_level=float(oldmae.CI_level),
                                PB_MAE_CI_low=float(oldmae.CI_low), PB_MAE_CI_high=float(oldmae.CI_high),
                                **{k: float(v.value) for k, v in mm.items()},
                                participants=j["test"]._id.nunique(), days=len(j["test"]),
                                analysis_role="unchanged_confirmatory" if experiment == "temporal" else "unchanged_prespecified_secondary"))
        csv_out(r1metrics, out / "11_R1_HR_only_and_baseline_metrics.csv")
        csv_out(r1comparisons, out / "12_R1_HR_only_comparisons.csv")
        csv_out(r2metrics, out / "13_R2_HR_only_and_baseline_metrics.csv")
        csv_out(r2comparisons, out / "14_R2_HR_only_comparisons.csv")
        csv_out(corechanges, out / "15_R2_core_vs_HR_only_point_changes.csv")
        csv_out(compact, out / "16_R2_compact_comparison.csv")
        stability = []
        for row in fingerprints:
            unchanged = sha256(paths[row["table"]][0]) == row["sha256"]
            stability.append(dict(kind="raw_input", item=row["table"], unchanged=unchanged))
        stability.append(dict(kind="completed_reference", item="all_reference_files", unchanged=reference.snapshot() == ref_snapshot))
        csv_out(stability, out / "17_readonly_stability_checks.csv")
        if not all(r["unchanged"] for r in stability):
            raise RevisionStop("An input or original result file changed during execution. This run is invalid.")
        shutil.copyfile(Path(__file__), out / Path(__file__).name)
        shutil.copyfile(MODULE_PATH, out / MODULE_PATH.name)
        if (HERE / "README_TR.txt").is_file():
            shutil.copyfile(HERE / "README_TR.txt", out / "README_TR.txt")
        metadata["status"] = "COMPLETE"
        metadata["old_core_paired_CIs_available"] = False
        F.atomic_json(metadata, out / "run_manifest.json")
        archive = out.with_suffix(".zip")
        if archive.exists():
            raise RevisionStop("Output ZIP already exists; no archive overwritten.")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file():
                    z.write(p, arcname=out.name + "/" + p.name)
        print("COMPLETE. Send the NEW revision_sensitivity_YYYYMMDD_HHMMSS.zip aggregate-results archive.", flush=True)
        print("Original confirmatory results were read only; no participant-level outputs were saved.", flush=True)
    except Exception as exc:
        metadata["status"] = "STOPPED"
        metadata["reason"] = str(exc) if isinstance(exc, RevisionStop) else "Execution failure; raw exception withheld to protect participant data."
        F.atomic_json(metadata, out / "run_manifest.json")
        raise RevisionStop(metadata["reason"]) from None
    finally:
        if con is not None:
            con.close()
        reference.close()


def self_test():
    """Synthetic inputs only; no traversal of the real dataset or reference."""
    rng = np.random.default_rng(777)
    ids = np.repeat(np.array(["synthetic_" + str(i) for i in range(10)]), np.arange(12, 22))
    n = len(ids)
    y = np.expm1(1 + .2 * rng.normal(size=n))
    frame = pd.DataFrame({"_id": ids, "y": y})
    mapping = F.foldmap(ids)
    constants, counts = fold_constants(frame, mapping)
    assert len(counts) == 5 and all(r["participant_overlap"] == 0 for r in counts)
    assert np.isclose(sum(F.weights(ids)[ids == ids[0]]), n / 10)
    for k in range(5):
        va = np.array([mapping[i] == k for i in ids])
        tr = ~va
        assert np.all(constants["constant_median"][va] == F.wmedian(y[tr], ids[tr]))
        changed = frame.copy()
        changed.loc[va, "y"] = 1000000
        mutated, _ = fold_constants(changed, mapping)
        for name in constants:
            assert np.array_equal(constants[name][va], mutated[name][va])
    daily = pd.DataFrame([("synthetic", "R1", d, float(d), float(2*d), float(100+d)) for d in range(1, 10)],
                         columns=["_id", "_r", "_d"] + F.DAILY_CORE)
    cohort = pd.DataFrame([("synthetic", "R1", 8), ("synthetic", "R2", 8)], columns=["_id", "_r", "_d"])
    h = F.histories(daily, cohort, F.DAILY_CORE)
    assert np.isfinite(h[0]).all() and np.isnan(h[1]).all()
    daily.loc[daily._d >= 8, F.DAILY_CORE] = 999999
    assert np.array_equal(h[0], F.histories(daily, cohort, F.DAILY_CORE)[0])
    arr = rng.normal(size=(n, 7, 3))
    X, missing = F.features(arr, F.DAILY_CORE, 7)
    cols = [c for c in X if c.startswith(("hr_median_", "hr_iqr_"))]
    assert X.shape[1] == 36 and len(cols) == 24 and all(X[c].nunique() == 1 for c in missing)
    model, cv, oof, diag = fit_hr_only(X[cols].to_numpy(), frame, mapping)
    assert np.isfinite(oof).all() and len(cv) == 9 and diag["fitting_calls"] == 51
    tied, _, _, _ = fit_hr_only(np.zeros((n, 24)), frame, mapping)
    assert tied.alpha == 10000
    raw = rng.normal(size=(n, 4))
    raw[:, 1], raw[:, 2] = np.nan, 4
    raw[::3, 0] = np.nan
    model = F.Pipeline(1).fit(raw, y, ids)
    assert model.fill[1] == 0 and model.scale[1] == 1 and model.scale[2] == 1
    assert np.isclose(model.fill[0], np.nanmedian(raw[:, 0]))
    oldmean, oldscale, oldfill = model.mean.copy(), model.scale.copy(), model.fill.copy()
    model.predict(np.nan_to_num(raw, nan=9999) * 100)
    assert np.array_equal(model.mean, oldmean) and np.array_equal(model.scale, oldscale) and np.array_equal(model.fill, oldfill)
    same = np.full(n, 2.0)
    rows, comps = metric_rows(frame, {"HR_only_Ridge": same, "constant_median": same,
                                     "intercept_only_log": same}, "synthetic", "synthetic", "LH", nboot=256)
    assert all(r["improvement"] == r["CI_low"] == r["CI_high"] == 0 for r in comps)
    assert all(np.isnan(r["value"]) for r in rows if r["metric"] == "mean_within_participant_Spearman")
    assert all(r["value"] == 10 for r in rows if r["metric"] == "Spearman_excluded_participants")
    try:
        require_count_gate([{"count_gate": "FAIL"}], False)
        raise AssertionError("Count mismatch was accepted")
    except RevisionStop:
        pass
    with tempfile.TemporaryDirectory(prefix="mcphases_synthetic_") as td:
        path = Path(td)
        try:
            csv_out(pd.DataFrame({"participant_id": ["synthetic"]}), path / "forbidden.csv")
            raise AssertionError("Output privacy guard failed")
        except RevisionStop:
            assert not (path / "forbidden.csv").exists()
        csv_out(rows, path / "aggregate.csv")
        pd.DataFrame({"setting": [1]}).to_csv(path / "settings.csv", index=False)
        folder = Reference(path)
        assert len(folder.csv("settings.csv")) == 1
        before = folder.snapshot()
        assert folder.snapshot() == before
        folder.close()
        with zipfile.ZipFile(path / "reference.zip", "w") as z:
            z.write(path / "settings.csv", "synthetic/settings.csv")
        zipped = Reference(path / "reference.zip")
        assert len(zipped.csv("settings.csv")) == 1
        zipped.close()
    print("PASS: synthetic lagging, grouping, weights, training-only preprocessing, HR feature selection, CV/ties, bootstrap, count gate, reference readers and output guard.")
    print("No restricted dataset was accessed and no real-data model was trained.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(r"D:\New paper\mcphases"))
    ap.add_argument("--frozen", type=Path, help="Completed original frozen-analysis directory or ZIP")
    ap.add_argument("--out", type=Path, help="New output directory outside the raw dataset")
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.threads < 1:
            raise RevisionStop("Threads must be positive.")
        execute(args)


if __name__ == "__main__":
    try:
        main()
    except (RevisionStop, F.StopRun) as exc:
        raise SystemExit("STOPPED: " + str(exc)) from None
    except KeyboardInterrupt:
        raise SystemExit("Stopped by user. Only completed aggregate checkpoints remain.") from None
    except Exception:
        raise SystemExit("STOPPED: setup/self-test failure; no raw exception displayed. Check dependencies and local paths.") from None
