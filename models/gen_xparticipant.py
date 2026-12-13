"""
Cross-participant decoding that actually trains.

Two changes vs. gen_train_and_eval_multiclass_classifier_on_embeddings_agg:

A) Boosting round chosen on held-out TRAINING participants (inner split), not on the
   target's 20-s validation recording. Stage 1: train on (train - es_participants) and
   early-stop on es_participants (mean of each participant's macro-F1; "track" warm-up;
   rounds < es_min_eligible never selectable). Stage 2: retrain on
   ALL training participants for that number of rounds. The target's validation recording
   is used only for normalization statistics and decision offsets.

B) Participant normalization: each participant's 128-d chunk embeddings are z-scored with
   that participant's own mean/SD (target: statistics of its validation recording), and
   every training participant gets equal total sample weight.

Requires models/multiclass_XGBoost_patient_es.py (PatientEarlyStopping, CUSTOM_METRICS).
"""
import numpy as np
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, classification_report

import inspect
from models.multiclass_XGBoost_patient_es import PatientEarlyStopping, CUSTOM_METRICS

_pes = inspect.signature(PatientEarlyStopping.__init__).parameters
if "min_eligible" not in _pes or "init_curve" not in _pes:
    raise ImportError("models/multiclass_XGBoost_patient_es.py is an OLD copy (no min_eligible / init_curve). "
                      "Replace it with the latest version (__version__ >= '2026-12-10').")
from models.multiclass_XGBoost import (optimize_multiclass_offsets, get_multiclass_cm_with_percents, display_multiclass_cm_with_percents)

import time as _time
_T0 = _time.time()


def _log(msg, verbose=True):
    """Timestamped progress message, flushed immediately (visible during long Colab runs)."""
    if verbose:
        t = _time.time() - _T0
        print(f"[{_time.strftime('%H:%M:%S')} +{t/60:6.1f} min] {msg}", flush=True)


DEFAULT_PARAMS = {
    "objective": "multi:softprob", "eval_metric": ["merror", "mlogloss"],
    "eta": 0.03, "max_depth": 4, "min_child_weight": 5, "subsample": 0.8,
    "colsample_bytree": 0.8, "lambda": 2.0, "alpha": 0.0, "gamma": 0.0, "tree_method": "hist",
}


def _n_choose_k(n, k):
    from math import comb
    return comb(n, k)


# ----------------------------------------------------------------------------- normalization
def _stats(Z, sd_floor_frac=0.1):
    """Mean and SD per dimension. SD is floored at sd_floor_frac x median SD, so near-constant
    dimensions (estimated from few, correlated recordings) are not blown up by z-scoring."""
    mu, sd = Z.mean(0, keepdims=True), Z.std(0, keepdims=True)
    return mu, np.maximum(sd, sd_floor_frac * np.median(sd) + 1e-12)


def _norm(Z, stats, mode):
    if mode not in ("none", "center", "zscore"):
        raise ValueError(f"Unknown normalization mode: {mode}")
    if mode == "none":
        return Z
    mu, sd = stats
    return Z - mu if mode == "center" else (Z - mu) / sd


# ----------------------------------------------------------------------------- core (embeddings in, results out)
def optimize_offsets_per_participant(proba, y, pid, seed=9, bound=1.0):
    """
    Same search as optimize_multiclass_offsets (differential evolution, mean-centred offsets,
    argmax(log p + offset)), but the objective is the MEAN over participants of each
    participant's own macro-F1 (each participant counts equally).
    """
    from scipy.optimize import differential_evolution
    logp = np.log(np.clip(np.asarray(proba, float), 1e-12, 1.0))
    y = np.asarray(y).astype(int); pid = np.asarray(pid)
    C = logp.shape[1]; groups = [pid == g for g in np.unique(pid)]

    def make(o):
        o = np.asarray(o, float); return o - o.mean()

    def objective(o):
        yp = np.argmax(logp + make(o)[None, :], axis=1)
        return -np.mean([f1_score(y[g], yp[g], labels=np.arange(C), average="macro", zero_division=0)
                         for g in groups])

    r = differential_evolution(objective, bounds=[(-bound, bound)] * C, seed=seed, maxiter=200,
                               popsize=15, polish=True, workers=1)
    return make(r.x)


class InnerEnsemble:
    """
    Final classifier = the inner (stage-1) models themselves. Prediction = normalized geometric mean
    of their probabilities, so argmax(log p_ens + mean offsets) = argmax(mean_i(log p_i + offsets_i)).
    Offsets fitted on each inner model's OUT-OF-SAMPLE predictions therefore match the final model.
    """

    def __init__(self, members):                  # members: list of (booster, n_rounds)
        self.members, self._attrs = members, {}

    def predict(self, dmat, iteration_range=None):
        lp = np.mean([np.log(np.clip(b.predict(dmat, iteration_range=(0, r)), 1e-12, 1.0))
                      for b, r in self.members], axis=0)
        p = np.exp(lp - lp.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def set_attr(self, **kw):
        self._attrs.update({k: str(v) for k, v in kw.items()})

    def attr(self, k):
        return self._attrs.get(k)

    def attributes(self):
        return dict(self._attrs)

    def save_model(self, path):
        import json
        for i, (b, r) in enumerate(self.members):
            b.set_attr(best_iteration=str(r - 1)); b.save_model(f"{path}.inner{i}.json")
        json.dump({"attrs": self._attrs, "n_members": len(self.members),
                   "rounds": [r for _, r in self.members]}, open(f"{path}.ensemble.json", "w"))

    @classmethod
    def load_model(cls, path):
        """Inverse of save_model: path = the same prefix that was given to save_model."""
        import json
        with open(f"{path}.ensemble.json") as f:
            meta = json.load(f)
        members = []
        for i, r in enumerate(meta["rounds"]):
            b = xgb.Booster(); b.load_model(f"{path}.inner{i}.json")
            members.append((b, int(r)))
        model = cls(members)
        model._attrs = dict(meta["attrs"])
        return model


def _es_sets(pool, fixed, n_es, n_inner, seed):
    """The n_inner early-stopping sets (indices into the training list), deterministic for a seed.
    Shared by train_two_stage and the one-split-per-run code (xp_stepwise), so both get the same sets."""
    rng = np.random.default_rng(seed)
    fixed = [int(i) for i in fixed]
    pool = [int(i) for i in pool if int(i) not in fixed]
    n_rand = max(0, n_es - len(fixed))
    assert len(pool) >= n_rand, f"only {len(pool)} ES candidates for {n_rand} random ES participants"
    n_unique = _n_choose_k(len(pool), n_rand)
    if not 1 <= n_inner <= n_unique:
        raise ValueError(f"n_inner={n_inner} must be between 1 and {n_unique} "
                         f"(unique sets of {n_rand} ES participants from {len(pool)} candidates)")
    splits, seen = [], set()
    while len(splits) < n_inner:
        cand = tuple(sorted(fixed + [int(i) for i in rng.choice(pool, size=n_rand, replace=False)]))
        if cand not in seen:
            seen.add(cand); splits.append(list(cand))
    return splits


def auc_macro_ovr(y, p):
    """Macro one-vs-rest AUC (same value as roc_auc_score(multi_class="ovr", average="macro")),
    rank-based and fast enough to evaluate during training."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(int); a = []
    for c in range(p.shape[1]):
        pos = y == c; n1 = int(pos.sum()); n0 = len(y) - n1
        if n1 and n0:
            r = rankdata(p[:, c]); a.append((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(a)) if a else np.nan


class TimeBudget(xgb.callback.TrainingCallback):
    """Stops boosting after max_minutes of training. Kept for compatibility only: train_inner now uses
    PatientEarlyStopping(max_minutes=...), which checks the budget after the early-stopping step."""

    def __init__(self, max_minutes, verbose=True, round_offset=0):
        super().__init__()
        self.max_s, self.verbose, self.hit, self.t0 = float(max_minutes) * 60, verbose, False, None
        self.off = int(round_offset)

    def before_training(self, model):
        self.t0 = _time.time(); return model

    def after_iteration(self, model, epoch, evals_log):
        if _time.time() - self.t0 > self.max_s:
            self.hit = True
            _log(f"time budget reached ({self.max_s / 60:.1f} min) at round {self.off + epoch + 1}: stopping; "
                 f"the best round so far is used", self.verbose)
            return True
        return False


def es_settings(**kw):
    """Every setting that affects round selection, with train_inner's defaults filled in.
    Stored in run.json so a continued training cannot silently use different settings."""
    import inspect
    sig = inspect.signature(train_inner).parameters
    keys = ("max_rounds", "es_warmup", "es_patience", "es_smooth", "es_min_delta", "es_warmup_mode",
            "es_min_eligible", "es_metric", "auc_every", "participant_weights")
    out = {k: kw.get(k, sig[k].default) for k in keys}
    if out["es_metric"] == "pauc":
        out["auc_every"] = 1                       # forced in train_inner
    return out


def train_inner(tr, es_idx, params, n_cls, participant_weights=True, max_rounds=15000, es_warmup=500,
                es_patience=1500, es_smooth=25, es_min_delta=1e-4, es_warmup_mode="track",
                es_min_eligible=100, es_metric="pf1err", auc_every=10, max_minutes=None,
                source_offsets=True, offset_bound=1.0, seed=9, verbose=True, label="inner split",
                init_model=None, init_curves=None):
    """
    ONE inner split: train on tr minus es_idx, early-stop on es_idx.
    Logged every round on the ES participants (mean over participants of each one's own value):
      pf1err = 1 - macro-F1 (argmax)     pauc = macro one-vs-rest AUC (every auc_every rounds)
    es_metric   : "pf1err" (default) or "pauc" (rounds chosen by AUC; then AUC is computed every round)
    max_minutes : wall-clock limit for boosting (None = no limit); the best round so far is kept
    init_model, init_curves : continue an earlier (time-stopped) training of the SAME inner split:
                  the saved booster with all its trees, and its saved ES curves. The curves are replayed
                  by the early-stopping callback, so round selection and patience continue exactly where
                  they stopped. The NEW trees are not numerically identical to an uninterrupted run:
                  XGBoost's random row/column subsampling (subsample, colsample_bytree < 1) restarts
                  after loading. Trees trained before the interruption are unchanged.
    Returns dict: rounds, macroF1, auc, offsets, booster, es_idx, curves, stopped_by_time, minutes.
    """
    assert es_metric in ("pf1err", "pauc"), es_metric
    if es_metric == "pauc":
        auc_every = 1
    P = len(tr)
    fit_idx = [i for i in range(P) if i not in es_idx]

    def stack(idx):
        Z = np.vstack([tr[i][0] for i in idx]); y = np.concatenate([tr[i][1] for i in idx])
        if not participant_weights:
            return Z, y, np.ones(len(y))
        w = np.concatenate([np.full(len(tr[i][1]), 1.0 / len(tr[i][1])) for i in idx])
        return Z, y, w * len(y) / w.sum()                       # equal total weight per participant

    Zf, yf, wf = stack(fit_idx); Ze, ye, _ = stack(es_idx)
    init_curves = {k: list(v) for k, v in (init_curves or {}).items()}
    n_prev = len(init_curves.get(es_metric, []))
    if init_model is not None and n_prev != init_model.num_boosted_rounds():
        # repair instead of failing: keep only the rounds that both the curves and the model have
        n_ok = min(n_prev, init_model.num_boosted_rounds())
        _log(f"WARNING: saved curves ({n_prev}) and saved model ({init_model.num_boosted_rounds()} rounds) "
             f"differ - continuing from the first {n_ok} rounds of both", verbose)
        if init_model.num_boosted_rounds() > n_ok:
            init_model = init_model[0:n_ok]
        init_curves = {k: v[:n_ok] for k, v in init_curves.items()}
        n_prev = n_ok
    t0 = _time.time()
    if n_prev:
        _log(f"{label}: CONTINUING from round {n_prev} (the [0], [100], ... lines below count rounds "
             f"from here)", verbose)
    _log(f"{label}: training on {len(fit_idx)} participants ({len(yf)} windows, {Zf.shape[1]} features), "
         f"early stopping on indices {es_idx} ({len(ye)} windows), up to {max_rounds} rounds, "
         f"rounds chosen by {es_metric}"
         + (f", time budget {max_minutes:.1f} min" if max_minutes else "") + " ...", verbose)
    pid_es = np.concatenate([np.full(len(tr[i][1]), j) for j, i in enumerate(es_idx)])
    groups = [pid_es == j for j in range(len(es_idx))]
    state = {"n": n_prev, "auc": (init_curves.get("pauc") or [np.nan])[-1]}

    def es_metrics(predt, dmat):
        yy = dmat.get_label().astype(int)
        p = np.asarray(predt).reshape(len(yy), -1)
        yp = p.argmax(1)
        f = np.mean([f1_score(yy[g], yp[g], labels=np.arange(n_cls), average="macro", zero_division=0)
                     for g in groups])
        if state["n"] % auc_every == 0:
            state["auc"] = float(np.mean([auc_macro_ovr(yy[g], p[g]) for g in groups]))
        state["n"] += 1
        return [("pf1err", float(1.0 - f)), ("pauc", state["auc"])]

    es = PatientEarlyStopping(es_metric, "es", warmup=es_warmup, patience=es_patience, smooth=es_smooth,
                              min_delta=es_min_delta, warmup_mode=es_warmup_mode, maximize=(es_metric == "pauc"),
                              min_eligible=es_min_eligible, verbose=verbose,
                              init_curve=init_curves.get(es_metric), max_minutes=max_minutes)
    # Early stopping AND the time budget live in ONE callback, which always runs the early-stopping step
    # of a round before it can stop on time, so its state covers every trained round.
    cbs = [es]
    ev = {}
    if max_rounds - n_prev < 1:
        raise RuntimeError(f"already {n_prev} rounds trained; max_rounds={max_rounds}")
    b1 = xgb.train(params, xgb.DMatrix(Zf, label=yf, weight=wf), num_boost_round=max_rounds - n_prev,
                   evals=[(xgb.DMatrix(Ze, label=ye), "es")], custom_metric=es_metrics,
                   callbacks=cbs, verbose_eval=100 if verbose else False, evals_result=ev,
                   xgb_model=init_model)
    r = int(b1.attr("best_iteration")) + 1
    proba_es = b1.predict(xgb.DMatrix(Ze), iteration_range=(0, r))         # out-of-sample for ES participants
    pe = proba_es.argmax(1)
    f1 = float(np.mean([f1_score(ye[g], pe[g], labels=np.arange(n_cls), average="macro", zero_division=0)
                        for g in groups]))
    auc = float(np.mean([auc_macro_ovr(ye[g], proba_es[g]) for g in groups]))
    per_p = [(round(f1_score(ye[g], pe[g], labels=np.arange(n_cls), average="macro", zero_division=0), 3),
              round(auc_macro_ovr(ye[g], proba_es[g]), 3)) for g in groups]
    mins = (_time.time() - t0) / 60
    _log(f"{label} done in {mins:.1f} min: {r} rounds | ES participants: mean macro-F1 {f1:.3f}, "
         f"mean AUC {auc:.3f} | per participant (F1, AUC) {per_p}"
         + (" | STOPPED BY TIME BUDGET" if es.time_hit else "")
         + (" | PROVISIONAL (no eligible round yet)" if es.provisional else ""), verbose)
    off = None
    if source_offsets:                      # offsets WITHOUT target labels, mean per-participant macro-F1
        t1 = _time.time()
        _log("  fitting source offsets on ES participants (differential evolution) ...", verbose)
        off = optimize_offsets_per_participant(proba_es, ye, pid_es, seed=seed, bound=offset_bound)
        _log(f"  source offsets {np.round(off, 3)} ({_time.time() - t1:.0f} s)", verbose)
    curves = {k: init_curves.get(k, []) + list(map(float, v)) for k, v in ev.get("es", {}).items()}
    # consistency check: never raise here (the trained model would be lost) - report it; callers SAVE
    # first and raise afterwards, and a later resume repairs a mismatch (see above)
    problem = None
    if len(curves[es_metric]) != b1.num_boosted_rounds() or len(es.curve) != b1.num_boosted_rounds():
        problem = (f"curves ({len(curves[es_metric])}) / early-stopping state ({len(es.curve)}) do not match "
                   f"the model ({b1.num_boosted_rounds()} rounds)")
    elif not 0 < r <= b1.num_boosted_rounds():
        problem = f"selected round {r} outside the trained model ({b1.num_boosted_rounds()} rounds)"
    if problem:
        _log(f"WARNING: {problem}", verbose)
    return {"rounds": r, "macroF1": f1, "auc": auc, "per_participant_f1_auc": per_p, "offsets": off,
            "booster": b1, "es_idx": list(es_idx), "curves": curves,
            "stopped_by_time": bool(es.time_hit) or problem is not None, "minutes": mins,
            "rounds_trained": b1.num_boosted_rounds(), "consistency_error": problem,
            "provisional_selection": bool(es.provisional)}


def train_two_stage(tr, n_es=2, n_inner=3, participant_weights=True, seed=9, params_override=None,
                    es_candidates=None, es_fixed=None,
                    max_rounds=15000, es_warmup=500, es_patience=1500, es_smooth=25, es_min_delta=1e-4,
                    es_warmup_mode="track", es_min_eligible=100, verbose=True,
                    offset_metric="macro_f1", offset_bound=1.0, source_offsets=True,
                    final="retrain", es_metric="pf1err", auc_every=10, max_minutes=None):
    """
    tr : list of (Z_c, y_c) per TRAINING participant, already normalized and K-concatenated.
    es_candidates : indices into tr that may be used for early stopping (default: all).
    es_fixed      : indices that are ALWAYS early-stopping participants and are NEVER trained on
                    (neither in stage 1 nor in the stage-2 retraining). They count toward n_es.
    Stage 1 (x n_inner): train on P - n_es participants, early-stop on the other n_es
    (mean per-participant macro-F1, or AUC with es_metric="pauc"). Stage 2: retrain on all P for the
    median chosen rounds.
    final : "retrain"        - stage 2: retrain on all training participants for the median rounds
            "inner_ensemble" - use the inner models themselves (no retraining); source offsets are
                               then fitted on exactly the models that make the predictions
    max_minutes : time budget PER inner split (None = none).
    Source offsets: fitted on each inner model's out-of-sample predictions for its held-out
    participants, maximizing the MEAN per-participant macro-F1.
    Returns booster (xgb.Booster or InnerEnsemble), info dict.
    """
    assert final in ("retrain", "inner_ensemble"), final
    P = len(tr)
    assert P > n_es >= 1, "need more training participants than ES participants"
    fixed = [] if es_fixed is None else [int(i) for i in es_fixed]
    pool = list(range(P)) if es_candidates is None else [int(i) for i in es_candidates]
    splits = _es_sets(pool, fixed, n_es, n_inner, seed)
    n_cls = int(max(y.max() for _, y in tr)) + 1
    params = dict(DEFAULT_PARAMS, num_class=n_cls, seed=seed)
    if params_override:
        params.update(params_override)

    _log(f"two-stage training: {P} participants, {n_inner} inner split(s), final='{final}'", verbose)
    inner_res = [train_inner(tr, sp, params, n_cls, participant_weights=participant_weights,
                             max_rounds=max_rounds, es_warmup=es_warmup, es_patience=es_patience,
                             es_smooth=es_smooth, es_min_delta=es_min_delta, es_warmup_mode=es_warmup_mode,
                             es_min_eligible=es_min_eligible, es_metric=es_metric, auc_every=auc_every,
                             max_minutes=max_minutes, source_offsets=source_offsets,
                             offset_bound=offset_bound, seed=seed, verbose=verbose,
                             label=f"inner split {i + 1}/{n_inner}")
                 for i, sp in enumerate(splits)]
    bad = [i for i, d in enumerate(inner_res) if d.get("consistency_error")]
    if bad:
        raise RuntimeError(f"inner split(s) {bad}: {[inner_res[i]['consistency_error'] for i in bad]}")
    bad = [i for i, d in enumerate(inner_res) if d.get("provisional_selection")]
    if bad:
        raise RuntimeError(f"inner split(s) {bad} have no eligible round (time budget too short); "
                           f"raise max_minutes, or use xp_stepwise, which can continue training")
    rounds = [d["rounds"] for d in inner_res]
    n_rounds = int(np.median(rounds))
    es_f1 = float(np.mean([d["macroF1"] for d in inner_res]))
    es_auc = float(np.mean([d["auc"] for d in inner_res]))
    src_off = None
    if source_offsets:
        src_off = np.mean([d["offsets"] for d in inner_res], axis=0)       # average over inner models
        src_off = src_off - src_off.mean()

    final_idx = [i for i in range(P) if i not in fixed]        # es_fixed participants never trained on
    if final == "retrain":
        stk = [tr[i] for i in final_idx]
        Za = np.vstack([z for z, _ in stk]); ya = np.concatenate([y for _, y in stk])
        if participant_weights:
            wa = np.concatenate([np.full(len(y), 1.0 / len(y)) for _, y in stk]); wa *= len(ya) / wa.sum()
        else:
            wa = np.ones(len(ya))
        t0 = _time.time()
        _log(f"final model: retraining on {len(final_idx)} participants ({len(ya)} windows) "
             f"for {n_rounds} rounds ...", verbose)
        booster = xgb.train(params, xgb.DMatrix(Za, label=ya, weight=wa), num_boost_round=n_rounds)
        _log(f"final model done in {(_time.time() - t0)/60:.1f} min", verbose)
        n_final = len(final_idx)
    else:
        booster = InnerEnsemble([(d["booster"], d["rounds"]) for d in inner_res])
        n_final = P - n_es                                       # each inner model's training size
        _log(f"final model: ensemble of the {len(inner_res)} inner models (rounds {rounds})", verbose)
    info = {"n_rounds": n_rounds, "inner_rounds": rounds, "inner_splits": splits,
            "es_participants_macroF1": es_f1, "es_participants_auc": es_auc, "n_classes": n_cls,
            "n_final_train": n_final, "final": final, "source_offsets": src_off}
    import json
    if src_off is not None:
        booster.set_attr(source_offsets=",".join(f"{o:.17g}" for o in src_off))
    booster.set_attr(n_rounds=str(n_rounds), es_participants=json.dumps(splits),
                     inner_rounds=json.dumps(rounds), participant_weights=str(participant_weights))
    if verbose:
        print(f"[XP] rounds={n_rounds} (median over {len(splits)} inner split(s) of {n_es} held-out training "
              f"participants: {rounds}; mean per-participant macro-F1 {es_f1:.3f}, AUC {es_auc:.3f})")
    return booster, info


def recording_permutation_test(proba, y, windows_per_recording=None, n_perm=1000, seed=0, rec=None,
                               y_pred_offsets=None, verbose=False):
    """
    Chance level for THIS participant, respecting that windows within a 20-s recording are not
    independent: whole recordings keep their windows together and recording labels are shuffled
    (assumes recording labels are exchangeable under H0, i.e. no order/block structure).
    p-values for: AUC, argmax macro-F1, argmax balanced accuracy and, if y_pred_offsets is given,
    offset-adjusted macro-F1 and balanced accuracy.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    if rec is None:                                     # contiguous, equal-size recordings
        assert windows_per_recording and n % windows_per_recording == 0, "test windows are not whole recordings"
        rec = np.arange(n) // windows_per_recording
    _, rec = np.unique(np.asarray(rec), return_inverse=True)     # 0..R-1
    rec_lab = np.array([y[rec == r][0] for r in range(rec.max() + 1)])
    assert np.all(y == rec_lab[rec]), "a recording contains more than one label"
    preds = {"argmax": proba.argmax(1)}
    if y_pred_offsets is not None:
        preds["offset"] = np.asarray(y_pred_offsets)

    def scores(yy):
        out = {"auc": roc_auc_score(yy, proba, multi_class="ovr", average="macro")}
        for name, yp in preds.items():
            out[f"{name}_f1"] = f1_score(yy, yp, average="macro", zero_division=0)
            out[f"{name}_bal"] = balanced_accuracy_score(yy, yp)
        return out

    obs = scores(y)
    null = {k: np.empty(n_perm) for k in obs}
    _log(f"permutation test: {n_perm} permutations over {len(rec_lab)} recordings ...", verbose)
    for i in range(n_perm):
        sc = scores(rng.permutation(rec_lab)[rec])
        for k in sc:
            null[k][i] = sc[k]
        if verbose and (i + 1) % max(1, n_perm // 5) == 0:
            _log(f"  permutations {i + 1}/{n_perm}", verbose)
    res = {}
    for k in obs:
        res[f"perm_p_{k}"] = (1 + np.sum(null[k] >= obs[k])) / (1 + n_perm)
        res[f"perm_null_{k}_mean"] = float(null[k].mean())
    return res


def plot_confusions(cms, titles, class_names=None, suptitle=None, cmap="Blues"):
    """Side-by-side confusion matrices (counts + row %), drawn and shown immediately."""
    import matplotlib.pyplot as plt
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2))
    axes = np.atleast_1d(axes)
    for ax, cm, t in zip(axes, cms, titles):
        cm = np.asarray(cm, float)
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        C = cm.shape[0]
        names = class_names or [f"class_{i}" for i in range(C)]
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
        for i in range(C):
            for j in range(C):
                ax.text(j, i, f"{int(cm[i, j])}\n{pct[i, j] * 100:.1f}%", ha="center", va="center",
                        fontsize=9, color="white" if pct[i, j] > 0.5 else "black")
        ax.set_xticks(range(C)); ax.set_xticklabels(names, rotation=45)
        ax.set_yticks(range(C)); ax.set_yticklabels(names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        bal = np.mean(np.diag(pct)) * 100
        ax.set_title(f"{t}\nbalanced acc {bal:.1f}%", fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    plt.show()


def evaluate_target(booster, val_chunks, test_chunks, concat_fn, norm="none", n_cls=4, seed=9,
                    offset_metric="macro_f1", offset_bound=1.0, class_names=None, show=True,
                    cmap="Blues", verbose=True, n_perm=0, windows_per_recording=None, test_rec=None,
                    offsets=None, title=None):
    """
    Test one target participant.
    offsets=None  : offsets fitted on the target's validation recording (val_chunks, needs its labels)
    offsets=array : offsets given (e.g. info["source_offsets"] from held-out TRAINING participants);
                    the target's labels are then used only for scoring; val_chunks may be None.
    """
    if val_chunks is not None:
        st_val = _stats(val_chunks[0])
        Zv, yv = concat_fn(_norm(val_chunks[0], st_val, norm), val_chunks[1])
    else:
        assert norm == "none", "normalization statistics need val_chunks (or normalize before calling)"
        assert offsets is not None, "without val_chunks, offsets must be given"
        st_val, Zv, yv = None, None, None
    Zt, yt = concat_fn(_norm(test_chunks[0], st_val, norm) if st_val else test_chunks[0], test_chunks[1])
    _log(f"evaluating: {len(yt)} test windows"
         + (f", {len(yv)} validation windows" if yv is not None else " (no target validation data)"), verbose)
    pt = booster.predict(xgb.DMatrix(Zt))
    pv = booster.predict(xgb.DMatrix(Zv)) if Zv is not None else None
    offsets_from = "given" if offsets is not None else "target_val"
    if offsets is None:
        _log("fitting offsets on the target's validation recording(s) ...", verbose)
        offsets, _ = optimize_multiclass_offsets(proba_val=pv, y_val=yv, metric=offset_metric,
                                                 seed=seed, bound=offset_bound)
    offsets = np.asarray(offsets, float)
    ypt = np.argmax(np.log(np.clip(pt, 1e-12, 1.0)) + offsets[None, :], axis=1)
    res = {
        "offsets_from": offsets_from,
        "val_auc": roc_auc_score(yv, pv, multi_class="ovr", average="macro") if pv is not None else np.nan,
        "test_auc": roc_auc_score(yt, pt, multi_class="ovr", average="macro"),
        "test_argmax_bal": balanced_accuracy_score(yt, pt.argmax(1)),
        "test_argmax_f1": f1_score(yt, pt.argmax(1), average="macro"),
        "test_offset_bal": balanced_accuracy_score(yt, ypt),
        "test_offset_f1": f1_score(yt, ypt, average="macro"),
        "offsets": offsets, "target_norm": st_val,
        "pred_counts_argmax": np.bincount(pt.argmax(1), minlength=n_cls),
        "pred_counts_offsets": np.bincount(ypt, minlength=n_cls),
    }
    if n_perm:
        assert windows_per_recording or test_rec is not None, "need test_rec or windows_per_recording"
        res.update(recording_permutation_test(pt, yt, windows_per_recording, n_perm=n_perm, seed=seed,
                                              rec=test_rec, y_pred_offsets=ypt, verbose=verbose))
    from sklearn.metrics import confusion_matrix
    labels = list(range(n_cls))
    cm = confusion_matrix(yt, ypt, labels=labels)                       # with offsets
    cm_argmax = confusion_matrix(yt, pt.argmax(1), labels=labels)       # plain argmax
    res["cm_offsets"], res["cm_argmax"] = cm, cm_argmax
    if verbose:
        print(f"[XP] TEST AUC={res['test_auc']:.3f} | argmax bal.acc={res['test_argmax_bal']*100:.1f}% "
              f"macro-F1={res['test_argmax_f1']:.3f} | with offsets bal.acc={res['test_offset_bal']*100:.1f}% "
              f"macro-F1={res['test_offset_f1']:.3f}")
    if show:
        names = class_names or [f"class_{i}" for i in range(n_cls)]
        print(classification_report(yt, ypt, target_names=names, zero_division=0))
        off_lbl = {"given": "offsets from training participants",
                   "target_val": "offsets from test participant's 1st recording"}[offsets_from]
        plot_confusions([cm_argmax, cm], ["plain argmax (no offsets)", off_lbl],
                        class_names=names, suptitle=title, cmap=cmap)
    return res, pv, pt, ypt, cm


def xparticipant_core(train_chunks, val_chunks, test_chunks, concat_fn, norm="none",
                      class_names=None, show=True, cmap="Blues", seed=9, offset_metric="macro_f1",
                      offset_bound=1.0, verbose=True, **train_kw):
    """
    One target participant (leave-one-participant-out).
    train_chunks : list of (Z_chunks[N,128], y[N]) per training participant (chunk level, 40 ms)
    val_chunks, test_chunks : (Z_chunks, y) of the target participant
    concat_fn(Z, y) -> (Z_c, y_c) : temporal concatenation (K) within 20-s recordings
    """
    _norm(np.zeros((1, 1)), (0, 1), norm)                    # validates the mode early
    tr = [concat_fn(_norm(Z, _stats(Z), norm), y) for Z, y in train_chunks]
    booster, info = train_two_stage(tr, seed=seed, verbose=verbose, **train_kw)
    res, pv, pt, ypt, cm = evaluate_target(booster, val_chunks, test_chunks, concat_fn, norm=norm,
                                           n_cls=info["n_classes"], seed=seed, offset_metric=offset_metric,
                                           offset_bound=offset_bound, class_names=class_names, show=show,
                                           cmap=cmap, verbose=verbose)
    res.update(info)
    import json
    booster.set_attr(multiclass_offsets=",".join(f"{o:.17g}" for o in res["offsets"]), normalization=norm,
                     target_norm_mean=json.dumps(res["target_norm"][0].ravel().tolist()),
                     target_norm_sd=json.dumps(res["target_norm"][1].ravel().tolist()))
    return booster, res, pv, pt, ypt, cm


# ----------------------------------------------------------------------------- notebook wrapper
def gen_xparticipant(train_list, val_test_data, val_n=500, fps=1000, K=25, stride=1, clip_seconds=20,
                     chunk_ms=40, ckpt="artifacts_lvmae_1/checkpoint.pt", class_names_list=None, **kw):
    """Same data inputs as gen_train_and_eval_multiclass_classifier_on_embeddings_agg.
    Returns 6 values: booster, res (dict of metrics), proba_val, proba_test, y_pred_test, cm."""
    if class_names_list is not None and "class_names" not in kw:
        kw["class_names"] = class_names_list
    from models.LvMAE_pt import VideoMAE, load_for_resume_and_infer, extract_embeddings_wrapper_one
    from utils.formatstranslator import test2trainformat
    from utils.data import split_by_chunks_v
    from utils.embeddings_utils import make_clip_ids_from_fps, concat_temporal_embeddings_c_stride

    cpc = int(clip_seconds * 1000 / chunk_ms)            # chunks per 20-s recording (500)
    # recording-boundary checks: make_clip_ids_from_fps assumes whole recordings per class
    assert len(train_list) > 0, "empty train_list"
    assert 1 <= K <= cpc, f"K={K} must be in [1, {cpc}]"
    assert stride > 0, "stride must be > 0"
    assert 0 < val_n < val_test_data.shape[1], "val_n must leave test recordings"
    assert val_n % cpc == 0, f"val_n={val_n} is not a whole number of recordings ({cpc} chunks)"
    assert val_test_data.shape[1] % cpc == 0, "target data is not a whole number of recordings"
    for i, d in enumerate(train_list):
        assert d.shape[0] == val_test_data.shape[0], f"train[{i}]: {d.shape[0]} classes vs {val_test_data.shape[0]}"
        assert d.shape[1] > 0 and d.shape[1] % cpc == 0, f"train[{i}]: {d.shape[1]} chunks, not whole recordings"

    model, _, _, _ = load_for_resume_and_infer(VideoMAE, ckpt); model.eval()

    def emb(data):
        X, y = test2trainformat(data, need_to_shuffle_within_category=False)
        Z, y = extract_embeddings_wrapper_one(model, X, np.argmax(y, axis=1))
        return np.asarray(Z), np.asarray(y)

    def concat_fn(Z, y):
        ids = make_clip_ids_from_fps({0: len(Z)}, fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
        return concat_temporal_embeddings_c_stride(Z, y, ids, K, stride=stride)

    val, test = split_by_chunks_v(val_test_data, val_n=val_n)
    train_chunks = [emb(d) for d in train_list]
    return xparticipant_core(train_chunks, emb(val), emb(test), concat_fn, **kw)


def plot_mean_confusion(df, which="offsets", class_names=None, title=None, cmap="Blues"):
    """Mean confusion matrix over participants (row %, each participant weighted equally) plus
    the pooled counts. which: "offsets" | "argmax" | "both". df: from run_splits_stored."""
    import matplotlib.pyplot as plt
    kinds = ["argmax", "offsets"] if which == "both" else [which]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.8 * len(kinds), 4.4))
    axes = np.atleast_1d(axes)
    out = {}
    for ax, kind in zip(axes, kinds):
        cms = [np.asarray(c, float) for c in df[f"cm_{kind}"]]
        pct = np.mean([c / np.maximum(c.sum(1, keepdims=True), 1) for c in cms], axis=0)
        sd = np.std([c / np.maximum(c.sum(1, keepdims=True), 1) for c in cms], axis=0, ddof=1) \
            if len(cms) > 1 else np.zeros_like(pct)
        C = pct.shape[0]; names = class_names or [f"class_{i}" for i in range(C)]
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
        for i in range(C):
            for j in range(C):
                ax.text(j, i, f"{pct[i, j] * 100:.1f}%\n±{sd[i, j] * 100:.1f}", ha="center", va="center",
                        fontsize=9, color="white" if pct[i, j] > 0.5 else "black")
        ax.set_xticks(range(C)); ax.set_xticklabels(names, rotation=45)
        ax.set_yticks(range(C)); ax.set_yticklabels(names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"mean over {len(cms)} participants: {kind}\n"
                     f"balanced acc {np.mean(np.diag(pct)) * 100:.1f}%", fontsize=10)
        out[kind] = {"mean_row_pct": pct * 100, "sd_row_pct": sd * 100, "pooled_counts": np.sum(cms, axis=0)}
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(); plt.show()
    return out
