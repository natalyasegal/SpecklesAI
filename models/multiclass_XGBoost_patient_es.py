"""
Drop-in replacement for models.multiclass_XGBoost.train_eval_xgb_train_api_multiclass_opt_th
that tolerates a validation metric that first gets worse and only later improves.

What changes vs. the original
-----------------------------
1. Early stopping no longer silently uses the LAST entry of eval_metric (mlogloss).
   The metric that drives stopping is chosen explicitly (`es_metric`), default
   "mf1err" = 1 - macro-F1 (primary metric); "berror" = 1 - balanced accuracy.
2. Warm-up: no stopping decision before `es_warmup` rounds. With es_warmup_mode="track"
   (default) an early optimum can still be selected; "ignore" excludes the warm-up rounds.
3. Smoothing: the validation curve is averaged over `es_smooth` rounds before
   comparison (validation = 1 recording/class with heavily overlapping windows -> noisy).
4. Patience (`es_patience`) is counted from the round at which the last improvement
   was observed, never before the warm-up ends; `es_min_delta` sets the minimum gain.
5. The chosen iteration and the full validation curve are printed / returned, so a
   best_iteration of ~0 can no longer go unnoticed.

Signature and return values are identical to the original (extra kwargs only).
"""
__version__ = "2026-12-10"   # supports warmup_mode, min_eligible

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, balanced_accuracy_score

from models.multiclass_XGBoost import (
    optimize_multiclass_offsets,
    get_multiclass_cm_with_percents,
    display_multiclass_cm_with_percents,
    plot_multiclass_roc_ovr,
)


# ----------------------------------------------------------------------------- metrics
def _probs(predt, y):
    p = np.asarray(predt)
    return p.reshape(len(y), -1) if p.ndim == 1 else p


def _balanced_error(predt, dmat):
    """Custom XGBoost metric: 1 - balanced accuracy (lower is better)."""
    y = dmat.get_label().astype(int)
    yp = _probs(predt, y).argmax(axis=1)
    rec = [np.mean(yp[y == c] == c) for c in np.unique(y)]
    return "berror", float(1.0 - np.mean(rec))


def _macro_f1_error(predt, dmat):
    """Custom XGBoost metric: 1 - macro-F1 (lower is better). Penalizes false positives too."""
    from sklearn.metrics import f1_score
    y = dmat.get_label().astype(int)
    p = _probs(predt, y)
    yp = p.argmax(axis=1)
    return "mf1err", float(1.0 - f1_score(y, yp, labels=np.arange(p.shape[1]), average="macro", zero_division=0))


CUSTOM_METRICS = {"berror": _balanced_error, "mf1err": _macro_f1_error}
METRIC_ALIASES = {"f1error": "mf1err", "macro_f1": "mf1err"}


# ----------------------------------------------------------------------------- callback
class PatientEarlyStopping(xgb.callback.TrainingCallback):
    """
    Early stopping with warm-up, smoothing and patience.

    metric_name : name in evals_log ("mf1err", "berror", "merror", "mlogloss", ...)
    warmup      : rounds during which training can never stop
    warmup_mode : "track"  - the best model may still come from the warm-up period
                             (an early optimum is NOT excluded; only stopping is delayed)
                  "ignore" - rounds inside the warm-up can never be selected
    patience    : rounds without (smoothed) improvement before stopping, counted from the
                  round at which the improvement was observed (and never before warm-up ends)
    smooth      : moving-average window (rounds); the selected iteration is the window centre
    best_iteration is ZERO-BASED: the model to use has best_iteration + 1 trees
                  (iteration_range=(0, best_iteration + 1)).
    min_eligible: rounds below this can never be selected (guards against near-empty models
                  whose argmax is decided by noise); 0 = no restriction
    min_delta   : minimum improvement of the smoothed metric
    maximize    : False for error/loss metrics
    """

    def __init__(self, metric_name="mf1err", data_name="val", warmup=300, patience=500,
                 smooth=25, min_delta=0.0, maximize=False, warmup_mode="track", min_eligible=0,
                 verbose=True, init_curve=None, max_minutes=None):
        super().__init__()
        if warmup_mode not in ("track", "ignore"):
            raise ValueError("warmup_mode must be 'track' or 'ignore'")
        self.metric_name, self.data_name = metric_name, data_name
        self.warmup, self.patience, self.smooth = int(warmup), int(patience), max(1, int(smooth))
        self.min_delta, self.maximize, self.verbose = float(min_delta), bool(maximize), verbose
        self.warmup_mode = warmup_mode
        self.min_eligible = int(min_eligible)   # rounds < min_eligible can never be selected
        self.best_score, self.best_iter, self.best_epoch = None, None, None
        self.curve = []
        # init_curve: metric values of rounds trained EARLIER (training continued from a saved model).
        # They are replayed, so the EARLY-STOPPING STATE (best round, patience) continues exactly.
        # This does not make the model itself identical to an uninterrupted run: XGBoost's random
        # subsampling restarts after loading, so the new trees differ slightly.
        self.init_curve = [float(v) for v in (init_curve or [])]
        # max_minutes: wall-clock budget for this training call. Checked in the SAME callback, AFTER the
        # early-stopping step of the round, so the state always covers every trained round.
        self.max_s = None if not max_minutes else float(max_minutes) * 60
        self.time_hit, self._t0, self.provisional = False, None, False
        for e_ in range(len(self.init_curve)):
            self._step(self.init_curve[:e_ + 1], e_)

    def _better(self, a, b):
        return (a > b + self.min_delta) if self.maximize else (a < b - self.min_delta)

    def before_training(self, model):
        import time
        self._t0 = time.time()
        return model

    def after_iteration(self, model, epoch, evals_log):
        import time
        vals = self.init_curve + list(evals_log[self.data_name][self.metric_name])
        if self._step(vals, len(vals) - 1):          # 1) early stopping (global round number)
            return True
        if self.max_s is not None and time.time() - self._t0 > self.max_s:    # 2) then the time budget
            self.time_hit = True
            if self.verbose:
                print(f"[PatientES] time budget reached ({self.max_s / 60:.1f} min) at round {len(vals)}: "
                      f"stopping; the best round so far is used", flush=True)
            return True
        return False

    def _step(self, vals, epoch):
        self.curve = vals
        in_warmup = epoch + 1 < self.warmup
        if len(vals) < self.smooth:                # need a full window: no noisy single-round picks
            return False
        k = self.smooth
        s = float(np.mean(vals[-k:]))

        eligible = (epoch - k // 2) >= self.min_eligible
        if eligible and not (in_warmup and self.warmup_mode == "ignore"):
            if self.best_score is None or self._better(s, self.best_score):
                self.best_score = s
                self.best_iter = max(0, epoch - k // 2)   # model to use: centre of the window
                self.best_epoch = epoch                    # when the improvement was seen
                return False

        if in_warmup:
            return False
        # patience never runs before warm-up ends, nor before any round could be eligible
        first_eligible_epoch = self.min_eligible + self.smooth // 2
        ref = max(self.best_epoch if self.best_epoch is not None else 0, self.warmup - 1,
                  first_eligible_epoch - 1)
        return (epoch - ref) >= self.patience

    def after_training(self, model):
        if self.best_iter is None:
            # fallback: training ended before any round could be selected
            # (e.g. num_boost_round < warmup with warmup_mode="ignore") -> use the full curve
            v = np.asarray(self.curve, dtype=float)
            k = min(self.smooth, len(v))
            sm = np.convolve(v, np.ones(k) / k, mode="valid")
            centres = np.arange(len(sm)) + (k - 1) // 2
            ok = centres >= self.min_eligible                     # respect min_eligible here too
            if not ok.any() and self.time_hit:
                # stopped by the time budget before any round was eligible: keep the model so that the
                # caller can save it and CONTINUE later; provisional selection = last round
                self.best_iter, self.best_score, self.provisional = len(v) - 1, float("nan"), True
                print(f"[PatientES] time budget reached after {len(v)} rounds, before any round >= "
                      f"min_eligible={self.min_eligible} could be selected: provisional best = last round; "
                      f"continue training to get a real selection", flush=True)
                model.set_attr(best_iteration=str(self.best_iter), best_score="nan")
                return model
            if not ok.any():
                raise RuntimeError(f"training stopped after {len(v)} rounds: no round >= min_eligible="
                                   f"{self.min_eligible} can be selected; increase num_boost_round")
            cand = np.where(ok)[0]
            j = int(cand[np.argmax(sm[cand])] if self.maximize else cand[np.argmin(sm[cand])])
            self.best_iter, self.best_score = int(centres[j]), float(sm[j])
            if self.verbose:
                print("[PatientES] warning: no round selected inside the schedule; "
                      "fell back to the best smoothed round of the whole curve.")
        model.set_attr(best_iteration=str(self.best_iter), best_score=str(self.best_score))
        if self.verbose:
            print(f"[PatientES] metric={self.metric_name} | best_iteration={self.best_iter} "
                  f"| smoothed best={self.best_score:.4f} | rounds trained={len(self.curve)}")
        return model


# ----------------------------------------------------------------------------- entry point
def train_eval_xgb_train_api_multiclass_opt_th(
    Z_train_c, y_train_c, Z_val_c, y_val_c, Z_test_c, y_test_c,
    seed=9, class_names=None, show=True, cmap="viridis",
    num_boost_round=5000,
    early_stopping_rounds=None,      # kept for signature compatibility; use es_patience
    offset_metric="macro_f1",
    offset_bound=1.0,
    # --- new options ---
    es_metric="mf1err",              # "mf1err" (1-macro-F1) | "berror" | "merror" | "mlogloss"
    es_warmup_mode="track",          # "track": early optimum still selectable; "ignore": excluded
    es_warmup=300,
    es_patience=500,
    es_smooth=25,
    es_min_delta=1e-4,
    params_override=None,
    verbose_eval=100,
):
    if early_stopping_rounds is not None:
        es_patience = int(early_stopping_rounds)

    for name, val, ok in (("num_boost_round", num_boost_round, num_boost_round > 0),
                          ("es_warmup", es_warmup, es_warmup >= 0),
                          ("es_patience", es_patience, es_patience > 0),
                          ("es_smooth", es_smooth, es_smooth > 0),
                          ("es_min_delta", es_min_delta, es_min_delta >= 0)):
        if not ok:
            raise ValueError(f"invalid {name}={val}")

    y_train_c = np.asarray(y_train_c).reshape(-1).astype(int)
    y_val_c = np.asarray(y_val_c).reshape(-1).astype(int)
    y_test_c = np.asarray(y_test_c).reshape(-1).astype(int)
    n_classes = int(np.max(y_train_c)) + 1

    dtrain = xgb.DMatrix(Z_train_c, label=y_train_c)
    dval = xgb.DMatrix(Z_val_c, label=y_val_c)
    dtest = xgb.DMatrix(Z_test_c, label=y_test_c)

    params = {
        "objective": "multi:softprob", "num_class": n_classes,
        "eval_metric": ["merror", "mlogloss"],
        "seed": seed, "eta": 0.03, "max_depth": 4, "min_child_weight": 5,
        "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 2.0, "alpha": 0.0,
        "gamma": 0.0, "tree_method": "hist",
    }
    if params_override:
        params.update(params_override)

    es_metric = METRIC_ALIASES.get(es_metric, es_metric)
    es = PatientEarlyStopping(metric_name=es_metric, data_name="val", warmup=es_warmup,
                              patience=es_patience, smooth=es_smooth, min_delta=es_min_delta,
                              warmup_mode=es_warmup_mode)
    evals_result = {}
    booster = xgb.train(
        params=params, dtrain=dtrain, num_boost_round=num_boost_round,
        evals=[(dval, "val")],
        custom_metric=CUSTOM_METRICS.get(es_metric),
        callbacks=[es],
        evals_result=evals_result,
        verbose_eval=verbose_eval,
    )
    best_it = int(booster.attr("best_iteration"))
    rng = (0, best_it + 1)
    proba_val = booster.predict(dval, iteration_range=rng)
    proba_test = booster.predict(dtest, iteration_range=rng)

    from sklearn.metrics import f1_score
    raw = {n: (balanced_accuracy_score(y, p.argmax(1)), f1_score(y, p.argmax(1), average="macro", zero_division=0))
           for n, y, p in (("VAL", y_val_c, proba_val), ("TEST", y_test_c, proba_test))}
    print(f"[XGB-MC] best_iteration={best_it} | argmax, no offsets: "
          f"VAL bal.acc={raw['VAL'][0]:.4f} macro-F1={raw['VAL'][1]:.4f} | "
          f"TEST bal.acc={raw['TEST'][0]:.4f} macro-F1={raw['TEST'][1]:.4f}")

    offsets, y_pred_val = optimize_multiclass_offsets(
        proba_val=proba_val, y_val=y_val_c, metric=offset_metric, seed=seed, bound=offset_bound)
    y_pred_test = np.argmax(np.log(np.clip(proba_test, 1e-12, 1.0)) + offsets[None, :], axis=1)

    val_acc = accuracy_score(y_val_c, y_pred_val)
    test_acc = accuracy_score(y_test_c, y_pred_test)
    val_auc = roc_auc_score(y_val_c, proba_val, multi_class="ovr", average="macro")
    test_auc = roc_auc_score(y_test_c, proba_test, multi_class="ovr", average="macro")

    booster.set_attr(multiclass_offsets=",".join(f"{o:.17g}" for o in offsets),
                     multiclass_offset_metric=offset_metric)
    booster.evals_result_ = evals_result  # full validation curves for plotting

    print(f"Optimized multiclass offsets ({offset_metric}):", np.round(offsets, 4))
    print(f"[XGB-MC] VAL : AUC(ovr,macro)={val_auc:.4f} | ACC={val_acc:.4f}")

    if class_names is None:
        class_names = [f"class_{i}" for i in range(proba_test.shape[1])]
    print(classification_report(y_test_c, y_pred_test, target_names=class_names, zero_division=0))
    cm = get_multiclass_cm_with_percents(proba_test, y_test_c, y_pred_test)
    if show:
        display_multiclass_cm_with_percents(cm, class_names, cmap=cmap)
        plot_multiclass_roc_ovr(proba_val, y_val_c, proba_test, y_test_c, class_names=class_names)
        plot_val_curves(evals_result, best_it, es_smooth)

    print("Validation predicted counts:", np.bincount(y_pred_val, minlength=n_classes))
    print("Test predicted counts:", np.bincount(y_pred_test, minlength=n_classes))
    return booster, val_auc, test_auc, val_acc, test_acc, proba_val, proba_test, y_pred_test, y_pred_val, cm


def plot_val_curves(evals_result, best_it, smooth=25):
    import matplotlib.pyplot as plt
    curves = evals_result.get("val", {})
    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.2))
    axes = np.atleast_1d(axes)
    for ax, (name, v) in zip(axes, curves.items()):
        v = np.asarray(v)
        ax.plot(v, lw=0.8, alpha=0.5, label="raw")
        if len(v) >= smooth:
            ax.plot(np.arange(smooth - 1, len(v)) - smooth // 2, np.convolve(v, np.ones(smooth) / smooth, "valid"),
                    lw=1.8, label=f"{smooth}-round mean")
        ax.axvline(best_it, color="k", ls="--", lw=1, label=f"chosen = {best_it}")
        ax.set_title(f"val {name}"); ax.set_xlabel("boosting round")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.show()
