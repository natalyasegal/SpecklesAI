"""
Simple cross-participant experiment: YOU give the encoder and the exact train / val / test participants.

    train_model(run_dir, encoder=6, train=[...], val=[...], target_dir=STORE, K=25, norm="center")
        one XGBoost model, trained on `train`, early-stopped on `val` (mean per-participant macro-F1).
        Time budget per call; if it stops on time, call it again and it continues.
    evaluate(run_dir, test=[1, 6, 14], cal_seconds=(4, 10, 20, 40))
        per test participant:
          - AUC without offsets (the model's probabilities as they are)
          - macro-F1 and accuracy with plain argmax (0 s of calibration)
          - macro-F1 and accuracy after offsets fitted on the first `c` seconds of EACH word of the
            target, for every c in cal_seconds
        The test windows are the SAME for every c: all recordings after the ones the largest
        calibration touches (40 s -> the first 2 recordings of each word are never scored).

Embeddings are read from target_dir/enc{encoder}/... (stored 40-ms embeddings, K-windows built on load).
"""
import os
import json
import math
import time as _time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, confusion_matrix

from models.gen_xparticipant import (DEFAULT_PARAMS, _log, train_inner, auc_macro_ovr, es_settings,
                                     optimize_offsets_per_participant, recording_permutation_test,
                                     plot_confusions)
from models.emb_store import load_embeddings, concat_from_k1, normalize_k1, _window_starts, \
    _check_recording_params                      # needs emb_store.py from 2026-12-09 or later

_CACHE = {}
_PCACHE = {}          # model probabilities per (run, subject, normalization), reused across calls


def clear_cache():
    """Frees the in-memory caches (embeddings, windows, model probabilities). Call it after re-extracting embeddings on disk in the same session:
    the cache does not notice files that were overwritten."""
    _CACHE.clear(); _PCACHE.clear()
    import gc; gc.collect()


def _pos_in_recording(rec):
    """Index of every element inside its recording (elements of a recording must be contiguous)."""
    rec = np.asarray(rec)
    change = np.r_[True, rec[1:] != rec[:-1]]
    if len(np.unique(rec[change])) != change.sum():
        raise ValueError("recordings are not stored contiguously")
    first = np.maximum.accumulate(np.where(change, np.arange(len(rec)), 0))
    return np.arange(len(rec)) - first


def _load_k1(s, encoder, target_dir, id, fps, chunk_ms, clip_seconds):
    key = ("k1", str(target_dir), encoder, s, id, fps, chunk_ms, clip_seconds)
    if key not in _CACHE:
        e = load_embeddings(s, encoder, 1, target_dir, id=id, stride=1)
        _check_recording_params(e["meta"], fps, chunk_ms, clip_seconds)
        _CACHE[key] = e
    return _CACHE[key]


WINDOW_NORMS = ("window", "window_z")


def per_window_normalize(Z, K, norm="window", sd_floor=1e-6):
    """Each K-window (K x D features, chunk-major) normalized with ITS OWN statistics:
    "window"   - subtract the window's mean over its K chunks, per embedding dimension
    "window_z" - and divide by the window's SD over its K chunks, per dimension (floored)
    Uses nothing outside the window, so it needs no data from the target participant."""
    n, F = Z.shape
    assert F % K == 0, f"{F} features are not K={K} chunks"
    W = Z.reshape(n, K, F // K).astype(np.float32, copy=True)
    W -= W.mean(axis=1, keepdims=True)
    if norm == "window_z":
        sd = W.std(axis=1, keepdims=True)
        W /= np.maximum(sd, sd_floor)
    return W.reshape(n, F)


def _windows(e1, K, stride, norm, ref_mask=None):
    """40-ms embeddings -> normalization (stats from ref_mask chunks, default all) -> K-windows,
    plus the chunk position of every window inside its recording.
    norm "window"/"window_z": no participant statistics; every window is normalized with its own."""
    if norm in WINDOW_NORMS:
        if K < 2:
            raise ValueError("per-window normalization needs K >= 2 chunks per window")
        w = concat_from_k1(normalize_k1(e1, "none"), K, stride)
        w["Z"] = per_window_normalize(w["Z"], K, norm)
        w["meta"] = dict(w["meta"], norm=norm, norm_role="per_window")
        starts = _window_starts(e1["rec"], K, stride)
        w["pos"] = _pos_in_recording(e1["rec"])[starts]
        return w
    if norm == "none":
        e = normalize_k1(e1, "none")
    elif ref_mask is None:
        e = normalize_k1(e1, norm, role="train")                 # statistics from all of its chunks
    else:
        e = dict(e1); e["meta"] = dict(e1["meta"])
        ref = e1["Z"][ref_mask]; mu = ref.mean(0)
        if norm == "center":
            e["Z"] = e1["Z"] - mu
        else:
            sd = ref.std(0); sd = np.maximum(sd, 0.1 * np.median(sd) + 1e-12)
            e["Z"] = (e1["Z"] - mu) / sd
        e["meta"].update(norm=norm, norm_role="test")
    w = concat_from_k1(e, K, stride)
    starts = _window_starts(e1["rec"], K, stride)
    w["pos"] = _pos_in_recording(e1["rec"])[starts]            # first chunk of the window in its recording
    return w


def _subject_windows(s, encoder, target_dir, K, stride, norm, id, fps, chunk_ms, clip_seconds, cache=True):
    key = ("w", str(target_dir), encoder, s, K, stride, norm, id, fps, chunk_ms, clip_seconds)
    if cache and key in _CACHE:
        return _CACHE[key], "memory"
    w = _windows(_load_k1(s, encoder, target_dir, id, fps, chunk_ms, clip_seconds), K, stride, norm)
    if cache:
        _CACHE[key] = w
    return w, "disk"


# ----------------------------------------------------------------------------- training
def train_model(run_dir, encoder, train, val, target_dir, K=25, stride=1, norm="none", id="no",
                fps=1000, chunk_ms=40, clip_seconds=20, seed=9, max_minutes=6.5, es_patience=800,
                es_metric="pf1err", auc_every=10, params_override=None, participant_weights=True,
                cache=True, verbose=True, overwrite=False, show=True, **train_kw):
    """
    One model: trained on `train`, early stopping on `val` (both lists of participant numbers).
    Saved as run_dir/model.json (+ model.meta.json); settings in run_dir/run.json.
    max_minutes : budget for the whole call (loading + training + saving). If training is stopped by
                  the budget, calling again with the same arguments continues it.
    norm        : "none" (default; strict zero-shot possible) | "center" | "zscore" - every TRAINING
                  participant with its own statistics; the test participant as set in evaluate().
                  "window" | "window_z" - every 1-s window (K chunks) with ITS OWN mean (and SD) per
                  embedding dimension, for training and test alike; needs no target statistics.
    """
    t_start = _time.time()
    train, val = [int(s) for s in train], [int(s) for s in val]
    if set(train) & set(val):
        raise ValueError(f"S{sorted(set(train) & set(val))} are in both train and val")
    params = dict(DEFAULT_PARAMS, seed=seed)
    if params_override:
        params.update(params_override)
    cfg = {"encoder": int(encoder), "train": train, "val": val, "target_dir": str(target_dir), "K": int(K),
           "stride": int(stride), "norm": norm, "id": id, "fps": fps, "chunk_ms": chunk_ms,
           "clip_seconds": clip_seconds, "seed": int(seed), "es_metric": es_metric,
           "participant_weights": bool(participant_weights),
           "params": {k: v for k, v in params.items() if k != "device"},
           "early_stopping": es_settings(es_patience=es_patience, es_metric=es_metric, auc_every=auc_every,
                                         participant_weights=participant_weights, **train_kw)}
    os.makedirs(run_dir, exist_ok=True)
    p_cfg = os.path.join(run_dir, "run.json")
    if os.path.exists(p_cfg):
        old = json.load(open(p_cfg))
        if "early_stopping" not in old:            # run started before these settings were stored
            _log("run.json has no early-stopping settings (older run): storing the current ones", verbose)
            old["early_stopping"] = cfg["early_stopping"]
            old["early_stopping_migrated"] = True     # assumed, not verified, to match the original run
            json.dump(old, open(p_cfg, "w"), indent=1)
        diff = {k: (old.get(k), v) for k, v in cfg.items() if json.dumps(old.get(k)) != json.dumps(v)}
        if diff:
            raise ValueError(f"{run_dir} holds a model with other settings: {diff}. Use a new run_dir.")
    else:
        json.dump(cfg, open(p_cfg, "w"), indent=1)

    out = os.path.join(run_dir, "model")
    prev = None
    if os.path.exists(out + ".meta.json") and not overwrite:
        prev = json.load(open(out + ".meta.json"))
        if not prev["stopped_by_time"]:
            _log(f"model already finished ({prev['rounds']} rounds) - skipping (overwrite=True to retrain)", verbose)
            if show:
                plot_training_curves(run_dir)
            return prev
        _log(f"continuing: {prev['rounds_trained']} rounds trained so far (best {prev['rounds']})", verbose)

    _log(f"===== encoder {encoder} | train S{train} | val S{val} | K={K} ({K * chunk_ms} ms) stride={stride} "
         f"| norm={norm} | budget {max_minutes} min =====", verbose)
    tr, shas = [], set()
    for s in train + val:
        w, src = _subject_windows(s, encoder, target_dir, K, stride, norm, id, fps, chunk_ms, clip_seconds, cache)
        tr.append((w["Z"], w["y"])); shas.add(w["meta"]["ckpt_sha256"])
        _log(f"S{s} ({'train' if s in train else 'val'}, {src}): {w['Z'].shape[0]} windows x "
             f"{w['Z'].shape[1]} features", verbose)
    if len(shas) != 1:
        raise RuntimeError("participants were embedded with different encoder checkpoints")
    if prev is not None and prev["ckpt_sha256"] not in shas:
        raise RuntimeError("cannot continue: the embeddings now come from a different encoder checkpoint "
                           "than the saved model was trained on")
    n_cls = int(max(y.max() for _, y in tr)) + 1
    params["num_class"] = n_cls
    left = max_minutes - (_time.time() - t_start) / 60 - 0.4 if max_minutes else None
    if left is not None and left < 0.5:
        raise RuntimeError(f"only {left:.1f} min left for training after loading; raise max_minutes")
    init_model = init_curves = None
    if prev is not None:
        init_model = xgb.Booster(); init_model.load_model(out + ".json"); init_curves = prev["curves"]
    es_idx = list(range(len(train), len(train) + len(val)))
    d = train_inner(tr, es_idx, params, n_cls, participant_weights=participant_weights,
                    es_patience=es_patience, es_metric=es_metric, auc_every=auc_every, max_minutes=left,
                    source_offsets=False, seed=seed, verbose=verbose, label="model",
                    init_model=init_model, init_curves=init_curves, **train_kw)
    d.pop("booster").save_model(out + ".json")
    meta = {"rounds": d["rounds"], "rounds_trained": d["rounds_trained"], "stopped_by_time": d["stopped_by_time"],
            "val_macroF1": d["macroF1"], "val_auc": d["auc"],
            "val_per_participant": {f"S{s}": {"macroF1": f, "auc": a}
                                    for s, (f, a) in zip(val, d["per_participant_f1_auc"])},
            "ckpt_sha256": shas.pop(), "n_classes": n_cls, "curves": d["curves"],
            "train_minutes": d["minutes"] + (prev["train_minutes"] if prev else 0),
            "provisional_selection": d.get("provisional_selection", False)}
    meta["consistency_error"] = d.get("consistency_error")
    json.dump(meta, open(out + ".meta.json", "w"))
    if meta["consistency_error"]:          # saved FIRST, so nothing is lost; the next call repairs it
        raise RuntimeError(f"saved, but: {meta['consistency_error']}. Run the same call again: it continues "
                           f"from the rounds that the model and the curves have in common.")
    _log(f"saved | best {meta['rounds']} of {meta['rounds_trained']} rounds | val macro-F1 "
         f"{meta['val_macroF1']:.3f} AUC {meta['val_auc']:.3f} | per val participant {meta['val_per_participant']}"
         + (" | NOT FINISHED (time budget): run again to continue" if meta["stopped_by_time"]
            else " | finished (early stopping)"), verbose)
    if show:
        plot_training_curves(run_dir)
    return meta


def plot_training_curves(run_dir, smooth=25):
    """Validation curves of the model (val participants): loss, accuracy, macro-F1, AUC vs round."""
    import matplotlib.pyplot as plt
    meta = json.load(open(os.path.join(run_dir, "model.meta.json")))
    cfg = json.load(open(os.path.join(run_dir, "run.json")))
    c = meta["curves"]; best = meta["rounds"]
    panels = [("mlogloss", "loss (mlogloss)", lambda v: v), ("merror", "accuracy", lambda v: 1 - v),
              ("pf1err", "macro-F1 (mean per participant)", lambda v: 1 - v),
              ("pauc", "macro-AUC (mean per participant)", lambda v: v)]
    chance = {"accuracy": 0.25, "macro-F1 (mean per participant)": 0.25, "macro-AUC (mean per participant)": 0.5}
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for ax, (key, name, f) in zip(axes, panels):
        if key not in c:
            ax.set_visible(False); continue
        v = f(np.asarray(c[key], float)); x = np.arange(len(v))
        ax.plot(x, v, lw=0.6, alpha=0.4, label="per round")
        if len(v) >= smooth:
            ax.plot(x[smooth // 2: smooth // 2 + len(v) - smooth + 1],
                    np.convolve(v, np.ones(smooth) / smooth, mode="valid"), lw=1.8, label=f"smoothed ({smooth})")
        ax.axvline(best, ls="--", c="k", lw=1, label=f"chosen round {best}")
        if name in chance:
            ax.axhline(chance[name], c="grey", lw=0.8, label="chance")
        ax.set(title=f"VAL {name}", xlabel="boosting round")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"encoder {cfg['encoder']} | train S{cfg['train']} | val S{cfg['val']} | K={cfg['K']} | "
                 f"norm={cfg['norm']}" + (" | STOPPED BY TIME" if meta["stopped_by_time"] else ""), fontsize=10)
    fig.tight_layout(); plt.show()


# ----------------------------------------------------------------------------- evaluation
def experiment_label(norm, target_stats, cal_s):
    """What a result row means scientifically (report this in the paper)."""
    if norm == "none" or norm in WINDOW_NORMS:
        pre = "" if norm == "none" else f"per-window normalization ({norm}), "
        return (pre + "strict zero-shot") if cal_s == 0 else pre + f"calibrated offsets ({cal_s:g} s/word)"
    if target_stats == "all":
        base = "transductive normalization (all unlabelled target data)"
    elif not isinstance(target_stats, str):
        base = f"prospective normalization (first {float(target_stats):g} s/word)"
    else:
        base = f"prospective normalization ({cal_s:g} s/word calibration data)"
    return base if cal_s == 0 else f"{base} + calibrated offsets ({cal_s:g} s/word)"


def evaluate(run_dir, test, cal_seconds=(4, 10, 20, 40), target_stats="calibration", class_names=None,
             show=True, verbose=True, n_perm=1000, offset_bound=1.0, save=True, require_finished=True,
             test_norm=None, calibration="offsets", recal_C=1.0, on_validation=False):
    """
    calibration  : how the calibration seconds are used
                   "offsets" - one additive offset per word on log p (4 numbers; cannot swap words)
                   "matrix"  - 4x4 recalibration: multinomial logistic regression on the model's 4
                               log-probabilities (20 numbers), fitted on the calibration windows only;
                               can undo swapped and inverted words. recal_C = inverse L2 strength.
    test_norm    : None (default) - the test participant is normalized like the model's training data
                   (norm of the run + target_stats).
                   "window" | "window_z" - ONLY the test windows are normalized, each 1-s window with its
                   own mean (and SD) per embedding dimension; the model is reused as trained.
                   Needs no statistics from the test participant (target_stats is then ignored).
    test         : participant numbers to test (never in train/val of the model).
    cal_seconds  : seconds of EACH word used to fit the offsets (taken from the start of the target's
                   first recordings of that word, in order: 40 s = the first two 20-s recordings).
    target_stats : normalization statistics of the test participant (only if norm != "none"; with
                   norm="none" the 0-s row is strict zero-shot):
                   "all"         - mean (and SD) of ALL its windows, no labels used (transductive);
                                   AUC without offsets is then the same for every calibration amount
                   "calibration" - only the calibration data (a new user has nothing else yet);
                                   AUC is then reported per calibration amount
                   a number, e.g. 4 - FIXED: the first 4 s of each word, for every calibration amount
                                   (centering data and offset data can then differ: 4 s for the mean,
                                   0/4/10/20/40 s for the offsets). Those seconds are never scored.
    Every result (AUC, macro-F1, accuracy) is computed on the SAME test windows for all amounts.
    Returns a DataFrame: one row per test participant and calibration amount (0 = no offsets).
    """
    if json.load(open(os.path.join(run_dir, "run.json")))["norm"] in WINDOW_NORMS:
        target_stats = "all"          # irrelevant: windows use only their own statistics
    if test_norm is not None:
        assert test_norm in WINDOW_NORMS, f"test_norm must be one of {WINDOW_NORMS}"
        target_stats = "all"          # ignored: each test window uses only its own statistics
    fixed = not isinstance(target_stats, str)
    if fixed:
        target_stats = float(target_stats)
        assert target_stats > 0, "target_stats in seconds must be > 0"
    else:
        assert target_stats in ("all", "calibration"), target_stats
    ts_tag = f"stats{target_stats:g}s" if fixed else target_stats
    if test_norm is not None:
        ts_tag = f"testnorm-{test_norm}"
    assert calibration in ("offsets", "matrix"), calibration
    if calibration == "matrix":
        ts_tag = f"{ts_tag}_matrixC{recal_C:g}"
    for f in ("run.json", "model.meta.json", "model.json"):
        if not os.path.exists(os.path.join(run_dir, f)):
            raise FileNotFoundError(
                f"{os.path.join(run_dir, f)} not found (working directory: {os.getcwd()}). No model has been "
                f"trained in this folder yet: run train_model({run_dir!r}, ...) first, with the same folder.")
    cfg = json.load(open(os.path.join(run_dir, "run.json")))
    meta = json.load(open(os.path.join(run_dir, "model.meta.json")))
    why = ("inconsistent (" + str(meta["consistency_error"]) + ")" if meta.get("consistency_error") else
           "no eligible round yet (provisional)" if meta.get("provisional_selection") else
           "stopped by the time budget, not by early stopping" if meta["stopped_by_time"] else None)
    if why:
        if require_finished:
            raise RuntimeError(f"the model is not finished: {why}. Run train_model(...) again to continue, or "
                               f"pass require_finished=False for an exploratory evaluation.")
        _log(f"WARNING (exploratory): the model is not finished: {why}", verbose)
    forbidden = cfg["train"] if on_validation else cfg["train"] + cfg["val"]
    overlap = set(test) & set(forbidden)
    if overlap:
        raise ValueError(f"S{sorted(overlap)} were used for " + ("training" if on_validation else
                                                                 "training/validation"))
    if on_validation and not set(test) <= set(cfg["val"]):
        raise ValueError(f"on_validation=True: test must be validation participants {cfg['val']}")
    b = xgb.Booster(); b.load_model(os.path.join(run_dir, "model.json"))
    import hashlib
    with open(os.path.join(run_dir, "model.json"), "rb") as fh:      # identifies THIS trained model
        model_sha = hashlib.sha256(fh.read()).hexdigest()
    r = meta["rounds"]; n_cls = meta["n_classes"]
    K, stride, norm, m = cfg["K"], cfg["stride"], cfg["norm"], cfg["encoder"]
    cal_seconds = sorted(set(float(c) for c in cal_seconds if float(c) > 0))     # () -> zero-shot only
    if norm not in ("none",) + WINDOW_NORMS and target_stats == "calibration" and not cal_seconds:
        raise ValueError(f'norm="{norm}" with target_stats="calibration" needs calibration data '
                         f'(cal_seconds is empty); use target_stats="all" or give cal_seconds')
    win_s = K * cfg["chunk_ms"] / 1000.0
    if any(c < win_s for c in cal_seconds):
        raise ValueError(f"every calibration amount must hold at least one complete {win_s:g}-s window "
                         f"(K={K}); got {cal_seconds}")
    names = class_names or [f"class_{i}" for i in range(n_cls)]
    rows = []
    for s in test:
        t0 = _time.time()
        e1 = _load_k1(s, m, cfg["target_dir"], cfg["id"], cfg["fps"], cfg["chunk_ms"], cfg["clip_seconds"])
        if e1["meta"]["ckpt_sha256"] != meta["ckpt_sha256"]:
            raise RuntimeError(f"S{s}: embedded with a different checkpoint than the training data")
        cpr = e1["meta"].get("chunks_per_recording", 500)
        cps = 1000.0 / cfg["chunk_ms"]                                   # chunks per second
        max_cal = int(round(max(cal_seconds + ([target_stats] if fixed else []), default=0) * cps))
        n_skip = math.ceil(max_cal / cpr)                                 # recordings per word never scored
        rpc = e1["meta"]["recordings_per_class"]
        if n_skip >= rpc:
            raise ValueError(f"S{s}: {max_cal / cps:g} s per word leaves no test recordings")
        pos1 = _pos_in_recording(e1["rec"])
        gpos1 = e1["rec_in_class"] * cpr + pos1                           # chunk position within its word

        def windows_for(stats_chunks):
            w = _windows(e1, K, stride, test_norm or norm, ref_mask=stats_chunks)
            return w, w["rec_in_class"] * cpr + w["pos"]

        same_windows = (norm == "none" or norm in WINDOW_NORMS or target_stats == "all" or fixed
                        or test_norm is not None)
        if norm == "none" or target_stats == "all":
            w_all, gpos = windows_for(None)
        elif fixed:                                        # mean from the first target_stats s of each word
            w_all, gpos = windows_for(gpos1 < int(round(target_stats * cps)))
        test_mask = None
        res_s, last_cal = [], None
        for c in [0.0] + cal_seconds:
            nc = int(round(c * cps))
            if norm != "none" and not fixed and target_stats == "calibration":
                if c == 0:
                    continue                          # no data -> no statistics; shown per amount below
                w_all, gpos = windows_for(gpos1 < nc)
            if test_mask is None:
                test_mask = w_all["rec_in_class"] >= n_skip
            if same_windows:                                   # same windows for every amount: predict once
                if c == 0:
                    pkey = (os.path.abspath(run_dir), model_sha, s, str(ts_tag).split("_matrix")[0], r)
                    if pkey not in _PCACHE:
                        _PCACHE[pkey] = b.predict(xgb.DMatrix(w_all["Z"]), iteration_range=(0, r))
                    P = _PCACHE[pkey]
            else:
                P = b.predict(xgb.DMatrix(w_all["Z"]), iteration_range=(0, r))
            Pt, yt, rt = P[test_mask], w_all["y"][test_mask], w_all["rec"][test_mask]
            auc = auc_macro_ovr(yt, Pt)
            Pt_out, recal = Pt, None                  # probabilities behind the decisions
            if c == 0:
                off = np.zeros(n_cls); ncal = 0
            else:
                cal = gpos + K <= nc                                       # windows fully inside the first c s
                ncal = int(cal.sum())
                if calibration == "offsets":
                    off = optimize_offsets_per_participant(P[cal], w_all["y"][cal], np.zeros(ncal), bound=offset_bound)
                else:
                    from sklearn.linear_model import LogisticRegression
                    lg = lambda Q: np.log(np.clip(Q, 1e-12, 1))
                    recal = LogisticRegression(C=recal_C, max_iter=2000)    # multinomial for 4 classes
                    recal.fit(lg(P[cal]), w_all["y"][cal])
                    if len(recal.classes_) != n_cls:
                        raise ValueError(f"S{s}: calibration data holds only words {recal.classes_}")
                    Pt_out = recal.predict_proba(lg(Pt)); off = np.zeros(n_cls)
            if recal is None and c > 0:                # offsets: the renormalized adjusted probabilities
                lp = np.log(np.clip(Pt, 1e-12, 1.0)) + off[None, :]
                Pt_out = np.exp(lp - lp.max(axis=1, keepdims=True))
                Pt_out /= Pt_out.sum(axis=1, keepdims=True)
            yp = np.argmax(Pt_out, axis=1) if c > 0 else np.argmax(Pt, axis=1)
            if c > 0:
                if recal is not None:
                    ypc = recal.predict(np.log(np.clip(P[cal], 1e-12, 1)))
                else:
                    ypc = np.argmax(np.log(np.clip(P[cal], 1e-12, 1)) + off[None, :], axis=1)
                auc_cal = auc_macro_ovr(w_all["y"][cal], P[cal])
                cal_counts = np.bincount(ypc, minlength=n_cls).tolist()
                last_cal = (P[cal], w_all["y"][cal], c)
            else:
                auc_cal, cal_counts = np.nan, None
            row = {"subject": s, "encoder": m, "K": K, "norm": norm, "target_stats": target_stats,
                   "evaluation_set": "validation" if on_validation else "test", "model_sha256": model_sha,
                   "experiment": ((experiment_label(norm, target_stats, c) if test_norm is None else
                                  f"model norm={norm}; TEST windows normalized per window ({test_norm}), "
                                  + ("no offsets" if c == 0 else f"calibrated offsets ({c:g} s/word)"))
                                  ).replace("calibrated offsets", "4x4 recalibration" if calibration == "matrix"
                                            else "calibrated offsets"),
                   "calibration": "none" if c == 0 else calibration,
                   "auc_after_calibration": auc_macro_ovr(yt, Pt_out),
                   "recal_coef": None if recal is None else recal.coef_.tolist(),          # full precision
                   "recal_intercept": None if recal is None else recal.intercept_.tolist(),
                   "recal_classes": None if recal is None else recal.classes_.tolist(),
                   "recal_C": float(recal_C) if recal is not None else None,
                   "test_norm": test_norm, "offset_bound": float(offset_bound),
                   "cal_s_per_word": c, "n_cal_windows": ncal, "n_test_windows": int(len(yt)),
                   "test_recordings_per_word": rpc - n_skip, "auc_no_offsets": auc,
                   "macro_f1": f1_score(yt, yp, labels=np.arange(n_cls), average="macro", zero_division=0),
                   "accuracy": accuracy_score(yt, yp), "balanced_accuracy": balanced_accuracy_score(yt, yp),
                   "offsets": [float(o) for o in off], "auc_cal": auc_cal,
                   "cal_pred_counts": cal_counts, "test_pred_counts": np.bincount(yp, minlength=n_cls).tolist(),
                   "cm": confusion_matrix(yt, yp, labels=np.arange(n_cls)),
                   # balanced accuracy of each test recording number (1 = first recording of every word)
                   "per_recording": {int(q) + 1: float(balanced_accuracy_score(yt[ri == q], yp[ri == q]))
                                     for ri in [w_all["rec_in_class"][test_mask]] for q in np.unique(ri)
                                     if len(np.unique(yt[ri == q])) == n_cls}}
            if n_perm:
                pv = recording_permutation_test(Pt, yt, rec=rt, n_perm=n_perm, seed=cfg["seed"],
                                                y_pred_offsets=yp, verbose=False)
                row.update(p_auc=pv["perm_p_auc"], p_macro_f1=pv["perm_p_offset_f1"],
                           p_balanced_accuracy=pv["perm_p_offset_bal"])
                if c > 0:
                    row["p_auc_after_calibration"] = recording_permutation_test(
                        Pt_out, yt, rec=rt, n_perm=n_perm, seed=cfg["seed"], verbose=False)["perm_p_auc"]
            res_s.append(row)
            _log(f"S{s} | {row['experiment']} | calibration {c:g} s/word ({ncal} windows) | AUC {auc:.3f}"
                 + (f" (p={row['p_auc']:.3f})" if n_perm else "")
                 + f" | macro-F1 {row['macro_f1']:.3f} | accuracy {row['accuracy'] * 100:.1f}%"
                 + (f" (p={row['p_balanced_accuracy']:.3f})" if n_perm else "")
                 + (f" | offsets {np.round(off, 2)}" if recal is None else
                    f" | 4x4 recalibration: AUC after {row['auc_after_calibration']:.3f}"
                    + (f" (p={row['p_auc_after_calibration']:.3f})" if n_perm else "")), verbose)
        rows += res_s
        if show:
            for q in res_s:
                print(f"\n--- S{s} | {q['experiment']} | " + ("no offsets (plain argmax)" if q["cal_s_per_word"] == 0 else
                      f"offsets fitted on {q['cal_s_per_word']:g} s per word ({q['n_cal_windows']} windows)") + " ---")
                if q["cal_s_per_word"] > 0:
                    print(f"Macro-AUC VAL (mean per class):  {q['auc_cal']:.4f}   (calibration windows)")
                print(f"Macro-AUC TEST (mean per class): {q['auc_no_offsets']:.4f}")
                if q.get("recal_coef") is not None:
                    print(f"4x4 recalibration (rows = words, columns = log p of help/tea/stop/home):\n"
                          f"{np.round(np.array(q['recal_coef']), 3)}\nintercepts "
                          f"{np.round(np.array(q['recal_intercept']), 3)}")
                    print(f"Macro-AUC TEST after recalibration: {q['auc_after_calibration']:.4f}")
                else:
                    print(f"Offsets: {np.round(q['offsets'], 4)}")
                if q["cal_pred_counts"] is not None:
                    print(f"Validation predicted counts: {np.array(q['cal_pred_counts'])}")
                print(f"Test predicted counts: {np.array(q['test_pred_counts'])}")
                print(f"Macro accuracy (balanced): {q['balanced_accuracy'] * 100:.3f}")
                print(f"Macro F1: {q['macro_f1']:.4f}")
            if last_cal is not None:
                from models.multiclass_XGBoost import plot_multiclass_roc_ovr
                plot_multiclass_roc_ovr(last_cal[0], last_cal[1], Pt, yt, class_names=names,
                                        title=f"S{s} ROC (OvR) BEFORE calibration (model probabilities): "
                                              f"VAL = calibration {last_cal[2]:g} s/word, TEST = {len(yt)} windows")
            plot_confusions([q["cm"] for q in res_s],
                            [("no offsets" if q["cal_s_per_word"] == 0 else f"offsets: {q['cal_s_per_word']:g} s/word")
                             + f"\nF1 {q['macro_f1']:.2f}" for q in res_s],
                            class_names=names,
                            suptitle=f"S{s} | encoder {m} | K={K} | norm={norm} ({ts_tag}) | "
                                     f"test: {res_s[0]['n_test_windows']} windows, last "
                                     f"{rpc - n_skip} recordings per word | AUC (no offsets) "
                                     f"{res_s[0]['auc_no_offsets']:.3f}")
        _log(f"S{s} done in {(_time.time() - t0) / 60:.1f} min", verbose)
        if save:
            pd.DataFrame(res_s).to_pickle(os.path.join(run_dir, f"eval_S{s}_{ts_tag}_bound{offset_bound:g}_cal{'-'.join(f'{c:g}' for c in cal_seconds) or '0'}.pkl"))
    return pd.DataFrame(rows)


_CONFIG_COLS = ("norm", "target_stats", "test_norm", "calibration_method", "offset_bound", "recal_C",
                "encoder", "K")


def _check_one_config(df, allow_mixed=False, where=""):
    """pivot_table averages duplicates: refuse to silently average DIFFERENT strategies."""
    d = df.copy()
    if "calibration" in d:
        d["calibration_method"] = d["calibration"]
    general = ("evaluation_set", "norm", "target_stats", "test_norm", "encoder", "K")          # every row, 0 s included
    specific = ("calibration_method", "offset_bound", "recal_C")           # only rows with calibration
    for subset, keys in ((d, general), (d[d["cal_s_per_word"] > 0], specific)):
        cols = [c for c in keys if c in subset]
        if not cols or subset.empty:
            continue
        combos = subset[cols].astype(str).drop_duplicates()
        if len(combos) > 1 and not allow_mixed:
            raise ValueError(f"{where}: the results mix {len(combos)} different configurations ({cols}); "
                             f"averaging them is rarely intended. Filter to one configuration, or pass "
                             f"allow_mixed=True.\n{combos.to_string(index=False)}")
    # the same participant evaluated more than once must have been scored on the same test recordings
    if {"test_recordings_per_word", "n_test_windows"} <= set(df.columns) and not allow_mixed:
        sizes = df.groupby("subject")[["test_recordings_per_word", "n_test_windows"]].nunique()
        bad = sizes[(sizes > 1).any(axis=1)].index.tolist()
        if bad:
            raise ValueError(f"{where}: S{bad} were scored on different test sets in different runs (e.g. "
                             f"max calibration 10 s vs 40 s changes the test recordings). Use the same "
                             f"cal_seconds / target_stats in every run, or pass allow_mixed=True.")
    dup = df.groupby(["subject", "cal_s_per_word"]).size()
    if (dup > 1).any():
        print(f"NOTE ({where}): S{sorted(set(dup[dup > 1].index.get_level_values(0)))} appear in several "
              f"runs/splits; their results are AVERAGED per participant.")


def results_table(df, allow_mixed=False):
    """Wide table: one row per participant; AUC without offsets (per amount if it changes with the
    normalization), then accuracy and macro-F1 per calibration amount, plus a mean row.
    Refuses results that mix configurations (normalization, calibration, bounds, C, encoder, K)
    unless allow_mixed=True; participants occurring in several splits are averaged (with a note)."""
    _check_one_config(df, allow_mixed, "results_table")
    d = df.copy()
    vals = ["auc_no_offsets", "macro_f1", "accuracy"]
    wide = d.pivot_table(index="subject", columns="cal_s_per_word", values=vals)
    # AUC is shown per calibration amount only when it actually changes (target_stats="calibration":
    # the normalization statistics change with the amount); otherwise one AUC column
    auc = wide["auc_no_offsets"]
    if np.allclose(auc.values, auc.values[:, :1], atol=1e-12, equal_nan=True):
        auc_cols = auc.iloc[:, :1].set_axis(["AUC (no offsets)"], axis=1)
    else:
        auc_cols = auc.set_axis([f"AUC (no offsets) @{c:g}s" for c in auc.columns], axis=1)
    if "auc_after_calibration" in d and not np.allclose(d["auc_after_calibration"], d["auc_no_offsets"]):
        ac = d.pivot_table(index="subject", columns="cal_s_per_word", values="auc_after_calibration")
        ac = ac.loc[:, ac.columns > 0]                 # 0 s = no calibration (absent in some modes)
        ac.columns = [f"AUC after calibration @{c:g}s" for c in ac.columns]
        auc_cols = pd.concat([auc_cols, ac], axis=1)
    rest = wide[["accuracy", "macro_f1"]]
    rest.columns = [f"{v} @{c:g}s" for v, c in rest.columns]
    out = pd.concat([auc_cols, rest], axis=1)
    out.loc["mean"] = out.mean()
    return out.round(3)


def plot_calibration_curve(df, metric="accuracy", title=None, exclude=(), ax=None, show=True,
                           allow_mixed=False):
    """Graph "g1": test score vs calibration data per word, one line per test participant + mean + chance.
    df     : evaluate() results (one or several runs concatenated; one row per subject x amount)
    metric : "accuracy" | "balanced_accuracy" | "macro_f1"
    exclude: participants left out of the MEAN (still drawn, dashed)."""
    import matplotlib.pyplot as plt
    _check_one_config(df, allow_mixed, "plot_calibration_curve")
    d = df.copy()
    tab = d.pivot_table(index="cal_s_per_word", columns="subject", values=metric).sort_index()
    scale = 100.0 if metric != "macro_f1" else 1.0
    tab = tab * scale
    x = np.arange(len(tab.index)); labels = [f"{c:g} s" for c in tab.index]
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for s in tab.columns:
        ax.plot(x, tab[s].values, marker="o", lw=1.4, ls="--" if s in exclude else "-", label=f"S{s}")
    keep = [s for s in tab.columns if s not in exclude]
    ax.plot(x, tab[keep].mean(axis=1).values, marker="s", lw=2.8, c="k",
            label="mean" + (f" (without S{list(exclude)})" if exclude else ""))
    n_cls = len(d["cm"].iloc[0]) if "cm" in d else 4
    ax.axhline(scale / n_cls, c="grey", lw=1, ls=":", label="chance")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("classifier calibration data per word")
    ax.set_ylabel({"accuracy": "accuracy (%)", "balanced_accuracy": "balanced accuracy (%)",
                   "macro_f1": "macro-F1"}[metric])
    if title is None:
        r = d.iloc[0]
        title = (f"Test {metric.replace('_', ' ')} vs calibration data (encoder {r['encoder']}, K={r['K']}, "
                 f"norm={r['norm']}, target stats={r['target_stats']})")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    if show:
        plt.tight_layout(); plt.show()
    return tab



def select_recal_C(run_dir, cal_seconds_per_word=4, Cs=(0.01, 0.1, 1.0, 10.0), target_stats="same",
                   metric="macro_f1", class_names=None, verbose=True, plot=True):
    """
    Chooses the 4x4-recalibration strength recal_C on the model's VALIDATION participants (never on
    the test participants): for each C, the same procedure as the test evaluation (centering and
    recalibration from the first cal_seconds_per_word s of each word, scoring on the remaining
    recordings), mean over validation participants of `metric`.
    target_stats="same" -> centering from the same seconds as the calibration (as in the CAL loop).
    Returns (best_C, table). Then: evaluate(..., calibration="matrix", recal_C=best_C).
    """
    cfg = json.load(open(os.path.join(run_dir, "run.json")))
    ts = cal_seconds_per_word if target_stats == "same" else target_stats
    rows = []
    for C in Cs:
        d = evaluate(run_dir, test=cfg["val"], cal_seconds=(cal_seconds_per_word,), target_stats=ts,
                     calibration="matrix", recal_C=C, on_validation=True, class_names=class_names,
                     show=False, verbose=False, n_perm=0, save=False)
        d = d[d["cal_s_per_word"] > 0]
        for _, q in d.iterrows():
            rows.append({"C": C, "subject": q["subject"], "macro_f1": q["macro_f1"],
                         "balanced_accuracy": q["balanced_accuracy"], "accuracy": q["accuracy"]})
        _log(f"recal_C={C:g}: validation S{cfg['val']} mean {metric} "
             f"{np.mean([r[metric] for r in rows if r['C'] == C]):.3f}", verbose)
    tab = pd.DataFrame(rows).pivot_table(index="C", columns="subject", values=metric)
    tab["mean"] = tab.mean(axis=1)
    best = float(tab["mean"].idxmax())
    _log(f"chosen recal_C = {best:g} (validation participants S{cfg['val']}, {metric}, "
         f"{cal_seconds_per_word:g} s/word)", verbose)
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for c in tab.columns:
            ax.plot(tab.index, tab[c], marker="o", lw=2.5 if c == "mean" else 1,
                    c="k" if c == "mean" else None, label=c if c == "mean" else f"S{c}")
        ax.set_xscale("log"); ax.axvline(best, ls="--", c="grey")
        ax.set(xlabel="recal_C (inverse regularization)", ylabel=metric,
               title=f"choosing recal_C on validation participants ({cal_seconds_per_word:g} s/word)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); plt.show()
    return best, tab.round(3)


def plot_per_recording(df, cal_s=None, title=None, allow_mixed=False, show=True):
    """Balanced accuracy per test recording number (2, 3, ...), one line per participant + mean.
    A flat curve means the calibration stays valid across the whole session."""
    import matplotlib.pyplot as plt
    _check_one_config(df, allow_mixed, "plot_per_recording")
    d = df[df["cal_s_per_word"] > 0] if cal_s is None else df[df["cal_s_per_word"] == cal_s]
    if d.empty:
        raise ValueError("no calibrated rows for that amount")
    if cal_s is None and d["cal_s_per_word"].nunique() > 1:
        raise ValueError(f"several calibration amounts {sorted(d['cal_s_per_word'].unique())}: choose cal_s")
    records = [{"subject": q["subject"], "recording": int(rec), "accuracy": acc}
               for _, q in d.iterrows() for rec, acc in q["per_recording"].items()]
    # repeated runs of one participant are averaged first, so every participant has equal weight
    tab = pd.DataFrame(records).pivot_table(index="recording", columns="subject", values="accuracy",
                                            aggfunc="mean").sort_index() * 100
    tab.columns = [f"S{c}" for c in tab.columns]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for c in tab.columns:
        ax.plot(tab.index, tab[c], marker="o", lw=1.2, label=c)
    ax.plot(tab.index, tab.mean(axis=1), marker="s", lw=2.8, c="k", label="mean")
    ax.axhline(25, c="grey", ls=":", lw=1, label="chance")
    ax.set(xlabel="test recording number (per word)", ylabel="balanced accuracy (%)",
           title=title or f"accuracy per test recording ({d['cal_s_per_word'].iloc[0]:g} s/word calibration)")
    ax.set_xticks(tab.index); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    if show:
        plt.show()
    return tab.round(1)
