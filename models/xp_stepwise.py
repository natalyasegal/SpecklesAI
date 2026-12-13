"""
Cross-participant runs split into short steps: ONE inner split per call (each under a time budget),
then a separate evaluation call. Every step saves to a run folder, so steps can run in different
cells or sessions.

    run_inner_split(run_dir, 0, **cfg)   # inner split 1 -> run_dir/inner0.json (+ .meta.json)
    run_inner_split(run_dir, 1, **cfg)
    run_inner_split(run_dir, 2, **cfg)
    df = evaluate_run(run_dir, offsets_from="source", val_recordings=0, subjects=[1])   # one test subject
    df_all = collect_results(run_dir)

The training settings are written to run_dir/run.json on the first call; later calls with different
settings raise, so the inner models of one run always belong together.
"""
import os
import json
import time as _time

import numpy as np
import pandas as pd
import xgboost as xgb

from models.gen_xparticipant import (DEFAULT_PARAMS, InnerEnsemble, _es_sets, _log, evaluate_target, train_inner, es_settings)
from models.emb_store import load_windows, split_val_test_windows, experiment_type

# settings that define the trained models (must be identical for all inner splits of a run)
_CACHE = {}          # loaded training windows, kept between cells of one session (cache=True)


def clear_cache():
    """Frees the in-memory window cache."""
    _CACHE.clear()
    import gc; gc.collect()


_TRAIN_KEYS = ("target_dir", "encoder", "test", "train_s", "es_pool", "es_fixed", "K", "stride", "id", "fps",
               "chunk_ms", "clip_seconds", "norm", "seed", "n_es", "n_inner", "es_metric",
               "participant_weights", "params", "early_stopping")


def _train_subjects(split, n_es=None):
    fixed = list(split.get("es_fixed", []))
    train_s = list(split["train_only"]) + list(split["es_pool"]) + fixed
    test = list(split["test"])
    if len(train_s) != len(set(train_s)):
        raise ValueError(f"duplicate source participants in the split: {train_s}")
    if len(test) != len(set(test)):
        raise ValueError(f"duplicate test participants: {test}")
    if set(train_s) & set(test):
        raise ValueError(f"S{sorted(set(train_s) & set(test))} are both source (train/val) and test participants")
    if n_es is not None and len(fixed) > n_es:
        raise ValueError(f"{len(fixed)} fixed validation participants but n_es={n_es}")
    return train_s, fixed


def _cfg(target_dir, split, K, stride, id, fps, chunk_ms, clip_seconds, norm, seed, n_es, n_inner,
         es_metric, participant_weights, params_override):
    train_s, fixed = _train_subjects(split, n_es)
    params = dict(DEFAULT_PARAMS, seed=seed)
    if params_override:
        params.update(params_override)
    params.pop("device", None)        # device does not change the model definition
    return {"target_dir": str(target_dir), "encoder": int(split["encoder"]), "test": list(split["test"]),
            "train_s": train_s, "es_pool": list(split["es_pool"]), "es_fixed": fixed, "K": int(K),
            "stride": int(stride), "id": id, "fps": fps, "chunk_ms": chunk_ms, "clip_seconds": clip_seconds,
            "norm": norm, "seed": int(seed), "n_es": int(n_es), "n_inner": int(n_inner),
            "es_metric": es_metric, "participant_weights": bool(participant_weights),
            "params": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items()}}


def _check_or_write_cfg(run_dir, cfg, verbose=True):
    os.makedirs(run_dir, exist_ok=True)
    p = os.path.join(run_dir, "run.json")
    if os.path.exists(p):
        old = json.load(open(p))
        if "early_stopping" not in old:            # run started before these settings were stored
            _log("run.json has no early-stopping settings (older run): storing the current ones", verbose)
            old["early_stopping"] = cfg["early_stopping"]
            old["early_stopping_migrated"] = True     # assumed, not verified, to match the original run
            json.dump(old, open(p, "w"), indent=1)
        diff = {k: (old.get(k), cfg[k]) for k in _TRAIN_KEYS if json.dumps(old.get(k)) != json.dumps(cfg[k])}
        if diff:
            raise ValueError(f"{run_dir} was started with different settings: {diff}. "
                             f"Use a new run_dir, or the original settings.")
    else:
        json.dump(cfg, open(p, "w"), indent=1)


def inner_split_plan(split, n_es=2, n_inner=3, seed=9):
    """Which training participants each inner split holds out for early stopping (subject numbers)."""
    train_s, fixed = _train_subjects(split)
    sets = _es_sets([train_s.index(s) for s in split["es_pool"]], [train_s.index(s) for s in fixed],
                    n_es, n_inner, seed)
    plan = [[train_s[i] for i in sp] for sp in sets]
    for i, p in enumerate(plan):
        print(f"inner split {i}: early stopping on S{p}, training on {len(train_s) - len(p)} participants")
    return plan


def run_inner_split(run_dir, i, target_dir, split, K, stride=1, id="no", fps=1000, chunk_ms=40,
                    clip_seconds=20, norm="none", seed=9, n_es=2, n_inner=3, max_minutes=6.5,
                    es_patience=800, es_metric="pf1err", auc_every=10, participant_weights=True,
                    params_override=None, verbose=True, overwrite=False, cache=True, **train_kw):
    """
    Trains inner split i (0-based) of a split and saves it to run_dir:
        inner{i}.json       the booster (best_iteration attribute = chosen round - 1)
        inner{i}.meta.json  rounds, ES participants, macro-F1 and AUC on them, source offsets, curves
    max_minutes : budget for the WHOLE call (loading + training + offsets + saving). Boosting gets what
                  is left after loading, minus 0.6 min for offsets and saving; if the budget stops
                  boosting, the best round so far is used and meta["stopped_by_time"] is True.
    es_metric   : "pf1err" (rounds by mean per-participant macro-F1) or "pauc" (by mean AUC).
    AUC on the ES participants is logged every auc_every rounds (column "es-pauc").
    If a previous call was stopped by the time budget, the next call with the same i CONTINUES that
    training: the trees trained so far are kept and the early-stopping state continues exactly; new
    trees are not bit-identical to an uninterrupted run (random subsampling restarts after loading).
    cache=True keeps the loaded training windows in memory, so later cells skip the loading time.
    """
    t_start = _time.time()
    cfg = _cfg(target_dir, split, K, stride, id, fps, chunk_ms, clip_seconds, norm, seed, n_es, n_inner,
               es_metric, participant_weights, params_override)
    cfg["early_stopping"] = es_settings(es_patience=es_patience, es_metric=es_metric, auc_every=auc_every,
                                        participant_weights=participant_weights, **train_kw)
    _check_or_write_cfg(run_dir, cfg, verbose)
    assert 0 <= i < n_inner, f"i must be in [0, {n_inner - 1}]"
    out = os.path.join(run_dir, f"inner{i}")
    prev = None
    if os.path.exists(out + ".meta.json") and not overwrite:
        prev = json.load(open(out + ".meta.json"))
        prev.setdefault("rounds_trained", len(prev["curves"][prev.get("es_metric", es_metric)]))  # older files
        prev.setdefault("n_calls", 1)
        if not prev["stopped_by_time"]:
            _log(f"inner split {i + 1} already finished ({prev['rounds']} rounds, early stopping) - skipping "
                 f"(overwrite=True to retrain)", verbose)
            return prev
        _log(f"inner split {i + 1} was stopped by the time budget after {prev['rounds_trained']} rounds "
             f"(best so far {prev['rounds']}) - continuing", verbose)

    train_s, fixed = cfg["train_s"], cfg["es_fixed"]
    sets = _es_sets([train_s.index(s) for s in split["es_pool"]], [train_s.index(s) for s in fixed],
                    n_es, n_inner, seed)
    es_idx = sets[i]
    m = cfg["encoder"]
    _log(f"===== inner split {i + 1}/{n_inner} | encoder {m} | test {cfg['test']} (not loaded) | "
         f"K={K} ({K * chunk_ms} ms) stride={stride} | norm={norm} | ES on S{[train_s[j] for j in es_idx]} "
         f"| budget {max_minutes} min =====", verbose)
    tr, shas = [], set()
    for s in train_s:
        key = (str(target_dir), m, s, K, stride, norm, id, fps, chunk_ms, clip_seconds)
        if cache and key in _CACHE:
            e = _CACHE[key]; src = "memory"
        else:
            e = load_windows(s, m, K, target_dir, norm=norm, role="train", id=id, stride=stride,
                             fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
            src = "disk"
            if cache:
                _CACHE[key] = e
        tr.append((e["Z"], e["y"])); shas.add(e["meta"]["ckpt_sha256"])
        _log(f"loaded S{s} (train, {src}): {e['Z'].shape[0]} windows x {e['Z'].shape[1]} features", verbose)
    if len(shas) != 1:
        raise RuntimeError("training embeddings come from different encoder checkpoints")
    if prev is not None and prev["ckpt_sha256"] not in shas:
        raise RuntimeError("cannot continue: the embeddings now come from a different encoder checkpoint "
                           "than the saved model was trained on")
    n_cls = int(max(y.max() for _, y in tr)) + 1
    params = dict(DEFAULT_PARAMS, num_class=n_cls, seed=seed)
    if params_override:
        params.update(params_override)
    left = max_minutes - (_time.time() - t_start) / 60 - 0.6 if max_minutes else None
    if left is not None and left < 0.5:
        raise RuntimeError(f"only {left:.1f} min left for boosting after loading; raise max_minutes")
    init_model = init_curves = None
    if prev is not None:
        init_model = xgb.Booster(); init_model.load_model(out + ".json")
        init_curves = prev["curves"]
    d = train_inner(tr, es_idx, params, n_cls, participant_weights=participant_weights,
                    es_patience=es_patience, es_metric=es_metric, auc_every=auc_every, max_minutes=left,
                    seed=seed, verbose=verbose, label=f"inner split {i + 1}/{n_inner}",
                    init_model=init_model, init_curves=init_curves, **train_kw)
    b = d.pop("booster")
    b.save_model(out + ".json")
    meta = {"i": i, "es_subjects": [train_s[j] for j in es_idx],
            "train_subjects": [s for j, s in enumerate(train_s) if j not in es_idx and s not in fixed],
            "rounds": d["rounds"], "macroF1": d["macroF1"], "auc": d["auc"],
            "per_participant_f1_auc": d["per_participant_f1_auc"],
            "offsets": None if d["offsets"] is None else [float(o) for o in d["offsets"]],
            "stopped_by_time": d["stopped_by_time"], "rounds_trained": d["rounds_trained"],
            "train_minutes": d["minutes"] + (prev["train_minutes"] if prev else 0),
            "total_minutes": (_time.time() - t_start) / 60, "n_calls": (prev["n_calls"] if prev else 0) + 1, "es_metric": es_metric, "ckpt_sha256": shas.pop(), "n_classes": n_cls,
            "curves": d["curves"]}
    meta["consistency_error"] = d.get("consistency_error")
    json.dump(meta, open(out + ".meta.json", "w"))
    if meta["consistency_error"]:          # saved FIRST, so nothing is lost; the next call repairs it
        raise RuntimeError(f"saved, but: {meta['consistency_error']}. Run the same call again: it continues "
                           f"from the rounds that the model and the curves have in common.")
    _log(f"saved {out}.json | best {meta['rounds']} of {meta['rounds_trained']} rounds | ES macro-F1 "
         f"{meta['macroF1']:.3f} AUC {meta['auc']:.3f} | this call {meta['total_minutes']:.1f} min"
         + (" | NOT FINISHED (time budget): run this cell again to continue" if meta["stopped_by_time"]
            else " | finished (early stopping)"), verbose)
    return meta


def _unfinished(meta):
    """Why a saved model is not a final result (None if it is)."""
    if meta.get("consistency_error"):
        return f"inconsistent ({meta['consistency_error']})"
    if meta.get("provisional_selection"):
        return "no eligible round yet (provisional)"
    if meta.get("stopped_by_time"):
        return "stopped by the time budget, not by early stopping"
    return None


def load_run(run_dir, require_all=True, verbose=True, require_finished=True):
    """Loads the saved inner models -> (InnerEnsemble, source offsets (mean, centred), metas, cfg).
    require_all      : every inner split must EXIST
    require_finished : every inner split must have FINISHED (early stopping; not stopped by time,
                       provisional or inconsistent). Set False only for exploratory looks."""
    cfg = json.load(open(os.path.join(run_dir, "run.json")))
    metas, members = [], []
    for i in range(cfg["n_inner"]):
        p = os.path.join(run_dir, f"inner{i}")
        if os.path.exists(p + ".meta.json") and json.load(open(p + ".meta.json"))["stopped_by_time"]:
            _log(f"WARNING: inner split {i} stopped by the time budget, not by early stopping "
                 f"(run run_inner_split({i}) again to finish it)", verbose)
        if not os.path.exists(p + ".meta.json"):
            if require_all:
                raise FileNotFoundError(f"inner split {i} not trained yet ({p}.meta.json missing)")
            continue
        meta = json.load(open(p + ".meta.json"))
        b = xgb.Booster(); b.load_model(p + ".json")
        members.append((b, meta["rounds"])); metas.append(meta)
    if not members:
        raise FileNotFoundError(f"no trained inner splits in {run_dir}")
    why = {mm["i"]: _unfinished(mm) for mm in metas if _unfinished(mm)}
    if why and require_finished:
        raise RuntimeError(f"inner split(s) not finished: {why}. Run run_inner_split(...) again for each to "
                           f"continue, or pass require_finished=False for an exploratory evaluation.")
    shas = {mm["ckpt_sha256"] for mm in metas}
    if len(shas) != 1:
        raise RuntimeError(f"the inner models were trained on embeddings from different encoder checkpoints: "
                           f"{sorted(h[:12] for h in shas)}")
    ens = InnerEnsemble(members)
    offs = [m["offsets"] for m in metas if m["offsets"] is not None]
    src = None
    if offs:
        src = np.mean(offs, axis=0); src = src - src.mean()
    for m in metas:
        _log(f"inner {m['i']}: ES on S{m['es_subjects']} | {m['rounds']} rounds | macro-F1 {m['macroF1']:.3f} "
             f"AUC {m['auc']:.3f} | offsets {np.round(m['offsets'], 3) if m['offsets'] else None}"
             + (" | stopped by time" if m["stopped_by_time"] else ""), verbose)
    if src is not None:
        _log(f"source offsets (mean of {len(offs)}): {np.round(src, 3)}", verbose)
    return ens, src, metas, cfg


def evaluate_run(run_dir, offsets_from="source", val_recordings=0, subjects=None, class_names=None,
                 show=True, verbose=True, n_perm=1000, require_all=True, seed=None, save=True,
                 require_finished=True):
    """
    Tests the ensemble of the saved inner models on the split's test participants
    (or only `subjects`, e.g. [1], to keep one call short). Shows argmax and offset confusion matrices.
    offsets_from="source": offsets from the held-out TRAINING participants (no target labels)
    offsets_from="target": offsets from the test participant's first val_recordings recording(s)
    val_recordings: 0 = every target recording is scored (target normalization then uses all its
                    unlabelled data when norm != "none").
    Results are also saved as run_dir/result_S{s}_{offsets_from}_val{val_recordings}.pkl.
    """
    assert offsets_from in ("source", "target"), offsets_from
    if offsets_from == "target" and val_recordings == 0:
        raise ValueError('offsets_from="target" needs val_recordings>=1')
    ens, src, metas, cfg = load_run(run_dir, require_all=require_all, verbose=verbose,
                                    require_finished=require_finished)
    if offsets_from == "source" and src is None:
        raise ValueError("no source offsets were saved with the inner splits")
    seed = cfg["seed"] if seed is None else seed
    K, m, norm, chunk_ms = cfg["K"], cfg["encoder"], cfg["norm"], cfg["chunk_ms"]
    subjects = cfg["test"] if subjects is None else list(subjects)
    unknown = [s for s in subjects if s not in cfg["test"]]
    if unknown:
        raise ValueError(f"S{unknown} are not test participants of this run (test: {cfg['test']})")
    sha = {mm["ckpt_sha256"] for mm in metas}
    kind = experiment_type(norm, offsets_from)
    _log(f"experiment type: {kind} | ensemble of {len(metas)} inner model(s), rounds "
         f"{[mm['rounds'] for mm in metas]}", verbose)
    ident = lambda Z, y: (Z, y)
    rows = []
    for s in subjects:
        t0 = _time.time()
        e = load_windows(s, m, K, cfg["target_dir"], norm=norm, role="test", id=cfg["id"], stride=cfg["stride"],
                         val_recordings=val_recordings, fps=cfg["fps"], chunk_ms=chunk_ms,
                         clip_seconds=cfg["clip_seconds"])
        if e["meta"]["ckpt_sha256"] not in sha:
            raise RuntimeError(f"S{s}: embeddings come from a different encoder checkpoint than the models")
        val, test, rec_test = split_val_test_windows(e, val_recordings=val_recordings)
        _log(f"----- testing S{s} (encoder {m}): {len(test[1])} test windows -----", verbose)
        title = (f"S{s} | encoder {m} | K={K} ({K * chunk_ms} ms) | norm={norm} | offsets from {offsets_from} "
                 f"| {len(metas)} inner models")
        if offsets_from == "source":
            res, *_ = evaluate_target(ens, val if val_recordings else None, test, ident, norm="none",
                                      n_cls=metas[0]["n_classes"], seed=seed, class_names=class_names,
                                      show=show, verbose=verbose, n_perm=n_perm, test_rec=rec_test,
                                      offsets=src, title=title)
        else:
            res, *_ = evaluate_target(ens, val, test, ident, norm="none", n_cls=metas[0]["n_classes"],
                                      seed=seed, class_names=class_names, show=show, verbose=verbose,
                                      n_perm=n_perm, test_rec=rec_test, title=title)
        row = {"subject": s, "encoder": m, "K": K, "norm": norm, "offsets_from": offsets_from,
               "val_recordings": val_recordings, "experiment": kind, "n_inner_models": len(metas),
               "inner_rounds": [mm["rounds"] for mm in metas],
               "es_macroF1": float(np.mean([mm["macroF1"] for mm in metas])),
               "es_auc": float(np.mean([mm["auc"] for mm in metas])),
               **{q: res[q] for q in ("test_auc", "test_argmax_bal", "test_argmax_f1",
                                      "test_offset_bal", "test_offset_f1")},
               **{q: res[q] for q in res if q.startswith("perm_")},
               "offsets": list(np.asarray(res["offsets"], float)),
               "cm_argmax": res["cm_argmax"], "cm_offsets": res["cm_offsets"]}
        rows.append(row)
        _log(f"S{s}: AUC {row['test_auc']:.3f}"
             + (f" (p={row['perm_p_auc']:.3f})" if "perm_p_auc" in row else "")
             + f" | argmax bal.acc {row['test_argmax_bal'] * 100:.1f}%"
             + (f" (p={row['perm_p_argmax_bal']:.3f})" if "perm_p_argmax_bal" in row else "")
             + f" | with offsets bal.acc {row['test_offset_bal'] * 100:.1f}%"
             + (f" (p={row['perm_p_offset_bal']:.3f})" if "perm_p_offset_bal" in row else "")
             + f" | {(_time.time() - t0) / 60:.1f} min", verbose)
        if save:
            pd.DataFrame([row]).to_pickle(os.path.join(run_dir, f"result_S{s}_{offsets_from}_val{val_recordings}.pkl"))
    return pd.DataFrame(rows)


def collect_results(run_dir, offsets_from=None, val_recordings=None):
    """All saved evaluate_run results of a run as one DataFrame (optionally filtered)."""
    fs = sorted(f for f in os.listdir(run_dir) if f.startswith("result_S") and f.endswith(".pkl"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_pickle(os.path.join(run_dir, f)) for f in fs], ignore_index=True)
    if offsets_from is not None:
        df = df[df["offsets_from"] == offsets_from]
    if val_recordings is not None:
        df = df[df["val_recordings"] == val_recordings]
    return df.sort_values("subject").reset_index(drop=True)


def plot_inner_curves(run_dir, smooth=25):
    """Macro-F1 and AUC on the ES participants vs boosting round, one line per inner split."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i in range(json.load(open(os.path.join(run_dir, "run.json")))["n_inner"]):
        p = os.path.join(run_dir, f"inner{i}.meta.json")
        if not os.path.exists(p):
            continue
        mt = json.load(open(p)); c = mt["curves"]
        k = max(1, smooth)
        f1 = 1 - np.convolve(c["pf1err"], np.ones(k) / k, mode="valid")
        auc = np.convolve(c["pauc"], np.ones(k) / k, mode="valid")
        lab = f"inner {i}: S{mt['es_subjects']}"
        axes[0].plot(np.arange(len(f1)) + k // 2, f1, label=lab)
        axes[1].plot(np.arange(len(auc)) + k // 2, auc, label=lab)
        for ax in axes:
            ax.axvline(mt["rounds"], ls=":", c=ax.lines[-1].get_color())
    axes[0].axhline(0.25, c="grey", lw=0.8); axes[1].axhline(0.5, c="grey", lw=0.8)
    axes[0].set(title="mean per-participant macro-F1 (ES participants)", xlabel="round")
    axes[1].set(title="mean per-participant AUC (ES participants)", xlabel="round")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); plt.show()
