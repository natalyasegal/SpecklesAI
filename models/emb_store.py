"""
Stored, clip-aware concatenated LV-MAE embeddings.

extract_and_store_embeddings(subjects, K, encoder, target_dir, id="no", ...)
    Runs encoder `encoder` once per subject, concatenates K consecutive 40-ms embeddings with
    YOUR clip-boundary-aware concat_temporal_embeddings_c_stride (windows never cross a 20-s
    recording) and stores one file per subject:
        {target_dir}/enc{encoder}/K{K}_s{stride}/id_{id}/S{subject}.npz

load_embeddings(subject, encoder, K, target_dir, id="no", stride=1)
    Reads one stored file back, checks that its metadata matches the request, returns a dict.

Each window keeps its label, its recording (clip) id and the recording's rank within its class,
so the validation recording(s) (first recording(s) of every class) can be selected after loading.
"""
import os
import json
import hashlib
import numpy as np

MS_PER_SECOND = 1000


def chunks_per_recording(clip_seconds=20, chunk_ms=40, fps=1000):
    """Same arithmetic as make_clip_ids_from_fps, so both always agree."""
    frames_per_chunk = fps * chunk_ms / MS_PER_SECOND
    cpc = fps * clip_seconds / frames_per_chunk
    assert cpc == int(cpc), f"{clip_seconds}-s recordings are not a whole number of {chunk_ms}-ms chunks"
    return int(cpc)
STORE_VERSION = "2026-12-09"


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def store_path(target_dir, subject, encoder, K, id="no", stride=1):
    return os.path.join(target_dir, f"enc{encoder}", f"K{K}_s{stride}", f"id_{id}", f"S{subject}.npz")


def _window_starts(clip_ids, K, stride):
    """Start indices of the windows kept by concat_temporal_embeddings_c_stride (same rule)."""
    N = len(clip_ids)
    if K <= 1:
        return np.arange(N)
    s = np.arange(0, N - K + 1, stride)
    return s[clip_ids[s] == clip_ids[s + K - 1]]


def extract_and_store_embeddings(subjects, K, encoder, target_dir, id="no", data_by_subject=None,
                                 encoder_dir_fmt=None, ckpt="artifacts_lvmae_1/checkpoint.pt",
                                 stride=1, fps=1000, chunk_ms=40, clip_seconds=20,
                                 dtype=np.float32, overwrite=False):
    """
    subjects        : list of subject numbers, e.g. [1, 2, 4, 5]
    K               : number of 40-ms embeddings per window (4 = 160 ms, 25 = 1 s)
    encoder         : encoder number (e.g. 6 -> model6_30epochs)
    target_dir      : root folder for stored embeddings
    id              : free tag (placeholder), part of the path, default "no"
    data_by_subject : {subject: array (classes, chunks, 40, 32, 32, 1)}; default: globals of the
                      caller are NOT used - pass e.g. {s: test_s_m_n_40ms for s in subjects}
    encoder_dir_fmt : if given, the checkpoint is loaded DIRECTLY from
                      encoder_dir_fmt.format(m=encoder)/<basename of ckpt> (nothing copied or deleted);
                      otherwise the checkpoint at `ckpt` is used
    dtype           : np.float32 (default) or np.float16 to halve disk/memory
    """
    import torch
    from models.LvMAE_pt import VideoMAE, load_for_resume_and_infer, extract_embeddings_wrapper_one
    from utils.formatstranslator import test2trainformat
    from utils.embeddings_utils import make_clip_ids_from_fps, concat_temporal_embeddings_c_stride

    assert data_by_subject is not None, "pass data_by_subject={subject: array}"
    CPC = chunks_per_recording(clip_seconds, chunk_ms, fps)
    assert isinstance(K, (int, np.integer)) and 1 <= K <= CPC, f"K must be an int in [1, {CPC}]"
    assert K == 1 or 1 <= stride <= K, f"stride must be in [1, K={K}]"
    if encoder_dir_fmt is not None:
        ckpt = os.path.join(encoder_dir_fmt.format(m=encoder), os.path.basename(ckpt))
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"encoder {encoder}: checkpoint not found at {ckpt}")
    sha = _sha256(ckpt)
    model, _, _, _ = load_for_resume_and_infer(VideoMAE, ckpt); model.eval()

    for s in subjects:
        out = store_path(target_dir, s, encoder, K, id, stride)
        if os.path.exists(out) and not overwrite:
            meta = json.loads(str(np.load(out, allow_pickle=False)["meta"]))
            if meta["ckpt_sha256"] != sha:
                raise RuntimeError(f"{out} exists but was made with a different encoder checkpoint")
            print(f"S{s}: already stored ({out})"); continue

        data = data_by_subject[s]
        n_cls, cpcl = data.shape[0], data.shape[1]
        assert cpcl % CPC == 0, f"S{s}: {cpcl} chunks per class is not whole {clip_seconds}-s recordings"
        X, y1h = test2trainformat(data, need_to_shuffle_within_category=False)
        y = np.argmax(np.asarray(y1h), axis=1) if np.asarray(y1h).ndim == 2 else np.asarray(y1h).ravel()
        with torch.no_grad():
            Z, y = extract_embeddings_wrapper_one(model, X, y)
        Z, y = np.asarray(Z), np.asarray(y).astype(int)
        # classes must come as contiguous blocks of equal size (test2trainformat order)
        assert all(np.all(y[c * cpcl:(c + 1) * cpcl] == y[c * cpcl]) for c in range(n_cls))

        clip_ids = make_clip_ids_from_fps({s: len(Z)}, fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
        Zk, yk = concat_temporal_embeddings_c_stride(Z, y, clip_ids, K, stride=stride)   # your code
        starts = _window_starts(clip_ids, K, stride)
        assert len(starts) == len(Zk), "window bookkeeping does not match concat_temporal_embeddings_c_stride"
        rec = clip_ids[starts]                                 # global recording id per window
        rec_in_class = (starts % cpcl) // CPC                  # 0 = first recording of its class
        assert np.all(yk == y[starts + max(K, 1) - 1])
        for i in np.linspace(0, len(starts) - 1, min(100, len(starts)), dtype=int):   # content check
            np.testing.assert_array_equal(Zk[i], Z[starts[i]:starts[i] + K].reshape(-1),
                                          err_msg=f"S{s}: window {i} does not match its chunks")

        meta = {"subject": int(s), "encoder": int(encoder), "K": int(K), "stride": int(stride), "id": str(id),
                "n_classes": int(n_cls), "chunks_per_class": int(cpcl), "recordings_per_class": int(cpcl // CPC),
                "windows_per_recording": int(np.bincount(rec).max()), "ckpt_sha256": sha,
                "encoder_dir": None if encoder_dir_fmt is None else encoder_dir_fmt.format(m=encoder),
                "fps": fps, "chunk_ms": chunk_ms, "clip_seconds": clip_seconds, "chunks_per_recording": CPC,
                "ckpt_path": ckpt, "version": STORE_VERSION,
                "dim": int(Zk.shape[1])}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, Z=Zk.astype(dtype), y=yk.astype(np.int16), rec=rec.astype(np.int32),
                 rec_in_class=rec_in_class.astype(np.int16), meta=json.dumps(meta))
        print(f"S{s}: stored {Zk.shape} -> {out}")


def load_embeddings(subject, encoder, K, target_dir, id="no", stride=1):
    """Returns dict: Z (windows, K*128), y, rec, rec_in_class, meta. Checks metadata."""
    f = store_path(target_dir, subject, encoder, K, id, stride)
    if not os.path.exists(f):
        raise FileNotFoundError(f"no stored embeddings for S{subject}, encoder {encoder}, K={K}, "
                                f"stride={stride}, id={id}: {f}")
    d = np.load(f, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    for k_, v in (("subject", subject), ("encoder", encoder), ("K", K), ("stride", stride), ("id", str(id))):
        assert meta[k_] == v, f"{f}: metadata {k_}={meta[k_]} but {v} was requested"
    return {"Z": d["Z"].astype(np.float32), "y": d["y"].astype(int), "rec": d["rec"],
            "rec_in_class": d["rec_in_class"], "meta": meta}


def split_val_test_windows(e, val_recordings=1):
    """Validation = first `val_recordings` recording(s) of every class; test = the rest.
    Returns (Z_val, y_val), (Z_test, y_test), rec_test (recording id of every test window)."""
    assert 0 <= val_recordings < e["meta"]["recordings_per_class"], "must leave test recordings"
    v = e["rec_in_class"] < val_recordings          # val_recordings=0 -> everything is test
    return (e["Z"][v], e["y"][v]), (e["Z"][~v], e["y"][~v]), e["rec"][~v]


def _check_recording_params(meta, fps=None, chunk_ms=None, clip_seconds=None):
    """fps / chunk_ms / clip_seconds are fixed at extraction; if passed, they must match the store."""
    for k_, v in (("fps", fps), ("chunk_ms", chunk_ms), ("clip_seconds", clip_seconds)):
        if v is not None and meta[k_] != v:
            raise ValueError(f"S{meta['subject']}: requested {k_}={v}, but the embeddings were extracted "
                             f"with {k_}={meta[k_]}")


def concat_from_k1(e, K, stride=1, fps=None, chunk_ms=None, clip_seconds=None):
    """Build K-windows from stored 40-ms (K=1) embeddings with YOUR clip-aware
    concat_temporal_embeddings_c_stride; recordings are taken from the stored recording ids.
    fps / chunk_ms / clip_seconds: optional, checked against the stored extraction settings."""
    from utils.embeddings_utils import concat_temporal_embeddings_c_stride
    meta = dict(e["meta"]); assert meta["K"] == 1, "concat_from_k1 needs a K=1 store"
    _check_recording_params(meta, fps, chunk_ms, clip_seconds)
    cpr = meta.get("chunks_per_recording", 500)
    assert isinstance(K, (int, np.integer)) and 1 <= K <= cpr, f"K must be an int in [1, {cpr}]"
    assert K == 1 or 1 <= stride <= K, f"stride must be in [1, K={K}]"
    Z1, y1, rec1, ric1 = e["Z"], e["y"], e["rec"], e["rec_in_class"]
    Zk, yk = concat_temporal_embeddings_c_stride(Z1, y1, rec1, K, stride=stride)
    starts = _window_starts(rec1, K, stride)
    assert len(starts) == len(Zk)
    for i in np.linspace(0, len(starts) - 1, min(100, len(starts)), dtype=int):
        np.testing.assert_array_equal(Zk[i], Z1[starts[i]:starts[i] + K].reshape(-1))
    meta.update(K=int(K), stride=int(stride), dim=int(Zk.shape[1]), built_from_k1=True,
                windows_per_recording=int(np.bincount(rec1[starts]).max()))
    return {"Z": Zk, "y": yk, "rec": rec1[starts], "rec_in_class": ric1[starts], "meta": meta}


def get_embeddings(subjects, encoder, K, target_dir, id="no", stride=1, val_recordings=None,
                   from_k1=False, fps=None, chunk_ms=None, clip_seconds=None):
    """
    Read stored windows only - no training, no normalization.

    val_recordings=None : returns {subject: (Z, y)} with ALL windows of each subject
    val_recordings=1    : returns {subject: {"val": (Z, y), "test": (Z, y), "rec_test": rec_ids}}
                          (val = first recording(s) of every class, test = the rest)
    from_k1=True        : read the stored 40-ms (K=1) embeddings and build K-windows on the fly
                          (store only K=1 once; any K/stride afterwards without re-extraction)
    """
    out, sha, first = {}, None, None
    for s in subjects:
        if from_k1:
            e = concat_from_k1(load_embeddings(s, encoder, 1, target_dir, id=id, stride=1), K, stride,
                               fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
        else:
            e = load_embeddings(s, encoder, K, target_dir, id=id, stride=stride)
            _check_recording_params(e["meta"], fps, chunk_ms, clip_seconds)
        if sha is None:
            sha, first = e["meta"]["ckpt_sha256"], s
        elif e["meta"]["ckpt_sha256"] != sha:
            raise RuntimeError(f"S{s} and S{first} were embedded with different encoder checkpoints")
        if val_recordings is None:
            out[s] = (e["Z"], e["y"])
        else:
            val, test, rec_test = split_val_test_windows(e, val_recordings=val_recordings)
            out[s] = {"val": val, "test": test, "rec_test": rec_test}
    get_embeddings.last_sha256 = sha
    return out


def get_xp_arrays(train_subjects, test_subject, encoder, K, target_dir, id="no", stride=1,
                  val_recordings=1, from_k1=False, fps=None, chunk_ms=None, clip_seconds=None):
    """
    Arrays for ONE cross-participant run, in the order your classifier functions expect:
    Z_train_c, y_train_c, Z_val_c, y_val_c, Z_test_c, y_test_c
    (train = all windows of train_subjects stacked; val/test = the held-out subject's
    first recording(s) per class / remaining recordings). No normalization is applied.
    """
    assert test_subject not in train_subjects, "test subject is also in the training list"
    rp = dict(fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
    tr = get_embeddings(train_subjects, encoder, K, target_dir, id, stride, from_k1=from_k1, **rp)
    sha_train = get_embeddings.last_sha256
    Z_train = np.vstack([tr[s][0] for s in train_subjects])
    y_train = np.concatenate([tr[s][1] for s in train_subjects])
    t = get_embeddings([test_subject], encoder, K, target_dir, id, stride, val_recordings,
                       from_k1=from_k1, **rp)[test_subject]
    if get_embeddings.last_sha256 != sha_train:
        raise RuntimeError("training and test embeddings come from different encoder checkpoints")
    return Z_train, y_train, t["val"][0], t["val"][1], t["test"][0], t["test"][1]


# ----------------------------------------------------------------------------- normalization (external parameter)
NORM_MODES = ("none", "center", "zscore")


def normalize_k1(e, norm="none", role="train", val_recordings=1, sd_floor_frac=0.1):
    """
    Normalize STORED 40-ms (K=1) embeddings BEFORE concatenation (exact; no boundary effects).
    norm : "none" | "center" | "zscore"
    role : "train" -> statistics from all of this subject's windows
           "test"  -> statistics from its validation recording(s) only (never from test recordings)
    Returns a new dict (input untouched) with meta["norm"], meta["norm_role"], meta["norm_stats"].
    """
    if norm not in NORM_MODES:
        raise ValueError(f"Unknown normalization mode: {norm}")
    assert e["meta"]["K"] == 1, "normalize the 40-ms embeddings (K=1) before concatenation"
    assert role in ("train", "test"), role
    e = dict(e); e["meta"] = dict(e["meta"])
    if norm != "none":
        if role == "train" or val_recordings == 0:   # val_recordings=0: target stats from ALL its data,
            ref = e["Z"]                             # unlabelled (transductive); no labels are used
        else:
            ref = e["Z"][e["rec_in_class"] < val_recordings]
        mu = ref.mean(0)
        if norm == "center":
            e["Z"] = e["Z"] - mu
            stats = {"mean": mu.tolist()}
        else:
            sd = ref.std(0); sd = np.maximum(sd, sd_floor_frac * np.median(sd) + 1e-12)
            e["Z"] = (e["Z"] - mu) / sd
            stats = {"mean": mu.tolist(), "sd": sd.tolist()}
        e["meta"]["norm_stats"] = stats
    e["meta"].update(norm=norm, norm_role=role)
    return e


def load_windows(subject, encoder, K, target_dir, norm="none", role="train", id="no", stride=1,
                 val_recordings=1, fps=None, chunk_ms=None, clip_seconds=None):
    """Stored 40-ms embeddings -> optional normalization (external parameter) -> K-windows.
    fps / chunk_ms / clip_seconds: optional, checked against the stored extraction settings."""
    e = load_embeddings(subject, encoder, 1, target_dir, id=id, stride=1)
    return concat_from_k1(normalize_k1(e, norm, role, val_recordings), K, stride,
                          fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)


def check_same_encoder(E):
    """E: {subject: loaded dict}. Raises if the subjects were embedded with different checkpoints."""
    shas = {s: e["meta"]["ckpt_sha256"] for s, e in E.items()}
    if len(set(shas.values())) != 1:
        groups = {}
        for s, h in shas.items():
            groups.setdefault(h[:12], []).append(s)
        raise RuntimeError(f"Mixed encoder checkpoints: {groups}")
    return next(iter(shas.values()))


def experiment_type(norm, offsets):
    """Scientific interpretation of a (normalization, offsets) setting."""
    if offsets == "target":
        return "supervised target calibration"
    if norm == "none":
        return "strict zero-shot"
    return "unsupervised transductive adaptation (target normalized with its own unlabelled data)"
