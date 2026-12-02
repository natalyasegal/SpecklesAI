import numpy as np
import shutil
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.metrics import silhouette_samples
import sys
import os
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from models.LvMAE_pt import load_for_resume_and_infer, extract_embeddings_wrapper_one
from models.LvMAE_pt import *
from utils.concat import concatenate_train_or_val
from utils.data import split_from_start, split_by_chunks_v
from utils.formatstranslator import test2trainformat
from utils.embeddings_utils import concat_temporal_embeddings_c_stride, concat_temporal_embeddings_c, make_clip_ids_from_fps, concat_temporal_embeddings

def subsample_recordings(X, y, n_rec, seg_per_rec=500, seed=42):
    y_int = y.argmax(1) if y.ndim > 1 else y
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y_int):
        idx = np.where(y_int == c)[0]                  # contiguous, in recording order
        recs = rng.choice(len(idx) // seg_per_rec, size=n_rec, replace=False)
        for r in recs:
            keep.extend(idx[r * seg_per_rec:(r + 1) * seg_per_rec])
    keep = np.sort(np.array(keep))
    return X[keep], y[keep]

'''
  Calculates Mahalanobis separation for temporally aggregated embeddings
'''
def pause_separation_model(model, X, y, pause_label, K=1, clip_seconds=20, chunk_ms=40, fps=1000, stride=1, 
                           n_pc=3, max_embeddings_for_silhouette=5000, seed=42):
    if y.ndim == 2 and y.shape[1] > 3: # if pause_label > 3:
      y = np.argmax(y, axis=1)
    X, y = extract_embeddings_wrapper_one(model, X, y)
    mk = lambda Z: make_clip_ids_from_fps({0: len(Z)},fps=fps,chunk_ms=chunk_ms,clip_seconds=clip_seconds)
    print("Before aggregation:", X.shape, y.shape)
    X, y = concat_temporal_embeddings_c_stride(X, y, mk(X), K=K, stride=stride)
    print("After aggregation:", X.shape, y.shape)
    Z = PCA(n_components=n_pc, random_state=seed).fit_transform(StandardScaler().fit_transform(X))
    P = Z[y == pause_label]; mp = P.mean(0)
    dists = {}
    for w in np.unique(y[y != pause_label]):
        W = Z[y == w]; mw = W.mean(0)
        S = LedoitWolf().fit(np.vstack([P - mp, W - mw])).covariance_  # pooled within-class
        d = mp - mw
        dists[w] = float(np.sqrt(d @ np.linalg.solve(S, d)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(max_embeddings_for_silhouette, len(Z)), replace=False)  # silhouette is O(n^2)
    is_pause = (y == pause_label).astype(int)
    sil = silhouette_samples(Z[idx], is_pause[idx])
    print(f"Nearest-word Mahalanobis distance: {min(dists.values()):.4f}, "
      f"Mean Mahalanobis distance: {np.mean(list(dists.values())):.4f}, "
      f"Pause silhouette: {sil[is_pause[idx] == 1].mean():.4f}")
    print("Per-word Mahalanobis distances:", {w: round(d, 4) for w, d in dists.items()})
    return {'D_nearest_word': min(dists.values()), 'D_per_word': dists,
            'pause_silhouette': float(sil[is_pause[idx] == 1].mean())}

def pause_separation(X, y, pause_label, K=1, clip_seconds=20, chunk_ms=40, fps=1000, stride=1, 
                    n_pc=3, max_embeddings_for_silhouette=5000, seed=42):
  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  return pause_separation_model(model, X, y, pause_label, K=K, clip_seconds=clip_seconds, chunk_ms=chunk_ms, fps=fps, stride=stride, 
                    n_pc=n_pc, max_embeddings_for_silhouette=max_embeddings_for_silhouette, seed=seed)
