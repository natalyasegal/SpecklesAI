import numpy as np
import shutil
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, accuracy_score, roc_curve, f1_score, balanced_accuracy_score)
from xgboost.callback import EarlyStopping
import sys
import os
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from models.LvMAE_pt import load_for_resume_and_infer, extract_embeddings_wrapper_one
from models.LvMAE_pt import *
from models.binary_XGBoost import train_eval_xgboost_classifier, train_eval_xgboost_classifier_after_concatenation
from models.multiclass_XGBoost import train_eval_xgboost_classifier_multiclass, train_eval_xgb_train_api_multiclass_opt_th, train_eval_xgboost_classifier_multiclass_opt_th
from utils.concat import concatenate_train_or_val
from utils.data import split_from_start, split_by_chunks_v
from utils.formatstranslator import test2trainformat
from utils.embeddings_utils import concat_temporal_embeddings_c_stride, concat_temporal_embeddings_c, make_clip_ids_from_fps, concat_temporal_embeddings
from evaluation.eval_utils import eval_aggregated_test_set_th_on_val

def make_clip_ids_per_class(y, fps=1000, chunk_ms=40, clip_seconds=20):
    # Clips are counted separately for each class, so windows never mix classes.
    # Supports complete clips or a single partial clip per class.
    assert y.ndim == 1, "Labels must be one-dimensional"
    assert np.all(y[1:] >= y[:-1]), "Chunks must be ordered by class"
    counts = {int(c): int(np.sum(y == c)) for c in np.unique(y)}
    return make_clip_ids_from_fps(counts, fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)

def train_and_run_classifier_mean(K, train_n=1000, val_n=500, clip_seconds=20, class_names_list=None,
          fps=1000, stride=1, chunk_ms=40, seed=9, cmap='Blues', show=True, data_suffix="n_40ms",
          data_globals = globals(), 
          subject_to_model = {1:6, 2:2, 3:3, 4:4, 5:5, 6:6, 7:7, 8:8, 9:9, 10:10, 11:3, 12:6, 13:1, 14:6, 15:3},
          models_root = "gdrive/MyDrive/__PHd_2025/code_and_data/code/BCI_LvMAE_models_9_1"):
  # Subject -> LV-MAE model mapping from the notebook clustering section
  dst = "artifacts_lvmae_1"
  test_aucs=[]
  test_accs=[]
  test_macro_f1s=[]
  cms=[]
  for subject in subject_to_model:
      model_num = subject_to_model[subject]
      src = f"{models_root}/model{model_num}_30epochs/artifacts_lvmae_1"

      # Replace currently loaded LV-MAE model
      if os.path.exists(dst):
          shutil.rmtree(dst)
      shutil.copytree(src, dst)

      # Get the correct subject data
      test = data_globals[f"test_{subject}_m_{data_suffix}"] # example test_1_m_n_40ms
     
      # Classification
      clf,val_auc,test_auc,val_acc,test_acc,prob_val,proba_test,ypt,ypv,Z_test_c,y_test_c,Z_val_c,y_val_c,test_macro_f1,cm = \
          train_and_eval_multiclass_classifier_on_embeddings_agg(test, train_n=train_n, val_n=val_n,
                                  fps=fps, K=K, stride=stride, clip_seconds=clip_seconds, chunk_ms=chunk_ms,
                                  class_names_list=class_names_list, seed=seed, cmap=cmap, show=show)
      test_accs.append(float(test_acc))      
      test_macro_f1s.append(float(test_macro_f1))
      test_aucs.append(float(test_auc))
      cms.append(cm)
      print(f"Subject {subject:2d} | LV-MAE model {model_num:2d} | "
          f"Acc = {float(test_acc):.4f} | F1 = {float(test_macro_f1):.4f} | AUC = {float(test_auc):.4f}")
  print("\n--------------------")
  print(f"Mean Accuracy = {np.mean(test_accs):.4f}")
  print(f"Mean F1 = {np.mean(test_macro_f1s):.4f}")
  print(f"Mean AUC = {np.mean(test_aucs):.4f}")
  print("--------------------")
  return np.mean(test_accs), np.mean(test_macro_f1s), np.mean(test_aucs), cms
              
'''
Concatenatation (is relevant, so for K > 1) respects clip boundaries and supports stride
stride = K => independent segments
'''
def train_and_eval_classifier_on_embeddings_agg(test_inp, train_n=250, val_n=250, fps=1000,
                                            K=1, stride=1, clip_seconds=10, chunk_ms=40, 
                                            class_names_list=None, seed=9, show=True):

  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  X_train, X_val, X_test, y_train, y_val, y_test = split_from_start(test_inp, train_n=train_n, val_n=val_n)
  # train_n and val_n are numbers of 40 ms chunks used for train/val, 250 chunks -> 10 s per class

  Z_train, y_train = extract_embeddings_wrapper_one(model, X_train, y_train)
  Z_val, y_val  = extract_embeddings_wrapper_one(model, X_val, y_val)
  Z_test, y_test = extract_embeddings_wrapper_one(model, X_test, y_test)

  '''
  Temporal aggregation: concatenate k consecutive embeddings; K=1 keeps original behavior
  clip_ids built PER SPLIT from that split's own length, so each is length-aligned with its Z and never crosses clip/class boundaries.
  '''
  #mk = lambda Z: make_clip_ids_from_fps({0: len(Z)},fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
  mk = lambda y: make_clip_ids_per_class(y, fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)                                            
  if stride == 1:
    Z_train_c, y_train_c = concat_temporal_embeddings_c(Z_train, y_train, mk(y_train), K)
    Z_val_c,   y_val_c   = concat_temporal_embeddings_c(Z_val,   y_val,   mk(y_val),   K)
    Z_test_c,  y_test_c  = concat_temporal_embeddings_c(Z_test,  y_test,  mk(y_test),  K)
  elif stride == K:
    Z_train_c,y_train_c=concat_temporal_embeddings_c_stride(Z_train,y_train,mk(y_train),K,stride=K)
    Z_val_c,  y_val_c  =concat_temporal_embeddings_c_stride(Z_val,  y_val,  mk(y_val),K,stride=K)
    Z_test_c, y_test_c =concat_temporal_embeddings_c_stride(Z_test, y_test, mk(y_test),K,stride=K)
  else:
    assert False, "not implemented for this stride"

  return train_eval_xgboost_classifier_after_concatenation(Z_train_c,y_train_c,Z_val_c,y_val_c,Z_test_c,y_test_c,
                                seed=seed, K=K, show=show, class_names_list=class_names_list)

def train_and_eval_classifier_on_embeddings(test_inp, train_n=250, val_n=250, 
                                            K = 1, class_names_list = None):

  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  X_train, X_val, X_test, y_train, y_val, y_test = split_from_start(test_inp, train_n=train_n, val_n=val_n)
  # train_n and val_n are numbers of 40 ms chunks used for train/val, 250 chunks -> 10 s per class

  Z_train, y_train = extract_embeddings_wrapper_one(model, X_train, y_train)
  Z_val, y_val  = extract_embeddings_wrapper_one(model, X_val, y_val)
  Z_test, y_test = extract_embeddings_wrapper_one(model, X_test, y_test)

  return train_eval_xgboost_classifier(Z_train,y_train,Z_val,y_val,Z_test,y_test,
                                       K = K, class_names_list = class_names_list)

def train_and_eval_multiclass_classifier_on_embeddings_agg(inp_data, train_n=250, val_n=250,
                                          fps=1000, K=1, stride=1, clip_seconds=10, chunk_ms=40,
                                          class_names_list=None, seed=9, cmap='viridis', show=True):
  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  X_train, X_val, X_test, y_train, y_val, y_test = split_from_start(inp_data,train_n=train_n, val_n=val_n)
  y_train = np.argmax(y_train, axis=1)
  y_val   = np.argmax(y_val,   axis=1)
  y_test  = np.argmax(y_test,  axis=1)

  print("Train:", X_train.shape, y_train.shape)
  print("Val:",   X_val.shape,   y_val.shape)
  print("Test:",  X_test.shape,  y_test.shape)

  print("Train labels:", np.unique(y_train, return_counts=True))
  print("Val labels:  ", np.unique(y_val,   return_counts=True))
  print("Test labels: ", np.unique(y_test,  return_counts=True))

  Z_train, y_train = extract_embeddings_wrapper_one(model, X_train, y_train)
  Z_val, y_val  = extract_embeddings_wrapper_one(model, X_val, y_val)
  Z_test, y_test = extract_embeddings_wrapper_one(model, X_test, y_test)

  #mk = lambda Z: make_clip_ids_from_fps({0: len(Z)},fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
  mk = lambda y: make_clip_ids_per_class(y, fps=fps, chunk_ms=chunk_ms, clip_seconds=clip_seconds)
  
  # Temporal concat
  Z_train_c,y_train_c=concat_temporal_embeddings_c_stride(Z_train,y_train,mk(y_train),K,stride=stride)
  Z_val_c,  y_val_c  =concat_temporal_embeddings_c_stride(Z_val,  y_val,  mk(y_val),K,stride=stride)
  Z_test_c, y_test_c =concat_temporal_embeddings_c_stride(Z_test, y_test, mk(y_test),K,stride=stride)
  print(f"After temporal concat (K={K}): train {Z_train_c.shape}, val {Z_val_c.shape}, test {Z_test_c.shape}")

  booster,val_auc,test_auc,val_acc,test_acc,proba_val,proba_test,ypt,ypv,cm = \
        train_eval_xgb_train_api_multiclass_opt_th(Z_train_c, y_train_c, Z_val_c, y_val_c, Z_test_c, y_test_c, seed=seed, class_names=class_names_list, show=show, cmap=cmap)
  test_macro_f1 = round(f1_score(y_test_c, ypt, average='macro'), 4)
  macro_acc = round(balanced_accuracy_score(y_test_c, ypt) * 100.0, 4)
  print("Macro accuracy (balanced):", macro_acc)
  print("Macro F1:", test_macro_f1)                                           
  return booster, val_auc, test_auc, val_acc, test_acc, proba_val, proba_test, ypt, ypv, Z_test_c, y_test_c, Z_val_c, y_val_c, test_macro_f1, cm

def train_and_eval_multiclass_classifier_on_embeddings(inp_data, train_n=250, val_n=250,
                                        K = 1, class_names_list = None, cmap='viridis', show=True):
  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  X_train, X_val, X_test, y_train, y_val, y_test = split_from_start(inp_data,train_n=train_n, val_n=val_n)
  y_train = np.argmax(y_train, axis=1)
  y_val   = np.argmax(y_val,   axis=1)
  y_test  = np.argmax(y_test,  axis=1)

  print("Train:", X_train.shape, y_train.shape)
  print("Val:",   X_val.shape,   y_val.shape)
  print("Test:",  X_test.shape,  y_test.shape)

  print("Train labels:", np.unique(y_train, return_counts=True))
  print("Val labels:  ", np.unique(y_val,   return_counts=True))
  print("Test labels: ", np.unique(y_test,  return_counts=True))

  Z_train, y_train = extract_embeddings_wrapper_one(model, X_train, y_train)
  Z_val, y_val  = extract_embeddings_wrapper_one(model, X_val, y_val)
  Z_test, y_test = extract_embeddings_wrapper_one(model, X_test, y_test)

  return train_eval_xgboost_classifier_multiclass(Z_train,y_train,Z_val,y_val,Z_test,y_test,K=K, class_names=class_names_list,cmap=cmap,show=show)
                                            
'''
Used for Gen table, paper BCI yes vs. no, green
'''
def TestGen_ValHeldoutFromUnseen(train_x_list, train_y_list, unseen, K_thr = 500, num_of_chunks_to_aggregate = 25, k = 1):
  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  X_train, y_train =  concatenate_train_or_val(train_x_list, train_y_list)
  val, test = split_by_chunks_v(unseen, val_n = K_thr)
  X_val, y_val = test2trainformat(val, need_to_shuffle_within_category = False)
  X_test, y_test = test2trainformat(test, need_to_shuffle_within_category = False)

  Z_train, y_train = extract_embeddings_wrapper_one(model, X_train, y_train)
  Z_val, y_val,  = extract_embeddings_wrapper_one(model, X_val, y_val)
  Z_test, y_test = extract_embeddings_wrapper_one(model, X_test, y_test)

  clf,_,_, _,prob_val,prob_test,y_c,cm=train_eval_xgboost_classifier(Z_train,y_train,
                                              Z_val,y_val, Z_test,y_test,
                                              K = k, show=True) # 128w and 128
  #print(f'Aggregated k={num_of_chunks_to_aggregate}: =================================')
  eval_aggregated_test_set_th_on_val(Z_test, prob_test, y_test, prob_val, y_val,
                                       num_of_chunks_to_aggregate= num_of_chunks_to_aggregate)

def TestGen_ValHeldoutFromUnseen_multiclass(train_x_list, train_y_list, unseen, K_thr = 500, num_of_chunks_to_aggregate = 25, k = 1, class_names=["1", "2", "3", "4", "5"]):
  model, opt2, scaler2, start_ep = load_for_resume_and_infer(VideoMAE, "artifacts_lvmae_1/checkpoint.pt")
  X_train, y_train =  concatenate_train_or_val(train_x_list, train_y_list)
  val, test = split_by_chunks_v(unseen, val_n = K_thr)
  X_val, y_val = test2trainformat(val, need_to_shuffle_within_category = False)
  X_test, y_test = test2trainformat(test, need_to_shuffle_within_category = False)

  y_train = np.argmax(y_train, axis=1)
  y_val   = np.argmax(y_val,   axis=1)
  y_test  = np.argmax(y_test,  axis=1)

  print("Train:", X_train.shape, y_train.shape)
  print("Val:",   X_val.shape,   y_val.shape)
  print("Test:",  X_test.shape,  y_test.shape)

  print("Train labels:", np.unique(y_train, return_counts=True))
  print("Val labels:  ", np.unique(y_val,   return_counts=True))
  print("Test labels: ", np.unique(y_test,  return_counts=True))

  Z_train, y_train = extract_embeddings_wrapper_one(model, X_train, y_train)
  Z_val, y_val,  = extract_embeddings_wrapper_one(model, X_val, y_val)
  Z_test, y_test = extract_embeddings_wrapper_one(model, X_test, y_test)

  clf,val_auc,test_auc,val_acc,test_acc,proba_val,proba_test,ypt,ypv,Z_test_c,y_test_c,Z_val_c,y_val_c,test_macro_f1,cm=train_eval_xgboost_classifier_multiclass_opt_th(Z_train,y_train,
                                              Z_val,y_val, Z_test,y_test, K = k, show=True, class_names=class_names) # 128w and 128
  #print(f'Aggregated k={num_of_chunks_to_aggregate}: =================================')
  #eval_aggregated_test_set_th_on_val(Z_test, prob_test, y_test, prob_val, y_val, num_of_chunks_to_aggregate= num_of_chunks_to_aggregate)
  return clf,val_auc,test_auc,val_acc,test_acc,proba_val,proba_test,ypt,ypv,Z_test_c,y_test_c,Z_val_c,y_val_c,test_macro_f1,cm


