import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
  import joblib
  HAS_JOBLIB = True
except ImportError:
  HAS_JOBLIB = False

try:
  import torch
  import torch.nn as nn
  from torch.utils.data import DataLoader, TensorDataset
  HAS_TORCH = True
except ImportError:
  HAS_TORCH = False

LEAK_THRESHOLD_M3H = 50.0
DAY = 288
ROLL_3D = 864
ROLL_7D = 2016
SMOOTH = 6
N_FOLDS = 5
DECISION_TH = 0.5
HEADLINE_STEPS = 12
SEQ_LEN = 36


def maybe_mount_drive(data_dir: str, out_dir: str) -> None:
  in_colab = 'google.colab' in sys.modules or os.path.exists('/content')
  needs_drive = any(p.startswith('/content/drive') for p in (data_dir, out_dir))
  if in_colab and needs_drive and not os.path.exists('/content/drive/MyDrive'):
    try:
      from google.colab import drive
      print('Mounting Google Drive...')
      drive.mount('/content/drive')
    except Exception as exc:
      print(f'Could not auto-mount Drive: {exc}')


def read_battledim_csv(filepath: str) -> pd.DataFrame:
  if not os.path.exists(filepath):
    raise FileNotFoundError(f'Missing SCADA file: {filepath}')
  df = pd.read_csv(filepath, sep=';', decimal=',')
  if df.shape[1] == 1:
    df = pd.read_csv(filepath, sep=',', decimal='.')
  return df


def load_raw_year(year: int, data_dir: str):
  print(f'Loading {year} SCADA files...')
  rd = lambda name: read_battledim_csv(os.path.join(data_dir, f'{year}_{name}.csv'))
  p, f, l, d, leaks = (
      rd('SCADA_Pressures'),
      rd('SCADA_Flows'),
      rd('SCADA_Levels'),
      rd('SCADA_Demands'),
      rd('Leakages'),
  )

  for df in [p, f, l, d, leaks]:
    ts_col = df.columns[0]
    df.rename(columns={ts_col: 'Timestamp'}, inplace=True)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df.dropna(subset=['Timestamp'], inplace=True)
    df.set_index('Timestamp', inplace=True)
    df = df[~df.index.duplicated(keep='first')].sort_index()
    for col in df.columns:
      df[col] = pd.to_numeric(
          df[col].astype(str).str.replace(',', '.', regex=False), errors='coerce'
      )

  return (
      p.add_prefix('P_').ffill(),
      f.add_prefix('F_').ffill(),
      l.add_prefix('L_').ffill(),
      d.add_prefix('D_').ffill(),
      leaks.reindex(p.index).fillna(0),
  )


def align_columns(a: pd.DataFrame, b: pd.DataFrame):
  common = a.columns.intersection(b.columns)
  if len(common) == 0:
    raise ValueError('No common columns between 2018 and 2019 dataframes.')
  return a[common], b[common]


def build_features(p: pd.DataFrame, f: pd.DataFrame, l: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
  X_base = pd.concat([p, f, l, d], axis=1)
  idx = X_base.index

  tf = pd.DataFrame(index=idx)
  hour = idx.hour + idx.minute / 60.0
  tf['sin_hour'] = np.sin(2 * np.pi * hour / 24.0)
  tf['cos_hour'] = np.cos(2 * np.pi * hour / 24.0)
  tf['is_weekend'] = (idx.dayofweek >= 5).astype(int)

  h = pd.DataFrame(index=idx)
  inflow = f.sum(axis=1)
  demand = d.sum(axis=1)
  nuw = inflow - demand
  mp = p.mean(axis=1)
  h['Total_Inflow'] = inflow
  h['Total_Demand'] = demand
  h['Net_Unaccounted_Water'] = nuw
  h['Inflow_Demand_Ratio'] = inflow / demand.replace(0, np.nan)
  h['Mean_Pressure'] = mp
  h['Min_Pressure'] = p.min(axis=1)
  h['Max_Pressure'] = p.max(axis=1)
  h['Pressure_Spread'] = h['Max_Pressure'] - h['Min_Pressure']

  h['Inflow_Min24h'] = inflow.rolling(DAY, min_periods=12).min()
  h['NUW_Mean24h'] = nuw.rolling(DAY, min_periods=12).mean()
  h['Mean_P_Mean24h'] = mp.rolling(DAY, min_periods=12).mean()

  for name, s in [
      ('Total_Inflow', inflow),
      ('Net_Unaccounted_Water', nuw),
      ('Mean_Pressure', mp),
  ]:
    h[f'{name}_vs_d1'] = s - s.shift(DAY)
    h[f'{name}_vs_d7'] = s - s.shift(ROLL_7D)

  h['Net_Water_Anom_3d'] = nuw - nuw.rolling(ROLL_3D, min_periods=12).mean()
  h['Net_Water_Anom_7d'] = nuw - nuw.rolling(ROLL_7D, min_periods=12).mean()
  h['Mean_P_Anom_3d'] = mp - mp.rolling(ROLL_3D, min_periods=12).mean()
  h['Mean_P_Std1h'] = mp.rolling(12, min_periods=3).std()
  h['Tank_Change_1h'] = l.mean(axis=1).diff(12)

  p_anom_3d = (p - p.rolling(ROLL_3D, min_periods=12).mean()).add_suffix('_anom3d')
  p_anom_7d = (p - p.rolling(ROLL_7D, min_periods=12).mean()).add_suffix('_anom7d')
  f_anom_3d = (f - f.rolling(ROLL_3D, min_periods=12).mean()).add_suffix('_anom3d')
  p_spatial = p.sub(mp, axis=0).add_suffix('_vs_mean')

  feats = pd.concat(
      [X_base, tf, h, p_anom_3d, p_anom_7d, f_anom_3d, p_spatial], axis=1
  )
  feats = feats.replace([np.inf, -np.inf], np.nan)
  return feats.rolling(window=SMOOTH, min_periods=1).mean()


def make_sequences(X_2d: np.ndarray, seq_len: int = SEQ_LEN, stride: int = 1) -> np.ndarray:
  if len(X_2d) == 0:
    return np.empty((0, X_2d.shape[1], seq_len), dtype=np.float32)
  pad = np.repeat(X_2d[0:1], seq_len - 1, axis=0)
  win = np.lib.stride_tricks.sliding_window_view(
      np.vstack([pad, X_2d]), seq_len, axis=0
  )
  win = win[::stride]
  return np.swapaxes(win, 1, 2).astype(np.float32)


if HAS_TORCH:
  class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int):
      super().__init__()
      self.attn = nn.Sequential(
          nn.Linear(hidden_dim, hidden_dim // 2),
          nn.Tanh(),
          nn.Linear(hidden_dim // 2, 1),
      )

    def forward(self, x):
      weights = torch.softmax(self.attn(x), dim=1)
      return torch.sum(x * weights, dim=1)

  class LeakCNNLSTMAttention(nn.Module):
    def __init__(self, n_features: int):
      super().__init__()
      self.conv = nn.Sequential(
          nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
          nn.BatchNorm1d(64),
          nn.ReLU(),
          nn.Dropout(0.25),
          nn.Conv1d(64, 64, kernel_size=3, padding=1),
          nn.BatchNorm1d(64),
          nn.ReLU(),
      )
      self.lstm = nn.LSTM(
          input_size=64,
          hidden_size=32,
          num_layers=1,
          batch_first=True,
          bidirectional=True,
      )
      self.attention = TemporalAttention(hidden_dim=64)
      self.classifier = nn.Sequential(
          nn.Dropout(0.3),
          nn.Linear(64, 32),
          nn.ReLU(),
          nn.Linear(32, 1),
      )

    def forward(self, x):
      c = self.conv(x.transpose(1, 2))
      c = c.transpose(1, 2)
      lstm_out, _ = self.lstm(c)
      ctx = self.attention(lstm_out)
      return self.classifier(ctx).squeeze(-1)

  def fit_dl_model(
      X_tr_raw, y_tr, device, epochs=15, batch_size=256,
      seed=42, stride=3, num_workers=0, use_amp=False,
  ):
    torch.manual_seed(seed)
    np.random.seed(seed)

    imp = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(imp.fit_transform(X_tr_raw)).astype(np.float32)

    X_tr_seq = make_sequences(X_tr_sc, SEQ_LEN, stride)
    y_tr_sub = y_tr[::stride].astype(np.float32)

    pos = max(float(y_tr_sub.sum()), 1.0)
    neg = max(float(len(y_tr_sub) - pos), 1.0)
    pos_weight_val = neg / pos
    pos_weight = torch.tensor([pos_weight_val], device=device)

    pin_mem = (device.type == 'cuda')
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_sub)),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem,
    )
    model = LeakCNNLSTMAttention(X_tr_sc.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp_enabled = bool(use_amp and device.type == 'cuda')
    scaler_amp = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    model.train()
    for _ in range(epochs):
      for bx, by in loader:
        bx = bx.to(device, non_blocking=pin_mem)
        by = by.to(device, non_blocking=pin_mem)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=amp_enabled):
          loss = criterion(model(bx), by)
        scaler_amp.scale(loss).backward()
        scaler_amp.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler_amp.step(optimizer)
        scaler_amp.update()
      scheduler.step()

    return model, imp, scaler, pos_weight_val

  def predict_dl_model(model, imp, scaler, X_raw, device, batch_size=512):
    X_sc = scaler.transform(imp.transform(X_raw)).astype(np.float32)
    X_seq = make_sequences(X_sc, SEQ_LEN, 1)
    model.eval()
    preds = []
    loader = DataLoader(TensorDataset(torch.from_numpy(X_seq)), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
      for (bx,) in loader:
        preds.append(torch.sigmoid(model(bx.to(device))).cpu().numpy())
    return np.concatenate(preds)


def ewma_smooth(probs, span):
  return pd.Series(probs).ewm(span=span, adjust=False).mean().to_numpy()


def smooth_by_chunk(probs, edges, span):
  out = np.empty_like(probs)
  for i in range(len(edges) - 1):
    lo, hi = edges[i], edges[i + 1]
    out[lo:hi] = ewma_smooth(probs[lo:hi], span)
  return out


def metrics(y, probs, th=DECISION_TH):
  pred = (probs >= th).astype(int)
  tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
  return {
      'Accuracy': accuracy_score(y, pred),
      'BalAcc': balanced_accuracy_score(y, pred),
      'F1': f1_score(y, pred),
      'ROC-AUC': roc_auc_score(y, probs),
      'PR-AUC': average_precision_score(y, probs),
      'FalseAlarms': int(fp),
      'Missed': int(fn),
  }


def sigmoid(z):
  return 1.0 / (1.0 + np.exp(-z))


def build_sklearn_models():
  return {
      'Logistic': make_pipeline(
          SimpleImputer(strategy='median'),
          StandardScaler(),
          LogisticRegression(max_iter=2000, class_weight='balanced'),
      ),
      'Linear_SVM': make_pipeline(
          SimpleImputer(strategy='median'),
          StandardScaler(),
          LinearSVC(class_weight='balanced', max_iter=5000, random_state=42),
      ),
      'RBF_SVM (Nystroem)': make_pipeline(
          SimpleImputer(strategy='median'),
          StandardScaler(),
          Nystroem(kernel='rbf', n_components=400, random_state=42),
          LinearSVC(class_weight='balanced', max_iter=5000, random_state=42),
      ),
  }


def predict_prob(mdl, X):
  if hasattr(mdl, 'predict_proba'):
    return mdl.predict_proba(X)[:, 1]
  return sigmoid(mdl.decision_function(X))


def quick_replay_existing(out_dir: str, span: int = HEADLINE_STEPS, th: float = DECISION_TH) -> bool:
  bundle_path = os.path.join(out_dir, 'cnn_lstm_attention_bundle.pt')
  oof_path = os.path.join(out_dir, 'oof_dl_svm_enhanced.npz')
  csv_path = os.path.join(out_dir, 'results_dl_svm_enhanced.csv')

  if not (os.path.exists(bundle_path) and os.path.exists(oof_path)):
    return False

  print(f'Fast mode: skipping training and replaying existing artifacts from {out_dir}')
  if HAS_TORCH:
    ckpt = torch.load(bundle_path, map_location='cpu', weights_only=False)
    print(
        f"  Bundle: class={ckpt.get('model_class')} | features={ckpt.get('n_features')} | "
        f"seq_len={ckpt.get('seq_len')} | smooth={ckpt.get('smooth')} | th={ckpt.get('decision_th')}"
    )

  d = np.load(oof_path, allow_pickle=True)
  y_np = d['y'].astype(int)
  edges = d['edges'].astype(int)
  if 'CNN_LSTM_Attention' in d:
    probs = d['CNN_LSTM_Attention'].astype(np.float64)
    sm = smooth_by_chunk(probs, edges, span)
    m = metrics(y_np, sm, th=th)
    print(
        f"  Replay CNN_LSTM_Attention (span={span}, th={th}): "
        f"Acc={m['Accuracy']:.4f} | BalAcc={m['BalAcc']:.4f} | F1={m['F1']:.4f} | "
        f"FP={m['FalseAlarms']} | FN={m['Missed']}"
    )

  if os.path.exists(csv_path):
    print('\n=== Saved results_dl_svm_enhanced.csv ===')
    print(pd.read_csv(csv_path, index_col=0).round(4).to_string())
  return True


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--data-dir', default=os.environ.get('LTOWN_DATA_DIR', 'simulation'))
  ap.add_argument('--out-dir', default=os.environ.get('LTOWN_OUT_DIR', 'model'))
  ap.add_argument('--retrain', action='store_true', help='Force full retraining instead of fast replay')
  ap.add_argument('--span', type=int, default=HEADLINE_STEPS)
  ap.add_argument('--th', type=float, default=DECISION_TH)
  ap.add_argument('--no-cnn', action='store_true')
  ap.add_argument('--skip-cv', action='store_true')
  ap.add_argument('--cnn-seeds', type=int, default=1)
  ap.add_argument('--epochs', type=int, default=15)
  ap.add_argument('--batch-size', type=int, default=256)
  ap.add_argument('--train-stride', type=int, default=3)
  ap.add_argument('--num-workers', type=int, default=0)
  ap.add_argument('--amp', action='store_true')
  ap.add_argument('--save-sklearn', action='store_true')
  args, _ = ap.parse_known_args()

  if not args.retrain and quick_replay_existing(args.out_dir, span=args.span, th=args.th):
    return

  maybe_mount_drive(args.data_dir, args.out_dir)
  os.makedirs(args.out_dir, exist_ok=True)

  use_dl = not args.no_cnn
  if use_dl and not HAS_TORCH:
    raise SystemExit('PyTorch is not installed. Install it or use --no-cnn.')

  device = torch.device('cuda' if (HAS_TORCH and torch.cuda.is_available()) else 'cpu') if HAS_TORCH else None
  if use_dl:
    dev_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    print(f'Device: {device} ({dev_name})')

  p18, f18, l18, d18, leaks18 = load_raw_year(2018, args.data_dir)
  p19, f19, l19, d19, leaks19 = load_raw_year(2019, args.data_dir)

  p18, p19 = align_columns(p18, p19)
  f18, f19 = align_columns(f18, f19)
  l18, l19 = align_columns(l18, l19)
  d18, d19 = align_columns(d18, d19)

  raw_cols_meta = {
      'pressures': list(p18.columns),
      'flows': list(f18.columns),
      'levels': list(l18.columns),
      'demands': list(d18.columns),
  }
  with open(os.path.join(args.out_dir, 'raw_sensor_columns.json'), 'w', encoding='utf-8') as fh:
    json.dump(raw_cols_meta, fh, indent=2)

  X18 = build_features(p18, f18, l18, d18).iloc[ROLL_7D:]
  y18 = (leaks18.sum(axis=1) > LEAK_THRESHOLD_M3H).astype(int).iloc[ROLL_7D:]

  X19_all = build_features(
      pd.concat([p18.iloc[-ROLL_7D:], p19]),
      pd.concat([f18.iloc[-ROLL_7D:], f19]),
      pd.concat([l18.iloc[-ROLL_7D:], l19]),
      pd.concat([d18.iloc[-ROLL_7D:], d19]),
  )
  X19 = X19_all.loc[p19.index][X18.columns]
  y19 = (leaks19.sum(axis=1) > LEAK_THRESHOLD_M3H).astype(int)

  X_all = pd.concat([X18, X19])
  y_all = pd.concat([y18, y19])
  feature_names = list(X_all.columns)
  with open(os.path.join(args.out_dir, 'feature_names.json'), 'w', encoding='utf-8') as fh:
    json.dump(feature_names, fh, indent=2)

  N = len(X_all)
  X_np = X_all.to_numpy(dtype=np.float32)
  y_np = y_all.to_numpy(dtype=np.int64)
  print(
      f'Features: {X_np.shape[1]}   Rows: {N}   Leak ratio: {y_np.mean():.2%}'
      f'   Majority-class accuracy: {max(y_np.mean(), 1 - y_np.mean()):.2%}'
  )

  if not args.skip_cv:
    sk_models = build_sklearn_models()
    dl_name = 'CNN_LSTM_Attention'
    names = list(sk_models) + ([dl_name] if use_dl else [])
    oof = {n: np.full(N, np.nan) for n in names}

    edges = np.linspace(0, N, N_FOLDS + 1).astype(int)
    t0 = time.time()
    print(f'\nPurged blocked {N_FOLDS}-fold CV ({", ".join(names)}) ...')
    for k in range(N_FOLDS):
      lo, hi = edges[k], edges[k + 1]
      train_mask = np.ones(N, dtype=bool)
      train_mask[max(0, lo - ROLL_7D):min(N, hi + ROLL_7D)] = False

      X_tr_full, y_tr_full = X_np[train_mask], y_np[train_mask]
      X_te = X_np[lo:hi]
      X_tr_sub, y_tr_sub = X_tr_full[::args.train_stride], y_tr_full[::args.train_stride]

      for name, mdl in sk_models.items():
        mdl.fit(X_tr_sub, y_tr_sub)
        oof[name][lo:hi] = predict_prob(mdl, X_te)

      if use_dl:
        fold_preds = []
        for s in range(args.cnn_seeds):
          m_fold, imp_f, sc_f, _ = fit_dl_model(
              X_tr_full, y_tr_full, device,
              epochs=args.epochs, batch_size=args.batch_size,
              seed=42 + s, stride=args.train_stride,
              num_workers=args.num_workers, use_amp=args.amp,
          )
          fold_preds.append(
              predict_dl_model(m_fold, imp_f, sc_f, X_te, device, batch_size=args.batch_size * 2)
          )
        oof[dl_name][lo:hi] = np.mean(fold_preds, axis=0)

      print(f'  Fold {k + 1}/{N_FOLDS} done ({time.time() - t0:.0f}s elapsed)')

    if use_dl:
      oof['Ensemble (DL+Logistic)'] = (oof[dl_name] + oof['Logistic']) / 2.0

    smoothed = {n: smooth_by_chunk(oof[n], edges, HEADLINE_STEPS) for n in oof}
    res = pd.DataFrame({n: metrics(y_np, smoothed[n]) for n in oof}).T
    print(f'\n=== RESULTS (EWMA span = {HEADLINE_STEPS * 5} min, pooled out-of-fold) ===')
    print(res.round(4).to_string())

    res.to_csv(os.path.join(args.out_dir, 'results_dl_svm_enhanced.csv'))
    np.savez(os.path.join(args.out_dir, 'oof_dl_svm_enhanced.npz'), y=y_np, edges=edges, **oof)
    print(f"\nSaved results & OOF predictions to '{args.out_dir}'")

  if use_dl:
    print('\nTraining final CNN_LSTM_Attention model on full dataset...')
    models_seeds = []
    for s in range(args.cnn_seeds):
      m_final, imp_final, sc_final, pos_w = fit_dl_model(
          X_np, y_np, device,
          epochs=args.epochs, batch_size=args.batch_size,
          seed=100 + s, stride=args.train_stride,
          num_workers=args.num_workers, use_amp=args.amp,
      )
      models_seeds.append({
          'seed': 100 + s,
          'state_dict': {k: v.cpu() for k, v in m_final.state_dict().items()},
          'imputer': imp_final,
          'scaler': sc_final,
          'pos_weight': pos_w,
      })

    bundle_path = os.path.join(args.out_dir, 'cnn_lstm_attention_bundle.pt')
    torch.save({
        'model_class': 'LeakCNNLSTMAttention',
        'n_features': X_np.shape[1],
        'seq_len': SEQ_LEN,
        'smooth': SMOOTH,
        'roll_7d': ROLL_7D,
        'decision_th': DECISION_TH,
        'headline_steps': HEADLINE_STEPS,
        'feature_names': feature_names,
        'models': models_seeds,
    }, bundle_path)
    print(f'Saved CNN_LSTM_Attention bundle to: {bundle_path}')

  if args.save_sklearn:
    if not HAS_JOBLIB:
      print('joblib is not installed; skipping logistic_baseline.joblib')
    else:
      log_mdl = make_pipeline(
          SimpleImputer(strategy='median'),
          StandardScaler(),
          LogisticRegression(max_iter=2000, class_weight='balanced'),
      )
      log_mdl.fit(X_np[::args.train_stride], y_np[::args.train_stride])
      joblib.dump(log_mdl, os.path.join(args.out_dir, 'logistic_baseline.joblib'))
      print('Saved logistic_baseline.joblib')


if __name__ == '__main__':
  main()
