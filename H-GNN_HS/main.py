#!/usr/bin/env python3
import os, sys, json, time, shutil
from datetime import datetime
import argparse

import torch

# YAML parsing
try:
    import yaml
except Exception as e:
    raise RuntimeError("PyYAML is required. Install it or switch config to JSON.") from e

from utils import (
    save_graphs_metadata_csv,
    set_seed, load_graphs, get_gap_eV_np, apply_train_norm_inplace,
    make_loaders, HamiltonianGapGNN, evaluate,
    plot_learning_curve, plot_parity_eV, save_predictions_full,
    save_checkpoint, load_checkpoint
)

def abspath_from(base_dir, p):
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base_dir, p))

def make_run_dir(runs_dir, tag):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{ts}__{tag}" if tag else ts
    run_dir = os.path.join(runs_dir, name)
    os.makedirs(run_dir, exist_ok=False)
    for sub in ["checkpoints", "logs", "plots", "predictions"]:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    return run_dir

def write_text(path, text):
    with open(path, "w") as f:
        f.write(text)

def append_history_csv(history_path, row, header_if_new):
    import pandas as pd
    df = pd.DataFrame([row])
    if (not os.path.exists(history_path)) and header_if_new:
        df.to_csv(history_path, index=False)
    else:
        df.to_csv(history_path, mode="a", header=False, index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--config-yml", required=True)
    ap.add_argument("--checkpoint", default=None, help="Optional for train; required for predict.")
    args = ap.parse_args()

    # record command exactly
    cmd = " ".join([sys.executable] + sys.argv)

    # load config
    cfg_path = os.path.abspath(args.config_yml)
    cfg_dir = os.path.dirname(cfg_path)
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # resolve paths relative to main.py dir
    repo_dir = os.path.dirname(os.path.abspath(__file__))

    train_path = abspath_from(repo_dir, cfg["data"].get("train_path"))
    test_path  = abspath_from(repo_dir, cfg["data"].get("test_path"))

    runs_dir = abspath_from(repo_dir, cfg["run"]["runs_dir"])
    tag      = cfg["run"].get("tag", "")

    # create a NEW run dir per invocation
    run_dir = make_run_dir(runs_dir, tag)

    # save command + config snapshot
    write_text(os.path.join(run_dir, "command.txt"), cmd + "\n")
    shutil.copy2(cfg_path, os.path.join(run_dir, "config_used.yml"))

    # device + seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    set_seed(int(cfg["train"]["seed"]))

    # load splits
    train_set = load_graphs(train_path)
    test_set  = load_graphs(test_path)

    # -------- Run header (printed to SLURM log) --------
    def summarize_dataset(name, ds):
        from collections import Counter
        n = len(ds)
        crystals = Counter([getattr(g, "crystal", "") for g in ds])
        materials = Counter([getattr(g, "material", "") for g in ds])
        k_index = [getattr(g, "k_index", None) for g in ds]
        k_unique = len(set([k for k in k_index if k is not None]))
        print(f"[RUN] {name}: n={n}, unique crystals={len(crystals)}, unique materials={len(materials)}, unique k_index={k_unique}", flush=True)
        # show top few materials
        topm = ", ".join([f"{k}:{v}" for k,v in materials.most_common(5)])
        if topm:
            print(f"[RUN] {name} top materials: {topm}", flush=True)

    print("[RUN] Starting GNN_HS training", flush=True)
    print(f"[RUN] Train path: {train_path}", flush=True)
    print(f"[RUN] Test path : {test_path}", flush=True)
    summarize_dataset("train", train_set)
    summarize_dataset("test", test_set)
    print("[RUN] ---- end header ----", flush=True)

    # Write train/test metadata CSVs (all keys)
    save_graphs_metadata_csv(train_set, os.path.join(run_dir, "train_set_metadata.csv"))
    save_graphs_metadata_csv(test_set,  os.path.join(run_dir, "test_set_metadata.csv"))

    # compute train-only norm (ddof=0)
    ddof = int(cfg.get("target_norm", {}).get("ddof", 0))
    gaps = get_gap_eV_np(train_set)
    mu = float(gaps.mean())
    sigma = float(gaps.std(ddof=ddof))
    if sigma <= 0:
        raise ValueError(f"sigma<=0 ({sigma}). Check train gaps.")

    apply_train_norm_inplace(train_set, mu, sigma)
    apply_train_norm_inplace(test_set,  mu, sigma)

    # loaders
    train_loader, test_loader = make_loaders(
        train_set, test_set,
        int(cfg["train"]["batch_train"]),
        int(cfg["train"]["batch_test"]),
        num_workers=int(cfg["train"].get("num_workers", 4)),
        pin_memory=bool(cfg["train"].get("pin_memory", True)),
        persistent_workers=bool(cfg["train"].get("persistent_workers", True)),
        prefetch_factor=int(cfg["train"].get("prefetch_factor", 2)),
    )

    # model
    mcfg = cfg["model"]
    model = HamiltonianGapGNN(
        hidden=int(mcfg["hidden"]),
        layers=int(mcfg["layers"]),
        aggr=str(mcfg["aggr"]),
        edge_mlp_width=int(mcfg["edge_mlp_width"]),
        use_global_feats=bool(mcfg["use_global_feats"]),
        dropout=float(mcfg["dropout"])
    ).to(device)

    # -------------------------
    # PREDICT MODE
    # -------------------------
    if args.mode == "predict":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required in --mode predict")

        ckpt = load_checkpoint(args.checkpoint, device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # evaluate + outputs
        tr_mae_norm, tr_mae_eV, tr_r2, ytr_true, ytr_pred = evaluate(model, train_loader, device)
        te_mae_norm, te_mae_eV, te_r2, yte_true, yte_pred = evaluate(model, test_loader,  device)

        metrics = {
            "mode": "predict",
            "checkpoint": os.path.abspath(args.checkpoint),
            "norm": {"mu_train_eV": mu, "sigma_train_eV": sigma, "ddof": ddof},
            "train": {"mae_norm": tr_mae_norm, "mae_eV": tr_mae_eV, "r2_eV": tr_r2},
            "test":  {"mae_norm": te_mae_norm, "mae_eV": te_mae_eV, "r2_eV": te_r2},
        }
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        plot_parity_eV(ytr_true, ytr_pred, "Train Parity (eV) [predict]",
                       os.path.join(run_dir, "plots", "parity_train_predict.png"))
        plot_parity_eV(yte_true, yte_pred, "Test Parity (eV) [predict]",
                       os.path.join(run_dir, "plots", "parity_test_predict.png"))

        save_predictions_full(train_loader, model, device,
                              os.path.join(run_dir, "predictions", "predictions_train_predict.csv"), "train")
        save_predictions_full(test_loader, model, device,
                              os.path.join(run_dir, "predictions", "predictions_test_predict.csv"), "test")

        print("Predict outputs written to:", run_dir)
        return

    # -------------------------
    # TRAIN MODE
    # -------------------------
    tcfg = cfg["train"]
    epochs = int(tcfg["epochs"])
    lr = float(tcfg["lr"])
    wd = float(tcfg["weight_decay"])
    print_every = int(tcfg["print_every"])
    ckpt_every  = int(tcfg["checkpoint_every"])

    walltime_sec = tcfg.get("walltime_sec", None)
    buffer_sec   = int(tcfg.get("buffer_sec", 300))
    walltime_sec = None if walltime_sec is None else int(walltime_sec)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    use_amp = bool(tcfg.get("amp", True))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if device.type == 'cuda' else torch.amp.GradScaler('cpu', enabled=False)

    # resume from checkpoint if provided
    start_epoch = 1
    best_val = float("inf")
    best_ep = -1

    if args.checkpoint is not None:
        ckpt = load_checkpoint(args.checkpoint, device)
        model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("optim_state_dict") is not None:
            opt.load_state_dict(ckpt["optim_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val_mae_norm", best_val))
        best_ep  = int(ckpt.get("best_epoch", best_ep))

        # record provenance
        write_text(os.path.join(run_dir, "resumed_from.txt"), os.path.abspath(args.checkpoint) + "\n")

    # save run header
    run_header = {
        "mode": "train",
        "norm": {"mu_train_eV": mu, "sigma_train_eV": sigma, "ddof": ddof},
        "train_path": train_path,
        "test_path": test_path,
        "start_epoch": start_epoch,
        "best_epoch_init": best_ep,
        "best_val_init": best_val,
    }
    with open(os.path.join(run_dir, "run_header.json"), "w") as f:
        json.dump(run_header, f, indent=2)

    # paths
    history_csv = os.path.join(run_dir, "logs", "history.csv")
    ckpt_last = os.path.join(run_dir, "checkpoints", "last_checkpoint.pt")
    ckpt_best = os.path.join(run_dir, "checkpoints", "best_checkpoint.pt")
    ckpt_final = os.path.join(run_dir, "checkpoints", "final_checkpoint.pt")

    # stop flags (signal + walltime)
    stop = {"flag": False, "reason": ""}

    def handle(sig, frame):
        stop["flag"] = True
        stop["reason"] = f"signal_{sig}"
    import signal
    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)

    t0 = time.time()

    def walltime_triggered():
        if walltime_sec is None:
            return False
        return (time.time() - t0) >= (walltime_sec - buffer_sec)

    # training loop
    for ep in range(start_epoch, epochs + 1):
        epoch_t0 = time.time()
        if stop["flag"]:
            break
        if walltime_triggered():
            stop["flag"] = True
            stop["reason"] = "walltime_guard"
            break

        model.train()
        s, n = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(batch).view(-1)
                loss = torch.nn.functional.l1_loss(pred, batch.y.view(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            s += loss.item() * pred.size(0)
            n += pred.size(0)

        tr_mae_norm = s / max(n, 1)
        te_mae_norm, te_mae_eV, te_r2, *_ = evaluate(model, test_loader, device)
        epoch_time = time.time() - epoch_t0
        total_time = time.time() - t0
        samples_per_sec = (n / epoch_time) if epoch_time > 0 else 0.0

        if te_mae_norm < best_val:
            best_val, best_ep = te_mae_norm, ep
            save_checkpoint(
                ckpt_best, model, opt,
                payload={
                    "epoch": ep,
                    "best_epoch": best_ep,
                    "best_val_mae_norm": best_val,
                    "norm": {"mu": mu, "sigma": sigma, "ddof": ddof},
                    "command": cmd,
                    "config_used": cfg,
                }
            )

        # log history
        append_history_csv(history_csv, {
            "epoch": ep,
            "train_mae_norm": tr_mae_norm,
            "test_mae_norm": te_mae_norm,
            "test_mae_eV": te_mae_eV,
            "test_r2_eV": te_r2,
            "best_epoch_so_far": best_ep,
            "best_val_mae_norm_so_far": best_val,
            "epoch_time_sec": epoch_time,
            "total_time_sec": total_time,
            "samples_per_sec": samples_per_sec,
        }, header_if_new=(ep == start_epoch))

        if (ep % print_every == 0) or (ep == start_epoch):
            print(f"Epoch {ep:4d} | Train MAE(norm) {tr_mae_norm:.4f} | "
                  f"Test MAE(norm) {te_mae_norm:.4f} | Test MAE(eV) {te_mae_eV:.4f} | R² {te_r2:.3f}")

        # rolling checkpoint
        if (ep % ckpt_every == 0):
            save_checkpoint(
                ckpt_last, model, opt,
                payload={
                    "epoch": ep,
                    "best_epoch": best_ep,
                    "best_val_mae_norm": best_val,
                    "norm": {"mu": mu, "sigma": sigma, "ddof": ddof},
                    "command": cmd,
                    "config_used": cfg,
                }
            )

    # always save a last checkpoint on exit (clean or interrupted)
    last_epoch = ep if "ep" in locals() else (start_epoch - 1)
    save_checkpoint(
        ckpt_last, model, opt,
        payload={
            "epoch": int(last_epoch),
            "best_epoch": best_ep,
            "best_val_mae_norm": best_val,
            "norm": {"mu": mu, "sigma": sigma, "ddof": ddof},
            "stop_reason": stop["reason"],
            "command": cmd,
            "config_used": cfg,
        }
    )

    # if training completed fully, also save "final_checkpoint.pt"
    completed = (not stop["flag"]) and (last_epoch >= epochs)
    if completed:
        save_checkpoint(
            ckpt_final, model, opt,
            payload={
                "epoch": int(last_epoch),
                "best_epoch": best_ep,
                "best_val_mae_norm": best_val,
                "norm": {"mu": mu, "sigma": sigma, "ddof": ddof},
                "command": cmd,
                "config_used": cfg,
            }
        )

    # always generate plots + predictions for BOTH best and last
    # load best (if exists) else use last
    if os.path.exists(ckpt_best):
        best_ck = load_checkpoint(ckpt_best, device)
        best_model = HamiltonianGapGNN(
            hidden=int(mcfg["hidden"]), layers=int(mcfg["layers"]), aggr=str(mcfg["aggr"]),
            edge_mlp_width=int(mcfg["edge_mlp_width"]), use_global_feats=bool(mcfg["use_global_feats"]),
            dropout=float(mcfg["dropout"])
        ).to(device)
        best_model.load_state_dict(best_ck["model_state_dict"])
    else:
        best_model = model

    # learning curve plot
    if os.path.exists(history_csv):
        plot_learning_curve(history_csv, os.path.join(run_dir, "plots", "learning_curve.png"))

    # evaluate + parity + predictions (best)
    tr_mae_norm, tr_mae_eV, tr_r2, ytr_true, ytr_pred = evaluate(best_model, train_loader, device)
    te_mae_norm, te_mae_eV, te_r2, yte_true, yte_pred = evaluate(best_model, test_loader,  device)

    plot_parity_eV(ytr_true, ytr_pred, "Train Parity (eV) [best]",
                   os.path.join(run_dir, "plots", "parity_train_best.png"))
    plot_parity_eV(yte_true, yte_pred, "Test Parity (eV) [best]",
                   os.path.join(run_dir, "plots", "parity_test_best.png"))

    save_predictions_full(train_loader, best_model, device,
                          os.path.join(run_dir, "predictions", "predictions_train_best.csv"), "train")
    save_predictions_full(test_loader, best_model, device,
                          os.path.join(run_dir, "predictions", "predictions_test_best.csv"), "test")

    # evaluate + parity + predictions (last)
    tr_mae_norm_L, tr_mae_eV_L, tr_r2_L, ytr_true_L, ytr_pred_L = evaluate(model, train_loader, device)
    te_mae_norm_L, te_mae_eV_L, te_r2_L, yte_true_L, yte_pred_L = evaluate(model, test_loader,  device)

    plot_parity_eV(ytr_true_L, ytr_pred_L, "Train Parity (eV) [last]",
                   os.path.join(run_dir, "plots", "parity_train_last.png"))
    plot_parity_eV(yte_true_L, yte_pred_L, "Test Parity (eV) [last]",
                   os.path.join(run_dir, "plots", "parity_test_last.png"))

    save_predictions_full(train_loader, model, device,
                          os.path.join(run_dir, "predictions", "predictions_train_last.csv"), "train")
    save_predictions_full(test_loader, model, device,
                          os.path.join(run_dir, "predictions", "predictions_test_last.csv"), "test")

    # metrics summary
    metrics = {
        "completed": completed,
        "stop_reason": stop["reason"],
        "best_epoch": best_ep,
        "best_val_mae_norm": best_val,
        "norm": {"mu_train_eV": mu, "sigma_train_eV": sigma, "ddof": ddof},
        "best": {"train": {"mae_norm": tr_mae_norm, "mae_eV": tr_mae_eV, "r2_eV": tr_r2},
                 "test":  {"mae_norm": te_mae_norm, "mae_eV": te_mae_eV, "r2_eV": te_r2}},
        "last": {"train": {"mae_norm": tr_mae_norm_L, "mae_eV": tr_mae_eV_L, "r2_eV": tr_r2_L},
                 "test":  {"mae_norm": te_mae_norm_L, "mae_eV": te_mae_eV_L, "r2_eV": te_r2_L}},
        "command": cmd,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Train run outputs written to:", run_dir)

if __name__ == "__main__":
    main()
