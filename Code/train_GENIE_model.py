
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

from imports import *
from updated_utils import *
from updated_graph_utils import *
from verification_tests import *
from updated_module import *
from collections import OrderedDict
from data_utils import *
from data_utils import _LazyModelCache
from data_utils import _resolve_depth_floor_fn


import os
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")  # Headless-safe on Slurm compute nodes
import matplotlib.pyplot as plt

import time
import gc


# Set use_negative_loss_step = 3 and background_weight = 1.5 on source/base so those teal/green 0.45–0.65 
# peaks on step_12005–12009 lift back into the yellow 0.70–0.90 range and push srcRec@0.5 back up to 0.50+.

# Sample t_query (and tq_sample) uniformly in [t_pad, win_dur - t_pad] instead of [0, win_dur].
# In sample_dense_queries / perturb_wgs84, clamp or reflect new_t into [t_pad, win_dur - t_pad] so 
# hard-negative queries only evaluate the valid interior detection window.

# t_pad = 2.5 * src_t_kernel  # e.g., ~10–15 s

# valid_fixed_t = (sample["x_temp_t"] >= t_pad) & (sample["x_temp_t"] <= (win_dur - t_pad))
# mask_lbls = mask_lbls[valid_fixed_t[mask_lbls]]

# valid_query_t = (sample["t_query"] >= t_pad) & (sample["t_query"] <= (win_dur - t_pad))
# mask_lbls_query = mask_lbls_query[valid_query_t[mask_lbls_query]]

# One optional minor loss upgrade for v2 (only if high false peaks 0.40–0.70 ever reappear): Inside 
# loss_negative, Charbonnier is linear (∣p−0∣∣p−0∣) so a 0.65 false peak gets the same gradient 
# (1.0) as a 0.05 blip. Squaring the error ((out_query[neg_mask_final] ** 2)) only inside 
# loss_negative gives a 2p gradient that hits 0.60 false peaks 12× harder than 0.05 background 
# noise without damping low-level confidence—keep that in reserve for v2 if needed, rather than changing it today.


# If reg_base stays way too dominant past step 1,000–2,500: Dropping background_weight back toward 0.5–1.0 (or empty_batch_weight back to 0.25) is a cleaner lever than shrinking weights[0], since it specifically tames the background penalty without weakening the sparse positive peaks.

def get_gpu_trv(cache_path: str):
    return trv_gpu_cache.get(
        cache_path,
        lambda p: DifferentiableTauPModel(p).to(device).eval(),
    )

def boundary_weight(t, win_dur, src_t_kernel, min_w=0.2, width_mult=1.5):
    dist = torch.minimum(t, win_dur - t).clamp(min=0.0)
    ramp = torch.tanh(dist / (width_mult * src_t_kernel))
    return min_w + (1.0 - min_w) * ramp

def lr_lambda(step: int) -> float:
    if step < decay_start:
        return 1.0
    if step >= n_epochs:
        return min_lr / base_lr
    progress = (step - decay_start) / float(decay_steps)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * cosine

def get_step_ramp(current_step: int, start_step: int, ramp_steps: int) -> float:
    """
    Returns 0.0 before start_step, smoothly ramps (cosine) to 1.0 over ramp_steps,
    and stays at 1.0 afterwards.
    """
    if current_step < start_step:
        return 0.0
    elif current_step >= start_step + ramp_steps:
        return 1.0
    else:
        progress = (current_step - start_step) / ramp_steps
        return float(0.5 * (1.0 - np.cos(np.pi * progress)))

def to_gpu_sample(sample):
    out_d = {}
    for k, v in sample.items():
        if k == "sub":
            out_d[k] = {
                sk: sv.to(device) if torch.is_tensor(sv) else sv
                for sk, sv in v.items()
            }
        elif torch.is_tensor(v):
            out_d[k] = v.to(device)
        else:
            out_d[k] = v
    if "sub" in out_d and "active_time_rel" in out_d["sub"]:
        out_d["x_temp_t"] = out_d["sub"]["active_time_rel"]
    return out_d


@torch.no_grad()
def run_validation(
    eval_model,
    val_loader,
    device,
    loss_base_fn,
    loss_src_fn,
    loss_assoc_fn,
    weights,
    get_gpu_trv_fn=None,   # per-domain trv loader for MultiDomainSyntheticDataset
    default_trv=None,      # fixed global trv model for AFRLDayDataset
):
    use_sanitize = True
    was_training = eval_model.training
    _state_attrs = ("trv", "ftrns1_diff", "ftrns2_diff")
    saved_attrs = {k: getattr(eval_model, k) for k in _state_attrs if hasattr(eval_model, k)}
    eval_model.eval()

    totals = {
        "val_total": 0.0,
        "val_reg_base": 0.0,
        "val_reg_query": 0.0,
        "val_assoc_P": 0.0,
        "val_assoc_S": 0.0,
        "val_null_P": 0.0,
        "val_null_S": 0.0,
        "val_src_recall_05": 0.0,
        "val_assoc_recall_05": 0.0,
    }
    n_valid_samples = 0
    n_pos_src_windows = 0
    n_pos_assoc_windows = 0

    try:
        for batch in val_loader:
            for sample_cpu in batch:
                if int(sample_cpu["tpick"].numel()) == 0:
                    continue

                sample = to_gpu_sample(sample_cpu) if device.type == "cuda" else sample_cpu
                sub = sample["sub"]
                sp = sample["scale_params"]

                # Compute/intersect finiteness BEFORE nan_to_num hides any unexpected NaN/inf
                if "tlatent_valid" in sub:
                    sub["tlatent_valid"] = sub["tlatent_valid"][:, :2].bool() & torch.isfinite(sub["tlatent"][:, :2])
                else:
                    sub["tlatent_valid"] = torch.isfinite(sub["tlatent"][:, :2])

                if use_sanitize:
                    sub["sta_to_src_val"] = torch.nan_to_num(sub["sta_to_src_val"], nan=0.0, posinf=0.0, neginf=0.0)
                    sub["tlatent"] = torch.nan_to_num(sub["tlatent"], nan=0.0, posinf=1e5, neginf=-1e5)

                eval_model.set_scale_coefficients(**sp)


                if get_gpu_trv_fn is not None and sample.get("primary_cache_path"):
                    eval_model.trv = get_gpu_trv_fn(sample["primary_cache_path"])
                elif default_trv is not None:
                    eval_model.trv = default_trv
                elif "trv" in saved_attrs:
                    eval_model.trv = saved_attrs["trv"]

                # if "trv_out_q" not in sample:
                #     if sample["locs_act_lla"].shape[0] > 0:
                #         trv_out_q = eval_model.trv(sample["locs_act_lla"], sample["x_assoc_lla"])
                #         valid_q_sta = torch.isfinite(trv_out_q) & (trv_out_q >= 0.0)
                #         sample["trv_out_q"] = torch.where(
                #             valid_q_sta, trv_out_q, torch.full_like(trv_out_q, 1e5)
                #         )
                #     else:
                #         sample["trv_out_q"] = torch.empty(
                #             (sample["x_assoc_lla"].shape[0], 0, 2),
                #             dtype=torch.float32,
                #             device=device,
                #         )

                with torch.no_grad():
                    if sample["locs_act_lla"].shape[0] > 0:
                        trv_out_q = eval_model.trv(sample["locs_act_lla"], sample["x_assoc_lla"])
                        valid_q_sta = torch.isfinite(trv_out_q) & (trv_out_q >= 0.0)
                        if "max_src_sta_dist_km" in sample:
                            dist_q_sta_km = torch.cdist(
                                sample["x_query_src_cart"].float() / 1000.0,
                                sample["locs_act_cart"].float() / 1000.0,
                                compute_mode="donot_use_mm_for_euclid_dist",
                            )
                            valid_q_sta = valid_q_sta & (
                                dist_q_sta_km.unsqueeze(-1) <= float(sample["max_src_sta_dist_km"])
                            )
                        sample["trv_out_q"] = torch.where(
                            valid_q_sta, trv_out_q, torch.full_like(trv_out_q, float("nan"))
                        )
                    else:
                        sample["trv_out_q"] = torch.empty(
                            (sample["x_assoc_lla"].shape[0], 0, 2),
                            dtype=torch.float32,
                            device=device,
                        )


                if "rbest" in sp and "mn" in sp:
                    _rb_cuda = torch.as_tensor(sp["rbest"], dtype=torch.float32, device=device)
                    _mn_cuda = torch.as_tensor(sp["mn"], dtype=torch.float32, device=device)
                    _use_sph = bool(sp.get("use_spherical", False))
                    # _earth_a = 6371e3 if _use_sph else 6378137.0
                    # _earth_e = 0.0 if _use_sph else 8.18191908426215e-2

                    _earth_a = 6371e3 if _use_sph else 6378137.0
                    _earth_e = 0.0 if _use_sph else 8.18191908426215e-2
                    _earth_a_t = torch.tensor([_earth_a], dtype=torch.float32, device=device)
                    _earth_e_t = torch.tensor([_earth_e], dtype=torch.float32, device=device)

                    def sample_ftrns1_diff(x, _rb=_rb_cuda, _mn=_mn_cuda, _a=_earth_a_t, _e=_earth_e_t):
                        return (_rb @ (lla2ecef_diff(x, e=_e, a=_a) - _mn).T).T

                    def sample_ftrns2_diff(x, _rb=_rb_cuda, _mn=_mn_cuda, _a=_earth_a_t, _e=_earth_e_t):
                        return ecef2lla_diff((_rb.T @ x.T).T + _mn, e=_e, a=_a)

                    eval_model.ftrns1_diff = sample_ftrns1_diff
                    eval_model.ftrns2_diff = sample_ftrns2_diff

                A_in_src = (
                    (sub["A_prod_src_src"], sub["A_prod_src_src_exp"])
                    if (eval_model.use_expanded and sub.get("A_prod_src_src_exp") is not None)
                    else sub["A_prod_src_src"]
                )
                A_src = (
                    (sub["A_src_src"], sub["A_src_src_exp"])
                    if (eval_model.use_expanded and sub.get("A_src_src_exp") is not None)
                    else sub["A_src_src"]
                )

                # # use_sanitize = True
                # if use_sanitize:
                #     sub["sta_to_src_val"] = torch.nan_to_num(sub["sta_to_src_val"], nan=0.0, posinf=0.0, neginf=0.0)
                #     sub["tlatent"] = torch.nan_to_num(sub["tlatent"], nan=0.0, posinf=1e5, neginf=-1e5)
                #     sample["trv_out_q"] = torch.nan_to_num(sample["trv_out_q"], nan=1e5, posinf=1e5, neginf=1e5)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=bool(use_autocast)):
                    out = eval_model(
                        Slice=sub["sta_to_src_val"],
                        Mask=sub["sta_to_src_mask"],
                        A_in_sta=sub["A_prod_sta_sta"],
                        A_in_src=A_in_src,
                        A_sta_sta=sub["A_sta_sta"],
                        A_src_src=sub["A_src_src"],
                        A_prod_src_src_edge_id=sub["A_prod_src_src_edge_id"],
                        A_src_in_sta=sub["A_src_in_sta"],
                        A_src=A_src,
                        tlatent=sub["tlatent"],
                        tlatent_valid=sub["tlatent_valid"],
                        tpick=sample["tpick"],
                        ipick=sample["ipick"],
                        phase_label=sample["phase_label"],
                        locs_use_cart=sample["locs_act_cart"],
                        x_temp_cuda_cart=sample["x_temp_cart"],
                        x_temp_cuda_t=sample["x_temp_t"],
                        x_query_cart=sample["x_query_cart"],
                        x_query_src_cart=sample["x_query_src_cart"],
                        t_query=sample["t_query"],
                        tq_sample=sample["tq_sample"],
                        trv_out_q=sample["trv_out_q"],
                        return_null=True,
                        save_state=False,
                        use_cached_graph=False,
                        run_association=True,
                    )

                if use_autocast:
                    out = tuple(
                        o.float() if torch.is_tensor(o) and o.is_floating_point() else o
                        for o in out
                    )


                if use_sanitize:
                    finite_flags = [
                        torch.isfinite(o).all().item() if torch.is_tensor(o) else True
                        for o in out
                    ]
                    if not all(finite_flags):
                        status_str = ", ".join(f"out{idx}={ok}" for idx, ok in enumerate(finite_flags))
                        print(f"[WARN val] Non-finite model output detected ({status_str}) — skipping sample")
                        continue

                lbls_fixed = sample["lbls_fixed"]
                lbls_query = sample["lbls_query"]
                pick_lbls = sample["pick_lbls"]

                N_stations_sample = max(3, int(torch.unique(sample["ipick"]).numel()))
                N_ref_picks = loss_assoc_fn.N_ref_picks.item()
                min_sta_ref = loss_assoc_fn.min_sta_ref.item()
                assoc_loss_scale = torch.clamp(
                    1.0 + 0.5 * torch.log(torch.tensor(max(1.0, N_stations_sample / min_sta_ref), device=device)),
                    min=1.0,
                    max=3.0,
                )

                # t_pad = 0.75 * sp["src_t_kernel"]
                win_dur = sp["time_shift_range"]

                w_fixed = boundary_weight(sample["x_temp_t"], win_dur, sp["src_t_kernel"])
                w_query = boundary_weight(sample["t_query"], win_dur, sp["src_t_kernel"])
                # w_assoc = boundary_weight(sample["tq_sample"], win_dur, sp["src_t_kernel"]).unsqueeze(1)

                w_assoc = (
                    boundary_weight(sample["tq_sample"], win_dur, sp["src_t_kernel"])
                    .unsqueeze(1)
                    .expand_as(pick_lbls[:, :, 0])
                )

                src_norm = loss_src_fn.running_target_mass.clamp_min(loss_src_fn.min_mass)
                l_base = (
                    weights[0]
                    * loss_base_fn(
                        out[0],
                        lbls_fixed,
                        update_ema=False,
                        apply_normalize=False,
                        sample_weight=w_fixed.unsqueeze(-1),
                    )
                    / src_norm
                )

                # l_base = weights[0] * loss_base_fn(out[0], lbls_fixed, update_ema=False, sample_weight=w_fixed.unsqueeze(-1))
                l_query = weights[1] * loss_src_fn(out[1], lbls_query, update_ema=False, sample_weight=w_query.unsqueeze(-1))
                l_ap = (assoc_loss_scale / N_ref_picks) * weights[2] * loss_assoc_fn(
                    out[2][:, :, 0], pick_lbls[:, :, 0], update_ema=False, sample_weight=w_assoc, ema_group="P"
                )
                l_as = (assoc_loss_scale / N_ref_picks) * weights[3] * loss_assoc_fn(
                    out[3][:, :, 0], pick_lbls[:, :, 1], update_ema=False, sample_weight=w_assoc, ema_group="S"
                )
                l_np = 0.5 * (assoc_loss_scale / N_ref_picks) * weights[2] * loss_assoc_fn(
                    out[4][:, :, 0], 1.0 - pick_lbls[:, :, 0], update_ema=False, apply_peak_weight=False, sample_weight=w_assoc, ema_group="P"
                )
                l_ns = 0.5 * (assoc_loss_scale / N_ref_picks) * weights[3] * loss_assoc_fn(
                    out[5][:, :, 0], 1.0 - pick_lbls[:, :, 1], update_ema=False, apply_peak_weight=False, sample_weight=w_assoc, ema_group="S"
                )


                l_tot = l_base + l_query + l_ap + l_as + l_np + l_ns

                totals["val_total"] += float(l_tot.item())
                totals["val_reg_base"] += float(l_base.item())
                totals["val_reg_query"] += float(l_query.item())
                totals["val_assoc_P"] += float(l_ap.item())
                totals["val_assoc_S"] += float(l_as.item())
                totals["val_null_P"] += float(l_np.item())
                totals["val_null_S"] += float(l_ns.item())
                n_valid_samples += 1

                # pos_src = (lbls_query[:, 0] > 0.7) & valid_query
                pos_src = (lbls_query[:, 0] > 0.7)
                if pos_src.any():
                    totals["val_src_recall_05"] += float((out[1][pos_src, 0] > 0.5).float().mean().item())
                    n_pos_src_windows += 1

                pos_asc = (pick_lbls[:, :, 0] > 0.7) | (pick_lbls[:, :, 1] > 0.7)
                if pos_asc.any():
                    pred_asc = torch.maximum(out[2][:, :, 0], out[3][:, :, 0])
                    totals["val_assoc_recall_05"] += float((pred_asc[pos_asc] > 0.5).float().mean().item())
                    n_pos_assoc_windows += 1
    finally:
        for k in _state_attrs:
            if k in saved_attrs:
                setattr(eval_model, k, saved_attrs[k])
            elif hasattr(eval_model, k):
                delattr(eval_model, k)
        if was_training:
            eval_model.train()

    denom = max(n_valid_samples, 1)
    for k in ("val_total", "val_reg_base", "val_reg_query", "val_assoc_P", "val_assoc_S", "val_null_P", "val_null_S"):
        totals[k] /= denom
    totals["val_src_recall_05"] /= max(n_pos_src_windows, 1)
    totals["val_assoc_recall_05"] /= max(n_pos_assoc_windows, 1)
    return totals


@torch.no_grad()
def save_training_diagnostics(
    sample,
    out,
    step_idx,
    cnt_plot,
    out_dir,
    trv_fn,
    ftrns1_fn,
    ftrns2_fn,
    device,
    use_phase_types=True,
    make_scatter_plot=True,
):
    sp = sample["scale_params"]
    src_t_kernel = sp["src_t_kernel"]
    src_x_kernel = sp["src_x_kernel"]

    x_q_lla = sample["x_query_lla"].detach().cpu().numpy()       # [N_q, 3]
    t_q = sample["t_query"].detach().cpu().numpy()               # [N_q]
    X_q = np.column_stack([x_q_lla, t_q])                        # [N_q, 4]
    lbls_q = sample["lbls_query"][:, 0].detach().cpu().numpy()   # [N_q]
    pred_q = out[1][:, 0].detach().cpu().numpy()                 # [N_q]

    locs_lla = sample["locs_act_lla"].detach().cpu().numpy()     # [N_sta, 3]
    lp_sta = sample["ipick"].detach().cpu().numpy().astype(np.int64)
    lp_t = sample["tpick"].detach().cpu().numpy()
    lp_ph = sample["phase_label"].reshape(-1).detach().cpu().numpy()
    lp_srcs = sample["lp_srcs"].detach().cpu().numpy()           # [N_ev, 4]
    pick_lbls = sample["pick_lbls"].detach().cpu().numpy()       # [N_assoc_q, N_picks, 2]
    pred_p = out[2][:, :, 0].detach().cpu().numpy()
    pred_s = out[3][:, :, 0].detach().cpu().numpy()

    # 1. Lat/Lon vs Time Query Nucleation Comparison
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(10, 8))
    for j in range(2):
        i1 = np.where(lbls_q > 0.1)[0]
        i2 = np.where(pred_q > 0.1)[0]
        i1 = i1[np.argsort(lbls_q[i1])]
        i2 = i2[np.argsort(pred_q[i2])]
        ax[2 * j].scatter(X_q[i1, 3], X_q[i1, j], c=lbls_q[i1], vmin=0.0, vmax=1.0, s=12)
        ax[2 * j + 1].scatter(X_q[i2, 3], X_q[i2, j], c=pred_q[i2], vmin=0.0, vmax=1.0, s=12)
        ax[2 * j].set_xlim(X_q[:, 3].min(), X_q[:, 3].max())
        ax[2 * j + 1].set_xlim(X_q[:, 3].min(), X_q[:, 3].max())
        ax[2 * j].set_ylim(X_q[:, j].min(), X_q[:, j].max())
        ax[2 * j + 1].set_ylim(X_q[:, j].min(), X_q[:, j].max())
        ax[2 * j].set_ylabel("Lat" if j == 0 else "Lon")
        ax[2 * j + 1].set_ylabel("Pred Lat" if j == 0 else "Pred Lon")
    ax[-1].set_xlabel("Relative Origin Time (s)")
    fig.tight_layout()
    fig.savefig(f"{out_dir}Plots/example_sources_{cnt_plot}_step_{step_idx}.png", dpi=150)
    plt.close(fig)

    # 2. Source Amplitude Envelope in Time
    fig, ax = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(10, 5))
    ax[0].scatter(X_q[:, 3], lbls_q, c=X_q[:, 0], s=8)
    ax[1].scatter(X_q[:, 3], pred_q, c=X_q[:, 0], s=8)
    ax[0].set_ylabel("Target")
    ax[1].set_ylabel("Pred")
    ax[1].set_xlabel("Relative Origin Time (s)")
    fig.tight_layout()
    fig.savefig(f"{out_dir}Plots/example_sources_in_time_{cnt_plot}_step_{step_idx}.png", dpi=150)
    plt.close(fig)

    # 3. Spatial Station Association Map (Best-scoring query hypocenter)
    if pick_lbls.shape[1] > 0 and len(locs_lla) > 0:
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        iarg = int(np.argmax((pick_lbls[:, :, 0] + pick_lbls[:, :, 1]).sum(axis=1)))
        min_thresh_val = 0.15
        aspect_val = 1.0 / max(float(np.cos(np.deg2rad(locs_lla[:, 0].mean()))), 0.15)

        src_plot = ftrns2_fn(sample["x_query_src_cart"][iarg : iarg + 1].detach().cpu().numpy())

        for row_idx, (arr_p, arr_s) in enumerate([(pick_lbls[iarg, :, 0], pick_lbls[iarg, :, 1]), (pred_p[iarg], pred_s[iarg])]):
            ifindp = np.where(arr_p > min_thresh_val)[0]
            ifinds = np.where(arr_s > min_thresh_val)[0]
            for col_idx, (inds, vals) in enumerate([(ifindp, arr_p), (ifinds, arr_s)]):
                ax[row_idx, col_idx].scatter(locs_lla[:, 1], locs_lla[:, 0], c="lightgrey", marker="^", s=18)
                if len(inds) > 0:
                    ax[row_idx, col_idx].scatter(
                        locs_lla[lp_sta[inds], 1],
                        locs_lla[lp_sta[inds], 0],
                        c=vals[inds],
                        vmin=0.0,
                        vmax=1.0,
                        marker="^",
                        s=35,
                    )
                ax[row_idx, col_idx].scatter(src_plot[:, 1], src_plot[:, 0], c="m", marker="*", s=90)
                ax[row_idx, col_idx].set_aspect(aspect_val)
        ax[0, 0].set_title("Target P")
        ax[0, 1].set_title("Target S")
        ax[1, 0].set_title("Pred P")
        ax[1, 1].set_title("Pred S")
        fig.tight_layout()
        fig.savefig(f"{out_dir}Plots/example_stations_{cnt_plot}_step_{step_idx}.png", dpi=150)
        plt.close(fig)

    # 4. Moveout Record Section + LocalMarching Detections
    if make_scatter_plot and len(locs_lla) > 0:
        fig, ax = plt.subplots(1, figsize=(12, 8))
        mp = LocalMarching(device=device)
        thresh_detect = 0.35
        tc_win = src_t_kernel * 1.5
        sp_win = src_x_kernel * 1.5

        iarg_sort = np.arange(len(locs_lla))
        if len(lp_srcs) > 0:
            trv_gt = (
                trv_fn(
                    torch.as_tensor(locs_lla, dtype=torch.float32, device=device),
                    torch.as_tensor(lp_srcs[:, :3], dtype=torch.float32, device=device),
                )
                .detach()
                .cpu()
                .numpy()
                + lp_srcs[:, 3].reshape(-1, 1, 1)
            )
            # iarg_sort = np.argsort(trv_gt[0, :, 0])
            # ax.plot(trv_gt[:, iarg_sort, 0].T, np.arange(len(locs_lla)), c="black", zorder=1e8)
            # ax.plot(trv_gt[:, iarg_sort, 1].T, np.arange(len(locs_lla)), c="black", zorder=1e8)

            trv_gt_plot = np.where(np.isfinite(trv_gt) & (trv_gt < 1e4), trv_gt, np.nan)
            iarg_sort = np.argsort(np.nan_to_num(trv_gt_plot[0, :, 0], nan=1e9))
            ax.plot(trv_gt_plot[:, iarg_sort, 0].T, np.arange(len(locs_lla)), c="black", zorder=1e8)
            ax.plot(trv_gt_plot[:, iarg_sort, 1].T, np.arange(len(locs_lla)), c="black", zorder=1e8)


        perm_vec = np.full(len(locs_lla), -1, dtype=np.int64)
        perm_vec[iarg_sort] = np.arange(len(iarg_sort))

        if len(lp_t) > 0:
            if use_phase_types:
                ip1, ip2 = np.where(lp_ph == 0)[0], np.where(lp_ph == 1)[0]
                ax.scatter(lp_t[ip1], perm_vec[lp_sta[ip1]], c="C0", s=14, alpha=0.6)
                ax.scatter(lp_t[ip2], perm_vec[lp_sta[ip2]], c="C1", s=14, alpha=0.6)
            else:
                ax.scatter(lp_t, perm_vec[lp_sta], c="grey", s=14, alpha=0.5)

            if pick_lbls.shape[0] > 0:
                ip11 = np.where(pick_lbls[:, :, 0].max(axis=0) >= 0.5)[0]
                ip21 = np.where(pick_lbls[:, :, 1].max(axis=0) >= 0.5)[0]
                ax.scatter(lp_t[ip11], perm_vec[lp_sta[ip11]], c="b", s=24)
                ax.scatter(lp_t[ip21], perm_vec[lp_sta[ip21]], c="r", s=24)

        if float(pred_q.max()) >= thresh_detect:
            ifind = np.where(pred_q >= thresh_detect)[0]
            sub_srcs = np.column_stack([X_q[ifind, :4], pred_q[ifind]])
            srcs_refined = mp(
                sub_srcs,
                ftrns1_fn,
                tc_win=tc_win,
                sp_win=sp_win,
                scale_depth=1.0,
                n_steps_max=1,
                use_directed=True,
            )
            if len(srcs_refined) > 0:
                trv_pred = (
                    trv_fn(
                        torch.as_tensor(locs_lla, dtype=torch.float32, device=device),
                        torch.as_tensor(srcs_refined[:, :3], dtype=torch.float32, device=device),
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    + srcs_refined[:, 3].reshape(-1, 1, 1)
                )
                ax.plot(trv_pred[:, iarg_sort, 0].T, np.arange(len(locs_lla)), c="b", zorder=1e9)
                ax.plot(trv_pred[:, iarg_sort, 1].T, np.arange(len(locs_lla)), c="r", zorder=1e9)

        ax.set_xlabel("Relative Time (s)")
        ax.set_ylabel("Sorted Station Index")
        fig.tight_layout()
        fig.savefig(f"{out_dir}Plots/example_source_detections_{cnt_plot}_step_{step_idx}.png", dpi=150)
        plt.close(fig)

    plt.close("all")
    print(f"Saved figures {cnt_plot} at step {step_idx}")
    return cnt_plot + 1




if __name__ == '__main__':


    # -------------------------------------------------------------------------
    # 1. Config & Devices
    # -------------------------------------------------------------------------
    BASE_DIR = pathlib.Path().absolute()
    GRIDS_DIR = BASE_DIR / "Grids"
    DAYS_DIR = BASE_DIR / "AFRL_Days"

    # DOMAINS_DIR = pathlib.Path("/scratch/users/imcbrear/Sparse/Domains")

    DOMAINS_DIR = pathlib.Path("/scratch/users/imcbrear/Sparse/Domains")
    VELOCITY_MODELS_DIR = BASE_DIR / "VelocityModels"   # adjust if absolute path differs

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name_of_project = config["name_of_project"]
    use_spherical = bool(config.get("use_spherical", False))
    use_phase_types = config.get("use_phase_types", True)
    k_spc_edges = int(config.get("k_spc_edges", 12))
    k_sta_edges = int(config.get("k_sta_edges", 10))
    use_autocast = bool(config.get('use_autocast', False))
    use_autocast = bool(use_autocast) and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_autocast else torch.float32
    assert(use_autocast == False)

    # -------------------------------------------------------------------------
    # 2. Travel-Time Models (GPU for model/eval + CPU for DataLoader workers)
    # -------------------------------------------------------------------------
    FORCE_REBUILD = False
    primary_cache = build_gpu_ready_taup_cache(
        cache_path="taup_primary_95deg.npz",
        model_name="ak135",
        phases=("P", "S"),
        max_deg=85.0,
        max_depth_km=700.0,
        force_rebuild=FORCE_REBUILD,
    )

    # GPU travel-time model (for GCN_Detection_Network_extended & GPU hard-negative feedback)
    base_model, trv, trv_pairwise, trv_pairwise1, _ = build_associator_trv_models(
        model_type="taup",
        primary_cache_path=primary_cache,
    )

    # CPU travel-time model (fork-safe inside PyTorch DataLoader workers)
    base_model_cpu = DifferentiableTauPModel(primary_cache).cpu().eval()

    # -------------------------------------------------------------------------
    # 3. Load Precomputed Static Domain State & Differentiable Transforms
    # -------------------------------------------------------------------------

    STATIC_STATE_PATH = "/oak/stanford/groups/beroza/imcbrear/Sparse/TrainingData/Global_Static/static_domain_state.pt"
    MANIFEST_PATH = "/scratch/users/imcbrear/Sparse/TrainingData/AFRL_Days/afrl_day_manifest.pt"

    static_state = torch.load(STATIC_STATE_PATH, map_location="cpu", weights_only=False)
    use_spherical = bool(static_state.get("use_spherical", use_spherical))
    mn = np.asarray(static_state["mn"], dtype=np.float64)
    rbest = np.asarray(static_state["rbest"], dtype=np.float64)
    rbest_cuda = torch.tensor(rbest, dtype=torch.float32, device=device)
    mn_cuda = torch.tensor(mn, dtype=torch.float32, device=device)


    # In Section 3, before `del static_state`:
    val_depth_floor_fn, _ = _resolve_depth_floor_fn(
        use_depth_floor=bool(static_state.get("use_depth_floor", False)),
        depth_floor_path=static_state.get("depth_floor_path"),
        depth_floor_buffer_m=static_state.get("depth_floor_buffer_m", 0.0),
        label="val_afrl",
    )

    # Only used if AFRL static_state has use_depth_floor=False while some domain_*.pt files have it True.
    # Fill these in to match your floor=ON domain_*.pt files (leave as None if ALL domains are floor=OFF).
    SHARED_DEPTH_FLOOR_PATH = None     # e.g. "/path/to/your/depth_floor_file"
    SHARED_DEPTH_FLOOR_BUFFER_M = 0.0  # must match state["depth_floor_buffer_m"]

    if val_depth_floor_fn is not None:
        shared_depth_floor_fn = val_depth_floor_fn
    elif SHARED_DEPTH_FLOOR_PATH is not None:
        shared_depth_floor_fn, _ = _resolve_depth_floor_fn(
            use_depth_floor=True,
            depth_floor_path=SHARED_DEPTH_FLOOR_PATH,
            depth_floor_buffer_m=SHARED_DEPTH_FLOOR_BUFFER_M,
            label="shared_depth_floor",
        )
    else:
        shared_depth_floor_fn = None

    del static_state


    if use_spherical:
        earth_radius = 6371e3
        earth_e = 0.0
        ftrns1 = lambda x: (rbest @ (lla2ecef(x, e=0.0, a=earth_radius) - mn).T).T
        ftrns2 = lambda x: ecef2lla((rbest.T @ x.T).T + mn, e=0.0, a=earth_radius)
        ftrns1_diff = lambda x: (rbest_cuda @ (lla2ecef_diff(x, e=0.0, a=earth_radius) - mn_cuda).T).T
        ftrns2_diff = lambda x: ecef2lla_diff((rbest_cuda.T @ x.T).T + mn_cuda, e=0.0, a=earth_radius)
    else:
        earth_radius = 6378137.0
        earth_e = 8.18191908426215e-2
        ftrns1 = lambda x: (rbest @ (lla2ecef(x) - mn).T).T
        ftrns2 = lambda x: ecef2lla((rbest.T @ x.T).T + mn)
        ftrns1_diff = lambda x: (rbest_cuda @ (lla2ecef_diff(x) - mn_cuda).T).T
        ftrns2_diff = lambda x: ecef2lla_diff((rbest_cuda.T @ x.T).T + mn_cuda)


    n_epochs = 25000
    n_batch = 5

    # -------------------------------------------------------------------------
    # 4. Multi-Domain Synthetic Dataset & GPU TauP Cache
    # -------------------------------------------------------------------------

    domain_specs = [
        {"static_state_path": str(p)}
        for p in sorted(DOMAINS_DIR.glob("domain_*.pt"))
    ]
    print(f"Discovered {len(domain_specs)} domain files in {DOMAINS_DIR}")


    all_paths = sorted(DOMAINS_DIR.glob("domain_*.pt"))

    # Option A: Ultra-fast (zero disk read) — filter by file size (bottom 50%)
    sizes = np.array([os.path.getsize(p) for p in all_paths])
    size_thresh = np.percentile(sizes, 80)
    kept_paths = [p for p, s in zip(all_paths, sizes) if s <= size_thresh]

    # moi
    # for p in kept_paths:
    #     st = torch.load(p, map_location="cpu", weights_only=False)
    #     if st.get("use_depth_floor", False):
    #         print(p.name, st.get("depth_floor_path"), st.get("depth_floor_buffer_m"))
    #         break

    domain_specs = [{"static_state_path": str(p)} for p in kept_paths]
    print(f"Kept {len(domain_specs)}/{len(all_paths)} domains (<= {size_thresh/1e6:.1f} MB)")

    # Bounded GPU cache for per-domain DifferentiableTauPModel instances
    trv_gpu_cache = _LazyModelCache(max_items=8, device=str(device))


    # train_dataset = MultiDomainSyntheticDataset(
    #     domain_specs=domain_specs,
    #     config=config,
    #     n_batch=n_batch,
    #     total_steps=n_epochs,
    #     subgraph_mode="static", # dynamic

    train_dataset = MultiDomainSyntheticDataset(
        domain_specs=domain_specs,
        config=config,
        n_batch=1,                        # was: n_batch
        total_steps=n_epochs * n_batch,   # was: n_epochs
        subgraph_mode="static",
        lvl_idx=0,
        n_src_query=4096 * 6,
        n_assoc_query=128 * 2,
        p_event_centered=0.75,
        global_no_phase_prob=0.5,
        non_global_no_phase_prob=0.2,
        global_s_extra_range=(0.25, 0.65),
        sta_subset_range=(0.5, 1.0),
        depth_floor_fn = shared_depth_floor_fn
    )


    loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        multiprocessing_context="spawn",
        worker_init_fn=seed_dataloader_worker,
        pin_memory=False,
        collate_fn=collate_passthrough,
    )

    # -------------------------------------------------------------------------
    # Validation Dataset & Loader (2022–2023 held-out days)
    # -------------------------------------------------------------------------
    use_validation = True
    val_interval = 250 # 100
    n_val_steps = 10 # 5  # 25 steps * n_batch=2 = 50 validation windows per check



    if use_validation:
        val_dataset = AFRLDayDataset(
            manifest_path=MANIFEST_PATH,
            static_state_path=STATIC_STATE_PATH,
            config=config,
            trv_fn=base_model_cpu,
            depth_floor_fn = val_depth_floor_fn,
            n_batch=1, # n_batch
            total_steps=n_val_steps,
            subgraph_mode="static",
            lvl_idx=0,
            n_src_query=4096*6,
            n_assoc_query=128*2,
            p_event_centered=0.75,
            split="val",
            val_years=(2022, 2023),
            seed=123,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=collate_passthrough,
        )


    # -------------------------------------------------------------------------
    # 5. Model, EMA, Losses, Logger & Optimizer Initialization
    # -------------------------------------------------------------------------
    mz = GCN_Detection_Network_extended(
        ftrns1_diff,
        ftrns2_diff,
        trv=trv,
        use_expanded=True,
        use_embedding=True,
        attach_time=True,
        use_absolute_offset=True,
        use_top_k=True,
        use_checkpoint=True,
        k_spc_edges=k_spc_edges,
        use_phase_types = use_phase_types,
        device=device,
    ).to(device)

    use_model_ema = True
    model_ema = 0.999
    mz_ema = copy.deepcopy(mz).eval() if use_model_ema else None

    base_lr = 1e-3
    min_lr = 1e-4  # 10% of base_lr (or 5e-5 for 5%)
    decay_start = int(0.8 * n_epochs)
    decay_steps = max(1, n_epochs - decay_start)

    optimizer = optim.Adam(mz.parameters(), lr=base_lr)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    DiceLoss = GaussianDiceLoss() ## Can change the bg_weight


    loss_charbonnier_base = EMAMassCharbonnierLoss(
        peak_boost=3.0,
        momentum=0.001,
        foreground_weight=1.0,
        background_weight=1.5,      # matched to source
        foreground_threshold=0.01,
        empty_batch_weight=1.0,     # matched to source (was 0.25)
        normalize_by_ema=True,
        ema_include_empty=False,
        loss_name='base',
        device=device
    ).to(device)

    loss_charbonnier_source = EMAMassCharbonnierLoss(
        peak_boost=10.0,
        momentum=0.001,
        foreground_weight=1.0,
        background_weight=1.5, # 5.0
        foreground_threshold=0.01,
        empty_batch_weight=1.0,
        normalize_by_ema=True,
        ema_include_empty=False,
        loss_name = 'source',
        device = device
    ).to(device)

    loss_charbonnier_assoc = EMAMassCharbonnierLoss(
        peak_boost=5.0,
        momentum=0.001,
        foreground_weight=1.0,
        background_weight=5.0, # 5.0
        foreground_threshold=0.01,
        empty_batch_weight=1.0,
        normalize_by_ema=True,
        ema_include_empty=False,
        loss_name = 'assoc',
        device = device
    ).to(device)

    logger = LossLogger()

    weights = [1.0, 1.0, 1.0, 1.0]
    use_regression_loss = True
    use_dice_loss = True
    use_null_loss = True
    use_negative_loss = True
    use_negative_loss_step = 2
    use_relative_loss = True
    use_rel_station_loss = True
    use_isolated_loss = True
    use_wandb_logging = False
    init_spatial_norms = True


    # Run:
    # audit_data_aggregation(DataAggregationExpandedBackup, DataAggregationExpanded)
    # benchmark_data_aggregation_vram(
    #     DataAggregationExpandedBackup,
    #     DataAggregationExpanded,
    #     n_nodes=2_500_000,   # bump to 3_284_443 to mirror your step-10000 domain
    #     e_sta=5_000_000,
    #     e_src_local=5_000_000,
    #     e_src_exp=1_000_000,
    #     chunk_size=250_000,
    # )

    # kwargs = dict(
    #     ndim_src_in=3, ndim_arv_in=20, ndim_out=2, n_latent=12, n_heads=5,
    #     use_src_pred=True, use_dual_attention=True, use_phase_types=True, device="cuda",
    # )
    # audit_source_station_attn(SourceStationAttentionBackup(**kwargs), SourceStationAttention(**kwargs))


    # Run:
    # audit_arrival_embedding(ArrivalEmbeddingBackup, ArrivalEmbedding)


    # -------------------------------------------------------------------------
    # 6. Training Loop
    # -------------------------------------------------------------------------
    n_restart = False
    # n_restart_step = int(4000*bool(n_restart)) # *int(float(n_restart))
    n_restart_step = 0 if n_restart else 0

    n_ver = 1
    save_interval = 1000
    write_training_file = f"GNN_TrainedModels/" # _{name_of_project}
    pathlib.Path(write_training_file).mkdir(parents=True, exist_ok=True)

    losses = np.zeros(n_epochs, dtype=np.float64)
    mx_trgt_1 = np.zeros(n_epochs, dtype=np.float64)
    mx_trgt_2 = np.zeros(n_epochs, dtype=np.float64)
    mx_trgt_3 = np.zeros(n_epochs, dtype=np.float64)
    mx_trgt_4 = np.zeros(n_epochs, dtype=np.float64)
    mx_pred_1 = np.zeros(n_epochs, dtype=np.float64)
    mx_pred_2 = np.zeros(n_epochs, dtype=np.float64)
    mx_pred_3 = np.zeros(n_epochs, dtype=np.float64)
    mx_pred_4 = np.zeros(n_epochs, dtype=np.float64)

    dist_norms = []
    avg_picks = []
    avg_stations = []
    log_buffer = []


    pathlib.Path(write_training_file + "Plots").mkdir(parents=True, exist_ok=True)
    cnt_plot = 0


    check_static_grid_consistency = False
    ref_x_temp_cart = None
    ref_x_temp_t = None

    mz.train()
    profile_steps = 10
    t_loop_prev = time.perf_counter()

    loader_iter = iter(loader)

    for i in range(n_restart_step, n_epochs):

        do_prof = (i > n_restart_step) and (i <= n_restart_step + profile_steps)
        t_data = t_fwd = t_aux = t_bwd = t_prep = 0.0
        # t_fwd = t_aux = t_bwd = t_prep = 0.0

        if i >= n_epochs:
            print("Finished training")
            if use_wandb_logging:
                wandb.finish()
            break

        ramp_aux = get_step_ramp(i, start_step=int(n_epochs / 10), ramp_steps=int(n_epochs / 5))
        ramp_main = get_step_ramp(i, start_step=0, ramp_steps=int(n_epochs / 10))



        if n_restart and (i == n_restart_step):
            ckpt_path = write_training_file + f"trained_gnn_model_step_{n_restart_step}_ver_{n_ver}.pt"
            npz_path = write_training_file + f"trained_gnn_model_step_{n_restart_step}_ver_{n_ver}_losses.npz"

            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

            drop_keys = {"trv.dist_grid", "trv.depth_grid", "trv.grid_tensor"}
            model_sd = {k: v for k, v in checkpoint["model_state_dict"].items() if k not in drop_keys}
            res = mz.load_state_dict(model_sd, strict=False)
            assert res.unexpected_keys == [], f"Unexpected keys in model_sd: {res.unexpected_keys}"
            assert set(res.missing_keys) <= drop_keys, f"Missing keys in model_sd: {res.missing_keys}"

            if use_model_ema and ("model_ema_state_dict" in checkpoint):
                ema_sd = {k: v for k, v in checkpoint["model_ema_state_dict"].items() if k not in drop_keys}
                res_ema = mz_ema.load_state_dict(ema_sd, strict=False)
                assert res_ema.unexpected_keys == [], f"Unexpected keys in ema_sd: {res_ema.unexpected_keys}"
                assert set(res_ema.missing_keys) <= drop_keys, f"Missing keys in ema_sd: {res_ema.missing_keys}"


            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            loss_charbonnier_base.load_state_dict(checkpoint["loss_base_state_dict"])
            loss_charbonnier_source.load_state_dict(checkpoint["loss_source_state_dict"])
            loss_charbonnier_assoc.load_state_dict(checkpoint["loss_assoc_state_dict"])
            loss_charbonnier_base.initialize_mass = False
            loss_charbonnier_source.initialize_mass = False
            loss_charbonnier_assoc.initialize_mass = False
            init_spatial_norms = False

            if "logger_state_dict" in checkpoint:
                logger.load_state_dict(checkpoint["logger_state_dict"])

            with np.load(npz_path) as zlosses:
                losses[:n_restart_step] = zlosses["losses"][:n_restart_step]
                mx_trgt_1[:n_restart_step] = zlosses["mx_trgt_1"][:n_restart_step]
                mx_trgt_2[:n_restart_step] = zlosses["mx_trgt_2"][:n_restart_step]
                mx_trgt_3[:n_restart_step] = zlosses["mx_trgt_3"][:n_restart_step]
                mx_trgt_4[:n_restart_step] = zlosses["mx_trgt_4"][:n_restart_step]
                mx_pred_1[:n_restart_step] = zlosses["mx_pred_1"][:n_restart_step]
                mx_pred_2[:n_restart_step] = zlosses["mx_pred_2"][:n_restart_step]
                mx_pred_3[:n_restart_step] = zlosses["mx_pred_3"][:n_restart_step]
                mx_pred_4[:n_restart_step] = zlosses["mx_pred_4"][:n_restart_step]

            print(f"Successfully loaded model for restart on step {n_restart_step} (ver {n_ver})\n")


        if ((i % save_interval == 0) or (i == n_epochs - 1)) and (i != n_restart_step):
            ckpt_path = write_training_file + f"trained_gnn_model_step_{i}_ver_{n_ver}.pt"
            ckpt_payload = {
                "step": i,
                "version": n_ver,
                "model_state_dict": mz.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "logger_state_dict": logger.state_dict(),
                "loss_base_state_dict": loss_charbonnier_base.state_dict(),
                "loss_source_state_dict": loss_charbonnier_source.state_dict(),
                "loss_assoc_state_dict": loss_charbonnier_assoc.state_dict(),
            }
            if use_model_ema:
                ckpt_payload["model_ema_state_dict"] = mz_ema.state_dict()
            torch.save(ckpt_payload, ckpt_path)

            npz_path = write_training_file + f"trained_gnn_model_step_{i}_ver_{n_ver}_losses.npz"
            np.savez_compressed(
                npz_path,
                losses=losses[: i + 1],
                mx_trgt_1=mx_trgt_1[: i + 1],
                mx_trgt_2=mx_trgt_2[: i + 1],
                mx_trgt_3=mx_trgt_3[: i + 1],
                mx_trgt_4=mx_trgt_4[: i + 1],
                mx_pred_1=mx_pred_1[: i + 1],
                mx_pred_2=mx_pred_2[: i + 1],
                mx_pred_3=mx_pred_3[: i + 1],
                mx_pred_4=mx_pred_4[: i + 1],
                config=config,
            )
            print(f"Checkpoint saved at step {i} (ver {n_ver})")

        optimizer.zero_grad()

        n_batch_valid = n_batch
        n_valid_this_step = 0

        loss_val = 0.0
        mx_trgt_val_1 = mx_trgt_val_2 = mx_trgt_val_3 = mx_trgt_val_4 = 0.0
        mx_pred_val_1 = mx_pred_val_2 = mx_pred_val_3 = mx_pred_val_4 = 0.0

        loss_dice_asc_val = 0.0
        loss_reg_src_val = 0.0
        loss_reg_asc_val = 0.0
        loss_negative_val = 0.0
        loss_relative_val = 0.0
        loss_saddle_val = 0.0
        loss_rel_sta_val = 0.0
        loss_null_asc_val = 0.0
        loss_isolated_val = 0.0

        for inc in range(n_batch):
            _td = time.perf_counter()
            sample_cpu = next(loader_iter)[0]
            t_data += time.perf_counter() - _td

            if do_prof:
                torch.cuda.synchronize()
                _t0 = time.perf_counter()

            if int(sample_cpu["tpick"].numel()) == 0:
                print("skip a sample!")
                continue

            sample = to_gpu_sample(sample_cpu) if device.type == "cuda" else sample_cpu

            sp = sample["scale_params"]
            sample_use_phase_types = bool(sample.get("use_phase_types", use_phase_types))
            # mz.set_scale_coefficients(**sp, use_phase_types=sample_use_phase_types)
            mz.set_scale_coefficients(**sp)
            sub = sample['sub']

            scale_time = sp["scale_time"]
            src_x_kernel = sp["src_x_kernel"]
            src_z_kernel = sp["src_z_kernel"]
            src_t_kernel = sp["src_t_kernel"]
            win_dur = sp["time_shift_range"]

            trv_dom = get_gpu_trv(sample["primary_cache_path"])
            mz.trv = trv_dom

            _rb_cuda = torch.as_tensor(sp["rbest"], dtype=torch.float32, device=device)
            _mn_cuda = torch.as_tensor(sp["mn"], dtype=torch.float32, device=device)
            _use_sph = bool(sp.get("use_spherical", False))
            # _earth_a = 6371e3 if _use_sph else 6378137.0
            # _earth_e = 0.0 if _use_sph else 8.18191908426215e-2

            _earth_a = 6371e3 if _use_sph else 6378137.0
            _earth_e = 0.0 if _use_sph else 8.18191908426215e-2
            _earth_a_t = torch.tensor([_earth_a], dtype=torch.float32, device=device)
            _earth_e_t = torch.tensor([_earth_e], dtype=torch.float32, device=device)

            with torch.no_grad():
                if sample["locs_act_lla"].shape[0] > 0:
                    trv_out_q = trv_dom(sample["locs_act_lla"], sample["x_assoc_lla"])
                    valid_q_sta = torch.isfinite(trv_out_q) & (trv_out_q >= 0.0)
                    dist_q_sta_km = None
                    if "max_src_sta_dist_km" in sample:
                        dist_q_sta_km = torch.cdist(
                            sample["x_query_src_cart"].float() / 1000.0,
                            sample["locs_act_cart"].float() / 1000.0,
                            compute_mode="donot_use_mm_for_euclid_dist",
                        )
                        valid_q_sta = valid_q_sta & (
                            dist_q_sta_km.unsqueeze(-1) <= float(sample["max_src_sta_dist_km"])
                        )
                    # Switch 1e5 -> float("nan") (and drop nan_to_num below) only after
                    # confirming updated_module.py masks strictly via torch.isfinite
                    sample["trv_out_q"] = torch.where(
                        valid_q_sta, trv_out_q, torch.full_like(trv_out_q, float("nan"))
                    )
                else:
                    dist_q_sta_km = None
                    sample["trv_out_q"] = torch.empty(
                        (sample["x_assoc_lla"].shape[0], 0, 2),
                        dtype=torch.float32,
                        device=device,
                    )

            def sample_ftrns1_diff(x, _rb=_rb_cuda, _mn=_mn_cuda, _a=_earth_a_t, _e=_earth_e_t):
                return (_rb @ (lla2ecef_diff(x, e=_e, a=_a) - _mn).T).T

            def sample_ftrns2_diff(x, _rb=_rb_cuda, _mn=_mn_cuda, _a=_earth_a_t, _e=_earth_e_t):
                return ecef2lla_diff((_rb.T @ x.T).T + _mn, e=_e, a=_a)

            mz.ftrns1_diff = sample_ftrns1_diff
            mz.ftrns2_diff = sample_ftrns2_diff

            if (i < (n_restart_step + 15)) and (i > n_restart_step):

                if (not sample["is_real_data"]) and (sample["locs_act_lla"].shape[0] > 0) and (inc == 0 and i < n_restart_step + 10):
                    # 1. Catch any submodule that cached global AFRL trv / ftrns*_diff at __init__
                    for m_name, mod in mz.named_modules():
                        if mod is mz:
                            continue
                        if hasattr(mod, "trv") and mod.trv is not trv_dom:
                            raise RuntimeError(f"Stale trv in submodule '{m_name}'!")
                        if hasattr(mod, "ftrns1_diff") and mod.ftrns1_diff is not sample_ftrns1_diff:
                            raise RuntimeError(f"Stale ftrns1_diff in submodule '{m_name}'!")
                        if hasattr(mod, "ftrns2_diff") and mod.ftrns2_diff is not sample_ftrns2_diff:
                            raise RuntimeError(f"Stale ftrns2_diff in submodule '{m_name}'!")

                    # 2. Check forward + inverse coords match CPU domain arrays
                    #    (a stale global AFRL rbest/mn will be off by hundreds to thousands of km)
                    with torch.no_grad():
                        c_gpu = mz.ftrns1_diff(sample["locs_act_lla"])
                        lla_rt = mz.ftrns2_diff(c_gpu)
                        err_cart_m = (c_gpu - sample["locs_act_cart"]).abs().max().item()
                        err_lat = (lla_rt[:, 0] - sample["locs_act_lla"][:, 0]).abs().max().item()
                        err_lon = (((lla_rt[:, 1] - sample["locs_act_lla"][:, 1] + 180.0) % 360.0) - 180.0).abs().max().item()
                        err_z_m = (lla_rt[:, 2] - sample["locs_act_lla"][:, 2]).abs().max().item()

                        # 3. Check trv_dom matches a fresh CPU TauP model on this domain's cache
                        trv_ref_cpu = DifferentiableTauPModel(sample["primary_cache_path"]).cpu().eval()
                        tt_cpu = trv_ref_cpu(sample["locs_act_lla"][:4].cpu(), sample["x_assoc_lla"][:4].cpu())
                        tt_gpu = trv_dom(sample["locs_act_lla"][:4], sample["x_assoc_lla"][:4]).cpu()
                        both_fin = torch.isfinite(tt_cpu) & torch.isfinite(tt_gpu)
                        tt_err = (tt_cpu[both_fin] - tt_gpu[both_fin]).abs().max().item() if both_fin.any() else 0.0

                        print(
                            f"[DOM CHECK step={i} {sample['domain_name']}] use_sph={_use_sph} "
                            f"use_ph={sample_use_phase_types} | cart_err={err_cart_m:.2f}m | "
                            f"rt=({err_lat:.2e}deg, {err_lon:.2e}deg, {err_z_m:.2f}m) | "
                            f"tt_err={tt_err:.2e}s | trv_dev={next(trv_dom.buffers()).device}"
                        )



            # Inside your batch loop, right after `sample = to_gpu_sample(sample_cpu)`:
            if check_static_grid_consistency:
                if ref_x_temp_cart is None:
                    ref_x_temp_cart = sample["x_temp_cart"].clone()
                    ref_x_temp_t = sample["x_temp_t"].clone()
                else:
                    if (
                        sample["x_temp_cart"].shape != ref_x_temp_cart.shape
                        or sample["x_temp_t"].shape != ref_x_temp_t.shape
                        or not torch.allclose(sample["x_temp_cart"], ref_x_temp_cart, atol=1e-3, rtol=1e-5)
                        or not torch.allclose(sample["x_temp_t"], ref_x_temp_t, atol=1e-4, rtol=1e-5)
                    ):
                        diff_t = (sample["x_temp_t"] - ref_x_temp_t).abs().max().item() if sample["x_temp_t"].shape == ref_x_temp_t.shape else -1.0
                        raise RuntimeError(
                            f"Grid mismatch at step={i}, inc={inc}: max |dx_temp_t|={diff_t:.3e}, "
                            f"x_temp_t=[{float(sample['x_temp_t'].min()):.3e}, {float(sample['x_temp_t'].max()):.3e}]"
                        )


            # Random focus masking on real data (25% chance) using warped 3D space
            rand_mask_ratio = 0.15
            num_fixed = sample["x_temp_cart"].shape[0]
            num_query = sample["x_query_cart"].shape[0]
            num_assoc_q = sample["x_query_src_cart"].shape[0]

            # assert(sample["is_real_data"] == False)
            if sample["is_real_data"] and (np.random.rand() < rand_mask_ratio) and len(sample["lp_srcs"]) > 0:
                weight_assoc = 0.75
                # s_warped_gt = mz._warp_cart(ftrns1_diff(sample["lp_srcs"][:, 0:3]))
                s_warped_gt = mz._warp_cart(mz.ftrns1_diff(sample["lp_srcs"][:, 0:3]))
                s_t_gt = sample["lp_srcs"][:, 3]

                def _focus_idx(pts_cart, pts_t):
                    pts_w = mz._warp_cart(pts_cart)
                    in_sp = (
                        torch.cdist(
                            pts_w,
                            s_warped_gt,
                            compute_mode="donot_use_mm_for_euclid_dist",
                        ) / src_x_kernel
                    ) < 5.0
                    in_t = (torch.abs(pts_t.unsqueeze(1) - s_t_gt.unsqueeze(0)) / src_t_kernel) < 5.0
                    return torch.where((in_sp & in_t).any(dim=1))[0]

                mask_lbls = _focus_idx(sample["x_temp_cart"], sample["x_temp_t"])
                mask_lbls_query = _focus_idx(sample["x_query_cart"], sample["t_query"])
                mask_lbls_assoc_query = _focus_idx(sample["x_query_src_cart"], sample["tq_sample"])


                # Fallback to full window if focus crop has too few association queries
                if len(mask_lbls_assoc_query) < 4:
                    weight_assoc = 1.0
                    mask_lbls = torch.arange(num_fixed, device=device)
                    mask_lbls_query = torch.arange(num_query, device=device)
                    mask_lbls_assoc_query = torch.arange(num_assoc_q, device=device)


            else:
                weight_assoc = 1.0
                mask_lbls = torch.arange(num_fixed, device=device)
                mask_lbls_query = torch.arange(num_query, device=device)
                mask_lbls_assoc_query = torch.arange(num_assoc_q, device=device)

            save_state = bool(use_negative_loss and (i % use_negative_loss_step == 0) and (ramp_aux > 0.0))


            w_fixed_t = boundary_weight(sample["x_temp_t"], win_dur, src_t_kernel)
            w_query_t = boundary_weight(sample["t_query"], win_dur, src_t_kernel)
            w_assoc_t = boundary_weight(sample["tq_sample"], win_dur, src_t_kernel)


            A_in_src = (
                (sub["A_prod_src_src"], sub["A_prod_src_src_exp"])
                if (mz.use_expanded and sub.get("A_prod_src_src_exp") is not None)
                else sub["A_prod_src_src"]
            )
            A_src = (
                (sub["A_src_src"], sub["A_src_src_exp"])
                if (mz.use_expanded and sub.get("A_src_src_exp") is not None)
                else sub["A_src_src"]
            )


            # Capture/intersect validity BEFORE nan_to_num turns NaN into 0.0
            if "tlatent_valid" in sub:
                sub["tlatent_valid"] = sub["tlatent_valid"][:, :2].bool() & torch.isfinite(sub["tlatent"][:, :2])
            else:
                sub["tlatent_valid"] = torch.isfinite(sub["tlatent"][:, :2])

            use_sanitize = True
            if use_sanitize:
                sub["sta_to_src_val"] = torch.nan_to_num(sub["sta_to_src_val"], nan=0.0, posinf=0.0, neginf=0.0)
                sub["tlatent"] = torch.nan_to_num(sub["tlatent"], nan=0.0, posinf=1e5, neginf=-1e5)


            if do_prof:
                torch.cuda.synchronize()
                t_prep += time.perf_counter() - _t0
                _t0 = time.perf_counter()

            # ==================== FORWARD PASS ====================
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=bool(use_autocast)):
                out = mz(
                    Slice=sub["sta_to_src_val"],
                    Mask=sub["sta_to_src_mask"],
                    A_in_sta=sub["A_prod_sta_sta"],
                    A_in_src=A_in_src,
                    A_sta_sta=sub["A_sta_sta"],
                    A_src_src=sub["A_src_src"],
                    A_prod_src_src_edge_id=sub["A_prod_src_src_edge_id"],
                    A_src_in_sta=sub["A_src_in_sta"],
                    A_src=A_src,
                    tlatent=sub["tlatent"],
                    tlatent_valid=sub["tlatent_valid"],
                    tpick=sample["tpick"],
                    ipick=sample["ipick"],
                    phase_label=sample["phase_label"],
                    locs_use_cart=sample["locs_act_cart"],
                    x_temp_cuda_cart=sample["x_temp_cart"],
                    x_temp_cuda_t=sample["x_temp_t"],
                    x_query_cart=sample["x_query_cart"],
                    x_query_src_cart=sample["x_query_src_cart"],
                    t_query=sample["t_query"],
                    tq_sample=sample["tq_sample"],
                    trv_out_q=sample["trv_out_q"],
                    return_null=True,
                    save_state=save_state,
                    use_cached_graph=False,
                    run_association=True,
                )

            if use_autocast:
                out = tuple(
                    o.float() if torch.is_tensor(o) and o.is_floating_point() else o
                    for o in out
                )

            if do_prof:
                torch.cuda.synchronize()
                t_fwd += time.perf_counter() - _t0
                _t0 = time.perf_counter()  # starts timing loss + Section 5 (t_aux)


            if i < n_restart_step + 5:
                print(
                    f"[step {i}] stage=1 | "
                    f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                    f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                    f"res={torch.cuda.memory_reserved()/1e9:.2f}GB"
                )


            step = i
            if float(out[0].max()) > 10.0 or float(out[1].max()) > 10.0:
                print(
                    f"[SPIKE step={step}] out0_max={float(out[0].max()):.3e} out1_max={float(out[1].max()):.3e} | "
                    f"val_max={float(sub['sta_to_src_val'].abs().max()):.3e} | "
                    f"tlat_max={float(sub['tlatent'].abs().max()):.3e} | "
                    f"xtemp_t_max={float(sample['x_temp_t'].abs().max()):.3e} | "
                    f"sea_max={float(sub['src_edge_attr'].abs().max()) if 'src_edge_attr' in sub else 0.0:.3e} | "
                    f"xq_max={float(sample['x_query_cart'].abs().max()):.3e} | "
                    f"tq_max={float(sample['t_query'].abs().max()):.3e}"
                )

            if float(out[0].max()) > 10.0 or float(out[1].max()) > 10.0:
                val = sub["sta_to_src_val"]
                col_max = val.abs().max(dim=0).values
                bad_cols = [(col_idx, float(v)) for col_idx, v in enumerate(col_max) if float(v) > 50.0]
                print(
                    f"[SPIKE step={step}] out0={float(out[0].max()):.3e} out1={float(out[1].max()):.3e} | "
                    f"bad_val_cols={bad_cols} | tlat_max={float(sub['tlatent'].abs().max()):.3e}"
                )


            if use_sanitize:
                finite_flags = [
                    torch.isfinite(o).all().item() if torch.is_tensor(o) else True
                    for o in out
                ]
                if not all(finite_flags):
                    status_str = ", ".join(f"out{idx}={ok}" for idx, ok in enumerate(finite_flags))
                    print(f"[WARN step {i}] Non-finite model output detected ({status_str}) — skipping sample")
                    continue
            n_valid_this_step += 1


            pick_lbls = sample["pick_lbls"]        # [N_assoc_q, N_picks, 2]
            lbls_fixed = sample["lbls_fixed"]      # [N_fixed, 1]
            lbls_query = sample["lbls_query"]      # [N_query, 1]

            # ==================== 1. REGRESSION / AMPLITUDE LOSSES ====================
            N_stations_sample = max(3, int(torch.unique(sample["ipick"]).numel()))
            N_ref_picks = loss_charbonnier_assoc.N_ref_picks.item()
            min_sta_ref = loss_charbonnier_assoc.min_sta_ref.item()

            raw_scale = 1.0 + 0.5 * torch.log(
                torch.tensor(max(1.0, N_stations_sample / min_sta_ref), device=device)
            )
            assoc_loss_scale = torch.clamp(raw_scale, min=1.0, max=3.0)


            # loss_reg_base = (
            #     weights[0] * loss_charbonnier_base(
            #         out[0][mask_lbls],
            #         lbls_fixed[mask_lbls],
            #         update_ema=True,
            #         sample_weight=w_fixed_t[mask_lbls].unsqueeze(-1),
            #     )
            #     if len(mask_lbls) > 0
            #     else torch.tensor(0.0, device=device)
            # )

            src_norm = loss_charbonnier_source.running_target_mass.clamp_min(
                loss_charbonnier_source.min_mass
            )
            loss_reg_base = (
                weights[0]
                * loss_charbonnier_base(
                    out[0][mask_lbls],
                    lbls_fixed[mask_lbls],
                    update_ema=True,
                    apply_normalize=False,
                    sample_weight=w_fixed_t[mask_lbls].unsqueeze(-1),
                )
                / src_norm
                if len(mask_lbls) > 0
                else torch.tensor(0.0, device=device)
            )

            loss_reg_query = (
                weights[1] * loss_charbonnier_source(
                    out[1][mask_lbls_query],
                    lbls_query[mask_lbls_query],
                    update_ema=True,
                    sample_weight=w_query_t[mask_lbls_query].unsqueeze(-1),
                )
                if len(mask_lbls_query) > 0
                else torch.tensor(0.0, device=device)
            )


            if len(mask_lbls_assoc_query) > 0:
                pick_sta_cart = sample["locs_act_cart"][sample["ipick"].long()]
                # dist_qs = torch.norm(
                #     sample["x_query_src_cart"][mask_lbls_assoc_query].unsqueeze(1) - pick_sta_cart.unsqueeze(0),
                #     dim=-1,
                # ) / 1000.0

                if dist_q_sta_km is not None:
                    dist_qs = dist_q_sta_km[mask_lbls_assoc_query][:, sample["ipick"].long()]
                else:
                    dist_qs = torch.cdist(
                        sample["x_query_src_cart"][mask_lbls_assoc_query].float() / 1000.0,
                        pick_sta_cart.float() / 1000.0,
                        compute_mode="donot_use_mm_for_euclid_dist",
                    )

                true_assoc_mask = (
                    (pick_lbls[mask_lbls_assoc_query, :, 0] > 0.01)
                    | (pick_lbls[mask_lbls_assoc_query, :, 1] > 0.01)
                )


                # src_x_kernel_km = float(sp["src_x_kernel"]) / 1000.0
                # min_r_km = max(1.0, 2.0 * src_x_kernel_km)

                src_x_kernel_km = float(sp["src_x_kernel"]) / 1000.0
                min_r_km = max(1.0, 2.0 * src_x_kernel_km)

                if dist_q_sta_km is not None and dist_q_sta_km.shape[1] > 0:
                    r_fallback = dist_q_sta_km[mask_lbls_assoc_query].median(dim=1).values
                elif sample["locs_act_cart"].shape[0] > 0:
                    r_fallback = torch.cdist(
                        sample["x_query_src_cart"][mask_lbls_assoc_query].float() / 1000.0,
                        sample["locs_act_cart"].float() / 1000.0,
                        compute_mode="donot_use_mm_for_euclid_dist",
                    ).median(dim=1).values
                else:
                    r_fallback = torch.full((dist_qs.shape[0],), min_r_km, device=device)

                r_fallback = torch.clamp(r_fallback, min=min_r_km)

                if dist_qs.shape[1] > 0:
                    dist_masked = torch.where(true_assoc_mask, dist_qs, torch.tensor(float("inf"), device=device))
                    sorted_dists, _ = torch.sort(dist_masked, dim=1)
                    n_active = true_assoc_mask.sum(dim=1)
                    k_80_idx = torch.clamp((0.80 * (n_active.float() - 1)).long(), min=0)
                    r80_raw = sorted_dists.gather(1, k_80_idx.unsqueeze(1)).squeeze(1)
                    r80_per_query = torch.where(n_active >= 3, r80_raw, r_fallback)
                else:
                    n_active = torch.zeros(dist_qs.shape[0], dtype=torch.long, device=device)
                    r80_per_query = r_fallback

                r80_per_query = torch.clamp(r80_per_query, min=min_r_km).unsqueeze(1)


                r_ratio = torch.clamp(dist_qs / r80_per_query, min=1.0)
                log_dist_scale = (1.0 + 1.5 * torch.log(r_ratio)).clamp(max=5.0)

                target_neg_p = pick_lbls[mask_lbls_assoc_query, :, 0] <= 0.01
                target_neg_s = pick_lbls[mask_lbls_assoc_query, :, 1] <= 0.01
                weight_dist_p = torch.where(target_neg_p, log_dist_scale, torch.ones_like(log_dist_scale))
                weight_dist_s = torch.where(target_neg_s, log_dist_scale, torch.ones_like(log_dist_scale))

                w_assoc_sub = w_assoc_t[mask_lbls_assoc_query].unsqueeze(1)
                weight_dist_p = weight_dist_p * w_assoc_sub
                weight_dist_s = weight_dist_s * w_assoc_sub

                loss_reg_assoc_P = (
                    (assoc_loss_scale / N_ref_picks)
                    * weight_assoc
                    * weights[2]
                    * loss_charbonnier_assoc(
                        out[2][mask_lbls_assoc_query, :, 0],
                        pick_lbls[mask_lbls_assoc_query, :, 0],
                        update_ema=True,
                        sample_weight=weight_dist_p,
                        ema_group="P",
                    )
                )
                loss_reg_assoc_S = (
                    (assoc_loss_scale / N_ref_picks)
                    * weight_assoc
                    * weights[3]
                    * loss_charbonnier_assoc(
                        out[3][mask_lbls_assoc_query, :, 0],
                        pick_lbls[mask_lbls_assoc_query, :, 1],
                        update_ema=True,
                        sample_weight=weight_dist_s,
                        ema_group="S",
                    )
                )

                null_weight = 0.5
                pick_labels_null_p = 1.0 - pick_lbls[mask_lbls_assoc_query, :, 0]
                pick_labels_null_s = 1.0 - pick_lbls[mask_lbls_assoc_query, :, 1]
                loss_null_assoc_P = (
                    null_weight
                    * (assoc_loss_scale / N_ref_picks)
                    * weight_assoc
                    * weights[2]
                    * loss_charbonnier_assoc(
                        out[4][mask_lbls_assoc_query, :, 0],
                        pick_labels_null_p,
                        update_ema=False,
                        apply_peak_weight=False,
                        sample_weight=weight_dist_p,
                        ema_group="P",
                    )
                )
                loss_null_assoc_S = (
                    null_weight
                    * (assoc_loss_scale / N_ref_picks)
                    * weight_assoc
                    * weights[3]
                    * loss_charbonnier_assoc(
                        out[5][mask_lbls_assoc_query, :, 0],
                        pick_labels_null_s,
                        update_ema=False,
                        apply_peak_weight=False,
                        sample_weight=weight_dist_s,
                        ema_group="S",
                    )
                )
            else:
                loss_reg_assoc_P = torch.tensor(0.0, device=device)
                loss_reg_assoc_S = torch.tensor(0.0, device=device)
                loss_null_assoc_P = torch.tensor(0.0, device=device)
                loss_null_assoc_S = torch.tensor(0.0, device=device)

            loss_reg_src_val += (loss_reg_base.item() + loss_reg_query.item()) / n_batch_valid
            loss_reg_asc_val += (loss_reg_assoc_P.item() + loss_reg_assoc_S.item()) / n_batch_valid
            loss_null_asc_val += (loss_null_assoc_P.item() + loss_null_assoc_S.item()) / n_batch_valid

            if loss_charbonnier_assoc.initialize_mass or loss_charbonnier_source.initialize_mass:
                avg_picks.append(pick_lbls.shape[1])
                avg_stations.append(N_stations_sample)



            # ==================== 2. DICE / LOCALIZATION LOSSES ====================
            if use_dice_loss and len(mask_lbls_assoc_query) > 0:
                loss_dice3 = (
                    weight_assoc
                    * weights[2]
                    * DiceLoss(out[2][mask_lbls_assoc_query, :, 0], pick_lbls[mask_lbls_assoc_query, :, 0])
                )
                loss_dice4 = (
                    weight_assoc
                    * weights[3]
                    * DiceLoss(out[3][mask_lbls_assoc_query, :, 0], pick_lbls[mask_lbls_assoc_query, :, 1])
                )
                loss_dice_asc_val += (loss_dice3.item() + loss_dice4.item()) / n_batch_valid

            # ==================== 3. NEGATIVE SAMPLING LOSS (WARPED SPACE) ====================
            computed_negative_loss = False
            loss_negative = torch.tensor(0.0, device=device)
            rand_use_negative = True # (not sample["is_real_data"]) or (np.random.rand() < rand_mask_ratio)


            if save_state and rand_use_negative:
                with torch.no_grad():
                    min_up_sample = 0.05
                    queries_lla_np = sample_cpu["x_query_lla"].numpy()
                    queries_t_np = sample_cpu["t_query"].numpy()
                    lp_srcs_np = sample_cpu["lp_srcs"].numpy()

                    if len(lp_srcs_np) > 0 and len(queries_lla_np) > 0:
                        q_warped = mz._warp_cart(sample["x_query_cart"])
                        s_warped = mz._warp_cart(mz.ftrns1_diff(sample["lp_srcs"][:, 0:3]))
                        # dist_3d = torch.cdist(q_warped, s_warped)

                        dist_3d = torch.cdist(
                            q_warped,
                            s_warped,
                            compute_mode="donot_use_mm_for_euclid_dist",
                        )

                        dist_t = torch.abs(sample["t_query"].unsqueeze(1) - sample["lp_srcs"][:, 3].unsqueeze(0))
                        # is_close = (dist_3d < 2.5 * src_x_kernel) & (dist_t < 2.5 * src_t_kernel)

                        neg_buffer = 1.75  # or 2.0 to be slightly more conservative
                        is_close = (dist_3d < neg_buffer * src_x_kernel) & (dist_t < neg_buffer * src_t_kernel)
                        is_far_enough = ~is_close.any(dim=1).cpu().numpy()
                    else:
                        is_far_enough = np.ones(len(queries_lla_np), dtype=bool)

                    pred_val = out[1][:, 0].detach().cpu().numpy()
                    true_val = lbls_query[:, 0].detach().cpu().numpy()


                    # In the probability map (drop `in_interior_q`):
                    valid_neg_mask = (pred_val > min_up_sample) & (true_val < 0.01) & is_far_enough

                    prob_up_sample = np.where(valid_neg_mask, pred_val ** 2, 0.0)
                    if prob_up_sample.sum() == 0:
                        prob_up_sample = np.where(is_far_enough, 1.0, 0.0)
                    if prob_up_sample.sum() == 0:
                        prob_up_sample = np.ones_like(pred_val)
                    prob_up_sample = prob_up_sample / prob_up_sample.sum()

                    use_df = bool(sample.get("use_depth_floor", False))
                    if use_df and shared_depth_floor_fn is None:
                        raise RuntimeError(
                            f"Sample '{sample.get('domain_name')}' has use_depth_floor=True, "
                            "but shared_depth_floor_fn is None. Set SHARED_DEPTH_FLOOR_PATH and SHARED_DEPTH_FLOOR_BUFFER_M."
                        )
                    df_fn = shared_depth_floor_fn if use_df else None

                    # df_fn = shared_depth_floor_fn if sample.get("use_depth_floor", False) else None

                    x_query_sample, x_query_sample_t = sample_dense_queries(
                        x_query=queries_lla_np,
                        x_query_t=queries_t_np,
                        prob=prob_up_sample,
                        lat_range=sample["lat_range"],
                        lon_range=sample["lon_range"],
                        depth_range=sample["depth_range"],
                        src_x_kernel_m=src_x_kernel,
                        src_depth_kernel_m=src_z_kernel,
                        src_t_kernel=src_t_kernel,
                        win_dur=win_dur,
                        n_frac_focused_queries=0.3,
                        replace=False,
                        randomize=False,
                        baseline=None,
                        is_global_lon=sample["is_global_lon"],
                        depth_floor_fn=df_fn,
                        a=_earth_a,
                        e=_earth_e,
                    )

                if len(x_query_sample) > 0:
                    x_neg_cart = mz.ftrns1_diff(torch.as_tensor(x_query_sample, dtype=torch.float32, device=device))
                    t_neg = torch.as_tensor(x_query_sample_t, dtype=torch.float32, device=device)

                    src_warped_gt_np = (
                        mz._warp_cart(mz.ftrns1_diff(sample["lp_srcs"][:, 0:3])).detach().cpu().numpy()
                        if len(lp_srcs_np) > 0
                        else np.empty((0, 3), dtype=np.float32)
                    )
                    lbls_neg_np = compute_source_labels_warped(
                        mz._warp_cart(x_neg_cart).detach().cpu().numpy(),
                        x_query_sample_t,
                        src_warped_gt_np,
                        lp_srcs_np[:, 3] if len(lp_srcs_np) > 0 else np.empty((0,)),
                        src_x_kernel,
                        src_t_kernel,
                    )
                    lbls_query_tensor = torch.as_tensor(lbls_neg_np, dtype=torch.float32, device=device)

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=bool(use_autocast)):
                        out_query = mz.forward_queries(x_neg_cart, t_neg, train=True)
                    if use_autocast:
                        out_query = out_query.float()


                    neg_mask_final = lbls_query_tensor[:, 0] < 0.01
                    if neg_mask_final.any():
                        w_neg = boundary_weight(t_neg[neg_mask_final], win_dur, src_t_kernel).unsqueeze(-1)
                        loss_negative = loss_charbonnier_source(
                            out_query[neg_mask_final],
                            lbls_query_tensor[neg_mask_final],
                            sample_weight=w_neg,
                            apply_peak_weight=False,
                            apply_fg_bg_balance=True,
                            apply_normalize=True,
                            update_ema=False,
                        )


                        loss_negative_val += loss_negative.item() / n_batch_valid
                        computed_negative_loss = True



            # ==================== 4. RELATIVE + SADDLE LOSS (WARPED SPACE) ====================
            loss_rel = torch.tensor(0.0, device=device)
            loss_saddle = torch.tensor(0.0, device=device)
            computed_relative_loss = False
            computed_saddle_loss = False

            if use_relative_loss and ramp_aux > 0.0:
                k_nearest_pool = 100
                stride_step = 2
                max_rel_centers = 8192


                ifind_positive = torch.where(
                    (lbls_query.reshape(-1) > 0.01) | (out[1][:, 0].detach() > 0.025)
                )[0]

                if len(ifind_positive) > max_rel_centers:
                    true_pos_mask = lbls_query.reshape(-1)[ifind_positive] > 0.01
                    true_pos_idx = ifind_positive[true_pos_mask]
                    false_pos_idx = ifind_positive[~true_pos_mask]

                    if len(true_pos_idx) > max_rel_centers:
                        perm_tp = torch.randperm(len(true_pos_idx), device=device)[:max_rel_centers]
                        ifind_positive = true_pos_idx[perm_tp]
                    else:
                        n_keep_fp = max_rel_centers - len(true_pos_idx)
                        if n_keep_fp > 0 and len(false_pos_idx) > n_keep_fp:
                            perm_fp = torch.randperm(len(false_pos_idx), device=device)[:n_keep_fp]
                            false_pos_idx = false_pos_idx[perm_fp]
                        ifind_positive = torch.cat([true_pos_idx, false_pos_idx])[:max_rel_centers]

                scale_rel_tol = 2.5 * (src_x_kernel * 2.0)

                if len(ifind_positive) > 2:
                    q_warped_all = mz._warp_cart(sample["x_query_cart"])
                    proj_coords = torch.cat(
                        (q_warped_all, scale_time * sample["t_query"].unsqueeze(1)), dim=1
                    )[ifind_positive]

                    n_center = len(ifind_positive)
                    k_actual_pool = min(k_nearest_pool, n_center - 1)
                    if k_actual_pool > 0:
                        neighbors_local = torch.empty((n_center, k_actual_pool), dtype=torch.long, device=device)
                        chunk_c = 1024
                        for c0 in range(0, n_center, chunk_c):
                            c1 = min(c0 + chunk_c, n_center)
                            # d_chunk = torch.cdist(proj_coords[c0:c1], proj_coords)

                            d_chunk = torch.cdist(
                                proj_coords[c0:c1],
                                proj_coords,
                                compute_mode="donot_use_mm_for_euclid_dist",
                            )

                            row_ids = torch.arange(c1 - c0, device=device)
                            col_ids = torch.arange(c0, c1, device=device)
                            d_chunk[row_ids, col_ids] = float("inf")
                            _, neighbors_local[c0:c1] = torch.topk(
                                d_chunk, k=k_actual_pool, dim=1, largest=False
                            )

                        current_stride = stride_step if k_actual_pool >= 30 else 1
                        strided_indices = torch.arange(0, k_actual_pool, step=current_stride, device=device)

                        neighbors_diffuse = neighbors_local[:, strided_indices]
                        k_actual = neighbors_diffuse.shape[1]

                        src_local = torch.arange(n_center, device=device).repeat_interleave(k_actual)
                        dst_local = neighbors_diffuse.reshape(-1)



                        y = lbls_query[:, 0]
                        p = out[1][:, 0]

                        dist_rel = torch.norm(proj_coords[src_local] - proj_coords[dst_local], dim=1)
                        cand_src = ifind_positive[src_local]
                        cand_dst = ifind_positive[dst_local]

                        # Require distance within tol AND at least one endpoint to be a true positive
                        has_tp = torch.maximum(y[cand_src], y[cand_dst]) > 0.01
                        valid_pair = (dist_rel <= scale_rel_tol) & has_tp

                        src_idx = cand_src[valid_pair]
                        dst_idx = cand_dst[valid_pair]


                        if len(src_idx) > 0:
                            y0, y1 = y[src_idx], y[dst_idx]
                            p0, p1 = p[src_idx], p[dst_idx]
                            target_rel = y0 - y1
                            pred_rel = p0 - p1

                            # weight_rel = 0.5 + 0.5 * torch.minimum(y0.abs(), y1.abs()) + 0.5 * target_rel.abs()
                            # weight_rel = weight_rel / weight_rel.mean().clamp_min(1e-6)

                            w_rel_pair = torch.minimum(w_query_t[src_idx], w_query_t[dst_idx])
                            weight_rel = (0.5 + 0.5 * torch.minimum(y0.abs(), y1.abs()) + 0.5 * target_rel.abs()) * w_rel_pair
                            weight_rel = weight_rel / weight_rel.mean().clamp_min(1e-6)

                            peak_reference_rel = 0.5 * (y0.abs() + y1.abs())

                            loss_rel = loss_charbonnier_source(
                                pred_rel,
                                target_rel,
                                sample_weight=weight_rel,
                                apply_peak_weight=True,
                                peak_reference=peak_reference_rel,
                                apply_fg_bg_balance=False,
                                apply_normalize=True,
                                update_ema=False,
                            )
                            loss_relative_val += loss_rel.item() / n_batch_valid
                            computed_relative_loss = True

                        perm = torch.argsort(torch.rand_like(neighbors_local.float()), dim=1)
                        neighbors_shuffled = neighbors_local.gather(1, perm)
                        n_pair = k_actual_pool // 2 # k_actual // 2

                        if n_pair > 0:
                            a_local = neighbors_shuffled[:, 0 : 2 * n_pair : 2].reshape(-1)
                            b_local = neighbors_shuffled[:, 1 : 2 * n_pair : 2].reshape(-1)
                            c_local = torch.arange(n_center, device=device).repeat_interleave(n_pair)

                            a_idx = ifind_positive[a_local]
                            b_idx = ifind_positive[b_local]
                            c_idx = ifind_positive[c_local]

                            yc, ya, yb = y[c_idx], y[a_idx], y[b_idx]
                            pc, pa, pb = p[c_idx], p[a_idx], p[b_idx]

                            dir_a = proj_coords[a_local] - proj_coords[c_local]
                            dir_b = proj_coords[b_local] - proj_coords[c_local]
                            dist_ca = torch.norm(dir_a, dim=1)
                            dist_cb = torch.norm(dir_b, dim=1)

                            cos_sim = torch.sum(dir_a * dir_b, dim=1) / (dist_ca * dist_cb + 1e-6)

                            valley = (
                                (yc > 0.01)
                                & (ya > 0.1)
                                & (yb > 0.1)
                                & (yc < 0.85 * ya)
                                & (yc < 0.85 * yb)
                                & (cos_sim < 0.3)
                                & (dist_ca <= scale_rel_tol)
                                & (dist_cb <= scale_rel_tol)
                            )

                            if valley.sum() >= 4:
                                target_drop = torch.cat((ya[valley] - yc[valley], yb[valley] - yc[valley]))
                                pred_drop = torch.cat((pa[valley] - pc[valley], pb[valley] - pc[valley]))
                                peak_reference_saddle = torch.cat((ya[valley].abs(), yb[valley].abs()))



                                w_ca = torch.minimum(w_query_t[a_idx[valley]], w_query_t[c_idx[valley]])
                                w_cb = torch.minimum(w_query_t[b_idx[valley]], w_query_t[c_idx[valley]])
                                w_saddle = torch.cat((w_ca, w_cb))

                                loss_saddle = loss_charbonnier_source(
                                    pred_drop,
                                    target_drop,
                                    sample_weight=w_saddle,
                                    apply_peak_weight=True,
                                    peak_reference=peak_reference_saddle,
                                    apply_fg_bg_balance=False,
                                    apply_normalize=True,
                                    update_ema=False,
                                )

                                loss_saddle_val += loss_saddle.item() / n_batch_valid
                                computed_saddle_loss = True



            # ==================== 5. RELATIVE ASSOCIATION LOSS (ACTIVE STATIONS) ====================
            loss_relative_station = torch.tensor(0.0, device=device)
            loss_isolated_station = torch.tensor(0.0, device=device)
            computed_rel_station_loss = False
            computed_isolated_loss = False

            # 1) Right BEFORE the block (catches forward-pass / earlier-loss VRAM)
            if i < n_restart_step + 5:
                print(
                    f"[step {i}] stage=2 | "
                    f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                    f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                    f"res={torch.cuda.memory_reserved()/1e9:.2f}GB"
                )

            if use_rel_station_loss and ramp_aux > 0.0 and len(mask_lbls_assoc_query) > 0:
                N_sta = sample["locs_act_cart"].shape[0]
                tol_min = 0.025

                if N_sta > 1:
                    N_ref_picks = loss_charbonnier_assoc.N_ref_picks
                    sta_of_pick = sample["ipick"].long()

                    # Sort picks by station to build a compact CSR index
                    A_sta_sta = sub["A_sta_sta"]
                    order = torch.argsort(sta_of_pick)
                    counts = torch.bincount(sta_of_pick[order], minlength=N_sta)
                    offsets = torch.zeros(N_sta + 1, dtype=torch.long, device=device)
                    torch.cumsum(counts, dim=0, out=offsets[1:])

                    # Use the sparse A_sta_sta edge list directly (skip self-loops)
                    src_s, dst_s = A_sta_sta[0].long(), A_sta_sta[1].long()
                    non_self = src_s != dst_s
                    src_s, dst_s = src_s[non_self], dst_s[non_self]

                    # Vectorized CSR pair expansion with hard edge budget (1 sync, zero Python loops)
                    cu = counts[src_s]
                    cv = counts[dst_s]
                    valid = (cu > 0) & (cv > 0)
                    src_s, dst_s = src_s[valid], dst_s[valid]
                    cu, cv = cu[valid], cv[valid]

                    pair_sizes = cu * cv
                    E_total = int(pair_sizes.sum().item()) if pair_sizes.numel() > 0 else 0
                    max_edges = 2_000_000  # ~32 MB final knn_picks in int64

                    if E_total > 0:
                        edge_cum = torch.cumsum(pair_sizes, dim=0)
                        edge_offsets = edge_cum - pair_sizes

                        if E_total <= max_edges:
                            flat_idx = torch.arange(E_total, device=device)
                            pair_id = torch.repeat_interleave(
                                torch.arange(pair_sizes.numel(), device=device),
                                pair_sizes,
                                output_size=E_total,
                            )
                        else:
                            # Sample uniformly across all E_total valid pairs without materializing them
                            flat_idx = torch.randint(0, E_total, (max_edges,), device=device)
                            pair_id = torch.searchsorted(edge_cum, flat_idx, right=True)

                        local_idx = flat_idx - edge_offsets[pair_id]
                        cv_e = cv[pair_id]
                        src_picks = order[offsets[src_s[pair_id]] + (local_idx // cv_e)]
                        dst_picks = order[offsets[dst_s[pair_id]] + (local_idx % cv_e)]
                        knn_picks = torch.stack([src_picks, dst_picks], dim=0)
                        del edge_cum, edge_offsets, flat_idx, pair_id, local_idx, cv_e, src_picks, dst_picks
                    else:
                        knn_picks = torch.empty((2, 0), dtype=torch.long, device=device)

                    # 2) Right AFTER knn_picks is built
                    if i < n_restart_step + 5:
                        print(
                            f"[step {i}] stage=3 | E={knn_picks.shape[1]} (total={E_total}) | "
                            f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                            f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                            f"res={torch.cuda.memory_reserved()/1e9:.2f}GB"
                        )

                    if knn_picks.shape[1] > 0:
                        q_idx = mask_lbls_assoc_query.reshape(-1)
                        E = knn_picks.shape[1]
                        chunk_size = 50_000

                        # Slice by q_idx ONCE before looping
                        gt_p = pick_lbls[q_idx, :, 0]
                        gt_s = pick_lbls[q_idx, :, 1]
                        pred_p = out[2][q_idx, :, 0]
                        pred_s = out[3][q_idx, :, 0]
                        pred_lbls_p = pred_p.detach()
                        pred_lbls_s = pred_s.detach()

                        # 1. Single-pass chunk filter for both relative-assoc & isolated-FP losses
                        max_active_pairs = 500_000
                        num_chunks = max(1, (E + chunk_size - 1) // chunk_size)
                        per_chunk_cap = max(1, max_active_pairs // num_chunks)

                        p_q_list, p_e_list, p_peak_list = [], [], []
                        s_q_list, s_e_list, s_peak_list = [], [], []
                        iso_p_q_list, iso_p_e_list, iso_p_w_list = [], [], []
                        iso_p1_q_list, iso_p1_e_list, iso_p1_w_list = [], [], []
                        iso_s_q_list, iso_s_e_list, iso_s_w_list = [], [], []
                        iso_s1_q_list, iso_s1_e_list, iso_s1_w_list = [], [], []

                        def _collect_iso(pr_fp, gt_fp, s_offset, q_list, e_list, w_list):
                            mq, me = torch.where((pr_fp > 0.15) & (gt_fp < 0.05))
                            n_raw = mq.numel()
                            if n_raw == 0:
                                return
                            if n_raw > per_chunk_cap:
                                sub_idx = torch.randint(0, n_raw, (per_chunk_cap,), device=device)
                                mq, me = mq[sub_idx], me[sub_idx]
                                w_val = float(n_raw) / float(per_chunk_cap)
                            else:
                                w_val = 1.0
                            q_list.append(mq)
                            e_list.append(me + s_offset)
                            w_list.append(torch.full((mq.numel(),), w_val, dtype=torch.float32, device=device))


                        with torch.no_grad():
                            for s in range(0, E, chunk_size):
                                e = min(s + chunk_size, E)
                                k0 = knn_picks[0, s:e]
                                k1 = knn_picks[1, s:e]

                                # --- P phase ---
                                gt_p0, gt_p1 = gt_p[:, k0], gt_p[:, k1]
                                pr_p0, pr_p1 = pred_lbls_p[:, k0], pred_lbls_p[:, k1]
                                ref_p = torch.maximum(gt_p0, gt_p1)
                                # pr_p = torch.maximum(pr_p0, pr_p1)
                                # m_q, m_e = torch.where((ref_p > tol_min) | (pr_p > tol_min))
                                m_q, m_e = torch.where(ref_p > tol_min)

                                if m_q.numel() > 0:
                                    if m_q.numel() > per_chunk_cap:
                                        sub_idx = torch.randint(0, m_q.numel(), (per_chunk_cap,), device=device)
                                        m_q, m_e = m_q[sub_idx], m_e[sub_idx]
                                    p_q_list.append(m_q)
                                    p_e_list.append(m_e + s)
                                    p_peak_list.append(ref_p[m_q, m_e])

                                # --- P phase ---
                                if use_isolated_loss:
                                    _collect_iso(pr_p0, gt_p0, s, iso_p_q_list, iso_p_e_list, iso_p_w_list)
                                    _collect_iso(pr_p1, gt_p1, s, iso_p1_q_list, iso_p1_e_list, iso_p1_w_list)

                                # --- S phase ---
                                gt_s0, gt_s1 = gt_s[:, k0], gt_s[:, k1]
                                pr_s0, pr_s1 = pred_lbls_s[:, k0], pred_lbls_s[:, k1]
                                ref_s = torch.maximum(gt_s0, gt_s1)
                                # pr_s = torch.maximum(pr_s0, pr_s1)
                                # m_q, m_e = torch.where((ref_s > tol_min) | (pr_s > tol_min))
                                m_q, m_e = torch.where(ref_s > tol_min)

                                if m_q.numel() > 0:
                                    if m_q.numel() > per_chunk_cap:
                                        sub_idx = torch.randint(0, m_q.numel(), (per_chunk_cap,), device=device)
                                        m_q, m_e = m_q[sub_idx], m_e[sub_idx]
                                    s_q_list.append(m_q)
                                    s_e_list.append(m_e + s)
                                    s_peak_list.append(ref_s[m_q, m_e])

                                # --- S phase ---
                                if use_isolated_loss:
                                    _collect_iso(pr_s0, gt_s0, s, iso_s_q_list, iso_s_e_list, iso_s_w_list)
                                    _collect_iso(pr_s1, gt_s1, s, iso_s1_q_list, iso_s1_e_list, iso_s1_w_list)

                        # 3) Right AFTER the chunk filter loop (confirms per_chunk_cap kept VRAM flat)
                        if i < n_restart_step + 5:
                            print(
                                f"[step {i}] stage=4 | "
                                f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                                f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                                f"res={torch.cuda.memory_reserved()/1e9:.2f}GB"
                            )

                        # 2. Compute relative-association loss WITH gradients only on the filtered pairs
                        if p_q_list:
                            pos_p_q = torch.cat(p_q_list)
                            pos_p_e = torch.cat(p_e_list)
                            peak_p = torch.cat(p_peak_list)
                            if pos_p_q.numel() > max_active_pairs:
                                sub_idx = torch.randint(0, pos_p_q.numel(), (max_active_pairs,), device=device)
                                pos_p_q, pos_p_e, peak_p = pos_p_q[sub_idx], pos_p_e[sub_idx], peak_p[sub_idx]

                            k0_p, k1_p = knn_picks[0][pos_p_e], knn_picks[1][pos_p_e]
                            trgt_diff_p = gt_p[pos_p_q, k0_p] - gt_p[pos_p_q, k1_p]
                            pred_diff_p = pred_p[pos_p_q, k0_p] - pred_p[pos_p_q, k1_p]

                            loss_rel_assoc_P = (assoc_loss_scale / N_ref_picks) * loss_charbonnier_assoc(
                                pred_diff_p,
                                trgt_diff_p,
                                sample_weight=w_assoc_t[q_idx[pos_p_q]],
                                apply_peak_weight=True,
                                peak_reference=peak_p,
                                apply_fg_bg_balance=False,
                                apply_normalize=True,
                                update_ema=False,
                            )
                            loss_relative_station = loss_relative_station + 0.5 * weights[2] * weight_assoc * loss_rel_assoc_P
                            computed_rel_station_loss = True

                        if s_q_list:
                            pos_s_q = torch.cat(s_q_list)
                            pos_s_e = torch.cat(s_e_list)
                            peak_s = torch.cat(s_peak_list)
                            if pos_s_q.numel() > max_active_pairs:
                                sub_idx = torch.randint(0, pos_s_q.numel(), (max_active_pairs,), device=device)
                                pos_s_q, pos_s_e, peak_s = pos_s_q[sub_idx], pos_s_e[sub_idx], peak_s[sub_idx]

                            k0_s, k1_s = knn_picks[0][pos_s_e], knn_picks[1][pos_s_e]
                            trgt_diff_s = gt_s[pos_s_q, k0_s] - gt_s[pos_s_q, k1_s]
                            pred_diff_s = pred_s[pos_s_q, k0_s] - pred_s[pos_s_q, k1_s]

                            loss_rel_assoc_S = (assoc_loss_scale / N_ref_picks) * loss_charbonnier_assoc(
                                pred_diff_s,
                                trgt_diff_s,
                                sample_weight=w_assoc_t[q_idx[pos_s_q]],
                                apply_peak_weight=True,
                                peak_reference=peak_s,
                                apply_fg_bg_balance=False,
                                apply_normalize=True,
                                update_ema=False,
                            )
                            loss_relative_station = loss_relative_station + 0.5 * weights[3] * weight_assoc * loss_rel_assoc_S
                            computed_rel_station_loss = True

                        # 3. Compute isolated false-positive loss WITH gradients (both k0->k1 and k1->k0)
                        if use_isolated_loss:
                            total_elems = 2 * q_idx.numel() * E
                            any_iso = bool(iso_p_q_list or iso_p1_q_list or iso_s_q_list or iso_s1_q_list)
                            if total_elems > 0 and any_iso:
                                def _sum_iso_dir(pred, fp_col, ref_col, q_list, e_list, w_list):
                                    if not q_list:
                                        return torch.tensor(0.0, device=device)
                                    iq = torch.cat(q_list)
                                    ie = torch.cat(e_list)
                                    iw = torch.cat(w_list)
                                    n_pool = iq.numel()
                                    if n_pool > max_active_pairs:
                                        sub_idx = torch.randint(0, n_pool, (max_active_pairs,), device=device)
                                        iq, ie, iw = iq[sub_idx], ie[sub_idx], iw[sub_idx]
                                        iw = iw * (float(n_pool) / float(max_active_pairs))
                                    # Detach reference pick so only the FP pick receives a push-down gradient
                                    diff = pred[iq, knn_picks[fp_col, ie]] - pred[iq, knn_picks[ref_col, ie]].detach()
                                    return (torch.relu(diff) * w_assoc_t[q_idx[iq]] * iw).sum()

                                iso_p_sum = (
                                    _sum_iso_dir(pred_p, 0, 1, iso_p_q_list, iso_p_e_list, iso_p_w_list)
                                    + _sum_iso_dir(pred_p, 1, 0, iso_p1_q_list, iso_p1_e_list, iso_p1_w_list)
                                )
                                iso_s_sum = (
                                    _sum_iso_dir(pred_s, 0, 1, iso_s_q_list, iso_s_e_list, iso_s_w_list)
                                    + _sum_iso_dir(pred_s, 1, 0, iso_s1_q_list, iso_s1_e_list, iso_s1_w_list)
                                )

                                loss_isolated_station = (
                                    0.5 * weights[2] * weight_assoc * (iso_p_sum / total_elems)
                                    + 0.5 * weights[3] * weight_assoc * (iso_s_sum / total_elems)
                                )
                                computed_isolated_loss = True
                                loss_isolated_val += loss_isolated_station.item() / n_batch_valid

                        loss_rel_sta_val += loss_relative_station.item() / n_batch_valid


            # ==================== 6. CONSTRUCT LOSS DICT & BALANCE ====================
            loss_dict = {
                "reg_query": loss_reg_query,
                "reg_base": loss_reg_base,
                "reg_assoc_P": loss_reg_assoc_P,
                "reg_assoc_S": loss_reg_assoc_S,
            }
            weighted_terms = {
                "reg_base": loss_reg_base,
                "reg_query": ramp_main * loss_reg_query,
                "reg_assoc_P": ramp_main * loss_reg_assoc_P,
                "reg_assoc_S": ramp_main * loss_reg_assoc_S,
            }

            if use_null_loss and len(mask_lbls_assoc_query) > 0:
                loss_dict["loss_null_assoc_P"] = loss_null_assoc_P
                loss_dict["loss_null_assoc_S"] = loss_null_assoc_S
                weighted_terms["null_P"] = ramp_main * loss_null_assoc_P
                weighted_terms["null_S"] = ramp_main * loss_null_assoc_S
            if computed_negative_loss:
                loss_dict["aux_negative"] = loss_negative
                weighted_terms["negative"] = 0.25 * ramp_aux * weights[1] * loss_negative
            if computed_relative_loss:
                loss_dict["aux_relative"] = loss_rel
                weighted_terms["relative"] = 0.065 * ramp_aux * weights[1] * loss_rel
            if computed_saddle_loss:
                loss_dict["aux_saddle"] = loss_saddle
                weighted_terms["saddle"] = 0.05 * ramp_aux * weights[1] * loss_saddle
            if computed_rel_station_loss:
                loss_dict["aux_rel_station"] = loss_relative_station
                weighted_terms["rel_station"] = 0.15 * ramp_aux * loss_relative_station
            if use_dice_loss and len(mask_lbls_assoc_query) > 0:
                loss_dict["loss_dice3"] = loss_dice3
                loss_dict["loss_dice4"] = loss_dice4
                weighted_terms["dice"] = 0.05 * (loss_dice3 + loss_dice4)
            if computed_isolated_loss:
                loss_dict["loss_isolated_station"] = loss_isolated_station
                weighted_terms["isolated"] = 0.15 * ramp_aux * loss_isolated_station

            # Optional per-loss gradient-norm diagnostic (all trainable params, sparse interval)
            # grad_log_interval = 100
            # if (i % grad_log_interval == 0) and (inc == 0):
            #     gnorm_params = [p for p in mz.parameters() if p.requires_grad]
            #     gnorms = logger.log_grad_norms(weighted_terms, gnorm_params)
            #     if gnorms:
            #         g_str = " | ".join(
            #             f"{k.replace('grad_norm/', '')}={v:.2e}"
            #             for k, v in sorted(gnorms.items(), key=lambda kv: -kv[1])
            #         )
            #         print(f"[GNORM {i:05d}] {g_str}")

            grad_log_interval = 100
            if (i % grad_log_interval == 0) and (inc == 0):
                gnorm_params = [p for p in mz.parameters() if p.requires_grad]
                gnorms = logger.log_grad_norms(weighted_terms, gnorm_params)
                if gnorms:
                    g_str = " | ".join(
                        f"{k.replace('grad_norm/', '')}={v:.2e}"
                        for k, v in sorted(gnorms.items(), key=lambda kv: -kv[1])
                    )
                    g_line = f"[GNORM {i:05d}] {g_str}\n"
                else:
                    g_line = f"[GNORM {i:05d}] skipped (VRAM guard or OOM)\n"
                print(g_line, end="")
                log_buffer.append(g_line)

            loss = sum(weighted_terms.values()) / float(n_batch_valid)

            if do_prof:
                torch.cuda.synchronize()
                t_aux += time.perf_counter() - _t0
                _t0 = time.perf_counter()

            if not torch.isfinite(loss):
                print(f"[HEALTH WARN step={step} inc={inc}] Non-finite loss={loss.item()} — skipping sample")
                n_valid_this_step -= 1
                del sample_cpu, sample, sub, out
                continue

            loss.backward(retain_graph=False)

            if do_prof:
                torch.cuda.synchronize()
                t_bwd += time.perf_counter() - _t0

            # if i < n_restart_step + 5 or not torch.isfinite(loss):
            #     check_attn_health(
            #         mz.Arrivals,
            #         out if isinstance(out, (tuple, list)) else (out,),
            #         step=i,
            #     )

            # 1) Right BEFORE the block (catches forward-pass / earlier-loss VRAM)
            if i < n_restart_step + 5:
                print(
                    f"[step {i}] stage=5 | "
                    f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
                    f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                    f"res={torch.cuda.memory_reserved()/1e9:.2f}GB"
                )


            if i < (n_restart_step + 10) or i % 100 == 0:
                bad = [
                    n for n, p in mz.named_parameters()
                    if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()
                ]
                if not torch.isfinite(loss) or bad:
                    print(f"[HEALTH WARN step={step}] loss={loss.item()} bad_grads={bad[:5]}")


            # # Collect warped bipartite spatial norms during mass warmup
            # if init_spatial_norms:
            #     with torch.no_grad():
            #         locs_w = mz._warp_cart(sample["locs_act_cart"])
            #         srcs_w = mz._warp_cart(sample["x_temp_cart"])
            #         sta_idx_e, src_idx_e = sub["A_src_in_sta"][0].long(), sub["A_src_in_sta"][1].long()
            #         diff_sp = (srcs_w[src_idx_e] - locs_w[sta_idx_e]) / (30.0 * mz.src_x_kernel)
            #         norm_pos = torch.linalg.vector_norm(diff_sp, dim=1)
            #         dist_norms.append(norm_pos.cpu().numpy())


            if init_spatial_norms and (sub["A_src_in_sta"].shape[1] > 0):
                with torch.no_grad():
                    locs_w = mz._warp_cart(sample["locs_act_cart"])
                    srcs_w = mz._warp_cart(sample["x_temp_cart"])
                    sta_idx_e, src_idx_e = sub["A_src_in_sta"][0].long(), sub["A_src_in_sta"][1].long()
                    dist_m = torch.linalg.vector_norm(srcs_w[src_idx_e] - locs_w[sta_idx_e], dim=1)
                    norm_pos = 0.5 * torch.log1p(dist_m / mz.scale_rel)
                    dist_norms.append(norm_pos.cpu().numpy())


            loss_val += float(loss.item())
            with torch.no_grad():
                mx_trgt_val_1 += float(lbls_fixed.max().item()) / n_batch_valid
                mx_trgt_val_2 += float(lbls_query.max().item()) / n_batch_valid
                mx_trgt_val_3 += float(pick_lbls[:, :, 0].max().item()) / n_batch_valid
                mx_trgt_val_4 += float(pick_lbls[:, :, 1].max().item()) / n_batch_valid

                mx_pred_val_1 += float(out[0].max().item()) / n_batch_valid
                mx_pred_val_2 += float(out[1].max().item()) / n_batch_valid
                mx_pred_val_3 += float(out[2].max().item()) / n_batch_valid
                mx_pred_val_4 += float(out[3].max().item()) / n_batch_valid

            loss_dict["total_loss"] = loss
            logger.update(loss_dict)



            make_plot = True
            if make_plot and (inc < 2) and (np.mod(i, 1000) < 30):
                _rb_np = np.asarray(sp["rbest"], dtype=np.float64)
                _mn_np = np.asarray(sp["mn"], dtype=np.float64)
                _use_sph = bool(sp.get("use_spherical", False))
                _earth_a = 6371e3 if _use_sph else 6378137.0
                _earth_e = 0.0 if _use_sph else 8.18191908426215e-2

                def sample_ftrns1_np(x, _rb=_rb_np, _mn=_mn_np, _a=_earth_a, _e=_earth_e):
                    return (_rb @ (lla2ecef(x, e=_e, a=_a) - _mn).T).T

                def sample_ftrns2_np(x, _rb=_rb_np, _mn=_mn_np, _a=_earth_a, _e=_earth_e):
                    return ecef2lla((_rb.T @ x.T).T + _mn, e=_e, a=_a)

                cnt_plot = save_training_diagnostics(
                    sample=sample,
                    out=out,
                    step_idx=i,
                    cnt_plot=cnt_plot,
                    out_dir=write_training_file,
                    trv_fn=trv_dom,
                    ftrns1_fn=sample_ftrns1_np,
                    ftrns2_fn=sample_ftrns2_np,
                    device=device,
                    use_phase_types=sample_use_phase_types,
                )

            del sample_cpu, sample, sub, out


        if n_valid_this_step == 0:
            continue

        if 0 < n_valid_this_step < n_batch_valid:
            grad_scale = float(n_batch_valid) / float(n_valid_this_step)
            for p in mz.parameters():
                if p.grad is not None:
                    p.grad.mul_(grad_scale)

        # use_grad_norm = False
        # if use_grad_norm:
        #     torch.nn.utils.clip_grad_norm_(mz.parameters(), max_norm=5.0)

        # ==================== 7. ONE-TIME RBF SCALE CALIBRATION ====================
        write_dist_scales = False
        if (
            init_spatial_norms
            and len(dist_norms) > 0
            and (not loss_charbonnier_source.initialize_mass)
            and (not loss_charbonnier_assoc.initialize_mass)
            # and (not loss_charbonnier_base.initialize_mass)
        ):
            dist_norms_arr = np.hstack(dist_norms)
            if len(dist_norms_arr) > int(5e6):
                dist_norms_arr = np.random.choice(dist_norms_arr, size=int(5e6), replace=False)

            quantile_far = max(float(np.quantile(dist_norms_arr, 0.85)), 1e-3)
            quantile_mid = max(float(np.quantile(dist_norms_arr, 0.40)), 1e-3)
            dist_near = dist_norms_arr[dist_norms_arr <= np.quantile(dist_norms_arr, 0.30)]
            quantile_in = max(float(np.quantile(dist_near, 0.50)), 1e-3)
            spatial_quantiles = torch.tensor(
                [quantile_in, quantile_mid, quantile_far], device=device, dtype=torch.float32
            )

            with torch.no_grad():
                mz.Bipartite_ReadIn.log_kernel_radii.copy_(spatial_quantiles.log())
                mz.Bipartite_ReadIn.log_gamma_base.copy_(spatial_quantiles.log().view(1, -1))
                mz.BipartiteGraphReadOutOperator.log_gamma_base.copy_(spatial_quantiles.log().view(1, -1))

                product_gammas = 1.0 / spatial_quantiles.clamp(min=1e-3)
                mz.log_gamma_base.copy_(product_gammas.log().view(1, -1))

                mz.Bipartite_ReadIn.r_min.fill_(float(spatial_quantiles[0] * 0.5))
                mz.Bipartite_ReadIn.r_max.fill_(float(spatial_quantiles[2] * 4.0))
                mz.BipartiteGraphReadOutOperator.r_min.fill_(float(spatial_quantiles[0] * 0.5))
                mz.BipartiteGraphReadOutOperator.r_max.fill_(float(spatial_quantiles[2] * 4.0))

            loss_charbonnier_assoc.N_ref_picks.fill_(float(max(np.mean(avg_picks), 3.0)))
            loss_charbonnier_assoc.min_sta_ref.fill_(float(max(np.quantile(avg_stations, 0.1), 3.0)))

            # if use_model_ema:
            #     mz_ema.load_state_dict(mz.state_dict())

            if use_model_ema:
                ema_keys = mz_ema.state_dict().keys()
                mz_ema.load_state_dict(
                    {k: v for k, v in mz.state_dict().items() if k in ema_keys},
                    strict=False,
                )

            init_spatial_norms, write_dist_scales = False, True
            dist_norms.clear()
            print(
                "Bipartite radii scales q15/40/85",
                spatial_quantiles.tolist(),
                "clamp",
                mz.Bipartite_ReadIn.r_min,
                mz.Bipartite_ReadIn.r_max,
                "\n",
            )

        # ==================== 8. OPTIMIZER STEP, EMA & LOGGING ====================
        if (
            (not loss_charbonnier_source.initialize_mass)
            and (not loss_charbonnier_assoc.initialize_mass)
            # and (not loss_charbonnier_base.initialize_mass)
            and (not write_dist_scales)
        ):
            if use_sanitize:
                grad_norm = torch.nn.utils.clip_grad_norm_(mz.parameters(), max_norm=5.0)
                if not torch.isfinite(grad_norm):
                    print(f"[WARN step {i}] Non-finite grad_norm={grad_norm} — skipping optimizer.step()")
                    optimizer.zero_grad(set_to_none=True)
                    continue

            optimizer.step()
            scheduler.step()

            if use_model_ema:
                with torch.no_grad():
                    for p_ema, p in zip(mz_ema.parameters(), mz.parameters()):
                        p_ema.mul_(model_ema).add_(p, alpha=1.0 - model_ema)

            step_metrics = logger.step()
            ema_metrics = logger.get_ema()
            if use_wandb_logging:
                log_payload = {}
                for name, val in step_metrics.items():
                    log_payload[f"train/{name}"] = val
                for name, val in ema_metrics.items():
                    log_payload[f"ema/{name}"] = val
                wandb.log(log_payload, step=i)

        losses[i] = loss_val
        mx_trgt_1[i], mx_trgt_2[i], mx_trgt_3[i], mx_trgt_4[i] = (
            mx_trgt_val_1,
            mx_trgt_val_2,
            mx_trgt_val_3,
            mx_trgt_val_4,
        )
        mx_pred_1[i], mx_pred_2[i], mx_pred_3[i], mx_pred_4[i] = (
            mx_pred_val_1,
            mx_pred_val_2,
            mx_pred_val_3,
            mx_pred_val_4,
        )

        if do_prof:
            torch.cuda.synchronize()
            t_tot = t_data + t_prep + t_fwd + t_aux + t_bwd
            print(
                f"[prof {i}] tot={t_tot:.2f}s | "
                f"data={t_data:.2f}s ({100*t_data/t_tot:.0f}%) | "
                f"prep={t_prep:.2f}s ({100*t_prep/t_tot:.0f}%) | "
                f"fwd={t_fwd:.2f}s ({100*t_fwd/t_tot:.0f}%) | "
                f"aux={t_aux:.2f}s ({100*t_aux/t_tot:.0f}%) | "
                f"bwd={t_bwd:.2f}s ({100*t_bwd/t_tot:.0f}%)"
            )

        t_loop_prev = time.perf_counter()

        msg = (
            "%d loss %0.5f, trgts: %0.4f, %0.4f, %0.4f, %0.4f, preds: %0.4f, %0.4f, %0.4f, %0.4f "
            "[%0.4f, %0.4f, %0.4f, %0.4f, %0.4f, %0.4f, %0.4f] \n"
            % (
                i,
                loss_val,
                mx_trgt_val_1,
                mx_trgt_val_2,
                mx_trgt_val_3,
                mx_trgt_val_4,
                mx_pred_val_1,
                mx_pred_val_2,
                mx_pred_val_3,
                mx_pred_val_4,
                loss_reg_src_val,
                loss_reg_asc_val,
                loss_negative_val,
                loss_relative_val,
                loss_rel_sta_val,
                loss_null_asc_val,
                loss_isolated_val,
            )
        )
        print(msg)


        if (
            use_validation
            and (i > 0)
            and (i % val_interval == 0)
            and (not loss_charbonnier_source.initialize_mass)
            and (not loss_charbonnier_assoc.initialize_mass)
            # and (not loss_charbonnier_base.initialize_mass)
        ):
            eval_net = mz_ema if use_model_ema else mz

            val_metrics = run_validation(
                eval_model=eval_net,
                val_loader=val_loader,
                device=device,
                loss_base_fn=loss_charbonnier_base,
                loss_src_fn=loss_charbonnier_source,
                loss_assoc_fn=loss_charbonnier_assoc,
                weights=weights,
                get_gpu_trv_fn=None,
                default_trv=trv,
            )

            val_msg = (
                f"[VAL {i:05d}] total={val_metrics['val_total']:.5f} | "
                f"base={val_metrics['val_reg_base']:.4f} query={val_metrics['val_reg_query']:.4f} | "
                f"ascP={val_metrics['val_assoc_P']:.4f} ascS={val_metrics['val_assoc_S']:.4f} "
                f"nullP={val_metrics['val_null_P']:.4f} nullS={val_metrics['val_null_S']:.4f} | "
                f"srcRec@0.5={val_metrics['val_src_recall_05']:.3f} ascRec@0.5={val_metrics['val_assoc_recall_05']:.3f}\n"
            )
            print(val_msg)
            with open(write_training_file + f"val_output_{n_ver}.txt", "a") as vfile:
                vfile.write(val_msg)
            if use_wandb_logging:
                wandb.log({f"val/{k}": v for k, v in val_metrics.items()}, step=i)


        log_buffer.append(msg)
        if np.mod(i, 10) == 0:
            with open(write_training_file + "output_%d.txt" % n_ver, "a") as text_file:
                for log in log_buffer:
                    text_file.write(log)
            log_buffer.clear()


    if len(log_buffer) > 0:
        with open(write_training_file + "output_%d.txt" % n_ver, "a") as text_file:
            for log in log_buffer:
                text_file.write(log)
        log_buffer.clear()

