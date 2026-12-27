import glob
import itertools
import os
import pathlib
import re
import sys
import time

import cvxpy as cp
import h5py
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import obspy
import torch
import yaml
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from obspy import UTCDateTime
from obspy.clients.fdsn.client import Client
from obspy.geodetics.base import calc_vincenty_inverse
from scipy.signal import fftconvolve, find_peaks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import chi2
from sklearn.cluster import SpectralClustering
from sklearn.metrics import pairwise_distances as pd
from sklearn.neighbors import KernelDensity
from torch import nn, optim
from torch_cluster import knn
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import (
	from_networkx,
	remove_self_loops,
	softmax,
	subgraph,
	to_networkx,
	to_undirected,
)

# Custom domain modules
from imports import *
# from graph_utils import *
from module import *
# from process_utils import *
# from utils import *
from updated_utils import *
from updated_graph_utils import *
from verification_tests import *

# -----------------------------------------------------------------------------
# 1. Path & CLI Argument Setup
# -----------------------------------------------------------------------------
BASE_DIR = pathlib.Path().absolute()
GRIDS_DIR = BASE_DIR / "Grids"
PICKS_DIR = BASE_DIR / "Picks"
DOMAINS_DIR = BASE_DIR / "Domains"
MODELS_DIR = BASE_DIR / "GNN_TrainedModels"
path_to_file = str(BASE_DIR) + ("/" if "/" in str(BASE_DIR) else "\\")
seperator = "/" if "/" in str(BASE_DIR) else "\\"

st_time = time.time()
argvs = sys.argv + [0, 0]
day_select = int(argvs[1])
offset_select = int(argvs[2])

# -----------------------------------------------------------------------------
# 2. Configuration Loading
# -----------------------------------------------------------------------------
with open("process_config.yaml", "r") as f:
	process_config = yaml.safe_load(f)

with open("config.yaml", "r") as f:
	config = yaml.safe_load(f)

# Unpack Process Settings
n_ver_load = process_config["n_ver_load"]
n_step_load = process_config["n_step_load"]
n_save_ver = process_config["n_save_ver"]
n_ver_picks = process_config["n_ver_picks"]

vel_model_ver = process_config.get("vel_model_ver", 1)
process_days_ver = process_config["process_days_ver"]
offset_increment = process_config["offset_increment"]
n_query_grid = process_config["n_query_grid"]

thresh = process_config["thresh"]
thresh_assoc = process_config["thresh_assoc"]
use_restrict = process_config.get("use_restrict", False)
use_top_k = config.get("use_top_k", True)

use_quality_check = process_config["use_quality_check"]
max_relative_error = process_config["max_relative_error"]
min_time_buffer = process_config["min_time_buffer"]

compute_magnitudes = process_config["compute_magnitudes"]
use_topography = process_config["use_topography"]
process_known_events = process_config["process_known_events"]
min_spc_allowed = process_config.get("min_spc_allowed", None)
use_path_sigma = process_config.get("use_path_sigma", True) # False
scale_depth_clustering = process_config.get("scale_depth_clustering", 0.5)

use_offset_quality_control = process_config.get("use_offset_quality_control", True)
offset_ratio_quality_control = process_config.get("offset_ratio_quality_control", 2.0)
use_additional_quality_control = process_config.get("use_additional_quality_control", False)
use_debug = process_config.get("use_debug", True)

min_required_picks = process_config["min_required_picks"]
min_required_sta = process_config["min_required_sta"]

# Unpack Model/Graph Settings
k_sta_edges = int(config.get("k_sta_edges", 10))
# k_spc_edges = int(config.get("k_spc_edges", 12))
k_spc_edges = int(config.get("k_spc_edges") or 12)
name_of_project = config["name_of_project"]
use_phase_types = bool(config.get("use_phase_types", True))
use_expanded = bool(config.get("use_expanded", True))
use_adaptive_window = process_config.get("use_adaptive_window", True)
use_ema_weights = process_config.get("use_ema_weights", True)
apply_location_shift = False

# Subgraph & Prebuilt Static Domain Settings
subgraph_mode = process_config.get("subgraph_mode", "static")  # "static" or "dynamic"
lvl_idx = int(process_config.get("lvl_idx", 0))
dyn_min_src_score = float(process_config.get("dyn_min_src_score", 4.5))
dyn_min_pair_coh = float(process_config.get("dyn_min_pair_coh", 0.45))

STATIC_STATE_PATH = process_config.get(
	"static_state_path",
	"/oak/stanford/groups/beroza/imcbrear/Sparse/TrainingData/Global_Static/static_domain_state.pt",
)
AFRL_DAYS_DIR = pathlib.Path(
	process_config.get(
		"afrl_days_dir",
		"/scratch/users/imcbrear/Sparse/TrainingData/AFRL_Days",
	)
)

# Device Setup
device_type = process_config["device"]
if device_type == "cuda" and not torch.cuda.is_available():
	print("No CUDA available, falling back to CPU")
	device = torch.device("cpu")
else:
	device = torch.device(device_type)

torch.set_grad_enabled(False)

# -----------------------------------------------------------------------------
# 3. Target Date Selection & Static Domain State Loading
# -----------------------------------------------------------------------------
day_select_val = day_select + (offset_select * offset_increment)
days_file_path = BASE_DIR / f"{name_of_project}_process_days_list_ver_{process_days_ver}.txt"

with open(days_file_path, "r") as f:
	lines = f.readlines()

date_tokens = re.split(r"[/\s,]+", lines[day_select_val].strip())
date = np.array([int(date_tokens[0]), int(date_tokens[1]), int(date_tokens[2])])
yr, mo, dy = date
doy = UTCDateTime(int(yr), int(mo), int(dy)).julday

print(f"\nName of program is {argvs[0]}")
print("Beginning processing\n")
print(f"Date: {yr} {mo} {dy} (DOY {doy:03d})")
print(f"day is {argvs[1]}\n")

# Load prebuilt static domain state (matches training)
static_state = torch.load(STATIC_STATE_PATH, map_location="cpu", weights_only=False)
use_spherical = bool(static_state.get("use_spherical", config.get("use_spherical", False)))
mn = np.asarray(static_state["mn"], dtype=np.float64)
rbest = np.asarray(static_state["rbest"], dtype=np.float64)
rbest_cuda = torch.tensor(rbest, dtype=torch.float32, device=device)
mn_cuda = torch.tensor(mn, dtype=torch.float32, device=device)

if use_spherical:
	earth_radius = 6371e3
	earth_e = 0.0
	ftrns1 = lambda x: (rbest @ (lla2ecef(x, e=0.0, a=earth_radius) - mn).T).T
	ftrns2 = lambda x: ecef2lla((rbest.T @ x.T).T + mn, e=0.0, a=earth_radius)
	ftrns1_scaled = lambda x, scale: (rbest @ (lla2ecef_scaled(x, e = 0, scale_depth=scale) - mn).T).T
	ftrns1_diff = lambda x: (rbest_cuda @ (lla2ecef_diff(x, e=0.0, a=earth_radius, device=device) - mn_cuda).T).T
	ftrns2_diff = lambda x: ecef2lla_diff((rbest_cuda.T @ x.T).T + mn_cuda, e=0.0, a=earth_radius, device=device)
else:
	earth_radius = 6378137.0
	earth_e = 8.18191908426215e-2
	ftrns1 = lambda x: (rbest @ (lla2ecef(x) - mn).T).T
	ftrns2 = lambda x: ecef2lla((rbest.T @ x.T).T + mn)
	ftrns1_scaled = lambda x, scale: (rbest @ (lla2ecef_scaled(x, scale_depth=scale) - mn).T).T
	ftrns1_diff = lambda x: (rbest_cuda @ (lla2ecef_diff(x, device=device) - mn_cuda).T).T
	ftrns2_diff = lambda x: ecef2lla_diff((rbest_cuda.T @ x.T).T + mn_cuda, device=device)

# Domain bounds & warped-space kernel hyperparameters (exact match to AFRLDayDataset)
lat_range_extend = tuple(static_state.get("lat_range_extend", (-90.0, 90.0)))
lon_range_extend = tuple(static_state.get("lon_range_extend", (-180.0, 180.0)))
depth_range = tuple(static_state.get("depth_range", (-700000.0, 0.0)))
lat_range = np.array(static_state.get("lat_range", lat_range_extend), dtype=np.float64)
lon_range = np.array(static_state.get("lon_range", lon_range_extend), dtype=np.float64)
is_global_lon = (lon_range_extend[1] - lon_range_extend[0]) >= 359.0
use_global = bool(static_state.get("use_global", is_global_lon))
domain_radius_m = float(static_state.get("domain_radius_m", 2.0e7 if use_global else 1.0e6))

lvl_dict = static_state["multires_graph"]["levels"][lvl_idx]
intra_dict = lvl_dict.get(
	"intra_graph",
	static_state["multires_graph"]["intra_graphs"][lvl_idx],
)
trv_even_all = static_state["trv_by_level"][lvl_idx]["trv_even"]
trv_odd_all = static_state["trv_by_level"][lvl_idx]["trv_odd"]
locs_all = np.asarray(static_state["locs"], dtype=np.float64)
stas_all = np.asarray(static_state["stas"])
locs_cart_all = np.asarray(static_state["locs_cart"], dtype=np.float64)
max_src_sta_dist_km = float(static_state["max_src_sta_dist_km"])

X_3d_lla = np.vstack([
	np.asarray(lvl_dict["X_even"], dtype=np.float64),
	np.asarray(lvl_dict["X_odd"], dtype=np.float64),
])
X_3d_cart = ftrns1(X_3d_lla)
src_km_unwarped = X_3d_cart / 1000.0

n_cycles = int(config.get("n_cycles", 6))
dt_cycle = float(lvl_dict["temporal_step"]["dt"])
win_dur = float(n_cycles * dt_cycle)

eff_xy = float(lvl_dict["eff_sigmas_level"]["sigma_xy"])
eff_z = max(float(lvl_dict["eff_sigmas_level"]["sigma_z"]), 1.0)
eff_t = max(float(lvl_dict["eff_sigmas_level"]["sigma_t"]), 1e-6)
depth_boost = float(config.get("depth_boost", eff_xy / eff_z))
scale_time = eff_xy / eff_t

src_x_kernel = float(config.get("src_x_kernel", eff_xy * 0.65))
src_depth_kernel = float(config.get("src_depth_kernel", src_x_kernel / depth_boost))
src_t_kernel = float(config.get("src_t_kernel", eff_t * 0.65))
kernel_sig_t = float(config.get("kernel_sig_t", 4.0))

scale_params = {
	"scale_rel": eff_xy,
	"scale_time": scale_time,
	"kernel_sig_t": kernel_sig_t,
	"src_x_kernel": src_x_kernel,
	"src_z_kernel": src_depth_kernel,
	"src_t_kernel": src_t_kernel,
	"time_shift_range": win_dur,
	"depth_boost": depth_boost,
	"rbest": rbest,
	"mn": mn,
	"use_spherical": use_spherical,
	"use_global": use_global,
	"domain_radius_m": domain_radius_m,
}
pred_params = [np.round(2.0 * src_t_kernel, 2), kernel_sig_t, src_t_kernel, src_x_kernel, src_depth_kernel]


# -----------------------------------------------------------------------------
# 4. Daily Station Loading & Spectral Product Subgraph Extractor Setup
# -----------------------------------------------------------------------------
# "prebuilt": load from AFRL_Days/*.pt | "picks": load from Picks/ & build static_topo on-the-fly | "auto": prebuilt if present else picks
station_source_mode = process_config.get("station_source_mode", "auto")

day_pt_path = AFRL_DAYS_DIR / f"{yr}" / f"day_{yr}_{doy:03d}.pt"
if not day_pt_path.exists():
	day_pt_path = AFRL_DAYS_DIR / f"day_{yr}_{doy:03d}.pt"

use_prebuilt_day = (
	(station_source_mode == "prebuilt")
	or (station_source_mode == "auto" and day_pt_path.exists())
)

# if use_prebuilt_day:
# 	assert day_pt_path.exists(), f"station_source_mode='prebuilt' but file not found: {day_pt_path}"
# 	print(f"--> Loading prebuilt daily file: {day_pt_path}")
# 	day_data = torch.load(day_pt_path, map_location="cpu", weights_only=False)
# 	P = np.asarray(day_data["P"], dtype=np.float64)
# 	locs = np.asarray(day_data["locs_use"], dtype=np.float64)
# 	global_sta_idx = np.asarray(day_data["global_sta_idx"], dtype=np.int64)
# 	stas = np.asarray(day_data.get("stas_use", stas_all[global_sta_idx]))
# 	A_sta_sta_day = np.asarray(day_data["A_sta_sta"], dtype=np.int64)
# 	static_topo_day = day_data["static_topo_by_level"][lvl_idx] if "static_topo_by_level" in day_data else None

# 	# Maps daily active station index [0 .. len(locs)-1] -> global static station index
# 	# perm_vec = global_sta_idx.copy()

# 	# Maps global static station index [0 .. len(locs_all)-1] -> daily active station index [0 .. len(locs)-1] (-1 if inactive)
# 	perm_vec = np.full(len(locs_all), -1, dtype=np.int64)
# 	perm_vec[global_sta_idx] = np.arange(len(global_sta_idx), dtype=np.int64)

# else:
# 	pick_file = PICKS_DIR / f"{yr}" / f"{yr}_{mo}_{dy}_ver_{n_ver_picks}.npz"
# 	print(f"--> Loading raw daily picks from {pick_file} and building static topology on-the-fly")
# 	with np.load(pick_file) as z_picks:
# 		P = np.asarray(z_picks["P"], dtype=np.float64)
# 		locs_day_raw = np.asarray(z_picks.get("locs_use", locs_all), dtype=np.float64)
# 		stas_day_raw = np.asarray(z_picks.get("stas_use", stas_all))

# 	if len(P) == 0:
# 		print("No picks found in pick file for this day. Skipping.")
# 		sys.exit(0)

# 	# Optional spatial thinning of nearby stations before station indexing
# 	if min_spc_allowed is not None:
# 		print(f"--> Applying station spatial thinning (min spacing: {min_spc_allowed:0.4f} m)")
# 		P_keep, _, _, _ = merge_nearby_stations(
# 			P,
# 			locs_day_raw,
# 			ftrns1,
# 			spatial_win=min_spc_allowed,
# 			merge_picks=False,
# 			merge_ratio=0.5,
# 			use_depths=True,
# 			merge_window=1.5,
# 			verbose=True,
# 		)
# 		P = np.asarray(P_keep, dtype=np.float64)

# 	# Subset to active stations with picks on this day
# 	ind_unique_ = np.unique(P[:, 1]).astype(np.int64)
# 	inv_perm_ = np.full(len(locs_day_raw), -1, dtype=np.int64)
# 	inv_perm_[ind_unique_] = np.arange(len(ind_unique_))
# 	P[:, 1] = inv_perm_[P[:, 1].astype(np.int64)]
# 	assert P[:, 1].min() > -1, "Pick station indices contain unmapped entries!"

# 	# Maps daily active station index [0 .. len(locs)-1] -> original raw station index in locs_day_raw
# 	perm_vec = ind_unique_.copy()
# 	locs = locs_day_raw[ind_unique_]
# 	stas = stas_day_raw[ind_unique_]

# 	# Match daily active stations to global static_state station indices via 3D Cartesian KDTree
# 	tree_global_sta = cKDTree(locs_cart_all)
# 	dists_m, global_sta_idx = tree_global_sta.query(ftrns1(locs), k=1)
# 	assert np.max(dists_m) < 100.0, f"Unmatched daily station found (max dist {np.max(dists_m):.1f} m)"

# 	static_topo_day = None
# 	A_sta_sta_day = None


if use_prebuilt_day:
	assert day_pt_path.exists(), f"station_source_mode='prebuilt' but file not found: {day_pt_path}"
	print(f"--> Loading prebuilt daily file: {day_pt_path}")
	day_data = torch.load(day_pt_path, map_location="cpu", weights_only=False)
	P = np.asarray(day_data["P"], dtype=np.float64)
	locs = np.asarray(day_data["locs_use"], dtype=np.float64)
	global_sta_idx = np.asarray(day_data["global_sta_idx"], dtype=np.int64)
	stas = np.asarray(day_data.get("stas_use", stas_all[global_sta_idx]))
	A_sta_sta_day = np.asarray(day_data["A_sta_sta"], dtype=np.int64)
	static_topo_day = day_data["static_topo_by_level"][lvl_idx] if "static_topo_by_level" in day_data else None

	# Verify P[:, 1] is indexed into daily active `locs` [0 .. len(locs)-1], and `global_sta_idx` maps local -> global
	assert len(global_sta_idx) == len(locs), f"Mismatch: len(global_sta_idx)={len(global_sta_idx)} vs len(locs)={len(locs)}"
	assert P[:, 1].min() >= 0 and P[:, 1].max() < len(locs), (
		f"Prebuilt P[:, 1] out of local bounds [0, {len(locs)-1}]: min={P[:, 1].min()}, max={P[:, 1].max()}"
	)

else:
	pick_file = PICKS_DIR / f"{yr}" / f"{yr}_{mo}_{dy}_ver_{n_ver_picks}.npz"
	print(f"--> Loading raw daily picks from {pick_file} and building static topology on-the-fly")
	with np.load(pick_file) as z_picks:
		P = np.asarray(z_picks["P"], dtype=np.float64)
		locs_day_raw = np.asarray(z_picks.get("locs_use", locs_all), dtype=np.float64)
		stas_day_raw = np.asarray(z_picks.get("stas_use", stas_all))

	if len(P) == 0:
		print("No picks found in pick file for this day. Skipping.")
		sys.exit(0)

	# Subset to active stations with picks on this day
	ind_unique_ = np.unique(P[:, 1]).astype(np.int64)
	inv_perm_ = np.full(len(locs_day_raw), -1, dtype=np.int64)
	inv_perm_[ind_unique_] = np.arange(len(ind_unique_))
	P[:, 1] = inv_perm_[P[:, 1].astype(np.int64)]
	assert P[:, 1].min() > -1, "Pick station indices contain unmapped entries!"

	locs = locs_day_raw[ind_unique_]
	stas = stas_day_raw[ind_unique_]

	# Match daily active stations to global static_state station indices via 3D Cartesian KDTree
	tree_global_sta = cKDTree(locs_cart_all)
	dists_m, global_sta_idx = tree_global_sta.query(ftrns1(locs), k=1)
	assert np.max(dists_m) < 100.0, f"Unmatched daily station found (max dist {np.max(dists_m):.1f} m)"

	static_topo_day = None
	A_sta_sta_day = None


# Optional spatial thinning of nearby stations (works for both prebuilt .pt and raw picks)
if min_spc_allowed is not None and len(locs) > 1:
	print(f"--> Applying station spatial thinning (min spacing: {min_spc_allowed:0.4f} m)")
	P_keep, _, ind_keep, _ = merge_nearby_stations(
		P,
		locs,
		ftrns1,
		spatial_win=min_spc_allowed,
		merge_picks=False,
		merge_ratio=0.5,
		use_depths=True,
		merge_window=1.5,
		verbose=True,
	)
	if len(ind_keep) < len(locs):
		# Re-index P[:, 1] from old daily indices -> thinned daily indices [0 .. len(ind_keep)-1]
		thin_perm = np.full(len(locs), -1, dtype=np.int64)
		thin_perm[ind_keep] = np.arange(len(ind_keep), dtype=np.int64)
		P = np.asarray(P_keep, dtype=np.float64)
		P[:, 1] = thin_perm[P[:, 1].astype(np.int64)]
		assert P[:, 1].min() >= 0, "Thinned picks contain unmapped station indices!"

		locs = locs[ind_keep]
		stas = stas[ind_keep]
		global_sta_idx = global_sta_idx[ind_keep]

		# Prebuilt station graph & product topology are no longer valid for the thinned station set
		A_sta_sta_day = None
		static_topo_day = None


# Maps global static station index [0 .. len(locs_all)-1] -> daily active station index [0 .. len(locs)-1] (-1 if inactive)
perm_vec = np.full(len(locs_all), -1, dtype=np.int64)
perm_vec[global_sta_idx] = np.arange(len(global_sta_idx), dtype=np.int64)


# if not use_phase_types:
# 	P[:, 4] = 0

if not use_phase_types:
    P[:, 4] = -1.0

if len(P) == 0:
	print("No picks found for this day. Skipping.")
	sys.exit(0)


locs_cart_day = locs_cart_all[global_sta_idx]
locs_km_day = locs_cart_day / 1000.0
trv_e_day = trv_even_all[:, global_sta_idx, :]
trv_o_day = trv_odd_all[:, global_sta_idx, :]
assert(P[:,1].min() > -1)
# sassert(P[:,4].min() > -1)

# Build daily station graph + static product topology using exact Stage 2 SpectralProductSampler pipeline
if A_sta_sta_day is None or (subgraph_mode == "static" and static_topo_day is None):
	print("--> Building daily station graph & static spectral product topology via SpectralProductSampler...")
	n_sta_day = len(global_sta_idx)
	if n_sta_day > 1:
		k_s = min(int(static_state["config_params"]["k_sta_edges"]), n_sta_day - 1)
		G_sta, A_sta_sta_day, _, _ = build_static_graph(
			locs_km_day,
			k_trgt=k_s,
			init_knn=k_s,
		)
	else:
		G_sta = nx.Graph()
		G_sta.add_node(0)
		A_sta_sta_day = np.empty((2, 0), dtype=np.int64)


subgraph_extractor = StaggeredSubgraphExtractor(
	P=P,
	locs=locs,
	level_dict=lvl_dict,
	intra_graph_dict=intra_dict,
	trv_even=trv_e_day,
	trv_odd=trv_o_day,
	A_sta_sta=A_sta_sta_day,
	static_cache_path=None,
	k_top=int(static_state["config_params"]["k_top"]),
	device=str(device),  # <-- GPU instead of "cpu"
	max_src_sta_dist_km=max_src_sta_dist_km,
	dist_coords_src_km=src_km_unwarped,
	dist_coords_sta_km=locs_km_day,
	use_phase_types=use_phase_types,
)

# if subgraph_mode == "static" and static_topo_day is not None:


max_trv = float(subgraph_extractor.max_trv)

# Precompute static spectral product topology via SpectralProductSampler if needed
if subgraph_mode == "static" and static_topo_day is None:
	levels_static = prepare_source_domain_static(static_state, config, n_cycles=n_cycles)
	lstat = levels_static[lvl_idx]
	valid_pair_mask_3d = (subgraph_extractor.trv_p_valid | subgraph_extractor.trv_s_valid).cpu().numpy()

	sampler = SpectralProductSampler(
		G_A=lstat["G_src"],
		G_B=G_sta,
		pos_A=lstat["coords_src_4d_km"][:, :3],
		pos_B=locs_km_day,
		max_src_sta_dist_km=max_src_sta_dist_km,
		dist_coords_A_km=lstat["dist_coords_A_4d_km"],
		dist_coords_B_km=locs_km_day,
		valid_pair_mask_3d=valid_pair_mask_3d,
		n_cycles=n_cycles,
		edges_A=lstat["edges_src"],
		weights_A=lstat["weights_src"],
	)
	n_trgt_nodes = int(static_state["config_params"]["n_trgt_nodes"])
	n_prod_full = int(valid_pair_mask_3d.sum()) * n_cycles
	static_topo_day = sampler.build_static_topology(
		target_node_count=min(n_trgt_nodes, max(1, n_prod_full)),
		x_grid_t=lstat["t_sec"],
		extractor=subgraph_extractor,
	)
	# static_topo_day = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in static_topo_day.items()}


if subgraph_mode == "static" and static_topo_day is not None:
	static_topo_day = {
		k: (v.to(device) if isinstance(v, torch.Tensor) else v)
		for k, v in static_topo_day.items()
	}

# -----------------------------------------------------------------------------
# 5. Travel-Time Calculator Setup (DifferentiableTauPModel)
# -----------------------------------------------------------------------------
primary_cache_path = process_config.get("taup_cache_path", "taup_primary_85deg.npz")
primary_cache = build_gpu_ready_taup_cache(
	cache_path=primary_cache_path,
	model_name=config.get("taup_model_name", "ak135"),
	phases=("P", "S"),
	max_deg=float(config.get("taup_max_deg", 85.0)),
	max_depth_km=float(config.get("taup_max_depth_km", 700.0)),
	force_rebuild=False,
)

base_trv_model, trv, trv_pairwise, trv_pairwise1, _ = build_associator_trv_models(
	model_type="taup",
	primary_cache_path=primary_cache,
)

if device.type in ["cuda", "cpu"]:
	if knn(torch.rand(10, 3, device=device), torch.rand(10, 3, device=device), k=5).numel() != 100:
		raise SystemError("PyTorch Geometric KNN dimension error on device.")

# -----------------------------------------------------------------------------
# 6. Evaluation Network & Query Setup
# -----------------------------------------------------------------------------
model_prefix = f"{name_of_project}_" if (MODELS_DIR / f"{name_of_project}_trained_gnn_model_step_{n_step_load}_ver_{n_ver_load}.pt").exists() else ""
model_path = MODELS_DIR / f"{model_prefix}trained_gnn_model_step_{n_step_load}_ver_{n_ver_load}.pt"
checkpoint = torch.load(model_path, map_location=device, weights_only=False)
state_dict = checkpoint["model_ema_state_dict"] if (use_ema_weights and "model_ema_state_dict" in checkpoint) else checkpoint["model_state_dict"]

mz_slice = GCN_Detection_Network_extended(
	ftrns1_diff,
	ftrns2_diff,
	trv=trv,
	use_expanded=use_expanded,
	use_embedding=True,
	attach_time=True,
	use_absolute_offset=True,
	use_top_k=use_top_k,
	use_checkpoint=False,
	k_spc_edges=k_spc_edges,
	use_phase_types=use_phase_types,
	device=device,
).to(device)
mz_slice.load_state_dict(state_dict)
mz_slice.set_scale_coefficients(**scale_params)
mz_slice.eval()
mz_list = [mz_slice]

n_batch = 1
day_len = 86400.0
assert n_batch == 1

# Interior border pad matching training (0.75 * src_t_kernel)
t_pad = 0.75 * src_t_kernel
t_win = win_dur
n_resolution = int(5 * win_dur / (2.0 * src_t_kernel))
dt_win = win_dur / max(n_resolution - 1, 1)

# Overlap windows by at least 2 * t_pad so every event falls inside [t0 + t_pad, t0 + win_dur - t_pad]
step_size = process_config.get("step_size", "partial")
if step_size == "full":
	step = max(win_dur - 2.0 * t_pad, 0.5 * win_dur)
elif step_size == "partial":
	step = (1.0 / 3.0) * win_dur
elif step_size == "half":
	step = 0.5 * win_dur
else:
	step = float(step_size)

tc_win = src_t_kernel * 1.5
sp_win = src_x_kernel * 1.5

ind_use = np.arange(len(locs))
locs_use = np.copy(locs)
stas_use = np.copy(stas)
P_perm = np.copy(P)
arrivals_tree = cKDTree(P[:, 0][:, None])

print(f"\n--> Active Picks: {len(P)} across {len(locs_use)} Stations")
print(f"--> P picks: {np.sum(P[:, 4] == 0)} | S picks: {np.sum(P[:, 4] == 1)}")
print(f"--> Window duration: {win_dur:.1f}s | Interior pad: {t_pad:.1f}s | Step: {step:.1f}s\n")


# Batch Time Window Framing
tsteps = np.arange(
	max(0.0, float(P[:, 0].min()) - max_trv),
	min(day_len - win_dur, float(P[:, 0].max())) + step,
	step,
)
tsteps = np.clip(tsteps, 0.0, max(0.0, day_len - win_dur))
tsteps = np.unique(tsteps)


# -----------------------------------------------------------------------------
# Kernel-Calibrated 4D Query Grid + Pre-Cached Chunked Query Evaluation
# -----------------------------------------------------------------------------
def build_kernel_calibrated_4d_queries(
	n_base_3d_nodes,
	win_dur,
	t_pad,
	src_x_kernel,
	src_t_kernel,
	depth_boost,
	lat_range,
	lon_range,
	depth_range,
	use_global=False,
	spatial_step_factor=0.85,
	temporal_step_factor=0.5,
	min_3d_nodes=None,
	max_3d_nodes=25000,
):
	"""
	Constructs an off-node 4D (lat, lon, depth, t) evaluation grid across the full
	window [0, win_dur] (staggered by 0.5 * dt_q) so edge windows cover [0, t_pad]
	and [win_dur - t_pad, win_dur] while interior windows mask to [t_pad, win_dur - t_pad]. # [0, win_dur]
	"""
	target_dx = max(spatial_step_factor * float(src_x_kernel), 1e3)
	z_span_warped = abs(float(depth_range[1]) - float(depth_range[0])) * float(depth_boost)

	if use_global:
		area_m2 = 4.0 * np.pi * (6371e3 ** 2)
	else:
		lat_rad = np.deg2rad(np.mean(lat_range))
		dlat_m = abs(float(lat_range[1]) - float(lat_range[0])) * 111320.0
		dlon_m = abs(float(lon_range[1]) - float(lon_range[0])) * 111320.0 * max(np.cos(lat_rad), 0.1)
		area_m2 = dlat_m * dlon_m

	vol_3d_warped = area_m2 * max(z_span_warped, target_dx)
	n_3d_needed = int(np.ceil(vol_3d_warped / (target_dx ** 3)))
	floor_3d = int(min_3d_nodes) if min_3d_nodes is not None else int(1.5 * n_base_3d_nodes)
	n_3d_target = int(np.clip(n_3d_needed, floor_3d, max_3d_nodes))


	trial_3d, mask_3d, vol_ratio = regular_sobolov(
		8 * n_3d_target,
		lat_range=lat_range,
		lon_range=lon_range,
		depth_range=depth_range,
		time_range=0.0,
		use_time=False,
		use_global=use_global,
		scale_time=1.0,
		depth_boost=depth_boost,
		N_target=n_3d_target,
		buffer_scale=1.5,
		use_spherical=use_spherical,
	)
	X_3d_eval = farthest_point_sampling(
		trial_3d,
		int(round(n_3d_target * vol_ratio)),
		scale_time=1.0,
		depth_boost=depth_boost,
		mask_candidates=mask_3d,
	).astype(np.float32)

	# Full-window staggered interior time slices: [0.5 * dt_q, win_dur - 0.5 * dt_q]
	dt_q = max(temporal_step_factor * float(src_t_kernel), 0.5)
	t_start = 0.5 * dt_q
	t_end = max(float(win_dur) - 0.5 * dt_q, t_start)
	n_t_slices = max(2, int(np.round((t_end - t_start) / dt_q)) + 1)
	t_slices = np.linspace(t_start, t_end, n_t_slices, dtype=np.float32)

	n_3d = len(X_3d_eval)
	X_3d_tiled = np.repeat(X_3d_eval, n_t_slices, axis=0)
	t_tiled = np.tile(t_slices, n_3d).reshape(-1, 1)
	X_query = np.hstack([X_3d_tiled, t_tiled])

	print(
		f"--> Built off-node kernel-calibrated 4D query grid: {n_3d} 3D nodes x {n_t_slices} time slices "
		f"(dt={t_slices[1]-t_slices[0]:.2f}s, span=[{t_slices[0]:.1f}s, {t_slices[-1]:.1f}s]) "
		f"= {len(X_query):,} total queries (target_dx={target_dx/1000.0:.1f} km)"
	)
	return X_query, X_3d_eval, t_slices



def build_chunked_sta_edge_cache(mz_model, X_query_cart, tq, x_src_0, active_time_rel_0, chunk_size=16384):
	"""
	Precomputes SpaceTimeAttention fixed edges once per query chunk so static-topology
	windows never recompute 4D query-to-source KNN edges.
	"""
	sta = mz_model.SpaceTimeAttention
	x_src_warped = mz_model._warp_cart(x_src_0)
	active_time_rel_dev = torch.as_tensor(active_time_rel_0, dtype=torch.float32, device=x_src_warped.device)
	chunk_cache = []
	for start in range(0, X_query_cart.shape[0], chunk_size):
		end = min(start + chunk_size, X_query_cart.shape[0])
		sta.use_fixed_edges = False
		sta.fixed_edges = None
		sta.edge_features = None
		x_q_warped = mz_model._warp_cart(X_query_cart[start:end])
		sta.set_edges(x_q_warped, x_src_warped, tq[start:end], active_time_rel_dev)
		chunk_cache.append((start, end, sta.fixed_edges, sta.edge_features))
	sta.use_fixed_edges = False
	sta.fixed_edges = None
	sta.edge_features = None
	return chunk_cache


def build_full_sta_edge_table(mz_model, X_query_cart, tq, x_src_0, active_time_rel_0, build_chunk_size=65536, k=12):
	"""
	Precomputes SpaceTimeAttention edges once across all N_query points and reshapes
	them into [N_query, k] tables so any dynamic subset `q_keep` can slice edges in O(1).
	"""
	sta = mz_model.SpaceTimeAttention
	x_src_warped = mz_model._warp_cart(x_src_0)
	act_t_dev = torch.as_tensor(active_time_rel_0, dtype=torch.float32, device=x_src_warped.device)
	k_eff = min(int(k), int(x_src_warped.shape[0]))

	src_idx_list, feat_list = [], []
	for start in range(0, X_query_cart.shape[0], build_chunk_size):
		end = min(start + build_chunk_size, X_query_cart.shape[0])
		sta.use_fixed_edges = False
		sta.fixed_edges = None
		sta.edge_features = None
		x_q_warped = mz_model._warp_cart(X_query_cart[start:end])
		sta.set_edges(x_q_warped, x_src_warped, tq[start:end], act_t_dev, k=k_eff)
		n_c = end - start
		# sta.fixed_edges[1] is grouped per query of size k_eff -> reshape to [n_c, k_eff]
		src_idx_list.append(sta.fixed_edges[0].view(n_c, k_eff))
		feat_list.append(sta.edge_features.view(n_c, k_eff, -1))

	sta.use_fixed_edges = False
	sta.fixed_edges = None
	sta.edge_features = None
	return torch.cat(src_idx_list, dim=0), torch.cat(feat_list, dim=0)  # [N_q, k_eff], [N_q, k_eff, F]


@torch.no_grad()
def evaluate_window_queries_chunked(
	mz_model,
	sub,
	locs_cart_day_torch,
	X_3d_cart_torch,
	tp_s,
	ip_s,
	ph_s,
	X_query_cart,
	tq,
	chunk_size=65536,
	use_cached_graph=False,
	chunk_edge_cache=None,
	use_coarse_query_mask=False,
	full_sta_edge_table=None,
	coarse_thresh=0.05,
	valid_time_q_t=None,
):
	"""
	1. Runs forward_subgraph once with save_state=True to encode and freeze the GNN
	   backbone (x_spatial, support).
	2. Either evaluates all chunks (chunk_edge_cache) OR screens source nodes via
	   SpaceTimeDirect (y_direct > coarse_thresh) and evaluates only active queries
	   using sliced edges from full_sta_edge_table.
	"""
	target_dev = X_query_cart.device
	sub_fwd = {
		k: (v.to(target_dev, non_blocking=True) if (isinstance(v, torch.Tensor) and v.device != target_dev) else v)
		for k, v in sub.items()
		if k != "sta_to_active"
	}
	sta = mz_model.SpaceTimeAttention
	n_total = X_query_cart.shape[0]

	# -------------------------------------------------------------------------
	# Mode A: Coarse y_direct Screening + Precomputed Edge Table Slicing
	# -------------------------------------------------------------------------
	if use_coarse_query_mask and full_sta_edge_table is not None:
		full_src_idx, full_edge_feats = full_sta_edge_table
		k_eff = full_src_idx.shape[1]
		feat_dim = full_edge_feats.shape[2]
		pred_q = torch.zeros((n_total, 1), dtype=torch.float32, device=target_dev)

		try:
			# 1. Encode & freeze GNN backbone using a 1-point dummy query
			sta.use_fixed_edges = True
			sta.fixed_edges = torch.stack([
				full_src_idx[0],
				torch.zeros(k_eff, dtype=torch.long, device=target_dev),
			], dim=0)
			sta.edge_features = full_edge_feats[0]

			_, _ = mz_model.forward_subgraph(
				sub=sub_fwd,
				locs_all_cart=locs_cart_day_torch,
				X_3d_cart=X_3d_cart_torch,
				tpick=tp_s,
				ipick=ip_s,
				phase_label=ph_s,
				x_query_cart=X_query_cart[:1],
				x_query_src_cart=X_query_cart[:1],
				t_query=tq[:1],
				tq_sample=tq[:1],
				trv_out_q=None,
				save_state=True,
				run_association=False,
				use_cached_graph=use_cached_graph,
			)

			# 2. Score source nodes directly via SpaceTimeDirect (single linear pass)
			# Note: verify attribute name saved by mz_model.set_internal_state (e.g. x_spatial / _cached_x_spatial)
			# x_sp_cached = getattr(mz_model, "x_spatial", getattr(mz_model, "_cached_x_spatial", None))
			embed_ctx = mz_model.embed_vector(mz_model.embedding_vector)
			# y_direct = mz_model.activate(
			# 	mz_model.proj_soln1(mz_model.SpaceTimeDirect(x_sp_cached, embed_ctx))
			# ).squeeze(-1)

			y_direct = mz_model.activate(
				mz_model.proj_soln1(mz_model.SpaceTimeDirect(mz_model.x_spatial, embed_ctx))
			).squeeze(-1)

			# 3. Keep only interior queries whose k_eff nearest source nodes exceed coarse_thresh
			nbr_max = y_direct[full_src_idx].max(dim=1).values
			keep_mask = nbr_max > coarse_thresh
			if valid_time_q_t is not None:
				keep_mask &= valid_time_q_t
			q_keep = torch.where(keep_mask)[0]

			if q_keep.numel() == 0:
				return pred_q

			# 4. Evaluate only q_keep in chunks using sliced precomputed edges
			for c0 in range(0, q_keep.numel(), chunk_size):
				q_chunk = q_keep[c0 : c0 + chunk_size]
				m = q_chunk.numel()
				src_c = full_src_idx[q_chunk].reshape(-1)
				dst_c = torch.arange(m, device=target_dev).repeat_interleave(k_eff)
				sta.use_fixed_edges = True
				sta.fixed_edges = torch.stack([src_c, dst_c], dim=0)
				sta.edge_features = full_edge_feats[q_chunk].reshape(-1, feat_dim)

				out_c = mz_model.forward_queries(X_query_cart[q_chunk], tq[q_chunk], train=False)
				pred_q[q_chunk] = out_c

		finally:
			sta.use_fixed_edges = False
			sta.fixed_edges = None
			sta.edge_features = None

		return pred_q

	# -------------------------------------------------------------------------
	# Mode B: Full Query Grid (Static Chunk Cache or Dynamic Topology)
	# -------------------------------------------------------------------------
	preds_list = []
	if chunk_edge_cache is not None:
		try:
			s0, e0, f_edges0, e_feats0 = chunk_edge_cache[0]
			sta.use_fixed_edges = True
			sta.fixed_edges = f_edges0
			sta.edge_features = e_feats0
			_, out0 = mz_model.forward_subgraph(
				sub=sub_fwd,
				locs_all_cart=locs_cart_day_torch,
				X_3d_cart=X_3d_cart_torch,
				tpick=tp_s,
				ipick=ip_s,
				phase_label=ph_s,
				x_query_cart=X_query_cart[s0:e0],
				x_query_src_cart=X_query_cart[s0:e0],
				t_query=tq[s0:e0],
				tq_sample=tq[s0:e0],
				trv_out_q=None,
				save_state=True,
				run_association=False,
				use_cached_graph=use_cached_graph,
			)
			preds_list.append(out0)

			for start, end, f_edges, e_feats in chunk_edge_cache[1:]:
				sta.use_fixed_edges = True
				sta.fixed_edges = f_edges
				sta.edge_features = e_feats
				out_c = mz_model.forward_queries(X_query_cart[start:end], tq[start:end], train=False)
				preds_list.append(out_c)
		finally:
			sta.use_fixed_edges = False
			sta.fixed_edges = None
			sta.edge_features = None
	else:
		e0 = min(chunk_size, n_total)
		_, out0 = mz_model.forward_subgraph(
			sub=sub_fwd,
			locs_all_cart=locs_cart_day_torch,
			X_3d_cart=X_3d_cart_torch,
			tpick=tp_s,
			ipick=ip_s,
			phase_label=ph_s,
			x_query_cart=X_query_cart[:e0],
			x_query_src_cart=X_query_cart[:e0],
			t_query=tq[:e0],
			tq_sample=tq[:e0],
			trv_out_q=None,
			save_state=True,
			run_association=False,
			use_cached_graph=use_cached_graph,
		)
		preds_list.append(out0)

		for start in range(e0, n_total, chunk_size):
			end = min(start + chunk_size, n_total)
			out_c = mz_model.forward_queries(X_query_cart[start:end], tq[start:end], train=False)
			preds_list.append(out_c)

	return torch.cat(preds_list, dim=0)


# Build off-node kernel-calibrated 4D query grid across [t_pad, win_dur - t_pad]
X_query, X_3d_eval, t_slices = build_kernel_calibrated_4d_queries(
	n_base_3d_nodes=len(X_3d_lla),
	win_dur=win_dur,
	t_pad=t_pad,
	src_x_kernel=src_x_kernel,
	src_t_kernel=src_t_kernel,
	depth_boost=depth_boost,
	lat_range=lat_range,
	lon_range=lon_range,
	depth_range=depth_range,
	use_global=use_global,
	spatial_step_factor=process_config.get("query_spatial_step_factor", 0.85),
	temporal_step_factor=process_config.get("query_temporal_step_factor", 0.5),
	min_3d_nodes=max(n_query_grid, int(1.5 * len(X_3d_lla))),
	max_3d_nodes=process_config.get("max_3d_query_nodes", 25000),
)
X_query_cart = torch.as_tensor(ftrns1(X_query[:, :3]), dtype=torch.float32, device=device)
tq = torch.as_tensor(X_query[:, 3], dtype=torch.float32, device=device)

# Load topography
if use_topography and os.path.isfile(path_to_file + "Grids" + seperator + f"{name_of_project}_surface_elevation.npz"):
	surface_profile = np.load(path_to_file + "Grids" + seperator + f"{name_of_project}_surface_elevation.npz")["surface_profile"]
elif use_topography:
	n_surface = 100
	x1_surface = np.linspace(lat_range_extend[0], lat_range_extend[1], n_surface)
	x2_surface = np.linspace(lon_range_extend[0], lon_range_extend[1], n_surface)
	x11_surface, x12_surface = np.meshgrid(x1_surface, x2_surface)
	surface_profile = np.column_stack([x11_surface.reshape(-1), x12_surface.reshape(-1), np.zeros(x11_surface.size)])
	tree_sta = cKDTree(ftrns1(locs))
	surface_profile[:, 2] = locs[tree_sta.query(ftrns1(surface_profile))[1], 2]
	edges_surface = knn(torch.Tensor(ftrns1(surface_profile)), torch.Tensor(ftrns1(surface_profile)), k=15).flip(0).contiguous()
	surface_profile[:, 2] = scatter(
		torch.Tensor(surface_profile[edges_surface[0].cpu().detach().numpy(), 2].reshape(-1, 1)),
		edges_surface[1],
		dim=0,
		reduce="mean",
	).cpu().detach().numpy().reshape(-1)
else:
	surface_profile = None

# Estimate average grid spacing (fast 3D + 1D check)
tree_3d_eval = cKDTree(ftrns1(X_3d_eval))
irand_check = np.random.choice(len(X_3d_eval), size=min(1000, len(X_3d_eval)), replace=False)
dists_3d, _ = tree_3d_eval.query(ftrns1(X_3d_eval[irand_check]), k=5)
dist_spc_grid = float(np.median(dists_3d[:, 1:].mean(axis=1)))
dist_time_grid = float(t_slices[1] - t_slices[0]) if len(t_slices) > 1 else 0.0
print(f"\nMedian offset in sampling grid: {dist_spc_grid:0.4f} m, {dist_time_grid:0.4f} s")

loaded_mag_model = False
if compute_magnitudes:
	try:
		n_mag_ver = 1
		mags_supp = np.load(path_to_file + "Grids" + seperator + f"trained_magnitude_model_ver_{n_mag_ver}_supplemental.npz")
		mag_grid, k_grid = mags_supp["mag_grid"], int(mags_supp["k_grid"])
		Mag = Magnitude(
			torch.Tensor(locs).to(device), ## Check local indexing
			torch.Tensor(mag_grid).to(device),
			ftrns1_diff,
			ftrns2_diff,
			k=k_grid,
			device=device,
		).to(device)
		Mag.load_state_dict(torch.load(path_to_file + "Grids" + seperator + f"trained_magnitude_model_ver_{n_mag_ver}.h5", map_location=device))
		loaded_mag_model = True
		print("Will compute magnitudes since a magnitude model was loaded \n")
	except Exception:
		print("Will not compute magnitudes since no magnitude model was loaded \n")
		loaded_mag_model = False
else:
	print("Will not compute magnitudes since compute_magnitudes = False \n")

if use_debug:
	calibration_file = BASE_DIR / "Calibration" / f"{yr}" / f"{name_of_project}_reference_{yr}_{mo}_{dy}_ver_1.npz"
	if calibration_file.exists():
		with np.load(calibration_file) as z:
			srcs_known = z["srcs_ref"]
	elif "day_data" in locals() and "origins" in day_data and len(day_data["origins"]) > 0:
		orig_np = np.asarray(day_data["origins"], dtype=np.float64)
		# Convert [t_sec, lat, lon, depth_km, mb] -> [lat, lon, depth_m (neg), t_sec]
		srcs_known = np.column_stack([orig_np[:, 1], orig_np[:, 2], -orig_np[:, 3] * 1000.0, orig_np[:, 0]])
	else:
		try:
			t0_utc = UTCDateTime(int(yr), int(mo), int(dy))
			min_magnitude = process_config.get("min_magnitude", 0.01)
			srcs_known = download_catalog(lat_range, lon_range, min_magnitude, t0_utc, t0_utc + 86400, t0=t0_utc, client="USGS")[0]
			print(f"Processing {len(srcs_known)} known events")
		except Exception as e:
			print(f"Failed to fetch reference catalog: {e}")
			srcs_known = np.zeros((0, 4))

	if len(srcs_known) == 0:
		use_debug = False
	else:
		print(f"Using debug mode: checking {len(srcs_known)} reference events")



for cnt, strs in enumerate([0]):

	mz_model = mz_list[0]
	mz_model.eval()
	locs_cart_day_torch = torch.as_tensor(locs_cart_day, dtype=torch.float32, device=device)
	X_3d_cart_torch = torch.as_tensor(X_3d_cart, dtype=torch.float32, device=device)

	tpick_all_t = torch.as_tensor(P[:, 0], dtype=torch.float32, device=device)
	ipick_all_t = torch.as_tensor(P[:, 1], dtype=torch.long, device=device)
	phase_all_t = torch.as_tensor(
		P[:, 4] if use_phase_types else np.zeros(len(P), dtype=np.float32),
		dtype=torch.long,
		device=device,
	)

	# -------------------------------------------------------------------------
	# Initial Subgraph & Feature Sanity Check
	# -------------------------------------------------------------------------
	check_subgraph_sanity = True
	if check_subgraph_sanity:
		n_random_check = 5
		n_nodes_3d = len(X_3d_lla)
		n_sta_day = len(locs_use)
		trv_all_3d = np.concatenate([trv_e_day, trv_o_day], axis=0)  # [N_src_3d, N_sta_day, 2]
		max_allowed_resid = max(3.0 * kernel_sig_t, 15.0)

		for chk_i in range(n_random_check):
			src_idx = np.random.choice(n_nodes_3d)
			src_lla = X_3d_lla[src_idx : src_idx + 1]
			t_orig_rel = float(np.random.uniform(t_pad, max(win_dur - t_pad, t_pad + 1.0)))

			trv_sim = (
				trv(
					torch.as_tensor(locs_use, dtype=torch.float32, device=device),
					torch.as_tensor(src_lla, dtype=torch.float32, device=device),
				)
				.cpu()
				.numpy()[0]
				+ t_orig_rel
			)

			dists_km = np.linalg.norm(locs_km_day - src_km_unwarped[src_idx], axis=1)
			in_range = np.where(dists_km <= max_src_sta_dist_km)[0]
			if len(in_range) == 0:
				in_range = np.arange(min(20, n_sta_day))

			ikeep_p = np.sort(np.random.choice(in_range, size=max(1, int(np.ceil(len(in_range) * 0.7))), replace=False))
			ikeep_s = np.sort(np.random.choice(in_range, size=max(1, int(np.ceil(len(in_range) * 0.7))), replace=False))

			P_sim = np.vstack([
				np.column_stack([trv_sim[ikeep_p, 0], ikeep_p, np.zeros((len(ikeep_p), 3))]),
				np.column_stack([trv_sim[ikeep_s, 1], ikeep_s, np.zeros((len(ikeep_s), 2)), np.ones((len(ikeep_s), 1))]),
			])
			if not use_phase_types:
				P_sim[:, 4] = 0.0

			try:
				subgraph_extractor.update_picks(P_sim, origin_bounds=(0.0, win_dur))
				if subgraph_mode == "static":
					sub_chk = subgraph_extractor.extract_static_window_features(static_topo=static_topo_day, t0=0.0)
				else:
					sub_chk = subgraph_extractor.extract_subgraph(
						t0=0.0, min_t=0.0, max_t=win_dur,
						min_src_score=dyn_min_src_score, min_pair_coh=dyn_min_pair_coh, debug=False,
					)

				n_prod = sub_chk["sta_to_src_val"].shape[0]
				n_act_src = len(sub_chk["active_node_3d"])
				n_act_sta = len(sub_chk["active_sta"])

				assert n_prod > 0, "Sanity check failed: empty product graph on simulated event"
				assert sub_chk["A_prod_sta_sta"].max() < n_prod, "A_prod_sta_sta index out of bounds"
				assert sub_chk["A_prod_src_src"].max() < n_prod, "A_prod_src_src index out of bounds"
				assert sub_chk["A_src_in_sta"][0].max() < n_act_sta, "A_src_in_sta station index out of bounds"
				assert sub_chk["A_src_in_sta"][1].max() < n_act_src, "A_src_in_sta source index out of bounds"

				tp_chk, ip_chk, _, _ = subgraph_extractor.remap_picks_to_subgraph(
					sub_chk,
					torch.as_tensor(P_sim[:, 0], dtype=torch.float32, device=device),
					torch.as_tensor(P_sim[:, 1], dtype=torch.long, device=device),
					torch.as_tensor(P_sim[:, 4], dtype=torch.long, device=device),
					trv_out_q=None,
				)
				assert len(tp_chk) > 0, "Sanity check failed: no remapped picks"
				assert ip_chk.min().item() >= 0 and ip_chk.max().item() < n_act_sta, (
					f"ip_chk out of bounds [0, {n_act_sta - 1}]: min={ip_chk.min().item()}, max={ip_chk.max().item()}"
				)

				if "sta_to_active" in sub_chk and sub_chk["sta_to_active"] is not None:
					expected_ip = sub_chk["sta_to_active"][torch.as_tensor(P_sim[:, 1], dtype=torch.long, device=device)]
					valid_expected = expected_ip[expected_ip >= 0]
					assert torch.equal(ip_chk.sort()[0], valid_expected.sort()[0]), (
						"Mismatch between remap_picks_to_subgraph output and sub['sta_to_active'][orig_ipick]!"
					)
					if chk_i == 0:
						print("--> Verified: remap_picks_to_subgraph already maps ipick to [0, active_sta-1]; stripping 'sta_to_active' before forward_subgraph.")

				# Reshape [N_prod, 4 * 3 * k_top] -> [N_prod, 4, 3, k_top]
				# axis 2: 0 = gauss_ch, 1 = sign_ch, 2 = val_ch (binary support within ±3 * scale_window * sig_t)
				prod_val_np = (
					sub_chk["sta_to_src_val"].cpu().numpy()
					if isinstance(sub_chk["sta_to_src_val"], torch.Tensor)
					else np.asarray(sub_chk["sta_to_src_val"])
				)
				prod_4d = prod_val_np.reshape(-1, 4, 3, subgraph_extractor.k_top)
				gauss_max = prod_4d[:, :, 0, :].max(axis=(1, 2))
				val_max = prod_4d[:, :, 2, :].max(axis=(1, 2))

				max_gauss_val = float(gauss_max.max())
				assert max_gauss_val > 0.5, f"Expected strong Gaussian feature activation (>0.5), got {max_gauss_val:.4f}"

				# Decode product node indices -> (global_src_idx, day_sta_idx, rel_origin_time)
				act_src = sub_chk["active_node_3d"].cpu().numpy() if isinstance(sub_chk["active_node_3d"], torch.Tensor) else np.asarray(sub_chk["active_node_3d"])
				act_sta = sub_chk["active_sta"].cpu().numpy() if isinstance(sub_chk["active_sta"], torch.Tensor) else np.asarray(sub_chk["active_sta"])
				act_t = sub_chk["active_time_rel"].cpu().numpy() if isinstance(sub_chk["active_time_rel"], torch.Tensor) else np.asarray(sub_chk["active_time_rel"])
				a_sis = sub_chk["A_src_in_sta"].cpu().numpy() if isinstance(sub_chk["A_src_in_sta"], torch.Tensor) else np.asarray(sub_chk["A_src_in_sta"])

				p_sta = act_sta[a_sis[0]]
				p_src = act_src[a_sis[1]]
				p_t = act_t[a_sis[1]]

				sig_in = float(subgraph_extractor.sig_t)
				dt_rast = float(subgraph_extractor.dt_raster)
				max_gauss_resid = 1.25 * sig_in + dt_rast  # exp(-0.5 * (1.18)^2) = 0.5
				max_support_resid = 3.0 * float(subgraph_extractor.scale_window) * sig_in + dt_rast

				# A) Check Gaussian match nodes (> 0.5) have a tightly aligned pick
				hi_gauss = np.where(gauss_max > 0.5)[0]
				check_g = hi_gauss[np.random.choice(len(hi_gauss), size=min(100, len(hi_gauss)), replace=False)]
				for h_idx in check_g:
					s_g, st_g, t0_cand = int(p_src[h_idx]), int(p_sta[h_idx]), float(p_t[h_idx])
					sta_picks = P_sim[P_sim[:, 1].astype(np.int64) == st_g, 0]
					assert len(sta_picks) > 0, f"Spurious Gaussian match on station {st_g} with zero picks!"
					min_dt = min(
						np.min(np.abs(sta_picks - (t0_cand + float(trv_all_3d[s_g, st_g, 0])))),
						np.min(np.abs(sta_picks - (t0_cand + float(trv_all_3d[s_g, st_g, 1])))),
					)
					assert min_dt <= max_gauss_resid, (
						f"Spurious Gaussian activation ({gauss_max[h_idx]:.3f}) at (src={s_g}, sta={st_g}, t0={t0_cand:.2f}s): "
						f"min_dt={min_dt:.2f}s > {max_gauss_resid:.2f}s (sig_t={sig_in:.2f}s)"
					)

				# B) Check binary validity nodes (val_ch > 0.5) have a pick within ±3 * scale_window * sig_t
				hi_val = np.where(val_max > 0.5)[0]
				check_v = hi_val[np.random.choice(len(hi_val), size=min(100, len(hi_val)), replace=False)]
				for h_idx in check_v:
					s_g, st_g, t0_cand = int(p_src[h_idx]), int(p_sta[h_idx]), float(p_t[h_idx])
					sta_picks = P_sim[P_sim[:, 1].astype(np.int64) == st_g, 0]
					assert len(sta_picks) > 0, f"Spurious val_ch=1 on station {st_g} with zero picks!"
					min_dt = min(
						np.min(np.abs(sta_picks - (t0_cand + float(trv_all_3d[s_g, st_g, 0])))),
						np.min(np.abs(sta_picks - (t0_cand + float(trv_all_3d[s_g, st_g, 1])))),
					)
					assert min_dt <= max_support_resid, (
						f"Spurious val_ch=1 at (src={s_g}, sta={st_g}, t0={t0_cand:.2f}s): "
						f"min_dt={min_dt:.2f}s > {max_support_resid:.2f}s"
					)

				print(
					f"[Sanity {chk_i+1}/{n_random_check}] n_prod={n_prod}, active_src={n_act_src}, "
					f"active_sta={n_act_sta}, max_gauss={max_gauss_val:.4f} (sig_t={sig_in:.1f}s)"
				)

			finally:
				# Restore full-day picks on extractor
				subgraph_extractor.update_picks(P, origin_bounds=(0.0, day_len))

	# -------------------------------------------------------------------------
	# One-Time Static Graph & Fixed SpaceTimeAttention Edge Caching
	# -------------------------------------------------------------------------
	use_cached_graph = (subgraph_mode == "static") and process_config.get("use_cached_graph", True)
	use_fixed_sta_edges = (subgraph_mode == "static") and process_config.get("use_fixed_sta_edges", True)
	# query_chunk_size = int(process_config.get("query_chunk_size", 16384))
	query_chunk_size = int(process_config.get("query_chunk_size", 65536 if device.type == "cuda" else 16384))

	mz_model.SpaceTimeAttention.use_fixed_edges = False
	mz_model.SpaceTimeAttention.fixed_edges = None
	mz_model.SpaceTimeAttention.edge_features = None
	if hasattr(mz_model, "_cached_prod_geom"):
		mz_model._cached_prod_geom = None

	
	use_coarse_query_mask = (subgraph_mode == "static") and bool(process_config.get("use_coarse_query_mask", False))
	coarse_query_thresh = float(process_config.get("coarse_query_thresh", min(0.05, 0.5 * thresh)))

	chunk_edge_cache = None
	full_sta_edge_table = None
	if subgraph_mode == "static" and (use_cached_graph or use_fixed_sta_edges):
		print("--> Caching static product graph adjacencies and SpaceTimeAttention edges...")
		subgraph_extractor.update_picks(P, origin_bounds=(0.0, win_dur))
		sub0 = subgraph_extractor.extract_static_window_features(static_topo=static_topo_day, t0=0.0)
		sub0 = {
			k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
			for k, v in sub0.items()
		}
		locs_use_0 = locs_cart_day_torch[sub0["active_sta"].long()]
		x_src_0 = X_3d_cart_torch[sub0["active_node_3d"].long()]

		if use_cached_graph:
			A_in_src_0 = (
				(sub0["A_prod_src_src"], sub0["A_prod_src_src_exp"])
				if (mz_model.use_expanded and sub0.get("A_prod_src_src_exp") is not None)
				else sub0["A_prod_src_src"]
			)
			A_src_0 = (
				(sub0["A_src_src"], sub0["A_src_src_exp"])
				if (mz_model.use_expanded and sub0.get("A_src_src_exp") is not None)
				else sub0["A_src_src"]
			)
			mz_model.set_adjacencies(
				A_in_sta=sub0["A_prod_sta_sta"],
				A_in_src=A_in_src_0,
				A_sta_sta=sub0["A_sta_sta"],
				A_src_src=sub0["A_src_src"],
				A_prod_src_src_edge_id=sub0["A_prod_src_src_edge_id"],
				A_src_in_edges=None,
				A_Lg_in_src=None,
				A_src_in_sta=sub0["A_src_in_sta"],
				A_src=A_src_0,
				A_edges_p=None,
				A_edges_s=None,
				dt_partition=None,
				tlatent=sub0["tlatent"],
				pos_loc=locs_use_0,
				pos_src=x_src_0,
			)

		if use_fixed_sta_edges:
			if use_coarse_query_mask:
				full_sta_edge_table = build_full_sta_edge_table(
					mz_model,
					X_query_cart,
					tq,
					x_src_0,
					sub0["active_time_rel"],
					build_chunk_size=query_chunk_size,
					k=k_spc_edges,
				)
				print(f"--> Precomputed full SpaceTimeAttention edge table for coarse screening (thresh={coarse_query_thresh:.4f})")
			else:
				chunk_edge_cache = build_chunked_sta_edge_cache(
					mz_model,
					X_query_cart,
					tq,
					x_src_0,
					sub0["active_time_rel"],
					chunk_size=query_chunk_size,
				)
				print(f"--> Precomputed SpaceTimeAttention fixed edges across {len(chunk_edge_cache)} query chunks")

	# -------------------------------------------------------------------------
	# Select Candidate Window Start Times (tsteps)
	# -------------------------------------------------------------------------
	if not process_known_events:
		times_need_l = np.copy(tsteps)
	else:
		srcs_known_times = np.copy(srcs_known[:, 3])
		target_t0 = np.clip(srcs_known_times - 0.5 * win_dur, 0.0, max(0.0, day_len - win_dur))
		tree_tsteps = cKDTree(tsteps.reshape(-1, 1))
		ip_nearest = tree_tsteps.query(target_t0.reshape(-1, 1))[1]
		base_t0 = tsteps[ip_nearest]
		offsets = np.arange(-step, step + 1e-6, step).reshape(1, -1)
		times_need_l = np.unique(
			np.clip((base_t0.reshape(-1, 1) + offsets).reshape(-1), 0.0, max(0.0, day_len - win_dur))
		)

	# Filter out quiescent windows with fewer than min_pick_window arrivals in [t0, t0 + win_dur + max_trv]
	skip_quiescent_intervals = True
	if skip_quiescent_intervals:
		min_pick_window = int(min_required_picks) if min_required_picks not in (False, None) else 1
		win_span_total = win_dur + max_trv
		lp_counts = arrivals_tree.query_ball_point(
			(times_need_l + 0.5 * win_span_total).reshape(-1, 1),
			r=0.5 * win_span_total,
			return_length=True,
		)
		times_need_l = times_need_l[np.asarray(lp_counts) >= min_pick_window]

		if len(times_need_l) == 0:
			print(f"No windows with >= {min_pick_window} picks (min_pick_window). Stopping processing.")
			continue

	n_batches = int(np.floor(len(times_need_l) / n_batch))
	times_need = [times_need_l[j * n_batch : (j + 1) * n_batch] for j in range(n_batches)]
	if n_batches * n_batch < len(times_need_l):
		times_need.append(times_need_l[n_batches * n_batch :])

	assert len(np.hstack(times_need)) == len(np.unique(np.hstack(times_need)))
	print(f"Processing {len(times_need_l)} active windows in {len(times_need)} batches")

	# -------------------------------------------------------------------------
	# Part 1: Continuous Time Processing (Cached Graph + Chunked Fixed-Edge Queries)
	# -------------------------------------------------------------------------
	tq_cpu = tq.cpu().numpy()
	X_query_cpu = np.copy(X_query)
	thresh_ratio = 2.5 / 3.0

	# 1-point dummy query to trigger forward_subgraph graph encoding without association
	# dummy_q_cart = X_query_cart[:1]
	# dummy_tq = tq[:1]

	Out_2_sparse = []
	st_process = time.time()

	# moi

	for n in range(len(times_need)):
		tsteps_slice = times_need[n]

		for i0 in range(len(tsteps_slice)):
			t0_win = float(tsteps_slice[i0])

			# 1. Extract staggered window features
			subgraph_extractor.update_picks(P, origin_bounds=(t0_win, t0_win + win_dur))
			if subgraph_mode == "static":
				sub = subgraph_extractor.extract_static_window_features(static_topo=static_topo_day, t0=t0_win)
			else:
				sub = subgraph_extractor.extract_subgraph(
					t0=t0_win, min_t=0.0, max_t=win_dur,
					min_src_score=dyn_min_src_score, min_pair_coh=dyn_min_pair_coh, debug=False,
				)

			if sub["sta_to_src_val"].shape[0] == 0:
				continue

			if not use_phase_types:
				sub["sta_to_src_val"][:, 12:] = 0.0
				sub["sta_to_src_mask"][:, 2:] = 0.0

			# 2. Remap active window picks to subgraph indices
			tp_s, ip_s, ph_s, _ = subgraph_extractor.remap_picks_to_subgraph(
				sub, tpick_all_t, ipick_all_t, phase_all_t, trv_out_q=None
			)
			if len(tp_s) == 0:
				continue

			valid_time_q = np.ones(len(tq_cpu), dtype=bool)
			if t0_win > 1e-3:
				valid_time_q &= tq_cpu >= t_pad
			if t0_win < (day_len - win_dur - 1e-3):
				valid_time_q &= tq_cpu <= (win_dur - t_pad)
			valid_time_q_t = torch.as_tensor(valid_time_q, device=device) if use_coarse_query_mask else None

			pred_q = evaluate_window_queries_chunked(
				mz_model=mz_model,
				sub=sub,
				locs_cart_day_torch=locs_cart_day_torch,
				X_3d_cart_torch=X_3d_cart_torch,
				tp_s=tp_s,
				ip_s=ip_s,
				ph_s=ph_s,
				X_query_cart=X_query_cart,
				tq=tq,
				chunk_size=query_chunk_size,
				use_cached_graph=use_cached_graph,
				chunk_edge_cache=chunk_edge_cache,
				use_coarse_query_mask=use_coarse_query_mask,
				full_sta_edge_table=full_sta_edge_table,
				coarse_thresh=coarse_query_thresh,
				valid_time_q_t=valid_time_q_t,
			)

			# Because full_src_idx[q] ALREADY holds the k nearest source nodes to query q,
			# a single gather checks whether ANY nearby source node exceeded coarse_thresh!
			# nbr_scores = y_direct[full_src_idx]  # [N_q, k_eff]
			# q_keep = torch.where((nbr_scores.max(dim=1).values > coarse_thresh) & valid_time_q_t)[0]

			# 5. Edge-aware interior time mask: allow [0, t_pad) on first window and (win_dur - t_pad, win_dur] on last window
			q_scores = pred_q[:, 0].cpu().numpy()
			# valid_time_q = np.ones(len(q_scores), dtype=bool)
			# if t0_win > 1e-3:
			# 	valid_time_q &= tq_cpu >= t_pad
			# if t0_win < (day_len - win_dur - 1e-3):
			# 	valid_time_q &= tq_cpu <= (win_dur - t_pad)

			ifind_thresh = np.where((q_scores > thresh * thresh_ratio) & valid_time_q)[0]
			if len(ifind_thresh) > 0:
				Out_2_sparse.append(
					np.column_stack([
						X_query_cpu[ifind_thresh, :3],
						tq_cpu[ifind_thresh] + t0_win,
						q_scores[ifind_thresh],
					])
				)

			max_q_val = float(q_scores[valid_time_q].max()) if np.any(valid_time_q) else 0.0
			if (n % 50 == 0 and i0 == 0) or (n % 5 == 0 and i0 == 0 and max_q_val > 0.075):
				suffix = " (Max value per window)" if n == 0 else ""
				print(f"{n} {i0} {max_q_val:0.2f}{suffix}")

	print(f"Continuous processing time {time.time() - st_process:0.4f}")

	
	############### ############### ############### ###############
		 ############### Local Peak Finding ###############
	############### ############### ############### ###############

	# -------------------------------------------------------------------------
	# Local Peak Finding (Stage 1 — Exact Warped 4D Ellipsoidal Metric)
	# -------------------------------------------------------------------------
	if len(Out_2_sparse) == 0:
		print("No threshold crossings found in continuous pass, finishing day.")
		continue

	Out_2_sparse = np.vstack(Out_2_sparse)
	isort = np.argsort(Out_2_sparse[:, 3])
	Out_2_sparse = Out_2_sparse[isort]

	# Project into the model's exact warped 3D space (handles spherical/global radial depth properly)
	out_cart_t = torch.as_tensor(ftrns1(Out_2_sparse[:, 0:3]), dtype=torch.float32, device=device)
	xyz_warped_t = warp_cart_ellipsoidal_torch(
		out_cart_t,
		rbest=mz_model.rbest,
		mn=mz_model.mn,
		depth_boost=mz_model.depth_boost * float(scale_depth_clustering),
		use_spherical=mz_model.use_spherical,
	)
	xyz_warped_np = xyz_warped_t.cpu().numpy()
	coords_norm = np.concatenate((xyz_warped_np / sp_win, Out_2_sparse[:, [3]] / tc_win), axis=1)

	gap_buffer = 1.1
	skip_isolated_nodes = False
	skip_low_degree_nodes = False

	time_diffs = np.diff(coords_norm[:, 3])
	gap_indices = np.where(time_diffs > gap_buffer)[0] + 1
	segments = np.split(np.arange(len(coords_norm)), gap_indices)

	srcs_l = []
	cnt_marching = 0
	mp = LocalMarching(device=device)

	for segment_indices in segments:
		if len(segment_indices) == 0:
			continue

		if len(segment_indices) == 1:
			if not skip_isolated_nodes:
				srcs_l.append(Out_2_sparse[segment_indices])
			continue

		tree = cKDTree(coords_norm[segment_indices])
		local_edges = tree.query_pairs(r=1.0, output_type="ndarray")

		if len(local_edges) > 0:
			N_seg = len(segment_indices)
			adj = csr_matrix((np.ones(len(local_edges)), (local_edges[:, 0], local_edges[:, 1])), shape=(N_seg, N_seg))
			n_comps, labels = connected_components(adj, directed=False)

			for i in range(n_comps):
				comp_mask = labels == i
				cluster_size = int(np.sum(comp_mask))

				if cluster_size == 1:
					if not skip_isolated_nodes:
						srcs_l.append(Out_2_sparse[segment_indices[comp_mask]])
					continue

				if cluster_size < 3 and skip_low_degree_nodes:
					continue

				idx_sub = segment_indices[comp_mask]
				refined = mp(
					Out_2_sparse[idx_sub],
					tc_win=tc_win,
					sp_win=sp_win,
					use_directed=True,
					xyz_precomputed=xyz_warped_t[idx_sub],
					metric="ellipsoid",
				)
				cnt_marching += 1

				if len(refined) > 0:
					srcs_l.append(refined)
		else:
			if not skip_isolated_nodes:
				srcs_l.append(Out_2_sparse[segment_indices])


	if len(srcs_l) == 0:
		print('No sources detected, finishing script')
		continue

	srcs = np.vstack(srcs_l)
	print('Detected %d initial local maxima (%d distinct Local Marchings) \n' % (srcs.shape[0], cnt_marching))
	srcs = srcs[np.argsort(srcs[:, 3])]
	if use_debug == True:
		matches = maximize_bipartite_assignment_wrapper(srcs_known, srcs, ftrns1, ftrns2, temporal_win = 5.0*src_t_kernel, spatial_win = 5.0*src_x_kernel)[0]
		print('\nInitial source detections'); check_matched_events(srcs_known, srcs, matches)
		
	
	# ## Set fixed edges to false
	# if use_fixed_edges == True:
	# 	assert(len(x_grid_ind_list) == 1)
	# 	for j in range(len(mz_list)):
	# 		mz_list[x_grid_ind_list[j]].SpaceTimeAttention.use_fixed_edges = False
	# 	# x_grid_ind = x_grid_ind_list[0]


	############### ############### ############### ###############
	   #########	   #########	   #########	   #########
	############### ############### ############### ###############


	trv_out_srcs = trv(torch.Tensor(locs_use).to(device), torch.Tensor(srcs[:,0:3]).to(device)).cpu().detach() # .cpu().detach().numpy() # + srcs[:,3].reshape(-1,1,1)
	trv_out_srcs_init1 = trv(torch.Tensor(locs_use).to(device), torch.Tensor(srcs[:,0:3]).to(device)).cpu().detach().numpy() + srcs[:,3].reshape(-1,1,1) # .cpu().detach().numpy() # + srcs[:,3].reshape(-1,1,1)
	print('Number sources (after first local marching): %d'%len(srcs))
	

		 ########### ########## ########### ###########
	########### ############### ############### ###############

	############### Part 2 : Sources Refined Query ###############
	
	############### ############### ############### ############
		 ########### ########## ########### ###########



	# -------------------------------------------------------------------------
	# Part 2: Sources Refined Query (Window-Grouped 2-Pass WGS84 Zoom + Edge Fallback)
	# -------------------------------------------------------------------------
	st_process = time.time()

	srcs_refined_l = []
	trv_out_srcs_l = []
	Out_p_save_l = []
	Out_s_save_l = []
	Save_picks = []
	lp_meta_l = []

	print(f"Begin sources refined ({len(srcs)} events)...")

	# Derive coarse grid spacing directly from the Stage-1 kernel-calibrated query grid
	dist_spc_grid = max(float(process_config.get("query_spatial_step_factor", 0.85)) * float(src_x_kernel), 1e3)
	dist_time_grid = float(t_slices[1] - t_slices[0]) if len(t_slices) > 1 else max(0.5 * float(src_t_kernel), 0.5)

	# Pass 1: Capture box overlapping Stage-1 grid spacing (isotropic in warped 4D metric)
	COVERAGE_FACTOR = 1.25
	pass1_x_m = max(dist_spc_grid * COVERAGE_FACTOR, 0.50 * src_x_kernel)
	pass1_z_m = pass1_x_m / max(float(depth_boost), 1e-6)
	pass1_t_s = max(dist_time_grid * COVERAGE_FACTOR, 0.50 * src_t_kernel)

	# Pass 2: High-resolution zoom box centered on Pass 1 peak (isotropic in warped 4D metric)
	zoom_frac = float(process_config.get("refine_zoom_frac", 0.35))
	pass2_x_m = zoom_frac * float(src_x_kernel)
	pass2_z_m = pass2_x_m / max(float(depth_boost), 1e-6)
	pass2_t_s = zoom_frac * float(src_t_kernel)

	# Calibrate sample counts once per run from 4D warped hyper-ellipsoid volume (V_4D = pi^2/2 * R_x^3 * R_t)
	refine_target_frac = float(process_config.get("refine_target_frac", 0.22))
	n_refine_min = int(process_config.get("n_refine_min", 4096))
	n_refine_max = int(process_config.get("n_refine_max", 25000))

	vol_ratio_pass1 = ((pass1_x_m / float(src_x_kernel)) ** 3) * (pass1_t_s / float(src_t_kernel))
	n_query_pass1 = int(np.clip(np.ceil(4.93 * vol_ratio_pass1 / (refine_target_frac ** 4)), n_refine_min, n_refine_max))
	n_query_pass2 = int(np.clip(np.ceil(4.93 / (refine_target_frac ** 4)), n_refine_min, n_refine_max))
	refine_chunk_size = min(max(n_query_pass1, n_query_pass2), query_chunk_size)
	locs_use_t = torch.as_tensor(locs_use, dtype=torch.float32, device=device)

	print(f"\nCalibrated 2-Pass Refinement (target frac={refine_target_frac:.2f}, effective res={refine_target_frac * zoom_frac:.3f} sigma):")
	print(f"  Pass 1: {n_query_pass1:,} pts | Box=({pass1_x_m/1e3:.2f} km, {pass1_z_m/1e3:.2f} km, {pass1_t_s:.2f} s)")
	print(f"  Pass 2: {n_query_pass2:,} pts | Zoom=({pass2_x_m/1e3:.2f} km, {pass2_z_m/1e3:.2f} km, {pass2_t_s:.2f} s)")

	# Ensure fixed STA edges are off so local swarm points compute exact 4D k-NN edges
	mz_model.SpaceTimeAttention.use_fixed_edges = False
	mz_model.SpaceTimeAttention.fixed_edges = None
	mz_model.SpaceTimeAttention.edge_features = None

	for m in mz_list:
		m.SpaceTimeAttention.use_fixed_edges = False
		m.SpaceTimeAttention.fixed_edges = None
		m.SpaceTimeAttention.edge_features = None

	# Group interior candidates by nearest Stage-1 window; route near-edge candidates to centered windows
	win_centers = tsteps + 0.5 * win_dur
	best_win_idx = np.argmin(np.abs(srcs[:, 3:4] - win_centers[None, :]), axis=1)
	win_to_src_indices = {}
	edge_cand_indices = []

	for n_idx, w_idx in enumerate(best_win_idx):
		t0_cand = float(tsteps[w_idx])
		t_rel = float(srcs[n_idx, 3] - t0_cand)
		near_win_edge = (t_rel < pass1_t_s and t0_cand > 1.0) or (
			t_rel > (win_dur - pass1_t_s) and (t0_cand + win_dur) < (day_len - 1.0)
		)
		if near_win_edge:
			edge_cand_indices.append(n_idx)
		else:
			win_to_src_indices.setdefault(int(w_idx), []).append(n_idx)

	refinement_batches = [(float(tsteps[w_idx]), win_to_src_indices[w_idx]) for w_idx in sorted(win_to_src_indices.keys())]
	for n_idx in edge_cand_indices:
		t0_centered = float(np.clip(srcs[n_idx, 3] - 0.5 * win_dur, 0.0, max(0.0, day_len - win_dur)))
		refinement_batches.append((t0_centered, [n_idx]))

	print(
		f"--> Grouped {len(srcs)} candidates into {len(win_to_src_indices)} Stage-1 windows "
		f"+ {len(edge_cand_indices)} centered edge windows"
	)

	# --- EDIT 1: Track grouped vs edge batches & debug flags ---
	n_cnt_srcs = 0
	debug_verified = False
	edge_debug_verified = False
	n_grouped_batches = len(win_to_src_indices)
	pass2_gate = max(0.75 * thresh, thresh - 0.15)

	tpick_all_f64 = tpick_all_t.to(torch.float64)
	pick_win_pad_pre = float(process_config.get("pick_win_pad_pre", 5.0)) # t_pad
	pick_win_pad_post = float(getattr(subgraph_extractor, "max_trv", 1200.0)) + 15.0

	# --- EDIT 2: Enumerate batches so `is_edge_win` is known ---
	for batch_idx, (t0_win, cand_indices) in enumerate(refinement_batches):
		is_edge_win = batch_idx >= n_grouped_batches
		n_cand_w = len(cand_indices)

		# --- 1. Extract Subgraph & Freeze Backbone ONCE for This Window ---
		subgraph_extractor.update_picks(P, origin_bounds=(t0_win, t0_win + win_dur))
		if subgraph_mode == "static":
			sub = subgraph_extractor.extract_static_window_features(static_topo=static_topo_day, t0=t0_win)
		else:
			sub = subgraph_extractor.extract_subgraph(
				t0=t0_win, min_t=0.0, max_t=win_dur,
				min_src_score=dyn_min_src_score, min_pair_coh=dyn_min_pair_coh, debug=False,
			)

		if sub["sta_to_src_val"].shape[0] == 0:
			continue

		if not use_phase_types:
			sub["sta_to_src_val"][:, 12:] = 0.0
			sub["sta_to_src_mask"][:, 2:] = 0.0

		# Slice global picks to the active window [t0_win - pre, t0_win + win_dur + post]
		win_pick_mask = (tpick_all_f64 >= (float(t0_win) - pick_win_pad_pre)) & (
			tpick_all_f64 <= (float(t0_win) + float(win_dur) + pick_win_pad_post)
		)
		win_pick_idx = torch.where(win_pick_mask)[0]
		if win_pick_idx.numel() == 0:
			continue

		tp_win_rel_t = (tpick_all_f64[win_pick_idx] - float(t0_win)).to(torch.float32)
		ip_win_t = ipick_all_t[win_pick_idx]
		ph_win_t = phase_all_t[win_pick_idx]

		tp_s, ip_s, ph_s, _ = subgraph_extractor.remap_picks_to_subgraph(
			sub, tp_win_rel_t, ip_win_t, ph_win_t, trv_out_q=None
		)
		if len(tp_s) == 0:
			continue

		sub_fwd = {
			k: (v.to(device, non_blocking=True) if (isinstance(v, torch.Tensor) and v.device != device) else v)
			for k, v in sub.items()
			if k != "sta_to_active"
		}

		# --- 2. Build Batched Pass-1 Swarms Across All Candidates in Window ---
		X_q1_list = []
		for n in cand_indices:
			base_src = srcs[n, 0:4]
			t_rel_base = float(np.clip(base_src[3] - t0_win, 0.0, win_dur))
			lat1, lon1, dep1, t1_rel = perturb_wgs84(
				base_lat_deg=np.full(n_query_pass1, base_src[0]),
				base_lon_deg=np.full(n_query_pass1, base_src[1]),
				base_depth_m=np.full(n_query_pass1, base_src[2]),
				base_t_s=np.full(n_query_pass1, t_rel_base),
				src_x_kernel_m=pass1_x_m,
				src_depth_kernel_m=pass1_z_m,
				src_t_kernel=pass1_t_s,
				lat_range=lat_range_extend,
				lon_range=lon_range_extend,
				depth_range=depth_range,
				win_dur=win_dur,
				is_global_lon=use_global,
				a=earth_radius,
				e=earth_e,
			)
			Xq = np.column_stack((lat1, lon1, dep1, t1_rel))
			Xq[0] = np.array([base_src[0], base_src[1], base_src[2], t_rel_base])  # Keep seed at index 0
			X_q1_list.append(Xq)

		X_q1_all = np.vstack(X_q1_list)  # [n_cand_w * n_query_pass1, 4]
		X_q1_cart = torch.as_tensor(ftrns1(X_q1_all[:, 0:3]), dtype=torch.float32, device=device)
		t_q1_rel = torch.as_tensor(X_q1_all[:, 3], dtype=torch.float32, device=device)

		n_tot_1 = len(X_q1_all)
		e0 = min(refine_chunk_size, n_tot_1)
		_, out0 = mz_model.forward_subgraph(
			sub=sub_fwd,
			locs_all_cart=locs_cart_day_torch,
			X_3d_cart=X_3d_cart_torch,
			tpick=tp_s,
			ipick=ip_s,
			phase_label=ph_s,
			x_query_cart=X_q1_cart[:e0],
			x_query_src_cart=X_q1_cart[:e0],
			t_query=t_q1_rel[:e0],
			tq_sample=t_q1_rel[:e0],
			trv_out_q=None,
			save_state=True,
			save_association_state=True,
			run_association=False,
			use_cached_graph=use_cached_graph,
		)

		chunks_1 = [out0]
		for c_start in range(e0, n_tot_1, refine_chunk_size):
			c_end = min(c_start + refine_chunk_size, n_tot_1)
			chunks_1.append(mz_model.forward_queries(X_q1_cart[c_start:c_end], t_q1_rel[c_start:c_end], train=False))

		vals_1 = torch.cat(chunks_1, dim=0).reshape(n_cand_w, n_query_pass1).cpu().numpy()
		idx1_per_cand = np.argmax(vals_1, axis=1)
		val1_per_cand = vals_1[np.arange(n_cand_w), idx1_per_cand]
		best1_per_cand = np.array([X_q1_list[k][idx1_per_cand[k]] for k in range(n_cand_w)])

		# --- 3. Batched Pass-2 Zoom Around Pass-1 Peaks (Reuses Frozen Backbone) ---
		zoom_mask = np.where(val1_per_cand >= pass2_gate)[0]
		best_final_per_cand = best1_per_cand.copy()
		max_val_per_cand = val1_per_cand.copy()

		if len(zoom_mask) > 0:
			X_q2_list = []
			for k in zoom_mask:
				b1 = best1_per_cand[k]
				lat2, lon2, dep2, t2_rel = perturb_wgs84(
					base_lat_deg=np.full(n_query_pass2, b1[0]),
					base_lon_deg=np.full(n_query_pass2, b1[1]),
					base_depth_m=np.full(n_query_pass2, b1[2]),
					base_t_s=np.full(n_query_pass2, b1[3]),
					src_x_kernel_m=pass2_x_m,
					src_depth_kernel_m=pass2_z_m,
					src_t_kernel=pass2_t_s,
					lat_range=lat_range_extend,
					lon_range=lon_range_extend,
					depth_range=depth_range,
					win_dur=win_dur,
					is_global_lon=use_global,
					a=earth_radius,
					e=earth_e,
				)
				Xq2 = np.column_stack((lat2, lon2, dep2, t2_rel))
				Xq2[0] = b1  # Anchor Pass 1 peak at index 0 so score is monotonically >= val1
				X_q2_list.append(Xq2)

			X_q2_all = np.vstack(X_q2_list)
			X_q2_cart = torch.as_tensor(ftrns1(X_q2_all[:, 0:3]), dtype=torch.float32, device=device)
			t_q2_rel = torch.as_tensor(X_q2_all[:, 3], dtype=torch.float32, device=device)

			chunks_2 = []
			for c_start in range(0, len(X_q2_all), refine_chunk_size):
				c_end = min(c_start + refine_chunk_size, len(X_q2_all))
				chunks_2.append(mz_model.forward_queries(X_q2_cart[c_start:c_end], t_q2_rel[c_start:c_end], train=False))

			vals_2 = torch.cat(chunks_2, dim=0).reshape(len(zoom_mask), n_query_pass2).cpu().numpy()
			idx2_sub = np.argmax(vals_2, axis=1)
			for sub_i, k in enumerate(zoom_mask):
				max_val_per_cand[k] = float(vals_2[sub_i, idx2_sub[sub_i]])
				best_final_per_cand[k] = X_q2_list[sub_i][idx2_sub[sub_i]]

		# --- 4. Store Refined Sources & Run Batched Phase Association Pass ---
		keep_cands = np.where(max_val_per_cand >= thresh)[0]
		if len(keep_cands) == 0:
			continue

		srcs_win = best_final_per_cand[keep_cands].copy()
		tq_win_rel = torch.as_tensor(srcs_win[:, 3], dtype=torch.float32, device=device)
		srcs_win[:, 3] += t0_win  # Absolute origin time (s)
		vals_win = max_val_per_cand[keep_cands]

		srcs_win_lla_t = torch.as_tensor(srcs_win[:, 0:3], dtype=torch.float32, device=device)
		trv_all_sta = trv(locs_use_t, srcs_win_lla_t).detach()  # [M_keep, N_sta_day, 2]
		active_sta_t = sub_fwd["active_sta"].long()
		trv_sub_sta = trv_all_sta[:, active_sta_t, :]  # [M_keep, N_act_sta, 2]
		X_save_cart = torch.as_tensor(ftrns1(srcs_win[:, 0:3]), dtype=torch.float32, device=device)

		assoc_out = mz_model.forward_src_queries(
			x_query_src_cart=X_save_cart,
			tq_sample=tq_win_rel,
			tpick=tp_s,
			ipick=ip_s,
			phase_label=ph_s,
			trv_out_q=trv_sub_sta,
		)
		arv_p_win = assoc_out[0][:, :, 0].cpu().numpy()
		arv_s_win = assoc_out[1][:, :, 0].cpu().numpy()

		# abs_tp_s_raw = tp_s.cpu().numpy().astype(np.float64) + float(t0_win)
		# orig_ip_s = active_sta_t[ip_s].cpu().numpy()
		# ph_s_np = ph_s.cpu().numpy()

		# # Snap to exact float64 timestamp in P (eliminates ~7.8 ms float32 round-trip jitter)
		# picks_meta_raw = np.column_stack([abs_tp_s_raw, orig_ip_s])
		# _, p_nn_idx = cKDTree(P[:, 0:2]).query(picks_meta_raw, k=1)
		# abs_tp_s = P[p_nn_idx, 0]


		# global_ip_s = global_sta_idx[orig_ip_s]
		# picks_meta_win = np.column_stack([abs_tp_s, global_ip_s])
		# lp_meta_win = np.column_stack([abs_tp_s, global_ip_s, ph_s_np])



		abs_tp_s_raw = tp_s.cpu().numpy().astype(np.float64) + float(t0_win)
		orig_ip_s = active_sta_t[ip_s].cpu().numpy()
		ph_s_np = ph_s.cpu().numpy()

		# Snap to exact float64 timestamp in P (P[:, 1] is local [0 .. len(locs)-1])
		picks_meta_raw = np.column_stack([abs_tp_s_raw, orig_ip_s])
		_, p_nn_idx = cKDTree(P[:, 0:2]).query(picks_meta_raw, k=1)
		abs_tp_s = P[p_nn_idx, 0]

		# Convert local station ID -> global station ID for Part 3 / perm_vec
		global_ip_s = global_sta_idx[orig_ip_s]
		picks_meta_win = np.column_stack([abs_tp_s, global_ip_s])
		lp_meta_win = np.column_stack([abs_tp_s, global_ip_s, ph_s_np])

		assert np.array_equal(perm_vec[global_ip_s], orig_ip_s), (
			"Round-trip mismatch: perm_vec[global_sta_idx[orig_ip_s]] != orig_ip_s"
		)


		# global_ip_s = global_sta_idx[orig_ip_s]  # Convert daily local station ID -> global station ID
		# picks_meta_win = np.column_stack([abs_tp_s, global_ip_s])
		# lp_meta_win = np.column_stack([abs_tp_s, global_ip_s, ph_s_np])

		# picks_meta_win = np.column_stack([abs_tp_s, orig_ip_s])
		# lp_meta_win = np.column_stack([abs_tp_s, orig_ip_s, ph_s_np])

		for m_i, k in enumerate(keep_cands):
			n_orig = cand_indices[k]
			src_max = srcs_win[m_i : m_i + 1]
			max_val = float(vals_win[m_i])

			srcs_refined_l.append(np.column_stack([src_max, [[max_val]]]))
			trv_out_srcs_l.append(trv_all_sta[m_i : m_i + 1].cpu())
			Out_p_save_l.append(arv_p_win[m_i])
			Out_s_save_l.append(arv_s_win[m_i])
			Save_picks.append(picks_meta_win)
			lp_meta_l.append(lp_meta_win)

			if n_cnt_srcs % 10 == 0:
				header_str = " [Offset (km), Vert. (km), Time (s), Val]" if (n_cnt_srcs == 0 or n_cnt_srcs % 500 == 0) else ""
				horiz_off_km = float(np.linalg.norm(ftrns1(src_max[:, 0:3]) - ftrns1(srcs[n_orig : n_orig + 1, 0:3]))) / 1000.0
				print(
					f"Located {n_cnt_srcs:3d} event: ({horiz_off_km: 7.3f}, "
					f"{(src_max[0, 2] - srcs[n_orig, 2]) / 1000.0: 7.3f}, "
					f"{src_max[0, 3] - srcs[n_orig, 3]: 7.3f}, "
					f"{max_val - srcs[n_orig, 4]: 7.3f}){header_str}"
				)
			n_cnt_srcs += 1

			# --- EDIT 3: Gated multi-point verification across grouped, edge, and periodic events ---
			should_check = use_debug and (
				(not debug_verified)
				or (is_edge_win and not edge_debug_verified)
				or (n_cnt_srcs % 25 == 0)
			)
			if should_check:
				debug_verified = True
				if is_edge_win:
					edge_debug_verified = True

				full_check = mz_model.forward_subgraph(
					sub=sub_fwd,
					locs_all_cart=locs_cart_day_torch,
					X_3d_cart=X_3d_cart_torch,
					tpick=tp_s,
					ipick=ip_s,
					phase_label=ph_s,
					x_query_cart=X_save_cart[m_i : m_i + 1],
					x_query_src_cart=X_save_cart[m_i : m_i + 1],
					t_query=tq_win_rel[m_i : m_i + 1],
					tq_sample=tq_win_rel[m_i : m_i + 1],
					trv_out_q=trv_sub_sta[m_i : m_i + 1],
					return_null=True,
					save_state=False,
					run_association=True,
					use_cached_graph=use_cached_graph,
				)
				p_diff = float(np.max(np.abs(arv_p_win[m_i] - full_check[2][0, :, 0].cpu().numpy())))
				s_diff = float(np.max(np.abs(arv_s_win[m_i] - full_check[3][0, :, 0].cpu().numpy())))
				assert p_diff < 1e-3 and s_diff < 1e-3, (
					f"Cached assoc mismatch (event {n_cnt_srcs}, edge={is_edge_win}): dP={p_diff:.2e}, dS={s_diff:.2e}"
				)

				# Verify raw pre-snap station IDs match identically (0) and float32 round-trip drift is < 20 ms
				sta_diff = np.max(np.abs(P[p_nn_idx, 1] - orig_ip_s))
				time_diff = np.max(np.abs(P[p_nn_idx, 0] - abs_tp_s_raw))
				if not (sta_diff == 0 and time_diff < 2e-2):
					bad = np.where((P[p_nn_idx, 1] != orig_ip_s) | (np.abs(P[p_nn_idx, 0] - abs_tp_s_raw) >= 2e-2))[0][0]
					print(
						f"DEBUG MISMATCH at t0_win={t0_win}: tp_s[bad]={tp_s[bad].item():.4f}, "
						f"abs_tp_s_raw[bad]={abs_tp_s_raw[bad]:.4f}, ip_s[bad]={ip_s[bad].item()}, "
						f"orig_ip_s[bad]={orig_ip_s[bad]}, nearest P={P[p_nn_idx[bad]]}"
					)

				assert sta_diff == 0 and time_diff < 2e-2, (
					f"Pick alignment mismatch (event {n_cnt_srcs}, edge={is_edge_win}): "
					f"max sta_diff={sta_diff}, max time_diff={time_diff:.4f} s"
				)
				print(
					f"[Verify #{n_cnt_srcs} | edge={is_edge_win}] Assoc exact (dP={p_diff:.2e}, dS={s_diff:.2e}) "
					f"& picks OK (max raw dt={time_diff*1e3:.2f} ms)"
				)

	# -------------------------------------------------
	# Part 2b: Remove Duplicate Sources Refined Query 
	# -------------------------------------------------

	## Remove duplicate events

	if len(srcs_refined_l) > 0:
		srcs_refined = np.vstack(srcs_refined_l)
		iarg_sort = np.argsort(srcs_refined[:, 3])
		srcs_refined = srcs_refined[iarg_sort]
		trv_out_srcs_l = [trv_out_srcs_l[j] for j in iarg_sort]
		Out_p_save_l = [Out_p_save_l[j] for j in iarg_sort]
		Out_s_save_l = [Out_s_save_l[j] for j in iarg_sort]
		lp_meta_l = [lp_meta_l[j] for j in iarg_sort]
		Save_picks = [Save_picks[j] for j in iarg_sort]
	else:
		srcs_refined = np.empty((0, 5))  # lat, lon, depth, time, score
		trv_out_srcs_l, Out_p_save_l, Out_s_save_l, lp_meta_l, Save_picks = [], [], [], [], []

	if use_debug and len(srcs_refined) > 0:
		matches = maximize_bipartite_assignment_wrapper(
			srcs_known, srcs_refined, ftrns1, ftrns2, temporal_win=5.0 * src_t_kernel, spatial_win=5.0 * src_x_kernel
		)[0]
		print("\nSrcs refined (initial):")
		check_matched_events(srcs_known, srcs_refined, matches)

	# -------------------------------------------------------------------------
	# Remove Merged (Exact Warped 4D Ellipsoidal Connected Components + LocalMarching)
	# -------------------------------------------------------------------------
	ip_retained = []
	if len(srcs_refined) > 0:
		ref_cart_t = torch.as_tensor(ftrns1(srcs_refined[:, 0:3]), dtype=torch.float32, device=device)
		ref_warped_t = warp_cart_ellipsoidal_torch(
			ref_cart_t,
			rbest=mz_model.rbest,
			mn=mz_model.mn,
			depth_boost=mz_model.depth_boost * float(scale_depth_clustering),
			use_spherical=mz_model.use_spherical,
		)
		ref_warped_np = ref_warped_t.cpu().numpy()
		coords_norm_ref = np.concatenate((ref_warped_np / sp_win, srcs_refined[:, [3]] / tc_win), axis=1)

		gap_buffer = 1.1
		time_diffs = np.diff(coords_norm_ref[:, 3])
		gap_indices = np.where(time_diffs > gap_buffer)[0] + 1
		segments = np.split(np.arange(len(coords_norm_ref)), gap_indices)

		mp = LocalMarching(device=device)
		for segment_indices in segments:
			if len(segment_indices) == 0:
				continue
			if len(segment_indices) == 1:
				ip_retained.append(int(segment_indices[0]))
				continue

			tree = cKDTree(coords_norm_ref[segment_indices])
			local_edges = tree.query_pairs(r=1.0, output_type="ndarray")

			if len(local_edges) > 0:
				n_seg = len(segment_indices)
				adj = csr_matrix((np.ones(len(local_edges)), (local_edges[:, 0], local_edges[:, 1])), shape=(n_seg, n_seg))
				n_comps, labels = connected_components(adj, directed=False)

				for c_id in range(n_comps):
					comp_mask = labels == c_id
					idx_sub = segment_indices[comp_mask]
					if len(idx_sub) == 1:
						ip_retained.append(int(idx_sub[0]))
						continue

					res_mp = mp(
						srcs_refined[idx_sub],
						tc_win=tc_win,
						sp_win=sp_win,
						use_directed=True,
						return_indices=True,
						xyz_precomputed=ref_warped_t[idx_sub],
						metric="ellipsoid",
					)
					# Handle both (peaks, local_idx) tuple return and direct index/array return
					local_idx = res_mp[1] if isinstance(res_mp, tuple) else np.argmax(srcs_refined[idx_sub, 4], keepdims=True)
					ip_retained.extend(idx_sub[np.asarray(local_idx, dtype=np.int64)].tolist())
			else:
				ip_retained.extend(segment_indices.tolist())

		ip_retained = np.array(sorted(set(ip_retained)), dtype=np.int64)
		srcs_refined = srcs_refined[ip_retained]
		Out_p_save = [Out_p_save_l[i] for i in ip_retained]
		Out_s_save = [Out_s_save_l[i] for i in ip_retained]
		lp_meta = [lp_meta_l[i] for i in ip_retained]
		Save_picks = [Save_picks[i] for i in ip_retained]
		trv_out_srcs_l = [trv_out_srcs_l[i] for i in ip_retained]
	else:
		Out_p_save, Out_s_save, lp_meta, Save_picks, trv_out_srcs_l = [], [], [], [], []

	if use_debug and len(srcs_refined) > 0:
		matches = maximize_bipartite_assignment_wrapper(
			srcs_known, srcs_refined, ftrns1, ftrns2, temporal_win=5.0 * src_t_kernel, spatial_win=5.0 * src_x_kernel
		)[0]
		print("\nSrcs refined (merged):")
		check_matched_events(srcs_known, srcs_refined, matches)

	# Sort chronologically and assemble precomputed travel-time tensor
	print("Begin competitive assignment")
	if len(srcs_refined) > 0:
		iargsort = np.argsort(srcs_refined[:, 3])
		srcs_refined = srcs_refined[iargsort]
		Out_p_save = [Out_p_save[i] for i in iargsort]
		Out_s_save = [Out_s_save[i] for i in iargsort]
		Save_picks = [Save_picks[i] for i in iargsort]
		lp_meta = [lp_meta[i] for i in iargsort]
		trv_out_srcs_l = [trv_out_srcs_l[i] for i in iargsort]

		trv_out_srcs = torch.cat(trv_out_srcs_l, dim=0)  # [N_merged, N_sta_day, 2]
		trv_out_srcs_init2 = trv_out_srcs.numpy() + srcs_refined[:, 3].reshape(-1, 1, 1)
	else:
		trv_out_srcs = torch.empty((0, len(locs_use), 2), dtype=torch.float32)
		trv_out_srcs_init2 = np.empty((0, len(locs_use), 2), dtype=np.float64)

	print("Number sources (after sources refined and second local marching): %d (Time %0.4f)" % (len(srcs_refined), (time.time() - st_process)))





		 ########### ########## ########### ###########
	########### ############### ############### ###############

		########### Part 3 : Competitive Assignment ##########
	
	############### ############### ############### ############
		 ########### ########## ########### ###########

	n_skipped = 0
	cnt_false = 0
	cnt_false1 = 0
	n_remove = 0
	ikeep = None

	st_process = time.time()
	repeat_iters = 4 ## Repeat competitive assignment to allow recovering picks assigned to removed events


	srcs_refined_all = np.copy(srcs_refined)
	Out_p_save_all = list(Out_p_save)
	Out_s_save_all = list(Out_s_save)
	Save_picks_all = list(Save_picks)
	lp_meta_all = list(lp_meta)
	trv_out_srcs_all = list(trv_out_srcs_l)


	alive_mask = np.ones(len(srcs_refined_all), dtype=bool)
	prev_pick_signatures = None


	if len(srcs_refined_all) > 0:
		with torch.no_grad():
			trv_all_candidates = compute_travel_times(
				trv, locs_use, [srcs_refined_all[:, 0:3]], device=device
			)[0]  # shape: (N_all, N_locs_use, 2)
	else:
		trv_all_candidates = np.empty((0, locs_use.shape[0], 2), dtype=np.float32)


	srcs_trv = np.empty((0, 4), dtype=np.float64)
	del_arv_p = np.empty((0,), dtype=int)
	del_arv_s = np.empty((0,), dtype=int)
	cnt_p = np.empty((0,), dtype=int)
	cnt_s = np.empty((0,), dtype=int)
	Picks_P, Picks_S, Picks_P_perm, Picks_S_perm = [], [], [], []
	res_p, res_s = [], []
	rms = np.empty((0,), dtype=np.float64)
	srcs_sigma = np.empty((0,), dtype=np.float64)
	srcs_sigma_scaled = np.empty((0,), dtype=np.float64)
	srcs_dxyz = np.empty((0, 3), dtype=np.float64)
	srcs_dxyz_scaled = np.empty((0, 3), dtype=np.float64)
	srcs_dgeo = np.empty((0, 3), dtype=np.float64)
	srcs_dgeo_scaled = np.empty((0, 3), dtype=np.float64)
	srcs_dt0 = np.empty((0,), dtype=np.float64)
	srcs_dt0_scaled = np.empty((0,), dtype=np.float64)
	srcs_ellip_axes = np.empty((0, 3), dtype=np.float64)
	srcs_ellip_axes_scaled = np.empty((0, 3), dtype=np.float64)
	srcs_ellip_vectors = np.empty((0, 3, 3), dtype=np.float64)


	for inc_repeat in range(repeat_iters):

		print("Begin competitive assignment (iteration %d)" % (inc_repeat + 1))


		alive_indices = np.where(alive_mask)[0]
		if len(alive_indices) == 0:
			print("No alive candidate sources remaining.")
			srcs_refined = np.empty((0, 5), dtype=np.float64)
			srcs_trv = np.empty((0, 4), dtype=np.float64)
			break

		srcs_refined = srcs_refined_all[alive_indices]
		Out_p_save = [Out_p_save_all[idx] for idx in alive_indices]
		Out_s_save = [Out_s_save_all[idx] for idx in alive_indices]
		Save_picks = [Save_picks_all[idx] for idx in alive_indices]
		lp_meta = [lp_meta_all[idx] for idx in alive_indices]
		trv_out_srcs_l = [trv_out_srcs_all[idx] for idx in alive_indices]


		use_expanded_competitive_assignment = True
		if use_expanded_competitive_assignment == True:

			Assigned_picks = []
			Picks_P = []
			Picks_S = []
			Picks_P_perm = []
			Picks_S_perm = []
			# Out_save = []

			## Implement CA, so that is runs over disjoint sets of "nearby" sources.
			## Rather than individually, for each source.

			# ## Find overlapping events (events with shared pick assignments)
			# all_picks = np.vstack(lp_meta) # [:,0:2] # np.vstack([Save_picks[i] for i in range(len(Save_picks))])

			non_empty_meta = [m for m in lp_meta if len(m) > 0]
			if len(non_empty_meta) == 0:
				print("No candidate picks collected for association.")
				srcs_refined = np.empty((0, 5), dtype=np.float64)
				srcs_trv = np.empty((0, 4), dtype=np.float64)
				break

			all_picks = np.vstack(non_empty_meta)

			unique_picks = np.unique(all_picks, axis = 0)

			# ip_sort_unique = np.lexsort((unique_picks[:,0], unique_picks[:,1])) # sort by station
			ip_sort_unique = np.lexsort((unique_picks[:,1], unique_picks[:,0])) # sort by time
			unique_picks = unique_picks[ip_sort_unique]
			len_unique_picks = len(unique_picks)

			tree_picks_unique_select = cKDTree(unique_picks[:,0:2])

			matched_src_arrival_indices = []
			matched_src_arrival_indices_p = []
			matched_src_arrival_indices_s = []

			# min_picks = 4

			for i in range(len(lp_meta)):

				if len(lp_meta[i]) == 0:
					continue

				## Does this reference absolute source indices?
				## If so need to map to the subset of sliced sources

				matched_arv_indices_val = tree_picks_unique_select.query(lp_meta[i][:,0:2])
				assert(matched_arv_indices_val[0].max() == 0)
				matched_arv_indices = matched_arv_indices_val[1]

				ifind_p = np.where(Out_p_save[i] > thresh_assoc)[0]
				ifind_s = np.where(Out_s_save[i] > thresh_assoc)[0]
				assert(len(Out_p_save[i]) == len(Out_s_save[i]))

				# Check for minimum number of picks, otherwise, skip source
				if ((len(ifind_p) + len(ifind_s)) >= min_required_picks)*(len(set(lp_meta[i][ifind_p,1].astype('int')).union(lp_meta[i][ifind_s,1].astype('int'))) >= min_required_sta):

					ifind = np.unique(np.concatenate((ifind_p, ifind_s), axis = 0)) # Create combined set of indices

					## concatenate both p and s likelihoods and edges for all of ifind, so that the dense matrices extracted for each
					## disconnected component are the same size.

					## First row is arrival indices, second row are src indices
					# if len(ifind_p) > 0:
					# matched_src_arrival_indices_p.append(np.concatenate((matched_arv_indices[ifind_p].reshape(1,-1), i*np.ones(len(ifind_p)).reshape(1,-1), Out_p_save[i][ifind_p].reshape(1,-1)), axis = 0))
					matched_src_arrival_indices_p.append(np.concatenate((matched_arv_indices[ifind].reshape(1,-1), i*np.ones(len(ifind)).reshape(1,-1), Out_p_save[i][ifind].reshape(1,-1)), axis = 0))

					# if len(ifind_s) > 0:
					# matched_src_arrival_indices_s.append(np.concatenate((matched_arv_indices[ifind_s].reshape(1,-1), i*np.ones(len(ifind_s)).reshape(1,-1), Out_s_save[i][ifind_s].reshape(1,-1)), axis = 0))
					matched_src_arrival_indices_s.append(np.concatenate((matched_arv_indices[ifind].reshape(1,-1), i*np.ones(len(ifind)).reshape(1,-1), Out_s_save[i][ifind].reshape(1,-1)), axis = 0))

					matched_src_arrival_indices.append(np.concatenate((matched_arv_indices[ifind].reshape(1,-1), i*np.ones(len(ifind)).reshape(1,-1), np.concatenate((Out_p_save[i][ifind].reshape(1,-1), Out_s_save[i][ifind].reshape(1,-1)), axis = 0).max(0, keepdims = True)), axis = 0))

			## From this, we may not have memory issues with competitive assignment. If so,
			## can still reduce the size of disjoint groups.

			if len(matched_src_arrival_indices) == 0: 
				print('No sources detected')
				srcs_refined = np.empty((0, 5), dtype=np.float64)
				srcs_trv = np.empty((0, 4), dtype=np.float64)
				break

			matched_src_arrival_indices = np.hstack(matched_src_arrival_indices)
			matched_src_arrival_indices_p = np.hstack(matched_src_arrival_indices_p)
			matched_src_arrival_indices_s = np.hstack(matched_src_arrival_indices_s)

			## Convert to linear graph, find disconected components, apply CA

			w_edges = np.concatenate((matched_src_arrival_indices[0,:][None,:], matched_src_arrival_indices[1,:][None,:] + len_unique_picks, matched_src_arrival_indices[2,:].reshape(1,-1)), axis = 0)
			wp_edges = np.concatenate((matched_src_arrival_indices_p[0,:][None,:], matched_src_arrival_indices_p[1,:][None,:] + len_unique_picks, matched_src_arrival_indices_p[2,:].reshape(1,-1)), axis = 0)
			ws_edges = np.concatenate((matched_src_arrival_indices_s[0,:][None,:], matched_src_arrival_indices_s[1,:][None,:] + len_unique_picks, matched_src_arrival_indices_s[2,:].reshape(1,-1)), axis = 0)
			assert(np.abs(wp_edges[0:2,:] - ws_edges[0:2,:]).max() == 0)

			## w_edges: first row are unique arrival indices
			## w_edges: second row are unique src indices (with index 0 being the len(unique_picks))

			## Need to combined wp and ws graphs
			G_nx = nx.Graph()
			G_nx.add_weighted_edges_from(w_edges.T)
			G_nx.add_weighted_edges_from(w_edges[np.array([1,0,2]),:].T)

			Gp_nx = nx.Graph()
			Gp_nx.add_weighted_edges_from(wp_edges.T)
			Gp_nx.add_weighted_edges_from(wp_edges[np.array([1,0,2]),:].T)

			Gs_nx = nx.Graph()
			Gs_nx.add_weighted_edges_from(ws_edges.T)
			Gs_nx.add_weighted_edges_from(ws_edges[np.array([1,0,2]),:].T)

			discon_components = list(nx.connected_components(G_nx))
			discon_components = [np.sort(np.array(list(discon_components[i])).astype('int')) for i in range(len(discon_components))]

			finish_splits = False
			max_sources = 80 # 15 ## per competitive assignment run
			max_splits = 50
			num_splits = 0
			while finish_splits == False:

				remove_edges_from = []

				discon_components = list(nx.connected_components(G_nx))
				discon_components = [np.sort(np.array(list(discon_components[i])).astype('int')) for i in range(len(discon_components))]

				## Should the below line really use a where function? It seems like this is a "where" on a scalar velue everytime, so it is guarenteed to evaluate as 1
				len_discon = np.array([len(np.where(discon_components[j] > (len_unique_picks - 1))[0]) for j in range(len(discon_components))])
				print('Number discon components: %d \n'%(len(len_discon)))
				print('Number large discon components: %d \n'%(len(np.where(len_discon > max_sources)[0])))
				print('Largest discon component: %d \n'%(max(len_discon)))

				if (len(np.where(len_discon > max_sources)[0]) == 0) or (num_splits > max_splits):
					finish_splits = True
					continue

				print('Beginning split step %d'%num_splits)

				for i in range(len(discon_components)):

					subset_edges = G_nx.subgraph(discon_components[i])
					adj_matrix = nx.adjacency_matrix(subset_edges, nodelist = discon_components[i]).toarray() # nodelist = np.arange(len(discon_components[i]))).toarray()

					subset_edges = Gp_nx.subgraph(discon_components[i])
					adj_matrix_p = nx.adjacency_matrix(subset_edges, nodelist = discon_components[i]).toarray() # nodelist = np.arange(len(discon_components[i]))).toarray()

					subset_edges = Gs_nx.subgraph(discon_components[i])
					adj_matrix_s = nx.adjacency_matrix(subset_edges, nodelist = discon_components[i]).toarray() # nodelist = np.arange(len(discon_components[i]))).toarray()

					# ifind_matched_inds = tree_srcs.query(w_edges[0:2,discon_components[i]].T)[1]

					## Apply CA to the subset of sources/picks in a disconnected component
					ifind_src_inds = np.where(discon_components[i] > (len_unique_picks - 1))[0]
					ifind_arv_inds = np.delete(np.arange(len(discon_components[i])), ifind_src_inds, axis = 0)

					arv_ind_slice = np.sort(discon_components[i][ifind_arv_inds])
					arv_src_slice = np.sort(discon_components[i][ifind_src_inds]) - len_unique_picks
					len_arv_slice = len(arv_ind_slice)

					tpick = unique_picks[arv_ind_slice,0]
					ipick = unique_picks[arv_ind_slice,1].astype('int')

					if len(ifind_src_inds) <= max_sources:

						pass

					elif len(ifind_src_inds) > max_sources:

						## Create a source-source index graph, based on how much they "share" arrivals. Then find min-cut on this graph,
						## to seperate sources. Modify the discon_components so the sources are split.

						w_slice = adj_matrix[len_arv_slice::,0:len_arv_slice] # np.zeros((len(arv_src_slice), len(arv_ind_slice)))
						wp_slice = adj_matrix_p[len_arv_slice::,0:len_arv_slice] # np.zeros((len(arv_src_slice), len(arv_ind_slice)))
						ws_slice = adj_matrix_s[len_arv_slice::,0:len_arv_slice] # np.zeros((len(arv_src_slice), len(arv_ind_slice)))

						isource, iarv = np.where(w_slice > thresh_assoc)
						tree_src_ind = cKDTree(isource.reshape(-1,1)) ## all sources should appear here
						# lp_src_ind = tree_src_ind.query_ball_point(np.sort(np.unique(isource)).reshape(-1,1), r = 0)
						lp_src_ind = tree_src_ind.query_ball_point(np.arange(len(ifind_src_inds)).reshape(-1,1), r = 0)

						assert(len(np.sort(np.unique(isource))) == len(ifind_src_inds))

						## Note: could concievably use MCL on these graphs, just like in original association application.
						## May want to use MCL even on the original source-time graphs as well.
						
						w_src_adj = np.zeros((len(ifind_src_inds), len(ifind_src_inds)))

						for j in range(len(ifind_src_inds)):
							for k in range(len(ifind_src_inds)):
								if j == k:
									continue
								if (len(lp_src_ind[j]) > 0)*(len(lp_src_ind[k]) > 0):
									w_src_adj[j,k] = len(list(set(iarv[lp_src_ind[j]]).intersection(iarv[lp_src_ind[k]])))

						## Simply split sources into groups of two (need to make sure this rarely cuts off indidual sources)
						clusters = SpectralClustering(n_clusters = 2, affinity = 'precomputed').fit_predict(w_src_adj)

						i1, i2 = np.where(clusters == 0)[0], np.where(clusters == 1)[0]

						## Optimize all (union) of picks between split sources, so can determine which edges (between arrivals and sources) to delete
						## This should `trim' the source-arrival graphs and increase amount of disconnected components.

						# min_time1, min_time2 = srcs_refined[ifind_src_inds[i1],3].min(), srcs_refined[ifind_src_inds[i2],3].min()
						min_time1, min_time2 = srcs_refined[arv_src_slice[i1],3].min(), srcs_refined[arv_src_slice[i2],3].min()

						if min_time1 <= min_time2:
							# cutset = nx.minimum_edge_cut(g_src, s = max(i1), t = min(i2))
							pass
						else:
							i3 = np.copy(i1)
							i1 = np.copy(i2)
							i2 = np.copy(i3)

						## Instead of cut-set, find all sources that "link" across the two groups. Use these as reference sources.
						## In bad cases, could this set also be too big?
						cutset_left = []
						cutset_right = []
						for j in range(len(i1)):
							cutset_right.append(i2[np.where(w_src_adj[i1[j],i2] > 0)[0]])
						for j in range(len(i2)):
							cutset_left.append(i1[np.where(w_src_adj[i2[j],i1] > 0)[0]])

						if len(cutset_left) == 0 or len(cutset_right) == 0:
							continue
						cutset_left = np.unique(np.hstack(cutset_left))
						cutset_right = np.unique(np.hstack(cutset_right))

						cutset_left = np.unique(np.hstack(cutset_left))	
						cutset_right = np.unique(np.hstack(cutset_right))	
						cutset = np.unique(np.concatenate((cutset_left, cutset_right), axis = 0))

						## Extract the arrival-source weights from w_edges for these nodes
						## Then "take max value" of these picks across these sources
						## Then use CA to maximize assignment of picks to either "distinct"
						## cluster. Then remove those arrival attachements from the full graph
						## for the cluster the picks arn't assigned too. Then, do this for all
						## disconnected graphs, update the disconnected components, and iterate
						## until all graphs are less than or equal to maximum size.

						# cutset = np.array(list(cutset)).astype('int')
						unique_src_inds = np.sort(np.unique(cutset.reshape(-1,1))).astype('int')
						arv_indices_sliced = np.where(w_slice[unique_src_inds,:].max(0) > thresh_assoc)[0]

						arv_weights_p_cluster_1 = wp_slice[np.unique(cutset_left).astype('int').reshape(-1,1), arv_indices_sliced.reshape(1,-1)].max(0).reshape(1,-1)
						arv_weights_s_cluster_1 = ws_slice[np.unique(cutset_left).astype('int').reshape(-1,1), arv_indices_sliced.reshape(1,-1)].max(0).reshape(1,-1)

						arv_weights_p_cluster_2 = wp_slice[np.unique(cutset_right).astype('int').reshape(-1,1), arv_indices_sliced.reshape(1,-1)].max(0).reshape(1,-1)
						arv_weights_s_cluster_2 = ws_slice[np.unique(cutset_right).astype('int').reshape(-1,1), arv_indices_sliced.reshape(1,-1)].max(0).reshape(1,-1)

						arv_weights_p = np.concatenate((arv_weights_p_cluster_1, arv_weights_p_cluster_2), axis = 0)
						arv_weights_s = np.concatenate((arv_weights_s_cluster_1, arv_weights_s_cluster_2), axis = 0)

						## Now: use competitive assignment to optimize pick assignments to either cluster (use a cost on sources, or no?)
						# assignment_picks, srcs_active_picks = competitive_assignment_split([arv_weights_p, arv_weights_s], ipick[arv_indices_sliced], 1.0) ## force 1 source?
						# assignment_picks, srcs_active_picks = competitive_assignment_split_fast([arv_weights_p, arv_weights_s], ipick[arv_indices_sliced], 0.0) ## force 1 source?
						# assignment_picks, srcs_active_picks = competitive_assignment_split_fast([arv_weights_p, arv_weights_s], ipick[arv_indices_sliced], 0.0)
						assignment_picks, srcs_active_picks = competitive_assignment_split_fast(
							[arv_weights_p, arv_weights_s], min_val=thresh_assoc
						)

						node_all_arrivals = arv_ind_slice[arv_indices_sliced]

						if len(assignment_picks) > 0:
							assign_picks_1 = np.unique(np.hstack(assignment_picks[0]))
						else:
							assign_picks_1 = np.array([])

						## Cut these arrivals from sources in group 1
						node_src_1 = arv_src_slice[cutset_left] + len_unique_picks
						node_arrival_1_del = np.delete(node_all_arrivals, assign_picks_1, axis = 0)
						node_arrival_1_repeat = np.repeat(node_arrival_1_del, len(node_src_1), axis = 0)
						node_src_1_repeat = np.tile(node_src_1, len(node_arrival_1_del))
						remove_edges_from.append(np.concatenate((node_arrival_1_repeat.reshape(1,-1), node_src_1_repeat.reshape(1,-1)), axis = 0))

						if len(assignment_picks) > 1:
							assign_picks_2 = np.unique(np.hstack(assignment_picks[1]))
							# node_arrival_2 = arv_ind_slice[arv_indices_sliced[assign_picks_2]]
						else:
							# node_arrival_2 = np.array([])
							assign_picks_2 = np.array([])

						node_src_2 = arv_src_slice[cutset_right] + len_unique_picks
						node_arrival_2_del = np.delete(node_all_arrivals, assign_picks_2, axis = 0)
						node_arrival_2_repeat = np.repeat(node_arrival_2_del, len(node_src_2), axis = 0)
						node_src_2_repeat = np.tile(node_src_2, len(node_arrival_2_del))
						remove_edges_from.append(np.concatenate((node_arrival_2_repeat.reshape(1,-1), node_src_2_repeat.reshape(1,-1)), axis = 0))

						print('%d %d %d'%(len(arv_ind_slice), sum(clusters == 0), sum(clusters == 1)))

				if len(remove_edges_from) > 0:
					remove_edges_from = np.hstack(remove_edges_from)
					remove_edges_from = np.concatenate((remove_edges_from, np.flip(remove_edges_from, axis = 0)), axis = 1)

					G_nx.remove_edges_from(remove_edges_from.T)
					Gp_nx.remove_edges_from(remove_edges_from.T)
					Gs_nx.remove_edges_from(remove_edges_from.T)

				num_splits = num_splits + 1

			srcs_retained = []
			ind_srcs_retained = []
			cnt_src = 0

			for i in range(len(discon_components)):

				## Need to check that each subgraph and sets of edges are for same combinations of source-arrivals,
				## for all three graphs.

				subset_edges = G_nx.subgraph(discon_components[i])
				adj_matrix = nx.adjacency_matrix(subset_edges, nodelist = discon_components[i]).toarray() # nodelist = np.arange(len(discon_components[i]))).toarray()

				subset_edges = Gp_nx.subgraph(discon_components[i])
				adj_matrix_p = nx.adjacency_matrix(subset_edges, nodelist = discon_components[i]).toarray() # nodelist = np.arange(len(discon_components[i]))).toarray()

				subset_edges = Gs_nx.subgraph(discon_components[i])
				adj_matrix_s = nx.adjacency_matrix(subset_edges, nodelist = discon_components[i]).toarray() # nodelist = np.arange(len(discon_components[i]))).toarray()

				## Apply CA to the subset of sources/picks in a disconnected component
				ifind_src_inds = np.where(discon_components[i] > (len_unique_picks - 1))[0]
				ifind_arv_inds = np.delete(np.arange(len(discon_components[i])), ifind_src_inds, axis = 0)

				arv_ind_slice = np.sort(discon_components[i][ifind_arv_inds])
				arv_src_slice = np.sort(discon_components[i][ifind_src_inds]) - len_unique_picks
				len_arv_slice = len(arv_ind_slice)

				wp_slice = adj_matrix_p[len_arv_slice::,0:len_arv_slice] # np.zeros((len(arv_src_slice), len(arv_ind_slice)))
				ws_slice = adj_matrix_s[len_arv_slice::,0:len_arv_slice] # np.zeros((len(arv_src_slice), len(arv_ind_slice)))
				
				tpick = unique_picks[arv_ind_slice,0]
				ipick = unique_picks[arv_ind_slice,1].astype('int')

				## Now do assignments, on the stacked association predictions (over grids)
				if (len(ipick) == 0) or (len(arv_src_slice) == 0):
					continue

				# thresh_assoc = 0.125
				wp_slice[wp_slice <= thresh_assoc] = 0.0
				ws_slice[ws_slice <= thresh_assoc] = 0.0
				wp_slice_init = np.copy(wp_slice)
				ws_slice_init = np.copy(ws_slice)
				

				use_modified_weights = True
				if use_modified_weights == True:
					scale_weights = 0.2
					wp_slice[wp_slice > 0] = wp_slice[wp_slice > 0]*scale_weights + 1.0
					ws_slice[ws_slice > 0] = ws_slice[ws_slice > 0]*scale_weights + 1.0
					cost_value = 1.0*min_required_picks


				restrict = []
				if len(wp_slice) > 1:
					thresh_restrict = 0.5
					for jj in range(len(wp_slice)):
						ifind_p = np.where(wp_slice[jj,:] > 0)[0]
						ifind_s = np.where(ws_slice[jj,:] > 0)[0]
						vec_w = np.concatenate((wp_slice[jj,ifind_p], ws_slice[jj,ifind_s]), axis = 0)
						norm_vec_w = np.linalg.norm(vec_w)
						for kk in range(len(wp_slice)):
							if (jj == kk) or (norm_vec_w == 0): continue
							vec_w1 = np.concatenate((wp_slice[kk,ifind_p], ws_slice[kk,ifind_s]), axis = 0)
							norm_vec_w1 = np.linalg.norm(vec_w1)
							if norm_vec_w1 == 0: continue
							pairwise_similarity = np.dot(vec_w, vec_w1)/(norm_vec_w*norm_vec_w1)
							if pairwise_similarity > thresh_restrict:
								restrict.append(np.array([jj, kk]))


				use_restrict_trv_times = True
				if use_restrict_trv_times == True and len(wp_slice) > 1:
					global_comp_srcs = alive_indices[arv_src_slice]
					trv_out_srcs_pairs = (
						trv_all_candidates[global_comp_srcs]
						+ srcs_refined[arv_src_slice][:, 3].reshape(-1, 1, 1)
					)

					for jj in range(len(wp_slice)):
						for kk in range(jj + 1, len(ws_slice)):
							ifind_p = np.unique(np.concatenate((np.where(wp_slice[jj, :] > 0)[0], np.where(wp_slice[kk, :] > 0)[0])))
							ifind_s = np.unique(np.concatenate((np.where(ws_slice[jj, :] > 0)[0], np.where(ws_slice[kk, :] > 0)[0])))

							# Map global station indices in unique_picks -> locs_use indices via perm_vec
							sta_p_use = perm_vec[unique_picks[arv_ind_slice][ifind_p, 1].astype(int)]
							sta_s_use = perm_vec[unique_picks[arv_ind_slice][ifind_s, 1].astype(int)]
							sta_p_use = sta_p_use[sta_p_use >= 0]
							sta_s_use = sta_s_use[sta_s_use >= 0]

							n_total = len(sta_p_use) + len(sta_s_use)
							if n_total == 0:
								continue

							trv_vec1 = np.concatenate((trv_out_srcs_pairs[jj, sta_p_use, 0], trv_out_srcs_pairs[jj, sta_s_use, 1]))
							trv_vec2 = np.concatenate((trv_out_srcs_pairs[kk, sta_p_use, 0], trv_out_srcs_pairs[kk, sta_s_use, 1]))

							rms_residual = np.linalg.norm(trv_vec1 - trv_vec2) / np.sqrt(n_total)

							if rms_residual < 1.5 * kernel_sig_t:
								restrict.append(np.array([jj, kk]))
								restrict.append(np.array([kk, jj]))


				if len(restrict) == 0: restrict = None

				if use_restrict == True:
					assignments1, srcs_active1 = competitive_assignment_sparse([wp_slice, ws_slice], ipick, cost_value) ## force 1 source?
					assignments, srcs_active = competitive_assignment_sparse([wp_slice, ws_slice], ipick, cost_value, restrict = restrict) ## force 1 source?
				else:
					assignments, srcs_active = competitive_assignment_sparse([wp_slice, ws_slice], ipick, cost_value) ## force 1 source?
					assignments1, srcs_active1 = competitive_assignment_sparse([wp_slice, ws_slice], ipick, cost_value, restrict = restrict) ## force 1 source?

				n_remove += (len(srcs_active) - len(srcs_active1)) #  if inc_repeat == (repeat_iters - 1) else 0


				if len(srcs_active) > 0:
					for j in range(len(srcs_active)):
						srcs_retained.append(srcs_refined[arv_src_slice[srcs_active[j]]].reshape(1,-1))
						ind_srcs_retained.append(arv_src_slice[srcs_active[j]])

						wp_val = wp_slice_init[srcs_active[j], assignments[j][0]]
						ws_val = ws_slice_init[srcs_active[j], assignments[j][1]]
						
						p_assign = np.concatenate((unique_picks[arv_ind_slice[assignments[j][0]],:], cnt_src*np.ones(len(assignments[j][0])).reshape(-1,1), wp_val.reshape(-1,1)), axis = 1) ## Note: could concatenate ip_picks, if desired here, so all picks in Picks_P lists know the index of the absolute pick index.
						s_assign = np.concatenate((unique_picks[arv_ind_slice[assignments[j][1]],:], cnt_src*np.ones(len(assignments[j][1])).reshape(-1,1), ws_val.reshape(-1,1)), axis = 1)
						p_assign_perm = np.copy(p_assign)
						s_assign_perm = np.copy(s_assign)
						p_assign_perm[:,1] = perm_vec[p_assign_perm[:,1].astype('int')]
						s_assign_perm[:,1] = perm_vec[s_assign_perm[:,1].astype('int')]
						Picks_P.append(p_assign)
						Picks_S.append(s_assign)
						Picks_P_perm.append(p_assign_perm)
						Picks_S_perm.append(s_assign_perm)
						# ind_srcs_retain.append(arv_src_slice[srcs_active[j]])

						assert p_assign_perm[:, 1].min() >= 0 and p_assign_perm[:, 1].max() < len(locs_use), (
							f"Picks_P_perm out of local bounds [0, {len(locs_use)-1}]"
						)
						assert np.array_equal(global_sta_idx[p_assign_perm[:, 1].astype(int)], p_assign[:, 1].astype(int)), (
							"Mismatch between Picks_P (global) and Picks_P_perm (local)"
						)

						cnt_src += 1

				print('%d : %d of %d'%(i, len(srcs_active), len(arv_src_slice)))

			if len(srcs_retained) == 0:
				print('No events left after competitive assignment (e.g., cost is too high w.r.t. amount of available picks)')
				srcs_refined = np.empty((0, 5), dtype=np.float64)
				srcs_trv = np.empty((0, 4), dtype=np.float64)
				break
			
			srcs_refined = np.vstack(srcs_retained)
			ind_srcs_retained = np.hstack(ind_srcs_retained)
			# ind_srcs_retain = np.hstack(ind_srcs_retain)

			## Find unique set of arrival indices, write to subset of matrix weights
			## for wp and ws.

			## Then solve CA. Need to scale weights so that: (i). Primarily, the cost is related to the number
			## of picks per event, and (ii). It still identifies "good" fit and "bad" fit source-arrival pairs,
			## based on the source-arrival weights.

		print('Number sources (after competitive assignment): %d (Time %0.4f)'%(len(srcs_refined), time.time() - st_process))

		if use_debug == True:
			matches = maximize_bipartite_assignment_wrapper(srcs_known, srcs_refined, ftrns1, ftrns2, temporal_win = 5.0*src_t_kernel, spatial_win = 5.0*src_x_kernel)[0]
			print('\nPost competitive assignment [%d]:'%inc_repeat); check_matched_events(srcs_known, srcs_refined, matches)
			

			 ########### ########## ########### ###########
		########### ############### ############### ###############

			########### Part 4 : Location ##########
		
		############### ############### ############### ############
			 ########### ########## ########### ###########

		## Add quality check on location offset w.r.t. true source
		## Also add search window around initial source
		## Also suppress display
		## Check mutation amount
		## Check population amount

		st_process = time.time()
		srcs_trv, srcs_sigma = [], []
		del_arv_p, del_arv_s = [], []
		iwhere_cnts = np.zeros(0)
		torch.set_grad_enabled(False)


		Out_p_save = [Out_p_save[i] for i in ind_srcs_retained]
		Out_s_save = [Out_s_save[i] for i in ind_srcs_retained]
		Save_picks = [Save_picks[i] for i in ind_srcs_retained]
		lp_meta = [lp_meta[i] for i in ind_srcs_retained]
		trv_out_srcs_l = [trv_out_srcs_l[i] for i in ind_srcs_retained]


		use_overwrite_locations = False
		if (use_overwrite_locations == True) and (inc_repeat == (repeat_iters - 1)) and (inc_repeat > 0):

			## Check if any current pick sets are same as a previously located event
			len_p_picks = np.array([len(Picks_P[j]) for j in range(len(Picks_P))])
			len_s_picks = np.array([len(Picks_S[j]) for j in range(len(Picks_S))])
			id_picks = [
				np.concatenate((
					Picks_P[j][np.argsort(Picks_P[j][:, 0]), 0:2], 
					Picks_S[j][np.argsort(Picks_S[j][:, 0]), 0:2]
				), axis=0) for j in range(len(Picks_P))
			]

			# 2D search tree on (P_count, S_count)
			tree_cnts = cKDTree(np.concatenate((len_p_picks_.reshape(-1, 1), len_s_picks_.reshape(-1, 1)), axis=1))
			query_cnts = tree_cnts.query_ball_point(np.concatenate((len_p_picks.reshape(-1, 1), len_s_picks.reshape(-1, 1)), axis=1), r=0)
			
			# Initial candidate list with non-empty count matches
			candidate_indices = np.where([len(q) > 0 for q in query_cnts])[0]

			iwhere_cnts = []
			imatched_ind = []

			for k in candidate_indices:
				target_picks = id_picks[k]
				
				# Evaluate each candidate returned by the KD-Tree query
				for cand_idx in query_cnts[k]:
					cand_picks = id_picks_[cand_idx]
					
					# Verify shape equality and compare values
					if cand_picks.shape == target_picks.shape:
						max_diff = np.abs(cand_picks - target_picks).max()
						if max_diff < 1e-2:
							iwhere_cnts.append(k)
							imatched_ind.append(cand_idx)
							break  # Found exact matching event, move to next k

			iwhere_cnts = np.array(iwhere_cnts, dtype=int)
			imatched_ind = np.array(imatched_ind, dtype=int)

			if len(imatched_ind) > 0:
				src_matched = np.copy(src_location_[imatched_ind])



		use_batched_locations = True

		if use_batched_locations == False:

			print('Removing this branch')
			assert(use_batched_locations == True)

		else:

			# ==============================================================================
			# BATCHED LOOP REPLACEMENT (CONDITIONAL 2-PASS DE + UNIFIED QC)
			# ==============================================================================

			num_srcs = srcs_refined.shape[0]
			# n_skipped = 0

			avg_p = np.mean([len(p) for p in Picks_P]) if len(Picks_P) > 0 else 0
			avg_s = np.mean([len(s) for s in Picks_S]) if len(Picks_S) > 0 else 0

			MAX_BATCH_SIZE = 2000

			# MAX_BATCH_SIZE = estimate_optimal_batch_size(
			# 	trv_pairwise1, 
			# 	avg_stations_per_event=(avg_p + avg_s), 
			# 	de_pop_size=1500, # 75
			# 	target_vram_fraction=0.65
			# )
			print(f"Dynamically configured MAX_BATCH_SIZE: {min(MAX_BATCH_SIZE, num_srcs)}")

			def run_batched_de_in_chunks(event_list, bounds_min, bounds_max, use_path_sigma=False, chunk_size=500):
				all_de_results = []
				for start_idx in range(0, len(event_list), chunk_size):
					chunk = event_list[start_idx : start_idx + chunk_size]
					chunk_results = apply_batched_differential_evolution_location(
						trv_pairwise, chunk, bounds_min, bounds_max, popsize = 1500, use_path_sigma=use_path_sigma,
						device=device # surface_profile=surface_profile
					)
					all_de_results.extend(chunk_results)
				return all_de_results

			# --- Phase 1: Construct Input Objects for Pass 1 DE ---
			event_data_pass1 = []
			event_map_pass1 = []

			for i in range(num_srcs):
				arv_p, ind_p = np.copy(Picks_P_perm[i][:, 0]), np.copy(Picks_P_perm[i][:, 1].astype(int))
				arv_s, ind_s = np.copy(Picks_S_perm[i][:, 0]), np.copy(Picks_S_perm[i][:, 1].astype(int))
				ind_unique = np.unique(np.concatenate((ind_p, ind_s)))

				if len(ind_unique) == 0:
					event_map_pass1.append({'valid': False, 'orig_idx': i})
					continue

				perm_vec_ = -1 * np.ones(locs_use.shape[0], dtype=int)
				perm_vec_[ind_unique] = np.arange(len(ind_unique))
				locs_slice = locs_use[ind_unique]

				overwrite_val = ((inc_repeat == (repeat_iters - 1)) and (inc_repeat > 0) and 
								 (use_overwrite_locations is True) and (i in iwhere_cnts))

				if overwrite_val:
					xmle_ov = src_matched[np.where(i == iwhere_cnts)[0][0]]
					event_map_pass1.append({
						'valid': True, 'overwrite': True, 'orig_idx': i,
						'xmle': xmle_ov[0:3].flatten(), 'origin': float(xmle_ov[3]),
						'arv_p': arv_p, 'ind_p': ind_p, 'arv_s': arv_s, 'ind_s': ind_s
					})
				else:
					t0_ref = srcs_refined[i, 3]
					event_data_pass1.append({
						'arv_p': arv_p - t0_ref, 'ind_p': perm_vec_[ind_p],
						'arv_s': arv_s - t0_ref, 'ind_s': perm_vec_[ind_s],
						'locs': locs_slice
					})
					event_map_pass1.append({
						'valid': True, 'overwrite': False, 'orig_idx': i, 't0_ref': t0_ref,
						'batch_de_idx': len(event_data_pass1) - 1,
						'arv_p': arv_p, 'ind_p': ind_p, 'ind_p_slice': perm_vec_[ind_p],
						'arv_s': arv_s, 'ind_s': ind_s, 'ind_s_slice': perm_vec_[ind_s],
						'locs_slice': locs_slice
					})

			time_bound = [-3 * src_t_kernel, 3 * src_t_kernel]
			bounds_min = [lat_range_extend[0], lon_range_extend[0], depth_range[0], time_bound[0]]
			bounds_max = [lat_range_extend[1], lon_range_extend[1], depth_range[1], time_bound[1]]

			# --- Phase 2: Execute Pass 1 DE ---
			if len(event_data_pass1) > 0:
				de_results_pass1 = run_batched_de_in_chunks(
					event_data_pass1, bounds_min, bounds_max, 
					use_path_sigma=use_path_sigma, chunk_size=MAX_BATCH_SIZE
				)

			# --- Phase 3: QC & Conditional Pass 2 Preparation ---
			del_arv_p_dict, del_arv_s_dict = {}, {}
			final_locations = {}
			event_data_pass2 = []
			event_map_pass2 = []

			for item in event_map_pass1:
				i = item['orig_idx']
				if not item['valid']:
					del_arv_p_dict[i] = del_arv_s_dict[i] = 0
					continue

				if item['overwrite']:
					final_locations[i] = (item['xmle'], item['origin'], [], [])
					del_arv_p_dict[i] = del_arv_s_dict[i] = 0
					continue

				de_res = de_results_pass1[item['batch_de_idx']]
				xmle, origin = de_res[0].flatten(), float(item['t0_ref'] + de_res[1])
				skipped_p, skipped_s = de_res[3], de_res[4]

				if use_offset_quality_control:
					ref_seed_coords = srcs_refined[i, 0:3].reshape(1, -1)
					offset_dist = np.linalg.norm(
						ftrns1(xmle.reshape(1, -1)) - ftrns1(ref_seed_coords), axis=1
					)[0]

					if offset_dist > (offset_ratio_quality_control * src_x_kernel):
						n_skipped += 1
						final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
						del_arv_p_dict[i] = del_arv_s_dict[i] = 0
						continue

				if np.isnan(xmle).any():
					final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
					del_arv_p_dict[i] = del_arv_s_dict[i] = 0
					continue

				# Compute Residuals for Pass 1 Location
				locs_gpu = torch.as_tensor(item['locs_slice'], dtype=torch.float32, device=device)
				src_gpu = torch.as_tensor(xmle.reshape(1, 3), dtype=torch.float32, device=device)
				pred_out = trv(locs_gpu, src_gpu).cpu().detach().numpy() + origin

				res_p = pred_out[0, item['ind_p_slice'], 0] - item['arv_p']
				res_s = pred_out[0, item['ind_s_slice'], 1] - item['arv_s']

				skipped_p_arr = np.array(skipped_p, dtype=int) if len(skipped_p) > 0 else np.array([], dtype=int)
				skipped_s_arr = np.array(skipped_s, dtype=int) if len(skipped_s) > 0 else np.array([], dtype=int)
				
				qc_p_ind = np.array([], dtype=int)
				qc_s_ind = np.array([], dtype=int)

				if use_quality_check:
					tval_p = np.maximum(pred_out[0, item['ind_p_slice'], 0] - origin, 0.01)
					tval_s = np.maximum(pred_out[0, item['ind_s_slice'], 1] - origin, 0.01)

					qc_mask_p = (np.abs(res_p / tval_p) > max_relative_error) & (np.abs(res_p) > min_time_buffer)
					qc_mask_s = (np.abs(res_s / tval_s) > max_relative_error) & (np.abs(res_s) > min_time_buffer)

					qc_p_ind = np.where(qc_mask_p)[0]
					qc_s_ind = np.where(qc_mask_s)[0]

				idel_p = np.unique(np.concatenate((skipped_p_arr, qc_p_ind))).astype(int) if (len(skipped_p_arr) + len(qc_p_ind)) > 0 else np.array([], dtype=int)
				idel_s = np.unique(np.concatenate((skipped_s_arr, qc_s_ind))).astype(int) if (len(skipped_s_arr) + len(qc_s_ind)) > 0 else np.array([], dtype=int)

				del_arv_p_dict[i] = len(idel_p)
				del_arv_s_dict[i] = len(idel_s)

				arv_p_clean = np.delete(item['arv_p'], idel_p, axis=0) if len(idel_p) > 0 else item['arv_p']
				ind_p_clean = np.delete(item['ind_p'], idel_p, axis=0) if len(idel_p) > 0 else item['ind_p']
				arv_s_clean = np.delete(item['arv_s'], idel_s, axis=0) if len(idel_s) > 0 else item['arv_s']
				ind_s_clean = np.delete(item['ind_s'], idel_s, axis=0) if len(idel_s) > 0 else item['ind_s']

				surviving_sta = np.unique(np.concatenate((ind_p_clean, ind_s_clean)))
				if (min_required_picks is not False) and (min_required_sta is not False):
					if (len(surviving_sta) == 0) or ((len(arv_p_clean) + len(arv_s_clean)) < min_required_picks) or (len(surviving_sta) < min_required_sta):
						final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
						continue
				elif len(surviving_sta) == 0:
					final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
					continue

				# CONDITIONAL PASS 2 CHECK
				qc_dropped_active_p = not set(qc_p_ind).issubset(skipped_p_arr) if len(qc_p_ind) > 0 else False
				qc_dropped_active_s = not set(qc_s_ind).issubset(skipped_s_arr) if len(qc_s_ind) > 0 else False

				if qc_dropped_active_p or qc_dropped_active_s:

					# print('Adding this')
					final_locations[i] = (xmle, origin, skipped_p, skipped_s)

					perm_vec_new = -1 * np.ones(locs_use.shape[0], dtype=int)
					perm_vec_new[surviving_sta] = np.arange(len(surviving_sta))
					
					event_data_pass2.append({
						'arv_p': arv_p_clean - item['t0_ref'], 'ind_p': perm_vec_new[ind_p_clean],
						'arv_s': arv_s_clean - item['t0_ref'], 'ind_s': perm_vec_new[ind_s_clean],
						'locs': locs_use[surviving_sta]
					})
					event_map_pass2.append({
						'orig_idx': i, 't0_ref': item['t0_ref'], 'batch_de_idx': len(event_data_pass2) - 1,
						'idel_p': idel_p, 'idel_s': idel_s
					})
				else:
					if len(idel_p) > 0:
						Picks_P[i] = np.delete(Picks_P[i], idel_p, axis=0)
						Picks_P_perm[i] = np.delete(Picks_P_perm[i], idel_p, axis=0)
					if len(idel_s) > 0:
						Picks_S[i] = np.delete(Picks_S[i], idel_s, axis=0)
						Picks_S_perm[i] = np.delete(Picks_S_perm[i], idel_s, axis=0)
					
					final_locations[i] = (xmle, origin, skipped_p, skipped_s)

			# --- Phase 4: Execute Pass 2 DE (Only for needed events) ---
			if len(event_data_pass2) > 0:
				de_results_pass2 = run_batched_de_in_chunks(
					event_data_pass2, bounds_min, bounds_max, 
					use_path_sigma=use_path_sigma, chunk_size=MAX_BATCH_SIZE
				)


				# Why len(Picks_P[i]) doesn't equal len(item['arv_p']):

				for item in event_map_pass2:
					i = item['orig_idx']
					de_res = de_results_pass2[item['batch_de_idx']]
					xmle, origin = de_res[0].flatten(), float(item['t0_ref'] + de_res[1])

					if use_offset_quality_control:
						ref_seed_coords = srcs_refined[i, 0:3].reshape(1, -1)
						offset_dist = np.linalg.norm(
							ftrns1(xmle.reshape(1, -1)) - ftrns1(ref_seed_coords), axis=1
						)[0]

						if offset_dist > (offset_ratio_quality_control * src_x_kernel):
							n_skipped += 1
							final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
							continue

					pass2_skipped_p = np.array(de_res[3], dtype=int) if len(de_res[3]) > 0 else np.array([], dtype=int)
					pass2_skipped_s = np.array(de_res[4], dtype=int) if len(de_res[4]) > 0 else np.array([], dtype=int)

					# Single-Pass Index Remapping for P & S Phases
					combined_del_p = list(item['idel_p'])
					if len(pass2_skipped_p) > 0:
						surviving_orig_p = np.delete(np.arange(len(Picks_P[i])), item['idel_p'])
						combined_del_p.extend(surviving_orig_p[pass2_skipped_p])

					combined_del_s = list(item['idel_s'])
					if len(pass2_skipped_s) > 0:
						surviving_orig_s = np.delete(np.arange(len(Picks_S[i])), item['idel_s'])
						combined_del_s.extend(surviving_orig_s[pass2_skipped_s])

					combined_del_p = np.unique(combined_del_p).astype(int) if len(combined_del_p) > 0 else np.array([], dtype=int)
					combined_del_s = np.unique(combined_del_s).astype(int) if len(combined_del_s) > 0 else np.array([], dtype=int)


					# Check if Pass 2 destroyed minimum required picks/stations
					rem_p_cnt = len(Picks_P[i]) - len(combined_del_p)
					rem_s_cnt = len(Picks_S[i]) - len(combined_del_s)
					# surviving_sta_rem = np.array([len(np.unique(np.concatenate((Picks_P[i][:,1], Picks_S[i][:,1]), axis = 0))) for i in range(len(Picks_P))])
					# surviving_sta_rem = len(np.unique(np.concatenate((Picks_P[i][:,1], Picks_S[i][:,1]), axis = 0))) # for i in range(len(Picks_P))])


					# if ((min_required_picks is not False) and ((rem_p_cnt + rem_s_cnt) < min_required_picks)):  # or ((min_required_sta is not False) and (surviving_sta_rem < min_required_sta)):
					# 	final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
					# 	continue

					rem_p_sta = np.delete(Picks_P_perm[i][:, 1], combined_del_p) if len(combined_del_p) > 0 else Picks_P_perm[i][:, 1]
					rem_s_sta = np.delete(Picks_S_perm[i][:, 1], combined_del_s) if len(combined_del_s) > 0 else Picks_S_perm[i][:, 1]
					surviving_sta_rem = len(np.unique(np.concatenate((rem_p_sta, rem_s_sta))))

					if ((min_required_picks is not False) and ((rem_p_cnt + rem_s_cnt) < min_required_picks)) or (
						(min_required_sta is not False) and (surviving_sta_rem < min_required_sta)
					):
						final_locations[i] = (np.nan * np.ones(3), np.nan, [], [])
						continue


					if len(combined_del_p) > 0:
						Picks_P[i] = np.delete(Picks_P[i], combined_del_p, axis=0)
						Picks_P_perm[i] = np.delete(Picks_P_perm[i], combined_del_p, axis=0)
					if len(combined_del_s) > 0:
						Picks_S[i] = np.delete(Picks_S[i], combined_del_s, axis=0)
						Picks_S_perm[i] = np.delete(Picks_S_perm[i], combined_del_s, axis=0)

					del_arv_p_dict[i] += len(pass2_skipped_p)
					del_arv_s_dict[i] += len(pass2_skipped_s)

					final_locations[i] = (xmle, origin, de_res[3], de_res[4])


			# --- Phase 5: Final Aggregation ---
			srcs_trv = []
			del_arv_p = []
			del_arv_s = []

			for i in range(num_srcs):
				del_arv_p.append(del_arv_p_dict.get(i, 0))
				del_arv_s.append(del_arv_s_dict.get(i, 0))

				if i in final_locations and not np.isnan(final_locations[i][0]).any():
					xmle, origin, _, _ = final_locations[i]
					srcs_trv.append(np.hstack([xmle.reshape(1, 3), np.array([[origin]])]))
				else:
					srcs_trv.append(np.nan * np.ones((1, 4)))


		srcs_trv = np.vstack(srcs_trv)
		del_arv_p = np.array(del_arv_p, dtype=int)
		del_arv_s = np.array(del_arv_s, dtype=int)
		del_arv_p_init = np.copy(del_arv_p)
		del_arv_s_init = np.copy(del_arv_s)
		
		assert(len(srcs_trv) == len(del_arv_p))
		assert(len(srcs_trv) == len(del_arv_s))
		assert(len(srcs_trv) == len(Picks_P))
		assert(len(srcs_trv) == len(Picks_S))
		assert(len(srcs_trv) == len(Picks_P_perm))
		assert(len(srcs_trv) == len(Picks_S_perm))
		assert(len(srcs_trv) == len(srcs_refined))
		assert(len(srcs_trv) == len(ind_srcs_retained))

		print('Number sources (after travel time locations and quality control): %d (Time %0.4f)' % 
			  (len(np.where(np.isfinite(srcs_trv[:, 0]))[0]), time.time() - st_process))
		
		if use_debug:
			matches = maximize_bipartite_assignment_wrapper(
				srcs_known, srcs_trv[np.where(np.isfinite(srcs_trv[:,0]))[0]], 
				ftrns1, ftrns2, temporal_win=5.0*src_t_kernel, spatial_win=5.0*src_x_kernel
			)[0]
			print(f'\nPost location [{inc_repeat}]:')
			check_matched_events(srcs_known, srcs_trv[np.where(np.isfinite(srcs_trv[:,0]))[0]], matches)

		# Count number of P and S picks
		cnt_p = np.array([Picks_P[j].shape[0] for j in range(len(Picks_P))])
		cnt_s = np.array([Picks_S[j].shape[0] for j in range(len(Picks_S))])
		cnt_p_ = np.array([Picks_P_perm[j].shape[0] for j in range(len(Picks_P_perm))])
		cnt_s_ = np.array([Picks_S_perm[j].shape[0] for j in range(len(Picks_S_perm))])
		assert(np.abs(cnt_p - cnt_p_).max() == 0)
		assert(np.abs(cnt_s - cnt_s_).max() == 0)


		if ((min_required_picks is not False) and (min_required_sta is not False)) or True:

			if min_required_picks is False: min_required_picks = 1
			if min_required_sta is False: min_required_sta = 1

			ikeep_not_nan = np.where(np.isfinite(srcs_trv[:, 0]))[0]
			ikeep_picks = np.where((cnt_p + cnt_s) >= min_required_picks)[0]
			ikeep_sta = np.where(np.array([
				len(np.unique(np.concatenate((Picks_P[j][:, 1], Picks_S[j][:, 1])))) 
				for j in range(len(srcs_refined))
			]) >= min_required_sta)[0]
			
			ikeep = np.sort(np.array(list(
				set(ikeep_picks).intersection(ikeep_sta).intersection(ikeep_not_nan)
			), dtype=int))

			iremove = np.delete(np.arange(len(srcs_refined)), ikeep).astype(int)

			if len(ikeep) == 0:
				print('No events left after minimum pick requirements')
				srcs_refined = np.empty((0, 5), dtype=np.float64)
				srcs_trv = np.empty((0, 4), dtype=np.float64)
				del_arv_p = np.empty((0,), dtype=int)
				del_arv_s = np.empty((0,), dtype=int)
				cnt_p = np.empty((0,), dtype=int)
				cnt_s = np.empty((0,), dtype=int)
				Picks_P, Picks_S, Picks_P_perm, Picks_S_perm = [], [], [], []
				break

			# 1. Blacklist CA winners that failed Part 4 DE/QC
			rejected_global = alive_indices[ind_srcs_retained[iremove]]
			alive_mask[rejected_global] = False

			# 2. Deduplicate surviving Part-4 winners (`ikeep`) that converged onto the same hypocenter
			dedup_local = deduplicate_located_events(
				srcs_trv[ikeep],
				srcs_refined[ikeep],
				[Picks_P[j] for j in ikeep],
				[Picks_S[j] for j in ikeep],
				[Picks_P_perm[j] for j in ikeep],
				[Picks_S_perm[j] for j in ikeep],
				del_arv_p[ikeep],
				del_arv_s[ikeep],
				ftrns1,
				spatial_thresh_m=0.5 * src_x_kernel,
				temporal_thresh_s=0.5 * src_t_kernel
			)
			dup_drop_local = np.delete(np.arange(len(ikeep)), dedup_local).astype(int)
			dup_rejected_global = alive_indices[ind_srcs_retained[ikeep[dup_drop_local]]]
			alive_mask[dup_rejected_global] = False

			ikeep_clean = ikeep[dedup_local]
			total_new_rejections = len(rejected_global) + len(dup_rejected_global)

			# Build deterministic pick-set signature for each surviving unique event
			curr_pick_signatures = []
			for j in ikeep_clean:
				p_sig = tuple(map(tuple, np.round(Picks_P[j][np.argsort(Picks_P[j][:, 0]), 0:2], 4))) if len(Picks_P[j]) > 0 else ()
				s_sig = tuple(map(tuple, np.round(Picks_S[j][np.argsort(Picks_S[j][:, 0]), 0:2], 4))) if len(Picks_S[j]) > 0 else ()
				curr_pick_signatures.append((p_sig, s_sig))
			curr_pick_signatures = tuple(curr_pick_signatures)

			picks_unchanged = (prev_pick_signatures is not None) and (curr_pick_signatures == prev_pick_signatures)
			prev_pick_signatures = curr_pick_signatures

			converged = (inc_repeat == (repeat_iters - 1))

			if not converged:
				print(
					f"Pass {inc_repeat + 1} summary: {len(ikeep_clean)} unique verified, "
					f"{len(rejected_global)} failed DE/QC, "
					f"{len(dup_rejected_global)} split duplicates blacklisted, "
					f"picks_unchanged={picks_unchanged}."
				)
				if (total_new_rejections == 0) and picks_unchanged:
					print(f"Converged after Pass {inc_repeat + 1} (no new rejections and identical pick assignments); skipping remaining passes.")
					converged = True


			if converged:
				# Final slice to unique, verified Part-4 winners (`ikeep_clean`)
				srcs_trv = srcs_trv[ikeep_clean]
				del_arv_p = del_arv_p[ikeep_clean]
				del_arv_s = del_arv_s[ikeep_clean]
				cnt_p = cnt_p[ikeep_clean]
				cnt_s = cnt_s[ikeep_clean]

				Picks_P = [Picks_P[j] for j in ikeep_clean]
				Picks_S = [Picks_S[j] for j in ikeep_clean]
				Picks_P_perm = [Picks_P_perm[j] for j in ikeep_clean]
				Picks_S_perm = [Picks_S_perm[j] for j in ikeep_clean]

				srcs_refined = srcs_refined[ikeep_clean]
				Out_p_save = [np.copy(Out_p_save[i]) for i in ikeep_clean]
				Out_s_save = [np.copy(Out_s_save[i]) for i in ikeep_clean]
				lp_meta = [np.copy(lp_meta[i]) for i in ikeep_clean]
				trv_out_srcs = [np.copy(trv_out_srcs[i]) for i in ikeep_clean]
				Save_picks = [np.copy(Save_picks[i]) for i in ikeep_clean]

				print('Number sources (after minimum number of picks and stations): %d' % len(srcs_trv))
				if use_debug:
					matches = maximize_bipartite_assignment_wrapper(
						srcs_known, srcs_trv, ftrns1, ftrns2,
						temporal_win=5.0*src_t_kernel, spatial_win=5.0*src_x_kernel
					)[0]
					print(f'\nPost location (min stations) [{inc_repeat}]:')
					check_matched_events(srcs_known, srcs_trv, matches)



				use_4d = True  # True for 4D (x,y,z,T0), False for 3D (x,y,z)
				results_list = []
				torch.set_grad_enabled(True)

				# Pre-compute forward travel times to extract residuals
				trv_out = compute_travel_times(trv, locs_use, [srcs_trv], device=device)[0] + srcs_trv[:, 3].reshape(-1, 1, 1)

				# Vectorized RMS calculation per source
				res_p = [trv_out[j, Picks_P_perm[j][:, 1].astype(int), 0] - Picks_P_perm[j][:, 0] for j in range(len(srcs_trv))]
				res_s = [trv_out[j, Picks_S_perm[j][:, 1].astype(int), 1] - Picks_S_perm[j][:, 0] for j in range(len(srcs_trv))]

				rms = np.array([
					np.linalg.norm(np.concatenate((res_p[j], res_s[j]))) / np.sqrt(len(res_p[j]) + len(res_s[j])) 
					for j in range(len(srcs_trv))
				])

				# Pre-compute chi2 scaling factor for 95% confidence region (df=3 spatial)
				chi2_val = chi2(df=3).ppf(0.95)
				sig_d = 0.15  ## Assumed a priori pick uncertainty (seconds)

				for i in range(srcs_refined.shape[0]):

					arv_p = Picks_P_perm[i][:, 0]
					ind_p = Picks_P_perm[i][:, 1].astype(int)
					arv_s = Picks_S_perm[i][:, 0]
					ind_s = Picks_S_perm[i][:, 1].astype(int)

					ind_unique_arrivals = np.sort(np.unique(np.concatenate((ind_p, ind_s), axis=0)).astype(int))

					perm_vec_arrivals = -1 * np.ones(locs_use.shape[0], dtype=int)
					perm_vec_arrivals[ind_unique_arrivals] = np.arange(len(ind_unique_arrivals))
					locs_use_slice = locs_use[ind_unique_arrivals]
					ind_p_perm_slice = perm_vec_arrivals[ind_p]
					ind_s_perm_slice = perm_vec_arrivals[ind_s]

					xmle, origin = srcs_trv[i, 0:3].reshape(1, -1), srcs_trv[i, 3]

					# Local conversion factors (m per degree)
					scale_val1 = 100.0 * np.linalg.norm(ftrns1(xmle[0, 0:3].reshape(1, -1)) - ftrns1(xmle[0, 0:3].reshape(1, -1) + np.array([0.01, 0, 0]).reshape(1, -1)), axis=1)[0]
					scale_val2 = 100.0 * np.linalg.norm(ftrns1(xmle[0, 0:3].reshape(1, -1)) - ftrns1(xmle[0, 0:3].reshape(1, -1) + np.array([0, 0.01, 0]).reshape(1, -1)), axis=1)[0]

					# Gradients in (s/deg, s/deg, s/m)
					if len(ind_p_perm_slice) > 0:
						src_input_p = torch.tensor(xmle[0, 0:3].reshape(1, 3), dtype=torch.float32, device=device).repeat(len(ind_p_perm_slice), 1).requires_grad_(True)
						trv_out_p = trv_pairwise1(torch.as_tensor(locs_use_slice[ind_p_perm_slice], dtype=torch.float32, device=device), src_input_p, method='direct')[:, 0]
						d_p = torch.autograd.grad(trv_out_p, src_input_p, grad_outputs=torch.ones_like(trv_out_p))[0].detach().cpu().numpy()
					else:
						d_p = np.zeros((0, 3), dtype=np.float64)

					if len(ind_s_perm_slice) > 0:
						src_input_s = torch.tensor(xmle[0, 0:3].reshape(1, 3), dtype=torch.float32, device=device).repeat(len(ind_s_perm_slice), 1).requires_grad_(True)
						trv_out_s = trv_pairwise1(torch.as_tensor(locs_use_slice[ind_s_perm_slice], dtype=torch.float32, device=device), src_input_s, method='direct')[:, 1]
						d_s = torch.autograd.grad(trv_out_s, src_input_s, grad_outputs=torch.ones_like(trv_out_s))[0].detach().cpu().numpy()
					else:
						d_s = np.zeros((0, 3), dtype=np.float64)

					d_grad = np.concatenate((d_p, d_s), axis=0)

					if use_4d:
						# 4D Mode: Append column of 1s for origin-time derivative dT0 -> G is (N_picks, 4)
						G = np.hstack([d_grad, np.ones((d_grad.shape[0], 1))])
						cov_full = np.linalg.pinv(G.T @ G) * (sig_d**2) * chi2_val
						
						cov_spatial = cov_full[0:3, 0:3]  # Units: [deg^2, deg^2, m^2]
						dt0 = np.sqrt(np.maximum(0, cov_full[3, 3]))
					else:
						# 3D Mode: Spatial only -> G is (N_picks, 3)
						G = d_grad
						cov_spatial = np.linalg.pinv(G.T @ G) * (sig_d**2) * chi2_val
						dt0 = np.nan

					scale_factor = rms[i] / sig_d
					res = decompose_error_ellipsoid(cov_spatial, scale_val1, scale_val2, scale_factor, dt0)
					results_list.append(res)

				# Pack into final structured NumPy arrays
				srcs_sigma			 = np.array([r['sigma'] for r in results_list])			 # (N,)   [meters]
				srcs_sigma_scaled	  = np.array([r['sigma_scaled'] for r in results_list])	  # (N,)   [meters]
				srcs_dxyz			 = np.array([r['dxyz'] for r in results_list])			 # (N, 3) [meters]
				srcs_dxyz_scaled	  = np.array([r['dxyz_scaled'] for r in results_list])	  # (N, 3) [meters]
				srcs_dgeo			 = np.array([r['dgeo'] for r in results_list])			 # (N, 3) [deg, deg, meters]
				srcs_dgeo_scaled	  = np.array([r['dgeo_scaled'] for r in results_list])	  # (N, 3) [deg, deg, meters]
				srcs_dt0			  = np.array([r['dt0'] for r in results_list])			  # (N,)   [seconds]
				srcs_dt0_scaled	   = np.array([r['dt0_scaled'] for r in results_list])	   # (N,)   [seconds]
				srcs_ellip_axes	   = np.array([r['ellip_axes'] for r in results_list])	   # (N, 3) [meters]
				srcs_ellip_axes_scaled= np.array([r['ellip_axes_scaled'] for r in results_list])# (N, 3) [meters]
				srcs_ellip_vectors	= np.array([r['ellip_vectors'] for r in results_list])   # (N, 3, 3)

				assert len(srcs_trv) == len(srcs_sigma)
				torch.set_grad_enabled(False)
				break



	############### ############### ############### ###############
		 ############### Compute Magnitude ###############
	############### ############### ############### ###############

	if (compute_magnitudes == True)*(loaded_mag_model == True):
		mag_r = []
		mag_trv = []
		for i in range(srcs_refined.shape[0]):
			valid_p = Picks_P[i][:, 2] > 0 if len(Picks_P[i]) > 0 else np.zeros(0, dtype=bool)
			valid_s = Picks_S[i][:, 2] > 0 if len(Picks_S[i]) > 0 else np.zeros(0, dtype=bool)

			ind_p = Picks_P[i][valid_p, 1].astype('int')
			log_amp_p = np.log10(Picks_P[i][valid_p, 2])
			ind_s = Picks_S[i][valid_s, 1].astype('int')
			log_amp_s = np.log10(Picks_S[i][valid_s, 2])

			preds_r, preds_trv = [], []
			if len(ind_p) > 0:
				mp_r = Mag(torch.as_tensor(ind_p, dtype=torch.long, device=device), torch.as_tensor(srcs_refined[i, 0:3].reshape(1, -1), dtype=torch.float32, device=device), torch.as_tensor(log_amp_p, dtype=torch.float32, device=device), torch.zeros(len(ind_p), dtype=torch.long, device=device))
				mp_t = Mag(torch.as_tensor(ind_p, dtype=torch.long, device=device), torch.as_tensor(srcs_trv[i, 0:3].reshape(1, -1), dtype=torch.float32, device=device), torch.as_tensor(log_amp_p, dtype=torch.float32, device=device), torch.zeros(len(ind_p), dtype=torch.long, device=device))
				preds_r.append(mp_r.detach().cpu().numpy().reshape(-1))
				preds_trv.append(mp_t.detach().cpu().numpy().reshape(-1))

			if len(ind_s) > 0:
				ms_r = Mag(torch.as_tensor(ind_s, dtype=torch.long, device=device), torch.as_tensor(srcs_refined[i, 0:3].reshape(1, -1), dtype=torch.float32, device=device), torch.as_tensor(log_amp_s, dtype=torch.float32, device=device), torch.ones(len(ind_s), dtype=torch.long, device=device))
				ms_t = Mag(torch.as_tensor(ind_s, dtype=torch.long, device=device), torch.as_tensor(srcs_trv[i, 0:3].reshape(1, -1), dtype=torch.float32, device=device), torch.as_tensor(log_amp_s, dtype=torch.float32, device=device), torch.ones(len(ind_s), dtype=torch.long, device=device))
				preds_r.append(ms_r.detach().cpu().numpy().reshape(-1))
				preds_trv.append(ms_t.detach().cpu().numpy().reshape(-1))

			mag_r.append(float(np.nanmedian(np.concatenate(preds_r))) if len(preds_r) > 0 else np.nan)
			mag_trv.append(float(np.nanmedian(np.concatenate(preds_trv))) if len(preds_trv) > 0 else np.nan)

		mag_r = np.array(mag_r, dtype=np.float64)
		mag_trv = np.array(mag_trv, dtype=np.float64)

	else:

		mag_r = np.nan*np.ones(len(srcs_refined))
		mag_trv = np.nan*np.ones(len(srcs_trv))


	####################################################################################

	######################## Do additional quality control #############################

	####################################################################################

	# use_additional_quality_control = True
	if use_additional_quality_control == True:

		assert(use_additional_quality_control == False) ## Somewhat outdated
		## Need to adjust these parameters for the updated srcs_sigma
		max_sigma = 1250.0 # 10e3 ## Remove events with uncertainity higher than this
		mag_thresh_check = 4.0
		min_picks_check = 75
		ioffset = np.array([]).astype('int')


		## Remove based on anomolously high magnitudes and low pick counts (split and mislocated events)
		if mag_thresh_check is not None:
			ioutlier_magnitude_and_count = np.where((mag_trv > mag_thresh_check)*((cnt_p + cnt_s) < min_picks_check))[0]
		else:
			ioutlier_magnitude_and_count = np.array([]).astype('int')

		## Sigma removal (what causes this? small events and bad associations? Merging two seperate events)
		if max_sigma is not None:
			isigma = np.where(srcs_sigma > max_sigma)[0]
		else:
			isigma = np.array([]).astype('int')

		iremove = np.unique(np.concatenate((ioffset, ioutlier_magnitude_and_count, isigma), axis = 0)) # iremove_min_counts
		ikeep = np.array(list(set(np.arange(len(srcs_trv))).difference( iremove )))

		srcs_refined = srcs_refined[ikeep]
		srcs_trv = srcs_trv[ikeep]
		srcs_sigma = srcs_sigma[ikeep]
		mag_r = mag_r[ikeep]
		mag_trv = mag_trv[ikeep]
		del_arv_p = del_arv_p[ikeep]
		del_arv_s = del_arv_s[ikeep]
		cnt_p = cnt_p[ikeep]
		cnt_s = cnt_s[ikeep]

		Picks_P = [Picks_P[j] for j in ikeep]
		Picks_S = [Picks_S[j] for j in ikeep]
	
		Picks_P_perm = [Picks_P_perm[j] for j in ikeep]
		Picks_S_perm = [Picks_S_perm[j] for j in ikeep]		



	if len(srcs_trv) > 0:
		trv_out1 = compute_travel_times(trv, locs_use, [srcs_refined], device=device)[0] + srcs_refined[:, 3].reshape(-1, 1, 1)
		trv_out1_all = compute_travel_times(trv, locs, [srcs_refined], device=device)[0] + srcs_refined[:, 3].reshape(-1, 1, 1)
		trv_out2 = compute_travel_times(trv, locs_use, [srcs_trv], device=device)[0] + srcs_trv[:, 3].reshape(-1, 1, 1)
		trv_out2_all = compute_travel_times(trv, locs, [srcs_trv], device=device)[0] + srcs_trv[:, 3].reshape(-1, 1, 1)

	else:
		trv_out1 = np.empty((0, locs_use.shape[0], 2), dtype=np.float32)
		trv_out1_all = np.empty((0, locs.shape[0], 2), dtype=np.float32)
		trv_out2 = np.empty((0, locs_use.shape[0], 2), dtype=np.float32)
		trv_out2_all = np.empty((0, locs.shape[0], 2), dtype=np.float32)


	if apply_location_shift == True:
		locs = pseudo_lla_to_real_lla(locs, ftrns1, mn_shift, rbest_shift)
		locs_use = pseudo_lla_to_real_lla(locs_use, ftrns1, mn_shift, rbest_shift)
		srcs_trv[:,0:3] = pseudo_lla_to_real_lla(srcs_trv[:,0:3], ftrns1, mn_shift, rbest_shift)
		srcs_refined[:,0:3] = pseudo_lla_to_real_lla(srcs_refined[:,0:3], ftrns1, mn_shift, rbest_shift)
		srcs[:,0:3] = pseudo_lla_to_real_lla(srcs[:,0:3], ftrns1, mn_shift, rbest_shift)
		X_query[:,0:3] = pseudo_lla_to_real_lla(X_query[:,0:3], ftrns1, mn_shift, rbest_shift)
		
		# if initialize is None: # else: [lat_range, lon_range, ]
		domain_ = get_domain_bounds(locs_use, scale = scale_domain)
		lat_range, lon_range = domain_['lat_range'], domain_['lon_range']


	############### ############### ############### ###############
		 ############### Find Matched Events ###############
	############### ############### ############### ###############


	find_matched_events = True ## Check this if use_shift is true
	if find_matched_events == True:

		try:
		
			calibration_file = BASE_DIR / "Calibration" / f"{date[0]}" / f"{name_of_project}_reference_{date[0]}_{date[1]}_{date[2]}_ver_1.npz"
			if calibration_file.exists():
				with np.load(calibration_file) as z:
					srcs_known = z["srcs_ref"]
			else:
				try:
					t0 = UTCDateTime(date[0], date[1], date[2])
					min_magnitude = process_config.get("min_magnitude", 0.01)
					srcs_known = download_catalog(lat_range, lon_range, min_magnitude, t0, t0 + 3600*24, t0=t0, client="USGS")[0]
					print(f"Processing {len(srcs_known)} known events")
				except Exception as e:
					print(f"Failed to fetch reference catalog: {e}")
					srcs_known = np.zeros((0, 4))
	
			temporal_win_match = 5.0*src_t_kernel
			spatial_win_match = 5.0*src_x_kernel
			matches1 = maximize_bipartite_assignment_wrapper(srcs_known, srcs_refined, ftrns1, ftrns2, temporal_win = temporal_win_match, spatial_win = spatial_win_match)[0]
			matches2 = maximize_bipartite_assignment_wrapper(srcs_known, srcs_trv, ftrns1, ftrns2, temporal_win = temporal_win_match, spatial_win = spatial_win_match)[0]

			if len(matches2) > 0:
				res = srcs_known[matches2[:,0],0:4] - srcs_trv[matches2[:,1],0:4]
				res[:,1] = (res[:,1] + 180.0) % 360.0 - 180.0
				print('\nMatched events %d/%d (%0.4f)'%(len(matches2), len(srcs_known), len(matches2)/len(srcs_known)))
				print('Precision: %0.4f \n'%(len(matches2)/(len(matches2) + (len(srcs_trv) - len(matches2)))))
				print('Res [mean]: '); print(list(res.mean(0)))
				print('\nRes [std]: '); print(list(res.std(0)))	
				
		except:
			print('Failed on finding matched events')
			find_matched_events = False
	
	extra_save = process_config.get('extra_save', False)
	save_on = process_config.get('save_on', True)

	if save_on == True:
		if process_known_events == True:
			file_name_ext = 'known_events'
		else:
			file_name_ext = 'continuous_days'
		
		ext_save = path_to_file + 'Catalog' + seperator + '%d'%yr + seperator + '%s_results_%s_%d_%d_%d_ver_%d.hdf5'%(name_of_project, file_name_ext, date[0], date[1], date[2], n_save_ver)
		if (os.path.isdir(path_to_file + 'Catalog' + seperator + '%d'%yr) == 0): os.makedirs(path_to_file + 'Catalog' + seperator + '%d'%yr, exist_ok = True)
		file_save = h5py.File(ext_save, 'w')
		julday = int((UTCDateTime(date[0], date[1], date[2]) - UTCDateTime(date[0], 1, 1))/(day_len)) + 1

		## Note: the solution is in srcs or srcs_trv (lat, lon, depth, origin time)
		## (the GNN prediction location and travel-time based location based on the GNN prediction associations)
		## The associated picks for each event are in Picks/{n}_Picks_P and Picks/{n}_Picks_S
		## for each source index n
		
		if srcs_refined.ndim == 1:
			srcs_refined = srcs_refined.reshape(0, 5)
		elif srcs_refined.shape[1] < 5:
			pad_cols = np.full((srcs_refined.shape[0], 5 - srcs_refined.shape[1]), np.nan, dtype=srcs_refined.dtype)
			srcs_refined = np.hstack([srcs_refined, pad_cols])


		file_save['P'] = P
		file_save['P_perm'] = P_perm
		file_save['srcs'] = srcs_refined ## These are the direct locations predicted by the GNN (usually has some spatial bias due to locations of source nodes)
		file_save['srcs_trv'] = srcs_trv ## These are the travel time located sources using associated picks (usually the most accurate!)
		file_save['srcs_w'] = srcs_refined[:,4] ## The detection likelihood value for each source (e.g., > thresh, and usually < 1).
		file_save['srcs_rms'] = rms
		file_save['res_p'] = np.hstack(res_p)
		file_save['res_s'] = np.hstack(res_s)

		file_save['locs'] = locs
		file_save['locs_use'] = locs_use
		file_save['stas_use'] = stas_use.astype('S')
		file_save['ind_use'] = ind_use
		file_save['stas'] = stas.astype('S')
		file_save['date'] = np.array([date[0], date[1], date[2], julday])
		file_save['cnt_p'] = cnt_p ## Number of P picks per event
		file_save['cnt_s'] = cnt_s ## Number of S picks per event
		file_save['del_arv_p'] = del_arv_p ## Number of deleted P picks during quality check
		file_save['del_arv_s'] = del_arv_s ## Number of deleted S picks during quality check

		file_save['mag_r'] = mag_r
		file_save['mag_trv'] = mag_trv
		# file_save['x_grid_ind_list'] = x_grid_ind_list
		# file_save['x_grid_ind_list_1'] = x_grid_ind_list_1
		file_save['trv_out1'] = trv_out1
		file_save['trv_out2'] = trv_out2
		file_save['trv_out1_all'] = trv_out1_all
		file_save['trv_out2_all'] = trv_out2_all
		file_save['trv_srcs_init1'] = trv_out_srcs_init1
		file_save['trv_srcs_init2'] = trv_out_srcs_init2
		file_save['n_remove'] = n_remove
		file_save['n_skipped'] = n_skipped
		# file_save['cnt_isolated_picks'] = cnt_isolated_picks ## Can count isolated picks as a quality control step
		file_save['rbest'] = rbest
		file_save['mn'] = mn
		file_save['pred_prams'] = pred_params
		file_save['srcs_init'] = srcs ## These are initial local maxima after Local Marching
		file_save['X_query'] = X_query
		file_save['lat_range'] = lat_range
		file_save['lon_range'] = lon_range
		file_save['time'] = time.time() - st_time # st_time - time.time()


		file_save['srcs_sigma'] = srcs_sigma
		file_save['srcs_sigma_scaled'] = srcs_sigma_scaled
		file_save['srcs_dxyz'] = srcs_dxyz
		file_save['srcs_dxyz_scaled'] = srcs_dxyz_scaled
		file_save['srcs_dgeo'] = srcs_dgeo
		file_save['srcs_dgeo_scaled'] = srcs_dgeo_scaled
		file_save['srcs_dt0'] = srcs_dt0 
		file_save['srcs_dt0_scaled'] = srcs_dt0_scaled
		file_save['srcs_ellip_axes'] = srcs_ellip_axes
		file_save['srcs_ellip_axes_scaled'] = srcs_ellip_axes_scaled
		file_save['srcs_ellip_vectors'] = srcs_ellip_vectors


		if ((find_matched_events == True) or (process_known_events == True))*(len(srcs_known) > 0):
			file_save['srcs_known'] = srcs_known
			file_save['matches1'] = matches1
			file_save['matches2'] = matches2


		if apply_location_shift == True:
			file_save['mn_shift'] = mn_shift
			file_save['rbest_shift'] = rbest_shift
		
		if extra_save == True: # This is the continuous space-time output, it can be useful for visualization/debugging, but is memory itensive
			file_save['Out'] = Out_2_sparse ## Is this heavy?

		for j in range(len(Picks_P)):

			file_save['Picks/%d_Picks_P'%j] = Picks_P[j] ## Since these are lists, but they be appended seperatley?
			file_save['Picks/%d_Picks_S'%j] = Picks_S[j]
			file_save['Picks/%d_Picks_P_perm'%j] = Picks_P_perm[j]
			file_save['Picks/%d_Picks_S_perm'%j] = Picks_S_perm[j]

		# success_count = success_count + 1
		file_save.close()
		print('\nSaved file %0.4f'%(time.time() - st_time))

		write_HypoDD_file = True
		if write_HypoDD_file == True:
			
			mags = np.copy(mag_trv)
			
			all_p_assoc = [Picks_P[j][:, -1] for j in range(len(srcs_trv)) if len(Picks_P[j]) > 0]
			all_s_assoc = [Picks_S[j][:, -1] for j in range(len(srcs_trv)) if len(Picks_S[j]) > 0]

			all_assoc_vals = np.concatenate(all_p_assoc + all_s_assoc) if (all_p_assoc or all_s_assoc) else np.array([1.0])

			min_assoc_val = all_assoc_vals.min()
			max_assoc_val = max(1.0, all_assoc_vals.max())

			max_assoc_val = max([1.0, max_assoc_val])
			pval = np.polyfit([min_assoc_val, max_assoc_val], [0.5, 1.0], 1)
			pmap = lambda x: np.polyval(pval, x)
			use_fixed_pmap = True
			if use_fixed_pmap == True:
				pmap = lambda x: x ## Do not apply transformation, so catalogs will be consistent between days

			# ph2dt accepts hypocenter, followed by its travel time data in the following format:
			#, YR, MO, DY, HR, MN, SC, LAT, LON, DEP, MAG, EH, EZ, RMS, ID

			ext_save = path_to_file + 'Catalog' + seperator + '%d'%yr + seperator + '%s_ph2dt_file_%d_%d_%d_ver_%d.txt'%(name_of_project, date[0], date[1], date[2], n_save_ver)
			
			f = open(ext_save, 'w')
			for i in range(len(srcs_trv)):
				
				t0 = UTCDateTime(date[0], date[1], date[2]) + srcs_trv[i,3]
				sec_res = t0 - UTCDateTime(t0.year, t0.month, t0.day, t0.hour, t0.minute, t0.second)
				f.write('# %d %d %d %d %d %0.3f %0.4f %0.4f %0.3f %0.3f %0.3f %0.3f %0.3f %d \n'%(t0.year, t0.month, t0.day, t0.hour, t0.minute, t0.second + sec_res, srcs_trv[i,0], srcs_trv[i,1], -1.0*srcs_trv[i,2]/1000.0, mags[i], srcs_sigma[i]/1000.0, srcs_sigma[i]/1000.0, rms[i], i + 1))
				
				for j in range(len(Picks_P[i])):
					f.write('%s %0.3f %0.2f %s \n'%(stas_all[int(Picks_P[i][j,1])], Picks_P[i][j,0] - srcs_trv[i,3], pmap(Picks_P[i][j,-1]), 'P'))
			
				for j in range(len(Picks_S[i])):
					f.write('%s %0.3f %0.2f %s \n'%(stas_all[int(Picks_S[i][j,1])], Picks_S[i][j,0] - srcs_trv[i,3], pmap(Picks_S[i][j,-1]), 'S'))
			
			f.close()
			
			print('Saved HypoDD ph2dt file')
			print(f)
			print('\n')
		
		print('Detected %d events'%(len(srcs_trv)))
		print('Finished saving file %d %d %d'%(date[0], date[1], date[2]))