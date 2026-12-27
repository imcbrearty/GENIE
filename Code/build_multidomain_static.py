import argparse
import glob
import os
import pathlib
import time
import yaml

import numpy as np
import torch
from scipy.spatial import cKDTree

from imports import *
from updated_utils import *
from updated_graph_utils import *
from updated_module import *


TIER_ORDER = ["local", "near_regional", "regional", "large_regional", "global"]

TIER_CONFIGS = {
	"local":          {"max_deg": 2.0,  "max_depth_km": 60.0,  "min_sta": 5, "max_sta": 10000},
	"near_regional":  {"max_deg": 6.0,  "max_depth_km": 150.0, "min_sta": 8, "max_sta": 10000},
	"regional":       {"max_deg": 15.0, "max_depth_km": 350.0, "min_sta": 8, "max_sta": 10000},
	"large_regional": {"max_deg": 25.0, "max_depth_km": 500.0, "min_sta": 8, "max_sta": 10000},  # ~50x50 deg
	"global":         {"max_deg": 85.0, "max_depth_km": 700.0, "min_sta": 8, "max_sta": 10000},
}


# (If you want to keep antimeridian-crossing regional boxes instead of skipping them, 
# shift longitudes relative to anchor_lon into [-180, 180], build win_lon there, 
# then wrap back—only if every downstream consumer supports lon_range[0] > lon_range[1].)

def sample_global_tiered_subdomain(
	locs_all: np.ndarray,
	stas_all: np.ndarray,
	nets_all: np.ndarray,
	tier: str,
	tree_ecef: cKDTree,
	corrupt_rate: float = 0.30,
	net_drop_rate: float = 0.35,
	max_attempts: int = 30,
	min_sta_sep_m: float = 150.0
):
	cfg = TIER_CONFIGS[tier]
	is_global = (tier == "global")
	r_earth_m = 6371e3

	for _ in range(max_attempts):
		# ------------------------------------------------------------------
		# 0. Sample candidate stations (global or aspect-ratio box)
		# ------------------------------------------------------------------
		if is_global:
			win_lat = np.array([-90.0, 90.0], dtype=np.float64)
			win_lon = np.array([-180.0, 180.0], dtype=np.float64)
			idx = np.arange(len(locs_all))
		else:
			anchor_i = int(np.random.randint(0, len(locs_all)))
			anchor_lat = float(locs_all[anchor_i, 0])
			anchor_lon = float(locs_all[anchor_i, 1])

			# Random aspect ratio ~ [1:3, 3:1] (symmetric in log-space)
			aspect = float(np.exp(np.random.uniform(-np.log(3.0), np.log(3.0))))
			max_r = 0.45 * cfg["max_deg"]
			half_deg = float(np.random.uniform(0.3 * max_r, max_r))
			cos_lat = max(np.cos(np.deg2rad(anchor_lat)), 0.2)

			half_lat = min(half_deg / np.sqrt(aspect), max_r)
			half_lon = min((half_deg * np.sqrt(aspect)) / cos_lat, max_r / cos_lat, 179.0)

			r_bound_deg = float(np.hypot(half_lat, half_lon * cos_lat))
			chord_m = 2.0 * r_earth_m * np.sin(np.deg2rad(min(r_bound_deg, 89.0)) / 2.0)

			anchor_ecef = lla2ecef(locs_all[anchor_i : anchor_i + 1])[0]
			cand = np.asarray(tree_ecef.query_ball_point(anchor_ecef, r=chord_m), dtype=np.int64)

			dlat = np.abs(locs_all[cand, 0] - anchor_lat)
			dlon = np.abs(((locs_all[cand, 1] - anchor_lon + 180.0) % 360.0) - 180.0)
			idx = cand[(dlat <= half_lat) & (dlon <= half_lon)]
			if len(idx) < cfg["min_sta"]:
				continue

		# Cap at high tier ceiling first
		if len(idx) > cfg["max_sta"]:
			idx = np.sort(np.random.choice(idx, size=cfg["max_sta"], replace=False))

		locs_sub = locs_all[idx].copy()
		stas_sub = stas_all[idx].copy()
		nets_sub = nets_all[idx].copy()


		# Deduplicate overlapping / near-coincident stations (3D ECEF meters)
		if min_sta_sep_m > 0.0 and len(locs_sub) > 1:
			ecef_sub = lla2ecef(locs_sub)
			perm = np.random.permutation(len(locs_sub))
			pairs = cKDTree(ecef_sub[perm]).query_pairs(r=min_sta_sep_m, output_type="ndarray")
			if len(pairs) > 0:
				pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
				drop_perm = np.zeros(len(locs_sub), dtype=bool)
				for a, b in pairs:
					if not drop_perm[a]:
						drop_perm[b] = True
				keep_idx = np.sort(perm[~drop_perm])
				if len(keep_idx) < cfg["min_sta"]:
					continue
				locs_sub, stas_sub, nets_sub = locs_sub[keep_idx], stas_sub[keep_idx], nets_sub[keep_idx]


		# ------------------------------------------------------------------
		# 1. Optional random station drop + jitter (skip for full global)
		# ------------------------------------------------------------------
		is_corrupt = bool((not is_global) and (np.random.rand() < corrupt_rate))
		if is_corrupt:
			keep_n = max(cfg["min_sta"], int(len(locs_sub) * np.random.uniform(0.5, 1.0)))
			ichoose = np.sort(np.random.choice(len(locs_sub), size=keep_n, replace=False))
			locs_sub, stas_sub, nets_sub = locs_sub[ichoose], stas_sub[ichoose], nets_sub[ichoose]

			rand_t = min(3.0, 0.25 * cfg["max_deg"])
			locs_sub[:, 0] = np.clip(locs_sub[:, 0] + np.random.uniform(-rand_t, rand_t), -89.0, 89.0)
			locs_sub[:, 1] = ((locs_sub[:, 1] + np.random.uniform(-rand_t, rand_t) + 180.0) % 360.0) - 180.0

		# ------------------------------------------------------------------
		# 2. Randomly drop entire network codes
		# ------------------------------------------------------------------
		unique_nets = np.unique(nets_sub)
		if len(unique_nets) > 1 and np.random.rand() < net_drop_rate:
			drop_frac = float(np.random.uniform(0.1, 0.5))
			n_keep_nets = max(1, int(round(len(unique_nets) * (1.0 - drop_frac))))
			keep_nets = np.random.choice(unique_nets, size=n_keep_nets, replace=False)
			mask = np.isin(nets_sub, keep_nets)
			if mask.sum() >= cfg["min_sta"]:
				locs_sub, stas_sub, nets_sub = locs_sub[mask], stas_sub[mask], nets_sub[mask]

		# ------------------------------------------------------------------
		# 3. Sparse / medium / dense regime subsampling
		# ------------------------------------------------------------------
		if tier == "global":
			regime = np.random.choice(["sparse", "medium", "dense"], p=[0.25, 0.35, 0.40])
			target_n = {
				"sparse": int(np.random.uniform(50, 250)),
				"medium": int(np.random.uniform(250, 2000)),
				"dense":  len(locs_sub),
			}[regime]
		elif tier in ("regional", "large_regional"):
			regime = np.random.choice(["sparse", "medium", "dense"], p=[0.25, 0.35, 0.40])
			target_n = {
				"sparse": int(np.random.uniform(cfg["min_sta"], 50)),
				"medium": int(np.random.uniform(50, 250)),
				"dense":  len(locs_sub),
			}[regime]
		else:
			target_n = len(locs_sub)

		if len(locs_sub) > target_n:
			ich = np.sort(np.random.choice(len(locs_sub), size=target_n, replace=False))
			locs_sub, stas_sub, nets_sub = locs_sub[ich], stas_sub[ich], nets_sub[ich]

		if (not is_global) and (float(locs_sub[:, 1].max() - locs_sub[:, 1].min()) > 2.5 * cfg["max_deg"]):
			continue

		# ------------------------------------------------------------------
		# 4. Fit bounding box (win_lat/win_lon) + extended clutter box
		# ------------------------------------------------------------------
		if is_global:
			win_lat_ext = win_lat.copy()
			win_lon_ext = win_lon.copy()
		else:
			lat_min, lat_max = float(locs_sub[:, 0].min()), float(locs_sub[:, 0].max())
			lon_min, lon_max = float(locs_sub[:, 1].min()), float(locs_sub[:, 1].max())
			lat_span = max(lat_max - lat_min, 0.1)
			lon_span = max(lon_max - lon_min, 0.1)
			pad_base = min(0.5, 0.1 * cfg["max_deg"])

			box_mode = np.random.choice(
				["tight", "expand_sym", "expand_asym", "zoom_in"],
				p=[0.45, 0.20, 0.20, 0.15],
			)

			if box_mode == "tight":
				win_lat = np.array([max(-89.5, lat_min - pad_base), min(89.5, lat_max + pad_base)], dtype=np.float64)
				win_lon = np.array([max(-180.0, lon_min - pad_base), min(180.0, lon_max + pad_base)], dtype=np.float64)

			elif box_mode == "expand_sym":
				scale = float(np.random.uniform(1.5, 3.5))
				pad_lat = min(max(0.5 * (scale - 1.0) * lat_span, pad_base), 0.5 * cfg["max_deg"])
				pad_lon = min(max(0.5 * (scale - 1.0) * lon_span, pad_base), 0.5 * cfg["max_deg"])
				win_lat = np.array([max(-89.5, lat_min - pad_lat), min(89.5, lat_max + pad_lat)], dtype=np.float64)
				win_lon = np.array([max(-180.0, lon_min - pad_lon), min(180.0, lon_max + pad_lon)], dtype=np.float64)

			elif box_mode == "expand_asym":
				max_pad = 0.5 * cfg["max_deg"]
				pad_lat_lo = min(max(float(np.random.uniform(0.0, 1.5)) * lat_span, pad_base), max_pad)
				pad_lat_hi = min(max(float(np.random.uniform(0.0, 1.5)) * lat_span, pad_base), max_pad)
				pad_lon_lo = min(max(float(np.random.uniform(0.0, 1.5)) * lon_span, pad_base), max_pad)
				pad_lon_hi = min(max(float(np.random.uniform(0.0, 1.5)) * lon_span, pad_base), max_pad)
				win_lat = np.array([max(-89.5, lat_min - pad_lat_lo), min(89.5, lat_max + pad_lat_hi)], dtype=np.float64)
				win_lon = np.array([max(-180.0, lon_min - pad_lon_lo), min(180.0, lon_max + pad_lon_hi)], dtype=np.float64)

			else:  # "zoom_in" (arbitrary/shifted inside station footprint)
				frac_lat = float(np.random.uniform(0.30, 0.75))
				frac_lon = float(np.random.uniform(0.30, 0.75))
				sub_lat_span = max(frac_lat * lat_span, 0.05)
				sub_lon_span = max(frac_lon * lon_span, 0.05)

				ctr_lat = float(np.random.uniform(
					lat_min + 0.5 * sub_lat_span,
					max(lat_min + 0.5 * sub_lat_span, lat_max - 0.5 * sub_lat_span),
				))
				ctr_lon = float(np.random.uniform(
					lon_min + 0.5 * sub_lon_span,
					max(lon_min + 0.5 * sub_lon_span, lon_max - 0.5 * sub_lon_span),
				))

				win_lat = np.array([max(-89.5, ctr_lat - 0.5 * sub_lat_span), min(89.5, ctr_lat + 0.5 * sub_lat_span)], dtype=np.float64)
				win_lon = np.array([max(-180.0, ctr_lon - 0.5 * sub_lon_span), min(180.0, ctr_lon + 0.5 * sub_lon_span)], dtype=np.float64)

			# Separate extended region for simulating out-of-domain clutter events during training
			ext_frac = float(np.random.uniform(0.25, 0.75))
			ext_lat = max(ext_frac * float(win_lat[1] - win_lat[0]), pad_base)
			ext_lon = max(ext_frac * float(win_lon[1] - win_lon[0]), pad_base)
			win_lat_ext = np.array([max(-89.5, win_lat[0] - ext_lat), min(89.5, win_lat[1] + ext_lat)], dtype=np.float64)
			win_lon_ext = np.array([max(-180.0, win_lon[0] - ext_lon), min(180.0, win_lon[1] + ext_lon)], dtype=np.float64)

		# ------------------------------------------------------------------
		# 5. Depth & elevation range
		# ------------------------------------------------------------------
		if (tier != "local") and (np.random.rand() < 0.35):
			max_z_km = float(np.random.uniform(30.0, 100.0))
		else:
			min_z_cap = max(15.0, 0.4 * cfg["max_depth_km"])
			max_z_km = float(np.random.uniform(min_z_cap, cfg["max_depth_km"]))

		if np.random.rand() < 0.35:
			max_elev_m = 0.0
		else:
			max_elev_m = float(5000.0 * np.random.beta(1.0, 3.0))

		depth_range = np.array([-max_z_km * 1000.0, max_elev_m], dtype=np.float64)

		return locs_sub, stas_sub, nets_sub, win_lat, win_lon, win_lat_ext, win_lon_ext, depth_range, is_corrupt

	return None



# Partial tradeoff between kernel/subgraph density and source-graph size: Confirmed. k_src_sta_dom scales as 1.5 * sqrt(n_sta) 
# (clamped to [min(k_src_sta_cfg, n_sta), min(k_cap, n_sta)], with k_cap=25 on global and 40 otherwise). compute_coupled_node_budget 
# caps max_per_parity_dom using a fixed EST_CYCLES_BY_TIER heuristic rather than the realized tl_info["n_cycles"], and n_trgt_lvl is 
# clipped post-grid to [n_trgt_min, n_trgt_max] (capped by n_valid_pairs) without re-tuning grid spacing afterward.



def load_afrl_day_jobs(args):
	manifest_path = pathlib.Path(args.afrl_manifest).resolve()
	m = torch.load(manifest_path, map_location="cpu", weights_only=False)
	all_days = [
		d for d in m["days"]
		if args.afrl_start_year <= int(d["year"]) <= args.afrl_end_year
	]
	all_days.sort(key=lambda r: (int(r["year"]), int(r["doy"])))
	# Round-robin balances sparse early years and dense 2020s days across SLURM tasks
	my_days = all_days[args.task_idx :: args.num_tasks]
	if args.afrl_max_days is not None:
		my_days = my_days[: args.afrl_max_days]
	return my_days, manifest_path


def load_afrl_day_subdomain(
	job: dict,
	min_sta: int = 4,
	max_depth_km: float = 700.0,
	max_elev_m: float = 0.0,
):
	day_path = pathlib.Path(job["path"])
	day_obj = torch.load(day_path, map_location="cpu", weights_only=False)
	locs_sub = np.asarray(day_obj["locs_use"], dtype=np.float64)  # DO NOT reorder or dedupe
	n_sta = len(locs_sub)
	if n_sta < min_sta:
		return None, f"n_sta={n_sta} < min_sta={min_sta}"
	if not np.all(np.isfinite(locs_sub)):
		return None, "non_finite_locs_use"

	stas_sub = np.asarray(day_obj["stas_use"])
	nets_sub = np.full(n_sta, "IMS")
	assert len(stas_sub) == n_sta and len(day_obj["global_sta_idx"]) == n_sta, (
		f"Station array length mismatch in {day_path}"
	)

	win_lat = np.array([-90.0, 90.0], dtype=np.float64)
	win_lon = np.array([-180.0, 180.0], dtype=np.float64)
	depth_range = np.array([-float(max_depth_km) * 1000.0, float(max_elev_m)], dtype=np.float64)

	sample = (
		locs_sub,
		stas_sub,
		nets_sub,
		win_lat,
		win_lon,
		win_lat.copy(),
		win_lon.copy(),
		depth_range,
		False,  # is_corrupt
	)
	day_meta = {
		"day_path": str(day_path.resolve()),
		"year": int(job["year"]),
		"month": int(job["month"]),
		"doy": int(job["doy"]),
		"day_t0": float(job["day_t0"]),
		"global_sta_idx": day_obj["global_sta_idx"],
	}
	return (sample, day_meta), None


def _afrl_manifest_row(out_path: pathlib.Path, job: dict) -> dict:
	return {
		"domain_path": str(out_path.resolve()),
		"day_path": str(pathlib.Path(job["path"]).resolve()),
		"year": int(job["year"]),
		"month": int(job["month"]),
		"doy": int(job["doy"]),
		"day_t0": float(job["day_t0"]),
		"n_stations": int(job["n_stations"]),
		"n_events": int(job["n_events"]),
		"n_picks": int(job["n_picks"]),
		"n_dropped_events": int(job.get("n_dropped_events", 0)),
		"n_assocs": int(job["n_assocs"]),
	}


def merge_afrl_synced_manifests(out_dir: pathlib.Path, source_manifest: pathlib.Path):
	manifest_dir = out_dir / "manifests"
	shard_files = sorted(manifest_dir.glob("manifest_task_*.pt"))
	all_days, all_skipped = [], []
	for sf in shard_files:
		d = torch.load(sf, map_location="cpu", weights_only=False)
		all_days.extend(d.get("days", []))
		all_skipped.extend(d.get("skipped", []))
	all_days.sort(key=lambda r: (int(r["year"]), int(r["doy"])))
	all_skipped.sort(key=lambda r: (int(r["year"]), int(r["doy"])))

	manifest_path = out_dir / "afrl_synced_manifest.pt"
	tmp_path = str(manifest_path) + ".tmp"
	torch.save(
		{
			"source_afrl_manifest": str(source_manifest.resolve()),
			"days": all_days,
			"skipped": all_skipped,
		},
		tmp_path,
	)
	os.replace(tmp_path, manifest_path)
	print(
		f"[Merge] Combined {len(shard_files)} shards -> "
		f"{len(all_days)} built, {len(all_skipped)} skipped -> {manifest_path}"
	)


def main():
	parser = argparse.ArgumentParser(description="Multi-Domain Stage 1: Build Random & Global Static Domain States")
	parser.add_argument("--stations_npz", type=str, default="global_candidate_stations.npz")
	parser.add_argument("--vel_dir", type=str, default="/scratch/users/imcbrear/Sparse/VelocityModels")
	parser.add_argument("--out_dir", type=str, default="/scratch/users/imcbrear/Sparse/Domains")
	parser.add_argument("--n_domains", type=int, default=100)
	parser.add_argument("--start_idx", type=int, default=0)
	parser.add_argument("--tier", type=str, default="all", choices=["all"] + TIER_ORDER)
	parser.add_argument("--max_tier", type=str, default="global", choices=TIER_ORDER,
						help="Upper tier cap when --tier all (e.g., large_regional for ~50x50 deg max)")
	parser.add_argument("--corrupt_rate", type=float, default=0.30)
	parser.add_argument("--min_spc_allowed", type=float, default=250.0)
	parser.add_argument("--max_deg_primary", type=float, default=95.0)
	parser.add_argument("--single_level", action="store_true", default=True,
						help="Save a single full-domain medium-res spatial graph")
	parser.add_argument("--res_quantile", type=float, default=0.50, help="Quantile of Jacobian resolution for single-level graph")
	parser.add_argument("--sidelobe_scale", type=float, default=0.5, help="Multiplier on avg side-lobe span for auto window duration")
	parser.add_argument("--seed", type=int, default=None, help="Random seed for this worker")

	parser.add_argument("--depth_floor_path", type=str, default="global_depth_floor_025deg.pt",
						help="Optional path to LatLonSurfaceGrid .pt file (e.g. global_depth_floor_025deg_smooth.pt)")
	parser.add_argument("--depth_floor_prob", type=float, default=0.5,
						help="Probability of applying the depth floor on global domains (set 1.0 to force on AFRL)")
	parser.add_argument("--depth_floor_buffer_m", type=float, default=0.0,
						help="Optional vertical shift in meters (negative = deeper) applied to depth floor")
	parser.add_argument(
		"--weight_src_graph",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Weight source-graph edges in normalized 4D resolution units (--no-weight_src_graph to disable).",
	)

	# --- AFRL per-day subset mode ---
	parser.add_argument("--afrl_manifest", type=str, default=None,
						help="If set, build one forced-global domain per AFRL day from afrl_day_manifest.pt")
	parser.add_argument("--afrl_vel_cache", type=str, default=None,
						help="Fixed TauP velocity cache (.npz) used for every AFRL day")
	parser.add_argument("--afrl_start_year", type=int, default=2000)
	parser.add_argument("--afrl_end_year", type=int, default=2023)
	parser.add_argument("--afrl_min_sta", type=int, default=4,
						help="Skip days with fewer active stations (must be >= 4 for adaptive probes)")
	parser.add_argument("--afrl_max_depth_km", type=float, default=700.0)
	parser.add_argument("--afrl_max_elev_m", type=float, default=0.0)
	parser.add_argument("--afrl_max_days", type=int, default=None, help="Cap days per task for benchmarking")
	parser.add_argument("--skip_existing", action="store_true")
	parser.add_argument("--merge_manifests", action="store_true")
	parser.add_argument("--task_idx", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
	parser.add_argument("--num_tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))

	args = parser.parse_args()

	BASE_DIR = pathlib.Path().absolute()
	out_arg = pathlib.Path(args.out_dir)
	OUT_DIR = out_arg.resolve() if out_arg.is_absolute() else (BASE_DIR / out_arg).resolve()
	OUT_DIR.mkdir(parents=True, exist_ok=True)

	is_afrl_mode = args.afrl_manifest is not None
	if args.merge_manifests:
		assert is_afrl_mode, "--afrl_manifest is required with --merge_manifests"
		merge_afrl_synced_manifests(OUT_DIR, pathlib.Path(args.afrl_manifest).resolve())
		return

	with open("config.yaml", "r") as f:
		config = yaml.safe_load(f)

	if args.seed is not None:
		np.random.seed(args.seed)
		torch.manual_seed(args.seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(args.seed)
		print(f"[INFO] Seeded RNG with seed={args.seed}")

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	name_of_project = config["name_of_project"]
	use_spherical_cfg = bool(config.get("use_spherical", False))
	assert use_spherical_cfg is False, "Expected use_spherical=False (WGS84 ellipsoidal)"
	k_sta_edges = int(config.get("k_sta_edges", 10))
	k_spc_edges = int(config.get("k_spc_edges", 12))
	use_nn_trv = bool(config.get("train_travel_time_neural_network", True))

	max_src_sta_dist_km = deg_to_chord_km(args.max_deg_primary)
	max_src_sta_dist_m = max_src_sta_dist_km * 1000.0

	# Used only to estimate pre-grid node budgets for compute_coupled_node_budget
	EST_CYCLES_BY_TIER = {
		"local":          6,
		"near_regional":  8,
		"regional":       10,
		"large_regional": 12,
		"global":         14,
	}

	afrl_jobs = []
	cached_trv_bundle = None
	afrl_vel_cache_path = None
	manifest_rows = []
	skipped_rows = []

	if is_afrl_mode:
		assert args.afrl_vel_cache is not None, "--afrl_vel_cache is required with --afrl_manifest"
		assert args.afrl_min_sta >= 4, "--afrl_min_sta must be >= 4 for sample_adaptive_uniform_probes"
		afrl_vel_cache_path = str(pathlib.Path(args.afrl_vel_cache).resolve())
		assert os.path.exists(afrl_vel_cache_path), f"AFRL vel cache not found: {afrl_vel_cache_path}"

		afrl_jobs, src_manifest_path = load_afrl_day_jobs(args)
		cached_trv_bundle = build_associator_trv_models(
			model_type="taup",
			primary_cache_path=afrl_vel_cache_path,
			auto_build_cache=False,
			taup_model_name=None,
			phases=("P", "S"),
			max_deg=None,
			max_depth_km=None,
		)
		device = cached_trv_bundle[4]
		print(
			f"[AFRL Task {args.task_idx}/{args.num_tasks}] Assigned {len(afrl_jobs)} days "
			f"from {src_manifest_path.name} | vel={os.path.basename(afrl_vel_cache_path)} | "
			f"depth_floor_prob={args.depth_floor_prob:.2f} | max_deg_primary={args.max_deg_primary}"
		)
		if args.depth_floor_path is not None and args.depth_floor_prob < 1.0:
			print(
				f"[WARN] --depth_floor_prob is {args.depth_floor_prob:.2f} (< 1.0); "
				"pass --depth_floor_prob 1.0 to apply the depth floor on every AFRL day."
			)
	else:
		# 1. Index per-tier velocity model bank
		vel_dir = BASE_DIR / args.vel_dir
		vel_bank = {}
		for t in TIER_ORDER:
			matches = sorted(glob.glob(str(vel_dir / f"cache_{t}_*.npz")))
			if matches:
				vel_bank[t] = matches
		print("[INFO] Velocity bank counts:", {t: len(v) for t, v in vel_bank.items()})

		# 2. Load global candidate station pool & build 3D ECEF KDTree once
		sta_path = BASE_DIR / args.stations_npz
		with np.load(sta_path) as z_sta:
			locs_all = z_sta["locs"].astype(np.float64)
			stas_all = z_sta["stas"]
			nets_all = z_sta["nets"] if "nets" in z_sta.files else np.full(len(locs_all), "UNK")

		tree_ecef = cKDTree(lla2ecef(locs_all))
		print(f"[INFO] Loaded {len(locs_all)} global candidate stations from {sta_path.name}")

		if args.tier == "all":
			tiers_pool = TIER_ORDER[: TIER_ORDER.index(args.max_tier) + 1]
		else:
			tiers_pool = [args.tier]
		print(f"[INFO] Sampling tiers: {tiers_pool}")

	noise_kwargs = dict(
		sigma_pick=0.18,
		gamma_path=0.22,
		sigma_sta_static=0.35,
		s_wave_multiplier=2.1,
		apply_systemic_bias=True,
		total_bias=0.04,
		frac_bias_s_ratio=0.4,
		scale_extra=1.0,
	)

	depth_floor_grid = None
	depth_floor_path_str = None
	depth_floor_min_m = None
	if args.depth_floor_path is not None:
		from download_depth_floor_grid import LatLonSurfaceGrid
		depth_floor_path_str = str((BASE_DIR / args.depth_floor_path).resolve())
		assert os.path.exists(depth_floor_path_str), f"Depth floor not found: {depth_floor_path_str}"
		depth_floor_grid = LatLonSurfaceGrid(
			depth_floor_path_str,
			buffer_m=args.depth_floor_buffer_m,
			interp_mode="bilinear",
		).to(device)
		sg = depth_floor_grid.surface_grid
		finite_sg = sg[torch.isfinite(sg)]
		depth_floor_min_m = float(finite_sg.min().item()) + float(args.depth_floor_buffer_m)
		print(
			f"[INFO] Loaded optional depth floor: {depth_floor_path_str} "
			f"(p={args.depth_floor_prob:.2f}, deepest={depth_floor_min_m/1e3:.1f} km)"
		)

	job_idx = 0
	max_attempts = 100
	built, cnt_attempt = 0, 0
	while (job_idx < len(afrl_jobs)) if is_afrl_mode else ((built < args.n_domains) and (cnt_attempt < max_attempts)):
		t0_dom = time.time()
		day_meta = None
		job = None

		if is_afrl_mode:
			job = afrl_jobs[job_idx]
			job_idx += 1
			yr, doy = int(job["year"]), int(job["doy"])
			dom_id = yr * 1000 + doy
			tier = "global"
			out_path = OUT_DIR / str(yr) / f"afrl_domain_{yr}_{doy:03d}.pt"
			out_path.parent.mkdir(parents=True, exist_ok=True)

			if args.skip_existing and out_path.exists():
				manifest_rows.append(_afrl_manifest_row(out_path, job))
				built += 1
				continue

			loaded, skip_reason = load_afrl_day_subdomain(
				job=job,
				min_sta=args.afrl_min_sta,
				max_depth_km=args.afrl_max_depth_km,
				max_elev_m=args.afrl_max_elev_m,
			)
			if loaded is None:
				print(f"[Skip AFRL {yr}-{doy:03d}] {skip_reason}")
				skipped_rows.append({"year": yr, "doy": doy, "reason": skip_reason})
				continue
			sample, day_meta = loaded

			# Deterministic per-day seed independent of array task count/sharding
			if args.seed is not None:
				day_seed = int(args.seed) + dom_id
				np.random.seed(day_seed)
				torch.manual_seed(day_seed)
				if torch.cuda.is_available():
					torch.cuda.manual_seed_all(day_seed)
		else:
			dom_id = args.start_idx + built
			tier = tiers_pool[dom_id % len(tiers_pool)]
			out_path = OUT_DIR / f"domain_{dom_id:05d}.pt"
			sample = sample_global_tiered_subdomain(
				locs_all=locs_all,
				stas_all=stas_all,
				nets_all=nets_all,
				tier=tier,
				tree_ecef=tree_ecef,
				corrupt_rate=args.corrupt_rate,
			)
			if sample is None:
				cnt_attempt += 1
				continue

		locs_sub, stas_sub, nets_sub, win_lat, win_lon, win_lat_ext, win_lon_ext, depth_range_dom, is_corrupt = sample

		use_global = (tier == "global")
		use_spherical = bool(use_spherical_cfg)  # do NOT force `or use_global`
		assert(use_spherical == False)

		earth_a = 6371e3 if use_spherical else WGS84_A
		earth_e = 0.0 if use_spherical else float(np.sqrt(WGS84_E2))

		use_depth_floor = bool(
			(depth_floor_grid is not None)
			and use_global
			and (np.random.rand() < args.depth_floor_prob)
		)

		# use_depth_floor = bool(
		# 	(depth_floor_grid is not None)
		# 	and use_global
		# 	and (is_afrl_mode or (np.random.rand() < args.depth_floor_prob))
		# )

		active_depth_floor = depth_floor_grid if use_depth_floor else None
		if use_depth_floor:
			# Ensure scalar depth box never clips deep subduction zones before the floor grid does
			depth_range_dom = np.array(
				[min(depth_range_dom[0], depth_floor_min_m), depth_range_dom[1]],
				dtype=np.float64,
			)

		if use_global:
			mn = np.zeros(3, dtype=np.float64)
			rbest = np.eye(3, dtype=np.float64)
			ftrns1 = lambda x: lla2ecef(x, e=earth_e, a=earth_a)
			ftrns2 = lambda x: ecef2lla(x, e=earth_e, a=earth_a)
		else:
			mn, rbest = compute_local_frame(locs_sub, use_spherical=use_spherical)
			ftrns1 = lambda x: (rbest @ (lla2ecef(x, e=earth_e, a=earth_a) - mn).T).T
			ftrns2 = lambda x: ecef2lla((rbest.T @ x.T).T + mn, e=earth_e, a=earth_a)

		locs_cart = ftrns1(locs_sub)
		locs_km = locs_cart / 1000.0

		if is_afrl_mode:
			vel_cache_path = afrl_vel_cache_path
			base_trv_model, trv, trv_pairwise, _, device = cached_trv_bundle
		else:
			candidate_caches = []
			for t in TIER_ORDER[TIER_ORDER.index(tier):]:
				if t in vel_bank:
					candidate_caches = vel_bank[t]
					break
			if not candidate_caches:
				raise FileNotFoundError(f"No velocity caches found in {vel_dir} for tier >= {tier}")

			vel_cache_path = str(np.random.choice(candidate_caches))
			base_trv_model, trv, trv_pairwise, _, device = build_associator_trv_models(
				model_type="taup",
				primary_cache_path=vel_cache_path,
				auto_build_cache=False,
				taup_model_name=None,
				phases=("P", "S"),
				max_deg=None,
				max_depth_km=None,
			)
		trv_eval_fn = trv_pairwise if use_nn_trv else trv

		cache_deepest_m = -float(base_trv_model.depth_grid[-1].item()) * 1000.0
		if depth_range_dom[0] < cache_deepest_m:
			depth_range_dom = np.array([cache_deepest_m, depth_range_dom[1]], dtype=np.float64)

		# Clamp k_sta_edges dynamically per domain
		k_sta_edges_dom = min(k_sta_edges, max(1, len(locs_sub) - 1))

		# Separate knob: target kept (src, sta) product pairs per source node
		k_src_sta_cfg = int(config.get("k_src_sta_target", 10))
		k_cap = 25 if tier == "global" else 40
		k_src_sta_dom = int(np.clip(
			round(1.5 * np.sqrt(len(locs_sub))),
			min(k_src_sta_cfg, len(locs_sub)),
			min(k_cap, len(locs_sub)),
		))

		# 3. Adaptive Jacobian probes
		probes_lla, jac_res = sample_adaptive_uniform_probes(
			sta_locs=locs_sub,
			lat_range=win_lat,
			lon_range=win_lon,
			depth_range=depth_range_dom,
			trv_fn=trv_eval_fn,
			ftrns1=ftrns1,
			ftrns2=ftrns2,
			noise_kwargs=noise_kwargs,
			refine_quantile=0.25,
			n_pass1=None,
			n_pass2=None,
			n_pass_bounds=(1024, 16384),
			k_nearest=min(15, len(locs_sub)),
			min_stations=4,
			max_sta_dist_m=max_src_sta_dist_m,
			min_resolution_floor_m=float(args.min_spc_allowed),
			beta_scale=1.5,
			max_batch_size=65536,
			use_autograd=use_nn_trv,
			use_global=use_global,
			use_spherical=use_spherical,
			depth_floor_fn=active_depth_floor,
			device=device,
		)

		probes_lla, jac_res = smooth_probe_resolution_field(
			probes_lla,
			jac_res,
			win_lat,
			win_lon,
			depth_range_dom,
			use_global=use_global,
			use_spherical=use_spherical,
			depth_floor_fn=active_depth_floor,
		)

		hierarchy_partition = partition_and_prune_resolution_levels(
			probes_lla,
			jac_res,
			win_lat,
			win_lon,
			depth_range_dom,
			max_levels=1 if args.single_level else 3,
			single_level_quantile=args.res_quantile,
			use_global=use_global,
			use_spherical=use_spherical,
			depth_floor_fn=active_depth_floor,
		)

		n_trgt_min = int(config.get("n_trgt_nodes_min", int(2.0e5)))
		n_trgt_max = int(config.get("n_trgt_nodes_max", int(3.5e6)))
		slack_factor = float(config.get("trgt_nodes_slack", 1.25))
		est_cycles_init = EST_CYCLES_BY_TIER[tier]

		max_per_parity_dom = compute_coupled_node_budget(
			n_sta=len(locs_sub),
			est_n_cycles=est_cycles_init,
			n_trgt_pairs=float(n_trgt_max) / slack_factor,
			k_sta_eff=k_src_sta_dom,
			min_per_parity=1024,
			max_per_parity=5000,
		)

		levels_out = materialize_multires_staggered_grids(
			probes_lla=probes_lla,
			jac_res=jac_res,
			hierarchy_partition=hierarchy_partition,
			lat_range=win_lat,
			lon_range=win_lon,
			depth_range=depth_range_dom,
			nyquist_frac=0.80,
			max_total_nodes_per_parity=max_per_parity_dom,
			sigma_pick_floor=noise_kwargs["sigma_pick"],
			use_global=use_global,
			use_spherical=use_spherical,
			depth_floor_fn=active_depth_floor,
			device=device,
		)
		if len(levels_out) == 0:
			print(f"[WARN] Domain {dom_id:05d} ({tier}): empty levels_out, skipping.")
			if is_afrl_mode:
				skipped_rows.append({"year": yr, "doy": doy, "reason": "empty_levels_out"})
			else:
				cnt_attempt += 1
			continue

		multires_graph = build_multires_staggered_graphs(
			levels_out,
			k_intra_same=k_spc_edges,
			k_intra_cross_parity=max(1, k_spc_edges // 2),
			use_spherical=use_spherical,
			rbest=rbest,
		)

		# Keep logs concise across 8,484 AFRL days (still print QC on first day per task)
		apply_qc = (not is_afrl_mode) or (built == 0)
		if apply_qc:
			lvl_c = levels_out[-1]
			health_c = compute_final_grid_health_3d(
				x_grid=lvl_c["X_even"],
				depth_boost=float(lvl_c["depth_boost"]),
				lat_range=win_lat,
				lon_range=win_lon,
				depth_range=depth_range_dom,
				buffer_scale=1.0,
				x_grid_odd=lvl_c["X_odd"],
				label=f"dom{dom_id:05d} | {tier} | floor={'ON' if use_depth_floor else 'OFF'}",
				use_global=use_global,
				use_spherical=use_spherical,
			)
			summarize_multires_grids(levels_out, multires_graph=multires_graph, use_spherical=use_spherical)

		domain_radius_m = compute_domain_radius_m(
			win_lat, win_lon, depth_range_dom, earth_a=earth_a, use_global=use_global
		)

		# 4. Precompute Travel Times & Auto Time-Lapse Duration
		trv_by_level = []
		time_lapse_by_level = []
		n_trgt_by_level = [0] * len(multires_graph["levels"])
		skip_domain = False
		skip_reason = None

		for lvl_idx, lvl_dict in enumerate(multires_graph["levels"]):
			trv_even = eval_trv_allpairs(lvl_dict["X_even"], locs_sub, trv, device=device)
			trv_odd = eval_trv_allpairs(lvl_dict["X_odd"], locs_sub, trv, device=device)
			trv_by_level.append({"trv_even": trv_even, "trv_odd": trv_odd})

			dt_cycle_lvl = float(lvl_dict["temporal_step"]["dt"])
			try:
				tl_info = estimate_auto_time_lapse(
					locs=locs_sub,
					trv_even=trv_even,
					dt_cycle_graph=dt_cycle_lvl,
					sidelobe_scale=args.sidelobe_scale,
				)
			except ValueError as e:
				print(f"[WARN] Domain {dom_id:05d} ({tier}) lvl {lvl_idx}: {e}; skipping.")
				skip_domain = True
				skip_reason = f"time_lapse_lvl{lvl_idx}: {e}"
				break

			if (
				"n_cycles" not in tl_info
				or "dt_cycle" not in tl_info
				or tl_info["n_cycles"] is None
				or int(tl_info["n_cycles"]) <= 0
				or float(tl_info["dt_cycle"]) <= 0.0
			):
				raise ValueError(f"Invalid/missing auto time-lapse output at level {lvl_idx}: {tl_info}")

			new_dt = float(tl_info["dt_cycle"])
			if abs(new_dt - dt_cycle_lvl) > 1e-6:
				lvl_dict["temporal_step"]["dt"] = new_dt
				lvl_dict["temporal_step"]["dt_odd_offset"] = 0.5 * new_dt

			time_lapse_by_level.append(tl_info)

		if skip_domain:
			if is_afrl_mode:
				skipped_rows.append({"year": yr, "doy": doy, "reason": skip_reason})
			else:
				cnt_attempt += 1
			continue

		G_sta, A_sta_sta, sta_weights, _ = build_static_graph(
			locs_km,
			k_trgt=k_sta_edges_dom,
			init_knn=k_sta_edges_dom,
			min_weight=0.05,
			use_local_scale=True,
			use_rng=True,
			merge_components=True,
			compute_ricci=False,
			build_nx=True,
		)

		# Build static spectral+proximity product topology per level
		static_topo_by_level = {}
		k_top_dom = int(config.get("k_top", 2))
		for lvl_idx, lvl_dict in enumerate(multires_graph["levels"]):
			tl_info = time_lapse_by_level[lvl_idx]
			n_cycles_lvl = int(tl_info["n_cycles"])
			dt_cycle_lvl = float(tl_info["dt_cycle"])
			dt_odd_offset = float(lvl_dict["temporal_step"]["dt_odd_offset"])

			X_e = np.asarray(lvl_dict["X_even"], dtype=np.float64)
			X_o = np.asarray(lvl_dict["X_odd"], dtype=np.float64)
			X_3d_lla = np.vstack([X_e, X_o])
			X_3d_cart_km = ftrns1(X_3d_lla) / 1000.0
			n_even, n_odd = len(X_e), len(X_o)
			n_3d = n_even + n_odd

			extractor = StaggeredSubgraphExtractor(
				P=None,
				locs=locs_sub,
				level_dict=lvl_dict,
				intra_graph_dict=multires_graph["intra_graphs"][lvl_idx],
				trv_even=trv_by_level[lvl_idx]["trv_even"],
				trv_odd=trv_by_level[lvl_idx]["trv_odd"],
				A_sta_sta=A_sta_sta,
				k_top=k_top_dom,
				device=device,
				max_src_sta_dist_km=max_src_sta_dist_km,
				dist_coords_src_km=X_3d_cart_km,
				dist_coords_sta_km=locs_km,
				use_phase_types=bool(config.get("use_phase_types", True)),
			)

			# Exact P|S + distance-pruned pair count (matches sampler.allowed_mask.sum())
			valid_pair_mask_3d = (extractor.trv_p_valid | extractor.trv_s_valid).cpu().numpy()
			n_src_lvl = n_3d * n_cycles_lvl
			n_valid_pairs = int(valid_pair_mask_3d.sum()) * n_cycles_lvl
			if n_valid_pairs == 0:
				print(f"[WARN] Domain {dom_id:05d} ({tier}) lvl {lvl_idx}: zero valid pairs; skipping.")
				del extractor
				skip_domain = True
				skip_reason = f"zero_valid_pairs_lvl{lvl_idx}"
				break

			raw_pairs = n_src_lvl * k_src_sta_dom
			n_trgt_lvl = int(np.clip(
				round(raw_pairs * slack_factor),
				min(n_trgt_min, n_valid_pairs),
				min(n_trgt_max, n_valid_pairs),
			))
			n_trgt_by_level[lvl_idx] = n_trgt_lvl

			active_node_3d = np.tile(np.arange(n_3d, dtype=np.int64), n_cycles_lvl)
			cyc_idx = np.repeat(np.arange(n_cycles_lvl, dtype=np.int64), n_3d)
			parity_3d = np.concatenate([np.zeros(n_even, dtype=np.int8), np.ones(n_odd, dtype=np.int8)])
			active_parity = np.tile(parity_3d, n_cycles_lvl)
			x_grid_t = (cyc_idx * dt_cycle_lvl) + np.where(active_parity == 1, dt_odd_offset, 0.0)
			x_grid_km = np.tile(X_3d_cart_km, (n_cycles_lvl, 1))
			depth_boost = float(lvl_dict["depth_boost"])

			edges_A, weights_A = build_src_edges_and_weights(
				extractor=extractor,
				lvl_dict=lvl_dict,
				X_3d_lla=X_3d_lla,
				n_even=n_even,
				n_cycles=n_cycles_lvl,
				dt_cycle=dt_cycle_lvl,
				dt_odd_offset=dt_odd_offset,
				rbest=rbest,
				mn=mn,
				use_spherical=use_spherical,
				weighted=bool(args.weight_src_graph),
			)

			G_src = nx.Graph()
			G_src.add_nodes_from(range(n_src_lvl))

			sampler = SpectralProductSampler(
				G_src,
				G_sta,
				x_grid_km,
				locs_km,
				max_src_sta_dist_km=max_src_sta_dist_km,
				valid_pair_mask_3d=valid_pair_mask_3d,
				n_cycles=n_cycles_lvl,
				edges_A=edges_A,
				weights_A=weights_A,
			)

			topo = sampler.build_static_topology(
				target_node_count=int(n_trgt_lvl),
				x_grid_t=x_grid_t,
				extractor=extractor,
				active_node_3d=active_node_3d,
				active_parity=active_parity,
				depth_boost=depth_boost,
				rbest=rbest,
				mn=mn,
				use_spherical=use_spherical,
			)

			assert(list(G_sta.nodes()) == list(range(len(locs_sub))))
			if int(topo["active_sta"].numel()) < len(locs_sub):
				n_pruned = len(locs_sub) - int(topo["active_sta"].numel())
				print(f"[WARN] Domain {dom_id:05d} lvl {lvl_idx}: static active_sta pruned {n_pruned} stations; skipping.")
				del extractor, sampler, G_src
				skip_domain = True
				skip_reason = f"active_sta_pruned_{n_pruned}_lvl{lvl_idx}"
				break

			static_topo_by_level[lvl_idx] = {
				k: (v.cpu() if isinstance(v, torch.Tensor) else v)
				for k, v in topo.items()
			}
			del extractor, sampler, G_src

		if skip_domain:
			if is_afrl_mode:
				skipped_rows.append({"year": yr, "doy": doy, "reason": skip_reason})
			else:
				cnt_attempt += 1
			continue

		payload = {
			"name_of_project": name_of_project,
			"domain_id": dom_id,
			"tier": tier,
			"is_corrupt": is_corrupt,
			"single_level": bool(args.single_level),
			"use_global": use_global,
			"use_spherical": use_spherical,
			"max_deg_primary": float(args.max_deg_primary),
			"max_src_sta_dist_km": max_src_sta_dist_km,
			"primary_cache_path": vel_cache_path,
			"lat_range": win_lat,
			"lon_range": win_lon,
			"lat_range_extend": win_lat_ext,
			"lon_range_extend": win_lon_ext,
			"depth_range": depth_range_dom,
			"locs": locs_sub,
			"locs_cart": locs_cart,
			"stas": stas_sub,
			"nets": nets_sub,
			"mn": mn,
			"rbest": rbest,
			"multires_graph": multires_graph,
			"trv_by_level": trv_by_level,
			"time_lapse_by_level": time_lapse_by_level,
			"n_trgt_nodes_by_level": n_trgt_by_level,
			"A_sta_sta": A_sta_sta,
			"static_topo_by_level": static_topo_by_level,
			"use_depth_floor": use_depth_floor,
			"depth_floor_path": depth_floor_path_str if use_depth_floor else None,
			"depth_floor_buffer_m": float(args.depth_floor_buffer_m) if use_depth_floor else 0.0,
			"domain_radius_m": domain_radius_m,
			"config_params": {
				"k_sta_edges": k_sta_edges_dom,
				"k_spc_edges": k_spc_edges,
				"n_trgt_nodes": n_trgt_by_level[0],
				"k_src_sta_target": k_src_sta_dom,
				"max_total_nodes_per_parity": max_per_parity_dom,
				"k_top": int(config.get("k_top", 2)),
				"weight_src_graph": bool(args.weight_src_graph),
			},
		}

		if is_afrl_mode:
			payload.update({
				"source_type": "afrl",
				"day_path": day_meta["day_path"],
				"year": day_meta["year"],
				"month": day_meta["month"],
				"doy": day_meta["doy"],
				"day_t0": day_meta["day_t0"],
				"global_sta_idx": day_meta["global_sta_idx"],
			})
			tmp_path = str(out_path) + ".tmp"
			torch.save(payload, tmp_path)
			os.replace(tmp_path, out_path)
			manifest_rows.append(_afrl_manifest_row(out_path, job))
		else:
			torch.save(payload, out_path)

		lvl0 = multires_graph["levels"][0]
		tl0 = time_lapse_by_level[0]
		eff0 = lvl0["eff_sigmas_level"]
		n_even = len(lvl0["X_even"])
		n_odd = len(lvl0["X_odd"])
		n_spc = n_even + n_odd
		n_src0 = n_spc * tl0["n_cycles"]
		cnt_attempt = 0

		full_cart_pairs = n_src0 * len(locs_sub)
		pct_retained = 100.0 * (n_trgt_by_level[0] / max(full_cart_pairs, 1))
		floor_str = "ON" if use_depth_floor else "OFF"
		tag = f"AFRL {yr}-{doy:03d}" if is_afrl_mode else f"Domain {dom_id:05d} | {tier:14s}"
		print(
			f"[{tag}] n_sta={len(locs_sub):4d} | z=[{depth_range_dom[0]/1e3:.0f},{depth_range_dom[1]/1e3:.0f}]km | "
			f"floor={floor_str} | corrupt={str(is_corrupt):5s} | vel={os.path.basename(vel_cache_path)}\n"
			f"    sigmas: xy={eff0['sigma_xy']/1e3:.2f}km z={eff0['sigma_z']/1e3:.2f}km t={eff0['sigma_t']:.2f}s | "
			f"dt={tl0['dt_cycle']:.2f}s win={tl0['win_dur']:.1f}s ({tl0['n_cycles']} cyc, lobe={tl0['avg_sidelobe_s']:.1f}s)\n"
			f"    graph:  n_spc={n_spc:5d} (E={n_even}, O={n_odd}) | n_src={n_src0:6d} | "
			f"n_trgt={n_trgt_by_level[0]:7d} / {full_cart_pairs:9d} ({pct_retained:5.1f}% of cart) | "
			f"{time.time() - t0_dom:.2f}s -> {out_path.name}\n"
		)
		built += 1

	if is_afrl_mode:
		manifest_dir = OUT_DIR / "manifests"
		manifest_dir.mkdir(parents=True, exist_ok=True)
		shard_path = manifest_dir / f"manifest_task_{args.task_idx:04d}.pt"
		tmp_path = str(shard_path) + ".tmp"
		torch.save(
			{"task_idx": args.task_idx, "days": manifest_rows, "skipped": skipped_rows},
			tmp_path,
		)
		os.replace(tmp_path, shard_path)
		print(
			f"[AFRL Task {args.task_idx} Complete] built={len(manifest_rows)}, "
			f"skipped={len(skipped_rows)} -> {shard_path}"
		)
	elif built < args.n_domains:
		print("Did not build all domain")


if __name__ == "__main__":
	main()
