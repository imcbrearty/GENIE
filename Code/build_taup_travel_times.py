import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from obspy.taup import TauPyModel
from obspy.taup.taup_create import build_taup_model
from updated_utils import *
from updated_utils import (
	_compute_depth_slice,
	_spherical_chord_km_np,
	_spherical_chord_km_torch,
	_eval_vel_scalar,
	_hydrostatic_ellipticity,
)

try:
	from joblib import Parallel, delayed
	HAS_JOBLIB = True
except ImportError:
	HAS_JOBLIB = False

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
R_EARTH_KM = 6371.0

_AK135_LAYERS_CACHE = None

MIN_VP_KM_S = 2.2   # captures soft-to-moderate basins without extreme delays
MIN_VS_KM_S = 1.0   # keeps the surface slowness jump manageable
MIN_VPVS = 1.55
MAX_VPVS = 2.40     # lets slower sediments keep realistic Vp/Vs


def make_grid_for_tier(tier: str = "global", max_deg: float = None, max_depth_km: float = None):
	if tier == "local":
		max_deg = 2.0 if max_deg is None else max_deg
		max_depth_km = 60.0 if max_depth_km is None else max_depth_km
		dist_grid = np.unique(np.concatenate([
			np.linspace(0.0, 0.25, 101),       # 0.0025 deg
			np.linspace(0.25, max_deg, 121),
		]))
		depth_grid = np.unique(np.concatenate([
			np.linspace(0.0, 20.0, 41),        # 0.5 km steps in upper crust
			np.linspace(20.0, max_depth_km, 41),
		]))

	elif tier == "near_regional":
		max_deg = 6.0 if max_deg is None else max_deg
		max_depth_km = 150.0 if max_depth_km is None else max_depth_km
		dist_grid = np.unique(np.concatenate([
			np.linspace(0.0, 0.5, 101),        # 0.005 deg
			np.linspace(0.5, 2.5, 101),        # 0.02 deg
			np.linspace(2.5, max_deg, 71),
		]))
		depth_grid = np.unique(np.concatenate([
			np.linspace(0.0, 35.0, 47),        # ~0.75 km steps through crust
			np.linspace(35.0, max_depth_km, 47),
		]))

	elif tier == "regional":
		max_deg = 15.0 if max_deg is None else max_deg
		max_depth_km = 350.0 if max_depth_km is None else max_depth_km
		dist_grid = np.unique(np.concatenate([
			np.linspace(0.0, 0.5, 101),
			np.linspace(0.5, 5.0, 101),
			np.linspace(5.0, max_deg, 101),
		]))
		depth_grid = np.unique(np.concatenate([
			np.linspace(0.0, 45.0, 46),        # 1.0 km steps through Moho
			np.linspace(45.0, 150.0, 36),      # ~3 km steps in upper mantle
			np.linspace(150.0, max_depth_km, 41),
		]))

	elif tier == "large_regional":
		max_deg = 35.0 if max_deg is None else max_deg
		max_depth_km = 500.0 if max_depth_km is None else max_depth_km
		dist_grid = np.unique(np.concatenate([
			np.linspace(0.0, 0.5, 101),
			np.linspace(0.5, 5.0, 91),
			np.linspace(5.0, 18.0, 91),
			np.linspace(18.0, max_deg, 91),
		]))
		depth_grid = np.unique(np.concatenate([
			np.linspace(0.0, 45.0, 37),
			np.linspace(45.0, 200.0, 32),
			np.linspace(200.0, max_depth_km, 31),
		]))

	else:  # "global"
		max_deg = 95.0 if max_deg is None else max_deg
		max_depth_km = 700.0 if max_depth_km is None else max_depth_km
		dist_grid = np.unique(np.concatenate([
			np.linspace(0.0, 0.5, 101),
			np.linspace(0.5, min(5.0, max_deg), 91),
			np.linspace(min(5.0, max_deg), min(25.0, max_deg), 81),
			np.linspace(min(25.0, max_deg), max_deg, 150),
		]))
		depth_grid = np.unique(np.concatenate([
			np.linspace(0.0, 35.0, 29),
			np.linspace(35.0, 200.0, 34),
			np.linspace(200.0, max_depth_km, 30),
		]))

	return dist_grid[dist_grid <= max_deg], depth_grid[depth_grid <= max_depth_km]



def load_ak135_mantle_tail(min_depth_km: float):
	"""Extracts ak135 below min_depth_km, bridging thin/oceanic Mohos (<35 km) with mantle."""
	global _AK135_LAYERS_CACHE
	if _AK135_LAYERS_CACHE is None:
		_AK135_LAYERS_CACHE = TauPyModel(model="ak135").model.s_mod.v_mod.layers

	z_out, vp_out, vs_out, rho_out = [], [], [], []
	started = False
	for lyr in _AK135_LAYERS_CACHE:
		z_top, z_bot = float(lyr["top_depth"]), float(lyr["bot_depth"])
		vp0, vp1 = float(lyr["top_p_velocity"]), float(lyr["bot_p_velocity"])
		vs0, vs1 = float(lyr["top_s_velocity"]), float(lyr["bot_s_velocity"])
		r0, r1 = float(lyr["top_density"]), float(lyr["bot_density"])

		# Skip ak135 crust so thin/oceanic crust connects straight to mantle (~8.04 km/s)
		if not started and vp0 < 7.7:
			continue
		if not started:
			started = True
			if min_depth_km < z_top:
				z_out.extend([min_depth_km, z_top])
				vp_out.extend([vp0, vp0])
				vs_out.extend([vs0, vs0])
				rho_out.extend([r0, r0])

		if z_bot <= min_depth_km:
			continue
		if z_top < min_depth_km:
			frac = (min_depth_km - z_top) / max(z_bot - z_top, 1e-12)
			vp0 += frac * (vp1 - vp0)
			vs0 += frac * (vs1 - vs0)
			r0 += frac * (r1 - r0)
			z_top = min_depth_km

		z_out.extend([z_top, z_bot])
		vp_out.extend([vp0, vp1])
		vs_out.extend([vs0, vs1])
		rho_out.extend([r0, r1])
	return (
		np.asarray(z_out, dtype=np.float64),
		np.asarray(vp_out, dtype=np.float64),
		np.asarray(vs_out, dtype=np.float64),
		np.asarray(rho_out, dtype=np.float64),
	)


def load_crust1_grid(crust_dir: str):
	"""Loads standard CRUST1.0 ASCII tables (180x360x9 layers)."""
	def _read(fname):
		return np.loadtxt(os.path.join(crust_dir, fname)).reshape(180, 360, 9)
	return {
		"vp": _read("crust1.vp"),
		"vs": _read("crust1.vs"),
		"rho": _read("crust1.rho"),
		"bnds": _read("crust1.bnds"),  # layer top elevations (km, negative below sea level)
	}


def _clip_layer_vp_vs(vp: float, vs: float):
	vp_c = max(float(vp), MIN_VP_KM_S, MIN_VS_KM_S * MIN_VPVS)
	vs_c = float(np.clip(float(vs), max(MIN_VS_KM_S, vp_c / MAX_VPVS), vp_c / MIN_VPVS))
	return vp_c, vs_c

def _brocher_rho(vp):
	return 1.6612 * vp - 0.4721 * vp**2 + 0.0671 * vp**3 - 0.0043 * vp**4 + 0.000106 * vp**5


def extract_crust1_1d_profile(crust1: dict, lat: float, lon: float, skip_water_ice: bool = True):
	"""
	Returns a TauP-ready (depths_km, vp, vs, rho) 1D profile at (lat, lon),
	spliced onto ak135 below the Moho.
	"""
	ilat = int(np.clip(np.floor(90.0 - lat), 0, 179))
	ilon = int(np.clip(np.floor(lon + 180.0), 0, 359))

	vp_col = crust1["vp"][ilat, ilon]
	vs_col = crust1["vs"][ilat, ilon]
	rho_col = crust1["rho"][ilat, ilon]
	bnds_col = crust1["bnds"][ilat, ilon]  # top of each of the 9 layers (layer 8 is mantle)

	# Convert elevations to depth below surface (km) starting at 0
	z_top = bnds_col[0] - bnds_col
	z_list, vp_list, vs_list, rho_list = [], [], [], []

	for k in range(8):  # layers 0..7 are water, ice, sediments, upper/mid/lower crust
		dz = z_top[k + 1] - z_top[k]
		if dz <= 1e-4:
			continue
		if skip_water_ice and (k in (0, 1) or vs_col[k] < 0.05):  # <-- changed
			continue
		# Shift depth to start at 0 km if water/ice was skipped
		z0 = 0.0 if not z_list else z_list[-1]
		z1 = z0 + dz
		vp_k, vs_k = _clip_layer_vp_vs(vp_col[k], vs_col[k])
		rho_k = max(float(rho_col[k]), 1.8)
		z_list.extend([z0, z1])
		vp_list.extend([vp_k, vp_k])
		vs_list.extend([vs_k, vs_k])
		rho_list.extend([rho_k, rho_k])

	moho_km = z_list[-1] if z_list else 35.0
	zm, vpm, vsm, rhom = load_ak135_mantle_tail(min_depth_km=moho_km)

	depths_km = np.concatenate([np.asarray(z_list), zm])
	vp = np.concatenate([np.asarray(vp_list), vpm])
	vs = np.concatenate([np.asarray(vs_list), vsm])
	rho = np.concatenate([np.asarray(rho_list), rhom])
	return depths_km, vp, vs, rho


def compile_and_cache_profile(
	depths_km,
	vp,
	vs,
	rho,
	out_dir: str = "./VelocityModels",
	name: str = "profile",
	tier: str = "regional",
	force_rebuild: bool = False,
):
	"""Validates 1D profile, compiles TauP .npz, builds factored-slowness cache for `tier`, and sanity-checks it."""
	validate_1d_profile(depths_km, vp, vs, rho, name=name)

	os.makedirs(out_dir, exist_ok=True)
	taup_npz = os.path.join(out_dir, f"{name}.npz")
	if force_rebuild or not os.path.exists(taup_npz):
		tvel_path = os.path.join(out_dir, f"{name}.tvel")
		with open(tvel_path, "w") as f:
			f.write(f"{name}\n{name}\n")
			for z, p, s, r in zip(depths_km, vp, vs, rho):
				f.write(f"{z:.4f} {p:.4f} {s:.4f} {r:.4f}\n")
		build_taup_model(tvel_path, output_folder=out_dir)

	dist_grid, depth_grid = make_grid_for_tier(tier)
	cache_path = os.path.join(out_dir, f"cache_{tier}_{name}.npz")
	build_gpu_ready_taup_cache(
		cache_path=cache_path,
		model_name=taup_npz,
		phases=("P", "S"),
		max_deg=float(dist_grid[-1]),
		max_depth_km=float(depth_grid[-1]),
		dist_grid=dist_grid,
		depth_grid=depth_grid,
		n_jobs=1,  # parallelize over profiles in joblib instead
		force_rebuild=force_rebuild,
	)

	validate_cache_sanity(cache_path, tier=tier)
	return cache_path


def write_and_compile_tvel(depths_km, vp, vs, rho, out_dir, name):
	"""Writes a 1D .tvel file and compiles it to a TauP .npz model."""
	os.makedirs(out_dir, exist_ok=True)
	tvel_path = os.path.join(out_dir, f"{name}.tvel")
	with open(tvel_path, "w") as f:
		f.write(f"{name}\n{name}\n")
		for z, p, s, r in zip(depths_km, vp, vs, rho):
			f.write(f"{z:.4f} {p:.4f} {s:.4f} {r:.4f}\n")
	build_taup_model(tvel_path, output_folder=out_dir)
	return os.path.join(out_dir, f"{name}.npz")


def sample_random_1d_profile(rng: np.random.Generator):
	"""
	Generates a physically valid random 1D crustal profile (sediments + 2–3 crustal layers)
	spliced onto ak135 below a randomized Moho (12–65 km).
	Covers thin oceanic-like crust, basins, cratons, and thick orogenic belts.
	"""
	# Optional slow sedimentary layer (0–6 km)
	has_sed = rng.random() < 0.70
	z_list, vp_list, vs_list, rho_list = [], [], [], []
	z_cur = 0.0

	if has_sed:
		dz_sed = float(rng.uniform(0.5, 6.0))
		vp_sed = float(rng.uniform(MIN_VP_KM_S, 4.8))
		# vpvs_sed = float(rng.uniform(1.75, min(2.15, MAX_VPVS)))
		vpvs_sed = float(rng.uniform(1.75, min(2.35, MAX_VPVS)))
		vs_sed = vp_sed / vpvs_sed
		vp_sed, vs_sed = _clip_layer_vp_vs(vp_sed, vs_sed)
		rho_sed = float(np.clip(1.66 + 0.25 * vp_sed, 1.9, 2.7))
		z_list.extend([z_cur, z_cur + dz_sed])
		vp_list.extend([vp_sed, vp_sed])
		vs_list.extend([vs_sed, vs_sed])
		rho_list.extend([rho_sed, rho_sed])
		z_cur += dz_sed

	# Randomized Moho depth (km) and 2–3 crystalline crustal layers
	moho_km = float(rng.uniform(12.0, 65.0))
	n_crust = int(rng.integers(2, 4))
	fracs = rng.dirichlet(np.ones(n_crust))
	rem_km = max(moho_km - z_cur, 6.0)

	# Strictly increasing baseline Vp with depth so layers stay realistic
	vp_prev = 5.4
	for k in range(n_crust):
		dz = float(fracs[k] * rem_km)
		lo = min(max(vp_prev, 5.2), 7.2)
		hi = max(lo, min(vp_prev + 0.8, 7.2))
		vp_top = float(rng.uniform(lo, hi))
		vp_bot = float(rng.uniform(vp_top, min(vp_top + 0.7, 7.2)))  # <-- was 7.5
		vpvs = float(rng.uniform(1.68, 1.85))
		vp_top, vs_top = _clip_layer_vp_vs(vp_top, vp_top / vpvs)    # <-- added clipper
		vp_bot, vs_bot = _clip_layer_vp_vs(vp_bot, vp_bot / vpvs)    # <-- added clipper
		rho_top = float(np.clip(_brocher_rho(vp_top), 2.4, 3.2))     # <-- uses _brocher_rho
		rho_bot = float(np.clip(_brocher_rho(vp_bot), rho_top, 3.3)) # <-- uses _brocher_rho

		z_list.extend([z_cur, z_cur + dz])
		vp_list.extend([vp_top, vp_bot])
		vs_list.extend([vs_top, vs_bot])
		rho_list.extend([rho_top, rho_bot])
		z_cur += dz
		vp_prev = vp_bot

	zm, vpm, vsm, rhom = load_ak135_mantle_tail(min_depth_km=z_cur)

	depths_km = np.concatenate([np.asarray(z_list), zm])
	vp = np.concatenate([np.asarray(vp_list), vpm])
	vs = np.concatenate([np.asarray(vs_list), vsm])
	rho = np.concatenate([np.asarray(rho_list), rhom])
	return depths_km, vp, vs, rho


def validate_1d_profile(depths_km, vp, vs, rho, name="profile"):
	"""Verifies monotonic depth ordering, physical units (km, km/s, g/cm^3), and Earth extent."""
	z = np.asarray(depths_km, dtype=np.float64)
	p = np.asarray(vp, dtype=np.float64)
	s = np.asarray(vs, dtype=np.float64)
	r = np.asarray(rho, dtype=np.float64)

	assert len(z) >= 4, f"{name}: too few layers ({len(z)})"
	assert np.all(np.isfinite(z) & np.isfinite(p) & np.isfinite(s) & np.isfinite(r)), f"{name}: non-finite values"
	assert abs(z[0]) < 1e-3, f"{name}: must start at depth 0 km, got {z[0]}"
	assert np.all(np.diff(z) >= 0.0), f"{name}: depths are not non-decreasing"
	assert z[-1] >= 6370.0, f"{name}: must extend to ~6371 km (got {z[-1]:.1f} km)"

	# Unit & physics sanity bounds (crust + mantle)
	assert np.all((p >= 1.4) & (p <= 14.5)), f"{name}: Vp out of range [{p.min():.2f}, {p.max():.2f}] km/s"
	assert np.all((s >= 0.0) & (s <= 8.5)), f"{name}: Vs out of range [{s.min():.2f}, {s.max():.2f}] km/s"
	assert np.all((r >= 1.0) & (r <= 14.0)), f"{name}: rho out of range [{r.min():.2f}, {r.max():.2f}] g/cm^3"
	# Solid layers (Vs > 0) must satisfy Vp > Vs
	solid = s > 0.0
	assert np.all(p >= MIN_VP_KM_S), f"{name}: Vp below floor ({p.min():.2f})"
	assert np.all(s[solid] >= MIN_VS_KM_S), f"{name}: Vs below floor ({s[solid].min():.2f})"
	solid_crust = solid & (z <= 100.0)
	assert np.all(p[solid_crust] / s[solid_crust] <= MAX_VPVS + 1e-3), f"{name}: crustal Vp/Vs too high"


def validate_cache_sanity(cache_path: str, tier: str = "regional"):
	"""Spot-checks a saved factored-slowness cache for physical P/S times and moveout."""
	with np.load(cache_path) as z:
		dist = z["dist_grid"]
		dep = z["depth_grid"]
		s_p = z["s_P"]
		s_s = z["s_S"]
		vp0, vs0 = float(z["vp0"]), float(z["vs0"])

	assert np.all(np.diff(dist) > 0), f"{cache_path}: dist_grid not strictly increasing"
	assert np.all(np.diff(dep) > 0), f"{cache_path}: depth_grid not strictly increasing"
	assert 1.5 <= vp0 <= 9.0 and 0.5 <= vs0 < vp0, f"{cache_path}: bad surface vel vp0={vp0}, vs0={vs0}"

	# Reconstruct travel times for shallowest depth slice (dep[0])
	chord = _spherical_chord_km_np(dist, np.full_like(dist, dep[0]))
	t_p = s_p[:, 0] * chord
	t_s = s_s[:, 0] * chord

	valid = np.isfinite(t_p) & np.isfinite(t_s) & (dist > 0.0)
	assert valid.sum() >= 0.8 * len(dist), f"{cache_path}: too few valid P/S cells ({valid.sum()}/{len(dist)})"

	assert MIN_VP_KM_S <= vp0 <= 9.0 and MIN_VS_KM_S <= vs0 < vp0, (
		f"{cache_path}: bad surface vel vp0={vp0}, vs0={vs0}"
	)

	# S must always arrive after P at the same distance
	assert np.all(t_s[valid] > t_p[valid]), f"{cache_path}: found S <= P travel time"
	# Travel time must generally increase with distance on shallow slice
	tp_v = t_p[valid]
	assert tp_v[-1] > tp_v[0], f"{cache_path}: P travel time does not increase with distance"

	# Apparent average speed check (~3–12 km/s for P depending on distance tier)
	v_app_p = chord[valid] / np.maximum(tp_v, 1e-6)
	assert np.all((v_app_p >= 1.5) & (v_app_p <= 14.0)), (
		f"{cache_path}: unphysical apparent P speed [{v_app_p.min():.2f}, {v_app_p.max():.2f}] km/s"
	)
	print(
		f"[OK] {os.path.basename(cache_path)} ({tier}) | "
		f"deg=[0, {dist[-1]:.1f}], z=[0, {dep[-1]:.0f} km] | "
		f"tP_max={tp_v[-1]:.1f}s, tS_max={t_s[valid][-1]:.1f}s"
	)



if __name__ == "__main__":
	OUT_DIR = "/scratch/users/imcbrear/Sparse/VelocityModels"
	os.makedirs(OUT_DIR, exist_ok=True)

	FORCE_REBUILD = True
	BUILD_MODEL_BANK = True
	max_deg_val = 95

	array_task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
	array_task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))

	n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

	# Only task 0 builds the global ak135 caches
	if array_task_id == 0:
		primary_cache = build_gpu_ready_taup_cache(
			cache_path=os.path.join(OUT_DIR, "taup_primary_%ddeg.npz"%max_deg_val),
			model_name="ak135",
			phases=("P", "S"),
			max_deg=float(max_deg_val),
			max_depth_km=700.0,
			n_jobs=n_workers,
			force_rebuild=FORCE_REBUILD,
		)

		sec_phases = ("pP", "sP", "PcP", "ScP", "PP", "PKiKP", "PKIKP")
		secondary_cache = build_gpu_ready_taup_cache(
			cache_path=os.path.join(OUT_DIR, "taup_secondary_180deg.npz"),
			model_name="ak135",
			phases=sec_phases,
			max_deg=180.0,
			max_depth_km=700.0,
			n_jobs=n_workers,
			force_rebuild=FORCE_REBUILD,
		)
		validate_cache_sanity(primary_cache, tier="global")

	if BUILD_MODEL_BANK and HAS_JOBLIB:
		crust1 = load_crust1_grid("./crust1.0")
		rng = np.random.default_rng(42)
		tiers = ["local", "near_regional", "regional", "large_regional", "global"]

		n_total = 10000
		n_rand = n_total // 2    # 5000 synthetic randomized 1D profiles
		n_c1 = n_total - n_rand  # 5000 CRUST1.0 profiles

		jobs = []

		# 50% randomized 1D profiles (pre-generated deterministically on main process)
		for i in range(n_rand):
			tier = tiers[i % len(tiers)]
			prof = sample_random_1d_profile(rng)
			jobs.append((f"rand1d_{i:04d}", prof, tier))

		# 50% CRUST1.0 profiles sampled globally (avoiding extreme poles)
		for i in range(n_c1):
			tier = tiers[i % len(tiers)]
			lat = float(rng.uniform(-70.0, 70.0))
			lon = float(rng.uniform(-180.0, 180.0))
			prof = extract_crust1_1d_profile(crust1, lat, lon, skip_water_ice=True)
			jobs.append((f"c1_{i:04d}", prof, tier))

		# Shard across SLURM array tasks (no-op when running locally with count=1)
		my_jobs = jobs[array_task_id::array_task_count]
		print(
			f"[INFO] Task {array_task_id}/{array_task_count}: "
			f"processing {len(my_jobs)}/{len(jobs)} profiles -> {OUT_DIR}"
		)

		def _worker(name, prof, tier):
			try:
				z, vp, vs, rho = prof
				return compile_and_cache_profile(
					z, vp, vs, rho,
					out_dir=OUT_DIR,
					name=name,
					tier=tier,
					force_rebuild=FORCE_REBUILD,
				)
			except Exception as e:
				print(f"[WARN] Skipping {name} ({tier}): {e}")
				return None

		n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
		results = Parallel(n_jobs=n_workers)(delayed(_worker)(*j) for j in my_jobs)
		ok_count = sum(r is not None for r in results)
		print(
			f"[OK] Task {array_task_id}: built/verified {ok_count}/{len(my_jobs)} caches "
			f"in {OUT_DIR}"
		)
