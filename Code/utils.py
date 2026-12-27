

from imports import *

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_E = float(np.sqrt(WGS84_E2))
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2)
SPHERE_R = 6371e3
R_EARTH_KM = 6371.0


TAUP_CACHE_SCHEMA = "dg76_metric_v2"
_MODEL_DISCONTINUITIES_KM = {
	"ak135": (20.0, 35.0, 120.0, 210.0, 410.0, 660.0),
	"iasp91": (20.0, 35.0, 210.0, 410.0, 660.0),
}


##################################
#### Projections and Sampling ####
##################################


def lla2ecef(p, a=WGS84_A, e=WGS84_E):
	"""Vectorized NumPy LLA (deg, deg, m) -> ECEF (m)."""
	p_arr = np.asarray(p, dtype=np.float64)
	if p_arr.size == 0:
		return p_arr.reshape(0, 3).copy()
	lat = np.deg2rad(p_arr[:, 0])
	lon = np.deg2rad(p_arr[:, 1])
	alt = p_arr[:, 2]
	e2 = float(e) * float(e)
	sin_lat, cos_lat = np.sin(lat), np.cos(lat)
	N = float(a) / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
	x = (N + alt) * cos_lat * np.cos(lon)
	y = (N + alt) * cos_lat * np.sin(lon)
	z = ((1.0 - e2) * N + alt) * sin_lat
	return np.column_stack((x, y, z))


def ecef2lla(x, a=WGS84_A, e=WGS84_E):
	"""Vectorized NumPy ECEF (m) -> LLA (deg, deg, m) via closed-form Bowring."""
	x_arr = np.asarray(x, dtype=np.float64)
	if x_arr.size == 0:
		return x_arr.reshape(0, 3).copy()
	a = float(a)
	e2 = float(e) * float(e)
	b = a * np.sqrt(1.0 - e2)
	ep2 = e2 / (1.0 - e2) if e2 > 0.0 else 0.0

	px, py, pz = x_arr[:, 0], x_arr[:, 1], x_arr[:, 2]
	p = np.hypot(px, py)
	th = np.arctan2(a * pz, b * p)
	sin_th, cos_th = np.sin(th), np.cos(th)
	lon = np.arctan2(py, px)
	lat = np.arctan2(
		pz + ep2 * b * (sin_th ** 3),
		p - e2 * a * (cos_th ** 3),
	)

	sin_lat, cos_lat = np.sin(lat), np.cos(lat)
	N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
	use_z = np.abs(sin_lat) > np.abs(cos_lat)
	alt = np.where(
		use_z,
		pz / np.where(use_z, sin_lat, 1.0) - N * (1.0 - e2),
		p / np.where(use_z, 1.0, cos_lat) - N,
	)
	return np.column_stack((np.rad2deg(lat), np.rad2deg(lon), alt))


def lla2ecef_torch(
	lla: torch.Tensor,
	a: float = WGS84_A,
	e: float = WGS84_E,
) -> torch.Tensor:
	"""
	Vectorized, autograd-safe Torch LLA (deg, deg, m) -> ECEF (m).
	Computes internally in float64 and casts back to `lla.dtype`.
	(Arg order `(lla, e, a)` preserved for backward compatibility.)
	"""
	if lla is None or lla.numel() == 0:
		return lla

	if float(a) < 1.0 or not (0.0 <= float(e) < 1.0):
		raise ValueError(f"Expected (a_meters, e in [0, 1)), got a={a}, e={e} — check arg order.")

	orig_dtype = lla.dtype
	l64 = lla.to(torch.float64)
	lat = torch.deg2rad(l64[:, 0])
	lon = torch.deg2rad(l64[:, 1])
	alt = l64[:, 2]

	e_sq = float(e) * float(e)
	sin_lat, cos_lat = torch.sin(lat), torch.cos(lat)
	N = float(a) / torch.sqrt(1.0 - e_sq * sin_lat * sin_lat)

	x = (N + alt) * cos_lat * torch.cos(lon)
	y = (N + alt) * cos_lat * torch.sin(lon)
	z = (N * (1.0 - e_sq) + alt) * sin_lat
	return torch.stack((x, y, z), dim=1).to(orig_dtype)


def _ecef_to_geodetic_rad_torch(xyz_ecef: torch.Tensor, a: float, e: float):
	"""
	Shared closed-form Bowring ECEF (m) -> geodetic (lat_rad, lon_rad, alt_m, ...).
	Computed in float64; pole-safe and autograd-safe.
	"""
	c64 = xyz_ecef.to(torch.float64)
	a = float(a)
	e_sq = float(e) * float(e)
	b = a * float(np.sqrt(1.0 - e_sq))
	ep_sq = e_sq / (1.0 - e_sq) if e_sq > 0.0 else 0.0

	x, y, z = c64[:, 0], c64[:, 1], c64[:, 2]
	p = torch.sqrt((x * x + y * y).clamp(min=1e-24))
	th = torch.atan2(a * z, b * p)
	sin_th, cos_th = torch.sin(th), torch.cos(th)
	lat = torch.atan2(
		z + ep_sq * b * (sin_th * sin_th * sin_th),
		p - e_sq * a * (cos_th * cos_th * cos_th),
	)
	lon = torch.atan2(y, x)

	sin_lat, cos_lat = torch.sin(lat), torch.cos(lat)
	sin_lon, cos_lon = torch.sin(lon), torch.cos(lon)
	N = a / torch.sqrt(1.0 - e_sq * sin_lat * sin_lat)

	use_z = sin_lat.abs() > cos_lat.abs()
	safe_sin = torch.where(use_z, sin_lat, torch.ones_like(sin_lat))
	safe_cos = torch.where(use_z, torch.ones_like(cos_lat), cos_lat)
	alt = torch.where(
		use_z,
		z / safe_sin - N * (1.0 - e_sq),
		p / safe_cos - N,
	)
	return lat, lon, alt, N, sin_lat, cos_lat, sin_lon, cos_lon, e_sq


def ecef2lla_torch(
	xyz_ecef: torch.Tensor,
	a: float = WGS84_A,
	e: float = WGS84_E,
) -> torch.Tensor:
	"""Vectorized, pole-safe, autograd-safe Torch ECEF (m) -> LLA (deg, deg, m)."""
	if xyz_ecef is None or xyz_ecef.numel() == 0:
		return xyz_ecef
	lat, lon, alt, *_ = _ecef_to_geodetic_rad_torch(xyz_ecef, a=a, e=e)
	return torch.stack((torch.rad2deg(lat), torch.rad2deg(lon), alt), dim=1).to(xyz_ecef.dtype)


def lla2ecef_scaled(p, scale_depth=1.0, a=WGS84_A, e=WGS84_E, ref_depth_m=0.0):
	"""
	WGS84 ECEF conversion with linear radial depth scaling along the ellipsoidal
	normal for distance-based clustering (scale_depth=0.5 doubles vertical linking
	radius; scale_depth=0.0 projects onto the surface). Intentionally linear rather
	than `get_warped_metric_space`'s conformal log thickness.
	"""
	s = float(scale_depth)
	if s < 0.0:
		raise ValueError(f"scale_depth must be >= 0, got {s}")
	p_scaled = np.array(p, dtype=np.float64, copy=True)
	if p_scaled.size == 0:
		return p_scaled.reshape(0, 3)
	p_scaled[:, 2] = float(ref_depth_m) + (p_scaled[:, 2] - float(ref_depth_m)) * s
	return lla2ecef(p_scaled, a=a, e=e)


def warp_metric_space_torch(
	lla_t: torch.Tensor,
	depth_boost: float,
	scale_time: float,
	scale_rel: float,
	rbest: torch.Tensor,
	mn: torch.Tensor,
	use_spherical: bool = False,
) -> torch.Tensor:
	"""
	Maps [N, 3] (lat, lon, depth_m) or [N, 4] (lat, lon, depth_m, t_sec) into
	origin-centered, rotation-aligned, depth-boosted, scale_rel-normalized 3D/4D coords.
	Matches `get_warped_metric_space` and `warp_cart_ellipsoidal_torch` identically:
	exact WGS84 geodetic footprint + outward normal, conformal log thickness at ALL
	`depth_boost` values (including 1.0), computed internally in float64.
	"""
	if lla_t is None or lla_t.numel() == 0:
		return lla_t

	orig_dtype = lla_t.dtype
	lla64 = lla_t.to(torch.float64)
	rb64 = rbest.to(device=lla_t.device, dtype=torch.float64)
	mn64 = mn.to(device=lla_t.device, dtype=torch.float64).reshape(1, 3)

	a = 6371e3 if use_spherical else WGS84_A
	e_sq = 0.0 if use_spherical else WGS84_E2

	# 1. Exact geodetic surface projection (alt = 0) & outward unit normal (float64)
	lat = torch.deg2rad(lla64[:, 0])
	lon = torch.deg2rad(lla64[:, 1])
	sin_lat, cos_lat = torch.sin(lat), torch.cos(lat)
	sin_lon, cos_lon = torch.sin(lon), torch.cos(lon)

	N = a / torch.sqrt(1.0 - e_sq * sin_lat * sin_lat)
	xyz_surface = torch.stack(
		(N * cos_lat * cos_lon, N * cos_lat * sin_lon, N * (1.0 - e_sq) * sin_lat),
		dim=1,
	)
	r_surface = torch.linalg.vector_norm(xyz_surface, dim=1, keepdim=True)
	n_unit = torch.stack((cos_lat * cos_lon, cos_lat * sin_lon, sin_lat), dim=1)

	# 2. Signed conformal log radial thickness (depths below sea level are negative -> inward along -n_unit)
	depths = lla64[:, 2:3]
	r_phys = torch.clamp(r_surface + depths, min=1.0)
	thickness_log = r_surface * torch.log(r_surface / r_phys)

	# 3. Warped 3D manifold rotated & centered into local/global frame
	xyz_warped = xyz_surface - n_unit * (thickness_log * float(depth_boost))
	xyz_local = (xyz_warped - mn64) @ rb64.T
	xyz_norm = xyz_local / float(scale_rel)

	if lla64.size(1) >= 4:
		t_norm = (lla64[:, 3:4] * float(scale_time)) / float(scale_rel)
		return torch.cat((xyz_norm, t_norm), dim=1).to(orig_dtype)

	return xyz_norm.to(orig_dtype)


def warp_cart_ellipsoidal_torch(
	cart: torch.Tensor,
	rbest: torch.Tensor,
	mn: torch.Tensor,
	depth_boost: float = 1.0,
	use_spherical: bool = False,
) -> torch.Tensor:
	"""
	Exact WGS84 (or spherical) ellipsoidal radial depth-boosting in ECEF.
	Matches `get_warped_metric_space` and `warp_metric_space_torch` identically:
	geodetic footprint + outward normal, conformal log thickness at ALL
	`depth_boost` values (including 1.0), computed internally in float64.
	"""
	if cart is None or cart.numel() == 0:
		return cart

	orig_dtype = cart.dtype
	a = SPHERE_R if use_spherical else WGS84_A
	e = 0.0 if use_spherical else WGS84_E

	c64 = cart.to(torch.float64)
	rb64 = rbest.to(device=cart.device, dtype=torch.float64)
	mn64 = mn.to(device=cart.device, dtype=torch.float64).reshape(1, 3)
	xyz_ecef = c64 @ rb64 + mn64

	_, _, alt, N, sin_lat, cos_lat, sin_lon, cos_lon, e_sq = _ecef_to_geodetic_rad_torch(
		xyz_ecef, a=a, e=e
	)

	xyz_surface = torch.stack(
		(N * cos_lat * cos_lon, N * cos_lat * sin_lon, N * (1.0 - e_sq) * sin_lat),
		dim=1,
	)
	r_surface = torch.linalg.vector_norm(xyz_surface, dim=1, keepdim=True)
	n_unit = torch.stack((cos_lat * cos_lon, cos_lat * sin_lon, sin_lat), dim=1)
	r_phys = torch.clamp(r_surface + alt.unsqueeze(1), min=1.0)
	thickness_log = r_surface * torch.log(r_surface / r_phys)
	xyz_warped_ecef = xyz_surface - n_unit * (thickness_log * float(depth_boost))
	return ((xyz_warped_ecef - mn64) @ rb64.T).to(orig_dtype)


def _spherical_chord_km_np(deg: np.ndarray, z_km: np.ndarray) -> np.ndarray:
	"""Exact 3D chord distance (km) in a spherical Earth of radius R_EARTH_KM."""

	if np.any(z_km < 0.0):
		raise ValueError(f"_spherical_chord_km_np expects positive-down z_km >= 0, got min={float(np.min(z_km))}")

	half_rad = 0.5 * np.deg2rad(deg)
	sin_h = np.sin(half_rad)
	r_src = np.maximum(0.0, R_EARTH_KM - z_km)
	chord_sq = z_km * z_km + 4.0 * R_EARTH_KM * r_src * (sin_h * sin_h)
	return np.sqrt(np.maximum(0.0, chord_sq))


def _spherical_chord_km_torch(deg: torch.Tensor, z_km: torch.Tensor, check_bounds: bool = False) -> torch.Tensor:
	"""Differentiable 3D chord distance (km) in a spherical Earth of radius R_EARTH_KM."""
	if check_bounds and (z_km < 0.0).any():
		raise ValueError(
			f"_spherical_chord_km_torch expects positive-down z_km >= 0, got min={float(z_km.detach().min().item())}"
		)

	half_rad = 0.5 * torch.deg2rad(deg)
	sin_h = torch.sin(half_rad)
	r_src = (R_EARTH_KM - z_km).clamp_min(0.0)
	chord_sq = z_km * z_km + 4.0 * R_EARTH_KM * r_src * (sin_h * sin_h)
	return torch.sqrt(chord_sq.clamp_min(0.0) + 1e-12)


def _eval_vel_scalar(vmod, depth_km: float, wave_type: str) -> float:
	"""Safely extracts a Python float from ObsPy's evaluate_below without NumPy scalar warnings."""
	return float(np.asarray(vmod.evaluate_below(depth_km, wave_type)).item())


def deg_to_chord_km(deg: float, earth_radius_km: float = 6371.0) -> float:
	return float(2.0 * earth_radius_km * np.sin(np.deg2rad(deg) / 2.0))

# ==============================================================================
# 1. ZERO-DEPENDENCY VECTORIZED DG76 / KG96 ELLIPTICITY INTEGRAL OVER AK135
# ==============================================================================
def _hydrostatic_ellipticity(r_km: np.ndarray) -> np.ndarray:
	"""
	Hydrostatic flattening profile epsilon(r) inside Earth (PREM/ak135 Clairaut profile):
	epsilon(R_earth) = 1/298.257, decreasing smoothly to ~1/393 at CMB (3480 km) and ~1/415 at ICB.
	"""
	x = np.clip(r_km / R_EARTH_KM, 0.0, 1.0)
	return WGS84_F * (0.715 + 0.285 * (x ** 2))


def _default_use_checkpoint(min_vram_gb: float = 70.0) -> bool:
	"""Disable outer layer checkpointing on 80 GB+ GPUs; keep it on smaller GPUs."""
	if not torch.cuda.is_available():
		return True
	total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
	return total_gb < min_vram_gb


def deg_to_surface_chord_km(deg: float, use_spherical: bool = False) -> float:
	"""
	3D chord length (km) for angular separation `deg` on either:
	  - spherical Earth (R = 6371.0 km)
	  - WGS84 ellipsoid (semi-major axis a = 6378.137 km; conservative upper bound across latitudes)
	"""
	r_km = 6371.0 if use_spherical else 6378.137
	return float(2.0 * r_km * np.sin(np.deg2rad(deg) / 2.0))


def lla_to_surface_ecef_km(lla: np.ndarray, use_spherical: bool = False) -> np.ndarray:
	"""
	Projects geodetic (lat, lon, alt) to zero-altitude ECEF coordinates (km) using
	exact WGS84 ellipsoid (`e=0.081819190842622, a=6378137.0`) when `use_spherical=False`,
	or spherical (`e=0.0, a=6371000.0`) when `use_spherical=True`.
	"""
	surf = np.column_stack([lla[:, 0], lla[:, 1], np.zeros(len(lla), dtype=lla.dtype)])
	if use_spherical:
		return np.asarray(lla2ecef(surf, e=0.0, a=6371e3), dtype=np.float64) / 1000.0
	return np.asarray(lla2ecef(surf), dtype=np.float64) / 1000.0


def compute_domain_radius_m(
	lat_range,
	lon_range,
	depth_range,
	earth_a: float,
	use_global: bool = False,
) -> float:
	dz_m = abs(float(depth_range[1]) - float(depth_range[0]))
	if use_global:
		return float(np.hypot(np.pi * float(earth_a), 0.5 * dz_m))

	lat0, lat1 = float(lat_range[0]), float(lat_range[1])
	dlon_deg = float(dlon_diff(lon_range))
	lat_c = np.deg2rad(0.5 * (lat0 + lat1))
	lon_c = np.deg2rad(float(lon_range[0]) + 0.5 * dlon_deg)

	lats = np.deg2rad(np.linspace(lat0, lat1, 5))
	lons = np.deg2rad(float(lon_range[0]) + np.linspace(0.0, dlon_deg, 5))
	la, lo = np.meshgrid(lats, lons, indexing="ij")

	dlat = la - lat_c
	dlon = lo - lon_c
	h = np.sin(0.5 * dlat) ** 2 + np.cos(lat_c) * np.cos(la) * (np.sin(0.5 * dlon) ** 2)
	max_arc_m = float(np.max(2.0 * float(earth_a) * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))))
	return float(np.hypot(max_arc_m, 0.5 * dz_m))


def estimate_auto_time_lapse(
	locs: np.ndarray,
	trv_even: np.ndarray,
	dt_cycle_graph: float,
	sidelobe_scale: float = 0.5, # 1.5
) -> dict:
	dt_cycle_graph = float(dt_cycle_graph)
	sidelobe_scale = float(sidelobe_scale)
	if dt_cycle_graph <= 0.0:
		raise ValueError(f"dt_cycle_graph must be positive, got {dt_cycle_graph}")
	if sidelobe_scale <= 0.0:
		raise ValueError(f"sidelobe_scale must be positive, got {sidelobe_scale}")
	if trv_even.size == 0 or locs.shape[0] < 2:
		raise ValueError(
			f"Cannot compute n_cycles: empty trv_even (size={trv_even.size}) "
			f"or fewer than 2 stations (n_sta={locs.shape[0]})."
		)

	tp = trv_even[:, :, 0]
	ts = trv_even[:, :, 1]
	valid_p = np.isfinite(tp) & (tp >= 0.0)
	valid_s = np.isfinite(ts) & (ts >= 0.0)

	spreads = []
	for i in range(0, len(tp), max(1, len(tp) // 2000)):
		vp = tp[i, valid_p[i]]
		if vp.size >= 4:
			spreads.append(float(np.percentile(vp, 90) - np.percentile(vp, 10)))

	sp_mask = valid_p & valid_s
	if not spreads and not sp_mask.any():
		raise ValueError(
			"Cannot compute n_cycles: no valid P spreads (>=4 stations) and no valid S-P pairs."
		)

	avg_sp = float(np.nanmedian(ts[sp_mask] - tp[sp_mask])) if sp_mask.any() else 0.0
	avg_spread = float(np.median(spreads)) if spreads else 0.0

	avg_sidelobe_s = max(avg_spread, avg_sp, dt_cycle_graph * 2.0)
	est_win_dur = max(dt_cycle_graph * 4.0, sidelobe_scale * avg_sidelobe_s)
	est_n_cycles = int(np.clip(np.ceil(est_win_dur / max(dt_cycle_graph, 1e-3)), 4, 24))

	return {
		"dt_cycle": dt_cycle_graph,
		"n_cycles": est_n_cycles,
		"win_dur": float(est_n_cycles * dt_cycle_graph),
		"avg_sidelobe_s": avg_sidelobe_s,
	}


def reflect_bounds(val, low, high):
	"""
	Mirrors values outside [low, high] smoothly back into [low, high]
	via periodic 2*span reflection. Supports scalar or broadcastable array bounds.
	"""
	is_scalar = (np.ndim(val) == 0) and (np.ndim(low) == 0) and (np.ndim(high) == 0)
	val_arr, low_arr, high_arr = np.broadcast_arrays(
		np.asarray(val, dtype=np.float64),
		np.asarray(low, dtype=np.float64),
		np.asarray(high, dtype=np.float64),
	)
	span = high_arr - low_arr
	safe_span = np.where(span > 0.0, span, 1.0)
	v = (val_arr - low_arr) % (2.0 * safe_span)
	v = np.where(v > safe_span, 2.0 * safe_span - v, v)
	out = np.where(span > 0.0, v + low_arr, low_arr)
	return out.item() if is_scalar else out


@torch.no_grad()
def eval_depth_floor_m(pts_lla: np.ndarray, depth_floor_fn) -> np.ndarray:
	"""Evaluate LatLonSurfaceGrid on (N, >=2) LLA array; returns (N,) float64 meters (negative down).
	Non-finite grid outputs are mapped to -inf (unconstrained).
	"""
	if len(pts_lla) == 0:
		return np.empty(0, dtype=np.float64)

	dev = next(depth_floor_fn.buffers()).device
	try:
		lat_t = torch.as_tensor(pts_lla[:, 0], dtype=torch.float32, device=dev)
		lon_t = torch.as_tensor(pts_lla[:, 1], dtype=torch.float32, device=dev)
		out = depth_floor_fn(lat_t, lon_t).detach().cpu()
		arr = out.numpy().astype(np.float64).reshape(-1)
	except RuntimeError:
		lat_t = torch.tensor(pts_lla[:, 0].tolist(), dtype=torch.float32, device=dev)
		lon_t = torch.tensor(pts_lla[:, 1].tolist(), dtype=torch.float32, device=dev)
		out = depth_floor_fn(lat_t, lon_t).detach().cpu()
		arr = np.asarray(out.tolist(), dtype=np.float64).reshape(-1)

	return np.where(np.isfinite(arr), arr, -np.inf)



def compute_warped_expected_spacing(
	N,
	lat_range=None,
	lon_range=None,
	depth_range=None,
	time_range=None,
	use_time=False,
	scale_time=None,
	depth_boost=1.0,
	use_global=False,
	r_min=None,
	r_max=None,
	earth_radius=6378137.0,
	use_spherical=False,
):
	a = 6371e3 if use_spherical else float(earth_radius)
	dlon = 2.0 * np.pi if use_global else np.deg2rad(dlon_diff(lon_range))

	if use_spherical:
		sin_diff = 2.0 if use_global else abs(np.sin(np.deg2rad(lat_range[1])) - np.sin(np.deg2rad(lat_range[0])))
		Area_metric = (a ** 2) * dlon * sin_diff
	else:
		q_diff = 2.0 * get_wgs84_area_val(90.0) if use_global else abs(
			get_wgs84_area_val(lat_range[1]) - get_wgs84_area_val(lat_range[0])
		)
		Area_metric = 0.5 * (a ** 2) * dlon * q_diff

	Volume_space_metric = compute_shell_volume_m3(
		lat_range, lon_range, depth_range, use_global=use_global, use_spherical=use_spherical
	) * depth_boost

	hex_factor_3d = 0.74048
	nominal_spacing_space = (Volume_space_metric / (hex_factor_3d * max(N, 1))) ** (1.0 / 3.0)

	if use_time and (time_range is not None) and (scale_time is not None):
		Volume_4d_metric = Volume_space_metric * (2.0 * time_range * scale_time)
		nominal_spacing_4d = (Volume_4d_metric / max(N, 1)) ** (1.0 / 4.0)
		nominal_spacing_time = (2.0 * time_range) / (max(N, 1) ** (1.0 / 4.0))
		return Volume_4d_metric, Volume_space_metric, Area_metric, nominal_spacing_4d, nominal_spacing_space, nominal_spacing_time

	return Volume_space_metric, Volume_space_metric, Area_metric, nominal_spacing_space, nominal_spacing_space, 0.0


def get_warped_metric_space(
	x_grid,
	depth_boost,
	scale_t,
	scale_val=10000.0,
	R_ref=6378137.0,
	density_weights=None,
	return_physical_units=False,
	use_spherical=False,
):
	x_grid = np.asarray(x_grid, dtype=np.float64)
	n_out_cols = 4 if (x_grid.ndim == 2 and x_grid.shape[1] >= 4 and scale_t is not None) else 3
	if x_grid.size == 0:
		return np.empty((0, n_out_cols), dtype=np.float64)

	a = 6371e3 if use_spherical else 6378137.0
	b = 6371e3 if use_spherical else 6356752.314245
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	# 1. Exact WGS84 / spherical surface projection at altitude = 0
	lla_surf = np.column_stack([x_grid[:, 0], x_grid[:, 1], np.zeros(len(x_grid), dtype=np.float64)])
	xyz_surface = lla2ecef(lla_surf, e=e_ecc, a=a)
	r_surface = np.linalg.norm(xyz_surface, axis=1, keepdims=True)

	# 2. Outward ellipsoidal unit normal
	n = xyz_surface / np.array([a**2, a**2, b**2], dtype=np.float64)
	n_unit = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

	# 3. Signed radial thickness (depths < 0 below sea level => r_phys < r_surface => thickness_log > 0 => inward)
	depths = x_grid[:, 2:3]
	r_phys = np.maximum(r_surface + depths, 1.0)
	thickness_log = r_surface * np.log(r_surface / r_phys)

	# 4. Construct warped 3D manifold
	xyz_warped = xyz_surface - (n_unit * thickness_log * float(depth_boost))

	if n_out_cols == 4:
		t_warped = x_grid[:, 3:4] * float(scale_t)
		if density_weights is not None:
			dw = np.asarray(density_weights, dtype=np.float64).reshape(-1, 1)
			t_warped = t_warped * (dw ** 0.125)
		p4d_warped = np.hstack([xyz_warped, t_warped])
	else:
		p4d_warped = xyz_warped

	if not return_physical_units:
		origin = p4d_warped.mean(axis=0, keepdims=True)
		return (p4d_warped - origin) / float(scale_val)
	return p4d_warped


def get_ellipsoid_paddings(lat_min, lat_max, buffer_m):
	# WGS84 Constants
	a = 6378137.0
	e2 = 0.00669437999014
	
	def get_radii(lat_deg):
		phi = np.deg2rad(np.clip(lat_deg, -89.9999, 89.9999)) # # lat_deg np.clip(lat_deg, -89.9999, 89.9999)
		denom = (1.0 - e2 * np.sin(phi)**2)**1.5
		M = a * (1.0 - e2) / denom  # Radius for Latitude
		N = a / np.sqrt(1.0 - e2 * np.sin(phi)**2) # Radius for Longitude
		return M, N

	# Calculate radii at both boundaries
	M_min, N_min = get_radii(lat_min)
	M_max, N_max = get_radii(lat_max)

	# Latitude padding (Degrees) - can vary slightly min vs max
	pad_lat_min = np.rad2deg(buffer_m / M_min)
	pad_lat_max = np.rad2deg(buffer_m / M_max)

	# Longitude padding (Degrees) - varies significantly min vs max
	# pad_lon_min = np.rad2deg(buffer_m / (N_min * np.cos(np.deg2rad(lat_min))))
	# pad_lon_max = np.rad2deg(buffer_m / (N_max * np.cos(np.deg2rad(lat_max))))
	pad_lon_min = np.rad2deg(buffer_m / (N_min * np.cos(np.deg2rad(np.clip(lat_min, -89.9999, 89.9999)))))
	pad_lon_max = np.rad2deg(buffer_m / (N_max * np.cos(np.deg2rad(np.clip(lat_max, -89.9999, 89.9999)))))

	return (pad_lat_min, pad_lat_max), (pad_lon_min, pad_lon_max)

def get_wgs84_area_val(lat_deg):

	"""Computes the WGS84 area-proportional value for a given latitude."""
	lat_rad = np.deg2rad(lat_deg)
	e2 = 0.00669437999014  # WGS84 eccentricity squared
	e = np.sqrt(e2)
	sin_phi = np.sin(lat_rad)
	sin_phi = np.clip(sin_phi, -0.999999, 0.999999)

	# Standard formula for ellipsoidal surface area relative to latitude
	term1 = (1 - e2) * sin_phi / (1 - e2 * sin_phi**2)
	term2 = ((1 - e2) / (2 * e)) * np.log((1 - e * sin_phi) / (1 + e * sin_phi))
	return term1 - term2

def u_to_geodetic_lat(u_random, lat_range):
	# WGS84 Constants
	e = 0.0818191908426215
	e2 = e**2
	
	# def get_q(lat_deg):
	# 	phi = np.deg2rad(lat_deg)
	# 	s = np.sin(phi)
	# 	# Using the standard USGS/Snyder form for q
	# 	return (1 - e2) * ( (s / (1 - e2 * s**2)) - (1 / (2 * e)) * np.log((1 - e * s) / (1 + e * s)) )

	# Step 1: Linear mapping in q-space (Area-preserving)
	q_min = get_wgs84_area_val(lat_range[0])
	q_max = get_wgs84_area_val(lat_range[1])
	q_target = q_min + u_random * (q_max - q_min)
	
	# Step 2: Inverse to Authalic Latitude (beta)
	q_polar = get_wgs84_area_val(90.0)
	# Ensure numerical safety for arcsin
	beta = np.arcsin(np.clip(q_target / q_polar, -1.0, 1.0))
	
	# Step 3: Convert Authalic (beta) to Geodetic (phi)
	# WGS84 series coefficients
	P1 = (e2/3 + 31*e2**2/180 + 517*e2**3/5040)
	P2 = (23*e2**2/360 + 251*e2**3/3780)
	P3 = (761*e2**3/45360)
	
	phi_rad = beta + P1*np.sin(2*beta) + P2*np.sin(4*beta) + P3*np.sin(6*beta)
	return np.rad2deg(phi_rad)

def is_in_lon_range(lon, lon_min, lon_max):
	if abs(lon_max - lon_min) >= 360.0 - 1e-9:
		return np.ones_like(np.asarray(lon), dtype=bool)
	# Normalize everything to [0, 360]
	lon = lon % 360
	lon_min = lon_min % 360
	lon_max = lon_max % 360
	if lon_min <= lon_max:
		return (lon >= lon_min) & (lon <= lon_max)
	else: # Crossing the seam
		return (lon >= lon_min) | (lon <= lon_max)

def dlon_diff(lon_range):
	dlon_deg = (lon_range[1] - lon_range[0]) % 360
	if dlon_deg == 0 and lon_range[1] != lon_range[0]: 
		dlon_deg = 360 # Full circle
	if abs(lon_range[1] - lon_range[0]) >= (360.0 - 1e-9): return 360.0
	# dlon = np.deg2rad(dlon_deg)
	return dlon_deg


def compute_ellipsoid_r_bounds(lat_range, depth_range, use_global = False, use_spherical = False):
	"""
	Exact WGS84 / spherical geocentric radius bounds [r_min, r_max] across lat_range and depth_range.
	"""
	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	if use_global:
		lat_min_abs, lat_max_abs = 0.0, 90.0
	else:
		lat_abs = np.abs(np.asarray(lat_range, dtype=np.float64))
		# spans_equator = (lat_range[0] <= 0.0 <= lat_range[1])
		spans_equator = (min(lat_range) <= 0.0 <= max(lat_range))
		lat_min_abs = 0.0 if spans_equator else float(np.min(lat_abs))
		lat_max_abs = float(np.max(lat_abs))

	h_min = float(min(depth_range))
	h_max = float(max(depth_range))
	r_min = float(np.linalg.norm(lla2ecef(np.array([[lat_max_abs, 0.0, h_min]]), e=e_ecc, a=a)))
	r_max = float(np.linalg.norm(lla2ecef(np.array([[lat_min_abs, 0.0, h_max]]), e=e_ecc, a=a)))
	return r_min, r_max

def get_simple_density_ratio(normalized_data, N, frac_edge=0.1):
	num_bins = int(1.0 / frac_edge)
	# Histogram on the [0, 1] range
	counts, _ = np.histogram(normalized_data, bins=num_bins, range=(0.0, 1.0))
	
	expected_per_bin = N / num_bins
	
	# Boundary Ratio: (Average of both edge bins) / (Expected)
	# A value of 1.0 means the edges have the same density as the bulk.
	boundary_ratio = (counts[0] + counts[-1]) / (2 * expected_per_bin + 1e-9)
	
	return boundary_ratio, counts


def estimate_spatial_volume_budget(
	W_phys_min, lat_range, lon_range, depth_range,
	N_max=25000, N_min=512, depth_boost=1.0, use_global=False, use_spherical=False
):
	"""
	3D spatial analog of fit_domain_budget_aware: computes exact WGS84/spherical
	shell volume and determines how many background probes are needed to cover it.
	"""
	# r_min, r_max = compute_ellipsoid_r_bounds(
	# 	lat_range, depth_range, use_global=use_global, use_spherical=use_spherical
	# )
	if use_global:
		dlon = 2.0 * np.pi
		# sin_diff = 2.0
	else:
		dlon = np.deg2rad(dlon_diff(lon_range))
		# sin_diff = np.abs(np.sin(np.deg2rad(lat_range[1])) - np.sin(np.deg2rad(lat_range[0])))

	# vol_real = (1.0 / 3.0) * dlon * sin_diff * np.abs(r_max**3 - r_min**3)

	vol_real = compute_shell_volume_m3(
		lat_range, lon_range, depth_range, use_global=use_global, use_spherical=use_spherical
	)

	vol_space = vol_real * depth_boost
	N_perfect = vol_space / (W_phys_min**3)

	if N_perfect <= N_max:
		final_N = int(max(N_min, np.ceil(N_perfect)))
		final_W_phys = W_phys_min
	else:
		final_N = int(N_max)
		final_W_phys = (vol_space / N_max) ** (1.0 / 3.0)

	return final_N, final_W_phys, vol_space


def compute_shell_volume_m3(
	lat_range,
	lon_range,
	depth_range,
	use_global=False,
	use_spherical=False,
	n_lat_quad=9,
):
	"""
	Exact WGS84 (or spherical) 3D shell volume [m^3] between geodetic heights
	depth_range = [h_min, h_max] (negative below ellipsoid surface).
	"""
	a = 6371e3 if use_spherical else 6378137.0
	e2 = 0.0 if use_spherical else 0.00669437999014

	h_min = float(min(depth_range))
	h_max = float(max(depth_range))
	dh = h_max - h_min
	if dh <= 0.0:
		return 0.0

	dlon = 2.0 * np.pi if use_global else np.deg2rad(dlon_diff(lon_range))
	if dlon <= 0.0:
		return 0.0

	lat0, lat1 = (-90.0, 90.0) if use_global else (float(lat_range[0]), float(lat_range[1]))
	if lat1 == lat0:
		return 0.0
	if lat0 > lat1:
		lat0, lat1 = lat1, lat0

	if use_spherical:
		r0 = a + h_min
		r1 = a + h_max
		sin_diff = 2.0 if use_global else abs(np.sin(np.deg2rad(lat1)) - np.sin(np.deg2rad(lat0)))
		r_sq_mean = (r1 ** 2 + r1 * r0 + r0 ** 2) / 3.0
		return float(dlon * sin_diff * dh * r_sq_mean)

	# Closed-form integral over h, Gauss-Legendre quadrature over geodetic latitude phi
	phi0, phi1 = np.deg2rad(lat0), np.deg2rad(lat1)
	xi, wi = np.polynomial.legendre.leggauss(int(n_lat_quad))
	phi = 0.5 * (phi1 - phi0) * xi + 0.5 * (phi1 + phi0)
	w = 0.5 * (phi1 - phi0) * wi

	s2 = np.sin(phi) ** 2
	denom = np.sqrt(1.0 - e2 * s2)
	N = a / denom
	M = a * (1.0 - e2) / (denom ** 3)

	h_mid = 0.5 * (h_min + h_max)
	h2_mean = (h_min ** 2 + h_min * h_max + h_max ** 2) / 3.0
	integrand = (M * N + (M + N) * h_mid + h2_mean) * np.cos(phi)
	return float(dlon * dh * np.sum(w * integrand))



## Compute Jacobians and build hierachry

def compute_local_frame(locs_lla: np.ndarray, use_spherical: bool = False):
	a = 6371e3 if use_spherical else WGS84_A
	e_ecc = 0.0 if use_spherical else float(np.sqrt(WGS84_E2))
	pts_ecef = lla2ecef(locs_lla, e=e_ecc, a=a)
	mn = pts_ecef.mean(axis=0)
	ctr_lla = ecef2lla(mn[None, :], e=e_ecc, a=a)[0]

	lat = np.deg2rad(float(ctr_lla[0]))
	lon = np.deg2rad(float(ctr_lla[1]))

	sin_lat, cos_lat = np.sin(lat), np.cos(lat)
	sin_lon, cos_lon = np.sin(lon), np.cos(lon)

	rbest = np.array([
		[-sin_lon,            cos_lon,           0.0],
		[-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
		[ cos_lat * cos_lon,  cos_lat * sin_lon, sin_lat],
	], dtype=np.float64)
	return mn, rbest


def build_local_enu_basis(xyz_ecef, a=6378137.0, b=6356752.314245):
	"""
	Computes exact WGS84 geodetic East, North, Up unit vectors in ECEF
	for an [N, 3] array of ECEF points. Works globally (including poles and +-180).
	"""
	# Ellipsoidal outward normal (Up)
	up = xyz_ecef / np.array([a**2, a**2, b**2], dtype=np.float64)
	up /= np.linalg.norm(up, axis=1, keepdims=True)

	# Global Z-axis [0, 0, 1] crossed with Up gives East
	z_axis = np.zeros_like(up)
	z_axis[:, 2] = 1.0
	east = np.cross(z_axis, up)
	east_norm = np.linalg.norm(east, axis=1, keepdims=True)

	# Fallback at exact geographic poles where cross(Z, Up) -> 0
	pole_mask = (east_norm[:, 0] < 1e-8)
	if np.any(pole_mask):
		x_axis = np.zeros_like(up[pole_mask])
		x_axis[:, 0] = 1.0
		east[pole_mask] = np.cross(x_axis, up[pole_mask])
		east_norm[pole_mask] = np.linalg.norm(east[pole_mask], axis=1, keepdims=True)

	east /= east_norm
	north = np.cross(up, east)
	return east, north, up


def estimate_depth_floor_vol_frac(
	depth_floor_fn,
	lat_range,
	lon_range,
	depth_range,
	use_global=False,
	use_spherical=False,
	n_lat=90,
	n_lon=180,
) -> float:
	if depth_floor_fn is None:
		return 1.0

	a = 6371e3 if use_spherical else 6378137.0
	d_lo, d_hi = float(min(depth_range)), float(max(depth_range))
	if d_hi <= d_lo:
		return 1.0

	lat_lo, lat_hi = (-90.0, 90.0) if use_global else (float(lat_range[0]), float(lat_range[1]))
	lon_lo = -180.0 if use_global else float(lon_range[0])
	dlon = 360.0 if use_global else float(dlon_diff(lon_range))

	lats = np.linspace(lat_lo, lat_hi, n_lat, endpoint=False) + 0.5 * (lat_hi - lat_lo) / n_lat
	lons = ((lon_lo + (np.arange(n_lon) + 0.5) * (dlon / n_lon) + 180.0) % 360.0) - 180.0
	lat_g, lon_g = np.meshgrid(lats, lons, indexing="ij")
	pts = np.column_stack([lat_g.ravel(), lon_g.ravel()])

	z_floor = eval_depth_floor_m(pts, depth_floor_fn).reshape(n_lat, n_lon)
	z_min_local = np.clip(z_floor, d_lo, d_hi)

	r_hi = a + d_hi
	w_lat = np.cos(np.deg2rad(lats))[:, None]
	v_clip = float(np.sum(w_lat * (r_hi**3 - (a + z_min_local) ** 3)))
	v_full = float(np.sum(w_lat * (r_hi**3 - (a + d_lo) ** 3)) * n_lon)
	return float(np.clip(v_clip / max(v_full, 1e-12), 1e-3, 1.0))


def perturb_wgs84(
	base_lat_deg,
	base_lon_deg,
	base_depth_m,
	base_t_s,
	src_x_kernel_m,
	src_depth_kernel_m,
	src_t_kernel,
	lat_range,
	lon_range,
	depth_range,
	win_dur,
	is_global_lon=None,
	depth_floor_fn=None,
	a=WGS84_A,
	e=WGS84_E,
):
	"""WGS84 perturbation using exact 3D ECEF tangent rotation, depth floor, and [0, win_dur] reflection."""
	n_pts = len(base_lat_deg)
	if n_pts == 0:
		return np.empty(0), np.empty(0), np.empty(0), np.empty(0)

	base_lat = np.asarray(base_lat_deg, dtype=np.float64)
	base_lon = np.asarray(base_lon_deg, dtype=np.float64)
	base_z = np.asarray(base_depth_m, dtype=np.float64)
	base_t = np.asarray(base_t_s, dtype=np.float64)

	lla_base = np.column_stack((base_lat, base_lon, base_z))
	ecef_base = lla2ecef(lla_base, a=a, e=e)

	dE = np.random.normal(0.0, src_x_kernel_m, size=n_pts)
	dN = np.random.normal(0.0, src_x_kernel_m, size=n_pts)

	phi = np.radians(base_lat)
	lam = np.radians(base_lon)
	sin_phi, cos_phi = np.sin(phi), np.cos(phi)
	sin_lam, cos_lam = np.sin(lam), np.cos(lam)

	e_x, e_y = -sin_lam, cos_lam
	n_x, n_y, n_z = -sin_phi * cos_lam, -sin_phi * sin_lam, cos_phi

	ecef_pert = np.empty_like(ecef_base)
	ecef_pert[:, 0] = ecef_base[:, 0] + dE * e_x + dN * n_x
	ecef_pert[:, 1] = ecef_base[:, 1] + dE * e_y + dN * n_y
	ecef_pert[:, 2] = ecef_base[:, 2] + dN * n_z

	lla_pert = ecef2lla(ecef_pert, a=a, e=e)
	lat_lo, lat_hi = float(min(lat_range)), float(max(lat_range))
	new_lat = reflect_bounds(lla_pert[:, 0], lat_lo, lat_hi)

	dlon = float(dlon_diff(lon_range))
	wrap_global = (dlon >= 360.0 - 1e-9) if is_global_lon is None else bool(is_global_lon)
	if wrap_global:
		new_lon = (lla_pert[:, 1] + 180.0) % 360.0 - 180.0
	else:
		lon0 = float(lon_range[0])
		lon_rel = (lla_pert[:, 1] - lon0) % 360.0
		lon_rel = np.where(lon_rel > 0.5 * (360.0 + dlon), lon_rel - 360.0, lon_rel)
		new_lon = ((lon0 + reflect_bounds(lon_rel, 0.0, dlon)) + 180.0) % 360.0 - 180.0

	d_lo_global, d_hi_global = float(min(depth_range)), float(max(depth_range))
	if depth_floor_fn is not None:
		z_floor = eval_depth_floor_m(np.column_stack((new_lat, new_lon)), depth_floor_fn)
		d_lo_local = np.clip(z_floor, d_lo_global, d_hi_global)
		base_z = np.clip(base_z, d_lo_local, d_hi_global)
	else:
		d_lo_local = d_lo_global

	dz = np.random.normal(0.0, src_depth_kernel_m, size=n_pts)
	new_depth = reflect_bounds(base_z + dz, d_lo_local, d_hi_global)

	dt = np.random.normal(0.0, src_t_kernel, size=n_pts)
	new_t = reflect_bounds(base_t + dt, 0.0, win_dur)

	return new_lat, new_lon, new_depth, new_t



def _sample_uniform_box(
	count,
	lat_range,
	lon_range,
	depth_range,
	win_dur,
	depth_floor_fn=None,
	equal_volume=True,
	a=WGS84_A,
	e=WGS84_E,
):
	"""
	Uniform (lat, lon, depth, t) sampling with antimeridian wrap and optional depth_floor_fn.
	- equal_volume=True: r^3-weighted depth (constant density per km^3; matches grid health CDF).
	- equal_volume=False: uniform depth per meter (equal area per depth slice).
	Uses WGS84 authalic `u_to_geodetic_lat` when e matches WGS84_E; spherical arcsin otherwise.
	"""
	count = int(count)
	if count <= 0:
		return np.empty(0), np.empty(0), np.empty(0), np.empty(0)

	lat_lo, lat_hi = float(min(lat_range)), float(max(lat_range))
	sin_min = np.sin(np.radians(lat_lo))
	sin_max = np.sin(np.radians(lat_hi))
	lon0 = float(lon_range[0])
	dlon = float(dlon_diff(lon_range))
	d_lo, d_hi = float(min(depth_range)), float(max(depth_range))
	a = float(a)
	e = float(e)
	use_wgs84_lat = (e > 0.0) and (abs(e - WGS84_E) < 1e-6)

	def _draw_lat_lon(n):
		if lat_hi <= lat_lo:
			lats = np.full(n, lat_hi, dtype=np.float64)
		else:
			u_lat = np.random.uniform(0.0, 1.0, size=n)
			if use_wgs84_lat:
				lats = u_to_geodetic_lat(u_lat, (lat_lo, lat_hi))
			else:
				lats = np.degrees(np.arcsin(np.clip(sin_min + u_lat * (sin_max - sin_min), -1.0, 1.0)))
		lons = ((lon0 + np.random.uniform(0.0, dlon, size=n)) + 180.0) % 360.0 - 180.0
		return lats, lons

	def _draw_depth(n):
		if d_hi <= d_lo:
			return np.full(n, d_hi, dtype=np.float64)
		if not equal_volume:
			return np.random.uniform(d_lo, d_hi, size=n)
		r_lo = max(a + d_lo, 0.0)
		r_hi = max(a + d_hi, 0.0)
		if r_hi <= r_lo:
			return np.random.uniform(d_lo, d_hi, size=n)
		u_r = np.random.uniform(0.0, 1.0, size=n)
		dr = r_hi - r_lo
		r3_span = dr * (r_hi * r_hi + r_hi * r_lo + r_lo * r_lo)
		r = np.cbrt(r_lo ** 3 + u_r * r3_span)
		return np.clip(r - a, d_lo, d_hi)

	times = np.random.uniform(0.0, win_dur, size=count)

	if depth_floor_fn is None:
		lats, lons = _draw_lat_lon(count)
		deps = _draw_depth(count)
		return lats, lons, deps, times

	if d_hi <= d_lo:
		lats, lons = _draw_lat_lon(count)
		z_floor = eval_depth_floor_m(np.column_stack((lats, lons)), depth_floor_fn)
		if np.any(d_hi < z_floor):
			raise ValueError(
				f"Flat depth_range=[{d_lo}, {d_hi}] lies below depth_floor_fn "
				f"(shallowest floor={float(z_floor.max()):.1f} m)."
			)
		return lats, lons, np.full(count, d_hi, dtype=np.float64), times

	lats_kept, lons_kept, deps_kept = [], [], []
	n_kept, total_tried, total_kept = 0, 0, 0
	for it in range(64):
		need = count - n_kept
		if need <= 0:
			break
		acc_est = (total_kept / float(total_tried)) if total_kept > 0 else max(0.25 * (0.5 ** it), 1e-3)
		batch = int(np.clip(np.ceil(need / max(acc_est, 1e-4) * 1.25), 512, 200_000))

		c_lat, c_lon = _draw_lat_lon(batch)
		c_dep = _draw_depth(batch)
		z_floor = eval_depth_floor_m(np.column_stack((c_lat, c_lon)), depth_floor_fn)

		keep = c_dep >= z_floor
		n_acc = int(np.sum(keep))
		total_tried += batch
		total_kept += n_acc
		if n_acc > 0:
			idx_k = np.flatnonzero(keep)[:need]
			lats_kept.append(c_lat[idx_k])
			lons_kept.append(c_lon[idx_k])
			deps_kept.append(c_dep[idx_k])
			n_kept += len(idx_k)
		elif it >= 4 and total_kept == 0:
			break

	if n_kept < count:
		raise RuntimeError(
			f"depth_floor_fn rejection sampling accepted only {n_kept}/{count} points "
			f"({total_kept}/{total_tried} total) over depth_range=[{d_lo}, {d_hi}]."
		)
	return np.concatenate(lats_kept), np.concatenate(lons_kept), np.concatenate(deps_kept), times


def _default_t_weight(t_arr, win_dur, src_t_kernel, floor=0.10):
	pad = max(1e-6, 1.5 * float(src_t_kernel))
	w = np.clip(np.minimum(t_arr, win_dur - t_arr) / pad, 0.0, 1.0)
	return floor + (1.0 - floor) * (0.5 * (1.0 - np.cos(np.pi * w)))


def _sample_weighted_times(n, win_dur, src_t_kernel, t_weight_fn=None, max_iters=64):
	n = int(n)
	if n <= 0:
		return np.empty(0, dtype=np.float64)
	win_dur = float(win_dur)
	if win_dur <= 0.0:
		return np.zeros(n, dtype=np.float64)

	wfn = t_weight_fn or _default_t_weight
	out = np.empty(n, dtype=np.float64)
	filled = 0
	for _ in range(int(max_iters)):
		if filled >= n:
			break
		need = n - filled
		cand = np.random.uniform(0.0, win_dur, size=max(16, need * 2))
		w = np.asarray(wfn(cand, win_dur, src_t_kernel), dtype=np.float64)
		w = np.where(np.isfinite(w), np.clip(w, 0.0, 1.0), 0.0)
		keep = cand[np.random.rand(len(cand)) < w]
		take = min(len(keep), need)
		if take > 0:
			out[filled : filled + take] = keep[:take]
			filled += take
	if filled < n:
		out[filled:] = np.random.uniform(0.0, win_dur, size=n - filled)
	return out


def sample_random_queries(
	lp_srcs,
	n_src_query,
	n_frac_focused=0.25,
	n_frac_random_focused=0.05,
	src_x_kernel_m=5000.0,
	src_depth_kernel_m=5000.0,
	src_t_kernel=1.0,
	lat_range=(-90.0, 90.0),
	lon_range=(-180.0, 180.0),
	depth_range=(-700000.0, 0.0),
	win_dur=370.0,
	is_global_lon=None,
	depth_floor_fn=None,
	equal_volume=True,
	a=WGS84_A,
	e=WGS84_E,
	# --- Optional balanced 5-bucket controls (bucket_ratios=None keeps legacy behavior) ---
	bucket_ratios=None,
	locs_lla=None,
	sta_mass=None,
	spike_times=None,
	P_win=None,
	ev_pick_counts=None,
	is_real_data=False,
	depth_boost=None,
	src_kernel_warped_m=None,
	use_spherical=None,
	shallow_depth_m=35e3,
	max_per_ev=12,
	t_weight_fn=None,
	# Add to signature:
	lat_range_ext=None,
	lon_range_ext=None,
	ext_bg_frac=0.0,  # fraction of _sample_bg drawn from the exterior ring (e.g. 0.25-0.35)
):
	n_src_query = int(n_src_query)
	if n_src_query <= 0:
		return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)

	a_f, _, e_f, use_sph = _earth_params(a=a, e=e, use_spherical=use_spherical)
	lp_arr = np.asarray(lp_srcs, dtype=np.float64)
	lp_arr = np.empty((0, 4), dtype=np.float64) if lp_arr.size == 0 else lp_arr[:, :4]

	# --- Legacy 3-bucket path (unchanged behavior for existing callers) ---
	if bucket_ratios is None:
		if n_frac_focused < 0.0 or n_frac_random_focused < 0.0 or (n_frac_focused + n_frac_random_focused) > 1.0:
			raise ValueError(
				f"Invalid focused fractions: n_frac_focused={n_frac_focused}, "
				f"n_frac_random_focused={n_frac_random_focused} (must be >= 0 and sum <= 1)."
			)
		if len(lp_arr) == 0 and n_frac_focused > 0.0:
			n_frac_random_focused += n_frac_focused
			n_frac_focused = 0.0

		n_focused_true = int(n_frac_focused * n_src_query)
		n_focused_rand = int(n_frac_random_focused * n_src_query)
		n_bg = n_src_query - n_focused_true - n_focused_rand
		x_parts, t_parts = [], []

		if n_bg > 0:
			bg_lat, bg_lon, bg_dep, bg_t = _sample_uniform_box(
				n_bg, lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			x_parts.append(np.column_stack((bg_lat, bg_lon, bg_dep)))
			t_parts.append(bg_t)

		if n_focused_true > 0 and len(lp_arr) > 0:
			ind_sources = np.random.choice(len(lp_arr), size=n_focused_true)
			new_lat, new_lon, new_depth, new_t = perturb_wgs84(
				base_lat_deg=lp_arr[ind_sources, 0], base_lon_deg=lp_arr[ind_sources, 1],
				base_depth_m=lp_arr[ind_sources, 2], base_t_s=lp_arr[ind_sources, 3],
				src_x_kernel_m=src_x_kernel_m, src_depth_kernel_m=src_depth_kernel_m, src_t_kernel=src_t_kernel,
				lat_range=lat_range, lon_range=lon_range, depth_range=depth_range, win_dur=win_dur,
				is_global_lon=is_global_lon, depth_floor_fn=depth_floor_fn, a=a_f, e=e_f,
			)
			x_parts.append(np.column_stack((new_lat, new_lon, new_depth)))
			t_parts.append(new_t)

		if n_focused_rand > 0:
			rl, rlo, rd, rt = _sample_uniform_box(
				n_focused_rand, lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			nl, nlo, nd, nt = perturb_wgs84(
				base_lat_deg=rl, base_lon_deg=rlo, base_depth_m=rd, base_t_s=rt,
				src_x_kernel_m=src_x_kernel_m, src_depth_kernel_m=src_depth_kernel_m, src_t_kernel=src_t_kernel,
				lat_range=lat_range, lon_range=lon_range, depth_range=depth_range, win_dur=win_dur,
				is_global_lon=is_global_lon, depth_floor_fn=depth_floor_fn, a=a_f, e=e_f,
			)
			x_parts.append(np.column_stack((nl, nlo, nd)))
			t_parts.append(nt)

		x_src_query = np.vstack(x_parts)
		tq_sample = np.concatenate(t_parts)
		perm = np.random.permutation(n_src_query)
		return x_src_query[perm], tq_sample[perm]

	# --- Balanced 5-bucket WGS84 path ---
	sx = max(float(src_x_kernel_m), 1e-3)
	sz = max(float(src_depth_kernel_m), 1e-3)
	st = max(float(src_t_kernel), 1e-3)
	d_boost = float(depth_boost) if depth_boost is not None else float(sx / sz)
	kw = float(src_kernel_warped_m) if src_kernel_warped_m is not None else sx

	lat_lo, lat_hi = float(min(lat_range)), float(max(lat_range))
	dlon_span = float(dlon_diff(lon_range))
	wrap_glob = (dlon_span >= 360.0 - 1e-9) if is_global_lon is None else bool(is_global_lon)
	has_h_edge = (lat_lo > -89.9) or (lat_hi < 89.9) or (not wrap_glob)

	ext_lat = lat_range if lat_range_ext is None else lat_range_ext
	ext_lon = lon_range if lon_range_ext is None else lon_range_ext
	ext_lat_lo, ext_lat_hi = float(min(ext_lat)), float(max(ext_lat))
	ext_lon0 = float(ext_lon[0])
	ext_dlon = float(dlon_diff(ext_lon))
	ext_lon1 = ext_lon0 + ext_dlon
	wrap_glob_ext = ext_dlon >= 360.0 - 1e-9

	s_pad = max(0.0, lat_lo - ext_lat_lo)
	n_pad = max(0.0, ext_lat_hi - lat_hi)

	def _pos_lon_pad(delta):
		p = delta % 360.0
		return 0.0 if (p < 1e-6 or p > 360.0 - 1e-6) else p

	lon1 = float(lon_range[0]) + dlon_span
	w_pad = _pos_lon_pad(float(lon_range[0]) - ext_lon0) if (not wrap_glob_ext and ext_dlon > dlon_span + 1e-6) else 0.0
	e_pad = _pos_lon_pad(ext_lon1 - lon1) if (not wrap_glob_ext and ext_dlon > dlon_span + 1e-6) else 0.0
	has_ext = (
		(s_pad > 1e-6) or (n_pad > 1e-6) or (w_pad > 1e-6) or (e_pad > 1e-6)
		or (wrap_glob_ext and not wrap_glob)
	)

	locs_arr = np.empty((0, 3), dtype=np.float64) if locs_lla is None else np.asarray(locs_lla, dtype=np.float64)
	n_sta = len(locs_arr)
	if sta_mass is not None and len(sta_mass) == n_sta and n_sta > 0:
		sp = np.asarray(sta_mass, dtype=np.float64) ** 0.75
		sta_p = sp / sp.sum()
	elif n_sta > 0:
		sta_p = np.full(n_sta, 1.0 / n_sta, dtype=np.float64)
	else:
		sta_p = np.empty(0, dtype=np.float64)

	# All events (including guard band) for hard-neg rejection; interior events only for positive anchors
	ev_all_w4 = _to_warped_4d_norm(lp_arr, kw, st, d_boost, use_spherical=use_sph)
	if len(lp_arr) > 0:
		in_int = (
			(lp_arr[:, 3] >= 0.0)
			& (lp_arr[:, 3] <= win_dur)
			& (_signed_box_margin_m(lp_arr[:, 0], lp_arr[:, 1], lat_range, lon_range, a=a_f, e=e_f, use_spherical=use_sph) >= 0.0)
		)
		ev_int = lp_arr[in_int]
		ev_int_w4 = ev_all_w4[in_int]
		ev_int_ecef = lla2ecef(ev_int[:, :3], a=a_f, e=e_f) if len(ev_int) > 0 else np.empty((0, 3), dtype=np.float64)
		ev_pc = np.asarray(ev_pick_counts)[in_int] if (ev_pick_counts is not None and len(ev_pick_counts) == len(lp_arr)) else None
	else:
		ev_int = np.empty((0, 4), dtype=np.float64)
		ev_int_w4 = np.empty((0, 4), dtype=np.float64)
		ev_int_ecef = np.empty((0, 3), dtype=np.float64)
		ev_pc = None

	n_ev = len(ev_int)
	ev_w = np.ones(n_ev, dtype=np.float64)
	if n_ev > 0:
		ev_w[(-ev_int[:, 2]) <= shallow_depth_m] *= 1.5
		if ev_pc is not None and len(ev_pc) == n_ev:
			med_pc = max(1.0, float(np.median(ev_pc)))
			ev_w[ev_pc <= med_pc] *= 1.25

	def _d4_min_to_all(cand_lla, cand_t):
		if len(cand_lla) == 0 or len(ev_all_w4) == 0:
			return np.full(len(cand_lla), np.inf, dtype=np.float64)
		cw4 = _to_warped_4d_norm(np.column_stack((cand_lla, cand_t)), kw, st, d_boost, use_spherical=use_sph)
		dmin = np.full(len(cw4), np.inf, dtype=np.float64)
		chunk = max(1, 200_000 // max(len(ev_all_w4), 1))
		for c0 in range(0, len(cw4), chunk):
			c1 = min(c0 + chunk, len(cw4))
			d2 = ((cw4[c0:c1, None, :] - ev_all_w4[None, :, :]) ** 2).sum(axis=2)
			dmin[c0:c1] = np.sqrt(d2.min(axis=1))
		return dmin

	# Nearby doublet pairs in exact warped 4D units (1.5 <= d4 <= 5.0)
	pair_a, pair_b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
	if n_ev >= 2:
		pa_l, pb_l = [], []
		chunk = max(1, 250_000 // max(n_ev, 1))
		for i0 in range(0, n_ev, chunk):
			i1 = min(i0 + chunk, n_ev)
			d4 = np.sqrt(((ev_int_w4[i0:i1, None, :] - ev_int_w4[None, :, :]) ** 2).sum(axis=2))
			ri, rj = np.where((d4 >= 1.5) & (d4 <= 5.0))
			ri_g = ri + i0
			ok = ri_g < rj
			if np.any(ok):
				pa_l.append(ri_g[ok])
				pb_l.append(rj[ok])
		if pa_l:
			pair_a, pair_b = np.concatenate(pa_l), np.concatenate(pb_l)

	# Burst times for hard negatives (never leak ground-truth -1 mask on real data)
	burst_times = np.empty(0, dtype=np.float64)
	P_hint = np.empty((0, 5), dtype=np.float64)
	if P_win is not None and len(P_win) > 0:
		P_arr = np.asarray(P_win, dtype=np.float64)
		P_hint = P_arr[(P_arr[:, 0] >= 0.0) & (P_arr[:, 0] <= win_dur)]
		if not is_real_data:
			P_hint = P_hint[P_hint[:, 2] < 0]
		if len(P_hint) > 0:
			P_hint = P_hint[np.argsort(P_hint[:, 0])]
		if len(P_hint) >= 3:
			nb = max(8, min(512, int(round(win_dur / max(2.0 * st, 1e-2)))))
			hist, edges = np.histogram(P_hint[:, 0], bins=nb, range=(0.0, win_dur))
			hot = np.where(hist >= max(3, np.percentile(hist, 85)))[0]
			if len(hot) > 0:
				bin_idx = np.clip(np.searchsorted(edges, P_hint[:, 0], side="right") - 1, 0, nb - 1)
				burst_times = P_hint[np.isin(bin_idx, hot), 0]
		

	if spike_times is not None and len(spike_times) > 0:
		sp_in = np.asarray(spike_times, dtype=np.float64)
		sp_in = sp_in[(sp_in >= 0.0) & (sp_in <= win_dur)]
		if len(sp_in) > 0:
			burst_times = np.concatenate([burst_times, sp_in]) if len(burst_times) > 0 else sp_in

	def _pick_ev_idx(n):
		if n <= 0 or n_ev == 0:
			return np.empty(0, dtype=np.int64)
		order = np.argsort(-ev_w * np.random.uniform(0.6, 1.4, size=n_ev))
		out, cap = [], max(1, int(max_per_ev))
		for _ in range(cap):
			for ei in order:
				if len(out) >= n:
					break
				out.append(ei)
			if len(out) >= n:
				break
		if len(out) < n:
			out.extend(np.random.choice(n_ev, size=n - len(out), replace=True, p=ev_w / ev_w.sum()).tolist())
		return np.asarray(out, dtype=np.int64)

	def _sample_shell(n, r_lo_k, r_hi_k):
		ei = _pick_ev_idx(n)
		if len(ei) == 0:
			return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
		u4 = np.random.randn(len(ei), 4)
		u4 /= np.maximum(np.linalg.norm(u4, axis=1, keepdims=True), 1e-8)
		r_k = np.random.uniform(r_lo_k, r_hi_k, size=len(ei))
		lla = _enu_offset_and_bound(
			ev_int[ei, :3],
			dE_m=u4[:, 0] * r_k * sx, dN_m=u4[:, 1] * r_k * sx, dU_m=u4[:, 2] * r_k * sz,
			lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
			is_global_lon=wrap_glob, depth_floor_fn=depth_floor_fn, a=a_f, e=e_f, use_spherical=use_sph,
		)
		t = reflect_bounds(ev_int[ei, 3] + u4[:, 3] * r_k * st, 0.0, win_dur)
		return lla, t

	def _sample_gaps(n):
		if n <= 0 or len(pair_a) == 0:
			return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
		sel = np.random.choice(len(pair_a), size=n, replace=(n > len(pair_a)))
		ia, ib = pair_a[sel], pair_b[sel]
		alpha = np.random.uniform(0.25, 0.75, size=n)
		mid_ecef = (1.0 - alpha[:, None]) * ev_int_ecef[ia] + alpha[:, None] * ev_int_ecef[ib]
		mid_lla = ecef2lla(mid_ecef, a=a_f, e=e_f)
		mid_lla[:, 2] = (1.0 - alpha) * ev_int[ia, 2] + alpha * ev_int[ib, 2]
		mid_t = (1.0 - alpha) * ev_int[ia, 3] + alpha * ev_int[ib, 3]

		u4 = np.random.randn(n, 4)
		u4 /= np.maximum(np.linalg.norm(u4, axis=1, keepdims=True), 1e-8)
		jit_k = np.random.uniform(0.0, 0.6, size=n)
		lla = _enu_offset_and_bound(
			mid_lla,
			dE_m=u4[:, 0] * jit_k * sx, dN_m=u4[:, 1] * jit_k * sx, dU_m=u4[:, 2] * jit_k * sz,
			lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
			is_global_lon=wrap_glob, depth_floor_fn=depth_floor_fn, a=a_f, e=e_f, use_spherical=use_sph,
		)
		t = reflect_bounds(mid_t + u4[:, 3] * jit_k * st, 0.0, win_dur)
		return lla, t

	def _sample_ext_ring(n):
		if n <= 0 or not has_ext:
			return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
		ol, ot, need = [], [], n
		for _ in range(8):
			if need <= 0:
				break
			m = max(64, need * 8)
			el, elo, ed, _ = _sample_uniform_box(
				m, lat_range=ext_lat, lon_range=ext_lon, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			outside = _signed_box_margin_m(
				el, elo, lat_range, lon_range, a=a_f, e=e_f, use_spherical=use_sph
			) < 0.0
			if np.any(outside):
				take = min(need, int(outside.sum()))
				ol.append(np.column_stack((el[outside][:take], elo[outside][:take], ed[outside][:take])))
				ot.append(_sample_weighted_times(take, win_dur, st, t_weight_fn=t_weight_fn))
				need -= take
		lla_ext = np.vstack(ol) if ol else np.empty((0, 3), dtype=np.float64)
		t_ext = np.concatenate(ot) if ot else np.empty(0, dtype=np.float64)
		if len(lla_ext) < n:
			bl, blo, bd, _ = _sample_uniform_box(
				n - len(lla_ext), lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			bt = _sample_weighted_times(n - len(lla_ext), win_dur, st, t_weight_fn=t_weight_fn)
			fb = np.column_stack((bl, blo, bd))
			lla_ext = np.vstack([lla_ext, fb]) if len(lla_ext) > 0 else fb
			t_ext = np.concatenate([t_ext, bt]) if len(t_ext) > 0 else bt
		return lla_ext[:n], t_ext[:n]

	def _sample_bg(n):
		if n <= 0:
			return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
		n_ext = int(round(n * np.clip(ext_bg_frac, 0.0, 1.0))) if has_ext else 0
		n_in = n - n_ext
		parts_bl, parts_bt = [], []
		if n_in > 0:
			bl, blo, bd, _ = _sample_uniform_box(
				n_in, lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			parts_bl.append(np.column_stack((bl, blo, bd)))
			parts_bt.append(_sample_weighted_times(n_in, win_dur, st, t_weight_fn=t_weight_fn))
		if n_ext > 0:
			el, et = _sample_ext_ring(n_ext)
			parts_bl.append(el)
			parts_bt.append(et)
		return np.vstack(parts_bl), np.concatenate(parts_bt)

	def _sample_hard_neg(n):
		if n <= 0:
			return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
		w_sta = 0.40 if n_sta > 0 else 0.0
		w_bst = 0.35 if (len(burst_times) > 0 and n_sta > 0) else 0.0
		w_edg = 0.25 if has_h_edge else 0.0
		if (w_sta + w_bst + w_edg) <= 0.0:
			return _sample_bg(n)

		wt = np.array([w_sta, w_bst, w_edg], dtype=np.float64)
		wt /= wt.sum()
		n_sta_neg, n_bst_neg = int(round(n * wt[0])), int(round(n * wt[1]))
		n_edg_neg = max(0, n - n_sta_neg - n_bst_neg)
		lla_parts, t_parts = [], []

		def _take_far(c_lla, c_t, need, out_l, out_t):
			ok = _d4_min_to_all(c_lla, c_t) >= 3.0
			c_lla, c_t = c_lla[ok], c_t[ok]
			take = min(need, len(c_lla))
			if take > 0:
				out_l.append(c_lla[:take])
				out_t.append(c_t[:take])
			return need - take

		# (a) Station-adjacent empty space
		ol, ot, need = [], [], n_sta_neg
		for _ in range(3):
			if need <= 0:
				break
			m = max(16, need * 2)
			anch = np.random.choice(n_sta, size=m, replace=True, p=sta_p)
			u = np.random.randn(m, 3)
			u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
			r_k = np.random.uniform(0.1, 2.5, size=m)
			c_lla = _enu_offset_and_bound(
				locs_arr[anch], u[:, 0] * r_k * sx, u[:, 1] * r_k * sx, u[:, 2] * r_k * sz,
				lat_range, lon_range, depth_range, is_global_lon=wrap_glob,
				depth_floor_fn=depth_floor_fn, a=a_f, e=e_f, use_spherical=use_sph,
			)
			need = _take_far(c_lla, _sample_weighted_times(m, win_dur, st, t_weight_fn=t_weight_fn), need, ol, ot)
		if ol:
			lla_parts.append(np.vstack(ol))
			t_parts.append(np.concatenate(ot))

		# (b) Spikes / dense unassociated-pick bursts
		ol, ot, need = [], [], n_bst_neg
		p_times_sorted = P_hint[:, 0] if len(P_hint) > 0 else None
		# win_half = max(2.0 * st, 3.0)
		# win_half = 2.0 * st
		win_half = 2.0 * st
		for _ in range(3):
			if need <= 0:
				break
			m = max(16, need * 2)
			tb = reflect_bounds(
				np.random.choice(burst_times, size=m, replace=True) + np.random.randn(m) * (0.5 * st), 0.0, win_dur
			)
			anch = np.random.choice(n_sta, size=m, replace=True, p=sta_p)
			if p_times_sorted is not None:
				lo_i = np.searchsorted(p_times_sorted, tb - win_half, side="left")
				hi_i = np.searchsorted(p_times_sorted, tb + win_half, side="right")
				for j in range(m):
					if hi_i[j] > lo_i[j]:
						st_j = int(P_hint[np.random.randint(lo_i[j], hi_i[j]), 1])
						if 0 <= st_j < n_sta:
							anch[j] = st_j
			u = np.random.randn(m, 3)
			u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
			r_k = np.random.uniform(0.0, 2.0, size=m)
			c_lla = _enu_offset_and_bound(
				locs_arr[anch], u[:, 0] * r_k * sx, u[:, 1] * r_k * sx, u[:, 2] * r_k * sz,
				lat_range, lon_range, depth_range, is_global_lon=wrap_glob,
				depth_floor_fn=depth_floor_fn, a=a_f, e=e_f, use_spherical=use_sph,
			)
			need = _take_far(c_lla, tb, need, ol, ot)
		if ol:
			lla_parts.append(np.vstack(ol))
			t_parts.append(np.concatenate(ot))

		# (c) Edge strip: interior (0.5-3.0 kernels in) + exterior halo when padded
		open_edges = (["S"] if lat_lo > -89.9 else []) + (["N"] if lat_hi < 89.9 else []) + ([] if wrap_glob else ["W", "E"])
		ext_edges = (
			(["S"] if s_pad > 1e-6 else [])
			+ (["N"] if n_pad > 1e-6 else [])
			+ (["W"] if w_pad > 1e-6 else [])
			+ (["E"] if e_pad > 1e-6 else [])
		)
		lon0 = float(lon_range[0])
		ol, ot = [], []

		if ext_edges and n_edg_neg > 0:
			need_ext = n_edg_neg // 2
			need_in = n_edg_neg - need_ext
		else:
			need_ext = 0
			need_in = n_edg_neg

		for _ in range(3):
			if need_in <= 0 or not open_edges:
				break
			m = max(16, need_in * 2)
			bl, blo, bd, _ = _sample_uniform_box(
				m, lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			M, N = _wgs84_radii(bl, a_f, e_f)
			inset_m = np.random.uniform(0.5, 3.0, size=m) * sx
			dlat = np.rad2deg(inset_m / M)
			dlon = np.rad2deg(inset_m / (N * np.maximum(np.cos(np.deg2rad(bl)), 1e-3)))
			pick_e = np.random.choice(open_edges, size=m)
			for ec in open_edges:
				mk = pick_e == ec
				if not np.any(mk):
					continue
				if ec == "S":
					bl[mk] = reflect_bounds(lat_lo + dlat[mk], lat_lo, lat_hi)
				elif ec == "N":
					bl[mk] = reflect_bounds(lat_hi - dlat[mk], lat_lo, lat_hi)
				elif ec == "W":
					blo[mk] = _wrap_or_reflect_lon(lon0 + dlon[mk], lon_range, is_global_lon=False)
				elif ec == "E":
					blo[mk] = _wrap_or_reflect_lon(lon0 + dlon_span - dlon[mk], lon_range, is_global_lon=False)
			if depth_floor_fn is not None:
				z_fl = eval_depth_floor_m(np.column_stack((bl, blo)), depth_floor_fn)
				bd = np.clip(bd, np.clip(z_fl, float(min(depth_range)), float(max(depth_range))), float(max(depth_range)))
			c_lla = np.column_stack((bl, blo, bd))
			need_in = _take_far(c_lla, _sample_weighted_times(m, win_dur, st, t_weight_fn=t_weight_fn), need_in, ol, ot)

		for _ in range(3):
			if need_ext <= 0 or not ext_edges:
				break
			m = max(16, need_ext * 2)
			bl, blo, bd, _ = _sample_uniform_box(
				m, lat_range=lat_range, lon_range=lon_range, depth_range=depth_range,
				win_dur=win_dur, depth_floor_fn=depth_floor_fn, equal_volume=equal_volume, a=a_f, e=e_f,
			)
			M, N = _wgs84_radii(bl, a_f, e_f)
			outset_m = np.random.uniform(0.5, 3.0, size=m) * sx
			dlat = np.rad2deg(outset_m / M)
			dlon = np.rad2deg(outset_m / (N * np.maximum(np.cos(np.deg2rad(bl)), 1e-3)))
			pick_e = np.random.choice(ext_edges, size=m)
			for ec in ext_edges:
				mk = pick_e == ec
				if not np.any(mk):
					continue
				if ec == "S":
					d_s = np.where(dlat[mk] <= s_pad, dlat[mk], np.random.uniform(1e-6, s_pad, size=mk.sum()))
					bl[mk] = lat_lo - d_s
				elif ec == "N":
					d_n = np.where(dlat[mk] <= n_pad, dlat[mk], np.random.uniform(1e-6, n_pad, size=mk.sum()))
					bl[mk] = lat_hi + d_n
				elif ec == "W":
					d_w = np.where(dlon[mk] <= w_pad, dlon[mk], np.random.uniform(1e-6, w_pad, size=mk.sum()))
					blo[mk] = _wrap_or_reflect_lon(lon0 - d_w, ext_lon, is_global_lon=False)
				elif ec == "E":
					d_e = np.where(dlon[mk] <= e_pad, dlon[mk], np.random.uniform(1e-6, e_pad, size=mk.sum()))
					blo[mk] = _wrap_or_reflect_lon(lon1 + d_e, ext_lon, is_global_lon=False)
			if depth_floor_fn is not None:
				z_fl = eval_depth_floor_m(np.column_stack((bl, blo)), depth_floor_fn)
				bd = np.clip(bd, np.clip(z_fl, float(min(depth_range)), float(max(depth_range))), float(max(depth_range)))
			c_lla = np.column_stack((bl, blo, bd))
			need_ext = _take_far(c_lla, _sample_weighted_times(m, win_dur, st, t_weight_fn=t_weight_fn), need_ext, ol, ot)

		if ol:
			lla_parts.append(np.vstack(ol))
			t_parts.append(np.concatenate(ot))


		lla_all = np.vstack(lla_parts) if lla_parts else np.empty((0, 3), dtype=np.float64)
		t_all = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.float64)
		if len(lla_all) < n:
			b_l, b_t = _sample_bg(n - len(lla_all))
			lla_all = np.vstack([lla_all, b_l]) if len(lla_all) > 0 else b_l
			t_all = np.concatenate([t_all, b_t]) if len(t_all) > 0 else b_t
		return lla_all[:n], t_all[:n]

	if n_ev == 0:
		n_hn = int(round(n_src_query * 0.45))
		hl, ht = _sample_hard_neg(n_hn)
		bl, bt = _sample_bg(n_src_query - n_hn)
		parts_l = [p for p in (hl, bl) if len(p) > 0]
		parts_t = [p for p in (ht, bt) if len(p) > 0]
	else:
		r = dict(bucket_ratios)
		if len(pair_a) == 0:
			g = r.get("gap", 0.0)
			r["gap"] = 0.0
			r["tight"] = r.get("tight", 0.0) + 0.6 * g
			r["shoulder"] = r.get("shoulder", 0.0) + 0.4 * g
		sr = max(1e-8, sum(r.values()))
		n_tight = int(round(n_src_query * r.get("tight", 0.0) / sr))
		n_shldr = int(round(n_src_query * r.get("shoulder", 0.0) / sr))
		n_gap = int(round(n_src_query * r.get("gap", 0.0) / sr))
		n_hn = int(round(n_src_query * r.get("hard_neg", 0.0) / sr))
		n_bg = max(0, n_src_query - n_tight - n_shldr - n_gap - n_hn)

		parts_l, parts_t = [], []
		for lla_p, t_p in (
			_sample_shell(n_tight, 0.0, 1.5),
			_sample_shell(n_shldr, 1.5, 4.0),
			_sample_gaps(n_gap),
			_sample_hard_neg(n_hn),
			_sample_bg(n_bg),
		):
			if len(lla_p) > 0:
				parts_l.append(lla_p)
				parts_t.append(t_p)

	x_out = np.vstack(parts_l)
	t_out = np.concatenate(parts_t)
	if len(x_out) < n_src_query:
		b_l, b_t = _sample_bg(n_src_query - len(x_out))
		x_out = np.vstack([x_out, b_l])
		t_out = np.concatenate([t_out, b_t])
	elif len(x_out) > n_src_query:
		sel = np.random.choice(len(x_out), size=n_src_query, replace=False)
		x_out, t_out = x_out[sel], t_out[sel]

	perm = np.random.permutation(len(x_out))
	return x_out[perm], t_out[perm]



def sample_random_queries_backup(
	lp_srcs,
	n_src_query,
	n_frac_focused=0.25,
	n_frac_random_focused=0.05,
	src_x_kernel_m=5000.0,
	src_depth_kernel_m=5000.0,
	src_t_kernel=1.0,
	lat_range=(-90.0, 90.0),
	lon_range=(-180.0, 180.0),
	depth_range=(-700000.0, 0.0),
	win_dur=370.0,
	is_global_lon=None,
	depth_floor_fn=None,
	equal_volume=True,
	a=WGS84_A,
	e=WGS84_E,
):
	"""Uniform equal-volume (or equal-area) Earth + [0, win_dur] sampling with focused perturbations."""
	n_src_query = int(n_src_query)
	if n_src_query <= 0:
		return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)
	if n_frac_focused < 0.0 or n_frac_random_focused < 0.0 or (n_frac_focused + n_frac_random_focused) > 1.0:
		raise ValueError(
			f"Invalid focused fractions: n_frac_focused={n_frac_focused}, "
			f"n_frac_random_focused={n_frac_random_focused} (must be >= 0 and sum <= 1)."
		)

	if len(lp_srcs) == 0 and n_frac_focused > 0.0:
		n_frac_random_focused += n_frac_focused
		n_frac_focused = 0.0

	n_focused_true = int(n_frac_focused * n_src_query)
	n_focused_rand = int(n_frac_random_focused * n_src_query)
	n_bg = n_src_query - n_focused_true - n_focused_rand

	x_parts, t_parts = [], []

	if n_bg > 0:
		bg_lat, bg_lon, bg_dep, bg_t = _sample_uniform_box(
			n_bg,
			lat_range=lat_range,
			lon_range=lon_range,
			depth_range=depth_range,
			win_dur=win_dur,
			depth_floor_fn=depth_floor_fn,
			equal_volume=equal_volume,
			a=a,
			e=e,
		)
		x_parts.append(np.column_stack((bg_lat, bg_lon, bg_dep)))
		t_parts.append(bg_t)

	if n_focused_true > 0 and len(lp_srcs) > 0:
		ind_sources = np.random.choice(len(lp_srcs), size=n_focused_true)
		new_lat, new_lon, new_depth, new_t = perturb_wgs84(
			base_lat_deg=lp_srcs[ind_sources, 0],
			base_lon_deg=lp_srcs[ind_sources, 1],
			base_depth_m=lp_srcs[ind_sources, 2],
			base_t_s=lp_srcs[ind_sources, 3],
			src_x_kernel_m=src_x_kernel_m,
			src_depth_kernel_m=src_depth_kernel_m,
			src_t_kernel=src_t_kernel,
			lat_range=lat_range,
			lon_range=lon_range,
			depth_range=depth_range,
			win_dur=win_dur,
			is_global_lon=is_global_lon,
			depth_floor_fn=depth_floor_fn,
			a=a,
			e=e,
		)
		x_parts.append(np.column_stack((new_lat, new_lon, new_depth)))
		t_parts.append(new_t)

	if n_focused_rand > 0:
		rand_lat, rand_lon, rand_dep, rand_t = _sample_uniform_box(
			n_focused_rand,
			lat_range=lat_range,
			lon_range=lon_range,
			depth_range=depth_range,
			win_dur=win_dur,
			depth_floor_fn=depth_floor_fn,
			equal_volume=equal_volume,
			a=a,
			e=e,
		)
		new_lat_r, new_lon_r, new_depth_r, new_t_r = perturb_wgs84(
			base_lat_deg=rand_lat,
			base_lon_deg=rand_lon,
			base_depth_m=rand_dep,
			base_t_s=rand_t,
			src_x_kernel_m=src_x_kernel_m,
			src_depth_kernel_m=src_depth_kernel_m,
			src_t_kernel=src_t_kernel,
			lat_range=lat_range,
			lon_range=lon_range,
			depth_range=depth_range,
			win_dur=win_dur,
			is_global_lon=is_global_lon,
			depth_floor_fn=depth_floor_fn,
			a=a,
			e=e,
		)
		x_parts.append(np.column_stack((new_lat_r, new_lon_r, new_depth_r)))
		t_parts.append(new_t_r)

	x_src_query = np.vstack(x_parts)
	tq_sample = np.concatenate(t_parts)
	perm = np.random.permutation(n_src_query)
	return x_src_query[perm], tq_sample[perm]




def sample_dense_queries(
	x_query,
	x_query_t,
	prob,
	lat_range=(-90.0, 90.0),
	lon_range=(-180.0, 180.0),
	depth_range=(-700000.0, 0.0),
	src_x_kernel_m=5000.0,
	src_depth_kernel_m=5000.0,
	src_t_kernel=1.0,
	win_dur=370.0,
	n_frac_focused_queries=0.2,
	replace=False,
	randomize=False,
	baseline=0.2,
	is_global_lon=None,
	depth_floor_fn=None,
	equal_volume=True,
	a=WGS84_A,
	e=WGS84_E,
):
	"""Hard-negative error feedback sampler using WGS84 perturbations (with optional depth_floor_fn) in [0, win_dur]."""
	x_query_sample = np.copy(x_query)
	x_query_sample_t = np.copy(x_query_t)
	n_spc_query = len(x_query)
	ind_overwrite = np.empty(0, dtype=int)

	if not (0.0 <= float(n_frac_focused_queries) <= 1.0):
		raise ValueError(f"n_frac_focused_queries must be in [0, 1], got {n_frac_focused_queries}")
	if baseline is not None and not (0.0 <= float(baseline) <= 0.5):
		raise ValueError(f"baseline must be in [0, 0.5] or None, got {baseline}")

	dlon = float(dlon_diff(lon_range))
	if is_global_lon is None:
		is_global_lon = dlon >= 360.0 - 1e-9

	prob_arr = np.asarray(prob, dtype=np.float64)
	# if prob_arr.shape[0] != n_spc_query:
	if prob_arr.ndim != 1 or prob_arr.shape[0] != n_spc_query:
		raise ValueError(f"prob length ({prob_arr.shape[0]}) must match x_query length ({n_spc_query}).")

	valid_mask = np.isfinite(prob_arr) & (prob_arr > 0.0)
	has_valid_prob = bool(np.any(valid_mask))
	if has_valid_prob:
		prob1 = np.zeros(n_spc_query, dtype=np.float64)
		prob1[valid_mask] = prob_arr[valid_mask]
		if baseline is not None and float(baseline) > 0.0:
			q_low = np.quantile(prob_arr[valid_mask], float(baseline))
			q_high = np.quantile(prob_arr[valid_mask], 1.0 - float(baseline))
			prob1[(prob_arr <= q_low) & valid_mask] = q_low
			prob1[(prob_arr >= q_high) & valid_mask] = q_high
		prob_norm = prob1 / prob1.sum()
	else:
		prob_norm = np.zeros(n_spc_query, dtype=np.float64)

	n_focused = int(float(n_frac_focused_queries) * n_spc_query)

	if (n_spc_query > 0) and (n_focused > 0) and has_valid_prob:
		ind_overwrite = np.sort(np.random.choice(n_spc_query, size=n_focused, replace=False))
		ind_source_focused = np.random.choice(n_spc_query, p=prob_norm, size=n_focused, replace=True)

		new_lat, new_lon, new_depth, new_t = perturb_wgs84(
			base_lat_deg=x_query[ind_source_focused, 0],
			base_lon_deg=x_query[ind_source_focused, 1],
			base_depth_m=x_query[ind_source_focused, 2],
			base_t_s=x_query_t[ind_source_focused],
			src_x_kernel_m=src_x_kernel_m,
			src_depth_kernel_m=src_depth_kernel_m,
			src_t_kernel=src_t_kernel,
			lat_range=lat_range,
			lon_range=lon_range,
			depth_range=depth_range,
			win_dur=win_dur,
			is_global_lon=is_global_lon,
			depth_floor_fn=depth_floor_fn,
			a=a,
			e=e,
		)

		x_query_sample[ind_overwrite] = np.column_stack((new_lat, new_lon, new_depth))
		x_query_sample_t[ind_overwrite] = new_t

		if randomize:
			keep_mask = np.ones(n_spc_query, dtype=bool)
			keep_mask[ind_overwrite] = False
			ind_fixed = np.flatnonzero(keep_mask)
			if len(ind_fixed) > 0:
				rand_lats, rand_lons, rand_depths, rand_times = _sample_uniform_box(
					len(ind_fixed),
					lat_range=lat_range,
					lon_range=lon_range,
					depth_range=depth_range,
					win_dur=win_dur,
					depth_floor_fn=depth_floor_fn,
					equal_volume=equal_volume, 
					a=a, e=e
				)
				x_query_sample[ind_fixed] = np.column_stack((rand_lats, rand_lons, rand_depths))
				x_query_sample_t[ind_fixed] = rand_times

	if replace:
		return x_query_sample, x_query_sample_t
	return x_query_sample[ind_overwrite], x_query_sample_t[ind_overwrite]


def compute_source_labels_warped(
	x_query_warped: np.ndarray,
	x_query_t: np.ndarray,
	src_warped: np.ndarray,
	src_t: np.ndarray,
	src_kernel_warped_m: float,
	src_t_kernel_s: float,
	chunk_size: int = 4096,
) -> np.ndarray:
	"""
	Computes isotropic 4D Gaussian source targets in the model's warped 3D space
	(where depth is already scaled by `depth_boost` and horizontal coords follow curved Earth).
	"""
	src_kernel_warped_m = float(src_kernel_warped_m)
	src_t_kernel_s = float(src_t_kernel_s)
	if src_kernel_warped_m <= 0.0 or src_t_kernel_s <= 0.0:
		raise ValueError(
			f"Kernel widths must be > 0, got spatial={src_kernel_warped_m}, time={src_t_kernel_s}"
		)

	n_q = len(x_query_warped)
	if len(src_warped) == 0 or n_q == 0:
		return np.zeros((n_q, 1), dtype=np.float32)

	q_sp = np.asarray(x_query_warped, dtype=np.float64)
	s_sp = np.asarray(src_warped, dtype=np.float64)
	q_t = np.asarray(x_query_t, dtype=np.float64).reshape(-1)
	s_t = np.asarray(src_t, dtype=np.float64).reshape(-1)
	if q_t.shape[0] != n_q or s_t.shape[0] != len(s_sp):
		raise ValueError("Time vector lengths must match spatial array lengths.")

	inv_sp2 = 1.0 / (src_kernel_warped_m * src_kernel_warped_m)
	inv_t2 = 1.0 / (src_t_kernel_s * src_t_kernel_s)

	# Keep peak intermediate buffer <= ~16M float64 pairs regardless of len(src_warped)
	step = max(1, min(int(chunk_size), max(1, 16_000_000 // max(len(s_sp), 1))))
	lbls = np.empty((n_q, 1), dtype=np.float32)
	for i0 in range(0, n_q, step):
		i1 = min(i0 + step, n_q)
		d_sp_sq = ((q_sp[i0:i1, None, :] - s_sp[None, :, :]) ** 2).sum(axis=2) * inv_sp2
		d_t_sq = ((q_t[i0:i1, None] - s_t[None, :]) ** 2) * inv_t2
		lbls[i0:i1, 0] = np.exp(-0.5 * (d_sp_sq + d_t_sq)).max(axis=1)
	return lbls





#################################
####### Travel Time Noise #######
#################################

def generate_travel_time_noise(
	t_r,
	phase_input="P",
	event_idx=None,
	station_idx=None,
	distribution="laplace",
	sigma_pick=0.18,
	gamma_path=0.22,
	tau_crust=45.0,            # Crustal scatter saturation timescale (s) -> works local to global
	sigma_sta_static=0.35,
	scale_extra=1.0,
	s_wave_multiplier=2.1,
	outlier_prob=0.0,
	outlier_scale_sec=4.0,
	excess_threshold_sigma=2.5,
	src_t_kernel=None,          # <-- new: optional domain temporal kernel (s)
	kernel_cap_p=1.5,           # <-- new
	kernel_cap_s=2.0,           # <-- new
	apply_systemic_bias=True,
	total_bias=0.04,
	tau_sys=75.0,              # Systemic velocity bias saturation timescale (s)
	frac_bias_s_ratio=0.4,
	origin_shift_std=0.0,
	return_sigma=False,
):
	# t_r = np.maximum(np.asarray(t_r, dtype=np.float64), 0.0)

	t_raw = np.asarray(t_r, dtype=np.float64)
	finite_mask = np.isfinite(t_raw)
	t_r = np.where(finite_mask, np.maximum(t_raw, 0.0), 0.0)

	if isinstance(phase_input, str):
		is_s = phase_input.upper() == "S"
		s_mask = np.full_like(t_r, 1.0 if is_s else 0.0)
		multiplier = np.full_like(t_r, s_wave_multiplier if is_s else 1.0)
	else:
		s_mask = np.asarray(phase_input)
		multiplier = np.where(s_mask == 1, s_wave_multiplier, 1.0)

	# Effective travel times that behave linearly at regional scale and saturate in lower mantle
	t_eff_path = t_r / (1.0 + t_r / tau_crust) if (tau_crust is not None and tau_crust > 0.0) else t_r
	t_eff_sys = t_r / (1.0 + t_r / tau_sys) if (tau_sys is not None and tau_sys > 0.0) else t_r

	# 1. Uncorrelated per-ray dispersion
	sigma_sec = (sigma_pick + gamma_path * np.sqrt(t_eff_path)) * multiplier * scale_extra

	if distribution.lower() == "laplace":
		uncorrelated_noise = np.random.laplace(loc=0.0, scale=sigma_sec / np.sqrt(2.0))
	elif distribution.lower() in ["gaussian", "normal"]:
		uncorrelated_noise = np.random.normal(loc=0.0, scale=sigma_sec)
	else:
		raise ValueError(f"Unsupported distribution: {distribution}")

	# 2. Occasional gross phase/branch outliers
	if outlier_prob > 0.0:
		gross_mask = np.random.rand(len(t_r)) < outlier_prob
		if np.any(gross_mask):
			uncorrelated_noise[gross_mask] += np.random.laplace(
				loc=0.0, scale=outlier_scale_sec * multiplier[gross_mask]
			)

	# 3. Station-grouped static site delays (coherent across events at the same station)
	sta_bias = 0.0
	if station_idx is not None and sigma_sta_static > 0.0:
		_, inv_sta = np.unique(station_idx, return_inverse=True)
		n_sta = inv_sta.max() + 1
		sta_p_delays = np.random.normal(0.0, sigma_sta_static, size=n_sta)
		sta_s_delays = 1.8 * sta_p_delays + np.random.normal(0.0, 0.5 * sigma_sta_static, size=n_sta)
		sta_bias = np.where(s_mask == 1, sta_s_delays[inv_sta], sta_p_delays[inv_sta]) * scale_extra

	# 4. Event-grouped systemic velocity model bias (using saturated t_eff_sys)
	systemic_bias = 0.0
	if apply_systemic_bias:
		std_scale = total_bias / 2.0
		if event_idx is None:
			p_scale = np.random.normal(0.0, std_scale)
			s_ratio = np.random.normal(0.0, std_scale) * frac_bias_s_ratio
			shift = np.random.normal(0.0, origin_shift_std)
			scale_factor = np.where(s_mask == 1, p_scale + s_ratio, p_scale)
			systemic_bias = (t_eff_sys * scale_factor) + shift
		else:
			_, pick_event_indices = np.unique(event_idx, return_inverse=True)
			n_events = pick_event_indices.max() + 1
			p_scales = np.random.normal(0.0, std_scale, size=n_events)
			s_ratios = np.random.normal(0.0, std_scale, size=n_events) * frac_bias_s_ratio
			shifts = np.random.normal(0.0, origin_shift_std, size=n_events)
			pick_scale_factors = np.where(
				s_mask == 1, p_scales[pick_event_indices] + s_ratios[pick_event_indices], p_scales[pick_event_indices]
			)
			systemic_bias = (t_eff_sys * pick_scale_factors) + shifts[pick_event_indices]

	# total_noise = uncorrelated_noise + sta_bias + systemic_bias
	# is_excess = np.abs(uncorrelated_noise) > (excess_threshold_sigma * sigma_sec)

	# if return_sigma:
	#     return total_noise, is_excess, sigma_sec
	# return total_noise, is_excess


	total_noise = uncorrelated_noise + sta_bias + systemic_bias
	is_excess = np.abs(uncorrelated_noise) > (excess_threshold_sigma * sigma_sec)

	# Cap uncorrelated per-ray error relative to src_t_kernel (never penalizes coherent systemic_bias)
	if src_t_kernel is not None and src_t_kernel > 0.0:
		cap_mult = np.where(s_mask == 1, kernel_cap_s, kernel_cap_p)
		is_excess = is_excess | (np.abs(uncorrelated_noise) > (cap_mult * src_t_kernel))

	if not np.all(finite_mask):
		total_noise = np.where(finite_mask, total_noise, np.nan)
		sigma_sec = np.where(finite_mask, sigma_sec, np.nan)
		is_excess = np.where(finite_mask, is_excess, False)

	if return_sigma:
		return total_noise, is_excess, sigma_sec

	return total_noise, is_excess


def compute_expected_pick_sigma(
	t_r,
	is_s=False,
	sigma_pick=0.18,
	gamma_path=0.22,
	tau_crust=45.0,
	sigma_sta_static=0.35,
	s_wave_multiplier=2.1,
	apply_systemic_bias=True,
	total_bias=0.04,
	tau_sys=75.0,
	frac_bias_s_ratio=0.4,
	scale_extra=1.0,
):
	"""
	Analytical expected per-ray residual std (seconds) matching `generate_travel_time_noise`
	across local, 45x45 regional, and global teleseismic distances.
	"""
	t_r = np.maximum(np.asarray(t_r, dtype=np.float64), 0.0)
	mult = s_wave_multiplier if is_s else 1.0

	t_eff_path = t_r / (1.0 + t_r / tau_crust) if (tau_crust is not None and tau_crust > 0.0) else t_r
	t_eff_sys = t_r / (1.0 + t_r / tau_sys) if (tau_sys is not None and tau_sys > 0.0) else t_r

	# 1. Uncorrelated pick + saturated crustal path scatter
	sigma_ray = (sigma_pick + gamma_path * np.sqrt(t_eff_path)) * mult * scale_extra
	var_total = sigma_ray**2

	# 2. Station-grouped static site variance
	if sigma_sta_static > 0.0:
		sta_mult_sq = (1.8**2 + 0.5**2) if is_s else 1.0
		var_total = var_total + sta_mult_sq * (sigma_sta_static * scale_extra) ** 2

	# 3. Saturated systemic velocity model variance
	if apply_systemic_bias and total_bias > 0.0:
		std_scale = total_bias / 2.0
		sys_var_scale = (std_scale**2) * (1.0 + (frac_bias_s_ratio**2 if is_s else 0.0))
		var_total = var_total + sys_var_scale * (t_eff_sys**2)

	return np.sqrt(var_total)


#################################
####### Processing Utils ########
#################################


class LocalMarching(MessagePassing):

	def __init__(self, device="cpu"):
		super(LocalMarching, self).__init__(aggr="max")
		self.device = device

	def forward(
		self,
		srcs,
		ftrns1=None,
		tc_win=5.0,
		sp_win=35e3,
		n_steps_max=100,
		tol=1e-12,
		scale_depth=1.0,
		use_directed=True,
		return_indices=False,
		xyz_precomputed=None,
		metric="ellipsoid",
	):
		if len(srcs) == 0:
			return (srcs, np.array([], dtype=int)) if return_indices else srcs
		if len(srcs) == 1:
			return (srcs, np.array([0], dtype=int)) if return_indices else srcs

		with torch.no_grad():
			srcs_tensor = torch.as_tensor(srcs, dtype=torch.float32, device=self.device)
			num_nodes = srcs_tensor.size(0)

			if xyz_precomputed is not None:
				xyz = torch.as_tensor(xyz_precomputed, dtype=torch.float32, device=self.device)
			else:
				scale_vec = torch.tensor([1.0, 1.0, scale_depth], dtype=torch.float32, device=self.device)
				xyz = torch.as_tensor(ftrns1(srcs[:, 0:3]), dtype=torch.float32, device=self.device) * scale_vec

			times = srcs_tensor[:, 3].view(-1, 1)

			if metric == "ellipsoid":
				pts_4d = torch.cat([xyz / float(sp_win), times / float(tc_win)], dim=1)
				combined_mask = torch.cdist(pts_4d, pts_4d, p=2.0) <= 1.0
			else:
				time_mask = torch.abs(times - times.T) <= tc_win
				space_mask = torch.cdist(xyz, xyz, p=2.0) <= sp_win
				combined_mask = time_mask & space_mask

			edges = torch.nonzero(combined_mask).t().long().contiguous()

			if use_directed:
				s0, s1 = srcs_tensor[edges[0], -1], srcs_tensor[edges[1], -1]
				high_to_low = (s0 > s1) | ((s0 == s1) & (edges[0] < edges[1]))
				edges = edges[:, high_to_low]

				non_self_edges = edges[:, edges[0] != edges[1]]
				in_degree = torch.bincount(non_self_edges[1], minlength=num_nodes)
				ip_retained_np = torch.where(in_degree == 0)[0].cpu().numpy()

				return (srcs[ip_retained_np], ip_retained_np) if return_indices else srcs[ip_retained_np]

			vals = srcs_tensor[:, 4].view(-1, 1)
			vals_initial = vals.clone()
			vtol = 1e9
			nt = 0
			while (vtol > tol) and (nt < n_steps_max):
				vals0 = vals.clone()
				vals = self.propagate(edges, x=vals, size=(num_nodes, num_nodes))
				vtol = torch.max(torch.abs(vals - vals0)).item()
				nt += 1

			ip_retained_np = torch.where(torch.isclose(vals_initial[:, 0], vals[:, 0], rtol=tol))[0].cpu().numpy()
			return (srcs[ip_retained_np], ip_retained_np) if return_indices else srcs[ip_retained_np]



def compute_travel_times(trv, locs, x_grids, n_max_chunks = int(50e3), device = 'cpu'):

	x_grids_trv = []
	# locs_cuda = torch.Tensor(locs).to(device)
	for i in range(len(x_grids)):
		
		# n_sta, n_temp = len(locs), len(x_grids[i])
		# n_chunks = int(np.maximum(1, int((n_sta*n_temp)/n_max_chunks)))
		# n_int = int(len(locs)/n_chunks)
		# inds = [np.arange(n_int) + n_int*j for j in range(n_chunks)]

		n_sta, n_temp = len(locs), len(x_grids[i])
		n_chunks = int(np.maximum(1, int((n_sta*n_temp)/n_max_chunks)))
		n_int = max(int(len(locs)/n_chunks), 1)
		n_chunks = np.minimum(n_chunks, len(locs))
		inds = [np.arange(n_int) + n_int*j for j in range(n_chunks)]
		
		
		if len(inds) == 0: inds = np.arange(len(locs))
		if (inds[-1][-1] < len(locs))*(len(inds) > 1): inds[-1] = np.arange(inds[-2][-1] + 1, len(locs))
		if (inds[-1][-1] < len(locs))*(len(inds) == 1): inds[-1] = np.arange(0, len(locs))
		if inds[-1][-1] > (len(locs) - 1): inds[-1] = np.arange(inds[-1][0], len(locs))
		assert(np.abs(np.hstack(inds) - np.arange(len(locs))).max() == 0)
	
		trv_out_l = []
		x_grid_cuda = torch.Tensor(x_grids[i]).to(device)
		for j in range(len(inds)):
			# trv_out_l.append(trv(locs_cuda[inds[j]], x_grid_cuda).cpu().detach().numpy())
			trv_out_l.append(trv(torch.Tensor(locs[inds[j]]).to(device), x_grid_cuda).cpu().detach().numpy())
		# trv_out = np.concatenate(trv_out_l, axis = 1)
		x_grids_trv.append(np.concatenate(trv_out_l, axis = 1))

	return x_grids_trv


@torch.no_grad()
def eval_trv_allpairs(src_lla, sta_locs, trv_fn, device, batch_src=4096, use_per_phase_mask = True):

	# eval_trv_allpairs masks valid P when S is invalid (worth double-checking for global):
	n_src, n_sta = len(src_lla), len(sta_locs)
	out = np.empty((n_src, n_sta, 2), dtype=np.float32)
	src_t = torch.as_tensor(src_lla, device=device, dtype=torch.float32)
	sta_t = torch.as_tensor(sta_locs, device=device, dtype=torch.float32)
	for s0 in range(0, n_src, batch_src):
		s1 = min(s0 + batch_src, n_src)
		tt = trv_fn(sta_t, src_t[s0:s1])
		if isinstance(tt, torch.Tensor):
			tt = tt.detach().cpu().numpy()
		out[s0:s1] = np.asarray(tt, dtype=np.float32)

	if use_per_phase_mask == False:
		tp, ts = out[..., 0], out[..., 1] # 
		bad = (~np.isfinite(tp)) | (~np.isfinite(ts)) | (tp < 0.0) | (ts < 0.0) | (ts <= tp) # 
		out[bad] = np.nan # 
	
	else:

		tp, ts = out[..., 0], out[..., 1]
		bad_p = (~np.isfinite(tp)) | (tp < 0.0)
		bad_s = (~np.isfinite(ts)) | (ts < 0.0) | ((~bad_p) & (ts <= tp) & (tp > 0.0))
		out[..., 0] = np.where(bad_p, np.nan, tp)
		out[..., 1] = np.where(bad_s, np.nan, ts)

	return out


def _eval_trv_pairs(trv_fn, sta_lla, src_lla, device, max_batch_size=65536):
	"""
	Evaluates P and S travel times for M paired (station, source) coordinates
	in memory-bounded chunks of `max_batch_size`.
	"""
	M = len(sta_lla)
	if M == 0:
		return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

	tp_chunks, ts_chunks = [], []
	with torch.no_grad():
		for start in range(0, M, max_batch_size):
			end = min(start + max_batch_size, M)
			sta_t = torch.as_tensor(sta_lla[start:end], dtype=torch.float32, device=device)
			src_t = torch.as_tensor(src_lla[start:end], dtype=torch.float32, device=device)
			out = trv_fn(sta_t, src_t)
			if isinstance(out, (tuple, list)):
				tp, ts = out[0], out[1]
			else:
				tp, ts = out[:, 0], out[:, 1]
			if torch.is_tensor(tp):
				tp = tp.detach().cpu().numpy()
				ts = ts.detach().cpu().numpy()
			tp_chunks.append(np.asarray(tp, dtype=np.float64).reshape(-1))
			ts_chunks.append(np.asarray(ts, dtype=np.float64).reshape(-1))

	return np.concatenate(tp_chunks, axis=0), np.concatenate(ts_chunks, axis=0)


def _eval_trv_and_enu_grad_autograd(
	trv_fn, sta_lla, src_lla, device, max_batch_size=65536, use_spherical=False
):
	"""
	Single-pass forward + PyTorch autograd Jacobian for neural `trv_fn`,
	converting (dT/dlat, dT/dlon, dT/dz) into exact WGS84 local ENU slownesses (s/m).
	"""
	M = len(sta_lla)
	if M == 0:
		empty1 = np.empty(0, dtype=np.float64)
		empty3 = np.empty((0, 3), dtype=np.float64)
		return empty1, empty1, empty3, empty3

	a = 6371e3 if use_spherical else 6378137.0
	e2 = 0.0 if use_spherical else 0.00669437999014
	rad_per_deg = np.pi / 180.0

	tp_list, ts_list, jp_list, js_list = [], [], [], []
	for start in range(0, M, max_batch_size):
		end = min(start + max_batch_size, M)
		sta_t = torch.as_tensor(sta_lla[start:end], dtype=torch.float32, device=device)
		src_t = torch.as_tensor(src_lla[start:end], dtype=torch.float32, device=device).requires_grad_(True)

		with torch.enable_grad():
			out = trv_fn(sta_t, src_t)
			if isinstance(out, (tuple, list)):
				tp, ts = out[0].reshape(-1), out[1].reshape(-1)
			else:
				tp, ts = out[:, 0].reshape(-1), out[:, 1].reshape(-1)

			grad_p = torch.autograd.grad(tp.sum(), src_t, retain_graph=True)[0]
			grad_s = torch.autograd.grad(ts.sum(), src_t, retain_graph=False)[0]

		lat_deg = np.clip(src_lla[start:end, 0].astype(np.float64), -89.9999, 89.9999)
		phi = np.deg2rad(lat_deg)
		sin_phi = np.sin(phi)
		cos_phi = np.cos(phi)
		denom = 1.0 - e2 * (sin_phi**2)
		M_rad = a * (1.0 - e2) / (denom**1.5)
		N_rad = a / np.sqrt(denom)

		# Convert [dT/dlat_deg, dT/dlon_deg, dT/dz_m] -> [dT/dE, dT/dN, dT/dU] (s/m)
		gp = grad_p.detach().cpu().numpy().astype(np.float64)
		gs = grad_s.detach().cpu().numpy().astype(np.float64)

		inv_m_east = 1.0 / (N_rad * cos_phi * rad_per_deg)
		inv_m_north = 1.0 / (M_rad * rad_per_deg)

		jp_enu = np.stack([gp[:, 1] * inv_m_east, gp[:, 0] * inv_m_north, gp[:, 2]], axis=1)
		js_enu = np.stack([gs[:, 1] * inv_m_east, gs[:, 0] * inv_m_north, gs[:, 2]], axis=1)

		tp_list.append(tp.detach().cpu().numpy().astype(np.float64))
		ts_list.append(ts.detach().cpu().numpy().astype(np.float64))
		jp_list.append(jp_enu)
		js_list.append(js_enu)

	return (
		np.concatenate(tp_list, axis=0),
		np.concatenate(ts_list, axis=0),
		np.vstack(jp_list),
		np.vstack(js_list),
	)


def optimize_station_selection(cnt_per_station, n_total):
	cnt = np.asarray(cnt_per_station, dtype=np.int64)
	nonzero = np.flatnonzero(cnt > 0)
	if nonzero.size == 0 or n_total <= 0:
		return np.empty(0, dtype=np.int64)

	# Shuffle active stations so quiet and busy stations are sampled fairly
	iperm = np.random.permutation(nonzero)
	selected = []
	running_total = 0

	for idx in iperm:
		c = int(cnt[idx])
		if running_total + c <= n_total:
			selected.append(idx)
			running_total += c
			if running_total == n_total:
				break

	# Returns empty if every active station alone has count > n_total
	return np.asarray(selected, dtype=np.int64)

def pool_colocated_stations(sta_locs, use_spherical=False, pool_frac = 0.20, quantile_ref = 0.50): # pool_frac=0.25, quantile_ref=0.25
	"""
	Merges ultra-dense co-located micro-arrays / nodal pads into representative centroids
	when a network contains tight clusters much smaller than its characteristic spacing,
	while leaving normal regional/global stations untouched.
	"""
	if len(sta_locs) <= 6:
		return sta_locs

	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215
	sta_ecef = lla2ecef(sta_locs, e=e_ecc, a=a)

	d_nn, _ = cKDTree(sta_ecef).query(sta_ecef, k=2)
	d_nn1 = d_nn[:, 1]

	# Reference scale from p25 of nearest-neighbor spacing; only merge clusters tighter than pool_frac * ref
	ref_spacing = float(np.quantile(d_nn1, quantile_ref))
	r_pool = pool_frac * ref_spacing
	if r_pool <= 10.0:
		return sta_locs

	adj = cKDTree(sta_ecef).sparse_distance_matrix(cKDTree(sta_ecef), max_distance=r_pool)
	n_comp, labels = connected_components(adj, directed=False)
	if n_comp == len(sta_locs):
		return sta_locs

	# Compute ECEF centroids per cluster and project back to LLA
	counts = np.bincount(labels)
	cent_ecef = np.zeros((n_comp, 3), dtype=np.float64)
	np.add.at(cent_ecef, labels, sta_ecef)
	cent_ecef /= counts[:, None]
	return ecef2lla(cent_ecef, e=e_ecc, a=a)


def merge_nearby_stations(
	P,
	locs,
	ftrns1,
	spatial_win=250.0,
	merge_picks=False,
	merge_ratio=0.5,
	use_depths=True,
	merge_window=1.5,
	verbose=True,
):
	if merge_picks:
		raise NotImplementedError("merge_picks=True is not implemented.")
	if len(P) == 0:
		empty_p = np.empty((0, P.shape[1]), dtype=P.dtype) if P.ndim == 2 else np.empty((0,), dtype=P.dtype)
		empty_idx = np.empty(0, dtype=int)
		return empty_p, empty_p.copy(), empty_idx, np.empty((0, locs.shape[1]), dtype=locs.dtype)

	sta_col = P[:, 1].astype(int)
	ind_unique = np.unique(sta_col)
	locs_use = locs[ind_unique]
	n_sta = len(locs_use)

	perm_vec = np.full(len(locs), -1, dtype=int)
	perm_vec[ind_unique] = np.arange(n_sta)
	P_perm = np.copy(P)
	P_perm[:, 1] = perm_vec[sta_col]
	perm_sta_col = P_perm[:, 1].astype(int)

	weights = np.bincount(perm_sta_col, minlength=n_sta).astype(np.float64)
	mask_vec = np.ones((1, 3)) if use_depths else np.array([[1.0, 1.0, 0.0]])
	coords = ftrns1(mask_vec * locs_use[:, 0:3])

	if spatial_win >= 0.0 and n_sta > 1:
		pairs = cKDTree(coords).query_pairs(r=float(spatial_win), output_type="ndarray")
	else:
		pairs = np.empty((0, 2), dtype=int)

	if len(pairs) == 0:
		ind_keep_local = np.arange(n_sta, dtype=int)
	else:
		from scipy import sparse
		n_edges = len(pairs)
		rows = np.repeat(np.arange(n_edges), 2)
		cols = pairs.ravel()
		data = np.ones(2 * n_edges, dtype=np.float64)
		A = sparse.csr_matrix((data, (rows, cols)), shape=(n_edges, n_sta))

		x = cp.Variable(n_sta, boolean=True)
		prob = cp.Problem(cp.Maximize(weights @ x), constraints=[A @ x <= 1.0])
		prob.solve()
		assert prob.status == cp.OPTIMAL, f"competitive assignment status: {prob.status}"
		ind_keep_local = np.where(np.round(x.value) == 1)[0]

	locs_keep = locs_use[ind_keep_local]
	keep_mask = np.isin(perm_sta_col, ind_keep_local)

	if verbose:
		n_kept_p = int(keep_mask.sum())
		print(f"Merged {n_sta} stations into {len(ind_keep_local)} ({len(ind_keep_local) / n_sta:0.3f})")
		print(f"Retained {n_kept_p} picks of {len(P)} ({n_kept_p / len(P):0.3f})")

	P_keep = P_perm[keep_mask]
	P_remove = P_perm[~keep_mask]

	# Convert back to absolute station indices
	P_keep[:, 1] = ind_unique[P_keep[:, 1].astype(int)]
	P_remove[:, 1] = ind_unique[P_remove[:, 1].astype(int)]
	ind_keep = ind_unique[ind_keep_local]

	if len(ind_keep) > 0:
		assert np.abs(locs_keep - locs[ind_keep]).max() < 1e-2
	assert len(set(np.unique(P_keep[:, 1])).intersection(np.unique(P_remove[:, 1]))) == 0

	return P_keep, P_remove, ind_keep, locs_keep


def batched_differential_evolution_location_with_trim(
	trv_pairwise,
	flat_stations,      # (N_total_picks, 3)
	flat_arrivals,      # (N_total_picks,)
	flat_phases,        # (N_total_picks,) 0 for P, 1 for S
	flat_event_idx,     # (N_total_picks,) event index in [0, B-1]
	flat_weights,       # (N_total_picks,)
	bounds_min, bounds_max,  # [lat_min, lon_min, z_min, t_min], [lat_max, ...]
	popsize=1000, maxiter=300, trim=0.08, mutation=(0.5, 1.0),
	min_picks=4, min_valid_fraction=0.5, degen_weight=50.0,
	sig_t=1.5, device='cuda',
	topo_model=None,             # CascadiaTopoCeiling instance
	topo_v_scale=6000.0,
	topo_weight=1.0,
	untrim_factor=1.6, polish=True, polish_iters=20,
	# --- Path-Dependent Physical Noise & Robust Loss Parameters ---
	use_path_sigma=True,
	sigma_pick=0.08,
	gamma_path=0.12,
	s_wave_multiplier=2.2,
	huber_delta=2.0,
):
	dev = torch.device(device)
	B = int(np.max(flat_event_idx) + 1)
	N_total = flat_stations.shape[0]
	D = 4

	sta_gpu = torch.as_tensor(flat_stations, dtype=torch.float32, device=dev)
	arr_gpu = torch.as_tensor(flat_arrivals, dtype=torch.float32, device=dev)
	pha_gpu = torch.as_tensor(flat_phases, dtype=torch.long, device=dev)
	evt_gpu = torch.as_tensor(flat_event_idx, dtype=torch.long, device=dev)
	w_gpu   = torch.as_tensor(flat_weights, dtype=torch.float32, device=dev)

	sta_expanded_p = sta_gpu.repeat_interleave(popsize, dim=0)
	arr_expanded_p = arr_gpu.repeat_interleave(popsize)
	w_expanded_p   = w_gpu.repeat_interleave(popsize)
	pha_expanded_p = pha_gpu.repeat_interleave(popsize).unsqueeze(1)

	s_mult_gpu = torch.where(pha_gpu == 1, float(s_wave_multiplier), 1.0)
	s_mult_expanded_p = s_mult_gpu.repeat_interleave(popsize)

	# --- 1. Pre-calculate Pick Counts & Local Pick Indices ---
	ones = torch.ones(N_total, device=dev, dtype=torch.long)
	picks_per_event = torch.zeros(B, dtype=torch.long, device=dev)
	picks_per_event.scatter_add_(0, evt_gpu, ones)

	num_trim_per_event = torch.floor(trim * picks_per_event.float()).long()
	keep_counts = picks_per_event - num_trim_per_event

	too_few = keep_counts < min_picks
	num_trim_per_event[too_few] = torch.clamp(picks_per_event[too_few] - min_picks, min=0)
	keep_counts = picks_per_event - num_trim_per_event

	sorted_evt_init, perm_init = torch.sort(evt_gpu)
	local_pick_idx = torch.zeros(N_total, dtype=torch.long, device=dev)
	event_starts = torch.zeros(B, dtype=torch.long, device=dev)
	if B > 1:
		event_starts[1:] = torch.cumsum(picks_per_event, dim=0)[:-1]
	local_pick_idx[perm_init] = torch.arange(N_total, device=dev) - event_starts[sorted_evt_init]
	local_pick_idx = local_pick_idx.unsqueeze(1)

	b_min = torch.as_tensor(bounds_min, dtype=torch.float32, device=dev).view(1, 1, D)
	b_max = torch.as_tensor(bounds_max, dtype=torch.float32, device=dev).view(1, 1, D)
	b_range = b_max - b_min
	z_floor_m = float(bounds_min[2])

	# Full 360-degree circle -> periodic modulo 1.0 in normalized longitude (no +/-180 wall)
	lon_span_deg = float(bounds_max[1]) - float(bounds_min[1])
	is_full_circle_lon = lon_span_deg >= 359.9

	def wrap_lon_deg(lon_tensor):
		return torch.remainder(lon_tensor + 180.0, 360.0) - 180.0

	def enforce_norm_bounds(x_norm):
		if not is_full_circle_lon:
			return torch.clamp(x_norm, 0.0, 1.0)
		out = torch.clamp(x_norm, 0.0, 1.0)
		# Wrap normalized lon smoothly across [0, 1) when span == 360 deg;
		# if span > 360 deg (e.g. [-190, 190]), wrap physical lon to [-180, 180) and map back.
		if abs(lon_span_deg - 360.0) < 1e-3:
			out[..., 1] = torch.remainder(x_norm[..., 1], 1.0)
		else:
			lon_phys = b_min[..., 1] + x_norm[..., 1] * b_range[..., 1]
			out[..., 1] = (wrap_lon_deg(lon_phys) - b_min[..., 1]) / b_range[..., 1]
		return out

	def enforce_phys_bounds(sol_phys, min_flat, max_flat):
		out = torch.clamp(sol_phys, min_flat, max_flat)
		if is_full_circle_lon:
			# Allow seamless movement across +/-180 without clamping at -180 or +180
			out[:, 1] = wrap_lon_deg(sol_phys[:, 1])
		return out

	def compute_sigma_sec_torch(pred_travel_times, phase_mult):
		t_clamp = torch.clamp(pred_travel_times, min=0.0)
		return (sigma_pick + gamma_path * torch.sqrt(t_clamp)) * phase_mult

	def robust_charbonnier_loss(norm_res):
		d2 = huber_delta * huber_delta
		return 2.0 * d2 * (torch.sqrt(1.0 + (norm_res ** 2) / d2) - 1.0)

	# --- 2. Loss Function ---
	def compute_de_loss(coords_phys, t0_phys):
		P = coords_phys.shape[1]

		if P == popsize:
			sta_expanded = sta_expanded_p
			arr_expanded = arr_expanded_p
			w_expanded   = w_expanded_p
			pha_expanded = pha_expanded_p
			s_mult_exp   = s_mult_expanded_p
		else:
			sta_expanded = sta_gpu.repeat_interleave(P, dim=0)
			arr_expanded = arr_gpu.repeat_interleave(P)
			w_expanded   = w_gpu.repeat_interleave(P)
			pha_expanded = pha_gpu.repeat_interleave(P).unsqueeze(1)
			s_mult_exp   = s_mult_gpu.repeat_interleave(P)

		# Always wrap longitude to [-180, 180) before querying travel-time / topo tables
		coords_wrapped = coords_phys.clone()
		coords_wrapped[..., 1] = wrap_lon_deg(coords_wrapped[..., 1])

		src_coords_expanded = coords_wrapped[evt_gpu].view(-1, 3)
		t0_expanded = t0_phys[evt_gpu].view(-1)

		pred_times_pair = trv_pairwise(sta_expanded, src_coords_expanded)
		pred_travel_times = torch.gather(pred_times_pair, 1, pha_expanded).squeeze(1)
		valid_tt = torch.isfinite(pred_travel_times)
		safe_tt = torch.where(valid_tt, pred_travel_times, torch.zeros_like(pred_travel_times))
		pred_arrivals = safe_tt + t0_expanded

		if use_path_sigma:
			sigma_sec_flat = compute_sigma_sec_torch(safe_tt, s_mult_exp)
			norm_res = (arr_expanded - pred_arrivals) / sigma_sec_flat
		else:
			norm_res = (arr_expanded - pred_arrivals) / sig_t

		raw_err = robust_charbonnier_loss(norm_res) * w_expanded
		sq_err = torch.where(valid_tt, raw_err, torch.zeros_like(raw_err)).view(N_total, P)
		valid_mask_2d = valid_tt.view(N_total, P)

		valid_per_evt = torch.zeros((B, P), device=dev)
		valid_per_evt.scatter_add_(0, evt_gpu.unsqueeze(1).expand(-1, P), valid_mask_2d.float())

		sort_key = torch.where(valid_mask_2d, sq_err.double(), torch.full_like(sq_err, 1e11, dtype=torch.double))
		encoded_keys = evt_gpu.unsqueeze(1).double() * 1e12 + sort_key
		_, sort_indices = torch.sort(encoded_keys, dim=0)

		sorted_sq_err = torch.gather(sq_err, 0, sort_indices)
		sorted_valid = torch.gather(valid_mask_2d, 0, sort_indices)
		sorted_evt = torch.gather(evt_gpu.unsqueeze(1).expand(-1, P), 0, sort_indices)
		local_ranks = torch.gather(local_pick_idx.expand(-1, P), 0, sort_indices)

		valid_counts_long = valid_per_evt.long()
		has_valid = valid_counts_long > 0
		p90_local_rank = torch.clamp(torch.floor(0.90 * (valid_counts_long - 1).float()).long(), min=0)
		p90_global_idx = event_starts.unsqueeze(1) + p90_local_rank
		p90_sq_err = torch.where(
			has_valid,
			torch.gather(sorted_sq_err, 0, p90_global_idx),
			torch.full_like(valid_per_evt, 1e6),
		)

		p_col_idx = torch.arange(P, device=dev).unsqueeze(0)
		filled_sorted_sq_err = torch.where(
			sorted_valid,
			sorted_sq_err,
			p90_sq_err[sorted_evt, p_col_idx],
		)

		if trim > 0:
			last_kept_local = torch.clamp(keep_counts - 1, min=0).unsqueeze(1)
			last_kept_global = (event_starts.unsqueeze(1) + last_kept_local).expand(B, P)
			boundary_err = torch.gather(sorted_sq_err, 0, last_kept_global)
			de_tol = torch.max(boundary_err * (untrim_factor ** 2), boundary_err + 0.25)

			core_keep = local_ranks < keep_counts[sorted_evt]
			inlier_tail = (~core_keep) & (filled_sorted_sq_err <= de_tol[sorted_evt, p_col_idx])
			keep_mask = core_keep | inlier_tail

			kept_sq_err = torch.where(keep_mask, filled_sorted_sq_err, torch.zeros_like(filled_sorted_sq_err))
			denom = torch.zeros((B, P), device=dev)
			denom.scatter_add_(0, sorted_evt, keep_mask.float())
			denom = torch.clamp(denom, min=1.0)
		else:
			kept_sq_err = filled_sorted_sq_err
			denom = torch.clamp(picks_per_event.float(), min=1.0).unsqueeze(1)

		loss_matrix = torch.zeros((B, P), device=dev)
		loss_matrix.scatter_add_(0, sorted_evt, kept_sq_err)
		loss_matrix = 0.5 * (loss_matrix / denom)

		total_picks_col = torch.clamp(picks_per_event.unsqueeze(1).float(), min=1.0)
		masked_frac = (picks_per_event.unsqueeze(1).float() - valid_per_evt) / total_picks_col
		loss_matrix = loss_matrix + 0.5 * masked_frac

		if topo_model is not None:
			hinge = cascadia_depth_hinge_loss(
				coords_wrapped.reshape(-1, 3),
				topo_model,
				lat_col=0,
				lon_col=1,
				z_min=z_floor_m,
				v_scale=topo_v_scale,
				weight=topo_weight,
				reduce_mean=False,
			).view(B, P)
			loss_matrix = loss_matrix + hinge

		return loss_matrix

	# --- 3. DE Optimization Loop ---
	pop_norm = torch.rand((B, popsize, D), device=dev)

	with torch.no_grad():
		c_phys = b_min[:, :, 0:3] + pop_norm[:, :, 0:3] * b_range[:, :, 0:3]
		t_phys = b_min[:, :, 3:4] + pop_norm[:, :, 3:4] * b_range[:, :, 3:4]
		loss = compute_de_loss(c_phys, t_phys)

	for _ in range(maxiter):
		F_val = mutation[0] + torch.rand(1, device=dev).item() * (mutation[1] - mutation[0])
		CR = 0.9

		best_idx = torch.argmin(loss, dim=1)
		best_pop = torch.gather(pop_norm, 1, best_idx.view(B, 1, 1).expand(B, 1, D))

		target = torch.arange(popsize, device=dev).expand(B, popsize)
		r1 = (target + torch.randint(1, popsize, (B, popsize), device=dev)) % popsize
		r2 = (r1 + torch.randint(1, popsize - 1, (B, popsize), device=dev)) % popsize
		r2 = torch.where(r2 == target, (r2 + 1) % popsize, r2)

		x_r1 = torch.gather(pop_norm, 1, r1.unsqueeze(-1).expand(-1, -1, D))
		x_r2 = torch.gather(pop_norm, 1, r2.unsqueeze(-1).expand(-1, -1, D))

		diff = x_r1 - x_r2
		if is_full_circle_lon:
			# Minimum-image difference across +/-180 seam so +179 and -179 are 2 deg apart, not 358 deg
			diff_lon_deg = diff[..., 1] * b_range[..., 1]
			diff_lon_deg = torch.remainder(diff_lon_deg + 180.0, 360.0) - 180.0
			diff = diff.clone()
			diff[..., 1] = diff_lon_deg / b_range[..., 1]

		mutant = enforce_norm_bounds(best_pop + F_val * diff)
		cross_mask = torch.rand((B, popsize, D), device=dev) < CR
		j_rand = torch.randint(0, D, (B, popsize, 1), device=dev)
		cross_mask.scatter_(2, j_rand, True)

		trial_pop_norm = torch.where(cross_mask, mutant, pop_norm)

		with torch.no_grad():
			c_trial = b_min[:, :, 0:3] + trial_pop_norm[:, :, 0:3] * b_range[:, :, 0:3]
			t_trial = b_min[:, :, 3:4] + trial_pop_norm[:, :, 3:4] * b_range[:, :, 3:4]
			trial_loss = compute_de_loss(c_trial, t_trial)

		improved = trial_loss < loss
		pop_norm = torch.where(improved.unsqueeze(-1), trial_pop_norm, pop_norm)
		loss = torch.where(improved, trial_loss, loss)

	best_idx = torch.argmin(loss, dim=1)
	best_sol_norm = torch.gather(pop_norm, 1, best_idx.view(B, 1, 1).expand(B, 1, D)).view(B, D)
	de_sol_phys = enforce_phys_bounds(
		b_min.view(1, -1) + best_sol_norm * b_range.view(1, -1),
		b_min.view(1, D),
		b_max.view(1, D),
	)

	# --- 4. Compute Residuals & Build Active Mask ---
	active_pick_mask = torch.ones(N_total, dtype=torch.bool, device=dev)
	batch_skipped_indices = []

	with torch.no_grad():
		c_de = de_sol_phys[:, 0:3].clone()
		c_de[:, 1] = wrap_lon_deg(c_de[:, 1])
		c_de = c_de.unsqueeze(1)
		t_de = de_sol_phys[:, 3].view(B, 1, 1)

		src_coords_expanded = c_de[evt_gpu].view(-1, 3)
		t0_expanded = t_de[evt_gpu].view(-1)

		pred_times_pair = trv_pairwise(sta_gpu, src_coords_expanded)
		pred_travel_times = torch.gather(pred_times_pair, 1, pha_gpu.unsqueeze(1)).squeeze(1)
		pred_arrivals = pred_travel_times + t0_expanded

		if use_path_sigma:
			sigma_sec_eval = compute_sigma_sec_torch(pred_travel_times, s_mult_gpu)
			weighted_abs_res = torch.abs(arr_gpu - pred_arrivals) * torch.sqrt(w_gpu) / sigma_sec_eval
		else:
			weighted_abs_res = torch.abs(arr_gpu - pred_arrivals) * torch.sqrt(w_gpu) / sig_t

		encoded_res = evt_gpu.double() * 1e12 + weighted_abs_res.double()
		_, sort_idx = torch.sort(encoded_res)

		sorted_res = weighted_abs_res[sort_idx]
		sorted_evt = evt_gpu[sort_idx]
		local_ranks = local_pick_idx.squeeze(1)[sort_idx]

		keep_cnts = keep_counts[sorted_evt]
		is_candidate = (local_ranks >= keep_cnts) & (num_trim_per_event[sorted_evt] > 0)

		kept_res_masked = torch.where(local_ranks < keep_cnts, sorted_res, torch.tensor(-1e9, device=dev))
		max_kept_res = torch.full((B,), -1e9, device=dev)
		max_kept_res.scatter_reduce_(0, sorted_evt, kept_res_masked, reduce='amax', include_self=True)

		floor_buffer = 0.25 if use_path_sigma else (0.25 / sig_t)
		event_tolerances = torch.max(max_kept_res * untrim_factor, max_kept_res + floor_buffer)

		is_skipped = is_candidate & (sorted_res > event_tolerances[sorted_evt])
		active_pick_mask[sort_idx[is_skipped]] = False

		skipped_globals = sort_idx[is_skipped].cpu().numpy()
		skipped_events = sorted_evt[is_skipped].cpu().numpy()
		for b in range(B):
			batch_skipped_indices.append(skipped_globals[skipped_events == b])

	# --- 5. Decoupled Per-Event Damped Gauss-Newton / IRLS Polish ---
	best_sol_phys = de_sol_phys.detach().clone()

	if polish:
		b_min_flat = b_min.view(1, D)
		b_max_flat = b_max.view(1, D)
		b_range_flat = b_range.view(1, D)
		pha_polish = pha_gpu.unsqueeze(1)

		def eval_from_pick_params(pick_params):
			# Differentiable modulo wrap: gradient d(lon_wrapped)/d(lon) == 1 everywhere
			lon_w = pick_params[:, 1:2] - 360.0 * torch.floor((pick_params[:, 1:2] + 180.0) / 360.0)
			src_exp = torch.cat([pick_params[:, 0:1], lon_w, pick_params[:, 2:3]], dim=1)
			t0_exp = pick_params[:, 3]
			pred_times_pair = trv_pairwise(sta_gpu, src_exp)
			pred_travel_times = torch.gather(pred_times_pair, 1, pha_polish).squeeze(1)
			valid_tt = torch.isfinite(pred_travel_times)
			safe_tt = torch.where(valid_tt, pred_travel_times, torch.zeros_like(pred_travel_times))
			pred_arrivals = safe_tt + t0_exp

			if use_path_sigma:
				sigma_sec_p = compute_sigma_sec_torch(safe_tt, s_mult_gpu)
				norm_res = (arr_gpu - pred_arrivals) / sigma_sec_p
			else:
				norm_res = (arr_gpu - pred_arrivals) / sig_t

			effective_mask = active_pick_mask & valid_tt
			masked_res = torch.where(effective_mask, norm_res, torch.zeros_like(norm_res))
			return masked_res, effective_mask

		def eval_per_event_cost(sol_b4):
			pick_params = sol_b4[evt_gpu]
			masked_res, effective_mask = eval_from_pick_params(pick_params)
			raw_err = robust_charbonnier_loss(masked_res) * w_gpu
			masked_err = torch.where(effective_mask, raw_err, torch.zeros_like(raw_err))

			ev_loss = torch.zeros(B, device=dev)
			ev_loss.scatter_add_(0, evt_gpu, masked_err)
			eff_cnt = torch.zeros(B, device=dev)
			eff_cnt.scatter_add_(0, evt_gpu, effective_mask.float())
			cost_b = 0.5 * ev_loss / torch.clamp(eff_cnt, min=1.0)

			viol_min = torch.relu(b_min_flat - sol_b4) / b_range_flat
			viol_max = torch.relu(sol_b4 - b_max_flat) / b_range_flat
			if is_full_circle_lon:
				viol_min = viol_min.clone()
				viol_max = viol_max.clone()
				viol_min[:, 1] = 0.0
				viol_max[:, 1] = 0.0
			cost_b = cost_b + 1e4 * torch.sum(viol_min ** 2 + viol_max ** 2, dim=1)

			if topo_model is not None:
				sol_wrapped = sol_b4[:, 0:3].clone()
				sol_wrapped[:, 1] = wrap_lon_deg(sol_wrapped[:, 1])
				cost_b = cost_b + cascadia_depth_hinge_loss(
					sol_wrapped,
					topo_model,
					lat_col=0,
					lon_col=1,
					z_min=z_floor_m,
					v_scale=topo_v_scale,
					weight=topo_weight,
					reduce_mean=False,
				)
			return cost_b

		with torch.no_grad():
			cur_cost = eval_per_event_cost(best_sol_phys)
		damping = torch.full((B, 1, 1), 1e-3, dtype=torch.float32, device=dev)

		with torch.enable_grad():
			for _ in range(polish_iters):
				pick_params = best_sol_phys[evt_gpu].detach().requires_grad_(True)
				res_vec, eff_mask = eval_from_pick_params(pick_params)
				J = torch.autograd.grad(res_vec.sum(), pick_params)[0].detach()
				J = torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
				r = torch.nan_to_num(res_vec.detach(), nan=0.0, posinf=0.0, neginf=0.0)

				irls_w = w_gpu / torch.sqrt(1.0 + (r / huber_delta) ** 2)
				irls_w = torch.where(eff_mask, irls_w, torch.zeros_like(irls_w))

				Jw = J * irls_w.unsqueeze(1)
				outer_J = Jw.unsqueeze(2) * J.unsqueeze(1)
				grad_pick = Jw * r.unsqueeze(1)

				H = torch.zeros((B, D, D), dtype=torch.float32, device=dev)
				g = torch.zeros((B, D), dtype=torch.float32, device=dev)
				H.scatter_add_(0, evt_gpu.view(-1, 1, 1).expand(-1, D, D), outer_J)
				g.scatter_add_(0, evt_gpu.view(-1, 1).expand(-1, D), grad_pick)

				if topo_model is not None:
					sol_req = best_sol_phys[:, 0:3].detach().requires_grad_(True)
					lon_w_req = sol_req[:, 1:2] - 360.0 * torch.floor((sol_req[:, 1:2] + 180.0) / 360.0)
					sol_req_w = torch.cat([sol_req[:, 0:1], lon_w_req, sol_req[:, 2:3]], dim=1)
					topo_pen = cascadia_depth_hinge_loss(
						sol_req_w,
						topo_model,
						lat_col=0,
						lon_col=1,
						z_min=z_floor_m,
						v_scale=topo_v_scale,
						weight=topo_weight,
						reduce_mean=False,
					)
					if bool((topo_pen > 0).any().item()):
						g_topo = torch.autograd.grad(topo_pen.sum(), sol_req)[0].detach()
						g[:, 0:3] = g[:, 0:3] + g_topo
						H[:, 2, 2] += (topo_pen > 0).float() * (2.0 * topo_weight / (topo_v_scale ** 2))

				diag_H = torch.diagonal(H, dim1=1, dim2=2).clamp(min=1e-6)
				H_damped = H + damping * torch.diag_embed(diag_H)

				try:
					step = torch.linalg.solve(H_damped, -g.unsqueeze(-1)).squeeze(-1)
				except RuntimeError:
					step = torch.linalg.lstsq(H_damped, -g.unsqueeze(-1)).solution.squeeze(-1)

				accepted = torch.zeros(B, dtype=torch.bool, device=dev)
				alpha = torch.ones((B, 1), dtype=torch.float32, device=dev)

				with torch.no_grad():
					for _ls in range(6):
						cand_sol = enforce_phys_bounds(best_sol_phys + alpha * step, b_min_flat, b_max_flat)
						cand_cost = eval_per_event_cost(cand_sol)
						improved_b = (cand_cost < cur_cost) & (~accepted)
						best_sol_phys = torch.where(improved_b.unsqueeze(1), cand_sol, best_sol_phys)
						cur_cost = torch.where(improved_b, cand_cost, cur_cost)
						accepted = accepted | improved_b
						if torch.all(accepted):
							break
						alpha = torch.where(accepted.unsqueeze(1), alpha, alpha * 0.25)

					damping = torch.where(accepted.view(B, 1, 1), damping * 0.5, damping * 5.0).clamp(1e-6, 1e3)

	with torch.no_grad():
		final_sol_phys = enforce_phys_bounds(best_sol_phys, b_min.view(1, D), b_max.view(1, D))
		# Always guarantee returned longitude is in [-180, 180)
		final_sol_phys[:, 1] = wrap_lon_deg(final_sol_phys[:, 1])

		if topo_model is not None:
			z_ceil = topo_model(final_sol_phys[:, 0], final_sol_phys[:, 1])
			final_sol_phys[:, 2] = torch.minimum(final_sol_phys[:, 2], z_ceil)

		final_coords = final_sol_phys[:, 0:3]
		final_time = final_sol_phys[:, 3]

		c_f = final_coords.unsqueeze(1)
		t_f = final_time.view(B, 1, 1)
		final_loss = compute_de_loss(c_f, t_f)
		final_prob = -final_loss.view(B).cpu().numpy()

	return (
		final_coords.cpu().numpy(),
		final_time.cpu().numpy(),
		final_prob,
		batch_skipped_indices,
	)



def apply_batched_differential_evolution_location(
	trv_pairwise, event_data_list, bounds_min, bounds_max, **kwargs
):
	"""
	Wrapper function that formats ragged event data, runs flat GPU DE, 
	and converts results back to individual per-event outputs matching legacy code.
	"""
	flat_stations = []
	flat_arrivals = []
	flat_phases = []
	flat_event_idx = []
	flat_weights = []
	
	# Track local metadata and global pick offsets
	event_meta = []
	current_offset = 0

	for b, evt in enumerate(event_data_list):
		arv_p = evt['arv_p']
		ind_p = evt['ind_p']
		arv_s = evt['arv_s']
		ind_s = evt['ind_s']
		locs  = evt['locs']
		w_in  = evt.get('weight', [1.0, 0.85])

		n_p = len(ind_p)
		n_s = len(ind_s)
		n_picks = n_p + n_s

		if n_picks == 0:
			event_meta.append(None)
			continue

		p_stations = locs[ind_p] if n_p > 0 else np.empty((0, 3))
		s_stations = locs[ind_s] if n_s > 0 else np.empty((0, 3))

		if len(w_in) == n_picks:
			w_p = w_in[:n_p]
			w_s = w_in[n_p:]
		else:
			w_p = np.full(n_p, w_in[0])
			w_s = np.full(n_s, w_in[1])

		b_valid = len([m for m in event_meta if m is not None])
		
		flat_stations.append(np.vstack([p_stations, s_stations]))
		flat_arrivals.append(np.concatenate([arv_p, arv_s]))
		flat_phases.append(np.concatenate([np.zeros(n_p, dtype=int), np.ones(n_s, dtype=int)]))
		flat_weights.append(np.concatenate([w_p, w_s]))
		flat_event_idx.append(np.full(n_picks, b_valid, dtype=int))

		# Store explicit pick mapping & global start offset
		event_meta.append({
			'n_p': n_p,
			'n_s': n_s,
			'start_offset': current_offset
		})
		
		current_offset += n_picks

	# Edge case: No valid events in entire list
	if len(flat_stations) == 0:
		return [
			(np.nan * np.ones((1, 3)), np.nan, np.nan, np.array([], dtype=int), np.array([], dtype=int))
			for _ in event_data_list
		]

	flat_sta = np.vstack(flat_stations)
	flat_arr = np.concatenate(flat_arrivals)
	flat_pha = np.concatenate(flat_phases)
	flat_evt = np.concatenate(flat_event_idx)
	flat_w   = np.concatenate(flat_weights)

	final_coords, final_time, final_prob, batch_skipped_global = batched_differential_evolution_location_with_trim(
		trv_pairwise, flat_sta, flat_arr, flat_pha, flat_evt, flat_w,
		bounds_min, bounds_max, **kwargs
	)

	legacy_results = []
	valid_counter = 0

	for b in range(len(event_data_list)):
		meta = event_meta[b]
		
		if meta is None:
			legacy_results.append((
				np.nan * np.ones((1, 3)), np.nan, np.nan, np.array([], dtype=int), np.array([], dtype=int)
			))
			continue

		c_b = final_coords[valid_counter].reshape(1, -1)
		t_b = final_time[valid_counter]
		p_b = final_prob[valid_counter]

		global_skipped = batch_skipped_global[valid_counter]
		
		# Robust relative indexing using stored start offset
		local_skipped = global_skipped - meta['start_offset']

		n_p = meta['n_p']
		skipped_p = local_skipped[local_skipped < n_p].astype(int)
		skipped_s = (local_skipped[local_skipped >= n_p] - n_p).astype(int)

		legacy_results.append((c_b, t_b, p_b, skipped_p, skipped_s))
		valid_counter += 1

	return legacy_results


class CascadiaTopoCeiling(nn.Module):
	"""
	Differentiable 2D topography/bathymetry lookup loaded from a saved .pt grid.
	Returns surface elevation in meters (positive up, negative below sea level).
	"""
	def __init__(
		self,
		grid_path: str = "cascadia_elev_01m.pt",
		lat_bounds=(39.5, 51.0),
		lon_bounds=(-131.0, -120.0),
		crust_buffer_m: float = 0.0,
	):
		super().__init__()
		self.lat_min, self.lat_max = lat_bounds
		self.lon_min, self.lon_max = lon_bounds
		self.crust_buffer_m = crust_buffer_m

		elev = torch.load(grid_path, map_location="cpu").float().unsqueeze(0).unsqueeze(0)
		self.register_buffer("elev_grid", elev)

	def forward(self, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
		orig_shape = lat.shape
		norm_x = 2.0 * (lon.reshape(-1) - self.lon_min) / (self.lon_max - self.lon_min) - 1.0
		norm_y = 2.0 * (lat.reshape(-1) - self.lat_min) / (self.lat_max - self.lat_min) - 1.0

		sample_coords = torch.stack([norm_x, norm_y], dim=-1).view(1, -1, 1, 2)
		sampled = F.grid_sample(
			self.elev_grid,
			sample_coords,
			mode="bilinear",
			padding_mode="border",
			align_corners=True,
		)
		return (sampled.view(-1) + self.crust_buffer_m).reshape(orig_shape)


def cascadia_depth_hinge_loss(
	srcs_perturbed: torch.Tensor,
	topo_model: CascadiaTopoCeiling,
	lat_col: int = 0,
	lon_col: int = 1,
	z_min: float = -75_000.0,  # -75 km floor
	v_scale: float = 6000.0,   # m/s to normalize meters -> travel-time seconds
	weight: float = 1.0,
	reduce_mean: bool = True,
) -> torch.Tensor:
	lat = srcs_perturbed[:, lat_col]
	lon = srcs_perturbed[:, lon_col]
	z = srcs_perturbed[:, 2]

	z_max = topo_model(lat, lon)

	above_surface = F.relu(z - z_max)
	below_floor = F.relu(z_min - z)

	violation_sec = (above_surface + below_floor) / v_scale
	per_item = weight * (violation_sec ** 2)
	return torch.mean(per_item) if reduce_mean else per_item


def estimate_optimal_batch_size(
	model, 
	avg_stations_per_event=20, 
	de_pop_size=40, 
	target_vram_fraction=0.7, 
	min_batch=50, 
	max_batch=2000
):
	"""
	Dynamically estimates maximum batch size based on available GPU VRAM.
	"""
	if not torch.cuda.is_available():
		return 100

	first_tensor = next(model.parameters(), None)
	if first_tensor is None:
		first_tensor = next(model.buffers(), None)

	device = first_tensor.device if first_tensor is not None else torch.device("cuda")
	if device.type == "cpu":
		# CPU Memory Fallback: Stick to smaller batch size to prevent CPU thread thrashing
		return 100

	total_vram = torch.cuda.get_device_properties(device).total_memory
	allocated_vram = torch.cuda.memory_allocated(device)
	free_vram = total_vram - allocated_vram

	# Budget allocation (e.g., target 70% of available memory to avoid OOM spikes)
	usable_vram_bytes = free_vram * target_vram_fraction

	# Estimate bytes per single event pair pass:
	# Forward pass: ~3 hidden layers with width 50 (fp32 = 4 bytes)
	# Plus intermediate repeat/norm operations and DE population dimension (P)
	bytes_per_eval = (avg_stations_per_event * de_pop_size) * (50 * 4 * 6) 
	
	# Calculate estimated batch capacity
	est_batch = int(usable_vram_bytes / bytes_per_eval)

	# Clamp bounds to safe limits
	optimal_batch = int(np.clip(est_batch, min_batch, max_batch))
	return optimal_batch


def maximize_bipartite_assignment(cat, srcs, ftrns1, ftrns2, temporal_win=10.0, spatial_win=75e3, verbose=True):
	if len(cat) == 0 or len(srcs) == 0:
		return np.empty((0, 2), dtype=int), np.empty((0, 4)), np.array([]), np.array([]), np.array([])

	cat_xyz = ftrns1(cat[:, 0:3])
	src_xyz = ftrns1(srcs[:, 0:3])

	tree_t = cKDTree(srcs[:, 3].reshape(-1, 1))
	tree_s = cKDTree(src_xyz)

	lp_t = tree_t.query_ball_point(cat[:, 3].reshape(-1, 1), r=temporal_win)
	lp_s = tree_s.query_ball_point(cat_xyz, r=spatial_win)

	edges_cat_to_srcs = [np.intersect1d(lp_t[j], lp_s[j], assume_unique=False) for j in range(cat.shape[0])]
	edges_cat_non_zero = np.where([len(e) > 0 for e in edges_cat_to_srcs])[0]

	if len(edges_cat_non_zero) == 0:
		return np.empty((0, 2), dtype=int), np.empty((0, 4)), np.array([]), np.array([]), np.array([])

	edges_cat_to_srcs = np.hstack([
		np.vstack([np.full(len(edges_cat_to_srcs[j]), j, dtype=int), edges_cat_to_srcs[j]])
		for j in edges_cat_non_zero
	])

	unique_cat_ind = np.unique(edges_cat_to_srcs[0])
	unique_src_ind = np.unique(edges_cat_to_srcs[1])
	nunique_cat = len(unique_cat_ind)
	nunique_src = len(unique_src_ind)

	temporal_diffs = cat[unique_cat_ind, 3:4] - srcs[unique_src_ind, 3:4].T
	spatial_diffs = np.linalg.norm(
		cat_xyz[unique_cat_ind, None, :] - src_xyz[None, unique_src_ind, :],
		axis=2,
	)

	valid_mask = (np.abs(temporal_diffs) <= temporal_win) & (spatial_diffs <= spatial_win)
	weights = np.zeros((nunique_cat, nunique_src), dtype=np.float64)
	weights[valid_mask] = (
		np.exp(-0.5 * (temporal_diffs[valid_mask] ** 2) / (temporal_win ** 2))
		* np.exp(-0.5 * (spatial_diffs[valid_mask] ** 2) / (spatial_win ** 2))
	)
	weights[weights < 0.01] = 0.0

	# Exact maximum-weight partial bipartite matching via padded Hungarian algorithm
	# Pad with dummy columns/rows of weight 0 so any pair with weight <= 0 stays unmatched
	n_tot = nunique_cat + nunique_src
	cost_padded = np.zeros((n_tot, n_tot), dtype=np.float64)
	cost_padded[:nunique_cat, :nunique_src] = -weights

	row_ind, col_ind = linear_sum_assignment(cost_padded)
	in_bounds = (row_ind < nunique_cat) & (col_ind < nunique_src)
	row_valid = row_ind[in_bounds]
	col_valid = col_ind[in_bounds]

	keep = weights[row_valid, col_valid] > 0.0
	if not np.any(keep):
		return np.empty((0, 2), dtype=int), np.empty((0, 4)), np.zeros((nunique_cat, nunique_src)), unique_cat_ind, unique_src_ind

	r_match = row_valid[keep]
	c_match = col_valid[keep]

	assignment_vectors = np.zeros((nunique_cat, nunique_src), dtype=np.float64)
	assignment_vectors[r_match, c_match] = 1.0

	results = np.column_stack([unique_cat_ind[r_match], unique_src_ind[c_match]])
	res = cat[results[:, 0], 0:4] - srcs[results[:, 1], 0:4]
	res[:, 1] = (res[:, 1] + 180.0) % 360.0 - 180.0  # Wrap longitude difference to [-180, 180]

	if verbose:
		for r_i, c_i in zip(r_match, c_match):
			print(f"temporal diff {temporal_diffs[r_i, c_i]:0.4f}")
			print(f"spatial diff {spatial_diffs[r_i, c_i]:0.4f}")

	return results, res, assignment_vectors, unique_cat_ind, unique_src_ind


def maximize_bipartite_assignment_wrapper(cat, srcs, ftrns1, ftrns2, temporal_win=10.0, spatial_win=75e3, verbose=True):
	"""
	Wrapper around maximize_bipartite_assignment that splits massive catalogs 
	into disconnected components to eliminate memory problems, maintaining perfect mathematical equivalence.
	"""
	# 1. Swiftly determine potential edge connections using your original KDTree logic
	tree_t = cKDTree(srcs[:, 3].reshape(-1, 1))
	tree_s = cKDTree(ftrns1(srcs[:, 0:3]))

	lp_t = tree_t.query_ball_point(cat[:, 3].reshape(-1, 1), r=temporal_win)
	lp_s = tree_s.query_ball_point(ftrns1(cat[:, 0:3]), r=spatial_win)

	edges_cat_to_srcs = [np.array(list(set(lp_t[j]).intersection(lp_s[j]))) for j in range(cat.shape[0])]
	edges_cat_non_zero = np.where(np.array([len(edges_cat_to_srcs[j]) for j in range(cat.shape[0])]) > 0)[0]

	if sum([len(edges_cat_to_srcs[j]) for j in range(cat.shape[0])]) == 0:
		return np.array([]), [], [], [], []

	edges = np.hstack([np.concatenate((j * np.ones(len(edges_cat_to_srcs[j])).reshape(1, -1), 
									   edges_cat_to_srcs[j].reshape(1, -1)), axis=0) 
					   for j in edges_cat_non_zero]).astype('int')
	
	cat_indices = edges[0, :]
	src_indices = edges[1, :]

	# 2. Build a sparse bipartite adjacency matrix to pull apart disconnected clusters
	num_cat = cat.shape[0]
	num_src = srcs.shape[0]
	
	# Offset src indices by num_cat to build a unified graph node list
	row = cat_indices
	col = src_indices + num_cat
	data = np.ones(len(cat_indices))
	
	total_nodes = num_cat + num_src
	adj_matrix = sp.coo_matrix((data, (row, col)), shape=(total_nodes, total_nodes))
	adj_matrix = adj_matrix + adj_matrix.T # Convert to undirected graph representation
	
	# Extract isolated sub-graphs
	num_components, labels = connected_components(csgraph=adj_matrix, directed=False, return_labels=True)
	
	if verbose:
		print(f"Bipartite graph broken down into {num_components} disconnected components.")

	# Containers to pile up the piecewise results
	global_results = []
	global_res = []

	# 3. Iterate through each isolated cluster
	for comp_id in range(num_components):
		comp_nodes = np.where(labels == comp_id)[0]
		
		# Isolate global component indices back into respective catalogs
		comp_cat_global_idx = comp_nodes[comp_nodes < num_cat]
		comp_src_global_idx = comp_nodes[comp_nodes >= num_cat] - num_cat
		
		# Skip if no matches are physically possible (e.g. cluster has only sources or only cats)
		if len(comp_cat_global_idx) == 0 or len(comp_src_global_idx) == 0:
			continue
			
		# Extract isolated subsets of your data arrays
		sub_cat = cat[comp_cat_global_idx]
		sub_src = srcs[comp_src_global_idx]
		
		# 4. Invoke your original function untouched on the micro-catalogs
		# Turn off verbose here to prevent severe console terminal output flood
		sub_matches, sub_res, *ext = maximize_bipartite_assignment(
			sub_cat, sub_src, ftrns1, ftrns2, 
			temporal_win=temporal_win, spatial_win=spatial_win, verbose=False
		)
		
		# 5. Map local returned indices cleanly back to their original global catalog positions
		if len(sub_matches) > 0:
			# sub_matches[:, 0] points to local indices in sub_cat -> map back via comp_cat_global_idx
			# sub_matches[:, 1] points to local indices in sub_src -> map back via comp_src_global_idx
			global_cat_mapped = comp_cat_global_idx[sub_matches[:, 0]]
			global_src_mapped = comp_src_global_idx[sub_matches[:, 1]]
			
			mapped_matches = np.stack([global_cat_mapped, global_src_mapped], axis=1)
			
			global_results.append(mapped_matches)
			global_res.append(sub_res)

	# 6. Reconstruct complete integrated results arrays
	if len(global_results) > 0:
		results = np.vstack(global_results)
		res = np.vstack(global_res)
	else:
		results, res = np.array([]), []

	# Note: assignment_vectors, unique_cat_ind, and unique_src_ind are usually not safe 
	# to stitch into simple global grids globally due to sizing disparities, but your 
	# main outputs (results, res) will match perfectly.
	return results, res


def competitive_assignment_sparse(w, sta_inds, cost, min_val=0.02, restrict=None, force_n_sources=None, verbose=False):
	if verbose:
		start_time = time.time()

	n_phases = len(w)
	n_srcs, n_arvs = w[0].shape
	sta_inds = np.asarray(sta_inds, dtype=np.int64)

	# 1. Harvest only valid candidate edges (w >= min_val)
	cand_p, cand_s, cand_a, cand_w = [], [], [], []
	for p in range(n_phases):
		s_idx, a_idx = np.where(w[p] >= min_val)
		if len(s_idx) > 0:
			cand_p.append(np.full(len(s_idx), p, dtype=np.int64))
			cand_s.append(s_idx.astype(np.int64))
			cand_a.append(a_idx.astype(np.int64))
			cand_w.append(w[p][s_idx, a_idx].astype(np.float64))

	if len(cand_w) == 0:
		return [], np.array([], dtype=np.int64)

	cand_p = np.concatenate(cand_p)
	cand_s = np.concatenate(cand_s)
	cand_a = np.concatenate(cand_a)
	cand_w = np.concatenate(cand_w)
	n_cand = len(cand_w)

	# Variables: [edge_vars (0 .. n_cand-1), source_active_vars (n_cand .. n_cand+n_srcs-1)]
	n_vars = n_cand + n_srcs
	c = np.empty(n_vars, dtype=np.float64)
	c[:n_cand] = -cand_w
	c[n_cand:] = float(cost)

	rows, cols, data = [], [], []
	b_upper = []
	row_idx = 0

	# Constraint 1: Each arrival assigned to <= 1 (source, phase) edge
	order_a = np.argsort(cand_a, kind="mergesort")
	a_sorted = cand_a[order_a]
	splits_a = np.flatnonzero(np.diff(a_sorted)) + 1
	for grp in np.split(order_a, splits_a):
		if len(grp) > 1:
			rows.append(np.full(len(grp), row_idx, dtype=np.int64))
			cols.append(grp)
			data.append(np.ones(len(grp), dtype=np.float64))
			b_upper.append(1.0)
			row_idx += 1

	# Constraint 2: Each (station, source, phase) has <= 1 assigned pick
	cand_st = sta_inds[cand_a]
	# Composite key for (station, source, phase)
	max_st = int(cand_st.max()) + 1
	ssp_key = (cand_st * n_srcs + cand_s) * n_phases + cand_p
	order_ssp = np.argsort(ssp_key, kind="mergesort")
	ssp_sorted = ssp_key[order_ssp]
	splits_ssp = np.flatnonzero(np.diff(ssp_sorted)) + 1
	for grp in np.split(order_ssp, splits_ssp):
		if len(grp) > 1:
			rows.append(np.full(len(grp), row_idx, dtype=np.int64))
			cols.append(grp)
			data.append(np.ones(len(grp), dtype=np.float64))
			b_upper.append(1.0)
			row_idx += 1

	# Constraint 3: Source activation trigger: sum_{e in s} x_e - |E_s| * y_s <= 0
	order_s = np.argsort(cand_s, kind="mergesort")
	s_sorted = cand_s[order_s]
	splits_s = np.flatnonzero(np.diff(s_sorted)) + 1
	for grp in np.split(order_s, splits_s):
		s_id = int(cand_s[grp[0]])
		k_edges = len(grp)
		rows.append(np.full(k_edges + 1, row_idx, dtype=np.int64))
		cols.append(np.append(grp, n_cand + s_id))
		data.append(np.append(np.ones(k_edges, dtype=np.float64), -float(k_edges)))
		b_upper.append(0.0)
		row_idx += 1

	# Optional Constraint 1: Mutual exclusion pairs (y_i + y_j <= 1)
	if restrict is not None and len(restrict) > 0:
		restrict_arr = np.asarray(restrict, dtype=np.int64)
		n_res = len(restrict_arr)
		r_rows = np.repeat(np.arange(row_idx, row_idx + n_res, dtype=np.int64), 2)
		r_cols = (n_cand + restrict_arr).reshape(-1)
		rows.append(r_rows)
		cols.append(r_cols)
		data.append(np.ones(2 * n_res, dtype=np.float64))
		b_upper.extend([1.0] * n_res)
		row_idx += n_res

	b_lower = np.full(row_idx, -np.inf, dtype=np.float64)

	# Optional Constraint 2: Exact active source count (sum y_s == force_n_sources)
	if force_n_sources is not None:
		rows.append(np.full(n_srcs, row_idx, dtype=np.int64))
		cols.append(np.arange(n_cand, n_cand + n_srcs, dtype=np.int64))
		data.append(np.ones(n_srcs, dtype=np.float64))
		b_upper.append(float(force_n_sources))
		b_lower = np.append(b_lower, float(force_n_sources))
		row_idx += 1

	A_sparse = sp.csc_matrix(
		(np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
		shape=(row_idx, n_vars),
	)
	constraints = LinearConstraint(A_sparse, b_lower, np.asarray(b_upper, dtype=np.float64))
	res = milp(
		c=c,
		integrality=np.ones(n_vars, dtype=np.float64),
		constraints=constraints,
		bounds=Bounds(0.0, 1.0),
	)
	assert res.success, f"MILP Optimization failed: {res.status} ({res.message})"

	solution = np.round(res.x)
	active_sources = np.where(solution[n_cand:] > 0.5)[0]
	active_edges = np.where(solution[:n_cand] > 0.5)[0]

	assignments = []
	for s in active_sources:
		s_edges = active_edges[cand_s[active_edges] == s]
		src_assignments = [
			cand_a[s_edges[cand_p[s_edges] == p]]
			for p in range(n_phases)
		]
		assignments.append(src_assignments)

	if verbose:
		print(f"Competitive assignment finished in {time.time() - start_time:.3f}s | active={len(active_sources)}")

	return assignments, active_sources


def competitive_assignment_split_fast(w, min_val=0.02):
	"""
	Exact closed-form replacement for competitive_assignment_split when b2=inf and cost=0:
	each arrival independently goes to the cluster (0 or 1) with maximum weight across phases.
	Returns (assignments, sources_active) matching the exact return format of competitive_assignment_split.
	"""
	n_phases = len(w)
	n_clusters, n_arvs = w[0].shape  # n_clusters == 2

	# Stack [n_phases, n_clusters, n_arvs] -> best (phase, cluster) per arrival
	w_stack = np.stack(w, axis=0)  # [P, C, A]
	flat_scores = w_stack.reshape(n_phases * n_clusters, n_arvs)
	best_flat = np.argmax(flat_scores, axis=0)
	best_val = flat_scores[best_flat, np.arange(n_arvs)]

	valid = best_val >= min_val
	best_p = best_flat // n_clusters
	best_c = best_flat % n_clusters

	sources_active = np.array([c for c in range(n_clusters) if np.any(valid & (best_c == c))], dtype=np.int64)
	assignments = [
		[np.where(valid & (best_c == c) & (best_p == p))[0] for p in range(n_phases)]
		for c in sources_active
	]
	return assignments, sources_active


def deduplicate_located_events(
	srcs_trv, srcs_refined, Picks_P, Picks_S, Picks_P_perm, Picks_S_perm,
	del_arv_p, del_arv_s, ftrns1, spatial_thresh_m, temporal_thresh_s
):
	"""
	Removes split/duplicate relocated events that converged onto the same hypocenter.
	Keeps the candidate with the highest pick count (tie-broken by detection likelihood).
	"""
	n = len(srcs_trv)
	if n <= 1:
		return np.arange(n, dtype=int)

	xyz_m = ftrns1(srcs_trv[:, 0:3])  # (N, 3) in meters
	t0_s = srcs_trv[:, 3]

	# Rank events best-first: total picks descending, then detection weight descending
	n_picks = np.array([len(Picks_P[i]) + len(Picks_S[i]) for i in range(n)])
	weights = srcs_refined[:, 4] if srcs_refined.shape[1] >= 5 else np.zeros(n)
	order = np.lexsort((-weights, -n_picks))

	keep_flags = np.ones(n, dtype=bool)
	for idx_pos in range(n):
		i = order[idx_pos]
		if not keep_flags[i]:
			continue
		for j in order[idx_pos + 1:]:
			if not keep_flags[j]:
				continue
			if abs(t0_s[i] - t0_s[j]) <= temporal_thresh_s:
				if np.linalg.norm(xyz_m[i] - xyz_m[j]) <= spatial_thresh_m:
					keep_flags[j] = False

	return np.where(keep_flags)[0]


def decompose_error_ellipsoid(cov_raw, scale_val1, scale_val2, scale_factor, dt0=np.nan):
	"""
	Decomposes 3x3 covariance matrix into 1D errors, geographic errors, 
	and full 3D rotated error ellipsoid.
	
	cov_raw: 3x3 spatial covariance in [deg^2, deg^2, m^2]
	scale_val1, scale_val2: meters per degree
	"""
	cov_raw = np.asarray(cov_raw, dtype=np.float64)
	diag_cov = np.diag(cov_raw) if cov_raw.shape == (3, 3) else np.array([-1.0])
	if cov_raw.shape != (3, 3) or np.any(~np.isfinite(cov_raw)) or np.any(diag_cov < 0):
		return {
			'sigma': np.nan, 'sigma_scaled': np.nan,
			'dxyz': np.array([np.nan, np.nan, np.nan]),
			'dxyz_scaled': np.array([np.nan, np.nan, np.nan]),
			'dgeo': np.array([np.nan, np.nan, np.nan]),
			'dgeo_scaled': np.array([np.nan, np.nan, np.nan]),
			'dt0': np.nan, 'dt0_scaled': np.nan,
			'ellip_axes': np.array([np.nan, np.nan, np.nan]),
			'ellip_axes_scaled': np.array([np.nan, np.nan, np.nan]),
			'ellip_vectors': np.full((3, 3), np.nan)
		}

	# 1. Standard 1D uncertainties
	cov_sym = 0.5 * (cov_raw + cov_raw.T)
	dlat_deg = np.sqrt(np.maximum(0, diag_cov[0]))
	dlon_deg = np.sqrt(np.maximum(0, diag_cov[1]))
	dz_m     = np.sqrt(np.maximum(0, diag_cov[2]))

	dgeo = np.array([dlat_deg, dlon_deg, dz_m])

	dx_m = dlat_deg * scale_val1
	dy_m = dlon_deg * scale_val2
	dxyz = np.array([dx_m, dy_m, dz_m])

	# 3D spatial norm (meters)
	sigma = np.linalg.norm(dxyz)

	# 2. Transform FULL 3x3 covariance matrix to meters^2 (preserves cross-correlations)
	S = np.diag([scale_val1, scale_val2, 1.0])
	cov_cart_m2 = S @ cov_sym @ S

	# 3. Principal Axes & Orientation Eigenvectors
	evals, evecs = np.linalg.eigh(cov_cart_m2)
	sort_idx = np.argsort(evals)[::-1]

	axes_lengths = np.sqrt(np.maximum(0, evals[sort_idx]))
	evecs = evecs[:, sort_idx]

	return {
		'sigma': sigma,
		'sigma_scaled': sigma * scale_factor,
		'dxyz': dxyz,
		'dxyz_scaled': dxyz * scale_factor,
		'dgeo': dgeo,
		'dgeo_scaled': dgeo * scale_factor,
		'dt0': dt0,
		'dt0_scaled': dt0 * scale_factor if np.isfinite(dt0) else np.nan,
		'ellip_axes': axes_lengths,
		'ellip_axes_scaled': axes_lengths * scale_factor,
		'ellip_vectors': evecs
	}


def check_matched_events(srcs_known, srcs, matches):
	if len(matches) > 0:
		res = srcs_known[matches[:, 0], 0:4] - srcs[matches[:, 1], 0:4]
		res[:, 1] = (res[:, 1] + 180.0) % 360.0 - 180.0  # Wrap longitude difference across +-180 deg

		n_match = len(matches)
		n_known = max(len(srcs_known), 1)
		n_det = max(len(srcs), 1)

		print("\nMatched events:")
		print(f"Recall: {n_match}/{len(srcs_known)} ({n_match / n_known:0.4f})")
		print(f"Precision: {n_match / n_det:0.4f}")
		print(f"Total events {len(srcs)} ({len(srcs) / n_known:0.3f} Ratio)")
		print("\nRes [mean] (lat, lon, depth_m, time_s): ")
		print(list(res.mean(0)))
		print("\nRes [median] (lat, lon, depth_m, time_s): ")
		print(list(np.median(res, axis = 0)))
		print("\nRes [std] (lat, lon, depth_m, time_s): ")
		print(list(res.std(0)))
	else:
		print(f"\nMatched events: 0/{len(srcs_known)} (0.0000) | Total detected: {len(srcs)}")


def safe_knn(
	x: torch.Tensor,
	y: torch.Tensor,
	k: int,
	oversample_factor: int = 2,
	high_precision: Optional[bool] = None,
) -> torch.Tensor:
	n_x, n_y = x.size(0), y.size(0)
	k_eff = min(int(k), n_x)
	if k_eff <= 0 or n_y == 0:
		return x.new_empty((2, 0), dtype=torch.long)

	if high_precision is None:
		high_precision = bool((x.abs().max() > 50.0) or (y.abs().max() > 50.0))

	if not high_precision and not (x.is_cuda and k_eff > 32):
		return knn(x, y, k=k_eff)

	def _exact_cdist_knn() -> torch.Tensor:
		x64 = x.double()
		origin = x64.mean(dim=0, keepdim=True)
		x_rel = (x64 - origin).float()
		chunk_y = max(1, 2_000_000 // max(n_x, 1))
		ctx_chunks = []
		for y0 in range(0, n_y, chunk_y):
			y1 = min(y0 + chunk_y, n_y)
			y_rel = (y[y0:y1].double() - origin).float()
			# d = torch.cdist(y_rel, x_rel, p=2)
			d = torch.cdist(y_rel, x_rel, p=2, compute_mode="donot_use_mm_for_euclid_dist")
			_, idx = torch.topk(d, k=k_eff, dim=1, largest=False, sorted=True)
			ctx_chunks.append(idx)
		best_ctx = torch.cat(ctx_chunks, dim=0).reshape(-1)
		best_qry = torch.arange(n_y, device=x.device).unsqueeze(1).expand(-1, k_eff).reshape(-1)
		return torch.stack((best_qry, best_ctx), dim=0)

	k_coarse = min(n_x, 32, k_eff * oversample_factor) if x.is_cuda else min(n_x, k_eff * oversample_factor)

	if (n_x * n_y <= 2_000_000) or (x.is_cuda and k_eff > 24):
		return _exact_cdist_knn()

	if k_coarse <= k_eff:
		return knn(x, y, k=k_eff)

	coarse_ei = knn(x, y, k=k_coarse)
	if coarse_ei.size(1) != n_y * k_coarse:
		return _exact_cdist_knn()

	qry_idx = coarse_ei[0].view(n_y, k_coarse)
	ctx_idx = coarse_ei[1].view(n_y, k_coarse)

	x64, y64 = x.double(), y.double()
	cand_x = x64[ctx_idx]
	local_mean = cand_x.mean(dim=1, keepdim=True)
	rel_x = (cand_x - local_mean).float()
	rel_y = (y64.unsqueeze(1) - local_mean).float()

	dist_sq = torch.sum((rel_x - rel_y).square(), dim=-1)
	_, topk_pos = torch.topk(dist_sq, k=k_eff, dim=1, largest=False, sorted=True)

	best_ctx = torch.gather(ctx_idx, 1, topk_pos).reshape(-1)
	best_qry = qry_idx[:, :k_eff].reshape(-1)
	return torch.stack((best_qry, best_ctx), dim=0)




##################################
####### TauP Travel Times ########
##################################


def _hydrostatic_ellipticity_and_grad(r_km: np.ndarray) -> tuple:
	"""
	Hydrostatic flattening epsilon(r) and r * d(epsilon)/dr inside Earth
	(matches surface WGS84_F, ~1/373 at CMB, ~1/411 at ICB).
	"""
	x = np.clip(np.asarray(r_km, dtype=np.float64) / R_EARTH_KM, 0.0, 1.0)
	eps = WGS84_F * (0.715 + 0.285 * (x * x))
	r_deps = WGS84_F * (0.570 * (x * x))
	return eps, r_deps


def compute_kg96_tau_from_arrival(arrival, z_src_km: float) -> tuple:
	"""
	First-order DG76/KG96 ellipticity coefficients (tau0, tau1, tau2) directly from
	an ObsPy TauP Arrival's ray path (depth, dist, time) in the strained-radius frame.
	Uses `c0 = (1+3cos2colat)/4`, `c1 = (sqrt(3)/2)sin(2colat)cos(az)`,
	`c2 = (sqrt(3)/2)sin^2(colat)cos(2az)`.
	"""
	deg = float(arrival.purist_distance)
	z_src = float(z_src_km)
	path = getattr(arrival, "path", None)

	if path is None or len(path) < 2:
		if deg < 1e-5 and z_src < 1e-5:
			return 0.0, 0.0, 0.0
		return float("nan"), float("nan"), float("nan")

	depths = np.asarray(path["depth"], dtype=np.float64)
	dists = np.asarray(path["dist"], dtype=np.float64)    # radians from source
	times = np.asarray(path["time"], dtype=np.float64)    # seconds along ray
	p_sec_rad = float(arrival.ray_param)                  # s/rad

	dr = -(depths[1:] - depths[:-1])                      # > 0 upgoing, < 0 downgoing
	dtheta = dists[1:] - dists[:-1]                       # >= 0 along ray
	dt_seg = times[1:] - times[:-1]
	r_mid = np.maximum(1.0, R_EARTH_KM - 0.5 * (depths[:-1] + depths[1:]))
	ds = np.hypot(dr, r_mid * dtheta)

	valid = (ds > 1e-12) & (dt_seg > 0.0) & np.isfinite(dt_seg)
	if not np.any(valid):
		if deg < 1e-5 and z_src < 1e-5:
			return 0.0, 0.0, 0.0
		return float("nan"), float("nan"), float("nan")

	dr_v = dr[valid]
	ds_v = ds[valid]
	dt_v = dt_seg[valid]
	r_v = r_mid[valid]
	theta_v = 0.5 * (dists[:-1][valid] + dists[1:][valid])

	cos_i = dr_v / ds_v
	sin_i = (r_v * dtheta[valid]) / ds_v

	eps_v, r_deps_v = _hydrostatic_ellipticity_and_grad(r_v)
	sigma_v = -(2.0 / 3.0) * eps_v
	a_iso = -(2.0 / 3.0) * (eps_v + r_deps_v * cos_i * cos_i)
	b_ang = sigma_v * sin_i * cos_i

	cos_t = np.cos(theta_v)
	sin_t = np.sin(theta_v)
	sin_2t = 2.0 * sin_t * cos_t
	cos_2t = cos_t * cos_t - sin_t * sin_t
	sqrt3 = np.sqrt(3.0)

	p20 = 0.5 * (3.0 * cos_t * cos_t - 1.0)
	p21 = 0.5 * sqrt3 * sin_2t
	p22 = 0.5 * sqrt3 * sin_t * sin_t

	dp20 = -1.5 * sin_2t
	dp21 = sqrt3 * cos_2t
	dp22 = 0.5 * sqrt3 * sin_2t

	tau0 = float(np.sum((a_iso * p20 + b_ang * dp20) * dt_v))
	tau1 = float(np.sum((a_iso * p21 + b_ang * dp21) * dt_v))
	tau2 = float(np.sum((a_iso * p22 + b_ang * dp22) * dt_v))

	# Fixed source-depth correction relative to the ellipsoidal free surface
	if z_src > 0.0:
		r_src = max(1.0, R_EARTH_KM - z_src)
		eps_s, _ = _hydrostatic_ellipticity_and_grad(np.array([r_src]))
		delta_r_corr = -(2.0 / 3.0) * (R_EARTH_KM * WGS84_F - r_src * float(eps_s[0]))
		dr0 = dr_v[0]
		if abs(dr0) > 1e-12:
			v_src = ds_v[0] / dt_v[0]
			sin_i0_sq = min(1.0, (p_sec_rad * v_src / r_src) ** 2)
			cos_i0 = np.sign(dr0) * np.sqrt(max(0.0, 1.0 - sin_i0_sq))
			tau0 -= float((cos_i0 / v_src) * delta_r_corr)

	return tau0, tau1, tau2



# ==============================================================================
# 2. ONE-TIME CACHE BUILDER (PARALLELIZED + FACTORED SLOWNESS s_eff)
# ==============================================================================
def _compute_depth_slice(z_km: float, dist_grid: np.ndarray, model_name: str, ph: str, taup_list: list):
	"""Worker function to compute one depth slice across all distances for a phase."""
	nd = len(dist_grid)
	t_col = np.full(nd, np.nan, dtype=np.float64)
	p_col = np.full(nd, np.nan, dtype=np.float32)
	tau0_col = np.full(nd, np.nan, dtype=np.float32)
	tau1_col = np.full(nd, np.nan, dtype=np.float32)
	tau2_col = np.full(nd, np.nan, dtype=np.float32)

	if ph in ("pP", "sP") and z_km < 1.0:
		return t_col, p_col, tau0_col, tau1_col, tau2_col

	model = TauPyModel(model=model_name)

	for idg, deg in enumerate(dist_grid):
		arrs = model.get_ray_paths(
			source_depth_in_km=float(z_km),
			distance_in_degree=float(deg),
			phase_list=taup_list,
		)
		if not arrs:
			continue
		valid_arrs = [a for a in arrs if np.isfinite(a.time) and np.isfinite(a.ray_param) and a.time >= 0.0]
		if not valid_arrs:
			continue
		best = min(valid_arrs, key=lambda a: a.time)
		t_col[idg] = float(best.time)
		p_col[idg] = float(best.ray_param)
		t0, t1, t2 = compute_kg96_tau_from_arrival(best, float(z_km))
		tau0_col[idg] = t0
		tau1_col[idg] = t1
		tau2_col[idg] = t2

	return t_col, p_col, tau0_col, tau1_col, tau2_col


def _build_stretched_grids(
	max_deg: float,
	max_depth_km: float,
	n_dist: int,
	n_depth: int,
	model_name: str,
	discontinuities_km=None,
):
	u = np.linspace(0.0, 1.0, max(int(n_dist), 20))
	dist_grid = float(max_deg) * (0.02 * u + 0.98 * (u ** 2.5))
	dist_grid[0] = 0.0
	dist_grid[-1] = float(max_deg)
	dist_grid = np.unique(dist_grid)

	v = np.linspace(0.0, 1.0, max(int(n_depth), 10))
	base_depth = float(max_depth_km) * (0.20 * v + 0.80 * (v ** 1.8))
	base_depth[0] = 0.0
	base_depth[-1] = float(max_depth_km)

	raw_discs = (
		_MODEL_DISCONTINUITIES_KM.get(str(model_name).lower(), ())
		if discontinuities_km is None
		else discontinuities_km
	)
	discs = [float(d) for d in raw_discs if 0.0 < float(d) < float(max_depth_km)]
	if discs:
		disc_arr = np.array(discs, dtype=np.float64)
		keep = np.all(np.abs(base_depth[:, None] - disc_arr[None, :]) > 0.15, axis=1)
		keep[0] = True
		keep[-1] = True
		depth_grid = np.unique(np.concatenate([base_depth[keep], disc_arr]))
	else:
		depth_grid = np.unique(base_depth)
	return dist_grid, depth_grid


def build_gpu_ready_taup_cache(
	cache_path,
	model_name="ak135",
	phases=("P", "S"),
	max_deg=95.0,
	max_depth_km=700.0,
	n_dist=450,
	n_depth=90,
	n_jobs=-1,
	force_rebuild=False,
	discontinuities_km=None,
	dist_grid=None,
	depth_grid=None,
):
	"""
	Builds a self-contained .npz cache storing factored chord slowness `s_{ph} = t_{ph} / R_chord`,
	ray parameter `p_{ph}` (s/rad), and DG76/KG96 ellipticity grids (`tau0_{ph}`, `tau1_{ph}`, `tau2_{ph}`).
	Depth grid stays in positive-down km (TauP native); runtime models convert at ingress.
	"""
	if not force_rebuild and os.path.exists(cache_path):
		return cache_path

	PHASE_GROUPS = {
		"P": ["p", "P", "Pg", "Pn", "Pdiff"],
		"S": ["s", "S", "Sg", "Sn", "Sdiff"],
		"pP": ["pP"],
		"sP": ["sP"],
		"PcP": ["PcP"],
		"ScP": ["ScP"],
		"PP": ["PP"],
		"PKiKP": ["PKiKP"],
		"PKIKP": ["PKIKP"],
	}

	print(f"[INFO] Building factored-slowness TauP+DG76 cache ({TAUP_CACHE_SCHEMA}) at {cache_path} (parallel={HAS_JOBLIB})...")
	model = TauPyModel(model=model_name)
	vmod = model.model.s_mod.v_mod
	vp0 = _eval_vel_scalar(vmod, 0.0, "P")
	vs0 = _eval_vel_scalar(vmod, 0.0, "S")

	# dist_grid, depth_grid = _build_stretched_grids(max_deg, max_depth_km, n_dist, n_depth, model_name)

	if dist_grid is None or depth_grid is None:
		dg, zg = _build_stretched_grids(
			max_deg, max_depth_km, n_dist, n_depth, model_name,
			discontinuities_km=discontinuities_km,
		)
		dist_grid = dg if dist_grid is None else np.asarray(dist_grid, dtype=np.float64)
		depth_grid = zg if depth_grid is None else np.asarray(depth_grid, dtype=np.float64)
	else:
		dist_grid = np.asarray(dist_grid, dtype=np.float64)
		depth_grid = np.asarray(depth_grid, dtype=np.float64)

	nd, nz = len(dist_grid), len(depth_grid)
	DEG_2D, DEP_2D = np.meshgrid(dist_grid, depth_grid, indexing="ij")
	CHORD_2D = _spherical_chord_km_np(DEG_2D, DEP_2D)

	save_dict = {
		"dist_grid": dist_grid.astype(np.float32),
		"depth_grid": depth_grid.astype(np.float32),
		"vp0": np.array(vp0, dtype=np.float32),
		"vs0": np.array(vs0, dtype=np.float32),
		"factored_slowness": np.array(True),
		"ellip_schema": np.array(TAUP_CACHE_SCHEMA),
		"model_name": np.array(str(model_name)),
		"phases": np.array(list(phases)),
		"max_deg": np.array(float(max_deg), dtype=np.float32),
		"max_depth_km": np.array(float(max_depth_km), dtype=np.float32),
	}

	for ph in phases:
		taup_list = PHASE_GROUPS.get(ph, [ph])
		if HAS_JOBLIB and n_jobs != 1:
			slices = Parallel(n_jobs=n_jobs)(
				delayed(_compute_depth_slice)(float(z_km), dist_grid, model_name, ph, taup_list)
				for z_km in depth_grid
			)
		else:
			slices = [
				_compute_depth_slice(float(z_km), dist_grid, model_name, ph, taup_list)
				for z_km in depth_grid
			]

		t_arr = np.column_stack([s[0] for s in slices])
		p_arr = np.column_stack([s[1] for s in slices])
		tau0 = np.column_stack([s[2] for s in slices])
		tau1 = np.column_stack([s[3] for s in slices])
		tau2 = np.column_stack([s[4] for s in slices])

		s_eff = np.full((nd, nz), np.nan, dtype=np.float32)
		pos_mask = np.isfinite(t_arr) & (CHORD_2D > 1e-8)
		s_eff[pos_mask] = (t_arr[pos_mask] / CHORD_2D[pos_mask]).astype(np.float32)

		if ph in ("P", "S") and dist_grid[0] == 0.0 and depth_grid[0] == 0.0:
			v_surf = vs0 if ph == "S" else vp0
			if v_surf > 0.0:
				s_eff[0, 0] = np.float32(1.0 / v_surf)
			if not np.isfinite(p_arr[0, 0]):
				p_arr[0, 0] = np.float32(0.0)
			tau0[0, 0] = np.float32(0.0)
			tau1[0, 0] = np.float32(0.0)
			tau2[0, 0] = np.float32(0.0)

		n_valid = int(np.sum(np.isfinite(s_eff)))
		n_tau_bad = int(np.sum(np.isfinite(s_eff) & ~np.isfinite(tau0)))
		t0_rng = (float(np.nanmin(tau0)), float(np.nanmax(tau0))) if np.any(np.isfinite(tau0)) else (0.0, 0.0)
		t1_rng = (float(np.nanmin(tau1)), float(np.nanmax(tau1))) if np.any(np.isfinite(tau1)) else (0.0, 0.0)
		t2_rng = (float(np.nanmin(tau2)), float(np.nanmax(tau2))) if np.any(np.isfinite(tau2)) else (0.0, 0.0)

		save_dict[f"s_{ph}"] = s_eff
		save_dict[f"p_{ph}"] = p_arr
		save_dict[f"tau0_{ph}"] = tau0
		save_dict[f"tau1_{ph}"] = tau1
		save_dict[f"tau2_{ph}"] = tau2
		print(
			f"  -> {ph:<6}: {n_valid}/{nd * nz} valid | missing_tau={n_tau_bad} "
			f"| tau0=[{t0_rng[0]:.2f}, {t0_rng[1]:.2f}] tau1=[{t1_rng[0]:.2f}, {t1_rng[1]:.2f}] "
			f"tau2=[{t2_rng[0]:.2f}, {t2_rng[1]:.2f}]"
		)

	abs_path = os.path.abspath(cache_path)
	os.makedirs(os.path.dirname(abs_path), exist_ok=True)
	tmp_path = f"{abs_path}.tmp.{os.getpid()}.npz"
	try:
		np.savez_compressed(tmp_path, **save_dict)
		os.replace(tmp_path, abs_path)
	finally:
		if os.path.exists(tmp_path):
			os.remove(tmp_path)
	return cache_path



# ==============================================================================
# 3. PYTORCH GPU INTERPOLATION & DIFFERENTIABLE TAUP MODEL
# ==============================================================================
def _coord_to_norm_idx(q: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
	N = grid.shape[0]
	q_contig = q.contiguous()
	idx = (torch.bucketize(q_contig, grid) - 1).clamp(0, N - 2)
	g0, g1 = grid[idx], grid[idx + 1]
	frac = (q - g0) / (g1 - g0).clamp_min(1e-12)
	cont_idx = (idx.to(q.dtype) + frac).clamp(0.0, float(N - 1))
	return 2.0 * (cont_idx / float(N - 1)) - 1.0



def _sample_grid_catmull_rom(
	grid_tensor: torch.Tensor,
	q_x: torch.Tensor,
	grid_x: torch.Tensor,
	q_y: torch.Tensor,
	grid_y: torch.Tensor,
) -> torch.Tensor:
	"""
	C1-smooth non-uniform bicubic Hermite (coordinate-aware Catmull-Rom) interpolation
	on strictly ascending 1D axes (grid_x, grid_y).
	grid_tensor: (1, C, Ny, Nx) -> Returns: (N_pts, C)
	"""
	Nx = grid_x.shape[0]
	Ny = grid_y.shape[0]
	qx = q_x.contiguous()
	qy = q_y.contiguous()

	ix = (torch.bucketize(qx, grid_x) - 1).clamp(0, Nx - 2)
	iy = (torch.bucketize(qy, grid_y) - 1).clamp(0, Ny - 2)

	def _axis_weights(q, g, idx, N):
		xm1 = (idx - 1).clamp(0, N - 1)
		x0 = idx
		xp1 = idx + 1
		xp2 = (idx + 2).clamp(0, N - 1)

		h = (g[xp1] - g[x0]).clamp_min(1e-12)
		t = ((q - g[x0]) / h).clamp(0.0, 1.0)
		t2 = t * t
		t3 = t2 * t

		h00 = 2.0 * t3 - 3.0 * t2 + 1.0
		h10 = t3 - 2.0 * t2 + t
		h01 = -2.0 * t3 + 3.0 * t2
		h11 = t3 - t2

		a = h / (g[xp1] - g[xm1]).clamp_min(1e-12)
		b = h / (g[xp2] - g[x0]).clamp_min(1e-12)

		return (xm1, x0, xp1, xp2), (-h10 * a, h00 - h11 * b, h01 + h10 * a, h11 * b)

	xs, wx = _axis_weights(qx, grid_x, ix, Nx)
	ys, wy = _axis_weights(qy, grid_y, iy, Ny)

	grid_2d = grid_tensor.squeeze(0)  # (C, Ny, Nx)
	out = 0.0
	for j in range(4):
		row_acc = 0.0
		for i in range(4):
			row_acc = row_acc + wx[i].unsqueeze(0) * grid_2d[:, ys[j], xs[i]]
		out = out + wy[j].unsqueeze(0) * row_acc

	return out.T


def _norm_model_id(name: str) -> str:
	s = str(name)
	return os.path.abspath(s) if (os.path.sep in s or s.endswith(".npz")) else s.lower()


def build_associator_trv_models(
	model_type="taup",
	primary_cache_path="taup_primary_95deg.npz",
	auto_build_cache=True,
	force_rebuild=False,
	taup_model_name="ak135",
	phases=("P", "S"),
	max_deg=95.0,
	max_depth_km=700.0,
	n_dist=450,
	n_depth=90,
	discontinuities_km=None,
	num_stations=0,
	device=None,
	nan_fill=None,
	# PINN-specific kwargs
	path_to_file=None,
	ftrns1_diff=None,
	ftrns2_diff=None,
	vel_model_ver=None,
	locs_corr=None,
	corrs=None,
	use_physics_informed=True,
):
	"""
	Unified loader returning `(base_model, trv, trv_pairwise, trv_pairwise1, device)`.
	Pass `None` for `taup_model_name`, `phases`, `max_deg`, or `max_depth_km` to skip
	constraining that metadata field when loading prebuilt caches from a bank.
	In `taup` mode, `trv_pairwise1` aliases `trv_pairwise` (not a `(fn, model)` tuple).
	"""

	from updated_module import DifferentiableTauPModel, TauPAllPairsAdapter, TauPPairwiseAdapter

	if device is None:
		device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	if model_type.lower() == "taup":
		phases_req = None if phases is None else tuple(phases)
		if force_rebuild or (auto_build_cache and not os.path.exists(primary_cache_path)):
			if any(v is None for v in (taup_model_name, phases_req, max_deg, max_depth_km)):
				raise ValueError(
					"Cannot auto-build TauP cache with None in taup_model_name/phases/max_deg/max_depth_km."
				)
			build_gpu_ready_taup_cache(
				cache_path=primary_cache_path,
				model_name=taup_model_name,
				phases=phases_req,
				max_deg=max_deg,
				max_depth_km=max_depth_km,
				n_dist=n_dist,
				n_depth=n_depth,
				force_rebuild=force_rebuild,
				discontinuities_km=discontinuities_km,
			)

		with np.load(primary_cache_path, allow_pickle=False) as z:
			schema = str(z["ellip_schema"].item()) if "ellip_schema" in z else None
			cached_model = str(z["model_name"].item()) if "model_name" in z else None
			cached_max_deg = float(z["max_deg"].item()) if "max_deg" in z else None
			cached_max_depth = float(z["max_depth_km"].item()) if "max_depth_km" in z else None
			cached_phases = tuple(str(p) for p in z["phases"]) if "phases" in z else None

		if schema != TAUP_CACHE_SCHEMA:
			raise ValueError(
				f"Stale TauP cache {primary_cache_path} (ellip_schema={schema!r}, expected {TAUP_CACHE_SCHEMA!r}). "
				"Rebuild with force_rebuild=True."
			)
		if taup_model_name is not None and (
			cached_model is None or _norm_model_id(cached_model) != _norm_model_id(taup_model_name)
		):
			raise ValueError(
				f"TauP cache {primary_cache_path} built for model={cached_model!r}, expected {taup_model_name!r}."
			)
		if max_deg is not None and (
			cached_max_deg is None or abs(cached_max_deg - float(max_deg)) > 1e-3
		):
			raise ValueError(
				f"TauP cache {primary_cache_path} has max_deg={cached_max_deg}, expected {max_deg}."
			)
		if max_depth_km is not None and (
			cached_max_depth is None or abs(cached_max_depth - float(max_depth_km)) > 1e-3
		):
			raise ValueError(
				f"TauP cache {primary_cache_path} has max_depth_km={cached_max_depth}, expected {max_depth_km}."
			)
		if phases_req is not None and (cached_phases is None or cached_phases != phases_req):
			raise ValueError(
				f"TauP cache {primary_cache_path} has phases={cached_phases}, expected {phases_req}."
			)

		eff_phases = cached_phases if phases_req is None else phases_req
		if eff_phases is None:
			raise ValueError(f"TauP cache {primary_cache_path} missing 'phases' metadata.")

		base_model = DifferentiableTauPModel(
			primary_cache_path,
			phases=eff_phases,
			num_stations=num_stations,
			return_valid_mask=False,
		).to(device).eval()

		trv = TauPAllPairsAdapter(base_model, nan_fill=nan_fill).to(device).eval()
		trv_pairwise = TauPPairwiseAdapter(base_model, nan_fill=nan_fill).to(device).eval()
		trv_pairwise1 = trv_pairwise
		return base_model, trv, trv_pairwise, trv_pairwise1, device

	elif model_type.lower() == "pinn":
		trv = load_travel_time_neural_network(
			path_to_file, ftrns1_diff, ftrns2_diff, vel_model_ver,
			locs_corr=locs_corr, corrs=corrs,
			use_physics_informed=use_physics_informed, device=device,
		)
		trv_pairwise = load_travel_time_neural_network(
			path_to_file, ftrns1_diff, ftrns2_diff, vel_model_ver,
			locs_corr=locs_corr, corrs=corrs, method="direct",
			use_physics_informed=use_physics_informed, device=device,
		)
		trv_pairwise1 = load_travel_time_neural_network(
			path_to_file, ftrns1_diff, ftrns2_diff, vel_model_ver,
			locs_corr=locs_corr, corrs=corrs, method="direct",
			use_physics_informed=use_physics_informed, return_model=True, device=device,
		)
		return None, trv, trv_pairwise, trv_pairwise1, device

	else:
		raise ValueError(f"Unknown model_type: {model_type}")



##################################
######## Training Losses #########
##################################


class GaussianDiceLoss(nn.Module):
	def __init__(self, smooth=1e-5):
		super().__init__()
		self.smooth = smooth

	def forward(self, pred, target):
		pred = F.relu(pred.float())
		target = target.float()

		if target.numel() == 0:
			return pred.sum() * 0.0

		target_sq_sum = target.square().sum()

		if target_sq_sum < 1e-8:
			return pred.sum() * 0.0

		intersection = (pred * target).sum()
		pred_sq_sum = pred.square().sum()

		dice = (
			2.0 * intersection + self.smooth
		) / (
			pred_sq_sum + target_sq_sum + self.smooth
		)

		return 1.0 - dice


# class EMAMassCharbonnierLoss(nn.Module):
# 	def __init__(
# 		self,
# 		peak_boost=10.0,
# 		momentum=0.001,
# 		eps=1e-4,
# 		default_mass=0.1, # 1.0
# 		min_mass=1e-5, # 0.01
# 		device='cuda',

# 		# ------------------------------------------------------------
# 		# Foreground / background balancing
# 		# ------------------------------------------------------------
# 		foreground_weight=1.0,
# 		background_weight=5.0, # 0.1
# 		foreground_threshold=0.01,
# 		empty_batch_weight=1.0,

# 		# ------------------------------------------------------------
# 		# EMA normalization
# 		# ------------------------------------------------------------
# 		normalize_by_ema=True,

# 		# If True, update EMA mass from every microbatch, including
# 		# completely empty/background-only microbatches.
# 		#
# 		# Recommended for measuring the actual dataset/query
# 		# distribution.
# 		# ------------------------------------------------------------
# 		ema_include_empty=False, # True
# 		initialize_mass = True,
# 		initialize_mass_buffer = 30,
# 		loss_name = 'base'

# 	):
# 		super().__init__()

# 		self.peak_boost = peak_boost
# 		self.momentum = momentum
# 		self.eps = eps
# 		self.min_mass = min_mass

# 		self.foreground_weight = foreground_weight
# 		self.background_weight = background_weight
# 		self.foreground_threshold = foreground_threshold
# 		self.empty_batch_weight = empty_batch_weight

# 		self.normalize_by_ema = normalize_by_ema
# 		self.ema_include_empty = ema_include_empty
# 		self.initialize_mass = initialize_mass
# 		self.initialize_mass_buffer = initialize_mass_buffer
# 		self.mass_buffer = []
# 		self.loss_name = loss_name

# 		# ============================================================
# 		# EMA statistics
# 		# ============================================================

# 		# Average target mass per query.
# 		self.register_buffer(
# 			"running_target_mass",
# 			torch.tensor(
# 				default_mass,
# 				dtype=torch.float32,
# 				device=device,
# 			)
# 		)

# 		# Fraction of elements which contain meaningful Gaussian
# 		# signal.
# 		self.register_buffer(
# 			"running_fg_fraction",
# 			torch.tensor(
# 				0.0,
# 				dtype=torch.float32,
# 				device=device,
# 			)
# 		)

# 		# Running foreground loss.
# 		self.register_buffer(
# 			"running_fg_loss",
# 			torch.tensor(
# 				0.0,
# 				dtype=torch.float32,
# 				device=device,
# 			)
# 		)

# 		# Running background loss.
# 		self.register_buffer(
# 			"running_bg_loss",
# 			torch.tensor(
# 				0.0,
# 				dtype=torch.float32,
# 				device=device,
# 			)
# 		)

# 		# Temporary P statistics for association EMA update.
# 		self._pending_assoc_mass = None
# 		self._pending_assoc_fg_fraction = None

# 		# Registered default fallback values (in case warm-up hasn't finished)
# 		self.register_buffer("N_ref_picks", torch.tensor(100.0))
# 		self.register_buffer("min_sta_ref", torch.tensor(30.0))

# 	def _ema_update(self, buffer, value):
# 		"""
# 		Update EMA buffers safely using copy_().
# 		Only warmup/buffer initialization applies to running_target_mass.
# 		"""
# 		with torch.no_grad():
# 			val = value.detach()

# 			# 1. Warmup logic ONLY applies to running_target_mass
# 			if buffer is self.running_target_mass and self.initialize_mass:
# 				self.mass_buffer.append(val)

# 				if len(self.mass_buffer) == 1:
# 					buffer.copy_(val)
# 					return
# 				elif len(self.mass_buffer) >= self.initialize_mass_buffer:
# 					# Set initial mass to the average of the first N non-empty micro-batches
# 					stacked_mass = torch.stack(self.mass_buffer)
# 					buffer.copy_(stacked_mass.mean())
# 					self.initialize_mass = False
# 					self.mass_buffer.clear() # Clear list to free GPU/host memory
# 					print(f"Finished initializing target mass: {buffer.item():.5f} ({self.loss_name}) \n")
# 					return
# 				else:
# 					# Use a faster learning rate during initial warmup
# 					scale_momentum = 5.0
# 			else:
# 				scale_momentum = 1.0

# 			# 2. Compute out-of-place and copy into buffer
# 			m = scale_momentum * self.momentum
# 			updated_val = (1.0 - m) * buffer + m * val
# 			buffer.copy_(updated_val)

# 	def forward(
# 		self,
# 		pred,
# 		target,
# 		sample_weight=None,
# 		apply_peak_weight=True,
# 		update_ema=False,

# 		# ------------------------------------------------------------
# 		# Per-call controls
# 		# ------------------------------------------------------------
# 		apply_normalize=True,
# 		apply_fg_bg_balance=True,

# 		# None, "P", or "S"
# 		ema_group=None,
# 		peak_reference=None
# 	):
# 		pred = pred.float()
# 		target = target.float()

# 		# ============================================================
# 		# Empty masked tensor
# 		# ============================================================

# 		if target.numel() == 0:

# 			# If S arrives without a usable S target but P was stored,
# 			# update the association EMA from P.
# 			if (
# 				self.training
# 				and update_ema
# 				and ema_group == "S"
# 				and self._pending_assoc_mass is not None
# 			):
# 				self._ema_update(
# 					self.running_target_mass,
# 					self._pending_assoc_mass,
# 				)

# 				if self._pending_assoc_fg_fraction is not None:
# 					self._ema_update(
# 						self.running_fg_fraction,
# 						self._pending_assoc_fg_fraction,
# 					)

# 				self._pending_assoc_mass = None
# 				self._pending_assoc_fg_fraction = None

# 			return pred.sum() * 0.0

# 		# ============================================================
# 		# Sanity checks
# 		# ============================================================

# 		if not torch.isfinite(pred).all():
# 			raise RuntimeError(
# 				"EMAMassCharbonnierLoss: "
# 				"pred contains NaN or Inf"
# 			)

# 		if not torch.isfinite(target).all():
# 			raise RuntimeError(
# 				"EMAMassCharbonnierLoss: "
# 				"target contains NaN or Inf"
# 			)

# 		# ============================================================
# 		# Peak weighting
# 		# ============================================================

# 		target_abs = target.abs()

# 		if apply_peak_weight:

# 			if peak_reference is None:
# 				peak_reference = target_abs
# 			else:
# 				peak_reference = peak_reference.abs()

# 			weight_map = (
# 				1.0
# 				+ (self.peak_boost - 1.0) * peak_reference
# 			)

# 		else:

# 			weight_map = torch.ones_like(target)

# 		# ============================================================
# 		# External weighting
# 		# ============================================================

# 		if sample_weight is not None:

# 			sample_weight = (
# 				sample_weight.float().view_as(target)
# 			)

# 			if not torch.isfinite(sample_weight).all():
# 				raise RuntimeError(
# 					"EMAMassCharbonnierLoss: "
# 					"sample_weight contains NaN or Inf"
# 				)

# 			if (sample_weight < 0).any():
# 				raise RuntimeError(
# 					"EMAMassCharbonnierLoss: "
# 					"sample_weight contains negative values"
# 				)

# 			weight_map = weight_map * sample_weight

# 		# ============================================================
# 		# Charbonnier
# 		# ============================================================

# 		diff = pred - target

# 		pointwise_loss = torch.sqrt(
# 			weight_map * diff.square()
# 			+ self.eps ** 2
# 		) - self.eps

# 		# ============================================================
# 		# Foreground / background classification
# 		# ============================================================

# 		foreground = (
# 			target_abs > self.foreground_threshold
# 		)

# 		background = ~foreground

# 		has_foreground = foreground.any()

# 		# ============================================================
# 		# Dataset statistics
# 		# ============================================================

# 		## Previous mass estimate
# 		# batch_size = target.shape[0]

# 		# # Average target mass per sample/query.
# 		# current_mass = (
# 		# 	target_abs.sum() / batch_size
# 		# )

# 		# batch_size = target.shape[0]

# 		# Average target mass per sample/query.
# 		current_mass = target_abs.mean() # (
# 			# target_abs.mean() # / batch_size
# 		# )


# 		# Fraction of individual target elements containing
# 		# meaningful Gaussian signal.
# 		current_fg_fraction = (
# 			foreground.float().mean()
# 		)

# 		if not torch.isfinite(current_mass):
# 			raise RuntimeError(
# 				"EMAMassCharbonnierLoss: "
# 				f"current target mass is non-finite: {current_mass}"
# 			)

# 		if not torch.isfinite(current_fg_fraction):
# 			raise RuntimeError(
# 				"EMAMassCharbonnierLoss: "
# 				"current foreground fraction is non-finite"
# 			)

# 		# ============================================================
# 		# Calculate FG / BG losses
# 		# ============================================================

# 		if foreground.any():

# 			foreground_loss = (
# 				pointwise_loss[foreground].mean()
# 			)

# 		else:

# 			foreground_loss = (
# 				pointwise_loss.new_zeros(())
# 			)

# 		if background.any():

# 			background_loss = (
# 				pointwise_loss[background].mean()
# 			)

# 		else:

# 			background_loss = (
# 				pointwise_loss.new_zeros(())
# 			)

# 		# ============================================================
# 		# Update EMA statistics
# 		# ============================================================

# 		if self.training and update_ema:

# 			# --------------------------------------------------------
# 			# Association P
# 			# --------------------------------------------------------

# 			if ema_group == "P":

# 				self._pending_assoc_mass = (
# 					current_mass.detach()
# 				)

# 				self._pending_assoc_fg_fraction = (
# 					current_fg_fraction.detach()
# 				)

# 			# --------------------------------------------------------
# 			# Association S
# 			# --------------------------------------------------------

# 			elif ema_group == "S":

# 				s_mass = current_mass.detach()
# 				s_fg_fraction = current_fg_fraction.detach()

# 				if self._pending_assoc_mass is not None:
# 					p_mass = self._pending_assoc_mass
# 					combined_mass = (
# 						p_mass + s_mass
# 					) / 2.0
# 					self._pending_assoc_mass = None

# 				else:
# 					combined_mass = s_mass

# 				if self._pending_assoc_fg_fraction is not None:
# 					p_fg_fraction = (
# 						self._pending_assoc_fg_fraction
# 					)
# 					combined_fg_fraction = (
# 						p_fg_fraction
# 						+ s_fg_fraction
# 					) / 2.0

# 					self._pending_assoc_fg_fraction = None

# 				else:
# 					combined_fg_fraction = s_fg_fraction
				
# 				self._ema_update(
# 					self.running_target_mass,
# 					combined_mass,
# 				)
# 				self._ema_update(
# 					self.running_fg_fraction,
# 					combined_fg_fraction,
# 				)

# 			# --------------------------------------------------------
# 			# Ordinary source loss
# 			# --------------------------------------------------------
# 			elif ema_group is None:

# 				# Recommended: include zero/background-only batches.
# 				if self.ema_include_empty:
# 					self._ema_update(
# 						self.running_target_mass,
# 						current_mass,
# 					)
# 					self._ema_update(
# 						self.running_fg_fraction,
# 						current_fg_fraction,
# 					)

# 				else:

# 					# Old behavior: ignore effectively empty batches.
# 					if current_mass > 0.001:
# 						self._ema_update(
# 							self.running_target_mass,
# 							current_mass,
# 						)
# 						self._ema_update(
# 							self.running_fg_fraction,
# 							current_fg_fraction,
# 						)

# 			# --------------------------------------------------------
# 			# Loss diagnostics
# 			# --------------------------------------------------------
# 			self._ema_update(
# 				self.running_fg_loss,
# 				foreground_loss,
# 			)

# 			self._ema_update(
# 				self.running_bg_loss,
# 				background_loss,
# 			)

# 		# ============================================================
# 		# Loss construction
# 		# ============================================================
# 		if apply_fg_bg_balance:
# 			if has_foreground:
# 				loss = (
# 					self.foreground_weight * foreground_loss
# 					+ self.background_weight * background_loss
# 				)

# 			else:
# 				loss = (
# 					self.empty_batch_weight
# 					* self.background_weight
# 					* background_loss
# 				)

# 			if self.normalize_by_ema and apply_normalize:
# 				norm_mass = (
# 					self.running_target_mass
# 					.clamp_min(self.min_mass)
# 				)
# 				loss = loss / norm_mass

# 		else:

# 			# ========================================================
# 			# Unbalanced / ordinary loss path
# 			#
# 			# Used for auxiliary objectives such as hard negatives
# 			# and relative loss.
# 			# ========================================================
# 			loss = pointwise_loss.mean()

# 			# Optional normalization is still available, but the
# 			# caller normally sets apply_normalize=False for these
# 			# auxiliary objectives.
# 			if (
# 				self.normalize_by_ema
# 				and apply_normalize
# 			):

# 				norm_mass = (
# 					self.running_target_mass
# 					.clamp_min(self.min_mass)
# 				)

# 				loss = loss / norm_mass

# 		return loss



class EMAMassCharbonnierLoss(nn.Module):
	def __init__(
		self,
		peak_boost=10.0,
		momentum=0.001,
		eps=1e-4,
		default_mass=0.1,
		min_mass=1e-5,
		device="cuda",
		foreground_weight=1.0,
		background_weight=5.0,
		foreground_threshold=0.01,
		empty_batch_weight=1.0,
		normalize_by_ema=True,
		ema_include_empty=False,
		initialize_mass=True,
		initialize_mass_buffer=30,
		loss_name="base",
	):
		super().__init__()
		self.peak_boost = peak_boost
		self.momentum = momentum
		self.eps = eps
		self.min_mass = min_mass
		self.foreground_weight = foreground_weight
		self.background_weight = background_weight
		self.foreground_threshold = foreground_threshold
		self.empty_batch_weight = empty_batch_weight
		self.normalize_by_ema = normalize_by_ema
		self.ema_include_empty = ema_include_empty
		self.initialize_mass = initialize_mass
		self.initialize_mass_buffer = initialize_mass_buffer
		self.loss_name = loss_name
		self.mass_buffer = []

		self.register_buffer("running_target_mass", torch.tensor(default_mass, dtype=torch.float32, device=device))
		self.register_buffer("running_fg_fraction", torch.tensor(0.0, dtype=torch.float32, device=device))
		self.register_buffer("running_fg_loss", torch.tensor(0.0, dtype=torch.float32, device=device))
		self.register_buffer("running_bg_loss", torch.tensor(0.0, dtype=torch.float32, device=device))
		self.register_buffer("N_ref_picks", torch.tensor(100.0))
		self.register_buffer("min_sta_ref", torch.tensor(30.0))

		self._pending_assoc_mass = None
		self._pending_assoc_fg_fraction = None

	def _ema_update(self, buffer, value):
		with torch.no_grad():
			val = value.detach()
			scale_momentum = 1.0
			if buffer is self.running_target_mass and self.initialize_mass:
				self.mass_buffer.append(val)
				if len(self.mass_buffer) == 1:
					buffer.copy_(val)
					return
				if len(self.mass_buffer) >= self.initialize_mass_buffer:
					buffer.copy_(torch.stack(self.mass_buffer).mean())
					self.initialize_mass = False
					self.mass_buffer.clear()
					print(f"Finished initializing target mass: {buffer.item():.5f} ({self.loss_name})\n")
					return
				scale_momentum = 5.0
			m = scale_momentum * self.momentum
			buffer.copy_((1.0 - m) * buffer + m * val)

	def _flush_assoc_ema(self, s_mass=None, s_fg_fraction=None):
		p_mass, p_fg = self._pending_assoc_mass, self._pending_assoc_fg_fraction
		self._pending_assoc_mass = None
		self._pending_assoc_fg_fraction = None
		if s_mass is None:
			if p_mass is None:
				return
			self._ema_update(self.running_target_mass, p_mass)
			if p_fg is not None:
				self._ema_update(self.running_fg_fraction, p_fg)
		else:
			mass = s_mass if p_mass is None else 0.5 * (p_mass + s_mass)
			fg = s_fg_fraction if p_fg is None else 0.5 * (p_fg + s_fg_fraction)
			self._ema_update(self.running_target_mass, mass)
			self._ema_update(self.running_fg_fraction, fg)

	def forward(
		self,
		pred,
		target,
		sample_weight=None,
		apply_peak_weight=True,
		update_ema=False,
		apply_normalize=True,
		apply_fg_bg_balance=True,
		ema_group=None,
		peak_reference=None,
	):
		pred = pred.float()
		target = target.float()

		if target.numel() == 0:
			if self.training and update_ema and ema_group == "S":
				self._flush_assoc_ema()
			return pred.sum() * 0.0

		if not torch.isfinite(pred).all():
			raise RuntimeError("EMAMassCharbonnierLoss: pred contains NaN or Inf")
		if not torch.isfinite(target).all():
			raise RuntimeError("EMAMassCharbonnierLoss: target contains NaN or Inf")

		target_abs = target.abs()
		if apply_peak_weight:
			ref = target_abs if peak_reference is None else peak_reference.abs()
			weight_map = 1.0 + (self.peak_boost - 1.0) * ref
		else:
			weight_map = torch.ones_like(target)

		if sample_weight is not None:
			sw = sample_weight.float().view_as(target)
			if not torch.isfinite(sw).all():
				raise RuntimeError("EMAMassCharbonnierLoss: sample_weight contains NaN or Inf")
			if (sw < 0).any():
				raise RuntimeError("EMAMassCharbonnierLoss: sample_weight contains negative values")
			weight_map = weight_map * sw

		pointwise = torch.sqrt(weight_map * (pred - target).square() + self.eps ** 2) - self.eps

		fg = target_abs > self.foreground_threshold
		bg = ~fg
		has_fg = fg.any()

		current_mass = target_abs.mean()
		current_fg_fraction = fg.float().mean()
		if not torch.isfinite(current_mass):
			raise RuntimeError(f"EMAMassCharbonnierLoss: current target mass is non-finite: {current_mass}")
		if not torch.isfinite(current_fg_fraction):
			raise RuntimeError("EMAMassCharbonnierLoss: current foreground fraction is non-finite")

		fg_loss = pointwise[fg].mean() if has_fg else pointwise.new_zeros(())
		bg_loss = pointwise[bg].mean() if bg.any() else pointwise.new_zeros(())

		if self.training and update_ema:
			if ema_group == "P":
				self._pending_assoc_mass = current_mass.detach()
				self._pending_assoc_fg_fraction = current_fg_fraction.detach()
			elif ema_group == "S":
				self._flush_assoc_ema(current_mass.detach(), current_fg_fraction.detach())
			# Swap `current_mass > 0.001` for `has_fg` if you want sparse FPS batches included in EMA
			# elif ema_group is None and (self.ema_include_empty or current_mass > 0.001):
			#     self._ema_update(self.running_target_mass, current_mass)
			#     self._ema_update(self.running_fg_fraction, current_fg_fraction)

			elif ema_group is None and (self.ema_include_empty or has_fg):
				self._ema_update(self.running_target_mass, current_mass)
				self._ema_update(self.running_fg_fraction, current_fg_fraction)

			self._ema_update(self.running_fg_loss, fg_loss)
			self._ema_update(self.running_bg_loss, bg_loss)

		if apply_fg_bg_balance:
			if has_fg:
				loss = self.foreground_weight * fg_loss + self.background_weight * bg_loss
			else:
				loss = self.empty_batch_weight * self.background_weight * bg_loss
		else:
			loss = pointwise.mean()

		if self.normalize_by_ema and apply_normalize:
			loss = loss / self.running_target_mass.clamp_min(self.min_mass)
		return loss


class LossLogger:
	def __init__(self, alpha=0.95):
		self.alpha = alpha
		self._accum_sums = defaultdict(float)
		self._accum_counts = defaultdict(int)
		self.ema_dict = {}

	def update(self, losses_dict: dict):
		for name, loss in losses_dict.items():
			if loss is None:
				continue
			if isinstance(loss, torch.Tensor):
				val = loss.detach().mean().item()
			else:
				val = float(loss)

			if not math.isfinite(val):
				continue

			self._accum_sums[name] += val
			self._accum_counts[name] += 1

	def step(self) -> dict:
		step_means = {}
		for name, total_sum in self._accum_sums.items():
			count = self._accum_counts[name]
			mean_val = total_sum / max(1, count)
			step_means[name] = mean_val

			if name not in self.ema_dict:
				self.ema_dict[name] = mean_val
			else:
				self.ema_dict[name] = self.alpha * self.ema_dict[name] + (1.0 - self.alpha) * mean_val

		self._accum_sums.clear()
		self._accum_counts.clear()
		return step_means

	def get_ema(self) -> dict:
		return dict(self.ema_dict)

	# --- ADD THESE TWO METHODS FOR SAVING / LOADING ---
	def state_dict(self) -> dict:
		"""Returns internal EMA state and accumulation state for checkpointing."""
		return {
			'alpha': self.alpha,
			'ema_dict': self.ema_dict,
			'accum_sums': dict(self._accum_sums),
			'accum_counts': dict(self._accum_counts),
		}

	def load_state_dict(self, state_dict: dict):
		"""Restores state from a saved checkpoint."""
		self.alpha = state_dict.get('alpha', self.alpha)
		self.ema_dict = state_dict.get('ema_dict', {})

		self._accum_sums = defaultdict(float, state_dict.get('accum_sums', {}))
		self._accum_counts = defaultdict(int, state_dict.get('accum_counts', {}))

	def log_grad_norms(
		self,
		weighted_losses: dict,
		params,
		prefix: str = "grad_norm/",
		max_alloc_gb: float = 12.0,
		min_free_gb: float = 8.0,
		) -> dict:
		"""
		VRAM-safe per-loss gradient-norm diagnostic.
		Uses retain_graph=True so it must be called BEFORE loss.backward().
		Skips cleanly when current VRAM usage is too high for checkpoint recomputation.
		"""
		params = [p for p in params if p.requires_grad]
		norms = {}
		if not params:
			return norms

		if torch.cuda.is_available():
			dev = params[0].device
			if dev.type == "cuda":
				alloc_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)
				free_bytes, _total_bytes = torch.cuda.mem_get_info(dev)
				free_gb = free_bytes / (1024 ** 3)
				if (alloc_gb > max_alloc_gb) or (free_gb < min_free_gb):
					return norms

		for name, term in weighted_losses.items():
			if term is None or not torch.is_tensor(term) or not term.requires_grad:
				continue
			grads = None
			try:
				grads = torch.autograd.grad(
					term,
					params,
					retain_graph=True,
					allow_unused=True,
				)
				sq_sum = 0.0
				for g in grads:
					if g is not None:
						sq_sum += g.detach().float().square().sum().item()
				norms[f"{prefix}{name}"] = float(sq_sum ** 0.5)
			except torch.cuda.OutOfMemoryError:
				if grads is not None:
					del grads
					grads = None
				if torch.cuda.is_available():
					torch.cuda.empty_cache()
				break
			finally:
				if grads is not None:
					del grads

		if norms:
			self.update(norms)
		return norms


