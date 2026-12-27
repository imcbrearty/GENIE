
from __future__ import annotations

from imports import *
from updated_utils import *
from updated_graph_utils import *
from updated_module import DifferentiableTauPModel
from updated_module import LatLonSurfaceGrid


_UNSET = object()


SRC_QUERY_RATIOS = {"tight": 0.28, "shoulder": 0.18, "gap": 0.12, "hard_neg": 0.18, "bg": 0.24}
ASSOC_QUERY_RATIOS = {"tight": 0.50, "shoulder": 0.17, "gap": 0.13, "hard_neg": 0.15, "bg": 0.05}


class _LazyModelCache:
    def __init__(self, max_items: int = 4, device: str = "cpu"):
        self.max_items = max_items
        self.device = device
        self._cache = OrderedDict()

    def get(self, path: str, loader_fn):
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        if self.max_items <= 0:
            return loader_fn(path)
        # Evict oldest BEFORE loading the new item so we never hold max_items + 1
        while len(self._cache) >= self.max_items:
            self._cache.popitem(last=False)
        obj = loader_fn(path)
        self._cache[path] = obj
        return obj


def seed_dataloader_worker(worker_id: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# (If you also want more far-field background arrivals whenever TauP stays finite past max_src_sta_dist_km, 
# you can relax the max_src_sta_dist_km clamp on dist_thresh in idx_lg — as long as out_p / out_s 
# above stay in place and you watch P_day size on dense networks. Leaving dist_thresh clamped 
# still spills the fade tail slightly past max_src_sta_dist_km safely.)


## Antimeridian or near pole issue, and events in the before or after window boundaries



def _earth_params(a=WGS84_A, e=WGS84_E, use_spherical=None):
    if use_spherical is None:
        use_spherical = float(e) == 0.0
    if use_spherical:
        return 6371e3, 6371e3, 0.0, True
    a_f = float(a)
    e_f = float(e)
    b_f = a_f * float(np.sqrt(1.0 - e_f * e_f))
    return a_f, b_f, e_f, False


def _wrap_or_reflect_lon(lon_arr, lon_range, is_global_lon=None):
    """Exact lon wrapping/reflection extracted from perturb_wgs84 (handles antimeridian)."""
    lon_arr = np.asarray(lon_arr, dtype=np.float64)
    dlon = float(dlon_diff(lon_range))
    wrap_global = (dlon >= 360.0 - 1e-9) if is_global_lon is None else bool(is_global_lon)
    if wrap_global:
        return (lon_arr + 180.0) % 360.0 - 180.0
    lon0 = float(lon_range[0])
    lon_rel = (lon_arr - lon0) % 360.0
    lon_rel = np.where(lon_rel > 0.5 * (360.0 + dlon), lon_rel - 360.0, lon_rel)
    return ((lon0 + reflect_bounds(lon_rel, 0.0, dlon)) + 180.0) % 360.0 - 180.0


def _wgs84_radii(lat_deg, a_f, e_f):
    e2 = e_f * e_f
    sin_lat = np.sin(np.deg2rad(lat_deg))
    w2 = 1.0 - e2 * sin_lat * sin_lat
    w = np.sqrt(w2)
    return a_f * (1.0 - e2) / (w2 * w), a_f / w  # M, N


def _sample_equal_vol_z_wgs84(u, lat_deg, z_lo, z_max, a=WGS84_A, e=WGS84_E, use_spherical=None):
    """Exact equal-volume depth along the WGS84 normal matching compute_shell_volume_m3."""
    a_f, _, e_f, _ = _earth_params(a=a, e=e, use_spherical=use_spherical)
    u_a, lat_a, zlo_a, zhi_a = np.broadcast_arrays(
        np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0),
        np.asarray(lat_deg, dtype=np.float64),
        np.asarray(z_lo, dtype=np.float64),
        np.asarray(z_max, dtype=np.float64),
    )
    M, N = _wgs84_radii(lat_a, a_f, e_f)
    dz = np.maximum(0.0, zhi_a - zlo_a)
    m0 = np.maximum(1.0, M + zlo_a)
    n0 = np.maximum(1.0, N + zlo_a)
    c1, c2, c3 = m0 * n0, 0.5 * (m0 + n0), 1.0 / 3.0
    target = u_a * dz * (c1 + dz * (c2 + c3 * dz))

    t = u_a * dz
    for _ in range(4):
        f = t * (c1 + t * (c2 + c3 * t)) - target
        fp = np.maximum(1.0, (m0 + t) * (n0 + t))
        t = np.clip(t - f / fp, 0.0, dz)
    return np.where(dz > 0.0, zlo_a + t, zlo_a)


def _enu_offset_and_bound(
    base_lla,
    dE_m,
    dN_m,
    dU_m,
    lat_range,
    lon_range,
    depth_range,
    is_global_lon=None,
    depth_floor_fn=None,
    a=WGS84_A,
    e=WGS84_E,
    use_spherical=None,
):
    """
    Generalized perturb_wgs84 using build_local_enu_basis on the zero-altitude ellipsoid
    surface (pole-safe, exact WGS84 normal matching get_warped_metric_space).
    """
    n = len(base_lla)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)

    a_f, b_f, e_f, _ = _earth_params(a=a, e=e, use_spherical=use_spherical)
    base_lla = np.asarray(base_lla, dtype=np.float64)
    dE = np.broadcast_to(np.asarray(dE_m, dtype=np.float64), (n,))
    dN = np.broadcast_to(np.asarray(dN_m, dtype=np.float64), (n,))
    dU = np.broadcast_to(np.asarray(dU_m, dtype=np.float64), (n,))

    lla_surf = np.column_stack((base_lla[:, 0], base_lla[:, 1], np.zeros(n, dtype=np.float64)))
    east, north, _ = build_local_enu_basis(lla2ecef(lla_surf, a=a_f, e=e_f), a=a_f, b=b_f)

    ecef_base = lla2ecef(base_lla, a=a_f, e=e_f)
    lla_pert = ecef2lla(ecef_base + dE[:, None] * east + dN[:, None] * north, a=a_f, e=e_f)

    lat_lo, lat_hi = float(min(lat_range)), float(max(lat_range))
    new_lat = reflect_bounds(lla_pert[:, 0], lat_lo, lat_hi)
    new_lon = _wrap_or_reflect_lon(lla_pert[:, 1], lon_range, is_global_lon=is_global_lon)

    d_lo_global, d_hi_global = float(min(depth_range)), float(max(depth_range))
    base_z = base_lla[:, 2].copy()
    if depth_floor_fn is not None:
        z_floor = eval_depth_floor_m(np.column_stack((new_lat, new_lon)), depth_floor_fn)
        d_lo_local = np.clip(z_floor, d_lo_global, d_hi_global)
        base_z = np.clip(base_z, d_lo_local, d_hi_global)
    else:
        d_lo_local = d_lo_global

    new_depth = reflect_bounds(base_z + dU, d_lo_local, d_hi_global)
    return np.column_stack((new_lat, new_lon, new_depth))


def _signed_box_margin_m(lat, lon, lat_range, lon_range, a=WGS84_A, e=WGS84_E, use_spherical=None):
    """Signed horizontal distance (m) to box edge on WGS84 (positive inside, negative outside)."""
    a_f, _, e_f, _ = _earth_params(a=a, e=e, use_spherical=use_spherical)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    M, N = _wgs84_radii(lat, a_f, e_f)

    lat_lo, lat_hi = float(min(lat_range)), float(max(lat_range))
    d_s = np.full_like(lat, np.inf) if lat_lo <= -89.9 else np.deg2rad(lat - lat_lo) * M
    d_n = np.full_like(lat, np.inf) if lat_hi >= 89.9 else np.deg2rad(lat_hi - lat) * M
    lat_margin = np.minimum(d_s, d_n)

    dlon_span = float(dlon_diff(lon_range))
    if dlon_span >= 360.0 - 1e-9:
        lon_margin = np.full_like(lat, np.inf)
    else:
        lon_mid = float(lon_range[0]) + 0.5 * dlon_span
        dlon_off = (lon - lon_mid + 180.0) % 360.0 - 180.0
        cos_lat = np.maximum(np.cos(np.deg2rad(lat)), 1e-3)
        lon_margin = np.deg2rad(0.5 * dlon_span - np.abs(dlon_off)) * N * cos_lat

    return np.minimum(lat_margin, lon_margin)


def _ring_area_ratio_and_sample(
    n,
    lat_range,
    lon_range,
    lat_range_ext,
    lon_range_ext,
    depth_range,
    win_dur,
    a=WGS84_A,
    e=WGS84_E,
    use_spherical=None,
):
    """Exact WGS84 equal-area decomposition & sampling of B_ext \\ B_int via _sample_uniform_box."""
    a_f, _, e_f, use_sph = _earth_params(a=a, e=e, use_spherical=use_spherical)
    lat_e0, lat_e1 = float(min(lat_range_ext)), float(max(lat_range_ext))
    lat_i0 = float(np.clip(min(lat_range), lat_e0, lat_e1))
    lat_i1 = float(np.clip(max(lat_range), lat_i0, lat_e1))

    lon_i_span = float(dlon_diff(lon_range))
    lon_e_span = float(dlon_diff(lon_range_ext))
    lon_i0, lon_e0 = float(lon_range[0]), float(lon_range_ext[0])

    if lon_i_span >= 360.0 - 1e-9:
        d_w = d_e = 0.0
        w_lon0 = e_lon0 = lon_e0
    elif lon_e_span >= 360.0 - 1e-9:
        d_w, d_e = 0.0, max(0.0, 360.0 - lon_i_span)
        w_lon0, e_lon0 = lon_e0, lon_i0 + lon_i_span
    else:
        raw_dw = (lon_i0 - lon_e0) % 360.0
        d_w = 0.0 if raw_dw >= 360.0 - 1e-9 else min(raw_dw, max(0.0, lon_e_span - lon_i_span))
        d_e = max(0.0, lon_e_span - d_w - lon_i_span)
        w_lon0, e_lon0 = lon_e0, lon_e0 + d_w + lon_i_span

    def _lat_area(la, lb):
        if lb <= la:
            return 0.0
        if use_sph:
            return abs(float(np.sin(np.deg2rad(lb)) - np.sin(np.deg2rad(la))))
        return abs(float(get_wgs84_area_val(lb) - get_wgs84_area_val(la)))

    strips = [
        (lat_e0, lat_i0, lon_e0, lon_e_span),  # south
        (lat_i1, lat_e1, lon_e0, lon_e_span),  # north
        (lat_i0, lat_i1, w_lon0, d_w),         # west
        (lat_i0, lat_i1, e_lon0, d_e),         # east
    ]
    areas = np.array([_lat_area(la, lb) * max(0.0, sp) for la, lb, _, sp in strips], dtype=np.float64)
    area_in = _lat_area(lat_i0, lat_i1) * lon_i_span
    ring_area_ratio = float(areas.sum()) / max(area_in, 1e-12)

    if n <= 0 or areas.sum() <= 1e-12:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), ring_area_ratio

    chosen = np.random.choice(4, size=n, p=areas / areas.sum())
    lat_out = np.empty(n, dtype=np.float64)
    lon_out = np.empty(n, dtype=np.float64)
    for k, (la, lb, l0, lsp) in enumerate(strips):
        m = chosen == k
        if np.any(m) and lb > la and lsp > 1e-9:
            l_rng = (
                (-180.0, 180.0)
                if lsp >= 360.0 - 1e-9
                else (((l0 + 180.0) % 360.0 - 180.0), ((l0 + lsp + 180.0) % 360.0 - 180.0))
            )
            s_lat, s_lon, _, _ = _sample_uniform_box(
                int(m.sum()),
                lat_range=(la, lb),
                lon_range=l_rng,
                depth_range=depth_range,
                win_dur=win_dur,
                depth_floor_fn=None,
                equal_volume=True,
                a=a_f,
                e=e_f,
            )
            lat_out[m] = s_lat
            lon_out[m] = s_lon
    return lat_out, lon_out, ring_area_ratio


def _to_warped_4d_norm(lla_t, src_kernel_warped_m, src_t_kernel, depth_boost, use_spherical=False):
    """Exact unit-kernel 4D coords reusing get_warped_metric_space (matches compute_source_labels_warped)."""
    if len(lla_t) == 0:
        return np.empty((0, 4), dtype=np.float64)
    kw = float(src_kernel_warped_m)
    st = float(src_t_kernel)
    return get_warped_metric_space(
        x_grid=np.asarray(lla_t, dtype=np.float64),
        depth_boost=float(depth_boost),
        scale_t=kw / st,
        scale_val=kw,
        return_physical_units=True,
        use_spherical=bool(use_spherical),
    ) / kw




def synthesize_domain_catalog(
    trv_fn,
    locs_lla: np.ndarray,
    locs_cart: np.ndarray,
    lat_range: tuple,
    lon_range: tuple,
    lat_range_ext: tuple,
    lon_range_ext: tuple,
    depth_range: tuple,
    max_src_sta_dist_km: float,
    win_dur: float,
    src_x_kernel_m: float,
    src_t_kernel: float,
    ftrns1,
    ftrns2,
    duration_mult: float = 4.0,
    total_bias: float = 0.04,
    use_travel_time_noise: bool = True,
    target_ev_per_day_range: tuple = (10.0, 4000.0),
    target_false_per_sta_day_range: tuple = (10.0, 6000.0),
    drop_pick_range: tuple = (0.05, 0.35),
    s_extra_range: tuple = (0.0, 0.25),
    coda_rate: float = 0.03,
    perturb_phase: tuple = (0.0, 0.15),
    min_picks: float = 5.0,
    min_sta: float = 3.0,
    max_spikes_per_day: float = 20.0,
    spike_prob: float = 0.5,
    aftershock_rate: float = 0.15,
    shallow_frac: float = 0.20,
    shallow_depth_m: float = 35e3,
    depth_floor_fn=None,
    # --- Optional balancing & WGS84 controls (safe defaults) ---
    src_depth_kernel_m: float = None,
    ext_ring_frac_range: tuple = (0.15, 0.50),
    p_empty_window: float = 0.05,
    max_n_src: int = 800,
    false_corr_prob: float = 0.88,
    false_corr_sigma: float = 0.22,
    anchor_mass_alpha: float = 0.75,
    guard_band_kernels: float = 2.5,
    pre_pad_s: float = None,
    a: float = WGS84_A,
    e: float = WGS84_E,
    use_spherical: bool = None,
    return_meta: bool = False,
):
    SEC_PER_DAY = 86400.0
    a_f, _, e_f, use_sph = _earth_params(a=a, e=e, use_spherical=use_spherical)
    n_sta = len(locs_lla)
    # duration = float(max(win_dur * duration_mult, 120.0))
    duration = float(max(win_dur * duration_mult, 2.0 * win_dur, 10.0 * src_t_kernel))

    src_x_kernel_km = max(1e-4, float(src_x_kernel_m) / 1000.0)

    if src_depth_kernel_m is None:
        src_depth_kernel_m = float(src_x_kernel_m)
    guard_band_m = max(0.0, float(guard_band_kernels) * float(src_x_kernel_m))
    z_min, z_max = float(min(depth_range)), float(max(depth_range))

    # Adaptive spatial scale from station footprint (no 20 km floor)
    min_diam_km = min(2.0 * max_src_sta_dist_km, max(0.05, 4.0 * src_x_kernel_km))
    if n_sta >= 2:
        pts_km = locs_cart / 1000.0
        span_km = float(np.linalg.norm(pts_km.max(axis=0) - pts_km.min(axis=0)))
        domain_diam_km = float(np.clip(span_km, min_diam_km, 2.0 * max_src_sta_dist_km))
    else:
        domain_diam_km = min(200.0, max_src_sta_dist_km)

    # Proportional dist_lo / dist_hi (never exceed max_src_sta_dist_km)
    dist_lo = min(0.5 * max_src_sta_dist_km, max(0.5 * src_x_kernel_km, 0.15 * domain_diam_km))
    dist_hi = min(
        max_src_sta_dist_km,
        max(dist_lo + max(0.5 * src_x_kernel_km, 0.10 * max_src_sta_dist_km), 0.90 * domain_diam_km),
    )

    # count_kernel_m = float(np.clip(0.1 * src_x_kernel_m, 250.0, 5000.0))
    count_kernel_fraction = 0.025
    count_kernel_m = max(1.0, count_kernel_fraction * float(src_x_kernel_m))
    # coda_win = (0.5 * src_t_kernel, max(5.0, 4.0 * src_t_kernel))
    # coda_win = (0.5 * src_t_kernel, 4.0 * src_t_kernel)
    coda_win = (0.5 * src_t_kernel, 4.0 * src_t_kernel)

    # Hoist sta_mass for anchor_sta, small-moveout survival, and Step 5
    if n_sta > 0:
        tree_stas = cKDTree(locs_cart)
        lp_radius = tree_stas.query_ball_point(locs_cart, r=3.0 * count_kernel_m)
        sta_mass = np.array([
            1.0 / max(
                1e-6,
                float(np.exp(-0.5 * (np.linalg.norm(locs_cart[nbrs] - locs_cart[j], axis=1) / count_kernel_m) ** 2).sum()),
            )
            for j, nbrs in enumerate(lp_radius)
        ], dtype=np.float64)
        sta_anchor_p = sta_mass ** float(anchor_mass_alpha)
        sta_anchor_p /= sta_anchor_p.sum()
    else:
        tree_stas = None
        sta_mass = np.empty(0, dtype=np.float64)
        sta_anchor_p = np.empty(0, dtype=np.float64)

    # Smooth 1D envelope & quiet stretch
    n_bins = 128
    t_edges = np.linspace(0.0, duration, n_bins + 1)
    k_bins = np.linspace(-3.0, 3.0, 25)
    gauss_k = np.exp(-0.5 * k_bins ** 2)
    gauss_k /= gauss_k.sum()

    w_bins = max(1, int(n_bins * np.random.uniform(0.05, 0.10)))
    s_bin = int(np.random.randint(0, n_bins - w_bins + 1))
    quiet_bin_slice = (s_bin, s_bin + w_bins)
    quiet_t0, quiet_t1 = float(t_edges[s_bin]), float(t_edges[s_bin + w_bins])

    def _sample_corr_times(n_total, t_min=0.0, t_max=duration, quiet_interval=None):
        if n_total <= 0 or t_max <= t_min:
            return np.empty(0, dtype=np.float64)
        edges = np.linspace(t_min, t_max, n_bins + 1)
        dt = (t_max - t_min) / n_bins
        env = np.convolve(np.random.randn(n_bins), gauss_k, mode="same")
        env = (env - env.min()) / max(env.max() - env.min(), 1e-8)
        probs = 0.15 + env
        if quiet_interval is not None:
            qb0, qb1 = quiet_interval
            probs[qb0:qb1] *= 0.02
        probs /= probs.sum()
        bins = np.random.choice(n_bins, size=n_total, p=probs)
        return np.sort(edges[bins] + np.random.uniform(0.0, dt, size=n_total))

    # 1. Correlated log-rates + explicit empty-window probability + pre-pad for cold start
    log_ev_lo = np.log(max(float(target_ev_per_day_range[0]), 1e-3))
    log_ev_hi = np.log(max(float(target_ev_per_day_range[1]), 1e-3))
    log_f_lo = np.log(max(float(target_false_per_sta_day_range[0]), 1e-3))
    log_f_hi = np.log(max(float(target_false_per_sta_day_range[1]), 1e-3))

    u_ev = float(np.random.uniform(0.0, 1.0))
    target_ev_per_day = float(np.exp(log_ev_lo + u_ev * (log_ev_hi - log_ev_lo)))

    if np.random.rand() < false_corr_prob:
        u_f = float(reflect_bounds(u_ev + np.random.normal(0.0, false_corr_sigma), 0.0, 1.0))
    else:
        u_f = float(np.random.uniform(0.0, 1.0))
    target_false_per_sta_day = float(np.exp(log_f_lo + u_f * (log_f_hi - log_f_lo)))

    event_rate = target_ev_per_day / SEC_PER_DAY
    is_forced_empty = bool(np.random.rand() < p_empty_window)

    if pre_pad_s is None:
        pre_pad = float(np.clip(max_src_sta_dist_km / 3.5, 0.0, max(win_dur, 0.5 * duration)))
    else:
        pre_pad = float(max(0.0, pre_pad_s))

    # Query ring area ratio once (WGS84 exact via get_wgs84_area_val)
    _, _, ring_area_ratio = _ring_area_ratio_and_sample(
        0, lat_range, lon_range, lat_range_ext, lon_range_ext, depth_range, duration, a=a_f, e=e_f, use_spherical=use_sph
    )

    if is_forced_empty:
        n_int_main = n_int_pre = n_ext_ring = 0
    else:
        n_int_main = int(np.random.poisson(duration * event_rate))
        n_int_pre = int(np.random.poisson(pre_pad * event_rate)) if pre_pad > 0.0 else 0
        if ring_area_ratio <= 1e-12:
            n_ext_ring = 0
        else:
            base_frac = float(np.random.uniform(ext_ring_frac_range[0], ext_ring_frac_range[1]))
            scaled_frac = min(base_frac, max(0.05, 1.5 * ring_area_ratio))
            lam_ext = (n_int_main + n_int_pre) * scaled_frac
            if lam_ext == 0.0 and np.random.rand() < 0.5:
                lam_ext = (duration + pre_pad) * event_rate * scaled_frac
            n_ext_ring = int(np.random.poisson(lam_ext))

    total_raw = n_int_main + n_int_pre + n_ext_ring
    if max_n_src is not None and total_raw > max_n_src:
        cap = int(max_n_src)
        sc = float(cap) / float(total_raw)
        had_pre = n_int_pre > 0
        had_ext = (n_ext_ring > 0) and (ring_area_ratio > 1e-12)
        n_int_main = min(cap, int(round(n_int_main * sc)))
        n_int_pre = min(cap - n_int_main, int(round(n_int_pre * sc))) if had_pre else 0
        if had_ext:
            n_ext_ring = max(0, cap - n_int_main - n_int_pre)
        else:
            n_ext_ring = 0
            n_int_main += max(0, cap - n_int_main - n_int_pre)

    n_int_all = n_int_main + n_int_pre
    n_src = n_int_all + n_ext_ring

    drop_p = float(np.random.uniform(drop_pick_range[0], drop_pick_range[1]))
    s_extra = float(np.random.uniform(s_extra_range[0], s_extra_range[1]))
    keep_p = max(1e-4, 1.0 - drop_p)
    keep_s = max(1e-4, 1.0 - float(np.clip(drop_p + s_extra, 0.0, 0.90)))
    p_false_is_p = keep_p / (keep_p + keep_s)
    p_false_is_s = 1.0 - p_false_is_p

    if n_src > 0 and n_sta > 0:
        # Interior coordinates via existing _sample_uniform_box (depth overwritten after 1a)
        int_lat, int_lon, _, _ = _sample_uniform_box(
            n_int_all,
            lat_range=lat_range,
            lon_range=lon_range,
            depth_range=depth_range,
            win_dur=duration,
            depth_floor_fn=None,
            equal_volume=True,
            a=a_f,
            e=e_f,
        )
        int_t_pre = _sample_corr_times(n_int_pre, t_min=-pre_pad, t_max=0.0) if n_int_pre > 0 else np.empty(0)
        int_t_main = _sample_corr_times(n_int_main, t_min=0.0, t_max=duration)
        int_t = np.concatenate([int_t_pre, int_t_main])

        # 1a. Station-anchored interior events (17.5% tight + 12.5% mid-halo, reweighted by sta_mass)
        n_near_tot = int(round(0.30 * n_int_all))
        if n_near_tot > 0 and n_sta >= 2:
            n_tight = int(round((0.175 / 0.30) * n_near_tot))
            near_idx = np.random.choice(n_int_all, size=n_near_tot, replace=False)
            anchor_sta = np.random.choice(n_sta, size=n_near_tot, replace=True, p=sta_anchor_p)

            k_nbr = min(n_sta, 4)
            nbr_dists, _ = tree_stas.query(locs_cart[anchor_sta], k=k_nbr)
            local_scale_m = np.maximum(nbr_dists[:, -1], 0.5 * src_x_kernel_m)

            rad_mult = np.empty(n_near_tot, dtype=np.float64)
            rad_mult[:n_tight] = np.random.uniform(0.1, 1.5, size=n_tight)
            rad_mult[n_tight:] = np.random.uniform(1.5, 4.0, size=n_near_tot - n_tight)

            # 2D horizontal step around anchor station (depth drawn strictly above floor in 1c)
            ang = np.random.uniform(0.0, 2.0 * np.pi, size=n_near_tot)
            rad_m = rad_mult * local_scale_m
            near_lla = _enu_offset_and_bound(
                locs_lla[anchor_sta],
                dE_m=rad_m * np.cos(ang),
                dN_m=rad_m * np.sin(ang),
                dU_m=0.0,
                lat_range=lat_range,
                lon_range=lon_range,
                depth_range=depth_range,
                depth_floor_fn=None,
                a=a_f,
                e=e_f,
                use_spherical=use_sph,
            )
            int_lat[near_idx] = near_lla[:, 0]
            int_lon[near_idx] = near_lla[:, 1]

        # Exterior buffer ring coordinates (equal-area WGS84 strips via _sample_uniform_box)
        ext_lat, ext_lon, _ = _ring_area_ratio_and_sample(
            n_ext_ring, lat_range, lon_range, lat_range_ext, lon_range_ext, depth_range, duration, a=a_f, e=e_f, use_spherical=use_sph
        )
        ext_t = _sample_corr_times(n_ext_ring, t_min=-pre_pad, t_max=duration) if n_ext_ring > 0 else np.empty(0)

        src_lat = np.concatenate([int_lat, ext_lat])
        src_lon = np.concatenate([int_lon, ext_lon])
        src_times = np.concatenate([int_t, ext_t])
        src_is_ext = np.zeros(n_src, dtype=bool)
        src_is_ext[n_int_all:] = True

        # 1b. Query local depth floor ONCE at final (lat, lon)
        z_lo = np.full(n_src, z_min, dtype=np.float64)
        if depth_floor_fn is not None:
            floor_m = eval_depth_floor_m(np.column_stack([src_lat, src_lon]), depth_floor_fn)
            z_lo = np.minimum(np.maximum(z_lo, floor_m), z_max)

        # 1c. Exact WGS84 equal-volume depth + extra shallow crustal sampling
        if np.random.rand() < 0.5:
            u_z = 1.0 - np.clip(gamma(1.75, 0.0).rvs(n_src), 0.0, 5.0) / 5.0
        else:
            u_z = np.random.uniform(0.0, 1.0, size=n_src)
        src_z = _sample_equal_vol_z_wgs84(u_z, src_lat, z_lo, z_max, a=a_f, e=e_f, use_spherical=use_sph)

        if shallow_frac > 0.0:
            shallow_mask = np.random.rand(n_src) < shallow_frac
            if np.any(shallow_mask):
                z_lo_sh = np.minimum(np.maximum(z_lo[shallow_mask], -shallow_depth_m), z_max)
                z_hi_sh = np.where(z_lo_sh < 0.0, min(z_max, 0.0), z_max)
                u_sh = np.random.uniform(0.0, 1.0, size=int(shallow_mask.sum()))
                src_z[shallow_mask] = _sample_equal_vol_z_wgs84(
                    u_sh, src_lat[shallow_mask], z_lo_sh, z_hi_sh, a=a_f, e=e_f, use_spherical=use_sph
                )

        src_lla = np.column_stack([src_lat, src_lon, src_z])
        src_mag = np.random.uniform(-1.0, 7.0, size=n_src)

        # 1d. Anisotropic WGS84 aftershock chaining (interior-main and exterior kept separate)
        def _chain_group(grp_idx, lat_b, lon_b, t_lo_b, t_hi_b):
            if len(grp_idx) <= 1 or aftershock_rate <= 0:
                return
            grp_idx = grp_idx[np.argsort(src_times[grp_idx], kind="mergesort")]
            n_aft = min(int(np.ceil(aftershock_rate * len(grp_idx))), len(grp_idx) - 1)
            if n_aft <= 0:
                return
            rel_ch = np.sort(np.random.choice(np.arange(1, len(grp_idx)), size=n_aft, replace=False))

            rand_vec = np.random.randn(n_aft, 3)
            rand_vec /= np.maximum(np.linalg.norm(rand_vec, axis=1, keepdims=True), 1e-8)

            min_sep_k = 1.5
            dx_k = np.empty(n_aft, dtype=np.float64)
            dt_k = np.empty(n_aft, dtype=np.float64)
            need = np.arange(n_aft)
            for _ in range(50):
                if len(need) == 0:
                    break
                cx = gamma.rvs(0.5, loc=0.0, scale=1.0, size=len(need)) / 0.35
                ct = gamma.rvs(0.5, loc=0.0, scale=1.0, size=len(need)) / 0.35
                ok = np.hypot(cx, ct) >= min_sep_k
                dx_k[need[ok]] = cx[ok]
                dt_k[need[ok]] = ct[ok]
                need = need[~ok]
            if len(need) > 0:
                dx_k[need] = min_sep_k
                dt_k[need] = min_sep_k

            dE_m = rand_vec[:, 0] * dx_k * src_x_kernel_m
            dN_m = rand_vec[:, 1] * dx_k * src_x_kernel_m
            dU_m = rand_vec[:, 2] * dx_k * src_depth_kernel_m
            samp_t = dt_k * src_t_kernel

            for j, r_idx in enumerate(rel_ch):
                parent = grp_idx[r_idx - 1]
                child = grp_idx[r_idx]
                src_lla[child] = _enu_offset_and_bound(
                    src_lla[parent : parent + 1],
                    dE_m=dE_m[j : j + 1],
                    dN_m=dN_m[j : j + 1],
                    dU_m=dU_m[j : j + 1],
                    lat_range=lat_b,
                    lon_range=lon_b,
                    depth_range=depth_range,
                    depth_floor_fn=depth_floor_fn,
                    a=a_f,
                    e=e_f,
                    use_spherical=use_sph,
                )[0]
                src_times[child] = reflect_bounds(src_times[parent] + samp_t[j], t_lo_b, t_hi_b)

        _chain_group(np.where((~src_is_ext) & (src_times >= 0.0))[0], lat_range, lon_range, 0.0, duration)
        _chain_group(np.where(src_is_ext)[0], lat_range_ext, lon_range_ext, -pre_pad, duration)

        src_cart = ftrns1(src_lla)

        # 2. Travel times on CPU TauP cache + noise
        with torch.no_grad():
            tt_raw = trv_fn(
                torch.as_tensor(locs_lla, dtype=torch.float32),
                torch.as_tensor(src_lla, dtype=torch.float32),
            ).numpy()

        sr_dist_km = np.linalg.norm(src_cart[:, None, :] - locs_cart[None, :, :], axis=2) / 1000.0
        # BUGFIX: scalar max_trv (was boolean array)
        valid_tt_mask = (
            np.isfinite(tt_raw)
            & (tt_raw >= 0.0)
            & (sr_dist_km <= 1.2 * max_src_sta_dist_km)[:, :, None]
        )
        finite_tt = tt_raw[valid_tt_mask]
        max_trv = float(finite_tt.max()) if finite_tt.size > 0 else 0.0
        false_dur = duration + max_trv + 3.0 * src_t_kernel

        if use_travel_time_noise:
            ev_grid = np.broadcast_to(np.arange(n_src)[:, None], (n_src, n_sta)).reshape(-1)
            st_grid = np.broadcast_to(np.arange(n_sta)[None, :], (n_src, n_sta)).reshape(-1)

            t_all = np.concatenate([tt_raw[:, :, 0].reshape(-1), tt_raw[:, :, 1].reshape(-1)])
            ph_all = np.concatenate([np.zeros(n_src * n_sta), np.ones(n_src * n_sta)])
            ev_all = np.concatenate([ev_grid, ev_grid])
            st_all = np.concatenate([st_grid, st_grid])

            noise_all, is_excess_all = generate_travel_time_noise(
                t_all,
                phase_input=ph_all,
                event_idx=ev_all,
                station_idx=st_all,
                distribution="laplace",
                apply_systemic_bias=True,
                total_bias=total_bias,
                excess_threshold_sigma=2.5,
                src_t_kernel=src_t_kernel,
            )[:2]

            n_ps = n_src * n_sta
            noise_p = noise_all[:n_ps].reshape(n_src, n_sta)
            noise_s = noise_all[n_ps:].reshape(n_src, n_sta)

            tt_biased = tt_raw.copy()
            tt_biased[:, :, 0] += noise_p
            tt_biased[:, :, 1] += noise_s
            excess_p = is_excess_all[:n_ps].reshape(n_src, n_sta).astype(bool)
            excess_s = is_excess_all[n_ps:].reshape(n_src, n_sta).astype(bool)
            tt_biased = np.where(np.isfinite(tt_biased), np.maximum(tt_biased, 0.0), tt_biased)

            sp_raw = tt_raw[:, :, 1] - tt_raw[:, :, 0]
            sp_biased = tt_biased[:, :, 1] - tt_biased[:, :, 0]
            sp_valid = np.isfinite(sp_raw) & (sp_raw > 0.0)
            sp_too_small = sp_valid & (
                (sp_biased < 0.5 * sp_raw)
                | ((sp_raw > 0.2 * src_t_kernel) & (sp_biased <= 0.1 * src_t_kernel))
            )
            p_worse = sp_too_small & (np.abs(noise_p) > np.abs(noise_s))
            s_worse = sp_too_small & ~p_worse
            excess_p = excess_p | p_worse
            excess_s = excess_s | s_worse
        else:
            tt_biased = tt_raw
            excess_p = np.zeros((n_src, n_sta), dtype=bool)
            excess_s = np.zeros((n_src, n_sta), dtype=bool)

        abs_arrivals = tt_biased + src_times[:, None, None]

        # 3. Distance thresholds + dropout-aware cumulative sta_mass for idx_sm
        valid_p = np.isfinite(tt_raw[:, :, 0]) & (tt_raw[:, :, 0] >= 0.0)
        valid_s = np.isfinite(tt_raw[:, :, 1]) & (tt_raw[:, :, 1] >= 0.0)
        valid_any = valid_p | valid_s

        sr_dist_valid = np.where(valid_any, sr_dist_km, np.inf)
        sta_order = np.argsort(sr_dist_valid, axis=1)
        d_sorted = np.take_along_axis(sr_dist_valid, sta_order, axis=1)

        k_floor = min(n_sta - 1, max(0, int(np.ceil(min_sta)) - 1))
        d_kmin = np.where(np.isfinite(d_sorted[:, k_floor]), d_sorted[:, k_floor], dist_lo)

        perm = np.random.permutation(n_src)
        n_sm = int(round(0.35 * n_src))
        n_md = int(round(0.45 * n_src))
        idx_sm, idx_md, idx_lg = perm[:n_sm], perm[n_sm : n_sm + n_md], perm[n_sm + n_md :]

        dist_thresh = np.empty((n_src, 1), dtype=np.float64)

        if len(idx_sm) > 0:
            exp_p_hit = max(0.25, 1.0 - (1.0 - keep_p) * (1.0 - keep_s))
            exp_pps = max(0.30, keep_p + keep_s)
            total_mass = float(sta_mass.sum())

            tgt_w_sta = (min_sta * np.random.uniform(1.05, 2.6, size=len(idx_sm))) / exp_p_hit
            tgt_w_pick = (min_picks * np.random.uniform(1.05, 2.2, size=len(idx_sm))) / exp_pps
            tgt_mass = np.minimum(total_mass * 0.65, np.maximum(tgt_w_sta, tgt_w_pick))

            sm_order = sta_order[idx_sm]
            sm_finite = np.isfinite(d_sorted[idx_sm])
            sm_cum_mass = np.cumsum(sta_mass[sm_order] * sm_finite, axis=1)
            k_cap = min(n_sta, max(int(np.ceil(min_sta)) + 3, int(round(0.25 * n_sta)), 20))
            k_max_valid = np.maximum(0, sm_finite.sum(axis=1) - 1)
            k_hit = (sm_cum_mass >= tgt_mass[:, None]).argmax(axis=1)
            k_tgt = np.where(sm_cum_mass[:, -1] >= tgt_mass, k_hit, k_max_valid)
            k_tgt = np.minimum(k_tgt, np.minimum(k_cap - 1, k_max_valid))

            d_k = d_sorted[idx_sm, k_tgt]
            d_k = np.where(np.isfinite(d_k), d_k, d_kmin[idx_sm])
            dist_thresh[idx_sm, 0] = np.minimum(
                max_src_sta_dist_km, d_k * np.random.uniform(1.02, 1.25, size=len(idx_sm))
            )

        min_span_km = max(0.5 * src_x_kernel_km, 0.05 * dist_hi)

        if len(idx_md) > 0:
            lo_md = np.minimum(d_kmin[idx_md], dist_hi)
            span_md = np.maximum(dist_hi - lo_md, min_span_km)
            dist_thresh[idx_md, 0] = np.minimum(
                max_src_sta_dist_km,
                lo_md + beta(1.5, 4.0).rvs(size=len(idx_md)) * span_md,
            )

        if len(idx_lg) > 0:
            lo_lg = np.minimum(d_kmin[idx_lg], dist_hi)
            span_lg = np.maximum(dist_hi - lo_lg, min_span_km)
            dist_thresh[idx_lg, 0] = np.minimum(
                max_src_sta_dist_km,
                lo_lg + 2.5 * beta(1.2, 3.0).rvs(size=len(idx_lg)) * span_lg,
            )

        ev_depth_km = np.maximum(0.0, -src_lla[:, 2] / 1000.0)
        if len(idx_md) > 0:
            dist_thresh[idx_md, 0] = np.minimum(
                max_src_sta_dist_km,
                dist_thresh[idx_md, 0] + np.random.uniform(0.0, 0.4, size=len(idx_md)) * ev_depth_km[idx_md],
            )
        if len(idx_lg) > 0:
            dist_thresh[idx_lg, 0] = np.minimum(
                max_src_sta_dist_km,
                dist_thresh[idx_lg, 0] + np.random.uniform(0.0, 0.6, size=len(idx_lg)) * ev_depth_km[idx_lg],
            )

        spc_thresh_rand = np.maximum(0.1 * src_x_kernel_km, 0.05 * dist_thresh)
        spc_random = np.maximum(0.2 * src_x_kernel_km, 0.12 * dist_thresh)
        dist_thresh_p = dist_thresh + spc_thresh_rand * np.random.laplace(size=(n_src, 1))
        dist_thresh_s = dist_thresh + spc_thresh_rand * np.random.laplace(size=(n_src, 1))

        p_idx = np.argwhere(valid_p & ((sr_dist_km + spc_random * np.random.randn(n_src, n_sta)) < dist_thresh_p))
        s_idx = np.argwhere(valid_s & ((sr_dist_km + spc_random * np.random.randn(n_src, n_sta)) < dist_thresh_s))

        arr_parts = []
        if len(p_idx) > 0:
            out_p = sr_dist_km[p_idx[:, 0], p_idx[:, 1]] > max_src_sta_dist_km
            ev_p = np.where(excess_p[p_idx[:, 0], p_idx[:, 1]] | out_p, -1, p_idx[:, 0])
            arr_parts.append(np.column_stack([
                abs_arrivals[p_idx[:, 0], p_idx[:, 1], 0], p_idx[:, 1], ev_p, src_times[p_idx[:, 0]], np.zeros(len(p_idx))
            ]))
        if len(s_idx) > 0:
            out_s = sr_dist_km[s_idx[:, 0], s_idx[:, 1]] > max_src_sta_dist_km
            ev_s = np.where(excess_s[s_idx[:, 0], s_idx[:, 1]] | out_s, -1, s_idx[:, 0])
            arr_parts.append(np.column_stack([
                abs_arrivals[s_idx[:, 0], s_idx[:, 1], 1], s_idx[:, 1], ev_s, src_times[s_idx[:, 0]], np.ones(len(s_idx))
            ]))

        arrivals = np.vstack(arr_parts) if arr_parts else np.empty((0, 5), dtype=np.float64)
        if len(arrivals) > 0:
            arrivals = arrivals[(arrivals[:, 0] >= 0.0) & (arrivals[:, 0] <= false_dur)]

        # 4. Random pick dropout
        if len(arrivals) > 0:
            drop_probs = np.clip(drop_p + s_extra * arrivals[:, 4], 0.0, 0.90)
            arrivals = arrivals[np.random.rand(len(arrivals)) >= drop_probs]
    else:
        false_dur = duration + 3.0 * src_t_kernel
        arrivals = np.empty((0, 5), dtype=np.float64)
        src_lla = np.empty((0, 3), dtype=np.float64)
        src_times = np.empty(0, dtype=np.float64)
        src_mag = np.empty(0, dtype=np.float64)

    quiet_t0_f = quiet_t0 * (false_dur / duration)
    quiet_t1_f = quiet_t1 * (false_dur / duration)

    # 4b. Temporary station outages
    has_outage = bool(n_sta >= 4 and (np.random.rand() < 0.7))
    if has_outage:
        n_out = max(1, int(round(n_sta * np.random.uniform(0.10, 0.30))))
        out_stas = np.random.choice(n_sta, size=n_out, replace=False)
        out_dur = float(np.random.uniform(0.15, 0.45) * false_dur)
        out_t0 = float(np.random.uniform(0.0, max(0.0, false_dur - out_dur)))
        out_t1 = out_t0 + out_dur
        if len(arrivals) > 0:
            in_out = np.isin(arrivals[:, 1].astype(np.int64), out_stas) & (arrivals[:, 0] >= out_t0) & (arrivals[:, 0] <= out_t1)
            arrivals = arrivals[~in_out]

    # 5. Keep positive events inside [0, duration] and within guard band past [lat_range, lon_range]
    if len(arrivals) > 0 and n_src > 0:
        margin_m = _signed_box_margin_m(src_lla[:, 0], src_lla[:, 1], lat_range, lon_range, a=a_f, e=e_f, use_spherical=use_sph)
        in_guard = margin_m >= -guard_band_m
        in_time = (src_times >= 0.0) & (src_times <= duration)

        ev_c = arrivals[:, 2].astype(np.int64)
        st_c = arrivals[:, 1].astype(np.int64)
        m_v = ev_c >= 0
        w_picks = np.bincount(ev_c[m_v], weights=sta_mass[st_c[m_v]], minlength=n_src)
        ev_sta = np.unique(ev_c[m_v] * n_sta + st_c[m_v])
        w_stas = np.bincount(ev_sta // n_sta, weights=sta_mass[ev_sta % n_sta], minlength=n_src)

        keep_ev = in_time & in_guard & (w_picks >= min_picks) & (w_stas >= min_sta)
    else:
        keep_ev = np.zeros(n_src, dtype=bool)

    kept_ev_idx = np.where(keep_ev)[0]
    if len(kept_ev_idx) > 0:
        kept_ev_idx = kept_ev_idx[np.argsort(src_times[kept_ev_idx], kind="mergesort")]
    perm_ev = np.full(n_src, -1, dtype=np.int64)
    perm_ev[kept_ev_idx] = np.arange(len(kept_ev_idx), dtype=np.int64)

    if len(arrivals) > 0:
        ev_col = arrivals[:, 2].astype(np.int64)
        valid_ev = ev_col >= 0
        arrivals[valid_ev, 2] = perm_ev[ev_col[valid_ev]]
        arrivals[arrivals[:, 2] < 0, 3] = 0.0

    # 6. Coda, correlated false picks & network-wide spikes
    parts = [arrivals] if len(arrivals) > 0 else []
    if len(arrivals) > 0 and coda_rate > 0:
        coda_mask = np.random.rand(len(arrivals)) < coda_rate
        n_coda = int(coda_mask.sum())
        if n_coda > 0:
            coda_t = arrivals[coda_mask, 0] + np.random.uniform(coda_win[0], coda_win[1], size=n_coda)
            coda_sta = arrivals[coda_mask, 1]
            in_bounds = (coda_t >= 0.0) & (coda_t <= false_dur)
            if in_bounds.any():
                coda_t, coda_sta = coda_t[in_bounds], coda_sta[in_bounds]
                parts.append(np.column_stack([
                    coda_t, coda_sta, -np.ones(len(coda_t)), np.zeros(len(coda_t)), -np.ones(len(coda_t))
                ]))

    false_rate = target_false_per_sta_day / SEC_PER_DAY
    n_false = int(np.random.poisson(false_rate * false_dur * n_sta)) if n_sta > 0 else 0
    if n_false > 0:
        false_times = _sample_corr_times(n_false, t_min=0.0, t_max=false_dur, quiet_interval=quiet_bin_slice)
        sta_sigma = float(np.random.uniform(0.3, 1.2))
        sta_w = np.random.lognormal(0.0, sta_sigma, size=n_sta)
        if n_sta >= 5 and np.random.rand() < 0.25:
            n_hot = np.random.randint(1, max(2, min(4, int(0.05 * n_sta) + 1)))
            hot_idx = np.random.choice(n_sta, size=n_hot, replace=False)
            sta_w[hot_idx] *= np.random.uniform(5.0, 15.0, size=n_hot)
        sta_w /= sta_w.sum()
        parts.append(np.column_stack([
            false_times,
            np.random.choice(n_sta, size=n_false, p=sta_w),
            -np.ones(n_false),
            np.zeros(n_false),
            -np.ones(n_false),
        ]))

    spike_times_kept = np.empty(0, dtype=np.float64)
    if n_sta >= 4 and (np.random.rand() < spike_prob):
        n_spikes = int(np.random.poisson((max_spikes_per_day / SEC_PER_DAY) * false_dur))
        if n_spikes > 0:
            # spike_time_spread = max(0.05, 0.15 * src_t_kernel)
            spike_time_spread = max(1e-3, 0.15 * src_t_kernel)
            active_len = max(0.0, false_dur - (quiet_t1_f - quiet_t0_f))
            if active_len > 0.0:
                u = np.random.uniform(0.0, active_len, size=n_spikes)
                spike_times = np.where(u < quiet_t0_f, u, u + (quiet_t1_f - quiet_t0_f))
            else:
                spike_times = np.random.uniform(0.0, false_dur, size=n_spikes)

            lo_ext = max(2, int(np.floor(0.35 * n_sta)))
            n_ext = np.random.randint(lo_ext, n_sta + 1, size=n_spikes)
            sp_t_list, sp_sta_list, kept_st = [], [], []
            for j in range(n_spikes):
                st_j = np.random.choice(n_sta, size=int(n_ext[j]), replace=False)
                t_j = spike_times[j] + np.random.randn(int(n_ext[j])) * spike_time_spread
                in_b = (t_j >= 0.0) & (t_j <= false_dur) & ~((t_j >= quiet_t0_f) & (t_j <= quiet_t1_f))
                if in_b.any():
                    sp_t_list.append(t_j[in_b])
                    sp_sta_list.append(st_j[in_b])
                    kept_st.append(spike_times[j])
            if sp_t_list:
                spike_times_kept = np.sort(np.asarray(kept_st, dtype=np.float64))
                sp_t, sp_sta = np.concatenate(sp_t_list), np.concatenate(sp_sta_list)
                parts.append(np.column_stack([
                    sp_t, sp_sta, -np.ones(len(sp_t)), np.zeros(len(sp_t)), -np.ones(len(sp_t))
                ]))

    P_day = np.vstack(parts) if parts else np.empty((0, 5), dtype=np.float64)
    if len(P_day) > 0:
        if has_outage:
            in_out = np.isin(P_day[:, 1].astype(np.int64), out_stas) & (P_day[:, 0] >= out_t0) & (P_day[:, 0] <= out_t1)
            P_day = P_day[~in_out]
        P_day = P_day[np.argsort(P_day[:, 0])]

    if len(kept_ev_idx) > 0:
        origins_day = np.column_stack([
            src_times[kept_ev_idx],
            src_lla[kept_ev_idx, 0],
            src_lla[kept_ev_idx, 1],
            -src_lla[kept_ev_idx, 2] / 1000.0,
            src_mag[kept_ev_idx],
        ])
    else:
        origins_day = np.empty((0, 5), dtype=np.float64)

    true_ph_day = P_day[:, 4].copy().astype(np.int64) if len(P_day) > 0 else np.empty((0,), dtype=np.int64)
    if len(P_day) > 0 and len(kept_ev_idx) > 0:
        assoc_mask = P_day[:, 2] >= 0
        assocs_day = np.column_stack([
            P_day[assoc_mask, 2], P_day[assoc_mask, 0], P_day[assoc_mask, 1], P_day[assoc_mask, 4]
        ])
    else:
        assocs_day = np.empty((0, 4), dtype=np.float64)

    if len(P_day) > 0:
        irand = np.where(P_day[:, 4] < 0)[0]
        if len(irand) > 0:
            P_day[irand, 4] = np.random.choice([0.0, 1.0], size=len(irand), p=[p_false_is_p, p_false_is_s])
        if perturb_phase[1] > 0:
            n_flip = int(len(P_day) * float(np.random.uniform(perturb_phase[0], perturb_phase[1])))
            if n_flip > 0:
                iflip = np.random.choice(len(P_day), size=n_flip, replace=False)
                P_day[iflip, 4] = np.mod(P_day[iflip, 4] + 1.0, 2.0)

    if return_meta:
        meta = {
            "spike_times": spike_times_kept,
            "sta_mass": sta_mass,
            "guard_band_m": guard_band_m,
            "false_dur": false_dur,
            "pre_pad": pre_pad,
        }
        return P_day, origins_day, assocs_day, true_ph_day, meta

    return P_day, origins_day, assocs_day, true_ph_day


def synthesize_domain_catalog_backup(
    trv_fn,
    locs_lla: np.ndarray,
    locs_cart: np.ndarray,
    lat_range: tuple,
    lon_range: tuple,
    lat_range_ext: tuple,
    lon_range_ext: tuple,
    depth_range: tuple,
    max_src_sta_dist_km: float,
    win_dur: float,
    src_x_kernel_m: float,
    src_t_kernel: float,
    ftrns1,
    ftrns2,
    duration_mult: float = 4.0,
    total_bias: float = 0.04,
    use_travel_time_noise: bool = True,
    target_ev_per_day_range: tuple = (10.0, 4000.0),
    target_false_per_sta_day_range: tuple = (10.0, 6000.0),
    drop_pick_range: tuple = (0.05, 0.35),
    s_extra_range: tuple = (0.0, 0.25),
    coda_rate: float = 0.03,
    perturb_phase: tuple = (0.0, 0.15),
    min_picks: float = 5.0,
    min_sta: float = 3.0,
    max_spikes_per_day: float = 20.0,
    spike_prob: float = 0.5,
    aftershock_rate: float = 0.15,
    shallow_frac: float = 0.20,
    shallow_depth_m: float = 35e3,
    depth_floor_fn=None
):
    """
    Scale-adaptive synthetic catalog generator combining the best of legacy & updated pipelines.
    All event, false-pick, and spike rates are parameterized per day (86,400 s) so pick
    densities remain physically realistic across any win_dur, duration_mult, and n_sta.
    Returns (P_day, origins_day, assocs_day) matching AFRLDayDataset's exact array schemas:
- P_day:       [N_picks, 5] -> (t_arr, sta_idx, src_idx_or_-1, t_orig_or_0, ph_code_0or1)
- origins_day: [N_ev, 5]    -> (t_sec, lat, lon, depth_km_pos_down, mag)
- assocs_day:  [N_assocs, 4]-> (ev_idx, t_arr, sta_idx, ph_code)
    """
    SEC_PER_DAY = 86400.0
    n_sta = len(locs_lla)
    duration = float(max(win_dur * duration_mult, 120.0))

    # Adaptive spatial scale from station footprint
    if n_sta >= 2:
        pts_km = locs_cart / 1000.0
        span_km = float(np.linalg.norm(pts_km.max(axis=0) - pts_km.min(axis=0)))
        domain_diam_km = float(np.clip(span_km, 20.0, 2.0 * max_src_sta_dist_km))
    else:
        domain_diam_km = min(200.0, max_src_sta_dist_km)

    # dist_lo = max(10.0, 0.10 * domain_diam_km)
    # dist_hi = min(max_src_sta_dist_km, max(dist_lo + 10.0, 0.85 * domain_diam_km))

    dist_lo = max(15.0, 0.15 * domain_diam_km)
    dist_hi = min(max_src_sta_dist_km, max(dist_lo + 15.0, 0.90 * domain_diam_km))

    count_kernel_m = float(np.clip(0.1 * src_x_kernel_m, 250.0, 5000.0))
    coda_win = (0.5 * src_t_kernel, max(5.0, 4.0 * src_t_kernel))

    # Smooth 1D time-varying envelope in [0, duration] for bursty events & false picks
    n_bins = 128
    t_edges = np.linspace(0.0, duration, n_bins + 1)
    # dt_bin = duration / n_bins
    k_bins = np.linspace(-3.0, 3.0, 25)
    gauss_k = np.exp(-0.5 * k_bins ** 2)
    gauss_k /= gauss_k.sum()

    # Pre-sample a single small (5%-10%) almost-clean stretch shared by false picks & spikes
    w_bins = max(1, int(n_bins * np.random.uniform(0.05, 0.10)))
    s_bin = int(np.random.randint(0, n_bins - w_bins + 1))
    quiet_bin_slice = (s_bin, s_bin + w_bins)
    quiet_t0, quiet_t1 = float(t_edges[s_bin]), float(t_edges[s_bin + w_bins])


    def _sample_corr_times(n_total, t_max=duration, quiet_interval=None):
        if n_total <= 0:
            return np.empty(0, dtype=np.float64)
        edges = np.linspace(0.0, t_max, n_bins + 1)
        dt = t_max / n_bins
        env = np.convolve(np.random.randn(n_bins), gauss_k, mode="same")
        env = (env - env.min()) / max(env.max() - env.min(), 1e-8)
        probs = 0.15 + env
        if quiet_interval is not None:
            qb0, qb1 = quiet_interval
            probs[qb0:qb1] *= 0.02
        probs /= probs.sum()
        bins = np.random.choice(n_bins, size=n_total, p=probs)
        return np.sort(edges[bins] + np.random.uniform(0.0, dt, size=n_total))


    def _sample_equal_vol_z(
        u: np.ndarray,
        z_lo: np.ndarray,
        z_max: float | np.ndarray,
        r_earth_m: float = 6371e3,
    ) -> np.ndarray:
        """Maps u in [0, 1] (0=bottom z_lo, 1=top z_max) to equal-volume spherical depths (m, negative-down)."""
        r_lo = np.maximum(0.0, r_earth_m + z_lo)
        r_hi = np.maximum(r_lo, r_earth_m + z_max)
        x_lo = r_lo / r_earth_m
        x_hi = r_hi / r_earth_m
        dx = x_hi - x_lo
        # Factored difference avoids cancellation across thin slabs (float64)
        x_val = np.cbrt(x_lo ** 3 + u * dx * (x_hi ** 2 + x_hi * x_lo + x_lo ** 2))
        return np.clip((x_val - 1.0) * r_earth_m, z_lo, z_max)


    # 1. Sample events in extended region [lat_range_ext, lon_range_ext]
    # target_ev_per_day = float(np.random.uniform(target_ev_per_day_range[0], target_ev_per_day_range[1]))

    # 1. Sample events in extended region [lat_range_ext, lon_range_ext]
    target_ev_per_day = float(np.exp(np.random.uniform(
        np.log(max(target_ev_per_day_range[0], 1e-3)),
        np.log(max(target_ev_per_day_range[1], 1e-3)),
    )))


    event_rate = target_ev_per_day / SEC_PER_DAY
    n_src = max(1, int(np.random.poisson(duration * event_rate)))
    src_times = _sample_corr_times(n_src)

    # Sample lat/lon first (equal-area lat avoids polar oversampling on global domains)
    # sin_lo, sin_hi = np.sin(np.deg2rad(lat_range_ext[0])), np.sin(np.deg2rad(lat_range_ext[1]))
    # src_lat = np.rad2deg(np.arcsin(np.random.uniform(sin_lo, sin_hi, size=n_src)))


    def _norm_lon_180(lon_arr):
        return (lon_arr + 180.0) % 360.0 - 180.0

    lon_ext_0, lon_ext_1 = float(lon_range_ext[0]), float(lon_range_ext[1])
    # Positive check only: a narrow crossing box like (179.5, -179.5) has diff = -359.0
    is_global_lon = (lon_ext_1 - lon_ext_0) >= 359.0
    lon_ext_span = 360.0 if is_global_lon else ((lon_ext_1 - lon_ext_0) % 360.0)
    lon_ext_hi = lon_ext_0 + lon_ext_span
    lon_ext_mid = lon_ext_0 + 0.5 * lon_ext_span

    # Sample lat/lon first (equal-area lat avoids polar oversampling on global domains)
    sin_lo, sin_hi = np.sin(np.deg2rad(lat_range_ext[0])), np.sin(np.deg2rad(lat_range_ext[1]))
    src_lat = np.rad2deg(np.arcsin(np.random.uniform(sin_lo, sin_hi, size=n_src)))
    src_lon = _norm_lon_180(np.random.uniform(lon_ext_0, lon_ext_hi, size=n_src))

    def _wrap_or_reflect_lon(lon_arr):
        if is_global_lon:
            return _norm_lon_180(lon_arr)
        # Unwrap around box midpoint so points just west of lon_ext_0 stay < lon_ext_0
        # (wrapping from lon_ext_0 instead jumps by +360, breaking reflection when 2*span doesn't divide 360)
        lon_u = lon_ext_mid + ((lon_arr - lon_ext_mid + 180.0) % 360.0 - 180.0)
        return _norm_lon_180(reflect_bounds(lon_u, lon_ext_0, lon_ext_hi))

    # 1a. Nucleate ~30% of events near random stations FIRST so depth uses final (lat, lon)
    n_near = int(round(0.30 * n_src))
    if n_near > 0 and n_sta >= 2:
        near_idx = np.random.choice(n_src, size=n_near, replace=False)
        anchor_sta = np.random.choice(n_sta, size=n_near, replace=True)

        k_nbr = min(n_sta, 4)
        nbr_dists, _ = cKDTree(locs_cart).query(locs_cart[anchor_sta], k=k_nbr)
        local_scale_m = np.maximum(nbr_dists[:, -1], 0.5 * src_x_kernel_m)

        u_dir = np.random.randn(n_near, 3)
        u_dir /= np.maximum(np.linalg.norm(u_dir, axis=1, keepdims=True), 1e-8)
        rad_m = np.random.uniform(0.1, 1.5, size=(n_near, 1)) * local_scale_m[:, None]

        near_lla = ftrns2(locs_cart[anchor_sta] + u_dir * rad_m)
        src_lat[near_idx] = reflect_bounds(near_lla[:, 0], lat_range_ext[0], lat_range_ext[1])
        src_lon[near_idx] = _wrap_or_reflect_lon(near_lla[:, 1])

    # 1b. Query local depth floor ONCE at final (lat, lon)
    z_min, z_max = float(depth_range[0]), float(depth_range[1])
    z_lo = np.full(n_src, z_min, dtype=np.float64)
    if depth_floor_fn is not None:
        # floor_m = _eval_depth_floor_np(depth_floor_fn, src_lat, src_lon)
        floor_m = eval_depth_floor_m(np.column_stack([src_lat, src_lon]), depth_floor_fn)
        z_lo = np.minimum(np.maximum(z_lo, floor_m), z_max)

    # 1c. Equal-volume radial depth draw (50% shallow-biased Gamma on volume CDF, 50% uniform)
    if np.random.rand() < 0.5:
        raw_z = np.clip(gamma(1.75, 0.0).rvs(n_src), 0.0, 5.0) / 5.0
        u_z = 1.0 - raw_z
    else:
        u_z = np.random.uniform(0.0, 1.0, size=n_src)
    src_z = _sample_equal_vol_z(u_z, z_lo, z_max)

    # Extra near-surface/crustal sampling (upper <= shallow_depth_m, bounded by local floor)
    if shallow_frac > 0.0:
        shallow_mask = np.random.rand(n_src) < shallow_frac
        if np.any(shallow_mask):
            z_lo_sh = np.minimum(np.maximum(z_lo[shallow_mask], -shallow_depth_m), z_max)
            # Use z_max (or min(z_max, 0.0) if you want extra shallow events strictly subsurface)
            z_hi_sh = np.where(z_lo_sh < 0.0, min(z_max, 0.0), z_max)
            u_sh = np.random.uniform(0.0, 1.0, size=int(shallow_mask.sum()))
            src_z[shallow_mask] = _sample_equal_vol_z(u_sh, z_lo_sh, z_hi_sh)

    src_lla = np.column_stack([src_lat, src_lon, src_z])
    src_mag = np.random.uniform(-1.0, 7.0, size=n_src)

    # 1d. Optional chained aftershock clustering with reflection/wrap (no boundary pile-up)
    if n_src > 1 and aftershock_rate > 0:
        n_aft = min(int(np.ceil(aftershock_rate * n_src)), n_src - 1)
        ichoose = np.sort(np.random.choice(np.arange(1, n_src), size=n_aft, replace=False))
        n_ch = len(ichoose)

        rand_vec = np.random.randn(n_ch, 3)
        rand_vec /= np.maximum(np.linalg.norm(rand_vec, axis=1, keepdims=True), 1e-8)

        min_sep_k = 1.5  # 4D separation floor in kernels
        # dx_k = gamma.rvs(0.5, loc=0.0, scale=1.0, size=n_ch) / 0.35
        # dt_k = gamma.rvs(0.5, loc=0.0, scale=1.0, size=n_ch) / 0.35

        # Rejection sampling alternative (preserves Gamma tail with zero pile-up at min_sep_k)
        dx_k = np.empty(n_ch, dtype=np.float64)
        dt_k = np.empty(n_ch, dtype=np.float64)
        need = np.arange(n_ch)
        while len(need) > 0:
            cx = gamma.rvs(0.5, loc=0.0, scale=1.0, size=len(need)) / 0.35
            ct = gamma.rvs(0.5, loc=0.0, scale=1.0, size=len(need)) / 0.35
            ok = np.hypot(cx, ct) >= min_sep_k
            dx_k[need[ok]] = cx[ok]
            dt_k[need[ok]] = ct[ok]
            need = need[~ok]

        # d4 = np.hypot(dx_k, dt_k)
        # dt_k = np.where(d4 < 1e-6, min_sep_k, dt_k)
        # fac = np.where(d4 < min_sep_k, min_sep_k / np.hypot(dx_k, dt_k), 1.0)

        samp_spc = dx_k * src_x_kernel_m
        samp_t = dt_k * src_t_kernel

        for j, idx in enumerate(ichoose):
            p_cart = ftrns1(src_lla[idx - 1 : idx])[0]
            new_lla = ftrns2((p_cart + rand_vec[j] * samp_spc[j])[None, :])[0]
            new_lla[0] = reflect_bounds(new_lla[0], lat_range_ext[0], lat_range_ext[1])
            new_lla[1] = _wrap_or_reflect_lon(new_lla[1])

            if depth_floor_fn is not None:
                floor_j = float(eval_depth_floor_m(new_lla[None, :2], depth_floor_fn)[0])
                z_lo_j = min(max(z_min, floor_j), z_max)
            else:
                z_lo_j = z_min
            new_lla[2] = reflect_bounds(new_lla[2], z_lo_j, z_max)

            # new_lla[2] = reflect_bounds(new_lla[2], z_min, z_max)
            src_lla[idx] = new_lla
            src_times[idx] = reflect_bounds(src_times[idx - 1] + samp_t[j], 0.0, duration)


    src_cart = ftrns1(src_lla)

    # 2. Travel times on CPU TauP cache + joint P/S velocity bias, station statics & Laplace noise
    with torch.no_grad():
        tt_raw = trv_fn(
            torch.as_tensor(locs_lla, dtype=torch.float32),
            torch.as_tensor(src_lla, dtype=torch.float32),
        ).numpy()

    sr_dist_km = np.linalg.norm(src_cart[:, None, :] - locs_cart[None, :, :], axis=2) / 1000.0
    valid_tt_mask = (
        np.isfinite(tt_raw)
        & (tt_raw >= 0.0)
        & (sr_dist_km <= 1.2 * max_src_sta_dist_km)[:, :, None]
    )
    finite_tt = tt_raw[valid_tt_mask]
    max_trv = float(finite_tt.max()) if finite_tt.size > 0 else 0.0
    false_dur = duration + max_trv + 3.0 * src_t_kernel

    # Align quiet stretch timestamps with _sample_corr_times(..., t_max=false_dur)
    quiet_t0_f = quiet_t0 * (false_dur / duration)
    quiet_t1_f = quiet_t1 * (false_dur / duration)

    if use_travel_time_noise:
        ev_grid = np.broadcast_to(np.arange(n_src)[:, None], (n_src, n_sta)).reshape(-1)
        st_grid = np.broadcast_to(np.arange(n_sta)[None, :], (n_src, n_sta)).reshape(-1)

        t_all = np.concatenate([tt_raw[:, :, 0].reshape(-1), tt_raw[:, :, 1].reshape(-1)])
        ph_all = np.concatenate([np.zeros(n_src * n_sta), np.ones(n_src * n_sta)])
        ev_all = np.concatenate([ev_grid, ev_grid])
        st_all = np.concatenate([st_grid, st_grid])

        noise_all, is_excess_all = generate_travel_time_noise(
            t_all,
            phase_input=ph_all,
            event_idx=ev_all,
            station_idx=st_all,
            distribution="laplace",
            apply_systemic_bias=True,
            total_bias=total_bias,
            excess_threshold_sigma=2.5,
            src_t_kernel=src_t_kernel,  # <-- pass it in here
        )[:2]

        n_ps = n_src * n_sta
        noise_p = noise_all[:n_ps].reshape(n_src, n_sta)
        noise_s = noise_all[n_ps:].reshape(n_src, n_sta)

        tt_biased = tt_raw.copy()
        tt_biased[:, :, 0] += noise_p
        tt_biased[:, :, 1] += noise_s
        excess_p = is_excess_all[:n_ps].reshape(n_src, n_sta).astype(bool)
        excess_s = is_excess_all[n_ps:].reshape(n_src, n_sta).astype(bool)
        # Optional: keep finite travel times non-negative after Laplace noise
        tt_biased = np.where(np.isfinite(tt_biased), np.maximum(tt_biased, 0.0), tt_biased)

        # Relative S-P guard: drop whichever phase actually drifted further off its moveout
        sp_raw = tt_raw[:, :, 1] - tt_raw[:, :, 0]
        sp_biased = tt_biased[:, :, 1] - tt_biased[:, :, 0]
        sp_valid = np.isfinite(sp_raw) & (sp_raw > 0.0)
        # sp_too_small = sp_valid & (
        #     (sp_biased < 0.5 * sp_raw) | (sp_biased <= 0.1 * src_t_kernel)
        # )

        # S-P guard: don't drop legitimate near-vertical arrivals where sp_raw itself is tiny
        sp_too_small = sp_valid & (
            (sp_biased < 0.5 * sp_raw)
            | ((sp_raw > 0.2 * src_t_kernel) & (sp_biased <= 0.1 * src_t_kernel))
        )

        p_worse = sp_too_small & (np.abs(noise_p) > np.abs(noise_s))
        s_worse = sp_too_small & ~p_worse
        excess_p = excess_p | p_worse
        excess_s = excess_s | s_worse

    else:
        tt_biased = tt_raw
        excess_p = np.zeros((n_src, n_sta), dtype=bool)
        excess_s = np.zeros((n_src, n_sta), dtype=bool)

    abs_arrivals = tt_biased + src_times[:, None, None]

    # 3. Distance thresholds + per-event relative Gaussian fade
    # Only mask non-finite / negative travel times
    valid_p = np.isfinite(tt_raw[:, :, 0]) & (tt_raw[:, :, 0] >= 0.0)
    valid_s = np.isfinite(tt_raw[:, :, 1]) & (tt_raw[:, :, 1] >= 0.0)
    valid_any = valid_p | valid_s

    # Per-event sorted distances to stations with valid travel times (handles shadow zones)
    sr_dist_valid = np.where(valid_any, sr_dist_km, np.inf)
    d_sorted = np.sort(sr_dist_valid, axis=1)

    k_floor = min(n_sta - 1, max(0, int(np.ceil(min_sta)) - 1))
    d_kmin = np.where(np.isfinite(d_sorted[:, k_floor]), d_sorted[:, k_floor], dist_lo)

    # 3-regime mixture:
    #   35% small-moveout (anchored to k nearest stations: compact local/sub-network clusters)
    #   45% medium/regional (log-skewed between local d_kmin and dist_hi)
    #   20% large/network-wide (teleseismic / full-aperture tail)
    perm = np.random.permutation(n_src)
    n_sm = int(round(0.35 * n_src))
    n_md = int(round(0.45 * n_src))
    idx_sm = perm[:n_sm]
    idx_md = perm[n_sm : n_sm + n_md]
    idx_lg = perm[n_sm + n_md :]

    dist_thresh = np.empty((n_src, 1), dtype=np.float64)

    # (a) Small-moveout bucket: target a small station count k (log-uniform)
    if len(idx_sm) > 0:
        k_lo = min(n_sta, max(1, int(np.ceil(min_sta)) + 1))
        k_hi = min(n_sta, max(k_lo + 2, int(round(0.20 * n_sta))), 18)
        k_hi = max(k_lo, k_hi)
        k_tgt = np.round(np.exp(np.random.uniform(np.log(k_lo), np.log(k_hi), size=len(idx_sm)))).astype(int)
        k_tgt = np.clip(k_tgt - 1, 0, n_sta - 1)
        d_k = d_sorted[idx_sm, k_tgt]
        d_k = np.where(np.isfinite(d_k), d_k, d_kmin[idx_sm])
        dist_thresh[idx_sm, 0] = np.minimum(
            max_src_sta_dist_km,
            d_k * np.random.uniform(1.02, 1.25, size=len(idx_sm)),
        )

    # (b) Medium/regional bucket: anchored at each event's local d_kmin (not giant global dist_lo)
    if len(idx_md) > 0:
        lo_md = np.minimum(d_kmin[idx_md], dist_hi)
        span_md = np.maximum(dist_hi - lo_md, 10.0)
        dist_thresh[idx_md, 0] = lo_md + beta(1.5, 4.0).rvs(size=len(idx_md)) * span_md

    # (c) Large/network-wide bucket
    # if len(idx_lg) > 0:
    #     lo_lg = np.minimum(d_kmin[idx_lg], dist_hi)
    #     span_lg = np.maximum(dist_hi - lo_lg, 10.0)
    #     dist_thresh[idx_lg, 0] = lo_lg + np.minimum(
    #         max_src_sta_dist_km,
    #         2.5 * beta(1.2, 3.0).rvs(size=len(idx_lg)) * span_lg,
    #     )

    # (c) Large/network-wide bucket (clamp the whole sum, not just the offset)
    if len(idx_lg) > 0:
        lo_lg = np.minimum(d_kmin[idx_lg], dist_hi)
        span_lg = np.maximum(dist_hi - lo_lg, 10.0)
        dist_thresh[idx_lg, 0] = np.minimum(
            max_src_sta_dist_km,
            lo_lg + 2.5 * beta(1.2, 3.0).rvs(size=len(idx_lg)) * span_lg,
        )

    # Soft depth bonus only on medium/large events (d_sorted already includes 3D depth for small events)
    # ev_depth_km = np.maximum(0.0, -src_lla[:, 2] / 1000.0)
    # if len(idx_md) > 0:
    #     dist_thresh[idx_md, 0] += np.random.uniform(0.0, 0.4, size=len(idx_md)) * ev_depth_km[idx_md]
    # if len(idx_lg) > 0:
    #     dist_thresh[idx_lg, 0] += np.random.uniform(0.0, 0.6, size=len(idx_lg)) * ev_depth_km[idx_lg]

    # Clamp after depth bonus as well
    ev_depth_km = np.maximum(0.0, -src_lla[:, 2] / 1000.0)
    if len(idx_md) > 0:
        dist_thresh[idx_md, 0] = np.minimum(
            max_src_sta_dist_km,
            dist_thresh[idx_md, 0] + np.random.uniform(0.0, 0.4, size=len(idx_md)) * ev_depth_km[idx_md],
        )
    if len(idx_lg) > 0:
        dist_thresh[idx_lg, 0] = np.minimum(
            max_src_sta_dist_km,
            dist_thresh[idx_lg, 0] + np.random.uniform(0.0, 0.6, size=len(idx_lg)) * ev_depth_km[idx_lg],
        )

    # Per-event relative P/S radius jitter and Gaussian fade (keeps small events tight)
    spc_thresh_rand = np.maximum(0.5, 0.05 * dist_thresh)
    spc_random = np.maximum(1.0, 0.12 * dist_thresh)

    dist_thresh_p = dist_thresh + spc_thresh_rand * np.random.laplace(size=(n_src, 1))
    dist_thresh_s = dist_thresh + spc_thresh_rand * np.random.laplace(size=(n_src, 1))

    p_mask = valid_p & ((sr_dist_km + spc_random * np.random.randn(n_src, n_sta)) < dist_thresh_p)
    s_mask = valid_s & ((sr_dist_km + spc_random * np.random.randn(n_src, n_sta)) < dist_thresh_s)

    p_idx = np.argwhere(p_mask)
    s_idx = np.argwhere(s_mask)

    arr_parts = []
    if len(p_idx) > 0:
        # ev_p = np.where(excess_p[p_idx[:, 0], p_idx[:, 1]], -1, p_idx[:, 0])

        # In Step 3 when building arr_parts: keep picks in P_day, unassociate beyond max_src_sta_dist_km
        out_p = sr_dist_km[p_idx[:, 0], p_idx[:, 1]] > max_src_sta_dist_km
        ev_p = np.where(excess_p[p_idx[:, 0], p_idx[:, 1]] | out_p, -1, p_idx[:, 0])

        arr_parts.append(np.column_stack([
            abs_arrivals[p_idx[:, 0], p_idx[:, 1], 0],
            p_idx[:, 1],
            ev_p,
            src_times[p_idx[:, 0]],
            np.zeros(len(p_idx)),
        ]))
    if len(s_idx) > 0:
        # ev_s = np.where(excess_s[s_idx[:, 0], s_idx[:, 1]], -1, s_idx[:, 0])

        out_s = sr_dist_km[s_idx[:, 0], s_idx[:, 1]] > max_src_sta_dist_km
        ev_s = np.where(excess_s[s_idx[:, 0], s_idx[:, 1]] | out_s, -1, s_idx[:, 0])

        arr_parts.append(np.column_stack([
            abs_arrivals[s_idx[:, 0], s_idx[:, 1], 1],
            s_idx[:, 1],
            ev_s,
            src_times[s_idx[:, 0]],
            np.ones(len(s_idx)),
        ]))

    arrivals = np.vstack(arr_parts) if arr_parts else np.empty((0, 5), dtype=np.float64)

    # 4. Random pick dropout (with optional higher dropout on S picks)
    drop_p = float(np.random.uniform(drop_pick_range[0], drop_pick_range[1]))
    s_extra = float(np.random.uniform(s_extra_range[0], s_extra_range[1]))
    keep_p = max(1e-4, 1.0 - drop_p)
    keep_s = max(1e-4, 1.0 - float(np.clip(drop_p + s_extra, 0.0, 0.90)))
    p_false_is_p = keep_p / (keep_p + keep_s)
    p_false_is_s = 1.0 - p_false_is_p

    if len(arrivals) > 0:
        drop_probs = np.clip(drop_p + s_extra * arrivals[:, 4], 0.0, 0.90)
        arrivals = arrivals[np.random.rand(len(arrivals)) >= drop_probs]

    # 4b. Sample temporary station outages (10-30% of stations off for a contiguous sub-window)
    has_outage = bool(n_sta >= 4 and (np.random.rand() < 0.7))
    if has_outage:
        n_out = max(1, int(round(n_sta * np.random.uniform(0.10, 0.30))))
        out_stas = np.random.choice(n_sta, size=n_out, replace=False)
        out_dur = float(np.random.uniform(0.15, 0.45) * false_dur)
        out_t0 = float(np.random.uniform(0.0, max(0.0, false_dur - out_dur)))
        out_t1 = out_t0 + out_dur

        if len(arrivals) > 0:
            in_out_sta = np.isin(arrivals[:, 1].astype(np.int64), out_stas)
            in_out_time = (arrivals[:, 0] >= out_t0) & (arrivals[:, 0] <= out_t1)
            arrivals = arrivals[~(in_out_sta & in_out_time)]

    # 5. Filter positive sources by soft station-density counts AND interior [lat_range, lon_range]

    lon_in_0, lon_in_1 = float(lon_range[0]), float(lon_range[1])
    if (lon_in_1 - lon_in_0) >= 359.0:
        in_lon = np.ones(n_src, dtype=bool)
    else:
        in_span = (lon_in_1 - lon_in_0) % 360.0
        in_lon = ((src_lla[:, 1] - lon_in_0) % 360.0) <= in_span

    in_interior = (
        (src_lla[:, 0] >= lat_range[0]) & (src_lla[:, 0] <= lat_range[1]) & in_lon
    )

    if len(arrivals) > 0 and n_src > 0:
        tree_stas = cKDTree(locs_cart)
        lp_radius = tree_stas.query_ball_point(locs_cart, r=3.0 * count_kernel_m)
        sta_mass = np.array([
            1.0 / max(1e-6, float(np.exp(-0.5 * (np.linalg.norm(locs_cart[nbrs] - locs_cart[j], axis=1) / count_kernel_m) ** 2).sum()))
            for j, nbrs in enumerate(lp_radius)
        ], dtype=np.float64)

        # w_picks = np.zeros(n_src, dtype=np.float64)
        # w_stas = np.zeros(n_src, dtype=np.float64)
        # for ev_i in range(n_src):
        #     m_ev = arrivals[:, 2].astype(np.int64) == ev_i
        #     if m_ev.any():
        #         s_ev = arrivals[m_ev, 1].astype(np.int64)
        #         w_picks[ev_i] = float(sta_mass[s_ev].sum())
        #         w_stas[ev_i] = float(sta_mass[np.unique(s_ev)].sum())

        ev_c = arrivals[:, 2].astype(np.int64)
        st_c = arrivals[:, 1].astype(np.int64)
        m_v = ev_c >= 0
        w_picks = np.bincount(ev_c[m_v], weights=sta_mass[st_c[m_v]], minlength=n_src)
        ev_sta = np.unique(ev_c[m_v] * n_sta + st_c[m_v])
        w_stas = np.bincount(ev_sta // n_sta, weights=sta_mass[ev_sta % n_sta], minlength=n_src)

        keep_ev = in_interior & (w_picks >= min_picks) & (w_stas >= min_sta)
    else:
        keep_ev = np.zeros(n_src, dtype=bool)

    kept_ev_idx = np.where(keep_ev)[0]
    if len(kept_ev_idx) > 0:
        kept_ev_idx = kept_ev_idx[np.argsort(src_times[kept_ev_idx], kind="mergesort")]
    perm_ev = np.full(n_src, -1, dtype=np.int64)
    perm_ev[kept_ev_idx] = np.arange(len(kept_ev_idx), dtype=np.int64)

    # Remap arrivals: inactive / out-of-domain picks stay in P_day with src_idx = -1
    if len(arrivals) > 0:
        ev_col = arrivals[:, 2].astype(np.int64)
        valid_ev = ev_col >= 0
        arrivals[valid_ev, 2] = perm_ev[ev_col[valid_ev]]
        arrivals[arrivals[:, 2] < 0, 3] = 0.0 ## Overwrite origin time to "treat" like false arrival

    # 6. Coda, correlated false picks & network-wide spikes
    parts = [arrivals] if len(arrivals) > 0 else []
    if len(arrivals) > 0 and coda_rate > 0:
        coda_mask = np.random.rand(len(arrivals)) < coda_rate
        n_coda = int(coda_mask.sum())
        if n_coda > 0:
            coda_t = arrivals[coda_mask, 0] + np.random.uniform(coda_win[0], coda_win[1], size=n_coda)
            coda_sta = arrivals[coda_mask, 1]
            # in_bounds = (coda_t >= 0.0) & (coda_t <= duration)
            # in_bounds = (coda_t >= 0.0) & (coda_t <= false_dur)
            in_bounds = (coda_t >= 0.0) & (coda_t <= false_dur)
            if in_bounds.any():
                coda_t, coda_sta = coda_t[in_bounds], coda_sta[in_bounds]
                parts.append(np.column_stack([coda_t, coda_sta, -np.ones(len(coda_t)), np.zeros(len(coda_t)), -np.ones(len(coda_t))]))

    target_false_per_sta_day = float(np.exp(np.random.uniform(
        np.log(max(target_false_per_sta_day_range[0], 1e-3)),
        np.log(max(target_false_per_sta_day_range[1], 1e-3)),
    )))
    false_rate = target_false_per_sta_day / SEC_PER_DAY
    n_false = int(np.random.poisson(false_rate * false_dur * n_sta))
    if n_false > 0:
        false_times = _sample_corr_times(n_false, t_max=false_dur, quiet_interval=quiet_bin_slice)

        # Day-varying station heterogeneity (0.3 = uniform, 1.2 = ~22x p90/p10 spread)
        sta_sigma = float(np.random.uniform(0.3, 1.2))
        sta_w = np.random.lognormal(0.0, sta_sigma, size=n_sta)

        # Occasionally inject 1-3 chattering/noisy stations (5-15x rate)
        if n_sta >= 5 and np.random.rand() < 0.25:
            n_hot = np.random.randint(1, max(2, min(4, int(0.05 * n_sta) + 1)))
            hot_idx = np.random.choice(n_sta, size=n_hot, replace=False)
            sta_w[hot_idx] *= np.random.uniform(5.0, 15.0, size=n_hot)

        sta_w /= sta_w.sum()
        parts.append(np.column_stack([
            false_times,
            np.random.choice(n_sta, size=n_false, p=sta_w),
            -np.ones(n_false),
            np.zeros(n_false),
            -np.ones(n_false),
        ]))

    # 6b. Optional network-wide simultaneous noise spikes (kept outside quiet_t0..quiet_t1 & bounded to [0, duration])
    if n_sta >= 4 and (np.random.rand() < spike_prob):
        spike_rate = max_spikes_per_day / SEC_PER_DAY
        n_spikes = int(np.random.poisson(spike_rate * false_dur))
        if n_spikes > 0:
            spike_time_spread = max(0.05, 0.15 * src_t_kernel)
            active_len = max(0.0, false_dur - (quiet_t1_f - quiet_t0_f))
            if active_len > 0.0:
                u = np.random.uniform(0.0, active_len, size=n_spikes)
                spike_times = np.where(u < quiet_t0_f, u, u + (quiet_t1_f - quiet_t0_f))
            else:
                spike_times = np.random.uniform(0.0, false_dur, size=n_spikes)

            lo_ext = max(2, int(np.floor(0.35 * n_sta)))
            n_ext = np.random.randint(lo_ext, n_sta + 1, size=n_spikes)

            sp_t_list, sp_sta_list = [], []
            for j in range(n_spikes):
                st_j = np.random.choice(n_sta, size=int(n_ext[j]), replace=False)
                t_j = spike_times[j] + np.random.randn(int(n_ext[j])) * spike_time_spread
                # in_b = (t_j >= 0.0) & (t_j <= false_dur) & ~((t_j >= quiet_t0) & (t_j <= quiet_t1))
                in_b = (t_j >= 0.0) & (t_j <= false_dur) & ~((t_j >= quiet_t0_f) & (t_j <= quiet_t1_f))
                if in_b.any():
                    sp_t_list.append(t_j[in_b])
                    sp_sta_list.append(st_j[in_b])

            if sp_t_list:
                sp_t = np.concatenate(sp_t_list)
                sp_sta = np.concatenate(sp_sta_list)
                parts.append(np.column_stack([
                    sp_t,
                    sp_sta,
                    -np.ones(len(sp_t)),
                    np.zeros(len(sp_t)),
                    -np.ones(len(sp_t)),
                ]))

    P_day = np.vstack(parts) if parts else np.empty((0, 5), dtype=np.float64)
    if len(P_day) > 0:
        if has_outage:
            in_out_sta = np.isin(P_day[:, 1].astype(np.int64), out_stas)
            in_out_time = (P_day[:, 0] >= out_t0) & (P_day[:, 0] <= out_t1)
            P_day = P_day[~(in_out_sta & in_out_time)]
        P_day = P_day[np.argsort(P_day[:, 0])]

    # Assemble origins_day (depth_km positive down, matching AFRLDayDataset) & assocs_day
    if len(kept_ev_idx) > 0:
        origins_day = np.column_stack([
            src_times[kept_ev_idx],
            src_lla[kept_ev_idx, 0],
            src_lla[kept_ev_idx, 1],
            -src_lla[kept_ev_idx, 2] / 1000.0,
            src_mag[kept_ev_idx],
        ])
    else:
        origins_day = np.empty((0, 5), dtype=np.float64)


    # 1. Build assocs_day & save TRUE unflipped phases BEFORE perturbing P_day[:, 4]
    if len(P_day) > 0:
        true_ph_day = P_day[:, 4].copy().astype(np.int64)  # -1 for noise, 0=P, 1=S for true picks
    else:
        true_ph_day = np.empty((0,), dtype=np.int64)

    if len(P_day) > 0 and len(kept_ev_idx) > 0:
        assoc_mask = P_day[:, 2] >= 0
        assocs_day = np.column_stack([
            P_day[assoc_mask, 2],  # ev_idx
            P_day[assoc_mask, 0],  # t_arr
            P_day[assoc_mask, 1],  # sta_idx
            P_day[assoc_mask, 4],  # TRUE ph_code (0=P, 1=S)
        ])
    else:
        assocs_day = np.empty((0, 4), dtype=np.float64)

    # 2. Assign random phases to noise picks (matching s_extra ratio) & perturb observed P_day phases
    if len(P_day) > 0:
        irand = np.where(P_day[:, 4] < 0)[0]
        if len(irand) > 0:
            P_day[irand, 4] = np.random.choice(
                [0.0, 1.0], size=len(irand), p=[p_false_is_p, p_false_is_s]
            )
        if perturb_phase[1] > 0:
            flip_frac = float(np.random.uniform(perturb_phase[0], perturb_phase[1]))
            n_flip = int(len(P_day) * flip_frac)
            if n_flip > 0:
                iflip = np.random.choice(len(P_day), size=n_flip, replace=False)
                P_day[iflip, 4] = np.mod(P_day[iflip, 4] + 1.0, 2.0)

    return P_day, origins_day, assocs_day, true_ph_day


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


def _build_domain_scale_params(
    state: dict,
    lvl_dict: dict,
    lvl_idx: int,
    config: dict,
    rbest: np.ndarray,
    mn: np.ndarray,
    use_spherical: bool,
    use_global: bool,
    domain_radius_m: float,
) -> tuple[float, dict]:
    if "depth_boost" not in lvl_dict:
        raise KeyError(
            f"Missing 'depth_boost' in lvl_dict (level {lvl_idx}). "
            "Save lvl_dict['depth_boost'] during graph build instead of recomputing eff_xy / eff_z."
        )

    tl_list = state.get("time_lapse_by_level")
    if tl_list is None or lvl_idx >= len(tl_list):
        raise KeyError(
            f"Missing state['time_lapse_by_level'][{lvl_idx}] in domain dict. "
            "Rebuild the domain dict so n_cycles and dt_cycle are supplied explicitly."
        )
    tl_info = tl_list[lvl_idx]
    if "n_cycles" not in tl_info or "dt_cycle" not in tl_info:
        raise KeyError(
            f"Missing 'n_cycles' or 'dt_cycle' in state['time_lapse_by_level'][{lvl_idx}]."
        )

    n_cycles = int(tl_info["n_cycles"])
    dt_cycle = float(tl_info["dt_cycle"])
    if n_cycles <= 0 or dt_cycle <= 0.0:
        raise ValueError(
            f"Invalid time-lapse settings at level {lvl_idx}: n_cycles={n_cycles}, dt_cycle={dt_cycle}"
        )
    win_dur = float(n_cycles * dt_cycle)

    eff_xy = float(lvl_dict["eff_sigmas_level"]["sigma_xy"])
    eff_t = max(float(lvl_dict["eff_sigmas_level"]["sigma_t"]), 1e-6)
    depth_boost = float(lvl_dict["depth_boost"])

    src_x_kernel = eff_xy * 0.65
    src_z_kernel = src_x_kernel / depth_boost
    src_t_kernel = eff_t * 0.65

    # 13 static level/domain keys only; per-sample keys (sta_to_src_ratio,
    # sta_dist_q10/q50/q90_m, use_phase_types) are attached inside each sample builder.
    scale_params = {
        "scale_rel": eff_xy,
        "scale_time": eff_xy / eff_t,
        "kernel_sig_t": float(lvl_dict["kernel_sig_t"]),
        "src_x_kernel": src_x_kernel,
        "src_z_kernel": src_z_kernel,
        "src_t_kernel": src_t_kernel,
        "time_shift_range": win_dur,
        "depth_boost": depth_boost,
        "rbest": rbest,
        "mn": mn,
        "use_spherical": bool(use_spherical),
        "use_global": bool(use_global),
        "domain_radius_m": float(domain_radius_m),
    }
    return win_dur, scale_params


def _compute_sta_edge_quantiles_m(
    locs_cart: np.ndarray,
    A_sta_sta: np.ndarray,
    fallback_m: float,
) -> tuple[float, float, float]:
    f = float(fallback_m)
    if A_sta_sta.ndim != 2 or A_sta_sta.shape[1] == 0 or len(locs_cart) < 2:
        return f, f, f

    d_m = np.linalg.norm(locs_cart[A_sta_sta[1]] - locs_cart[A_sta_sta[0]], axis=1)
    d_nonzero = d_m[np.isfinite(d_m) & (d_m >= 1.0)]  # drop self-loops, colocated pairs, NaN/Inf
    if d_nonzero.size == 0:
        return f, f, f

    q10, q50, q90 = np.quantile(d_nonzero, [0.1, 0.5, 0.9])
    return float(q10), float(q50), float(q90)


def _resolve_depth_floor_fn(
    use_depth_floor: bool,
    depth_floor_path,
    depth_floor_buffer_m,
    fallback_fn=None,
    override_fn=_UNSET,
    # cache: _LazyModelCache | None = None,
    cache: Optional[_LazyModelCache] = None,
    label: str = "domain",
):
    # 1. Explicit override always wins (including override_fn=None to force-disable)
    if override_fn is not _UNSET:
        df_id = ("override", id(override_fn)) if override_fn is not None else None
        return override_fn, df_id

    # 2. Respect state["use_depth_floor"]
    if not use_depth_floor:
        return None, None

    # 3. Prefer saved path from state, then fall back to fallback_fn
    if depth_floor_path is not None:
        df_key = (str(depth_floor_path), float(depth_floor_buffer_m or 0.0))
        loader = lambda k: LatLonSurfaceGrid(
            k[0], buffer_m=k[1], interp_mode="bilinear"
        ).cpu().eval()
        fn = cache.get(df_key, loader) if cache is not None else loader(df_key)
        return fn, df_key

    if fallback_fn is not None:
        return fallback_fn, ("fallback", id(fallback_fn))

    print(f"[WARN] '{label}' has use_depth_floor=True, but no depth_floor_fn/path available.")
    return None, None



class AFRLDayDataset(Dataset):
    # AFRL daily picks have no reliable P/S phase labels.
    FORCE_USE_PHASE_TYPES = False

    def __init__(
        self,
        manifest_path: str,
        static_state_path: str,
        config: dict,
        trv_fn,
        depth_floor_fn=None,                # Optional CPU-only picklable LatLonSurfaceGrid
        n_batch: int = 2,
        total_steps: int = 50000,
        subgraph_mode: str = "static",      # "static" or "dynamic"
        lvl_idx: int = 0,
        n_src_query: int = 4096 * 6,
        n_assoc_query: int = 128 * 2,
        p_event_centered: float = 0.75,
        dyn_min_src_score: float = 4.5,
        dyn_min_pair_coh: float = 0.45,
        split: str = "train",               # "train", "val", or "all"
        val_years: tuple = (2022, 2023),
        filter_low_pick_window_events: bool = True,
        min_win_picks_per_event: int = 5,
        windows_per_day: int = 1,
        seed: int = 42,
        use_balanced_queries: bool = True,
        src_query_ratios: dict = None,
        assoc_query_ratios: dict = None,
    ):
        super().__init__()
        self.config = config
        self.trv_fn = trv_fn
        self.depth_floor_fn = depth_floor_fn

        self.n_batch = int(n_batch)
        self.total_steps = int(total_steps)
        self.subgraph_mode = str(subgraph_mode)
        self.lvl_idx = int(lvl_idx)
        self.n_src_query = int(n_src_query)
        self.n_assoc_query = int(n_assoc_query)
        self.p_event_centered = float(p_event_centered)
        self.dyn_min_src_score = float(dyn_min_src_score)
        self.dyn_min_pair_coh = float(dyn_min_pair_coh)
        self.filter_low_pick_window_events = bool(filter_low_pick_window_events)
        self.min_win_picks_per_event = int(min_win_picks_per_event)
        self.use_phase_types = self.FORCE_USE_PHASE_TYPES

        # 1. Load manifest (directory of shards or single file) and filter split
        m_path = pathlib.Path(manifest_path)
        if m_path.is_dir():
            shard_paths = sorted(m_path.glob("manifest_task_*.pt"))
            assert len(shard_paths) > 0, f"No manifest_task_*.pt shards found in {m_path}"
            all_days = []
            for sp in shard_paths:
                all_days.extend(torch.load(sp, map_location="cpu", weights_only=False)["days"])
            seen_paths, unique_days = set(), []
            for d in sorted(all_days, key=lambda x: (int(x.get("year", 0)), int(x.get("doy", 0)), x["path"])):
                if d["path"] not in seen_paths:
                    seen_paths.add(d["path"])
                    unique_days.append(d)
            all_days = unique_days
            self.manifest = {"days": all_days, "n_shards": len(shard_paths)}
        else:
            self.manifest = torch.load(m_path, map_location="cpu", weights_only=False)
            all_days = self.manifest["days"]

        if split == "train":
            self.days = [d for d in all_days if int(d["year"]) not in val_years]
        elif split == "val":
            self.days = [d for d in all_days if int(d["year"]) in val_years]
        else:
            self.days = list(all_days)
        assert len(self.days) > 0, f"No days found for split='{split}' in {manifest_path}"

        # 2. Load static state locally — only the attributes assigned below stay alive
        state = torch.load(static_state_path, map_location="cpu", weights_only=False)

        self.use_spherical = bool(state.get("use_spherical", False))
        self.earth_a = 6371e3 if self.use_spherical else 6378137.0
        self.earth_e = 0.0 if self.use_spherical else 8.18191908426215e-2
        self.mn = np.asarray(state["mn"], dtype=np.float64)
        self.rbest = np.asarray(state["rbest"], dtype=np.float64)
        self.mn_t = torch.as_tensor(self.mn, dtype=torch.float64).reshape(1, 3)
        self.rbest_t = torch.as_tensor(self.rbest, dtype=torch.float64)

        self.locs_cart_all = np.asarray(state["locs_cart"], dtype=np.float64)
        self.max_src_sta_dist_km = float(state["max_src_sta_dist_km"])
        self.k_top = int(state["config_params"]["k_top"])
        self.primary_cache_path = state.get("primary_cache_path", None)

        self.lat_range = tuple(state.get("lat_range_extend", (-90.0, 90.0)))
        self.lon_range = tuple(state.get("lon_range_extend", (-180.0, 180.0)))
        self.depth_range = tuple(state.get("depth_range", (-700000.0, 0.0)))
        self.is_global_lon = (self.lon_range[1] - self.lon_range[0]) >= 359.0
        self.use_global = bool(state.get("use_global", self.is_global_lon))
        self.domain_radius_m = float(state.get("domain_radius_m", 2.0e7 if self.use_global else 1.0e6))

        if state.get("use_depth_floor", False) and self.depth_floor_fn is None:
            print("[WARN] static_state has use_depth_floor=True, but depth_floor_fn=None was passed.")



        # # Right after reading state["use_depth_floor"]:
        # use_df = bool(state.get("use_depth_floor", False))
        # if self.depth_floor_fn is None and use_df:
        #     df_path = state.get("depth_floor_path")
        #     if df_path is not None:
        #         df_buf = float(state.get("depth_floor_buffer_m", 0.0))
        #         self.depth_floor_fn = LatLonSurfaceGrid(
        #             str(df_path), buffer_m=df_buf, interp_mode="bilinear"
        #         ).cpu().eval()
        #     else:
        #         print("[WARN] static_state has use_depth_floor=True, but depth_floor_fn=None and no depth_floor_path saved.")

        # 3. Extract only the active multires level (other levels are dropped with `state`)
        lvl_dict = state["multires_graph"]["levels"][self.lvl_idx]
        self.lvl_dict = lvl_dict
        self.intra_dict = lvl_dict.get(
            "intra_graph",
            state["multires_graph"]["intra_graphs"][self.lvl_idx],
        )
        self.trv_even_all = state["trv_by_level"][self.lvl_idx]["trv_even"]
        self.trv_odd_all = state["trv_by_level"][self.lvl_idx]["trv_odd"]

        # 4. Derive window duration & warped-space kernels via shared helper
        self.win_dur, self.scale_params = _build_domain_scale_params(
            state=state,
            lvl_dict=lvl_dict,
            lvl_idx=self.lvl_idx,
            config=self.config,
            rbest=self.rbest,
            mn=self.mn,
            use_spherical=self.use_spherical,
            use_global=self.use_global,
            domain_radius_m=self.domain_radius_m,
        )
        # Local `state` goes out of scope on return — unused levels, trv_by_level entries,
        # time_lapse_by_level, locs_lla, remaining config_params, and any static_topo_by_level
        # inside the static state file are freed automatically.

        # 5. Precompute static 3D grid coordinates (unwarped + warped)
        self.X_3d_lla = np.vstack([
            np.asarray(lvl_dict["X_even"], dtype=np.float64),
            np.asarray(lvl_dict["X_odd"], dtype=np.float64),
        ])
        self.X_3d_cart = self.ftrns1(self.X_3d_lla)
        self.src_km_unwarped = self.X_3d_cart / 1000.0
        self.X_3d_warped = self.warp_cart_np(self.X_3d_cart)

        self.X_3d_depth_ok = self._above_depth_floor(self.X_3d_lla)
        n_below_floor = int((~self.X_3d_depth_ok).sum())
        if self.depth_floor_fn is not None and n_below_floor > 0:
            print(
                f"[WARN] {n_below_floor}/{len(self.X_3d_lla)} static 3D grid nodes sit below depth_floor_fn "
                f"(static_state use_depth_floor={state.get('use_depth_floor', False)})."
            )

        # 6. Day cache & shuffled day schedule
        self._day_cache = OrderedDict()
        self._day_cache_size = 1

        rng = np.random.default_rng(seed)
        wpd = max(1, int(windows_per_day))
        n_days = len(self.days)
        n_needed = self.total_steps * self.n_batch
        n_day_slots = (n_needed + wpd - 1) // wpd
        repeats = (n_day_slots // n_days) + 1
        base_days = np.concatenate([rng.permutation(n_days) for _ in range(repeats)])[:n_day_slots]
        self.day_index_map = np.repeat(base_days, wpd)[:n_needed]

        self.use_balanced_queries = bool(use_balanced_queries)
        self.src_query_ratios = src_query_ratios
        self.assoc_query_ratios = assoc_query_ratios


        # self.k_top = int(self.state["config_params"]["k_top"])
        # del self.state

    def ftrns1(self, x_lla: np.ndarray) -> np.ndarray:
        return (self.rbest @ (lla2ecef(x_lla, e=self.earth_e, a=self.earth_a) - self.mn).T).T

    def warp_cart_np(self, cart_np: np.ndarray) -> np.ndarray:
        if len(cart_np) == 0:
            return np.empty((0, 3), dtype=np.float32)
        with torch.no_grad():
            w = warp_cart_ellipsoidal_torch(
                torch.as_tensor(cart_np, dtype=torch.float64),
                rbest=self.rbest_t,
                mn=self.mn_t,
                depth_boost=self.scale_params["depth_boost"],
                use_spherical=self.use_spherical,
            )
        return w.to(torch.float32).numpy()


    def _above_depth_floor(self, lla: np.ndarray) -> np.ndarray:
        if self.depth_floor_fn is None or len(lla) == 0:
            return np.ones(len(lla), dtype=bool)
        z_floor_m = eval_depth_floor_m(lla, self.depth_floor_fn)
        return lla[:, 2] >= z_floor_m


    def _load_day(self, path: str) -> dict:
        if path in self._day_cache:
            self._day_cache.move_to_end(path)
            return self._day_cache[path]
        if self._day_cache_size <= 0:
            return torch.load(path, map_location="cpu", weights_only=False)
        while len(self._day_cache) >= self._day_cache_size:
            self._day_cache.popitem(last=False)
        day = torch.load(path, map_location="cpu", weights_only=False)
        self._day_cache[path] = day
        return day

    def __len__(self) -> int:
        return self.total_steps


    def _build_single_sample(self, day_meta: dict) -> dict:
        day = self._load_day(day_meta["path"])

        locs_day = np.asarray(day["locs_use"], dtype=np.float64)         # [N_sta_day, 3]
        global_sta_idx = np.asarray(day["global_sta_idx"], dtype=np.int64)
        locs_cart_day = self.locs_cart_all[global_sta_idx]
        locs_km_day = locs_cart_day / 1000.0

        P_day = np.asarray(day["P"], dtype=np.float64)                   # [N_picks, 5]
        origins_day = np.asarray(day["origins"], dtype=np.float64)       # [N_ev, 5]: (t_sec, lat, lon, depth_km, mb)
        assocs_day = np.asarray(day["assocs"], dtype=np.float64)         # [N_assocs, 4]: (ev_idx, t_arr, sta_idx, ph_code)

        if len(origins_day) > 0 and self.depth_floor_fn is not None:
            ev_lla_day = np.column_stack([
                origins_day[:, 1],
                origins_day[:, 2],
                -origins_day[:, 3] * 1000.0,  # km positive down -> m negative beneath sea level
            ])
            ev_depth_ok_day = self._above_depth_floor(ev_lla_day)
        else:
            ev_depth_ok_day = np.ones(len(origins_day), dtype=bool)

        # Step 1: sample window start t0 in [0, 86400 - win_dur]
        max_t0 = max(0.0, 86400.0 - self.win_dur)
        valid_center_ev = np.where(ev_depth_ok_day)[0]
        if valid_center_ev.size > 0 and (np.random.rand() < self.p_event_centered):
            ev_pick = int(valid_center_ev[np.random.randint(0, valid_center_ev.size)])
            t_ev = float(origins_day[ev_pick, 0])
            offset_in_win = float(np.random.uniform(0.15 * self.win_dur, 0.85 * self.win_dur))
            t0 = float(np.clip(t_ev - offset_in_win, 0.0, max_t0))
        else:
            t0 = float(np.random.uniform(0.0, max_t0))

        t1 = t0 + self.win_dur

        # 2. Extract subgraph & remap window picks onto sub["active_sta"]
        trv_e_day = self.trv_even_all[:, global_sta_idx, :]
        trv_o_day = self.trv_odd_all[:, global_sta_idx, :]
        A_sta_sta = np.asarray(day["A_sta_sta"], dtype=np.int64)

        extractor = StaggeredSubgraphExtractor(
            P=P_day,
            locs=locs_day,
            level_dict=self.lvl_dict,
            intra_graph_dict=self.intra_dict,
            trv_even=trv_e_day,
            trv_odd=trv_o_day,
            A_sta_sta=A_sta_sta,
            k_top= self.k_top, # int(self.state["config_params"]["k_top"]),
            device= "cpu",
            max_src_sta_dist_km=self.max_src_sta_dist_km,
            dist_coords_src_km=self.src_km_unwarped,
            dist_coords_sta_km=locs_km_day,
            use_phase_types=self.use_phase_types,
        )

        if self.subgraph_mode == "static":
            static_topo = day["static_topo_by_level"][self.lvl_idx]
            sub = extractor.extract_static_window_features(
                static_topo=static_topo,
                t0=t0,
            )
        else:
            sub = extractor.extract_subgraph(
                t0=t0,
                min_t=0.0,
                max_t=self.win_dur,
                min_src_score=self.dyn_min_src_score,
                min_pair_coh=self.dyn_min_pair_coh,
            )

        # Guard against empty subgraphs (e.g., offline day or quiet dynamic window)
        if int(sub["active_sta"].numel()) == 0 or int(sub["active_node_3d"].numel()) == 0:
            return {"tpick": torch.empty(0, dtype=torch.float32)}

        # Slice window picks in [t0, t1 + max_trv] (relative to t0) and remap onto active_sta
        max_trv = float(extractor.max_trv)
        pad = 3.0 * float(self.scale_params["kernel_sig_t"])
        if len(P_day) > 0:
            # p_mask = (P_day[:, 0] >= t0) & (P_day[:, 0] <= t1 + max_trv)
            p_mask = (P_day[:, 0] >= (t0 - pad)) & (P_day[:, 0] <= (t1 + max_trv + pad))
            P_win = P_day[p_mask]
        else:
            p_mask = np.zeros(0, dtype=bool)
            P_win = np.empty((0, 5), dtype=np.float64)

        tpick_win = torch.as_tensor(P_win[:, 0] - t0, dtype=torch.float32)
        ipick_win = torch.as_tensor(P_win[:, 1], dtype=torch.long)
        phase_win = torch.as_tensor(P_win[:, 4], dtype=torch.long)

        tpick, ipick, phase_label, _ = extractor.remap_picks_to_subgraph(
            sub=sub,
            tpick=tpick_win,
            ipick=ipick_win,
            phase_label=phase_win,
            trv_out_q=None,
        )
        n_picks_win = int(tpick.shape[0])

        del extractor

        # Active stations in subgraph (matches locs_use_cart = locs_cart_day[sub["active_sta"]])
        active_sta_np = sub["active_sta"].numpy().astype(np.int64)
        locs_act_lla = locs_day[active_sta_np]
        locs_act_cart = locs_cart_day[active_sta_np]

        # 3. Ground-truth origins inside [t0, t1] -> [lat, lon, depth_m (neg), t_rel]
        if len(origins_day) > 0:
            ev_mask = (origins_day[:, 0] >= t0) & (origins_day[:, 0] <= t1) & ev_depth_ok_day
            ev_indices = np.where(ev_mask)[0]
        else:
            ev_indices = np.empty((0,), dtype=np.int64)

        # Evaluate valid (gt_event, active_station, phase) domain: finite non-neg TauP tt AND chord dist <= max_src_sta_dist_km
        valid_ev_sta = np.zeros((len(ev_indices), len(active_sta_np), 2), dtype=bool)
        if len(ev_indices) > 0 and len(active_sta_np) > 0:
            ev_sub_tmp = origins_day[ev_indices]
            gt_lla_tmp = np.column_stack([
                ev_sub_tmp[:, 1],
                ev_sub_tmp[:, 2],
                -ev_sub_tmp[:, 3] * 1000.0,
            ])
            gt_cart_tmp = self.ftrns1(gt_lla_tmp)
            dist_ev_sta_km = np.linalg.norm(
                gt_cart_tmp[:, None, :] - locs_act_cart[None, :, :], axis=-1
            ) / 1000.0
            with torch.no_grad():
                trv_gt_check = self.trv_fn(
                    torch.as_tensor(locs_act_lla, dtype=torch.float32),
                    torch.as_tensor(gt_lla_tmp, dtype=torch.float32),
                ).numpy()  # [N_ev, n_act_sta, 2]
            finite_p = np.isfinite(trv_gt_check[:, :, 0]) & (trv_gt_check[:, :, 0] >= 0.0)
            finite_s = np.isfinite(trv_gt_check[:, :, 1]) & (trv_gt_check[:, :, 1] >= 0.0)
            dist_ok = dist_ev_sta_km <= self.max_src_sta_dist_km
            valid_ev_sta = np.stack([finite_p & dist_ok, finite_s & dist_ok], axis=-1)


        # Match in-window primary associations (0=P, 1=S) to remapped window picks
        matched_assocs = []  # list of (new_ev_idx, best_k_win, ph_code)
        ev_win_pick_counts = np.zeros(len(ev_indices), dtype=np.int64)
        seen_assoc = set()
        if len(ev_indices) > 0 and len(assocs_day) > 0 and n_picks_win > 0:
            ev_old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(ev_indices)}
            tpick_np = tpick.numpy()
            ipick_np = ipick.numpy()

            day_to_act = np.full(len(locs_day), -1, dtype=np.int64)
            day_to_act[active_sta_np] = np.arange(len(active_sta_np), dtype=np.int64)

            arid_to_win_k = {}
            if "pick_arids" in day and "arids" in day and len(p_mask) > 0:
                win_arids_np = np.asarray(day["pick_arids"], dtype=np.int64)[p_mask]
                in_act_sta = np.isin(P_win[:, 1].astype(np.int64), active_sta_np)
                win_arids_np = win_arids_np[in_act_sta]
                assert len(win_arids_np) == n_picks_win, (
                    f"pick_arids misaligned with remapped picks: {len(win_arids_np)} vs {n_picks_win}"
                )
                arid_to_win_k = {int(a): k_idx for k_idx, a in enumerate(win_arids_np)}

            picks_by_sta = {}
            for k_idx in range(n_picks_win):
                picks_by_sta.setdefault(int(ipick_np[k_idx]), []).append(k_idx)

            assocs_arids_day = (
                np.asarray(day["arids"], dtype=np.int64)
                if "arids" in day
                else np.full(len(assocs_day), -1, dtype=np.int64)
            )


            in_ev = np.isin(assocs_day[:, 0].astype(np.int64), ev_indices)
            # ev_win_pick_counts = np.zeros(len(ev_indices), dtype=np.int64)
            for row_a, a_arid in zip(assocs_day[in_ev], assocs_arids_day[in_ev]):
                new_ev = ev_old_to_new.get(int(row_a[0]), -1)
                if new_ev < 0:
                    continue

                raw_s = int(row_a[2])
                if raw_s < 0 or raw_s >= len(locs_day):
                    continue
                act_s = int(day_to_act[raw_s])
                ph_code = int(row_a[3])
                if act_s < 0 or ph_code not in (0, 1):
                    continue
                if not valid_ev_sta[new_ev, act_s, ph_code]:
                    continue

                best_k = arid_to_win_k.get(int(a_arid), -1) if a_arid >= 0 else -1
                if best_k < 0:
                    t_arr_rel = float(row_a[1]) - t0
                    best_dt = 0.25
                    for k_idx in picks_by_sta.get(act_s, ()):
                        dt_match = abs(float(tpick_np[k_idx]) - t_arr_rel)
                        if dt_match <= best_dt:
                            best_dt = dt_match
                            best_k = k_idx

                if best_k >= 0:
                    key = (new_ev, best_k, ph_code)
                    if key not in seen_assoc:
                        seen_assoc.add(key)
                        matched_assocs.append(key)
                        ev_win_pick_counts[new_ev] += 1


            # Optional: drop boundary/truncated events with < min_win_picks_per_event in window
            if self.filter_low_pick_window_events:
                keep_ev_mask = ev_win_pick_counts >= self.min_win_picks_per_event
                if not np.all(keep_ev_mask):
                    old_new_to_filtered = np.full(len(ev_indices), -1, dtype=np.int64)
                    old_new_to_filtered[keep_ev_mask] = np.arange(int(keep_ev_mask.sum()), dtype=np.int64)
                    ev_indices = ev_indices[keep_ev_mask]
                    ev_win_pick_counts = ev_win_pick_counts[keep_ev_mask]
                    matched_assocs = [
                        (int(old_new_to_filtered[ne]), bk, pc)
                        for (ne, bk, pc) in matched_assocs
                        if old_new_to_filtered[ne] >= 0
                    ]
        elif self.filter_low_pick_window_events and len(ev_indices) > 0:
            ev_indices = np.empty((0,), dtype=np.int64)
            ev_win_pick_counts = np.empty((0,), dtype=np.int64)

        if len(ev_indices) > 0:
            ev_sub = origins_day[ev_indices]
            lp_srcs = np.column_stack([
                ev_sub[:, 1],
                ev_sub[:, 2],
                -ev_sub[:, 3] * 1000.0,  # Saved catalog uses km with depth positive beneath sea level
                ev_sub[:, 0] - t0,
            ])
            src_warped_gt = self.warp_cart_np(self.ftrns1(lp_srcs[:, 0:3]))
        else:
            lp_srcs = np.empty((0, 4), dtype=np.float64)
            src_warped_gt = np.empty((0, 3), dtype=np.float32)

        # 4. Fixed product node labels in WARPED space
        active_node_3d = sub["active_node_3d"].numpy().astype(np.int64)
        X_fixed_cart = self.X_3d_cart[active_node_3d]
        X_fixed_warped = self.X_3d_warped[active_node_3d]
        # X_fixed_t = sub["active_time_rel"].numpy()

        X_fixed_t = sub["active_time_rel"].numpy()
        if not np.isfinite(X_fixed_t).all() or np.max(np.abs(X_fixed_t)) > 1e7:
            raise ValueError(
                f"Corrupted active_time_rel in {day_meta.get('path')} (mode={self.subgraph_mode}, t0={t0}): "
                f"min={X_fixed_t.min():.3e}, max={X_fixed_t.max():.3e}"
            )

        sta_span_m = float(np.linalg.norm(locs_act_cart.max(axis=0) - locs_act_cart.min(axis=0))) if len(locs_act_cart) > 1 else 1.0
        src_span_m = float(np.linalg.norm(X_fixed_cart.max(axis=0) - X_fixed_cart.min(axis=0))) if len(X_fixed_cart) > 1 else 1.0
        sta_to_src_ratio = float(np.log(max(sta_span_m, 1.0) / max(src_span_m, 1.0)))

        sta_q10_m, sta_q50_m, sta_q90_m = _compute_sta_edge_quantiles_m(
            locs_act_cart,
            sub["A_sta_sta"].numpy().astype(np.int64),
            fallback_m=self.scale_params["scale_rel"],
        )

        sp_sample = {
            **self.scale_params,
            "sta_to_src_ratio": sta_to_src_ratio,
            "sta_dist_q10_m": sta_q10_m,
            "sta_dist_q50_m": sta_q50_m,
            "sta_dist_q90_m": sta_q90_m,
            "use_phase_types": self.use_phase_types,
        }


        lbls_fixed = compute_source_labels_warped(
            X_fixed_warped,
            X_fixed_t,
            src_warped_gt,
            lp_srcs[:, 3] if len(lp_srcs) > 0 else np.empty((0,)),
            self.scale_params["src_x_kernel"],
            self.scale_params["src_t_kernel"],
        )

        fixed_depth_ok = self.X_3d_depth_ok[active_node_3d]
        if not np.all(fixed_depth_ok):
            lbls_fixed[~fixed_depth_ok] = 0.0

        # 5 & 6. Nucleation and association query sampling
        if not self.use_balanced_queries:
            # --- Exact existing legacy path ---
            x_query_lla, t_query = sample_random_queries(
                lp_srcs=lp_srcs,
                n_src_query=self.n_src_query,
                n_frac_focused=0.35,
                n_frac_random_focused=0.10,
                src_x_kernel_m=self.scale_params["src_x_kernel"],
                src_depth_kernel_m=self.scale_params["src_z_kernel"],
                src_t_kernel=self.scale_params["src_t_kernel"],
                lat_range=self.lat_range,
                lon_range=self.lon_range,
                depth_range=self.depth_range,
                win_dur=self.win_dur,
                is_global_lon=self.is_global_lon,
                depth_floor_fn=self.depth_floor_fn,
                a=self.earth_a,
                e=self.earth_e,
            )
            x_assoc_lla, tq_sample = sample_random_queries(
                lp_srcs=lp_srcs,
                n_src_query=self.n_assoc_query,
                n_frac_focused=0.65,
                n_frac_random_focused=0.05,
                src_x_kernel_m=self.scale_params["src_x_kernel"],
                src_depth_kernel_m=self.scale_params["src_z_kernel"],
                src_t_kernel=self.scale_params["src_t_kernel"],
                lat_range=self.lat_range,
                lon_range=self.lon_range,
                depth_range=self.depth_range,
                win_dur=self.win_dur,
                is_global_lon=self.is_global_lon,
                depth_floor_fn=self.depth_floor_fn,
                a=self.earth_a,
                e=self.earth_e,
            )
            if len(lp_srcs) > 0:
                n_pin = min(len(lp_srcs), self.n_assoc_query)
                pin_idx = (
                    np.random.choice(len(lp_srcs), size=n_pin, replace=False)
                    if len(lp_srcs) > self.n_assoc_query
                    else np.arange(n_pin)
                )
                x_assoc_lla[:n_pin] = lp_srcs[pin_idx, :3]
                tq_sample[:n_pin] = lp_srcs[pin_idx, 3]
        else:
            # --- Balanced 5-bucket WGS84 path (real data) ---
            if n_picks_win > 0:
                P_win_rel_act = np.column_stack([
                    tpick.numpy().reshape(-1).astype(np.float64),
                    ipick.numpy().reshape(-1).astype(np.float64),
                    np.full(n_picks_win, -1.0, dtype=np.float64),  # ignored when is_real_data=True
                    np.zeros(n_picks_win, dtype=np.float64),
                    phase_label.numpy().reshape(-1).astype(np.float64),
                ])
            else:
                P_win_rel_act = np.empty((0, 5), dtype=np.float64)

            if len(locs_act_cart) > 0:
                # Domain-scaled (no 5 km hard cap so global networks actually de-weight dense regions)
                count_kernel_fraction = 0.025
                count_kernel_m = max(250.0, count_kernel_fraction * float(self.scale_params["src_x_kernel"]))
                tree_act = cKDTree(locs_act_cart)
                nbr_lists = tree_act.query_ball_point(locs_act_cart, r=3.0 * count_kernel_m)
                sta_mass_act = np.array([
                    1.0 / max(
                        1e-6,
                        float(np.exp(-0.5 * (np.linalg.norm(locs_act_cart[nbrs] - locs_act_cart[j], axis=1) / count_kernel_m) ** 2).sum()),
                    )
                    for j, nbrs in enumerate(nbr_lists)
                ], dtype=np.float64)
            else:
                sta_mass_act = np.empty(0, dtype=np.float64)

            common_q_kwargs = dict(
                src_x_kernel_m=self.scale_params["src_x_kernel"],
                src_depth_kernel_m=self.scale_params["src_z_kernel"],
                src_t_kernel=self.scale_params["src_t_kernel"],
                lat_range=self.lat_range,
                lon_range=self.lon_range,
                depth_range=self.depth_range,
                win_dur=self.win_dur,
                is_global_lon=self.is_global_lon,
                depth_floor_fn=self.depth_floor_fn,
                a=self.earth_a,
                e=self.earth_e,
                locs_lla=locs_act_lla,
                sta_mass=sta_mass_act,
                spike_times=None,
                P_win=P_win_rel_act,
                ev_pick_counts=ev_win_pick_counts,
                is_real_data=True,
                depth_boost=self.scale_params["depth_boost"],
                src_kernel_warped_m=self.scale_params["src_x_kernel"],
                use_spherical=self.use_spherical,
            )

            x_query_lla, t_query = sample_random_queries(
                lp_srcs=lp_srcs,
                n_src_query=self.n_src_query,
                bucket_ratios=self.src_query_ratios or SRC_QUERY_RATIOS,
                **common_q_kwargs,
            )

            if len(lp_srcs) > 0:
                n_pin = min(len(lp_srcs), self.n_assoc_query)
                pin_idx = (
                    np.random.choice(len(lp_srcs), size=n_pin, replace=False)
                    if len(lp_srcs) > n_pin
                    else np.arange(n_pin)
                )
                x_pin = lp_srcs[pin_idx, :3]
                t_pin = lp_srcs[pin_idx, 3]
            else:
                n_pin = 0
                x_pin = np.empty((0, 3), dtype=np.float64)
                t_pin = np.empty(0, dtype=np.float64)

            n_free = self.n_assoc_query - n_pin
            if n_free > 0:
                x_free_lla, t_free = sample_random_queries(
                    lp_srcs=lp_srcs,
                    n_src_query=n_free,
                    bucket_ratios=self.assoc_query_ratios or ASSOC_QUERY_RATIOS,
                    **common_q_kwargs,
                )
                x_assoc_lla = np.vstack([x_pin, x_free_lla]) if n_pin > 0 else x_free_lla
                tq_sample = np.concatenate([t_pin, t_free]) if n_pin > 0 else t_free
            else:
                x_assoc_lla, tq_sample = x_pin, t_pin

            perm_a = np.random.permutation(self.n_assoc_query)
            x_assoc_lla, tq_sample = x_assoc_lla[perm_a], tq_sample[perm_a]

        # Existing label computation stays completely unchanged below:
        x_query_cart = self.ftrns1(x_query_lla)
        lbls_query = compute_source_labels_warped(
            self.warp_cart_np(x_query_cart),
            t_query,
            src_warped_gt,
            lp_srcs[:, 3] if len(lp_srcs) > 0 else np.empty((0,)),
            self.scale_params["src_x_kernel"],
            self.scale_params["src_t_kernel"],
        )
        if self.depth_floor_fn is not None:
            q_ok = self._above_depth_floor(x_query_lla)
            if not np.all(q_ok):
                lbls_query[~q_ok] = 0.0

        x_query_src_cart = self.ftrns1(x_assoc_lla)
        x_query_src_warped = self.warp_cart_np(x_query_src_cart)


        # Build [N_assoc_q, N_picks_win, 2] per-pick P/S targets
        pick_lbls = np.zeros((self.n_assoc_query, n_picks_win, 2), dtype=np.float32)
        if len(ev_indices) > 0 and len(matched_assocs) > 0 and n_picks_win > 0:
            dist_q_ev = np.linalg.norm(
                x_query_src_warped[:, None, :] - src_warped_gt[None, :, :], axis=-1
            )
            dt_q_ev = np.abs(tq_sample[:, None] - lp_srcs[None, :, 3])
            w_q_ev = np.exp(
                -0.5 * (dist_q_ev / self.scale_params["src_x_kernel"]) ** 2
                - 0.5 * (dt_q_ev / self.scale_params["src_t_kernel"]) ** 2
            ).astype(np.float32)

            for new_ev, best_k, ph_code in matched_assocs:
                pick_lbls[:, best_k, ph_code] = np.maximum(
                    pick_lbls[:, best_k, ph_code],
                    w_q_ev[:, new_ev],
                )

        if self.depth_floor_fn is not None:
            a_ok = self._above_depth_floor(x_assoc_lla)
            if not np.all(a_ok):
                pick_lbls[~a_ok] = 0.0

        if not self.use_phase_types:
            phase_label = torch.zeros_like(phase_label)
        else:
            phase_label = phase_label.clamp(0, 1)

        return {
            "sub": sub,
            "tpick": tpick,
            "ipick": ipick,
            "phase_label": phase_label.reshape(-1, 1).float(),
            "use_phase_types": self.use_phase_types,
            "locs_act_lla": torch.as_tensor(locs_act_lla, dtype=torch.float32),
            "locs_act_cart": torch.as_tensor(locs_act_cart, dtype=torch.float32),
            "x_temp_cart": torch.as_tensor(X_fixed_cart, dtype=torch.float32),
            "x_temp_t": torch.as_tensor(X_fixed_t, dtype=torch.float32),
            "lp_srcs": torch.as_tensor(lp_srcs, dtype=torch.float32),
            "x_query_lla": torch.as_tensor(x_query_lla, dtype=torch.float32),
            "t_query": torch.as_tensor(t_query, dtype=torch.float32),
            "x_query_cart": torch.as_tensor(x_query_cart, dtype=torch.float32),
            "x_query_src_cart": torch.as_tensor(x_query_src_cart, dtype=torch.float32),
            "tq_sample": torch.as_tensor(tq_sample, dtype=torch.float32),
            "x_assoc_lla": torch.as_tensor(x_assoc_lla, dtype=torch.float32),
            "lbls_fixed": torch.as_tensor(lbls_fixed, dtype=torch.float32),
            "lbls_query": torch.as_tensor(lbls_query, dtype=torch.float32),
            "pick_lbls": torch.as_tensor(pick_lbls, dtype=torch.float32),
            "lat_range": self.lat_range,
            "lon_range": self.lon_range,
            "depth_range": self.depth_range,
            "is_global_lon": self.is_global_lon,
            "primary_cache_path": self.primary_cache_path,
            "scale_params": sp_sample,
            "domain_name": "global_afrl",
            "max_src_sta_dist_km": float(self.max_src_sta_dist_km),
            "is_real_data": True,
            "use_depth_floor": bool(self.depth_floor_fn is not None),
        }


    def __getitem__(self, idx: int) -> list:
        base = idx * self.n_batch
        out = []
        for b in range(self.n_batch):
            cur_day_idx = int(self.day_index_map[base + b])
            for _attempt in range(5):
                day = self.days[cur_day_idx]
                try:
                    out.append(self._build_single_sample(day))
                    break
                except (EOFError, OSError) as e:
                    print(f"[WARN] Failed loading day idx={cur_day_idx} ({day}): {type(e).__name__}: {e}")
                    cur_day_idx = int(np.random.choice(len(self.days)))
            else:
                raise RuntimeError("Failed to load any valid day after 5 attempts")
        return out



    # def __getitem__(self, idx: int) -> list:
    #     base = idx * self.n_batch
    #     return [
    #         self._build_single_sample(self.days[int(self.day_index_map[base + b])])
    #         for b in range(self.n_batch)
    #     ]

    # def __getitem__(self, idx: int) -> list:
    #     out = []
    #     for _ in range(self.n_batch):
    #         for _attempt in range(5):
    #             j = int(np.random.choice(len(self.domains), p=self.domain_probs))
    #             d = self.domains[j]
    #             try:
    #                 out.append(self._build_single_sample(d))
    #                 break
    #             except (EOFError, RuntimeError, OSError) as e:
    #                 print(f"[WARN] Failed loading {d['static_state_path']}: {type(e).__name__}: {e}")
    #         else:
    #             raise RuntimeError("Failed to load any valid domain after 5 attempts")
    #     return out



class MultiDomainSyntheticDataset(Dataset):
    """
    On-the-fly multi-domain synthetic seismic catalog dataset.
    Drop-in replacement for AFRLDayDataset returning identical sample dicts.

    Each entry in `domain_specs` is a dict:
        {
            "static_state_path": str,
            "trv_fn": callable,                    # (locs_lla_t, src_lla_t) -> [N_src, N_sta, 2]
            "name": str,                           # optional label
            "lvl_idx": int,                        # optional override (default dataset lvl_idx)
            "weight": float,                       # optional sampling weight
            "use_phase_types": bool,               # optional per-domain override
            "s_extra_range": tuple,                # optional per-domain override
            "target_ev_per_day_range": tuple,      # optional per-domain override
            "target_false_per_sta_day_range": tuple,
            "max_spikes_per_day": float,           # optional per-domain override
        }
    """

    def __init__(
        self,
        domain_specs: list,
        config: dict,
        n_batch: int = 2,
        total_steps: int = 50000,
        subgraph_mode: str = "static",
        lvl_idx: int = 0,
        n_src_query: int = 4096 * 6,
        n_assoc_query: int = 128 * 2,
        p_event_centered: float = 0.75,
        dyn_min_src_score: float = 4.5,
        dyn_min_pair_coh: float = 0.45,
        filter_low_pick_window_events: bool = True,
        min_win_picks_per_event: int = 5,
        # Synthetic catalog defaults (passed to synthesize_domain_catalog)
        duration_mult: float = 4.0,
        total_bias: float = 0.04,
        use_travel_time_noise: bool = True,
        target_ev_per_day_range: tuple = (10.0, 4000.0),
        target_false_per_sta_day_range: tuple = (10.0, 6000.0),
        drop_pick_range: tuple = (0.05, 0.35),
        s_extra_range: tuple = (0.0, 0.25),
        coda_rate: float = 0.03,
        perturb_phase: tuple = (0.0, 0.15),
        min_picks: float = 5.0,
        min_sta: float = 3.0,
        max_spikes_per_day: float = 20.0,
        spike_prob: float = 0.5,
        aftershock_rate: float = 0.15,
        # Global / non-global phase-type dropout knobs
        global_no_phase_prob: float = 0.5,
        non_global_no_phase_prob: float = 0.2,
        global_s_extra_range: tuple = (0.25, 0.65),
        sta_subset_range: tuple = (0.5, 1.0),
        max_picks_per_assoc_sample: int = 100_000,   # None or <= 0 to disable
        use_updated_pick_max_associations: bool = True,
        depth_floor_fn=None,
        use_balanced_queries: bool = True,
        src_query_ratios: dict = None,
        assoc_query_ratios: dict = None,
    ):
        super().__init__()
        assert len(domain_specs) > 0, "domain_specs must be non-empty"

        self.config = config
        self.n_batch = int(n_batch)
        self.total_steps = int(total_steps)
        self.subgraph_mode = str(subgraph_mode)
        self.n_src_query = int(n_src_query)
        self.n_assoc_query = int(n_assoc_query)
        self.p_event_centered = float(p_event_centered)
        self.dyn_min_src_score = float(dyn_min_src_score)
        self.dyn_min_pair_coh = float(dyn_min_pair_coh)
        self.filter_low_pick_window_events = bool(filter_low_pick_window_events)
        self.min_win_picks_per_event = int(min_win_picks_per_event)

        self.duration_mult = float(duration_mult)
        self.total_bias = float(total_bias)
        self.use_travel_time_noise = bool(use_travel_time_noise)
        # self.target_ev_per_win_range = tuple(target_ev_per_win_range)
        # self.target_false_per_sta_win_range = tuple(target_false_per_sta_win_range)
        self.target_ev_per_day_range = tuple(target_ev_per_day_range)
        self.target_false_per_sta_day_range = tuple(target_false_per_sta_day_range)
        self.drop_pick_range = tuple(drop_pick_range)
        self.s_extra_range = tuple(s_extra_range)
        self.coda_rate = float(coda_rate)
        self.perturb_phase = tuple(perturb_phase)
        self.min_picks = float(min_picks)
        self.min_sta = float(min_sta)
        # self.max_spikes_per_win = float(max_spikes_per_win)
        self.max_spikes_per_day = float(max_spikes_per_day)
        self.spike_prob = float(spike_prob)
        self.aftershock_rate = float(aftershock_rate)

        self.global_no_phase_prob = float(global_no_phase_prob)
        self.non_global_no_phase_prob = float(non_global_no_phase_prob)
        self.global_s_extra_range = tuple(global_s_extra_range)
        self.sta_subset_range = tuple(sta_subset_range)
        self.default_use_phase_types = bool(config.get("use_phase_types", True))
        self.depth_floor_fn = depth_floor_fn
        assert self.subgraph_mode in ("static", "dynamic")

        self.max_picks_per_assoc_sample = (
            None if max_picks_per_assoc_sample is None else int(max_picks_per_assoc_sample)
        )
        self.use_updated_pick_max_associations = bool(use_updated_pick_max_associations)

        # self._trv_cpu_cache = _LazyModelCache(max_items=32, device="cpu")
        # self._state_cache = _LazyModelCache(max_items=16, device="cpu")

        self._trv_cpu_cache = _LazyModelCache(max_items=4, device="cpu")
        self._state_cache = _LazyModelCache(max_items=1, device="cpu")
        self._depth_floor_cache = _LazyModelCache(max_items=4, device="cpu")
        # Caches 1D bool grid masks keyed by ((state_path, lvl_idx), df_id) so they
        # survive _state_cache evictions without keeping extra grid tensors in RAM.
        self._x3d_depth_ok_cache = {}

        # Store only lightweight paths/metadata — never torch.load all domains upfront
        self.default_lvl_idx = int(lvl_idx)
        self.domains = []
        weights = []
        for i, spec in enumerate(domain_specs):
            self.domains.append({
                "name": spec.get("name", pathlib.Path(spec["static_state_path"]).stem),
                "static_state_path": str(spec["static_state_path"]),
                "primary_cache_path": spec.get("primary_cache_path"),  # optional override
                "trv_fn": spec.get("trv_fn"),                          # optional pre-built callable
                "lvl_idx": int(spec.get("lvl_idx", self.default_lvl_idx)),
                "spec": spec,
            })
            weights.append(float(spec.get("weight", 1.0)))

        w = np.asarray(weights, dtype=np.float64)
        self.domain_probs = w / w.sum()

        self.use_balanced_queries = bool(use_balanced_queries)
        self.src_query_ratios = src_query_ratios
        self.assoc_query_ratios = assoc_query_ratios


    def _load_domain_context(self, d: dict) -> dict:
        d_lvl = d["lvl_idx"]
        cache_key = (d["static_state_path"], d_lvl)

        def _build(_key) -> dict:
            path = _key[0]
            state = torch.load(path, map_location="cpu", weights_only=False)

            lvl_dict = state["multires_graph"]["levels"][d_lvl]
            intra_dict = lvl_dict.get(
                "intra_graph",
                state["multires_graph"]["intra_graphs"][d_lvl],
            )

            use_spherical = bool(state.get("use_spherical", False))
            earth_a = 6371e3 if use_spherical else 6378137.0
            earth_e = 0.0 if use_spherical else 8.18191908426215e-2
            mn = np.asarray(state["mn"], dtype=np.float64)
            rbest = np.asarray(state["rbest"], dtype=np.float64)
            rbest_t = torch.as_tensor(rbest, dtype=torch.float64)
            mn_t = torch.as_tensor(mn, dtype=torch.float64).reshape(1, 3)

            def _f1(x_lla):
                return (rbest @ (lla2ecef(x_lla, e=earth_e, a=earth_a) - mn).T).T

            def _f2(x_cart):
                return ecef2lla((rbest.T @ x_cart.T).T + mn, e=earth_e, a=earth_a)

            locs_cart_all = np.asarray(state["locs_cart"], dtype=np.float64)
            if "locs" in state:
                locs_lla_all = np.asarray(state["locs"], dtype=np.float64)
            elif "locs_use" in state:
                locs_lla_all = np.asarray(state["locs_use"], dtype=np.float64)
            elif "locs_lla" in state:
                locs_lla_all = np.asarray(state["locs_lla"], dtype=np.float64)
            else:
                locs_lla_all = _f2(locs_cart_all)

            X_3d_lla = np.vstack([
                np.asarray(lvl_dict["X_even"], dtype=np.float64),
                np.asarray(lvl_dict["X_odd"], dtype=np.float64),
            ])
            X_3d_cart = _f1(X_3d_lla)

            lat_range_ext = tuple(state.get("lat_range_extend", (-90.0, 90.0)))
            lon_range_ext = tuple(state.get("lon_range_extend", (-180.0, 180.0)))
            lat_range = tuple(state.get("lat_range", lat_range_ext))
            lon_range = tuple(state.get("lon_range", lon_range_ext))
            depth_range = tuple(state.get("depth_range", (-700000.0, 0.0)))
            is_global_lon = dlon_diff(lon_range_ext) >= 359.0 # (lon_range_ext[1] - lon_range_ext[0]) >= 359.0
            use_global = bool(state.get("use_global", is_global_lon))
            domain_radius_m = float(state.get("domain_radius_m", 2.0e7 if use_global else 1.0e6))

            win_dur, scale_params = _build_domain_scale_params(
                state=state,
                lvl_dict=lvl_dict,
                lvl_idx=d_lvl,
                config=self.config,
                rbest=rbest,
                mn=mn,
                use_spherical=use_spherical,
                use_global=use_global,
                domain_radius_m=domain_radius_m,
            )

            with torch.no_grad():
                X_3d_warped = (
                    warp_cart_ellipsoidal_torch(
                        torch.as_tensor(X_3d_cart, dtype=torch.float64),
                        rbest=rbest_t,
                        mn=mn_t,
                        depth_boost=scale_params["depth_boost"],
                        use_spherical=use_spherical,
                    )
                    .to(torch.float32)
                    .numpy()
                )

            # Handle static_topo_by_level whether saved as dict or list
            stbl = state.get("static_topo_by_level")
            if isinstance(stbl, dict):
                static_topo = stbl.get(d_lvl)
            elif isinstance(stbl, (list, tuple)) and 0 <= d_lvl < len(stbl):
                static_topo = stbl[d_lvl]
            else:
                static_topo = None

            A_sta_sta_saved = (
                np.asarray(state["A_sta_sta"], dtype=np.int64)
                if (static_topo is not None and "A_sta_sta" in state)
                else None
            )

            cfg_p = state["config_params"]
            use_depth_floor = bool(state.get("use_depth_floor", False))

            return {
                "state_primary_cache_path": state.get("primary_cache_path"),
                "use_depth_floor": use_depth_floor,
                "depth_floor_path": state.get("depth_floor_path") if use_depth_floor else None,
                "depth_floor_buffer_m": float(state.get("depth_floor_buffer_m", 0.0)) if use_depth_floor else 0.0,
                "k_sta_edges": int(cfg_p.get("k_sta_edges", 4)),
                "k_top": int(cfg_p["k_top"]),
                "static_topo": static_topo,
                "A_sta_sta_saved": A_sta_sta_saved,
                "lvl_idx": d_lvl,
                "lvl_dict": lvl_dict,
                "intra_dict": intra_dict,
                "trv_even_all": state["trv_by_level"][d_lvl]["trv_even"],
                "trv_odd_all": state["trv_by_level"][d_lvl]["trv_odd"],
                "locs_lla_all": locs_lla_all,
                "locs_cart_all": locs_cart_all,
                "X_3d_lla": X_3d_lla,
                "X_3d_cart": X_3d_cart,
                "X_3d_warped": X_3d_warped,
                "src_km_unwarped": X_3d_cart / 1000.0,
                "max_src_sta_dist_km": float(state["max_src_sta_dist_km"]),
                "lat_range": lat_range,
                "lon_range": lon_range,
                "lat_range_ext": lat_range_ext,
                "lon_range_ext": lon_range_ext,
                "depth_range": depth_range,
                "is_global_lon": is_global_lon,
                "use_global": use_global,
                "use_spherical": use_spherical,
                "earth_a": earth_a,
                "earth_e": earth_e,
                "rbest_t": rbest_t,
                "mn_t": mn_t,
                "ftrns1": _f1,
                "ftrns2": _f2,
                "win_dur": win_dur,
                "scale_params": scale_params,
            }
            # Local `state` (unused levels, trv tables, stas, nets, etc.) is freed here

        ctx = self._state_cache.get(cache_key, _build)
        spec = d["spec"]

        df_id = None
        if "depth_floor_fn" in spec:
            # Explicit per-domain override (pass None to disable even if use_depth_floor=True)
            depth_floor_fn = spec["depth_floor_fn"]
            if depth_floor_fn is not None:
                df_id = ("spec", id(depth_floor_fn))
        elif ctx["use_depth_floor"]:
            if ctx["depth_floor_path"] is not None:
                df_key = (str(ctx["depth_floor_path"]), float(ctx["depth_floor_buffer_m"]))
                depth_floor_fn = self._depth_floor_cache.get(
                    df_key,
                    lambda k: LatLonSurfaceGrid(
                        k[0], buffer_m=k[1], interp_mode="bilinear"
                    ).cpu().eval(),
                )
                df_id = df_key
            elif self.depth_floor_fn is not None:
                # Fallback only when domain opts in via use_depth_floor=True but has no saved path
                depth_floor_fn = self.depth_floor_fn
                df_id = ("self", id(self.depth_floor_fn))
            else:
                depth_floor_fn = None
                print(
                    f"[WARN] Domain '{d['name']}' has use_depth_floor=True, "
                    "but no depth_floor_fn/path available."
                )
        else:
            depth_floor_fn = None

        if depth_floor_fn is not None:
            ok_key = (cache_key, df_id)
            if ok_key not in self._x3d_depth_ok_cache:
                mask = (
                    ctx["X_3d_lla"][:, 2]
                    >= eval_depth_floor_m(ctx["X_3d_lla"], depth_floor_fn)
                )
                n_below = int((~mask).sum())
                if n_below > 0:
                    print(
                        f"[WARN] Domain '{d['name']}' (lvl {d['lvl_idx']}): "
                        f"{n_below}/{len(mask)} static 3D grid nodes sit below depth_floor_fn."
                    )
                self._x3d_depth_ok_cache[ok_key] = mask
            X_3d_depth_ok = self._x3d_depth_ok_cache[ok_key]
        else:
            X_3d_depth_ok = None

        return {
            **ctx,
            "name": d["name"],
            "spec": spec,
            "primary_cache_path": d["primary_cache_path"] or ctx["state_primary_cache_path"],
            "trv_fn": d["trv_fn"],
            "depth_floor_fn": depth_floor_fn,
            "X_3d_depth_ok": X_3d_depth_ok,
        }


    def _warp_cart_np(self, d: dict, cart_np: np.ndarray) -> np.ndarray:
        if len(cart_np) == 0:
            return np.empty((0, 3), dtype=np.float32)
        with torch.no_grad():
            return (
                warp_cart_ellipsoidal_torch(
                    torch.as_tensor(cart_np, dtype=torch.float64),
                    rbest=d["rbest_t"],
                    mn=d["mn_t"],
                    depth_boost=d["scale_params"]["depth_boost"],
                    use_spherical=d["use_spherical"],
                )
                .to(torch.float32)
                .numpy()
            )

    def __len__(self) -> int:
        return self.total_steps

    def _build_single_sample(self, d: dict) -> dict:

        d = self._load_domain_context(d)
        spec = d["spec"]
        win_dur = d["win_dur"]
        sp = d["scale_params"]
        ftrns1, ftrns2 = d["ftrns1"], d["ftrns2"]

        if d["trv_fn"] is not None:
            trv_fn = d["trv_fn"]
        else:
            trv_fn = self._trv_cpu_cache.get(
                d["primary_cache_path"],
                lambda p: DifferentiableTauPModel(p).cpu().eval(),
            )

        # Optional per-sample phase-type dropout (respects explicit per-domain override)
        if "use_phase_types" in spec:
            use_phase_types = bool(spec["use_phase_types"])
        elif not self.default_use_phase_types:
            use_phase_types = False
        elif d["use_global"]:
            use_phase_types = bool(np.random.rand() >= self.global_no_phase_prob)
        else:
            use_phase_types = bool(np.random.rand() >= self.non_global_no_phase_prob)

        s_extra_range = tuple(
            spec.get(
                "s_extra_range",
                self.global_s_extra_range if d["use_global"] else self.s_extra_range,
            )
        )


        n_sta_all = len(d["locs_lla_all"])
        # Replace d["state"] lookups (k_sta_edges, use_static_topo):
        k_sta_edges = d["k_sta_edges"]
        use_static_topo = (self.subgraph_mode == "static") and (d["static_topo"] is not None)

        if use_static_topo:
            # Static topology assumes the full saved station set and order
            sta_sub_idx = np.arange(n_sta_all, dtype=np.int64)
        else:
            min_sta_keep = min(n_sta_all, max(k_sta_edges + 1, int(np.floor(n_sta_all * self.sta_subset_range[0]))))
            max_sta_keep = max(min_sta_keep, int(np.ceil(n_sta_all * self.sta_subset_range[1])))
            if max_sta_keep < n_sta_all or min_sta_keep < n_sta_all:
                n_keep = int(np.random.randint(min_sta_keep, min(max_sta_keep, n_sta_all) + 1))
                sta_sub_idx = np.sort(np.random.choice(n_sta_all, size=n_keep, replace=False))
            else:
                sta_sub_idx = np.arange(n_sta_all, dtype=np.int64)



        locs_lla = d["locs_lla_all"][sta_sub_idx]
        locs_cart = d["locs_cart_all"][sta_sub_idx]
        locs_km = locs_cart / 1000.0

        # 1. Synthesize catalog in extended domain
        P_day, origins_day, assocs_day, true_ph_day, syn_meta = synthesize_domain_catalog(
            trv_fn=trv_fn,
            locs_lla=locs_lla,
            locs_cart=locs_cart,
            lat_range=d["lat_range"],
            lon_range=d["lon_range"],
            lat_range_ext=d["lat_range_ext"],
            lon_range_ext=d["lon_range_ext"],
            depth_range=d["depth_range"],
            max_src_sta_dist_km=d["max_src_sta_dist_km"],
            win_dur=win_dur,
            src_x_kernel_m=sp["src_x_kernel"],
            src_depth_kernel_m=sp["src_z_kernel"],
            src_t_kernel=sp["src_t_kernel"],
            ftrns1=ftrns1,
            ftrns2=ftrns2,
            duration_mult=self.duration_mult,
            total_bias=self.total_bias,
            use_travel_time_noise=self.use_travel_time_noise,
            target_ev_per_day_range=tuple(spec.get("target_ev_per_day_range", self.target_ev_per_day_range)),
            target_false_per_sta_day_range=tuple(spec.get("target_false_per_sta_day_range", self.target_false_per_sta_day_range)),
            drop_pick_range=self.drop_pick_range,
            s_extra_range=s_extra_range,
            coda_rate=self.coda_rate,
            perturb_phase=self.perturb_phase,
            min_picks=self.min_picks,
            min_sta=self.min_sta,
            max_spikes_per_day=float(spec.get("max_spikes_per_day", self.max_spikes_per_day)),
            spike_prob=self.spike_prob,
            aftershock_rate=self.aftershock_rate,
            depth_floor_fn=d["depth_floor_fn"],
            a=d["earth_a"],
            e=d["earth_e"],
            use_spherical=d["use_spherical"],
            return_meta=True,
        )

        # Match synthesize_domain_catalog's scale-adaptive duration (no 120 s floor)
        duration = float(max(win_dur * self.duration_mult, 2.0 * win_dur, 10.0 * sp["src_t_kernel"]))

        if len(origins_day) > 0 and d["depth_floor_fn"] is not None:
            ev_lla_day = np.column_stack([
                origins_day[:, 1],
                origins_day[:, 2],
                -origins_day[:, 3] * 1000.0,  # km positive down -> m negative beneath sea level
            ])
            ev_depth_ok_day = ev_lla_day[:, 2] >= eval_depth_floor_m(ev_lla_day, d["depth_floor_fn"])
        else:
            ev_depth_ok_day = np.ones(len(origins_day), dtype=bool)


        max_t0 = max(0.0, duration - win_dur)
        valid_center_ev = np.where(ev_depth_ok_day)[0]
        if valid_center_ev.size > 0 and (np.random.rand() < self.p_event_centered):
            ev_pick = int(valid_center_ev[np.random.randint(0, valid_center_ev.size)])
            t_ev = float(origins_day[ev_pick, 0])
            offset_in_win = float(np.random.uniform(0.15 * win_dur, 0.85 * win_dur))
            t0 = float(np.clip(t_ev - offset_in_win, 0.0, max_t0))
        else:
            t0 = float(np.random.uniform(0.0, max_t0))
        t1 = t0 + win_dur

        # 3. Replace A_sta_sta, k_top, static_topo lookups:
        if use_static_topo and d["A_sta_sta_saved"] is not None:
            A_sta_sta = d["A_sta_sta_saved"]
        else:
            tree_s = cKDTree(locs_km)
            k_q = min(k_sta_edges + 1, len(locs_km))
            _, nn_idx = tree_s.query(locs_km, k=k_q)
            if k_q > 1:
                src_e = np.repeat(np.arange(len(locs_km)), k_q - 1)
                dst_e = nn_idx[:, 1:].reshape(-1)
                A_sta_sta = np.vstack([src_e, dst_e]).astype(np.int64)
            else:
                A_sta_sta = np.empty((2, 0), dtype=np.int64)

        # trv_e_sub = d["trv_even_all"][:, sta_sub_idx, :]
        # trv_o_sub = d["trv_odd_all"][:, sta_sub_idx, :]

        trv_e_sub = d["trv_even_all"] if use_static_topo else d["trv_even_all"][:, sta_sub_idx, :]
        trv_o_sub = d["trv_odd_all"] if use_static_topo else d["trv_odd_all"][:, sta_sub_idx, :]

        extractor = StaggeredSubgraphExtractor(
            P=P_day,
            locs=locs_lla,
            level_dict=d["lvl_dict"],
            intra_graph_dict=d["intra_dict"],
            trv_even=trv_e_sub,
            trv_odd=trv_o_sub,
            A_sta_sta=A_sta_sta,
            k_top=d["k_top"],
            device="cpu",
            max_src_sta_dist_km=d["max_src_sta_dist_km"],
            dist_coords_src_km=d["src_km_unwarped"],
            dist_coords_sta_km=locs_km,
            use_phase_types=use_phase_types,
        )

        if use_static_topo:
            # Remove: static_topo = d["state"]["static_topo_by_level"][d["lvl_idx"]]
            sub = extractor.extract_static_window_features(
                static_topo=d["static_topo"],
                t0=t0,
            )
        else:
            sub = extractor.extract_subgraph(
                t0=t0,
                min_t=0.0,
                max_t=win_dur,
                min_src_score=self.dyn_min_src_score,
                min_pair_coh=self.dyn_min_pair_coh,
            )

        # if int(sub["active_sta"].numel()) == 0 or int(sub["active_node_3d"].numel()) == 0:
        #     return {"tpick": torch.empty(0, dtype=torch.float32)}


        if int(sub["active_sta"].numel()) == 0 or int(sub["active_node_3d"].numel()) == 0:
            return {"tpick": torch.empty(0, dtype=torch.float32)}

        if use_static_topo:
            active_check = sub["active_sta"].cpu().numpy()
            assert len(active_check) == n_sta_all and np.array_equal(
                active_check, np.arange(n_sta_all, dtype=active_check.dtype)
            ), f"Static mode compacted active_sta ({len(active_check)} vs {n_sta_all})!"


        # 4. Slice P_win and true_ph_win with the exact same time-window mask
        max_trv = float(extractor.max_trv)
        pad = 3.0 * float(sp["kernel_sig_t"])
        if len(P_day) > 0:
            p_mask = (P_day[:, 0] >= (t0 - pad)) & (P_day[:, 0] <= (t1 + max_trv + pad))
            P_win = P_day[p_mask]
            true_ph_win = true_ph_day[p_mask]
        else:
            P_win = np.empty((0, 5), dtype=np.float64)
            true_ph_win = np.empty((0,), dtype=np.int64)

        tpick_win = torch.as_tensor(P_win[:, 0] - t0, dtype=torch.float32)
        ipick_win = torch.as_tensor(P_win[:, 1], dtype=torch.long)
        phase_win = torch.as_tensor(P_win[:, 4], dtype=torch.long)

        tpick, ipick, phase_label, _ = extractor.remap_picks_to_subgraph(
            sub=sub,
            tpick=tpick_win,
            ipick=ipick_win,
            phase_label=phase_win,
            trv_out_q=None,
        )
        n_picks_win = int(tpick.shape[0])
        del extractor

        active_sta_np = sub["active_sta"].numpy().astype(np.int64)
        locs_act_lla = locs_lla[active_sta_np]
        locs_act_cart = locs_cart[active_sta_np]

        # Apply the exact same active_sta filter to P_win and true_ph_win
        if len(P_win) > 0:
            keep_act = np.isin(P_win[:, 1].astype(np.int64), active_sta_np)
            P_win_act = P_win[keep_act]
            true_ph_act = true_ph_win[keep_act]
        else:
            P_win_act = P_win
            true_ph_act = true_ph_win

        assert len(P_win_act) == n_picks_win, (
            f"Pick count mismatch after remap: {len(P_win_act)} vs {n_picks_win}"
        )

        # 5. In-window ground-truth origins & direct exact association lookup
        if len(origins_day) > 0:
            ev_mask = (origins_day[:, 0] >= t0) & (origins_day[:, 0] <= t1) & ev_depth_ok_day
            ev_indices = np.where(ev_mask)[0]
        else:
            ev_indices = np.empty((0,), dtype=np.int64)

        matched_assocs = []
        ev_win_pick_counts = np.zeros(len(ev_indices), dtype=np.int64)
        if len(ev_indices) > 0 and n_picks_win > 0:
            ev_old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(ev_indices)}

            for k_idx in range(n_picks_win):
                old_ev = int(P_win_act[k_idx, 2])
                ph_code = int(true_ph_act[k_idx])
                if old_ev < 0 or ph_code not in (0, 1):
                    continue
                new_ev = ev_old_to_new.get(old_ev, -1)
                if new_ev < 0:
                    continue
                matched_assocs.append((new_ev, k_idx, ph_code))
                ev_win_pick_counts[new_ev] += 1

            if self.filter_low_pick_window_events:
                keep_ev_mask = ev_win_pick_counts >= self.min_win_picks_per_event
                if not np.all(keep_ev_mask):
                    old_new_to_filtered = np.full(len(ev_indices), -1, dtype=np.int64)
                    old_new_to_filtered[keep_ev_mask] = np.arange(int(keep_ev_mask.sum()), dtype=np.int64)
                    ev_indices = ev_indices[keep_ev_mask]
                    ev_win_pick_counts = ev_win_pick_counts[keep_ev_mask]
                    matched_assocs = [
                        (int(old_new_to_filtered[ne]), bk, pc)
                        for (ne, bk, pc) in matched_assocs
                        if old_new_to_filtered[ne] >= 0
                    ]
        elif self.filter_low_pick_window_events and len(ev_indices) > 0:
            ev_indices = np.empty((0,), dtype=np.int64)
            ev_win_pick_counts = np.empty((0,), dtype=np.int64)


        if len(ev_indices) > 0:
            ev_sub = origins_day[ev_indices]
            lp_srcs = np.column_stack([
                ev_sub[:, 1],
                ev_sub[:, 2],
                -ev_sub[:, 3] * 1000.0,
                ev_sub[:, 0] - t0,
            ])
            src_warped_gt = self._warp_cart_np(d, ftrns1(lp_srcs[:, 0:3]))
        else:
            lp_srcs = np.empty((0, 4), dtype=np.float64)
            src_warped_gt = np.empty((0, 3), dtype=np.float32)

        # 5. Fixed product node labels in WARPED space
        active_node_3d = sub["active_node_3d"].numpy().astype(np.int64)
        X_fixed_cart = d["X_3d_cart"][active_node_3d]
        X_fixed_warped = d["X_3d_warped"][active_node_3d]
        X_fixed_t = sub["active_time_rel"].numpy()

        if not np.isfinite(X_fixed_t).all() or np.max(np.abs(X_fixed_t)) > 1e7:
            raise ValueError(
                f"Corrupted active_time_rel in {d['name']} (mode={self.subgraph_mode}, t0={t0}): "
                f"min={X_fixed_t.min():.3e}, max={X_fixed_t.max():.3e}"
            )

        ## Add this extra span feature
        # Inside _build_single_sample, right after locs_act_cart and X_fixed_cart are known:
        sta_span_m = float(np.linalg.norm(locs_act_cart.max(axis=0) - locs_act_cart.min(axis=0))) if len(locs_act_cart) > 1 else 1.0
        src_span_m = float(np.linalg.norm(X_fixed_cart.max(axis=0) - X_fixed_cart.min(axis=0))) if len(X_fixed_cart) > 1 else 1.0
        sta_to_src_ratio = float(np.log(max(sta_span_m, 1.0) / max(src_span_m, 1.0)))
        # Shallow copy so we don't mutate the cached dict d["scale_params"]
        # sp_sample = {**sp, "sta_to_src_ratio": sta_to_src_ratio}

        sta_q10_m, sta_q50_m, sta_q90_m = _compute_sta_edge_quantiles_m(
            locs_act_cart,
            sub["A_sta_sta"].numpy().astype(np.int64),
            fallback_m=sp["scale_rel"],
        )
        sp_sample = {
            **sp,
            "sta_to_src_ratio": sta_to_src_ratio,
            "sta_dist_q10_m": sta_q10_m,
            "sta_dist_q50_m": sta_q50_m,
            "sta_dist_q90_m": sta_q90_m,
            "use_phase_types": bool(use_phase_types),
        }


        lbls_fixed = compute_source_labels_warped(
            X_fixed_warped,
            X_fixed_t,
            src_warped_gt,
            lp_srcs[:, 3] if len(lp_srcs) > 0 else np.empty((0,)),
            sp["src_x_kernel"],
            sp["src_t_kernel"],
        )

        if d["X_3d_depth_ok"] is not None:
            fixed_depth_ok = d["X_3d_depth_ok"][active_node_3d]
            if not np.all(fixed_depth_ok):
                lbls_fixed[~fixed_depth_ok] = 0.0


        # 6 & 7. Nucleation and association query sampling
        if not self.use_balanced_queries:
            x_query_lla, t_query = sample_random_queries(
                lp_srcs=lp_srcs,
                n_src_query=self.n_src_query,
                n_frac_focused=0.35,
                n_frac_random_focused=0.10,
                src_x_kernel_m=sp["src_x_kernel"],
                src_depth_kernel_m=sp["src_z_kernel"],
                src_t_kernel=sp["src_t_kernel"],
                lat_range=d["lat_range_ext"],
                lon_range=d["lon_range_ext"],
                depth_range=d["depth_range"],
                win_dur=win_dur,
                is_global_lon=d["is_global_lon"],
                depth_floor_fn=d["depth_floor_fn"],
                a=d["earth_a"],
                e=d["earth_e"],
            )
            x_assoc_lla, tq_sample = sample_random_queries(
                lp_srcs=lp_srcs,
                n_src_query=self.n_assoc_query,
                n_frac_focused=0.65,
                n_frac_random_focused=0.05,
                src_x_kernel_m=sp["src_x_kernel"],
                src_depth_kernel_m=sp["src_z_kernel"],
                src_t_kernel=sp["src_t_kernel"],
                lat_range=d["lat_range_ext"],
                lon_range=d["lon_range_ext"],
                depth_range=d["depth_range"],
                win_dur=win_dur,
                is_global_lon=d["is_global_lon"],
                depth_floor_fn=d["depth_floor_fn"],
                a=d["earth_a"],
                e=d["earth_e"],
            )
            if len(lp_srcs) > 0:
                n_pin = min(len(lp_srcs), self.n_assoc_query)
                pin_idx = (
                    np.random.choice(len(lp_srcs), size=n_pin, replace=False)
                    if len(lp_srcs) > n_pin
                    else np.arange(n_pin)
                )
                x_assoc_lla[:n_pin] = lp_srcs[pin_idx, :3]
                tq_sample[:n_pin] = lp_srcs[pin_idx, 3]
        else:
            # Keep column 2 (ev_idx) so is_real_data=False isolates true unassociated picks
            if n_picks_win > 0:
                P_win_rel_act = np.column_stack([
                    tpick.numpy().reshape(-1).astype(np.float64),
                    ipick.numpy().reshape(-1).astype(np.float64),
                    P_win_act[:, 2].astype(np.float64),
                    np.zeros(n_picks_win, dtype=np.float64),
                    phase_label.numpy().reshape(-1).astype(np.float64),
                ])
            else:
                P_win_rel_act = np.empty((0, 5), dtype=np.float64)

            sta_mass_act = (
                syn_meta["sta_mass"][active_sta_np]
                if len(syn_meta["sta_mass"]) == len(locs_lla)
                else None
            )
            spike_times_rel = (
                syn_meta["spike_times"] - t0
                if len(syn_meta["spike_times"]) > 0
                else None
            )

            common_q_kwargs = dict(
                src_x_kernel_m=sp["src_x_kernel"],
                src_depth_kernel_m=sp["src_z_kernel"],
                src_t_kernel=sp["src_t_kernel"],
                lat_range=d["lat_range"],
                lon_range=d["lon_range"],
                lat_range_ext=d["lat_range_ext"],
                lon_range_ext=d["lon_range_ext"],
                ext_bg_frac=0.30,  # ~30% of bg bucket (~5-10% of total queries)
                depth_range=d["depth_range"],
                win_dur=win_dur,
                is_global_lon=d["is_global_lon"],
                depth_floor_fn=d["depth_floor_fn"],
                a=d["earth_a"],
                e=d["earth_e"],
                locs_lla=locs_act_lla,
                sta_mass=sta_mass_act,
                spike_times=spike_times_rel,
                P_win=P_win_rel_act,
                ev_pick_counts=ev_win_pick_counts,
                is_real_data=False,
                depth_boost=sp["depth_boost"],
                src_kernel_warped_m=sp["src_x_kernel"],
                use_spherical=d["use_spherical"],
            )

            x_query_lla, t_query = sample_random_queries(
                lp_srcs=lp_srcs,
                n_src_query=self.n_src_query,
                bucket_ratios=self.src_query_ratios or SRC_QUERY_RATIOS,
                **common_q_kwargs,
            )

            if len(lp_srcs) > 0:
                n_pin = min(len(lp_srcs), self.n_assoc_query)
                pin_idx = (
                    np.random.choice(len(lp_srcs), size=n_pin, replace=False)
                    if len(lp_srcs) > n_pin
                    else np.arange(n_pin)
                )
                x_pin = lp_srcs[pin_idx, :3]
                t_pin = lp_srcs[pin_idx, 3]
            else:
                n_pin = 0
                x_pin = np.empty((0, 3), dtype=np.float64)
                t_pin = np.empty(0, dtype=np.float64)

            n_free = self.n_assoc_query - n_pin
            if n_free > 0:
                x_free_lla, t_free = sample_random_queries(
                    lp_srcs=lp_srcs,
                    n_src_query=n_free,
                    bucket_ratios=self.assoc_query_ratios or ASSOC_QUERY_RATIOS,
                    **common_q_kwargs,
                )
                x_assoc_lla = np.vstack([x_pin, x_free_lla]) if n_pin > 0 else x_free_lla
                tq_sample = np.concatenate([t_pin, t_free]) if n_pin > 0 else t_free
            else:
                x_assoc_lla, tq_sample = x_pin, t_pin

            perm_a = np.random.permutation(self.n_assoc_query)
            x_assoc_lla, tq_sample = x_assoc_lla[perm_a], tq_sample[perm_a]

        x_query_cart = ftrns1(x_query_lla)
        lbls_query = compute_source_labels_warped(
            self._warp_cart_np(d, x_query_cart),
            t_query,
            src_warped_gt,
            lp_srcs[:, 3] if len(lp_srcs) > 0 else np.empty((0,)),
            sp["src_x_kernel"],
            sp["src_t_kernel"],
        )
        if d["depth_floor_fn"] is not None:
            q_ok = x_query_lla[:, 2] >= eval_depth_floor_m(x_query_lla, d["depth_floor_fn"])
            if not np.all(q_ok):
                lbls_query[~q_ok] = 0.0

        x_query_src_cart = ftrns1(x_assoc_lla)
        x_query_src_warped = self._warp_cart_np(d, x_query_src_cart)
        # Keep existing max_picks_per_assoc_sample, pick_lbls, and return dict unchanged below


        # Cap association-prediction picks/labels only (after lp_srcs, lbls_fixed, lbls_query are finalized)
        max_p = self.max_picks_per_assoc_sample
        old_to_new_pick = None
        if (max_p is not None) and (max_p > 0) and (n_picks_win > max_p):
            if self.use_updated_pick_max_associations:
                ipick_np = ipick.numpy().astype(np.int64)
                cnt_lp_sta = np.bincount(ipick_np, minlength=len(active_sta_np))
                sta_grab = optimize_station_selection(cnt_lp_sta, max_p)
                if sta_grab.size == 0:
                    # Pathological fallback: every active station alone exceeds max_p
                    isample_picks = np.sort(
                        np.random.choice(n_picks_win, size=max_p, replace=False)
                    )
                else:
                    sta_keep_mask = np.zeros(len(active_sta_np), dtype=bool)
                    sta_keep_mask[sta_grab] = True
                    isample_picks = np.flatnonzero(sta_keep_mask[ipick_np])
            else:
                isample_picks = np.sort(
                    np.random.choice(n_picks_win, size=max_p, replace=False)
                )

            old_to_new_pick = np.full(n_picks_win, -1, dtype=np.int64)
            old_to_new_pick[isample_picks] = np.arange(len(isample_picks), dtype=np.int64)

            idx_t = torch.as_tensor(isample_picks, dtype=torch.long)
            tpick = tpick[idx_t]
            ipick = ipick[idx_t]
            phase_label = phase_label[idx_t]
            n_picks_win = int(tpick.shape[0])
            assert n_picks_win <= max_p

        pick_lbls = np.zeros((self.n_assoc_query, n_picks_win, 2), dtype=np.float32)
        if len(ev_indices) > 0 and len(matched_assocs) > 0 and n_picks_win > 0:
            dist_q_ev = np.linalg.norm(
                x_query_src_warped[:, None, :] - src_warped_gt[None, :, :], axis=-1
            )
            dt_q_ev = np.abs(tq_sample[:, None] - lp_srcs[None, :, 3])
            w_q_ev = np.exp(
                -0.5 * (dist_q_ev / sp["src_x_kernel"]) ** 2
                - 0.5 * (dt_q_ev / sp["src_t_kernel"]) ** 2
            ).astype(np.float32)

            for new_ev, best_k, ph_code in matched_assocs:
                k_out = int(old_to_new_pick[best_k]) if old_to_new_pick is not None else best_k
                if k_out >= 0:
                    pick_lbls[:, k_out, ph_code] = np.maximum(
                        pick_lbls[:, k_out, ph_code],
                        w_q_ev[:, new_ev],
                    )


        if d["depth_floor_fn"] is not None:
            a_ok = x_assoc_lla[:, 2] >= eval_depth_floor_m(x_assoc_lla, d["depth_floor_fn"])
            if not np.all(a_ok):
                pick_lbls[~a_ok] = 0.0


        if not use_phase_types:
            phase_label = torch.zeros_like(phase_label)
        else:
            phase_label = phase_label.clamp(0, 1)

        return {
            "sub": sub,
            # "P_day": P_day,
            "tpick": tpick,
            "ipick": ipick,
            "phase_label": phase_label.reshape(-1, 1).float(),
            "use_phase_types": bool(use_phase_types),
            "locs_act_lla": torch.as_tensor(locs_act_lla, dtype=torch.float32),
            "locs_act_cart": torch.as_tensor(locs_act_cart, dtype=torch.float32),
            "x_temp_cart": torch.as_tensor(X_fixed_cart, dtype=torch.float32),
            "x_temp_t": torch.as_tensor(X_fixed_t, dtype=torch.float32),
            "lp_srcs": torch.as_tensor(lp_srcs, dtype=torch.float32),
            "x_query_lla": torch.as_tensor(x_query_lla, dtype=torch.float32),
            "t_query": torch.as_tensor(t_query, dtype=torch.float32),
            "x_query_cart": torch.as_tensor(x_query_cart, dtype=torch.float32),
            "x_query_src_cart": torch.as_tensor(x_query_src_cart, dtype=torch.float32),
            "tq_sample": torch.as_tensor(tq_sample, dtype=torch.float32),
            # "trv_out_q": trv_out_q.float(),
            "x_assoc_lla": torch.as_tensor(x_assoc_lla, dtype=torch.float32),
            "lbls_fixed": torch.as_tensor(lbls_fixed, dtype=torch.float32),
            "lbls_query": torch.as_tensor(lbls_query, dtype=torch.float32),
            "pick_lbls": torch.as_tensor(pick_lbls, dtype=torch.float32),
            "lat_range": d["lat_range_ext"],
            "lon_range": d["lon_range_ext"],
            "depth_range": d["depth_range"],
            "is_global_lon": d["is_global_lon"],
            "primary_cache_path": d["primary_cache_path"],
            "scale_params": sp_sample,   # <-- was sp
            # "scale_params": sp,
            "domain_name": d["name"],
            "max_src_sta_dist_km": float(d["max_src_sta_dist_km"]),
            "is_real_data": False,
            "use_depth_floor": bool(d["depth_floor_fn"] is not None),
        }


    def __getitem__(self, idx: int) -> list:
        d_indices = np.random.choice(
            len(self.domains),
            size=self.n_batch,
            replace=(len(self.domains) < self.n_batch),
            p=self.domain_probs,
        )
        out = []
        for j in d_indices:
            cur_j = int(j)
            for _attempt in range(5):
                d = self.domains[cur_j]
                try:
                    out.append(self._build_single_sample(d))
                    break
                except (EOFError, OSError) as e:
                    print(f"[WARN] Failed loading {d['static_state_path']}: {type(e).__name__}: {e}")
                    cur_j = int(np.random.choice(len(self.domains), p=self.domain_probs))
            else:
                raise RuntimeError("Failed to load any valid domain after 5 attempts")
        return out


def collate_passthrough(batch_list):
    return batch_list[0]
