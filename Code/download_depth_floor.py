
from __future__ import annotations

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree



# ---------------------------------------------------------------------------
# Geometry (WGS84 elliptical Earth)
# ---------------------------------------------------------------------------
def lla2ecef(p: np.ndarray, a: float = 6378137.0, e: float = 8.18191908426215e-2) -> np.ndarray:
    p = p.copy().astype("float64")
    p[:, 0:2] = p[:, 0:2] * np.array([np.pi / 180.0, np.pi / 180.0]).reshape(1, -1)
    N = a / np.sqrt(1.0 - (e**2) * np.sin(p[:, 0]) ** 2)
    x = (N + p[:, 2]) * np.cos(p[:, 0]) * np.cos(p[:, 1])
    y = (N + p[:, 2]) * np.cos(p[:, 0]) * np.sin(p[:, 1])
    z = ((1.0 - e**2) * N + p[:, 2]) * np.sin(p[:, 0])
    return np.concatenate((x[:, None], y[:, None], z[:, None]), axis=1)


# ---------------------------------------------------------------------------
# Catalog Download (ObsPy)
# ---------------------------------------------------------------------------
def fetch_global_catalog_obspy(
    start_year: int = 1995,
    end_year: int = 2025,
    min_mag: float = 4.5,
    client_name: str = "USGS",
) -> np.ndarray:
    """
    Fetch global (lat, lon, depth_km) catalog year-by-year via ObsPy.
    Returns float64 array of shape [N, 3] with depth_km positive downward.
    """
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client

    client = Client(client_name)
    rows = []
    for yr in range(start_year, end_year + 1):
        t0 = UTCDateTime(yr, 1, 1)
        t1 = UTCDateTime(yr + 1, 1, 1)
        try:
            cat = client.get_events(
                starttime=t0,
                endtime=t1,
                minmagnitude=min_mag,
                includeallorigins=False,
                includearrivals=False,
            )
            yr_rows = []
            for ev in cat:
                ori = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
                if ori is None or ori.latitude is None or ori.longitude is None or ori.depth is None:
                    continue
                yr_rows.append([ori.latitude, ori.longitude, ori.depth / 1000.0])  # m -> km
            if yr_rows:
                rows.append(np.asarray(yr_rows, dtype=np.float64))
            print(f"[{yr}] fetched {len(yr_rows)} events")
        except Exception as exc:
            print(f"[{yr}] skipped ({type(exc).__name__}: {exc})")
    return np.vstack(rows) if rows else np.empty((0, 3), dtype=np.float64)


# ---------------------------------------------------------------------------
# Smoothing Helpers
# ---------------------------------------------------------------------------

# Inside build_global_depth_floor_wgs84, right after reshaping floor_km (n_lat, n_lon):
def _smooth_conservative_gaussian(
    floor_km: np.ndarray,
    lats: np.ndarray,
    grid_res_deg: float,
    dilate_radius_km: float = 200.0,
    smooth_sigma_km: float = 250.0,
    is_global_lon: bool = True,
) -> np.ndarray:
    """
    Expands deep subduction zones outward before Gaussian smoothing so deep
    floors never get pulled down by adjacent shallow ocean/craton cells.
    """
    mean_lat = float(0.5 * (lats[0] + lats[-1]))
    km_per_lat = grid_res_deg * 111.195
    km_per_lon = km_per_lat * max(np.cos(np.deg2rad(mean_lat)), 0.25)

    # 1. Expand deep plateaus outward (square-ish window in grid cells)
    r_lat = max(1, int(round(dilate_radius_km / km_per_lat)))
    r_lon = max(1, int(round(dilate_radius_km / km_per_lon)))
    mode = ("nearest", "wrap") if is_global_lon else ("nearest", "nearest")
    dilated = maximum_filter(floor_km, size=(2 * r_lat + 1, 2 * r_lon + 1), mode=mode)

    # 2. Smooth the expanded plateaus into gentle ramps
    sigma_lat = smooth_sigma_km / km_per_lat
    sigma_lon = smooth_sigma_km / km_per_lon
    smoothed = gaussian_filter(dilated, sigma=(sigma_lat, sigma_lon), mode=mode)

    # 3. Never allow smoothing to pull the floor shallower than the raw estimate
    return np.maximum(floor_km, smoothed)


def _smooth_weighted_laplacian(
    floor_km: np.ndarray,
    conf: np.ndarray,
    lats: np.ndarray,
    is_global_lon: bool,
    n_iters: int = 80,
    lam: float = 0.20,
    data_weight: float = 0.15,
) -> np.ndarray:
    """
    Confidence-weighted screened Laplacian smoothing on a lat/lon grid.
    Preserves subduction-zone gradients while smoothly diffusing across sparse areas.
    """
    u = floor_km.copy()
    u0 = floor_km.copy()
    # Weight longitude neighbors by cos(lat) so high-latitude cells aren't over-smoothed
    cos_w = np.clip(np.cos(np.deg2rad(lats)), 0.15, 1.0)[:, None]
    anchor = np.clip(data_weight * (0.1 + 0.9 * conf), 0.0, 1.0)

    for _ in range(n_iters):
        u_up = np.vstack([u[0:1, :], u[:-1, :]])
        u_dn = np.vstack([u[1:, :], u[-1:, :]])
        if is_global_lon:
            u_lt = np.roll(u, shift=1, axis=1)
            u_rt = np.roll(u, shift=-1, axis=1)
        else:
            u_lt = np.hstack([u[:, 0:1], u[:, :-1]])
            u_rt = np.hstack([u[:, 1:], u[:, -1:]])

        lap_num = (u_up + u_dn) + cos_w * (u_lt + u_rt)
        lap_den = 2.0 + 2.0 * cos_w
        u_avg = lap_num / lap_den

        # Relax toward neighbor average, anchored to u0 by local confidence
        u = (1.0 - lam) * u + lam * u_avg
        u = (1.0 - anchor) * u + anchor * u0
    return u


# ---------------------------------------------------------------------------
# Grid Builder
# ---------------------------------------------------------------------------
def build_global_depth_floor_wgs84(
    events_lld: np.ndarray,
    lat_bounds=(-90.0, 90.0),
    lon_bounds=(-180.0, 180.0),
    grid_res_deg: float = 0.25,
    search_radius_km: float = 350.0,
    smooth_mode: str = "gaussian",      # "gaussian" or "laplacian"
    dilate_radius_km: float = 200.0,
    smooth_sigma_km: float = 200.0,
    lap_iters: int = 80,
    lap_lam: float = 0.20,
    lap_data_weight: float = 0.15,
    percentile: float = 99.0,
    min_events: int = 20,
    default_floor_km: float = 80.0,
    buffer_km: float = 30.0,
    min_floor_km: float = 50.0,
    max_floor_km: float = 700.0,
    earth_a: float = 6378137.0,
    earth_e: float = 8.18191908426215e-2,
    save_path: str = "global_depth_floor_025deg.pt",
) -> dict:
    """
    Build a smooth, spatially variable minimum-depth (floor) grid from (lat, lon, depth_km).
    Saved tensor `grid` has shape (H, W) in METERS, negative downward.
    """
    lat_min, lat_max = lat_bounds
    lon_min, lon_max = lon_bounds
    is_global_lon = (lon_max - lon_min) >= 359.0

    n_lat = max(2, int(round((lat_max - lat_min) / grid_res_deg)) + 1)
    n_lon = max(2, int(round((lon_max - lon_min) / grid_res_deg)) + (0 if is_global_lon else 1))
    lats = np.linspace(lat_min, lat_max, n_lat)
    lons = np.linspace(lon_min, lon_max, n_lon, endpoint=not is_global_lon)
    lon_g, lat_g = np.meshgrid(lons, lats)

    # Filter physical depths and drop extreme catalog outliers
    valid = np.isfinite(events_lld).all(axis=1) & (events_lld[:, 2] >= 0.0) & (events_lld[:, 2] <= 750.0)
    ev = events_lld[valid]

    if len(ev) == 0:
        raise ValueError("No valid events remaining after depth filtering.")

    # WGS84 surface ECEF query in meters
    ev_xyz = lla2ecef(np.column_stack([ev[:, 0], ev[:, 1], np.zeros(len(ev))]), a=earth_a, e=earth_e)
    q_xyz = lla2ecef(np.column_stack([lat_g.ravel(), lon_g.ravel(), np.zeros(lat_g.size)]), a=earth_a, e=earth_e)
    ev_depth = ev[:, 2]

    tree = cKDTree(ev_xyz)
    nbrs = tree.query_ball_point(q_xyz, r=search_radius_km * 1000.0)

    floor_km = np.full(lat_g.size, default_floor_km, dtype=np.float64)
    conf = np.zeros(lat_g.size, dtype=np.float64)
    counts = np.zeros(lat_g.size, dtype=np.int32)

    for idx, idxs in enumerate(nbrs):
        n = len(idxs)
        counts[idx] = n
        if n == 0:
            continue
        p_depth = float(np.percentile(ev_depth[idxs], percentile))
        alpha = min(1.0, n / float(min_events))
        conf[idx] = alpha
        est = max(default_floor_km, p_depth + buffer_km)
        floor_km[idx] = (1.0 - alpha) * default_floor_km + alpha * est

    floor_km = floor_km.reshape(n_lat, n_lon)
    conf = conf.reshape(n_lat, n_lon)
    counts = counts.reshape(n_lat, n_lon)

    if smooth_mode == "gaussian":
        floor_km = _smooth_conservative_gaussian(
            floor_km,
            lats,
            grid_res_deg,
            dilate_radius_km=dilate_radius_km,
            smooth_sigma_km=smooth_sigma_km,
            is_global_lon=is_global_lon,
        )

    elif smooth_mode == "laplacian":
        floor_km = _smooth_weighted_laplacian(
            floor_km, conf, lats, is_global_lon,
            n_iters=lap_iters, lam=lap_lam, data_weight=lap_data_weight,
        )

    else:
        raise ValueError(f"Unknown smooth_mode='{smooth_mode}' (use 'gaussian' or 'laplacian')")

    floor_km = np.clip(floor_km, min_floor_km, max_floor_km)
    payload = {
        "grid": torch.from_numpy((-floor_km * 1000.0).astype(np.float32)),  # (H, W), m negative down
        "event_count": torch.from_numpy(counts),
        "lat_bounds": tuple(lat_bounds),
        "lon_bounds": tuple(lon_bounds),
        "is_global_lon": bool(is_global_lon),
        "params": {
            "grid_res_deg": grid_res_deg,
            "search_radius_km": search_radius_km,
            "smooth_mode": smooth_mode,
            "smooth_sigma_km": smooth_sigma_km,
            "dilate_radius_km": dilate_radius_km,
            "percentile": percentile,
            "min_events": min_events,
            "default_floor_km": default_floor_km,
            "buffer_km": buffer_km,
            "min_floor_km": min_floor_km,
            "max_floor_km": max_floor_km,
            "earth_a": earth_a,
            "earth_e": earth_e,
        },
    }
    if save_path is not None:
        torch.save(payload, save_path)
        print(
            f"Saved {save_path} | shape={tuple(payload['grid'].shape)} | "
            f"floor_km=[{floor_km.min():.1f}, {floor_km.max():.1f}]"
        )
    return payload


class LatLonSurfaceGrid(nn.Module):
    """
    Smooth, differentiable 2D surface lookup (upper topo ceiling OR lower depth floor).
    Values are in meters (negative downward, positive upward).
    Supports both global (wrapped +/-180 deg) and regional lat/lon slices.
    """
    def __init__(
        self,
        grid_path: str,
        lat_bounds: tuple | None = None,
        lon_bounds: tuple | None = None,
        buffer_m: float = 0.0,
        interp_mode: str = "bicubic",   # "bicubic" for smooth grads, "bilinear" for fast sampling
    ):
        super().__init__()
        payload = torch.load(grid_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            grid = payload["grid"].float()  # (H, W)
            self.lat_min, self.lat_max = payload["lat_bounds"] if lat_bounds is None else lat_bounds
            self.lon_min, self.lon_max = payload["lon_bounds"] if lon_bounds is None else lon_bounds
            self.is_global_lon = bool(payload.get("is_global_lon", (self.lon_max - self.lon_min) >= 359.0))
        else:
            # Backwards compatible with raw (H, W) tensors like cascadia_elev_01m.pt
            grid = payload.float()
            assert lat_bounds is not None and lon_bounds is not None, (
                "Pass lat_bounds and lon_bounds when loading a raw (H, W) tensor."
            )
            self.lat_min, self.lat_max = lat_bounds
            self.lon_min, self.lon_max = lon_bounds
            self.is_global_lon = (self.lon_max - self.lon_min) >= 359.0

        self.buffer_m = float(buffer_m)
        self.interp_mode = str(interp_mode)
        self.pad_cols = 2 if (self.is_global_lon and self.interp_mode == "bicubic") else (1 if self.is_global_lon else 0)
        self.n_lon = grid.shape[1]

        if self.pad_cols > 0:
            # Circular wrap along longitude for seamless values + gradients across +/-180 deg
            grid = torch.cat([grid[:, -self.pad_cols:], grid, grid[:, :self.pad_cols]], dim=1)

        self.register_buffer("surface_grid", grid.unsqueeze(0).unsqueeze(0))

    def forward(self, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
        norm_y = 2.0 * (lat - self.lat_min) / (self.lat_max - self.lat_min) - 1.0

        if self.is_global_lon:
            span = self.lon_max - self.lon_min
            lon_w = torch.remainder(lon - self.lon_min, span) + self.lon_min
            # Map [lon_min, lon_max) onto the unpadded interior [pad_cols, pad_cols + n_lon)
            frac_x = (lon_w - self.lon_min) / span * self.n_lon
            total_w = self.n_lon + 2 * self.pad_cols
            norm_x = 2.0 * (frac_x + self.pad_cols) / (total_w - 1.0) - 1.0
        else:
            norm_x = 2.0 * (lon - self.lon_min) / (self.lon_max - self.lon_min) - 1.0

        sample_coords = torch.stack([norm_x, norm_y], dim=-1).view(1, -1, 1, 2)
        sampled = F.grid_sample(
            self.surface_grid,
            sample_coords,
            mode=self.interp_mode,
            padding_mode="border",
            align_corners=True,
        )
        return sampled.view(-1) + self.buffer_m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build global WGS84 depth-floor grid from ObsPy catalog.")
    parser.add_argument("--start-year", type=int, default=1995)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--min-mag", type=float, default=4.5)
    parser.add_argument("--client", type=str, default="USGS")  # or EARTHSCOPE
    parser.add_argument("--res-deg", type=float, default=0.25)
    parser.add_argument("--smooth-mode", type=str, default="gaussian", choices=["gaussian", "laplacian"])
    parser.add_argument("--dilate-radius-km", type=float, default=200.0)
    parser.add_argument("--smooth-sigma-km", type=float, default=250.0)
    parser.add_argument("--buffer-km", type=float, default=30.0)
    parser.add_argument("--default-floor-km", type=float, default=80.0)
    parser.add_argument("--save-path", type=str, default="global_depth_floor_025deg.pt")
    parser.add_argument("--cache-events", type=str, default="global_events_obspy.npy")
    args = parser.parse_args()

    events = fetch_global_catalog_obspy(
        start_year=args.start_year,
        end_year=args.end_year,
        min_mag=args.min_mag,
        client_name=args.client,
    )
    if args.cache_events:
        np.save(args.cache_events, events)
        print(f"Cached {len(events)} raw events to {args.cache_events}")

    build_global_depth_floor_wgs84(
        events,
        grid_res_deg=args.res_deg,
        smooth_mode=args.smooth_mode,
        dilate_radius_km=args.dilate_radius_km,
        smooth_sigma_km=args.smooth_sigma_km,
        buffer_km=args.buffer_km,
        default_floor_km=args.default_floor_km,
        save_path=args.save_path,
    )

    # Quick sanity check of the lookup class
    df = LatLonSurfaceGrid(args.save_path)
    test_lat = torch.tensor([0.0, 35.0, -20.0, 45.0])    # Eq, Japan, Tonga, US craton
    test_lon = torch.tensor([0.0, 140.0, -176.0, -100.0])
    print("Sample floor (km):", (df(test_lat, test_lon) / 1000.0).tolist())



# python -c '
# import numpy as np, torch
# from download_depth_floor_grid import build_global_depth_floor_wgs84, LatLonSurfaceGrid

# events = np.load("global_events_obspy.npy")
# payload = build_global_depth_floor_wgs84(
#     events,
#     grid_res_deg=0.25,
#     smooth_mode="gaussian",
#     dilate_radius_km=250.0,
#     smooth_sigma_km=325.0,
#     buffer_km=50.0,
#     default_floor_km=120.0,
#     min_floor_km=100.0,
#     max_floor_km=700.0,
#     save_path="global_depth_floor_025deg_smooth.pt",
# )

# # Area-weighted volume fraction vs a uniform 700 km shell
# floor_km = -np.asarray(payload["grid"].tolist(), dtype=np.float64) / 1000.0
# lats = np.linspace(-90.0, 90.0, floor_km.shape[0])
# w = np.cos(np.deg2rad(lats))[:, None]
# mean_floor_km = float((floor_km * w).sum() / (w.sum() * floor_km.shape[1]))
# print(f"Area-weighted mean floor: {mean_floor_km:.1f} km ({100.0 * mean_floor_km / 700.0:.1f}% of 700 km shell)")
# '

