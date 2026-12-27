import os
import pathlib
import numpy as np
from scipy.spatial import cKDTree
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

from utils import load_config

WGS84_A = 6378137.0
WGS84_E = 8.18191908426215e-2
R_EARTH_KM = 6371.0

# High-value permanent global & regional backbone networks to prioritize
PRIORITY_NETWORKS = {
    "IU", "II", "G", "GE", "GT", "IC", "CU", "MN", "AU", "CN", "NZ",
    "US", "TA", "AK", "BK", "CI", "NC", "NN", "UW", "PB", "HV", "PR",
    "IM", "PS", "JP", "TW", "KR", "IN", "AI", "AF", "BW", "CH", "CZ",
    "DK", "EI", "ES", "FI", "FR", "GB", "GR", "HL", "HU", "IT", "KO",
    "NL", "NO", "OE", "PL", "RO", "SI", "SK", "TH", "UP", "WM",
}


def lla2ecef(p, a=WGS84_A, e=WGS84_E):
    p = np.asarray(p, dtype=float)
    lat = np.deg2rad(p[:, 0])
    lon = np.deg2rad(p[:, 1])
    alt = p[:, 2]
    N = a / np.sqrt(1.0 - (e ** 2) * (np.sin(lat) ** 2))
    x = (N + alt) * np.cos(lat) * np.cos(lon)
    y = (N + alt) * np.cos(lat) * np.sin(lon)
    z = ((1.0 - e ** 2) * N + alt) * np.sin(lat)
    return np.column_stack([x, y, z])


def km_to_chord_m(dist_km):
    theta = float(dist_km) / R_EARTH_KM
    return 2.0 * (R_EARTH_KM * 1000.0) * np.sin(0.5 * theta)


def is_north_america(lat, lon):
    """Broad bounding box covering CONUS, Alaska, Canada, Mexico, and Caribbean."""
    return (lat >= 15.0) & (lat <= 72.0) & (lon >= -170.0) & (lon <= -52.0)


def fetch_fdsn_station_catalog(
    providers=("IRIS", "GFZ", "ORFEUS"),
    starttime="2012-01-01",
    endtime="2026-01-01",
    channel="BH*,HH*,SH*,EH*",
):
    records = []
    seen_keys = set()

    for prov in providers:
        count = 0
        try:
            print(f"[INFO] Querying {prov} FDSN station service...")
            client = Client(prov)

            if prov == "GFZ":
                # Split GFZ by channel family AND 30° latitude band to stay under 250k objects
                queries = [
                    dict(channel=ch, minlatitude=lat0, maxlatitude=lat0 + 30.0)
                    for ch in channel.split(",")
                    for lat0 in range(-90, 90, 30)
                ]
            else:
                queries = [dict(channel=channel)]

            for q in queries:
                try:
                    inv = client.get_stations(
                        starttime=UTCDateTime(starttime),
                        endtime=UTCDateTime(endtime),
                        level="station",
                        **q,
                    )
                except Exception as e:
                    # Skip empty bands (FDSN 204 / no data) cleanly
                    if "204" in str(e) or "No data" in str(e):
                        continue
                    print(f"  [WARN] {prov} chunk {q} failed: {e}")
                    continue

                for net in inv:
                    net_code = str(net.code).strip()
                    for sta in net:
                        sta_code = str(sta.code).strip()
                        lat = float(sta.latitude)
                        lon = float(sta.longitude)
                        elev = float(sta.elevation) if sta.elevation is not None else 0.0

                        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                            continue

                        key = (net_code, sta_code)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)

                        prio = 1 if net_code in PRIORITY_NETWORKS else 2
                        records.append((prio, net_code, sta_code, lat, lon, elev))
                        count += 1
            print(f"  -> Added {count} unique stations from {prov}")
        except Exception as e:
            print(f"[WARN] Failed querying {prov}: {e}")

    return records


def thin_stations_two_tier(
    records,
    seed_locs=None,
    seed_stas=None,
    min_dist_global_km=220.0,
    min_dist_na_km=85.0,
    seed=42,
):
    """
    Greedy Poisson-disk spatial thinning in 3D ECEF:
      - Always keeps `seed_locs` (e.g. your existing IMS stations) first.
      - Next processes priority global/US backbone networks, then other networks.
      - Enforces `min_dist_na_km` inside North America and `min_dist_global_km` elsewhere.
    """
    rng = np.random.default_rng(seed)

    kept_locs = []
    kept_stas = []
    kept_nets = []
    kept_ecef = []

    r_global_m = km_to_chord_m(min_dist_global_km)
    r_na_m = km_to_chord_m(min_dist_na_km)

    # 1. Lock in existing seed stations (e.g., IMS network)
    if seed_locs is not None and len(seed_locs) > 0:
        seed_locs = np.asarray(seed_locs, dtype=float)
        seed_ecef = lla2ecef(seed_locs)
        for i in range(len(seed_locs)):
            kept_locs.append(seed_locs[i])
            kept_stas.append(str(seed_stas[i]) if seed_stas is not None else f"SEED_{i}")
            kept_nets.append("SEED")
            kept_ecef.append(seed_ecef[i])
        print(f"[INFO] Locked in {len(kept_locs)} seed stations.")

    # 2. Shuffle within each priority tier so selection isn't biased alphabetically
    tier1 = [r for r in records if r[0] == 1]
    tier2 = [r for r in records if r[0] == 2]
    rng.shuffle(tier1)
    rng.shuffle(tier2)
    ordered = tier1 + tier2

    if not ordered:
        return np.array(kept_locs), np.array(kept_stas), np.array(kept_nets)

    cand_locs = np.array([[r[3], r[4], r[5]] for r in ordered], dtype=float)
    cand_ecef = lla2ecef(cand_locs)
    cand_in_na = is_north_america(cand_locs[:, 0], cand_locs[:, 1])

    # Rebuild KDTree periodically in batches for O(N log N) speed
    REBUILD_EVERY = 64
    pending_ecef = []
    tree = cKDTree(np.array(kept_ecef)) if kept_ecef else None

    for idx, rec in enumerate(ordered):
        _, net_code, sta_code, lat, lon, elev = rec
        pt_ecef = cand_ecef[idx]
        min_r = r_na_m if cand_in_na[idx] else r_global_m

        too_close = False
        if tree is not None:
            d_tree, _ = tree.query(pt_ecef, k=1)
            if d_tree < min_r:
                too_close = True

        if not too_close and pending_ecef:
            d_pend = np.min(np.linalg.norm(np.asarray(pending_ecef) - pt_ecef, axis=1))
            if d_pend < min_r:
                too_close = True

        if not too_close:
            kept_locs.append([lat, lon, elev])
            kept_stas.append(sta_code)
            kept_nets.append(net_code)
            kept_ecef.append(pt_ecef)
            pending_ecef.append(pt_ecef)

            if len(pending_ecef) >= REBUILD_EVERY:
                tree = cKDTree(np.array(kept_ecef))
                pending_ecef.clear()

    return (
        np.array(kept_locs, dtype=np.float64),
        np.array(kept_stas),
        np.array(kept_nets),
    )


if __name__ == "__main__":
    config = load_config("config.yaml")
    name_of_project = config["name_of_project"]

    path_to_file = str(pathlib.Path().absolute()) + os.sep

    # 1. Fetch global stations from IRIS (EarthScope) + GFZ + ORFEUS
    records = fetch_fdsn_station_catalog(
        providers=("IRIS", "GFZ", "ORFEUS"),
        starttime="2012-01-01",
        endtime="2026-01-01",
    )
    print(f"[INFO] Total raw unique stations fetched: {len(records)}")

    # 2. Light spatial de-duplication (~100 m) to remove co-located/overlapping stations
    #    while keeping dense local arrays intact for multi-domain sampling.
    DEDUP_KM = 0.1  # 100 meters
    locs, stas, nets = thin_stations_two_tier(
        records=records,
        seed_locs=None,
        seed_stas=None,
        min_dist_global_km=DEDUP_KM,
        min_dist_na_km=DEDUP_KM,
        seed=42,
    )

    na_count = int(np.sum(is_north_america(locs[:, 0], locs[:, 1])))
    print(
        f"[RESULT] Kept {len(locs)} de-duplicated global candidate stations "
        f"(dropped {len(records) - len(locs)} within {DEDUP_KM * 1000:.0f} m; "
        f"{na_count} in North America, {len(locs) - na_count} rest of world)."
    )

    out_path = path_to_file + "global_candidate_stations.npz"
    np.savez(out_path, locs=locs, stas=stas, nets=nets)
    print(f"[SUCCESS] Saved station file to {out_path}")