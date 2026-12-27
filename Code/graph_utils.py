

from imports import *
from updated_utils import *
from updated_utils import _eval_trv_and_enu_grad_autograd

try:
	from numba import njit
	_HAS_NUMBA = True
except Exception:
	_HAS_NUMBA = False


################################
####### Product Graphs #########
################################


# Minor tie-averaging quirk in _rasterize_grid: When two picks land symmetrically on opposite sides of a bin center 
# (e.g., -0.08 s and +0.08 s), signed_acc / cnt averages to 0.0, producing gauss = 1.0 instead of 
# exp(-0.5 * (0.08 / sig_t)^2). At dt_raster = sig_t / 16 this is tiny unless picks are widely straddling, 
# so mostly harmless (switching gauss_ch to evaluate at min_abs[write] if needed eliminates it while keeping tanh averaged to 0).

class StaggeredSubgraphExtractor:
	"""
	Scale-invariant single-resolution dynamic 4D subgraph & feature extractor over staggered (X_even, X_odd) grids.
	Automatically calibrates rasterization resolution (dt_raster) and padding (t_pad) from kernel_sig_t.
	"""

	STATIC_KEYS = (
		"n_stations", "n_even", "n_odd", "n_3d", "X_3d",
		"dt_cycle", "dt_odd_offset", "sig_t", "dt_raster", "k_sta", "max_trv",
		"parity", "t_offset", "trv_3d", "trv_p_valid", "trv_s_valid",
		"trv_p_raw_valid", "trv_s_raw_valid", "pair_dist_valid", "max_src_sta_dist_km",
		"knn_sta", "trv_p_bins", "trv_s_bins",
		"src_csr_indptr", "src_csr_indices", "src_csr_dc", "src_csr_attr",
		"sta_csr_indptr", "sta_csr_indices", "silent_nbr_sta",
	)

	def __init__(
		self,
		P=None,
		locs=None,
		level_dict=None,
		intra_graph_dict=None,
		trv_even=None,
		trv_odd=None,
		A_sta_sta=None,
		static_cache=None,
		static_cache_path=None,
		k_nearest_sta=None,
		k_local_attach=3,
		k_silent_expand=4,  # max nearest neighbors per active station for silent wavefront boundary expansion (None = all sta_csr neighbors)
		dt_raster=None,
		bins_per_sigma=16.0,
		t_pad=None,
		k_top=2,
		scale_window=1.0,
		device="cuda",
		max_stage1_elems=50_000_000, # 15_000_000
		max_src_sta_dist_km=None,
		dist_coords_src_km=None,
		dist_coords_sta_km=None,
		use_phase_types=True,
		locs_are_latlon=None
	):
		self.device = torch.device(device)
		self.max_stage1_elems = int(max_stage1_elems)
		self.k_top = int(k_top)
		self.scale_window = float(scale_window)
		self.k_silent_expand = int(k_silent_expand) if k_silent_expand is not None else None
		self.silent_nbr_sta = None
		self.pair_dist_valid = None
		# self.max_src_sta_dist_km = float(max_src_sta_dist_km) if max_src_sta_dist_km is not None else None
		self.locs = np.asarray(locs) if locs is not None else None
		self.use_phase_types = bool(use_phase_types)
		self.locs_are_latlon = locs_are_latlon

		req_max_dist = float(max_src_sta_dist_km) if max_src_sta_dist_km is not None else None
		if req_max_dist is not None and (np.isnan(req_max_dist) or req_max_dist < 0.0):
			raise ValueError(f"max_src_sta_dist_km must be >= 0 or +inf, got {req_max_dist}.")
		self.max_src_sta_dist_km = req_max_dist
		self.trv_p_raw_valid = None
		self.trv_s_raw_valid = None

		# --- Load or Build Static Domain & Station Geometry ---
		loaded = False
		if static_cache is not None:
			self._load_static_dict(static_cache)
			loaded = True
		elif static_cache_path is not None and os.path.exists(static_cache_path):
			cache_dict = torch.load(static_cache_path, map_location=self.device, weights_only=True)
			self._load_static_dict(cache_dict)
			loaded = True

		if not loaded:
			assert self.locs is not None, "locs must be provided when not loading from static_cache"
			self.n_stations = len(self.locs)
			assert self.n_stations > 0, "n_stations must be > 0"
			self.dt_cycle = float(level_dict["temporal_step"]["dt"])
			self.dt_odd_offset = float(level_dict["temporal_step"]["dt_odd_offset"])
			# self.sig_t = float(level_dict["downstream_kernels"]["sigma_input"])
			# self.sig_t = float(level_dict["downstream_kernels"]["kernel_sig_t"])
			self.sig_t = float(level_dict["kernel_sig_t"])

			# Scale-invariant raster step: ~16 bins per sigma_input across local, regional, and global scales
			self.dt_raster = float(dt_raster) if dt_raster is not None else float(self.sig_t / float(bins_per_sigma))

			X_e = np.asarray(level_dict["X_even"], dtype=np.float64)
			X_o = np.asarray(level_dict["X_odd"], dtype=np.float64)
			self.n_even = len(X_e)
			self.n_odd = len(X_o)
			self.n_3d = self.n_even + self.n_odd
			self.X_3d = torch.as_tensor(np.vstack([X_e, X_o]), device=self.device, dtype=torch.float64)

			parity_np = np.concatenate([
				np.zeros(self.n_even, dtype=np.int64),
				np.ones(self.n_odd, dtype=np.int64),
			])
			t_offset_np = np.where(parity_np == 0, 0.0, self.dt_odd_offset).astype(np.float32)
			self.parity = torch.as_tensor(parity_np, device=self.device, dtype=torch.long)
			self.t_offset = torch.as_tensor(t_offset_np, device=self.device, dtype=torch.float32)

			# Optional max source-station chord distance mask [n_3d, n_stations]
			if self.max_src_sta_dist_km is not None and not np.isposinf(self.max_src_sta_dist_km):
				self.pair_dist_valid = self._compute_pair_dist_valid(dist_coords_src_km, dist_coords_sta_km)
			else:
				self.max_src_sta_dist_km = None
				self.pair_dist_valid = None

			# Sanitize NaN/invalid travel times (e.g., core shadow zones) & apply optional distance mask
			trv_raw = torch.as_tensor(
				np.concatenate([np.asarray(trv_even, dtype=np.float32), np.asarray(trv_odd, dtype=np.float32)], axis=0),
				device=self.device,
				dtype=torch.float32,
			)
			self.trv_p_raw_valid = torch.isfinite(trv_raw[:, :, 0]) & (trv_raw[:, :, 0] >= 0.0)
			self.trv_s_raw_valid = torch.isfinite(trv_raw[:, :, 1]) & (trv_raw[:, :, 1] >= 0.0)
			if self.pair_dist_valid is not None:
				self.trv_p_valid = self.trv_p_raw_valid & self.pair_dist_valid
				self.trv_s_valid = self.trv_s_raw_valid & self.pair_dist_valid
			else:
				self.trv_p_valid = self.trv_p_raw_valid.clone()
				self.trv_s_valid = self.trv_s_raw_valid.clone()
			self.trv_3d = torch.where(torch.isfinite(trv_raw) & (trv_raw >= 0.0), trv_raw, 0.0)

			if k_nearest_sta is None:
				k_sta = min(max(16, int(round(0.20 * self.n_stations))), 32, self.n_stations)
			else:
				k_sta = min(int(k_nearest_sta), self.n_stations)
			self.k_sta = k_sta
			self._rebuild_trv_derived()

			self._build_unified_4d_source_csr(intra_graph_dict)
			self._build_station_csr(A_sta_sta, 
				k_silent_expand = self.k_silent_expand, 
				dist_coords_sta_km = dist_coords_sta_km, 
				locs_are_latlon = locs_are_latlon)

			if static_cache_path is not None:
				os.makedirs(os.path.dirname(os.path.abspath(static_cache_path)), exist_ok=True)
				torch.save(self.export_static_dict(to_cpu=True), static_cache_path)


		if loaded and req_max_dist is not None:
			if np.isposinf(req_max_dist):
				# Dropping the distance cutoff needs no dist_coords_* on new caches
				if self.pair_dist_valid is not None or self.max_src_sta_dist_km is not None:
					if self.trv_p_raw_valid is not None and self.trv_s_raw_valid is not None:
						self.trv_p_valid = self.trv_p_raw_valid.clone()
						self.trv_s_valid = self.trv_s_raw_valid.clone()
						self.pair_dist_valid = None
						self.max_src_sta_dist_km = None
						self._rebuild_trv_derived()
					elif self.pair_dist_valid is not None and (~self.pair_dist_valid).any():
						raise ValueError(
							"Cannot remove max_src_sta_dist_km on a legacy static cache "
							"missing trv_p_raw_valid / trv_s_raw_valid. Rebuild the cache."
						)
					else:
						self.pair_dist_valid = None
						self.max_src_sta_dist_km = None
			else:
				cached_max_dist = self.max_src_sta_dist_km
				dist_changed = (
					self.pair_dist_valid is None
					or cached_max_dist is None
					or not np.isclose(cached_max_dist, req_max_dist, rtol=1e-6, atol=1e-6)
				)
				if dist_changed:
					old_dist_valid = self.pair_dist_valid
					self.max_src_sta_dist_km = req_max_dist
					new_dist_valid = self._compute_pair_dist_valid(dist_coords_src_km, dist_coords_sta_km)

					if self.trv_p_raw_valid is not None and self.trv_s_raw_valid is not None:
						# New cache: exact for both tightening and widening
						self.trv_p_valid = self.trv_p_raw_valid & new_dist_valid
						self.trv_s_valid = self.trv_s_raw_valid & new_dist_valid
					elif old_dist_valid is None:
						# Legacy cache with no baked-in distance mask: safe to tighten
						self.trv_p_valid = self.trv_p_valid & new_dist_valid
						self.trv_s_valid = self.trv_s_valid & new_dist_valid
					elif (new_dist_valid & ~old_dist_valid).any():
						# Legacy cache already masked out pairs that the new cutoff allows
						raise ValueError(
							f"Cannot widen max_src_sta_dist_km to {req_max_dist} on a legacy static cache "
							"missing trv_p_raw_valid / trv_s_raw_valid. Rebuild the cache."
						)
					else:
						# Legacy cache, strictly tightening or equal cutoff: exact
						self.trv_p_valid = self.trv_p_valid & new_dist_valid
						self.trv_s_valid = self.trv_s_valid & new_dist_valid

					self.pair_dist_valid = new_dist_valid
					self._rebuild_trv_derived()

		# Ensure silent_nbr_sta matches requested k_silent_expand (even when loading an older static_cache)
		if self.k_silent_expand is None or self.k_silent_expand <= 0:
			self.silent_nbr_sta = None
		elif self.silent_nbr_sta is None or self.silent_nbr_sta.shape[1] != self.k_silent_expand:
			self._build_silent_nbr_sta(self.k_silent_expand, dist_coords_sta_km = dist_coords_sta_km, locs_are_latlon = locs_are_latlon)

		# Scale-invariant kernel padding (>= 4 * sigma_input * scale_window)
		self.t_pad = float(t_pad) if t_pad is not None else float(4.0 * self.scale_window * self.sig_t)
		self.k_local_attach = min(int(k_local_attach), self.k_sta)

		# --- Rasterize picks (if provided) ---
		if P is not None:
			self.update_picks(P)
		else:
			self.P = np.empty((0, 5))
			self.T_start, self.n_bins = 0.0, 1
			self.grids = torch.zeros((3, self.n_stations, 1, 3 * self.k_top), device=self.device)

		# Note that this sets self.pair_dist_valid = None when uncapped (matching a fresh max_src_sta_dist_km=None build, 
		# skipping mask lookups, and avoiding an [n_3d, n_stations] allocation). If any external caller 
		# reads extractor.pair_dist_valid expecting a bool tensor rather than None, substitute 
		# torch.ones((self.n_3d, self.n_stations), dtype=torch.bool, device=self.device) on those two lines.

	def _compute_pair_dist_valid(self, dist_coords_src_km, dist_coords_sta_km):
		if dist_coords_src_km is None or dist_coords_sta_km is None:
			raise ValueError(
				"max_src_sta_dist_km is set, so dist_coords_src_km and dist_coords_sta_km "
				"(Cartesian km, shapes [n_3d, 3] and [n_stations, 3]) are required."
			)
		src_km_t = torch.as_tensor(
			np.asarray(dist_coords_src_km, dtype=np.float64).reshape(self.n_3d, 3),
			device=self.device,
			dtype=torch.float64,
		)
		sta_km_t = torch.as_tensor(
			np.asarray(dist_coords_sta_km, dtype=np.float64).reshape(self.n_stations, 3),
			device=self.device,
			dtype=torch.float64,
		)
		return torch.cdist(src_km_t, sta_km_t) <= self.max_src_sta_dist_km

	def _rebuild_trv_derived(self):
		any_valid = self.trv_p_valid | self.trv_s_valid
		self.max_trv = float(self.trv_3d[any_valid].max().item()) if any_valid.any() else 0.0

		p_sort_key = torch.where(
			self.trv_p_valid,
			self.trv_3d[:, :, 0],
			torch.where(self.trv_s_valid, self.trv_3d[:, :, 1] / 1.73, float("inf")),
		)
		_, knn_sta = torch.topk(p_sort_key, k=self.k_sta, dim=1, largest=False)
		self.knn_sta = knn_sta

		node_idx_exp = torch.arange(self.n_3d, device=self.device).unsqueeze(1)
		trv_knn = self.trv_3d[node_idx_exp, knn_sta, :]
		self.trv_p_bins = torch.round(trv_knn[:, :, 0] / self.dt_raster).long()
		self.trv_s_bins = torch.round(trv_knn[:, :, 1] / self.dt_raster).long()

	def export_static_dict(self, to_cpu=False):
		out = {}
		for k in self.STATIC_KEYS:
			val = getattr(self, k, None)
			if isinstance(val, torch.Tensor):
				out[k] = val.cpu() if to_cpu else val
			else:
				out[k] = val
		return out

	def _load_static_dict(self, d):
		for k in self.STATIC_KEYS:
			val = d.get(k, None)
			if isinstance(val, torch.Tensor):
				val = val.to(self.device)
			setattr(self, k, val)

	def _build_unified_4d_source_csr(self, intra):

		Ne = self.n_even
		dt_off = self.dt_odd_offset
		dt_rem = self.dt_cycle - dt_off  # equals dt_off when dt_off == 0.5 * dt_cycle
		ei_ee, ea_ee = intra["even_to_even"]
		ei_oo, ea_oo = intra["odd_to_odd"]
		ei_eo, ea_eo = intra["even_to_odd"]
		ei_oe, ea_oe = intra["odd_to_even"]

		s_ee, d_ee = ei_ee[0], ei_ee[1]
		dc_ee = np.zeros_like(s_ee)
		a_ee = np.column_stack([ea_ee, np.zeros(len(s_ee), dtype=np.float32)])

		s_oo, d_oo = ei_oo[0] + Ne, ei_oo[1] + Ne
		dc_oo = np.zeros_like(s_oo)
		a_oo = np.column_stack([ea_oo, np.zeros(len(s_oo), dtype=np.float32)])

		s_eo, d_eo = ei_eo[0], ei_eo[1] + Ne
		dc_eo_fwd = np.zeros_like(s_eo)
		a_eo_fwd = np.column_stack([ea_eo, np.full(len(s_eo), +dt_off, dtype=np.float32)])
		dc_eo_bwd = np.full_like(s_eo, -1)
		a_eo_bwd = np.column_stack([ea_eo, np.full(len(s_eo), -dt_rem, dtype=np.float32)])

		s_oe, d_oe = ei_oe[0] + Ne, ei_oe[1]
		dc_oe_bwd = np.zeros_like(s_oe)
		a_oe_bwd = np.column_stack([ea_oe, np.full(len(s_oe), -dt_off, dtype=np.float32)])
		dc_oe_fwd = np.full_like(s_oe, +1)
		a_oe_fwd = np.column_stack([ea_oe, np.full(len(s_oe), +dt_rem, dtype=np.float32)])


		u_self = np.arange(self.n_3d, dtype=np.int64)
		dc_t_fwd = np.ones(self.n_3d, dtype=np.int64)
		dc_t_bwd = -np.ones(self.n_3d, dtype=np.int64)
		a_t_fwd = np.zeros((self.n_3d, 5), dtype=np.float32)
		a_t_fwd[:, 4] = +self.dt_cycle
		a_t_bwd = np.zeros((self.n_3d, 5), dtype=np.float32)
		a_t_bwd[:, 4] = -self.dt_cycle

		src_all = np.concatenate([s_ee, s_oo, s_eo, s_eo, s_oe, s_oe, u_self, u_self])
		dst_all = np.concatenate([d_ee, d_oo, d_eo, d_eo, d_oe, d_oe, u_self, u_self])
		dc_all = np.concatenate([dc_ee, dc_oo, dc_eo_fwd, dc_eo_bwd, dc_oe_bwd, dc_oe_fwd, dc_t_fwd, dc_t_bwd])
		attr_all = np.vstack([a_ee, a_oo, a_eo_fwd, a_eo_bwd, a_oe_bwd, a_oe_fwd, a_t_fwd, a_t_bwd])

		order = np.lexsort((dc_all, dst_all, src_all))
		src_s, dst_s, dc_s, attr_s = src_all[order], dst_all[order], dc_all[order], attr_all[order]
		counts = np.bincount(src_s, minlength=self.n_3d)
		indptr = np.zeros(self.n_3d + 1, dtype=np.int64)
		np.cumsum(counts, out=indptr[1:])

		self.src_csr_indptr = torch.as_tensor(indptr, device=self.device, dtype=torch.long)
		self.src_csr_indices = torch.as_tensor(dst_s, device=self.device, dtype=torch.long)
		self.src_csr_dc = torch.as_tensor(dc_s, device=self.device, dtype=torch.long)
		self.src_csr_attr = torch.as_tensor(attr_s, device=self.device, dtype=torch.float32)

	def _build_station_csr(self, A_sta_sta, k_silent_expand=4, dist_coords_sta_km = None, locs_are_latlon = None):
		A = np.asarray(A_sta_sta, dtype=np.int64)
		self_loops = np.arange(self.n_stations, dtype=np.int64)
		pairs = np.unique(
			np.stack([np.concatenate([self_loops, A[0]]), np.concatenate([self_loops, A[1]])], axis=1),
			axis=0,
		)
		counts = np.bincount(pairs[:, 0], minlength=self.n_stations)
		indptr = np.zeros(self.n_stations + 1, dtype=np.int64)
		np.cumsum(counts, out=indptr[1:])
		self.sta_csr_indptr = torch.as_tensor(indptr, device=self.device, dtype=torch.long)
		self.sta_csr_indices = torch.as_tensor(pairs[:, 1], device=self.device, dtype=torch.long)
		self._build_silent_nbr_sta(k_silent_expand, dist_coords_sta_km = dist_coords_sta_km, locs_are_latlon = locs_are_latlon)



	def _build_silent_nbr_sta(self, k_silent_expand, dist_coords_sta_km=None, locs_are_latlon=None):
		if k_silent_expand is None or int(k_silent_expand) <= 0:
			self.silent_nbr_sta = None
			return

		k_exp = int(k_silent_expand)
		silent_nbr = torch.full((self.n_stations, k_exp), -1, dtype=torch.long, device=self.device)
		indptr_cpu = self.sta_csr_indptr.cpu().numpy()
		indices_cpu = self.sta_csr_indices.cpu().numpy()

		sta_ref = None
		if dist_coords_sta_km is not None:
			# Exact for local/regional Cartesian km; chord distance matches great-circle order for global ECEF
			sta_ref = np.asarray(dist_coords_sta_km, dtype=np.float64).reshape(self.n_stations, 3)
		elif self.locs is not None and locs_are_latlon is not None:
			pts = np.asarray(self.locs, dtype=np.float64)[:, :3]
			if locs_are_latlon:
				lat, lon = np.deg2rad(pts[:, 0]), np.deg2rad(pts[:, 1])
				sta_ref = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
			else:
				sta_ref = pts

		if sta_ref is not None:
			for s in range(self.n_stations):
				nbrs = indices_cpu[indptr_cpu[s] : indptr_cpu[s + 1]]
				nbrs = nbrs[nbrs != s]
				if len(nbrs) > 0:
					dists = np.linalg.norm(sta_ref[nbrs] - sta_ref[s], axis=1)
					order = np.argsort(dists)[:k_exp]
					silent_nbr[s, : len(order)] = torch.as_tensor(nbrs[order], device=self.device)
		else:
			# Scale-invariant fallback: masked P-wave travel-time MSE across shared valid grid nodes
			trv_p = self.trv_3d[:, :, 0].cpu().numpy()
			vp = self.trv_p_valid.cpu().numpy()
			for s in range(self.n_stations):
				nbrs = indices_cpu[indptr_cpu[s] : indptr_cpu[s + 1]]
				nbrs = nbrs[nbrs != s]
				if len(nbrs) > 0:
					common = vp[:, nbrs] & vp[:, s : s + 1]
					cnt = common.sum(axis=0)
					diff_sq = np.where(common, (trv_p[:, nbrs] - trv_p[:, s : s + 1]) ** 2, 0.0)
					dists = np.where(cnt > 0, diff_sq.sum(axis=0) / np.maximum(cnt, 1), np.inf)
					order = np.argsort(dists)[:k_exp]
					silent_nbr[s, : len(order)] = torch.as_tensor(nbrs[order], device=self.device)

		self.silent_nbr_sta = silent_nbr


	@staticmethod
	def _gather_csr_neighbors(nodes, indptr, indices):
		starts = indptr[nodes]
		ends = indptr[nodes + 1]
		deg = ends - starts
		total = int(deg.sum().item())
		if total == 0:
			empty = torch.empty((0,), dtype=torch.long, device=nodes.device)
			return empty, empty, empty
		q_pos = torch.repeat_interleave(torch.arange(nodes.numel(), device=nodes.device), deg)
		offsets = torch.arange(total, device=nodes.device) - torch.repeat_interleave(
			torch.cumsum(deg, 0) - deg, deg
		)
		edge_ids = torch.repeat_interleave(starts, deg) + offsets
		return q_pos, indices[edge_ids], edge_ids

	@classmethod
	def _induce_product_edges(
		cls,
		uniq_key,
		edge_u,
		edge_s,
		n_stations,
		n_act,
		sta_csr_indptr,
		sta_csr_indices,
		src_edge_index,
		prod_has_signal=None,
		chunk_e=25_000_000,
		u_chunk=2_000_000,
	):
		"""
		Shared Stage 5 induced product-edge builder used by both dynamic `extract_subgraph`
		and static `SpectralProductSampler.build_static_topology`.
		"""
		device = uniq_key.device
		n_prod = uniq_key.numel()
		prune = prod_has_signal is not None

		# 5a. Station-neighbor product edges: (u, s) <-> (u, s')
		q_p, nbr_s, _ = cls._gather_csr_neighbors(edge_s, sta_csr_indptr, sta_csr_indices)
		not_self_sta = nbr_s != edge_s[q_p]
		q_p, nbr_s = q_p[not_self_sta], nbr_s[not_self_sta]
		del not_self_sta

		src_sta_list, dst_sta_list = [], []
		for e0 in range(0, q_p.numel(), chunk_e):
			e1 = min(e0 + chunk_e, q_p.numel())
			qp_b = q_p[e0:e1]
			ck_b = edge_u[qp_b] * n_stations + nbr_s[e0:e1]
			pos_b = torch.searchsorted(uniq_key, ck_b)
			val_b = (pos_b < n_prod) & (uniq_key[pos_b.clamp(max=max(n_prod - 1, 0))] == ck_b)
			sp_b, dp_b = qp_b[val_b], pos_b[val_b]

			if prune:
				act_b = prod_has_signal[sp_b] | prod_has_signal[dp_b]
				if act_b.any():
					src_sta_list.append(sp_b[act_b].to(torch.int32))
					dst_sta_list.append(dp_b[act_b].to(torch.int32))
			elif sp_b.numel() > 0:
				src_sta_list.append(sp_b.to(torch.int32))
				dst_sta_list.append(dp_b.to(torch.int32))

		A_prod_sta_sta = (
			torch.stack([torch.cat(src_sta_list), torch.cat(dst_sta_list)], dim=0)
			if src_sta_list
			else torch.empty((2, 0), dtype=torch.int32, device=device)
		)

		# 5b. Source-neighbor product edges: (u, s) <-> (u', s)
		if src_edge_index.shape[1] > 1 and not bool(
			(src_edge_index[0, :-1] <= src_edge_index[0, 1:]).all()
		):
			raise ValueError("_induce_product_edges requires src_edge_index sorted by row 0.")

		s_deg = torch.bincount(src_edge_index[0], minlength=n_act)
		s_ptr = torch.zeros(n_act + 1, dtype=torch.long, device=device)
		torch.cumsum(s_deg, dim=0, out=s_ptr[1:])

		src_p_list, dst_p_list, eid_p_list = [], [], []
		for p0 in range(0, n_prod, u_chunk):
			p1 = min(p0 + u_chunk, n_prod)
			qu_b, du_b, eid_b = cls._gather_csr_neighbors(edge_u[p0:p1], s_ptr, src_edge_index[1])
			if qu_b.numel() == 0:
				continue
			qu_global = qu_b + p0
			not_self = du_b != edge_u[qu_global]
			qu_global, du_b, eid_b = qu_global[not_self], du_b[not_self], eid_b[not_self]

			ck_b = du_b * n_stations + edge_s[qu_global]
			pos_b = torch.searchsorted(uniq_key, ck_b)
			val_b = (pos_b < n_prod) & (uniq_key[pos_b.clamp(max=max(n_prod - 1, 0))] == ck_b)
			sp_b, dp_b, ep_b = qu_global[val_b], pos_b[val_b], eid_b[val_b]

			if prune:
				act_b = prod_has_signal[sp_b] | prod_has_signal[dp_b]
				if act_b.any():
					src_p_list.append(sp_b[act_b].to(torch.int32))
					dst_p_list.append(dp_b[act_b].to(torch.int32))
					eid_p_list.append(ep_b[act_b].to(torch.int32))
			elif sp_b.numel() > 0:
				src_p_list.append(sp_b.to(torch.int32))
				dst_p_list.append(dp_b.to(torch.int32))
				eid_p_list.append(ep_b.to(torch.int32))

		if src_p_list:
			A_prod_src_src = torch.stack([torch.cat(src_p_list), torch.cat(dst_p_list)], dim=0)
			A_prod_src_src_edge_id = torch.cat(eid_p_list)
		else:
			A_prod_src_src = torch.empty((2, 0), dtype=torch.int32, device=device)
			A_prod_src_src_edge_id = torch.empty((0,), dtype=torch.int32, device=device)

		return A_prod_sta_sta, A_prod_src_src, A_prod_src_src_edge_id

	def remap_picks_to_subgraph(self, sub, tpick, ipick, phase_label, trv_out_q=None):
		"""
		Filters and remaps global pick tensors (`tpick`, `ipick`, `phase_label`) and
		optional query travel times (`trv_out_q`) onto `sub["active_sta"]` (`0 .. n_act_sta - 1`).

		Fast-paths with zero copies when `sub["active_sta"]` covers all stations in order.
		"""
		active_sta = sub["active_sta"].long()
		n_act_sta = active_sta.numel()

		if n_act_sta == 0:
			empty_f = tpick.new_empty((0,))
			empty_l = ipick.new_empty((0,), dtype=ipick.dtype)
			empty_p = phase_label.new_empty((0,), dtype=phase_label.dtype)
			trv_sub = trv_out_q[:, :0, :] if trv_out_q is not None else None
			return empty_f, empty_l, empty_p, trv_sub

		# O(1) identity fast-path (only when active_sta is strictly 0..n_stations-1 in order)
		if (
			n_act_sta == self.n_stations
			and int(active_sta[0].item()) == 0
			and int(active_sta[-1].item()) == self.n_stations - 1
			and torch.equal(active_sta, torch.arange(self.n_stations, device=active_sta.device))
		):
			if ipick.numel() == 0 or (
				int(ipick.min().item()) >= 0 and int(ipick.max().item()) < self.n_stations
			):
				return tpick, ipick, phase_label, trv_out_q

		sta_to_local = torch.full((self.n_stations,), -1, dtype=torch.long, device=active_sta.device)
		sta_to_local[active_sta] = torch.arange(n_act_sta, device=active_sta.device)

		ipick_long = ipick.view(-1).long()
		in_range = (ipick_long >= 0) & (ipick_long < self.n_stations)
		mapped = torch.full_like(ipick_long, -1)
		mapped[in_range] = sta_to_local[ipick_long[in_range]]

		keep = mapped >= 0
		tpick_sub = tpick[keep]
		ipick_sub = mapped[keep].to(ipick.dtype)
		phase_sub = phase_label[keep]
		trv_sub = trv_out_q[:, active_sta, :] if trv_out_q is not None else None

		return tpick_sub, ipick_sub, phase_sub, trv_sub

	@torch.no_grad()
	def extract_static_window_features(self, static_topo, t0=0.0, trv_4d=None, eval_chunk=500_000):
		t0_val = float(np.squeeze(t0))
		t_rel_all = static_topo["active_time_rel"]
		# max_valid_t = max(86400.0, float(self.n_bins * self.dt_raster) * 2.0)
		# bad_t = (~torch.isfinite(t_rel_all)) | (t_rel_all.abs() > max_valid_t)
		# if bad_t.any():
		# 	t_rel_all = torch.where(bad_t, torch.zeros_like(t_rel_all), t_rel_all)

		max_valid_t = max(86400.0, float(self.n_bins * self.dt_raster) * 2.0)
		bad_t = (~torch.isfinite(t_rel_all)) | (t_rel_all.abs() > max_valid_t)
		if bad_t.any():
			n_bad = int(bad_t.sum().item())
			finite_vals = t_rel_all[torch.isfinite(t_rel_all)]
			f_min = finite_vals.min().item() if finite_vals.numel() > 0 else float("nan")
			f_max = finite_vals.max().item() if finite_vals.numel() > 0 else float("nan")
			raise ValueError(
				f"Invalid active_time_rel in static_topo ({n_bad}/{t_rel_all.numel()} entries; "
				f"max_valid_t={max_valid_t:.1f}s, finite_min={f_min:.3e}, finite_max={f_max:.3e})."
			)

		src_u = static_topo["edge_u"].long()
		node_3d = static_topo["active_node_3d"][src_u].long()
		edge_s = static_topo["active_sta"][static_topo["edge_s_local"]].long()
		# t_rel_e = t_rel_all[src_u]
		# t_orig_e = t0_val + t_rel_e
		t_rel_e = t_rel_all[src_u]
		t_orig_e = t0_val + t_rel_e.to(torch.float64)  # was float32


		if trv_4d is not None:
			trv_4d = torch.as_tensor(trv_4d, dtype=torch.float32, device=self.device)

		n_prod = edge_s.numel()
		feat_dim = 4 * 3 * self.k_top
		edge_val = torch.empty((n_prod, feat_dim), dtype=torch.float32, device=self.device)
		edge_mask = torch.empty((n_prod, 4), dtype=torch.float32, device=self.device)

		for p0 in range(0, n_prod, eval_chunk):
			p1 = min(p0 + eval_chunk, n_prod)
			if trv_4d is not None:
				trv_slice = trv_4d[src_u[p0:p1], edge_s[p0:p1], :]
				edge_val[p0:p1], edge_mask[p0:p1] = self._eval_pair_features(
					node_3d[p0:p1], t_orig_e[p0:p1], edge_s[p0:p1], trv_override=trv_slice
				)
			else:
				edge_val[p0:p1], edge_mask[p0:p1] = self._eval_pair_features(
					node_3d[p0:p1], t_orig_e[p0:p1], edge_s[p0:p1]
				)

		if trv_4d is not None:
			trv_pair_all = trv_4d[src_u, edge_s]
			valid_4d = torch.isfinite(trv_pair_all) & (trv_pair_all >= 0.0)
			if (
				self.pair_dist_valid is not None
				and node_3d.numel() > 0
				and int(node_3d.max()) < self.pair_dist_valid.shape[0]
			):
				valid_4d = valid_4d & self.pair_dist_valid[node_3d, edge_s].unsqueeze(1)
			trv_all = torch.where(valid_4d, trv_pair_all, 0.0)
			tlatent_valid = valid_4d
		else:
			trv_all = self.trv_3d[node_3d, edge_s, :]
			tlatent_valid = torch.stack(
				[self.trv_p_valid[node_3d, edge_s], self.trv_s_valid[node_3d, edge_s]],
				dim=1,
			)
		tlatent = t_rel_e.unsqueeze(1) + trv_all


		sub = {
			"active_node_3d": static_topo["active_node_3d"],
			"active_parity": static_topo["active_parity"],
			"active_time_rel": t_rel_all, # static_topo["active_time_rel"]
			"A_src_src": static_topo["A_src_src"],
			"active_sta": static_topo["active_sta"],
			"A_sta_sta": static_topo["A_sta_sta"],
			"A_src_in_sta": static_topo["A_src_in_sta"],
			"sta_to_src_val": edge_val,
			"sta_to_src_mask": edge_mask,
			"A_src_in_prod": static_topo["A_src_in_prod"],
			"A_sta_in_prod": static_topo["A_sta_in_prod"],
			"A_prod_sta_sta": static_topo["A_prod_sta_sta"],
			"A_prod_src_src": static_topo["A_prod_src_src"],
			"A_prod_src_src_edge_id": static_topo["A_prod_src_src_edge_id"],
			"tlatent": tlatent,
			"tlatent_valid": tlatent_valid
		}
		if "src_edge_attr" in static_topo:
			sub["src_edge_attr"] = static_topo["src_edge_attr"]
		return sub


	def update_picks(self, P_new, origin_bounds=None, use_phase_types=None):
		"""
		origin_bounds: optional (t_orig_min, t_orig_max). Automatically extends the upper
		arrival cutoff by +self.max_trv and filters picks with a ±self.t_pad kernel margin
		so boundary bins retain full Gaussian tails from nearby picks.
		use_phase_types: if False, sets P[:, 4] = -1 so rasterization is strictly phase-blind
		(Channel 0 = all arrivals; Channels 1 & 2 = zeros).
		"""
		if isinstance(P_new, torch.Tensor):
			P_new = P_new.detach().cpu().numpy()
		else:
			P_new = np.asarray(P_new)

		empty = (3, self.n_stations, 1, 3 * self.k_top)
		if P_new.size == 0:
			self.P = np.empty((0, 5))
			self.T_start, self.n_bins = 0.0, 1
			self.grids = torch.zeros(empty, device=self.device)
			return

		sta_ok = np.isfinite(P_new[:, 1])
		sta_col = np.where(sta_ok, P_new[:, 1], -1).astype(np.int64)
		mask = np.isfinite(P_new[:, 0]) & sta_ok & (sta_col >= 0) & (sta_col < self.n_stations)
		if use_phase_types is None: use_phase_types = self.use_phase_types

		if origin_bounds is not None:
			t_arr_min = float(origin_bounds[0])
			t_arr_max = float(origin_bounds[1]) + self.max_trv
			mask &= (P_new[:, 0] >= t_arr_min - self.t_pad) & (P_new[:, 0] <= t_arr_max + self.t_pad)

		P_f = P_new[mask].copy()
		if len(P_f) == 0:
			self.P = np.empty((0, 5))
			self.T_start, self.n_bins = 0.0, 1
			self.grids = torch.zeros(empty, device=self.device)
			return

		if not use_phase_types:
			P_f[:, 4] = -1.0

		self.P = P_f[np.argsort(P_f[:, 0])]
		raw_start = (t_arr_min if origin_bounds is not None else self.P[0, 0]) - self.t_pad
		raw_end = (t_arr_max if origin_bounds is not None else self.P[-1, 0]) + self.t_pad
		self.T_start = float(np.floor(raw_start / self.dt_raster) * self.dt_raster)
		self.n_bins = int(np.round((raw_end - self.T_start) / self.dt_raster)) + 1
		self._rasterize_grid()


	def _rasterize_grid(self):
		k = self.k_top
		n_bins = self.n_bins
		n_sta = self.n_stations
		num_extra = int(np.ceil(3.0 * self.scale_window * self.sig_t / self.dt_raster))
		vec = torch.arange(-num_extra, num_extra + 1, device=self.device)

		# times = torch.as_tensor(self.P[:, 0], device=self.device, dtype=torch.float32)
		# Subtract T_start in float64 BEFORE casting to float32
		times = torch.as_tensor(
			np.asarray(self.P[:, 0], dtype=np.float64) - self.T_start,
			device=self.device,
			dtype=torch.float64,
		)

		sta = torch.as_tensor(self.P[:, 1], device=self.device, dtype=torch.long)
		phases = torch.as_tensor(self.P[:, 4], device=self.device, dtype=torch.long)

		is_p = phases == 0
		is_s = phases == 1
		t_all = torch.cat([times, times[is_p], times[is_s]])
		s_all = torch.cat([sta, sta[is_p], sta[is_s]])
		tgt_all = torch.cat([
			torch.zeros(times.numel(), dtype=torch.long, device=self.device),
			torch.ones(int(is_p.sum().item()), dtype=torch.long, device=self.device),
			torch.full((int(is_s.sum().item()),), 2, dtype=torch.long, device=self.device),
		])

		dim_size = 3 * n_sta * n_bins
		if t_all.numel() == 0:
			self.grids = torch.zeros((3, n_sta, n_bins, 3 * k), device=self.device)
			return


		nearest = torch.round(t_all / self.dt_raster).long()
		idx = nearest.unsqueeze(1) + vec.unsqueeze(0)
		inb = (idx >= 0) & (idx < n_bins)
		icl = idx.clamp(0, n_bins - 1)
		grid_t = icl.to(torch.float64) * self.dt_raster
		signed = grid_t - t_all.unsqueeze(1)

		row_id = (tgt_all * n_sta + s_all) * n_bins
		write = (icl + row_id.unsqueeze(1)).reshape(-1)
		signed_f = signed.to(torch.float32).reshape(-1)
		abs_work = torch.where(inb.reshape(-1), signed_f.abs(), signed_f.new_tensor(1e30))
		valid_f = inb.reshape(-1)
		inf = abs_work.new_tensor(1e30)

		gauss_ch, sign_ch, val_ch = [], [], []
		sw = self.scale_window
		for rank in range(k):
			min_abs = torch.full((dim_size,), 1e30, device=self.device)
			min_abs.scatter_reduce_(0, write, abs_work, reduce="amin")
			won = valid_f & (abs_work <= min_abs[write] + 1e-6) & (min_abs[write] < 1e29)
			signed_acc = torch.zeros(dim_size, device=self.device)
			cnt = torch.zeros(dim_size, device=self.device)
			signed_acc.scatter_add_(0, write, torch.where(won, signed_f, signed_f.new_zeros(())))
			cnt.scatter_add_(0, write, won.float())
			signed_win = signed_acc / cnt.clamp(min=1.0)
			good = (cnt > 0) & (min_abs < 1e29)
			z = signed_win / (self.sig_t * (1.0 if rank == 0 else sw))
			gauss_ch.append(torch.exp(-0.5 * z * z) * good.float())
			sign_ch.append(torch.tanh(z) * good.float())
			val_ch.append(good.float())
			abs_work = torch.where(won, inf, abs_work)

		feat = torch.cat([torch.stack(gauss_ch, 1), torch.stack(sign_ch, 1), torch.stack(val_ch, 1)], dim=1)
		grids = feat.view(3, n_sta, n_bins, 3 * k)
		grids[:, :, 0, :] = 0
		grids[:, :, -1, :] = 0
		self.grids = grids

	def _nms_and_cap_seeds(self, seed_uid, seed_score, n_cycles, max_seed_nodes):
		"""
		4D spatiotemporal NMS over pre-baked src_csr_*. Keeps only 4D local maxima
		(capped to max_seed_nodes by score if needed). Stage 2 subsequently expands
		every surviving peak by 1 full 4D hop to support smooth 4D Gaussian targets.
		"""
		n_seeds = seed_uid.numel()
		uid_to_seed = torch.full((n_cycles * self.n_3d,), -1, dtype=torch.long, device=self.device)
		uid_to_seed[seed_uid] = torch.arange(n_seeds, device=self.device)

		seed_c = torch.div(seed_uid, self.n_3d, rounding_mode="floor")
		seed_i = seed_uid % self.n_3d
		q_pos, dst_i, e_ids = self._gather_csr_neighbors(seed_i, self.src_csr_indptr, self.src_csr_indices)

		if q_pos.numel() > 0:
			nc = seed_c[q_pos] + self.src_csr_dc[e_ids]
			inb = (nc >= 0) & (nc < n_cycles)
			q_in, dst_in, nc_in = q_pos[inb], dst_i[inb], nc[inb]
			nbr_seed = uid_to_seed[nc_in * self.n_3d + dst_in]
			valid = nbr_seed >= 0

			max_nbr_score = seed_score.clone()
			max_nbr_score.scatter_reduce_(
				0, q_in[valid], seed_score[nbr_seed[valid]], reduce="amax", include_self=True
			)
			is_peak = seed_score >= (max_nbr_score - 1e-6)
		else:
			is_peak = torch.ones(n_seeds, dtype=torch.bool, device=self.device)

		peak_idx = torch.where(is_peak)[0]
		n_peaks = peak_idx.numel()
		if n_peaks > max_seed_nodes:
			_, top_p = torch.topk(seed_score[peak_idx], k=max_seed_nodes, largest=True)
			chosen_idx = peak_idx[top_p]
		else:
			chosen_idx = peak_idx

		return torch.sort(seed_uid[chosen_idx]).values, n_peaks


	def _eval_pair_features(self, node_3d, t_orig_e, edge_s, trv_override=None):
		if trv_override is not None:
			trv_pair = trv_override  # [E, 2]
			vp_base = torch.isfinite(trv_pair[:, 0]) & (trv_pair[:, 0] >= 0.0)
			vs_base = torch.isfinite(trv_pair[:, 1]) & (trv_pair[:, 1] >= 0.0)
			if (
				self.pair_dist_valid is not None
				and node_3d is not None
				and node_3d.numel() > 0
				and int(node_3d.max()) < self.pair_dist_valid.shape[0]
			):
				dist_ok = self.pair_dist_valid[node_3d, edge_s]
				vp_base = vp_base & dist_ok
				vs_base = vs_base & dist_ok
			trv_safe = torch.where(torch.isfinite(trv_pair) & (trv_pair >= 0.0), trv_pair, 0.0)
		else:
			trv_safe = self.trv_3d[node_3d, edge_s, :]
			vp_base = self.trv_p_valid[node_3d, edge_s]
			vs_base = self.trv_s_valid[node_3d, edge_s]


		t_rel_start = t_orig_e.to(torch.float64) - self.T_start
		p_bin = torch.round((t_rel_start + trv_safe[:, 0].to(torch.float64)) / self.dt_raster).long()
		s_bin = torch.round((t_rel_start + trv_safe[:, 1].to(torch.float64)) / self.dt_raster).long()

		vp = (p_bin >= 0) & (p_bin < self.n_bins) & vp_base
		vs = (s_bin >= 0) & (s_bin < self.n_bins) & vs_base
		p_cl = p_bin.clamp(0, self.n_bins - 1)
		s_cl = s_bin.clamp(0, self.n_bins - 1)

		g0 = self.grids[0, edge_s, p_cl] * vp.unsqueeze(1)
		g1 = self.grids[0, edge_s, s_cl] * vs.unsqueeze(1)
		g2 = self.grids[1, edge_s, p_cl] * vp.unsqueeze(1)
		g3 = self.grids[2, edge_s, s_cl] * vs.unsqueeze(1)
		edge_val = torch.cat((g0, g1, g2, g3), dim=-1)
		k = self.k_top
		edge_mask = (edge_val[:, [0, 3 * k, 6 * k, 9 * k]].abs() > 0.01).float()
		return edge_val, edge_mask


	@torch.no_grad()
	def extract_subgraph(
		self,
		t0,
		min_t=0.0,
		max_t=None,
		min_src_score=None,
		min_pair_coh=0.30, # 0.15, 0.35
		sta_active_mask=None,
		max_seed_nodes=50_000,
		filter_isolated_pairs=True,
		prune_silent_prod_edges=True,
		debug=False,
	):
		if min_src_score is None:
			# Cap at 3.0 so a 4-pick event (even ~0.75σ off-grid, ~0.75/pick) always triggers
			min_src_score = min(0.25 * float(self.k_sta), 3.0)

		def _mem_str():
			if self.device.type == "cuda" and torch.cuda.is_available():
				alloc = torch.cuda.memory_allocated(self.device) / 1e9
				peak = torch.cuda.max_memory_allocated(self.device) / 1e9
				return f"VRAM={alloc:.2f}GB (peak={peak:.2f}GB)"
			try:
				import psutil
				return f"RAM={psutil.Process(os.getpid()).memory_info().rss / 1e9:.2f}GB"
			except ImportError:
				return ""

		t_start_all = time.perf_counter()
		t0_val = float(np.squeeze(t0))
		if max_t is None:
			max_t = float(min_t) + 15.0 * self.dt_cycle

		n_cycles = int(np.ceil((max_t - min_t) / self.dt_cycle))
		if n_cycles <= 0:
			return self._empty_output()

		if debug:
			print(
				f"[Debug] Init: n_cycles={n_cycles} (dt_cycle={self.dt_cycle:.2f}s, dt_raster={self.dt_raster:.3f}s, sig_t={self.sig_t:.2f}s, max_trv={self.max_trv:.1f}s), "
				f"n_3d={self.n_3d}, n_sta={self.n_stations}, grids={tuple(self.grids.shape)} ({self.grids.numel() * 4 / 1e9:.3f}GB), {_mem_str()}"
			)

		# c_times = t0_val + min_t + torch.arange(n_cycles, device=self.device, dtype=torch.float32) * self.dt_cycle
		t0_rel_f64 = t0_val - self.T_start
		c_times_rel = (
			float(min_t)
			+ torch.arange(n_cycles, device=self.device, dtype=torch.float64) * self.dt_cycle
		)

		sta_mask = (
			torch.as_tensor(sta_active_mask, device=self.device, dtype=torch.bool)
			if sta_active_mask is not None
			else None
		)

		# STAGE 1: Low-memory integer-bin screening over K-nearest stations
		t_s1 = time.perf_counter()
		coh_all = self.grids[0, :, :, 0]

		# self.max_stage1_elems # 15_000_000
		c_chunk = max(1, min(self.max_stage1_elems, 50_000_000) // max(self.n_3d * self.k_sta, 1))

		node_idx_exp = torch.arange(self.n_3d, device=self.device).unsqueeze(1)
		knn_p_valid = self.trv_p_valid[node_idx_exp, self.knn_sta].unsqueeze(0)
		knn_s_valid = self.trv_s_valid[node_idx_exp, self.knn_sta].unsqueeze(0)
		if sta_mask is not None:
			knn_sta_ok = sta_mask[self.knn_sta].unsqueeze(0)
			knn_p_valid = knn_p_valid & knn_sta_ok
			knn_s_valid = knn_s_valid & knn_sta_ok

		seed_uids, seed_scores = [], []

		for c0 in range(0, n_cycles, c_chunk):
			c1 = min(c0 + c_chunk, n_cycles)

			orig_bin = torch.round(
				(t0_rel_f64 + c_times_rel[c0:c1].unsqueeze(1) + self.t_offset.to(torch.float64).unsqueeze(0))
				/ self.dt_raster
			).long()

			p_bin = orig_bin.unsqueeze(2) + self.trv_p_bins.unsqueeze(0)
			vp = (p_bin >= 0) & (p_bin < self.n_bins) & knn_p_valid
			p_bin.clamp_(0, self.n_bins - 1)
			score = torch.where(vp, coh_all[self.knn_sta.unsqueeze(0), p_bin], 0.0)
			del p_bin, vp

			s_bin = orig_bin.unsqueeze(2) + self.trv_s_bins.unsqueeze(0)
			vs = (s_bin >= 0) & (s_bin < self.n_bins) & knn_s_valid
			s_bin.clamp_(0, self.n_bins - 1)
			gs = torch.where(vs, coh_all[self.knn_sta.unsqueeze(0), s_bin], 0.0)
			score = torch.maximum(score, gs).sum(dim=2)
			del s_bin, vs, gs

			hit_c, hit_i = torch.where(score >= min_src_score)
			if hit_c.numel() > 0:
				seed_uids.append((hit_c + c0) * self.n_3d + hit_i)
				seed_scores.append(score[hit_c, hit_i])
			del score

		if len(seed_uids) == 0:
			if debug:
				print(f"[Debug] Stage 1 ({(time.perf_counter()-t_s1)*1e3:.1f}ms): 0 seeds (min_src_score={min_src_score})")
			return self._empty_output()

		seed_uid = torch.cat(seed_uids)
		seed_score = torch.cat(seed_scores)

		if len(seed_uids) > 1:
			seed_uid, inv = torch.unique(seed_uid, return_inverse=True)
			dedup_score = torch.zeros(seed_uid.numel(), dtype=seed_score.dtype, device=self.device)
			dedup_score.scatter_reduce_(0, inv, seed_score, reduce="amax", include_self=False)
			seed_score = dedup_score

		if max_seed_nodes is not None and seed_uid.numel() > max_seed_nodes:
			n_before = seed_uid.numel()
			seed_uid, n_peaks = self._nms_and_cap_seeds(seed_uid, seed_score, n_cycles, max_seed_nodes)
			print(
				f"[Warning] Stage 1 seed overflow ({n_before} > max_seed_nodes={max_seed_nodes}): "
				f"ran 4D NMS ({n_peaks} local peaks) + top-k -> kept {seed_uid.numel()} seeds."
			)

		if debug:
			tot_4d = n_cycles * self.n_3d
			print(
				f"[Debug] Stage 1 ({(time.perf_counter()-t_s1)*1e3:.1f}ms): "
				f"seed_uid={seed_uid.numel()}/{tot_4d} ({100.0 * seed_uid.numel() / tot_4d:.2f}%), {_mem_str()}"
			)

		# STAGE 2: Single-CSR 1-hop spatiotemporal expansion & induced edges
		t_s2 = time.perf_counter()
		seed_c = torch.div(seed_uid, self.n_3d, rounding_mode="floor")
		seed_i = seed_uid % self.n_3d
		q_pos, dst_i, e_ids = self._gather_csr_neighbors(seed_i, self.src_csr_indptr, self.src_csr_indices)
		if q_pos.numel() > 0:
			nc = seed_c[q_pos] + self.src_csr_dc[e_ids]
			ok = (nc >= 0) & (nc < n_cycles)
			active_uid = torch.unique(torch.cat([seed_uid, nc[ok] * self.n_3d + dst_i[ok]]))
		else:
			active_uid = seed_uid

		n_act = active_uid.numel()
		act_c = torch.div(active_uid, self.n_3d, rounding_mode="floor")
		act_i = active_uid % self.n_3d
		# act_t = c_times[act_c] + self.t_offset[act_i]
		act_t_rel = c_times_rel[act_c] + self.t_offset[act_i].to(torch.float64)

		uid_to_act = torch.full((n_cycles * self.n_3d,), -1, dtype=torch.long, device=self.device)
		uid_to_act[active_uid] = torch.arange(n_act, device=self.device)
		a_pos, dst_i, e_ids = self._gather_csr_neighbors(act_i, self.src_csr_indptr, self.src_csr_indices)
		if a_pos.numel() > 0:
			nc = act_c[a_pos] + self.src_csr_dc[e_ids]
			inb = (nc >= 0) & (nc < n_cycles)
			a_pos_in, dst_i_in, e_ids_in, nc_in = a_pos[inb], dst_i[inb], e_ids[inb], nc[inb]
			dst_act = uid_to_act[nc_in * self.n_3d + dst_i_in]
			keep = dst_act >= 0
			src_edge_index = torch.stack([a_pos_in[keep], dst_act[keep]], dim=0)
			src_edge_attr = self.src_csr_attr[e_ids_in[keep]]
		else:
			src_edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
			src_edge_attr = torch.empty((0, self.src_csr_attr.shape[1]), dtype=torch.float32, device=self.device)

		if src_edge_index.shape[1] > 1:
			order_src = torch.argsort(src_edge_index[0] * n_act + src_edge_index[1])
			src_edge_index = src_edge_index[:, order_src]
			src_edge_attr = src_edge_attr[order_src]

		if debug:
			print(
				f"[Debug] Stage 2 ({(time.perf_counter()-t_s2)*1e3:.1f}ms): "
				f"n_act={n_act}, src_edges={src_edge_index.shape[1]}, {_mem_str()}"
			)

		# STAGE 3: All (active_src, sta) pairs with > min_pair_coh on P or S
		t_s3 = time.perf_counter()
		pair_u_list, pair_s_list = [], []
		act_chunk = max(1, int(4_000_000 // max(self.n_stations, 1)))
		for u0 in range(0, n_act, act_chunk):
			u1 = min(u0 + act_chunk, n_act)
			i_blk = act_i[u0:u1]

			t_blk = (t0_rel_f64 + act_t_rel[u0:u1]).unsqueeze(1)
			p_bin = torch.round((t_blk + self.trv_3d[i_blk, :, 0].to(torch.float64)) / self.dt_raster).long()
			s_bin = torch.round((t_blk + self.trv_3d[i_blk, :, 1].to(torch.float64)) / self.dt_raster).long()

			vp = (p_bin >= 0) & (p_bin < self.n_bins) & self.trv_p_valid[i_blk]
			vs = (s_bin >= 0) & (s_bin < self.n_bins) & self.trv_s_valid[i_blk]
			if sta_mask is not None:
				vp = vp & sta_mask.unsqueeze(0)
				vs = vs & sta_mask.unsqueeze(0)
			sta_grid = torch.arange(self.n_stations, device=self.device).unsqueeze(0).expand(u1 - u0, -1)
			gp = torch.where(vp, coh_all[sta_grid, p_bin.clamp(0, self.n_bins - 1)], 0.0)
			gs = torch.where(vs, coh_all[sta_grid, s_bin.clamp(0, self.n_bins - 1)], 0.0)
			uu, ss = torch.where(torch.maximum(gp, gs) > min_pair_coh)
			if uu.numel() > 0:
				pair_u_list.append(uu + u0)
				pair_s_list.append(ss)

		if len(pair_u_list) > 0:
			seed_pair_u = torch.cat(pair_u_list)
			seed_pair_s = torch.cat(pair_s_list)
		elif self.k_local_attach > 0:
			seed_pair_u = torch.empty((0,), dtype=torch.long, device=self.device)
			seed_pair_s = torch.empty((0,), dtype=torch.long, device=self.device)
		else:
			return self._empty_output()

		if debug:
			print(
				f"[Debug] Stage 3 ({(time.perf_counter()-t_s3)*1e3:.1f}ms): "
				f"seed_pairs={seed_pair_u.numel()}, {_mem_str()}"
			)

		# STAGE 3b: Spatial support filter on A_sta_sta (works for both directed and undirected station graphs)
		if filter_isolated_pairs and seed_pair_u.numel() > 0:
			raw_keys = seed_pair_u * self.n_stations + seed_pair_s
			raw_keys, sort_perm = torch.sort(raw_keys)
			seed_pair_u = seed_pair_u[sort_perm]
			seed_pair_s = seed_pair_s[sort_perm]
			del sort_perm

			q_iso, nbr_iso, _ = self._gather_csr_neighbors(
				seed_pair_s, self.sta_csr_indptr, self.sta_csr_indices
			)
			not_self_iso = nbr_iso != seed_pair_s[q_iso]
			q_iso, nbr_iso = q_iso[not_self_iso], nbr_iso[not_self_iso]
			del not_self_iso

			cand_iso = seed_pair_u[q_iso] * self.n_stations + nbr_iso
			del nbr_iso
			pos_iso = torch.searchsorted(raw_keys, cand_iso)
			hit_iso = (pos_iso < raw_keys.numel()) & (
				raw_keys[pos_iso.clamp(max=raw_keys.numel() - 1)] == cand_iso
			)
			del cand_iso, raw_keys

			has_active_nbr = torch.zeros(seed_pair_u.numel(), dtype=torch.bool, device=self.device)
			has_active_nbr[q_iso[hit_iso]] = True
			has_active_nbr[pos_iso[hit_iso]] = True
			del q_iso, pos_iso, hit_iso

			seed_pair_u = seed_pair_u[has_active_nbr]
			seed_pair_s = seed_pair_s[has_active_nbr]
			del has_active_nbr

			if debug:
				print(
					f"[Debug] Stage 3b (spatial support): kept {seed_pair_u.numel()} supported seed_pairs, {_mem_str()}"
				)

		# STAGE 4: Build active (u, s) product nodes & evaluate travel-time raster features
		t_s4 = time.perf_counter()
		keys = []
		if seed_pair_u.numel() > 0:
			# 4a. Direct spatially supported coherent pairs
			keys.append(seed_pair_u * self.n_stations + seed_pair_s)

			# 4b. Station-neighborhood expansion around supported pairs
			if self.silent_nbr_sta is not None:
				nbr_s = self.silent_nbr_sta[seed_pair_s]  # (N_pairs, k_silent_expand)
				valid_nbr = nbr_s >= 0
				exp_u = seed_pair_u.unsqueeze(1).expand_as(nbr_s)[valid_nbr]
				nbr_s = nbr_s[valid_nbr]
			elif self.k_silent_expand is None:
				q_exp, nbr_s, _ = self._gather_csr_neighbors(
					seed_pair_s, self.sta_csr_indptr, self.sta_csr_indices
				)
				exp_u = seed_pair_u[q_exp]
				del q_exp
			else:
				exp_u = None  # k_silent_expand <= 0 disables 4b

			if exp_u is not None:
				act_i_exp = act_i[exp_u]
				keep_exp = self.trv_p_valid[act_i_exp, nbr_s] | self.trv_s_valid[act_i_exp, nbr_s]
				if sta_mask is not None:
					keep_exp = keep_exp & sta_mask[nbr_s]
				keys.append(exp_u[keep_exp] * self.n_stations + nbr_s[keep_exp])
				del nbr_s, exp_u, act_i_exp, keep_exp

			# 4c. Attach k_local_attach nearest stations to sources with >= 1 supported pair
			if self.k_local_attach > 0:
				u_with_pairs = torch.unique(seed_pair_u)
				act_i_sub = act_i[u_with_pairs]
				loc_s = self.knn_sta[act_i_sub, : self.k_local_attach]
				loc_u = u_with_pairs.unsqueeze(1).expand_as(loc_s)
				keep_loc = (
					self.trv_p_valid[act_i_sub.unsqueeze(1), loc_s]
					| self.trv_s_valid[act_i_sub.unsqueeze(1), loc_s]
				)
				if sta_mask is not None:
					keep_loc = keep_loc & sta_mask[loc_s]
				keys.append(loc_u[keep_loc] * self.n_stations + loc_s[keep_loc])
				del u_with_pairs, act_i_sub, loc_s, loc_u, keep_loc

		if len(keys) == 0:
			return self._empty_output()

		uniq_key = torch.unique(torch.cat(keys))
		del keys, seed_pair_u, seed_pair_s

		edge_u = torch.div(uniq_key, self.n_stations, rounding_mode="floor")
		edge_s = uniq_key % self.n_stations

		active_sta, edge_s_local = torch.unique(edge_s, return_inverse=True)
		n_act_sta = active_sta.numel()
		sta_to_local = torch.full((self.n_stations,), -1, dtype=torch.long, device=self.device)
		sta_to_local[active_sta] = torch.arange(n_act_sta, device=self.device)
		q_sta, nbr_sta, _ = self._gather_csr_neighbors(active_sta, self.sta_csr_indptr, self.sta_csr_indices)
		if q_sta.numel() > 0:
			not_self = nbr_sta != active_sta[q_sta]
			q_sta, nbr_sta = q_sta[not_self], nbr_sta[not_self]
			dst_sta_loc = sta_to_local[nbr_sta]
			keep_se = dst_sta_loc >= 0
			sta_edge_index = torch.stack([q_sta[keep_se], dst_sta_loc[keep_se]], dim=0)
		else:
			sta_edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
		del sta_to_local, q_sta, nbr_sta

		n_prod = uniq_key.numel()
		feat_dim = 4 * 3 * self.k_top
		edge_val = torch.empty((n_prod, feat_dim), dtype=torch.float32, device=self.device)
		edge_mask = torch.empty((n_prod, 4), dtype=torch.float32, device=self.device)
		act_t_f64 = t0_val + act_t_rel

		eval_chunk = 500_000
		for p0 in range(0, n_prod, eval_chunk):
			p1 = min(p0 + eval_chunk, n_prod)
			edge_val[p0:p1], edge_mask[p0:p1] = self._eval_pair_features(
				act_i[edge_u[p0:p1]], act_t_f64[edge_u[p0:p1]], edge_s[p0:p1]
			)

		# STAGE 5: Induced product edges (shared with SpectralProductSampler.build_static_topology)
		prod_arange = torch.arange(n_prod, device=self.device, dtype=torch.int32)
		A_src_in_prod = torch.stack([prod_arange, edge_u.to(torch.int32)], dim=0)
		A_sta_in_prod = torch.stack([prod_arange, edge_s_local.to(torch.int32)], dim=0)
		del prod_arange

		prod_has_signal = edge_mask.any(dim=1) if prune_silent_prod_edges else None
		A_prod_sta_sta, A_prod_src_src, A_prod_src_src_edge_id = self._induce_product_edges(
			uniq_key=uniq_key,
			edge_u=edge_u,
			edge_s=edge_s,
			n_stations=self.n_stations,
			n_act=n_act,
			sta_csr_indptr=self.sta_csr_indptr,
			sta_csr_indices=self.sta_csr_indices,
			src_edge_index=src_edge_index,
			prod_has_signal=prod_has_signal,
		)
		del prod_has_signal, uniq_key

		# tlatent = (act_t[edge_u] - t0_val).unsqueeze(1) + self.trv_3d[act_i[edge_u], edge_s, :]
		# tlatent = act_t_rel[edge_u].to(torch.float32).unsqueeze(1) + self.trv_3d[act_i[edge_u], edge_s, :]

		src_i_e = act_i[edge_u]
		tlatent = act_t_rel[edge_u].to(torch.float32).unsqueeze(1) + self.trv_3d[src_i_e, edge_s, :]
		tlatent_valid = torch.stack(
			[self.trv_p_valid[src_i_e, edge_s], self.trv_s_valid[src_i_e, edge_s]],
			dim=1,
		)

		if debug:
			print(
				f"[Debug] Stage 4+5 ({(time.perf_counter()-t_s4)*1e3:.1f}ms): "
				f"n_prod={n_prod}, active_sta={n_act_sta}/{self.n_stations}, sta_edges={sta_edge_index.shape[1]}, "
				f"A_prod_sta_sta={A_prod_sta_sta.shape[1]}, A_prod_src_src={A_prod_src_src.shape[1]}, "
				f"total={(time.perf_counter()-t_start_all)*1e3:.1f}ms, {_mem_str()}"
			)

		return {
			"active_uid": active_uid,
			"active_node_3d": act_i.to(torch.int32),
			"active_parity": self.parity[act_i].to(torch.int8),
			# "active_time_rel": act_t - t0_val,
			"active_time_rel": act_t_rel.to(torch.float32),
			"A_src_src": src_edge_index.to(torch.int32),
			"src_edge_attr": src_edge_attr,
			"active_sta": active_sta.to(torch.int32),
			"A_sta_sta": sta_edge_index.to(torch.int32),
			"A_src_in_sta": torch.stack([edge_s_local, edge_u], dim=0).to(torch.int32),
			"sta_to_src_val": edge_val,
			"sta_to_src_mask": edge_mask,
			"A_src_in_prod": A_src_in_prod,
			"A_sta_in_prod": A_sta_in_prod,
			"A_prod_sta_sta": A_prod_sta_sta,
			"A_prod_src_src": A_prod_src_src,
			"A_prod_src_src_edge_id": A_prod_src_src_edge_id,
			"tlatent": tlatent,
			"tlatent_valid": tlatent_valid
		}

	def _empty_output(self):
		attr_dim = self.src_csr_attr.shape[1]
		return {
			"active_uid": torch.empty((0,), dtype=torch.long, device=self.device),
			"active_node_3d": torch.empty((0,), dtype=torch.int32, device=self.device),
			"active_parity": torch.empty((0,), dtype=torch.int8, device=self.device),
			"active_time_rel": torch.empty((0,), dtype=torch.float32, device=self.device),
			"A_src_src": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"src_edge_attr": torch.empty((0, attr_dim), dtype=torch.float32, device=self.device),
			"active_sta": torch.empty((0,), dtype=torch.int32, device=self.device),
			"A_sta_sta": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"A_src_in_sta": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"sta_to_src_val": torch.empty((0, 4 * 3 * self.k_top), dtype=torch.float32, device=self.device),
			"sta_to_src_mask": torch.empty((0, 4), dtype=torch.float32, device=self.device),
			"A_src_in_prod": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"A_sta_in_prod": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"A_prod_sta_sta": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"A_prod_src_src": torch.empty((2, 0), dtype=torch.int32, device=self.device),
			"A_prod_src_src_edge_id": torch.empty((0,), dtype=torch.int32, device=self.device),
			"tlatent": torch.empty((0, 2), dtype=torch.float32, device=self.device),
			"tlatent_valid": torch.empty((0, 2), dtype=torch.bool, device=self.device)
		}





# def compute_product_spectral_stats(L_space, L_time, k_probes=16, alpha=1e-3):
# 	"""Computes diag((L_space (+) L_time + alpha*I)^-1) via temporal eigendecomposition.
# 	Returns tau_B of shape (n_space * n_time,) in (space-major, cycle-minor) or
# 	(cycle-major, space-minor) order matching your node indexing.
# 	"""
# 	n_sp = L_space.shape[0]
# 	n_tm = L_time.shape[0]

# 	# Exact eigendecomposition of small 1D time Laplacian (n_tm x n_tm, e.g. 15x15)
# 	mu_tm, V_tm = np.linalg.eigh(L_time.toarray() if sp.issparse(L_time) else np.asarray(L_time, dtype=np.float64))
# 	mu_tm = np.maximum(mu_tm, 0.0)
# 	V_tm_sq = V_tm ** 2  # (n_tm, n_tm): [cycle_s, mode_t]

# 	# Hutchinson probes on spatial graph ONLY (n_sp << n_sp * n_tm)
# 	R = np.random.randn(n_sp, k_probes) / np.sqrt(k_probes)
# 	diag_modes = np.zeros((n_sp, n_tm), dtype=np.float64)

# 	I_sp = sp.eye(n_sp, format="csr", dtype=np.float64)
# 	for t in range(n_tm):
# 		shift = float(mu_tm[t] + alpha)
# 		L_shift = (L_space + shift * I_sp).tocsr()
# 		inv_diag = 1.0 / np.maximum(L_shift.diagonal(), 1e-12)
# 		M = spla.LinearOperator((n_sp, n_sp), matvec=lambda x, d=inv_diag: d * x, dtype=np.float64)

# 		Z = np.zeros((n_sp, k_probes), dtype=np.float64)
# 		for p in range(k_probes):
# 			Z[:, p], _ = spla.cg(L_shift, R[:, p], M=M, rtol=1e-3, maxiter=100)
# 		diag_modes[:, t] = np.maximum(np.sum(Z ** 2, axis=1), 1e-12)

# 	# Combine modes: tau_sp_tm[i, s] = sum_t diag_modes[i, t] * V_tm_sq[s, t]
# 	tau_sp_tm = diag_modes @ V_tm_sq.T  # (n_sp, n_tm)
# 	return np.maximum(tau_sp_tm, 1e-12)



if _HAS_NUMBA:
	@njit(cache=True)
	def _expand_stars_numba_kernel(
		anchor_ia,
		anchor_ib,
		spectral_mask,
		arm_flips,
		gumbel_buf,
		indptr_A,
		indices_A,
		star_w_A,
		indptr_B,
		indices_B,
		star_w_B,
		allowed_mask,
		retained_mask,
		avail_mask,
		committed_mask,
		use_A,
		use_B,
		tau_A_norm,
		tau_B_norm,
		n_retained,
		n_spec_nodes,
		soft_budget_cap,
		spec_cap,
		dynamic_max_degree,
		eps_ratio,
		base_a,
		base_b,
		floor_a,
		floor_b,
	):
		rand_ptr = 0
		rand_len = gumbel_buf.size
		n_steps = anchor_ia.size

		max_deg_A = 1
		for i in range(indptr_A.size - 1):
			d = indptr_A[i + 1] - indptr_A[i]
			if d > max_deg_A:
				max_deg_A = d
		max_deg_B = 1
		for i in range(indptr_B.size - 1):
			d = indptr_B[i + 1] - indptr_B[i]
			if d > max_deg_B:
				max_deg_B = d
		max_deg = max(max_deg_A, max_deg_B)

		cand_nbr = np.empty(max_deg, dtype=np.int64)
		cand_w = np.empty(max_deg, dtype=np.float64)
		cand_score = np.empty(max_deg, dtype=np.float64)

		for step_i in range(n_steps):
			idx_a = anchor_ia[step_i]
			idx_b = anchor_ib[step_i]

			if not allowed_mask[idx_a, idx_b]:
				continue
			if n_retained >= soft_budget_cap:
				continue
			is_spectral = spectral_mask[step_i] == 1
			if is_spectral and n_spec_nodes >= spec_cap:
				continue

			s0_a = indptr_A[idx_a]
			s1_a = indptr_A[idx_a + 1]
			s0_b = indptr_B[idx_b]
			s1_b = indptr_B[idx_b + 1]

			is_new = avail_mask[idx_a, idx_b]
			if is_new:
				has_existing = False
				has_unvisited = False
				for pos in range(s0_a, s1_a):
					nbr = indices_A[pos]
					if nbr == idx_a or not allowed_mask[nbr, idx_b]:
						continue
					if retained_mask[nbr, idx_b]:
						has_existing = True
						break
					if avail_mask[nbr, idx_b]:
						has_unvisited = True
				if not has_existing:
					for pos in range(s0_b, s1_b):
						nbr = indices_B[pos]
						if nbr == idx_b or not allowed_mask[idx_a, nbr]:
							continue
						if retained_mask[idx_a, nbr]:
							has_existing = True
							break
						if avail_mask[idx_a, nbr]:
							has_unvisited = True

				no_room_for_nbr = (
					(n_retained + 1 >= soft_budget_cap)
					or (is_spectral and n_spec_nodes + 1 >= spec_cap)
				)
				if (not has_existing) and ((not has_unvisited) or no_room_for_nbr):
					continue

				retained_mask[idx_a, idx_b] = True
				avail_mask[idx_a, idx_b] = False
				n_retained += 1
				if is_spectral:
					n_spec_nodes += 1
				use_A[idx_a] += 1
				use_B[idx_b] += 1

			committed_mask[idx_a, idx_b] = True

			cap_a = int(round(base_a * tau_A_norm[idx_a] / math.sqrt(1.0 + use_A[idx_a])))
			if cap_a < floor_a:
				cap_a = floor_a
			if cap_a > dynamic_max_degree:
				cap_a = dynamic_max_degree

			cap_b = int(round(base_b * tau_B_norm[idx_b] / math.sqrt(1.0 + use_B[idx_b])))
			if cap_b < floor_b:
				cap_b = floor_b
			if cap_b > dynamic_max_degree:
				cap_b = dynamic_max_degree

			for arm_order in range(2):
				if is_spectral and n_spec_nodes >= spec_cap:
					break
				if n_retained >= soft_budget_cap:
					break

				do_B = (arm_order == 0) if arm_flips[step_i] else (arm_order == 1)

				m = 0
				s = 0.0
				if do_B:
					cap = cap_b
					for pos in range(s0_b, s1_b):
						nbr = indices_B[pos]
						if nbr != idx_b and avail_mask[idx_a, nbr]:
							cand_nbr[m] = nbr
							w_val = star_w_B[pos]
							cand_w[m] = w_val
							s += w_val
							m += 1
				else:
					cap = cap_a
					for pos in range(s0_a, s1_a):
						nbr = indices_A[pos]
						if nbr != idx_a and avail_mask[nbr, idx_b]:
							cand_nbr[m] = nbr
							w_val = star_w_A[pos]
							cand_w[m] = w_val
							s += w_val
							m += 1

				if m == 0:
					continue

				eff_cap = cap if cap < m else m
				if eff_cap < m:
					u_floor = eps_ratio * (s / m) if s > 0.0 else 0.0
					for j in range(m):
						g_val = gumbel_buf[rand_ptr]
						rand_ptr += 1
						if rand_ptr >= rand_len:
							rand_ptr = 0
						if s > 0.0:
							cand_score[j] = math.log(cand_w[j] + u_floor) + g_val
						else:
							cand_score[j] = g_val

					for k_sel in range(eff_cap):
						best_j = k_sel
						best_sc = cand_score[k_sel]
						for j in range(k_sel + 1, m):
							if cand_score[j] > best_sc:
								best_sc = cand_score[j]
								best_j = j
						if best_j != k_sel:
							cand_score[best_j] = cand_score[k_sel]
							cand_score[k_sel] = best_sc
							tmp_n = cand_nbr[best_j]
							cand_nbr[best_j] = cand_nbr[k_sel]
							cand_nbr[k_sel] = tmp_n

				for k_sel in range(eff_cap):
					c_int = cand_nbr[k_sel]
					ia_new = idx_a if do_B else c_int
					ib_new = c_int if do_B else idx_b
					if not avail_mask[ia_new, ib_new]:
						continue
					retained_mask[ia_new, ib_new] = True
					avail_mask[ia_new, ib_new] = False
					n_retained += 1
					if do_B:
						use_B[c_int] += 1
					else:
						use_A[c_int] += 1
					if is_spectral:
						n_spec_nodes += 1
					if is_spectral and n_spec_nodes >= spec_cap:
						break
					if n_retained >= soft_budget_cap:
						break

		return n_retained, n_spec_nodes



class SpectralProductSampler:

	def __init__(
		self,
		G_A,
		G_B,
		pos_A,
		pos_B,
		sparse_threshold=2000,
		k_approx=48,
		max_src_sta_dist_km=None,
		dist_coords_A_km=None,
		dist_coords_B_km=None,
		valid_pair_mask_3d=None,
		n_cycles=None,
		edges_A=None,
		weights_A=None,
	):
		self.G_A = G_A
		self.G_B = G_B
		self.pos_A = pos_A
		self.pos_B = pos_B
		self.k_approx = k_approx

		self.nodes_A = list(self.G_A.nodes())
		self.nodes_B = list(self.G_B.nodes())
		self.node_to_idx_A = {node: i for i, node in enumerate(self.nodes_A)}
		self.node_to_idx_B = {node: i for i, node in enumerate(self.nodes_B)}
		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		self.aspect = max(n_a, n_b) / max(min(n_a, n_b), 1)

		self.mode_A = 'sparse' if len(G_A) > sparse_threshold else 'dense'
		self.mode_B = 'sparse' if len(G_B) > sparse_threshold else 'dense'
		self.use_time_graph_weights = False
		self.n_cycles = n_cycles


		if edges_A is not None and weights_A is not None:
			e_a = np.asarray(edges_A, dtype=np.int64)
			w_a = np.asarray(weights_A, dtype=np.float32)
			adj = sp.csr_matrix((w_a, (e_a[0], e_a[1])), shape=(n_a, n_a))
			adj.sum_duplicates()
			if not self.G_A.is_directed():
				adj = adj.maximum(adj.T)
			self.adj_A = adj.tocsr()
		else:
			self.adj_A = sp.csr_matrix(
				nx.to_scipy_sparse_array(self.G_A, format='csr', nodelist=self.nodes_A, dtype=np.float32)
			)
		self.adj_B = sp.csr_matrix(
			nx.to_scipy_sparse_array(self.G_B, format='csr', nodelist=self.nodes_B, dtype=np.float32)
		)

		self.adj_A.eliminate_zeros()
		self.adj_B.eliminate_zeros()
		self.adj_A.sort_indices()
		self.adj_B.sort_indices()

		tau_A, self.L_A_obj = self._compute_spectral_stats_from_adj(
			self.adj_A, self.mode_A, n_cycles=n_cycles
		)
		tau_B, self.L_B_obj = self._compute_spectral_stats_from_adj(
			self.adj_B, self.mode_B, n_cycles=None
		)
		self.tau_A = np.maximum(tau_A, 1e-12)
		self.tau_B = np.maximum(tau_B, 1e-12)

		nA, nB = len(self.tau_A), len(self.tau_B)
		# In __init__, replacing the 4 p_A / p_B lines:
		self.p_A = self._mix_leverage_prob(self.tau_A, alpha_unif=0.3, lo=0.25, hi=4.0)
		self.p_B = self._mix_leverage_prob(self.tau_B, alpha_unif=0.3, lo=0.25, hi=4.0)

		self.mean_tau_A = float(np.median(self.tau_A)) if nA > 0 else 1.0
		self.mean_tau_B = float(np.median(self.tau_B)) if nB > 0 else 1.0

		self.coords_A_km = np.asarray([self.pos_A[n][:3] for n in self.nodes_A], dtype=np.float64).reshape(n_a, 3)
		self.coords_B_km = np.asarray([self.pos_B[n][:3] for n in self.nodes_B], dtype=np.float64).reshape(n_b, 3)
		self.dist_coords_A_km = (
			np.asarray(dist_coords_A_km, dtype=np.float64).reshape(n_a, 3)
			if dist_coords_A_km is not None else self.coords_A_km
		)
		self.dist_coords_B_km = (
			np.asarray(dist_coords_B_km, dtype=np.float64).reshape(n_b, 3)
			if dist_coords_B_km is not None else self.coords_B_km
		)
		# self.max_dist_km = float(max_src_sta_dist_km) if max_src_sta_dist_km is not None else None
		# self.max_dist_sq = (self.max_dist_km ** 2) if self.max_dist_km is not None else None

		req_d = float(max_src_sta_dist_km) if max_src_sta_dist_km is not None else None
		if req_d is not None and (np.isnan(req_d) or req_d < 0.0):
			raise ValueError(f"max_src_sta_dist_km must be >= 0 or +inf, got {req_d}.")
		self.max_dist_km = None if (req_d is None or np.isposinf(req_d)) else req_d
		self.max_dist_sq = (self.max_dist_km ** 2) if self.max_dist_km is not None else None


		if valid_pair_mask_3d is not None:
			vm = np.asarray(valid_pair_mask_3d, dtype=bool)
			assert vm.ndim == 2 and vm.shape[0] > 0 and vm.shape[1] == n_b and (n_a % vm.shape[0] == 0), (
				f"valid_pair_mask_3d shape {vm.shape} incompatible with (n_a={n_a}, n_b={n_b})"
			)
			self.valid_pair_mask_3d = vm
			self.n_3d_mask = vm.shape[0]
		else:
			self.valid_pair_mask_3d = None
			self.n_3d_mask = 0

		# Precompute O(1) pair validity mask [n_a, n_b]
		self.allowed_mask = np.ones((n_a, n_b), dtype=bool)
		if self.valid_pair_mask_3d is not None:
			self.allowed_mask &= np.tile(self.valid_pair_mask_3d, (n_a // self.n_3d_mask, 1))
		if self.max_dist_sq is not None:
			chunk_a = max(1, 5_000_000 // max(n_b, 1))  # caps float64 diff buffer at ~120 MB
			for s0 in range(0, n_a, chunk_a):
				s1 = min(s0 + chunk_a, n_a)
				diff = self.dist_coords_A_km[s0:s1, None, :] - self.dist_coords_B_km[None, :, :]
				self.allowed_mask[s0:s1] &= (np.sum(diff * diff, axis=-1) <= self.max_dist_sq)


	def _pair_allowed_idx(self, idx_a, idx_b):
		return bool(self.allowed_mask[idx_a, idx_b])

	def _valid_b_mask_for_a(self, idx_a):
		return self.allowed_mask[idx_a]

	@staticmethod
	def _mix_leverage_prob(tau, alpha_unif=0.3, lo=0.25, hi=4.0):
		if tau.size == 0:
			return np.empty(0, dtype=np.float64)
		med = max(float(np.median(tau)), 1e-12)
		tau_eff = np.clip(tau, lo * med, hi * med)
		return (1.0 - alpha_unif) * (tau_eff / tau_eff.sum()) + alpha_unif / tau.size


	def _compute_spectral_stats_from_adj(self, adj, mode, n_cycles=None):
		n = adj.shape[0]
		if n == 0:
			return np.empty(0, dtype=np.float64), None

		adj64 = adj.astype(np.float64)
		# Local undirected copy ONLY for the SPD leverage-score solve;
		# leaves self.adj_A, self.adj_B, G_A, and G_B untouched.
		adj_sym = 0.5 * (adj64 + adj64.T)
		adj_sym.eliminate_zeros()
		adj_sym.sort_indices()
		deg = np.asarray(adj_sym.sum(axis=1)).ravel()
		L = sp.diags(deg, format="csr") - adj_sym

		def _check_spacetime_structure(adj_mat, n_cycles_in):
			"""Verify contiguous [c * n_3d + u] repeated layout in O(nnz) fast-reject + CSR block diff.
			Returns (is_repeated, is_strictly_kron, unique_pos_dc).
			"""
			coo = adj_mat.tocoo()
			if coo.nnz == 0:
				return False, False, np.empty(0, dtype=np.int64)

			n_3d_loc = adj_mat.shape[0] // n_cycles_in
			cr = coo.row // n_3d_loc
			cc = coo.col // n_3d_loc
			dc_arr = cc - cr
			upper = dc_arr >= 0
			cr_u = cr[upper]
			dc_u = dc_arr[upper]
			unique_d = np.unique(dc_u)

			scale = float(np.max(np.abs(adj_mat.data)))
			tol = 1e-8 * max(scale, 1.0)

			# Fast O(nnz) reject: block nonzero counts must match across cycles for each offset d
			for d in unique_d.tolist():
				n_blk = n_cycles_in - d
				if n_blk <= 1:
					continue
				cnt = np.bincount(cr_u[dc_u == d], minlength=n_blk)
				if not np.all(cnt == cnt[0]):
					return False, False, unique_d

			# Exact block equality against cycle 0 reference block
			for d in unique_d.tolist():
				n_blk = n_cycles_in - d
				if n_blk <= 1:
					continue
				ref = adj_mat[:n_3d_loc, d * n_3d_loc : (d + 1) * n_3d_loc]
				if ref.nnz == 0:
					continue
				for c in range(1, n_blk):
					r0 = c * n_3d_loc
					c0 = (c + d) * n_3d_loc
					diff = adj_mat[r0 : r0 + n_3d_loc, c0 : c0 + n_3d_loc] - ref
					if diff.nnz > 0 and float(np.max(np.abs(diff.data))) > tol:
						return False, False, unique_d

			# Strictly Kronecker-separable iff only |dc| == 1 cross-cycle edges exist and A_{0,1} = w_t * I
			has_higher_dc = bool(np.any(unique_d >= 2))
			if has_higher_dc or (1 not in unique_d):
				return True, False, unique_d

			A_1 = adj_mat[:n_3d_loc, n_3d_loc : 2 * n_3d_loc]
			diag_1 = A_1.diagonal()
			off_diag_nnz = A_1.nnz - int(np.count_nonzero(diag_1))
			is_strictly_kron = (
				off_diag_nnz == 0
				and diag_1.size == n_3d_loc
				and bool(np.all(diag_1 > 0.0))
				and bool(np.allclose(diag_1, diag_1[0], atol=tol, rtol=1e-6))
			)
			return True, is_strictly_kron, unique_d

		def _build_spatial_projection(adj_mat, n_3d_loc, u_d, strictly_kron):
			adj_sp = adj_mat[:n_3d_loc, :n_3d_loc].copy()
			if not strictly_kron:
				# Fold cross-cycle staggered edges (u != v) into the 3D quotient graph
				for d in u_d.tolist():
					if d >= 1:
						A_d = adj_mat[:n_3d_loc, d * n_3d_loc : (d + 1) * n_3d_loc]
						adj_sp = adj_sp + A_d + A_d.T
			diag_sp = adj_sp.diagonal()
			if np.any(diag_sp != 0.0):
				adj_sp = adj_sp - sp.diags(diag_sp, format="csr")
			adj_sp.eliminate_zeros()
			return adj_sp.tocsr()

		has_cycle_shape = n_cycles is not None and n_cycles > 1 and (n % n_cycles == 0)
		if has_cycle_shape:
			is_repeated, is_strictly_kron, unique_d = _check_spacetime_structure(adj_sym, n_cycles)
			if not is_repeated:
				warnings.warn(
					f"n_cycles={n_cycles} was passed, but adj is not time-repeated in "
					"[c * n_3d + u] order; falling back to full 4D spectral solve."
				)
		else:
			is_repeated, is_strictly_kron, unique_d = False, False, np.empty(0, dtype=np.int64)

		use_time_w = bool(getattr(self, "use_time_graph_weights", False))

		# if mode == "dense":
		# 	L_pinv = np.linalg.pinv(L.toarray())
		# 	if is_repeated and not use_time_w:
		# 		# Synchronize with sparse mode: exact flat spatial leverage scores tiled across cycles
		# 		n_3d = n // n_cycles
		# 		adj_sp = _build_spatial_projection(adj_sym, n_3d, unique_d, is_strictly_kron)
		# 		deg_sp = np.asarray(adj_sp.sum(axis=1)).ravel()
		# 		L_sp = sp.diags(deg_sp, format="csr") - adj_sp
		# 		tau_sp = np.maximum(np.diag(np.linalg.pinv(L_sp.toarray())), 1e-12)
		# 		tau = np.tile(tau_sp, n_cycles)
		# 	else:
		# 		# Arbitrary 4D graph or open-grid temporal weights -> exact full 4D pinv
		# 		tau = np.maximum(np.diag(L_pinv), 1e-12)
		# 	return tau, L_pinv

		if mode == "dense":
			if is_repeated and not use_time_w:
				# Avoid an unused full-4D SVD; solve only the compact 3D quotient Laplacian
				n_3d = n // n_cycles
				adj_sp = _build_spatial_projection(adj_sym, n_3d, unique_d, is_strictly_kron)
				deg_sp = np.asarray(adj_sp.sum(axis=1)).ravel()
				L_sp = sp.diags(deg_sp, format="csr") - adj_sp
				L_sp_pinv = np.linalg.pinv(L_sp.toarray())
				tau_sp = np.maximum(np.diag(L_sp_pinv), 1e-12)
				return np.tile(tau_sp, n_cycles), L_sp_pinv
			# Arbitrary 4D graph or open-grid temporal weights -> exact full 4D pinv
			L_pinv = np.linalg.pinv(L.toarray())
			return np.maximum(np.diag(L_pinv), 1e-12), L_pinv

		def _hutchinson_pinv_diag(L_mat, adj_mat, deg_vec, k_probes, seed=0):
			m = L_mat.shape[0]
			mean_deg = max(float(deg_vec.mean()), 0.0)
			alpha = max(1e-12, 1e-3 * mean_deg) if mean_deg > 0.0 else 1e-3

			# Project out the constant vector per connected component so disconnected
			# clusters don't blow up by 1/alpha
			n_comp, comp_labels = sp.csgraph.connected_components(adj_mat, directed=False)
			rng_sp = np.random.default_rng(seed)
			R = rng_sp.choice((-1.0, 1.0), size=(m, k_probes)).astype(np.float64)
			comp_sizes = np.bincount(comp_labels, minlength=n_comp)

			if n_comp == 1:
				R -= R.mean(axis=0, keepdims=True)
			else:
				for p_idx in range(k_probes):
					comp_sums = np.bincount(comp_labels, weights=R[:, p_idx], minlength=n_comp)
					comp_means = comp_sums / np.maximum(comp_sizes, 1)
					R[:, p_idx] -= comp_means[comp_labels]
			R /= np.sqrt(k_probes)

			L_s = (L_mat + alpha * sp.eye(m, format="csr")).tocsr()
			inv_diag = 1.0 / np.maximum(L_s.diagonal(), 1e-12)
			M = spla.LinearOperator((m, m), matvec=lambda x: inv_diag * x, dtype=np.float64)

			Z = np.zeros((m, k_probes), dtype=np.float64)
			for i in range(k_probes):
				Z[:, i], _ = spla.cg(L_s, R[:, i], M=M, rtol=1e-3, maxiter=80)

			if n_comp == 1:
				Z -= Z.mean(axis=0, keepdims=True)
			else:
				for p_idx in range(k_probes):
					comp_sums = np.bincount(comp_labels, weights=Z[:, p_idx], minlength=n_comp)
					comp_means = comp_sums / np.maximum(comp_sizes, 1)
					Z[:, p_idx] -= comp_means[comp_labels]

			# Unbiased Hutchinson estimate of diag(L^+); relative floor handles small-k noise
			raw_tau = np.sum(R * Z, axis=1)
			pos = raw_tau[raw_tau > 0.0]
			floor = 0.1 * float(np.median(pos)) if pos.size > 0 else 1e-12
			return np.maximum(raw_tau, floor), alpha

		k_probes = min(max(int(self.k_approx), 1), 48)

		if is_repeated:
			n_3d = n // n_cycles
			if use_time_w:
				if is_strictly_kron:
					adj_sp = _build_spatial_projection(adj_sym, n_3d, unique_d, True)
					deg_sp = np.asarray(adj_sp.sum(axis=1)).ravel()
					L_sp = sp.diags(deg_sp, format="csr") - adj_sp
					tau_sp, alpha_sp = _hutchinson_pinv_diag(L_sp, adj_sp, deg_sp, k_probes, seed=0)

					w_time = float(adj_sym[:n_3d, n_3d : 2 * n_3d].diagonal().mean())
					mean_lam_sp = max(float(deg_sp.mean()), 1e-12)
					w_time = max(w_time, 1e-6 * mean_lam_sp)

					L_t = np.zeros((n_cycles, n_cycles), dtype=np.float64)
					for c in range(n_cycles - 1):
						L_t[c, c] += w_time
						L_t[c + 1, c + 1] += w_time
						L_t[c, c + 1] -= w_time
						L_t[c + 1, c] -= w_time
					evals_t, evecs_t = np.linalg.eigh(L_t)
					evals_t = np.maximum(evals_t, 0.0)

					t_weights = (evecs_t ** 2) @ (1.0 / (evals_t + mean_lam_sp + alpha_sp))
					t_weights /= t_weights.mean()
					tau_4d = (t_weights[:, None] * tau_sp[None, :]).reshape(-1)
					return np.maximum(tau_4d, 1e-12), L
				warnings.warn(
					"use_time_graph_weights=True requires strictly separable "
					"(scalar w_t * I, |dc| == 1) temporal edges; falling back to full 4D Hutchinson."
				)
			else:
				adj_sp = _build_spatial_projection(adj_sym, n_3d, unique_d, is_strictly_kron)
				deg_sp = np.asarray(adj_sp.sum(axis=1)).ravel()
				L_sp = sp.diags(deg_sp, format="csr") - adj_sp
				tau_sp, _ = _hutchinson_pinv_diag(L_sp, adj_sp, deg_sp, k_probes, seed=0)
				tau_4d = np.tile(tau_sp, n_cycles)
				return np.maximum(tau_4d, 1e-12), L

		tau, _ = _hutchinson_pinv_diag(L, adj_sym, deg, k_probes, seed=0)
		return tau, L


	def _compute_normalized_density(self, coords, k_local, cache_key=None):
		k_key = (cache_key, int(k_local)) if cache_key is not None else None
		if k_key is not None:
			cache = getattr(self, "_density_cache", None)
			if cache is None:
				cache = {}
				self._density_cache = cache
			if k_key in cache:
				return cache[k_key]

		n = coords.shape[0]
		if n == 0:
			out = np.empty(0, dtype=np.float64)
		else:
			uniq_c, inv = np.unique(coords, axis=0, return_inverse=True)
			k_u = min(max(1, int(k_local)), uniq_c.shape[0])
			tree = cKDTree(uniq_c, leafsize=32)
			dists, _ = tree.query(uniq_c, k=k_u, workers=-1)
			if dists.ndim == 1:
				dists = dists[:, None]
			sigma = np.maximum(dists[:, -1] / 1.1774, 1e-12)
			med_sigma = float(np.median(sigma))
			if med_sigma > 0.0:
				dens_u = np.clip((med_sigma / sigma) ** 2, 1e-4, 1e4)
			else:
				dens_u = np.ones(uniq_c.shape[0], dtype=np.float64)
			out = dens_u[inv]

		if k_key is not None:
			cache[k_key] = out
		return out


	def _ensure_star_weights(self):
		if hasattr(self, "_star_w_A"):
			return
		for tag, adj, tau in [("A", self.adj_A, self.tau_A), ("B", self.adj_B, self.tau_B)]:
			n = adj.shape[0]
			w_out = np.zeros(adj.data.shape, dtype=np.float64)
			for i in range(n):
				s0, s1 = adj.indptr[i], adj.indptr[i + 1]
				if s1 > s0:
					nbrs = adj.indices[s0:s1]
					w = np.maximum(adj.data[s0:s1].astype(np.float64), 1e-6)
					w_out[s0:s1] = tau[nbrs] * (0.5 + 0.5 * w / (w.max() + 1e-12))
			setattr(self, f"_star_w_{tag}", w_out)



	def derive_adaptive_sampling_params(self, k_local=10):
		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		aspect_ratio = float(max(n_a, n_b)) / float(max(min(n_a, n_b), 1))
		# physical_ratio = float(np.clip(0.3 + 0.2 * np.log10(aspect_ratio), 0.3, 0.80))
		physical_ratio = float(np.clip(0.3 + 0.2 * np.log10(aspect_ratio), 0.70, 0.80))

		if n_a > 0:
			densities_A = self._compute_normalized_density(self.coords_A_km, k_local, cache_key="A")
			mean_d = float(np.mean(densities_A))
			cv_density = float(np.std(densities_A) / mean_d) if mean_d > 0.0 else 0.0
		else:
			cv_density = 0.0

		density_equalization_gamma = float(np.clip(0.3 + 0.3 * cv_density, 0.2, 0.8))

		offdiag_a = self.adj_A.nnz - int(np.count_nonzero(self.adj_A.diagonal())) if n_a > 0 else 0
		offdiag_b = self.adj_B.nnz - int(np.count_nonzero(self.adj_B.diagonal())) if n_b > 0 else 0
		avg_deg_A = float(offdiag_a) / max(n_a, 1) if n_a > 0 else 1.0
		avg_deg_B = float(offdiag_b) / max(n_b, 1) if n_b > 0 else 1.0
		avg_deg = (avg_deg_A + avg_deg_B) / 2.0

		k_base = max(1, int(np.round(np.clip(avg_deg / (1.0 + np.log10(aspect_ratio)), 1, 5))))
		degree_headroom = float(np.clip(2.0 - 0.25 * np.log10(aspect_ratio), 1.2, 2.0))

		return {
			"physical_ratio": physical_ratio,
			"density_equalization_gamma": density_equalization_gamma,
			"k_base": k_base,
			"degree_headroom": degree_headroom,
		}


	def select_anchors(
		self,
		n_anchor_target,
		use_cartesian_core=False,
		core_ratio=0.1,
		physical_ratio=None,
		k_local_scale=10,
		density_equalization_gamma=None,
	):
		ia, ib, spectral_mask = self._select_anchors_idx(
			n_anchor_target=n_anchor_target,
			use_cartesian_core=use_cartesian_core,
			core_ratio=core_ratio,
			physical_ratio=physical_ratio,
			k_local_scale=k_local_scale,
			density_equalization_gamma=density_equalization_gamma,
		)
		anchor_list = [(self.nodes_A[int(a)], self.nodes_B[int(b)]) for a, b in zip(ia, ib)]
		return anchor_list, spectral_mask


	def _select_anchors_idx(
		self,
		n_anchor_target,
		use_cartesian_core=False,
		core_ratio=0.1,
		physical_ratio=None,
		k_local_scale=10,
		density_equalization_gamma=None,
	):

		if physical_ratio is None or density_equalization_gamma is None:
			derived = self.derive_adaptive_sampling_params(k_local=k_local_scale)
			physical_ratio = physical_ratio if physical_ratio is not None else derived["physical_ratio"]
			density_equalization_gamma = (
				density_equalization_gamma if density_equalization_gamma is not None
				else derived["density_equalization_gamma"]
			)

		coords_A = self.coords_A_km
		coords_B = self.coords_B_km
		dist_A = self.dist_coords_A_km
		dist_B = self.dist_coords_B_km
		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		if n_a == 0 or n_b == 0: 
			return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8)

		dub = self.max_dist_km if self.max_dist_km is not None else np.inf
		rng = np.random.default_rng()

		phys_ia_parts = []
		phys_ib_parts = []

		# Step A: Cartesian Core
		n_core_target = int(n_anchor_target * core_ratio) if use_cartesian_core else 0
		if n_core_target > 0:
			ratio = n_a / max(1, n_b)
			k_a = min(n_a, max(1, int(np.sqrt(n_core_target * ratio))))
			k_b = min(n_b, max(1, int(n_core_target / max(1, k_a))))
			top_a = np.argsort(self.tau_A)[-k_a:]
			top_b = np.argsort(self.tau_B)[-k_b:]
			ga, gb = np.meshgrid(top_a, top_b, indexing="ij")
			ga, gb = ga.ravel(), gb.ravel()
			ok = self.allowed_mask[ga, gb]
			phys_ia_parts.append(ga[ok])
			phys_ib_parts.append(gb[ok])

		# Step B: Symmetrical Adaptive Physical Sampling
		n_physical_target = int(n_anchor_target * physical_ratio)
		min_spectral_frac = 0.2
		n_spectral_target = max(int(n_anchor_target * min_spectral_frac), n_anchor_target - n_physical_target)

		if n_physical_target > 0:

			# dist_tree_A = cKDTree(dist_A, leafsize=32)
			dist_tree_B = cKDTree(dist_B, leafsize=32)



			density_A = self._compute_normalized_density(coords_A, k_local_scale, cache_key="A")
			density_B = self._compute_normalized_density(coords_B, k_local_scale, cache_key="B")

			# target_ab = n_physical_target // 2
			# target_ba = n_physical_target - target_ab


			target_ab_total = n_physical_target // 2
			target_ba = n_physical_target - target_ab_total

			if target_ab_total > 0:
				seed_budget = target_ab_total // 2
				k_cand_b = min(n_b, max(8, k_local_scale, int(np.ceil(3.0 * target_ab_total / max(1, n_a)))), 2048)

				dists_B, indices_B = dist_tree_B.query(dist_A, k=k_cand_b, distance_upper_bound=dub, workers=-1)
				if dists_B.ndim == 1:
					dists_B, indices_B = dists_B[:, None], indices_B[:, None]

				valid_ab = indices_B < n_b
				safe_idx_B = np.where(valid_ab, indices_B, 0)
				if self.valid_pair_mask_3d is not None:
					valid_ab &= self.valid_pair_mask_3d[np.arange(n_a)[:, None] % self.n_3d_mask, safe_idx_B]
				finite_dists_B = np.where(valid_ab, dists_B, 0.0)

				# Seed nearest valid masked stations directly from the same query
				n_seeded = 0
				valid_ab_draw = valid_ab
				if seed_budget > 0:
					k_seed = 2 if (seed_budget >= 2 * n_a and n_b >= 2) else 1
					max_seed_a = min(n_a, max(1, seed_budget // k_seed))
					seed_rows_a = rng.choice(n_a, size=max_seed_a, replace=False) if n_a > max_seed_a else np.arange(n_a)

					v_seed = valid_ab[seed_rows_a]
					pick_seed = v_seed & (np.cumsum(v_seed, axis=1) <= k_seed)
					rel_r, rel_c = np.nonzero(pick_seed)
					if rel_r.size > 0:
						sa = seed_rows_a[rel_r].astype(np.int64)
						sb = indices_B[sa, rel_c].astype(np.int64)
						ok_s = self.allowed_mask[sa, sb]
						sa, sb, rel_c = sa[ok_s], sb[ok_s], rel_c[ok_s]
						if sa.size > 0:
							# seed_rows_a and per-row indices_B entries are distinct, so no np.unique needed
							n_seeded = int(sa.size)
							phys_ia_parts.append(sa)
							phys_ib_parts.append(sb)
							valid_ab_draw = valid_ab.copy()
							valid_ab_draw[sa, rel_c] = False

				target_ab = max(0, target_ab_total - n_seeded)
				if target_ab > 0:
					k_per_a = target_ab / max(1, n_a)
					k_base_a = int(np.floor(k_per_a))
					p_extra_a = k_per_a - k_base_a

					n_valid_row_a = valid_ab_draw.sum(axis=1, keepdims=True)
					has_valid_a = n_valid_row_a > 0

					# Compute local scale sig_ab over all valid neighbors (including seeded nearest stations)
					n_valid_scale = valid_ab.sum(axis=1)
					idx6_ab = min(6, k_cand_b) - 1
					d_sorted_ab = np.sort(np.where(valid_ab, dists_B, np.inf), axis=1)
					sig_ab = np.maximum(
						np.where(n_valid_scale > idx6_ab, d_sorted_ab[:, idx6_ab], finite_dists_B.max(axis=1)),
						1e-5,
					)[:, None]

					raw_w_ab = np.where(valid_ab_draw, np.exp(-finite_dists_B / sig_ab), 0.0)
					joint_d_ab = (density_A[:, None] * density_B[safe_idx_B]) ** density_equalization_gamma
					eq_w_ab = np.where(valid_ab_draw, np.nan_to_num(raw_w_ab / np.maximum(joint_d_ab, 1e-8), nan=0.0), 0.0)

					r_sums_a = eq_w_ab.sum(axis=1, keepdims=True)
					unif_valid_a = np.where(valid_ab_draw, 1.0 / np.maximum(n_valid_row_a, 1), 0.0)
					p_mat_a = np.where(
						r_sums_a > 0,
						eq_w_ab / np.where(r_sums_a > 0, r_sums_a, 1.0),
						unif_valid_a,
					)
					p_mat_a = np.where(valid_ab_draw, 0.9 * p_mat_a + 0.1 * unif_valid_a, 0.0)
					p_sum_a = p_mat_a.sum(axis=1, keepdims=True)
					p_mat_a = np.where(
						p_sum_a > 0,
						p_mat_a / np.where(p_sum_a > 0, p_sum_a, 1.0),
						1.0 / k_cand_b,
					)

					draws_a = np.clip(k_base_a + (rng.random(n_a) < p_extra_a).astype(int), 0, k_cand_b)
					draws_a = np.where(has_valid_a[:, 0], np.minimum(draws_a, n_valid_row_a[:, 0]), 0)
					if draws_a.sum() == 0 and np.any(has_valid_a):
						draws_a[rng.choice(np.where(has_valid_a[:, 0])[0])] = 1

					max_d_a = int(draws_a.max()) if draws_a.size else 0
					if max_d_a > 0:
						u_a = rng.uniform(1e-10, 1.0 - 1e-10, size=(n_a, k_cand_b))
						gumbel_a = np.where(
							valid_ab_draw & (p_mat_a > 0),
							np.log(np.maximum(p_mat_a, 1e-30)) - np.log(-np.log(u_a)),
							-np.inf,
						)
						top_cols_a = np.argpartition(-gumbel_a, max_d_a - 1, axis=1)[:, :max_d_a]
						top_vals_a = np.take_along_axis(gumbel_a, top_cols_a, axis=1)
						top_cols_a = np.take_along_axis(top_cols_a, np.argsort(-top_vals_a, axis=1), axis=1)

						_, rank_a = np.ogrid[:n_a, :max_d_a]
						mask_a = rank_a < draws_a[:, None]
						rows_a = np.repeat(np.arange(n_a)[:, None], max_d_a, axis=1)[mask_a]
						cols_b = indices_B[rows_a, top_cols_a[mask_a]]
						ok = cols_b < n_b
						rows_a, cols_b = rows_a[ok], cols_b[ok]
						ok2 = self.allowed_mask[rows_a, cols_b]
						rows_a, cols_b = rows_a[ok2], cols_b[ok2]
						if rows_a.size > target_ab:
							keep = rng.choice(rows_a.size, size=target_ab, replace=False)
							rows_a, cols_b = rows_a[keep], cols_b[keep]
						phys_ia_parts.append(rows_a)
						phys_ib_parts.append(cols_b)



			if target_ba > 0:
				k_per_b = target_ba / max(1, n_b)
				k_base_b = int(np.floor(k_per_b))
				p_extra_b = k_per_b - k_base_b

				# Check whether dist_A, coords_A, and valid_pair_mask_3d share an exact cycle-tiled layout
				is_tiled_A = (
					self.n_cycles is not None
					and self.n_cycles > 1
					and (n_a % self.n_cycles == 0)
				)
				if is_tiled_A:
					n_3d = n_a // self.n_cycles
					is_tiled_A = (
						(self.n_3d_mask == 0 or (n_3d % self.n_3d_mask == 0))
						and bool(np.all(dist_A.reshape(self.n_cycles, n_3d, 3) == dist_A[:n_3d][None]))
						and bool(np.all(coords_A.reshape(self.n_cycles, n_3d, 3) == coords_A[:n_3d][None]))
					)

				if is_tiled_A:
					q_A = dist_A[:n_3d]
					n_pool_a = n_3d
					n_cyc_a = int(self.n_cycles)
					q_tree_A = cKDTree(q_A, leafsize=32)
				else:
					n_pool_a = n_a
					n_cyc_a = 1
					q_tree_A = cKDTree(dist_A, leafsize=32)

				sta_cyc_phase = rng.integers(0, n_cyc_a, size=n_b, dtype=np.int64) if is_tiled_A else None
				k_cand_a = min(n_pool_a, max(20, int(np.ceil(3.0 * target_ba / max(1, n_b)))), 2048)
				dists_A, indices_A = q_tree_A.query(dist_B, k=k_cand_a, distance_upper_bound=dub, workers=-1)
				if dists_A.ndim == 1:
					dists_A, indices_A = dists_A[:, None], indices_A[:, None]

				valid_ba = indices_A < n_pool_a
				safe_idx_A = np.where(valid_ba, indices_A, 0)
				if self.valid_pair_mask_3d is not None:
					valid_ba &= self.valid_pair_mask_3d[safe_idx_A % self.n_3d_mask, np.arange(n_b)[:, None]]
				finite_dists_A = np.where(valid_ba, dists_A, 0.0)

				n_valid_row_b = valid_ba.sum(axis=1, keepdims=True)
				has_valid_b = n_valid_row_b > 0

				idx6_ba = min(6, k_cand_a) - 1
				d_sorted_ba = np.sort(np.where(valid_ba, dists_A, np.inf), axis=1)
				sig_ba = np.maximum(
					np.where(n_valid_row_b[:, 0] > idx6_ba, d_sorted_ba[:, idx6_ba], finite_dists_A.max(axis=1)),
					1e-5,
				)[:, None]

				raw_w_ba = np.where(valid_ba, np.exp(-finite_dists_A / sig_ba), 0.0)
				joint_d_ba = (density_B[:, None] * density_A[safe_idx_A]) ** density_equalization_gamma
				eq_w_ba = np.where(valid_ba, np.nan_to_num(raw_w_ba / np.maximum(joint_d_ba, 1e-8), nan=0.0), 0.0)

				r_sums_b = eq_w_ba.sum(axis=1, keepdims=True)
				unif_valid_b = np.where(valid_ba, 1.0 / np.maximum(n_valid_row_b, 1), 0.0)
				p_mat_b = np.where(r_sums_b > 0, eq_w_ba / np.where(r_sums_b > 0, r_sums_b, 1.0), unif_valid_b)
				p_mat_b = np.where(valid_ba, 0.9 * p_mat_b + 0.1 * unif_valid_b, 0.0)
				p_sum_b = p_mat_b.sum(axis=1, keepdims=True)
				p_mat_b = np.where(p_sum_b > 0, p_mat_b / np.where(p_sum_b > 0, p_sum_b, 1.0), 1.0 / k_cand_a)

				draws_b = np.clip(k_base_b + (rng.random(n_b) < p_extra_b).astype(int), 0, k_cand_a * n_cyc_a)
				draws_b = np.where(has_valid_b[:, 0], np.minimum(draws_b, n_valid_row_b[:, 0] * n_cyc_a), 0)
				if draws_b.sum() == 0 and np.any(has_valid_b):
					draws_b[rng.choice(np.where(has_valid_b[:, 0])[0])] = 1

				rem_b = draws_b.copy()
				ba_a_parts, ba_b_parts = [], []
				rnd = 0
				while np.any(rem_b > 0) and rnd < n_cyc_a:
					take_b = np.minimum(rem_b, n_valid_row_b[:, 0])
					max_take = int(take_b.max())
					if max_take <= 0:
						break
					u_b = rng.uniform(1e-10, 1.0 - 1e-10, size=(n_b, k_cand_a))
					gumbel_b = np.where(
						valid_ba & (p_mat_b > 0),
						np.log(np.maximum(p_mat_b, 1e-30)) - np.log(-np.log(u_b)),
						-np.inf,
					)
					top_cols_b = np.argpartition(-gumbel_b, max_take - 1, axis=1)[:, :max_take]
					top_vals_b = np.take_along_axis(gumbel_b, top_cols_b, axis=1)
					top_cols_b = np.take_along_axis(top_cols_b, np.argsort(-top_vals_b, axis=1), axis=1)

					_, rank_b = np.ogrid[:n_b, :max_take]
					mask_b = rank_b < take_b[:, None]
					rows_b = np.repeat(np.arange(n_b)[:, None], max_take, axis=1)[mask_b]
					cpos_b = top_cols_b[mask_b]
					cols_a = indices_A[rows_b, cpos_b].astype(np.int64)
					if is_tiled_A:
						cyc_b = (sta_cyc_phase[rows_b] + cpos_b.astype(np.int64) + rnd) % n_cyc_a
						cols_a = cyc_b * n_pool_a + cols_a

					ok = (cols_a < n_a) & self.allowed_mask[np.minimum(cols_a, n_a - 1), rows_b]
					ba_a_parts.append(cols_a[ok])
					ba_b_parts.append(rows_b[ok])
					rem_b = np.maximum(0, rem_b - take_b)
					rnd += 1

				if ba_a_parts:
					cols_a = np.concatenate(ba_a_parts)
					rows_b = np.concatenate(ba_b_parts)
					if cols_a.size > target_ba:
						keep = rng.choice(cols_a.size, size=target_ba, replace=False)
						cols_a, rows_b = cols_a[keep], rows_b[keep]
					phys_ia_parts.append(cols_a)
					phys_ib_parts.append(rows_b)



		if phys_ia_parts:
			phys_keys = np.unique(
				np.concatenate(phys_ia_parts).astype(np.int64) * n_b
				+ np.concatenate(phys_ib_parts).astype(np.int64)
			)
		else:
			phys_keys = np.empty(0, dtype=np.int64)

		# Step C: Adaptive spectral leverage sampling (rejection -> chunked 2-stage marginal fallback)
		if n_a == 0 or n_b == 0 or n_spectral_target <= 0:
			spec_keys = np.empty(0, dtype=np.int64)
		else:
			seen = set(phys_keys.tolist()) if phys_keys.size > 0 else set()
			spec_list = []
			need = n_spectral_target

			# Tier 1: fast rejection rounds (1 round for typical 20–80% allowed)
			pool_sz = max(need * 4, 64)
			for _ in range(3):
				cand_a = rng.choice(n_a, size=pool_sz, replace=True, p=self.p_A)
				cand_b = rng.choice(n_b, size=pool_sz, replace=True, p=self.p_B)
				ok = self.allowed_mask[cand_a, cand_b]
				acc_rate = float(ok.mean())
				raw_k = cand_a[ok].astype(np.int64) * n_b + cand_b[ok].astype(np.int64)
				if raw_k.size > 0:
					_, first_idx = np.unique(raw_k, return_index=True)
					for k_val in raw_k[np.sort(first_idx)].tolist():
						if k_val not in seen:
							seen.add(k_val)
							spec_list.append(k_val)
							if len(spec_list) >= n_spectral_target:
								break
				need = n_spectral_target - len(spec_list)
				if need <= 0 or acc_rate < 0.02:
					break
				pool_sz = int(min(max(200_000, n_spectral_target * 16), max(64, np.ceil(2.0 * need / acc_rate))))

			# Tier 2: exact chunked 2-stage masked marginal fallback for ultra-sparse masks
			if need > 0:
				row_mass = np.empty(n_a, dtype=np.float64)
				chunk_a = max(1, 2_000_000 // max(n_b, 1))  # caps temp float64 buffer at ~16 MB
				for s0 in range(0, n_a, chunk_a):
					s1 = min(s0 + chunk_a, n_a)
					row_mass[s0:s1] = self.allowed_mask[s0:s1].astype(np.float64) @ self.p_B
				p_a_eff = self.p_A * row_mass
				total_mass = float(p_a_eff.sum())
				if total_mass > 0.0:
					p_a_eff /= total_mass
					for _ in range(4):
						if need <= 0:
							break
						chosen_a = rng.choice(n_a, size=max(need * 2, 64), replace=True, p=p_a_eff)
						uniq_a, cnt_a = np.unique(chosen_a, return_counts=True)
						added_round = 0
						for idx_u in rng.permutation(uniq_a.size):
							a_i, c_i = int(uniq_a[idx_u]), int(cnt_a[idx_u])
							b_valid = np.flatnonzero(self.allowed_mask[a_i])
							if b_valid.size == 0:
								continue
							pb = self.p_B[b_valid]
							pb = pb / pb.sum()
							# replace=False avoids wasted within-row repeats on small valid rows
							b_draws = rng.choice(b_valid, size=min(c_i, b_valid.size), replace=False, p=pb)
							for b_j in b_draws:
								k_val = a_i * n_b + int(b_j)
								if k_val not in seen:
									seen.add(k_val)
									spec_list.append(k_val)
									added_round += 1
									if len(spec_list) >= n_spectral_target:
										break
							if len(spec_list) >= n_spectral_target:
								break
						need = n_spectral_target - len(spec_list)
						if added_round == 0:
							break

			spec_keys = np.asarray(spec_list, dtype=np.int64)


		all_keys = np.concatenate([phys_keys, spec_keys])
		is_spec = np.concatenate([
			np.zeros(phys_keys.size, dtype=np.int8),
			np.ones(spec_keys.size, dtype=np.int8),
		])
		perm = rng.permutation(all_keys.size)
		all_keys = all_keys[perm]
		is_spec = is_spec[perm]
		return all_keys // n_b, all_keys % n_b, is_spec



	def expand_partial_stars(
		self,
		anchors,
		spectral_mask,
		target_node_count,
		k_base=None,
		epsilon=0.2,
		degree_headroom=None,
		budget_tolerance=0.05,
		existing_nodes=None,
		committed_anchors=None,
		n_spec_nodes=None,
		return_indices=False,
	):
		self._ensure_star_weights()
		if k_base is None or degree_headroom is None:
			derived = self.derive_adaptive_sampling_params()
			k_base = k_base if k_base is not None else derived["k_base"]
			degree_headroom = degree_headroom if degree_headroom is not None else derived["degree_headroom"]

		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		retained_mask = np.zeros((n_a, n_b), dtype=bool)
		use_A = np.zeros(n_a, dtype=np.int32)
		use_B = np.zeros(n_b, dtype=np.int32)

		if existing_nodes is not None:
			if isinstance(existing_nodes, tuple) and len(existing_nodes) == 2:
				ex_a, ex_b = existing_nodes
				if ex_a.size > 0:
					retained_mask[ex_a, ex_b] = True
					np.add.at(use_A, ex_a, 1)
					np.add.at(use_B, ex_b, 1)
			else:
				for a, b in existing_nodes:
					ia, ib = self.node_to_idx_A[a], self.node_to_idx_B[b]
					if not retained_mask[ia, ib]:
						retained_mask[ia, ib] = True
						use_A[ia] += 1
						use_B[ib] += 1
		n_retained = int(retained_mask.sum())

		if committed_anchors is None:
			committed_anchors = set()

		n_anchors = max(1, len(anchors))
		soft_budget_cap = int(target_node_count * (1.0 + budget_tolerance))
		avg_budget_per_anchor = max(2.0, (target_node_count - n_retained) / n_anchors)
		dynamic_max_degree = max(2, int(np.floor(degree_headroom * avg_budget_per_anchor)))

		indptr_A, indices_A, star_w_A = self.adj_A.indptr, self.adj_A.indices, self._star_w_A
		indptr_B, indices_B, star_w_B = self.adj_B.indptr, self.adj_B.indices, self._star_w_B
		allowed = self.allowed_mask
		spec_cap = int(soft_budget_cap * 0.25)

		rng = np.random.default_rng()
		p = rng.permutation(len(anchors))
		shuffled_anchors = [anchors[i] for i in p]
		spectral_mask = spectral_mask[p]
		order = np.argsort(-spectral_mask, kind="stable")
		shuffled_anchors = [shuffled_anchors[i] for i in order]
		spectral_mask = spectral_mask[order]

		# Pre-draw uniform random buffer for fast Gumbel-Top-k without 600k Python RNG calls
		rand_buf = rng.uniform(1e-12, 1.0 - 1e-12, size=max(65536, n_anchors * 48))
		rand_ptr = 0
		rand_len = rand_buf.size
		arm_flips = rng.random(len(shuffled_anchors)) < 0.5

		n_spec_nodes = 0 if n_spec_nodes is None else int(n_spec_nodes)
		for step_i, ((a, b), mask) in enumerate(zip(shuffled_anchors, spectral_mask)):
			idx_a = self.node_to_idx_A[a]
			idx_b = self.node_to_idx_B[b]

			if not allowed[idx_a, idx_b]:
				continue

			over = n_retained >= soft_budget_cap
			if over:
				continue
			is_spectral = mask == 1
			if is_spectral and n_spec_nodes >= spec_cap:
				continue

			s0_a, s1_a = indptr_A[idx_a], indptr_A[idx_a + 1]
			neigh_A = indices_A[s0_a:s1_a]
			allowed_A = allowed[neigh_A, idx_b] & (neigh_A != idx_a)
			existing_A = allowed_A & retained_mask[neigh_A, idx_b]
			valid_A = allowed_A & (~retained_mask[neigh_A, idx_b])

			s0_b, s1_b = indptr_B[idx_b], indptr_B[idx_b + 1]
			neigh_B = indices_B[s0_b:s1_b]
			allowed_B = allowed[idx_a, neigh_B] & (neigh_B != idx_b)
			existing_B = allowed_B & retained_mask[idx_a, neigh_B]
			valid_B = allowed_B & (~retained_mask[idx_a, neigh_B])

			has_existing_nbr = bool(existing_A.any() or existing_B.any())
			has_unvisited_nbr = bool(valid_A.any() or valid_B.any())

			is_new = not retained_mask[idx_a, idx_b]
			no_room_for_nbr = (
				(n_retained + 1 >= soft_budget_cap)
				or (is_spectral and n_spec_nodes + 1 >= spec_cap)
			)
			# Applies to both physical and spectral anchors (skip only if a directed graph has incoming-only neighbors)
			if is_new and (not has_existing_nbr) and ((not has_unvisited_nbr) or no_room_for_nbr):
				continue

			if is_new:
				retained_mask[idx_a, idx_b] = True
				n_retained += 1
				if is_spectral:
					n_spec_nodes += 1
				use_A[idx_a] += 1
				use_B[idx_b] += 1
			committed_anchors.add((a, b))

			mult_a = min(2.0, max(0.5, float(self.tau_A[idx_a]) / self.mean_tau_A))
			mult_b = min(2.0, max(0.5, float(self.tau_B[idx_b]) / self.mean_tau_B))
			
			n_a, n_b = len(self.nodes_A), len(self.nodes_B)
			skew = float(np.clip(np.log10(max(n_a, 1) / max(n_b, 1)) / 2.0, -1.0, 1.0))
			base_a = 5.0 - 3.0 * skew
			base_b = 5.0 + 3.0 * skew
			floor_a = 2 if skew >= 0.0 else int(round(2.0 - 2.0 * skew))
			floor_b = 2 if skew <= 0.0 else int(round(2.0 + 2.0 * skew))

			cap_a = min(dynamic_max_degree, max(floor_a, int(round(base_a * mult_a / np.sqrt(1.0 + use_A[idx_a])))))
			cap_b = min(dynamic_max_degree, max(floor_b, int(round(base_b * mult_b / np.sqrt(1.0 + use_B[idx_b])))))


			arms = (
				(("B", neigh_B, valid_B, star_w_B[s0_b:s1_b], cap_b), ("A", neigh_A, valid_A, star_w_A[s0_a:s1_a], cap_a))
				if arm_flips[step_i]
				else (("A", neigh_A, valid_A, star_w_A[s0_a:s1_a], cap_a), ("B", neigh_B, valid_B, star_w_B[s0_b:s1_b], cap_b))
			)

			for factor, neigh, vmask, sw_slice, cap in arms:
				if is_spectral and n_spec_nodes >= spec_cap:
					break
				if n_retained >= soft_budget_cap:
					break
				unvisited = neigh[vmask]
				m = unvisited.size
				if m == 0:
					continue

				eff_cap = min(cap, m)
				if eff_cap == m:
					chosen = unvisited
				else:
					raw = sw_slice[vmask]
					s = float(raw.sum())
					p_unif = epsilon / m
					probs = ((1.0 - epsilon) / s) * raw + p_unif if s > 0.0 else np.full(m, 1.0 / m)

					if rand_ptr + m > rand_len:
						rand_buf = rng.uniform(1e-12, 1.0 - 1e-12, size=max(65536, m * 4))
						rand_ptr = 0
						rand_len = rand_buf.size
					u_slice = rand_buf[rand_ptr : rand_ptr + m]
					rand_ptr += m

					gumbel_scores = np.log(probs) - np.log(-np.log(u_slice))
					top_k_pos = np.argpartition(-gumbel_scores, eff_cap - 1)[:eff_cap]
					chosen = unvisited[top_k_pos]

				for c_idx in chosen:
					c_int = int(c_idx)
					ia_new, ib_new = (c_int, idx_b) if factor == "A" else (idx_a, c_int)
					if retained_mask[ia_new, ib_new]:
						continue
					retained_mask[ia_new, ib_new] = True
					n_retained += 1
					if factor == "A":
						use_A[c_int] += 1
					else:
						use_B[c_int] += 1
					if is_spectral:
						n_spec_nodes += 1
					if is_spectral and n_spec_nodes >= spec_cap:
						break
					if n_retained >= soft_budget_cap:
						break

		ia_out, ib_out = np.nonzero(retained_mask)
		if return_indices:
			return (ia_out, ib_out), n_spec_nodes
		retained_nodes = {(self.nodes_A[int(ia)], self.nodes_B[int(ib)]) for ia, ib in zip(ia_out, ib_out)}
		return retained_nodes, n_spec_nodes



	def estimate_anchor_target(self, target_node_count, k_base=None, spatial_coherence_eta=0.7):
		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		n_sta = min(n_a, n_b)


		total_space = float(int(self.allowed_mask.sum()))
		aspect = max(n_a, n_b) / max(n_sta, 1)
		offdiag_a = self.adj_A.nnz - int(np.count_nonzero(self.adj_A.diagonal())) if n_a > 0 else 0
		offdiag_b = self.adj_B.nnz - int(np.count_nonzero(self.adj_B.diagonal())) if n_b > 0 else 0
		avg_deg_a = float(offdiag_a) / max(n_a, 1)
		avg_deg_b = float(offdiag_b) / max(n_b, 1)
		# star_size = 1.0 + min(2.0, avg_deg_a) + min(8.0, avg_deg_b)

		skew = float(np.clip(np.log10(max(n_a, 1) / max(n_b, 1)) / 2.0, -1.0, 1.0))
		base_a = 5.0 - 3.0 * skew
		base_b = 5.0 + 3.0 * skew
		star_size = 1.0 + min(base_a, avg_deg_a) + min(base_b, avg_deg_b)

		target_ratio = min(0.999, target_node_count / max(total_space, 1.0))
		effective_draws = -np.log(1.0 - target_ratio) * total_space

		eta = float(np.clip(
			spatial_coherence_eta * (1.0 + 0.15 * np.log10(max(aspect, 1.0))),
			0.3, 1.5,
		))

		raw = 1.75 * effective_draws / (star_size * eta)
		lo = max(10, 4 * n_sta)
		hi = min(total_space, target_node_count)

		return int(np.clip(np.ceil(raw), lo, hi))
	
	

	def build_networkx_subgraph(self, retained_nodes):
		G_sub = nx.Graph()
		G_sub.add_nodes_from(retained_nodes)

		b_to_a = defaultdict(set)
		a_to_b = defaultdict(set)
		for a, b in retained_nodes:
			ia, ib = self.node_to_idx_A[a], self.node_to_idx_B[b]
			b_to_a[ib].add(ia)
			a_to_b[ia].add(ib)

		undir_A = not self.G_A.is_directed()
		undir_B = not self.G_B.is_directed()

		# Factor A induced edges
		indptr_A, indices_A, data_A = self.adj_A.indptr, self.adj_A.indices, self.adj_A.data
		for ib, ia_set in b_to_a.items():
			if len(ia_set) < 2:
				continue
			b = self.nodes_B[ib]
			for iu in ia_set:
				u = self.nodes_A[iu]
				s0, s1 = indptr_A[iu], indptr_A[iu + 1]
				for pos in range(s0, s1):
					iv = int(indices_A[pos])
					if iv != iu and iv in ia_set and (not undir_A or iv > iu):
						G_sub.add_edge((u, b), (self.nodes_A[iv], b), weight=float(data_A[pos]))

		# Factor B induced edges
		indptr_B, indices_B, data_B = self.adj_B.indptr, self.adj_B.indices, self.adj_B.data
		for ia, ib_set in a_to_b.items():
			if len(ib_set) < 2:
				continue
			a = self.nodes_A[ia]
			for iu in ib_set:
				u = self.nodes_B[iu]
				s0, s1 = indptr_B[iu], indptr_B[iu + 1]
				for pos in range(s0, s1):
					iv = int(indices_B[pos])
					if iv != iu and iv in ib_set and (not undir_B or iv > iu):
						G_sub.add_edge((a, u), (a, self.nodes_B[iv]), weight=float(data_B[pos]))

		return G_sub


	def subgraph_diagnostics(self, retained_nodes, G_sub=None):
		if G_sub is None:
			G_sub = self.build_networkx_subgraph(retained_nodes)
		degrees = np.array([d for _, d in G_sub.degree()], dtype=np.int64)
		n = len(retained_nodes)
		n_deg = degrees.size
		isolates = int((degrees == 0).sum()) if n_deg else 0
		mean_deg = float(degrees.mean()) if n_deg else 0.0
		max_deg = int(degrees.max()) if n_deg else 0
		deg_cv = float(degrees.std() / mean_deg) if (n_deg and mean_deg > 0.0) else 0.0

		used_A = len({a for a, _ in retained_nodes})
		used_B = len({b for _, b in retained_nodes})
		diag = {
			"n_nodes": n,
			"n_edges": G_sub.number_of_edges(),
			"frac_isolates": isolates / max(1, n_deg),
			"mean_deg": mean_deg,
			"max_deg": max_deg,
			"coverage_A": used_A / len(self.nodes_A) if self.nodes_A else 0.0,
			"coverage_B": used_B / len(self.nodes_B) if self.nodes_B else 0.0,
			"deg_cv": deg_cv,
		}
		print(diag)

		return diag

	def sample_dense_product(self, target, params, k_local=8):
		"""Local KD rings + τ-weighted fill. No factor-graph stars."""
		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		target = int(min(target, int(self.allowed_mask.sum())))
		retained = set()
		if n_a == 0 or n_b == 0 or target <= 0:
			return retained

		dub = self.max_dist_km if self.max_dist_km is not None else np.inf
		dist_tree_B = cKDTree(self.dist_coords_B_km)

		k_ab = min(max(1, k_local), n_b)
		k_ba = min(max(1, k_local), n_a)

		# each A -> k nearest B within max_dist_km & valid_pair_mask_3d
		_, idx_B = dist_tree_B.query(self.dist_coords_A_km, k=k_ab, distance_upper_bound=dub)
		if idx_B.ndim == 1:
			idx_B = idx_B[:, None]

		for i in range(n_a):
			a = self.nodes_A[i]
			for j in idx_B[i]:
				j_int = int(j)
				if j_int >= n_b or not self._pair_allowed_idx(i, j_int):
					continue
				retained.add((a, self.nodes_B[j_int]))
				if len(retained) >= target:
					return retained

		# Check exact cycle-tiled layout so B -> A spans distinct 3D locations
		is_tiled_A = (
			self.n_cycles is not None
			and self.n_cycles > 1
			and (n_a % self.n_cycles == 0)
		)
		if is_tiled_A:
			n_3d = n_a // self.n_cycles
			is_tiled_A = (
				(self.n_3d_mask == 0 or (n_3d % self.n_3d_mask == 0))
				and bool(np.all(
					self.dist_coords_A_km.reshape(self.n_cycles, n_3d, 3)
					== self.dist_coords_A_km[:n_3d][None]
				))
			)

		if is_tiled_A:
			n_pool_a = n_3d
			n_cyc_a = int(self.n_cycles)
			q_tree_A = cKDTree(self.dist_coords_A_km[:n_3d])
		else:
			n_pool_a = n_a
			n_cyc_a = 1
			q_tree_A = cKDTree(self.dist_coords_A_km)

		k_ba_u = min(k_ba, n_pool_a)
		_, idx_A = q_tree_A.query(self.dist_coords_B_km, k=k_ba_u, distance_upper_bound=dub)
		if idx_A.ndim == 1:
			idx_A = idx_A[:, None]

		rng = np.random.default_rng()
		sta_cyc_phase = rng.integers(0, n_cyc_a, size=n_b, dtype=np.int64) if is_tiled_A else None

		# each B -> k nearest distinct 3D A (shifting cycles across rounds only if k_ba > n_pool_a)
		for j in range(n_b):
			b = self.nodes_B[j]
			added_j = 0
			for rnd in range(n_cyc_a):
				if added_j >= k_ba:
					break
				for col_pos, i_u in enumerate(idx_A[j]):
					i_u_int = int(i_u)
					if i_u_int >= n_pool_a:
						continue
					if is_tiled_A:
						cyc = int((sta_cyc_phase[j] + col_pos + rnd) % n_cyc_a)
						i_int = cyc * n_pool_a + i_u_int
					else:
						i_int = i_u_int
					if not self._pair_allowed_idx(i_int, j):
						continue
					retained.add((self.nodes_A[i_int], b))
					added_j += 1
					if len(retained) >= target:
						return retained
					if added_j >= k_ba:
						break

		return self.fill_product_pairs(retained, target, params)


	def fill_product_pairs(
		self, retained, target, params, star_k=2,
		committed_anchors=None, k_near=32, p_local=0.7,
	):
		if committed_anchors is None:
			committed_anchors = set()
		if len(retained) >= target:
			return retained

		dist_A = self.dist_coords_A_km
		dist_B = self.dist_coords_B_km
		dist_tree_B = cKDTree(dist_B)
		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		k_near = min(max(4, k_near), n_b)
		dub = self.max_dist_km if self.max_dist_km is not None else np.inf

		cand_pairs = []
		seen_cands = set(retained)
		tries = 0
		need = target - len(retained)
		while len(cand_pairs) < need and tries < need * 8:
			tries += 1
			ia = int(np.random.choice(n_a, p=self.p_A))
			if np.random.rand() < p_local:
				d, js = dist_tree_B.query(dist_A[ia], k=k_near, distance_upper_bound=dub)
				js = np.atleast_1d(js)
				d = np.atleast_1d(d).astype(np.float64)
				valid = js < n_b
				if np.any(valid):
					safe_js = np.where(valid, js, 0)
					valid = valid & self.allowed_mask[ia, safe_js]
				if not np.any(valid):
					continue
				js, d = js[valid], d[valid]
				w = np.exp(-d / (np.median(d) + 1e-6))
				w = 0.8 * (w / w.sum()) + 0.2 / len(js)
				ib = int(np.random.choice(js, p=w))
			else:
				valid_bs = np.where(self.allowed_mask[ia])[0]
				if valid_bs.size == 0:
					continue
				p_sub = self.p_B[valid_bs]
				p_sub = p_sub / p_sub.sum()
				ib = int(np.random.choice(valid_bs, p=p_sub))

			pair = (self.nodes_A[ia], self.nodes_B[ib])
			if pair not in seen_cands:
				seen_cands.add(pair)
				cand_pairs.append(pair)

		if cand_pairs:
			retained, _ = self.expand_partial_stars(
				cand_pairs,
				np.zeros(len(cand_pairs), dtype=np.int8),
				target,
				k_base=max(1, star_k),
				epsilon=0.2,
				degree_headroom=params["degree_headroom"],
				existing_nodes=retained,
				committed_anchors=committed_anchors,
				n_spec_nodes=0,
			)
		return retained



	def build_static_topology(
		self,
		target_node_count,
		x_grid_t,
		extractor: StaggeredSubgraphExtractor,
		active_node_3d=None,
		active_parity=None,
		use_trv_4d=False,
		remove_isolated_nodes=True,
		max_prune_iter=10,
		use_cartesian_core=False,
		core_ratio=0.1,
		epsilon=0.2,
		k_local_scale=10,
		spatial_coherence_eta=0.7,
		depth_boost=1.0,
		rbest=None,
		mn=None,
		use_spherical=False,
	):
		# t0 = time.perf_counter()
		device = extractor.device
		induce_device = torch.device("cuda") if torch.cuda.is_available() else device
		n_sta_tot = len(self.nodes_B)
		n_src_tot = len(self.nodes_A)

		(ia_arr, ib_arr), params, n_anchors = self.sample_subgraph(
			target_node_count=target_node_count,
			use_cartesian_core=use_cartesian_core,
			core_ratio=core_ratio,
			epsilon=epsilon,
			k_local_scale=k_local_scale,
			spatial_coherence_eta=spatial_coherence_eta,
			return_nx=False,
			return_indices=True,
		)
		# t_sample = time.perf_counter()

		if ia_arr.size == 0:
			raise RuntimeError("SpectralProductSampler returned 0 product nodes.")

		raw_u = torch.from_numpy(ia_arr).to(induce_device)
		raw_s = torch.from_numpy(ib_arr).to(induce_device)

		uniq_key = torch.unique(raw_u * n_sta_tot + raw_s, sorted=True)
		edge_u = torch.div(uniq_key, n_sta_tot, rounding_mode="floor")
		edge_s = uniq_key % n_sta_tot

		coo_A = self.adj_A.tocoo(copy=False)
		mask_offdiag = coo_A.row != coo_A.col
		if np.any(mask_offdiag):
			r_src = torch.from_numpy(coo_A.row[mask_offdiag].astype(np.int64)).to(induce_device)
			c_src = torch.from_numpy(coo_A.col[mask_offdiag].astype(np.int64)).to(induce_device)
			src_key = torch.unique(r_src * n_src_tot + c_src, sorted=True)
			src_edge_index = torch.stack(
				[torch.div(src_key, n_src_tot, rounding_mode="floor"), src_key % n_src_tot], dim=0
			)
		else:
			src_edge_index = torch.empty((2, 0), dtype=torch.long, device=induce_device)

		# Station CSR (on induce_device)
		coo_B = self.adj_B.tocoo(copy=False)
		mask_offdiag_B = coo_B.row != coo_B.col
		if np.any(mask_offdiag_B):
			r_sta = torch.from_numpy(coo_B.row[mask_offdiag_B].astype(np.int64)).to(induce_device)
			c_sta = torch.from_numpy(coo_B.col[mask_offdiag_B].astype(np.int64)).to(induce_device)
			# e_sta = torch.stack([torch.cat([r_sta, c_sta]), torch.cat([c_sta, r_sta])], dim=0)
			# sta_key = torch.unique(e_sta[0] * n_sta_tot + e_sta[1], sorted=True)
			sta_key = torch.unique(r_sta * n_sta_tot + c_sta, sorted=True)

			sta_ei_all = torch.stack(
				[torch.div(sta_key, n_sta_tot, rounding_mode="floor"), sta_key % n_sta_tot], dim=0
			)
			sta_deg = torch.bincount(sta_ei_all[0], minlength=n_sta_tot)
			sta_csr_indptr = torch.zeros(n_sta_tot + 1, dtype=torch.long, device=induce_device)
			torch.cumsum(sta_deg, dim=0, out=sta_csr_indptr[1:])
			sta_csr_indices = sta_ei_all[1]
		else:
			sta_ei_all = torch.empty((2, 0), dtype=torch.long, device=induce_device)
			sta_csr_indptr = torch.zeros(n_sta_tot + 1, dtype=torch.long, device=induce_device)
			sta_csr_indices = torch.empty((0,), dtype=torch.long, device=induce_device)
		# t_csr = time.perf_counter()

		A_prod_sta_sta, A_prod_src_src, A_prod_src_src_edge_id = extractor._induce_product_edges(
			uniq_key=uniq_key,
			edge_u=edge_u,
			edge_s=edge_s,
			n_stations=n_sta_tot,
			n_act=n_src_tot,
			sta_csr_indptr=sta_csr_indptr,
			sta_csr_indices=sta_csr_indices,
			src_edge_index=src_edge_index,
			prod_has_signal=None,
		)

		# Iteratively prune product nodes isolated in BOTH factor graphs (on induce_device)
		if remove_isolated_nodes:
			for _ in range(max_prune_iter):
				n_prod = uniq_key.numel()
				if n_prod == 0:
					break
				# deg_sta = torch.bincount(A_prod_sta_sta[0].long(), minlength=n_prod)
				# deg_src = torch.bincount(A_prod_src_src[0].long(), minlength=n_prod)
				deg_sta = torch.bincount(A_prod_sta_sta[0].long(), minlength=n_prod) + torch.bincount(A_prod_sta_sta[1].long(), minlength=n_prod)
				deg_src = torch.bincount(A_prod_src_src[0].long(), minlength=n_prod) + torch.bincount(A_prod_src_src[1].long(), minlength=n_prod)

				keep = (deg_sta >= 1) | (deg_src >= 1)
				if bool(keep.all()):
					break
				uniq_key = uniq_key[keep]
				edge_u = edge_u[keep]
				edge_s = edge_s[keep]
				A_prod_sta_sta, A_prod_src_src, A_prod_src_src_edge_id = extractor._induce_product_edges(
					uniq_key=uniq_key,
					edge_u=edge_u,
					edge_s=edge_s,
					n_stations=n_sta_tot,
					n_act=n_src_tot,
					sta_csr_indptr=sta_csr_indptr,
					sta_csr_indices=sta_csr_indices,
					src_edge_index=src_edge_index,
					prod_has_signal=None,
				)
		# t_induce = time.perf_counter()

		# Move induced tensors to target `device`
		uniq_key = uniq_key.to(device)
		edge_u = edge_u.to(device)
		edge_s = edge_s.to(device)
		src_edge_index = src_edge_index.to(device)
		sta_ei_all = sta_ei_all.to(device)
		A_prod_sta_sta = A_prod_sta_sta.to(device)
		A_prod_src_src = A_prod_src_src.to(device)
		A_prod_src_src_edge_id = A_prod_src_src_edge_id.to(device)


		t_rel_f64 = torch.as_tensor(x_grid_t, dtype=torch.float64, device=device).view(-1)
		assert t_rel_f64.numel() == n_src_tot, (
			f"x_grid_t len {t_rel_f64.numel()} != n_src_tot {n_src_tot}"
		)
		if not torch.isfinite(t_rel_f64).all() or float(t_rel_f64.abs().max()) > 1e12:
			raise ValueError(
				f"build_static_topology received corrupted x_grid_t: "
				f"min={float(t_rel_f64.min()):.3e}, max={float(t_rel_f64.max()):.3e}"
			)
		t_rel_tensor = t_rel_f64.to(torch.float32)


		if src_edge_index.shape[1] > 0:
			pos_a_m = torch.from_numpy(self.coords_A_km.astype(np.float64)).to(device) * 1000.0
			if rbest is None or mn is None:
				if float(torch.linalg.vector_norm(pos_a_m, dim=1).min()) < 5.0e6:
					raise ValueError(
						"build_static_topology requires `rbest` and `mn` for local/regional "
						"tangent-frame coordinates when applying conformal ellipsoidal warping."
					)
				rbest_t = torch.eye(3, dtype=torch.float64, device=device)
				mn_t = torch.zeros((1, 3), dtype=torch.float64, device=device)
			else:
				rbest_t = torch.as_tensor(rbest, dtype=torch.float64, device=device)
				mn_t = torch.as_tensor(mn, dtype=torch.float64, device=device).reshape(1, 3)

			pos_a_m = warp_cart_ellipsoidal_torch(
				pos_a_m,
				rbest=rbest_t,
				mn=mn_t,
				depth_boost=float(depth_boost),
				use_spherical=use_spherical,
			)
			u_e, v_e = src_edge_index[0], src_edge_index[1]
			rel_xyz = (pos_a_m[v_e] - pos_a_m[u_e]).to(torch.float32)
			dist_m = torch.linalg.vector_norm(rel_xyz, dim=1, keepdim=True)
			# dt_s = (t_rel_tensor[v_e] - t_rel_tensor[u_e]).unsqueeze(1)
			dt_s = (t_rel_f64[v_e] - t_rel_f64[u_e]).to(torch.float32).unsqueeze(1)
			src_edge_attr = torch.cat([rel_xyz, dist_m, dt_s], dim=1)
		else:
			src_edge_attr = torch.empty((0, 5), dtype=torch.float32, device=device)

		# Compact active stations & induce A_sta_sta
		active_sta, edge_s_local = torch.unique(edge_s, return_inverse=True)
		n_act_sta = active_sta.numel()
		sta_to_local = torch.full((n_sta_tot,), -1, dtype=torch.long, device=device)
		sta_to_local[active_sta] = torch.arange(n_act_sta, device=device)
		if sta_ei_all.shape[1] > 0:
			s0_loc = sta_to_local[sta_ei_all[0]]
			s1_loc = sta_to_local[sta_ei_all[1]]
			keep_se = (s0_loc >= 0) & (s1_loc >= 0)
			sta_edge_index = torch.stack([s0_loc[keep_se], s1_loc[keep_se]], dim=0)
		else:
			sta_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)

		n_prod = uniq_key.numel()
		prod_arange = torch.arange(n_prod, device=device, dtype=torch.int32)

		if active_node_3d is not None:
			node_3d = torch.as_tensor(active_node_3d, dtype=torch.int32, device=device)
		elif not use_trv_4d and (n_src_tot % extractor.n_3d == 0):
			node_3d = torch.arange(n_src_tot, dtype=torch.int32, device=device) % extractor.n_3d
		else:
			node_3d = torch.arange(n_src_tot, dtype=torch.int32, device=device)

		assert node_3d.numel() == n_src_tot, f"active_node_3d len {node_3d.numel()} != n_src_tot {n_src_tot}"
		if not use_trv_4d:
			assert int(node_3d.max()) < extractor.n_3d, (
				f"active_node_3d max {int(node_3d.max())} >= extractor.n_3d {extractor.n_3d}"
			)

		if active_parity is not None:
			parity = torch.as_tensor(active_parity, dtype=torch.int8, device=device)
		elif not use_trv_4d:
			parity = extractor.parity[node_3d.long()].to(torch.int8)
		else:
			parity = torch.zeros(n_src_tot, dtype=torch.int8, device=device)

		# if n_prod >= 100_000:
		# 	t_end = time.perf_counter()
		# 	print(
		# 		f"  [build_static_topology N_prod={n_prod}] sample={t_sample - t0:.2f}s | "
		# 		f"csr={t_csr - t_sample:.2f}s | induce={t_induce - t_csr:.2f}s | "
		# 		f"attrs={t_end - t_induce:.2f}s"
		# 	)

		return {
			"active_node_3d": node_3d,
			"active_parity": parity,
			"active_time_rel": t_rel_tensor,
			"A_src_src": src_edge_index.to(torch.int32),
			"src_edge_attr": src_edge_attr,
			"active_sta": active_sta.to(torch.int32),
			"A_sta_sta": sta_edge_index.to(torch.int32),
			"A_src_in_sta": torch.stack([edge_s_local, edge_u], dim=0).to(torch.int32),
			"A_src_in_prod": torch.stack([prod_arange, edge_u.to(torch.int32)], dim=0),
			"A_sta_in_prod": torch.stack([prod_arange, edge_s_local.to(torch.int32)], dim=0),
			"A_prod_sta_sta": A_prod_sta_sta,
			"A_prod_src_src": A_prod_src_src,
			"A_prod_src_src_edge_id": A_prod_src_src_edge_id,
			"edge_u": edge_u,
			"edge_s_local": edge_s_local,
			"sampling_params": params,
			"n_anchors": n_anchors,
		}


	def _expand_partial_stars_idx(
		self,
		anchor_ia,
		anchor_ib,
		spectral_mask,
		target_node_count,
		retained_mask,
		use_A,
		use_B,
		committed_mask,
		n_spec_nodes,
		k_base=None,
		epsilon=0.2,
		degree_headroom=None,
		budget_tolerance=0.05,
	):
		self._ensure_star_weights()
		if k_base is None or degree_headroom is None:
			derived = self.derive_adaptive_sampling_params()
			k_base = k_base if k_base is not None else derived["k_base"]
			degree_headroom = degree_headroom if degree_headroom is not None else derived["degree_headroom"]

		n_retained = int(retained_mask.sum())
		n_anchors = max(1, anchor_ia.size)
		soft_budget_cap = int(target_node_count * (1.0 + budget_tolerance))
		avg_budget_per_anchor = max(2.0, (target_node_count - n_retained) / n_anchors)
		dynamic_max_degree = max(2, int(np.floor(degree_headroom * avg_budget_per_anchor)))

		indptr_A, indices_A, star_w_A = self.adj_A.indptr, self.adj_A.indices, self._star_w_A
		indptr_B, indices_B, star_w_B = self.adj_B.indptr, self.adj_B.indices, self._star_w_B
		avail_mask = (~retained_mask) & self.allowed_mask
		spec_cap = int(soft_budget_cap * 0.25)
		eps_ratio = epsilon / max(1.0 - epsilon, 1e-12)

		rng = np.random.default_rng()
		p = rng.permutation(anchor_ia.size)
		anchor_ia = np.ascontiguousarray(anchor_ia[p], dtype=np.int64)
		anchor_ib = np.ascontiguousarray(anchor_ib[p], dtype=np.int64)
		spectral_mask = np.ascontiguousarray(spectral_mask[p], dtype=np.int8)
		order = np.argsort(-spectral_mask, kind="stable")
		anchor_ia = anchor_ia[order]
		anchor_ib = anchor_ib[order]
		spectral_mask = spectral_mask[order]

		gumbel_buf = -np.log(-np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=max(65536, n_anchors * 48))))
		arm_flips = rng.random(anchor_ia.size) < 0.5

		tau_A_norm = np.ascontiguousarray(np.clip(self.tau_A / self.mean_tau_A, 0.5, 2.0), dtype=np.float64)
		tau_B_norm = np.ascontiguousarray(np.clip(self.tau_B / self.mean_tau_B, 0.5, 2.0), dtype=np.float64)
		n_spec_nodes = int(n_spec_nodes)


		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		skew = float(np.clip(np.log10(max(n_a, 1) / max(n_b, 1)) / 2.0, -1.0, 1.0))
		base_a = 5.0 - 3.0 * skew
		base_b = 5.0 + 3.0 * skew
		floor_a = 2 if skew >= 0.0 else int(round(2.0 - 2.0 * skew))
		floor_b = 2 if skew <= 0.0 else int(round(2.0 + 2.0 * skew))

		if _HAS_NUMBA:
			try:
				return _expand_stars_numba_kernel(
					anchor_ia,
					anchor_ib,
					spectral_mask,
					arm_flips,
					gumbel_buf,
					indptr_A,
					indices_A,
					star_w_A,
					indptr_B,
					indices_B,
					star_w_B,
					self.allowed_mask,
					retained_mask,
					avail_mask,
					committed_mask,
					use_A,
					use_B,
					tau_A_norm,
					tau_B_norm,
					n_retained,
					n_spec_nodes,
					soft_budget_cap,
					spec_cap,
					dynamic_max_degree,
					float(eps_ratio),
					float(base_a),
					float(base_b),
					int(floor_a),
					int(floor_b),
				)
			except Exception as exc:
				warnings.warn(f"Numba star expansion failed ({exc}); falling back to NumPy.")
				avail_mask = (~retained_mask) & self.allowed_mask



		# Pure-NumPy fallback
		rand_ptr = 0
		rand_len = gumbel_buf.size
		for step_i in range(anchor_ia.size):
			idx_a = int(anchor_ia[step_i])
			idx_b = int(anchor_ib[step_i])

			if not self.allowed_mask[idx_a, idx_b]:
				continue
			if n_retained >= soft_budget_cap:
				continue
			is_spectral = spectral_mask[step_i] == 1
			if is_spectral and n_spec_nodes >= spec_cap:
				continue

			s0_a, s1_a = indptr_A[idx_a], indptr_A[idx_a + 1]
			neigh_A = indices_A[s0_a:s1_a]
			allowed_A = self.allowed_mask[neigh_A, idx_b] & (neigh_A != idx_a)
			existing_A = allowed_A & retained_mask[neigh_A, idx_b]
			valid_A = allowed_A & avail_mask[neigh_A, idx_b]

			s0_b, s1_b = indptr_B[idx_b], indptr_B[idx_b + 1]
			neigh_B = indices_B[s0_b:s1_b]
			allowed_B = self.allowed_mask[idx_a, neigh_B] & (neigh_B != idx_b)
			existing_B = allowed_B & retained_mask[idx_a, neigh_B]
			valid_B = allowed_B & avail_mask[idx_a, neigh_B]

			has_existing = bool(existing_A.any() or existing_B.any())
			has_unvisited = bool(valid_A.any() or valid_B.any())
			is_new = bool(avail_mask[idx_a, idx_b])
			no_room_for_nbr = (
				(n_retained + 1 >= soft_budget_cap)
				or (is_spectral and n_spec_nodes + 1 >= spec_cap)
			)
			if is_new and (not has_existing) and ((not has_unvisited) or no_room_for_nbr):
				continue

			if is_new:
				retained_mask[idx_a, idx_b] = True
				avail_mask[idx_a, idx_b] = False
				n_retained += 1
				if is_spectral:
					n_spec_nodes += 1
				use_A[idx_a] += 1
				use_B[idx_b] += 1
			committed_mask[idx_a, idx_b] = True

			cap_a = min(dynamic_max_degree, max(floor_a, int(round(base_a * tau_A_norm[idx_a] / np.sqrt(1.0 + use_A[idx_a])))))
			cap_b = min(dynamic_max_degree, max(floor_b, int(round(base_b * tau_B_norm[idx_b] / np.sqrt(1.0 + use_B[idx_b])))))

			arms = (
				(("B", neigh_B, valid_B, star_w_B[s0_b:s1_b], cap_b), ("A", neigh_A, valid_A, star_w_A[s0_a:s1_a], cap_a))
				if arm_flips[step_i]
				else (("A", neigh_A, valid_A, star_w_A[s0_a:s1_a], cap_a), ("B", neigh_B, valid_B, star_w_B[s0_b:s1_b], cap_b))
			)

			for factor, neigh, vmask, sw_slice, cap in arms:
				if is_spectral and n_spec_nodes >= spec_cap:
					break
				if n_retained >= soft_budget_cap:
					break
				unvisited = neigh[vmask]
				m = unvisited.size
				if m == 0:
					continue

				eff_cap = min(cap, m)
				if eff_cap == m:
					chosen = unvisited
				else:
					raw = sw_slice[vmask]
					s = float(raw.sum())
					if rand_ptr + m > rand_len:
						gumbel_buf = -np.log(-np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=max(65536, m * 4))))
						rand_ptr = 0
						rand_len = gumbel_buf.size
					g_slice = gumbel_buf[rand_ptr : rand_ptr + m]
					rand_ptr += m

					if s > 0.0:
						scores = np.log(raw + eps_ratio * (s / m)) + g_slice
					else:
						scores = g_slice
					top_k_pos = np.argpartition(-scores, eff_cap - 1)[:eff_cap]
					chosen = unvisited[top_k_pos]

				for c_idx in chosen:
					c_int = int(c_idx)
					ia_new, ib_new = (c_int, idx_b) if factor == "A" else (idx_a, c_int)
					if not avail_mask[ia_new, ib_new]:
						continue
					retained_mask[ia_new, ib_new] = True
					avail_mask[ia_new, ib_new] = False
					n_retained += 1
					if factor == "A":
						use_A[c_int] += 1
					else:
						use_B[c_int] += 1
					if is_spectral:
						n_spec_nodes += 1
					if is_spectral and n_spec_nodes >= spec_cap:
						break
					if n_retained >= soft_budget_cap:
						break

		return n_retained, n_spec_nodes

	def sample_subgraph(
		self,
		target_node_count,
		use_cartesian_core=False,
		core_ratio=0.1,
		epsilon=0.2,
		k_local_scale=10,
		spatial_coherence_eta=0.7,
		max_interleaved_passes=8,
		return_nx=True,
		return_indices=False,
	):
		params = self.derive_adaptive_sampling_params(k_local=k_local_scale)

		max_feasible_pairs = int(self.allowed_mask.sum())
		effective_target = min(int(target_node_count), max_feasible_pairs)
		frac = effective_target / max(max_feasible_pairs, 1)

		if max_feasible_pairs <= target_node_count or frac >= 0.95:
			ia_valid, ib_valid = np.nonzero(self.allowed_mask)
			if not return_nx:
				if return_indices:
					return (ia_valid, ib_valid), params, int(ia_valid.size)
				retained_nodes = {
					(self.nodes_A[int(ia)], self.nodes_B[int(ib)])
					for ia, ib in zip(ia_valid, ib_valid)
				}
				return retained_nodes, params, len(retained_nodes)
			retained_nodes = {
				(self.nodes_A[int(ia)], self.nodes_B[int(ib)])
				for ia, ib in zip(ia_valid, ib_valid)
			}
			G_sub = self.build_networkx_subgraph(retained_nodes)
			# print(self.subgraph_diagnostics(retained_nodes, G_sub))
			return G_sub, params, len(retained_nodes)

		n_a, n_b = len(self.nodes_A), len(self.nodes_B)
		retained_mask = np.zeros((n_a, n_b), dtype=bool)
		committed_mask = np.zeros((n_a, n_b), dtype=bool)
		use_A = np.zeros(n_a, dtype=np.int32)
		use_B = np.zeros(n_b, dtype=np.int32)
		n_retained = 0
		n_spec_nodes = 0
		pass_idx = 0

		while n_retained < effective_target and pass_idx < max_interleaved_passes:
			pass_idx += 1
			missing = effective_target - n_retained

			if pass_idx == 1:
				n_anchor_target = self.estimate_anchor_target(
					effective_target, params["k_base"], spatial_coherence_eta
				)
				batch_ia, batch_ib, spectral_mask = self._select_anchors_idx(
					n_anchor_target=n_anchor_target,
					use_cartesian_core=use_cartesian_core,
					core_ratio=core_ratio,
					physical_ratio=params["physical_ratio"],
					k_local_scale=k_local_scale,
					density_equalization_gamma=params["density_equalization_gamma"],
				)
			else:
				pool_ia, pool_ib = np.nonzero(retained_mask & (~committed_mask))
				if pool_ia.size == 0:
					break
				n_take = min(pool_ia.size, max(missing // max(1, params["k_base"]), 32))
				pick = np.random.choice(pool_ia.size, size=n_take, replace=False)
				batch_ia, batch_ib = pool_ia[pick], pool_ib[pick]
				spectral_mask = np.zeros(n_take, dtype=np.int8)

			uncommitted = ~committed_mask[batch_ia, batch_ib]
			if not np.any(uncommitted):
				break
			fresh_ia = batch_ia[uncommitted]
			fresh_ib = batch_ib[uncommitted]
			fresh_mask = spectral_mask[uncommitted]

			n_before = n_retained
			n_retained, n_spec_nodes = self._expand_partial_stars_idx(
				fresh_ia,
				fresh_ib,
				fresh_mask,
				effective_target,
				retained_mask=retained_mask,
				use_A=use_A,
				use_B=use_B,
				committed_mask=committed_mask,
				n_spec_nodes=n_spec_nodes,
				k_base=params["k_base"],
				epsilon=epsilon,
				degree_headroom=params["degree_headroom"],
			)
			print("Build graph loop %d (%d, %d)" % (pass_idx, n_retained, n_spec_nodes))
			if n_retained == n_before:
				break

		n_anchors_total = int(committed_mask.sum())

		if n_retained < effective_target:
			ia_cur, ib_cur = np.nonzero(retained_mask)
			retained_nodes = {
				(self.nodes_A[int(ia)], self.nodes_B[int(ib)])
				for ia, ib in zip(ia_cur, ib_cur)
			}
			ca_cur, cb_cur = np.nonzero(committed_mask)
			all_sampled_anchors = {
				(self.nodes_A[int(ia)], self.nodes_B[int(ib)])
				for ia, ib in zip(ca_cur, cb_cur)
			}
			retained_nodes = self.fill_product_pairs(
				retained_nodes, effective_target, params,
				committed_anchors=all_sampled_anchors,
			)
			n_anchors_total = len(all_sampled_anchors)
			if not return_nx:
				if return_indices:
					n_ret = len(retained_nodes)
					ia_out = np.fromiter((self.node_to_idx_A[u] for u, _ in retained_nodes), dtype=np.int64, count=n_ret)
					ib_out = np.fromiter((self.node_to_idx_B[s] for _, s in retained_nodes), dtype=np.int64, count=n_ret)
					return (ia_out, ib_out), params, n_anchors_total
				return retained_nodes, params, n_anchors_total
			G_sub = self.build_networkx_subgraph(retained_nodes)
			# print(self.subgraph_diagnostics(retained_nodes, G_sub))
			return G_sub, params, n_anchors_total

		ia_out, ib_out = np.nonzero(retained_mask)
		if not return_nx:
			if return_indices:
				return (ia_out, ib_out), params, n_anchors_total
			retained_nodes = {
				(self.nodes_A[int(ia)], self.nodes_B[int(ib)])
				for ia, ib in zip(ia_out, ib_out)
			}
			return retained_nodes, params, n_anchors_total

		retained_nodes = {
			(self.nodes_A[int(ia)], self.nodes_B[int(ib)])
			for ia, ib in zip(ia_out, ib_out)
		}
		G_sub = self.build_networkx_subgraph(retained_nodes)
		# print(self.subgraph_diagnostics(retained_nodes, G_sub))
		return G_sub, params, n_anchors_total




###################################
####### Build Source Graphs #######
###################################


# def regular_sobolov(
# 	N,
# 	lat_range=None,
# 	lon_range=None,
# 	depth_range=None,
# 	time_range=None,
# 	use_time=False,
# 	use_global=False,
# 	scale_time=None,
# 	depth_boost=1.0,
# 	N_target=None,
# 	buffer_scale=0.0,
# 	use_spherical=False,
# 	exact_n=False,
# 	run_checks=False,
# 	depth_floor_fn=None,
# ):
# 	a = 6371e3 if use_spherical else 6378137.0
# 	b = 6371e3 if use_spherical else 6356752.314245
# 	e_ecc = 0.0 if use_spherical else 0.0818191908426215

# 	ftrns1_abs = (
# 		lambda x: lla2ecef(x, e=e_ecc, a=a)
# 		if x.shape[1] == 3
# 		else np.concatenate((lla2ecef(x, e=e_ecc, a=a), x[:, 3:4]), axis=1)
# 	)
# 	ftrns2_abs = (
# 		lambda x: ecef2lla(x, e=e_ecc, a=a)
# 		if x.shape[1] == 3
# 		else np.concatenate((ecef2lla(x, e=e_ecc, a=a), x[:, 3:4]), axis=1)
# 	)


# 	d_low, d_high = float(min(depth_range)), float(max(depth_range))
# 	r_min, r_max = compute_ellipsoid_r_bounds(
# 		lat_range, [d_low, d_high], use_global=use_global, use_spherical=use_spherical
# 	)
# 	dim = 4 if use_time else 3
# 	vol_frac = estimate_depth_floor_vol_frac(
# 		depth_floor_fn,
# 		lat_range,
# 		lon_range,
# 		[d_low, d_high],
# 		use_global=use_global,
# 		use_spherical=use_spherical,
# 	)

# 	def _sample_sobol_box(n_draw, lat_b, lon_b, dlon_b, dep_b, t_b, global_flag):
# 		m = min(int(np.ceil(np.log2(max(n_draw, 2)))), 22)
# 		u = scipy.stats.qmc.Sobol(d=dim, scramble=True).random_base2(m)
# 		if not global_flag:
# 			phi = lon_b[0] + u[:, 0] * dlon_b
# 			theta = u_to_geodetic_lat(u[:, 1], lat_b)
# 		else:
# 			phi = ((2.0 * np.pi * u[:, 0]) - np.pi) * (180.0 / np.pi)
# 			theta = u_to_geodetic_lat(u[:, 1], [-90.0, 90.0])

# 		phi_wrapped = (phi + 180.0) % 360.0 - 180.0
# 		xyz_surface = ftrns1_abs(np.column_stack([theta, phi_wrapped, np.zeros_like(phi)]))

# 		n = xyz_surface / np.array([a**2, a**2, b**2])
# 		n_unit = n / np.linalg.norm(n, axis=1, keepdims=True)
# 		r_surface = np.linalg.norm(xyz_surface, axis=1, keepdims=True)

# 		# r_top = r_surface + dep_b[0]
# 		r_top = np.maximum(r_surface + dep_b[0], 0.0)
# 		r_bot = r_surface + dep_b[1]
# 		h_sampled = (r_bot**3 + u[:, [2]] * (r_top**3 - r_bot**3)) ** (1.0 / 3.0) - r_surface
# 		xyz = xyz_surface + (n_unit * h_sampled)
# 		xg = ftrns2_abs(xyz)

# 		if use_time:
# 			t = -t_b + 2.0 * t_b * u[:, [3]]
# 			xg = np.concatenate((xg, t), axis=1)
# 		return xg

# 	if buffer_scale > 0.0:
# 		N_ref = N_target if N_target is not None else N
# 		Volume, _, _, L_metric, _, _ = compute_warped_expected_spacing(
# 			N_ref,
# 			lat_range,
# 			lon_range,
# 			[d_low, d_high],
# 			time_range,
# 			use_time=use_time,
# 			scale_time=scale_time,
# 			depth_boost=depth_boost,
# 			use_global=use_global,
# 			r_min=r_min,
# 			r_max=r_max,
# 			earth_radius=a,
# 			use_spherical=use_spherical
# 		)

# 		L_metric *= vol_frac ** (1.0 / dim)

# 		spatial_buffer_m = L_metric * buffer_scale
# 		(pLat_min, pLat_max), (pLon_min, pLon_max) = get_ellipsoid_paddings(
# 			lat_range[0], lat_range[1], spatial_buffer_m
# 		)
# 		max_pLon = max(pLon_min, pLon_max)
# 		pad_depth = (L_metric * buffer_scale) / max(depth_boost, 1e-3)

# 		if use_global:
# 			expanded_lat = [-90.0, 90.0]
# 			expanded_lon = [-180.0, 180.0]
# 			dlon_exp = 360.0
# 		else:
# 			expanded_lat = [max(-90.0, lat_range[0] - pLat_min), min(90.0, lat_range[1] + pLat_max)]
# 			dlon_orig = dlon_diff(lon_range)
# 			dlon_exp = min(360.0, dlon_orig + 2.0 * max_pLon)
# 			expanded_lon = [lon_range[0] - max_pLon, lon_range[0] - max_pLon + dlon_exp]

# 		expanded_depth = [d_low - pad_depth, d_high + pad_depth]
# 		expanded_time = (time_range + (L_metric * buffer_scale) / scale_time) if use_time else None

# 		r_min_exp, r_max_exp = compute_ellipsoid_r_bounds(
# 			expanded_lat, expanded_depth, use_global=use_global, use_spherical=use_spherical
# 		)
# 		Volume_expanded, _, _, _, _, _ = compute_warped_expected_spacing(
# 			N_ref,
# 			expanded_lat,
# 			expanded_lon,
# 			expanded_depth,
# 			expanded_time,
# 			use_time=use_time,
# 			scale_time=scale_time,
# 			depth_boost=depth_boost,
# 			use_global=use_global,
# 			r_min=r_min_exp,
# 			r_max=r_max_exp,
# 			earth_radius=a,
# 			use_spherical=use_spherical
# 		)
# 		vol_ratio = max(Volume_expanded / max(Volume, 1e-12), 1.0)
# 		if depth_floor_fn is not None:
# 			n_draw = int(np.ceil((N * vol_ratio / max(vol_frac, 0.02)) * 1.10))
# 		else:
# 			n_draw = int(np.ceil(N * vol_ratio * 1.10))

# 		for attempt in range(3):
# 			x_grid = _sample_sobol_box(
# 				n_draw, expanded_lat, expanded_lon, dlon_exp, expanded_depth, expanded_time, use_global
# 			)

# 			if not use_global:
# 				lons_wrapped = (x_grid[:, 1] + 180.0) % 360.0 - 180.0
# 				mask_points = (
# 					(x_grid[:, 0] >= lat_range[0])
# 					& (x_grid[:, 0] <= lat_range[1])
# 					& is_in_lon_range(lons_wrapped, lon_range[0], lon_range[1])
# 					& (x_grid[:, 2] >= d_low)
# 					& (x_grid[:, 2] <= d_high)
# 				)
# 			else:
# 				mask_points = (x_grid[:, 2] >= d_low) & (x_grid[:, 2] <= d_high)

# 			if use_time:
# 				mask_points = mask_points & (x_grid[:, 3] >= -time_range) & (x_grid[:, 3] <= time_range)

# 			if depth_floor_fn is None:
# 				n_real = int(mask_points.sum())
# 				if n_real >= N or attempt == 2:
# 					return x_grid, mask_points, vol_ratio
# 				kept_frac = max(n_real / max(len(x_grid), 1), 0.02)
# 				n_draw = int(np.ceil((N / kept_frac) * 1.15))
# 				continue

# 			# Curved depth floor: keep a pad_depth repulsion cushion below z_floor, drop empty deep mantle
# 			z_floor = eval_depth_floor_m(x_grid, depth_floor_fn)
# 			z_min_local = np.maximum(d_low, z_floor)
# 			real_mask = mask_points & (x_grid[:, 2] >= z_min_local)
# 			shell_mask = x_grid[:, 2] >= (z_min_local - pad_depth)

# 			n_real = int(real_mask.sum())
# 			if n_real >= N or attempt == 2:
# 				emp_vol_ratio = max(float(shell_mask.sum()) / max(float(n_real), 1.0), 1.0)
# 				return x_grid[shell_mask], real_mask[shell_mask], emp_vol_ratio

# 			kept_frac = max(n_real / max(len(x_grid), 1), 0.02)
# 			n_draw = int(np.ceil((N / kept_frac) * 1.15))

# 	else:
# 		dlon_b = 360.0 if use_global else dlon_diff(lon_range)
# 		# n_draw = N
# 		n_draw = int(np.ceil((N / max(vol_frac, 0.02)) * 1.10)) if depth_floor_fn is not None else N

# 		for attempt in range(3):
# 			x_grid = _sample_sobol_box(
# 				n_draw, lat_range, lon_range, dlon_b, [d_low, d_high], time_range, use_global
# 			)
# 			if depth_floor_fn is None:
# 				if exact_n:
# 					x_grid = x_grid[:N]
# 				return x_grid, np.ones(len(x_grid), dtype=bool), 1.0

# 			z_floor = eval_depth_floor_m(x_grid, depth_floor_fn)
# 			z_min_local = np.maximum(d_low, z_floor)
# 			keep = (x_grid[:, 2] >= z_min_local) & (x_grid[:, 2] <= d_high)
# 			n_keep = int(keep.sum())

# 			if n_keep >= N or attempt == 2:
# 				x_kept = x_grid[keep]
# 				if exact_n:
# 					x_kept = x_kept[:N]
# 				return x_kept, np.ones(len(x_kept), dtype=bool), 1.0

# 			kept_frac = max(n_keep / max(len(x_grid), 1), 0.02)
# 			n_draw = int(np.ceil((N / kept_frac) * 1.15))



# def farthest_point_sampling(
# 	points_candidates,
# 	target_N,
# 	scale_time=None,
# 	depth_boost=1.0,
# 	mask_candidates=None,
# 	use_spherical=False,
# 	wave_size=64,
# 	device="cpu",
# ):
# 	pts_w = get_warped_metric_space(
# 		points_candidates,
# 		depth_boost=depth_boost,
# 		scale_t=scale_time,
# 		use_spherical=use_spherical,
# 	)
# 	pts_w = np.ascontiguousarray(pts_w - pts_w.mean(axis=0, keepdims=True), dtype=np.float64)
# 	N, D = pts_w.shape
# 	if target_N >= N:
# 		return points_candidates.copy()

# 	# sub_n = min(N, 4096)
# 	# sub_idx = np.linspace(0, N - 1, sub_n, dtype=int)

# 	if target_N <= 0:
# 		return points_candidates[:0].copy()

# 	rng = np.random.default_rng(0)
# 	pool_idx = np.flatnonzero(mask_candidates) if mask_candidates is not None else np.arange(N)
# 	sub_n = min(len(pool_idx), 4096)
# 	sub_idx = rng.choice(pool_idx, size=sub_n, replace=False) if len(pool_idx) > sub_n else pool_idx

# 	d_sub, _ = cKDTree(pts_w[sub_idx]).query(pts_w[sub_idx], k=2, workers=-1)
# 	L_cand = float(np.median(d_sub[:, 1]))
# 	# L_est = L_cand * ((N / max(target_N, 1)) ** (1.0 / D))
# 	L_est = L_cand * ((sub_n / max(target_N, 1)) ** (1.0 / D))

# 	# --- Fast GPU Wavefront Path ---
# 	if str(device).startswith("cuda") and torch.cuda.is_available():
# 		points = torch.as_tensor(pts_w, device=device, dtype=torch.float32)
# 		min_sep2 = (0.75 * L_est) ** 2
# 		distance = torch.full((N,), float("inf"), device=device, dtype=torch.float32)

# 		if mask_candidates is not None:
# 			mask = torch.as_tensor(mask_candidates, device=device, dtype=torch.bool)
# 			assert len(mask) == N
# 			assert int(mask.sum().item()) >= target_N
# 			boundary_indices = torch.where(~mask)[0]
# 			real_indices = torch.where(mask)[0]
# 		else:
# 			boundary_indices = None
# 			real_indices = None

# 		if boundary_indices is not None and len(boundary_indices) > 0:
# 			for i in range(0, len(boundary_indices), 512):
# 				batch = boundary_indices[i : i + 512]
# 				dists = torch.cdist(points[batch], points, p=2.0) ** 2
# 				distance = torch.minimum(distance, torch.min(dists, dim=0)[0])
# 			distance[boundary_indices] = -1.0
# 			first_idx = torch.argmax(distance).view(1)
# 		elif real_indices is not None:
# 			centroid = points[real_indices].mean(0, keepdim=True)
# 			first_idx = real_indices[torch.argmin(torch.sum((points[real_indices] - centroid) ** 2, dim=1))].view(1)
# 		else:
# 			centroid = points.mean(0, keepdim=True)
# 			first_idx = torch.argmin(torch.sum((points - centroid) ** 2, dim=1)).view(1)

# 		collected = [first_idx]
# 		diff0 = points - points[first_idx]
# 		distance = torch.minimum(distance, torch.sum(diff0 * diff0, dim=-1))
# 		distance[first_idx] = -1.0
# 		cnt_found = 1

# 		eff_wave = min(wave_size, max(8, target_N // 64))
# 		pool_k = min(eff_wave * 3, N)
# 		wave_limit = max(1, int(0.97 * target_N))

# 		while cnt_found < wave_limit:
# 			rem = wave_limit - cnt_found
# 			top_vals, top_idx = torch.topk(distance, k=pool_k, largest=True, sorted=True)
# 			valid_top = top_idx[top_vals >= 0.0]
# 			if len(valid_top) == 0:
# 				break

# 			cand_pts = points[valid_top]
# 			d_mat = torch.cdist(cand_pts, cand_pts, p=2.0) ** 2
# 			conflict = torch.triu(d_mat < min_sep2, diagonal=1).any(dim=0)
# 			chosen = valid_top[~conflict][: min(eff_wave, rem)]
# 			if len(chosen) == 0:
# 				chosen = valid_top[:1]

# 			collected.append(chosen)
# 			dists = torch.cdist(points[chosen], points, p=2.0) ** 2
# 			distance = torch.minimum(distance, torch.min(dists, dim=0)[0])
# 			distance[chosen] = -1.0
# 			cnt_found += len(chosen)

# 		farthest = torch.argmax(distance)
# 		while cnt_found < target_N:
# 			collected.append(farthest.view(1))
# 			diff = points - points[farthest]
# 			distance = torch.minimum(distance, torch.sum(diff * diff, dim=-1))
# 			distance[farthest] = -1.0
# 			farthest = torch.argmax(distance)
# 			cnt_found += 1

# 		final_indices = torch.cat(collected, dim=0)[:target_N]
# 		return points_candidates[final_indices.cpu().numpy()]

# 	# --- Ultra-Fast CPU Spatial-Hash + Lazy Max-Heap Path (Contiguous Cell Layout) ---
# 	cell_size = max(1.05 * L_est, 1e-6)
# 	mins = pts_w.min(axis=0)
# 	coords = np.floor((pts_w - mins) / cell_size).astype(np.int64) + 1
# 	dims = coords.max(axis=0) + 2
# 	strides = np.ones(D, dtype=np.int64)
# 	for d in range(D - 2, -1, -1):
# 		strides[d] = strides[d + 1] * dims[d + 1]

# 	n_cells = math.prod(dims.tolist())
# 	cell_keys = coords @ strides
# 	order = np.argsort(cell_keys, kind="mergesort")

# 	pts_s = np.ascontiguousarray(pts_w[order])
# 	keys_s = cell_keys[order]

# 	uniq_keys, cell_starts, cell_counts = np.unique(keys_s, return_index=True, return_counts=True)
# 	use_flat = n_cells <= 2_000_000
# 	if use_flat:
# 		b_start = np.zeros(n_cells, dtype=np.int64)
# 		b_end = np.zeros(n_cells, dtype=np.int64)
# 		b_start[uniq_keys] = cell_starts
# 		b_end[uniq_keys] = cell_starts + cell_counts
# 	else:
# 		cell_map = dict(zip(uniq_keys.tolist(), zip(cell_starts.tolist(), (cell_starts + cell_counts).tolist())))

# 	grid_ranges = [np.array([-1, 0, 1], dtype=np.int64)] * D
# 	offsets_nd = np.stack(np.meshgrid(*grid_ranges, indexing="ij"), axis=-1).reshape(-1, D)
# 	key_offsets = (offsets_nd @ strides).tolist()

# 	dist2 = np.full(N, np.inf, dtype=np.float64)
# 	picked = np.zeros(N, dtype=bool)

# 	if mask_candidates is not None:
# 		mask_s = np.asarray(mask_candidates, dtype=bool)[order]
# 		assert len(mask_s) == N
# 		assert int(mask_s.sum()) >= target_N
# 		b_idx = np.where(~mask_s)[0]
# 		r_idx = np.where(mask_s)[0]
# 		if len(b_idx) > 0:
# 			d_b, _ = cKDTree(pts_s[b_idx]).query(pts_s[r_idx], k=1, workers=-1)
# 			dist2[r_idx] = d_b ** 2
# 			picked[b_idx] = True
# 			first = int(r_idx[np.argmax(dist2[r_idx])])
# 		else:
# 			c0 = pts_s[r_idx].mean(axis=0)
# 			first = int(r_idx[np.argmin(np.sum((pts_s[r_idx] - c0) ** 2, axis=1))])
# 	else:
# 		c0 = pts_s.mean(axis=0)
# 		first = int(np.argmin(np.sum((pts_s - c0) ** 2, axis=1)))

# 	heap = []

# 	def _update_neighborhood(idx_pt):
# 		pt = pts_s[idx_pt]
# 		base_key = int(keys_s[idx_pt])
# 		for off in key_offsets:
# 			k = base_key + off
# 			s, e = (b_start[k], b_end[k]) if use_flat else cell_map.get(k, (0, 0))
# 			# s = b_start[k]
# 			# e = b_end[k]
# 			if e > s:
# 				diff = pts_s[s:e] - pt
# 				d2 = np.einsum("ij,ij->i", diff, diff)
# 				better = (d2 < dist2[s:e]) & (~picked[s:e])
# 				if np.any(better):
# 					rel = np.where(better)[0]
# 					abs_idx = rel + s
# 					new_d2 = d2[rel]
# 					dist2[abs_idx] = new_d2
# 					for u, val in zip(abs_idx.tolist(), new_d2.tolist()):
# 						heapq.heappush(heap, (-val, u))

# 	collected = np.empty(target_N, dtype=np.int64)
# 	collected[0] = first
# 	picked[first] = True
# 	dist2[first] = -1.0
# 	_update_neighborhood(first)

# 	init_cap = cell_size * cell_size
# 	uninit = (~picked) & np.isinf(dist2)
# 	dist2[uninit] = init_cap
# 	valid_init = np.where(~picked)[0]
# 	heap.extend(zip((-dist2[valid_init]).tolist(), valid_init.tolist()))
# 	heapq.heapify(heap)

# 	need_global_check = True
# 	cached_tree = None
# 	cached_cnt = 0

# 	cnt = 1
# 	while cnt < target_N and heap:
# 		neg_d, u = heapq.heappop(heap)
# 		if picked[u]:
# 			continue
# 		cur_d = dist2[u]
# 		if -neg_d > cur_d * (1.0 + 1e-12):
# 			heapq.heappush(heap, (-cur_d, u))
# 			continue

# 		if need_global_check:
# 			if cur_d < init_cap * (1.0 - 1e-12):
# 				need_global_check = False
# 				cached_tree = None
# 			elif cnt > 1:
# 				# 	...
# 				# if cur_d >= init_cap * (1.0 - 1e-12) and cnt > 1:
# 				if cached_tree is None or (cnt - cached_cnt) >= 256:
# 					cached_tree = cKDTree(pts_s[collected[:cnt]])
# 					cached_cnt = cnt
# 				d_tree, _ = cached_tree.query(pts_s[u], k=1)
# 				true_d2 = float(d_tree * d_tree)
# 				if cached_cnt < cnt:
# 					diff_tail = pts_s[collected[cached_cnt:cnt]] - pts_s[u]
# 					tail_d2 = float(np.min(np.einsum("ij,ij->i", diff_tail, diff_tail)))
# 					if tail_d2 < true_d2:
# 						true_d2 = tail_d2
# 				if true_d2 < cur_d * (1.0 - 1e-12):
# 					dist2[u] = true_d2
# 					heapq.heappush(heap, (-true_d2, u))
# 					continue
# 			# else:
# 			# 	need_global_check = False
# 			# 	cached_tree = None

# 		collected[cnt] = u
# 		picked[u] = True
# 		dist2[u] = -1.0
# 		_update_neighborhood(u)
# 		cnt += 1

# 	if cnt < target_N:
# 		rem_idx = np.where(~picked)[0]
# 		collected[cnt:] = rem_idx[: target_N - cnt]

# 	return points_candidates[order[collected]]


def regular_sobolov(
	N,
	lat_range=None,
	lon_range=None,
	depth_range=None,
	time_range=None,
	use_time=False,
	use_global=False,
	scale_time=None,
	depth_boost=1.0,
	N_target=None,
	buffer_scale=0.0,
	use_spherical=False,
	exact_n=False,
	run_checks=False,
	depth_floor_fn=None,
	thin_ghosts=True
):
	a = 6371e3 if use_spherical else 6378137.0
	b = 6371e3 if use_spherical else 6356752.314245
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	ftrns1_abs = (
		lambda x: lla2ecef(x, e=e_ecc, a=a)
		if x.shape[1] == 3
		else np.concatenate((lla2ecef(x, e=e_ecc, a=a), x[:, 3:4]), axis=1)
	)
	ftrns2_abs = (
		lambda x: ecef2lla(x, e=e_ecc, a=a)
		if x.shape[1] == 3
		else np.concatenate((ecef2lla(x, e=e_ecc, a=a), x[:, 3:4]), axis=1)
	)


	d_low, d_high = float(min(depth_range)), float(max(depth_range))
	r_min, r_max = compute_ellipsoid_r_bounds(
		lat_range, [d_low, d_high], use_global=use_global, use_spherical=use_spherical
	)
	dim = 4 if use_time else 3
	vol_frac = estimate_depth_floor_vol_frac(
		depth_floor_fn,
		lat_range,
		lon_range,
		[d_low, d_high],
		use_global=use_global,
		use_spherical=use_spherical,
	)

	def _sample_sobol_box(n_draw, lat_b, lon_b, dlon_b, dep_b, t_b, global_flag):
		raw_m = int(np.ceil(np.log2(max(n_draw, 2))))
		if raw_m > 22:
			print(f"[WARN] regular_sobolov: n_draw={n_draw} exceeds 2^22; clamping m={raw_m}->22 (pool may under-sample).")
		m = min(raw_m, 22)
		sobol_seed = int(np.random.randint(0, 2**31 - 1))  # optional: makes Sobol obey np.random.seed
		u = scipy.stats.qmc.Sobol(d=dim, scramble=True, seed=sobol_seed).random_base2(m)

		if not global_flag:
			phi = lon_b[0] + u[:, 0] * dlon_b
			theta = u_to_geodetic_lat(u[:, 1], lat_b)
		else:
			phi = ((2.0 * np.pi * u[:, 0]) - np.pi) * (180.0 / np.pi)
			theta = u_to_geodetic_lat(u[:, 1], [-90.0, 90.0])

		phi_wrapped = (phi + 180.0) % 360.0 - 180.0
		xyz_surface = ftrns1_abs(np.column_stack([theta, phi_wrapped, np.zeros_like(phi)]))

		n = xyz_surface / np.array([a**2, a**2, b**2])
		n_unit = n / np.linalg.norm(n, axis=1, keepdims=True)
		r_surface = np.linalg.norm(xyz_surface, axis=1, keepdims=True)

		# r_top = r_surface + dep_b[0]
		r_top = np.maximum(r_surface + dep_b[0], 0.0)
		r_bot = r_surface + dep_b[1]
		h_sampled = (r_bot**3 + u[:, [2]] * (r_top**3 - r_bot**3)) ** (1.0 / 3.0) - r_surface
		xyz = xyz_surface + (n_unit * h_sampled)
		xg = ftrns2_abs(xyz)

		if use_time:
			t = -t_b + 2.0 * t_b * u[:, [3]]
			xg = np.concatenate((xg, t), axis=1)
		return xg

	if buffer_scale > 0.0:

		def _thin_ghosts(xg, r_mask, g_mask, n_tgt):
			real_idx = np.flatnonzero(r_mask)
			ghost_idx = np.flatnonzero(g_mask)
			emp_ratio = (len(real_idx) + len(ghost_idx)) / max(float(len(real_idx)), 1.0)
			if thin_ghosts and n_tgt is not None and len(real_idx) > 0 and len(ghost_idx) > 0:
				n_keep = min(len(ghost_idx), int(round(n_tgt * (len(ghost_idx) / float(len(real_idx))))))
				keep_g = np.random.choice(ghost_idx, size=n_keep, replace=False) if n_keep > 0 else ghost_idx[:0]
				keep_all = np.concatenate([real_idx, keep_g])
				mask_out = np.concatenate([
					np.ones(len(real_idx), dtype=bool),
					np.zeros(len(keep_g), dtype=bool),
				])
				return xg[keep_all], mask_out, emp_ratio
			keep_all = np.concatenate([real_idx, ghost_idx])
			mask_out = np.concatenate([
				np.ones(len(real_idx), dtype=bool),
				np.zeros(len(ghost_idx), dtype=bool),
			])
			return xg[keep_all], mask_out, emp_ratio

		N_ref = N_target if N_target is not None else N
		Volume, _, _, L_metric, _, _ = compute_warped_expected_spacing(
			N_ref,
			lat_range,
			lon_range,
			[d_low, d_high],
			time_range,
			use_time=use_time,
			scale_time=scale_time,
			depth_boost=depth_boost,
			use_global=use_global,
			r_min=r_min,
			r_max=r_max,
			earth_radius=a,
			use_spherical=use_spherical
		)

		L_metric *= max(vol_frac, 1e-6) ** (1.0 / dim)

		spatial_buffer_m = L_metric * buffer_scale
		(pLat_min, pLat_max), (pLon_min, pLon_max) = get_ellipsoid_paddings(
			lat_range[0], lat_range[1], spatial_buffer_m
		)
		max_pLon = max(pLon_min, pLon_max)
		pad_depth = (L_metric * buffer_scale) / max(depth_boost, 1e-3)

		if use_global:
			expanded_lat = [-90.0, 90.0]
			expanded_lon = [-180.0, 180.0]
			dlon_exp = 360.0
		else:
			expanded_lat = [max(-90.0, lat_range[0] - pLat_min), min(90.0, lat_range[1] + pLat_max)]
			dlon_orig = dlon_diff(lon_range)
			dlon_exp = min(360.0, dlon_orig + 2.0 * max_pLon)
			expanded_lon = [lon_range[0] - max_pLon, lon_range[0] - max_pLon + dlon_exp]

		expanded_depth = [d_low - pad_depth, d_high + pad_depth]
		expanded_time = (time_range + (L_metric * buffer_scale) / scale_time) if use_time else None

		r_min_exp, r_max_exp = compute_ellipsoid_r_bounds(
			expanded_lat, expanded_depth, use_global=use_global, use_spherical=use_spherical
		)
		Volume_expanded, _, _, _, _, _ = compute_warped_expected_spacing(
			N_ref,
			expanded_lat,
			expanded_lon,
			expanded_depth,
			expanded_time,
			use_time=use_time,
			scale_time=scale_time,
			depth_boost=depth_boost,
			use_global=use_global,
			r_min=r_min_exp,
			r_max=r_max_exp,
			earth_radius=a,
			use_spherical=use_spherical
		)
		vol_ratio = max(Volume_expanded / max(Volume, 1e-12), 1.0)
		if depth_floor_fn is not None:
			n_draw = int(np.ceil((N * vol_ratio / max(vol_frac, 0.02)) * 1.10))
		else:
			n_draw = int(np.ceil(N * vol_ratio * 1.10))

		for attempt in range(3):
			x_grid = _sample_sobol_box(
				n_draw, expanded_lat, expanded_lon, dlon_exp, expanded_depth, expanded_time, use_global
			)

			if not use_global:
				lons_wrapped = (x_grid[:, 1] + 180.0) % 360.0 - 180.0
				mask_points = (
					(x_grid[:, 0] >= lat_range[0])
					& (x_grid[:, 0] <= lat_range[1])
					& is_in_lon_range(lons_wrapped, lon_range[0], lon_range[1])
					& (x_grid[:, 2] >= d_low)
					& (x_grid[:, 2] <= d_high)
				)
			else:
				mask_points = (x_grid[:, 2] >= d_low) & (x_grid[:, 2] <= d_high)

			if use_time:
				mask_points = mask_points & (x_grid[:, 3] >= -time_range) & (x_grid[:, 3] <= time_range)

			if depth_floor_fn is None:
				n_real = int(mask_points.sum())
				if n_real >= N or attempt == 2 or len(x_grid) >= 2**22:
					return _thin_ghosts(x_grid, mask_points, ~mask_points, N_target)
				kept_frac = max(n_real / max(len(x_grid), 1), 0.02)
				n_draw = int(np.ceil((N / kept_frac) * 1.15))
				continue

			# Curved depth floor: keep a pad_depth repulsion cushion below z_floor, drop empty deep mantle
			z_floor = eval_depth_floor_m(x_grid, depth_floor_fn)
			z_min_local = np.maximum(d_low, z_floor)
			real_mask = mask_points & (x_grid[:, 2] >= z_min_local)
			shell_mask = x_grid[:, 2] >= (z_min_local - pad_depth)

			n_real = int(real_mask.sum())
			if n_real >= N or attempt == 2 or len(x_grid) >= 2**22:
				return _thin_ghosts(x_grid, real_mask, shell_mask & (~real_mask), N_target)

			kept_frac = max(n_real / max(len(x_grid), 1), 0.02)
			n_draw = int(np.ceil((N / kept_frac) * 1.15))

	else:
		dlon_b = 360.0 if use_global else dlon_diff(lon_range)
		n_draw = int(np.ceil((N / max(vol_frac, 0.02)) * 1.10)) if depth_floor_fn is not None else N

		for attempt in range(3):
			x_grid = _sample_sobol_box(
				n_draw, lat_range, lon_range, dlon_b, [d_low, d_high], time_range, use_global
			)
			if depth_floor_fn is None:
				if exact_n:
					x_grid = x_grid[:N]
				return x_grid, np.ones(len(x_grid), dtype=bool), 1.0

			z_floor = eval_depth_floor_m(x_grid, depth_floor_fn)
			z_min_local = np.maximum(d_low, z_floor)
			keep = (x_grid[:, 2] >= z_min_local) & (x_grid[:, 2] <= d_high)
			n_keep = int(keep.sum())

			if n_keep >= N or len(x_grid) >= 2**22:
				break

			kept_frac = max(n_keep / max(len(x_grid), 1), 0.02)
			n_draw = int(np.ceil((N / kept_frac) * 1.15))

		x_kept = x_grid[keep]
		if exact_n:
			x_kept = x_kept[:N]
		return x_kept, np.ones(len(x_kept), dtype=bool), 1.0
 


def farthest_point_sampling(
	points_candidates,
	target_N,
	scale_time=None,
	depth_boost=1.0,
	mask_candidates=None,
	use_spherical=False,
	device="cpu",
):
	pts_w = get_warped_metric_space(
		points_candidates,
		depth_boost=depth_boost,
		scale_t=scale_time,
		use_spherical=use_spherical,
	)
	pts_w = np.ascontiguousarray(pts_w - pts_w.mean(axis=0, keepdims=True), dtype=np.float64)
	N, D = pts_w.shape

	if target_N <= 0:
		return points_candidates[:0].copy()

	mask_np = None
	if mask_candidates is None:
		if target_N >= N:
			return points_candidates.copy()
	else:
		mask_np = np.asarray(mask_candidates, dtype=bool)
		assert len(mask_np) == N
		n_real = int(mask_np.sum())
		assert n_real >= target_N
		if n_real == target_N:
			return points_candidates[mask_np].copy()

	# --- Exact GPU Greedy FPS (float64) ---
	if str(device).startswith("cuda") and torch.cuda.is_available():
		points = torch.as_tensor(pts_w, device=device, dtype=torch.float64)
		distance = torch.full((N,), float("inf"), device=device, dtype=torch.float64)

		if mask_np is not None:
			mask = torch.as_tensor(mask_np, device=device, dtype=torch.bool)
			boundary_indices = torch.where(~mask)[0]
			real_indices = torch.where(mask)[0]
		else:
			boundary_indices = None
			real_indices = None

		if boundary_indices is not None and len(boundary_indices) > 0:
			for i in range(0, len(boundary_indices), 500):
				batch = boundary_indices[i : i + 500]
				dists = torch.cdist(
					points[batch], points, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
				) ** 2
				distance = torch.minimum(distance, torch.min(dists, dim=0)[0])
			distance[boundary_indices] = -1.0
			farthest = int(torch.argmax(distance).item())
		elif real_indices is not None:
			centroid = points[real_indices].mean(0, keepdim=True)
			farthest = int(real_indices[torch.argmin(torch.sum((points[real_indices] - centroid) ** 2, dim=1))].item())
		else:
			centroid = points.mean(0, keepdim=True)
			farthest = int(torch.argmin(torch.sum((points - centroid) ** 2, dim=1)).item())

		collected = torch.empty(target_N, device=device, dtype=torch.long)
		for cnt_found in range(target_N):
			collected[cnt_found] = farthest
			diff = points - points[farthest]
			distance = torch.minimum(distance, torch.sum(diff * diff, dim=-1))
			distance[farthest] = -1.0
			if cnt_found + 1 < target_N:
				farthest = int(torch.argmax(distance).item())

		return points_candidates[collected.cpu().numpy()]

	# --- Exact CPU Two-Phase Greedy FPS (exact global -> spatial-hash lazy max-heap) ---
	dist2 = np.full(N, np.inf, dtype=np.float64)
	picked = np.zeros(N, dtype=bool)

	if mask_np is not None:
		b_idx = np.flatnonzero(~mask_np)
		r_idx = np.flatnonzero(mask_np)
		if len(b_idx) > 0:
			d_b, _ = cKDTree(pts_w[b_idx]).query(pts_w[r_idx], k=1, workers=-1)
			dist2[r_idx] = d_b ** 2
			dist2[b_idx] = -1.0
			picked[b_idx] = True
			first = int(r_idx[np.argmax(dist2[r_idx])])
		else:
			c0 = pts_w[r_idx].mean(axis=0)
			first = int(r_idx[np.argmin(np.sum((pts_w[r_idx] - c0) ** 2, axis=1))])
	else:
		c0 = pts_w.mean(axis=0)
		first = int(np.argmin(np.sum((pts_w - c0) ** 2, axis=1)))

	# cell_size only tunes the Phase 1 -> Phase 2 handoff; it never affects exactness
	c_poisson = 0.5490 if D == 3 else (0.6122 if D == 4 else 0.55)
	pool_idx = np.flatnonzero(mask_np) if mask_np is not None else np.arange(N)
	sub_n = min(len(pool_idx), 4096)
	rng = np.random.default_rng(0)
	sub_idx = rng.choice(pool_idx, size=sub_n, replace=False) if len(pool_idx) > sub_n else pool_idx
	d_sub, _ = cKDTree(pts_w[sub_idx]).query(pts_w[sub_idx], k=2, workers=-1)
	L_cand = float(np.median(d_sub[:, 1]))

	can_use_hash = False
	if np.isfinite(L_cand) and L_cand > 0.0 and D <= 4:
		L_spacing = (L_cand / c_poisson) * ((sub_n / max(target_N, 1)) ** (1.0 / D))
		cell_size = max(1.5 * L_spacing, 1e-6)
		cell_size2 = cell_size * cell_size
		mins = pts_w.min(axis=0)
		maxs = pts_w.max(axis=0)
		span_cells = np.floor((maxs - mins) / cell_size) + 3.0
		if np.all(np.isfinite(span_cells)) and float(np.prod(span_cells)) <= 1e12:
			can_use_hash = True

	collected = np.empty(target_N, dtype=np.int64)
	collected[0] = first
	picked[first] = True
	dist2[first] = -1.0
	last = first
	cnt = 1

	# Phase 1: exact global argmax while max(dist2) >= cell_size^2
	use_phase2 = False
	while cnt < target_N:
		diff = pts_w - pts_w[last]
		d2 = np.einsum("ij,ij->i", diff, diff)
		np.minimum(dist2, d2, out=dist2)
		nxt = int(np.argmax(dist2))
		if can_use_hash and float(dist2[nxt]) < 0.999 * cell_size2:
			use_phase2 = True
			break
		collected[cnt] = nxt
		picked[nxt] = True
		dist2[nxt] = -1.0
		last = nxt
		cnt += 1

	if not use_phase2:
		return points_candidates[collected]

	# Phase 2: exact spatial-hash lazy max-heap (every remaining dist2 < cell_size^2)
	coords = np.floor((pts_w - mins) / cell_size).astype(np.int64) + 1
	dims = coords.max(axis=0) + 2
	n_cells = math.prod(dims.tolist())
	if n_cells > 10**12:
		while cnt < target_N:
			collected[cnt] = nxt
			picked[nxt] = True
			dist2[nxt] = -1.0
			if cnt + 1 < target_N:
				diff = pts_w - pts_w[nxt]
				d2 = np.einsum("ij,ij->i", diff, diff)
				np.minimum(dist2, d2, out=dist2)
				nxt = int(np.argmax(dist2))
			cnt += 1
		return points_candidates[collected]

	strides = np.ones(D, dtype=np.int64)
	for d in range(D - 2, -1, -1):
		strides[d] = strides[d + 1] * dims[d + 1]

	cell_keys = coords @ strides
	order = np.argsort(cell_keys, kind="mergesort")
	pts_s = np.ascontiguousarray(pts_w[order])
	keys_s = cell_keys[order]
	dist2_s = dist2[order].copy()
	picked_s = picked[order].copy()

	uniq_keys, cell_starts, cell_counts = np.unique(keys_s, return_index=True, return_counts=True)
	use_flat = n_cells <= 2_000_000
	if use_flat:
		b_start = np.zeros(n_cells, dtype=np.int64)
		b_end = np.zeros(n_cells, dtype=np.int64)
		b_start[uniq_keys] = cell_starts
		b_end[uniq_keys] = cell_starts + cell_counts
	else:
		cell_map = dict(zip(uniq_keys.tolist(), zip(cell_starts.tolist(), (cell_starts + cell_counts).tolist())))

	grid_ranges = [np.array([-1, 0, 1], dtype=np.int64)] * D
	offsets_nd = np.stack(np.meshgrid(*grid_ranges, indexing="ij"), axis=-1).reshape(-1, D)
	key_offsets = (offsets_nd @ strides).tolist()

	valid_init = np.flatnonzero(~picked_s)
	heap = list(zip((-dist2_s[valid_init]).tolist(), valid_init.tolist()))
	heapq.heapify(heap)

	def _update_neighborhood(idx_pt):
		pt = pts_s[idx_pt]
		base_key = int(keys_s[idx_pt])
		for off in key_offsets:
			k = base_key + off
			s, e = (b_start[k], b_end[k]) if use_flat else cell_map.get(k, (0, 0))
			if e > s:
				diff_c = pts_s[s:e] - pt
				d2_c = np.einsum("ij,ij->i", diff_c, diff_c)
				better = (d2_c < dist2_s[s:e]) & (~picked_s[s:e])
				if np.any(better):
					rel = np.flatnonzero(better)
					abs_idx = rel + s
					new_d2 = d2_c[rel]
					dist2_s[abs_idx] = new_d2
					for u_i, val in zip(abs_idx.tolist(), new_d2.tolist()):
						heapq.heappush(heap, (-val, u_i))

	while cnt < target_N and heap:
		neg_d, u = heapq.heappop(heap)
		if picked_s[u]:
			continue
		cur_d = dist2_s[u]
		if -neg_d != cur_d:
			continue
		collected[cnt] = order[u]
		picked_s[u] = True
		dist2_s[u] = -1.0
		_update_neighborhood(u)
		cnt += 1

	return points_candidates[collected]


def estimate_spacetime_kernels_jacobian(
	probe_lla,
	sta_locs_,
	trv_fn,
	ftrns1,
	ftrns2,
	depth_range,
	k_nearest=15,
	min_stations=4,
	max_sta_dist_m=None,
	min_resolution_floor_m=250.0,
	scale_bounds=None,
	noise_kwargs=None,
	beta_scale=1.5,
	max_batch_size=65536,
	use_autograd=False,
	use_spherical=False,
	use_pooling=True,
	device="cpu",
):
	"""
	Scale-invariant 4x4 hypocenter Jacobian resolution estimator.
	Supports both single-pass PyTorch autograd (`use_autograd=True` for neural `trv_fn`)
	and 6-point central finite differences in local ENU meters (`use_autograd=False`).
	"""
	noise_kwargs = {} if noise_kwargs is None else dict(noise_kwargs)
	sigma_pick_floor = float(noise_kwargs.get("sigma_pick", 0.18))

	a = 6371e3 if use_spherical else 6378137.0
	b = 6371e3 if use_spherical else 6356752.314245
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	if use_pooling == True:
		sta_locs = pool_colocated_stations(sta_locs_, use_spherical=use_spherical)
	else:
		sta_locs = sta_locs_

	N = len(probe_lla)
	K = min(k_nearest, len(sta_locs))

	sta_ecef = lla2ecef(sta_locs, e=e_ecc, a=a)
	probe_ecef = lla2ecef(probe_lla, e=e_ecc, a=a)
	sta_tree = cKDTree(sta_ecef)

	# --- 1. Self-calibrate physical bounds & FD step sizes from network & depth geometry ---
	if scale_bounds is not None:
		sigma_xy_min, sigma_xy_max = scale_bounds["sigma_xy"]
		sigma_z_min, sigma_z_max = scale_bounds["sigma_z"]
		sigma_t_min, sigma_t_max = scale_bounds["sigma_t"]
	else:
		k_ref = min(min_stations, len(sta_locs))
		if len(sta_locs) > 1:
			sta_nn_all, _ = sta_tree.query(sta_ecef, k=max(k_ref, 2), workers=-1)
			sta_nnk = sta_nn_all[:, k_ref - 1]
			d_fine = float(np.quantile(sta_nnk, 0.05))
			d_coarse = float(np.quantile(sta_nnk, 0.85))
		else:
			d_fine, d_coarse = 10.0e3, 50.0e3

		sigma_xy_min = max(min_resolution_floor_m, 0.15 * d_fine)
		sigma_xy_max = max(sigma_xy_min * 4.0, 1.5 * d_coarse)

		depth_span = float(abs(depth_range[1] - depth_range[0]))
		sigma_z_min = max(min_resolution_floor_m, min(0.15 * d_fine, 0.05 * depth_span))
		sigma_z_max = max(sigma_z_min * 2.0, min(0.5 * depth_span, sigma_xy_max))

		vp_ref = 6000.0
		sigma_t_min = max(sigma_pick_floor, sigma_xy_min / vp_ref)
		sigma_t_max = max(sigma_t_min * 4.0, sigma_xy_max / vp_ref)

	# --- 2. Query distance-guarded, azimuthally stratified K stations ---
	east_ecef, north_ecef, _ = build_local_enu_basis(probe_ecef, a=a, b=b)
	K_pool = min(len(sta_locs), max(K * 4, 64))
	dists_pool, sta_pool = sta_tree.query(probe_ecef, k=K_pool, workers=-1)
	if K_pool == 1:
		dists_pool = dists_pool[:, None]
		sta_pool = sta_pool[:, None]

	if K_pool > K:
		n_near = min(min_stations, K)
		n_sec = K - n_near

		selected = np.zeros((N, K_pool), dtype=bool)
		selected[:, :n_near] = True

		if n_sec > 0:
			max_az_dist = 3.0 * dists_pool[:, n_near - 1 : n_near]
			if max_sta_dist_m is not None:
				max_az_dist = np.minimum(max_az_dist, float(max_sta_dist_m))

			rel_vec = sta_ecef[sta_pool[:, n_near:]] - probe_ecef[:, None, :]
			e_comp = np.einsum("nki,ni->nk", rel_vec, east_ecef)
			n_comp = np.einsum("nki,ni->nk", rel_vec, north_ecef)
			az = (np.arctan2(e_comp, n_comp) + 2.0 * np.pi) % (2.0 * np.pi)
			sec_id = np.floor(az / (2.0 * np.pi / n_sec)).astype(np.int32) % n_sec

			rem_dists = dists_pool[:, n_near:]
			within_guard = rem_dists <= max_az_dist

			row_arange = np.arange(N)
			for s in range(n_sec):
				in_s = np.where((sec_id == s) & within_guard, rem_dists, np.inf)
				best_col = np.argmin(in_s, axis=1)
				has_s = np.isfinite(in_s[row_arange, best_col])
				selected[has_s, n_near + best_col[has_s]] = True

		n_picked = selected.sum(axis=1)
		for idx in np.where(n_picked < K)[0]:
			unpicked = np.where(~selected[idx])[0]
			selected[idx, unpicked[: K - n_picked[idx]]] = True

		sel_rows, sel_cols = np.where(selected)
		order = np.lexsort((sel_cols, sel_rows))
		sel_cols = sel_cols[order].reshape(N, K)
		dists_m = np.take_along_axis(dists_pool, sel_cols, axis=1)
		sta_idx = np.take_along_axis(sta_pool, sel_cols, axis=1)
	else:
		dists_m = dists_pool
		sta_idx = sta_pool

	valid_pair = np.ones_like(dists_m, dtype=bool) if max_sta_dist_m is None else (dists_m <= max_sta_dist_m)
	p_ids, k_ids = np.where(valid_pair)
	s_ids = sta_idx[p_ids, k_ids]
	M = len(p_ids)

	sta_pairs = sta_locs[s_ids]
	src_pairs = probe_lla[p_ids]

	# --- 3. Travel times & ENU slowness Jacobians (Autograd OR Central FD) ---
	if use_autograd:
		tp_0, ts_0, jp_enu, js_enu = _eval_trv_and_enu_grad_autograd(
			trv_fn,
			sta_pairs,
			src_pairs,
			device=device,
			max_batch_size=max_batch_size,
			use_spherical=use_spherical,
		)
		Jp = np.column_stack([jp_enu, np.ones(M, dtype=np.float64)])
		Js = np.column_stack([js_enu, np.ones(M, dtype=np.float64)])
	else:
		eps_xy_m = float(np.clip(0.02 * sigma_xy_min, 5.0, 500.0))
		eps_z_m = float(np.clip(0.02 * sigma_z_min, 5.0, 500.0))

		def shift_horz(delta_ecef):
			lla_s = ecef2lla(probe_ecef + delta_ecef, e=e_ecc, a=a)
			lla_s[:, 2] = probe_lla[:, 2]
			return lla_s

		src_ep = shift_horz(+eps_xy_m * east_ecef)
		src_em = shift_horz(-eps_xy_m * east_ecef)
		src_np = shift_horz(+eps_xy_m * north_ecef)
		src_nm = shift_horz(-eps_xy_m * north_ecef)

		d_lo, d_hi = float(min(depth_range)), float(max(depth_range))
		z_hi = np.minimum(probe_lla[:, 2] + eps_z_m, d_hi)
		z_lo = np.maximum(probe_lla[:, 2] - eps_z_m, d_lo)
		dz_span = z_hi - z_lo

		src_zp = probe_lla.copy()
		src_zp[:, 2] = z_hi
		src_zm = probe_lla.copy()
		src_zm[:, 2] = z_lo

		sta_stacked = np.tile(sta_pairs, (6, 1))
		src_stacked = np.vstack([
			src_ep[p_ids], src_em[p_ids],
			src_np[p_ids], src_nm[p_ids],
			src_zp[p_ids], src_zm[p_ids],
		])

		tp_all, ts_all = _eval_trv_pairs(
			trv_fn, sta_stacked, src_stacked, device, max_batch_size=max_batch_size
		)
		tp_ep, tp_em, tp_np, tp_nm, tp_zp, tp_zm = tp_all.reshape(6, M)
		ts_ep, ts_em, ts_np, ts_nm, ts_zp, ts_zm = ts_all.reshape(6, M)

		inv_2xy = 1.0 / (2.0 * eps_xy_m)
		inv_dz = 1.0 / np.maximum(dz_span[p_ids], 1e-6)

		Jp = np.stack([(tp_ep - tp_em) * inv_2xy, (tp_np - tp_nm) * inv_2xy, (tp_zp - tp_zm) * inv_dz, np.ones_like(tp_ep)], axis=1)
		Js = np.stack([(ts_ep - ts_em) * inv_2xy, (ts_np - ts_nm) * inv_2xy, (ts_zp - ts_zm) * inv_dz, np.ones_like(ts_ep)], axis=1)

		tp_0 = 0.5 * (tp_ep + tp_em)
		ts_0 = 0.5 * (ts_ep + ts_em)


	# --- 4. Fisher Information & 4x4 Cramér-Rao Covariance ---
	sig_p = compute_expected_pick_sigma(tp_0, is_s=False, **noise_kwargs)
	sig_s = compute_expected_pick_sigma(ts_0, is_s=True, **noise_kwargs)
	# wp = 1.0 / (sig_p**2)
	# ws = 1.0 / (sig_s**2)

	ok_p = np.isfinite(tp_0) & np.all(np.isfinite(Jp), axis=1)
	ok_s = np.isfinite(ts_0) & np.all(np.isfinite(Js), axis=1)
	wp = np.where(ok_p, 1.0 / (np.where(ok_p, sig_p, 1.0) ** 2), 0.0)
	ws = np.where(ok_s, 1.0 / (np.where(ok_s, sig_s, 1.0) ** 2), 0.0)
	Jp = np.where(ok_p[:, None], Jp, 0.0)
	Js = np.where(ok_s[:, None], Js, 0.0)

	H = np.zeros((N, 16), dtype=np.float64)
	if M > 0:
		contrib = (
			wp[:, None, None] * (Jp[:, :, None] * Jp[:, None, :])
			+ ws[:, None, None] * (Js[:, :, None] * Js[:, None, :])
		).reshape(M, 16)
		counts = np.bincount(p_ids, minlength=N)
		nonempty = counts > 0
		starts = np.cumsum(counts[nonempty]) - counts[nonempty]
		H[nonempty] = np.add.reduceat(contrib, starts, axis=0)
	H = H.reshape(N, 4, 4)

	# prior_prec = np.diag([1.0 / sigma_xy_max**2, 1.0 / sigma_xy_max**2, 1.0 / sigma_z_max**2, 1.0 / sigma_t_max**2])
	# cov = np.linalg.inv(H + prior_prec[None, :, :])

	s_vec = np.array([sigma_xy_max, sigma_xy_max, sigma_z_max, sigma_t_max], dtype=np.float64)
	scale_mat = s_vec[:, None] * s_vec[None, :]
	H_scaled = H * scale_mat[None, :, :]
	cov = np.linalg.inv(H_scaled + np.eye(4, dtype=np.float64)[None, :, :]) * scale_mat[None, :, :]

	eigvals_xy = np.linalg.eigvalsh(cov[:, :2, :2])
	sigma_xy = np.clip(beta_scale * np.sqrt(np.maximum(eigvals_xy[:, 1], 0.0)), sigma_xy_min, sigma_xy_max)
	sigma_z = np.clip(beta_scale * np.sqrt(np.maximum(cov[:, 2, 2], 0.0)), sigma_z_min, sigma_z_max)
	sigma_t = np.clip(beta_scale * np.sqrt(np.maximum(cov[:, 3, 3], 0.0)), sigma_t_min, sigma_t_max)

	# n_valid = valid_pair.sum(axis=1)
	n_valid = np.bincount(p_ids[ok_p | ok_s], minlength=N) if M > 0 else np.zeros(N)


	valid_mask = n_valid >= min_stations
	d_kth = dists_m[:, min(min_stations - 1, K - 1)]

	sigma_xy[~valid_mask] = sigma_xy_max
	sigma_z[~valid_mask] = sigma_z_max
	sigma_t[~valid_mask] = sigma_t_max

	return {
		"sigma_xy": sigma_xy,
		"sigma_z": sigma_z,
		"sigma_t": sigma_t,
		"d_kth": d_kth,
		"valid_mask": valid_mask,
		"scale_bounds": {
			"sigma_xy": (sigma_xy_min, sigma_xy_max),
			"sigma_z": (sigma_z_min, sigma_z_max),
			"sigma_t": (sigma_t_min, sigma_t_max),
		},
	}


# seed_tree.query_pairs(2.0 * env_radius_m, output_type="ndarray") + csr_matrix

def sample_adaptive_uniform_probes(
	sta_locs,
	lat_range,
	lon_range,
	depth_range,
	trv_fn,
	ftrns1,
	ftrns2,
	noise_kwargs=None,
	refine_quantile=0.25,
	min_dynamic_ratio=0.80,
	n_pass1=None,
	n_pass2=None,
	n_pass_bounds=(8192, 32768),
	k_nearest=15,
	min_stations=4,
	max_sta_dist_m=None,
	min_resolution_floor_m=250.0,
	beta_scale=1.5,
	max_batch_size=65536,
	use_autograd=False,
	use_global=False,
	use_spherical=False,
	use_pooling=True,
	max_clusters=25,
	device="cpu",
	depth_floor_fn=None
):
	"""
	Scale-invariant 2-pass uniform Sobol probe sampling:
	  Pass 1: Full-domain `regular_sobolov` sized to coarse network spacing.
	  Pass 2: Diffuse per-cluster `regular_sobolov` clouds around high-resolution
			  pockets (using pooled station spacing to avoid tight polka-dot disks).
	"""
	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	sta_eff = pool_colocated_stations(sta_locs, use_spherical=use_spherical) if use_pooling else sta_locs
	sta_ecef = lla2ecef(sta_eff, e=e_ecc, a=a)

	k_ref = min(min_stations, len(sta_eff))
	if k_ref > 1:
		d_sta_all, _ = cKDTree(sta_ecef).query(sta_ecef, k=k_ref)
		sta_spacing = d_sta_all[:, -1]
		w_coarse = float(np.quantile(sta_spacing, 0.80))
	else:
		sta_spacing = np.array([45.0e3])
		w_coarse = 45.0e3

	if n_pass1 is None:
		n_pass1, _, _ = estimate_spatial_volume_budget(
			W_phys_min=max(w_coarse, min_resolution_floor_m),
			lat_range=lat_range,
			lon_range=lon_range,
			depth_range=depth_range,
			N_max=n_pass_bounds[1],
			N_min=n_pass_bounds[0],
			use_global=use_global,
			use_spherical=use_spherical,
		)

	jac_kwargs = dict(
		depth_range=depth_range,
		k_nearest=k_nearest,
		min_stations=min_stations,
		max_sta_dist_m=max_sta_dist_m,
		min_resolution_floor_m=min_resolution_floor_m,
		noise_kwargs=noise_kwargs,
		beta_scale=beta_scale,
		max_batch_size=max_batch_size,
		use_autograd=use_autograd,
		use_spherical=use_spherical,
		use_pooling=use_pooling,
		device=device,
	)

	# --- Pass 1: Full-domain `regular_sobolov` ---
	probes_1, _, _ = regular_sobolov(
		N=n_pass1,
		lat_range=lat_range,
		lon_range=lon_range,
		depth_range=depth_range,
		use_time=False,
		use_global=use_global,
		buffer_scale=0.0,
		use_spherical=use_spherical,
		depth_floor_fn=depth_floor_fn
	)
	res_1 = estimate_spacetime_kernels_jacobian(
		probes_1, sta_locs, trv_fn, ftrns1, ftrns2, **jac_kwargs
	)

	valid_1 = res_1["valid_mask"]
	if np.sum(valid_1) < 10:
		return probes_1, res_1

	sig_valid = res_1["sigma_xy"][valid_1]
	q_thresh = float(np.quantile(sig_valid, refine_quantile))
	sig_median = float(np.median(sig_valid))

	if q_thresh >= min_dynamic_ratio * sig_median and len(sta_eff) < 20:
		return probes_1, res_1

	fine_probes_1 = probes_1[valid_1 & (res_1["sigma_xy"] <= q_thresh)]
	if len(sta_eff) >= 4:
		sta_q_thresh = float(np.quantile(sta_spacing, refine_quantile))
		dense_sta = sta_eff[sta_spacing <= sta_q_thresh]
	else:
		dense_sta = np.empty((0, 3))

	seeds = np.vstack([p for p in [fine_probes_1, dense_sta] if len(p) > 0])
	if len(seeds) == 0:
		return probes_1, res_1

	# --- Pass 2: Diffuse clustered `regular_sobolov` clouds around fine regions ---
	seed_ecef = lla2ecef(seeds, e=e_ecc, a=a)
	seed_tree = cKDTree(seed_ecef)

	r_min, r_max = compute_ellipsoid_r_bounds(
		lat_range, depth_range, use_global=use_global, use_spherical=use_spherical
	)

	# Compute Pass 1 characteristic probe spacing so Pass 2 always bridges gaps between Pass 1 probes
	_, _, _, L_pass1, _, _ = compute_warped_expected_spacing(
		len(probes_1), lat_range, lon_range, depth_range,
		use_time=False, use_global=use_global, r_min=r_min, r_max=r_max, earth_radius=a, use_spherical=use_spherical
	)
	env_radius_m = max(3.5 * q_thresh, 1.5 * w_coarse, 1.5 * L_pass1, min_resolution_floor_m)

	# adj = seed_tree.sparse_distance_matrix(seed_tree, max_distance=2.0 * env_radius_m)
	# n_clusters, cluster_ids = connected_components(adj, directed=False)
	n_clusters, cluster_ids = _fast_ecefs_connected_components(seed_ecef, 2.0 * env_radius_m)

	if n_clusters > max_clusters:
		counts = np.bincount(cluster_ids)
		top_cids = np.argsort(-counts)[:max_clusters]
	else:
		top_cids = np.arange(n_clusters)

	cluster_specs = []
	total_target_p2 = 0
	for cid in top_cids:
		c_seeds = seeds[cluster_ids == cid]
		lat_min_s, lat_max_s = float(c_seeds[:, 0].min()), float(c_seeds[:, 0].max())
		(pLat_min, pLat_max), (pLon_min, pLon_max) = get_ellipsoid_paddings(
			lat_min_s, lat_max_s, env_radius_m
		)
		max_pLon = max(pLon_min, pLon_max)

		if use_global:
			# Clamp away from +/-90 deg coordinate singularity
			lat_sub = [max(-88.5, lat_min_s - pLat_min), min(88.5, lat_max_s + pLat_max)]
		else:
			lat_sub = [max(lat_range[0], lat_min_s - pLat_min), min(lat_range[1], lat_max_s + pLat_max)]

		# Circular mean + wrapped angular span (handles antimeridian crossings cleanly)
		lon_rad = np.deg2rad(c_seeds[:, 1])
		mean_lon = np.rad2deg(np.arctan2(np.mean(np.sin(lon_rad)), np.mean(np.cos(lon_rad))))
		ang_diffs = ((c_seeds[:, 1] - mean_lon + 180.0) % 360.0) - 180.0
		dlon_c = min(360.0, float(ang_diffs.max() - ang_diffs.min()) + 2.0 * max_pLon)
		lon_sub_start = ((mean_lon + float(ang_diffs.min()) - max_pLon + 180.0) % 360.0) - 180.0
		lon_sub = [lon_sub_start, lon_sub_start + dlon_c]

		n_c, _, _ = estimate_spatial_volume_budget(
			W_phys_min=max(q_thresh, min_resolution_floor_m),
			lat_range=lat_sub,
			lon_range=lon_sub,
			depth_range=depth_range,
			N_max=n_pass_bounds[1],
			N_min=max(512, n_pass_bounds[0] // max(len(top_cids), 1)),
			use_global=False,
			use_spherical=use_spherical,
		)
		cluster_specs.append((lat_sub, lon_sub, n_c))
		total_target_p2 += n_c

	budget_cap = n_pass2 if n_pass2 is not None else n_pass_bounds[1]
	scale_budget = min(1.0, budget_cap / max(total_target_p2, 1))

	probes_2_parts = []
	for lat_sub, lon_sub, n_c in cluster_specs:
		n_alloc = max(256, int(round(n_c * scale_budget)))
		# Draw directly across the smoothly padded cluster sub-box (no hard circular cookie-cutter)
		cand_c, _, _ = regular_sobolov(
			N=n_alloc,
			lat_range=lat_sub,
			lon_range=lon_sub,
			depth_range=depth_range,
			use_time=False,
			use_global=False,
			buffer_scale=0.0,
			use_spherical=use_spherical,
			depth_floor_fn=depth_floor_fn
		)
		if not use_global:
			lons_w = (cand_c[:, 1] + 180.0) % 360.0 - 180.0
			in_dom = (
				(cand_c[:, 0] >= lat_range[0]) & (cand_c[:, 0] <= lat_range[1])
				& is_in_lon_range(lons_w, lon_range[0], lon_range[1])
			)
			cand_c = cand_c[in_dom]

		if len(cand_c) > 0:
			probes_2_parts.append(cand_c)

	if len(probes_2_parts) == 0:
		return probes_1, res_1

	probes_2 = np.vstack(probes_2_parts)
	if len(probes_2) == 0:
		return probes_1, res_1

	res_2 = estimate_spacetime_kernels_jacobian(
		probes_2,
		sta_locs,
		trv_fn,
		ftrns1,
		ftrns2,
		scale_bounds=res_1["scale_bounds"],
		**jac_kwargs,
	)

	all_probes = np.vstack([probes_1, probes_2])
	merged_res = {
		k: np.concatenate([res_1[k], res_2[k]], axis=0)
		for k in res_1
		if k != "scale_bounds"
	}
	merged_res["scale_bounds"] = res_1["scale_bounds"]
	return all_probes, merged_res


def smooth_probe_resolution_field(
	probes_lla,
	jac_res,
	lat_range,
	lon_range,
	depth_range,
	n_grid=None,
	grid_mult=2,
	k_smooth=8,
	use_global=False,
	use_spherical=False,
	depth_floor_fn=None,
):
	"""
	Projects raw 2-pass probe estimates onto a clean, quasi-uniform Sobol field
	using distance-weighted geometric averaging over the k_smooth nearest probes
	in 3D ECEF, eliminating single-point Jacobian spikes while preserving sharp
	regional resolution boundaries.
	"""
	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	if n_grid is None:
		n_grid = max(int(grid_mult * len(probes_lla)), 8192)

	grid_lla, _, _ = regular_sobolov(
		N=n_grid,
		lat_range=lat_range,
		lon_range=lon_range,
		depth_range=depth_range,
		use_time=False,
		use_global=use_global,
		buffer_scale=0.0,
		use_spherical=use_spherical,
		depth_floor_fn=depth_floor_fn
	)

	probe_ecef = lla2ecef(probes_lla, e=e_ecc, a=a)
	grid_ecef = lla2ecef(grid_lla, e=e_ecc, a=a)

	k_eff = min(k_smooth, len(probes_lla))
	dists, idx = cKDTree(probe_ecef).query(grid_ecef, k=k_eff)
	if k_eff == 1:
		dists = dists[:, None]
		idx = idx[:, None]

	# Inverse-distance weights with characteristic softening (median NN distance)
	d_scale = max(float(np.median(dists[:, 0])), 1.0)
	w = 1.0 / (dists + 0.5 * d_scale)
	w /= w.sum(axis=1, keepdims=True)

	smoothed = {"scale_bounds": jac_res["scale_bounds"]}
	for key in ("sigma_xy", "sigma_z", "sigma_t"):
		vals = np.maximum(jac_res[key][idx], 1e-12)
		# Geometric (log-space) weighted average: invariant to scale & immune to single-point spikes
		smoothed[key] = np.exp(np.sum(w * np.log(vals), axis=1))

	smoothed["d_kth"] = np.sum(w * jac_res["d_kth"][idx], axis=1)
	smoothed["valid_mask"] = np.sum(w * jac_res["valid_mask"][idx].astype(np.float64), axis=1) >= 0.5
	return grid_lla, smoothed


def _fast_ecefs_connected_components(pts_ecef, radius):
	"""Cython-speed 3D connected components via query_pairs -> CSR (no dok_matrix overhead)."""
	n = len(pts_ecef)
	if n == 0:
		return 0, np.empty(0, dtype=np.int32)
	if n == 1:
		return 1, np.zeros(1, dtype=np.int32)

	pairs = cKDTree(pts_ecef).query_pairs(r=radius, output_type="ndarray")
	if len(pairs) == 0:
		return n, np.arange(n, dtype=np.int32)

	rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
	cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
	data = np.ones(len(rows), dtype=np.int8)
	adj = csr_matrix((data, (rows, cols)), shape=(n, n))
	return connected_components(adj, directed=False)


def partition_and_prune_resolution_levels(
	grid_lla,
	smoothed_res,
	lat_range,
	lon_range,
	depth_range,
	max_levels=3,
	single_level_quantile=0.5,  # NEW: controls "medium-res" summary when max_levels=1
	z_weight=0.35, # 0.5
	min_split_ratio=2.0,
	min_nodes_per_comp=16,
	min_vol_frac=0.01,
	use_global=False,
	use_spherical=False,
	depth_floor_fn=None
):
	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	N = len(grid_lla)
	sig_xy = np.asarray(smoothed_res["sigma_xy"], dtype=np.float64)
	sig_z = np.asarray(smoothed_res["sigma_z"], dtype=np.float64)
	sig_t = np.asarray(smoothed_res["sigma_t"], dtype=np.float64)

	sig_eff = (np.maximum(sig_xy, 1.0) ** (1.0 - z_weight)) * (np.maximum(sig_z, 1.0) ** z_weight)

	s_lo = float(np.quantile(sig_eff, 0.05))
	s_hi = float(np.quantile(sig_eff, 0.95))
	dyn_ratio = s_hi / max(s_lo, 1.0)

	if max_levels <= 1 or dyn_ratio < min_split_ratio:
		n_levels = 1
		thresholds = []
	elif max_levels == 2 or dyn_ratio < (min_split_ratio ** 2):
		n_levels = 2
		thresholds = [np.sqrt(s_lo * s_hi)]
	else:
		n_levels = 3
		thresholds = [s_lo * (dyn_ratio ** (1.0 / 3.0)), s_lo * (dyn_ratio ** (2.0 / 3.0))]

	level_ids = np.zeros(N, dtype=np.int32)
	for t in thresholds:
		level_ids += (sig_eff > t).astype(np.int32)

	r_min, r_max = compute_ellipsoid_r_bounds(
		lat_range, depth_range, use_global=use_global, use_spherical=use_spherical
	)
	_, _, _, L_grid, _, _ = compute_warped_expected_spacing(
		N, lat_range, lon_range, depth_range,
		use_time=False, use_global=use_global, r_min=r_min, r_max=r_max, earth_radius=a, use_spherical=use_spherical
	)
	# dlon = 2.0 * np.pi if use_global else np.deg2rad(abs(lon_range[1] - lon_range[0]))
	# dlon = np.deg2rad(dlon_diff(lon_range))
	# dlon = 2.0 * np.pi if use_global else np.deg2rad(dlon_diff(lon_range))
	# sin_diff = 2.0 if use_global else abs(
	# 	np.sin(np.deg2rad(lat_range[1])) - np.sin(np.deg2rad(lat_range[0]))
	# )

	# r_sq_mean = (r_max ** 2 + r_max * r_min + r_min ** 2) / 3.0
	# vol_total = dlon * sin_diff * abs(r_max - r_min) * r_sq_mean
	vol_total = compute_shell_volume_m3(lat_range, lon_range, depth_range, use_global=use_global, use_spherical=use_spherical)

	# vol_total = (a ** 2) * dlon * sin_diff * abs(r_max - r_min)
	# vol_per_sample = vol_total / max(N, 1)

	vol_frac = estimate_depth_floor_vol_frac(
		depth_floor_fn, lat_range, lon_range, depth_range,
		use_global=use_global, use_spherical=use_spherical,
	)
	vol_frac = max(vol_frac, 1e-6)
	vol_total *= vol_frac
	L_grid *= vol_frac ** (1.0 / 3.0)
	vol_per_sample = vol_total / max(N, 1)

	grid_ecef = lla2ecef(grid_lla, e=e_ecc, a=a)
	conn_radius = 2.2 * L_grid

	if n_levels > 1:
		for lvl in range(n_levels - 1):
			active_idx = np.where(level_ids <= lvl)[0]
			if len(active_idx) == 0:
				continue

			cell_vol = float(np.median((sig_xy[active_idx] ** 2) * sig_z[active_idx]))
			min_vol_lvl = max(min_nodes_per_comp * cell_vol, min_vol_frac * vol_total)
			min_samples_lvl = max(int(np.ceil(min_vol_lvl / vol_per_sample)), 4)

			_, comp_labels = _fast_ecefs_connected_components(grid_ecef[active_idx], conn_radius)
			comp_counts = np.bincount(comp_labels)

			small_comps = np.where(comp_counts < min_samples_lvl)[0]
			if len(small_comps) > 0:
				demote_mask = np.isin(comp_labels, small_comps)
				level_ids[active_idx[demote_mask]] = lvl + 1

		unique_lvls = np.unique(level_ids)
		if len(unique_lvls) < n_levels:
			remap = {old: new for new, old in enumerate(unique_lvls)}
			level_ids = np.array([remap[v] for v in level_ids], dtype=np.int32)
			n_levels = len(unique_lvls)

	if n_levels == 1:
		tier_names = ["coarse"]
	elif n_levels == 2:
		tier_names = ["fine", "coarse"]
	else:
		tier_names = ["fine", "medium", "coarse"]

	level_summaries = []
	refined_components = {}

	for lvl in range(n_levels):
		lvl_mask = np.ones(N, dtype=bool) if lvl == n_levels - 1 else (level_ids <= lvl)
		shell_mask = level_ids == lvl
		stats_mask = shell_mask if np.any(shell_mask) else lvl_mask

		if n_levels == 1:
			q = float(single_level_quantile)
			s_xy_rep = float(np.quantile(sig_xy[stats_mask], q))
			s_z_rep = float(np.quantile(sig_z[stats_mask], q))
			s_t_rep = float(np.quantile(sig_t[stats_mask], q))
		else:
			s_xy_rep = float(np.median(sig_xy[stats_mask]))
			s_z_rep = float(np.median(sig_z[stats_mask]))
			s_t_rep = float(np.median(sig_t[stats_mask]))

		# max_aspect = 5.0  # keeps sigma_xy / sigma_z <= 5 for stable 3D GNN labels
		# s_z_rep = max(s_z_rep, s_xy_rep / max_aspect)

		level_summaries.append({
			"level": lvl,
			"name": tier_names[lvl],
			"n_samples": int(np.sum(lvl_mask)),
			"volume_m3": float(np.sum(lvl_mask) * vol_per_sample),
			"sigma_xy_median": s_xy_rep,
			"sigma_z_median": s_z_rep,
			"sigma_t_median": s_t_rep,
			"sigma_xy_mean": float(np.mean(sig_xy[stats_mask])),
			"sigma_z_mean": float(np.mean(sig_z[stats_mask])),
			"sigma_t_mean": float(np.mean(sig_t[stats_mask])),
		})

		if lvl < n_levels - 1:
			active_idx = np.where(lvl_mask)[0]
			n_comp, comp_labels = _fast_ecefs_connected_components(grid_ecef[active_idx], conn_radius)

			comps_list = []
			for cid in range(n_comp):
				c_idx = active_idx[comp_labels == cid]
				c_lla = grid_lla[c_idx]
				c_shell = c_idx[level_ids[c_idx] == lvl]
				c_stat = c_shell if len(c_shell) > 0 else c_idx

				lon_rad = np.deg2rad(c_lla[:, 1])
				mean_lon = np.rad2deg(np.arctan2(np.mean(np.sin(lon_rad)), np.mean(np.cos(lon_rad))))
				ang_diffs = ((c_lla[:, 1] - mean_lon + 180.0) % 360.0) - 180.0
				c_lon_min = ((mean_lon + float(ang_diffs.min()) + 180.0) % 360.0) - 180.0
				c_lon_max = c_lon_min + float(ang_diffs.max() - ang_diffs.min())

				comps_list.append({
					"comp_id": int(cid),
					"probe_indices": c_idx,
					"n_samples": int(len(c_idx)),
					"volume_m3": float(len(c_idx) * vol_per_sample),
					"lat_range": [float(c_lla[:, 0].min()), float(c_lla[:, 0].max())],
					"lon_range": [float(c_lon_min), float(c_lon_max)],
					"depth_range": [float(c_lla[:, 2].min()), float(c_lla[:, 2].max())],
					"sigma_xy_median": float(np.median(sig_xy[c_stat])),
					"sigma_z_median": float(np.median(sig_z[c_stat])),
					"sigma_t_median": float(np.median(sig_t[c_stat])),
					"sigma_xy_mean": float(np.mean(sig_xy[c_stat])),
					"sigma_z_mean": float(np.mean(sig_z[c_stat])),
					"sigma_t_mean": float(np.mean(sig_t[c_stat])),
				})

			comps_list.sort(key=lambda d: -d["volume_m3"])
			refined_components[lvl] = comps_list

	return {
		"level_ids": level_ids,
		"n_levels": n_levels,
		"tier_names": tier_names,
		"thresholds": thresholds,
		"level_summaries": level_summaries,
		"refined_components": refined_components,
	}


def build_staggered_3d_grids_balanced(
	candidates_lla,
	target_N_per_parity,
	depth_boost=1.0,
	vol_ratio=1.0,
	lat_range=None,
	lon_range=None,
	depth_range=None,
	use_global=False,
	carve_tree=None,
	carve_tol_m=None,
	k_graph=12,
	n_relax_iters=40,
	t_init=0.45,
	device="cpu",
	use_spherical=False,
	depth_floor_fn=None,
	outer_lon_range=None,
):
	
	N_target_joint = 2 * target_N_per_parity
	N_expanded = max(int(round(N_target_joint * max(vol_ratio, 1.0))), N_target_joint)

	# 1. Pack expanded domain freely with FPS
	X_pool_exp = farthest_point_sampling(
		candidates_lla,
		target_N=N_expanded,
		scale_time=None,
		depth_boost=depth_boost,
		mask_candidates=None,
		use_spherical=use_spherical,
		device=device,
	)

	# 2. Drop exterior buffer points (box, carve region, and curved depth floor)
	in_box = np.ones(len(X_pool_exp), dtype=bool)
	if lat_range is not None and lon_range is not None and depth_range is not None:
		d_lo, d_hi = float(min(depth_range)), float(max(depth_range))
		if not use_global:
			lons_w = (X_pool_exp[:, 1] + 180.0) % 360.0 - 180.0
			in_box = (
				(X_pool_exp[:, 0] >= lat_range[0])
				& (X_pool_exp[:, 0] <= lat_range[1])
				& is_in_lon_range(lons_w, lon_range[0], lon_range[1])
				& (X_pool_exp[:, 2] >= d_lo)
				& (X_pool_exp[:, 2] <= d_hi)
			)
		else:
			in_box = (X_pool_exp[:, 2] >= d_lo) & (X_pool_exp[:, 2] <= d_hi)

		# Add `outer_lon_range=None` to signature; right after the `if not use_global:` block:
		if outer_lon_range is not None:
			lons_out = (X_pool_exp[:, 1] + 180.0) % 360.0 - 180.0
			in_box = in_box & is_in_lon_range(lons_out, outer_lon_range[0], outer_lon_range[1])


		if carve_tree is not None and carve_tol_m is not None:
			a = 6371e3 if use_spherical else 6378137.0
			e_ecc = 0.0 if use_spherical else 0.0818191908426215
			d_carve, _ = carve_tree.query(lla2ecef(X_pool_exp, e=e_ecc, a=a), k=1, workers=-1)
			in_box = in_box & (d_carve <= carve_tol_m)

	if depth_floor_fn is not None and len(X_pool_exp) > 0:
		z_floor = eval_depth_floor_m(X_pool_exp, depth_floor_fn)
		in_box = in_box & (X_pool_exp[:, 2] >= z_floor)


	X_pool = X_pool_exp[in_box]

	# n_eff = len(X_pool) // 2
	n_eff = min(len(X_pool) // 2, target_N_per_parity)
	if n_eff < 2:
		return np.empty((0, 3)), np.empty((0, 3))
	N_total = 2 * n_eff
	X_pool = X_pool[:N_total]

	# 3. Build symmetric inverse-distance weighted k-NN graph in warped 3D metric space
	pts_metric = get_warped_metric_space(
		X_pool,
		depth_boost=depth_boost,
		scale_t=None,
		density_weights=None,
		return_physical_units=True,
		use_spherical=use_spherical,
	)[:, :3]

	# k_nn = min(k_graph + 1, N_total)
	# dists, nbrs = cKDTree(pts_metric).query(pts_metric, k=k_nn, workers=-1)
	# nbrs = nbrs[:, 1:]  # [N_total, k]
	# weights = 1.0 / np.maximum(dists[:, 1:], 1e-3) ** 4
	# node_w_scale = float(np.median(np.sum(weights, axis=1)))

	# 3. Symmetric Gaussian-weighted k-NN graph in warped 3D metric space
	k_nn = min(k_graph + 1, N_total)
	dists, nbrs = cKDTree(pts_metric).query(pts_metric, k=k_nn, workers=-1)
	nbrs = nbrs[:, 1:]  # [N_total, k]
	d_nbr = np.maximum(dists[:, 1:], 1e-3)

	# Replace Gaussian weights with scale-invariant 1/d^4 (16x penalty at 0.5x vs 1.0x):
	d_scale = max(float(np.median(d_nbr[:, 0])), 1e-3)
	w_dir = (d_scale / np.maximum(d_nbr, 0.05 * d_scale)) ** 4


	rows_dir = np.repeat(np.arange(N_total, dtype=np.int64), nbrs.shape[1])
	cols_dir = nbrs.ravel().astype(np.int64)
	A_sym = csr_matrix((w_dir.ravel(), (rows_dir, cols_dir)), shape=(N_total, N_total))
	A_sym = A_sym.maximum(A_sym.T)  # union of directed k-NN edges with identical Gaussian weights
	A_sym.eliminate_zeros()
	sym_coo = A_sym.tocoo()
	keep = sym_coo.row != sym_coo.col
	e_src, e_dst, e_w = sym_coo.row[keep], sym_coo.col[keep], sym_coo.data[keep]

	node_w_scale = float(np.median(np.bincount(e_src, weights=e_w, minlength=N_total)))

	# 4. Balanced random initialization
	rng = np.random.default_rng(42)
	color = np.zeros(N_total, dtype=np.int8)
	color[rng.choice(N_total, size=n_eff, replace=False)] = 1

	best_color = color.copy()
	best_energy = float("inf")

	# 5. Vectorized Luby-style annealed independent-set swaps (exact on symmetric graph)
	cool_steps = max(int(0.5 * n_relax_iters), 1)

	for it in range(n_relax_iters):
		same_e = color[e_src] == color[e_dst]
		same_w = np.bincount(e_src, weights=np.where(same_e, e_w, 0.0), minlength=N_total)
		diff_w = np.bincount(e_src, weights=np.where(~same_e, e_w, 0.0), minlength=N_total)
		energy = float(np.sum(same_w))
		if energy < best_energy:
			best_energy = energy
			best_color = color.copy()

		gain = same_w - diff_w
		if it < cool_steps:
			temp = t_init * (1.0 - it / cool_steps)
			score = gain + temp * node_w_scale * rng.standard_normal(N_total)
			thresh = 0.0
		else:
			score = gain + 1e-9 * node_w_scale * rng.standard_normal(N_total)
			thresh = 1e-12

		prio = np.where(score > thresh, score, -np.inf)
		nbr_max = np.full(N_total, -np.inf, dtype=np.float64)
		np.maximum.at(nbr_max, e_src, prio[e_dst])
		is_local_max = (prio > thresh) & (prio > nbr_max)

		sel0 = np.where((color == 0) & is_local_max)[0]
		sel1 = np.where((color == 1) & is_local_max)[0]
		n_swaps = min(len(sel0), len(sel1))
		if n_swaps == 0:
			if it >= cool_steps:
				break
			continue

		if len(sel0) > n_swaps:
			sel0 = sel0[np.argpartition(-score[sel0], n_swaps)[:n_swaps]]
		if len(sel1) > n_swaps:
			sel1 = sel1[np.argpartition(-score[sel1], n_swaps)[:n_swaps]]

		color[sel0] = 1
		color[sel1] = 0

	same_e = color[e_src] == color[e_dst]
	same_w = np.bincount(e_src, weights=np.where(same_e, e_w, 0.0), minlength=N_total)
	if float(np.sum(same_w)) < best_energy:
		best_color = color

	return X_pool[best_color == 0], X_pool[best_color == 1]


# r0_c, r1_c, dlon_c, sin_c, and r_sq_mean_c

def materialize_multires_staggered_grids(
	probes_lla,
	jac_res,
	hierarchy_partition,
	lat_range,
	lon_range,
	depth_range,
	nyquist_frac=0.80,
	max_total_nodes_per_parity=5000, # 15000 # 5000 # 32768, or 12000
	min_nodes_per_parity=64,
	budget_exponent=0.75,
	cand_oversample=6,
	buffer_scale=1.0,
	spacing_floor_factor=1.15,
	eff_sigma_quantile=0.75,
	sigma_pick_floor=0.18,
	v_char=6000.0,
	k_graph=12,
	use_global=False,
	use_spherical=False,
	device="cpu",
	depth_floor_fn=None
):
	"""
	Scale-free multi-resolution staggered 3D+t grid materializer (local, regional, global).
	  - Computes each level's physical Nyquist node demand from `(V_lvl, sigma_xy, sigma_z)`.
	  - If total Nyquist demand fits within `max_total_nodes_per_parity`, packs at full
		Nyquist resolution; otherwise allocates `max_total_nodes_per_parity` across levels
		via `N_nyq ** budget_exponent` so `fine` remains strictly denser than `medium`
		and `coarse` at any domain scale (including full Earth).
	  - Packs across the expanded volume (`vol_ratio` / buffered component shell),
		crops strictly to the true domain / component carve region at the end,
		and partitions into balanced `(X_even, X_odd)` sub-grids.
	  - Outputs eff_sigmas_level, staggered temporal repeat parameters (temporal_step), 
		and kernel_sig_t per level
	"""
	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	n_levels = hierarchy_partition["n_levels"]
	tier_names = hierarchy_partition["tier_names"]
	level_summaries = hierarchy_partition["level_summaries"]
	refined_components = hierarchy_partition["refined_components"]

	r_min, r_max = compute_ellipsoid_r_bounds(
		lat_range, depth_range, use_global=use_global, use_spherical=use_spherical
	)
	_, _, _, L_probe, _, _ = compute_warped_expected_spacing(
		len(probes_lla),
		lat_range,
		lon_range,
		depth_range,
		use_time=False,
		use_global=use_global,
		r_min=r_min,
		r_max=r_max,
		earth_radius=a,
		use_spherical=use_spherical
	)
	vol_frac = estimate_depth_floor_vol_frac(
		depth_floor_fn,
		lat_range,
		lon_range,
		depth_range,
		use_global=use_global,
		use_spherical=use_spherical,
	)
	# L_probe *= vol_frac ** (1.0 / 3.0)
	L_probe *= max(vol_frac, 1e-6) ** (1.0 / 3.0)
	carve_tol_m = 1.35 * L_probe

	# --- 1. Compute physical Nyquist node demand per level & allocate total budget ---
	nyq_demands = np.zeros(n_levels, dtype=np.float64)
	for lvl, summary in enumerate(level_summaries):
		vol_l = float(summary["volume_m3"])
		s_xy = float(summary["sigma_xy_median"])
		s_z = float(summary["sigma_z_median"])
		nyq_demands[lvl] = (np.sqrt(2.0) * vol_l) / ((nyquist_frac ** 3) * (s_xy ** 2) * s_z)

	total_nyq = float(np.sum(nyq_demands))
	if total_nyq <= max_total_nodes_per_parity:
		level_budgets = np.maximum(np.ceil(nyq_demands), min_nodes_per_parity).astype(int)
	else:
		weights = np.maximum(nyq_demands, 1.0) ** budget_exponent
		weights /= np.sum(weights)
		raw_alloc = np.maximum(np.round(weights * max_total_nodes_per_parity), min_nodes_per_parity)
		scale_down = max_total_nodes_per_parity / max(float(np.sum(raw_alloc)), 1.0)
		level_budgets = np.maximum(np.round(raw_alloc * min(1.0, scale_down)), min_nodes_per_parity).astype(int)

	probes_ecef = lla2ecef(probes_lla, e=e_ecc, a=a)
	levels_out = []

	for lvl in range(n_levels):
		summary = level_summaries[lvl]
		sig_xy_lbl = float(summary["sigma_xy_median"])
		sig_z_lbl = float(summary["sigma_z_median"])
		sig_t_lbl = float(summary["sigma_t_median"])
		# depth_boost = max(sig_xy_lbl / max(sig_z_lbl, 1.0), 0.1)
		# depth_boost = float(np.clip(sig_xy_lbl / max(sig_z_lbl, 1.0), 0.5, 4.0))

		raw_ratio = sig_xy_lbl / max(sig_z_lbl, 1.0)
		depth_boost = float(np.clip(np.sqrt(raw_ratio), 0.5, 6.0))

		lvl_budget = int(level_budgets[lvl])

		even_parts, odd_parts, comp_id_even, comp_id_odd = [], [], [], []
		comp_meta = {}

		if lvl == n_levels - 1:
			# --- Coarsest level: full domain packing across expanded box & crop ---
			n_target = lvl_budget
			n_joint = 2 * n_target

			cands, _, vol_ratio = regular_sobolov(
				N=max(n_joint * cand_oversample, 4096),
				lat_range=lat_range,
				lon_range=lon_range,
				depth_range=depth_range,
				use_time=False,
				use_global=use_global,
				depth_boost=depth_boost,
				N_target=n_joint,
				buffer_scale=buffer_scale,
				use_spherical=use_spherical,
				depth_floor_fn=depth_floor_fn,
				thin_ghosts=False
			)

			x_even, x_odd = build_staggered_3d_grids_balanced(
				candidates_lla=cands,
				target_N_per_parity=n_target,
				depth_boost=depth_boost,
				vol_ratio=vol_ratio,
				lat_range=lat_range,
				lon_range=lon_range,
				depth_range=depth_range,
				use_global=use_global,
				k_graph=k_graph,
				device=device,
				use_spherical=use_spherical,
				depth_floor_fn=depth_floor_fn
			)
			even_parts.append(x_even)
			odd_parts.append(x_odd)
			comp_id_even.append(np.zeros(len(x_even), dtype=np.int32))
			comp_id_odd.append(np.zeros(len(x_odd), dtype=np.int32))
			comp_meta[0] = {
				"sigma_xy": sig_xy_lbl,
				"sigma_z": sig_z_lbl,
				"sigma_t": sig_t_lbl,
				"depth_boost": depth_boost,
			}
		else:
			# --- Refined levels: split level budget across disconnected components by volume ---
			comps = refined_components[lvl]
			if len(comps) == 0:
				continue
			comp_vols = np.array([max(float(c["volume_m3"]), 1.0) for c in comps], dtype=np.float64)
			comp_weights = comp_vols / np.sum(comp_vols)

			for idx_c, comp in enumerate(comps):
				vol_comp = float(comp["volume_m3"])
				c_sig_xy = float(comp["sigma_xy_median"])
				c_sig_z = float(comp["sigma_z_median"])
				c_sig_t = float(comp["sigma_t_median"])
				# c_boost = max(c_sig_xy / max(c_sig_z, 1.0), 0.1)
				# c_boost = float(np.clip(c_sig_xy / max(c_sig_z, 1.0), 0.5, 4.0))

				c_raw_ratio = c_sig_xy / max(c_sig_z, 1.0)
				c_boost = float(np.clip(np.sqrt(c_raw_ratio), 0.5, 6.0))

				n_target = max(8, int(round(lvl_budget * comp_weights[idx_c])))
				n_joint = 2 * n_target

				c_lat = list(comp["lat_range"])
				c_lon = list(comp["lon_range"])
				c_dep = list(comp["depth_range"])

				# Intersect component box with outer domain bounds
				crop_lat = [max(c_lat[0], lat_range[0]), min(c_lat[1], lat_range[1])]
				crop_dep = [
					max(min(c_dep), min(depth_range)),
					min(max(c_dep), max(depth_range)),
				]
				if crop_lat[0] >= crop_lat[1] or crop_dep[0] >= crop_dep[1]:
					continue

				# r0_c, r1_c = compute_ellipsoid_r_bounds(
				# 	crop_lat, crop_dep, use_global=False, use_spherical=use_spherical
				# )
				# dlon_c = np.deg2rad(max(dlon_diff(c_lon), 1e-4))
				# sin_c = max(abs(np.sin(np.deg2rad(crop_lat[1])) - np.sin(np.deg2rad(crop_lat[0]))), 1e-6)
				comp_vol_frac = estimate_depth_floor_vol_frac(
					depth_floor_fn,
					crop_lat,
					c_lon,
					crop_dep,
					use_global=False,
					use_spherical=use_spherical,
				)

				# r_sq_mean_c = (r1_c ** 2 + r1_c * r0_c + r0_c ** 2) / 3.0
				# vol_box = max(dlon_c * sin_c * abs(r1_c - r0_c) * r_sq_mean_c * comp_vol_frac, vol_comp)
				vol_box = max(compute_shell_volume_m3(crop_lat, c_lon, crop_dep, use_global=False, use_spherical=use_spherical) * comp_vol_frac, 1.0)

				# vol_box = max((a ** 2) * dlon_c * sin_c * abs(r1_c - r0_c) * comp_vol_frac, vol_comp)
				fill_frac = float(np.clip(vol_comp / vol_box, 0.02, 1.0))

				n_box_target = int(np.ceil(n_joint / fill_frac))
				n_box_cand = min(max(int(np.ceil((n_joint * cand_oversample) / fill_frac)), 2048), 500_000)

				d_node_est = ((np.sqrt(2.0) * vol_comp * c_boost) / max(n_joint, 1)) ** (1.0 / 3.0)
				# buf_tol_m = carve_tol_m + buffer_scale * d_node_est
				buf_tol_m = carve_tol_m + buffer_scale * d_node_est * max(1.0, 1.0 / c_boost)

				comp_probe_tree = cKDTree(probes_ecef[comp["probe_indices"]])

				# Empirical acceptance rescaling so non-convex carved shapes retain full candidate density
				cands_shell = None
				emp_vol_ratio = 1.0
				n_real = 0

				for _ in range(3):
					box_cands, box_mask, _ = regular_sobolov(
						N=n_box_cand,
						lat_range=crop_lat,
						lon_range=c_lon,
						depth_range=crop_dep,
						use_time=False,
						use_global=False,
						depth_boost=c_boost,
						N_target=n_box_target,
						buffer_scale=buffer_scale,
						use_spherical=use_spherical,
						depth_floor_fn=depth_floor_fn,
						thin_ghosts=False
					)
					if not use_global:
						lons_w = (box_cands[:, 1] + 180.0) % 360.0 - 180.0
						box_mask = box_mask & is_in_lon_range(lons_w, lon_range[0], lon_range[1])

					cand_ecef = lla2ecef(box_cands, e=e_ecc, a=a)
					d_to_comp, _ = comp_probe_tree.query(cand_ecef, k=1)

					real_mask = box_mask & (d_to_comp <= carve_tol_m)
					shell_mask = d_to_comp <= buf_tol_m
					n_real = int(real_mask.sum())

					cands_shell = box_cands[shell_mask]
					emp_vol_ratio = max(float(shell_mask.sum()) / max(float(n_real), 1.0), 1.0)

					if n_real >= n_joint * 3 or n_box_cand >= 500_000:
						break
					emp_frac = max(n_real / max(len(box_cands), 1), 1e-4)
					n_box_cand = min(max(int(np.ceil((n_joint * cand_oversample) / emp_frac)), 2048), 500_000)


				if cands_shell is None or len(cands_shell) < 4 or n_real < 4:
					continue
				n_eff = min(n_target, n_real // 2)
				if n_eff < 2:
					continue

				# Pack buffered component shell (preserves exterior repulsion cushion without packing empty box corners)
				x_even, x_odd = build_staggered_3d_grids_balanced(
					candidates_lla=cands_shell,
					target_N_per_parity=n_eff,
					depth_boost=c_boost,
					vol_ratio=emp_vol_ratio,
					lat_range=crop_lat,
					lon_range=c_lon,
					depth_range=crop_dep,
					use_global=False,
					carve_tree=comp_probe_tree,
					carve_tol_m=carve_tol_m,
					k_graph=k_graph,
					device=device,
					use_spherical=use_spherical,
					depth_floor_fn=depth_floor_fn,
					outer_lon_range=lon_range if not use_global else None,
				)

				# Enforce outer domain longitude bounds if regional
				if not use_global and len(x_even) > 0:
					in_e = is_in_lon_range((x_even[:, 1] + 180.0) % 360.0 - 180.0, lon_range[0], lon_range[1])
					in_o = is_in_lon_range((x_odd[:, 1] + 180.0) % 360.0 - 180.0, lon_range[0], lon_range[1])
					n_keep = min(int(in_e.sum()), int(in_o.sum()))
					if n_keep < 2:
						continue
					x_even = x_even[in_e][:n_keep]
					x_odd = x_odd[in_o][:n_keep]

				if len(x_even) < 2:
					continue

				cid = int(comp["comp_id"])
				even_parts.append(x_even)
				odd_parts.append(x_odd)
				comp_id_even.append(np.full(len(x_even), cid, dtype=np.int32))
				comp_id_odd.append(np.full(len(x_odd), cid, dtype=np.int32))
				comp_meta[cid] = {
					"sigma_xy": c_sig_xy,
					"sigma_z": c_sig_z,
					"sigma_t": c_sig_t,
					"depth_boost": c_boost,
				}

		X_even = np.vstack(even_parts) if len(even_parts) > 0 else np.empty((0, 3))
		X_odd = np.vstack(odd_parts) if len(odd_parts) > 0 else np.empty((0, 3))
		c_even = np.concatenate(comp_id_even) if len(comp_id_even) > 0 else np.empty(0, dtype=np.int32)
		c_odd = np.concatenate(comp_id_odd) if len(comp_id_odd) > 0 else np.empty(0, dtype=np.int32)
		if len(X_even) == 0 or len(X_odd) == 0: continue

		# --- Compute single scalar effective sigma per component and per level ---
		def _nn_spacings(pts_lla, boost):
			if len(pts_lla) < 2:
				return np.empty(0, dtype=np.float64)
			pts_w = get_warped_metric_space(
				pts_lla,
				depth_boost=boost,
				scale_t=None,
				density_weights=None,
				return_physical_units=True,
				use_spherical=use_spherical,
			)[:, :3]
			d_nn, _ = cKDTree(pts_w).query(pts_w, k=2)
			return d_nn[:, 1]

		eff_sigmas_by_comp = {}
		all_d_nn_scaled_xy = []
		all_d_nn_scaled_z = []
		all_d_nn_scaled_t = []

		for cid, meta in comp_meta.items():
			c_boost = meta["depth_boost"]
			d_e = _nn_spacings(X_even[c_even == cid], c_boost)
			d_o = _nn_spacings(X_odd[c_odd == cid], c_boost)
			d_both = np.concatenate([d_e, d_o])

			if len(d_both) > 0:
				d_rep = float(np.quantile(d_both, eff_sigma_quantile))
				c_eff_xy = max(meta["sigma_xy"], spacing_floor_factor * d_rep)
				c_eff_z = max(meta["sigma_z"], (spacing_floor_factor * d_rep) / c_boost)

				# Quadrature arrival-time slack from budget-induced spatial grid coarsening
				dt_slack_xy = max(c_eff_xy - meta["sigma_xy"], 0.0) / (2.0 * v_char)
				dt_slack_z = max(c_eff_z - meta["sigma_z"], 0.0) / (2.0 * v_char)
				c_eff_t = float(np.sqrt(meta["sigma_t"] ** 2 + dt_slack_xy ** 2 + dt_slack_z ** 2))

				all_d_nn_scaled_xy.append(spacing_floor_factor * d_both)
				all_d_nn_scaled_z.append((spacing_floor_factor * d_both) / c_boost)
				slack_xy_vec = np.maximum(spacing_floor_factor * d_both - meta["sigma_xy"], 0.0) / (2.0 * v_char)
				slack_z_vec = np.maximum((spacing_floor_factor * d_both) / c_boost - meta["sigma_z"], 0.0) / (2.0 * v_char)
				all_d_nn_scaled_t.append(np.sqrt(meta["sigma_t"] ** 2 + slack_xy_vec ** 2 + slack_z_vec ** 2))
			else:
				c_eff_xy = meta["sigma_xy"]
				c_eff_z = meta["sigma_z"]
				c_eff_t = meta["sigma_t"]

			eff_sigmas_by_comp[cid] = {
				"sigma_xy": float(c_eff_xy),
				"sigma_z": float(c_eff_z),
				"sigma_t": float(c_eff_t),
				"n_nodes_per_parity": int(np.sum(c_even == cid)),
			}

		if len(all_d_nn_scaled_xy) > 0:
			pool_xy = np.concatenate(all_d_nn_scaled_xy)
			pool_z = np.concatenate(all_d_nn_scaled_z)
			pool_t = np.concatenate(all_d_nn_scaled_t)
			lvl_eff_xy = max(sig_xy_lbl, float(np.quantile(pool_xy, eff_sigma_quantile)))
			lvl_eff_z = max(sig_z_lbl, float(np.quantile(pool_z, eff_sigma_quantile)))
			lvl_eff_t = max(sig_t_lbl, float(np.quantile(pool_t, eff_sigma_quantile)))
		else:
			lvl_eff_xy = sig_xy_lbl
			lvl_eff_z = sig_z_lbl
			lvl_eff_t = sig_t_lbl

		eff_sigmas_level = {
			"sigma_xy": float(lvl_eff_xy),
			"sigma_z": float(lvl_eff_z),
			"sigma_t": float(lvl_eff_t),
		}

		# --- Staggered temporal repeat step (same-parity dt & half-step odd parity offset) ---
		dt_step = float(nyquist_frac * lvl_eff_t)
		temporal_step = {
			"dt": dt_step,
			"dt_even_offset": 0.0,
			"dt_odd_offset": 0.5 * dt_step,
		}

		# --- Pick/travel-time misfit kernel scale ---
		kernel_sig_t = float(max(1.0 * lvl_eff_t, sigma_pick_floor))

		comp_xy_vals = [v["sigma_xy"] for v in eff_sigmas_by_comp.values()]
		comp_spread = float(max(comp_xy_vals) / max(min(comp_xy_vals), 1e-6)) if len(comp_xy_vals) > 1 else 1.0

		levels_out.append({
			"level": lvl,
			"name": tier_names[lvl],
			"depth_boost": depth_boost,
			"label_sigmas": {"sigma_xy": sig_xy_lbl, "sigma_z": sig_z_lbl, "sigma_t": sig_t_lbl},
			"eff_sigmas_level": eff_sigmas_level,
			"eff_sigmas_by_comp": eff_sigmas_by_comp,
			"temporal_step": temporal_step,
			"kernel_sig_t": kernel_sig_t,
			"comp_sigma_spread_ratio": comp_spread,
			"X_even": X_even,
			"X_odd": X_odd,
			"comp_id_even": c_even,
			"comp_id_odd": c_odd,
		})

	return levels_out


def build_multires_staggered_graphs(
	levels_out,
	k_intra_same=12,
	k_intra_cross_parity=12,
	k_parent_to_child=8,
	k_child_to_parent=4,
	max_radius_mult=3.0,
	use_spherical=False,
	rbest = None
):
	"""
	Constructs bidirectional intra-level and cross-level graphs over `levels_out`:
	  1. Intra-level graphs (for each level `lvl` and both parities):
		 - `even_to_even` & `odd_to_odd`: k-NN within the same parity grid, pruned by
		   `max_radius_mult * d_nn_median` so disconnected components never bridge across voids.
		 - `even_to_odd` & `odd_to_even`: bipartite staggered edges linking complementary
		   parities within the same level.
	  2. Cross-level hierarchy graphs (between `lvl` [fine] and `lvl + 1` [coarse]):
		 - `fine_to_coarse` (upward pooling) and `coarse_to_fine` (downward broadcast)
		   for both `even` and `odd` parities, radius-guarded by the coarse level's
		   characteristic spacing (`max_radius_mult * d_nn_coarse`).
	Returns edge index arrays `[2, E]` (src, dst) and normalized relative metric vectors
	`[E, 4]` (`dx_m, dy_m, dz_m, dist_m` in warped metric units).
	"""
	n_levels = len(levels_out)
	intra_graphs = []
	cross_graphs = []
	rbest_t = np.asarray(rbest, dtype=np.float64).T if rbest is not None else None

	def _build_directed_knn(src_lla, dst_lla, depth_boost, k_nn, max_dist_m, exclude_self=False):
		n_src, n_dst = len(src_lla), len(dst_lla)
		if n_src == 0 or n_dst == 0:
			return np.empty((2, 0), dtype=np.int64), np.empty((0, 4), dtype=np.float32)

		src_w = get_warped_metric_space(
			src_lla,
			depth_boost=depth_boost,
			scale_t=None,
			return_physical_units=True,
			use_spherical=use_spherical,
		)[:, :3]
		dst_w = get_warped_metric_space(
			dst_lla,
			depth_boost=depth_boost,
			scale_t=None,
			return_physical_units=True,
			use_spherical=use_spherical,
		)[:, :3]

		k_query = min(k_nn + (1 if exclude_self else 0), n_dst)
		dists, nbrs = cKDTree(dst_w).query(src_w, k=k_query)
		if k_query == 1:
			dists = dists[:, None]
			nbrs = nbrs[:, None]

		if exclude_self:
			dists = dists[:, 1:]
			nbrs = nbrs[:, 1:]

		if dists.shape[1] == 0:
			return np.empty((2, 0), dtype=np.int64), np.empty((0, 4), dtype=np.float32)

		valid = np.isfinite(dists) & (dists <= max_dist_m)
		src_idx, k_col = np.where(valid)
		dst_idx = nbrs[src_idx, k_col]
		d_val = dists[src_idx, k_col]

		rel_vec = dst_w[dst_idx] - src_w[src_idx]
		if rbest_t is not None:
			rel_vec = rel_vec @ rbest_t
		edge_index = np.vstack([src_idx, dst_idx]).astype(np.int64)
		edge_attr = np.column_stack([rel_vec, d_val]).astype(np.float32)
		return edge_index, edge_attr

	def _median_nn_spacing(pts_lla, depth_boost, fallback_sigma):
		if len(pts_lla) < 2:
			return fallback_sigma
		pts_w = get_warped_metric_space(
			pts_lla,
			depth_boost=depth_boost,
			scale_t=None,
			return_physical_units=True,
			use_spherical=use_spherical,
		)[:, :3]
		d_nn, _ = cKDTree(pts_w).query(pts_w, k=2)
		return max(float(np.median(d_nn[:, 1])), fallback_sigma)

	def _flip_edges(ei, ea):
		if ei.shape[1] == 0:
			return ei.copy(), ea.copy()
		ea_rev = ea.copy()
		ea_rev[:, :3] = -ea_rev[:, :3]  # negate (dx, dy, dz), keep dist_m
		return ei[[1, 0]], ea_rev

	def _dedup_edges(ei, ea, n_dst):
		if ei.shape[1] == 0:
			return ei, ea
		keys = ei[0].astype(np.int64) * np.int64(max(n_dst, 1)) + ei[1].astype(np.int64)
		_, first_idx = np.unique(keys, return_index=True)
		return ei[:, first_idx], ea[first_idx]

	def _symmetrize_same_parity(ei, ea, n_nodes):
		ei_r, ea_r = _flip_edges(ei, ea)
		return _dedup_edges(
			np.concatenate([ei, ei_r], axis=1),
			np.concatenate([ea, ea_r], axis=0),
			n_nodes,
		)

	def _symmetrize_cross_parity(ei_eo, ea_eo, ei_oe, ea_oe, n_odd):
		ei_oe_as_eo, ea_oe_as_eo = _flip_edges(ei_oe, ea_oe)
		ei_eo_sym, ea_eo_sym = _dedup_edges(
			np.concatenate([ei_eo, ei_oe_as_eo], axis=1),
			np.concatenate([ea_eo, ea_oe_as_eo], axis=0),
			n_odd,
		)
		ei_oe_sym, ea_oe_sym = _flip_edges(ei_eo_sym, ea_eo_sym)
		return (ei_eo_sym, ea_eo_sym), (ei_oe_sym, ea_oe_sym)

	# --- 1. Intra-level graphs ---
	for lvl_data in levels_out:
		lvl = lvl_data["level"]
		boost = lvl_data["depth_boost"]
		sig_xy = lvl_data["label_sigmas"]["sigma_xy"]
		X_e, X_o = lvl_data["X_even"], lvl_data["X_odd"]

		d_e = _median_nn_spacing(X_e, boost, sig_xy)
		d_o = _median_nn_spacing(X_o, boost, sig_xy)
		r_cut = max_radius_mult * max(d_e, d_o)

		ei_ee, ea_ee = _build_directed_knn(X_e, X_e, boost, k_intra_same, r_cut, exclude_self=True)
		ei_oo, ea_oo = _build_directed_knn(X_o, X_o, boost, k_intra_same, r_cut, exclude_self=True)
		ei_eo, ea_eo = _build_directed_knn(X_e, X_o, boost, k_intra_cross_parity, r_cut, exclude_self=False)
		ei_oe, ea_oe = _build_directed_knn(X_o, X_e, boost, k_intra_cross_parity, r_cut, exclude_self=False)

		ei_ee, ea_ee = _symmetrize_same_parity(ei_ee, ea_ee, len(X_e))
		ei_oo, ea_oo = _symmetrize_same_parity(ei_oo, ea_oo, len(X_o))
		(ei_eo, ea_eo), (ei_oe, ea_oe) = _symmetrize_cross_parity(
			ei_eo, ea_eo, ei_oe, ea_oe, len(X_o)
		)

		intra_graphs.append({
			"level": lvl,
			"name": lvl_data["name"],
			"median_spacing_m": 0.5 * (d_e + d_o),
			"even_to_even": (ei_ee, ea_ee),
			"odd_to_odd": (ei_oo, ea_oo),
			"even_to_odd": (ei_eo, ea_eo),
			"odd_to_even": (ei_oe, ea_oe),
		})

	# --- 2. Cross-level hierarchy graphs (fine lvl <-> coarse lvl + 1) ---
	for lvl in range(n_levels - 1):
		fine_lvl = levels_out[lvl]
		coarse_lvl = levels_out[lvl + 1]
		c_boost = coarse_lvl["depth_boost"]
		c_sig_xy = coarse_lvl["label_sigmas"]["sigma_xy"]

		d_coarse = max(
			_median_nn_spacing(coarse_lvl["X_even"], c_boost, c_sig_xy),
			_median_nn_spacing(coarse_lvl["X_odd"], c_boost, c_sig_xy),
		)
		r_cross_cut = max_radius_mult * d_coarse

		# Fine -> Coarse (upward pooling) and Coarse -> Fine (downward broadcast)
		f2c_e = _build_directed_knn(
			fine_lvl["X_even"], coarse_lvl["X_even"], c_boost, k_child_to_parent, r_cross_cut, exclude_self=False
		)
		f2c_o = _build_directed_knn(
			fine_lvl["X_odd"], coarse_lvl["X_odd"], c_boost, k_child_to_parent, r_cross_cut, exclude_self=False
		)
		c2f_e = _build_directed_knn(
			coarse_lvl["X_even"], fine_lvl["X_even"], c_boost, k_parent_to_child, r_cross_cut, exclude_self=False
		)
		c2f_o = _build_directed_knn(
			coarse_lvl["X_odd"], fine_lvl["X_odd"], c_boost, k_parent_to_child, r_cross_cut, exclude_self=False
		)

		cross_graphs.append({
			"fine_level": fine_lvl["level"],
			"coarse_level": coarse_lvl["level"],
			"fine_name": fine_lvl["name"],
			"coarse_name": coarse_lvl["name"],
			"fine_to_coarse_even": f2c_e,
			"fine_to_coarse_odd": f2c_o,
			"coarse_to_fine_even": c2f_e,
			"coarse_to_fine_odd": c2f_o,
		})

	return {
		"levels": levels_out,
		"intra_graphs": intra_graphs,
		"cross_graphs": cross_graphs,
	}


# def make_single_level_partition(probes_lla, jac_res, quantile=0.50):
# 	n_p = len(probes_lla)
# 	target_res = float(np.nanmedian(jac_res)) if quantile == 0.50 else float(np.nanquantile(jac_res, quantile))
# 	return {
# 		"level_ids": np.zeros(n_p, dtype=np.int64),
# 		"n_levels": 1,
# 		"level_res_m": np.array([target_res], dtype=np.float64),
# 	}


def compute_coupled_node_budget(
	n_sta: int,
	est_n_cycles: int,
	n_trgt_pairs: float = 2.0e6,
	k_sta_eff: int = 10,          # avg stations per source actually connected
	min_per_parity: int = 512,
	max_per_parity: int = 15000,
):
	# Total source nodes (even + odd) across all cycles: 2 * N_parity * N_cycles
	# Expected kept pairs ~ N_src * min(n_sta, k_sta_eff)
	sta_factor = max(min(n_sta, k_sta_eff), 1)
	n_parity = int(round(n_trgt_pairs / (2.0 * est_n_cycles * sta_factor)))
	return int(np.clip(n_parity, min_per_parity, max_per_parity))


## Static graph building

def _compute_adaptive_weights(
	u: np.ndarray,
	v: np.ndarray,
	dists: np.ndarray,
	local_scales: np.ndarray,
	scale_base: float,
	scale_length: float,
	use_local_scale: bool = True,
) -> np.ndarray:
	"""Exact vectorized equivalent of initialize_sensor_graph's cubic-mean weight law."""
	if use_local_scale:
		eff_scale = (scale_base * local_scales[u] * local_scales[v]) ** (1.0 / 3.0)
		eff_scale = np.maximum(eff_scale, max(scale_length * 0.1, 1e-8))
	else:
		eff_scale = max(scale_length, 1e-8)
	return np.clip(np.exp(-dists / eff_scale), 1e-6, 1.0)


def _bridge_components_boruvka(
	u_arr: np.ndarray,
	v_arr: np.ndarray,
	d_arr: np.ndarray,
	w_arr: np.ndarray,
	coords: np.ndarray,
	n_nodes: int,
	local_scales: np.ndarray,
	scale_base: float,
	scale_length: float,
	min_weight: float,
	use_local_scale: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Connect disconnected components with exact nearest-neighbor MST bridges."""
	while True:
		adj_c = csr_matrix(
			(np.ones(len(u_arr), dtype=np.int8), (u_arr, v_arr)),
			shape=(n_nodes, n_nodes),
		)
		n_comp, comp_labels = connected_components(adj_c, directed=False)
		if n_comp <= 1:
			break

		new_u, new_v, new_d = [], [], []
		for c in range(n_comp):
			in_c = np.flatnonzero(comp_labels == c)
			out_c = np.flatnonzero(comp_labels != c)
			tree_out = cKDTree(coords[out_c], leafsize=32)
			dists_c, idx_c = tree_out.query(coords[in_c], k=1, workers=-1)
			best_i = int(np.argmin(dists_c))
			u_g = int(in_c[best_i])
			v_g = int(out_c[int(idx_c[best_i])])
			new_u.append(min(u_g, v_g))
			new_v.append(max(u_g, v_g))
			new_d.append(float(dists_c[best_i]))

		nu = np.asarray(new_u, dtype=np.int64)
		nv = np.asarray(new_v, dtype=np.int64)
		nd = np.asarray(new_d, dtype=np.float64)
		_, uidx = np.unique(nu * n_nodes + nv, return_index=True)
		nu, nv, nd = nu[uidx], nv[uidx], nd[uidx]
		nw = np.maximum(
			_compute_adaptive_weights(
				nu, nv, nd, local_scales, scale_base, scale_length, use_local_scale
			),
			min_weight,
		)
		u_arr = np.concatenate([u_arr, nu])
		v_arr = np.concatenate([v_arr, nv])
		d_arr = np.concatenate([d_arr, nd])
		w_arr = np.concatenate([w_arr, nw])

	_, uidx = np.unique(u_arr * n_nodes + v_arr, return_index=True)
	return u_arr[uidx], v_arr[uidx], d_arr[uidx], w_arr[uidx]


def build_static_graph(
	coords: np.ndarray,
	k_trgt: int = 10,
	init_knn: int = None,
	min_weight: float = 0.05,
	use_local_scale: bool = True,
	use_rng: bool = True,
	preset_edges: np.ndarray = None,
	merge_components: bool = True,
	compute_ricci: bool = False,
	build_nx: bool = True,
) -> tuple[nx.Graph, np.ndarray, np.ndarray, np.ndarray]:
	"""
	Fast, static-only replacement for `initialize_sensor_graph` (no iterative optimizer state).
	When `build_nx=False` and `compute_ricci=False`, avoids instantiating Python node/edge dicts
	on `G` and returns a lightweight node-only `nx.Graph` alongside `(edges_sta, weights_sta, degrees_sta)`.
	"""
	coords = np.asarray(coords, dtype=np.float64)
	n_nodes, n_dim = coords.shape
	if init_knn is None:
		init_knn = k_trgt

	G = nx.Graph()
	G.add_nodes_from(range(n_nodes))
	if build_nx:
		for i in range(n_nodes):
			G.nodes[i]["pos"] = coords[i]

	if n_nodes <= 1:
		G.graph["scale_base"] = 1.0
		G.graph["scale_length"] = 1.0
		if build_nx:
			for i in range(n_nodes):
				G.nodes[i]["scale"] = 1.0
		return G, np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float64), np.zeros(n_nodes)

	tree = cKDTree(coords, leafsize=32)
	k_query = min(k_trgt + 1, n_nodes)
	knn_dists_all, _ = tree.query(coords, k=k_query, workers=-1)
	if knn_dists_all.ndim == 1:
		knn_dists_all = knn_dists_all[:, None]
	local_scales = np.median(knn_dists_all[:, 1:], axis=1) if use_local_scale else np.ones(n_nodes)
	scale_base = float(np.quantile(knn_dists_all[:, -1], 0.75))

	G.graph["scale_base"] = scale_base
	if build_nx:
		for i in range(n_nodes):
			G.nodes[i]["scale"] = float(local_scales[i])

	# 1. Topological backbone
	has_preset = preset_edges is not None and preset_edges.size > 0
	backbone_set = set()
	rng_ball_factor = np.sqrt(3.0) / 2.0  # exact tight enclosing ball for the RNG lune

	if has_preset and not use_rng:
		pass
	elif n_dim >= 3 or n_nodes < 3:
		# Mutual k-NN RNG (also avoids QhullError when n_dim==2 and n_nodes==2)
		k_check = min(int(n_dim * 2), n_nodes - 1)
		distances, indices = tree.query(coords, k=k_check + 1, workers=-1)
		if indices.ndim == 1:
			indices = indices[:, None]
			distances = distances[:, None]
		nbr_sets = [set(indices[i, 1 : k_check + 1].tolist()) for i in range(n_nodes)]
		for i in range(n_nodes):
			p_i = coords[i]
			for pos in range(1, k_check + 1):
				j = int(indices[i, pos])
				if j == i or i not in nbr_sets[j]:
					continue
				u, v = (i, j) if i < j else (j, i)
				if (u, v) in backbone_set:
					continue
				d_ij = float(distances[i, pos])
				if use_rng and d_ij > 1e-12:
					midpoint = 0.5 * (p_i + coords[j])
					violators = tree.query_ball_point(midpoint, rng_ball_factor * d_ij)
					if any(
						v_idx not in (i, j)
						and np.linalg.norm(p_i - coords[v_idx]) < d_ij
						and np.linalg.norm(coords[j] - coords[v_idx]) < d_ij
						for v_idx in violators
					):
						continue
				backbone_set.add((u, v))
	else:
		# 2D Gabriel graph (strictly denser than RNG; handles standard planar station layouts)
		tri = Delaunay(coords)
		cand_edges = {
			(int(s[a]), int(s[b])) if s[a] < s[b] else (int(s[b]), int(s[a]))
			for s in tri.simplices
			for a in range(len(s))
			for b in range(a + 1, len(s))
		}
		for u, v in cand_edges:
			p1, p2 = coords[u], coords[v]
			radius = 0.5 * np.linalg.norm(p1 - p2) - 1e-9
			if radius > 0.0 and not tree.query_ball_point(0.5 * (p1 + p2), radius):
				backbone_set.add((u, v))

	# Merge any pre-set lattice/hierarchical edges (1D int64 dedup)
	if has_preset:
		pe = np.asarray(preset_edges, dtype=np.int64)
		if pe.shape[0] != 2:
			pe = pe.T
		u_pe, v_pe = pe[0], pe[1]
		valid_pe = u_pe != v_pe
		u_min = np.minimum(u_pe[valid_pe], v_pe[valid_pe])
		v_max = np.maximum(u_pe[valid_pe], v_pe[valid_pe])
		if len(backbone_set) == 0:
			uniq_keys = np.unique(u_min * n_nodes + v_max)
			b_arr = np.column_stack([uniq_keys // n_nodes, uniq_keys % n_nodes])
		else:
			backbone_set.update(zip(u_min.tolist(), v_max.tolist()))
			b_arr = np.array(sorted(backbone_set), dtype=np.int64)
	elif backbone_set:
		b_arr = np.array(sorted(backbone_set), dtype=np.int64)
	else:
		b_arr = np.empty((0, 2), dtype=np.int64)

	# 2. Fast Cython MST (floor CSR zeros at 1e-9 so colocated pairs stay connected)
	if len(b_arr) > 0:
		b_dists = np.linalg.norm(coords[b_arr[:, 0]] - coords[b_arr[:, 1]], axis=1)
		b_dists_mst = np.maximum(b_dists, 1e-9)
		adj = csr_matrix((b_dists_mst, (b_arr[:, 0], b_arr[:, 1])), shape=(n_nodes, n_nodes))
		mst_dists = sp_mst(adj).data
		scale_length = max(scale_base, float(np.percentile(mst_dists, 99))) if len(mst_dists) > 0 else scale_base
	else:
		b_dists = np.empty(0, dtype=np.float64)
		scale_length = scale_base

	G.graph["scale_length"] = float(scale_length)

	# 3. Backbone weights (floored at min_weight)
	u_arr = b_arr[:, 0].copy() if len(b_arr) > 0 else np.empty(0, dtype=np.int64)
	v_arr = b_arr[:, 1].copy() if len(b_arr) > 0 else np.empty(0, dtype=np.int64)
	d_arr = b_dists
	if len(b_arr) > 0:
		w_arr = np.maximum(
			_compute_adaptive_weights(
				u_arr, v_arr, d_arr, local_scales, scale_base, scale_length, use_local_scale
			),
			min_weight,
		)
	else:
		w_arr = np.empty(0, dtype=np.float64)

	# 4. Vectorized k-NN augmentation + colocated-safe self-loop guard
	if init_knn is not None and init_knn > 0:
		knn_k = min(init_knn + 1, n_nodes)
		knn_dists, knn_indices = tree.query(coords, k=knn_k, workers=-1)
		if knn_indices.ndim == 1:
			knn_indices = knn_indices[:, None]
			knn_dists = knn_dists[:, None]
		row_ids = np.arange(n_nodes, dtype=np.int64)[:, None]
		is_self = knn_indices == row_ids
		keep_slot = ~is_self
		keep_slot[~is_self.any(axis=1), -1] = False

		u_knn = np.broadcast_to(row_ids, knn_indices.shape)[keep_slot]
		v_knn = knn_indices[keep_slot].astype(np.int64)
		d_knn = knn_dists[keep_slot]
		w_knn = _compute_adaptive_weights(
			u_knn, v_knn, d_knn, local_scales, scale_base, scale_length, use_local_scale
		)
		keep_w = w_knn >= min_weight
		if np.any(keep_w):
			uk_min = np.minimum(u_knn[keep_w], v_knn[keep_w])
			vk_max = np.maximum(u_knn[keep_w], v_knn[keep_w])
			u_all_e = np.concatenate([u_arr, uk_min])
			v_all_e = np.concatenate([v_arr, vk_max])
			d_all_e = np.concatenate([d_arr, d_knn[keep_w]])
			w_all_e = np.concatenate([w_arr, w_knn[keep_w]])
			# Backbone sits first so return_index preserves backbone weights on overlap
			_, uidx = np.unique(u_all_e * n_nodes + v_all_e, return_index=True)
			u_arr, v_arr, d_arr, w_arr = u_all_e[uidx], v_all_e[uidx], d_all_e[uidx], w_all_e[uidx]

	# 5. Component connectivity check (never silently skip merging)
	# use_custom_merger = False
	if merge_components:
		adj_c = csr_matrix(
			(np.ones(len(u_arr), dtype=np.int8), (u_arr, v_arr)),
			shape=(n_nodes, n_nodes),
		)
		n_comp, _ = connected_components(adj_c, directed=False)
		if n_comp > 1:
			u_arr, v_arr, d_arr, w_arr = _bridge_components_boruvka(
				u_arr, v_arr, d_arr, w_arr, coords, n_nodes,
				local_scales, scale_base, scale_length, min_weight, use_local_scale,
			)

	# 6. Dict-free vectorized return path
	if not build_nx and not compute_ricci:
		if len(u_arr) > 0:
			u_sym = np.concatenate([u_arr, v_arr])
			v_sym = np.concatenate([v_arr, u_arr])
			w_sym = np.concatenate([w_arr, w_arr]).astype(np.float64)
			order = np.argsort(u_sym * n_nodes + v_sym)
			edges_sta = np.vstack([u_sym[order], v_sym[order]])
			weights_sta = w_sym[order]
			degrees_sta = np.bincount(u_sym, weights=w_sym, minlength=n_nodes).astype(np.float64)
		else:
			edges_sta = np.empty((2, 0), dtype=np.int64)
			weights_sta = np.empty(0, dtype=np.float64)
			degrees_sta = np.zeros(n_nodes, dtype=np.float64)
		return G, edges_sta, weights_sta, degrees_sta

	# 7. Populate NetworkX graph only when requested (or needed for Ricci / custom merger)
	if len(u_arr) > 0:
		G.add_edges_from(
			(int(u), int(v), {"dist": float(d), "weight": float(w), "immutable": True})
			for u, v, d, w in zip(u_arr, v_arr, d_arr, w_arr)
		)

	if compute_ricci:
		for u, v in G.edges():
			w_e = G[u][v]["weight"]
			sum_u = sum(np.sqrt(w_e / max(G[u][n]["weight"], 1e-9)) for n in G.neighbors(u) if n != v)
			sum_v = sum(np.sqrt(w_e / max(G[v][n]["weight"], 1e-9)) for n in G.neighbors(v) if n != u)
			G[u][v]["ricci"] = float(2.0 - sum_u - sum_v)

	edges_sta, weights_sta, degrees_sta = convert_graph(G)
	return G, edges_sta, weights_sta, degrees_sta




def build_src_edges_and_weights(
	extractor,
	lvl_dict: dict,
	X_3d_lla: np.ndarray,
	n_even: int,
	n_cycles: int,
	dt_cycle: float,
	dt_odd_offset: float,
	rbest: np.ndarray,
	mn: np.ndarray,
	use_spherical: bool,
	weighted: bool = True,
	min_weight: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
	indptr = extractor.src_csr_indptr.cpu().numpy()
	indices = extractor.src_csr_indices.cpu().numpy()
	dcs = extractor.src_csr_dc.cpu().numpy()

	n_3d = len(X_3d_lla)
	u_csr = np.repeat(np.arange(n_3d, dtype=np.int64), np.diff(indptr))
	v_csr = indices.astype(np.int64)

	if weighted and len(u_csr) > 0:
		# Compute weights once on the 3D CSR so w(u, v, dc) stays cycle-invariant
		eff_xy_km = max(float(lvl_dict["eff_sigmas_level"]["sigma_xy"]) / 1000.0, 1e-6)
		eff_t = max(float(lvl_dict["eff_sigmas_level"]["sigma_t"]), 1e-6)
		depth_boost = float(lvl_dict["depth_boost"])

		earth_a = 6371e3 if use_spherical else WGS84_A
		earth_e = 0.0 if use_spherical else float(np.sqrt(WGS84_E2))
		X_3d_cart = (rbest @ (lla2ecef(X_3d_lla, e=earth_e, a=earth_a) - mn).T).T
		with torch.no_grad():
			X_3d_warped_km = (
				warp_cart_ellipsoidal_torch(
					torch.as_tensor(X_3d_cart, dtype=torch.float64),
					rbest=torch.as_tensor(rbest, dtype=torch.float64),
					mn=torch.as_tensor(mn, dtype=torch.float64).reshape(1, 3),
					depth_boost=depth_boost,
					use_spherical=use_spherical,
				).numpy()
				/ 1000.0
			)

		t_base = np.zeros(n_3d, dtype=np.float64)
		t_base[n_even:] = dt_odd_offset

		dx_norm = np.linalg.norm(X_3d_warped_km[u_csr] - X_3d_warped_km[v_csr], axis=1) / eff_xy_km
		dt_norm = np.abs(t_base[v_csr] + dcs * dt_cycle - t_base[u_csr]) / eff_t
		w_csr = np.clip(np.exp(-np.hypot(dx_norm, dt_norm)), min_weight, 1.0).astype(np.float32)
	else:
		w_csr = np.ones(len(u_csr), dtype=np.float32)

	# Tile across cycles c -> c + dc
	u_parts, v_parts, w_parts = [], [], []
	for c in range(n_cycles):
		c_nbr = c + dcs
		ok = (c_nbr >= 0) & (c_nbr < n_cycles)
		if np.any(ok):
			u_parts.append(c * n_3d + u_csr[ok])
			v_parts.append(c_nbr[ok] * n_3d + v_csr[ok])
			w_parts.append(w_csr[ok])

	if not u_parts:
		return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)

	u_all = np.concatenate(u_parts)
	v_all = np.concatenate(v_parts)
	w_all = np.concatenate(w_parts)

	keep = u_all != v_all  # drop self-loops so _ensure_star_weights's w.max() stays clean
	u_all, v_all, w_all = u_all[keep], v_all[keep], w_all[keep]
	if len(u_all) == 0:
		return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)

	# Symmetrize & deduplicate by MAX weight (avoids sum_duplicates() adding overlaps)
	u_sym = np.concatenate([u_all, v_all])
	v_sym = np.concatenate([v_all, u_all])
	w_sym = np.concatenate([w_all, w_all])
	n_src = n_3d * n_cycles
	keys = u_sym * n_src + v_sym

	order = np.lexsort((-w_sym, keys))
	keys_s = keys[order]
	first = np.empty(len(keys_s), dtype=bool)
	first[0] = True
	first[1:] = keys_s[1:] != keys_s[:-1]
	sel = order[first]

	return np.vstack([u_sym[sel], v_sym[sel]]).astype(np.int64), w_sym[sel].astype(np.float32)


def build_staggered_source_graph(
	level_dict: dict,
	intra_dict: dict,
	ftrns1,
	scale_time: float,
	dt_cycle: float = None,
	dt_odd_offset: float = None,
	n_cycles: int = 1,
	k_trgt: int = 12,
	extra_knn: int = 0,
	min_weight: float = 0.05,
	use_local_scale: bool = True,
	depth_boost: float = None,
	use_spherical: bool = False,
) -> tuple[nx.Graph, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""
	Weights the single-level staggered 4D lattice (`level_dict` + `intra_dict`) using
	`build_static_graph`'s locally adaptive cubic-mean edge weights in the exact ellipsoidal
	warped manifold (`get_warped_metric_space`), matching `warp_cart_ellipsoidal_torch` in the GNN.
	"""
	x_even = np.asarray(level_dict["X_even"], dtype=np.float64)
	x_odd = np.asarray(level_dict["X_odd"], dtype=np.float64)
	n_even, n_odd = len(x_even), len(x_odd)
	n_cycle_nodes = n_even + n_odd

	# if depth_boost is None:
	# 	depth_boost = float(level_dict.get("depth_boost", 1.0))

	temp_step = level_dict.get("temporal_step", {})
	if dt_cycle is None:
		dt_cycle = float(
			temp_step.get(
				"dt",
				level_dict.get("dt_cycle", level_dict.get("label_sigmas", {}).get("sigma_t", 1.0)),
			)
		)
	if dt_odd_offset is None:
		dt_odd_offset = float(temp_step.get("dt_odd_offset", 0.5 * dt_cycle))


	if "depth_boost" not in level_dict and depth_boost is None:
		raise KeyError("Missing 'depth_boost' in level_dict; pass depth_boost explicitly.")

	if depth_boost is None:
		depth_boost = float(level_dict["depth_boost"])

	x_cart_even_km = get_warped_metric_space(
		x_even[:, :3],
		depth_boost=depth_boost,
		scale_t=None,
		return_physical_units=True,
		use_spherical=use_spherical,
	)[:, :3] / 1000.0
	x_cart_odd_km = get_warped_metric_space(
		x_odd[:, :3],
		depth_boost=depth_boost,
		scale_t=None,
		return_physical_units=True,
		use_spherical=use_spherical,
	)[:, :3] / 1000.0

	x_cart_cycle_km = np.vstack([x_cart_even_km, x_cart_odd_km])

	t_even_sec = x_even[:, 3:4] if x_even.shape[1] >= 4 else np.zeros((n_even, 1), dtype=np.float64)
	t_odd_sec = (
		x_odd[:, 3:4]
		if x_odd.shape[1] >= 4
		else np.full((n_odd, 1), dt_odd_offset, dtype=np.float64)
	)
	t_cycle_sec = np.vstack([t_even_sec, t_odd_sec]).reshape(-1)
	t_cycle_km = (scale_time * t_cycle_sec[:, None]) / 1000.0
	coords_cycle_4d_km = np.concatenate([x_cart_cycle_km, t_cycle_km], axis=1)

	# 2. Extract and offset the 4 parity edge sets from build_multires_staggered_graphs
	edge_parts = []
	parity_specs = [
		("even_to_even", 0, 0),
		("odd_to_odd", n_even, n_even),
		("even_to_odd", 0, n_even),
		("odd_to_even", n_even, 0),
	]
	for key, u_off, v_off in parity_specs:
		if key in intra_dict and intra_dict[key] is not None:
			ei = intra_dict[key][0] if isinstance(intra_dict[key], tuple) else intra_dict[key]
			ei = np.asarray(ei, dtype=np.int64)
			if ei.size > 0:
				if ei.shape[0] != 2:
					ei = ei.T
				edge_parts.append(np.vstack([ei[0] + u_off, ei[1] + v_off]))

	preset_cycle = np.hstack(edge_parts) if edge_parts else np.empty((2, 0), dtype=np.int64)

	# 3. Replicate staggered cycle across `n_cycles` time steps
	if n_cycles <= 1:
		coords_4d_km = coords_cycle_4d_km
		t_sec = t_cycle_sec
		preset_edges = preset_cycle
	else:
		dt_cycle_km = (scale_time * dt_cycle) / 1000.0
		coords_list, t_sec_list, all_edges = [], [], []
		for c in range(n_cycles):
			off = c * n_cycle_nodes
			c_coords = coords_cycle_4d_km.copy()
			c_coords[:, 3] += c * dt_cycle_km
			coords_list.append(c_coords)
			t_sec_list.append(t_cycle_sec + c * dt_cycle)

			if preset_cycle.size > 0:
				all_edges.append(preset_cycle + off)

			if c < n_cycles - 1:
				next_off = (c + 1) * n_cycle_nodes
				same_nodes = np.arange(n_cycle_nodes, dtype=np.int64)
				all_edges.append(np.vstack([off + same_nodes, next_off + same_nodes]))
				if "odd_to_even" in intra_dict and intra_dict["odd_to_even"] is not None:
					ei_oe = (
						intra_dict["odd_to_even"][0]
						if isinstance(intra_dict["odd_to_even"], tuple)
						else intra_dict["odd_to_even"]
					)
					ei_oe = np.asarray(ei_oe, dtype=np.int64)
					if ei_oe.size > 0:
						if ei_oe.shape[0] != 2:
							ei_oe = ei_oe.T
						all_edges.append(np.vstack([off + n_even + ei_oe[0], next_off + ei_oe[1]]))

		coords_4d_km = np.vstack(coords_list)
		t_sec = np.concatenate(t_sec_list)
		preset_edges = np.hstack(all_edges) if all_edges else np.empty((2, 0), dtype=np.int64)


	G_src, edges_src, weights_src, degrees_src = build_static_graph(
			coords=coords_4d_km,
			k_trgt=k_trgt,
			init_knn=extra_knn,  # <-- 0 instead of None!
			min_weight=min_weight,
			use_local_scale=use_local_scale,
			use_rng=False,
			preset_edges=preset_edges,
			merge_components=False,
			build_nx=False,
		)


	if not np.isfinite(t_sec).all() or np.max(np.abs(t_sec)) > 1e12:
		raise ValueError(
			f"build_staggered_source_graph produced invalid t_sec: "
			f"min={t_sec.min():.3e}, max={t_sec.max():.3e}"
		)

	return G_src, coords_4d_km, t_sec, edges_src, weights_src, degrees_src




def convert_graph(G):
	"""
	Fast, memory-efficient sparse replacement for convert_graph.
	Returns:
		edges: int64 array of shape (2, 2 * num_edges)
		weights: float64 array of edge weights
		degree_values: float64 array of weighted node degrees
	"""
	# 1. Sort nodes for consistent indexing
	nodelist = sorted(G.nodes())
	
	# 2. Extract sparse matrix directly (COO format gives COO arrays i1, i2)
	adj_coo = nx.to_scipy_sparse_array(
		G, nodelist=nodelist, weight="weight", format="coo", dtype=np.float64
	)
	edges = np.vstack((adj_coo.row, adj_coo.col)).astype(np.int64)
	weights = adj_coo.data.astype(np.float64, copy=False)
	
	# 4. Compute weighted degrees using NetworkX in exact nodelist order
	degree_dict = dict(G.degree(weight='weight'))
	degree_values = np.array([degree_dict[n] for n in nodelist], dtype=np.float64)
	# edges = edges[:, np.lexsort((edges[1,:], edges[0,:]))]
	
	order = np.lexsort((edges[1, :], edges[0, :]))
	edges = edges[:, order]
	weights = weights[order]

	return edges, weights, degree_values




#################################
######## Verify Graphs ##########
#################################


def summarize_multires_grids(levels_out, multires_graph=None, use_spherical=False):
	"""
	Prints a concise physical health table across all resolution levels:
	  - Node counts (`N_even`, `N_odd`) and component count (`n_comp`, with spread flag)
	  - Target Jacobian label widths (`lbl_xy`, `lbl_z`, `lbl_t`)
	  - Measured parity NN spacing (`d_par`) vs. joint staggered spacing (`d_jnt`)
	  - Single scalar effective widths per level (`eff_xy`, `eff_z`)
	  - Intra-level & cross-level mean node degrees (if `multires_graph` is provided)
	"""
	print("=" * 104)
	print(
		f"{'Lvl':<4} {'Name':<7} {'N_even':>7} {'N_odd':>7} {'Cmp':>4} | "
		f"{'lbl_xy':>7} {'lbl_z':>7} {'lbl_t':>6} | "
		f"{'d_par':>7} {'d_jnt':>7} {'eff_xy':>7} {'eff_z':>7}"
	)
	print("-" * 104)

	for lvl_data in levels_out:
		lvl = lvl_data["level"]
		name = lvl_data["name"]
		boost = lvl_data["depth_boost"]
		X_e = lvl_data["X_even"]
		X_o = lvl_data["X_odd"]
		lbl = lvl_data["label_sigmas"]
		eff_lvl = lvl_data["eff_sigmas_level"]
		n_comp = len(lvl_data.get("eff_sigmas_by_comp", {0: None}))
		spread = float(lvl_data.get("comp_sigma_spread_ratio", 1.0))
		cmp_str = f"{n_comp}{'*' if spread > 1.5 else ''}"

		def _med_nn(pts):
			if len(pts) < 2:
				return np.nan
			w = get_warped_metric_space(
				pts, depth_boost=boost, scale_t=None, return_physical_units=True, use_spherical=use_spherical
			)[:, :3]
			d, _ = cKDTree(w).query(w, k=2)
			return float(np.median(d[:, 1]))

		d_par = 0.5 * (_med_nn(X_e) + _med_nn(X_o))
		X_joint = np.vstack([X_e, X_o]) if (len(X_e) + len(X_o)) > 0 else np.empty((0, 3))
		d_jnt = _med_nn(X_joint)

		print(
			f"{lvl:<4} {name:<7} {len(X_e):>7d} {len(X_o):>7d} {cmp_str:>4} | "
			f"{lbl['sigma_xy']/1e3:>6.2f}k {lbl['sigma_z']/1e3:>6.2f}k {lbl['sigma_t']:>5.2f}s | "
			f"{d_par/1e3:>6.2f}k {d_jnt/1e3:>6.2f}k "
			f"{eff_lvl['sigma_xy']/1e3:>6.2f}k {eff_lvl['sigma_z']/1e3:>6.2f}k"
		)

	if multires_graph is not None:
		print("-" * 104)
		for ig in multires_graph["intra_graphs"]:
			lvl = ig["level"]
			n_e = max(len(levels_out[lvl]["X_even"]), 1)
			n_o = max(len(levels_out[lvl]["X_odd"]), 1)
			deg_ee = ig["even_to_even"][0].shape[1] / n_e
			deg_oo = ig["odd_to_odd"][0].shape[1] / n_o
			deg_eo = ig["even_to_odd"][0].shape[1] / n_e
			print(
				f"Intra L{lvl} ({ig['name']}): "
				f"deg(E->E)={deg_ee:.1f}, deg(O->O)={deg_oo:.1f}, deg(E->O)={deg_eo:.1f}"
			)
		for cg in multires_graph["cross_graphs"]:
			fl, cl = cg["fine_level"], cg["coarse_level"]
			n_fe = max(len(levels_out[fl]["X_even"]), 1)
			n_ce = max(len(levels_out[cl]["X_even"]), 1)
			deg_f2c = cg["fine_to_coarse_even"][0].shape[1] / n_fe
			deg_c2f = cg["coarse_to_fine_even"][0].shape[1] / n_ce
			print(
				f"Cross L{fl}({cg['fine_name']}) <-> L{cl}({cg['coarse_name']}): "
				f"deg(F->C)={deg_f2c:.1f}, deg(C->F)={deg_c2f:.1f}"
			)
	print("=" * 104)


def check_boundary_densities_3d(x_grid, lat_range, lon_range, depth_range, use_global=False, use_spherical=False):
	"""
	3D WGS84/Spherical boundary edge-to-bulk density ratio check (ideal = 1.0).
	"""
	N = len(x_grid)
	if N < 10:
		return {"Lat": 1.0, "Lon": 1.0, "Depth": 1.0}

	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	# 1. Latitude (Authalic area-preserving coordinate)
	q_actual = get_wgs84_area_val(x_grid[:, 0]) if not use_spherical else np.sin(np.deg2rad(x_grid[:, 0]))
	q_min = get_wgs84_area_val(lat_range[0]) if not use_spherical else np.sin(np.deg2rad(lat_range[0]))
	q_max = get_wgs84_area_val(lat_range[1]) if not use_spherical else np.sin(np.deg2rad(lat_range[1]))
	val_lat = (q_actual - q_min) / (q_max - q_min + 1e-12)

	# 2. Depth (3D volumetric shell fraction)
	r_actual = np.linalg.norm(lla2ecef(x_grid[:, :3], e=e_ecc, a=a), axis=1)
	r_b0 = np.linalg.norm(lla2ecef(np.c_[x_grid[:, :2], np.full(N, depth_range[0])], e=e_ecc, a=a), axis=1)
	r_b1 = np.linalg.norm(lla2ecef(np.c_[x_grid[:, :2], np.full(N, depth_range[1])], e=e_ecc, a=a), axis=1)
	r_min_i = np.minimum(r_b0, r_b1)
	r_max_i = np.maximum(r_b0, r_b1)
	val_depth = (r_actual**3 - r_min_i**3) / (r_max_i**3 - r_min_i**3 + 1e-12)

	# 3. Longitude (wrapped relative to lon_range[0])
	if not use_global:
		dlon_tot = dlon_diff(lon_range)
		dlon_pt = (x_grid[:, 1] - lon_range[0]) % 360.0
		val_lon = dlon_pt / (dlon_tot + 1e-12)
	else:
		val_lon = None

	boundary_health = {}
	for name, val in [("Lat", val_lat), ("Lon", val_lon), ("Depth", val_depth)]:
		if val is None:
			boundary_health[name] = 1.0
		else:
			ratio, _ = get_simple_density_ratio(np.clip(val, 0.0, 1.0), N)
			boundary_health[name] = float(ratio)

	return boundary_health


def compute_final_grid_health_3d(
	x_grid,
	depth_boost,
	lat_range,
	lon_range,
	depth_range,
	buffer_scale=1.5,
	volume_3d_warped=None,
	x_grid_odd=None,
	label="",
	use_global=False,
	use_spherical=False,
):
	"""
	Spatial 3D WGS84/Spherical Grid Health Report.
	Evaluates:
	  1. 3D Warped Metric Uniformity (CV NN, 3D Poisson Normalized Mean, Void Ratio)
	  2. Physical Spatial Neighbor Marginals (Avg/Min/CV gap in km)
	  3. Boundary & Edge Bias Ratios (Lat, Lon, Depth; ideal = 1.0)
	  4. WGS84/Spherical Transparency (CDF R^2 scores; ideal > 0.99)
	  5. Optional Staggered Parity Interleaving Check (when `x_grid_odd` is provided)
	"""
	N = len(x_grid)
	if N < 4:
		print(f"[Grid Health 3D {label}] Too few nodes (N={N}).")
		return {}

	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	if volume_3d_warped is None:
		r_min, r_max = compute_ellipsoid_r_bounds(
			lat_range, depth_range, use_global=use_global, use_spherical=use_spherical
		)
		_, volume_3d_warped, _, _, _, _ = compute_warped_expected_spacing(
			N,
			lat_range,
			lon_range,
			depth_range,
			use_time=False,
			depth_boost=depth_boost,
			use_global=use_global,
			r_min=r_min,
			r_max=r_max,
			earth_radius=a,
			use_spherical=use_spherical
		)

	# 1. Warped 3D metric distances
	x_metric_3d = get_warped_metric_space(
		x_grid[:, :3],
		depth_boost=depth_boost,
		scale_t=None,
		return_physical_units=True,
		use_spherical=use_spherical,
	)[:, :3]
	tree_3d = cKDTree(x_metric_3d)
	dist_3d, idx_nn = tree_3d.query(x_metric_3d, k=2, workers=-1)
	nn_3d = dist_3d[:, 1]
	nn_indices = idx_nn[:, 1]
	cv_3d = float(np.std(nn_3d) / (np.mean(nn_3d) + 1e-9))

	# 3D Poisson NN constant = 0.55396; 3D HCP crystal limit = 2.0259x Poisson;
	# Isotropic 3D blue-noise FPS packing naturally achieves ~1.40-1.50x Poisson (~70-74% HCP).
	expected_poisson_mean = 0.55396 * (volume_3d_warped / N) ** (1.0 / 3.0)
	norm_mean = float(np.mean(nn_3d) / (expected_poisson_mean + 1e-9))
	hcp_efficiency = float(norm_mean / 2.0259)
	void_ratio = float(np.quantile(nn_3d, 0.99) / (np.mean(nn_3d) + 1e-9))

	# 2. Physical spatial marginals (in km)
	x_phys_3d_km = lla2ecef(x_grid[:, :3], e=e_ecc, a=a) / 1000.0
	dist_space_km = np.linalg.norm(x_phys_3d_km - x_phys_3d_km[nn_indices], axis=1)
	avg_space_km = float(np.mean(dist_space_km))
	min_space_km = float(np.min(dist_space_km))
	cv_space = float(np.std(dist_space_km) / (avg_space_km + 1e-9))

	# Predicted 3D blue-noise FPS spacing in warped km (~0.80 * (V/N)^(1/3))
	expected_dx_warped_km = (0.80 * (volume_3d_warped / N) ** (1.0 / 3.0)) / 1000.0
	collision_count = int(np.sum(nn_3d < nn_3d.mean() * 0.65))

	# 3. Boundary & edge density bias
	boundary_health = check_boundary_densities_3d(
		x_grid, lat_range, lon_range, depth_range, use_global=use_global, use_spherical=use_spherical
	)
	bias_lat = boundary_health["Lat"]
	bias_lon = boundary_health["Lon"]
	bias_depth = boundary_health["Depth"]

	# 4. WGS84 / Spherical Transparency (CDF R^2 scores)
	cdf_r2s = {}
	emp_cdf = np.arange(N) / max(N - 1, 1)

	q = get_wgs84_area_val(x_grid[:, 0]) if not use_spherical else np.sin(np.deg2rad(x_grid[:, 0]))
	q_min = get_wgs84_area_val(lat_range[0]) if not use_spherical else np.sin(np.deg2rad(lat_range[0]))
	q_max = get_wgs84_area_val(lat_range[1]) if not use_spherical else np.sin(np.deg2rad(lat_range[1]))
	cdf_r2s["Lat"] = float(r2_score(emp_cdf, np.sort((q - q_min) / (q_max - q_min + 1e-12))))

	if not use_global:
		dlon_tot = dlon_diff(lon_range)
		dlon_pt = (x_grid[:, 1] - lon_range[0]) % 360.0
		cdf_r2s["Lon"] = float(r2_score(emp_cdf, np.sort(dlon_pt / (dlon_tot + 1e-12))))
	else:
		lon_u = ((x_grid[:, 1] + 180.0) % 360.0) / 360.0
		cdf_r2s["Lon"] = float(r2_score(emp_cdf, np.sort(lon_u)))

	r_min_l = np.linalg.norm(lla2ecef(np.hstack([x_grid[:, :2], np.full((N, 1), depth_range[0])]), e=e_ecc, a=a), axis=1)
	r_max_l = np.linalg.norm(lla2ecef(np.hstack([x_grid[:, :2], np.full((N, 1), depth_range[1])]), e=e_ecc, a=a), axis=1)
	r_act = np.linalg.norm(lla2ecef(x_grid[:, :3], e=e_ecc, a=a), axis=1)
	r_lo_i = np.minimum(r_min_l, r_max_l)
	r_hi_i = np.maximum(r_min_l, r_max_l)
	vol_f = (r_act**3 - r_lo_i**3) / (r_hi_i**3 - r_lo_i**3 + 1e-12)
	cdf_r2s["Depth"] = float(r2_score(emp_cdf, np.sort(vol_f)))

	# 5. Optional staggered parity check (X_even vs X_odd)
	cross_ratio = None
	if x_grid_odd is not None and len(x_grid_odd) >= 4:
		x_odd_w = get_warped_metric_space(
			x_grid_odd[:, :3],
			depth_boost=depth_boost,
			scale_t=None,
			return_physical_units=True,
			use_spherical=use_spherical,
		)[:, :3]
		d_cross, _ = cKDTree(x_odd_w).query(x_metric_3d, k=1, workers=-1)
		cross_ratio = float(np.mean(d_cross) / (np.mean(nn_3d) + 1e-9))

	# --- Terminal Report ---
	title = f"GEOMETRIC GRID HEALTH REPORT ({'SPHERE' if use_spherical else 'WGS84'}-3D)"
	if label:
		title += f" [{label}]"
	print(f"\n{'='*68}")
	print(f"       {title}")
	print(f"{'='*68}")
	print(f"Nodes (N): {N:<8} | d_boost: {depth_boost:<6.2f} | buffer_scale: {buffer_scale:<5.2f}")

	def get_bar(val, ideal_max):
		bar = ["-"] * 20
		pos = int(min(max(val / (ideal_max * 1.5), 0.0), 1.0) * 19)
		bar[pos] = "O"
		return "".join(bar)

	print(f"\n[1] 3D Warped Metric Uniformity")
	print(f"    CV NN:           {cv_3d:.4f}  [{get_bar(cv_3d, 0.25)}] (Goal: <0.20)")
	print(f"    Normalized Mean: {norm_mean:.4f}  [{get_bar(norm_mean, 1.50)}] (Goal: >1.38 in 3D, HCP={hcp_efficiency*100:.1f}%)")
	print(f"    Void Ratio:      {void_ratio:.4f}  [{get_bar(void_ratio, 2.00)}] (Goal: <2.00)")
	print(f"    Collision Check: {collision_count} nodes < 0.65x avg spacing")

	print(f"\n[2] Physical Spatial Spacing")
	print(f"    Predicted Warped Res: {expected_dx_warped_km:.2f} km")
	print(f"    Actual Warped Mean:   {np.mean(nn_3d)/1000.0:.2f} km")
	print(f"    Avg Physical Gap:     {avg_space_km:.2f} km (CV: {cv_space:.3f}, Min: {min_space_km:.2f} km)")
	if cross_ratio is not None:
		print(f"    Parity Interleave:    {cross_ratio:.3f}x same-parity spacing (Ideal: ~0.70-0.85x)")

	print(f"\n[3] Boundary & Edge Health (Bias Ratio, Ideal: 1.00)")
	def format_bias(name, val):
		status = "OK" if 0.75 <= val <= 1.25 else "BIASED"
		return f"    {name:12}: {val:.3f} [{get_bar(val, 1.0)}] ({status})"

	print(format_bias("Depth/Radial", bias_depth))
	print(format_bias("Lat", bias_lat))
	if not use_global:
		print(format_bias("Lon", bias_lon))

	print(f"\n[4] WGS84 / Spherical Transparency (CDF R2 Scores)")
	for name, score in cdf_r2s.items():
		status = "PASS" if score > 0.99 else "WARN"
		bar_len = int(np.clip(score, 0.0, 1.0) * 20)
		print(f"    {name:6} R2: {score:.6f}  [{'#'*bar_len:<20}] {status}")

	print(f"{'='*68}\n")
	return {
		"cv_3d": cv_3d,
		"norm_mean": norm_mean,
		"hcp_efficiency": hcp_efficiency,
		"void_ratio": void_ratio,
		"min_dist_km": min_space_km,
		"collisions": collision_count,
		"boundary_health": boundary_health,
		"cdf_r2s": cdf_r2s,
		"cross_ratio": cross_ratio,
	}




###########################
######## Backup ###########
###########################



def regular_sobolov_backup(
	N,
	lat_range=None,
	lon_range=None,
	depth_range=None,
	time_range=None,
	use_time=False,
	use_global=False,
	scale_time=None,
	depth_boost=1.0,
	N_target=None,
	buffer_scale=0.0,
	use_spherical=False,
	exact_n=False,
	run_checks=False,
):
	"""
	Generates low-discrepancy Sobol points using exact power-of-2 `random_base2(m)`.
	When `buffer_scale > 0.0`, expands lat, lon, and top/bottom depth shells by
	`buffer_scale * L_metric` and returns `(x_grid, mask_inside, vol_ratio)` so FPS
	can pack `round(N_target * vol_ratio)` points freely across the expanded volume
	and then drop the exterior buffer nodes cleanly at the end.
	"""
	a = 6371e3 if use_spherical else 6378137.0
	b = 6371e3 if use_spherical else 6356752.314245
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	ftrns1_abs = (
		lambda x: lla2ecef(x, e=e_ecc, a=a)
		if x.shape[1] == 3
		else np.concatenate((lla2ecef(x, e=e_ecc, a=a), x[:, 3:4]), axis=1)
	)
	ftrns2_abs = (
		lambda x: ecef2lla(x, e=e_ecc, a=a)
		if x.shape[1] == 3
		else np.concatenate((ecef2lla(x, e=e_ecc, a=a), x[:, 3:4]), axis=1)
	)

	d_low, d_high = float(min(depth_range)), float(max(depth_range))
	r_min, r_max = compute_ellipsoid_r_bounds(
		lat_range, [d_low, d_high], use_global=use_global, use_spherical=use_spherical
	)
	dim = 4 if use_time else 3

	if buffer_scale > 0.0:
		N_ref = N_target if N_target is not None else N
		Volume, _, _, L_metric, _, _ = compute_warped_expected_spacing(
			N_ref,
			lat_range,
			lon_range,
			[d_low, d_high],
			time_range,
			use_time=use_time,
			scale_time=scale_time,
			depth_boost=depth_boost,
			use_global=use_global,
			r_min=r_min,
			r_max=r_max,
			earth_radius=a,
			use_spherical=use_spherical
		)

		spatial_buffer_m = L_metric * buffer_scale
		(pLat_min, pLat_max), (pLon_min, pLon_max) = get_ellipsoid_paddings(
			lat_range[0], lat_range[1], spatial_buffer_m
		)
		max_pLon = max(pLon_min, pLon_max)
		pad_depth = (L_metric * buffer_scale) / max(depth_boost, 1e-3)

		if use_global:
			expanded_lat = [-90.0, 90.0]
			expanded_lon = [-180.0, 180.0]
			dlon_exp = 360.0
		else:
			expanded_lat = [max(-90.0, lat_range[0] - pLat_min), min(90.0, lat_range[1] + pLat_max)]
			dlon_orig = dlon_diff(lon_range)
			dlon_exp = min(360.0, dlon_orig + 2.0 * max_pLon)
			expanded_lon = [lon_range[0] - max_pLon, lon_range[0] - max_pLon + dlon_exp]

		# Expand top and bottom depth shells so boundary artifacts form outside [d_low, d_high]
		expanded_depth = [d_low - pad_depth, d_high + pad_depth]

		if use_time:
			pad_time = (L_metric * buffer_scale) / scale_time
			expanded_time = time_range + pad_time
		else:
			expanded_time = None

		r_min_exp, r_max_exp = compute_ellipsoid_r_bounds(
			expanded_lat, expanded_depth, use_global=use_global, use_spherical=use_spherical
		)
		Volume_expanded, _, _, _, _, _ = compute_warped_expected_spacing(
			N_ref,
			expanded_lat,
			expanded_lon,
			expanded_depth,
			expanded_time,
			use_time=use_time,
			scale_time=scale_time,
			depth_boost=depth_boost,
			use_global=use_global,
			r_min=r_min_exp,
			r_max=r_max_exp,
			earth_radius=a,
			use_spherical=use_spherical
		)
		vol_ratio = max(Volume_expanded / max(Volume, 1e-12), 1.0)
		N_updated = int(np.ceil(N * vol_ratio))
		m = int(np.ceil(np.log2(max(N_updated, 2))))
		u = scipy.stats.qmc.Sobol(d=dim, scramble=True).random_base2(m)

		if not use_global:
			phi = expanded_lon[0] + u[:, 0] * dlon_exp
			theta = u_to_geodetic_lat(u[:, 1], expanded_lat)
		else:
			phi = ((2.0 * np.pi * u[:, 0]) - np.pi) * (180.0 / np.pi)
			theta = u_to_geodetic_lat(u[:, 1], [-90.0, 90.0])

		phi_wrapped = (phi + 180.0) % 360.0 - 180.0
		xyz_surface = ftrns1_abs(np.column_stack([theta, phi_wrapped, np.zeros_like(phi)]))

		n = xyz_surface / np.array([a**2, a**2, b**2])
		n_unit = n / np.linalg.norm(n, axis=1, keepdims=True)
		r_surface = np.linalg.norm(xyz_surface, axis=1, keepdims=True)

		# Sample across the full expanded depth shell
		r_top = r_surface + expanded_depth[0]
		r_bot = r_surface + expanded_depth[1]
		h_sampled = (r_bot**3 + u[:, [2]] * (r_top**3 - r_bot**3)) ** (1.0 / 3.0) - r_surface
		xyz = xyz_surface + (n_unit * h_sampled)
		x_grid = ftrns2_abs(xyz)

		if use_time:
			t = -expanded_time + 2.0 * expanded_time * u[:, [3]]
			x_grid = np.concatenate((x_grid, t), axis=1)

		if not use_global:
			lons_wrapped = (x_grid[:, 1] + 180.0) % 360.0 - 180.0
			mask_points = (
				(x_grid[:, 0] >= lat_range[0])
				& (x_grid[:, 0] <= lat_range[1])
				& is_in_lon_range(lons_wrapped, lon_range[0], lon_range[1])
				& (x_grid[:, 2] >= d_low)
				& (x_grid[:, 2] <= d_high)
			)
		else:
			mask_points = (x_grid[:, 2] >= d_low) & (x_grid[:, 2] <= d_high)

		if use_time:
			mask_points = mask_points & (x_grid[:, 3] >= -time_range) & (x_grid[:, 3] <= time_range)

		# Keep ALL expanded candidates so FPS packs the expanded volume freely and drops ghosts at the end
		return x_grid, mask_points, vol_ratio

	else:
		m = int(np.ceil(np.log2(max(N, 2))))
		u = scipy.stats.qmc.Sobol(d=dim, scramble=True).random_base2(m)
		if exact_n:
			u = u[:N]

		if not use_global:
			phi = lon_range[0] + u[:, 0] * dlon_diff(lon_range)
			theta = u_to_geodetic_lat(u[:, 1], lat_range)
		else:
			phi = ((2.0 * np.pi * u[:, 0]) - np.pi) * (180.0 / np.pi)
			theta = u_to_geodetic_lat(u[:, 1], [-90.0, 90.0])

		phi_wrapped = (phi + 180.0) % 360.0 - 180.0
		xyz_surface = ftrns1_abs(np.column_stack([theta, phi_wrapped, np.zeros_like(phi)]))

		n = xyz_surface / np.array([a**2, a**2, b**2])
		n_unit = n / np.linalg.norm(n, axis=1, keepdims=True)
		r_surface = np.linalg.norm(xyz_surface, axis=1, keepdims=True)
		r_top = r_surface + d_low
		r_bot = r_surface + d_high
		h_sampled = (r_bot**3 + u[:, [2]] * (r_top**3 - r_bot**3)) ** (1.0 / 3.0) - r_surface
		xyz = xyz_surface + (n_unit * h_sampled)
		x_grid = ftrns2_abs(xyz)

		if use_time:
			t = -time_range + 2.0 * time_range * u[:, [3]]
			x_grid = np.concatenate((x_grid, t), axis=1)

		mask_points = np.ones(len(x_grid), dtype=bool)
		return x_grid, mask_points, 1.0



def partition_and_prune_resolution_levels_backup(
	grid_lla,
	smoothed_res,
	lat_range,
	lon_range,
	depth_range,
	max_levels=3,
	z_weight=0.35, # 0.5
	min_split_ratio=2.0,
	min_nodes_per_comp=16,
	min_vol_frac=0.01,
	use_global=False,
	use_spherical=False,
):
	a = 6371e3 if use_spherical else 6378137.0
	e_ecc = 0.0 if use_spherical else 0.0818191908426215

	N = len(grid_lla)
	sig_xy = np.asarray(smoothed_res["sigma_xy"], dtype=np.float64)
	sig_z = np.asarray(smoothed_res["sigma_z"], dtype=np.float64)
	sig_t = np.asarray(smoothed_res["sigma_t"], dtype=np.float64)

	sig_eff = (np.maximum(sig_xy, 1.0) ** (1.0 - z_weight)) * (np.maximum(sig_z, 1.0) ** z_weight)

	s_lo = float(np.quantile(sig_eff, 0.05))
	s_hi = float(np.quantile(sig_eff, 0.95))
	dyn_ratio = s_hi / max(s_lo, 1.0)

	if max_levels <= 1 or dyn_ratio < min_split_ratio:
		n_levels = 1
		thresholds = []
	elif max_levels == 2 or dyn_ratio < (min_split_ratio ** 2):
		n_levels = 2
		thresholds = [np.sqrt(s_lo * s_hi)]
	else:
		n_levels = 3
		thresholds = [s_lo * (dyn_ratio ** (1.0 / 3.0)), s_lo * (dyn_ratio ** (2.0 / 3.0))]

	level_ids = np.zeros(N, dtype=np.int32)
	for t in thresholds:
		level_ids += (sig_eff > t).astype(np.int32)

	r_min, r_max = compute_ellipsoid_r_bounds(
		lat_range, depth_range, use_global=use_global, use_spherical=use_spherical
	)
	_, _, _, L_grid, _, _ = compute_warped_expected_spacing(
		N, lat_range, lon_range, depth_range,
		use_time=False, use_global=use_global, r_min=r_min, r_max=r_max, earth_radius=a, use_spherical=use_spherical
	)
	# dlon = 2.0 * np.pi if use_global else np.deg2rad(abs(lon_range[1] - lon_range[0]))
	# dlon = np.deg2rad(dlon_diff(lon_range))
	# dlon = 2.0 * np.pi if use_global else np.deg2rad(dlon_diff(lon_range))
	sin_diff = 2.0 if use_global else abs(
		np.sin(np.deg2rad(lat_range[1])) - np.sin(np.deg2rad(lat_range[0]))
	)
	# vol_total = (a ** 2) * dlon * sin_diff * abs(r_max - r_min)

	vol_total = compute_shell_volume_m3(lat_range, lon_range, depth_range, use_global=use_global, use_spherical=use_spherical)

	vol_per_sample = vol_total / max(N, 1)

	grid_ecef = lla2ecef(grid_lla, e=e_ecc, a=a)
	conn_radius = 2.2 * L_grid

	if n_levels > 1:
		for lvl in range(n_levels - 1):
			active_idx = np.where(level_ids <= lvl)[0]
			if len(active_idx) == 0:
				continue

			cell_vol = float(np.median((sig_xy[active_idx] ** 2) * sig_z[active_idx]))
			min_vol_lvl = max(min_nodes_per_comp * cell_vol, min_vol_frac * vol_total)
			min_samples_lvl = max(int(np.ceil(min_vol_lvl / vol_per_sample)), 4)

			_, comp_labels = _fast_ecefs_connected_components(grid_ecef[active_idx], conn_radius)
			comp_counts = np.bincount(comp_labels)

			small_comps = np.where(comp_counts < min_samples_lvl)[0]
			if len(small_comps) > 0:
				demote_mask = np.isin(comp_labels, small_comps)
				level_ids[active_idx[demote_mask]] = lvl + 1

		unique_lvls = np.unique(level_ids)
		if len(unique_lvls) < n_levels:
			remap = {old: new for new, old in enumerate(unique_lvls)}
			level_ids = np.array([remap[v] for v in level_ids], dtype=np.int32)
			n_levels = len(unique_lvls)

	if n_levels == 1:
		tier_names = ["coarse"]
	elif n_levels == 2:
		tier_names = ["fine", "coarse"]
	else:
		tier_names = ["fine", "medium", "coarse"]

	level_summaries = []
	refined_components = {}

	for lvl in range(n_levels):
		lvl_mask = np.ones(N, dtype=bool) if lvl == n_levels - 1 else (level_ids <= lvl)
		shell_mask = level_ids == lvl
		stats_mask = shell_mask if np.any(shell_mask) else lvl_mask

		level_summaries.append({
			"level": lvl,
			"name": tier_names[lvl],
			"n_samples": int(np.sum(lvl_mask)),
			"volume_m3": float(np.sum(lvl_mask) * vol_per_sample),
			"sigma_xy_median": float(np.median(sig_xy[stats_mask])),
			"sigma_z_median": float(np.median(sig_z[stats_mask])),
			"sigma_t_median": float(np.median(sig_t[stats_mask])),
			"sigma_xy_mean": float(np.mean(sig_xy[stats_mask])),
			"sigma_z_mean": float(np.mean(sig_z[stats_mask])),
			"sigma_t_mean": float(np.mean(sig_t[stats_mask])),
		})

		if lvl < n_levels - 1:
			active_idx = np.where(lvl_mask)[0]
			n_comp, comp_labels = _fast_ecefs_connected_components(grid_ecef[active_idx], conn_radius)

			comps_list = []
			for cid in range(n_comp):
				c_idx = active_idx[comp_labels == cid]
				c_lla = grid_lla[c_idx]
				c_shell = c_idx[level_ids[c_idx] == lvl]
				c_stat = c_shell if len(c_shell) > 0 else c_idx

				lon_rad = np.deg2rad(c_lla[:, 1])
				mean_lon = np.rad2deg(np.arctan2(np.mean(np.sin(lon_rad)), np.mean(np.cos(lon_rad))))
				ang_diffs = ((c_lla[:, 1] - mean_lon + 180.0) % 360.0) - 180.0
				c_lon_min = ((mean_lon + float(ang_diffs.min()) + 180.0) % 360.0) - 180.0
				c_lon_max = c_lon_min + float(ang_diffs.max() - ang_diffs.min())

				comps_list.append({
					"comp_id": int(cid),
					"probe_indices": c_idx,
					"n_samples": int(len(c_idx)),
					"volume_m3": float(len(c_idx) * vol_per_sample),
					"lat_range": [float(c_lla[:, 0].min()), float(c_lla[:, 0].max())],
					"lon_range": [float(c_lon_min), float(c_lon_max)],
					"depth_range": [float(c_lla[:, 2].min()), float(c_lla[:, 2].max())],
					"sigma_xy_median": float(np.median(sig_xy[c_stat])),
					"sigma_z_median": float(np.median(sig_z[c_stat])),
					"sigma_t_median": float(np.median(sig_t[c_stat])),
					"sigma_xy_mean": float(np.mean(sig_xy[c_stat])),
					"sigma_z_mean": float(np.mean(sig_z[c_stat])),
					"sigma_t_mean": float(np.mean(sig_t[c_stat])),
				})

			comps_list.sort(key=lambda d: -d["volume_m3"])
			refined_components[lvl] = comps_list

	return {
		"level_ids": level_ids,
		"n_levels": n_levels,
		"tier_names": tier_names,
		"thresholds": thresholds,
		"level_summaries": level_summaries,
		"refined_components": refined_components,
	}


def build_staggered_3d_grids_balanced_backup(
	candidates_lla,
	target_N_per_parity,
	depth_boost=1.0,
	vol_ratio=1.0,
	lat_range=None,
	lon_range=None,
	depth_range=None,
	use_global=False,
	carve_tree=None,
	carve_tol_m=None,
	k_graph=12,
	n_relax_iters=40,
	t_init=0.45,
	device="cpu",
	use_spherical=False,
):
	N_target_joint = 2 * target_N_per_parity
	N_expanded = max(int(round(N_target_joint * max(vol_ratio, 1.0))), N_target_joint)

	# 1. Pack expanded domain freely with FPS
	X_pool_exp = farthest_point_sampling(
		candidates_lla,
		target_N=N_expanded,
		scale_time=None,
		depth_boost=depth_boost,
		mask_candidates=None,
		use_spherical=use_spherical,
		device=device,
	)

	# 2. Drop exterior buffer points so the surviving interior has zero boundary artifacts
	if lat_range is not None and lon_range is not None and depth_range is not None:
		d_lo, d_hi = float(min(depth_range)), float(max(depth_range))
		if not use_global:
			lons_w = (X_pool_exp[:, 1] + 180.0) % 360.0 - 180.0
			in_box = (
				(X_pool_exp[:, 0] >= lat_range[0])
				& (X_pool_exp[:, 0] <= lat_range[1])
				& is_in_lon_range(lons_w, lon_range[0], lon_range[1])
				& (X_pool_exp[:, 2] >= d_lo)
				& (X_pool_exp[:, 2] <= d_hi)
			)
		else:
			in_box = (X_pool_exp[:, 2] >= d_lo) & (X_pool_exp[:, 2] <= d_hi)

		if carve_tree is not None and carve_tol_m is not None:
			a = 6371e3 if use_spherical else 6378137.0
			e_ecc = 0.0 if use_spherical else 0.0818191908426215
			d_carve, _ = carve_tree.query(lla2ecef(X_pool_exp, e=e_ecc, a=a), k=1, workers=-1)
			in_box = in_box & (d_carve <= carve_tol_m)

		X_pool = X_pool_exp[in_box]
	else:
		X_pool = X_pool_exp

	# n_eff = len(X_pool) // 2
	n_eff = min(len(X_pool) // 2, target_N_per_parity)
	if n_eff < 2:
		return np.empty((0, 3)), np.empty((0, 3))
	N_total = 2 * n_eff
	X_pool = X_pool[:N_total]

	# 3. Build symmetric inverse-distance weighted k-NN graph in warped 3D metric space
	pts_metric = get_warped_metric_space(
		X_pool,
		depth_boost=depth_boost,
		scale_t=None,
		density_weights=None,
		return_physical_units=True,
		use_spherical=use_spherical,
	)[:, :3]

	# k_nn = min(k_graph + 1, N_total)
	# dists, nbrs = cKDTree(pts_metric).query(pts_metric, k=k_nn, workers=-1)
	# nbrs = nbrs[:, 1:]  # [N_total, k]
	# weights = 1.0 / np.maximum(dists[:, 1:], 1e-3) ** 4
	# node_w_scale = float(np.median(np.sum(weights, axis=1)))

	# 3. Gaussian / softer IDW weights so the full 3D k-NN shell contributes evenly
	k_nn = min(k_graph + 1, N_total)
	dists, nbrs = cKDTree(pts_metric).query(pts_metric, k=k_nn, workers=-1)
	nbrs = nbrs[:, 1:]  # [N_total, k]
	d_nbr = np.maximum(dists[:, 1:], 1e-3)
	d_scale = max(float(np.median(d_nbr[:, 0])), 1e-3)
	weights = np.exp(-((d_nbr / d_scale) ** 2))
	node_w_scale = float(np.median(np.sum(weights, axis=1)))

	# 4. Balanced random initialization
	rng = np.random.default_rng(np.random.randint(10000))
	color = np.zeros(N_total, dtype=np.int8)
	color[rng.choice(N_total, size=n_eff, replace=False)] = 1

	best_color = color.copy()
	best_energy = float("inf")

	# 5. Vectorized Luby-style annealed independent-set swaps
	# cool_steps = max(int(0.6 * n_relax_iters), 1)
	cool_steps = max(int(0.5 * n_relax_iters), 1)

	for it in range(n_relax_iters):
		same_nbr = color[nbrs] == color[:, None]
		same_w = np.sum(weights * same_nbr, axis=1)
		diff_w = np.sum(weights * (~same_nbr), axis=1)
		energy = float(np.sum(same_w))
		if energy < best_energy:
			best_energy = energy
			best_color = color.copy()

		gain = same_w - diff_w
		if it < cool_steps:
			temp = t_init * (1.0 - it / cool_steps)
			score = gain + temp * node_w_scale * rng.standard_normal(N_total)
			thresh = 0.0
		else:
			score = gain + 1e-9 * node_w_scale * rng.standard_normal(N_total)
			thresh = 1e-12

		# Parallel independent set: select nodes strictly beating all neighbors in score
		prio = np.where(score > thresh, score, -np.inf)
		is_local_max = (prio > thresh) & (prio > np.max(prio[nbrs], axis=1))

		sel0 = np.where((color == 0) & is_local_max)[0]
		sel1 = np.where((color == 1) & is_local_max)[0]
		n_swaps = min(len(sel0), len(sel1))
		if n_swaps == 0:
			if it >= cool_steps:
				break
			continue

		if len(sel0) > n_swaps:
			sel0 = sel0[np.argpartition(-score[sel0], n_swaps)[:n_swaps]]
		if len(sel1) > n_swaps:
			sel1 = sel1[np.argpartition(-score[sel1], n_swaps)[:n_swaps]]

		color[sel0] = 1
		color[sel1] = 0

	same_w = np.sum(weights * (color[nbrs] == color[:, None]), axis=1)
	if float(np.sum(same_w)) < best_energy:
		best_color = color

	return X_pool[best_color == 0], X_pool[best_color == 1]





# def build_static_graph(
# 	coords: np.ndarray,
# 	k_trgt: int = 10,
# 	init_knn: int = None,
# 	min_weight: float = 0.05,
# 	use_local_scale: bool = True,
# 	use_rng: bool = True,
# 	preset_edges: np.ndarray = None,
# 	merge_components: bool = True,
# 	compute_ricci: bool = False,
# 	build_nx: bool = True,
# ) -> tuple[nx.Graph, np.ndarray, np.ndarray, np.ndarray]:
# 	"""
# 	Fast, static-only replacement for `initialize_sensor_graph` (no iterative optimizer state).
# 	When `build_nx=False`, skips instantiating Python node/edge dicts on `G` and returns a
# 	lightweight node-only `nx.Graph` alongside `(edges_sta, weights_sta, degrees_sta)`.
# 	"""
# 	# t0 = time.perf_counter()
# 	coords = np.asarray(coords, dtype=np.float64)
# 	n_nodes, n_dim = coords.shape
# 	if init_knn is None:
# 		init_knn = k_trgt

# 	print('Build static graph')
# 	G = nx.Graph()
# 	G.add_nodes_from(range(n_nodes))
# 	if build_nx:
# 		for i in range(n_nodes):
# 			G.nodes[i]["pos"] = coords[i]

# 	if n_nodes <= 1:
# 		G.graph["scale_base"] = 1.0
# 		G.graph["scale_length"] = 1.0
# 		if build_nx:
# 			for i in range(n_nodes):
# 				G.nodes[i]["scale"] = 1.0
# 		return G, np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float64), np.zeros(n_nodes)

# 	tree = cKDTree(coords, leafsize=32)
# 	k_query = min(k_trgt + 1, n_nodes)
# 	knn_dists_all, _ = tree.query(coords, k=k_query, workers=-1)
# 	local_scales = np.median(knn_dists_all[:, 1:], axis=1) if use_local_scale else np.ones(n_nodes)
# 	scale_base = float(np.quantile(knn_dists_all[:, -1], 0.75))
# 	t_knn = time.perf_counter()

# 	G.graph["scale_base"] = scale_base
# 	if build_nx:
# 		for i in range(n_nodes):
# 			G.nodes[i]["scale"] = float(local_scales[i])

# 	# 1. Topological backbone (skip geometric RNG/Delaunay search if preset lattice defines backbone)
# 	has_preset = preset_edges is not None and preset_edges.size > 0
# 	backbone_set = set()
# 	if has_preset and not use_rng:
# 		pass
# 	elif n_dim >= 3:
# 		k_check = min(int(n_dim * 2), n_nodes - 1)
# 		distances, indices = tree.query(coords, k=k_check + 1, workers=-1)
# 		nbr_sets = [set(indices[i, 1 : k_check + 1].tolist()) for i in range(n_nodes)]
# 		for i in range(n_nodes):
# 			p_i = coords[i]
# 			for pos in range(1, k_check + 1):
# 				j = int(indices[i, pos])
# 				if i not in nbr_sets[j]:
# 					continue
# 				u, v = (i, j) if i < j else (j, i)
# 				if (u, v) in backbone_set:
# 					continue
# 				d_ij = float(distances[i, pos])
# 				if use_rng:
# 					midpoint = 0.5 * (p_i + coords[j])
# 					violators = tree.query_ball_point(midpoint, d_ij - 1e-9)
# 					if any(
# 						v_idx not in (i, j)
# 						and np.linalg.norm(p_i - coords[v_idx]) < d_ij
# 						and np.linalg.norm(coords[j] - coords[v_idx]) < d_ij
# 						for v_idx in violators
# 					):
# 						continue
# 				backbone_set.add((u, v))
# 	else:
# 		tri = Delaunay(coords)
# 		cand_edges = {
# 			(int(s[a]), int(s[b])) if s[a] < s[b] else (int(s[b]), int(s[a]))
# 			for s in tri.simplices
# 			for a in range(len(s))
# 			for b in range(a + 1, len(s))
# 		}
# 		for u, v in cand_edges:
# 			p1, p2 = coords[u], coords[v]
# 			radius = 0.5 * np.linalg.norm(p1 - p2) - 1e-9
# 			if not tree.query_ball_point(0.5 * (p1 + p2), radius):
# 				backbone_set.add((u, v))

# 	# Merge any pre-set lattice/hierarchical edges into the backbone (fast 1D int64 key dedup)
# 	if has_preset:
# 		pe = np.asarray(preset_edges, dtype=np.int64)
# 		if pe.shape[0] != 2:
# 			pe = pe.T
# 		u_pe, v_pe = pe[0], pe[1]
# 		valid_pe = u_pe != v_pe
# 		u_min = np.minimum(u_pe[valid_pe], v_pe[valid_pe])
# 		v_max = np.maximum(u_pe[valid_pe], v_pe[valid_pe])
# 		if len(backbone_set) == 0:
# 			uniq_keys = np.unique(u_min * n_nodes + v_max)
# 			b_arr = np.column_stack([uniq_keys // n_nodes, uniq_keys % n_nodes])
# 		else:
# 			backbone_set.update(zip(u_min.tolist(), v_max.tolist()))
# 			b_arr = np.array(sorted(backbone_set), dtype=np.int64)
# 	elif backbone_set:
# 		b_arr = np.array(sorted(backbone_set), dtype=np.int64)
# 	else:
# 		b_arr = np.empty((0, 2), dtype=np.int64)

# 	if len(b_arr) > 0:
# 		b_dists = np.linalg.norm(coords[b_arr[:, 0]] - coords[b_arr[:, 1]], axis=1)

# 		# 2. Fast Cython MST via scipy.sparse.csgraph (~0.15s on 170k nodes / 6.6M edges)
# 		adj = csr_matrix((b_dists, (b_arr[:, 0], b_arr[:, 1])), shape=(n_nodes, n_nodes))
# 		mst_dists = sp_mst(adj).data
# 		scale_length = max(scale_base, float(np.percentile(mst_dists, 99))) if len(mst_dists) > 0 else scale_base
# 	else:
# 		b_dists = np.empty(0, dtype=np.float64)
# 		scale_length = scale_base
# 	t_mst = time.perf_counter()

# 	G.graph["scale_length"] = float(scale_length)

# 	# 3. Compute backbone weights (and populate NetworkX edges only when `build_nx=True`)
# 	if len(b_arr) > 0:
# 		b_weights = np.maximum(
# 			_compute_adaptive_weights(
# 				b_arr[:, 0], b_arr[:, 1], b_dists, local_scales, scale_base, scale_length, use_local_scale
# 			),
# 			min_weight,
# 		)
# 		if build_nx:
# 			G.add_edges_from(
# 				(int(u), int(v), {"dist": float(d), "weight": float(w), "immutable": True})
# 				for (u, v), d, w in zip(b_arr, b_dists, b_weights)
# 			)
# 	else:
# 		b_weights = np.empty(0, dtype=np.float64)

# 	# Fast vectorized return path when no k-NN / merger / Ricci post-processing is needed
# 	if (init_knn is None or init_knn <= 0) and not merge_components and not compute_ricci:
# 		if len(b_arr) > 0:
# 			u_all = np.concatenate([b_arr[:, 0], b_arr[:, 1]])
# 			v_all = np.concatenate([b_arr[:, 1], b_arr[:, 0]])
# 			w_all = np.concatenate([b_weights, b_weights]).astype(np.float64)
# 			order = np.argsort(u_all * n_nodes + v_all)
# 			edges_sta = np.vstack([u_all[order], v_all[order]])
# 			weights_sta = w_all[order]
# 			degrees_sta = np.bincount(u_all, weights=w_all, minlength=n_nodes).astype(np.float64)
# 		else:
# 			edges_sta = np.empty((2, 0), dtype=np.int64)
# 			weights_sta = np.empty(0, dtype=np.float64)
# 			degrees_sta = np.zeros(n_nodes, dtype=np.float64)
# 		# if n_nodes > 5000:
# 		#     t_end = time.perf_counter()
# 		#     print(
# 		#         f"  [build_static_graph N={n_nodes}] knn={t_knn - t0:.2f}s | "
# 		#         f"dedup+mst={t_mst - t_knn:.2f}s | sort={t_end - t_mst:.2f}s"
# 		#     )
# 		return G, edges_sta, weights_sta, degrees_sta

# 	# 4. Add k-NN edges filtered by min_weight (requires NetworkX graph)
# 	if not build_nx and len(b_arr) > 0:
# 		G.add_edges_from(
# 			(int(u), int(v), {"dist": float(d), "weight": float(w), "immutable": True})
# 			for (u, v), d, w in zip(b_arr, b_dists, b_weights)
# 		)

# 	if init_knn is not None and init_knn > 0:
# 		knn_k = min(init_knn + 1, n_nodes)
# 		knn_dists, knn_indices = tree.query(coords, k=knn_k, workers=-1)
# 		u_knn = np.repeat(np.arange(n_nodes, dtype=np.int64), knn_k - 1)
# 		v_knn = knn_indices[:, 1:].reshape(-1).astype(np.int64)
# 		d_knn = knn_dists[:, 1:].reshape(-1)
# 		w_knn = _compute_adaptive_weights(
# 			u_knn, v_knn, d_knn, local_scales, scale_base, scale_length, use_local_scale
# 		)
# 		keep = w_knn >= min_weight
# 		for u, v, d, w in zip(
# 			u_knn[keep].tolist(), v_knn[keep].tolist(), d_knn[keep].tolist(), w_knn[keep].tolist()
# 		):
# 			if not G.has_edge(u, v):
# 				G.add_edge(u, v, dist=d, weight=w, immutable=True)

# 	if merge_components and "soft_component_merger" in globals():
# 		G = soft_component_merger(G, coords, scale_length, min_weight=min_weight)

# 	if compute_ricci:
# 		for u, v in G.edges():
# 			w_e = G[u][v]["weight"]
# 			sum_u = sum(np.sqrt(w_e / max(G[u][n]["weight"], 1e-9)) for n in G.neighbors(u) if n != v)
# 			sum_v = sum(np.sqrt(w_e / max(G[v][n]["weight"], 1e-9)) for n in G.neighbors(v) if n != u)
# 			G[u][v]["ricci"] = float(2.0 - sum_u - sum_v)

# 	edges_sta, weights_sta, degrees_sta = convert_graph(G)
# 	return G, edges_sta, weights_sta, degrees_sta







# if __name__ == '__main__':


# 	moi

# 	# Initialize StaggeredSubgraphExtractor once for the domain
# 	extractor = StaggeredSubgraphExtractor(
# 		locs=locs_use,
# 		level_dict=level_dict,
# 		intra_graph_dict=intra_graph_dict,
# 		trv_even=trv_even,
# 		trv_odd=trv_odd,
# 		A_sta_sta=A_sta_sta,
# 		device="cuda",
# 	)

# 	# If using the STATIC spectral+proximity product graph: build topology ONCE
# 	sampler = SpectralProductSampler(G_src, G_sta, x_grid_proj[:, :3] / 1000.0, locs_cart / 1000.0)
# 	static_topo = sampler.build_static_topology(
# 		target_node_count=int(n_fraction * len(x_grid_proj) * len(locs_cart)),
# 		x_grid_t=x_grid[:, 3],
# 		extractor=extractor,
# 	)

# 	# Per time window (P_win, t0):
# 	extractor.update_picks(P_win, origin_bounds=(t0, t0 + window_len))

# 	if use_static_product_graph:
# 		sub = extractor.extract_static_window_features(static_topo, t0=t0)
# 	else:
# 		sub = extractor.extract_subgraph(t0=t0, min_t=0.0, max_t=window_len)

# 	# Identical call into GCN_Detection_Network_extended regardless of which mode built `sub`!
# 	out = model.forward_subgraph(
# 		sub=sub,
# 		locs_all_cart=locs_cart_t,
# 		X_3d_cart=extractor.X_3d.float(),
# 		tpick=tpick,
# 		ipick=ipick_local,
# 		phase_label=phase_label,
# 		x_query_cart=x_query_cart,
# 		x_query_src_cart=x_query_src_cart,
# 		t_query=t_query,
# 		tq_sample=tq_sample,
# 		trv_out_q=trv_out_q,
# 	)



# 	moi


# 	if use_static_product_graph:
# 		sub = extractor.extract_static_window_features(static_topo, t0=t0)
# 	else:
# 		sub = extractor.extract_subgraph(t0=t0, min_t=0.0, max_t=window_len)

# 	tpick_sub, ipick_sub, phase_sub, trv_sub = extractor.remap_picks_to_subgraph(
# 		sub, tpick, ipick, phase_label, trv_out_q=trv_out_q
# 	)

# 	out = model.forward_subgraph(
# 		sub=sub,
# 		locs_all_cart=locs_cart_t,
# 		X_3d_cart=extractor.X_3d.float(),
# 		tpick=tpick_sub,
# 		ipick=ipick_sub,
# 		phase_label=phase_sub,
# 		x_query_cart=x_query_cart,
# 		x_query_src_cart=x_query_src_cart,
# 		t_query=t_query,
# 		tq_sample=tq_sample,
# 		trv_out_q=trv_sub,
# 	)
