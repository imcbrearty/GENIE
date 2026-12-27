
from imports import *
from updated_utils import *
from updated_utils import (
	_coord_to_norm_idx,
	_sample_grid_catmull_rom,
	_spherical_chord_km_torch,
	_default_use_checkpoint
)


# amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


# safe_knn currently has high_precision=False hardcoded in SpaceTimeAttention and ArrivalEmbedding—fine if intentional for speed, or flip to self.high_precision_knn if you want high-precision k-NN on global / wide regional domains.


# Monitoring embed_context norm: Because RadialSoftClamp caps the norm at 2 * sqrt(10), check early on that multi-domain batches aren't pinning embed_context straight against the clamp boundary, which would shrink gradients for the scale-conditioning MLPs.


# Real-data transfer gap: Keep an eye on recall on real AFRL events—if the model starts dropping valid noisy picks there, the first knob to relax slightly is kernel_cap_p / kernel_cap_s (e.g., 1.5/2.0 → 2.0/2.5).


# You don't need to kill this run if it's already cruising past step 2,500—let the ramp_aux / dice transition play out and see how VAL responds. If you tune weights for the next run (or after resuming), the cleanest fixes for loss_base are:
# Lower background_weight from 1.5 → 0.5–1.0 (stops the 99% background from drowning out the 1% peaks).
# Lower empty_batch_weight from 1.0 → 0.25.
# Or add a floor/clamp to running_target_mass (or scale down weights[0]) so the 0.0027 denominator can't inflate base by an order of magnitude over source.
# (If you want to inspect the smoothed values in logger_state_dict['ema_dict'], printing it will show every tracked metric as of step 2,000.)

# try:
#     from joblib import Parallel, delayed
#     HAS_JOBLIB = True
# except ImportError:
#     HAS_JOBLIB = False



################################
########## GNN Layers ##########
################################


class DataAggregationLayer(MessagePassing):
	def __init__(
		self,
		in_channels,
		out_channels,
		n_dim_mask=4,
		embed_dim=10,
		use_offsets=True,
		use_expanded=True,
		ndim_proj_sta=6,
		ndim_proj_src=9,
		chunk_size=250_000,
	):
		super().__init__(aggr="mean")

		self.use_offsets = use_offsets
		self.use_expanded = use_expanded
		self.out_channels = out_channels
		self.chunk_size = int(chunk_size)

		# Local Branch Transforms
		self.l_t1_1 = nn.Linear(in_channels, out_channels)
		self.l_t1_2 = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)
		self.l_t2_1 = nn.Linear(in_channels, out_channels)
		self.l_t2_2 = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)

		self.act11, self.act12, self.act_local = nn.PReLU(), nn.PReLU(), nn.PReLU()
		self.film_local = FiLM(embed_dim, 2 * out_channels)

		# Expander Branch Transforms (Optional)
		if self.use_expanded:
			self.l_t1_1c = nn.Linear(in_channels, out_channels)
			self.l_t1_2c = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)
			self.l_t2_1c = nn.Linear(in_channels, out_channels)
			self.l_t2_2c = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)

			self.act11c, self.act12c, self.act_exp = nn.PReLU(), nn.PReLU(), nn.PReLU()
			self.gate = nn.Linear(4 * out_channels + embed_dim, 2 * out_channels)
			nn.init.constant_(self.gate.bias, -2.0)

		# Factored Edge Projections:
		# W @ [x_j; e_{uv}] + b == W_x(x_j) + (W_e(e_{uv}) + b)
		if self.use_offsets:
			self.proj_edge_sta = nn.Linear(ndim_proj_sta, out_channels)
			self.act_edge_sta = nn.PReLU()
			self.proj_edge_src = nn.Linear(ndim_proj_src, out_channels)
			self.act_edge_src = nn.PReLU()

			init_sp_gammas = torch.tensor([0.1, 1.0, 5.0], dtype=torch.float32).reshape(1, 3)
			init_src_gammas = torch.tensor([0.1, 1.0, 5.0, 0.5, 10.0], dtype=torch.float32).reshape(1, 5)

			self.log_gamma_sta_base = nn.Parameter(torch.log(init_sp_gammas))
			self.log_gamma_src_base = nn.Parameter(torch.log(init_src_gammas))

			self.f_gamma_sta = nn.Linear(embed_dim, 1 + 3)
			self.f_gamma_src = nn.Linear(embed_dim, 3 + 5)
			nn.init.normal_(self.f_gamma_sta.weight, std=0.01)
			nn.init.zeros_(self.f_gamma_sta.bias)
			nn.init.normal_(self.f_gamma_src.weight, std=0.01)
			nn.init.zeros_(self.f_gamma_src.bias)

	def _project_unique_edges(
		self,
		sta_dir,
		sta_norm_sp,
		src_dir,
		src_norm_sp,
		src_tm,
		src_norm_tm,
		embed_context,
	):
		if not self.use_offsets or sta_dir is None or src_dir is None:
			return None, None

		ctx_f = embed_context.float()

		# 1. Unique Station Edges (computed in fp32 for exp/gamma stability)
		d_sta = self.f_gamma_sta(ctx_f).float()
		gammas_sta = torch.exp(
			self.log_gamma_sta_base.float()
			+ 0.5 * torch.tanh(d_sta[:, :1])
			+ 0.2 * torch.tanh(d_sta[:, 1:])
		)
		edge_sta = torch.cat((sta_dir.float(), torch.exp(-sta_norm_sp.float() * gammas_sta)), dim=1)
		e_sta_proj = self.proj_edge_sta(edge_sta.to(embed_context.dtype))

		# 2. Unique Source Edges (computed in fp32 for exp/gamma stability)
		d_src = self.f_gamma_src(ctx_f).float()
		alpha_src = 0.5 * torch.tanh(d_src[:, 0:1])
		alpha_src_space = 0.25 * torch.tanh(d_src[:, 1:2])
		alpha_src_time = 0.25 * torch.tanh(d_src[:, 2:3])
		alpha_src = torch.cat(
			[(alpha_src + alpha_src_space).expand(-1, 3), (alpha_src + alpha_src_time).expand(-1, 2)],
			dim=1,
		)
		gammas_src = torch.exp(self.log_gamma_src_base.float() + alpha_src + 0.2 * torch.tanh(d_src[:, 3:]))

		sp_decay = torch.exp(-src_norm_sp.float() * gammas_src[:, 0:3])
		tm_decay = torch.exp(-src_norm_tm.float() * gammas_src[:, 3:5])
		edge_src = torch.cat((src_dir.float(), sp_decay, tm_decay, src_tm.float()), dim=1)
		e_src_proj = self.proj_edge_src(edge_src.to(embed_context.dtype))

		return e_sta_proj, e_src_proj

	def _chunk_msg(self, x_proj, e_unique, src, edge_id_c, has_edge, edge_type):
		x_msg = x_proj[src]
		if has_edge:
			act = self.act_edge_sta if edge_type == 1 else self.act_edge_src
			return act(x_msg + e_unique[edge_id_c])
		return x_msg

	def _propagate_chunked(
		self,
		edge_index,
		x_proj,
		e_unique,
		edge_id,
		edge_type,
		chunk_size=None,
	):
		chunk_size = self.chunk_size if chunk_size is None else int(chunk_size)
		E = edge_index.shape[1]
		N, C = x_proj.shape
		if E == 0:
			return x_proj.new_zeros((N, C))

		has_edge = e_unique is not None and edge_id is not None

		with torch.no_grad():
			deg = torch.bincount(edge_index[1], minlength=N).clamp(min=1).unsqueeze(-1).float()

		out_sum = x_proj.new_zeros((N, C), dtype=torch.float32)

		if E <= chunk_size:
			msg = self._chunk_msg(
				x_proj, e_unique, edge_index[0],
				edge_id if has_edge else None,
				has_edge, edge_type,
			)
			out_sum.index_add_(0, edge_index[1], msg.float())
			del msg
			return (out_sum / deg).to(x_proj.dtype)

		do_ckpt = self.training and torch.is_grad_enabled()
		for s0 in range(0, E, chunk_size):
			s1 = min(s0 + chunk_size, E)
			src = edge_index[0, s0:s1]
			dst = edge_index[1, s0:s1]
			eid_c = edge_id[s0:s1] if has_edge else None

			if do_ckpt:
				msg = checkpoint(
					self._chunk_msg,
					x_proj, e_unique, src, eid_c, has_edge, edge_type,
					use_reentrant=False,
				)
			else:
				msg = self._chunk_msg(x_proj, e_unique, src, eid_c, has_edge, edge_type)

			out_sum.index_add_(0, dst, msg.float())
			del msg

		return (out_sum / deg).to(x_proj.dtype)

	def forward(
		self,
		x,
		mask,
		A_in_sta,
		A_in_src,
		embed_context,
		sta_dir=None,
		sta_norm_sp=None,
		src_dir=None,
		src_norm_sp=None,
		src_tm=None,
		src_norm_tm=None,
		sta_edge_id=None,
		src_edge_id=None,
	):
		e_sta_u, e_src_u = self._project_unique_edges(
			sta_dir, sta_norm_sp, src_dir, src_norm_sp, src_tm, src_norm_tm, embed_context
		)

		A_src_local = A_in_src[0] if isinstance(A_in_src, (tuple, list)) else A_in_src

		# Local Path
		m1 = self._propagate_chunked(A_in_sta, self.act11(self.l_t1_1(x)), e_sta_u, sta_edge_id, edge_type=1)
		x1 = self.l_t1_2(torch.cat((x, m1, mask), dim=1))
		del m1

		m2 = self._propagate_chunked(A_src_local, self.act12(self.l_t2_1(x)), e_src_u, src_edge_id, edge_type=2)
		x2 = self.l_t2_2(torch.cat((x, m2, mask), dim=1))
		del m2

		x_local = self.act_local(torch.cat((x1, x2), dim=1))
		del x1, x2
		x_local = self.film_local(x_local, embed_context)

		if not self.use_expanded or not isinstance(A_in_src, (tuple, list)):
			return x_local

		# Expander Path
		m1_c = self._propagate_chunked(A_in_sta, self.act11c(self.l_t1_1c(x)), e_sta_u, sta_edge_id, edge_type=1)
		x1_c = self.l_t1_2c(torch.cat((x, m1_c, mask), dim=1))
		del m1_c

		m2_c = self._propagate_chunked(A_in_src[1], self.act12c(self.l_t2_1c(x)), None, None, edge_type=2)
		x2_c = self.l_t2_2c(torch.cat((x, m2_c, mask), dim=1))
		del m2_c

		x_exp = self.act_exp(torch.cat((x1_c, x2_c), dim=1))
		del x1_c, x2_c

		# Gated Fusion
		embed_expand = embed_context.expand(len(x), -1)
		g = torch.sigmoid(self.gate(torch.cat((x_local, x_exp, embed_expand), dim=1)))
		return (x_local.float() + g.float() * x_exp.float()).to(x_local.dtype)

	def message(self, x_j, edge_proj, edge_type):
		if edge_proj is not None:
			act = self.act_edge_sta if edge_type == 1 else self.act_edge_src
			return act(x_j + edge_proj)
		return x_j


# DEFAULT_USE_CHECKPOINT = _default_use_checkpoint()

class DataAggregationExpanded(nn.Module):
	def __init__(
		self,
		in_channels,
		out_channels,
		n_hidden=30,
		n_dim_mask=4,
		use_absolute_pos=True,
		use_offsets=True,
		embed_dim=10,
		n_embedding=10,
		use_expanded=True,
		use_top_k=True,
		use_embedding=True,
		use_checkpoint="auto", # True
		use_amp=True,
		chunk_size=4_000_000, # 250_000
	):
		super().__init__()

		self.use_embedding = use_embedding
		# self.use_checkpoint = use_checkpoint
		self.use_amp = use_amp
		self.use_top_k = use_top_k
		self.n_embedding = n_embedding

		# self.use_checkpoint = (
		#     DEFAULT_USE_CHECKPOINT if use_checkpoint in ("auto", None) else bool(use_checkpoint)
		# )
		if use_checkpoint in ("auto", None):
			self.use_checkpoint = _default_use_checkpoint(min_vram_gb=200.0)
		else:
			self.use_checkpoint = bool(use_checkpoint)

		print(f"[DataAggregationExpanded] use_checkpoint={self.use_checkpoint}")

		if use_absolute_pos:
			in_channels += 6

		# --- OPTIONAL GEOMETRIC PRECONDITIONER (Pre-GNN) ---
		if self.use_embedding:
			geom_in_dim = 1 + 7
			self.init_geom = nn.Linear(geom_in_dim, n_hidden)
			self.film_geom_init = FiLM(embed_dim, n_hidden)
			self.act_geom_init = nn.PReLU()

			self.geom_layer1 = DataAggregationLayer(
				in_channels=n_hidden,
				out_channels=n_hidden,
				n_dim_mask=n_dim_mask,
				embed_dim=embed_dim,
				use_offsets=use_offsets,
				use_expanded=False,
				chunk_size=chunk_size,
			)
			self.geom_layer2 = DataAggregationLayer(
				in_channels=2 * n_hidden,
				out_channels=n_embedding,
				n_dim_mask=n_dim_mask,
				embed_dim=embed_dim,
				use_offsets=use_offsets,
				use_expanded=False,
				chunk_size=chunk_size,
			)

		# --- MAIN OBSERVATION GNN STACK ---
		n_dim_inpt = 24 if use_top_k else 4
		self.init_trns = nn.Sequential(
			nn.Linear(n_dim_inpt + n_dim_mask, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_hidden),
		)
		self.init_gauss = nn.Linear(4, n_hidden)
		self.mix_inpt = nn.Linear(3 * n_hidden, n_hidden)

		self.film_init = FiLM(embed_dim, n_hidden)
		self.act_init = nn.PReLU()
		geo_in_dim = (7 + 2 * n_embedding) if self.use_embedding else 7
		self.spatial_proj = nn.Linear(geo_in_dim, n_hidden)

		self.layer1 = DataAggregationLayer(
			in_channels=n_hidden,
			out_channels=n_hidden,
			n_dim_mask=n_dim_mask,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=use_expanded,
			chunk_size=chunk_size,
		)
		self.layer2 = DataAggregationLayer(
			in_channels=2 * n_hidden,
			out_channels=n_hidden,
			n_dim_mask=n_dim_mask,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=use_expanded,
			chunk_size=chunk_size,
		)
		self.layer3 = DataAggregationLayer(
			in_channels=2 * n_hidden,
			out_channels=out_channels,
			n_dim_mask=n_dim_mask,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=False,
			chunk_size=chunk_size,
		)

	def _run_layer(self, layer, x, mask, A_in_sta, A_in_src, embed_context, geom_args):
		if self.use_checkpoint and self.training and x.requires_grad:
			return checkpoint(
				layer,
				x,
				mask,
				A_in_sta,
				A_in_src,
				embed_context,
				*geom_args,
				use_reentrant=False,
			)
		return layer(x, mask, A_in_sta, A_in_src, embed_context, *geom_args)

	def forward(
		self,
		tr,
		mask,
		A_in_sta,
		A_in_src,
		embed_context,
		sta_dir=None,
		sta_norm_sp=None,
		src_dir=None,
		src_norm_sp=None,
		src_tm=None,
		src_norm_tm=None,
		sta_edge_id=None,
		src_edge_id=None,
	):
		geom_args = (
			sta_dir,
			sta_norm_sp,
			src_dir,
			src_norm_sp,
			src_tm,
			src_norm_tm,
			sta_edge_id,
			src_edge_id,
		)

		g_emb = None
		amp_enabled = self.use_amp and tr.is_cuda and torch.cuda.is_bf16_supported()
		with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
			if self.use_embedding:
				ndim_slice = -7
				geo_slice = tr[:, ndim_slice:]
				ones = tr.new_ones((len(tr), 1))
				struct_input = torch.cat((ones, geo_slice), dim=1)
				g_emb = self.act_geom_init(self.film_geom_init(self.init_geom(struct_input), embed_context))
				g_emb = self._run_layer(self.geom_layer1, g_emb, mask, A_in_sta, A_in_src, embed_context, geom_args)
				g_emb = self._run_layer(self.geom_layer2, g_emb, mask, A_in_sta, A_in_src, embed_context, geom_args)
				proj_geo = self.spatial_proj(torch.cat((g_emb, geo_slice), dim=1))
				obs_tr = tr[:, :ndim_slice]
			else:
				proj_geo = self.spatial_proj(tr.new_zeros((len(tr), 7)))
				obs_tr = tr

			proj_inpt = self.init_trns(torch.cat((obs_tr, mask), dim=1))
			gauss_cols = [0, 6, 12, 18] if self.use_top_k else [0, 1, 2, 3]
			proj_gauss = self.init_gauss(obs_tr[:, gauss_cols])

			tr_h = self.mix_inpt(torch.cat((proj_gauss, proj_inpt, proj_geo), dim=1))
			del proj_gauss, proj_inpt, proj_geo
			tr_h = self.act_init(self.film_init(tr_h, embed_context))

			tr_h = self._run_layer(self.layer1, tr_h, mask, A_in_sta, A_in_src, embed_context, geom_args)
			tr_h = self._run_layer(self.layer2, tr_h, mask, A_in_sta, A_in_src, embed_context, geom_args)
			tr_h = self._run_layer(self.layer3, tr_h, mask, A_in_sta, A_in_src, embed_context, geom_args)

		return tr_h.float(), (g_emb.detach().float() if g_emb is not None else None)



class BipartiteGraphOperator(MessagePassing):
	def __init__(
		self,
		ndim_in,
		ndim_out,
		ndim_mask=4,
		embed_dim=10,
		n_gammas=3,
		n_kernels=3,
		n_phase_channels=2,
		gate_floor=0.3,
		use_checkpoint=True,
	):
		super().__init__(aggr="add")
		self.n_gammas = n_gammas
		self.n_phase_channels = n_phase_channels
		self.n_dist_kernels = n_kernels
		self.gate_floor = gate_floor
		self.use_checkpoint = use_checkpoint

		# init_radii = torch.logspace(-2, 0.5, steps=n_kernels)
		init_radii = torch.tensor([0.12, 0.8, 3.0], dtype=torch.float32)[:n_kernels]
		self.log_kernel_radii = nn.Parameter(init_radii.log())
		self.f_radii = nn.Linear(embed_dim, 1 + n_kernels)
		nn.init.normal_(self.f_radii.weight, std=0.01)
		nn.init.zeros_(self.f_radii.bias)
		self.register_buffer("r_min", torch.tensor(0.08))
		self.register_buffer("r_max", torch.tensor(4.0))

		self.fc_edge = nn.Linear(ndim_in + 3 + n_gammas, ndim_in)
		self.film_edge = FiLM(embed_dim, ndim_in)
		self.act_edge = nn.PReLU()

		self.fc_pos_gate = nn.Sequential(
			nn.Linear(ndim_in + ndim_mask + 1, 32),
			nn.PReLU(),
			nn.Linear(32, 1),
			nn.Sigmoid(),
		)
		self.mask_gate = nn.Sequential(
			nn.Linear(ndim_mask, 16),
			nn.PReLU(),
			nn.Linear(16, ndim_in),
			nn.Sigmoid(),
		)

		self.f_gamma = nn.Linear(embed_dim, 1 + n_gammas)
		nn.init.normal_(self.f_gamma.weight, std=0.01)
		nn.init.zeros_(self.f_gamma.bias)
		# init_spatial = torch.logspace(-2, 0.5, steps=n_gammas).reshape(1, -1)
		# Use [:n_gammas], not [:n_kernels], so log_gamma_base always matches f_gamma
		init_spatial = torch.tensor([0.12, 0.8, 3.0], dtype=torch.float32)[:n_gammas].reshape(1, -1)
		self.log_gamma_base = nn.Parameter(init_spatial.log())

		self.support_feat_dim = 5 * n_kernels + 1
		self.support_gate = nn.Sequential(
			nn.Linear(2 * n_kernels, 16),
			nn.PReLU(),
			nn.Linear(16, 1),
			nn.Sigmoid(),
		)
		nn.init.constant_(self.support_gate[-2].bias, -0.3)

		self.norm = RMSNorm(ndim_in)
		self.fc_out = nn.Linear(ndim_in + self.support_feat_dim, ndim_out)
		self.act_out = nn.PReLU()

	def _ordered_scales(self, log_base, delta, r_min, r_max):
		stretch = torch.exp(0.35 * torch.tanh(delta[:, :1]))
		resid = 0.15 * torch.tanh(delta[:, 1:])
		r = torch.exp(log_base.view(1, -1)) * stretch * torch.exp(resid)
		# gaps = F.softplus(r[:, 1:] - r[:, :-1]) + 1e-3
		gaps = F.softplus(r[:, 1:] - r[:, :-1], beta=20.0) + 1e-3
		r = torch.cat((r[:, :1], r[:, :1] + gaps.cumsum(dim=1)), dim=1)
		return r.clamp(r_min, r_max)

	def _forward_impl(
		self,
		inpt,
		edge_index,
		mask,
		embed_context,
		amp,
		M,
		diff_sp,
		norm_pos,
	):
		src = edge_index[1].long()
		ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)

		radii = self._ordered_scales(
			self.log_kernel_radii, self.f_radii(ctx), self.r_min, self.r_max
		)
		r_g = self._ordered_scales(
			self.log_gamma_base, self.f_gamma(ctx), self.r_min, self.r_max
		)
		gammas = 1.0 / r_g.pow(2)

		if norm_pos is None:
			norm_pos = torch.linalg.vector_norm(diff_sp, dim=1, keepdim=True)
		unit_dir = diff_sp / norm_pos.clamp(min=1e-6)

		rbf = torch.exp(-torch.sqrt(gammas * norm_pos ** 2 + 1e-5))
		geo = self.act_edge(
			self.film_edge(self.fc_edge(torch.cat((inpt, unit_dir, rbf), dim=-1)), ctx)
		)

		pos_gate = 0.05 + 0.90 * self.fc_pos_gate(torch.cat((inpt, mask, norm_pos), dim=-1))
		route = self.mask_gate(mask)
		msg = pos_gate * route * geo

		if amp is None:
			amp = mask

		w = torch.exp(-norm_pos / radii.clamp(min=1e-6))
		a_p, a_s = amp[:, :1], amp[:, 1:2]
		a_any = torch.maximum(a_p, a_s)

		ap_w = a_p * w
		as_w = a_s * w
		support_terms = torch.cat(
			(
				pos_gate * ap_w,
				pos_gate * as_w,
				ap_w.clamp(min=0),
				as_w.clamp(min=0),
				w,
				ap_w,
				as_w,
				(1.0 - a_any) * w,
			),
			dim=-1,
		)

		# Single fused scatter in float32 for numerical stability at high bipartite degree
		all_scattered = scatter(
			torch.cat((msg, support_terms), dim=-1).float(),
			src,
			dim=0,
			dim_size=M,
			reduce="sum",
		)
		ndim_in = msg.shape[1]
		stacked = all_scattered[:, :ndim_in]
		ev_p, ev_s, den_p, den_s, cov, c_p_num, c_s_num, hole_num = all_scattered[:, ndim_in:].chunk(8, dim=-1)

		cov_safe = cov.clamp(min=1e-5)
		q_p = ev_p / den_p.clamp(min=1e-5)
		q_s = ev_s / den_s.clamp(min=1e-5)
		c_p = c_p_num / cov_safe
		c_s = c_s_num / cov_safe
		hole = hole_num / cov_safe

		log_cov = torch.log1p(cov.sum(1, keepdim=True))
		support = torch.cat((q_p, q_s, c_p, c_s, hole, log_cov), dim=-1).to(inpt.dtype)

		deg = torch.bincount(src, minlength=M).unsqueeze(-1).float()
		hard = (deg > 0).to(inpt.dtype)
		pattern = hard * self.norm((stacked / deg.clamp(min=1.0).sqrt()).to(inpt.dtype))

		qual = torch.cat((q_p, q_s), dim=-1)
		gate = self.support_gate(qual)
		out = self.act_out(self.fc_out(torch.cat((pattern, support), dim=-1)))
		out = out * (self.gate_floor + (1.0 - self.gate_floor) * gate)

		export = torch.cat(
			(
				q_p,
				q_s,
				c_p[:, :1],
				c_s[:, :1],
				hard * gate,
			),
			dim=-1,
		).detach()

		return out, export

	def forward(
		self,
		inpt,
		A_src_in_edges,
		mask,
		embed_context,
		amp=None,
		num_target_nodes=None,
		diff_sp=None,
		norm_pos=None,
	):
		# Support either raw edge_index tensor (sub["A_src_in_sta"]) or legacy PyG Data object
		if isinstance(A_src_in_edges, torch.Tensor):
			edge_index = A_src_in_edges
			if diff_sp is None:
				raise ValueError("diff_sp must be provided when A_src_in_edges is a raw edge_index tensor.")
		else:
			edge_index = A_src_in_edges.edge_index
			if diff_sp is None:
				diff_sp = A_src_in_edges.x[:, :3]

		E = edge_index.shape[1] if edge_index.numel() else 0
		if num_target_nodes is not None:
			M = int(num_target_nodes)
		else:
			M = int(edge_index[1].max().item()) + 1 if E else 0

		if self.use_checkpoint and self.training and inpt.requires_grad:
			return checkpoint(
				self._forward_impl,
				inpt,
				edge_index,
				mask,
				embed_context,
				amp,
				M,
				diff_sp,
				norm_pos,
				use_reentrant=False,
			)

		return self._forward_impl(
			inpt,
			edge_index,
			mask,
			embed_context,
			amp,
			M,
			diff_sp,
			norm_pos,
		)



class SpatialAggregation(MessagePassing):
	def __init__(
		self,
		in_channels,
		out_channels,
		embed_dim=10,
		scale_rel=1.0,
		n_global=5,
		n_hidden=30,
		zero_offsets=False,
		support_dim=9,
		use_checkpoint=False,
	):
		super().__init__(aggr="mean")
		self.in_channels = in_channels
		self.zero_offsets = zero_offsets
		self.scale_rel = scale_rel
		self.support_dim = support_dim
		self.use_checkpoint = use_checkpoint

		if not self.zero_offsets:
			self.f_gamma = nn.Linear(embed_dim, 3 + 5)
			nn.init.normal_(self.f_gamma.weight, std=0.01)
			nn.init.zeros_(self.f_gamma.bias)

			init_gammas = torch.tensor([0.1, 1.0, 5.0, 0.5, 10.0]).reshape(1, -1)
			self.log_gamma_base = nn.Parameter(torch.log(init_gammas))
			edge_dim = 9
		else:
			edge_dim = 0

		self.f_support = nn.Sequential(
			nn.Linear(support_dim, 8),
			nn.PReLU(),
			nn.Linear(8, 8),
		)

		self.fc1 = nn.Linear(in_channels + 8 + edge_dim + n_global, n_hidden)
		self.fc2 = nn.Linear(n_hidden + in_channels + 8, out_channels)
		self.fglobal = nn.Linear(in_channels, n_global)

		self.film = FiLM(embed_dim, n_hidden)

		self.activate1 = nn.PReLU()
		self.activate2 = nn.PReLU()
		self.activate3 = nn.PReLU()


	def _forward_impl(
		self,
		tr,
		embed_context,
		A_src,
		pos,
		support,
		unit_sp,
		pos_norm_sp,
		pos_rel_tm,
		pos_norm_tm,
	):
		A_src = A_src.long()
		ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)

		if support is None:
			support = torch.zeros((tr.shape[0], self.support_dim), dtype=tr.dtype, device=tr.device)

		global_feat = self.activate3(self.fglobal(tr)).mean(dim=0, keepdim=True)
		support_embed = self.f_support(support)

		c_node = self.in_channels + 8
		w_node = self.fc1.weight[:, :c_node]
		h_node = F.linear(torch.cat((tr, support_embed), dim=-1), w_node, self.fc1.bias)

		if not self.zero_offsets:
			if unit_sp is None:
				pos_rel = (pos[A_src[1]] - pos[A_src[0]]) / self.scale_rel
				pos_rel_sp = pos_rel[:, 0:3]
				pos_norm_sp = torch.linalg.vector_norm(pos_rel_sp, dim=1, keepdim=True)
				unit_sp = pos_rel_sp / pos_norm_sp.clamp(min=1e-6)
				pos_rel_tm = pos_rel[:, 3:4]
				pos_norm_tm = torch.abs(pos_rel_tm)

			delta = self.f_gamma(ctx)
			alpha_global = 0.5 * torch.tanh(delta[:, 0:1])
			alpha_space = 0.25 * torch.tanh(delta[:, 1:2])
			alpha_time = 0.25 * torch.tanh(delta[:, 2:3])
			residuals = 0.2 * torch.tanh(delta[:, 3:])

			alpha = torch.cat(
				[
					(alpha_global + alpha_space).expand(-1, 3),
					(alpha_global + alpha_time).expand(-1, 2),
				],
				dim=1,
			)

			gammas = torch.exp(self.log_gamma_base + alpha + residuals)
			edge_gammas = gammas[A_src[0]] if gammas.shape[0] > 1 else gammas

			spatial_decay = torch.exp(-pos_norm_sp * edge_gammas[:, 0:3])
			temporal_decay = torch.exp(-pos_norm_tm * edge_gammas[:, 3:5])

			edge_attr = torch.cat((unit_sp, spatial_decay, temporal_decay, pos_rel_tm), dim=1)

			w_edge = self.fc1.weight[:, c_node : c_node + 9]
			w_glob = self.fc1.weight[:, c_node + 9 :]
			edge_bias = F.linear(edge_attr, w_edge) + F.linear(global_feat, w_glob)
		else:
			w_glob = self.fc1.weight[:, c_node:]
			edge_bias = F.linear(global_feat, w_glob).expand(A_src.shape[1], -1)

		aggr_out = self.propagate(
			A_src,
			h_node=h_node,
			edge_bias=edge_bias,
			embed_context=ctx,
		)

		out = torch.cat((tr, aggr_out, support_embed), dim=-1)
		return self.activate2(self.fc2(out))

	def forward(self, tr, embed_context, A_src, pos, support=None, edge_geom=None):
		geom_tuple = edge_geom if edge_geom is not None else (None, None, None, None)
		if self.use_checkpoint and self.training and tr.requires_grad:
			return checkpoint(
				self._forward_impl,
				tr,
				embed_context,
				A_src,
				pos,
				support,
				*geom_tuple,
				use_reentrant=False,
			)
		return self._forward_impl(tr, embed_context, A_src, pos, support, *geom_tuple)


	def message(self, h_node_j, edge_bias, embed_context):
			return self.activate1(self.film(h_node_j + edge_bias, embed_context))



class SpaceTimeDirect(nn.Module):
	def __init__(self, inpt_dim, out_channels, embed_dim=10):
		super().__init__()

		self.fc1 = nn.Linear(inpt_dim, inpt_dim)
		self.act1 = nn.PReLU()
		self.film = FiLM(embed_dim, inpt_dim)
		self.fc2 = nn.Linear(inpt_dim, out_channels)
		self.act2 = nn.PReLU()

	def forward(self, inpts, embed_context=None):
		h = self.act1(self.fc1(inpts))

		if embed_context is not None:
			ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)
			h = self.film(h, ctx)

		return self.act2(self.fc2(h))


class SpaceTimeAttention(MessagePassing):
	"""Continuous 4D renderer from sparse source hypotheses.

	All spatial coordinates, scale_rel, and scale_time use SI units (m and m/s).
	"""

	def __init__(
		self,
		inpt_dim,
		out_channels,
		n_dim=4,
		n_latent=16,
		embed_dim=10,
		n_heads=5,
		support_dim=9,
		scale_rel=1.0,
		scale_time=1.0,
		depth_boost=1.0,
		high_precision_knn: bool = False
	):
		super().__init__(node_dim=0, aggr="add")

		self.n_heads = n_heads
		self.n_latent = n_latent
		self.support_dim = support_dim
		self.high_precision_knn = bool(high_precision_knn)

		self.register_buffer("scale_rel", torch.tensor(float(scale_rel), dtype=torch.float32))
		self.register_buffer("scale_time", torch.tensor(float(scale_time), dtype=torch.float32))
		self.register_buffer("depth_boost", torch.tensor(float(depth_boost), dtype=torch.float32))

		# Source value + support embedding
		self.f_values = nn.Linear(inpt_dim, n_latent)
		self.film_values = FiLM(embed_dim, n_latent)
		self.act_values = nn.PReLU()

		self.f_support = nn.Sequential(
			nn.Linear(support_dim, 8),
			nn.PReLU(),
			nn.Linear(8, n_latent),
		)

		# Source-feature attention correction
		self.f_feature_score = nn.Linear(inpt_dim, n_heads)
		self.film_score = FiLM(embed_dim, n_heads)

		# Dynamic space-time bandwidths
		self.f_gamma = nn.Linear(embed_dim, 3 + 2 * n_heads)
		nn.init.normal_(self.f_gamma.weight, std=0.01)
		nn.init.zeros_(self.f_gamma.bias)

		init_spatial = torch.logspace(-1, 0.7, steps=n_heads).unsqueeze(1)
		init_temporal = torch.logspace(-0.3, 1.0, steps=n_heads).unsqueeze(1)
		init_gammas = torch.cat([init_spatial, init_temporal], dim=1).unsqueeze(0)
		self.log_gamma_base = nn.Parameter(torch.log(init_gammas))

		# Geometry -> latent edge embedding
		rbf_edge_dim = 3 + 2 * n_heads + 1
		self.edge_proj = nn.Sequential(
			nn.Linear(rbf_edge_dim, n_latent),
			nn.PReLU(),
			nn.Linear(n_latent, n_latent),
		)

		# Bounded continuous-peak recovery
		self.f_max_gain_cap = nn.Sequential(
			nn.Linear(embed_dim, 16),
			nn.PReLU(),
			nn.Linear(16, 1),
			nn.Sigmoid(),
		)

		# Pure feature readout + FiLM context modulation
		self.proj = nn.Linear(n_latent * n_heads, out_channels)
		self.film_readout = FiLM(embed_dim, out_channels)
		self.activate2 = nn.PReLU()

		self.use_fixed_edges = False
		self.fixed_edges = None
		self.edge_features = None

	@torch.no_grad()
	def set_coefficients(self, scale_rel=None, scale_time=None, depth_boost=None, high_precision_knn: bool = False):
		"""Updates geometric normalization scales (all in SI: m and m/s)."""
		if scale_rel is not None:
			self.scale_rel.fill_(float(scale_rel))
		if scale_time is not None:
			self.scale_time.fill_(float(scale_time))
		if depth_boost is not None:
			self.depth_boost.fill_(float(depth_boost))

		self.use_fixed_edges = False
		self.fixed_edges = None
		self.edge_features = None
		self.high_precision_knn = bool(high_precision_knn)


	def _to_anisotropic_4d(self, x_sp, x_t):
		"""Maps [N, 3] meters + [N] seconds into normalized isotropic 4D coordinates."""
		inv_rel = 1.0 / self.scale_rel
		xy = x_sp[:, :2] * inv_rel
		z = (x_sp[:, 2:3] * self.depth_boost) * inv_rel
		t = (self.scale_time * x_t.reshape(-1, 1)) * inv_rel
		return torch.cat((xy, z, t), dim=1)

	def _build_edge_attr(self, x_query, x_context, x_query_t, x_context_t, k=12):
		k_eff = min(int(k), int(x_context.size(0)))
		ctx_4d = self._to_anisotropic_4d(x_context, x_context_t)
		qry_4d = self._to_anisotropic_4d(x_query, x_query_t)

		edge_index = (
			# safe_knn(ctx_4d, qry_4d, k=k_eff, high_precision=self.high_precision_knn)
			safe_knn(ctx_4d, qry_4d, k=k_eff, high_precision = False)
			.flip(0)
			.to(qry_4d.device)
			.long()
		)
		edge_attr = qry_4d[edge_index[1]] - ctx_4d[edge_index[0]]
		return edge_index, edge_attr

	def set_edges(self, x_query, x_context, x_query_t, x_context_t, k=12):
		self.fixed_edges, self.edge_features = self._build_edge_attr(
			x_query, x_context, x_query_t, x_context_t, k=k
		)
		self.use_fixed_edges = True

	def message(self, val_j, scr_j, sup_j, embed_context, index, edge_attr, size_i):
		pos_rel_sp = edge_attr[:, :3]
		pos_rel_tm = edge_attr[:, 3:4]

		pos_norm_sp = torch.linalg.vector_norm(pos_rel_sp, dim=1, keepdim=True)
		pos_norm_tm = torch.abs(pos_rel_tm)
		spatial_sq = pos_norm_sp.square()
		temporal_sq = pos_norm_tm.square()

		delta = self.f_gamma(embed_context)
		alpha_global = 0.5 * torch.tanh(delta[:, 0:1])
		alpha_space = 0.25 * torch.tanh(delta[:, 1:2])
		alpha_time = 0.25 * torch.tanh(delta[:, 2:3])

		alpha = alpha_global.unsqueeze(1) + torch.cat([alpha_space, alpha_time], dim=1).unsqueeze(1)
		residuals = 0.1 * torch.tanh(delta[:, 3:].view(-1, self.n_heads, 2))

		gammas = torch.exp(self.log_gamma_base + alpha + residuals)
		gammas_sp = torch.clamp(gammas[:, :, 0], min=1e-3, max=50.0)
		gammas_tm = torch.clamp(gammas[:, :, 1], min=1e-3, max=50.0)

		rbf_spatial = torch.exp(-gammas_sp * spatial_sq)
		rbf_temporal = torch.exp(-gammas_tm * temporal_sq)
		unit_dir_sp = pos_rel_sp / torch.sqrt(spatial_sq + 1e-4)

		rbf_edge_attr = torch.cat((unit_dir_sp, rbf_spatial, rbf_temporal, pos_rel_tm), dim=1)
		edge_embed = self.edge_proj(rbf_edge_attr)

		distance_logits = -gammas_sp * spatial_sq - gammas_tm * temporal_sq
		value_embed = val_j + edge_embed + sup_j
		logits = distance_logits + scr_j

		dist_4d_sq = spatial_sq + temporal_sq
		max_dist_sq = scatter(dist_4d_sq, index, dim=0, dim_size=size_i, reduce="max")[index] + 1e-6
		fade_factor = (1.0 - (dist_4d_sq / max_dist_sq)).clamp(min=0.0)

		log_fade = torch.where(
			fade_factor < 1e-5,
			torch.full_like(fade_factor, -1e9),
			torch.log(fade_factor.clamp(min=1e-5)),
		)
		logits = logits + log_fade

		alpha_attn = softmax(logits, index, num_nodes=size_i)
		head_values = (alpha_attn.unsqueeze(-1) * value_embed.unsqueeze(1)).reshape(
			-1, self.n_heads * self.n_latent
		)

		return torch.cat((head_values, alpha_attn.square()), dim=1)

	def update(self, aggr_out):
		n_value = self.n_latent * self.n_heads
		agg_values = aggr_out[:, :n_value]
		agg_alpha_sq = aggr_out[:, n_value : n_value + self.n_heads]

		concentration = agg_alpha_sq.mean(dim=1, keepdim=True)
		recovery = (1.0 - concentration).clamp(0.0, 1.0)
		return agg_values, recovery

	def forward(
		self,
		inpts,
		x_query,
		x_context,
		x_query_t,
		x_context_t,
		embed_context,
		support,
		k=12,
	):
		if self.use_fixed_edges and self.fixed_edges is not None:
			edge_index, edge_attr = self.fixed_edges.long(), self.edge_features
		else:
			edge_index, edge_attr = self._build_edge_attr(
				x_query, x_context, x_query_t, x_context_t, k=k
			)

		ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)

		val = self.act_values(self.film_values(self.f_values(inpts), ctx))
		scr = 0.2 * torch.tanh(self.film_score(self.f_feature_score(inpts), ctx))
		sup = self.f_support(support)

		interpolated, recovery = self.propagate(
			edge_index,
			val=val,
			scr=scr,
			sup=sup,
			embed_context=ctx,
			edge_attr=edge_attr,
			size=(x_context.size(0), x_query.size(0)),
		)

		max_gain = 1.5 * self.f_max_gain_cap(ctx)
		local_gain = 1.0 + max_gain * recovery
		interpolated = interpolated * local_gain

		out = self.proj(interpolated)
		out = self.film_readout(out, ctx)
		return self.activate2(out)



class BipartiteGraphReadOutOperator(nn.Module):
	"""Source Space -> Product Graph Space readout.

	Propagates source hypotheses onto source-station product edges using
	multi-scale spatial RBFs, FiLM conditioning, and soft source-support gating.
	Each product edge has exactly one incoming source, so no aggregation is needed.
	"""

	def __init__(
		self,
		ndim_in,
		ndim_out,
		ndim_mask=1,
		embed_dim=10,
		n_gammas=3,
		support_dim=9,
		baseline_gate=0.0,
		use_checkpoint=True,
	):
		super().__init__()

		self.ndim_in = ndim_in
		self.n_gammas = n_gammas
		self.baseline_gate = baseline_gate
		self.use_checkpoint = use_checkpoint

		# 1. Edge Feature Evaluator
		self.fc_edge = nn.Linear(ndim_in + 3 + n_gammas + 8, ndim_in)
		self.film_edge = FiLM(embed_dim, ndim_in)
		self.act_edge = nn.PReLU()

		# 2. Phase / Mask Gate Router
		self.mask_gate = nn.Sequential(
			nn.Linear(ndim_mask, 8),
			nn.PReLU(),
			nn.Linear(8, ndim_in),
			nn.Sigmoid(),
		)

		# Protects against unbounded log_coverage/log_evidence values
		self.f_support = nn.Sequential(
			nn.Linear(support_dim, 8),
			nn.PReLU(),
			nn.Linear(8, 8),
		)

		# 3. Dynamic Bandwidth Predictor (matches BipartiteGraphOperator._ordered_scales)
		self.f_gamma = nn.Linear(embed_dim, 1 + n_gammas)
		nn.init.normal_(self.f_gamma.weight, std=0.01)
		nn.init.zeros_(self.f_gamma.bias)

		# init_spatial = torch.logspace(-1.0, 0.5, steps=n_gammas).reshape(1, -1)
		init_spatial = torch.tensor([0.12, 0.8, 3.0], dtype=torch.float32)[:n_gammas].reshape(1, -1)
		self.log_gamma_base = nn.Parameter(torch.log(init_spatial))

		self.register_buffer("r_min", torch.tensor(0.08))
		self.register_buffer("r_max", torch.tensor(4.0))

		# 4. Readout Normalization and Projection
		self.fc_out = nn.Linear(ndim_in, ndim_out)
		self.act_out = nn.PReLU()

	def _ordered_scales(self, log_base, delta, r_min, r_max):
		stretch = torch.exp(0.35 * torch.tanh(delta[:, :1]))
		resid = 0.15 * torch.tanh(delta[:, 1:])
		r = torch.exp(log_base.view(1, -1)) * stretch * torch.exp(resid)
		# gaps = F.softplus(r[:, 1:] - r[:, :-1]) + 1e-3
		gaps = F.softplus(r[:, 1:] - r[:, :-1], beta=20.0) + 1e-3
		r = torch.cat((r[:, :1], r[:, :1] + gaps.cumsum(dim=1)), dim=1)
		return r.clamp(r_min, r_max)

	def _forward_impl(
		self,
		inpt,
		source_idx,
		mask,
		embed_context,
		support,
		diff_sp,
		norm_pos,
	):
		N = inpt.shape[0]
		ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)

		# Step 1: Spatial geometry
		if norm_pos is None:
			norm_pos = torch.linalg.vector_norm(diff_sp, dim=1, keepdim=True)
		unit_dir = diff_sp / norm_pos.clamp(min=1e-6)

		# Step 2: Scale-conditioned RBF bandwidths
		r_g = self._ordered_scales(
			self.log_gamma_base, self.f_gamma(ctx), self.r_min, self.r_max
		)
		gammas = 1.0 / r_g.pow(2)

		# Step 3: Multi-scale spatial RBFs
		r_sp_sq = norm_pos.square()
		r_aniso = torch.sqrt(gammas * r_sp_sq + 1e-5)
		rbf_decay = torch.exp(-r_aniso)
		rel_pos = torch.cat((unit_dir, rbf_decay), dim=-1)

		# Step 4: Map source mask to edge indexing
		if mask.dim() > 1 and mask.shape[0] == N:
			edge_mask = mask[source_idx]
		else:
			edge_mask = mask

		# Step 5: Factored source -> product-edge linear projection
		rel_dim = 3 + self.n_gammas
		w_in = self.fc_edge.weight[:, : self.ndim_in]
		w_rel = self.fc_edge.weight[:, self.ndim_in : self.ndim_in + rel_dim]
		w_sup = self.fc_edge.weight[:, self.ndim_in + rel_dim :]

		h_edge = F.linear(inpt, w_in, self.fc_edge.bias)[source_idx]
		if support.shape[0] == N:
			h_sup = F.linear(self.f_support(support), w_sup)[source_idx]
		else:
			h_sup = F.linear(self.f_support(support), w_sup)

		h_edge.add_(F.linear(rel_pos, w_rel))
		h_edge.add_(h_sup)
		geo_features = self.act_edge(self.film_edge(h_edge, ctx))

		# Step 6: Phase routing
		phase_routing = self.mask_gate(edge_mask)
		pattern = phase_routing * geo_features

		# Step 7: Project to product-space features
		out = self.act_out(self.fc_out(pattern))

		# Step 8: Soft source-support / baseline gate
		absolute_gate = edge_mask.max(1, keepdim=True)[0]
		gate = absolute_gate + self.baseline_gate
		out = gate * out

		return out, edge_mask

	def forward(
		self,
		inpt,
		A_Lg_in_srcs,
		mask,
		embed_context,
		support,
		num_target_nodes=None,
		diff_sp=None,
		norm_pos=None,
	):
		"""Args:
			inpt: [N_src, ndim_in] source node features
			A_Lg_in_srcs: legacy PyG Data OR A_src_in_sta [2, E] tensor (where row 1 is source_idx)
			mask: [N_src, ndim_mask] or [E, ndim_mask] source support mask
			embed_context: [E, embed_dim] or [1, embed_dim]
			support: [N_src, support_dim] or [E, support_dim]
		"""
		if isinstance(A_Lg_in_srcs, torch.Tensor):
			# A_src_in_sta has shape [2, E] with [sta_idx, src_idx]; if 1D [E], it's already source_idx
			source_idx = (A_Lg_in_srcs[1] if A_Lg_in_srcs.dim() == 2 else A_Lg_in_srcs).long()
			if diff_sp is None:
				raise ValueError("diff_sp must be provided when A_Lg_in_srcs is a raw tensor.")
		else:
			source_idx = A_Lg_in_srcs.edge_index[0].long()
			if diff_sp is None:
				diff_sp = A_Lg_in_srcs.x[:, 0:3]

		if self.use_checkpoint and self.training and (inpt.requires_grad or support.requires_grad):
			return checkpoint(
				self._forward_impl,
				inpt,
				source_idx,
				mask,
				embed_context,
				support,
				diff_sp,
				norm_pos,
				use_reentrant=False,
			)

		return self._forward_impl(
			inpt,
			source_idx,
			mask,
			embed_context,
			support,
			diff_sp,
			norm_pos,
		)




class DataAggregationAssociation(nn.Module):
	"""
	Association Phase (Decoder) Block built using factored DataAggregationLayers.
	"""

	def __init__(
		self,
		in_channels,
		out_channels,
		n_hidden=30,
		n_dim_latent=30,
		use_absolute_pos=True,
		n_dim_mask=4,
		embed_dim=10,
		n_embedding=10,
		support_dim=9,
		use_embedding=True,
		use_offsets=True,
		use_checkpoint='auto', # False
		chunk_size = 4_000_000
	):
		super().__init__()

		self.use_embedding = use_embedding
		# self.use_checkpoint = use_checkpoint

		if use_checkpoint in ("auto", None):
			self.use_checkpoint = _default_use_checkpoint(min_vram_gb=200.0)
		else:
			self.use_checkpoint = bool(use_checkpoint)

		print(f"[DataAggregationAssociation] use_checkpoint={self.use_checkpoint}")

		total_mask_dim = n_dim_mask + 1  # Original observation mask + source likelihood mask
		total_in_dim = in_channels + n_dim_latent + total_mask_dim
		extra_dim = 8 + 2 * n_embedding if use_embedding else 8
		extra_dim += 7 if use_absolute_pos else 0
		# extra_dim = 8 + n_embedding if use_embedding else 8
		# extra_dim += 7 if use_absolute_pos else 0

		self.init_trns = nn.Linear(2 * n_hidden, n_hidden)
		self.film_init = FiLM(embed_dim, n_hidden)
		self.act_init = nn.PReLU()

		self.dynamic_proj = nn.Sequential(
			nn.Linear(total_in_dim, n_hidden),
			nn.PReLU(),
		)

		self.spatial_proj = nn.Sequential(
			nn.Linear(extra_dim, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_hidden),
			nn.PReLU(),
		)

		self.f_support = nn.Sequential(
			nn.Linear(support_dim, 8),
			nn.PReLU(),
			nn.Linear(8, 8),
		)

		self.layer1 = DataAggregationLayer(
			in_channels=n_hidden,
			out_channels=n_hidden,
			n_dim_mask=total_mask_dim,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=False,
			chunk_size = chunk_size
		)

		self.layer2 = DataAggregationLayer(
			in_channels=2 * n_hidden,
			out_channels=out_channels,
			n_dim_mask=total_mask_dim,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=False,
			chunk_size = chunk_size
		)

	def forward(
		self,
		s,
		x_latent,
		mask_out_1,
		mask,
		A_in_sta,
		A_in_src,
		embed_context,
		g_embed=None,
		relative_feat=None,
		support=None,
		source_idx=None,
		geom_args=(),
	):
		# 1. Combine masks and project source support once on source nodes when possible
		combined_mask = torch.cat((mask, mask_out_1), dim=-1)

		support_proj = self.f_support(support)
		if source_idx is not None and support_proj.shape[0] != s.shape[0]:
			support_proj = support_proj[source_idx]

		spatial_parts = [p for p in (g_embed, relative_feat, support_proj) if p is not None]
		embed_spatial = self.spatial_proj(torch.cat(spatial_parts, dim=1))
		x = self.dynamic_proj(torch.cat((s, x_latent, combined_mask), dim=-1))

		# 2. Project and FiLM condition
		x = self.act_init(
			self.film_init(self.init_trns(torch.cat((x, embed_spatial), dim=1)), embed_context)
		)

		# 3. Association graph convolutions with factored unique-edge projections
		# x = self.layer1(x, combined_mask, A_in_sta, A_in_src, embed_context, *geom_args)
		# x = self.layer2(x, combined_mask, A_in_sta, A_in_src, embed_context, *geom_args)

		# 3. Association graph convolutions with factored unique-edge projections
		if self.use_checkpoint and self.training and x.requires_grad:
			x = checkpoint(
				self.layer1,
				x,
				combined_mask,
				A_in_sta,
				A_in_src,
				embed_context,
				*geom_args,
				use_reentrant=False,
			)
			x = checkpoint(
				self.layer2,
				x,
				combined_mask,
				A_in_sta,
				A_in_src,
				embed_context,
				*geom_args,
				use_reentrant=False,
			)
		else:
			x = self.layer1(x, combined_mask, A_in_sta, A_in_src, embed_context, *geom_args)
			x = self.layer2(x, combined_mask, A_in_sta, A_in_src, embed_context, *geom_args)

		return x

		# return x


class ArrivalEmbedding(nn.Module):
	def __init__(
		self,
		ndim_arv_in,
		ndim_out,
		n_hidden=20,
		n_dim_embed=30,
		n_phase_embed=5,
		embed_vector_dim=10,
		scale_rel=1.0,
		k_spc_edges=15,
		kernel_sig_t=0.5,
		use_phase_types=True,
		scale_time=1.0,
		min_thresh=0.02,
		# trv=None,
		# ftrns2=None,
		debug_asserts=True,
		high_precision_knn: bool = False,
		n_phases=2,
		device="cuda",
		chunk_size=500_000,
		use_checkpoint=True,
	):
		super().__init__()
		# self.ftrns2 = ftrns2
		# self.trv = trv
		self.debug_asserts = debug_asserts
		self.use_phase_types = use_phase_types
		self.kernel_sig_t = kernel_sig_t
		self.min_thresh = min_thresh
		self.scale_time = scale_time
		self.scale_rel = scale_rel
		k_val = 15 if k_spc_edges is None else k_spc_edges
		self.k_spc_edges = max(int((2 * k_val) // 3), 5)
		self.scale_s_window = 1.5
		self.chunk_size = int(chunk_size)
		self.use_checkpoint = bool(use_checkpoint)

		self.null_embed = nn.Parameter(torch.zeros(1, 1, n_hidden))
		self.phase_embed = nn.Embedding(n_phases + 1, n_phase_embed)
		self.log_sig_t_scale = nn.Parameter(torch.zeros(2))

		self.out_dim = ndim_out
		self.high_precision_knn = bool(high_precision_knn)
		self.n_phases = n_phases

		self.fc1 = nn.Sequential(
			nn.Linear(ndim_arv_in + 29 + n_phase_embed, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, n_hidden),
		)
		self.fc2 = nn.Sequential(
			nn.Linear(ndim_arv_in + 8 + n_phase_embed, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, n_hidden),
		)
		self.fc3 = nn.Sequential(
			nn.Linear(ndim_arv_in + 8 + n_phase_embed, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, n_hidden),
		)

		self.f_sig_t = nn.Sequential(
			nn.Linear(embed_vector_dim, 16),
			nn.PReLU(),
			nn.Linear(16, 2),
		)
		nn.init.zeros_(self.f_sig_t[-1].weight)
		nn.init.zeros_(self.f_sig_t[-1].bias)

		self.f_gamma1, self.log_gamma_base1 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])
		self.f_gamma2, self.log_gamma_base2 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])
		self.f_gamma3, self.log_gamma_base3 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0, 0.5, 10.0])
		self.f_gamma_t2, self.log_gamma_base_t2 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])
		self.f_gamma_t3, self.log_gamma_base_t3 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])

		self.film1 = FiLM(embed_vector_dim, n_hidden)
		self.film2 = FiLM(embed_vector_dim, n_hidden)
		self.film3 = FiLM(embed_vector_dim, n_hidden)

		self.norm1 = RMSNorm(n_hidden)
		self.norm2 = RMSNorm(n_hidden)
		self.norm3 = RMSNorm(n_hidden)

		self.gate = nn.Sequential(nn.Linear(3 * n_hidden, 3 * n_hidden), nn.Sigmoid())
		self.fc_merge = nn.Sequential(
			nn.Linear(3 * n_hidden, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, ndim_out),
		)

	def _init_gamma_bank(self, embed_dim, init_gammas):
		f_g = nn.Linear(embed_dim, 2 * len(init_gammas))
		nn.init.normal_(f_g.weight, std=0.01)
		nn.init.zeros_(f_g.bias)
		log_base = nn.Parameter(
			torch.log(torch.tensor(init_gammas, dtype=torch.float32).reshape(1, -1))
		)
		return f_g, log_base

	def _get_gammas(self, f_g, log_base, ctx):
		n_g = log_base.shape[1]
		delta = f_g(ctx.reshape(-1, ctx.shape[-1]))
		alpha = 1.1 * torch.tanh(delta[..., :n_g])
		res = 0.2 * torch.tanh(delta[..., n_g:])
		return torch.exp(log_base + alpha + res).mean(dim=0, keepdim=True)

	def _sig_t(self, ctx=None):
		global_adj = torch.exp(0.3 * torch.tanh(self.log_sig_t_scale))
		if ctx is not None:
			delta = self.f_sig_t(ctx)
			ctx_adj = torch.exp(0.4 * torch.tanh(delta))
			adj = global_adj * ctx_adj
		else:
			adj = global_adj

		sig_p = self.kernel_sig_t * adj[..., 0]
		sig_s = self.kernel_sig_t * self.scale_s_window * adj[..., 1]
		return sig_p.clamp(min=1e-3), sig_s.clamp(min=1e-3)

	@staticmethod
	def _tight_station_time_search(prod_sta, t_prod, pick_sta, tpick, win):

		if t_prod.numel() == 0 or tpick.numel() == 0:
			empty = torch.empty(0, device=t_prod.device, dtype=torch.long)
			return empty, empty

		device = t_prod.device
		t_prod_64 = t_prod.to(torch.float64)
		tpick_64 = tpick.to(torch.float64)

		t_min = float(t_prod_64.min().item()) - win - 1.0
		t_span = max(float(t_prod_64.max().item()) + win + 1.0 - t_min, 1.0)

		t_norm = ((t_prod_64 - t_min) / t_span).clamp(0.0, 1.0)
		sort_key = prod_sta.to(torch.float64) * 2.0 + t_norm
		sta_order = torch.argsort(sort_key, stable=True)
		sorted_search_key = sort_key[sta_order]

		q_low_key = pick_sta.to(torch.float64) * 2.0 + ((tpick_64 - win - t_min) / t_span).clamp(0.0, 1.0)
		q_high_key = pick_sta.to(torch.float64) * 2.0 + ((tpick_64 + win - t_min) / t_span).clamp(0.0, 1.0)

		p_left = torch.searchsorted(sorted_search_key, q_low_key, side="left")
		p_right = torch.searchsorted(sorted_search_key, q_high_key, side="right")

		has_match = p_right > p_left
		if not has_match.any():
			empty = torch.empty(0, device=device, dtype=torch.long)
			return empty, empty

		valid_picks = torch.where(has_match)[0]
		counts = p_right[valid_picks] - p_left[valid_picks]
		starts = p_left[valid_picks]

		off = torch.arange(int(counts.sum().item()), device=device) - torch.repeat_interleave(
			counts.cumsum(0) - counts, counts
		)
		cand_prod = sta_order[starts.repeat_interleave(counts) + off]
		cand_pick = valid_picks.repeat_interleave(counts)
		return cand_prod, cand_pick

	@classmethod
	def _search_valid(cls, prod_sta, t_col, v_col, pick_sta, tpick, win):
		if bool(v_col.all().item()):
			return cls._tight_station_time_search(prod_sta, t_col, pick_sta, tpick, win)
		v_idx = torch.where(v_col)[0]
		if v_idx.numel() == 0:
			empty = torch.empty(0, device=t_col.device, dtype=torch.long)
			return empty, empty
		cp, ck = cls._tight_station_time_search(
			prod_sta[v_idx], t_col[v_idx], pick_sta, tpick, win
		)
		return v_idx[cp], ck

	def _fc1_chunk(
		self,
		x,
		tpick,
		tlatent,
		trv_out,
		sta_sp,
		qry_sp,
		ctx_sp,
		x_query_t,
		x_context_t,
		ipick,
		A_src_in_sta,
		q_c,
		pa_c,
		n_c,
		p_c,
		sig_both,
		g1,
		g2,
		g3,
		ctx,
		tlatent_valid,
		trv_valid
	):
		device = x.device
		sta_c = ipick[pa_c]
		src_c = A_src_in_sta[1, n_c]

		rel_ok = tlatent_valid[n_c, :2]
		m_rel_safe = torch.where(rel_ok, tpick[pa_c].unsqueeze(1) - tlatent[n_c, :2], 0.0)
		rel_ok_f = rel_ok.to(m_rel_safe.dtype)
		m_rel_feat = torch.cat(
			[
				torch.exp(-torch.abs(m_rel_safe) / sig_both) * rel_ok_f,
				torch.tanh(m_rel_safe / sig_both) * rel_ok_f,
			],
			dim=1,
		)

		qry_ok = trv_valid[q_c, sta_c, :2]
		m_query_safe = torch.where(qry_ok, tpick[pa_c].unsqueeze(1) - trv_out[q_c, sta_c, :2], 0.0)
		qry_ok_f = qry_ok.to(m_query_safe.dtype)
		m_query_feat = torch.cat(
			[
				torch.exp(-torch.abs(m_query_safe) / sig_both) * qry_ok_f,
				torch.tanh(m_query_safe / sig_both) * qry_ok_f,
			],
			dim=1,
		)

		off_src_sta = (sta_sp[sta_c] - qry_sp[q_c]) / (10.0 * self.scale_rel)
		off_ref_sta = (sta_sp[sta_c] - ctx_sp[src_c]) / (10.0 * self.scale_rel)
		off_ref_src = (qry_sp[q_c] - ctx_sp[src_c]) / (1.0 * self.scale_rel)
		dt_ref_src = (x_query_t[q_c] - x_context_t[src_c]).reshape(-1, 1)
		off_ref_src_t = (self.scale_time * dt_ref_src) / (3.0 * self.scale_rel)

		n_src_sta = torch.linalg.vector_norm(off_src_sta, dim=1, keepdim=True).clamp(min=1e-6)
		n_ref_sta = torch.linalg.vector_norm(off_ref_sta, dim=1, keepdim=True).clamp(min=1e-6)
		n_ref_src = torch.linalg.vector_norm(off_ref_src, dim=1, keepdim=True).clamp(min=1e-6)

		feat_src_sta = torch.cat(
			(off_src_sta / n_src_sta, torch.exp(-1.0 * n_src_sta * g1[:, :3])), dim=-1
		)
		feat_ref_sta = torch.cat(
			(off_ref_sta / n_ref_sta, torch.exp(-1.0 * n_ref_sta * g2[:, :3])), dim=-1
		)
		feat_ref_src = torch.cat(
			(off_ref_src / n_ref_src, torch.exp(-1.0 * n_ref_src * g3[:, :3])), dim=-1
		)
		feat_time = torch.cat(
			(off_ref_src_t, torch.exp(-1.0 * torch.abs(off_ref_src_t) * g3[:, 3:5])),
			dim=-1,
		)

		p_idx = torch.where(
			(p_c >= 0) & (p_c < self.n_phases),
			p_c,
			torch.full_like(p_c, self.n_phases),
		)
		phase_feat = (
			self.phase_embed(p_idx)
			if self.use_phase_types
			else torch.zeros((len(p_c), self.phase_embed.embedding_dim), device=device, dtype=x.dtype)
		)

		inpt = torch.cat(
			(
				x[n_c],
				m_rel_feat,
				m_query_feat,
				feat_src_sta,
				feat_ref_sta,
				feat_ref_src,
				feat_time,
				phase_feat,
			),
			dim=1,
		)
		return self.film1(self.fc1(inpt), ctx)

	def _process_phase_branch(
		self,
		tpick,
		tlatent,
		ipick,
		A_src_in_sta,
		ctx_sp,
		x_context_t,
		sta_sp,
		x,
		phase_label,
		ctx,
		src_order,
		deg_srcs,
		cum_deg_srcs,
		tlatent_valid=None
	):

		device = x.device
		N_picks = len(tpick)
		N_prod = A_src_in_sta.size(1)
		out_dim = self.fc2[-1].out_features
		if tlatent_valid is None: tlatent_valid = torch.isfinite(tlatent[:, :2])

		if N_picks == 0 or N_prod == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# 1. Exact union of tight ±3*sig_s (Station, Arrival-Time) binary searches for P and S
		prod_sta = A_src_in_sta[0].to(torch.int64)
		pick_sta = ipick.to(torch.int64)
		sig_p, sig_s = self._sig_t(ctx)
		# tight_win = float(3.0 * sig_s.item()) + 1e-3

		# cand_prod_p, cand_pick_p = self._tight_station_time_search(
		#     prod_sta, tlatent[:, 0], pick_sta, tpick, tight_win
		# )
		# cand_prod_s, cand_pick_s = self._tight_station_time_search(
		#     prod_sta, tlatent[:, 1], pick_sta, tpick, tight_win
		# )

		cand_prod_p, cand_pick_p = self._search_valid(
			prod_sta, tlatent[:, 0], tlatent_valid[:, 0], pick_sta, tpick, float(3.0 * sig_p.item()) + 1e-3
		)
		cand_prod_s, cand_pick_s = self._search_valid(
			prod_sta, tlatent[:, 1], tlatent_valid[:, 1], pick_sta, tpick, float(3.0 * sig_s.item()) + 1e-3
		)

		cand_prod = torch.cat((cand_prod_p, cand_prod_s), dim=0)
		cand_pick = torch.cat((cand_pick_p, cand_pick_s), dim=0)
		if cand_pick.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# Exact station + 3*sig_s filter across both P and S phases
		# station_ok = prod_sta[cand_prod] == pick_sta[cand_pick]
		# dt_min = (tpick[cand_pick].unsqueeze(1) - tlatent[cand_prod, :2]).abs().min(1).values
		# keep = station_ok & (dt_min < (3.0 * sig_s))

		inf_t = tpick.new_tensor(float("inf"))
		dt_p = torch.where(tlatent_valid[cand_prod, 0], (tpick[cand_pick] - tlatent[cand_prod, 0]).abs(), inf_t)
		dt_s = torch.where(tlatent_valid[cand_prod, 1], (tpick[cand_pick] - tlatent[cand_prod, 1]).abs(), inf_t)
		keep = (prod_sta[cand_prod] == pick_sta[cand_pick]) & ((dt_p < 3.0 * sig_p) | (dt_s < 3.0 * sig_s))

		matched_prod_indices = cand_prod[keep]
		matched_pick_indices = cand_pick[keep]
		if matched_pick_indices.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# Deduplicate (pick, prod) pairs that matched both P and S windows
		pair_key = matched_pick_indices.to(torch.int64) * N_prod + matched_prod_indices.to(torch.int64)
		uniq_order = torch.argsort(pair_key, stable=True)
		pair_key_s = pair_key[uniq_order]
		uniq_mask = torch.cat(
			(torch.ones(1, dtype=torch.bool, device=device), pair_key_s[1:] != pair_key_s[:-1])
		)
		keep_u = uniq_order[uniq_mask]
		matched_prod_indices = matched_prod_indices[keep_u]
		matched_pick_indices = matched_pick_indices[keep_u]

		# 2. Canonical Multi-Key Tie Breaking
		dt_both = torch.abs(
			tpick[matched_pick_indices].unsqueeze(0) - tlatent[matched_prod_indices, :2].T
		)

		ind_grab_sorted_list = []
		uniq_picks_sorted_list = []

		for phase_idx, sig_ph in enumerate((sig_p, sig_s)):
			# NEW: only tie-break & seed k-NN with valid entries inside 3 * sig_ph
			ph_ok = tlatent_valid[matched_prod_indices, phase_idx] & (
				dt_both[phase_idx] < (3.0 * sig_ph)
			)
			if not ph_ok.any():
				ind_grab_sorted_list.append(matched_prod_indices.new_empty(0))
				uniq_picks_sorted_list.append(matched_pick_indices.new_empty(0))
				continue

			m_prod_sub = matched_prod_indices[ph_ok]
			m_pick_sub = matched_pick_indices[ph_ok]
			dt = dt_both[phase_idx, ph_ok]

			n_match = len(dt)
			dt_order = torch.argsort(dt, stable=True)
			dt_rank = torch.zeros_like(dt_order)
			dt_rank[dt_order] = torch.arange(n_match, device=device)

			# Step 1: tie-break by product node index
			order_prod = torch.argsort(m_prod_sub.to(torch.int64), stable=True)
			m_pick_1 = m_pick_sub[order_prod]
			m_prod_1 = m_prod_sub[order_prod]
			dt_rank_1 = dt_rank[order_prod]

			# Step 2: primary sort by (pick_idx, dt_rank)
			key = m_pick_1.to(torch.int64) * n_match + dt_rank_1.to(torch.int64)
			order = torch.argsort(key, stable=True)
			m_pick = m_pick_1[order]
			m_prod = m_prod_1[order]

			mask_first = torch.cat(
				[torch.tensor([True], device=device), m_pick[1:] != m_pick[:-1]]
			)
			ind_grab = m_prod[mask_first]
			uniq_picks = m_pick[mask_first]

			uniq_picks_sorted, sort_order = torch.sort(uniq_picks, stable=True)
			ind_grab_sorted = ind_grab[sort_order]

			ind_grab_sorted_list.append(ind_grab_sorted)
			uniq_picks_sorted_list.append(uniq_picks_sorted)


		# 3. KNN Expansion over centered, scale_rel-normalized context sources per pick
		x_ctx_combined = torch.cat(
			(ctx_sp, self.scale_time * x_context_t.reshape(-1, 1)),
			dim=1,
		) / self.scale_rel

		ctx_nn_p = A_src_in_sta[1, ind_grab_sorted_list[0]]
		ctx_nn_s = A_src_in_sta[1, ind_grab_sorted_list[1]]
		ctx_nn_both = torch.cat([ctx_nn_p, ctx_nn_s], dim=0)

		if ctx_nn_both.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		k_eff = min(self.k_spc_edges, x_ctx_combined.size(0))
		edge_idx = safe_knn(x_ctx_combined, x_ctx_combined[ctx_nn_both], k=k_eff, high_precision=False)
		nbr_sources = edge_idx[1]

		uniq_picks_both = torch.cat([uniq_picks_sorted_list[0], uniq_picks_sorted_list[1]], dim=0)
		phase_owner_both = torch.cat(
			[
				torch.zeros(len(uniq_picks_sorted_list[0]), dtype=torch.long, device=device),
				torch.ones(len(uniq_picks_sorted_list[1]), dtype=torch.long, device=device),
			],
			dim=0,
		)

		pick_of_nbr = uniq_picks_both[edge_idx[0]]
		phase_of_nbr = phase_owner_both[edge_idx[0]]

		# Direct (src, sta) lookup via searchsorted (avoids expanding all stations per k-NN source)
		n_sta = len(sta_sp)
		src_sta_key = A_src_in_sta[1].to(torch.int64) * n_sta + A_src_in_sta[0].to(torch.int64)
		src_sta_order = torch.argsort(src_sta_key, stable=True)
		src_sta_key_sorted = src_sta_key[src_sta_order]

		q_key = nbr_sources.to(torch.int64) * n_sta + ipick[pick_of_nbr].to(torch.int64)
		left = torch.searchsorted(src_sta_key_sorted, q_key, side="left")
		right = torch.searchsorted(src_sta_key_sorted, q_key, side="right")

		has_sta = right > left
		if not has_sta.any():
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		v_idx = torch.where(has_sta)[0]
		c_sta = right[v_idx] - left[v_idx]
		s_sta = left[v_idx]
		inc = torch.arange(int(c_sta.sum().item()), device=device) - torch.repeat_interleave(
			c_sta.cumsum(0) - c_sta, c_sta
		)
		nodes = src_sta_order[s_sta.repeat_interleave(c_sta) + inc]
		inds = pick_of_nbr[v_idx].repeat_interleave(c_sta)
		phases = phase_of_nbr[v_idx].repeat_interleave(c_sta)

		sig_of_phase = torch.where(phases == 0, sig_p, sig_s)
		dt_n = (tpick[inds] - tlatent[nodes, phases]).abs()
		keep_n = tlatent_valid[nodes, phases] & (dt_n < (3.0 * sig_of_phase))
		nodes, inds, phases = nodes[keep_n], inds[keep_n], phases[keep_n]
		if nodes.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# 4. Process P (phase=0) and S (phase=1) Edges (chunked for large edge counts)
		results = []
		fc_layers = [self.fc2, self.fc3]
		film_layers = [self.film2, self.film3]
		f_gammas = [self.f_gamma_t2, self.f_gamma_t3]
		log_bases = [self.log_gamma_base_t2, self.log_gamma_base_t3]
		sig_phases = [sig_p, sig_s]

		for p_idx in range(2):
			p_mask = phases == p_idx
			d_br = fc_layers[p_idx][-1].out_features
			if not p_mask.any():
				results.append(x.new_zeros((N_picks, d_br)))
				continue

			p_nodes = nodes[p_mask]
			p_inds = inds[p_mask]

			order_node = torch.argsort(p_nodes.to(torch.int64), stable=True)
			p_nodes = p_nodes[order_node]
			p_inds = p_inds[order_node]

			canon_order = torch.argsort(
				ipick[p_inds].to(torch.int64) * N_picks + p_inds.to(torch.int64),
				stable=True,
			)
			p_nodes = p_nodes[canon_order]
			p_inds = p_inds[canon_order]

			gammas = self._get_gammas(f_gammas[p_idx], log_bases[p_idx], ctx)
			n_edges_p = int(p_nodes.numel())
			sum_buf = torch.zeros((N_picks, d_br), device=device, dtype=torch.float32)
			out_dtype = x.dtype

			for s0 in range(0, n_edges_p, self.chunk_size):
				s1 = min(s0 + self.chunk_size, n_edges_p)
				pn_c = p_nodes[s0:s1]
				pi_c = p_inds[s0:s1]

				diff_t = tpick[pi_c].reshape(-1, 1) - tlatent[pn_c, p_idx].reshape(-1, 1)
				misfit_rel = torch.cat(
					[
						torch.exp(-1.0 * torch.abs(diff_t) / sig_phases[p_idx]),
						torch.tanh(diff_t / sig_phases[p_idx]),
					],
					dim=1,
				)

				off_sta = (sta_sp[ipick[pi_c]] - ctx_sp[A_src_in_sta[1, pn_c]]) / (10.0 * self.scale_rel)
				norm_s = torch.linalg.vector_norm(off_sta, dim=1, keepdim=True).clamp(min=1e-6)
				feat = torch.cat((off_sta / norm_s, torch.exp(-1.0 * norm_s * gammas[:, :3])), dim=1)

				p_raw = phase_label.view(-1)[pi_c].long()
				ph_idx = torch.where(
					(p_raw >= 0) & (p_raw < self.n_phases),
					p_raw,
					torch.full_like(p_raw, self.n_phases),
				)
				phase_feat_br = (
					self.phase_embed(ph_idx)
					if self.use_phase_types
					else torch.zeros((len(pi_c), self.phase_embed.embedding_dim), device=device, dtype=x.dtype)
				)

				inpt = torch.cat((x[pn_c], misfit_rel, feat, phase_feat_br), dim=1)
				emb_c = film_layers[p_idx](fc_layers[p_idx](inpt), ctx)
				out_dtype = emb_c.dtype
				sum_buf.index_add_(0, pi_c, emb_c.float())

			counts_p = torch.bincount(p_inds, minlength=N_picks).clamp(min=1).unsqueeze(-1).float()
			agg = (sum_buf / counts_p).to(out_dtype)
			results.append(agg)

		return self.norm2(results[0]), self.norm3(results[1])

	def forward(
		self,
		x,
		x_context_cart,
		x_context_t,
		x_query_cart,
		x_query_t,
		A_src_in_sta,
		tpick,
		ipick,
		phase_label,
		locs_use_cart,
		tlatent,
		embed_context,
		x_temp_warped=None,
		x_query_src_warped=None,
		locs_use_warped=None,
		trv_out=None,
		tlatent_valid=None
	):
		device = x.device
		tpick = torch.as_tensor(tpick, device=device).view(-1)
		ipick = torch.as_tensor(ipick, device=device).view(-1).long()
		phase_label = torch.as_tensor(phase_label, device=device).view(-1).long()
		A_src_in_sta = A_src_in_sta.long()

		N_q = len(x_query_cart)
		N_p = len(tpick)
		N_prod = A_src_in_sta.size(1)

		if N_p == 0 or N_q == 0:
			return x.new_zeros(N_q, N_p, self.out_dim), tpick.new_zeros(N_q, N_p, dtype=torch.bool)

		# Physical unwarped coordinates for travel-time physics
		# if trv_out is None:
		# 	trv_out = self.trv(self.ftrns2(locs_use_cart), self.ftrns2(x_query_cart))

		if trv_out is None:
			raise ValueError(
				"trv_out must be passed explicitly to ArrivalEmbedding.forward "
				"(removed stale self.trv / self.ftrns2 fallback)."
			)


		# Validate travel times BEFORE adding x_query_t (if invalid pairs are encoded as NaN/inf/<0).
		# If your GPU trv function encodes invalid pairs as 0.0, pass an explicit trv_valid mask instead!
		trv_valid = torch.isfinite(trv_out[:, :, :2]) & (trv_out[:, :, :2] >= 0.0)
		trv_out = torch.where(trv_valid, trv_out[:, :, :2], 0.0) + x_query_t.reshape(-1, 1, 1)

		tlatent_fin = torch.isfinite(tlatent[:, :2])
		if tlatent_valid is None:
			tlatent_valid = tlatent_fin
		else:
			tlatent_valid = torch.as_tensor(tlatent_valid[:, :2], device=device, dtype=torch.bool) & tlatent_fin


		# Ellipsoidally warped coordinates for 4D k-NN & spatial edge features
		ctx_sp = x_temp_warped if x_temp_warped is not None else x_context_cart
		qry_sp = x_query_src_warped if x_query_src_warped is not None else x_query_cart
		sta_sp = locs_use_warped if locs_use_warped is not None else locs_use_cart

		if not self.use_phase_types:
			phase_label = torch.zeros_like(phase_label)

		sig_p, sig_s = self._sig_t(embed_context)
		sig_f_p = 1.25 * sig_p
		sig_f_s = 1.25 * sig_s
		var_p = sig_f_p.pow(2)
		var_s = sig_f_s.pow(2)

		# Exact boolean mask under no_grad using squared-residual threshold (chunked over N_q)
		with torch.no_grad():
			log_thresh = -2.0 * math.log(self.min_thresh)
			thr_p = (var_p * log_thresh).float()
			thr_s = (var_s * log_thresh).float()
			tp_row = tpick.float().reshape(1, -1)
			mask_misfit_time = torch.empty((N_q, N_p), device=device, dtype=torch.bool)
			q_chunk = max(1, 50_000_000 // max(N_p, 1))
			for q0 in range(0, N_q, q_chunk):
				q1 = min(q0 + q_chunk, N_q)
				trv_q = trv_out[q0:q1]
				tv_p = trv_valid[q0:q1, ipick, 0]
				tv_s = trv_valid[q0:q1, ipick, 1]
				mask_misfit_time[q0:q1] = (
					(tv_p & ((trv_q[:, ipick, 0].float() - tp_row).square() < thr_p))
					| (tv_s & ((trv_q[:, ipick, 1].float() - tp_row).square() < thr_s))
				)
		isrc, iarv = torch.where(mask_misfit_time)

		# Pre-compute source-grouped CSR index over product nodes
		n_ctx = len(ctx_sp)
		src_order = torch.argsort(A_src_in_sta[1], stable=True)
		deg_srcs = torch.bincount(A_src_in_sta[1], minlength=n_ctx)
		cum_deg_srcs = torch.cat(
			(torch.zeros(1, device=device, dtype=torch.long), torch.cumsum(deg_srcs, dim=0)[:-1]),
			dim=0,
		)

		ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)
		D_h = self.fc1[-1].out_features
		n_active = len(isrc)
		if n_active == 0: return x.new_zeros(N_q, N_p, self.out_dim), mask_misfit_time

		arv_active = self.null_embed.view(1, D_h).expand(n_active, D_h).clone()

		# if n_active > 0:
		if n_active > 0 and n_ctx > 0 and N_prod > 0:
			first_elem = torch.ones(1, dtype=torch.bool, device=isrc.device)
			mask_unique = torch.cat([first_elem, isrc[1:] != isrc[:-1]])
			active_q_unique = isrc[mask_unique]

			ctx_4d = torch.cat(
				(ctx_sp, self.scale_time * x_context_t.reshape(-1, 1)), dim=1
			) / self.scale_rel
			qry_4d = torch.cat(
				(
					qry_sp[active_q_unique],
					self.scale_time * x_query_t[active_q_unique].reshape(-1, 1),
				),
				dim=1,
			) / self.scale_rel

			k_eff = min(self.k_spc_edges, ctx_4d.size(0))
			edge_idx = safe_knn(ctx_4d, qry_4d, k=k_eff, high_precision=False)

			q_knn_indices = active_q_unique[edge_idx[0]]
			ref_context_nodes = edge_idx[1]

			deg_sl = deg_srcs[ref_context_nodes]
			inc_inds = (
				torch.arange(deg_sl.sum(), device=device, dtype=torch.long)
				- torch.repeat_interleave(torch.cumsum(deg_sl, 0) - deg_sl, deg_sl)
			)
			nodes_prod = src_order[cum_deg_srcs[ref_context_nodes].repeat_interleave(deg_sl) + inc_inds]
			ind_query = q_knn_indices.repeat_interleave(deg_sl)

			sta_src_pairs = A_src_in_sta[:, nodes_prod]

			key_prod = ind_query.to(torch.int64) * len(sta_sp) + sta_src_pairs[0].to(torch.int64)
			order_kp = torch.argsort(key_prod, stable=True)
			key_prod_sorted = key_prod[order_kp]

			key_active = isrc.to(torch.int64) * len(sta_sp) + ipick[iarv].to(torch.int64)

			p_left = torch.searchsorted(key_prod_sorted, key_active, side="left")
			p_right = torch.searchsorted(key_prod_sorted, key_active, side="right")

			has_match = p_right > p_left
			if has_match.any():
				valid_indices = torch.where(has_match)[0]
				counts = p_right[valid_indices] - p_left[valid_indices]
				starts = p_left[valid_indices]

				if counts.numel() and int(counts.max()) > N_prod + 2:
					raise RuntimeError(f"phase match explode max={int(counts.max())} n_prod={N_prod}")

				offsets = torch.arange(counts.sum(), device=device) - torch.repeat_interleave(
					torch.cumsum(counts, 0) - counts, counts
				)
				matched_prod_indices = order_kp[starts.repeat_interleave(counts) + offsets]
				i_pick_match = valid_indices.repeat_interleave(counts)

				match_mask = ind_query[matched_prod_indices] == isrc[i_pick_match]
				matched_prod_indices = matched_prod_indices[match_mask]
				i_pick_match = i_pick_match[match_mask]

				node_cand = nodes_prod[matched_prod_indices]
				tp_cand = tpick[iarv[i_pick_match]]
				keep = (
					(tlatent_valid[node_cand, 0] & ((tp_cand - tlatent[node_cand, 0]).abs() < (3.0 * sig_p)))
					| (tlatent_valid[node_cand, 1] & ((tp_cand - tlatent[node_cand, 1]).abs() < (3.0 * sig_s)))
				)
				matched_prod_indices = matched_prod_indices[keep]
				i_pick_match = i_pick_match[keep]

				if i_pick_match.numel() > 0:
					q_idx = isrc[i_pick_match]
					p_arr_idx = iarv[i_pick_match]
					node_idx = nodes_prod[matched_prod_indices]
					p_idx = phase_label[p_arr_idx]

					order_node = torch.argsort(node_idx.to(torch.int64), stable=True)
					q_idx = q_idx[order_node]
					p_arr_idx = p_arr_idx[order_node]
					node_idx = node_idx[order_node]
					p_idx = p_idx[order_node]
					active_target = i_pick_match[order_node]

					canon_order = torch.argsort(
						q_idx.to(torch.int64) * N_p + p_arr_idx.to(torch.int64),
						stable=True,
					)
					q_idx = q_idx[canon_order]
					p_arr_idx = p_arr_idx[canon_order]
					node_idx = node_idx[canon_order]
					p_idx = p_idx[canon_order]
					active_target = active_target[canon_order]

					sig_both = torch.stack([sig_p, sig_s]).view(1, 2)
					g1 = self._get_gammas(self.f_gamma1, self.log_gamma_base1, ctx)
					g2 = self._get_gammas(self.f_gamma2, self.log_gamma_base2, ctx)
					g3 = self._get_gammas(self.f_gamma3, self.log_gamma_base3, ctx)

					# n_edges = int(q_idx.numel())
					# sum_buf = torch.zeros((n_active, D_h), device=device, dtype=torch.float32)
					# emb_dtype = x.dtype

					do_ckpt = bool(self.use_checkpoint and self.training and torch.is_grad_enabled())
					n_edges = int(q_idx.numel())
					sum_buf = torch.zeros((n_active, D_h), device=device, dtype=torch.float32)
					emb_dtype = x.dtype

					for s0 in range(0, n_edges, self.chunk_size):
						s1 = min(s0 + self.chunk_size, n_edges)
						q_c = q_idx[s0:s1]
						pa_c = p_arr_idx[s0:s1]
						n_c = node_idx[s0:s1]
						p_c = p_idx[s0:s1]
						at_c = active_target[s0:s1]

						if do_ckpt:
							emb_c = checkpoint(
								self._fc1_chunk,
								x, tpick, tlatent, trv_out, sta_sp, qry_sp, ctx_sp,
								x_query_t, x_context_t, ipick, A_src_in_sta,
								q_c, pa_c, n_c, p_c, sig_both, g1, g2, g3, ctx,
								tlatent_valid, trv_valid, use_reentrant=False
							)
						else:
							emb_c = self._fc1_chunk(
								x, tpick, tlatent, trv_out, sta_sp, qry_sp, ctx_sp,
								x_query_t, x_context_t, ipick, A_src_in_sta,
								q_c, pa_c, n_c, p_c, sig_both, g1, g2, g3, ctx, 
								tlatent_valid, trv_valid
							)
						emb_dtype = emb_c.dtype
						sum_buf.index_add_(0, at_c, emb_c.float())

					counts_scatter = torch.bincount(active_target, minlength=n_active)
					mask_active_scat = counts_scatter > 0
					if mask_active_scat.any():
						raw_scatter = (
							sum_buf[mask_active_scat]
							/ counts_scatter[mask_active_scat].unsqueeze(-1).float()
						).to(emb_dtype)
						arv_active[mask_active_scat] = self.norm1(raw_scatter).to(arv_active.dtype)

		agg_p, agg_s = self._process_phase_branch(
			tpick,
			tlatent,
			ipick,
			A_src_in_sta,
			ctx_sp,
			x_context_t,
			sta_sp,
			x,
			phase_label,
			ctx,
			src_order,
			deg_srcs,
			cum_deg_srcs,
			tlatent_valid=tlatent_valid
		)

		exp_p_active = agg_p[iarv]
		exp_s_active = agg_s[iarv]

		concat_active = torch.cat((arv_active, exp_p_active, exp_s_active), dim=-1)
		gated_active = concat_active * self.gate(concat_active)
		out_active = self.fc_merge(gated_active)

		flat_active = isrc * N_p + iarv
		out_flat = out_active.new_zeros(N_q * N_p, self.out_dim)
		out_flat[flat_active] = out_active
		out = out_flat.view(N_q, N_p, self.out_dim)
		return out, mask_misfit_time



class SourceStationAttention(MessagePassing):
	def __init__(
		self,
		ndim_src_in,
		ndim_arv_in,
		ndim_out,
		n_latent,
		ndim_extra=1,
		n_dim_out_src=1,
		n_heads=5,
		n_hidden=30,
		kernel_sig_t=0.5,
		use_src_pred=False,
		use_dual_attention=True,
		use_phase_types=True,
		n_phases=2,
		device="cuda",
		use_checkpoint=True,
		use_amp=True,
		chunk_size=500_000,
	):
		super().__init__(node_dim=0, aggr="add")
		self.use_checkpoint = use_checkpoint
		self.use_amp = use_amp
		self.chunk_size = int(chunk_size)

		self.f_pick_query = nn.Sequential(
			nn.Linear(ndim_arv_in + 9, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_heads * n_latent),
		)
		self.f_pick_context = nn.Sequential(
			nn.Linear(ndim_arv_in + 9, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_heads * n_latent),
		)
		self.f_pick_values = nn.Sequential(
			nn.Linear(ndim_arv_in + 9, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_heads * n_latent),
		)

		if use_dual_attention:
			self.f_source_query = nn.Sequential(
				nn.Linear(ndim_arv_in + n_heads * n_latent + 9, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_heads * n_latent),
			)
			self.f_source_context = nn.Sequential(
				nn.Linear(ndim_arv_in + n_heads * n_latent + 9, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_heads * n_latent),
			)
			self.f_source_values = nn.Sequential(
				nn.Linear(ndim_arv_in + n_heads * n_latent + 9, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_heads * n_latent),
			)
			self.merge_attn = nn.Sequential(
				nn.Linear(2 * n_latent, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_latent),
			)
			nn.init.normal_(self.merge_attn[-1].weight, std=0.01)
			nn.init.zeros_(self.merge_attn[-1].bias)

			self.null_embed_src = nn.Parameter(torch.randn(1, n_heads, n_latent) * 0.02)
			self.alpha_src = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
			self.self_dummy_src = nn.Parameter(torch.full((1, n_heads), 0.5))

			self.null_proj_src = nn.Sequential(
				nn.Linear(n_latent, n_latent),
				nn.PReLU(),
				nn.Linear(n_latent, n_latent),
			)
			nn.init.normal_(self.null_proj_src[-1].weight, std=1e-3)
			nn.init.zeros_(self.null_proj_src[-1].bias)

		self.proj_1 = nn.Linear(n_latent * n_heads, n_hidden)
		self.proj_2 = nn.Linear(n_hidden, ndim_out)

		if use_src_pred:
			self.proj_src_1 = nn.Linear(n_latent * n_heads, n_hidden)
			self.proj_src_2 = nn.Linear(n_hidden, n_hidden)
			self.proj_src_3 = nn.Linear(n_hidden, n_dim_out_src)
			self.proj_attn = nn.Linear(n_hidden, 1)
			self.activate_src = nn.PReLU()
			self.activate_src1 = nn.PReLU()
			self.use_src_pred = True
			self.n_dim_out_src = n_dim_out_src
			self.log_tau = nn.Parameter(torch.tensor([np.log(0.1)], dtype=torch.float32))
			self.null_src_logit = nn.Parameter(torch.zeros(1))
		else:
			self.use_src_pred = False

		self.scale = np.sqrt(n_latent)
		self.n_heads = n_heads
		self.n_latent = n_latent
		self.kernel_sig_t = kernel_sig_t

		self.self_bias = nn.Parameter(torch.zeros(1, n_heads))
		self.self_dummy = nn.Parameter(torch.zeros(1, n_heads))
		self.null_embed = nn.Parameter(torch.randn(1, n_heads, n_latent) * 0.02)

		n_dim_phase = 5
		self.n_phase_types = int(n_phases)
		self.n_phase_embed = n_dim_phase
		self.embed_phase = nn.Embedding(self.n_phase_types + 1, self.n_phase_embed)

		self.alpha = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))

		self.use_dual_attention = use_dual_attention
		self.ndim_feat = ndim_arv_in + ndim_extra
		self.use_phase_types = bool(use_phase_types)
		self.ndim_arv_in = ndim_arv_in
		self.n_phases = ndim_out

		self.null_proj = nn.Sequential(
			nn.Linear(n_latent, n_latent),
			nn.PReLU(),
			nn.Linear(n_latent, n_latent),
		)
		nn.init.zeros_(self.null_proj[-1].weight)
		nn.init.zeros_(self.null_proj[-1].bias)

		self.proj_null = nn.Sequential(
			nn.Linear(n_latent * n_heads, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, self.n_phases),
		)
		nn.init.zeros_(self.proj_null[-1].weight)
		nn.init.zeros_(self.proj_null[-1].bias)

		self.activate4 = nn.PReLU()
		self.device = device

	def _pack_return(self, out, null_out=None, out_src=None, return_null=False):
		if self.use_src_pred:
			return (out, null_out, out_src) if return_null else (out, out_src)
		return (out, null_out) if return_null else out

	def _pick_score_chunk(self, Q_p, K_p, e0_c, e1_c, inv_sqrt_temp):
		sc = (Q_p[e1_c].float() * K_p[e0_c].float()).sum(-1) / self.scale
		sc = sc * inv_sqrt_temp[e1_c]
		sc = sc + (e0_c == e1_c).unsqueeze(-1).float() * self.self_bias.float()
		return sc

	def _src_score_chunk(self, arv_act, node_rel_act, V_p, e0_c, e1_c, s_e_c, alpha_c, inv_sqrt_temp_src, amp_enabled):
		H, D = self.n_heads, self.n_latent
		with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
			attn_picks_c = alpha_c.to(V_p.dtype).unsqueeze(-1) * V_p[e0_c]
			attn_slice_c = attn_picks_c.reshape(-1, H * D)
			nr_dtype = V_p.dtype
			q_src_c = self.f_source_query(
				torch.cat((arv_act[e1_c].to(nr_dtype), attn_slice_c, node_rel_act[e1_c].to(nr_dtype)), dim=1)
			).view(-1, H, D)
			k_src_c = self.f_source_context(
				torch.cat((arv_act[e0_c].to(nr_dtype), attn_slice_c, node_rel_act[e0_c].to(nr_dtype)), dim=1)
			).view(-1, H, D)
		sc = (q_src_c.float() * k_src_c.float()).sum(-1) / self.scale
		return sc * inv_sqrt_temp_src[s_e_c]

	def _src_msg_chunk(self, arv_act, node_rel_act, V_p, e0_c, alpha_c, alpha_src_c, amp_enabled):
		H, D = self.n_heads, self.n_latent
		with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
			attn_picks_c = alpha_c.to(V_p.dtype).unsqueeze(-1) * V_p[e0_c]
			attn_slice_c = attn_picks_c.reshape(-1, H * D)
			nr_dtype = V_p.dtype
			v_src_c = self.f_source_values(
				torch.cat((arv_act[e0_c].to(nr_dtype), attn_slice_c, node_rel_act[e0_c].to(nr_dtype)), dim=1)
			).view(-1, H, D)
			attn_src_c = alpha_src_c.to(v_src_c.dtype).unsqueeze(-1) * v_src_c
			merged_c = self.merge_attn(torch.cat((attn_picks_c, attn_src_c), dim=2))
		return attn_picks_c.float() + merged_c.float()

	def forward(
		self,
		stime,
		trv_src,
		locs_cart,
		arrival,
		mask_arv,
		tpick,
		ipick,
		phase_label,
		sig_p=None,
		sig_s=None,
		return_null=False,
		trv_valid=None
	):
		device = arrival.device
		n_src, n_arv = len(stime), len(tpick)
		if not self.use_phase_types:
			phase_label = phase_label * 0

		# 1. Check active (src, pick) slots FIRST (handles n_src == 0 or n_arv == 0)
		mask_bool = mask_arv > 0
		src_a, pick_a = torch.where(mask_bool)
		n_act = int(src_a.numel())
		if n_act == 0:
			z = arrival.new_zeros(n_src, n_arv, self.n_phases)
			null_z = z.clone() if return_null else None
			src_z = arrival.new_zeros(n_src, self.n_dim_out_src) if self.use_src_pred else None
			return self._pack_return(z, null_z, src_z, return_null=return_null)

		# 2. Build per-station pick-pick radius graph using batch_x / batch_y
		sig_ref = (
			sig_s
			if sig_s is not None
			else (1.5 * sig_p if sig_p is not None else tpick.new_tensor(self.kernel_sig_t))
		)
		sig_win = 3.0 * sig_ref.reshape(()).float()
		sta = ipick.view(-1).long()
		t = tpick.view(-1)

		# Sort by station so batch_x / batch_y are non-decreasing (required by torch_cluster.radius)
		# Keep `sta` and `t` unsorted so downstream `pick_a` indexing stays unchanged
		sta_s, perm = torch.sort(sta, stable=True)
		t_rel = (t[perm] - t.min()).float()

		# Compress sorted station IDs to contiguous 0..K-1 (zero empty buckets)
		is_new_sta = torch.ones_like(sta_s, dtype=torch.bool)
		if sta_s.numel() > 1:
		    is_new_sta[1:] = sta_s[1:] != sta_s[:-1]
		sta_contig = torch.cumsum(is_new_sta, dim=0) - 1

		pe_s = radius(
		    t_rel.view(-1, 1),
		    t_rel.view(-1, 1),
		    r=float(sig_win),
		    batch_x=sta_contig,
		    batch_y=sta_contig,
		    max_num_neighbors=13,
		)
		# Map sorted indices back to original pick positions
		pe = perm[pe_s]
		pe = add_self_loops(remove_self_loops(pe)[0], num_nodes=n_arv)[0]
		pe = pe.flip(0).contiguous()


		slot = torch.full((n_src, n_arv), -1, device=device, dtype=torch.long)
		slot[src_a, pick_a] = torch.arange(n_act, device=device)

		# --- REPLACED m0/m1/s_e/e0/e1 BLOCK ---
		n_pe = pe.size(1)
		pe_chunk = max(1, 50_000_000 // max(n_src, 1))
		s_e_list, e0_list, e1_list = [], [], []
		for p0 in range(0, n_pe, pe_chunk):
			p1 = min(p0 + pe_chunk, n_pe)
			p_src = pe[0, p0:p1]
			p_dst = pe[1, p0:p1]
			s_c, e_c = torch.where(mask_bool[:, p_src] & mask_bool[:, p_dst])
			if s_c.numel() > 0:
				s_e_list.append(s_c)
				e0_list.append(slot[s_c, p_src[e_c]])
				e1_list.append(slot[s_c, p_dst[e_c]])

		if len(s_e_list) == 1:
			s_e, e0, e1 = s_e_list[0], e0_list[0], e1_list[0]
		elif s_e_list:
			s_e = torch.cat(s_e_list, dim=0)
			e0 = torch.cat(e0_list, dim=0)
			e1 = torch.cat(e1_list, dim=0)
		else:
			s_e = e0 = e1 = torch.empty(0, device=device, dtype=torch.long)


		E_real = int(e0.numel())
		del slot, mask_bool, pe, s_e_list, e0_list, e1_list

		# Precompute node-level travel-time features ONCE over n_act active slots (float32)
		sp = sig_p if sig_p is not None else t.new_tensor(self.kernel_sig_t)
		ss = sig_s if sig_s is not None else (1.5 * sp)

		arv_act = arrival[src_a, pick_a]
		ph_act = phase_label.view(-1)[pick_a].long()
		atime_act = t[pick_a]
		stindex_act = sta[pick_a]


		stime_flat = stime.view(-1)  # guards against (n_src, 1) broadcasting to (n_act, n_act)
		trv_p = trv_src[src_a, stindex_act, 0]
		trv_s = trv_src[src_a, stindex_act, 1]

		vp_ok = torch.isfinite(trv_p) & (trv_p >= 0.0)
		vs_ok = torch.isfinite(trv_s) & (trv_s >= 0.0)
		if trv_valid is not None:
			vp_ok = vp_ok & trv_valid[src_a, stindex_act, 0].bool()
			vs_ok = vs_ok & trv_valid[src_a, stindex_act, 1].bool()

		trv_p_safe = torch.where(vp_ok, trv_p, torch.zeros_like(trv_p))
		trv_s_safe = torch.where(vs_ok, trv_s, torch.zeros_like(trv_s))

		dt_p = (atime_act - (trv_p_safe + stime_flat[src_a])).reshape(-1, 1).float()
		dt_s = (atime_act - (trv_s_safe + stime_flat[src_a])).reshape(-1, 1).float()
		sp_f = sp.float().clamp(min=1e-6)
		ss_f = ss.float().clamp(min=1e-6)


		ph_idx = torch.where(
			(ph_act >= 0) & (ph_act < self.n_phase_types),
			ph_act,
			torch.full_like(ph_act, self.n_phase_types),
		)
		phase_feat = (
			self.embed_phase(ph_idx)
			if self.use_phase_types
			else arv_act.new_zeros((len(ph_act), self.n_phase_embed))
		)

		vp_m = vp_ok.reshape(-1, 1).float()
		vs_m = vs_ok.reshape(-1, 1).float()

		node_rel_act = torch.cat(
			(
				torch.exp(-torch.abs(dt_p) / sp_f) * vp_m,
				torch.tanh(dt_p / sp_f) * vp_m,
				torch.exp(-torch.abs(dt_s) / ss_f) * vs_m,
				torch.tanh(dt_s / ss_f) * vs_m,
				phase_feat.float(),
			),
			dim=1,
		)  # (n_act, 9)


		H, D = self.n_heads, self.n_latent
		amp_enabled = bool(self.use_amp and arv_act.is_cuda and torch.cuda.is_bf16_supported())
		do_ckpt = bool(self.use_checkpoint and self.training and torch.is_grad_enabled())
		chunk_size = self.chunk_size

		# 1. Node-level pick Q/K/V and single null_kv (hoisted from E edges -> n_act nodes)
		with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
			node_in = torch.cat((arv_act, node_rel_act.to(arv_act.dtype)), dim=1)
			Q_p = self.f_pick_query(node_in).view(n_act, H, D)
			K_p = self.f_pick_context(node_in).view(n_act, H, D)
			V_p = self.f_pick_values(node_in).view(n_act, H, D)
			null_kv = self.null_proj(self.null_embed)  # (1, H, D)

		# 2. Exact pick-attention degrees, temperatures, and softmax (float32)
		deg = (torch.bincount(e1, minlength=n_act) + 1).float().clamp(min=1.0).detach()
		alpha_exp = torch.clamp(self.alpha.float(), min=0.2, max=1.2)
		inv_sqrt_temp = (1.5 + torch.log1p(deg).pow(alpha_exp)).rsqrt().unsqueeze(-1)  # (n_act, 1)

		score_null = (Q_p.float() * null_kv.float()).sum(-1) / self.scale
		score_null = score_null * inv_sqrt_temp + self.self_dummy.float()

		score_chunks = []
		for s0 in range(0, E_real, chunk_size):
			s1 = min(s0 + chunk_size, E_real)
			e0_c, e1_c = e0[s0:s1], e1[s0:s1]
			if do_ckpt:
				sc = checkpoint(self._pick_score_chunk, Q_p, K_p, e0_c, e1_c, inv_sqrt_temp, use_reentrant=False)
			else:
				sc = self._pick_score_chunk(Q_p, K_p, e0_c, e1_c, inv_sqrt_temp)
			score_chunks.append(sc)

		scores_real = torch.cat(score_chunks, dim=0) if score_chunks else score_null.new_empty((0, H))
		all_scores = torch.cat((scores_real, score_null), dim=0)
		all_dst = torch.cat((e1, torch.arange(n_act, device=device, dtype=torch.long)), dim=0)
		alpha_all = softmax(all_scores, all_dst, num_nodes=n_act)
		alpha_real = alpha_all[:E_real]
		alpha_null = alpha_all[E_real:]
		del score_chunks, scores_real, all_scores, all_dst

		if not self.use_dual_attention:
			emb = (alpha_null.to(null_kv.dtype).unsqueeze(-1) * null_kv).float()
			for s0 in range(0, E_real, chunk_size):
				s1 = min(s0 + chunk_size, E_real)
				msg_c = (alpha_real[s0:s1].to(V_p.dtype).unsqueeze(-1) * V_p[e0[s0:s1]]).float()
				emb.index_add_(0, e1[s0:s1], msg_c)
		else:
			# 3. Exact source-attention degrees, temperatures, and softmax (float32)
			# Matches sindex = cat((s_e, src_a, src_a)) from original code
			deg_src = (
				torch.bincount(s_e, minlength=n_src) + torch.bincount(src_a, minlength=n_src) # * 2
			).float().clamp(min=1.0).detach()
			alpha_src_exp = torch.clamp(self.alpha_src.float(), min=0.2, max=1.2)
			inv_sqrt_temp_src = (1.5 + torch.log1p(deg_src).pow(alpha_src_exp)).rsqrt().unsqueeze(-1)  # (n_src, 1)

			with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
				null_kv_src = self.null_proj_src(self.null_embed_src)  # (1, H, D)

			null_dot_src = (null_kv_src.float() * null_kv_src.float()).sum(-1) / self.scale  # (1, H)
			score_ds = null_dot_src * inv_sqrt_temp_src[src_a] + self.self_dummy_src.float()  # (n_act, H)

			# Pass 1: chunked source attention scores (only stores (E_real, H) scalars)
			src_score_chunks = []
			for s0 in range(0, E_real, chunk_size):
				s1 = min(s0 + chunk_size, E_real)
				e0_c, e1_c, s_e_c = e0[s0:s1], e1[s0:s1], s_e[s0:s1]
				a_c = alpha_real[s0:s1]
				if do_ckpt:
					sc_src = checkpoint(
						self._src_score_chunk,
						arv_act,
						node_rel_act,
						V_p,
						e0_c,
						e1_c,
						s_e_c,
						a_c,
						inv_sqrt_temp_src,
						amp_enabled,
						use_reentrant=False,
					)
				else:
					sc_src = self._src_score_chunk(
						arv_act, node_rel_act, V_p, e0_c, e1_c, s_e_c, a_c, inv_sqrt_temp_src, amp_enabled
					)
				src_score_chunks.append(sc_src)

			scores_src_real = torch.cat(src_score_chunks, dim=0) if src_score_chunks else score_ds.new_empty((0, H))
			all_scores_src = torch.cat((scores_src_real, score_ds), dim=0)
			all_sindex = torch.cat((s_e, src_a), dim=0)
			alpha_src_real = softmax(all_scores_src, all_sindex, num_nodes=n_src)[:E_real]
			del src_score_chunks, scores_src_real, all_scores_src, all_sindex

			# Pass 2: initialize emb with exact null-edge & dummy-edge contributions, then chunk-add real edges
			with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
				attn_picks_null = alpha_null.to(null_kv.dtype).unsqueeze(-1) * null_kv
				merged_null = self.merge_attn(
					torch.cat((attn_picks_null, torch.zeros_like(attn_picks_null)), dim=2)
				)
				merged_ds = self.merge_attn(
					attn_picks_null.new_zeros((1, 1, 2 * D))
				)
			emb = attn_picks_null.float() + merged_null.float() + merged_ds.float()

			for s0 in range(0, E_real, chunk_size):
				s1 = min(s0 + chunk_size, E_real)
				e0_c, e1_c = e0[s0:s1], e1[s0:s1]
				a_c, a_src_c = alpha_real[s0:s1], alpha_src_real[s0:s1]
				if do_ckpt:
					msg_c = checkpoint(
						self._src_msg_chunk,
						arv_act,
						node_rel_act,
						V_p,
						e0_c,
						a_c,
						a_src_c,
						amp_enabled,
						use_reentrant=False,
					)
				else:
					msg_c = self._src_msg_chunk(
						arv_act, node_rel_act, V_p, e0_c, a_c, a_src_c, amp_enabled
					)
				emb.index_add_(0, e1_c, msg_c)

		emb = emb.to(self.proj_1.weight.dtype).view(n_act, -1)

		proj_out = self.proj_2(self.activate4(self.proj_1(emb)))
		out = proj_out.new_zeros(n_src, n_arv, self.n_phases)
		out[src_a, pick_a] = proj_out

		null_out = None
		if return_null:
			null_vals = self.proj_null(emb)
			null_out = null_vals.new_zeros(n_src, n_arv, self.n_phases)
			null_out[src_a, pick_a] = null_vals

		out_src = None
		if self.use_src_pred:
			out_src_p = self.activate_src(self.proj_src_1(emb))
			score = self.proj_attn(out_src_p).squeeze(-1)

			n_active = torch.bincount(src_a, minlength=n_src).float().clamp(min=1.0)
			tau = (torch.exp(self.log_tau.float()) * n_active.sqrt()).clamp(min=1e-4)

			logits_act = score.float() / tau[src_a]
			logits_null = self.null_src_logit.float().expand(n_src) / tau
			all_logits = torch.cat([logits_act, logits_null], dim=0)
			all_src = torch.cat([src_a, torch.arange(n_src, device=device, dtype=torch.long)], dim=0)
			alpha_act = softmax(all_logits, all_src, num_nodes=n_src)[:n_act]

			src_pooled = out_src_p.new_zeros(n_src, out_src_p.size(-1), dtype=torch.float32)
			src_pooled.index_add_(0, src_a, alpha_act.unsqueeze(-1) * out_src_p.float())
			out_src = self.proj_src_3(
				self.activate_src1(self.proj_src_2(src_pooled.to(out_src_p.dtype)))
			)

		return self._pack_return(out, null_out, out_src, return_null=return_null)


################################
######## Helper Modules ########
################################


class FiLM(nn.Module):
	"""Feature-wise Linear Modulation with zero-initialized identity defaults."""

	def __init__(self, embed_dim, feature_dim):
		super().__init__()
		self.fc = nn.Linear(embed_dim, 2 * feature_dim)
		nn.init.zeros_(self.fc.weight)
		nn.init.zeros_(self.fc.bias)

	def forward(self, x, embed_context):
		film_params = self.fc(embed_context)
		gamma, beta = film_params.chunk(2, dim=-1)
		out = x.float() * (1.0 + gamma.float()) + beta.float()
		return out.to(x.dtype)


class FiLM2Layer(nn.Module):
	"""2-layer FiLM generator with zero-initialized final projection."""

	def __init__(self, embed_dim, feature_dim, hidden_dim=30):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(embed_dim, hidden_dim),
			nn.PReLU(),
			nn.Linear(hidden_dim, feature_dim),
		)
		nn.init.zeros_(self.net[-1].weight)
		nn.init.zeros_(self.net[-1].bias)

	def forward(self, x, embed_context):
		gamma = 0.5 * torch.tanh(self.net(embed_context).float())
		return (x.float() * (1.0 + gamma)).to(x.dtype)


class ScaleFiLM(nn.Module):
	def __init__(self, embed_dim, features):
		super().__init__()
		self.net = nn.Linear(embed_dim, features)
		nn.init.zeros_(self.net.weight)
		nn.init.zeros_(self.net.bias)

	def forward(self, x, embed_context):
		gamma = 0.5 * torch.tanh(self.net(embed_context).float())
		return (x.float() * (1.0 + gamma)).to(x.dtype)


class RMSNorm(nn.Module):
	def __init__(self, dim: int, eps: float = 1e-6):
		super().__init__()
		self.eps = eps
		self.weight = nn.Parameter(torch.ones(dim))

	def forward(self, x):
		x_f = x.float()
		variance = x_f.pow(2).mean(-1, keepdim=True)
		normed = x_f * torch.rsqrt(variance + self.eps)
		return (normed * self.weight.float()).to(x.dtype)


class RadialSoftClamp(nn.Module):
	def __init__(self, r_max: float):
		super().__init__()
		self.r_max = float(r_max)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x_f = x.float()
		norm = x_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
		scale = (self.r_max * torch.tanh(norm / self.r_max)) / norm
		return (x_f * scale).to(x.dtype)



#################################
######### Model Wrapper #########
#################################


# pos_rel_tm boundary assumption: dist_to_edge = torch.minimum(t_node, win_dur - t_node) assumes 
# x_temp_cuda_t spans [0, time_shift_range]. If extract_subgraph is called with a non-zero min_t, 
# those boundary distances shift by min_t.


class GCN_Detection_Network_extended(nn.Module):
	def __init__(
		self,
		ftrns1,
		ftrns2,
		scale_rel=1.0,
		scale_time=1.0,
		use_absolute_pos=False,
		use_gradient_loss=False,
		use_expanded=True,
		use_embedding=True,
		use_src_pred=False,
		use_sigmoid=False,
		attach_time=True,
		use_absolute_offset=True,
		use_top_k=True,
		use_checkpoint=True,
		trv=None,
		k_spc_edges=None,
		use_phase_types = True,
		device="cuda",
	):
		super().__init__()

		# -----------------------------------------------------------------
		# 1. Configuration & Feature Dimensions
		# -----------------------------------------------------------------
		self.device = device
		self.ftrns1_diff = ftrns1
		self.ftrns2_diff = ftrns2

		self.scale_rel = scale_rel
		self.scale_time = scale_time
		self.use_absolute_pos = use_absolute_pos
		self.use_gradient_loss = use_gradient_loss
		self.activate_gradient_loss = False
		self.attach_time = attach_time
		self.use_expanded = use_expanded
		self.use_embedding = use_embedding
		self.use_direct_output = True
		self.use_sigmoid = use_sigmoid
		self.use_src_pred = use_src_pred
		self.use_absolute_offset = use_absolute_offset
		self.use_top_k = use_top_k
		self.activate = lambda x: x
		self._cached_prod_geom = None
		self.use_phase_types = use_phase_types

		# self.trv = trv

		# Inside __init__ (section 1):
		self.depth_boost = 1.0
		self.use_spherical = False
		self.register_buffer("rbest", torch.eye(3, dtype=torch.float32), persistent=False)
		self.register_buffer("mn", torch.zeros((1, 3), dtype=torch.float32), persistent=False)

		embed_vector_dim = 10
		n_dim_extra_inpt = (1 if attach_time else 0) + (7 if use_absolute_offset else 0)
		n_dim_extra_feat = 20 if use_embedding else 0
		agg_in_channels = 4 + n_dim_extra_inpt + n_dim_extra_feat + embed_vector_dim

		# -----------------------------------------------------------------
		# 2. Scale Context & Product-Graph Encoder Stack
		# -----------------------------------------------------------------
		# self.embed_vector = nn.Sequential(
		#     nn.Linear(6, 30),
		#     nn.SiLU(),
		#     nn.Linear(30, embed_vector_dim),
		# )


		self.embed_vector = nn.Sequential(
			nn.Linear(6 + 5 + 3, 30),
			nn.SiLU(),
			nn.Linear(30, embed_vector_dim),
			RadialSoftClamp(r_max=2.0 * np.sqrt(embed_vector_dim)),
		)


		self.DataAggregation = DataAggregationExpanded(
			in_channels=agg_in_channels,
			out_channels=15,
			use_absolute_pos=use_absolute_pos,
			use_offsets=use_absolute_offset,
			embed_dim=embed_vector_dim,
			use_expanded=use_expanded,
			use_top_k=use_top_k,
			use_embedding=use_embedding,
			use_checkpoint='auto', # use_checkpoint
		)

		if self.use_absolute_offset or self.use_embedding:
			init_gammas_sp = torch.tensor([0.1, 1.0, 5.0], dtype=torch.float32).reshape(1, 3)
			self.log_gamma_base = nn.Parameter(torch.log(init_gammas_sp))
			self.f_gamma = nn.Linear(embed_vector_dim, 1 + 3)

		# -----------------------------------------------------------------
		# 3. Source-Graph Spatial & Space-Time Backbone
		# -----------------------------------------------------------------
		self.Bipartite_ReadIn = BipartiteGraphOperator(30, 15)
		self.SpatialAggregation1 = SpatialAggregation(15, 30, use_checkpoint = use_checkpoint)
		self.SpatialAggregation2 = SpatialAggregation(30, 30, use_checkpoint = use_checkpoint)
		self.SpatialAggregation3 = SpatialAggregation(30, 30, use_checkpoint = use_checkpoint)
		self.SpaceTimeDirect = SpaceTimeDirect(30, 30)
		self.SpaceTimeAttention = SpaceTimeAttention(30, 30, 8, 15)

		if self.use_expanded:
			self.SpatialAggregation2_expanded = SpatialAggregation(30, 30, zero_offsets = True, use_checkpoint = use_checkpoint)
			self.gate_expanded = nn.Linear(2 * 30 + embed_vector_dim, 30)

		self.proj_soln1 = nn.Sequential(nn.Linear(30, 30), nn.PReLU(), nn.Linear(30, 1))
		self.proj_soln2 = nn.Sequential(nn.Linear(30, 30), nn.PReLU(), nn.Linear(30, 1))

		# -----------------------------------------------------------------
		# 4. Association & Arrival Readout Modules
		# -----------------------------------------------------------------
		self.BipartiteGraphReadOutOperator = BipartiteGraphReadOutOperator(30, 15)
		self.DataAggregationAssociation = DataAggregationAssociation(
			in_channels=15,
			out_channels=15,
			use_embedding=use_embedding,
			use_offsets=use_absolute_offset,
			use_checkpoint = 'auto' # use_checkpoint
		)
		# self.ArrivalEmbedding = ArrivalEmbedding(
		# 	30, 30, trv=trv, k_spc_edges=k_spc_edges, use_phase_types = use_phase_types, device=device, ftrns2=ftrns2
		# )

		self.ArrivalEmbedding = ArrivalEmbedding(
			30, 30, k_spc_edges=k_spc_edges, use_phase_types = use_phase_types, device=device
		)

		self.Arrivals = SourceStationAttention(
			30, 30, 2, 15, n_heads=3, use_src_pred=use_src_pred, use_phase_types = use_phase_types, device=device
		)

		# -----------------------------------------------------------------
		# 5. Parameter Initialization & Device Placement
		# -----------------------------------------------------------------
		self._init_weights()
		self.to(device)

	def _init_weights(self):
		if self.use_expanded:
			nn.init.constant_(self.gate_expanded.bias, -2.0)

		if self.use_absolute_offset or self.use_embedding:
			nn.init.normal_(self.f_gamma.weight, std=0.01)
			nn.init.zeros_(self.f_gamma.bias)

		for fc in (self.SpaceTimeDirect.fc1, self.SpaceTimeDirect.fc2):
			nn.init.kaiming_normal_(fc.weight, nonlinearity="leaky_relu")
			if fc.bias is not None:
				nn.init.zeros_(fc.bias)

		for proj in (self.proj_soln1, self.proj_soln2):
			nn.init.kaiming_normal_(proj[0].weight, nonlinearity="leaky_relu")
			if proj[0].bias is not None:
				nn.init.zeros_(proj[0].bias)
			nn.init.normal_(proj[2].weight, std=0.01)
			if proj[2].bias is not None:
				nn.init.zeros_(proj[2].bias)


	def _compute_rel_pos_feat(self, embed_context, pos_unit_sp, pos_norm_sp, pos_rel_tm):
		with torch.amp.autocast("cuda", enabled=False):
			delta = self.f_gamma(embed_context.float()).float()
			alpha = 0.5 * torch.tanh(delta[:, :1])
			residuals = 0.2 * torch.tanh(delta[:, 1:])
			gammas = torch.exp(self.log_gamma_base[:, :3].float() + alpha + residuals)
			spatial_decay = torch.exp(-1.0 * pos_norm_sp.float() * gammas)
			return torch.cat((pos_unit_sp.float(), spatial_decay, pos_rel_tm.float()), dim=-1)

	def _prepare_product_inputs(
		self,
		Slice,
		A_in_sta,
		A_in_src,
		A_src_in_sta,
		A_sta_sta,
		A_src_src,
		A_prod_src_src_edge_id,
		locs_use_cart,
		x_temp_cuda_cart,
		x_temp_cuda_t,
		embed_context,
		use_cached_graph: bool = False,
	):
		"""
		Computes unique station/source edge geometry ONCE, product-node station-to-source
		vectors for Bipartite_ReadIn, and optional 7D preconditioner features directly from
		StaggeredSubgraphExtractor tensors (no (E_prod, D) materialization).
		"""
		rel_pos_feat = None

		# Fast-path: reuse precomputed static geometry & long edge indices across windows
		if use_cached_graph and getattr(self, "_cached_prod_geom", None) is not None:
			(
				pos_rel_sp,
				pos_norm_sp,
				pos_unit_sp,
				pos_rel_tm,
				A_in_sta_long,
				A_in_src_long,
				geom_args,
			) = self._cached_prod_geom

			if self.use_embedding:
				rel_pos_feat = self._compute_rel_pos_feat(
					embed_context, pos_unit_sp, pos_norm_sp, pos_rel_tm
				)
				Slice = torch.cat((Slice, rel_pos_feat.to(Slice.dtype)), dim=1)

			return (
				Slice,
				rel_pos_feat,
				pos_rel_sp,
				pos_norm_sp,
				A_in_sta_long,
				A_in_src_long,
				geom_args,
			)

		sta_dir = sta_norm_sp = sta_edge_id = None
		src_dir = src_norm_sp = src_tm = src_norm_tm = src_edge_id = None

		if self.use_absolute_offset:
			# 1. Unique station edges
			sta_ei = A_sta_sta.long()
			n_act_sta = locs_use_cart.shape[0]
			sta_s0 = A_src_in_sta[0].long()

			uniq_sta_key = sta_ei[0] * n_act_sta + sta_ei[1]
			if uniq_sta_key.numel() > 1 and not torch.all(uniq_sta_key[:-1] <= uniq_sta_key[1:]):
				uniq_sta_key, sta_perm = torch.sort(uniq_sta_key)
				sta_ei = sta_ei[:, sta_perm]
			prod_sta_key = sta_s0[A_in_sta[0].long()] * n_act_sta + sta_s0[A_in_sta[1].long()]
			sta_edge_id = torch.searchsorted(uniq_sta_key, prod_sta_key)

			## Can remove this
			assert (sta_edge_id < uniq_sta_key.numel()).all() and (uniq_sta_key[sta_edge_id] == prod_sta_key).all()

			sta_sp = (locs_use_cart[sta_ei[1]] - locs_use_cart[sta_ei[0]]) / self.scale_rel
			sta_norm_sp = torch.linalg.vector_norm(sta_sp, dim=1, keepdim=True)
			sta_dir = sta_sp / sta_norm_sp.clamp(min=1e-6)

			# 2. Unique source edges
			src_ei = A_src_src.long()
			src_edge_id = A_prod_src_src_edge_id.long()

			src_sp = (x_temp_cuda_cart[src_ei[1]] - x_temp_cuda_cart[src_ei[0]]) / self.scale_rel
			src_tm = (
				self.scale_time * (x_temp_cuda_t[src_ei[1]] - x_temp_cuda_t[src_ei[0]]).view(-1, 1)
			) / self.scale_rel
			src_norm_sp = torch.linalg.vector_norm(src_sp, dim=1, keepdim=True)
			src_dir = src_sp / src_norm_sp.clamp(min=1e-6)
			src_norm_tm = torch.abs(src_tm)

		# # 3. Exact station-to-source vector convention
		# s_idx = A_src_in_sta[0].long()
		# u_idx = A_src_in_sta[1].long()
		# pos_rel_sp = (x_temp_cuda_cart[u_idx] - locs_use_cart[s_idx]) / (30.0 * self.src_x_kernel)
		# pos_norm_sp = torch.linalg.vector_norm(pos_rel_sp, dim=1, keepdim=True)
		# pos_unit_sp = pos_rel_sp / pos_norm_sp.clamp(min=1e-6)

		# 3. Exact station-to-source vector convention (autocast-safe for large meter coords)
		s_idx = A_src_in_sta[0].long()
		u_idx = A_src_in_sta[1].long()
		with torch.amp.autocast("cuda", enabled=False):
			pos_rel_raw = x_temp_cuda_cart[u_idx].float() - locs_use_cart[s_idx].float()
			dist_m = torch.linalg.vector_norm(pos_rel_raw, dim=1, keepdim=True)
			pos_unit_sp = pos_rel_raw / dist_m.clamp(min=1e-6)
			pos_norm_sp = 0.5 * torch.log1p(dist_m / float(self.scale_rel))
			pos_rel_sp = pos_unit_sp * pos_norm_sp  # preserves ||diff_sp|| == norm_pos


		# Symmetric distance to nearest window boundary in units of src_t_kernel,
		# smoothly saturating at ~1.0 inside the window interior (time-translation invariant!)
		t_node = x_temp_cuda_t[u_idx].view(-1, 1)
		win_dur = float(getattr(self, "time_shift_range", 0.0))
		if win_dur > 0.0:
			dist_to_edge = torch.minimum(t_node, win_dur - t_node).clamp(min=0.0)
			pos_rel_tm = torch.tanh(dist_to_edge / (3.0 * self.src_t_kernel))
		else:
			pos_rel_tm = torch.ones_like(t_node)

		A_in_sta_long = A_in_sta.long()
		A_in_src_long = (
			(A_in_src[0].long(), A_in_src[1].long())
			if isinstance(A_in_src, (tuple, list))
			else A_in_src.long()
		)
		geom_args = (sta_dir, sta_norm_sp, src_dir, src_norm_sp, src_tm, src_norm_tm, sta_edge_id, src_edge_id)

		if use_cached_graph:
			self._cached_prod_geom = (
				pos_rel_sp.detach(),
				pos_norm_sp.detach(),
				pos_unit_sp.detach(),
				pos_rel_tm.detach(),
				A_in_sta_long,
				A_in_src_long,
				tuple(g.detach() if isinstance(g, torch.Tensor) else g for g in geom_args),
			)

		# 4. Append 7D source-to-station relative features ONLY when use_embedding=True
		if self.use_embedding:
			rel_pos_feat = self._compute_rel_pos_feat(
				embed_context, pos_unit_sp, pos_norm_sp, pos_rel_tm
			)
			Slice = torch.cat((Slice, rel_pos_feat.to(Slice.dtype)), dim=1)

		return (
			Slice,
			rel_pos_feat,
			pos_rel_sp,
			pos_norm_sp,
			A_in_sta_long,
			A_in_src_long,
			geom_args,
		)


	def _encode_source_backbone(
		self,
		Slice,
		Mask,
		A_in_sta,
		A_in_src,
		A_sta_sta,
		A_src_src,
		A_prod_src_src_edge_id,
		A_src_in_edges,
		A_src_in_sta,
		A_src,
		locs_use_cart,
		x_temp_cuda_cart,
		x_temp_cuda_t,
		embed_context,
		use_cached_graph: bool = False
	):
		"""
		Shared product-graph + source-graph spatial encoding used by all forward modes.
		"""
		n_temp = x_temp_cuda_cart.shape[0]
		assert x_temp_cuda_cart.shape[1] == 3

		x_temp_cuda = torch.cat(
			(x_temp_cuda_cart, self.scale_time * x_temp_cuda_t.reshape(-1, 1)),
			dim=1,
		)
		# amp_inpt = Slice[:, [0, 6]] if self.use_top_k else Slice[:, :2]

		block_stride = Slice.shape[1] // 4  # == 3 * k_top (6 when k_top=2)
		amp_inpt = Slice[:, [0, block_stride]]

		# amp_inpt = (
		#     Slice[:, [2 * block_stride, 3 * block_stride]]
		#     if self.use_phase_types
		#     else Slice[:, [0, block_stride]]
		# )

		Slice_in, rel_pos_feat, pos_rel_sp, pos_norm_sp, A_in_sta_long, A_in_src_long, geom_args = (
			self._prepare_product_inputs(
				Slice=Slice,
				A_in_sta=A_in_sta,
				A_in_src=A_in_src,
				A_src_in_sta=A_src_in_sta,
				A_sta_sta=A_sta_sta,
				A_src_src=A_src_src,
				A_prod_src_src_edge_id=A_prod_src_src_edge_id,
				locs_use_cart=locs_use_cart,
				x_temp_cuda_cart=x_temp_cuda_cart,
				x_temp_cuda_t=x_temp_cuda_t,
				embed_context=embed_context,
				use_cached_graph = use_cached_graph
			)
		)

		x_latent, g_embed = self.DataAggregation(
			Slice_in,
			Mask,
			A_in_sta_long,
			A_in_src_long,
			embed_context,
			*geom_args,
		)

		has_expanded_src = isinstance(A_src, (tuple, list))
		A_src_local = A_src[0] if has_expanded_src else A_src

		readin_graph = A_src_in_edges if A_src_in_edges is not None else A_src_in_sta
		x, support = self.Bipartite_ReadIn(
			x_latent,
			readin_graph,
			Mask,
			embed_context,
			amp=amp_inpt,
			num_target_nodes=n_temp,
			diff_sp=pos_rel_sp,
			norm_pos=pos_norm_sp,
		)

		src_geom = (
			geom_args[2:6]
			if (self.use_absolute_offset and A_src_local is A_src_src)
			else None
		)

		x = self.SpatialAggregation1(
			x, embed_context, A_src_local, x_temp_cuda, support=support, edge_geom=src_geom
		)
		x_local = self.SpatialAggregation2(
			x, embed_context, A_src_local, x_temp_cuda, support=support, edge_geom=src_geom
		)
		if self.use_expanded and has_expanded_src:
			x_expand = self.SpatialAggregation2_expanded(
				x, embed_context, A_src[1], x_temp_cuda, support=support
			)
			gate = torch.sigmoid(
				self.gate_expanded(
					torch.cat((x_local, x_expand, embed_context.expand(x_local.shape[0], -1)), dim=1)
				)
			)
			x = x_local + gate * x_expand
		else:
			x = x_local
		x_spatial = self.SpatialAggregation3(
			x, embed_context, A_src_local, x_temp_cuda, support=support, edge_geom=src_geom
		)

		return (
			x_latent,
			g_embed,
			x_spatial,
			support,
			rel_pos_feat,
			pos_rel_sp,
			pos_norm_sp,
			A_in_sta_long,
			A_in_src_long,
			geom_args,
		)

	def forward_data_aggregation(self, sub, locs_all_cart, X_3d_cart):
		"""
		Standalone entry point to test & benchmark DataAggregationExpanded directly on `sub`
		returned by StaggeredSubgraphExtractor.
		"""
		embed_context = self.embed_vector(self.embedding_vector)

		# locs_use_cart = locs_all_cart[sub["active_sta"].long()]
		# x_temp_cuda_cart = X_3d_cart[sub["active_node_3d"].long()]
		locs_use_warped = self._warp_cart(locs_all_cart[sub["active_sta"].long()])
		x_temp_warped = self._warp_cart(X_3d_cart[sub["active_node_3d"].long()])
		x_temp_cuda_t = sub["active_time_rel"]

		Slice_in, _, _, _, A_in_sta, A_in_src, geom_args = self._prepare_product_inputs(
			Slice=sub["sta_to_src_val"],
			A_in_sta=sub["A_prod_sta_sta"],
			A_in_src=sub["A_prod_src_src"],
			A_src_in_sta=sub["A_src_in_sta"],
			A_sta_sta=sub["A_sta_sta"],
			A_src_src=sub["A_src_src"],
			A_prod_src_src_edge_id=sub["A_prod_src_src_edge_id"],
			locs_use_cart=locs_use_warped,
			x_temp_cuda_cart=x_temp_warped,
			x_temp_cuda_t=x_temp_cuda_t,
			embed_context=embed_context,
		)

		x_latent, g_embed = self.DataAggregation(
			Slice_in,
			sub["sta_to_src_mask"],
			A_in_sta,
			A_in_src,
			embed_context,
			*geom_args,
		)
		return x_latent, g_embed

	def forward(
		self,
		Slice,
		Mask,
		A_in_sta=None,
		A_in_src=None,
		A_sta_sta=None,
		A_src_src=None,
		A_prod_src_src_edge_id=None,
		A_src_in_edges=None,
		A_Lg_in_src=None,
		A_src_in_sta=None,
		A_src=None,
		A_edges_p=None,
		A_edges_s=None,
		dt_partition=None,
		tlatent=None,
		tlatent_valid=None,
		tpick=None,
		ipick=None,
		phase_label=None,
		locs_use_cart=None,
		x_temp_cuda_cart=None,
		x_temp_cuda_t=None,
		x_query_cart=None,
		x_query_src_cart=None,
		t_query=None,
		tq_sample=None,
		trv_out_q=None,
		return_null=True,
		save_state=False,
		use_cached_graph=False,
		run_association=True,
		save_association_state=False,
		n_reshape=1,
	):
		"""
		Unified forward pass supporting dynamic graphs, cached fixed graphs (`use_cached_graph=True`),
		and source-only inference without association/arrival predictions (`run_association=False`).
		"""
		if use_cached_graph:
			A_in_sta = self.A_in_sta
			A_in_src = self.A_in_src
			A_sta_sta = self.A_sta_sta
			A_src_src = self.A_src_src
			A_prod_src_src_edge_id = self.A_prod_src_src_edge_id
			A_src_in_edges = self.A_src_in_edges
			A_Lg_in_src = self.A_Lg_in_src
			A_src_in_sta = self.A_src_in_sta
			A_src = (self.A_src, self.Ac) if (self.use_expanded and self.Ac is not None) else self.A_src
			tlatent = self.tlatent
			tlatent_valid = getattr(self, "tlatent_valid", None)

		n_line_nodes = Slice.shape[0]
		embed_context = self.embed_vector(self.embedding_vector)

		# # Identity near origin, smoothly saturates only for extreme OOD norms (> R_max)
		# R_max = 5.0
		# norm = embed_context.norm(dim=-1, keepdim=True).clamp(min=1e-6)
		# embed_context = embed_context * (R_max * torch.tanh(norm / R_max) / norm)


		# Warp coordinates ONCE for all spatial/4D graph edges, RBF kernels, and k-NN queries
		locs_use_warped = self._warp_cart(locs_use_cart)
		x_temp_warped = self._warp_cart(x_temp_cuda_cart)
		x_query_warped = self._warp_cart(x_query_cart)
		x_query_src_warped = (
			self._warp_cart(x_query_src_cart) if x_query_src_cart is not None else None
		)

		# 1. Shared Product + Source Spatial Encoding (uses warped geometry)
		(
			x_latent,
			g_embed,
			x_spatial,
			support,
			rel_pos_feat,
			pos_rel_sp,
			pos_norm_sp,
			A_in_sta_long,
			A_in_src_long,
			geom_args,
		) = self._encode_source_backbone(
			Slice=Slice,
			Mask=Mask,
			A_in_sta=A_in_sta,
			A_in_src=A_in_src,
			A_sta_sta=A_sta_sta,
			A_src_src=A_src_src,
			A_prod_src_src_edge_id=A_prod_src_src_edge_id,
			A_src_in_edges=A_src_in_edges,
			A_src_in_sta=A_src_in_sta,
			A_src=A_src,
			locs_use_cart=locs_use_warped,
			x_temp_cuda_cart=x_temp_warped,
			x_temp_cuda_t=x_temp_cuda_t,
			embed_context=embed_context,
			use_cached_graph = use_cached_graph
		)

		if save_state:
			self.set_internal_state(
				x_spatial, x_temp_cuda_cart, x_temp_cuda_t, support, x_temp_warped=x_temp_warped
			)

		# 2. Continuous Space-Time Query Readout (uses warped geometry)
		x = self.proj_soln2(
			self.SpaceTimeAttention(
				x_spatial, x_query_warped, x_temp_warped, t_query, x_temp_cuda_t, embed_context, support
			)
		)
		if n_reshape > 1:
			x = x.reshape(-1, n_reshape, 1)

		# Exit after query readout only if we don't need to compute/cache `s`
		if not run_association and not (save_state and save_association_state):
			return [], self.activate(x)

		# 3. Fixed-Grid Source Readout + Association & Arrival Predictions
		if self.use_direct_output:
			y_latent = self.SpaceTimeDirect(x_spatial, embed_context)
		else:
			y_latent = self.SpaceTimeAttention(
				x_spatial, x_temp_warped, x_temp_warped, x_temp_cuda_t, x_temp_cuda_t, embed_context, support
			)
		y = self.proj_soln1(y_latent)

		# mask_out = y * torch.sigmoid((y - 0.05) / 0.025)
		# if mask_out.dim() == 1:
		#     mask_out = mask_out.unsqueeze(-1)

		# Inside forward(), right before BipartiteGraphReadOutOperator
		y_f = y.float()
		mask_out = (y_f * torch.sigmoid((y_f - 0.05) / 0.025)).to(y.dtype)
		if mask_out.dim() == 1:
			mask_out = mask_out.unsqueeze(-1)

		readout_graph = A_Lg_in_src if A_Lg_in_src is not None else A_src_in_sta
		s, mask_out_1 = self.BipartiteGraphReadOutOperator(
			y_latent,
			readout_graph,
			mask_out,
			embed_context,
			support,
			num_target_nodes=n_line_nodes,
			diff_sp=pos_rel_sp,
			norm_pos=pos_norm_sp,
		)

		latent_ref = x_latent if self.use_src_pred else x_latent.detach()
		A_in_src_slice = A_in_src_long[0] if isinstance(A_in_src_long, (tuple, list)) else A_in_src_long

		s = self.DataAggregationAssociation(
			s=s,
			x_latent=latent_ref,
			mask_out_1=mask_out_1,
			mask=Mask,
			A_in_sta=A_in_sta_long,
			A_in_src=A_in_src_slice,
			embed_context=embed_context,
			g_embed=g_embed,
			relative_feat=rel_pos_feat,
			support=support,
			source_idx=A_src_in_sta[1].long(),
			geom_args=geom_args,
		)

		if save_state and save_association_state:
			self.set_internal_state_queries(
				s=s,
				x_spatial=x_spatial,
				x_temp_cuda_cart=x_temp_cuda_cart,
				x_temp_cuda_t=x_temp_cuda_t,
				locs_use_cart=locs_use_cart,
				tlatent=tlatent,
				support=support,
				A_src_in_sta=A_src_in_sta,
				x_temp_warped=x_temp_warped,
				locs_use_warped=locs_use_warped,
				tlatent_valid=tlatent_valid,
			)
			if not run_association:
				return [], self.activate(x)

		arv_embed, mask_arv = self.ArrivalEmbedding(
			s,
			x_temp_cuda_cart,
			x_temp_cuda_t,
			x_query_src_cart,
			tq_sample,
			A_src_in_sta,
			tpick,
			ipick,
			phase_label,
			locs_use_cart,
			tlatent,
			embed_context,
			x_temp_warped=x_temp_warped,
			x_query_src_warped=x_query_src_warped,
			locs_use_warped=locs_use_warped,
			trv_out=trv_out_q,
			tlatent_valid=tlatent_valid
		)
		sig_p, sig_s = self.ArrivalEmbedding._sig_t(embed_context)

		arrivals_out = self.Arrivals(
			tq_sample,
			trv_out_q,
			locs_use_cart,
			arv_embed,
			mask_arv,
			tpick,
			ipick,
			phase_label,
			sig_p=sig_p,
			sig_s=sig_s,
			return_null=return_null,
		)

		if self.use_src_pred:
			if return_null:
				arv, null, src = arrivals_out
			else:
				arv, src = arrivals_out
				null = None
		else:
			if return_null:
				arv, null = arrivals_out
			else:
				arv = arrivals_out
				null = None
			src = None

		arv_p = self.activate(arv[:, :, 0].unsqueeze(-1))
		arv_s = self.activate(arv[:, :, 1].unsqueeze(-1))

		if return_null:
			null_p = self.activate(null[:, :, 0].unsqueeze(-1))
			null_s = self.activate(null[:, :, 1].unsqueeze(-1))
			if self.use_src_pred:
				return self.activate(y), self.activate(x), arv_p, arv_s, null_p, null_s, self.activate(src)
			return self.activate(y), self.activate(x), arv_p, arv_s, null_p, null_s

		if self.use_src_pred:
			return self.activate(y), self.activate(x), arv_p, arv_s, self.activate(src)
		return self.activate(y), self.activate(x), arv_p, arv_s

	# -----------------------------------------------------------------
	# Backward-Compatible Wrappers for Existing Call Sites
	# -----------------------------------------------------------------
	def forward_fixed(
		self,
		Slice,
		Mask,
		tpick,
		ipick,
		phase_label,
		locs_use_cart,
		x_temp_cuda_cart,
		x_temp_cuda_t,
		x_query_cart,
		x_query_src_cart,
		t_query,
		tq_sample,
		trv_out_q,
		return_null=False,
	):
		return self.forward(
			Slice=Slice,
			Mask=Mask,
			tpick=tpick,
			ipick=ipick,
			phase_label=phase_label,
			locs_use_cart=locs_use_cart,
			x_temp_cuda_cart=x_temp_cuda_cart,
			x_temp_cuda_t=x_temp_cuda_t,
			x_query_cart=x_query_cart,
			x_query_src_cart=x_query_src_cart,
			t_query=t_query,
			tq_sample=tq_sample,
			trv_out_q=trv_out_q,
			return_null=return_null,
			use_cached_graph=True,
			run_association=True,
		)

	def forward_fixed_source(
		self,
		Slice,
		Mask,
		tpick,
		ipick,
		phase_label,
		locs_use_cart,
		x_temp_cuda_cart,
		x_temp_cuda_t,
		x_query_cart,
		t_query,
		n_reshape=1,
		save_state=False,
	):
		return self.forward(
			Slice=Slice,
			Mask=Mask,
			tpick=tpick,
			ipick=ipick,
			phase_label=phase_label,
			locs_use_cart=locs_use_cart,
			x_temp_cuda_cart=x_temp_cuda_cart,
			x_temp_cuda_t=x_temp_cuda_t,
			x_query_cart=x_query_cart,
			t_query=t_query,
			save_state=save_state,
			use_cached_graph=True,
			run_association=False,
			n_reshape=n_reshape,
		)


	def forward_subgraph(
		self,
		sub,
		locs_all_cart,
		X_3d_cart,
		tpick,
		ipick,
		phase_label,
		x_query_cart,
		x_query_src_cart,
		t_query,
		tq_sample,
		trv_out_q,
		tlatent=None,
		tlatent_valid=None,
		return_null=True,
		save_state=False,
		run_association=True,
		use_cached_graph=False,
		save_association_state=False,
		n_reshape=1,
		remap_ipick: bool = False
	):
		locs_use_cart = locs_all_cart[sub["active_sta"].long()]
		x_temp_cuda_cart = X_3d_cart[sub["active_node_3d"].long()]
		x_temp_cuda_t = sub["active_time_rel"]

		if tlatent is None:
		   tlatent = sub.get("tlatent")
		   if tlatent_valid is None:
			   tlatent_valid = sub.get("tlatent_valid")

		# if remap_ipick and sub.get("sta_to_active") is not None:
		#     ipick = sub["sta_to_active"][ipick.long()]

		if remap_ipick and sub.get("sta_to_active") is not None:
			ipick_raw = ipick.long()
			if ipick_raw.numel() > 0 and (ipick_raw < 0).any():
				raise ValueError("ipick contains negative indices before remapping")
			ipick = sub["sta_to_active"][ipick_raw]
			if ipick.numel() > 0 and (ipick < 0).any():
				raise ValueError("ipick contains picks on stations absent from active_sta; filter upstream")

		A_in_src = (
			(sub["A_prod_src_src"], sub["A_prod_src_src_exp"])
			if (self.use_expanded and sub.get("A_prod_src_src_exp") is not None)
			else sub["A_prod_src_src"]
		)
		A_src = (
			(sub["A_src_src"], sub["A_src_src_exp"])
			if (self.use_expanded and sub.get("A_src_src_exp") is not None)
			else sub["A_src_src"]
		)


		return self.forward(
			Slice=sub["sta_to_src_val"],
			Mask=sub["sta_to_src_mask"],
			A_in_sta=sub["A_prod_sta_sta"],
			A_in_src=A_in_src,
			A_sta_sta=sub["A_sta_sta"],
			A_src_src=sub["A_src_src"],
			A_prod_src_src_edge_id=sub["A_prod_src_src_edge_id"],
			A_src_in_sta=sub["A_src_in_sta"],
			A_src=A_src,
			tlatent=tlatent,
			tlatent_valid=tlatent_valid,
			tpick=tpick,
			ipick=ipick,
			phase_label=phase_label,
			locs_use_cart=locs_use_cart,
			x_temp_cuda_cart=x_temp_cuda_cart,
			x_temp_cuda_t=x_temp_cuda_t,
			x_query_cart=x_query_cart,
			x_query_src_cart=x_query_src_cart,
			t_query=t_query,
			tq_sample=tq_sample,
			trv_out_q=trv_out_q,
			return_null=return_null,
			save_state=save_state,
			use_cached_graph=use_cached_graph,
			run_association=run_association,
			save_association_state = save_association_state,
			n_reshape=n_reshape,
		)

	# Note on ipick: Make sure any ipick passed into forward_subgraph is already remapped to active subgraph station indices 
	# (0 .. len(active_sta)-1)—or if ipick still indexes locs_all_cart and sub provides a station lookup 
	# (e.g. sub["sta_to_active"]), remap via ipick = sub["sta_to_active"][ipick.long()] before passing to forward


	def set_scale_coefficients(
		self,
		scale_rel,
		scale_time,
		kernel_sig_t,
		src_x_kernel,
		src_t_kernel,
		time_shift_range,
		src_z_kernel,
		depth_boost,
		rbest,
		mn,
		use_spherical,
		use_global,
		domain_radius_m,
		sta_to_src_ratio,
		sta_dist_q10_m,
		sta_dist_q50_m,
		sta_dist_q90_m,
		use_phase_types,
	):
		"""All spatial parameters in meters (m) and scale_time in m/s."""
		self.scale_rel = float(scale_rel)
		self.scale_time = float(scale_time)
		kernel_sig_t = float(kernel_sig_t)
		self.src_x_kernel = float(src_x_kernel)
		self.src_z_kernel = float(src_z_kernel)
		self.src_t_kernel = float(src_t_kernel)
		self.time_shift_range = float(time_shift_range)
		self.depth_boost = float(depth_boost)
		self.use_spherical = bool(use_spherical)
		use_global = bool(use_global)
		domain_radius_m = float(domain_radius_m)
		sta_to_src_ratio = float(sta_to_src_ratio)
		sta_dist_q10_m = float(sta_dist_q10_m)
		sta_dist_q50_m = float(sta_dist_q50_m)
		sta_dist_q90_m = float(sta_dist_q90_m)
		use_phase_types = bool(use_phase_types)

		positives = {
			"scale_rel": self.scale_rel,
			"scale_time": self.scale_time,
			"kernel_sig_t": kernel_sig_t,
			"src_x_kernel": self.src_x_kernel,
			"src_z_kernel": self.src_z_kernel,
			"src_t_kernel": self.src_t_kernel,
			"time_shift_range": self.time_shift_range,
			"depth_boost": self.depth_boost,
			"domain_radius_m": domain_radius_m,
			"sta_dist_q10_m": sta_dist_q10_m,
			"sta_dist_q50_m": sta_dist_q50_m,
			"sta_dist_q90_m": sta_dist_q90_m,
		}
		for name, val in positives.items():
			if not np.isfinite(val) or val <= 0.0:
				raise ValueError(f"{name} must be finite and > 0, got {val}")
		if not np.isfinite(sta_to_src_ratio):
			raise ValueError(f"sta_to_src_ratio must be finite, got {sta_to_src_ratio}")


		rbest_t = torch.as_tensor(rbest, dtype=torch.float32, device=self.device)
		mn_t = torch.as_tensor(mn, dtype=torch.float32, device=self.device)
		if rbest_t.shape != (3, 3):
			raise ValueError(f"rbest must have shape (3, 3), got {tuple(rbest_t.shape)}")
		if mn_t.numel() != 3:
			raise ValueError(f"mn must have 3 elements, got shape {tuple(mn_t.shape)}")

		self._cached_prod_geom = None
		self.use_phase_types = use_phase_types
		self.ArrivalEmbedding.use_phase_types = use_phase_types
		self.Arrivals.use_phase_types = use_phase_types

		self.rbest.copy_(rbest_t)
		self.mn.copy_(mn_t.reshape(1, 3))

		# Trigger high-precision k-NN for global domains or wide regional domains
		# (> 1.5e6 m / ~13.5 deg radius, or > 50 normalized grid units)
		span_ratio = domain_radius_m / self.scale_rel
		large_span = (domain_radius_m > 1.5e6) or (span_ratio > 50.0)
		self.high_precision_knn = bool(use_global or large_span)

		# for agg in (self.SpatialAggregation1, self.SpatialAggregation2, self.SpatialAggregation3):
		#     agg.scale_rel = self.scale_rel

		aggs = [self.SpatialAggregation1, self.SpatialAggregation2, self.SpatialAggregation3]
		if getattr(self, "use_expanded", False) and hasattr(self, "SpatialAggregation2_expanded"):
			aggs.append(self.SpatialAggregation2_expanded)
		for agg in aggs:
			agg.scale_rel = self.scale_rel

		self.SpaceTimeAttention.set_coefficients(
			scale_rel=self.scale_rel,
			scale_time=self.scale_time,
			depth_boost=1.0,
			high_precision_knn=self.high_precision_knn,
		)

		self.ArrivalEmbedding.scale_rel = self.scale_rel
		self.ArrivalEmbedding.scale_time = self.scale_time
		self.ArrivalEmbedding.kernel_sig_t = kernel_sig_t
		self.ArrivalEmbedding.high_precision_knn = self.high_precision_knn
		self.Arrivals.kernel_sig_t = kernel_sig_t

		# np.log(max(sta_dist_q50_m / self.scale_rel, 1e-3)) / 2.0,          # median edge in grid units
		# np.log(max(sta_dist_q50_m / max(sta_dist_q10_m, 1.0), 1.0)) / 2.0, # left tail: dense sub-array / doublets (>= 0)
		# np.log(max(sta_dist_q90_m / max(sta_dist_q50_m, 1.0), 1.0)) / 2.0, # right tail: sparse outer halo (>= 0)

		self.embedding_vector = torch.tensor(
			[
				np.log(self.scale_rel / 1e4) / 2.0,                                # centered spatial scale
				np.log(self.scale_time / 5e3) / 1.0,                               # centered characteristic velocity
				np.log(kernel_sig_t / 4.0),                                        # centered pick kernel width
				np.log(self.src_x_kernel / self.scale_rel),                        # relative x-kernel
				np.log(self.src_z_kernel / self.src_x_kernel),                     # vertical anisotropy (-log depth_boost)
				np.log(self.src_t_kernel / 2.0),                                   # centered time kernel
				np.log(self.time_shift_range / 300.0) / 2.0,                       # centered window duration
				np.log(max(span_ratio, 1.0)) / 3.0,                                # aperture size in grid units
				sta_to_src_ratio,                                                  # log(sta_span / src_span)
				float(use_global),                                                 # regional vs full-Earth
				float(use_phase_types),                                            # P/S phase flag
				np.log(max(sta_dist_q50_m / self.scale_rel, 1e-3)) / 2.0,          # median sta edge in grid units
				np.log(max(sta_dist_q50_m / max(sta_dist_q10_m, 1.0), 1.0)) / 2.0, # left tail: dense clusters (>= 0)
				np.log(max(sta_dist_q90_m / max(sta_dist_q50_m, 1.0), 1.0)) / 2.0, # right tail: sparse halo (>= 0)
			],
			device=self.device,
		).reshape(1, -1).float()


	def set_adjacencies(
		self,
		A_in_sta,
		A_in_src,
		A_sta_sta,
		A_src_src,
		A_prod_src_src_edge_id,
		A_src_in_edges,
		A_Lg_in_src,
		A_src_in_sta,
		A_src,
		A_edges_p,
		A_edges_s,
		dt_partition,
		tlatent,
		pos_loc,
		pos_src,
		tlatent_valid=None
	):
		self.A_in_sta = A_in_sta
		self.A_in_src = A_in_src
		self.A_sta_sta = A_sta_sta
		self.A_src_src = A_src_src
		self.A_prod_src_src_edge_id = A_prod_src_src_edge_id
		self.A_src_in_edges = A_src_in_edges
		self.A_Lg_in_src = A_Lg_in_src
		self.A_src_in_sta = A_src_in_sta

		if self.use_expanded and isinstance(A_src, (tuple, list)):
			self.A_src = A_src[0]
			self.Ac = A_src[1]
		else:
			self.A_src = A_src
			self.Ac = None

		self.A_edges_p = A_edges_p
		self.A_edges_s = A_edges_s
		self.dt_partition = dt_partition
		self.tlatent = tlatent
		self.tlatent_valid = tlatent_valid
		self._cached_prod_geom = None

	def set_internal_state(self, x_spatial, x_temp_cuda_cart, x_temp_cuda_t, support, x_temp_warped=None):
		self.x_spatial = x_spatial
		self.x_temp_cuda_cart = x_temp_cuda_cart
		self.x_temp_warped = x_temp_warped if x_temp_warped is not None else self._warp_cart(x_temp_cuda_cart)
		self.x_temp_cuda_t = x_temp_cuda_t
		self.support = support

	def set_internal_state_queries(
		self, s, x_spatial, x_temp_cuda_cart, x_temp_cuda_t, locs_use_cart, tlatent, support,
		A_src_in_sta=None, x_temp_warped=None, locs_use_warped=None, tlatent_valid=None,
	):
		self.s = s
		self.x_spatial = x_spatial
		self.x_temp_cuda_cart = x_temp_cuda_cart
		self.x_temp_warped = x_temp_warped if x_temp_warped is not None else self._warp_cart(x_temp_cuda_cart)
		self.x_temp_cuda_t = x_temp_cuda_t
		self.locs_use_cart = locs_use_cart
		self.locs_use_warped = locs_use_warped if locs_use_warped is not None else self._warp_cart(locs_use_cart)
		self.tlatent = tlatent
		self.tlatent_valid = tlatent_valid
		self.support = support
		if A_src_in_sta is not None:
			self.A_src_in_sta = A_src_in_sta

	def _warp_cart(self, cart):
		return warp_cart_ellipsoidal_torch(
			cart,
			rbest=self.rbest,
			mn=self.mn,
			depth_boost=self.depth_boost,
			use_spherical=self.use_spherical,
		)

	def forward_queries(self, x_query_cart, t_query, train=False):
		embed_context = self.embed_vector(self.embedding_vector)
		x_query_warped = self._warp_cart(x_query_cart)
		return self.activate(
			self.proj_soln2(
				self.SpaceTimeAttention(
					self.x_spatial, x_query_warped, self.x_temp_warped, t_query, self.x_temp_cuda_t, embed_context, self.support
				)
			)
		)

	def forward_src_queries(self, x_query_src_cart, tq_sample, tpick, ipick, phase_label, trv_out_q): # return_null=False
		embed_context = self.embed_vector(self.embedding_vector)
		x_query_src_warped = self._warp_cart(x_query_src_cart)
		locs_use_warped = getattr(self, "locs_use_warped", None)
		if locs_use_warped is None:
			locs_use_warped = self._warp_cart(self.locs_use_cart)

		arv_embed, mask_arv = self.ArrivalEmbedding(
			self.s,
			self.x_temp_cuda_cart,
			self.x_temp_cuda_t,
			x_query_src_cart,
			tq_sample,
			self.A_src_in_sta,
			tpick,
			ipick,
			phase_label,
			self.locs_use_cart,
			self.tlatent,
			embed_context,
			x_temp_warped=self.x_temp_warped,
			x_query_src_warped=x_query_src_warped,
			locs_use_warped=locs_use_warped,
			trv_out=trv_out_q,
			tlatent_valid=getattr(self, "tlatent_valid", None)
		)
		sig_p, sig_s = self.ArrivalEmbedding._sig_t(embed_context)

		arrivals_out = self.Arrivals(
			tq_sample, trv_out_q, self.locs_use_cart, arv_embed, mask_arv, tpick, ipick, phase_label,
			sig_p=sig_p, sig_s=sig_s, return_null = False
		)
		if self.use_src_pred:
			arv, src = arrivals_out
			return (
				self.activate(arv[:, :, 0].unsqueeze(-1)),
				self.activate(arv[:, :, 1].unsqueeze(-1)),
				self.activate(src),
			)

		arv = arrivals_out
		return (
			self.activate(arv[:, :, 0].unsqueeze(-1)),
			self.activate(arv[:, :, 1].unsqueeze(-1)),
		)



###############################
######## Travel Times #########
###############################



class DifferentiableTauPModel(nn.Module):
	"""
	GPU-accelerated, differentiable 1D TauP (with non-singular factored chord slowness)
	+ exact DG76/KG96 Ellipticity + Ray-Parameter Elevation + Optional Station Static model.

	Call signatures:
	  1) All-pairs mode (pairwise=False, default):
		 forward(sta_lla: (N_sta, 3), src_lla: (N_src, 3), sta_idx: (N_sta,) = None)
		 -> times: (N_src, N_sta, num_phases) [or (times, valid) if return_valid_mask=True]

	  2) Pairwise mode (pairwise=True):
		 forward(sta_lla: (N, 3), src_lla: (N, 3), sta_idx: (N,) = None, pairwise=True)
		 -> times: (N, num_phases) [or (times, valid) if return_valid_mask=True]
	"""

	def __init__(
		self,
		cache_npz_path: str,
		phases=("P", "S"),
		num_stations: int = 0,
		return_valid_mask: bool = False,
		use_catmull_rom: bool = True,
	):
		super().__init__()
		self.phases = list(phases)
		self.num_stations = int(num_stations)
		self.return_valid_mask = bool(return_valid_mask)
		self.use_catmull_rom = bool(use_catmull_rom)

		with np.load(cache_npz_path, allow_pickle=False) as z:
			self.register_buffer("dist_grid", torch.tensor(z["dist_grid"], dtype=torch.float32))
			self.register_buffer("depth_grid", torch.tensor(z["depth_grid"], dtype=torch.float32))
			self.vp0 = float(z["vp0"].item())
			self.vs0 = float(z["vs0"].item())
			self.use_factored = bool(z["factored_slowness"].item()) if "factored_slowness" in z else False

			primary_field = "s" if self.use_factored else "t"
			primary_map = {ph: z[f"{primary_field}_{ph}"].astype(np.float32) for ph in self.phases}
			valid_map = {ph: np.isfinite(primary_map[ph]).astype(np.float32) for ph in self.phases}

			channels = []
			for field in (primary_field, "p", "tau0", "tau1", "tau2", "valid"):
				for ph in self.phases:
					if field == "valid":
						arr = valid_map[ph]
					else:
						raw = primary_map[ph] if field == primary_field else z[f"{field}_{ph}"].astype(np.float32)
						arr = np.where(np.isfinite(raw), raw, 0.0)
					channels.append(torch.from_numpy(arr.T))

		# Precompute per-cell mask: True iff the clamped 4x4 Catmull-Rom stencil has no invalid holes
		Ny, Nx = valid_map[self.phases[0]].shape[::-1]  # (nd, nz) -> (nz, nd)
		cr_safe_list = []
		for ph in self.phases:
			valid_yx = valid_map[ph].T > 0.5  # (Ny, Nx)
			v_pad = np.pad(valid_yx, 1, mode="edge")
			ok = np.ones((Ny - 1, Nx - 1), dtype=bool)
			for dy in range(4):
				for dx in range(4):
					ok &= v_pad[dy : dy + Ny - 1, dx : dx + Nx - 1]
			cr_safe_list.append(ok)

		self.register_buffer("grid_tensor", torch.stack(channels, dim=0).unsqueeze(0))
		self.register_buffer("cr_safe_mask", torch.from_numpy(np.stack(cr_safe_list, axis=0)))

		if self.num_stations > 0:
			self.station_static = nn.Parameter(
				torch.zeros((self.num_stations, len(self.phases)), dtype=torch.float32)
			)
			self.register_buffer("_unknown_static", torch.zeros((1, len(self.phases)), dtype=torch.float32))
		else:
			self.station_static = None

	@staticmethod
	def lla_to_ecef(lla: torch.Tensor) -> torch.Tensor:
		lat = torch.deg2rad(lla[..., 0])
		lon = torch.deg2rad(lla[..., 1])
		alt = lla[..., 2]
		sin_lat, cos_lat = torch.sin(lat), torch.cos(lat)
		N = WGS84_A / torch.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
		x = (N + alt) * cos_lat * torch.cos(lon)
		y = (N + alt) * cos_lat * torch.sin(lon)
		z = ((1.0 - WGS84_E2) * N + alt) * sin_lat
		return torch.stack([x, y, z], dim=-1)

	@staticmethod
	def geocentric_dist_and_az(src_ecef: torch.Tensor, sta_ecef: torch.Tensor):
		u_s = F.normalize(src_ecef, dim=-1)
		u_r = F.normalize(sta_ecef, dim=-1)
		cos_d = (u_s * u_r).sum(dim=-1)
		cross = torch.cross(u_s, u_r, dim=-1)
		cross_norm = torch.sqrt((cross * cross).sum(dim=-1) + 1e-24)
		deg = torch.rad2deg(torch.atan2(cross_norm, cos_d))

		z_axis = torch.tensor([0.0, 0.0, 1.0], device=src_ecef.device, dtype=src_ecef.dtype)
		east_raw = torch.cross(z_axis.expand_as(u_s), u_s, dim=-1)
		east_norm = torch.sqrt((east_raw * east_raw).sum(dim=-1, keepdim=True) + 1e-24)
		east = east_raw / east_norm
		north = torch.cross(u_s, east, dim=-1)
		# Safe atan2 at poles where both projections vanish (c1=c2=0 kills forward anyway)
		e_proj = (u_r * east).sum(dim=-1)
		n_proj = (u_r * north).sum(dim=-1)
		az = torch.atan2(e_proj, torch.where(e_proj.abs() + n_proj.abs() < 1e-12, torch.ones_like(n_proj), n_proj))
		return deg, az

	def forward(
		self,
		sta_lla: torch.Tensor,
		src_lla: torch.Tensor,
		sta_idx: torch.Tensor = None,
		pairwise: bool = False,
		use_catmull_rom: bool = None,
		extend_beyond_max_deg: bool = False,
	):
		P = len(self.phases)
		in_dtype = src_lla.dtype
		grid_dtype = self.grid_tensor.dtype
		use_cr = self.use_catmull_rom if use_catmull_rom is None else bool(use_catmull_rom)

		sta_ecef = self.lla_to_ecef(sta_lla)
		src_ecef = self.lla_to_ecef(src_lla)

		if pairwise:
			if sta_lla.shape[0] != src_lla.shape[0]:
				raise ValueError(
					f"pairwise=True requires matching batch sizes, got sta={sta_lla.shape[0]} and src={src_lla.shape[0]}"
				)
			N = sta_lla.shape[0]
			deg, az = self.geocentric_dist_and_az(src_ecef, sta_ecef)
			z_km = (-src_lla[:, 2] / 1000.0).clamp_min(0.0)
			h_sta_km = (sta_lla[:, 2] / 1000.0).unsqueeze(-1)
			h_src_km = (src_lla[:, 2] / 1000.0).unsqueeze(-1)
			lead_shape = (N,)
			flat_len = N
		else:
			N_sta = sta_lla.shape[0]
			N_src = src_lla.shape[0]
			deg, az = self.geocentric_dist_and_az(
				src_ecef.unsqueeze(1), sta_ecef.unsqueeze(0)
			)
			z_km = (-src_lla[:, 2] / 1000.0).clamp_min(0.0).unsqueeze(1).expand(N_src, N_sta)
			h_sta_km = (sta_lla[:, 2] / 1000.0).view(1, N_sta, 1)
			h_src_km = (src_lla[:, 2] / 1000.0).view(N_src, 1, 1)
			lead_shape = (N_src, N_sta)
			flat_len = N_src * N_sta

		if flat_len == 0:
			empty_t = src_lla.new_empty((*lead_shape, P))
			empty_v = torch.zeros((*lead_shape, P), device=src_lla.device, dtype=torch.bool)
			return (empty_t, empty_v) if self.return_valid_mask else empty_t

		min_deg_t = self.dist_grid[0].to(in_dtype)
		max_deg_t = self.dist_grid[-1].to(in_dtype)
		in_z = (z_km >= self.depth_grid[0].to(in_dtype)) & (z_km <= self.depth_grid[-1].to(in_dtype))
		if extend_beyond_max_deg:
			deg_lookup = torch.minimum(deg, max_deg_t)
			in_bounds = ((deg >= min_deg_t) & in_z).unsqueeze(-1)
		else:
			deg_lookup = deg
			in_bounds = ((deg >= min_deg_t) & (deg <= max_deg_t) & in_z).unsqueeze(-1)

		deg_lookup_f = deg_lookup.reshape(-1).to(grid_dtype)
		z_flat_f = z_km.reshape(-1).to(grid_dtype)

		gx = _coord_to_norm_idx(deg_lookup_f, self.dist_grid)
		gy = _coord_to_norm_idx(z_flat_f, self.depth_grid)
		sample_grid = torch.stack([gx, gy], dim=-1).view(1, 1, flat_len, 2)

		if use_cr:
			sampled_cr = _sample_grid_catmull_rom(
				self.grid_tensor[:, : 5 * P],
				deg_lookup_f,
				self.dist_grid,
				z_flat_f,
				self.depth_grid,
			).view(*lead_shape, 5, P)

			valid_raw = (
				F.grid_sample(
					self.grid_tensor[:, 5 * P :],
					sample_grid,
					mode="bilinear",
					padding_mode="zeros",
					align_corners=True,
				)
				.squeeze(0)
				.squeeze(1)
				.T.view(*lead_shape, P)
			)
			valid = (valid_raw > (1 - 1e-5)) & in_bounds

			# Fall back to bilinear on cells whose 4x4 Catmull-Rom stencil touches a shadow-zone hole
			ix_cell = (torch.bucketize(deg_lookup_f.contiguous(), self.dist_grid) - 1).clamp(0, self.dist_grid.shape[0] - 2)
			iy_cell = (torch.bucketize(z_flat_f.contiguous(), self.depth_grid) - 1).clamp(0, self.depth_grid.shape[0] - 2)
			cr_ok = self.cr_safe_mask[:, iy_cell, ix_cell].T.view(*lead_shape, P)

			if (valid & ~cr_ok).any():
				sampled_bl = (
					F.grid_sample(
						self.grid_tensor[:, : 5 * P],
						sample_grid,
						mode="bilinear",
						padding_mode="zeros",
						align_corners=True,
					)
					.squeeze(0)
					.squeeze(1)
					.T.view(*lead_shape, 5, P)
				)
				sampled_phys = torch.where(cr_ok.unsqueeze(-2), sampled_cr, sampled_bl)
			else:
				sampled_phys = sampled_cr
			sampled_phys = sampled_phys.reshape(*lead_shape, 5 * P).to(in_dtype)
		else:
			sampled = (
				F.grid_sample(
					self.grid_tensor,
					sample_grid,
					mode="bilinear",
					padding_mode="zeros",
					align_corners=True,
				)
				.squeeze(0)
				.squeeze(1)
				.T.view(*lead_shape, 6 * P)
			)
			sampled_phys = sampled[..., : 5 * P].to(in_dtype)
			valid_raw = sampled[..., 5 * P :]
			valid = (valid_raw > (1 - 1e-5)) & in_bounds

		val_primary, p_ray, tau0, tau1, tau2 = torch.split(sampled_phys, P, dim=-1)

		if self.use_factored:
			chord_km = _spherical_chord_km_torch(deg_lookup, z_km).unsqueeze(-1)
			t_sph = val_primary * chord_km
		else:
			t_sph = val_primary

		if extend_beyond_max_deg:
			slope_deg = p_ray.clamp_min(0.0) * (torch.pi / 180.0)
			excess_deg = torch.relu(deg - max_deg_t).unsqueeze(-1)
			t_sph = t_sph + slope_deg * excess_deg

		lat_rad = torch.deg2rad(src_lla[:, 0])
		geocentric_lat = torch.atan2((1.0 - WGS84_E2) * torch.sin(lat_rad), torch.cos(lat_rad))
		colat_1d = 0.5 * torch.pi - geocentric_lat
		colat = colat_1d if pairwise else colat_1d.unsqueeze(1).expand(N_src, N_sta)

		c0 = 0.25 * (1.0 + 3.0 * torch.cos(2.0 * colat))
		c1 = 0.8660254037844386 * torch.sin(2.0 * colat) * torch.cos(az)
		c2 = 0.8660254037844386 * (torch.sin(colat) ** 2) * torch.cos(2.0 * az)

		dt_ellip = c0.unsqueeze(-1) * tau0 + c1.unsqueeze(-1) * tau1 + c2.unsqueeze(-1) * tau2
		dt_ellip = torch.clamp(dt_ellip, -3.5, 3.5)

		# Strips rock above OBS (h_sta_km < 0) or adds rock above sea level (h_sta_km > 0)
		# Add both the station column and any source column above sea level (z = 0)
		dh_eff = h_sta_km + torch.clamp(h_src_km, min=0.0)

		v0 = torch.tensor(
			[max(self.vs0, 1.5) if ph[-1] in ("S", "s") else max(self.vp0, 2.5) for ph in self.phases],
			device=src_lla.device,
			dtype=in_dtype,
		).view(*([1] * len(lead_shape)), P)

		horiz_slowness = p_ray / R_EARTH_KM
		vert_slowness = torch.sqrt((1.0 / (v0 * v0) - horiz_slowness * horiz_slowness).clamp_min(1e-8))
		dt_elev = dh_eff * vert_slowness

		t_diving = (t_sph + dt_ellip + dt_elev).clamp_min(0.0)

		# Direct ray inside topography (avoids sea-level bounce at near-zero offsets).
		# Uses exact positive-up spherical chord to avoid ECEF cancellation and (N_src, N_sta, 3) allocs.
		r_sta = R_EARTH_KM + h_sta_km
		r_src = R_EARTH_KM + h_src_km
		sin_h = torch.sin(0.5 * torch.deg2rad(deg)).unsqueeze(-1)
		d_sq = (h_sta_km - h_src_km) ** 2 + 4.0 * r_sta * r_src * (sin_h * sin_h)
		d_3d_km = torch.sqrt(d_sq.clamp_min(0.0) + 1e-12)
		t_direct = d_3d_km / v0

		above_mask = (h_src_km > 0.0) & (h_sta_km >= 0.0)
		t_pre = torch.where(above_mask, torch.minimum(t_diving, t_direct), t_diving)

		if self.station_static is not None and sta_idx is not None:
			table = torch.cat([self.station_static, self._unknown_static], dim=0)
			safe_idx = torch.where((sta_idx >= 0) & (sta_idx < self.num_stations), sta_idx, self.num_stations)
			dt_sta = table[safe_idx].to(in_dtype)
			if not pairwise:
				dt_sta = dt_sta.unsqueeze(0)
		else:
			dt_sta = 0.0

		t_total = (t_pre + dt_sta).clamp_min(0.0)
		times = torch.where(
			valid,
			t_total,
			torch.tensor(float("nan"), device=src_lla.device, dtype=in_dtype),
		)

		if self.return_valid_mask:
			return times, valid
		return times


class TauPAllPairsAdapter(nn.Module):
	"""Wraps DifferentiableTauPModel as `trv(locs, srcs) -> (N_src, N_sta, 2)`."""

	def __init__(self, base_model: DifferentiableTauPModel, nan_fill=None):
		super().__init__()
		self.base_model = base_model
		self.nan_fill = nan_fill

	def forward(self, locs: torch.Tensor, srcs: torch.Tensor, sta_idx=None) -> torch.Tensor:
		out = self.base_model(locs, srcs, sta_idx=sta_idx, pairwise=False)
		tt = out[0] if isinstance(out, tuple) else out
		if self.nan_fill is not None:
			tt = torch.where(torch.isfinite(tt), tt, torch.full_like(tt, float(self.nan_fill)))
		return tt


class TauPPairwiseAdapter(nn.Module):
	"""
	Wraps DifferentiableTauPModel as `trv_pairwise(locs, srcs) -> (N, 2)`:
	  - Uses fast bilinear lookup during gradient-free DE (`no_grad`) and C1 Catmull-Rom during L-BFGS polish.
	  - Uses continuous physical linear continuation beyond max_deg ONLY when max_deg >= 80 deg (global model),
		keeping t_sph, dt_ellip, dt_elev, and dt_sta continuous across max_deg.
	"""

	def __init__(self, base_model: DifferentiableTauPModel, nan_fill=None, extend_beyond_max_deg: bool = True):
		super().__init__()
		self.base_model = base_model
		self.nan_fill = nan_fill
		self.max_deg = float(base_model.dist_grid[-1].item())
		self.extend_beyond_max_deg = bool(extend_beyond_max_deg and self.max_deg >= 80.0)

	def forward(self, locs: torch.Tensor, srcs: torch.Tensor, sta_idx=None) -> torch.Tensor:
		out = self.base_model(
			locs,
			srcs,
			sta_idx=sta_idx,
			pairwise=True,
			use_catmull_rom=self.base_model.use_catmull_rom and torch.is_grad_enabled(),
			extend_beyond_max_deg=self.extend_beyond_max_deg,
		)
		tt = out[0] if isinstance(out, tuple) else out
		if self.nan_fill is not None:
			tt = torch.where(torch.isfinite(tt), tt, torch.full_like(tt, float(self.nan_fill)))
		return tt


class LatLonSurfaceGrid(nn.Module):
	"""
	Smooth, differentiable 2D surface lookup (upper topo ceiling OR lower depth floor).
	Values are in meters (negative downward, positive upward).
	Supports both global (wrapped +/-180 deg) and regional lat/lon slices.
	"""
	def __init__(
		self,
		grid_path: str,
		lat_bounds: Optional[tuple] = None,
		lon_bounds: Optional[tuple] = None,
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
			assert(abs(span - 360.0) < 1e-3)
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


######################################
######## Travel Times (extra) ########
######################################



# class VModel1(nn.Module):

# 	def __init__(self, n_phases = 2, n_hidden = 50, n_embed = 10, device = 'cuda'): # v_mean = np.array([6500.0, 3400.0]), norm_pos = None, inorm_pos = None, inorm_time = None, norm_vel = None, conversion_factor = None, 
# 		super(VModel, self).__init__()

# 		## Relative offset prediction [2]
# 		self.fc1_1 = nn.Linear(3 + n_embed, n_hidden)
# 		self.fc1_2 = nn.Linear(n_hidden, n_hidden)
# 		self.fc1_3 = nn.Linear(n_hidden, n_hidden)
# 		self.fc1_4 = nn.ModuleList()
# 		for j in range(n_phases):
# 			self.fc1_4.append(nn.Linear(n_hidden, 1))
# 			# self.fc1_41 = nn.Linear(n_hidden, 1)
# 			# self.fc1_42 = nn.Linear(n_hidden, 1)
# 		self.activate1_1 = lambda x: torch.sin(x)
# 		self.activate1_2 = lambda x: torch.sin(x)
# 		self.activate1_3 = lambda x: torch.sin(x)
# 		self.activate = nn.Softplus()
# 		self.mask = torch.zeros((1, 3)).to(device) # + n_embed)).to(device)
# 		self.mask[0,2] = 1.0
# 		self.n_phases = n_phases

# 	def fc1_block(self, x):

# 		# x = x*torch.Tensor([0.0, 0.0, 1.0]).reshape(1,-1).to(x.device)
# 		x1 = self.activate1_1(self.fc1_1(x))
# 		x = self.activate1_2(self.fc1_2(x1)) + x1
# 		x1 = self.activate1_3(self.fc1_3(x)) + x
# 		# out = [self.activate(self.fc1_4[j](x1)) for j in range(self.n_phases)]

# 		return [self.activate(self.fc1_4[j](x1)) for j in range(self.n_phases)]

# 	def forward(self, src, embed):

# 		out = self.fc1_block(torch.cat((src, embed), dim = 1))
# 		lout = [out[0]]
# 		for j in range(1, self.n_phases):
# 			lout.append(out[0]*out[j])
# 		# out[:,1] = out[:,0]*out[:,1] ## Vs is a fraction of Vp

# 		return torch.cat(lout, dim = 1)


# class VModel(nn.Module):

# 	def __init__(self, n_phases=2, n_hidden=50, n_embed=10, device='cuda'):
# 		super(VModel, self).__init__()

# 		self.n_phases = n_phases

# 		# Input dim: src_pos_cart (3) + src_lla_norm (3) + src_embed (n_embed)
# 		dim_in = 3 + 3 + n_embed

# 		self.fc1_1 = nn.Linear(dim_in, n_hidden)
# 		self.fc1_2 = nn.Linear(n_hidden, n_hidden)
# 		self.fc1_3 = nn.Linear(n_hidden, n_hidden)

# 		self.fc1_p = nn.Linear(n_hidden, 1)  # Vp head
# 		self.fc1_s = nn.Linear(n_hidden, 1)  # Vs ratio head

# 		self.activate = nn.Softplus()

# 		def fc1_block(self, x):
# 		x1 = torch.sin(self.fc1_1(x))
# 		x = torch.sin(self.fc1_2(x1)) + x1
# 		x1 = torch.sin(self.fc1_3(x)) + x

# 		# Vp prediction (positive slowness/velocity space via Softplus)
# 		vp_out = self.activate(self.fc1_p(x1))

# 		# Vs predicted as a physically bounded fraction of Vp: Vs = Vp * (0.45 + 0.25 * Sigmoid(x))
# 		# Guarantees Vp/Vs ratio remains between 1.43 and 2.22 everywhere in 3D domain
# 		s_ratio_raw = self.fc1_s(x1)
# 		vs_out = vp_out * (0.45 + 0.25 * torch.sigmoid(s_ratio_raw))

# 		return torch.cat([vp_out, vs_out], dim=1)

# 	def forward(self, src_cart, src_lla_norm, embed):
# 		# Concatenate ECEF Cartesian, normalized LLA, and latent embedding
# 		feat = torch.cat([src_cart, src_lla_norm, embed], dim=1)
# 		return self.fc1_block(feat)


# class TravelTimesPN1(nn.Module):

# 		def __init__(self, ftrns1, ftrns2, n_phases = 1, n_srcs = 0, n_hidden = 50, n_embed = 10, v_mean = np.array([6500.0, 3400.0]), norm_pos = None, inorm_pos = None, inorm_time = None, norm_vel = None, conversion_factor = None, corrs = None, locs_corr = None, device = 'cuda'):
# 				super(TravelTimesPN1, self).__init__()

# 				## Relative offset prediction [2]
# 				self.fc1_1 = nn.Linear(4 + n_phases + n_embed, n_hidden)
# 				self.fc1_2 = nn.Linear(n_hidden, n_hidden)
# 				self.fc1_3 = nn.Linear(n_hidden, n_hidden)
# 				# self.fc1_4 = nn.Linear(n_hidden, n_phases)
# 				self.activate1_1 = lambda x: torch.sin(x)
# 				self.activate1_2 = lambda x: torch.sin(x)
# 				self.activate1_3 = lambda x: torch.sin(x)

# 				## Absolute position prediction [3]
# 				self.fc2_1 = nn.Linear(7 + n_phases + n_embed, n_hidden)
# 				self.fc2_2 = nn.Linear(n_hidden, n_hidden)
# 				self.fc2_3 = nn.Linear(n_hidden, n_hidden)
# 				# self.fc2_4 = nn.Linear(n_hidden, n_phases)
# 				self.activate2_1 = lambda x: torch.sin(x)
# 				self.activate2_2 = lambda x: torch.sin(x)
# 				self.activate2_3 = lambda x: torch.sin(x)

# 				self.merge = nn.Sequential(nn.Linear(2*n_hidden, n_hidden), nn.PReLU(), nn.Linear(n_hidden, n_phases))

# 				## Embed source [3]
# 				# self.fc3_1 = nn.Linear(3 + 2 + 1, n_hidden)
# 				self.fc3_1 = nn.Linear(4, n_hidden)
# 				self.fc3_2 = nn.Linear(n_hidden, n_hidden)
# 				self.fc3_3 = nn.Linear(n_hidden, n_hidden)
# 				self.fc3_4 = nn.Linear(n_hidden, n_embed)
# 				self.activate3_1 = lambda x: torch.sin(x)
# 				self.activate3_2 = lambda x: torch.sin(x)
# 				self.activate3_3 = lambda x: torch.sin(x)

# 				## Projection functions
# 				self.ftrns1 = ftrns1
# 				self.ftrns2 = ftrns2
# 				# self.scale = torch.Tensor([scale_val]).to(device) ## Might want to scale inputs before converting to Tensor
# 				# self.tscale = torch.Tensor([trav_val]).to(device)
# 				self.v_mean = torch.Tensor(v_mean).to(device)
# 				self.v_mean_norm = torch.Tensor(norm_vel(v_mean)).to(device)
# 				self.device = device
# 				self.norm_pos = norm_pos
# 				self.inorm_pos = inorm_pos
# 				self.inorm_time = inorm_time
# 				self.norm_vel = norm_vel
# 				self.conversion_factor = conversion_factor
# 				self.vmodel = VModel(n_phases = n_phases, n_embed = n_embed, device = device).to(device)
# 				self.mask = torch.Tensor([0.0, 0.0, 1.0]).reshape(1,-1).to(device)
# 				self.scale_angles = torch.Tensor([180.0, 180.0]).reshape(1,-1).to(device) ## Make these adaptive
# 				self.scale_depths = torch.Tensor([300e3]).reshape(1,-1).to(device)
# 				if locs_corr is not None:
# 						self.tree_corr = cKDTree(ftrns1(torch.Tensor(locs_corr).to(device)).cpu().detach().numpy())
# 						self.corrs = torch.Tensor(corrs).to(device)
# 						self.use_corr = True
# 				else:
# 						self.use_corr = False

# 				if n_srcs > 0:
# 						self.reloc_x = nn.Parameter(torch.zeros((n_srcs, 3))) # .to(device)
# 						self.reloc_t = nn.Parameter(torch.zeros((n_srcs, 1))) # .to(device)

# 				# self.Tp_average

# 		def fc1_block(self, x):

# 				x1 = self.activate1_1(self.fc1_1(x))
# 				x = self.activate1_2(self.fc1_2(x1)) + x1
# 				x1 = self.activate1_3(self.fc1_3(x)) + x

# 				return x1 # self.fc1_4(x1)

# 		def fc2_block(self, x):

# 				x1 = self.activate2_1(self.fc2_1(x))
# 				x = self.activate2_2(self.fc2_2(x1)) + x1
# 				x1 = self.activate2_3(self.fc2_3(x)) + x

# 				return x1 # self.fc2_4(x1)

# 		def fc3_block(self, x):

# 				x1 = self.activate3_1(self.fc3_1(x))
# 				x = self.activate3_2(self.fc3_2(x1)) + x1
# 				x1 = self.activate3_3(self.fc3_3(x)) + x

# 				return self.fc3_4(x1)

# 		def embed_src(self, src):

# 				return self.fc3_block(torch.cat((self.norm_pos(self.ftrns1(src)), self.norm_pos(src[:,2].reshape(-1,1))), dim = 1))

# 		# def embed_src(self, src):

# 		#      return self.fc3_block(torch.cat((self.norm_pos(self.ftrns1(src)), src[:,0:2]/self.scale_angles, src[:,[2]]/self.scale_depths), dim = 1))

# 		def src_proj(self, src):

# 				return self.norm_pos(self.ftrns1(src))

# 		def forward(self, sta, src, method = 'pairs', train = False):

# 				# embed_src = self.fc3_block(self.norm_pos(self.ftrns1(src)))
# 				# embed_src = self.embed_src(src*self.mask)
# 				embed_src = self.embed_src(src)

# 				if method == 'direct':

# 						sta_proj = self.norm_pos(self.ftrns1(sta))
# 						src_proj = self.norm_pos(self.ftrns1(src))

# 						# if train == True:
# 						#       src_proj = Variable(src_proj, requires_grad = True)
							
# 						if train:
# 							src_proj.requires_grad_(True)
					
# 						base_val = self.conversion_factor*torch.norm(sta_proj - src_proj, dim = 1, keepdim = True)/self.v_mean_norm.reshape(1,-1)

# 						pred1 = self.fc1_block( torch.cat((sta_proj - src_proj, self.norm_pos(src[:,2].reshape(-1,1)), base_val, embed_src), dim = 1) )
# 						pred2 = self.fc2_block( torch.cat((sta_proj, src_proj, self.norm_pos(src[:,2]).reshape(-1,1), base_val, embed_src), dim = 1) )
# 						pred = self.merge(torch.cat((pred1, pred2), dim = 1))

# 						if train == True:
# 								return base_val, pred, src_proj, embed_src

# 						else:
# 								if self.use_corr == True:
# 										imatch = self.tree_corr.query(self.ftrns1(sta).cpu().detach().numpy())[1]
# 										return torch.relu(self.inorm_time(base_val + pred) + self.corrs[imatch,:])

# 								else:
# 										return torch.relu(self.inorm_time(base_val + pred))


# 				elif method == 'pairs':

# 						## First, create all pairs of srcs and recievers
# 						src_repeat = self.norm_pos(self.ftrns1(src)).repeat_interleave(len(sta), dim = 0) # /self.scale
# 						sta_repeat = self.norm_pos(self.ftrns1(sta)).repeat(len(src), 1) # /self.scale
# 						src_embed_repeat = embed_src.repeat_interleave(len(sta), dim = 0)

# 						if train == True:
# 								src_repeat = Variable(src_repeat, requires_grad = True)

# 						base_val = self.conversion_factor*(torch.norm(sta_repeat - src_repeat, dim = 1, keepdim = True)/self.v_mean_norm.reshape(1,-1)) # .reshape(len(src), len(sta), -1)

# 						pred1 = self.fc1_block(torch.cat((sta_repeat - src_repeat, self.norm_pos(src[:,2].reshape(-1,1)).repeat_interleave(len(sta), dim = 0), base_val, src_embed_repeat), dim = 1)) # .reshape(len(src), len(sta), -1)
# 						pred2 = self.fc2_block(torch.cat((sta_repeat, src_repeat, self.norm_pos(src[:,2].reshape(-1,1)).repeat_interleave(len(sta), dim = 0), base_val, src_embed_repeat), dim = 1)) # .reshape(len(src), len(sta), -1)
# 						pred = self.merge(torch.cat((pred1, pred2), dim = 1)).reshape(len(src), len(sta), -1)

# 						if train == True:
# 								return base_val.reshape(len(src), len(sta), -1), pred, src_repeat.reshape(len(src), len(sta), -1), src_embed_repeat.reshape(len(src), len(sta), -1)

# 						else:

# 								if self.use_corr == True:
# 										imatch = self.tree_corr.query(self.ftrns1(sta).cpu().detach().numpy())[1]
# 										return torch.relu(self.inorm_time(base_val.reshape(len(src), len(sta), -1) + pred) + self.corrs[imatch,:].unsqueeze(0))

# 								return torch.relu(self.inorm_time(base_val.reshape(len(src), len(sta), -1) + pred))
# 								# return torch.relu(self.inorm_time(base_val.reshape(len(src), len(sta), -1) + pred))



# class TravelTimesPN(nn.Module):

# 	def __init__(self, ftrns1, ftrns2, n_phases = 1, n_srcs = 0, n_hidden = 50, n_embed = 10, v_mean = np.array([6500.0, 3400.0]), norm_pos = None, inorm_pos = None, inorm_time = None, norm_vel = None, conversion_factor = None, corrs = None, locs_corr = None, device = 'cuda'):
# 		super(TravelTimesPN, self).__init__()

# 		## Relative offset prediction [2]
# 		self.fc1_1 = nn.Linear(3 + n_phases + n_embed, n_hidden)
# 		self.fc1_2 = nn.Linear(n_hidden, n_hidden)
# 		self.fc1_3 = nn.Linear(n_hidden, n_hidden)
# 		# self.fc1_4 = nn.Linear(n_hidden, n_phases)
# 		self.activate1_1 = lambda x: torch.sin(x)
# 		self.activate1_2 = lambda x: torch.sin(x)
# 		self.activate1_3 = lambda x: torch.sin(x)

# 		## Absolute position prediction [3]
# 		self.fc2_1 = nn.Linear(6 + n_phases + n_embed, n_hidden)
# 		self.fc2_2 = nn.Linear(n_hidden, n_hidden)
# 		self.fc2_3 = nn.Linear(n_hidden, n_hidden)
# 		# self.fc2_4 = nn.Linear(n_hidden, n_phases)
# 		self.activate2_1 = lambda x: torch.sin(x)
# 		self.activate2_2 = lambda x: torch.sin(x)
# 		self.activate2_3 = lambda x: torch.sin(x)

# 		self.merge = nn.Sequential(nn.Linear(2*n_hidden, n_hidden), nn.PReLU(), nn.Linear(n_hidden, n_phases))

# 		## Embed source [3]
# 		# self.fc3_1 = nn.Linear(3 + 2 + 1, n_hidden)
# 		self.fc3_1 = nn.Linear(3, n_hidden)
# 		self.fc3_2 = nn.Linear(n_hidden, n_hidden)
# 		self.fc3_3 = nn.Linear(n_hidden, n_hidden)
# 		self.fc3_4 = nn.Linear(n_hidden, n_embed)
# 		self.activate3_1 = lambda x: torch.sin(x)
# 		self.activate3_2 = lambda x: torch.sin(x)
# 		self.activate3_3 = lambda x: torch.sin(x)

# 		## Projection functions
# 		self.ftrns1 = ftrns1
# 		self.ftrns2 = ftrns2
# 		# self.scale = torch.Tensor([scale_val]).to(device) ## Might want to scale inputs before converting to Tensor
# 		# self.tscale = torch.Tensor([trav_val]).to(device)
# 		self.v_mean = torch.Tensor(v_mean).to(device)
# 		self.v_mean_norm = torch.Tensor(norm_vel(v_mean)).to(device)
# 		self.device = device
# 		self.norm_pos = norm_pos
# 		self.inorm_pos = inorm_pos
# 		self.inorm_time = inorm_time
# 		self.norm_vel = norm_vel
# 		self.conversion_factor = conversion_factor
# 		self.vmodel = VModel(n_phases = n_phases, n_embed = n_embed, device = device).to(device)
# 		self.mask = torch.Tensor([0.0, 0.0, 1.0]).reshape(1,-1).to(device)
# 		self.scale_angles = torch.Tensor([180.0, 180.0]).reshape(1,-1).to(device) ## Make these adaptive
# 		self.scale_depths = torch.Tensor([300e3]).reshape(1,-1).to(device)
# 		if locs_corr is not None:
# 			self.tree_corr = cKDTree(ftrns1(torch.Tensor(locs_corr).to(device)).cpu().detach().numpy())
# 			self.corrs = torch.Tensor(corrs).to(device)
# 			self.use_corr = True
# 		else:
# 			self.use_corr = False
		
# 		if n_srcs > 0:
# 			self.reloc_x = nn.Parameter(torch.zeros((n_srcs, 3))) # .to(device)
# 			self.reloc_t = nn.Parameter(torch.zeros((n_srcs, 1))) # .to(device)

# 		# self.Tp_average

# 	def fc1_block(self, x):

# 		x1 = self.activate1_1(self.fc1_1(x))
# 		x = self.activate1_2(self.fc1_2(x1)) + x1
# 		x1 = self.activate1_3(self.fc1_3(x)) + x

# 		return x1 # self.fc1_4(x1)

# 	def fc2_block(self, x):

# 		x1 = self.activate2_1(self.fc2_1(x))
# 		x = self.activate2_2(self.fc2_2(x1)) + x1
# 		x1 = self.activate2_3(self.fc2_3(x)) + x

# 		return x1 # self.fc2_4(x1)

# 	def fc3_block(self, x):

# 		x1 = self.activate3_1(self.fc3_1(x))
# 		x = self.activate3_2(self.fc3_2(x1)) + x1
# 		x1 = self.activate3_3(self.fc3_3(x)) + x

# 		return self.fc3_4(x1)

# 	def embed_src(self, src):

# 		return self.fc3_block(self.norm_pos(self.ftrns1(src)))

# 	# def embed_src(self, src):

# 	#   return self.fc3_block(torch.cat((self.norm_pos(self.ftrns1(src)), src[:,0:2]/self.scale_angles, src[:,[2]]/self.scale_depths), dim = 1))

# 	def src_proj(self, src):

# 		return self.norm_pos(self.ftrns1(src))

# 	def forward(self, sta, src, method = 'pairs', train = False):

# 		# embed_src = self.fc3_block(self.norm_pos(self.ftrns1(src)))
# 		# embed_src = self.embed_src(src*self.mask)
# 		embed_src = self.embed_src(src)

# 		if method == 'direct':

# 			sta_proj = self.norm_pos(self.ftrns1(sta))
# 			src_proj = self.norm_pos(self.ftrns1(src))

# 			# if train == True:
# 			#   src_proj = Variable(src_proj, requires_grad = True)

# 			if train:
# 				src_proj.requires_grad_(True)
			
# 			base_val = self.conversion_factor*torch.norm(sta_proj - src_proj, dim = 1, keepdim = True)/self.v_mean_norm.reshape(1,-1)

# 			pred1 = self.fc1_block( torch.cat((sta_proj - src_proj, base_val, embed_src), dim = 1) )
# 			pred2 = self.fc2_block( torch.cat((sta_proj, src_proj, base_val, embed_src), dim = 1) )
# 			pred = self.merge(torch.cat((pred1, pred2), dim = 1))

# 			if train == True:
# 				return base_val, pred, src_proj, embed_src

# 			else:
# 				if self.use_corr == True:
# 					imatch = self.tree_corr.query(self.ftrns1(sta).cpu().detach().numpy())[1]
# 					return torch.relu(self.inorm_time(base_val + pred) + self.corrs[imatch,:])

# 				else:
# 					return torch.relu(self.inorm_time(base_val + pred))

		
# 		elif method == 'pairs':

# 			## First, create all pairs of srcs and recievers
# 			src_repeat = self.norm_pos(self.ftrns1(src)).repeat_interleave(len(sta), dim = 0) # /self.scale
# 			sta_repeat = self.norm_pos(self.ftrns1(sta)).repeat(len(src), 1) # /self.scale
# 			src_embed_repeat = embed_src.repeat_interleave(len(sta), dim = 0)

# 			if train == True:
# 				src_repeat = Variable(src_repeat, requires_grad = True)

# 			base_val = self.conversion_factor*(torch.norm(sta_repeat - src_repeat, dim = 1, keepdim = True)/self.v_mean_norm.reshape(1,-1)) # .reshape(len(src), len(sta), -1)

# 			pred1 = self.fc1_block(torch.cat((sta_repeat - src_repeat, base_val, src_embed_repeat), dim = 1)) # .reshape(len(src), len(sta), -1)
# 			pred2 = self.fc2_block(torch.cat((sta_repeat, src_repeat, base_val, src_embed_repeat), dim = 1)) # .reshape(len(src), len(sta), -1)
# 			pred = self.merge(torch.cat((pred1, pred2), dim = 1)).reshape(len(src), len(sta), -1)

# 			if train == True:
# 				return base_val.reshape(len(src), len(sta), -1), pred, src_repeat.reshape(len(src), len(sta), -1), src_embed_repeat.reshape(len(src), len(sta), -1)

# 			else:

# 				if self.use_corr == True:
# 					imatch = self.tree_corr.query(self.ftrns1(sta).cpu().detach().numpy())[1]
# 					return torch.relu(self.inorm_time(base_val.reshape(len(src), len(sta), -1) + pred) + self.corrs[imatch,:].unsqueeze(0))     

# 				return torch.relu(self.inorm_time(base_val.reshape(len(src), len(sta), -1) + pred))
# 				# return torch.relu(self.inorm_time(base_val.reshape(len(src), len(sta), -1) + pred))


# class RFFEncoding(nn.Module):

# 	def __init__(self, in_dim=3, mapping_size=8, scale=1.0):
# 		super(RFFEncoding, self).__init__()
# 		B = torch.randn(in_dim, mapping_size) * scale
# 		self.register_buffer('B', B)
# 		# Register pi as a persistent tensor buffer to avoid importing 'math' or NumPy CPU casting
# 		self.register_buffer('pi', torch.tensor(np.pi, dtype=torch.float32))

# 	def forward(self, x):
# 		x_proj = 2.0 * self.pi * torch.matmul(x, self.B)
# 		return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1)


# class TravelTimesPN_Regional(nn.Module):

# 	def __init__(
# 		self,
# 		ftrns1,
# 		ftrns2,
# 		n_phases=2,
# 		n_srcs=0,
# 		n_hidden=64,
# 		n_embed=10,
# 		v_mean=np.array([6500.0, 3400.0]),
# 		norm_pos=None,
# 		inorm_pos=None,
# 		inorm_time=None,
# 		norm_vel=None,
# 		conversion_factor=None,
# 		norm_lla=None,
# 		corrs=None,
# 		locs_corr=None,
# 		device='cuda',
#   ):
# 	super(TravelTimesPN_Regional, self).__init__()

# 	self.device = device
# 	self.ftrns1 = ftrns1
# 	self.ftrns2 = ftrns2
# 	self.norm_pos = norm_pos
# 	self.inorm_pos = inorm_pos
# 	self.inorm_time = inorm_time
# 	self.norm_vel = norm_vel
# 	self.conversion_factor = conversion_factor

# 	# Norm function for [lat, lon, depth] LLA coordinates
# 	self.norm_lla = norm_lla if norm_lla is not None else (lambda x: x)

# 	# 1. Fourier Encoders for Cartesian Spatial Coordinates
# 	self.rff_rel = RFFEncoding(in_dim=3, mapping_size=8, scale=1.0)  # dim = 16
# 	self.rff_abs = RFFEncoding(in_dim=3, mapping_size=8, scale=1.0)  # dim = 16
# 	self.rff_src = RFFEncoding(in_dim=3, mapping_size=8, scale=1.0)  # dim = 16

# 	# 2. Input Dimension Computations
# 	dim_fc1 = 16 + 3 + 3 + n_phases + n_embed
# 	dim_fc2 = 16 + 16 + 3 + 3 + n_phases + n_embed
# 	dim_fc3 = 16 + 3

# 	# 3. Sine Residual MLP Streams
# 	self.fc1_1 = nn.Linear(dim_fc1, n_hidden)
# 	self.fc1_2 = nn.Linear(n_hidden, n_hidden)
# 	self.fc1_3 = nn.Linear(n_hidden, n_hidden)

# 	self.fc2_1 = nn.Linear(dim_fc2, n_hidden)
# 	self.fc2_2 = nn.Linear(n_hidden, n_hidden)
# 	self.fc2_3 = nn.Linear(n_hidden, n_hidden)

# 	self.fc3_1 = nn.Linear(dim_fc3, n_hidden)
# 	self.fc3_2 = nn.Linear(n_hidden, n_hidden)
# 	self.fc3_3 = nn.Linear(n_hidden, n_hidden)
# 	self.fc3_4 = nn.Linear(n_hidden, n_embed)
# 	self.vmodel = VModel(n_phases = n_phases, n_embed = n_embed, device = device).to(device)

	  
# 	# 4. Independent Heuristic Output Heads for P and S Waves
# 	self.merge_p = nn.Sequential(
# 		nn.Linear(2 * n_hidden, n_hidden),
# 		nn.PReLU(),
# 		nn.Linear(n_hidden, 1),
# 	)
# 	self.merge_s = nn.Sequential(
# 		nn.Linear(2 * n_hidden, n_hidden),
# 		nn.PReLU(),
# 		nn.Linear(n_hidden, 1),
# 	)

# 	# Static Velocity Buffers
# 	self.register_buffer(
# 		'v_mean', torch.tensor(v_mean, dtype=torch.float32).to(device)
# 	)
# 	self.register_buffer(
# 		'v_mean_norm',
# 		torch.tensor(norm_vel(v_mean), dtype=torch.float32).to(device),
# 	)

# 	# GPU-Native Station Correction Lookup Table
# 	if locs_corr is not None and corrs is not None:
# 	  self.use_corr = True
# 	  self.register_buffer(
# 		  'locs_corr_cart',
# 		  ftrns1(torch.tensor(locs_corr, dtype=torch.float32).to(device)),
# 	  )
# 	  self.register_buffer(
# 		  'corrs', torch.tensor(corrs, dtype=torch.float32).to(device)
# 	  )
# 	else:
# 	  self.use_corr = False

#   # Sine Activation Residual Blocks
#   def fc1_block(self, x):
# 	x1 = torch.sin(self.fc1_1(x))
# 	x = torch.sin(self.fc1_2(x1)) + x1
# 	return torch.sin(self.fc1_3(x)) + x

#   def fc2_block(self, x):
# 	x1 = torch.sin(self.fc2_2(torch.sin(self.fc2_1(x)))) + torch.sin(
# 		self.fc2_1(x)
# 	)
# 	return torch.sin(self.fc2_3(x1)) + x1

#   def fc3_block(self, x):
# 	x1 = torch.sin(self.fc3_1(x))
# 	x = torch.sin(self.fc3_2(x1)) + x1
# 	x1 = torch.sin(self.fc3_3(x)) + x
# 	return self.fc3_4(x1)

#   def embed_src(self, src_cart, src_lla_norm):
# 	rff_src = self.rff_src(src_cart)
# 	return self.fc3_block(torch.cat([rff_src, src_lla_norm], dim=1))

#   def forward(self, sta, src, method='pairs', train=False):

# 	if method == 'direct':
# 	  sta_proj = self.norm_pos(self.ftrns1(sta))
# 	  src_proj = self.norm_pos(self.ftrns1(src))

# 	  # FIX 1: Set requires_grad_(True) BEFORE embedding computations so autograd
# 	  # traces gradients through the source embedding network during backward passes
# 	  if train:
# 		src_proj.requires_grad_(True)

# 	  sta_lla_norm = self.norm_lla(sta)
# 	  src_lla_norm = self.norm_lla(src)

# 	  # Source Embedding stream evaluation
# 	  embed_src = self.embed_src(src_proj, src_lla_norm)

# 	  # Base Physical Prior
# 	  dist_vec = sta_proj - src_proj
# 	  dist_norm = torch.norm(dist_vec, dim=1, keepdim=True)
# 	  base_val = (
# 		  self.conversion_factor
# 		  * dist_norm
# 		  / self.v_mean_norm.reshape(1, -1)
# 	  )

# 	  # Continuous 3D unit ray-direction vector
# 	  unit_dir_vec = dist_vec / (dist_norm + 1e-7)

# 	  # Fourier spatial encodings
# 	  rff_rel = self.rff_rel(dist_vec)
# 	  rff_sta = self.rff_abs(sta_proj)
# 	  rff_src = self.rff_abs(src_proj)

# 	  # Construct feature streams
# 	  dlla_norm = sta_lla_norm - src_lla_norm
# 	  feat1 = torch.cat(
# 		  [rff_rel, unit_dir_vec, dlla_norm, base_val, embed_src], dim=1
# 	  )
# 	  feat2 = torch.cat(
# 		  [rff_sta, rff_src, sta_lla_norm, src_lla_norm, base_val, embed_src],
# 		  dim=1,
# 	  )

# 	  pred1 = self.fc1_block(feat1)
# 	  pred2 = self.fc2_block(feat2)
# 	  merged_feats = torch.cat([pred1, pred2], dim=1)

# 	  # Evaluate separate output heads for P and S waves
# 	  pred_p = self.merge_p(merged_feats)
# 	  pred_s = self.merge_s(merged_feats)
# 	  pred = torch.cat([pred_p, pred_s], dim=1)

# 	  if train:
# 		return base_val, pred, src_proj, embed_src
# 	  else:
# 		pred_time = base_val + pred
# 		if self.use_corr:
# 		  dists = torch.cdist(self.ftrns1(sta), self.locs_corr_cart)
# 		  imatch = torch.argmin(dists, dim=1)
# 		  return self.inorm_time(pred_time) + self.corrs[imatch]
# 		else:
# 		  return self.inorm_time(pred_time)

# 	elif method == 'pairs':
# 	  sta_proj = self.norm_pos(self.ftrns1(sta))
# 	  src_proj = self.norm_pos(self.ftrns1(src))

# 	  sta_lla_norm = self.norm_lla(sta)
# 	  src_lla_norm = self.norm_lla(src)

# 	  N_src, N_sta = len(src), len(sta)

# 	  src_repeat = src_proj.repeat_interleave(N_sta, dim=0)
# 	  sta_repeat = sta_proj.repeat(N_src, 1)

# 	  src_lla_repeat = src_lla_norm.repeat_interleave(N_sta, dim=0)
# 	  sta_lla_repeat = sta_lla_norm.repeat(N_src, 1)

# 	  if train:
# 		src_repeat.requires_grad_(True)

# 	  embed_src = self.embed_src(src_repeat, src_lla_repeat)

# 	  dist_vec = sta_repeat - src_repeat
# 	  dist_norm = torch.norm(dist_vec, dim=1, keepdim=True)
# 	  base_val = self.conversion_factor * (
# 		  dist_norm / self.v_mean_norm.reshape(1, -1)
# 	  )

# 	  unit_dir_vec = dist_vec / (dist_norm + 1e-7)

# 	  rff_rel = self.rff_rel(dist_vec)
# 	  rff_sta = self.rff_abs(sta_repeat)
# 	  rff_src = self.rff_abs(src_repeat)

# 	  dlla_repeat = sta_lla_repeat - src_lla_repeat
# 	  feat1 = torch.cat(
# 		  [rff_rel, unit_dir_vec, dlla_repeat, base_val, embed_src], dim=1
# 	  )
# 	  feat2 = torch.cat(
# 		  [rff_sta, rff_src, sta_lla_repeat, src_lla_repeat, base_val, embed_src],
# 		  dim=1,
# 	  )

# 	  pred1 = self.fc1_block(feat1)
# 	  pred2 = self.fc2_block(feat2)
# 	  merged_feats = torch.cat([pred1, pred2], dim=1)

# 	  pred_p = self.merge_p(merged_feats)
# 	  pred_s = self.merge_s(merged_feats)
# 	  pred = torch.cat([pred_p, pred_s], dim=1).reshape(N_src, N_sta, -1)

# 	  base_val_out = base_val.reshape(N_src, N_sta, -1)

# 	  if train:
# 		return (
# 			base_val_out,
# 			pred,
# 			src_repeat.reshape(N_src, N_sta, -1),
# 			embed_src.reshape(N_src, N_sta, -1),
# 		)
# 	  else:
# 		pred_time = base_val_out + pred
# 		if self.use_corr:
# 		  # dists = torch.cdist(self.ftrns1(sta), self.locs_corr_cart)
# 		  dists = torch.cdist(self.ftrns1(sta), self.locs_corr_cart)
# 		  imatch = torch.argmin(dists, dim=1).repeat(N_src)
# 		  # FIX 2: Correct 3D tensor shape broadcasting (N_src, N_sta, 2)
# 		  return self.inorm_time(pred_time) + self.corrs[imatch].unsqueeze(
# 			  0
# 		  ).unsqueeze(-1)

# 		return self.inorm_time(pred_time)



################################
########## Magnitudes ##########
################################



class Magnitude(nn.Module):
	def __init__(self, locs, grid, ftrns1_diff, ftrns2_diff, k=5, device='cuda'):
		super(Magnitude, self).__init__()
		self.locs = locs
		self.grid = grid
		self.grid_cart = ftrns1_diff(grid)
		self.ftrns1 = ftrns1_diff
		self.ftrns2 = ftrns2_diff
		self.k = min(k, grid.shape[0])
		self.device = device

		# Learnable empirical magnitude slope per phase + smooth high-M slope ratio alpha in [0.65, 1.0]
		self.mag_coef = nn.Parameter(torch.full((2,), 0.5413, device=device))
		self.hi_slope_logit = nn.Parameter(torch.zeros((2,), device=device))  # alpha = 0.65 + 0.35 * sigmoid(...)
		self.m_hinge = 3.7
		self.hinge_beta = 2.0

		# Spatially varying regional distance & depth slopes on `grid` (n_grid x 2)
		self.epicenter_spatial_coef = nn.Parameter(torch.full((grid.shape[0], 2), 0.70, device=device))
		self.depth_spatial_coef = nn.Parameter(torch.zeros((grid.shape[0], 2), device=device))
		self.anelastic_coef = nn.Parameter(torch.full((grid.shape[0], 2), -1.0, device=device))

		# Region- and station-dependent site/path bias (n_grid x n_sta x 2)
		self.bias = nn.Parameter(torch.zeros(grid.shape[0], locs.shape[0], 2, device=device))

		self.activate = nn.Softplus()
		self.grid_save = nn.Parameter(grid, requires_grad=False)
		self.zvec = torch.Tensor([1.0, 1.0, 0.0]).reshape(1, -1).to(device)

	def _interp_grid_params(self, src, ind, phase):
		n_src = len(src)
		sta_ind = ind.repeat_interleave(self.k)
		inds = knn(self.grid_cart / 1000.0, self.ftrns1(src) / 1000.0, k=self.k)

		c_epi = scatter(self.activate(self.epicenter_spatial_coef[inds[1]]), inds[0], dim=0, reduce='mean')
		c_dep = scatter(self.depth_spatial_coef[inds[1]], inds[0], dim=0, reduce='mean')
		c_ane = scatter(self.activate(self.anelastic_coef[inds[1]]), inds[0], dim=0, reduce='mean')
		bias_all = scatter(self.bias[inds[1], sta_ind, :], inds[0], dim=0, reduce='mean')

		ar = torch.arange(n_src, device=self.device).long()
		return c_epi[ar, phase], c_dep[ar, phase], c_ane[ar, phase], bias_all[ar, phase]

	def _distances(self, ind, src):
		fudge = 1.0  # meters
		epi_m = torch.norm(self.ftrns1(src * self.zvec) - self.ftrns1(self.locs[ind] * self.zvec), dim=1)
		dep_m = torch.abs(src[:, 2].view(-1) - self.locs[ind, 2].view(-1))
		hypo_km = torch.sqrt(epi_m ** 2 + dep_m ** 2) / 1000.0
		return torch.log10(epi_m + fudge), torch.log10(dep_m + fudge), hypo_km

	def get_hi_alpha(self):
		return 0.65 + 0.35 * torch.sigmoid(self.hi_slope_logit)

	def train(self, ind, src, mag, phase):
		pw_log_epi, pw_log_dep, hypo_km = self._distances(ind, src)
		c_epi, c_dep, c_ane, bias = self._interp_grid_params(src, ind, phase)
		c_mag = torch.maximum(self.activate(self.mag_coef[phase]), torch.tensor(1e-12, device=self.device))
		alpha = self.get_hi_alpha()[phase]

		# Smooth C^1 transition: m_eff(M) = M - ((1 - alpha) / beta) * log(1 + exp(beta * (M - m_hinge)))
		smooth_excess = F.softplus(mag - self.m_hinge, beta=self.hinge_beta)
		m_eff = mag - (1.0 - alpha) * smooth_excess
		log_amp = m_eff * c_mag - c_epi * pw_log_epi + c_dep * pw_log_dep - (0.001 * c_ane) * hypo_km + bias
		return log_amp

	def forward_paired(self, ind, src, log_amp, phase):
		pw_log_epi, pw_log_dep, hypo_km = self._distances(ind, src)
		c_epi, c_dep, c_ane, bias = self._interp_grid_params(src, ind, phase)
		c_mag = torch.maximum(self.activate(self.mag_coef[phase]), torch.tensor(1e-12, device=self.device))
		alpha = self.get_hi_alpha()[phase]

		m_eff = (log_amp + c_epi * pw_log_epi - c_dep * pw_log_dep + (0.001 * c_ane) * hypo_km - bias) / c_mag

		# Exact closed-form inverse solved via 6 damped Newton steps (exact to 1e-7, strictly monotonic)
		beta = self.hinge_beta
		y = beta * (m_eff - self.m_hinge)
		u = torch.where(y > 0.0, y / alpha, y)
		for _ in range(6):
			sig = torch.sigmoid(u)
			f = u - (1.0 - alpha) * F.softplus(u) - y
			fp = 1.0 - (1.0 - alpha) * sig
			u = u - f / fp
		return self.m_hinge + u / beta




###########################
######## Backup ###########
###########################



# class FiLM(nn.Module):
#     """Feature-wise Linear Modulation with zero-initialized identity defaults."""

#     def __init__(self, embed_dim, feature_dim):
#         super().__init__()
#         self.fc = nn.Linear(embed_dim, 2 * feature_dim)
#         nn.init.zeros_(self.fc.weight)
#         nn.init.zeros_(self.fc.bias)

#     def forward(self, x, embed_context):
#         film_params = self.fc(embed_context)
#         gamma, beta = film_params.chunk(2, dim=-1)
#         return x * (1.0 + gamma) + beta


# class FiLM2Layer(nn.Module):
#     """2-layer FiLM generator with zero-initialized final projection."""

#     def __init__(self, embed_dim, feature_dim, hidden_dim=30):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(embed_dim, hidden_dim),
#             nn.PReLU(),
#             nn.Linear(hidden_dim, feature_dim),
#         )
#         nn.init.zeros_(self.net[-1].weight)
#         nn.init.zeros_(self.net[-1].bias)

#     def forward(self, x, embed_context):
#         gamma = 0.5 * torch.tanh(self.net(embed_context))
#         return x * (1.0 + gamma)


# class ScaleFiLM(nn.Module):
#     def __init__(self, embed_dim, features):
#         super().__init__()
#         self.net = nn.Linear(embed_dim, features)
#         nn.init.zeros_(self.net.weight)
#         nn.init.zeros_(self.net.bias)

#     def forward(self, x, embed_context):
#         gamma = 0.5 * torch.tanh(self.net(embed_context))
#         return x * (1.0 + gamma)


# class RMSNorm(nn.Module):
#     def __init__(self, dim: int, eps: float = 1e-6):
#         super().__init__()
#         self.eps = eps
#         self.weight = nn.Parameter(torch.ones(dim))

#     def forward(self, x):
#         variance = x.pow(2).mean(-1, keepdim=True)
#         return x * torch.rsqrt(variance + self.eps) * self.weight


# class RadialSoftClamp(nn.Module):
#     def __init__(self, r_max: float):
#         super().__init__()
#         self.r_max = float(r_max)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         norm = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
#         return x * (self.r_max * torch.tanh(norm / self.r_max) / norm)





class DataAggregationLayerBackup(MessagePassing):
	def __init__(
		self,
		in_channels,
		out_channels,
		n_dim_mask=4,
		embed_dim=10,
		use_offsets=True,
		use_expanded=True,
		ndim_proj_sta=6,
		ndim_proj_src=9,
	):
		super().__init__(aggr="mean")

		self.use_offsets = use_offsets
		self.use_expanded = use_expanded
		self.out_channels = out_channels

		# Local Branch Transforms
		self.l_t1_1 = nn.Linear(in_channels, out_channels)
		self.l_t1_2 = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)
		self.l_t2_1 = nn.Linear(in_channels, out_channels)
		self.l_t2_2 = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)

		self.act11, self.act12, self.act_local = nn.PReLU(), nn.PReLU(), nn.PReLU()
		self.film_local = FiLM(embed_dim, 2 * out_channels)

		# Expander Branch Transforms (Optional)
		if self.use_expanded:
			self.l_t1_1c = nn.Linear(in_channels, out_channels)
			self.l_t1_2c = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)
			self.l_t2_1c = nn.Linear(in_channels, out_channels)
			self.l_t2_2c = nn.Linear(in_channels + out_channels + n_dim_mask, out_channels)

			self.act11c, self.act12c, self.act_exp = nn.PReLU(), nn.PReLU(), nn.PReLU()
			self.gate = nn.Linear(4 * out_channels + embed_dim, 2 * out_channels)
			nn.init.constant_(self.gate.bias, -2.0)

		# Factored Edge Projections:
		# W @ [x_j; e_{uv}] + b == W_x(x_j) + (W_e(e_{uv}) + b)
		# Projected ONCE on unique station/source edges, then indexed via edge_id!
		if self.use_offsets:
			self.proj_edge_sta = nn.Linear(ndim_proj_sta, out_channels)
			self.act_edge_sta = nn.PReLU()
			self.proj_edge_src = nn.Linear(ndim_proj_src, out_channels)
			self.act_edge_src = nn.PReLU()

			init_sp_gammas = torch.tensor([0.1, 1.0, 5.0], dtype=torch.float32).reshape(1, 3)
			init_src_gammas = torch.tensor([0.1, 1.0, 5.0, 0.5, 10.0], dtype=torch.float32).reshape(1, 5)

			self.log_gamma_sta_base = nn.Parameter(torch.log(init_sp_gammas))
			self.log_gamma_src_base = nn.Parameter(torch.log(init_src_gammas))

			self.f_gamma_sta = nn.Linear(embed_dim, 1 + 3)
			self.f_gamma_src = nn.Linear(embed_dim, 3 + 5)
			nn.init.normal_(self.f_gamma_sta.weight, std=0.01)
			nn.init.zeros_(self.f_gamma_sta.bias)
			nn.init.normal_(self.f_gamma_src.weight, std=0.01)
			nn.init.zeros_(self.f_gamma_src.bias)

	def _project_unique_edges(
		self,
		sta_dir,
		sta_norm_sp,
		src_dir,
		src_norm_sp,
		src_tm,
		src_norm_tm,
		embed_context,
	):
		if not self.use_offsets or sta_dir is None or src_dir is None:
			return None, None

		ctx_f = embed_context.float()

		# 1. Unique Station Edges (computed in fp32 for exp/gamma stability)
		d_sta = self.f_gamma_sta(ctx_f).float()
		gammas_sta = torch.exp(
			self.log_gamma_sta_base.float()
			+ 0.5 * torch.tanh(d_sta[:, :1])
			+ 0.2 * torch.tanh(d_sta[:, 1:])
		)
		edge_sta = torch.cat((sta_dir.float(), torch.exp(-sta_norm_sp.float() * gammas_sta)), dim=1)
		e_sta_proj = self.proj_edge_sta(edge_sta.to(embed_context.dtype))

		# 2. Unique Source Edges (computed in fp32 for exp/gamma stability)
		d_src = self.f_gamma_src(ctx_f).float()
		alpha_src = 0.5 * torch.tanh(d_src[:, 0:1])
		alpha_src_space = 0.25 * torch.tanh(d_src[:, 1:2])
		alpha_src_time = 0.25 * torch.tanh(d_src[:, 2:3])
		alpha_src = torch.cat(
			[(alpha_src + alpha_src_space).expand(-1, 3), (alpha_src + alpha_src_time).expand(-1, 2)],
			dim=1,
		)
		gammas_src = torch.exp(self.log_gamma_src_base.float() + alpha_src + 0.2 * torch.tanh(d_src[:, 3:]))

		sp_decay = torch.exp(-src_norm_sp.float() * gammas_src[:, 0:3])
		tm_decay = torch.exp(-src_norm_tm.float() * gammas_src[:, 3:5])
		edge_src = torch.cat((src_dir.float(), sp_decay, tm_decay, src_tm.float()), dim=1)
		e_src_proj = self.proj_edge_src(edge_src.to(embed_context.dtype))

		return e_sta_proj, e_src_proj

	def _propagate_chunked(self, edge_index, x_proj, e_unique, edge_id, edge_type, chunk_size=500_000):
		E = edge_index.shape[1]
		if E <= chunk_size:
			e_proj = e_unique[edge_id] if (e_unique is not None and edge_id is not None) else e_unique
			return self.propagate(edge_index, x=x_proj, edge_proj=e_proj, edge_type=edge_type)

		N, C = x_proj.shape
		out_sum = x_proj.new_zeros((N, C), dtype=torch.float32)
		deg = x_proj.new_zeros((N, 1), dtype=torch.float32)
		ones_chunk = x_proj.new_ones((min(E, chunk_size), 1), dtype=torch.float32)
		has_edge = e_unique is not None and edge_id is not None
		act = (self.act_edge_sta if edge_type == 1 else self.act_edge_src) if has_edge else None

		for s0 in range(0, E, chunk_size):
			s1 = min(s0 + chunk_size, E)
			ei = edge_index[:, s0:s1]
			x_msg = x_proj[ei[0]]
			if has_edge:
				msg = act(x_msg + e_unique[edge_id[s0:s1]])
			else:
				msg = x_msg
			dst = ei[1]
			out_sum.index_add_(0, dst, msg.float())
			deg.index_add_(0, dst, ones_chunk[: s1 - s0])

		return (out_sum / deg.clamp(min=1.0)).to(x_proj.dtype)

	def forward(
		self,
		x,
		mask,
		A_in_sta,
		A_in_src,
		embed_context,
		sta_dir=None,
		sta_norm_sp=None,
		src_dir=None,
		src_norm_sp=None,
		src_tm=None,
		src_norm_tm=None,
		sta_edge_id=None,
		src_edge_id=None,
	):
		e_sta_u, e_src_u = self._project_unique_edges(
			sta_dir, sta_norm_sp, src_dir, src_norm_sp, src_tm, src_norm_tm, embed_context
		)

		A_src_local = A_in_src[0] if isinstance(A_in_src, (tuple, list)) else A_in_src

		# Local Path
		m1 = self._propagate_chunked(A_in_sta, self.act11(self.l_t1_1(x)), e_sta_u, sta_edge_id, edge_type=1)
		x1 = self.l_t1_2(torch.cat((x, m1, mask), dim=1))

		m2 = self._propagate_chunked(A_src_local, self.act12(self.l_t2_1(x)), e_src_u, src_edge_id, edge_type=2)
		x2 = self.l_t2_2(torch.cat((x, m2, mask), dim=1))

		x_local = self.act_local(torch.cat((x1, x2), dim=1))
		x_local = self.film_local(x_local, embed_context)

		if not self.use_expanded or not isinstance(A_in_src, (tuple, list)):
			return x_local

		# Expander Path
		m1_c = self._propagate_chunked(A_in_sta, self.act11c(self.l_t1_1c(x)), e_sta_u, sta_edge_id, edge_type=1)
		x1_c = self.l_t1_2c(torch.cat((x, m1_c, mask), dim=1))

		m2_c = self._propagate_chunked(A_in_src[1], self.act12c(self.l_t2_1c(x)), None, None, edge_type=2)
		x2_c = self.l_t2_2c(torch.cat((x, m2_c, mask), dim=1))

		x_exp = self.act_exp(torch.cat((x1_c, x2_c), dim=1))

		# Gated Fusion
		embed_expand = embed_context.expand(len(x), -1)
		g = torch.sigmoid(self.gate(torch.cat((x_local, x_exp, embed_expand), dim=1)))
		return (x_local.float() + g.float() * x_exp.float()).to(x_local.dtype)

	def message(self, x_j, edge_proj, edge_type):
		if edge_proj is not None:
			act = self.act_edge_sta if edge_type == 1 else self.act_edge_src
			return act(x_j + edge_proj)
		return x_j


class DataAggregationExpandedBackup(nn.Module):
	def __init__(
		self,
		in_channels,
		out_channels,
		n_hidden=30,
		n_dim_mask=4,
		use_absolute_pos=True,
		use_offsets=True,
		embed_dim=10,
		n_embedding=10,
		use_expanded=True,
		use_top_k=True,
		use_embedding=True,
		use_checkpoint=True,
		use_amp=True,
	):
		super().__init__()

		self.use_embedding = use_embedding
		self.use_checkpoint = use_checkpoint
		self.use_amp = use_amp
		self.use_top_k = use_top_k
		self.n_embedding = n_embedding

		if use_absolute_pos:
			in_channels += 6

		# --- OPTIONAL GEOMETRIC PRECONDITIONER (Pre-GNN) ---
		if self.use_embedding:
			geom_in_dim = 1 + 7  # Bias (1D) + Relative Position Features (7D)
			self.init_geom = nn.Linear(geom_in_dim, n_hidden)
			self.film_geom_init = FiLM(embed_dim, n_hidden)
			self.act_geom_init = nn.PReLU()

			self.geom_layer1 = DataAggregationLayerBackup(
				in_channels=n_hidden,
				out_channels=n_hidden,
				n_dim_mask=n_dim_mask,
				embed_dim=embed_dim,
				use_offsets=use_offsets,
				use_expanded=False,
			)
			self.geom_layer2 = DataAggregationLayerBackup(
				in_channels=2 * n_hidden,
				out_channels=n_embedding,
				n_dim_mask=n_dim_mask,
				embed_dim=embed_dim,
				use_offsets=use_offsets,
				use_expanded=False,
			)

		# --- MAIN OBSERVATION GNN STACK ---
		n_dim_inpt = 24 if use_top_k else 4
		self.init_trns = nn.Sequential(
			nn.Linear(n_dim_inpt + n_dim_mask, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_hidden),
		)
		self.init_gauss = nn.Linear(4, n_hidden)
		self.mix_inpt = nn.Linear(3 * n_hidden, n_hidden)

		self.film_init = FiLM(embed_dim, n_hidden)
		self.act_init = nn.PReLU()
		geo_in_dim = (7 + 2 * n_embedding) if self.use_embedding else 7
		self.spatial_proj = nn.Linear(geo_in_dim, n_hidden)

		self.layer1 = DataAggregationLayerBackup(
			in_channels=n_hidden,
			out_channels=n_hidden,
			n_dim_mask=n_dim_mask,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=use_expanded,
		)
		self.layer2 = DataAggregationLayerBackup(
			in_channels=2 * n_hidden,
			out_channels=n_hidden,
			n_dim_mask=n_dim_mask,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=use_expanded,
		)
		self.layer3 = DataAggregationLayerBackup(
			in_channels=2 * n_hidden,
			out_channels=out_channels,
			n_dim_mask=n_dim_mask,
			embed_dim=embed_dim,
			use_offsets=use_offsets,
			use_expanded=False,
		)

	def _run_layer(self, layer, x, mask, A_in_sta, A_in_src, embed_context, geom_args):
		if self.use_checkpoint and self.training and x.requires_grad:
			return checkpoint(
				layer,
				x,
				mask,
				A_in_sta,
				A_in_src,
				embed_context,
				*geom_args,
				use_reentrant=False,
			)
		return layer(x, mask, A_in_sta, A_in_src, embed_context, *geom_args)

	def forward(
		self,
		tr,
		mask,
		A_in_sta,
		A_in_src,
		embed_context,
		sta_dir=None,
		sta_norm_sp=None,
		src_dir=None,
		src_norm_sp=None,
		src_tm=None,
		src_norm_tm=None,
		sta_edge_id=None,
		src_edge_id=None,
	):
		geom_args = (
			sta_dir,
			sta_norm_sp,
			src_dir,
			src_norm_sp,
			src_tm,
			src_norm_tm,
			sta_edge_id,
			src_edge_id,
		)

		# Keep geometric preconditioner strictly in float32
		g_emb = None
		ctx_fp32 = embed_context.float()
		with torch.amp.autocast("cuda", enabled=False):
			if self.use_embedding:
				ndim_slice = -7
				geo_slice = tr[:, ndim_slice:].float()
				mask_fp32 = mask.float()
				ones = torch.ones((len(tr), 1), dtype=torch.float32, device=tr.device)
				struct_input = torch.cat((ones, geo_slice), dim=1)
				g_emb = self.act_geom_init(self.film_geom_init(self.init_geom(struct_input), ctx_fp32))
				g_emb = self._run_layer(self.geom_layer1, g_emb, mask_fp32, A_in_sta, A_in_src, ctx_fp32, geom_args)
				g_emb = self._run_layer(self.geom_layer2, g_emb, mask_fp32, A_in_sta, A_in_src, ctx_fp32, geom_args)
				proj_geo = self.spatial_proj(torch.cat((g_emb, geo_slice), dim=1))
				obs_tr = tr[:, :ndim_slice]
			else:
				proj_geo = self.spatial_proj(tr.new_zeros((len(tr), 7), dtype=torch.float32))
				obs_tr = tr

		# Run the heavy observation GNN stack in bfloat16 on CUDA
		amp_enabled = self.use_amp and tr.is_cuda and torch.cuda.is_bf16_supported()
		with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
			proj_inpt = self.init_trns(torch.cat((obs_tr, mask), dim=1))
			gauss_cols = [0, 6, 12, 18] if self.use_top_k else [0, 1, 2, 3]
			proj_gauss = self.init_gauss(obs_tr[:, gauss_cols])

			tr_h = self.mix_inpt(torch.cat((proj_gauss, proj_inpt, proj_geo), dim=1))
			tr_h = self.act_init(self.film_init(tr_h, embed_context))

			tr_h = self._run_layer(self.layer1, tr_h, mask, A_in_sta, A_in_src, embed_context, geom_args)
			tr_h = self._run_layer(self.layer2, tr_h, mask, A_in_sta, A_in_src, embed_context, geom_args)
			tr_h = self._run_layer(self.layer3, tr_h, mask, A_in_sta, A_in_src, embed_context, geom_args)

		return tr_h.float(), (g_emb.detach().float() if g_emb is not None else None)


class ArrivalEmbeddingBackup(nn.Module):
	def __init__(
		self,
		ndim_arv_in,
		ndim_out,
		n_hidden=20,
		n_dim_embed=30,
		n_phase_embed=5,
		embed_vector_dim=10,
		scale_rel=1.0,
		k_spc_edges=15,
		kernel_sig_t=0.5,
		use_phase_types=True,
		scale_time=1.0,
		min_thresh=0.02,
		trv=None,
		ftrns2=None,
		debug_asserts=True,
		high_precision_knn: bool = False,
		n_phases = 2,
		device="cuda",
	):
		super().__init__()
		self.ftrns2 = ftrns2
		self.trv = trv
		self.debug_asserts = debug_asserts
		self.use_phase_types = use_phase_types
		self.kernel_sig_t = kernel_sig_t
		self.min_thresh = min_thresh
		self.scale_time = scale_time
		self.scale_rel = scale_rel
		k_val = 15 if k_spc_edges is None else k_spc_edges
		self.k_spc_edges = max(int((2 * k_val) // 3), 5)
		self.scale_s_window = 1.5

		self.null_embed = nn.Parameter(torch.zeros(1, 1, n_hidden))

		# if use_phase_types == True:
		self.phase_embed = nn.Embedding(n_phases, n_phase_embed)
		# else:
		# self.phase_embed = None

		self.log_sig_t_scale = nn.Parameter(torch.zeros(2))
		# self.null_out = nn.Parameter(torch.randn(ndim_out))
		self.out_dim = ndim_out
		self.high_precision_knn = bool(high_precision_knn)
		self.n_phases = n_phases

		# self.fc1 = nn.Sequential(
		#     nn.Linear(ndim_arv_in + 25 + n_phase_embed, 2 * n_hidden),
		#     nn.PReLU(),
		#     nn.Linear(2 * n_hidden, n_hidden),
		# )

		self.fc1 = nn.Sequential(
			nn.Linear(ndim_arv_in + 29 + n_phase_embed, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, n_hidden),
		)

		self.fc2 = nn.Sequential(
			nn.Linear(ndim_arv_in + 8 + n_phase_embed, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, n_hidden),
		)
		self.fc3 = nn.Sequential(
			nn.Linear(ndim_arv_in + 8 + n_phase_embed, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, n_hidden),
		)

		self.f_sig_t = nn.Sequential(
			nn.Linear(embed_vector_dim, 16),
			nn.PReLU(),
			nn.Linear(16, 2),
		)
		nn.init.zeros_(self.f_sig_t[-1].weight)
		nn.init.zeros_(self.f_sig_t[-1].bias)

		self.f_gamma1, self.log_gamma_base1 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])
		self.f_gamma2, self.log_gamma_base2 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])
		self.f_gamma3, self.log_gamma_base3 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0, 0.5, 10.0])
		self.f_gamma_t2, self.log_gamma_base_t2 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])
		self.f_gamma_t3, self.log_gamma_base_t3 = self._init_gamma_bank(embed_vector_dim, [0.1, 1.0, 5.0])

		self.film1 = FiLM(embed_vector_dim, n_hidden)
		self.film2 = FiLM(embed_vector_dim, n_hidden)
		self.film3 = FiLM(embed_vector_dim, n_hidden)

		self.norm1 = RMSNorm(n_hidden)
		self.norm2 = RMSNorm(n_hidden)
		self.norm3 = RMSNorm(n_hidden)

		self.gate = nn.Sequential(nn.Linear(3 * n_hidden, 3 * n_hidden), nn.Sigmoid())
		self.fc_merge = nn.Sequential(
			nn.Linear(3 * n_hidden, 2 * n_hidden),
			nn.PReLU(),
			nn.Linear(2 * n_hidden, ndim_out),
		)

	def _init_gamma_bank(self, embed_dim, init_gammas):
		f_g = nn.Linear(embed_dim, 2 * len(init_gammas))
		nn.init.normal_(f_g.weight, std=0.01)
		nn.init.zeros_(f_g.bias)
		log_base = nn.Parameter(
			torch.log(torch.tensor(init_gammas, dtype=torch.float32).reshape(1, -1))
		)
		return f_g, log_base

	def _get_gammas(self, f_g, log_base, ctx):
		n_g = log_base.shape[1]
		delta = f_g(ctx.reshape(-1, ctx.shape[-1]))
		alpha = 1.1 * torch.tanh(delta[..., :n_g])
		res = 0.2 * torch.tanh(delta[..., n_g:])
		return torch.exp(log_base + alpha + res).mean(dim=0, keepdim=True)

	def _sig_t(self, ctx=None):
		global_adj = torch.exp(0.3 * torch.tanh(self.log_sig_t_scale))
		if ctx is not None:
			delta = self.f_sig_t(ctx)
			ctx_adj = torch.exp(0.4 * torch.tanh(delta))
			adj = global_adj * ctx_adj
		else:
			adj = global_adj

		sig_p = self.kernel_sig_t * adj[..., 0]
		sig_s = self.kernel_sig_t * self.scale_s_window * adj[..., 1]
		return sig_p.clamp(min=1e-3), sig_s.clamp(min=1e-3)

	def _process_phase_branch(
		self,
		tpick,
		tlatent,
		ipick,
		A_src_in_sta,
		ctx_sp,
		x_context_t,
		sta_sp,
		x,
		phase_label,
		ctx,
		src_order,
		deg_srcs,
		cum_deg_srcs,
	):
		device = x.device
		N_picks = len(tpick)
		N_prod = A_src_in_sta.size(1)
		out_dim = self.fc2[-1].out_features

		if N_picks == 0 or N_prod == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# 1. Exact O(log N_prod) (Station, Arrival-Time) Binary Search
		prod_sta = A_src_in_sta[0].to(torch.int64)
		t_p_prod = tlatent[:, 0]
		t_s_prod = tlatent[:, 1]

		max_sp_gap = float((t_s_prod - t_p_prod).abs().max().item())
		sig_p, sig_s = self._sig_t(ctx)
		half_win = max_sp_gap + float(3.0 * sig_s.item()) + 1e-3

		t_min = float(t_p_prod.min().item()) - half_win - 1.0
		t_span = max(float(t_p_prod.max().item()) + half_win + 1.0 - t_min, 1.0)
		t_norm = ((t_p_prod - t_min) / t_span).clamp(0.0, 1.0)

		# Multiply station index by 2.0 so adjacent stations have a full 1.0 gap
		sort_key = prod_sta.to(torch.float64) * 2.0 + t_norm.to(torch.float64)
		sta_order = torch.argsort(sort_key, stable=True)

		sorted_sta = prod_sta[sta_order]
		sorted_tp = t_p_prod[sta_order]
		sorted_search_key = (
			sorted_sta.to(torch.float64) * 2.0
			+ ((sorted_tp - t_min) / t_span).clamp(0.0, 1.0).to(torch.float64)
		)

		pick_sta = ipick.to(torch.int64)
		q_low_key = (
			pick_sta.to(torch.float64) * 2.0
			+ ((tpick - half_win - t_min) / t_span).clamp(0.0, 1.0).to(torch.float64)
		)
		q_high_key = (
			pick_sta.to(torch.float64) * 2.0
			+ ((tpick + half_win - t_min) / t_span).clamp(0.0, 1.0).to(torch.float64)
		)

		p_left = torch.searchsorted(sorted_search_key, q_low_key, side="left")
		p_right = torch.searchsorted(sorted_search_key, q_high_key, side="right")

		has_match = p_right > p_left
		if not has_match.any():
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		valid_picks = torch.where(has_match)[0]
		counts = p_right[valid_picks] - p_left[valid_picks]
		starts = p_left[valid_picks]

		off = torch.arange(int(counts.sum().item()), device=device) - torch.repeat_interleave(
			counts.cumsum(0) - counts, counts
		)
		cand_prod = sta_order[starts.repeat_interleave(counts) + off]
		cand_pick = valid_picks.repeat_interleave(counts)

		# Exact station + 3*sig_s filter across both P and S phases
		station_ok = prod_sta[cand_prod] == pick_sta[cand_pick]
		dt_min = (tpick[cand_pick].unsqueeze(1) - tlatent[cand_prod, :2]).abs().min(1).values
		keep = station_ok & (dt_min < (3.0 * sig_s))

		matched_prod_indices = cand_prod[keep]
		matched_pick_indices = cand_pick[keep]

		if matched_pick_indices.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# 2. Canonical Multi-Key Tie Breaking
		dt_both = torch.abs(
			tpick[matched_pick_indices].unsqueeze(0) - tlatent[matched_prod_indices, :2].T
		)

		ind_grab_sorted_list = []
		uniq_picks_sorted_list = []

		for phase_idx in range(2):
			dt = dt_both[phase_idx]
			n_match = len(dt)
			dt_order = torch.argsort(dt, stable=True)
			dt_rank = torch.zeros_like(dt_order)
			dt_rank[dt_order] = torch.arange(n_match, device=device)

			# Step 1: tie-break by product node index
			order_prod = torch.argsort(matched_prod_indices.to(torch.int64), stable=True)
			m_pick_1 = matched_pick_indices[order_prod]
			m_prod_1 = matched_prod_indices[order_prod]
			dt_rank_1 = dt_rank[order_prod]

			# Step 2: primary sort by (pick_idx, dt_rank)
			key = m_pick_1.to(torch.int64) * n_match + dt_rank_1.to(torch.int64)
			order = torch.argsort(key, stable=True)
			m_pick = m_pick_1[order]
			m_prod = m_prod_1[order]

			mask_first = torch.cat(
				[torch.tensor([True], device=device), m_pick[1:] != m_pick[:-1]]
			)
			ind_grab = m_prod[mask_first]
			uniq_picks = m_pick[mask_first]

			uniq_picks_sorted, sort_order = torch.sort(uniq_picks, stable=True)
			ind_grab_sorted = ind_grab[sort_order]

			ind_grab_sorted_list.append(ind_grab_sorted)
			uniq_picks_sorted_list.append(uniq_picks_sorted)

		# 3. KNN Expansion over centered, scale_rel-normalized context sources per pick
		x_ctx_combined = torch.cat(
			(ctx_sp, self.scale_time * x_context_t.reshape(-1, 1)),
			dim=1,
		) / self.scale_rel

		ctx_nn_p = A_src_in_sta[1, ind_grab_sorted_list[0]]
		ctx_nn_s = A_src_in_sta[1, ind_grab_sorted_list[1]]
		ctx_nn_both = torch.cat([ctx_nn_p, ctx_nn_s], dim=0)

		if ctx_nn_both.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		k_eff = min(self.k_spc_edges, x_ctx_combined.size(0))
		edge_idx = safe_knn(x_ctx_combined, x_ctx_combined[ctx_nn_both], k=k_eff, high_precision=False)
		nbr_sources = edge_idx[1]

		uniq_picks_both = torch.cat([uniq_picks_sorted_list[0], uniq_picks_sorted_list[1]], dim=0)
		phase_owner_both = torch.cat(
			[
				torch.zeros(len(uniq_picks_sorted_list[0]), dtype=torch.long, device=device),
				torch.ones(len(uniq_picks_sorted_list[1]), dtype=torch.long, device=device),
			],
			dim=0,
		)

		pick_of_nbr = uniq_picks_both[edge_idx[0]]
		phase_of_nbr = phase_owner_both[edge_idx[0]]

		deg_nbr = deg_srcs[nbr_sources]
		start = cum_deg_srcs[nbr_sources]

		inc_inds = torch.arange(deg_nbr.sum(), device=device) - torch.repeat_interleave(
			torch.cumsum(deg_nbr, 0) - deg_nbr, deg_nbr
		)
		nodes_all = src_order[start.repeat_interleave(deg_nbr) + inc_inds]
		pick_all = pick_of_nbr.repeat_interleave(deg_nbr)
		phase_all = phase_of_nbr.repeat_interleave(deg_nbr)

		station_ok = A_src_in_sta[0, nodes_all] == ipick[pick_all]
		if not station_ok.any():
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		nodes = nodes_all[station_ok]
		inds = pick_all[station_ok]
		phases = phase_all[station_ok]

		dt_n = (tpick[inds] - tlatent[nodes, phases]).abs()
		keep_n = dt_n < (3.0 * sig_s)
		nodes, inds, phases = nodes[keep_n], inds[keep_n], phases[keep_n]
		if nodes.numel() == 0:
			z = x.new_zeros((N_picks, out_dim))
			return z, z

		# 4. Process P (phase=0) and S (phase=1) Edges
		results = []
		fc_layers = [self.fc2, self.fc3]
		film_layers = [self.film2, self.film3]
		f_gammas = [self.f_gamma_t2, self.f_gamma_t3]
		log_bases = [self.log_gamma_base_t2, self.log_gamma_base_t3]
		sig_phases = [sig_p, sig_s]

		for p_idx in range(2):
			p_mask = phases == p_idx
			if not p_mask.any():
				results.append(x.new_zeros((N_picks, fc_layers[p_idx][-1].out_features)))
				continue

			p_nodes = nodes[p_mask]
			p_inds = inds[p_mask]

			# canon_order = torch.argsort(
			#     ipick[p_inds].to(torch.int64) * (N_picks * N_prod)
			#     + p_inds.to(torch.int64) * N_prod
			#     + p_nodes.to(torch.int64),
			#     stable=True,
			# )
			# p_nodes = p_nodes[canon_order]
			# p_inds = p_inds[canon_order]

			order_node = torch.argsort(p_nodes.to(torch.int64), stable=True)
			p_nodes = p_nodes[order_node]
			p_inds = p_inds[order_node]            

			canon_order = torch.argsort(
				ipick[p_inds].to(torch.int64) * N_picks + p_inds.to(torch.int64),
				stable=True,
			)
			p_nodes = p_nodes[canon_order]
			p_inds = p_inds[canon_order]


			diff_t = tpick[p_inds].reshape(-1, 1) - tlatent[p_nodes, p_idx].reshape(-1, 1)
			misfit_rel = torch.cat(
				[
					torch.exp(-1.0 * torch.abs(diff_t) / sig_phases[p_idx]),
					torch.tanh(diff_t / sig_phases[p_idx]),
				],
				dim=1,
			)

			off_sta = (
				sta_sp[ipick[p_inds]] - ctx_sp[A_src_in_sta[1, p_nodes]]
			) / (10.0 * self.scale_rel)
			norm_s = torch.linalg.vector_norm(off_sta, dim=1, keepdim=True).clamp(min=1e-6)
			gammas = self._get_gammas(f_gammas[p_idx], log_bases[p_idx], ctx)
			feat = torch.cat((off_sta / norm_s, torch.exp(-1.0 * norm_s * gammas[:, :3])), dim=1)

			phase_feat_br = (
				self.phase_embed(phase_label[p_inds].clamp(0, self.n_phases - 1))
				if self.use_phase_types
				else torch.zeros((len(p_inds), self.phase_embed.embedding_dim), device=device, dtype=x.dtype)
			)

			inpt = torch.cat(
				(
					x[p_nodes],
					misfit_rel,
					feat,
					phase_feat_br, # self.phase_embed(phase_label[p_inds])
				),
				dim=1,
			)

			agg = scatter(
				film_layers[p_idx](fc_layers[p_idx](inpt), ctx),
				p_inds,
				dim=0,
				dim_size=N_picks,
				reduce="mean",
			)
			results.append(agg)

		return self.norm2(results[0]), self.norm3(results[1])


	def forward(
		self,
		x,
		x_context_cart,
		x_context_t,
		x_query_cart,
		x_query_t,
		A_src_in_sta,
		tpick,
		ipick,
		phase_label,
		locs_use_cart,
		tlatent,
		embed_context,
		x_temp_warped=None,
		x_query_src_warped=None,
		locs_use_warped=None,
		trv_out=None,
	):
		device = x.device
		tpick = torch.as_tensor(tpick, device=device).view(-1)
		ipick = torch.as_tensor(ipick, device=device).view(-1).long()
		phase_label = torch.as_tensor(phase_label, device=device).view(-1).long()
		A_src_in_sta = A_src_in_sta.long()

		N_q = len(x_query_cart)
		N_p = len(tpick)
		N_prod = A_src_in_sta.size(1)

		# if N_p == 0:
		#     return (
		#         x.new_zeros(N_q, 0, self.null_out.size(-1)),
		#         tpick.new_zeros(N_q, 0),
		#     )

		if N_p == 0:
			return x.new_zeros(N_q, 0, self.out_dim), tpick.new_zeros(N_q, 0)

		# Physical unwarped coordinates for travel-time physics
		if trv_out is None:
			trv_out = self.trv(self.ftrns2(locs_use_cart), self.ftrns2(x_query_cart))
		trv_out = trv_out + x_query_t.reshape(-1, 1, 1)

		# Ellipsoidally warped coordinates for 4D k-NN & spatial edge features
		ctx_sp = x_temp_warped if x_temp_warped is not None else x_context_cart
		qry_sp = x_query_src_warped if x_query_src_warped is not None else x_query_cart
		sta_sp = locs_use_warped if locs_use_warped is not None else locs_use_cart

		if not self.use_phase_types:
			phase_label = torch.zeros_like(phase_label)

		sig_p, sig_s = self._sig_t(embed_context)
		sig_f_p = 1.25 * sig_p
		sig_f_s = 1.25 * sig_s
		var_p = sig_f_p.pow(2)
		var_s = sig_f_s.pow(2)

		trv_p = trv_out[:, ipick, 0]
		trv_s = trv_out[:, ipick, 1]

		misfit_p = torch.exp(-0.5 * (trv_p - tpick.reshape(1, -1)) ** 2 / var_p)
		misfit_s = torch.exp(-0.5 * (trv_s - tpick.reshape(1, -1)) ** 2 / var_s)

		phase_is_p = (phase_label == 0).unsqueeze(0)
		phase_misfit = torch.where(phase_is_p, misfit_p, misfit_s)
		max_misfit = torch.maximum(phase_misfit, torch.maximum(misfit_p, misfit_s))
		mask_misfit_time = max_misfit > self.min_thresh
		isrc, iarv = torch.where(mask_misfit_time)

		# Pre-compute source-grouped CSR index over product nodes
		n_ctx = len(ctx_sp)
		src_order = torch.argsort(A_src_in_sta[1], stable=True)
		deg_srcs = torch.bincount(A_src_in_sta[1], minlength=n_ctx)
		cum_deg_srcs = torch.cat(
			(torch.zeros(1, device=device, dtype=torch.long), torch.cumsum(deg_srcs, dim=0)[:-1]),
			dim=0,
		)

		ctx = embed_context if embed_context.dim() == 2 else embed_context.unsqueeze(0)
		D_h = self.fc1[-1].out_features
		n_active = len(isrc)

		arv_active = self.null_embed.view(1, D_h).expand(n_active, D_h).clone()

		if n_active > 0:
			first_elem = torch.ones(1, dtype=torch.bool, device=isrc.device)
			mask_unique = torch.cat([first_elem, isrc[1:] != isrc[:-1]])
			active_q_unique = isrc[mask_unique]

			ctx_4d = torch.cat(
				(ctx_sp, self.scale_time * x_context_t.reshape(-1, 1)), dim=1
			) / self.scale_rel
			qry_4d = torch.cat(
				(
					qry_sp[active_q_unique],
					self.scale_time * x_query_t[active_q_unique].reshape(-1, 1),
				),
				dim=1,
			) / self.scale_rel

			k_eff = min(self.k_spc_edges, ctx_4d.size(0))
			edge_idx = safe_knn(ctx_4d, qry_4d, k=k_eff, high_precision=False)

			q_knn_indices = active_q_unique[edge_idx[0]]
			ref_context_nodes = edge_idx[1]

			deg_sl = deg_srcs[ref_context_nodes]
			inc_inds = (
				torch.arange(deg_sl.sum(), device=device, dtype=torch.long)
				- torch.repeat_interleave(torch.cumsum(deg_sl, 0) - deg_sl, deg_sl)
			)
			nodes_prod = src_order[cum_deg_srcs[ref_context_nodes].repeat_interleave(deg_sl) + inc_inds]
			ind_query = q_knn_indices.repeat_interleave(deg_sl)

			sta_src_pairs = A_src_in_sta[:, nodes_prod]

			key_prod = ind_query.to(torch.int64) * len(sta_sp) + sta_src_pairs[0].to(torch.int64)
			order_kp = torch.argsort(key_prod, stable=True)
			key_prod_sorted = key_prod[order_kp]

			key_active = isrc.to(torch.int64) * len(sta_sp) + ipick[iarv].to(torch.int64)

			p_left = torch.searchsorted(key_prod_sorted, key_active, side="left")
			p_right = torch.searchsorted(key_prod_sorted, key_active, side="right")

			has_match = p_right > p_left
			if has_match.any():
				valid_indices = torch.where(has_match)[0]
				counts = p_right[valid_indices] - p_left[valid_indices]
				starts = p_left[valid_indices]

				if counts.numel() and int(counts.max()) > N_prod + 2:
					raise RuntimeError(f"phase match explode max={int(counts.max())} n_prod={N_prod}")

				offsets = torch.arange(counts.sum(), device=device) - torch.repeat_interleave(
					torch.cumsum(counts, 0) - counts, counts
				)
				matched_prod_indices = order_kp[starts.repeat_interleave(counts) + offsets]
				i_pick_match = valid_indices.repeat_interleave(counts)

				match_mask = ind_query[matched_prod_indices] == isrc[i_pick_match]
				matched_prod_indices = matched_prod_indices[match_mask]
				i_pick_match = i_pick_match[match_mask]

				dt_q = (
					tpick[iarv[i_pick_match]].unsqueeze(1)
					- tlatent[nodes_prod[matched_prod_indices], :2]
				).abs().min(dim=1).values

				keep = dt_q < (3.0 * sig_s)
				matched_prod_indices = matched_prod_indices[keep]
				i_pick_match = i_pick_match[keep]

				if i_pick_match.numel() > 0:
					q_idx = isrc[i_pick_match]
					p_arr_idx = iarv[i_pick_match]
					node_idx = nodes_prod[matched_prod_indices]
					p_idx = phase_label[p_arr_idx]

					# canon_order = torch.argsort(
					#     q_idx.to(torch.int64) * (N_p * N_prod)
					#     + p_arr_idx.to(torch.int64) * N_prod
					#     + node_idx.to(torch.int64),
					#     stable=True,
					# )

					# q_idx = q_idx[canon_order]
					# p_arr_idx = p_arr_idx[canon_order]
					# node_idx = node_idx[canon_order]
					# p_idx = p_idx[canon_order]
					# active_target = i_pick_match[canon_order]


					# In ArrivalEmbedding.forward (replaces lines 3220-3225):
					order_node = torch.argsort(node_idx.to(torch.int64), stable=True)
					q_idx = q_idx[order_node]
					p_arr_idx = p_arr_idx[order_node]
					node_idx = node_idx[order_node]
					p_idx = p_idx[order_node]
					active_target = i_pick_match[order_node]                    

					canon_order = torch.argsort(
						q_idx.to(torch.int64) * N_p + p_arr_idx.to(torch.int64),
						stable=True,
					)
					q_idx = q_idx[canon_order]
					p_arr_idx = p_arr_idx[canon_order]
					node_idx = node_idx[canon_order]
					p_idx = p_idx[canon_order]
					active_target = active_target[canon_order]


					m_rel_both = tpick[p_arr_idx].unsqueeze(1) - tlatent[node_idx, :2]
					trv_both = trv_out[q_idx, ipick[p_arr_idx], :2]
					m_query_both = tpick[p_arr_idx].unsqueeze(1) - trv_both

					sig_both = torch.stack([sig_p, sig_s]).view(1, 2)
					m_rel_feat = torch.cat(
						[
							torch.exp(-torch.abs(m_rel_both) / sig_both),
							torch.tanh(m_rel_both / sig_both),
						],
						dim=1,
					)
					m_query_feat = torch.cat(
						[
							torch.exp(-torch.abs(m_query_both) / sig_both),
							torch.tanh(m_query_both / sig_both),
						],
						dim=1,
					)

					off_src_sta = (sta_sp[ipick[p_arr_idx]] - qry_sp[q_idx]) / (
						10.0 * self.scale_rel
					)
					off_ref_sta = (
						sta_sp[ipick[p_arr_idx]] - ctx_sp[A_src_in_sta[1, node_idx]]
					) / (10.0 * self.scale_rel)
					off_ref_src = (
						qry_sp[q_idx] - ctx_sp[A_src_in_sta[1, node_idx]]
					) / (1.0 * self.scale_rel)
					dt_ref_src = (
						x_query_t[q_idx] - x_context_t[A_src_in_sta[1, node_idx]]
					).reshape(-1, 1)
					off_ref_src_t = (self.scale_time * dt_ref_src) / (3.0 * self.scale_rel)

					n_src_sta = torch.linalg.vector_norm(off_src_sta, dim=1, keepdim=True).clamp(min=1e-6)
					n_ref_sta = torch.linalg.vector_norm(off_ref_sta, dim=1, keepdim=True).clamp(min=1e-6)
					n_ref_src = torch.linalg.vector_norm(off_ref_src, dim=1, keepdim=True).clamp(min=1e-6)

					g1 = self._get_gammas(self.f_gamma1, self.log_gamma_base1, ctx)
					g2 = self._get_gammas(self.f_gamma2, self.log_gamma_base2, ctx)
					g3 = self._get_gammas(self.f_gamma3, self.log_gamma_base3, ctx)

					feat_src_sta = torch.cat(
						(off_src_sta / n_src_sta, torch.exp(-1.0 * n_src_sta * g1[:, :3])), dim=-1
					)
					feat_ref_sta = torch.cat(
						(off_ref_sta / n_ref_sta, torch.exp(-1.0 * n_ref_sta * g2[:, :3])), dim=-1
					)
					feat_ref_src = torch.cat(
						(off_ref_src / n_ref_src, torch.exp(-1.0 * n_ref_src * g3[:, :3])), dim=-1
					)
					feat_time = torch.cat(
						(off_ref_src_t, torch.exp(-1.0 * torch.abs(off_ref_src_t) * g3[:, 3:5])),
						dim=-1,
					)

					ph_idx = torch.where(
						(ph_act >= 0) & (ph_act < self.n_phase_types),
						ph_act,
						torch.full_like(ph_act, self.n_phase_types),
					)
					phase_feat = (
						self.embed_phase(ph_idx)
						if self.use_phase_types
						else arv_act.new_zeros((len(ph_act), self.n_phase_embed))
					)            

					inpt = torch.cat(
						(
							x[node_idx],
							m_rel_feat,
							m_query_feat,
							feat_src_sta,
							feat_ref_sta,
							feat_ref_src,
							feat_time,
							phase_feat, # self.phase_embed(p_idx)
						),
						dim=1,
					)
					emb = self.film1(self.fc1(inpt), ctx)

					counts_scatter = torch.bincount(active_target, minlength=n_active)
					mask_active_scat = counts_scatter > 0

					if mask_active_scat.any():
						raw_scatter = scatter(
							emb, active_target, dim=0, dim_size=n_active, reduce="mean"
						)
						arv_active[mask_active_scat] = self.norm1(raw_scatter[mask_active_scat])

		agg_p, agg_s = self._process_phase_branch(
			tpick,
			tlatent,
			ipick,
			A_src_in_sta,
			ctx_sp,
			x_context_t,
			sta_sp,
			x,
			phase_label,
			ctx,
			src_order,
			deg_srcs,
			cum_deg_srcs,
		)

		exp_p_active = agg_p[iarv]
		exp_s_active = agg_s[iarv]

		concat_active = torch.cat((arv_active, exp_p_active, exp_s_active), dim=-1)
		gated_active = concat_active * self.gate(concat_active)
		out_active = self.fc_merge(gated_active)

		flat_active = isrc * N_p + iarv
		out_flat = out_active.new_zeros(N_q * N_p, self.out_dim)
		out_flat[flat_active] = out_active
		out = out_flat.view(N_q, N_p, self.out_dim)
		return out, mask_misfit_time

class SourceStationAttentionBackup(MessagePassing):
	def __init__(
		self,
		ndim_src_in,
		ndim_arv_in,
		ndim_out,
		n_latent,
		ndim_extra=1,
		n_dim_out_src=1,
		n_heads=5,
		n_hidden=30,
		kernel_sig_t=0.5,
		use_src_pred=False,
		use_dual_attention=True,
		use_phase_types=True,
		n_phases = 2,
		device="cuda",
	):
		super().__init__(node_dim=0, aggr="add")

		self.f_pick_query = nn.Sequential(
			nn.Linear(ndim_arv_in + 9, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_heads * n_latent),
		)
		self.f_pick_context = nn.Sequential(
			nn.Linear(ndim_arv_in + 9, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_heads * n_latent),
		)
		self.f_pick_values = nn.Sequential(
			nn.Linear(ndim_arv_in + 9, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, n_heads * n_latent),
		)

		if use_dual_attention:
			self.f_source_query = nn.Sequential(
				nn.Linear(ndim_arv_in + n_heads * n_latent + 9, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_heads * n_latent),
			)
			self.f_source_context = nn.Sequential(
				nn.Linear(ndim_arv_in + n_heads * n_latent + 9, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_heads * n_latent),
			)
			self.f_source_values = nn.Sequential(
				nn.Linear(ndim_arv_in + n_heads * n_latent + 9, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_heads * n_latent),
			)
			self.merge_attn = nn.Sequential(
				nn.Linear(2 * n_latent, n_hidden),
				nn.PReLU(),
				nn.Linear(n_hidden, n_latent),
			)
			nn.init.normal_(self.merge_attn[-1].weight, std=0.01)
			nn.init.zeros_(self.merge_attn[-1].bias)

			self.null_embed_src = nn.Parameter(torch.randn(1, n_heads, n_latent) * 0.02)
			self.alpha_src = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
			# self.self_dummy_src = nn.Parameter(torch.zeros(1, n_heads))
			self.self_dummy_src = nn.Parameter(torch.full((1, n_heads), 0.5))

			self.null_proj_src = nn.Sequential(
				nn.Linear(n_latent, n_latent),
				nn.PReLU(),
				nn.Linear(n_latent, n_latent),
			)

			nn.init.normal_(self.null_proj_src[-1].weight, std=1e-3)
			# nn.init.zeros_(self.null_proj_src[-1].weight)
			nn.init.zeros_(self.null_proj_src[-1].bias)


		self.proj_1 = nn.Linear(n_latent * n_heads, n_hidden)
		self.proj_2 = nn.Linear(n_hidden, ndim_out)

		if use_src_pred:
			self.proj_src_1 = nn.Linear(n_latent * n_heads, n_hidden)
			self.proj_src_2 = nn.Linear(n_hidden, n_hidden)
			self.proj_src_3 = nn.Linear(n_hidden, n_dim_out_src)
			self.proj_attn = nn.Linear(n_hidden, 1)
			self.activate_src = nn.PReLU()
			self.activate_src1 = nn.PReLU()
			self.use_src_pred = True
			self.n_dim_out_src = n_dim_out_src
			self.log_tau = nn.Parameter(torch.tensor([np.log(0.1)], dtype=torch.float32))
			self.null_src_logit = nn.Parameter(torch.zeros(1))

		else:
			self.use_src_pred = False

		self.scale = np.sqrt(n_latent)
		self.n_heads = n_heads
		self.n_latent = n_latent
		self.kernel_sig_t = kernel_sig_t

		self.self_bias = nn.Parameter(torch.zeros(1, n_heads))
		self.self_dummy = nn.Parameter(torch.zeros(1, n_heads))
		self.null_embed = nn.Parameter(torch.randn(1, n_heads, n_latent) * 0.02)

		n_dim_phase = 5
		self.n_phase_types = int(n_phases)
		self.n_phase_embed = n_dim_phase
		self.embed_phase = nn.Embedding(self.n_phase_types + 1, self.n_phase_embed)

		self.alpha = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))

		self.use_dual_attention = use_dual_attention
		self.ndim_feat = ndim_arv_in + ndim_extra
		self.use_phase_types = bool(use_phase_types)
		self.ndim_arv_in = ndim_arv_in
		self.n_phases = ndim_out

		self.null_proj = nn.Sequential(
			nn.Linear(n_latent, n_latent),
			nn.PReLU(),
			nn.Linear(n_latent, n_latent),
		)
		nn.init.zeros_(self.null_proj[-1].weight)
		nn.init.zeros_(self.null_proj[-1].bias)

		self.proj_null = nn.Sequential(
			nn.Linear(n_latent * n_heads, n_hidden),
			nn.PReLU(),
			nn.Linear(n_hidden, self.n_phases),
		)
		nn.init.zeros_(self.proj_null[-1].weight)
		nn.init.zeros_(self.proj_null[-1].bias)

		self.activate4 = nn.PReLU()
		self.device = device

	def _pack_return(self, out, null_out=None, out_src=None, return_null=False):
		if self.use_src_pred:
			return (out, null_out, out_src) if return_null else (out, out_src)
		return (out, null_out) if return_null else out

	def forward(
		self,
		stime,
		trv_src,
		locs_cart,
		arrival,
		mask_arv,
		tpick,
		ipick,
		phase_label,
		sig_p=None,
		sig_s=None,
		return_null=False,
	):
		device = arrival.device
		n_src, n_arv = len(stime), len(tpick)
		if not self.use_phase_types:
			phase_label = phase_label * 0

		sig_ref = (
			sig_s
			if sig_s is not None
			else (1.5 * sig_p if sig_p is not None else tpick.new_tensor(self.kernel_sig_t))
		)
		sig_win = 3.0 * sig_ref.reshape(()).to(tpick.dtype)
		sta = ipick.view(-1).long()
		t = tpick.view(-1)
		span = (t.max() - t.min()).clamp(min=0) + 2.0 * sig_win + 1.0
		t_pack = t + sta.to(t.dtype) * span

		# Pick-pick radius graph (computed once across all picks)
		pe = radius(t_pack.view(-1, 1), t_pack.view(-1, 1), r=float(sig_win), max_num_neighbors=13)
		pe = add_self_loops(remove_self_loops(pe)[0], num_nodes=n_arv)[0]
		pe = pe.flip(0).contiguous()

		# Active (src, pick) slots
		src_a, pick_a = torch.where(mask_arv > 0)
		n_act = int(src_a.numel())
		if n_act == 0:
			z = arrival.new_zeros(n_src, n_arv, self.n_phases)
			null_z = (1.0 - z) if return_null else None
			src_z = arrival.new_zeros(n_src, self.n_dim_out_src) if self.use_src_pred else None
			return self._pack_return(z, null_z, src_z, return_null=return_null)

		slot = torch.full((n_src, n_arv), -1, device=device, dtype=torch.long)
		slot[src_a, pick_a] = torch.arange(n_act, device=device)

		m0 = mask_arv[:, pe[0]] > 0
		m1 = mask_arv[:, pe[1]] > 0
		s_e, e_e = torch.where(m0 & m1)
		e0 = slot[s_e, pe[0, e_e]]
		e1 = slot[s_e, pe[1, e_e]]
		edges = torch.stack((e0, e1), dim=0)
		src_index = s_e
		self_link = (e0 == e1).reshape(-1, 1).float()

		# Precompute node-level travel-time features ONCE over n_act active slots
		sp = sig_p if sig_p is not None else t.new_tensor(self.kernel_sig_t)
		ss = sig_s if sig_s is not None else (1.5 * sp)

		arv_act = arrival[src_a, pick_a]
		ph_act = phase_label.view(-1)[pick_a].long()
		atime_act = t[pick_a]
		stindex_act = sta[pick_a]

		dt_p = (atime_act - (trv_src[src_a, stindex_act, 0] + stime[src_a])).reshape(-1, 1)
		dt_s = (atime_act - (trv_src[src_a, stindex_act, 1] + stime[src_a])).reshape(-1, 1)

		phase_feat = (
			self.embed_phase(ph_act.clamp(0, self.n_phase_types))
			if self.use_phase_types
			else arv_act.new_zeros((len(ph_act), self.n_phase_embed))
		)

		node_rel_act = torch.cat(
			(
				torch.exp(-torch.abs(dt_p) / sp),
				torch.tanh(dt_p / sp),
				torch.exp(-torch.abs(dt_s) / ss),
				torch.tanh(dt_s / ss),
				phase_feat, # self.embed_phase(ph_act)
			),
			dim=1,
		)  # (n_act, 9)

		null_id = n_act
		if self.use_dual_attention:
			src_dummy0 = n_act + 1 + torch.arange(n_src, device=device)
			arrival_inpt = torch.cat((arv_act, arv_act.new_zeros(1 + n_src, self.ndim_arv_in)), dim=0)
			node_rel = torch.cat((node_rel_act, node_rel_act.new_zeros(1 + n_src, 9)), dim=0)
			edge_null = torch.stack(
				(
					torch.full((n_act,), null_id, device=device, dtype=torch.long),
					torch.arange(n_act, device=device),
				),
				dim=0,
			)
			edge_ds = torch.stack((src_dummy0[src_a], torch.arange(n_act, device=device)), dim=0)
			edges = torch.cat((edges, edge_null, edge_ds), dim=1)
			src_index = torch.cat((src_index, src_a, src_a))
			self_link = torch.cat((self_link, self_link.new_zeros(2 * n_act, 1)), dim=0)
			N, M = n_act + 1 + n_src, n_act
		else:
			arrival_inpt = torch.cat((arv_act, arv_act.new_zeros(1, self.ndim_arv_in)), dim=0)
			node_rel = torch.cat((node_rel_act, node_rel_act.new_zeros(1, 9)), dim=0)
			edge_null = torch.stack(
				(
					torch.full((n_act,), null_id, device=device, dtype=torch.long),
					torch.arange(n_act, device=device),
				),
				dim=0,
			)
			edges = torch.cat((edges, edge_null), dim=1)
			src_index = torch.cat((src_index, src_a))
			self_link = torch.cat((self_link, self_link.new_zeros(n_act, 1)), dim=0)
			N, M = n_act + 1, n_act

		emb = self.propagate(
			edges.contiguous(),
			x=(arrival_inpt, arrival_inpt[:n_act]),
			node_rel=(node_rel, node_rel[:n_act]),
			sindex=src_index.long().contiguous(),
			self_link=self_link,
			num_queries=n_act,
			num_sources=n_src,
			size=(N, M),
		).view(n_act, -1)

		proj_out = self.proj_2(self.activate4(self.proj_1(emb)))
		out = proj_out.new_zeros(n_src, n_arv, self.n_phases)
		out[src_a, pick_a] = proj_out

		null_out = None
		if return_null:
			null_vals = self.proj_null(emb)
			null_out = null_vals.new_zeros(n_src, n_arv, self.n_phases)
			null_out[src_a, pick_a] = null_vals

		out_src = None
		if self.use_src_pred:
			out_src_p = self.activate_src(self.proj_src_1(emb))
			score = self.proj_attn(out_src_p).squeeze(-1)

			w = score.new_full((n_src, n_arv), float("-inf"), dtype=torch.float32)
			w[src_a, pick_a] = score.float()
			null_col = self.null_src_logit.float().expand(n_src, 1)
			w_aug = torch.cat([w, null_col], dim=1)

			n_active = mask_bool.sum(1).float().clamp(min=1.0)
			tau = (torch.exp(self.log_tau.float()) * n_active.sqrt()).clamp(min=1e-4)

			alpha_aug = torch.softmax(w_aug / tau.view(n_src, 1), dim=1).to(out_src_p.dtype)
			alpha = alpha_aug[:, :n_arv]

			buf = out_src_p.new_zeros(n_src, n_arv, out_src_p.size(-1))
			buf[src_a, pick_a] = out_src_p
			out_src = self.proj_src_3(
				self.activate_src1(self.proj_src_2((alpha.unsqueeze(-1) * buf).sum(1)))
			)

		return self._pack_return(out, null_out, out_src, return_null=return_null)


	def message(
		self,
		x_j,
		x_i,
		node_rel_j,
		node_rel_i,
		edge_index,
		index,
		sindex,
		self_link,
		num_queries,
		num_sources,
		size_i,
	):
		ifake_edge_src = edge_index[0] > num_queries
		inot_fake_src = ~ifake_edge_src

		ifake_edge = (edge_index[0] == num_queries) & inot_fake_src
		real_edge = (~ifake_edge) & inot_fake_src

		rel_t = node_rel_j[real_edge]
		rel_t1 = node_rel_i[inot_fake_src]

		x_mod = torch.cat((x_j[real_edge], rel_t), dim=1)
		queries_real_and_null = self.f_pick_query(torch.cat((x_i[inot_fake_src], rel_t1), dim=1)).view(
			-1, self.n_heads, self.n_latent
		)
		contexts_real = self.f_pick_context(x_mod).view(-1, self.n_heads, self.n_latent)
		values_real = self.f_pick_values(x_mod).view(-1, self.n_heads, self.n_latent)

		device = x_j.device
		n_edges = len(index)

		dtype = queries_real_and_null.dtype
		queries = torch.zeros(n_edges, self.n_heads, self.n_latent, device=device, dtype=dtype)
		contexts = torch.zeros(n_edges, self.n_heads, self.n_latent, device=device, dtype=contexts_real.dtype)
		values = torch.zeros(n_edges, self.n_heads, self.n_latent, device=device, dtype=values_real.dtype)

		queries[inot_fake_src] = queries_real_and_null
		contexts[real_edge] = contexts_real
		values[real_edge] = values_real

		n_fake = int(ifake_edge.sum())
		if n_fake > 0:
			null_kv = self.null_proj(self.null_embed.expand(n_fake, -1, -1))
			contexts[ifake_edge] = null_kv.to(contexts.dtype)
			values[ifake_edge] = null_kv.to(values.dtype)

		# Float32 temperature, logits, and softmax for numerical stability under bf16
		deg = degree(edge_index[1][inot_fake_src], num_nodes=size_i, dtype=torch.float32).clamp(min=1.0).detach()
		alpha_exp = torch.clamp(self.alpha.float(), min=0.2, max=1.2)
		node_temp = 1.5 + torch.log1p(deg).pow(alpha_exp)
		temp = node_temp[edge_index[1]].unsqueeze(-1)

		scores = (queries.float() * contexts.float()).sum(-1) / self.scale
		scores = scores / temp.sqrt()
		scores = scores + (self_link[:, 0] == 1).unsqueeze(-1).to(torch.float32) * self.self_bias.float()
		scores = scores + ifake_edge.unsqueeze(-1).to(torch.float32) * self.self_dummy.float()
		scores = scores.masked_fill(ifake_edge_src.unsqueeze(-1), -1e9)
		alpha = softmax(scores, index, num_nodes=size_i).to(values.dtype)

		attn_picks = alpha.unsqueeze(-1) * values
		if not self.use_dual_attention:
			return attn_picks

		rel_t2 = node_rel_i[real_edge]
		attn_slice = attn_picks.view(-1, self.n_heads * self.n_latent)[real_edge]

		x_mod_src = torch.cat((x_j[real_edge], attn_slice, rel_t), dim=1)
		queries_src_real = self.f_source_query(torch.cat((x_i[real_edge], attn_slice, rel_t2), dim=1)).view(
			-1, self.n_heads, self.n_latent
		)
		contexts_src_real = self.f_source_context(x_mod_src).view(-1, self.n_heads, self.n_latent)
		values_src_real = self.f_source_values(x_mod_src).view(-1, self.n_heads, self.n_latent)

		queries_src = torch.zeros(n_edges, self.n_heads, self.n_latent, device=device, dtype=queries_src_real.dtype)
		contexts_src = torch.zeros(n_edges, self.n_heads, self.n_latent, device=device, dtype=contexts_src_real.dtype)
		values_src = torch.zeros(n_edges, self.n_heads, self.n_latent, device=device, dtype=values_src_real.dtype)

		queries_src[real_edge] = queries_src_real
		contexts_src[real_edge] = contexts_src_real
		values_src[real_edge] = values_src_real

		n_fake_src = int(ifake_edge_src.sum())
		if n_fake_src > 0:
			null_kv = self.null_proj_src(self.null_embed_src.expand(n_fake_src, -1, -1))
			queries_src[ifake_edge_src] = null_kv.to(queries_src.dtype)
			contexts_src[ifake_edge_src] = null_kv.to(contexts_src.dtype)

		scores_src = (queries_src.float() * contexts_src.float()).sum(-1) / self.scale
		deg_src = degree(sindex, num_nodes=num_sources, dtype=torch.float32).clamp(min=1.0).detach()
		alpha_src_exp = torch.clamp(self.alpha_src.float(), min=0.2, max=1.2)
		node_temp_src = 1.5 + torch.log1p(deg_src).pow(alpha_src_exp)
		temp_src = node_temp_src[sindex].reshape(-1, 1)

		scores_src = scores_src / temp_src.sqrt()
		scores_src = scores_src + ifake_edge_src.unsqueeze(-1).to(torch.float32) * self.self_dummy_src.float()
		scores_src = scores_src.masked_fill(ifake_edge.unsqueeze(-1), -1e9)
		alpha_src = softmax(scores_src, sindex, num_nodes=num_sources).to(values_src.dtype)

		attn_src = alpha_src.unsqueeze(-1) * values_src
		merged = self.merge_attn(torch.cat((attn_picks, attn_src), dim=2))
		return (attn_picks.float() + merged.float()).to(attn_picks.dtype)





	# def set_scale_coefficients_backup(
	#     self,
	#     scale_rel,
	#     scale_time,
	#     kernel_sig_t,
	#     src_x_kernel,
	#     src_t_kernel,
	#     time_shift_range,
	#     src_z_kernel=None,
	#     depth_boost=1.0,
	#     rbest=None,
	#     mn=None,
	#     use_spherical=False,
	#     use_global=False,
	#     domain_radius_m=None,
	#     sta_to_src_ratio=0.0,
	#     use_phase_types=True,
	# ):
	#     """All spatial parameters in meters (m) and scale_time in m/s."""
	#     self.scale_rel = float(scale_rel)
	#     self.scale_time = float(scale_time)
	#     self.depth_boost = float(depth_boost)
	#     self.use_spherical = bool(use_spherical)
	#     self.src_x_kernel = float(src_x_kernel)
	#     self.src_z_kernel = float(src_z_kernel) if src_z_kernel is not None else self.src_x_kernel
	#     self.src_t_kernel = float(src_t_kernel)
	#     self.time_shift_range = float(time_shift_range)
	#     self._cached_prod_geom = None

	#     ## Set use phase types
	#     self.use_phase_types = use_phase_types
	#     self.ArrivalEmbedding.use_phase_types = use_phase_types
	#     self.Arrivals.use_phase_types = use_phase_types

	#     if rbest is not None:
	#         self.rbest.copy_(torch.as_tensor(rbest, dtype=torch.float32, device=self.device))
	#     if mn is not None:
	#         self.mn.copy_(torch.as_tensor(mn, dtype=torch.float32, device=self.device).reshape(1, 3))

	#     # Trigger high-precision k-NN for global domains or wide regional domains
	#     # (> 1.5e6 m / ~13.5 deg radius, or > 50 normalized grid units)
	#     large_span = (
	#         domain_radius_m is not None
	#         and (float(domain_radius_m) > 1.5e6 or (float(domain_radius_m) / self.scale_rel) > 50.0)
	#     )
	#     self.high_precision_knn = bool(use_global or large_span)

	#     for agg in (self.SpatialAggregation1, self.SpatialAggregation2, self.SpatialAggregation3):
	#         agg.scale_rel = self.scale_rel

	#     self.SpaceTimeAttention.set_coefficients(
	#         scale_rel=self.scale_rel,
	#         scale_time=self.scale_time,
	#         depth_boost=1.0,
	#         high_precision_knn=self.high_precision_knn,
	#     )

	#     self.ArrivalEmbedding.scale_rel = self.scale_rel
	#     self.ArrivalEmbedding.scale_time = self.scale_time
	#     self.ArrivalEmbedding.kernel_sig_t = float(kernel_sig_t)
	#     self.ArrivalEmbedding.high_precision_knn = self.high_precision_knn

	#     self.Arrivals.kernel_sig_t = float(kernel_sig_t)

	#     span_ratio = (
	#         float(domain_radius_m) / max(self.scale_rel, 1.0)
	#         if domain_radius_m is not None
	#         else 10.0
	#     )

	#     self.embedding_vector = torch.tensor(
	#         [
	#             np.log(self.scale_rel / 1e4) / 2.0,                      # centered spatial scale
	#             np.log(self.scale_time / 5e3) / 1.0,                     # centered characteristic velocity
	#             np.log(float(kernel_sig_t) / 4.0),                       # centered pick kernel width
	#             np.log(self.src_x_kernel / max(self.scale_rel, 1.0)),    # relative x-kernel
	#             np.log(self.src_z_kernel / max(self.src_x_kernel, 1.0)), # vertical anisotropy (-log depth_boost)
	#             np.log(self.src_t_kernel / 2.0),                         # centered time kernel
	#             np.log(float(time_shift_range) / 300.0) / 2.0,           # centered window duration
	#             np.log(max(span_ratio, 1.0)) / 3.0,                      # aperture size in grid units
	#             float(sta_to_src_ratio),                                 # log(sta_span / src_span)
	#             float(use_global),                                       # regional vs full-Earth
	#             float(use_phase_types),                                  # P/S phase flag
	#         ],
	#         device=self.device,
	#     ).reshape(1, -1).float()








# class GCN_Detection_Network_extended(nn.Module):
#     def __init__(
#         self,
#         ftrns1,
#         ftrns2,
#         scale_rel=1.0,
#         scale_time=True,
#         use_absolute_pos=False,
#         use_gradient_loss=False,
#         use_expanded=True,
#         use_embedding=True,
#         use_src_pred=False,
#         use_sigmoid=False,
#         attach_time=True,
#         use_absolute_offset=True,
#         use_top_k=True,
#         use_checkpoint=True,
#         trv=None,
#         k_spc_edges=None,
#         device="cuda",
#     ):
#         super().__init__()

#         # -----------------------------------------------------------------
#         # 1. Configuration & Feature Dimensions
#         # -----------------------------------------------------------------
#         self.device = device
#         self.ftrns1 = ftrns1
#         self.ftrns2 = ftrns2

#         self.scale_rel = scale_rel
#         self.scale_time = scale_time
#         self.use_absolute_pos = use_absolute_pos
#         self.use_gradient_loss = use_gradient_loss
#         self.activate_gradient_loss = False
#         self.attach_time = attach_time
#         self.use_expanded = use_expanded
#         self.use_embedding = use_embedding
#         self.use_direct_output = True
#         self.use_sigmoid = use_sigmoid
#         self.use_src_pred = use_src_pred
#         self.use_absolute_offset = use_absolute_offset
#         self.use_top_k = use_top_k
#         self.activate = lambda x: x
#         # self.trv = trv

#         # Inside __init__ (section 1):
#         self.depth_boost = 1.0
#         self.use_spherical = False
#         self.register_buffer("rbest", torch.eye(3, dtype=torch.float32), persistent=False)
#         self.register_buffer("mn", torch.zeros((1, 3), dtype=torch.float32), persistent=False)

#         embed_vector_dim = 10
#         n_dim_extra_inpt = (1 if attach_time else 0) + (7 if use_absolute_offset else 0)
#         n_dim_extra_feat = 20 if use_embedding else 0
#         agg_in_channels = 4 + n_dim_extra_inpt + n_dim_extra_feat + embed_vector_dim

#         # -----------------------------------------------------------------
#         # 2. Scale Context & Product-Graph Encoder Stack
#         # -----------------------------------------------------------------
#         # self.embed_vector = nn.Sequential(
#         #     nn.Linear(6, 30),
#         #     nn.SiLU(),
#         #     nn.Linear(30, embed_vector_dim),
#         # )


#         self.embed_vector = nn.Sequential(
#             nn.Linear(6 + 1, 30),
#             nn.SiLU(),
#             nn.Linear(30, embed_vector_dim),
#             RadialSoftClamp(r_max=2.0 * np.sqrt(embed_vector_dim)),
#         )


#         self.DataAggregation = DataAggregationExpanded(
#             in_channels=agg_in_channels,
#             out_channels=15,
#             use_absolute_pos=use_absolute_pos,
#             use_offsets=use_absolute_offset,
#             embed_dim=embed_vector_dim,
#             use_expanded=use_expanded,
#             use_top_k=use_top_k,
#             use_embedding=use_embedding,
#             use_checkpoint=use_checkpoint,
#         )

#         if self.use_absolute_offset or self.use_embedding:
#             init_gammas_sp = torch.tensor([0.1, 1.0, 5.0], dtype=torch.float32).reshape(1, 3)
#             self.log_gamma_base = nn.Parameter(torch.log(init_gammas_sp))
#             self.f_gamma = nn.Linear(embed_vector_dim, 1 + 3)

#         # -----------------------------------------------------------------
#         # 3. Source-Graph Spatial & Space-Time Backbone
#         # -----------------------------------------------------------------
#         self.Bipartite_ReadIn = BipartiteGraphOperator(30, 15)
#         self.SpatialAggregation1 = SpatialAggregation(15, 30, use_checkpoint = use_checkpoint)
#         self.SpatialAggregation2 = SpatialAggregation(30, 30, use_checkpoint = use_checkpoint)
#         self.SpatialAggregation3 = SpatialAggregation(30, 30, use_checkpoint = use_checkpoint)
#         self.SpaceTimeDirect = SpaceTimeDirect(30, 30)
#         self.SpaceTimeAttention = SpaceTimeAttention(30, 30, 8, 15)

#         if self.use_expanded:
#             self.SpatialAggregation2_expanded = SpatialAggregation(30, 30, zero_offsets = True, use_checkpoint = use_checkpoint)
#             self.gate_expanded = nn.Linear(2 * 30 + embed_vector_dim, 30)

#         self.proj_soln1 = nn.Sequential(nn.Linear(30, 30), nn.PReLU(), nn.Linear(30, 1))
#         self.proj_soln2 = nn.Sequential(nn.Linear(30, 30), nn.PReLU(), nn.Linear(30, 1))

#         # -----------------------------------------------------------------
#         # 4. Association & Arrival Readout Modules
#         # -----------------------------------------------------------------
#         self.BipartiteGraphReadOutOperator = BipartiteGraphReadOutOperator(30, 15)
#         self.DataAggregationAssociation = DataAggregationAssociation(
#             in_channels=15,
#             out_channels=15,
#             use_embedding=use_embedding,
#             use_offsets=use_absolute_offset,
#             use_checkpoint = use_checkpoint
#         )
#         self.ArrivalEmbedding = ArrivalEmbedding(
#             30, 30, trv=trv, k_spc_edges=k_spc_edges, device=device, ftrns2=ftrns2
#         )
#         self.Arrivals = SourceStationAttention(
#             30, 30, 2, 15, n_heads=3, use_src_pred=use_src_pred, device=device
#         )

#         # -----------------------------------------------------------------
#         # 5. Parameter Initialization & Device Placement
#         # -----------------------------------------------------------------
#         self._init_weights()
#         self.to(device)

#     def _init_weights(self):
#         if self.use_expanded:
#             nn.init.constant_(self.gate_expanded.bias, -2.0)

#         if self.use_absolute_offset or self.use_embedding:
#             nn.init.normal_(self.f_gamma.weight, std=0.01)
#             nn.init.zeros_(self.f_gamma.bias)

#         for fc in (self.SpaceTimeDirect.fc1, self.SpaceTimeDirect.fc2):
#             nn.init.kaiming_normal_(fc.weight, nonlinearity="leaky_relu")
#             if fc.bias is not None:
#                 nn.init.zeros_(fc.bias)

#         for proj in (self.proj_soln1, self.proj_soln2):
#             nn.init.kaiming_normal_(proj[0].weight, nonlinearity="leaky_relu")
#             if proj[0].bias is not None:
#                 nn.init.zeros_(proj[0].bias)
#             nn.init.normal_(proj[2].weight, std=0.01)
#             if proj[2].bias is not None:
#                 nn.init.zeros_(proj[2].bias)

#     def _prepare_product_inputs(
#         self,
#         Slice,
#         A_in_sta,
#         A_in_src,
#         A_src_in_sta,
#         A_sta_sta,
#         A_src_src,
#         A_prod_src_src_edge_id,
#         locs_use_cart,
#         x_temp_cuda_cart,
#         x_temp_cuda_t,
#         embed_context,
#     ):
#         """
#         Computes unique station/source edge geometry ONCE, product-node station-to-source
#         vectors for Bipartite_ReadIn, and optional 7D preconditioner features directly from
#         StaggeredSubgraphExtractor tensors (no (E_prod, D) materialization).
#         """
#         sta_dir = sta_norm_sp = sta_edge_id = None
#         src_dir = src_norm_sp = src_tm = src_norm_tm = src_edge_id = None
#         rel_pos_feat = None

#         if self.use_absolute_offset:
#             # 1. Unique station edges (~948 edges instead of 13.3M product edges)
#             sta_ei = A_sta_sta.long()
#             n_act_sta = locs_use_cart.shape[0]
#             sta_s0 = A_src_in_sta[0].long()

#             uniq_sta_key = sta_ei[0] * n_act_sta + sta_ei[1]
#             if uniq_sta_key.numel() > 1 and not torch.all(uniq_sta_key[:-1] <= uniq_sta_key[1:]):
#                 uniq_sta_key, sta_perm = torch.sort(uniq_sta_key)
#                 sta_ei = sta_ei[:, sta_perm]
#             prod_sta_key = sta_s0[A_in_sta[0].long()] * n_act_sta + sta_s0[A_in_sta[1].long()]
#             sta_edge_id = torch.searchsorted(uniq_sta_key, prod_sta_key)

#             sta_sp = (locs_use_cart[sta_ei[1]] - locs_use_cart[sta_ei[0]]) / self.scale_rel
#             sta_norm_sp = torch.linalg.vector_norm(sta_sp, dim=1, keepdim=True)
#             sta_dir = sta_sp / sta_norm_sp.clamp(min=1e-6)

#             # 2. Unique source edges (~6.5M edges instead of 31.5M product edges)
#             src_ei = A_src_src.long()
#             src_edge_id = A_prod_src_src_edge_id.long()

#             src_sp = (x_temp_cuda_cart[src_ei[1]] - x_temp_cuda_cart[src_ei[0]]) / self.scale_rel
#             src_tm = (
#                 self.scale_time * (x_temp_cuda_t[src_ei[1]] - x_temp_cuda_t[src_ei[0]]).view(-1, 1)
#             ) / self.scale_rel
#             src_norm_sp = torch.linalg.vector_norm(src_sp, dim=1, keepdim=True)
#             src_dir = src_sp / src_norm_sp.clamp(min=1e-6)
#             src_norm_tm = torch.abs(src_tm)


#         # 3. Exact station-to-source vector convention from original spatial_vals:
#         #    (x_src - x_sta) / (30 * src_x_kernel),  t_src / (10 * src_t_kernel)
#         s_idx = A_src_in_sta[0].long()
#         u_idx = A_src_in_sta[1].long()
#         pos_rel_sp = (x_temp_cuda_cart[u_idx] - locs_use_cart[s_idx]) / (30.0 * self.src_x_kernel)
#         pos_norm_sp = torch.linalg.vector_norm(pos_rel_sp, dim=1, keepdim=True)

#         # 4. Append 7D source-to-station relative features ONLY when use_embedding=True
#         if self.use_embedding:
#             pos_rel_tm = x_temp_cuda_t[u_idx].view(-1, 1) / (10.0 * self.src_t_kernel)

#             delta = self.f_gamma(embed_context)
#             alpha = 0.5 * torch.tanh(delta[:, :1])
#             residuals = 0.2 * torch.tanh(delta[:, 1:])
#             gammas = torch.exp(self.log_gamma_base[:, :3] + alpha + residuals)
#             spatial_decay = torch.exp(-1.0 * pos_norm_sp * gammas)

#             rel_pos_feat = torch.cat(
#                 (pos_rel_sp / pos_norm_sp.clamp(min=1e-6), spatial_decay, pos_rel_tm),
#                 dim=-1,
#             )  # 7D
#             Slice = torch.cat((Slice, rel_pos_feat), dim=1)

#         A_in_src_long = (
#             (A_in_src[0].long(), A_in_src[1].long())
#             if isinstance(A_in_src, (tuple, list))
#             else A_in_src.long()
#         )

#         return (
#             Slice,
#             rel_pos_feat,
#             pos_rel_sp,
#             pos_norm_sp,
#             A_in_sta.long(),
#             A_in_src_long,
#             (sta_dir, sta_norm_sp, src_dir, src_norm_sp, src_tm, src_norm_tm, sta_edge_id, src_edge_id),
#         )

#     def _encode_source_backbone(
#         self,
#         Slice,
#         Mask,
#         A_in_sta,
#         A_in_src,
#         A_sta_sta,
#         A_src_src,
#         A_prod_src_src_edge_id,
#         A_src_in_edges,
#         A_src_in_sta,
#         A_src,
#         locs_use_cart,
#         x_temp_cuda_cart,
#         x_temp_cuda_t,
#         embed_context,
#     ):
#         """
#         Shared product-graph + source-graph spatial encoding used by all forward modes.
#         """
#         n_temp = x_temp_cuda_cart.shape[0]
#         assert x_temp_cuda_cart.shape[1] == 3

#         x_temp_cuda = torch.cat(
#             (x_temp_cuda_cart, self.scale_time * x_temp_cuda_t.reshape(-1, 1)),
#             dim=1,
#         )
#         amp_inpt = Slice[:, [0, 6]] if self.use_top_k else Slice[:, :2]

#         Slice_in, rel_pos_feat, pos_rel_sp, pos_norm_sp, A_in_sta_long, A_in_src_long, geom_args = (
#             self._prepare_product_inputs(
#                 Slice=Slice,
#                 A_in_sta=A_in_sta,
#                 A_in_src=A_in_src,
#                 A_src_in_sta=A_src_in_sta,
#                 A_sta_sta=A_sta_sta,
#                 A_src_src=A_src_src,
#                 A_prod_src_src_edge_id=A_prod_src_src_edge_id,
#                 locs_use_cart=locs_use_cart,
#                 x_temp_cuda_cart=x_temp_cuda_cart,
#                 x_temp_cuda_t=x_temp_cuda_t,
#                 embed_context=embed_context,
#             )
#         )

#         x_latent, g_embed = self.DataAggregation(
#             Slice_in,
#             Mask,
#             A_in_sta_long,
#             A_in_src_long,
#             embed_context,
#             *geom_args,
#         )

#         has_expanded_src = isinstance(A_src, (tuple, list))
#         A_src_local = A_src[0] if has_expanded_src else A_src

#         readin_graph = A_src_in_edges if A_src_in_edges is not None else A_src_in_sta
#         x, support = self.Bipartite_ReadIn(
#             x_latent,
#             readin_graph,
#             Mask,
#             embed_context,
#             amp=amp_inpt,
#             num_target_nodes=n_temp,
#             diff_sp=pos_rel_sp,
#             norm_pos=pos_norm_sp,
#         )

#         src_geom = (
#             geom_args[2:6]
#             if (self.use_absolute_offset and A_src_local is A_src_src)
#             else None
#         )

#         x = self.SpatialAggregation1(
#             x, embed_context, A_src_local, x_temp_cuda, support=support, edge_geom=src_geom
#         )
#         x_local = self.SpatialAggregation2(
#             x, embed_context, A_src_local, x_temp_cuda, support=support, edge_geom=src_geom
#         )
#         if self.use_expanded and has_expanded_src:
#             x_expand = self.SpatialAggregation2_expanded(
#                 x, embed_context, A_src[1], x_temp_cuda, support=support
#             )
#             gate = torch.sigmoid(
#                 self.gate_expanded(
#                     torch.cat((x_local, x_expand, embed_context.expand(x_local.shape[0], -1)), dim=1)
#                 )
#             )
#             x = x_local + gate * x_expand
#         else:
#             x = x_local
#         x_spatial = self.SpatialAggregation3(
#             x, embed_context, A_src_local, x_temp_cuda, support=support, edge_geom=src_geom
#         )

#         return (
#             x_latent,
#             g_embed,
#             x_spatial,
#             support,
#             rel_pos_feat,
#             pos_rel_sp,
#             pos_norm_sp,
#             A_in_sta_long,
#             A_in_src_long,
#             geom_args,
#         )

#     def forward_data_aggregation(self, sub, locs_all_cart, X_3d_cart):
#         """
#         Standalone entry point to test & benchmark DataAggregationExpanded directly on `sub`
#         returned by StaggeredSubgraphExtractor.
#         """
#         embed_context = self.embed_vector(self.embedding_vector)

#         # locs_use_cart = locs_all_cart[sub["active_sta"].long()]
#         # x_temp_cuda_cart = X_3d_cart[sub["active_node_3d"].long()]
#         locs_use_warped = self._warp_cart(locs_all_cart[sub["active_sta"].long()])
#         x_temp_warped = self._warp_cart(X_3d_cart[sub["active_node_3d"].long()])
#         x_temp_cuda_t = sub["active_time_rel"]

#         Slice_in, _, _, _, A_in_sta, A_in_src, geom_args = self._prepare_product_inputs(
#             Slice=sub["sta_to_src_val"],
#             A_in_sta=sub["A_prod_sta_sta"],
#             A_in_src=sub["A_prod_src_src"],
#             A_src_in_sta=sub["A_src_in_sta"],
#             A_sta_sta=sub["A_sta_sta"],
#             A_src_src=sub["A_src_src"],
#             A_prod_src_src_edge_id=sub["A_prod_src_src_edge_id"],
#             locs_use_cart=locs_use_warped,
#             x_temp_cuda_cart=x_temp_warped,
#             x_temp_cuda_t=x_temp_cuda_t,
#             embed_context=embed_context,
#         )

#         x_latent, g_embed = self.DataAggregation(
#             Slice_in,
#             sub["sta_to_src_mask"],
#             A_in_sta,
#             A_in_src,
#             embed_context,
#             *geom_args,
#         )
#         return x_latent, g_embed

#     def forward(
#         self,
#         Slice,
#         Mask,
#         A_in_sta=None,
#         A_in_src=None,
#         A_sta_sta=None,
#         A_src_src=None,
#         A_prod_src_src_edge_id=None,
#         A_src_in_edges=None,
#         A_Lg_in_src=None,
#         A_src_in_sta=None,
#         A_src=None,
#         A_edges_p=None,
#         A_edges_s=None,
#         dt_partition=None,
#         tlatent=None,
#         tpick=None,
#         ipick=None,
#         phase_label=None,
#         locs_use_cart=None,
#         x_temp_cuda_cart=None,
#         x_temp_cuda_t=None,
#         x_query_cart=None,
#         x_query_src_cart=None,
#         t_query=None,
#         tq_sample=None,
#         trv_out_q=None,
#         return_null=True,
#         save_state=False,
#         use_cached_graph=False,
#         run_association=True,
#         n_reshape=1,
#     ):
#         """
#         Unified forward pass supporting dynamic graphs, cached fixed graphs (`use_cached_graph=True`),
#         and source-only inference without association/arrival predictions (`run_association=False`).
#         """
#         if use_cached_graph:
#             A_in_sta = self.A_in_sta
#             A_in_src = self.A_in_src
#             A_sta_sta = self.A_sta_sta
#             A_src_src = self.A_src_src
#             A_prod_src_src_edge_id = self.A_prod_src_src_edge_id
#             A_src_in_edges = self.A_src_in_edges
#             A_Lg_in_src = self.A_Lg_in_src
#             A_src_in_sta = self.A_src_in_sta
#             A_src = (self.A_src, self.Ac) if (self.use_expanded and self.Ac is not None) else self.A_src
#             tlatent = self.tlatent

#         n_line_nodes = Slice.shape[0]
#         embed_context = self.embed_vector(self.embedding_vector)

#         # # Identity near origin, smoothly saturates only for extreme OOD norms (> R_max)
#         # R_max = 5.0
#         # norm = embed_context.norm(dim=-1, keepdim=True).clamp(min=1e-6)
#         # embed_context = embed_context * (R_max * torch.tanh(norm / R_max) / norm)


#         # Warp coordinates ONCE for all spatial/4D graph edges, RBF kernels, and k-NN queries
#         locs_use_warped = self._warp_cart(locs_use_cart)
#         x_temp_warped = self._warp_cart(x_temp_cuda_cart)
#         x_query_warped = self._warp_cart(x_query_cart)
#         x_query_src_warped = self._warp_cart(x_query_src_cart)

#         # 1. Shared Product + Source Spatial Encoding (uses warped geometry)
#         (
#             x_latent,
#             g_embed,
#             x_spatial,
#             support,
#             rel_pos_feat,
#             pos_rel_sp,
#             pos_norm_sp,
#             A_in_sta_long,
#             A_in_src_long,
#             geom_args,
#         ) = self._encode_source_backbone(
#             Slice=Slice,
#             Mask=Mask,
#             A_in_sta=A_in_sta,
#             A_in_src=A_in_src,
#             A_sta_sta=A_sta_sta,
#             A_src_src=A_src_src,
#             A_prod_src_src_edge_id=A_prod_src_src_edge_id,
#             A_src_in_edges=A_src_in_edges,
#             A_src_in_sta=A_src_in_sta,
#             A_src=A_src,
#             locs_use_cart=locs_use_warped,
#             x_temp_cuda_cart=x_temp_warped,
#             x_temp_cuda_t=x_temp_cuda_t,
#             embed_context=embed_context,
#         )

#         if save_state:
#             self.set_internal_state(
#                 x_spatial, x_temp_cuda_cart, x_temp_cuda_t, support, x_temp_warped=x_temp_warped
#             )

#         # 2. Continuous Space-Time Query Readout (uses warped geometry)
#         x = self.proj_soln2(
#             self.SpaceTimeAttention(
#                 x_spatial, x_query_warped, x_temp_warped, t_query, x_temp_cuda_t, embed_context, support
#             )
#         )
#         if n_reshape > 1:
#             x = x.reshape(-1, n_reshape, 1)

#         if not run_association:
#             return [], self.activate(x)

#         # 3. Fixed-Grid Source Readout + Association & Arrival Predictions
#         if self.use_direct_output:
#             y_latent = self.SpaceTimeDirect(x_spatial, embed_context)
#         else:
#             y_latent = self.SpaceTimeAttention(
#                 x_spatial, x_temp_warped, x_temp_warped, x_temp_cuda_t, x_temp_cuda_t, embed_context, support
#             )
#         y = self.proj_soln1(y_latent)

#         mask_out = y * torch.sigmoid((y - 0.05) / 0.025)
#         if mask_out.dim() == 1:
#             mask_out = mask_out.unsqueeze(-1)

#         readout_graph = A_Lg_in_src if A_Lg_in_src is not None else A_src_in_sta
#         s, mask_out_1 = self.BipartiteGraphReadOutOperator(
#             y_latent,
#             readout_graph,
#             mask_out,
#             embed_context,
#             support,
#             num_target_nodes=n_line_nodes,
#             diff_sp=pos_rel_sp,
#             norm_pos=pos_norm_sp,
#         )

#         latent_ref = x_latent if self.use_src_pred else x_latent.detach()
#         A_in_src_slice = A_in_src_long[0] if isinstance(A_in_src_long, (tuple, list)) else A_in_src_long

#         s = self.DataAggregationAssociation(
#             s=s,
#             x_latent=latent_ref,
#             mask_out_1=mask_out_1,
#             mask=Mask,
#             A_in_sta=A_in_sta_long,
#             A_in_src=A_in_src_slice,
#             embed_context=embed_context,
#             g_embed=g_embed,
#             relative_feat=rel_pos_feat,
#             support=support,
#             source_idx=A_src_in_sta[1].long(),
#             geom_args=geom_args,
#         )

#         arv_embed, mask_arv = self.ArrivalEmbedding(
#             s,
#             x_temp_cuda_cart,
#             x_temp_cuda_t,
#             x_query_src_cart,
#             tq_sample,
#             A_src_in_sta,
#             tpick,
#             ipick,
#             phase_label,
#             locs_use_cart,
#             tlatent,
#             embed_context,
#             x_temp_warped=x_temp_warped,
#             x_query_src_warped=x_query_src_warped,
#             locs_use_warped=locs_use_warped,
#             trv_out=trv_out_q
#         )
#         sig_p, sig_s = self.ArrivalEmbedding._sig_t(embed_context)

#         arrivals_out = self.Arrivals(
#             tq_sample,
#             trv_out_q,
#             locs_use_cart,
#             arv_embed,
#             mask_arv,
#             tpick,
#             ipick,
#             phase_label,
#             sig_p=sig_p,
#             sig_s=sig_s,
#             return_null=return_null,
#         )

#         if self.use_src_pred:
#             if return_null:
#                 arv, null, src = arrivals_out
#             else:
#                 arv, src = arrivals_out
#                 null = None
#         else:
#             if return_null:
#                 arv, null = arrivals_out
#             else:
#                 arv = arrivals_out
#                 null = None
#             src = None

#         arv_p = self.activate(arv[:, :, 0].unsqueeze(-1))
#         arv_s = self.activate(arv[:, :, 1].unsqueeze(-1))

#         if return_null:
#             null_p = self.activate(null[:, :, 0].unsqueeze(-1))
#             null_s = self.activate(null[:, :, 1].unsqueeze(-1))
#             if self.use_src_pred:
#                 return self.activate(y), self.activate(x), arv_p, arv_s, null_p, null_s, self.activate(src)
#             return self.activate(y), self.activate(x), arv_p, arv_s, null_p, null_s

#         if self.use_src_pred:
#             return self.activate(y), self.activate(x), arv_p, arv_s, self.activate(src)
#         return self.activate(y), self.activate(x), arv_p, arv_s

#     # -----------------------------------------------------------------
#     # Backward-Compatible Wrappers for Existing Call Sites
#     # -----------------------------------------------------------------
#     def forward_fixed(
#         self,
#         Slice,
#         Mask,
#         tpick,
#         ipick,
#         phase_label,
#         locs_use_cart,
#         x_temp_cuda_cart,
#         x_temp_cuda_t,
#         x_query_cart,
#         x_query_src_cart,
#         t_query,
#         tq_sample,
#         trv_out_q,
#         return_null=False,
#     ):
#         return self.forward(
#             Slice=Slice,
#             Mask=Mask,
#             tpick=tpick,
#             ipick=ipick,
#             phase_label=phase_label,
#             locs_use_cart=locs_use_cart,
#             x_temp_cuda_cart=x_temp_cuda_cart,
#             x_temp_cuda_t=x_temp_cuda_t,
#             x_query_cart=x_query_cart,
#             x_query_src_cart=x_query_src_cart,
#             t_query=t_query,
#             tq_sample=tq_sample,
#             trv_out_q=trv_out_q,
#             return_null=return_null,
#             use_cached_graph=True,
#             run_association=True,
#         )

#     def forward_fixed_source(
#         self,
#         Slice,
#         Mask,
#         tpick,
#         ipick,
#         phase_label,
#         locs_use_cart,
#         x_temp_cuda_cart,
#         x_temp_cuda_t,
#         x_query_cart,
#         t_query,
#         n_reshape=1,
#         save_state=False,
#     ):
#         return self.forward(
#             Slice=Slice,
#             Mask=Mask,
#             tpick=tpick,
#             ipick=ipick,
#             phase_label=phase_label,
#             locs_use_cart=locs_use_cart,
#             x_temp_cuda_cart=x_temp_cuda_cart,
#             x_temp_cuda_t=x_temp_cuda_t,
#             x_query_cart=x_query_cart,
#             t_query=t_query,
#             save_state=save_state,
#             use_cached_graph=True,
#             run_association=False,
#             n_reshape=n_reshape,
#         )


#     def forward_subgraph(
#         self,
#         sub,
#         locs_all_cart,
#         X_3d_cart,
#         tpick,
#         ipick,
#         phase_label,
#         x_query_cart,
#         x_query_src_cart,
#         t_query,
#         tq_sample,
#         trv_out_q,
#         tlatent=None,
#         return_null=True,
#         save_state=False,
#         run_association=True,
#         use_cached_graph=False,
#         n_reshape=1,
#     ):
#         locs_use_cart = locs_all_cart[sub["active_sta"].long()]
#         x_temp_cuda_cart = X_3d_cart[sub["active_node_3d"].long()]
#         x_temp_cuda_t = sub["active_time_rel"]

#         A_in_src = (
#             (sub["A_prod_src_src"], sub["A_prod_src_src_exp"])
#             if (self.use_expanded and sub.get("A_prod_src_src_exp") is not None)
#             else sub["A_prod_src_src"]
#         )
#         A_src = (
#             (sub["A_src_src"], sub["A_src_src_exp"])
#             if (self.use_expanded and sub.get("A_src_src_exp") is not None)
#             else sub["A_src_src"]
#         )


#         if "sta_to_active" in sub and sub["sta_to_active"] is not None:
#             ipick = sub["sta_to_active"][ipick.long()]


#         return self.forward(
#             Slice=sub["sta_to_src_val"],
#             Mask=sub["sta_to_src_mask"],
#             A_in_sta=sub["A_prod_sta_sta"],
#             A_in_src=A_in_src,
#             A_sta_sta=sub["A_sta_sta"],
#             A_src_src=sub["A_src_src"],
#             A_prod_src_src_edge_id=sub["A_prod_src_src_edge_id"],
#             A_src_in_sta=sub["A_src_in_sta"],
#             A_src=A_src,
#             tlatent=tlatent if tlatent is not None else sub.get("tlatent"),
#             tpick=tpick,
#             ipick=ipick,
#             phase_label=phase_label,
#             locs_use_cart=locs_use_cart,
#             x_temp_cuda_cart=x_temp_cuda_cart,
#             x_temp_cuda_t=x_temp_cuda_t,
#             x_query_cart=x_query_cart,
#             x_query_src_cart=x_query_src_cart,
#             t_query=t_query,
#             tq_sample=tq_sample,
#             trv_out_q=trv_out_q,
#             return_null=return_null,
#             save_state=save_state,
#             use_cached_graph=use_cached_graph,
#             run_association=run_association,
#             n_reshape=n_reshape,
#         )

#   # Note on ipick: Make sure any ipick passed into forward_subgraph is already remapped to active subgraph station indices 
#   # (0 .. len(active_sta)-1)—or if ipick still indexes locs_all_cart and sub provides a station lookup 
#   # (e.g. sub["sta_to_active"]), remap via ipick = sub["sta_to_active"][ipick.long()] before passing to forward

#     def set_scale_coefficients(
#         self,
#         scale_rel,
#         scale_time,
#         kernel_sig_t,
#         src_x_kernel,
#         src_t_kernel,
#         time_shift_range,
#         src_z_kernel = None,
#         depth_boost=1.0,
#         rbest=None,
#         mn=None,
#         use_spherical=False,
#         use_global=False,
#         domain_radius_m=None,
#     ):
#         """All spatial parameters in meters (m) and scale_time in m/s."""
#         self.scale_rel = float(scale_rel)
#         self.scale_time = float(scale_time)
#         self.depth_boost = float(depth_boost)
#         self.use_spherical = bool(use_spherical)
#         self.src_x_kernel = float(src_x_kernel)
#         self.src_z_kernel = float(src_z_kernel) if src_z_kernel is not None else src_x_kernel
#         self.src_t_kernel = float(src_t_kernel)

#         if rbest is not None:
#             self.rbest.copy_(torch.as_tensor(rbest, dtype=torch.float32, device=self.device))
#         if mn is not None:
#             self.mn.copy_(torch.as_tensor(mn, dtype=torch.float32, device=self.device).reshape(1, 3))

#         # Trigger high-precision k-NN for global domains or wide regional domains
#         # (> 1.5e6 m / ~13.5 deg radius, or > 50 normalized grid units)
#         large_span = (
#             domain_radius_m is not None
#             and (float(domain_radius_m) > 1.5e6 or (float(domain_radius_m) / self.scale_rel) > 50.0)
#         )
#         self.high_precision_knn = bool(use_global or large_span)

#         for agg in (self.SpatialAggregation1, self.SpatialAggregation2, self.SpatialAggregation3):
#             agg.scale_rel = self.scale_rel

#         self.SpaceTimeAttention.set_coefficients(
#             scale_rel=self.scale_rel,
#             scale_time=self.scale_time,
#             depth_boost=1.0,
#             high_precision_knn=self.high_precision_knn,
#         )

#         self.ArrivalEmbedding.scale_rel = self.scale_rel
#         self.ArrivalEmbedding.scale_time = self.scale_time
#         self.ArrivalEmbedding.kernel_sig_t = float(kernel_sig_t)
#         self.ArrivalEmbedding.high_precision_knn = self.high_precision_knn

#         self.Arrivals.kernel_sig_t = float(kernel_sig_t)
#         self.embedding_vector = torch.tensor(
#             [
#                 np.log(self.scale_rel) / 5.0,
#                 np.log(self.scale_time) / 5.0,
#                 np.log(float(kernel_sig_t)),
#                 np.log(self.src_x_kernel) / 3.0,
#                 np.log(self.src_z_kernel) / 3.0,
#                 np.log(self.src_t_kernel),
#                 np.log(float(time_shift_range)) / 2.0,
#             ],
#             device=self.device,
#         ).reshape(1, -1).float()
#         # self.embed_context = self.embed_vector(self.embedding_vector)

#     def set_adjacencies(
#         self,
#         A_in_sta,
#         A_in_src,
#         A_sta_sta,
#         A_src_src,
#         A_prod_src_src_edge_id,
#         A_src_in_edges,
#         A_Lg_in_src,
#         A_src_in_sta,
#         A_src,
#         A_edges_p,
#         A_edges_s,
#         dt_partition,
#         tlatent,
#         pos_loc,
#         pos_src,
#     ):
#         self.A_in_sta = A_in_sta
#         self.A_in_src = A_in_src
#         self.A_sta_sta = A_sta_sta
#         self.A_src_src = A_src_src
#         self.A_prod_src_src_edge_id = A_prod_src_src_edge_id
#         self.A_src_in_edges = A_src_in_edges
#         self.A_Lg_in_src = A_Lg_in_src
#         self.A_src_in_sta = A_src_in_sta

#         if self.use_expanded and isinstance(A_src, (tuple, list)):
#             self.A_src = A_src[0]
#             self.Ac = A_src[1]
#         else:
#             self.A_src = A_src
#             self.Ac = None

#         self.A_edges_p = A_edges_p
#         self.A_edges_s = A_edges_s
#         self.dt_partition = dt_partition
#         self.tlatent = tlatent

#     def set_internal_state(self, x_spatial, x_temp_cuda_cart, x_temp_cuda_t, support, x_temp_warped=None):
#         self.x_spatial = x_spatial
#         self.x_temp_cuda_cart = x_temp_cuda_cart
#         self.x_temp_warped = x_temp_warped if x_temp_warped is not None else self._warp_cart(x_temp_cuda_cart)
#         self.x_temp_cuda_t = x_temp_cuda_t
#         self.support = support

#     def set_internal_state_queries(
#         self, s, x_spatial, x_temp_cuda_cart, x_temp_cuda_t, locs_use_cart, tlatent, support,
#         x_temp_warped=None, locs_use_warped=None,
#     ):
#         self.s = s
#         self.x_spatial = x_spatial
#         self.x_temp_cuda_cart = x_temp_cuda_cart
#         self.x_temp_warped = x_temp_warped if x_temp_warped is not None else self._warp_cart(x_temp_cuda_cart)
#         self.x_temp_cuda_t = x_temp_cuda_t
#         self.locs_use_cart = locs_use_cart
#         self.locs_use_warped = locs_use_warped if locs_use_warped is not None else self._warp_cart(locs_use_cart)
#         self.tlatent = tlatent
#         self.support = support

#     def _warp_cart(self, cart):
#         return warp_cart_ellipsoidal_torch(
#             cart,
#             rbest=self.rbest,
#             mn=self.mn,
#             depth_boost=self.depth_boost,
#             use_spherical=self.use_spherical,
#         )

#     def forward_queries(self, x_query_cart, t_query, train=False):
#         embed_context = self.embed_vector(self.embedding_vector)
#         x_query_warped = self._warp_cart(x_query_cart)
#         return self.activate(
#             self.proj_soln2(
#                 self.SpaceTimeAttention(
#                     self.x_spatial, x_query_warped, self.x_temp_warped, t_query, self.x_temp_cuda_t, embed_context, self.support
#                 )
#             )
#         )

#     def forward_src_queries(self, x_query_src_cart, tq_sample, tpick, ipick, phase_label, trv_out_q):
#         embed_context = self.embed_vector(self.embedding_vector)
#         x_query_src_warped = self._warp_cart(x_query_src_cart)
#         locs_use_warped = getattr(self, "locs_use_warped", None)
#         if locs_use_warped is None:
#             locs_use_warped = self._warp_cart(self.locs_use_cart)

#         arv_embed, mask_arv = self.ArrivalEmbedding(
#             self.s,
#             self.x_temp_cuda_cart,
#             self.x_temp_cuda_t,
#             x_query_src_cart,
#             tq_sample,
#             self.A_src_in_sta,
#             tpick,
#             ipick,
#             phase_label,
#             self.locs_use_cart,
#             self.tlatent,
#             embed_context,
#             x_temp_warped=self.x_temp_warped,
#             x_query_src_warped=x_query_src_warped,
#             locs_use_warped=locs_use_warped,
#             trv_out=trv_out_q,
#         )
#         sig_p, sig_s = self.ArrivalEmbedding._sig_t(embed_context)

#         arrivals_out = self.Arrivals(
#             tq_sample, trv_out_q, self.locs_use_cart, arv_embed, mask_arv, tpick, ipick, phase_label,
#             sig_p=sig_p, sig_s=sig_s,
#         )
#         if self.use_src_pred:
#             arv, src = arrivals_out
#             return (
#                 self.activate(arv[:, :, 0].unsqueeze(-1)),
#                 self.activate(arv[:, :, 1].unsqueeze(-1)),
#                 self.activate(src),
#             )

#         arv = arrivals_out
#         return (
#             self.activate(arv[:, :, 0].unsqueeze(-1)),
#             self.activate(arv[:, :, 1].unsqueeze(-1)),
#         )