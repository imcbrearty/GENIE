
import numpy as np
import torch
from scipy.spatial import cKDTree
import numpy as np
from matplotlib import pyplot as plt
import torch
from torch import nn, optim
import h5py
import scipy
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import pairwise_distances as pd
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.stats import gamma, beta
import time
from torch_cluster import knn
from torch_geometric.utils import remove_self_loops, subgraph
from torch_geometric.utils import to_undirected, to_networkx
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from torch_geometric.utils import degree
from torch_scatter import scatter
from numpy.matlib import repmat
import scipy.sparse as sp
import networkx as nx
import cvxpy as cp
import itertools
import pathlib
import yaml

from utils import remove_mean

# Load configuration from YAML
with open('train_config.yaml', 'r') as file:
    train_config = yaml.safe_load(file)
	
eps = train_config['kernel_sig_t']*5.0 # Use this value to set resolution for the temporal embedding grid
# scale_time = train_config['scale_time']

# class LocalMarching(MessagePassing):

#     def __init__(self, device="cpu"):
#         super(LocalMarching, self).__init__(aggr="max")  # node dim
#         self.device = device

#     def forward(
#         self,
#         srcs,
#         ftrns1,
#         tc_win=5,
#         sp_win=35e3,
#         n_steps_max=100,
#         tol=1e-12,
#         scale_depth=1.0,
#         use_directed=True,
# 		return_indices = False,
#     ):
# 		if len(srcs) == 0:
# 		    return (srcs, np.array([], dtype=int)) if return_indices else srcs
# 		if len(srcs) == 1:
# 		    return (srcs, np.array([0], dtype=int)) if return_indices else srcs

# 		with torch.no_grad():		
	
# 	        # Convert to tensor on target device
# 	        srcs_tensor = torch.tensor(srcs, dtype=torch.float32, device=self.device)
	
# 	        # 1. Coordinate calculation (identical to original scale vector logic)
# 	        scale_vec = torch.tensor(
# 	            [1.0, 1.0, scale_depth], dtype=torch.float32, device=self.device
# 	        )
# 	        xyz = (
# 	            torch.tensor(ftrns1(srcs[:, 0:3]), dtype=torch.float32, device=self.device)
# 	            * scale_vec
# 	        )
# 	        times = srcs_tensor[:, 3].view(-1, 1)
	
# 	        # 2. Replicate cKDTree dual radius queries via broadcast masking
# 	        time_mask = torch.abs(times - times.T) <= tc_win
# 	        space_mask = torch.cdist(xyz, xyz, p=2.0) <= sp_win
	
# 	        # Intersect masks (replaces the set intersection step)
# 	        combined_mask = time_mask & space_mask
# 	        edges = torch.nonzero(combined_mask).t().long().contiguous()
	
# 	        # 3. Handle directionality if requested
# 	        if use_directed:
# 	            # Matches your original logic: srcs_tensor[edges[1], -1] <= srcs_tensor[edges[0], -1]
# 	            # Assumes column -1 is the comparison weight/maxima attribute
# 				high_to_low = srcs_tensor[edges[0], -1] >= srcs_tensor[edges[1], -1]
# 	    		edges = edges[:, high_to_low]
	
# 	        # 4. Global Propagation (Bypasses NetworkX completely since this is an isolated cluster)
# 	        vals = srcs_tensor[:, 4].view(-1, 1)  # original: srcs[nodes, 4]
# 	        vals_initial = vals.clone()
	
# 	        vtol = 1e9
# 	        nt = 0
# 	        num_nodes = srcs_tensor.size(0)
	
# 			while (vtol > tol) and (nt < n_steps_max):
# 				vals0 = vals.clone()
# 				vals = self.propagate(edges, x=vals, size = (num_nodes, num_nodes))
# 				vtol = torch.max(torch.abs(vals - vals0)).item()
# 				nt += 1
	
# 	        # 5. Extract results matching your starting state mask
# 	        ip_slice = torch.where(torch.isclose(vals_initial[:, 0], vals[:, 0], rtol=tol))[
# 	            0
# 	        ]

# 		if return_indices == False:
		
#         	return srcs[ip_slice.cpu().numpy()]

# 		else:
				
#         	return srcs[ip_slice.cpu().numpy()], ip_slice.cpu().detach().numpy()


# class LocalMarching(MessagePassing):

#     def __init__(self, device="cpu"):
#         super(LocalMarching, self).__init__(aggr="max")  # node dim
#         self.device = device

#     def forward(
#         self,
#         srcs,
#         ftrns1,
#         tc_win=5,
#         sp_win=35e3,
#         n_steps_max=100,
#         tol=1e-12,
#         scale_depth=1.0,
#         use_directed=True,
#         return_indices=False,
#     ):
#         # 0. Early Exit Safeguards (Handles tuple vs array return expectations)
#         if len(srcs) == 0:
#             return (srcs, np.array([], dtype=int)) if return_indices else srcs
#         if len(srcs) == 1:
#             return (srcs, np.array([0], dtype=int)) if return_indices else srcs

#         with torch.no_grad():
#             # Convert to tensor on target device
#             srcs_tensor = torch.tensor(srcs, dtype=torch.float32, device=self.device)

#             # 1. Coordinate calculation
#             scale_vec = torch.tensor(
#                 [1.0, 1.0, scale_depth], dtype=torch.float32, device=self.device
#             )
#             xyz = (
#                 torch.tensor(ftrns1(srcs[:, 0:3]), dtype=torch.float32, device=self.device)
#                 * scale_vec
#             )
#             times = srcs_tensor[:, 3].view(-1, 1)

#             # 2. Replicate cKDTree dual radius queries via broadcast masking
#             time_mask = torch.abs(times - times.T) <= tc_win
#             space_mask = torch.cdist(xyz, xyz, p=2.0) <= sp_win

#             # Intersect masks
#             combined_mask = time_mask & space_mask
#             edges = torch.nonzero(combined_mask).t().long().contiguous()

#             # 3. Handle directionality (Peak -> Neighbor high-to-low propagation)
#             if use_directed:
#                 # Column -1 contains confidence/score. High-to-low edge direction allows
#                 # peak values to flow outward and suppress subordinate neighbors.
#                 high_to_low = srcs_tensor[edges[0], -1] >= srcs_tensor[edges[1], -1]
#                 edges = edges[:, high_to_low]

#             # 4. Global Propagation
#             vals = srcs_tensor[:, 4].view(-1, 1)  # Assuming column 4 is score/value
#             vals_initial = vals.clone()

#             vtol = 1e9
#             nt = 0
#             num_nodes = srcs_tensor.size(0)

#             while (vtol > tol) and (nt < n_steps_max):
#                 vals0 = vals.clone()
#                 vals = self.propagate(edges, x=vals, size=(num_nodes, num_nodes))
#                 vtol = torch.max(torch.abs(vals - vals0)).item()
#                 nt += 1

#             # 5. Extract retained local peak indices
#             ip_slice = torch.where(torch.isclose(vals_initial[:, 0], vals[:, 0], rtol=tol))[0]
#             ip_retained_np = ip_slice.cpu().numpy()

#             if return_indices:
#                 return srcs[ip_retained_np], ip_retained_np
#             else:
#                 return srcs[ip_retained_np]


class LocalMarching(MessagePassing):

    def __init__(self, device="cpu"):
        super(LocalMarching, self).__init__(aggr="max")
        self.device = device

    def forward(
        self,
        srcs,
        ftrns1,
        tc_win=5,
        sp_win=35e3,
        n_steps_max=100,
        tol=1e-12,
        scale_depth=1.0,
        use_directed=True,
        return_indices=False,
    ):
        # 0. Early Exit Safeguards
        if len(srcs) == 0:
            return (srcs, np.array([], dtype=int)) if return_indices else srcs
        if len(srcs) == 1:
            return (srcs, np.array([0], dtype=int)) if return_indices else srcs

        with torch.no_grad():
            srcs_tensor = torch.tensor(srcs, dtype=torch.float32, device=self.device)
            num_nodes = srcs_tensor.size(0)

            # 1. Coordinate calculation
            scale_vec = torch.tensor(
                [1.0, 1.0, scale_depth], dtype=torch.float32, device=self.device
            )
            xyz = (
                torch.tensor(ftrns1(srcs[:, 0:3]), dtype=torch.float32, device=self.device)
                * scale_vec
            )
            times = srcs_tensor[:, 3].view(-1, 1)

            # 2. Dual radius queries via broadcast masking
            time_mask = torch.abs(times - times.T) <= tc_win
            space_mask = torch.cdist(xyz, xyz, p=2.0) <= sp_win

            # Intersect masks
            combined_mask = time_mask & space_mask
            edges = torch.nonzero(combined_mask).t().long().contiguous()

            # ⚡ 3. FAST-PATH: DIRECTED GRAPH (N-Step Invariant)
            # If directed, any N >= 1 produces the exact same peaks as N=1.
            # We skip MessagePassing loops completely!
            if use_directed:
                # Flow strictly from Higher/Equal score to Lower score
                high_to_low = srcs_tensor[edges[0], -1] >= srcs_tensor[edges[1], -1]
                edges = edges[:, high_to_low]

                # Exclude self-loops (i == j) to count strictly incoming edges from neighbors
                non_self_edges = edges[:, edges[0] != edges[1]]
                
                # In-degree count of incoming messages from higher/equal neighbors
                in_degree = torch.bincount(non_self_edges[1], minlength=num_nodes)
                
                # Retain nodes with ZERO incoming non-self edges (True Local Maxima)
                ip_slice = torch.where(in_degree == 0)[0]
                ip_retained_np = ip_slice.cpu().numpy()

                if return_indices:
                    return srcs[ip_retained_np], ip_retained_np
                else:
                    return srcs[ip_retained_np]

            # 4. SLOW-PATH: UNDIRECTED GRAPH (Multi-Hop Watershed Propagation)
            # Message passing is only necessary for multi-hop undirected graph flattening.
            vals = srcs_tensor[:, 4].view(-1, 1)  # Coherence scores
            vals_initial = vals.clone()

            vtol = 1e9
            nt = 0

            while (vtol > tol) and (nt < n_steps_max):
                vals0 = vals.clone()
                vals = self.propagate(edges, x=vals, size=(num_nodes, num_nodes))
                vtol = torch.max(torch.abs(vals - vals0)).item()
                nt += 1

            # Extract retained local peak indices
            ip_slice = torch.where(torch.isclose(vals_initial[:, 0], vals[:, 0], rtol=tol))[0]
            ip_retained_np = ip_slice.cpu().numpy()

            if return_indices:
                return srcs[ip_retained_np], ip_retained_np
            else:
                return srcs[ip_retained_np]


class LocalMarching1(MessagePassing): # make equivelent version with sum operations.
	def __init__(self, device = 'cpu'):
		super(LocalMarching1, self).__init__(aggr = 'max') # node dim
		self.device = device

	## Changed dt to 5 s
	def forward(self, srcs, ftrns1, tc_win = 5, sp_win = 35e3, n_steps_max = 100, tol = 1e-12, scale_depth = 1.0, use_directed = True):

		scale_vec = np.array([1.0, 1.0, scale_depth]).reshape(1,-1) ## Use this to down-weight importance of depths
		## which are sometimes highly seperated for nearby sources, since spatial graphs are usually sparsely populated
		## along depth axis compared to horizontal axis.
		
		srcs_tensor = torch.Tensor(srcs).to(self.device)
		tree_t = cKDTree(srcs[:,3].reshape(-1,1))
		tree_x = cKDTree(ftrns1(srcs[:,0:3])*scale_vec)
		lp_t = tree_t.query_ball_point(srcs[:,3].reshape(-1,1), r = tc_win)
		lp_x = tree_x.query_ball_point(ftrns1(srcs[:,0:3])*scale_vec, r = sp_win)
		cedges = [np.array(list(set(lp_t[i]).intersection(lp_x[i]))) for i in range(len(lp_t))]
		cedges1 = np.hstack([i*np.ones(len(cedges[i])) for i in range(len(cedges))])
		edges = torch.Tensor(np.concatenate((np.hstack(cedges).reshape(1,-1), cedges1.reshape(1,-1)), axis = 0)).long().to(self.device)

		Data_obj = Data(edge_index = to_undirected(edges)) # undirected
		nx_g = to_networkx(Data_obj).to_undirected()
		lp = list(nx.connected_components(nx_g))
		clen = [len(list(lp[i])) for i in range(len(lp))]
		## Remove disconnected points with only 1 maxima.

		if use_directed == True:

			max_val = torch.where(srcs_tensor[edges[1],-1] <= srcs_tensor[edges[0],-1])[0]
			edges = edges[:,max_val]

		srcs_keep = []
		for i in range(len(lp)):
			nodes = np.sort(np.array(list(lp[i])))

			if (len(nodes) == 1):
				srcs_keep.append(nodes.reshape(-1))

			else:

				edges_need = subgraph(torch.Tensor(nodes).long().to(self.device), edges, relabel_nodes = True)[0]

				vals = torch.Tensor(srcs[nodes,4]).view(-1,1).to(self.device)
				vals_initial = torch.Tensor(srcs[nodes,4]).view(-1,1).to(self.device)
				vtol = 1e9
				nt = 0

				while (vtol > tol) and (nt < n_steps_max):
					vals0 = 1.0*vals + 0.0 # copy vals
					vals = self.propagate(edges_need, x = vals)
					vtol = abs(vals - vals0).max().item()
					nt += 1

				ip_slice = torch.where(torch.isclose(vals_initial[:,0], vals[:,0], rtol = tol) == 1)[0] ## Keep nodes with final values similar to starting values
				srcs_keep.append(nodes[ip_slice.cpu().detach().numpy()])

		if len(srcs_keep) > 0:
			srcs_keep = srcs[np.hstack(srcs_keep)]

		return srcs_keep

def extract_inputs_from_data_fixed_grids_with_phase_type(trv, locs, ind_use, arrivals, phase_labels, arrivals_tree, time_samples, x_grid, x_grid_trv, lat_range, lon_range, depth_range, max_t, training_params, graph_params, pred_params, ftrns1, ftrns2, verbose = False):

	if verbose == True:
		st = time.time()

	## Can simplify, and only focus on one network (could even re-create the correct x_grids_trv_pointers_p for specific network?)
	## This would speed up inference application

	scale_x = np.array([lat_range[1] - lat_range[0], lon_range[1] - lon_range[0], depth_range[1] - depth_range[0]]).reshape(1,-1)
	offset_x = np.array([lat_range[0], lon_range[0], depth_range[0]]).reshape(1,-1)
	n_sta = locs.shape[0]
	n_spc = x_grid.shape[0]
	locs_tensor = torch.Tensor(locs)
	# grid_select = np.random.randint(0, high = len(x_grids))
	# time_samples = np.copy(srcs[:,3])

	## Removing this concatenate step, since now passing all information with arrivals
	# arrivals = np.concatenate((arrivals, 0*np.ones((arrivals.shape[0],3))), axis = 1) # why append 0's?

	# n_sta = locs.shape[0]
	# n_spc = x_grid.shape[0]
	# n_sta_slice = len(ind_use)

	# perm_vec = -1*np.ones(locs.shape[0])
	# perm_vec[ind_use] = np.arange(len(ind_use))

	k_sta_edges, k_spc_edges, k_time_edges = graph_params
	t_win, kernel_sig_t = pred_params[0], pred_params[1]
	
	scale_vec = np.array([1,2*t_win]).reshape(1,-1)
	n_batch = len(time_samples)

	## Max_t is dependent on x_grids_trv. Else, can pass max_t as an input.
	# max_t = float(np.ceil(max([x_grids_trv[j].max() for j in range(len(x_grids_trv))])))

	# arrivals_tree = cKDTree(arrivals[:,0][:,None]) ## It might be expensive to keep re-creating this every time step
	lp = arrivals_tree.query_ball_point(time_samples.reshape(-1,1) + max_t/2.0, r = t_win + max_t/2.0) 

	lp_concat = np.hstack([np.array(list(lp[j])) for j in range(n_batch)]).astype('int')

	## It is important that arrivals_select and phase_lebels_select remain "referencing the same picks" despite some transformations that occur to them (such as sorting)
	arrivals_select = arrivals[lp_concat]
	phase_labels_select = phase_labels[lp_concat]
	tree_select = cKDTree(arrivals_select[:,0:2]*scale_vec)

	Station_indices = []
	# Grid_indices = []
	Batch_indices = []
	Sample_indices = []
	sc = 0

	ind_sta_select = np.unique(ind_use) ## Subset of locations, from total set.
	n_sta_select = len(ind_sta_select)
	
	ivec = np.vstack([i*np.ones((n_spc*len(ind_sta_select),1)) for i in range(n_batch)])
	tp1 = np.concatenate((x_grid_trv[:,ind_sta_select,0].reshape(-1,1), np.tile(ind_sta_select, n_spc).reshape(-1,1), np.repeat(np.arange(n_spc).reshape(-1,1), len(ind_sta_select), axis = 1).reshape(-1,1)), axis = 1)
	ts1 = np.concatenate((x_grid_trv[:,ind_sta_select,1].reshape(-1,1), np.tile(ind_sta_select, n_spc).reshape(-1,1), np.repeat(np.arange(n_spc).reshape(-1,1), len(ind_sta_select), axis = 1).reshape(-1,1)), axis = 1)
	Trv_subset_p = np.concatenate((np.tile(tp1, [n_batch, 1]), ivec), axis = 1)
	Trv_subset_s = np.concatenate((np.tile(ts1, [n_batch, 1]), ivec), axis = 1)
	
	## Note, this loop could be vectorized
	for i in range(n_batch):
		# i0 = np.random.randint(0, high = len(x_grids)) ## Will be fixed grid, if x_grids is length 1.
		# n_spc = x_grids[i0].shape[0]

		# Not, trv_subset_p and trv_subset_s only differ in the last entry, for all iterations of the loop.
		## In other wors, what's the point of this costly duplication of Trv_subset_p and s? Why not more
		## effectively use this data.

		# Trv_subset_p.append(np.concatenate((x_grid_trv[:,ind_sta_select,0].reshape(-1,1), np.tile(ind_sta_select, n_spc).reshape(-1,1), np.repeat(np.arange(n_spc).reshape(-1,1), len(ind_sta_select), axis = 1).reshape(-1,1), i*np.ones((n_spc*len(ind_sta_select),1))), axis = 1)) # not duplication
		# Trv_subset_s.append(np.concatenate((x_grid_trv[:,ind_sta_select,1].reshape(-1,1), np.tile(ind_sta_select, n_spc).reshape(-1,1), np.repeat(np.arange(n_spc).reshape(-1,1), len(ind_sta_select), axis = 1).reshape(-1,1), i*np.ones((n_spc*len(ind_sta_select),1))), axis = 1)) # not duplication
		Station_indices.append(ind_sta_select) # record subsets used
		Batch_indices.append(i*np.ones(len(ind_sta_select)*n_spc))
		# Grid_indices.append(i0)
		Sample_indices.append(np.arange(len(ind_sta_select)*n_spc) + sc)
		sc += len(Sample_indices[-1])

	# sc += len(Sample_indices[-1])
	# Trv_subset_p = np.vstack(Trv_subset_p)
	# Trv_subset_s = np.vstack(Trv_subset_s)
	Batch_indices = np.hstack(Batch_indices)

	offset_per_batch = 1.5*max_t
	offset_per_station = 1.5*n_batch*offset_per_batch

	arrivals_offset = np.hstack([-time_samples[i] + i*offset_per_batch + offset_per_station*arrivals[lp[i],1] for i in range(n_batch)]) ## Actually, make disjoint, both in station axis, and in batch number.
	one_vec = np.concatenate((np.ones(1), np.zeros(4)), axis = 0).reshape(1,-1)
	arrivals_select = np.vstack([arrivals[lp[i]] for i in range(n_batch)]) + arrivals_offset.reshape(-1,1)*one_vec
	n_arvs = arrivals_select.shape[0]

	## It is important that arrivals_select and phase_lebels_select remain "referencing the same picks" despite some transformations that occur to them (such as sorting)
	iargsort = np.argsort(arrivals_select[:,0])
	arrivals_select = arrivals_select[iargsort]
	phase_labels_select = phase_labels_select[iargsort]

	## If len(arrivals_select) == 0, this breaks. However, if len(arrivals_select) == 0; then clearly there is no data here...

	query_time_p = Trv_subset_p[:,0] + Batch_indices*offset_per_batch + Trv_subset_p[:,1]*offset_per_station
	query_time_s = Trv_subset_s[:,0] + Batch_indices*offset_per_batch + Trv_subset_s[:,1]*offset_per_station

	ip_p = np.searchsorted(arrivals_select[:,0], query_time_p)
	ip_s = np.searchsorted(arrivals_select[:,0], query_time_s)

	ip_p_pad = ip_p.reshape(-1,1) + np.array([-1,0]).reshape(1,-1) # np.array([-1,0,1]).reshape(1,-1), third digit, unnecessary.
	ip_s_pad = ip_s.reshape(-1,1) + np.array([-1,0]).reshape(1,-1) 
	ip_p_pad = np.minimum(np.maximum(ip_p_pad, 0), n_arvs - 1) 
	ip_s_pad = np.minimum(np.maximum(ip_s_pad, 0), n_arvs - 1)

	if len(arrivals_select) > 0:
		## See how much we can "skip", when len(arrivals_select) == 0. 
		rel_t_p = abs(query_time_p[:, np.newaxis] - arrivals_select[ip_p_pad, 0]).min(1) ## To do neighborhood version, can extend this to collect neighborhoods of points linked.
		rel_t_s = abs(query_time_s[:, np.newaxis] - arrivals_select[ip_s_pad, 0]).min(1)
	
	iwhere_p = np.where(phase_labels_select == 0)[0]
	iwhere_s = np.where(phase_labels_select == 1)[0]
	n_arvs_p = len(iwhere_p)
	n_arvs_s = len(iwhere_s)

	if len(iwhere_p) > 0:
		ip_p1 = np.searchsorted(arrivals_select[iwhere_p,0], query_time_p)
		ip_p1_pad = ip_p1.reshape(-1,1) + np.array([-1,0]).reshape(1,-1) # np.array([-1,0,1]).reshape(1,-1), third digit, unnecessary.
		ip_p1_pad = np.minimum(np.maximum(ip_p1_pad, 0), n_arvs_p - 1) 
		rel_t_p1 = abs(query_time_p[:, np.newaxis] - arrivals_select[iwhere_p[ip_p1_pad], 0]).min(1) ## To do neighborhood version, can extend this to collect neighborhoods of points linked.

	if len(iwhere_s) > 0:
		ip_s1 = np.searchsorted(arrivals_select[iwhere_s,0], query_time_s)
		ip_s1_pad = ip_s1.reshape(-1,1) + np.array([-1,0]).reshape(1,-1) 
		ip_s1_pad = np.minimum(np.maximum(ip_s1_pad, 0), n_arvs_s - 1)
		rel_t_s1 = abs(query_time_s[:, np.newaxis] - arrivals_select[iwhere_s[ip_s1_pad], 0]).min(1)

	# kernel_sig_t = 5.0 # Can speed up by only using matches.
	# k_sta_edges = 8
	# k_spc_edges = 15
	# k_time_edges = 10 ## Make sure is same as in train_regional_GNN.py
	time_vec_slice = np.arange(k_time_edges)

	# X_fixed = [] # fixed
	# X_query = [] # fixed
	# Locs = [] # fixed
	# Trv_out = [] # fixed

	Inpts = [] # duplicate
	Masks = [] # duplicate
	lp_times = [] # duplicate
	lp_stations = [] # duplicate
	lp_phases = [] # duplicate
	lp_meta = [] # duplicate
	# lp_srcs = [] # duplicate

	thresh_mask = 0.01
	for i in range(n_batch):
		# Create inputs and mask
		# grid_select = Grid_indices[i]
		ind_select = Sample_indices[i]
		sta_select = Station_indices[i]
		n_spc = x_grid.shape[0]
		n_sta_slice = len(sta_select)

		inpt = np.zeros((x_grid.shape[0], n_sta, 4)) # Could make this smaller (on the subset of stations), to begin with.
		if len(arrivals_select) > 0:
			inpt[Trv_subset_p[ind_select,2].astype('int'), Trv_subset_p[ind_select,1].astype('int'), 0] = np.exp(-0.5*(rel_t_p[ind_select]**2)/(kernel_sig_t**2))
			inpt[Trv_subset_s[ind_select,2].astype('int'), Trv_subset_s[ind_select,1].astype('int'), 1] = np.exp(-0.5*(rel_t_s[ind_select]**2)/(kernel_sig_t**2))

		if len(iwhere_p) > 0:
			inpt[Trv_subset_p[ind_select,2].astype('int'), Trv_subset_p[ind_select,1].astype('int'), 2] = np.exp(-0.5*(rel_t_p1[ind_select]**2)/(kernel_sig_t**2))
		
		if len(iwhere_s) > 0:  
			inpt[Trv_subset_s[ind_select,2].astype('int'), Trv_subset_s[ind_select,1].astype('int'), 3] = np.exp(-0.5*(rel_t_s1[ind_select]**2)/(kernel_sig_t**2))

		trv_out = x_grid_trv[:,sta_select,:] ## Subsetting, into sliced indices.

		## Note adding reshape here, rather than down-stream.
		Inpts.append(inpt[:,sta_select,:].reshape(-1,4)) # sub-select, subset of stations.
		Masks.append((1.0*(inpt[:,sta_select,:] > thresh_mask)).reshape(-1,4))

		## Assemble pick datasets
		perm_vec = -1*np.ones(n_sta)
		perm_vec[sta_select] = np.arange(len(sta_select))
		meta = arrivals[lp[i],:]
		phase_vals = phase_labels[lp[i]]
		times = meta[:,0]
		indices = perm_vec[meta[:,1].astype('int')]
		ineed = np.where(indices > -1)[0]
		times = times[ineed] ## Overwrite, now. Double check if this is ok.
		indices = indices[ineed]
		phase_vals = phase_vals[ineed]
		meta = meta[ineed]	

		# ind_src_unique = np.unique(meta[meta[:,2] > -1.0,2]).astype('int') # ignore -1.0 entries.
		lex_sort = np.lexsort((times, indices)) ## Make sure lexsort doesn't cause any problems
		lp_times.append(times[lex_sort] - time_samples[i])
		lp_stations.append(indices[lex_sort])
		lp_phases.append(phase_vals[lex_sort])
		lp_meta.append(meta[lex_sort]) # final index of meta points into 
		# lp_srcs.append(src_subset)

	# Trv_out.append(trv_out)
	# Locs.append(locs[sta_select])
	# X_fixed.append(x_grid)

	# assert(A_edges_time_p.max() < n_spc*n_sta_slice) ## Can remove these, after a bit of testing.
	# assert(A_edges_time_s.max() < n_spc*n_sta_slice)

	if verbose == True:
		print('batch gen time took %0.2f'%(time.time() - st))

	return [Inpts, Masks], [lp_times, lp_stations, lp_phases, lp_meta] ## Can return data, or, merge this with the update-loss compute, itself (to save read-write time into arrays..)

# def extract_input_from_data_backup(trv, P, t0, ind_use, locs, x_grid, trv_times = None, max_t = 300.0, kernel_sig_t = 5.0, dt = 0.2, batch_grids = False, use_asserts = True, verbose = False, return_embedding = False, device = 'cpu'): ## pred_params[1]

# 	## Travel time calculator
# 	## Picks
# 	## Sample origin time (not yet batched)
# 	## Set of indices in P[:,1] to actually use (e.g., ind_use specifies locs_use, while P[:,1] are absolute indices)
# 	## Station locations (absolute set)
# 	## Sampling grid

# 	if verbose == True:
# 		st_start = time.time()

# 	# if len(t0) == 1:
# 	# 	t0 = float(t0)

# 	ineed = np.where((P[:,0] > (t0 - 3.0*kernel_sig_t))*(P[:,0] < (t0 + max_t + 3.0*kernel_sig_t)))[0]
# 	P_slice = np.copy(P[ineed])

# 	## Find pick indices with stations in desired subset (note could do this after the next query instead)
# 	tree = cKDTree(ind_use.reshape(-1,1))
# 	dist = tree.query(P_slice[:,[1]])[0]
# 	P_slice = P_slice[np.where(dist == 0)[0]]

# 	## Make normal perm_vec, for absolute index writing at output
# 	perm_vec = -1*np.ones(locs.shape[0]).astype('int')
# 	perm_vec[ind_use] = np.arange(len(ind_use))

# 	## Make subset of perm_vec, for efficient indexing inside of function
# 	ind_unique = np.sort(np.unique(P_slice[:,1]).astype('int'))
# 	perm_vec_slice = -1*np.ones(locs.shape[0]).astype('int')
# 	perm_vec_slice[ind_unique] = np.arange(len(ind_unique))

# 	perm_vec_inverse = -1*np.ones(len(ind_unique)).astype('int')
# 	perm_vec_inverse[np.arange(len(ind_unique))] = perm_vec[ind_unique] ## Map the subset of indices to their "ordered" index in terms of ind_use

# 	n_sta_unique = len(ind_unique)
# 	P_ind_perm = perm_vec_slice[P_slice[:,1].astype('int')]

# 	t_offset = 3.0*kernel_sig_t
# 	# int_offset = int(np.ceil(t_offset/dt))
# 	abs_time_ref = np.arange(t0 - t_offset, t0 + max_t + t_offset + dt, dt)
# 	## Note: Pick times of t0, should be mapped to indices of int_offset.

# 	n_time_series = len(abs_time_ref) # int((3*kernel_sig_t + 3*kernel_sig_t + max_t)/dt)
# 	# time_series = np.zeros((2, n_time_series*n_sta_unique)) ## phase type by number stations x time series
# 	## Note: shape is number_phases x (time_series * num_stations)

# 	ifind_p = np.where(P_slice[:,4] == 0)[0]
# 	ifind_s = np.where(P_slice[:,4] == 1)[0]
# 	if use_asserts == True:
# 		assert((len(ifind_p) + len(ifind_s)) == len(P_slice)) ## Otherwise, one of the phase types is neither P or S

# 	## Each pick is mapped to to it's nearest indicy plus +/- those within 3*kernel_sig_t/dt
# 	# nearest_index = ((P_slice[:,0] - t0)/dt).astype('int') + int_offset + P_ind_perm*n_time_series ## Offset for stations and the time window buffer
# 	nearest_index_p = ((P_slice[ifind_p,0] - abs_time_ref[0])/dt).astype('int') # + int_offset # + P_ind_perm[ifind_p]*n_time_series ## Offset for stations and the time window buffer
# 	nearest_index_s = ((P_slice[ifind_s,0] - abs_time_ref[0])/dt).astype('int') # + int_offset # + P_ind_perm[ifind_s]*n_time_series ## Offset for stations and the time window buffer
# 	## For each station this should map picks at time t0 to indices unique_station_index*n_time_series + int_offset
# 	## Note: add offset to the above when finding absolute write indices (these are only time indices)

# 	num_index_extra = np.ceil(3*kernel_sig_t/dt)
# 	vec_repeat = np.arange(-num_index_extra, num_index_extra + 1).astype('int')
# 	n_repeat = len(vec_repeat)

# 	## Make sure to zero out feature value of station traces at first and last index, so that overflow values writing to these edges are ignored
# 	indices_p = np.minimum(np.maximum(0, nearest_index_p.reshape(-1,1) + vec_repeat.reshape(1,-1)), n_time_series - 1) ## Broadcasting
# 	indices_s = np.minimum(np.maximum(0, nearest_index_s.reshape(-1,1) + vec_repeat.reshape(1,-1)), n_time_series - 1) ## Broadcasting

# 	time_vals_p = P_slice[ifind_p,0].reshape(-1,1).repeat(n_repeat, axis = 1) - abs_time_ref[indices_p]
# 	time_vals_s = P_slice[ifind_s,0].reshape(-1,1).repeat(n_repeat, axis = 1) - abs_time_ref[indices_s]
# 	feat_val_p = np.exp(-0.5*(time_vals_p**2)/(kernel_sig_t**2))
# 	feat_val_s = np.exp(-0.5*(time_vals_s**2)/(kernel_sig_t**2))
# 	## Note: could concatenate sign offsets

# 	## Input feature is the time of pick
# 	## Edges point to the indices it can "influence"
# 	## Message passing can determine the feature value.
	
# 	write_indices_p = (indices_p + P_ind_perm[ifind_p].reshape(-1,1)*n_time_series).reshape(-1)
# 	write_indices_s = (indices_s + P_ind_perm[ifind_s].reshape(-1,1)*n_time_series).reshape(-1)

# 	vals_p = feat_val_p.reshape(-1)
# 	vals_s = feat_val_s.reshape(-1)

# 	embed_p = scatter(torch.Tensor(vals_p).to(device), torch.Tensor(write_indices_p).long().to(device), dim = 0, dim_size = n_time_series*n_sta_unique, reduce = 'max')
# 	embed_s = scatter(torch.Tensor(vals_s).to(device), torch.Tensor(write_indices_s).long().to(device), dim = 0, dim_size = n_time_series*n_sta_unique, reduce = 'max')
# 	embed_p[torch.arange(n_sta_unique).to(device)*n_time_series] = 0.0 ## Set overflow values on edges to zero
# 	embed_s[torch.arange(n_sta_unique).to(device)*n_time_series] = 0.0 ## Set overflow values on edges to zero
# 	embed_p[torch.arange(n_sta_unique).to(device)*n_time_series + n_time_series - 1] = 0.0 ## Set overflow values on edges to zero
# 	embed_s[torch.arange(n_sta_unique).to(device)*n_time_series + n_time_series - 1] = 0.0 ## Set overflow values on edges to zero
# 	embed = torch.cat((embed_p.reshape(1,-1), embed_s.reshape(1,-1)), dim = 0).max(0)[0] ## Either phase type trace
# 	## Note: does sum reduction produce the stacked nearest neighbors of picks?

# 	if return_embedding == True:
# 		return embed_p, embed_s, ind_unique, abs_time_ref, n_time_series, n_sta_unique ## Return temporal embedding per active station trace
	
# 	if batch_grids == True:

# 		error('Not implemented')

# 	else:

# 		sta_ind_vec = np.arange(n_sta_unique).reshape(1,-1).repeat(x_grid.shape[0], axis = 0)
# 		src_ind_vec = np.arange(x_grid.shape[0]).reshape(-1,1).repeat(n_sta_unique, axis = 1) ## Does this need to be for all stations in "ind_use" (not just the subset in ind_unique)?
# 		sta_ind_vec_abs = perm_vec_inverse[sta_ind_vec] # perm_vec_inverse[sta_ind_vec]

# 		# src_ind_vec = np.arange(x_grid.shape[0]).reshape(-1,1).repeat(len(ind_use), axis = 1)

# 		## Find sampling times for all grid nodes
# 		if trv_times is None:
# 			## Compute theoretical travel times
# 			## Note: this shouldn't be able to roll over the indices, since the window is buffered with max_t and kernel_sig_t.
# 			trv_out_ind = ((trv(torch.Tensor(locs[ind_unique]).to(device), torch.Tensor(x_grid).to(device)).cpu().detach().numpy() + t0 - abs_time_ref[0])/dt).astype('int') ## Referenced to time since start of window

# 		else:
# 			## Assume trv_times is the absolute theoretical travel times from x_grid to locs
# 			trv_out_ind = ((trv_times[:,ind_unique,:] + t0 - abs_time_ref[0])/dt).astype('int')

# 		trv_read_ind_p = (trv_out_ind[:,:,0] + sta_ind_vec*n_time_series).reshape(-1)
# 		trv_read_ind_s = (trv_out_ind[:,:,1] + sta_ind_vec*n_time_series).reshape(-1)
# 		## Need to reshape; need to make sure reshaping preserved correct order for Cartesian product
# 		val_embed_p = embed[trv_read_ind_p] ## P waves accessing all picks
# 		val_embed_s = embed[trv_read_ind_s] ## S waves accessing all picks
# 		val_embed_p1 = embed_p[trv_read_ind_p] ## P waves accessing P labeled picks
# 		val_embed_s1 = embed_s[trv_read_ind_s] ## S waves accessing S labeled picks

# 		write_indices = torch.Tensor((src_ind_vec*len(ind_use) + sta_ind_vec_abs).reshape(-1)).long().to(device)
# 		if use_asserts == True:
# 			if len(write_indices) > 0:
# 				assert(write_indices.min() > -1)
# 				assert(write_indices.max() < len(ind_use)*x_grid.shape[0]) ## The indices should be smaller than the "full" cartesian product graph
# 				assert(len(np.unique(write_indices.cpu().detach().numpy())) == len(write_indices))

# 		thresh_mask = 0.01
# 		val_embed = torch.cat((val_embed_p.reshape(-1,1), val_embed_s.reshape(-1,1), val_embed_p1.reshape(-1,1), val_embed_s1.reshape(-1,1)), dim = 1)
# 		Inpts = [scatter(val_embed, write_indices, dim = 0, dim_size = len(ind_use)*x_grid.shape[0], reduce = 'sum')] ## Sum should not exceed original values. This should be onto
# 		Masks = [1.0*(Inpts[-1] > thresh_mask)] ## Putting into lists for consistency with batching
# 		# Inpts = [Inpt]
# 		# Masks = [Mask]

# 	## t0 are the sampling times
# 	# if isinstance(t0, float) or isinstance(t0, int):
# 	# 	t0 = [t0]

# 	lp_times, lp_stations, lp_phases, lp_meta = extract_pick_inputs_from_data(P_slice, locs, ind_use, t0, max_t, use_batch = False, verbose = False)

# 	if verbose == True:
# 		print('batch gen time took %0.2f'%(time.time() - st_start))		

# 	return [Inpts, Masks], [lp_times, lp_stations, lp_phases, lp_meta]

def extract_input_from_data(trv_pairwise, P, t0, ind_use, locs, x_grid, A_src_in_sta, trv_times = None, max_t = 300.0, min_t = 0.0, kernel_sig_t = 5.0, dt = 0.2, batch_grids = False, use_asserts = True, verbose = False, use_sign_input = False, return_embedding = False, device = 'cpu'): ## pred_params[1]

	## Travel time calculator
	## Picks
	## Sample origin time (not yet batched)
	## Set of indices in P[:,1] to actually use (e.g., ind_use specifies locs_use, while P[:,1] are absolute indices)
	## Station locations (absolute set)
	## Sampling grid

	if verbose == True:
		st_start = time.time()

	# if len(t0) == 1:
	# 	t0 = float(t0)

	# ineed = np.where((P[:,0] > (t0 - 3.0*kernel_sig_t))*(P[:,0] < (t0 + max_t + 3.0*kernel_sig_t)))[0]
	ineed = np.where((P[:,0] > (t0 + min_t - 2.0*kernel_sig_t))*(P[:,0] < (t0 + max_t + 2.0*kernel_sig_t)))[0] #
	P_slice = np.copy(P[ineed])

	## Find pick indices with stations in desired subset (note could do this after the next query instead)
	tree = cKDTree(ind_use.reshape(-1,1))
	dist = tree.query(P_slice[:,[1]])[0]
	P_slice = P_slice[np.where(dist == 0)[0]]

	## Make normal perm_vec, for absolute index writing at output
	perm_vec = -1*np.ones(locs.shape[0]).astype('int')
	perm_vec[ind_use] = np.arange(len(ind_use))

	## Make subset of perm_vec, for efficient indexing inside of function
	ind_unique = np.sort(np.unique(P_slice[:,1]).astype('int'))
	perm_vec_slice = -1*np.ones(locs.shape[0]).astype('int')
	perm_vec_slice[ind_unique] = np.arange(len(ind_unique))

	perm_vec_inverse = -1*np.ones(len(ind_unique)).astype('int')
	perm_vec_inverse[np.arange(len(ind_unique))] = perm_vec[ind_unique] ## Map the subset of indices to their "ordered" index in terms of ind_use

	n_sta_unique = len(ind_unique)
	P_ind_perm = perm_vec_slice[P_slice[:,1].astype('int')]

	t_offset = 3.0*kernel_sig_t
	# int_offset = int(np.ceil(t_offset/dt))
	abs_time_ref = np.arange(t0 + min_t - t_offset, t0 + max_t + t_offset + dt, dt)
	## Note: Pick times of t0, should be mapped to indices of int_offset.

	n_time_series = len(abs_time_ref) # int((3*kernel_sig_t + 3*kernel_sig_t + max_t)/dt)
	# time_series = np.zeros((2, n_time_series*n_sta_unique)) ## phase type by number stations x time series
	## Note: shape is number_phases x (time_series * num_stations)

	ifind_p = np.where(P_slice[:,4] == 0)[0]
	ifind_s = np.where(P_slice[:,4] == 1)[0]
	if use_asserts == True:
		assert((len(ifind_p) + len(ifind_s)) == len(P_slice)) ## Otherwise, one of the phase types is neither P or S

	## Each pick is mapped to to it's nearest indicy plus +/- those within 3*kernel_sig_t/dt
	# nearest_index = ((P_slice[:,0] - t0)/dt).astype('int') + int_offset + P_ind_perm*n_time_series ## Offset for stations and the time window buffer
	nearest_index_p = ((P_slice[ifind_p,0] - abs_time_ref[0])/dt).astype('int') # + int_offset # + P_ind_perm[ifind_p]*n_time_series ## Offset for stations and the time window buffer
	nearest_index_s = ((P_slice[ifind_s,0] - abs_time_ref[0])/dt).astype('int') # + int_offset # + P_ind_perm[ifind_s]*n_time_series ## Offset for stations and the time window buffer
	## For each station this should map picks at time t0 to indices unique_station_index*n_time_series + int_offset
	## Note: add offset to the above when finding absolute write indices (these are only time indices)

	num_index_extra = np.ceil(3*kernel_sig_t/dt)
	vec_repeat = np.arange(-num_index_extra, num_index_extra + 1).astype('int')
	n_repeat = len(vec_repeat)

	## Previous approach
	## Make sure to zero out feature value of station traces at first and last index, so that overflow values writing to these edges are ignored
	# indices_p = np.minimum(np.maximum(0, nearest_index_p.reshape(-1,1) + vec_repeat.reshape(1,-1)), n_time_series - 1) ## Broadcasting
	# indices_s = np.minimum(np.maximum(0, nearest_index_s.reshape(-1,1) + vec_repeat.reshape(1,-1)), n_time_series - 1) ## Broadcasting

	# time_vals_p = P_slice[ifind_p,0].reshape(-1,1).repeat(n_repeat, axis = 1) - abs_time_ref[indices_p]
	# time_vals_s = P_slice[ifind_s,0].reshape(-1,1).repeat(n_repeat, axis = 1) - abs_time_ref[indices_s]
	# feat_val_p = np.exp(-0.5*(time_vals_p**2)/(kernel_sig_t**2))
	# feat_val_s = np.exp(-0.5*(time_vals_s**2)/(kernel_sig_t**2))


	indices_p = nearest_index_p.reshape(-1,1) + vec_repeat.reshape(1,-1) ## Broadcasting
	indices_s = nearest_index_s.reshape(-1,1) + vec_repeat.reshape(1,-1) ## Broadcasting

	imask_p = (indices_p >= 0)*(indices_p < n_time_series)
	imask_s = (indices_s >= 0)*(indices_s < n_time_series)

	indices_p = np.minimum(np.maximum(0, indices_p), n_time_series - 1) ## Broadcasting
	indices_s = np.minimum(np.maximum(0, indices_s), n_time_series - 1) ## Broadcasting

	time_vals_p = P_slice[ifind_p,0].reshape(-1,1).repeat(n_repeat, axis = 1) - abs_time_ref[indices_p]
	time_vals_s = P_slice[ifind_s,0].reshape(-1,1).repeat(n_repeat, axis = 1) - abs_time_ref[indices_s]
	vals_p = (imask_p*np.exp(-0.5*(time_vals_p**2)/(kernel_sig_t**2))).reshape(-1) # feat_val_p
	vals_s = (imask_s*np.exp(-0.5*(time_vals_s**2)/(kernel_sig_t**2))).reshape(-1) # feat_val_s
	## Note: could concatenate sign offsets
	
	
	## Note: could concatenate sign offsets

	## Input feature is the time of pick
	## Edges point to the indices it can "influence"
	## Message passing can determine the feature value.
	
	write_indices_p = (indices_p + P_ind_perm[ifind_p].reshape(-1,1)*n_time_series).reshape(-1)
	write_indices_s = (indices_s + P_ind_perm[ifind_s].reshape(-1,1)*n_time_series).reshape(-1)

	# vals_p = feat_val_p.reshape(-1)
	# vals_s = feat_val_s.reshape(-1)

	embed_p = scatter(torch.Tensor(vals_p).to(device), torch.Tensor(write_indices_p).long().to(device), dim = 0, dim_size = n_time_series*n_sta_unique, reduce = 'max')
	embed_s = scatter(torch.Tensor(vals_s).to(device), torch.Tensor(write_indices_s).long().to(device), dim = 0, dim_size = n_time_series*n_sta_unique, reduce = 'max')
	embed_p[torch.arange(n_sta_unique).to(device)*n_time_series] = 0.0 ## Set overflow values on edges to zero
	embed_s[torch.arange(n_sta_unique).to(device)*n_time_series] = 0.0 ## Set overflow values on edges to zero
	embed_p[torch.arange(n_sta_unique).to(device)*n_time_series + n_time_series - 1] = 0.0 ## Set overflow values on edges to zero
	embed_s[torch.arange(n_sta_unique).to(device)*n_time_series + n_time_series - 1] = 0.0 ## Set overflow values on edges to zero
	embed = torch.cat((embed_p.reshape(1,-1), embed_s.reshape(1,-1)), dim = 0).max(0)[0] ## Either phase type trace
	## Note: does sum reduction produce the stacked nearest neighbors of picks?

	if return_embedding == True:
		return embed_p, embed_s, ind_unique, abs_time_ref, n_time_series, n_sta_unique ## Return temporal embedding per active station trace
	
	if batch_grids == True:

		error('Not implemented')

	else:

		
		## Makes perm vec to map ind into unique ind
		perm_vec = (-1*np.ones(len(locs))).astype('int')
		d = cKDTree(ind_unique.reshape(-1,1)).query(ind_use.reshape(-1,1))
		d_where = np.where(d[0] == 0)[0]
		perm_vec[d_where] = d[1][d_where]
		A_src_in_sta_proj = perm_vec[A_src_in_sta[0]]
		ifind = np.where(A_src_in_sta_proj > -1)[0]


		## Find sampling times for all grid nodes
		if trv_times is None:

			trv_out_ind = ((trv_pairwise(torch.Tensor(locs[ind_use]).to(device)[A_src_in_sta[0][ifind]], torch.Tensor(x_grid).to(device)[A_src_in_sta[1][ifind]]).cpu().detach().numpy() + t0 - abs_time_ref[0])/dt).astype('int') ## Referenced to time since start of window


		else:
			## Assume trv_times is the absolute theoretical travel times from x_grid to locs
			trv_out_ind = ((trv_times[A_src_in_sta[1][ifind], ind_use[A_src_in_sta[0][ifind]],:] + t0 - abs_time_ref[0])/dt).astype('int')


		trv_read_ind_p = (trv_out_ind[:,0] + A_src_in_sta_proj[ifind]*n_time_series).reshape(-1)
		trv_read_ind_s = (trv_out_ind[:,1] + A_src_in_sta_proj[ifind]*n_time_series).reshape(-1)
		## Need to reshape; need to make sure reshaping preserved correct order for Cartesian product
		val_embed_p = embed[trv_read_ind_p] ## P waves accessing all picks
		val_embed_s = embed[trv_read_ind_s] ## S waves accessing all picks
		val_embed_p1 = embed_p[trv_read_ind_p] ## P waves accessing P labeled picks
		val_embed_s1 = embed_s[trv_read_ind_s] ## S waves accessing S labeled picks

		if use_sign_input == True: ## Note, for differences, should account for the different windows
			val_embed_p = val_embed_p*torch.sign(-1.0*torch.diff(embed, append = embed[[-1]] + (embed[[-1]] - embed[[-2]]), dim = 0))[trv_read_ind_p] ## Pointwise multiply by slope of embedding
			val_embed_s = val_embed_s*torch.sign(-1.0*torch.diff(embed, append = embed[[-1]] + (embed[[-1]] - embed[[-2]]), dim = 0))[trv_read_ind_s] ## Pointwise multiply by slope of embedding
			val_embed_p1 = val_embed_p1*torch.sign(-1.0*torch.diff(embed_p, append = embed_p[[-1]] + (embed_p[[-1]] - embed_p[[-2]]), dim = 0))[trv_read_ind_p] ## Pointwise multiply by slope of embedding
			val_embed_s1 = val_embed_s1*torch.sign(-1.0*torch.diff(embed_s, append = embed_s[[-1]] + (embed_s[[-1]] - embed_s[[-2]]), dim = 0))[trv_read_ind_s] ## Pointwise multiply by slope of embedding

		# write_indices = torch.Tensor((src_ind_vec*len(ind_use) + sta_ind_vec_abs).reshape(-1)).long().to(device)
		# write_indices = torch.Tensor((A_src_in_sta[1][ifind]*len(ind_use) + A_src_in_sta[0][ifind]).reshape(-1)).long().to(device)
		write_indices = torch.Tensor(ifind).long().to(device) ## Can skip the scatter operation, since there should be no duplicated entries?

		if use_asserts == True:
			if len(write_indices) > 0:
				assert(write_indices.min() > -1)
				assert(write_indices.max() < len(ind_use)*x_grid.shape[0]) ## The indices should be smaller than the "full" cartesian product graph
				assert(len(np.unique(write_indices.cpu().detach().numpy())) == len(write_indices))

		thresh_mask = 0.01
		val_embed = torch.cat((val_embed_p.reshape(-1,1), val_embed_s.reshape(-1,1), val_embed_p1.reshape(-1,1), val_embed_s1.reshape(-1,1)), dim = 1)
		Inpts = [scatter(val_embed, write_indices, dim = 0, dim_size = len(A_src_in_sta[0]), reduce = 'sum')] ## Sum should not exceed original values. This should be onto
		Masks = [1.0*(torch.abs(Inpts[-1]) > thresh_mask)] ## Putting into lists for consistency with batching
		# Inpts = [Inpt]
		# Masks = [Mask]

	## t0 are the sampling times
	# if isinstance(t0, float) or isinstance(t0, int):
	# 	t0 = [t0]

	lp_times, lp_stations, lp_phases, lp_meta = extract_pick_inputs_from_data(P_slice, locs, ind_use, t0, max_t, min_t = min_t, use_batch = False, verbose = False)

	if verbose == True:
		print('batch gen time took %0.2f'%(time.time() - st_start))		

	return [Inpts, Masks], [lp_times, lp_stations, lp_phases, lp_meta]

def extract_pick_inputs_from_data(P_slice, locs, ind_use, time_samples, max_t, min_t = 0.0, t_win = 10.0, use_batch = False, verbose = False):

	if verbose == True:
		st = time.time()

	## P_slice : non permuted indices
	## locs : absolute set of stations
	## ind_use : selected subset of stations used
	## time_samples : time steps of sampling time
	## max_t : max moveout time

	if use_batch == False:
		ind_use = [ind_use]
		assert(len(time_samples) == 1)
	else:
		## Make sure ind_use is a list of subsets of station indices wanted the same length as time_samples
		pass

	arrivals_tree = cKDTree(P_slice[:,[0]])

	n_sta = len(locs)

	# lp = arrivals_tree.query_ball_point(time_samples.reshape(-1,1) + (max_t - min_t)/2.0, r = t_win + (max_t - min_t)/2.0) 
	lp = arrivals_tree.query_ball_point(time_samples.reshape(-1,1) + (max_t - min_t)/2.0 + min_t, r = t_win + (max_t - min_t)/2.0) 

	lp_times = [] # duplicate
	lp_stations = [] # duplicate
	lp_phases = [] # duplicate
	lp_meta = [] # duplicate
	# lp_srcs = [] # duplicate

	for i in range(len(time_samples)):

		## Assemble pick datasets
		perm_vec = -1*np.ones(n_sta).astype('int')
		perm_vec[ind_use[i]] = np.arange(len(ind_use[i])) # .astype('int')
		meta = P_slice[lp[i],:]
		phase_vals = P_slice[lp[i],4]
		times = meta[:,0]
		indices = perm_vec[meta[:,1].astype('int')]
		ineed = np.where(indices > -1)[0]
		times = times[ineed] ## Overwrite, now. Double check if this is ok.
		indices = indices[ineed]
		phase_vals = phase_vals[ineed]
		meta = meta[ineed]	

		# ind_src_unique = np.unique(meta[meta[:,2] > -1.0,2]).astype('int') # ignore -1.0 entries.
		lex_sort = np.lexsort((times, indices)) ## Make sure lexsort doesn't cause any problems
		lp_times.append(times[lex_sort] - time_samples[i])
		lp_stations.append(indices[lex_sort])
		lp_phases.append(phase_vals[lex_sort])
		lp_meta.append(meta[lex_sort]) # final index of meta points into 

	if verbose == True:
		print('pick input batch gen time took %0.2f'%(time.time() - st))

	return [lp_times, lp_stations, lp_phases, lp_meta]


# class PrecomputedEmbedding:
#     """
#     Computes a continuous global Gaussian time-series embedding for all picks in P.
#     Enables O(1) direct tensor indexing during t0 sliding window queries.
#     """
#     def __init__(
#         self, P, locs, min_t=0.0, max_t=300.0, kernel_sig_t=5.0, dt=0.2, device='cpu'
#     ):
#         self.dt = float(dt)
#         self.kernel_sig_t = float(kernel_sig_t)
#         self.device = device
#         self.n_stations = len(locs)

#         # ----------------------------------------------------------------------
#         # Global Bounds Accounting for min_t (can be negative) & max_t + padding
#         # ----------------------------------------------------------------------
#         t_offset = 3.0 * self.kernel_sig_t
#         self.T_start = float(np.min(P[:, 0])) + min_t - t_offset
#         self.T_end = float(np.max(P[:, 0])) + max_t + t_offset

#         self.n_time_series = int(np.round((self.T_end - self.T_start) / self.dt)) + 1

#         # ----------------------------------------------------------------------
#         # Build 1D continuous Gaussian embeddings (P-wave and S-wave)
#         # ----------------------------------------------------------------------
#         ifind_p = (P[:, 4] == 0)
#         ifind_s = (P[:, 4] == 1)

#         # 64-bit precision time offset arithmetic
#         rel_p_times = P[ifind_p, 0] - self.T_start
#         rel_s_times = P[ifind_s, 0] - self.T_start

#         nearest_index_p = np.round(rel_p_times / self.dt).astype(int)
#         nearest_index_s = np.round(rel_s_times / self.dt).astype(int)

#         num_extra = int(np.ceil(3 * self.kernel_sig_t / self.dt))
#         vec_repeat = np.arange(-num_extra, num_extra + 1, dtype=int)

#         # Temporal broadcasting
#         indices_p = nearest_index_p[:, None] + vec_repeat[None, :]
#         indices_s = nearest_index_s[:, None] + vec_repeat[None, :]

#         imask_p = (indices_p >= 0) & (indices_p < self.n_time_series)
#         imask_s = (indices_s >= 0) & (indices_s < self.n_time_series)

#         indices_p_clamped = np.clip(indices_p, 0, self.n_time_series - 1)
#         indices_s_clamped = np.clip(indices_s, 0, self.n_time_series - 1)

#         time_vals_p = rel_p_times[:, None] - (indices_p_clamped * self.dt)
#         time_vals_s = rel_s_times[:, None] - (indices_s_clamped * self.dt)

#         vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (self.kernel_sig_t**2))).reshape(-1)
#         vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (self.kernel_sig_t**2))).reshape(-1)

#         station_p = P[ifind_p, 1].astype(int)
#         station_s = P[ifind_s, 1].astype(int)

#         write_indices_p = (indices_p_clamped + station_p[:, None] * self.n_time_series).reshape(-1)
#         write_indices_s = (indices_s_clamped + station_s[:, None] * self.n_time_series).reshape(-1)

#         dim_size = self.n_time_series * self.n_stations

#         # Scatter max onto GPU target
#         self.embed_p = scatter(
#             torch.as_tensor(vals_p, dtype=torch.float32, device=self.device),
#             torch.as_tensor(write_indices_p, dtype=torch.long, device=self.device),
#             dim=0, dim_size=dim_size, reduce='max'
#         )

#         self.embed_s = scatter(
#             torch.as_tensor(vals_s, dtype=torch.float32, device=self.device),
#             torch.as_tensor(write_indices_s, dtype=torch.long, device=self.device),
#             dim=0, dim_size=dim_size, reduce='max'
#         )

#         self.embed = torch.maximum(self.embed_p, self.embed_s)

#         # Pre-calculate slopes if required
#         self.slope_embed = torch.sign(-1.0 * torch.diff(self.embed, append=self.embed[[-1]] + (self.embed[[-1]] - self.embed[[-2]]), dim=0))
#         self.slope_embed_p = torch.sign(-1.0 * torch.diff(self.embed_p, append=self.embed_p[[-1]] + (self.embed_p[[-1]] - self.embed_p[[-2]]), dim=0))
#         self.slope_embed_s = torch.sign(-1.0 * torch.diff(self.embed_s, append=self.embed_s[[-1]] + (self.embed_s[[-1]] - self.embed_s[[-2]]), dim=0))


# def extract_input_from_data(
#     trv_pairwise, P, t0, ind_use, locs, x_grid, A_src_in_sta,
#     precomputed_embedding=None, trv_times=None, max_t=300.0, min_t=0.0, 
#     kernel_sig_t=5.0, dt=0.2, batch_grids=False, use_asserts=True, 
#     verbose=False, use_sign_input=False, return_embedding=False, device='cpu'
# ):
#     if verbose:
#         st_start = time.time()

#     t_offset = 3.0 * kernel_sig_t
#     t_min_bound = t0 + min_t - 2.0 * kernel_sig_t
#     t_max_bound = t0 + max_t + 2.0 * kernel_sig_t

#     # Filter pick slice for window
#     p_mask = (P[:, 0] > t_min_bound) & (P[:, 0] < t_max_bound)
#     P_slice = P[p_mask]
#     station_mask = np.isin(P_slice[:, 1], ind_use)
#     P_slice = P_slice[station_mask]

#     # =========================================================================
#     # PATH A: Use Pre-computed Continuous Global Embedding (FAST O(1))
#     # =========================================================================
#     if precomputed_embedding is not None:
#         emb = precomputed_embedding
        
#         # Calculate travel times
#         if trv_times is None:
#             trv_calc = trv_pairwise(
#                 torch.as_tensor(locs[ind_use[A_src_in_sta[0]]], device=device),
#                 torch.as_tensor(x_grid[A_src_in_sta[1]], device=device)
#             ).cpu().detach().numpy()
#             abs_arr_times = t0 + trv_calc
#         else:
#             abs_arr_times = t0 + trv_times[A_src_in_sta[1], ind_use[A_src_in_sta[0]], :]

#         # 64-bit float math on CPU to sample index conversion
#         global_sample_p = np.round((abs_arr_times[:, 0] - emb.T_start) / emb.dt).astype(int)
#         global_sample_s = np.round((abs_arr_times[:, 1] - emb.T_start) / emb.dt).astype(int)

#         # Clamp safely to continuous tensor length
#         global_sample_p = np.clip(global_sample_p, 0, emb.n_time_series - 1)
#         global_sample_s = np.clip(global_sample_s, 0, emb.n_time_series - 1)

#         # Global Flat Index = station_index * n_time_series + global_sample_index
#         sta_indices = ind_use[A_src_in_sta[0]].astype(int)
#         trv_read_ind_p = global_sample_p + sta_indices * emb.n_time_series
#         trv_read_ind_s = global_sample_s + sta_indices * emb.n_time_series

#         val_embed_p = emb.embed[trv_read_ind_p]
#         val_embed_s = emb.embed[trv_read_ind_s]
#         val_embed_p1 = emb.embed_p[trv_read_ind_p]
#         val_embed_s1 = emb.embed_s[trv_read_ind_s]

#         if use_sign_input:
#             val_embed_p *= emb.slope_embed[trv_read_ind_p]
#             val_embed_s *= emb.slope_embed[trv_read_ind_s]
#             val_embed_p1 *= emb.slope_embed_p[trv_read_ind_p]
#             val_embed_s1 *= emb.slope_embed_s[trv_read_ind_s]

#         val_embed = torch.stack((val_embed_p, val_embed_s, val_embed_p1, val_embed_s1), dim=1)
        
#         write_indices = torch.arange(len(A_src_in_sta[0]), dtype=torch.long, device=device)
#         Inpts = [scatter(val_embed, write_indices, dim=0, dim_size=len(A_src_in_sta[0]), reduce='sum')]
#         Masks = [1.0 * (torch.abs(Inpts[-1]) > 0.01)]

#     # =========================================================================
#     # PATH B: Fallback On-the-Fly Window Computation
#     # =========================================================================
#     else:
#         if len(P_slice) == 0:
#             ind_unique = np.array([], dtype=int)
#             n_sta_unique = 0
#         else:
#             ind_unique = np.unique(P_slice[:, 1]).astype(int)
#             n_sta_unique = len(ind_unique)

#         abs_time_ref_0 = t0 + min_t - t_offset
#         abs_time_ref_max = t0 + max_t + t_offset
#         n_time_series = int(np.round((abs_time_ref_max - abs_time_ref_0) / dt)) + 1

#         if n_sta_unique > 0:
#             perm_vec_slice = -np.ones(locs.shape[0], dtype=int)
#             perm_vec_slice[ind_unique] = np.arange(n_sta_unique)
#             P_ind_perm = perm_vec_slice[P_slice[:, 1].astype(int)]

#             ifind_p = (P_slice[:, 4] == 0)
#             ifind_s = (P_slice[:, 4] == 1)

#             rel_p_times = P_slice[ifind_p, 0] - abs_time_ref_0
#             rel_s_times = P_slice[ifind_s, 0] - abs_time_ref_0

#             nearest_index_p = np.round(rel_p_times / dt).astype(int)
#             nearest_index_s = np.round(rel_s_times / dt).astype(int)

#             num_extra = int(np.ceil(3 * kernel_sig_t / dt))
#             vec_repeat = np.arange(-num_extra, num_extra + 1, dtype=int)

#             indices_p = nearest_index_p[:, None] + vec_repeat[None, :]
#             indices_s = nearest_index_s[:, None] + vec_repeat[None, :]

#             imask_p = (indices_p >= 0) & (indices_p < n_time_series)
#             imask_s = (indices_s >= 0) & (indices_s < n_time_series)

#             indices_p_clamped = np.clip(indices_p, 0, n_time_series - 1)
#             indices_s_clamped = np.clip(indices_s, 0, n_time_series - 1)

#             time_vals_p = rel_p_times[:, None] - (indices_p_clamped * dt)
#             time_vals_s = rel_s_times[:, None] - (indices_s_clamped * dt)

#             vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (kernel_sig_t**2))).reshape(-1)
#             vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (kernel_sig_t**2))).reshape(-1)

#             write_indices_p = (indices_p_clamped + P_ind_perm[ifind_p][:, None] * n_time_series).reshape(-1)
#             write_indices_s = (indices_s_clamped + P_ind_perm[ifind_s][:, None] * n_time_series).reshape(-1)

#             dim_size = n_time_series * n_sta_unique
#             embed_p = scatter(torch.as_tensor(vals_p, dtype=torch.float32, device=device),
#                               torch.as_tensor(write_indices_p, dtype=torch.long, device=device),
#                               dim=0, dim_size=dim_size, reduce='max')

#             embed_s = scatter(torch.as_tensor(vals_s, dtype=torch.float32, device=device),
#                               torch.as_tensor(write_indices_s, dtype=torch.long, device=device),
#                               dim=0, dim_size=dim_size, reduce='max')

#             embed = torch.maximum(embed_p, embed_s)
#         else:
#             embed_p = torch.zeros(0, device=device)
#             embed_s = torch.zeros(0, device=device)
#             embed = torch.zeros(0, device=device)

#         if return_embedding:
#             return embed_p, embed_s, ind_unique, abs_time_ref_0, n_time_series, n_sta_unique

#         perm_vec = -np.ones(len(locs), dtype=int)
#         if n_sta_unique > 0:
#             perm_vec[ind_unique] = np.arange(n_sta_unique)

#         A_src_in_sta_proj = perm_vec[A_src_in_sta[0]]
#         ifind = np.where(A_src_in_sta_proj > -1)[0]

#         if len(ifind) == 0 or n_sta_unique == 0:
#             Inpts = [torch.zeros((len(A_src_in_sta[0]), 4), device=device)]
#             Masks = [torch.zeros((len(A_src_in_sta[0]), 4), device=device)]
#         else:
#             if trv_times is None:
#                 trv_calc = trv_pairwise(
#                     torch.as_tensor(locs[ind_use[A_src_in_sta[0][ifind]]], device=device),
#                     torch.as_tensor(x_grid[A_src_in_sta[1][ifind]], device=device)
#                 ).cpu().detach().numpy()
#                 trv_out_ind = ((trv_calc + t0 - abs_time_ref_0) / dt).astype(int)
#             else:
#                 trv_out_ind = ((trv_times[A_src_in_sta[1][ifind], ind_use[A_src_in_sta[0][ifind]], :] + t0 - abs_time_ref_0) / dt).astype(int)

#             trv_out_ind_p = np.clip(trv_out_ind[:, 0], 0, n_time_series - 1)
#             trv_out_ind_s = np.clip(trv_out_ind[:, 1], 0, n_time_series - 1)

#             trv_read_ind_p = trv_out_ind_p + A_src_in_sta_proj[ifind] * n_time_series
#             trv_read_ind_s = trv_out_ind_s + A_src_in_sta_proj[ifind] * n_time_series

#             val_embed_p = embed[trv_read_ind_p]
#             val_embed_s = embed[trv_read_ind_s]
#             val_embed_p1 = embed_p[trv_read_ind_p]
#             val_embed_s1 = embed_s[trv_read_ind_s]

#             if use_sign_input:
#                 slope_embed = torch.sign(-1.0 * torch.diff(embed, append=embed[[-1]] + (embed[[-1]] - embed[[-2]]), dim=0))
#                 slope_embed_p = torch.sign(-1.0 * torch.diff(embed_p, append=embed_p[[-1]] + (embed_p[[-1]] - embed_p[[-2]]), dim=0))
#                 slope_embed_s = torch.sign(-1.0 * torch.diff(embed_s, append=embed_s[[-1]] + (embed_s[[-1]] - embed_s[[-2]]), dim=0))

#                 val_embed_p *= slope_embed[trv_read_ind_p]
#                 val_embed_s *= slope_embed[trv_read_ind_s]
#                 val_embed_p1 *= slope_embed_p[trv_read_ind_p]
#                 val_embed_s1 *= slope_embed_s[trv_read_ind_s]

#             write_indices = torch.as_tensor(ifind, dtype=torch.long, device=device)
#             val_embed = torch.stack((val_embed_p, val_embed_s, val_embed_p1, val_embed_s1), dim=1)

#             Inpts = [scatter(val_embed, write_indices, dim=0, dim_size=len(A_src_in_sta[0]), reduce='sum')]
#             Masks = [1.0 * (torch.abs(Inpts[-1]) > 0.01)]

#     # --------------------------------------------------------------------------
#     # Pick Metadata Extraction
#     # --------------------------------------------------------------------------
#     lp_times, lp_stations, lp_phases, lp_meta = extract_pick_inputs_from_data(
#         P_slice, locs, ind_use, t0, max_t, min_t=min_t, use_batch=False, verbose=False
#     )

#     if verbose:
#         print(f"Extraction step took {time.time() - st_start:.4f}s")

#     return [Inpts, Masks], [lp_times, lp_stations, lp_phases, lp_meta]


# class PrecomputedEmbedding:
#     def __init__(self, n_stations, n_time_series, T_start, dt, device='cpu'):
#         self.n_stations = int(n_stations)
#         self.n_time_series = int(n_time_series)
#         self.T_start = float(T_start)
#         self.dt = float(dt)
#         self.device = device

#         # Store as 2D matrices: (n_stations, n_time_series)
#         self.embed = torch.zeros((self.n_stations, self.n_time_series), device=device)
#         self.embed_p = torch.zeros((self.n_stations, self.n_time_series), device=device)
#         self.embed_s = torch.zeros((self.n_stations, self.n_time_series), device=device)
#         self.slope_embed = torch.ones((self.n_stations, self.n_time_series), device=device)
#         self.slope_embed_p = torch.ones((self.n_stations, self.n_time_series), device=device)
#         self.slope_embed_s = torch.ones((self.n_stations, self.n_time_series), device=device)

#     def load_from_tensors(self, embed, embed_p, embed_s, T_start, dt, slope_embed=None, slope_embed_p=None, slope_embed_s=None):
#         """Populates the embedding object and reshapes to 2D matrix (n_stations, n_time_series)."""
#         self.T_start = float(T_start)
#         self.dt = float(dt)
        
#         # Reshape flattened 1D tensors to 2D matrices automatically if needed
#         if embed.ndim == 1:
#             self.embed = embed.view(self.n_stations, self.n_time_series).to(self.device)
#             self.embed_p = embed_p.view(self.n_stations, self.n_time_series).to(self.device)
#             self.embed_s = embed_s.view(self.n_stations, self.n_time_series).to(self.device)
#         else:
#             self.embed = embed.to(self.device)
#             self.embed_p = embed_p.to(self.device)
#             self.embed_s = embed_s.to(self.device)

#         if slope_embed is not None:
#             self.slope_embed = slope_embed.view(self.n_stations, self.n_time_series).to(self.device) if slope_embed.ndim == 1 else slope_embed.to(self.device)
#             self.slope_embed_p = slope_embed_p.view(self.n_stations, self.n_time_series).to(self.device) if slope_embed_p.ndim == 1 else slope_embed_p.to(self.device)
#             self.slope_embed_s = slope_embed_s.view(self.n_stations, self.n_time_series).to(self.device) if slope_embed_s.ndim == 1 else slope_embed_s.to(self.device)




# def build_global_embedding(
#     P, 
#     locs, 
#     ind_use, 
#     dt=0.19, 
#     kernel_sig_t=2.84730416, 
#     t_pad=100.0, 
#     device='cpu', 
#     use_sign_input=True
# ):
#     dt = float(dt)
#     kernel_sig_t = float(kernel_sig_t)
    
#     # Filter picks belonging to active stations
#     sta_mask = np.isin(P[:, 1].astype(int), ind_use)
#     P_filtered = P[sta_mask]

#     if len(P_filtered) == 0:
#         raise ValueError("No picks found in P corresponding to the stations in ind_use.")

#     # Anchor T_start to a clean integer multiple of dt to eliminate float bin shifting
#     raw_start = np.min(P_filtered[:, 0]) - t_pad
#     T_start = float(np.floor(raw_start / dt) * dt)
#     T_end = float(np.max(P_filtered[:, 0]) + t_pad)
    
#     n_stations = len(locs)
#     n_time_series = int(np.round((T_end - T_start) / dt)) + 1
    
#     abs_time_ref = T_start + np.arange(n_time_series) * dt

#     embedding = PrecomputedEmbedding(
#         n_stations=n_stations, 
#         n_time_series=n_time_series, 
#         T_start=T_start, 
#         dt=dt, 
#         device=device
#     )

#     ifind_p = np.where(P_filtered[:, 4] == 0)[0]
#     ifind_s = np.where(P_filtered[:, 4] == 1)[0]

#     nearest_index_p = np.round((P_filtered[ifind_p, 0] - T_start) / dt).astype(int)
#     nearest_index_s = np.round((P_filtered[ifind_s, 0] - T_start) / dt).astype(int)

#     num_index_extra = int(np.ceil(3.0 * kernel_sig_t / dt))
#     vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

#     indices_p = nearest_index_p.reshape(-1, 1) + vec_repeat.reshape(1, -1)
#     indices_s = nearest_index_s.reshape(-1, 1) + vec_repeat.reshape(1, -1)

#     imask_p = (indices_p >= 0) & (indices_p < n_time_series)
#     imask_s = (indices_s >= 0) & (indices_s < n_time_series)

#     indices_p_clamped = np.clip(indices_p, 0, n_time_series - 1)
#     indices_s_clamped = np.clip(indices_s, 0, n_time_series - 1)

#     time_vals_p = P_filtered[ifind_p, 0].reshape(-1, 1) - abs_time_ref[indices_p_clamped]
#     time_vals_s = P_filtered[ifind_s, 0].reshape(-1, 1) - abs_time_ref[indices_s_clamped]

#     vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (kernel_sig_t**2))).reshape(-1)
#     vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (kernel_sig_t**2))).reshape(-1)

#     sta_ids_p = P_filtered[ifind_p, 1].astype(int)
#     sta_ids_s = P_filtered[ifind_s, 1].astype(int)

#     write_indices_p = (indices_p_clamped + sta_ids_p.reshape(-1, 1) * n_time_series).reshape(-1)
#     write_indices_s = (indices_s_clamped + sta_ids_s.reshape(-1, 1) * n_time_series).reshape(-1)

#     total_size = n_stations * n_time_series
#     embed_p_1d = scatter(torch.Tensor(vals_p).to(device), torch.Tensor(write_indices_p).long().to(device), dim=0, dim_size=total_size, reduce='max')
#     embed_s_1d = scatter(torch.Tensor(vals_s).to(device), torch.Tensor(write_indices_s).long().to(device), dim=0, dim_size=total_size, reduce='max')

#     embed_p_2d = embed_p_1d.view(n_stations, n_time_series)
#     embed_s_2d = embed_s_1d.view(n_stations, n_time_series)

#     embed_p_2d[:, 0] = 0.0
#     embed_s_2d[:, 0] = 0.0
#     embed_p_2d[:, -1] = 0.0
#     embed_s_2d[:, -1] = 0.0

#     embed_2d = torch.maximum(embed_p_2d, embed_s_2d)

#     if use_sign_input:
#         slope_2d = torch.sign(-1.0 * torch.diff(embed_2d, append=embed_2d[:, [-1]], dim=1))
#         slope_p_2d = torch.sign(-1.0 * torch.diff(embed_p_2d, append=embed_p_2d[:, [-1]], dim=1))
#         slope_s_2d = torch.sign(-1.0 * torch.diff(embed_s_2d, append=embed_s_2d[:, [-1]], dim=1))
#     else:
#         slope_2d = torch.ones_like(embed_2d)
#         slope_p_2d = torch.ones_like(embed_p_2d)
#         slope_s_2d = torch.ones_like(embed_s_2d)

#     embedding.load_from_tensors(
#         embed=embed_2d,
#         embed_p=embed_p_2d,
#         embed_s=embed_s_2d,
#         T_start=T_start,
#         dt=dt,
#         slope_embed=slope_2d,
#         slope_embed_p=slope_p_2d,
#         slope_embed_s=slope_s_2d
#     )

#     return embedding

# import time
# import numpy as np
# import torch
# from torch_scatter import scatter


# class SeismicEmbeddingEngine:
#     """
#     Unified manager for global/dynamic seismic embeddings and pick extraction.
    
#     Automatically handles:
#     1. Global sorting of P by pick arrival time at initialization.
#     2. Optional global precomputed embedding grids on GPU.
#     3. Fast indexing/slicing for batch model inputs.
#     """

#     def __init__(
#         self,
#         P,
#         locs,
#         ind_use,
#         dt=0.19,
#         kernel_sig_t=2.84730416,
#         t_pad=100.0,
#         use_sign_input=True,
#         precompute=True,
#         device="cpu",
#     ):
#         self.device = device
#         self.dt = float(dt)
#         self.kernel_sig_t = float(kernel_sig_t)
#         self.t_pad = float(t_pad)
#         self.use_sign_input = use_sign_input
#         self.locs = locs
#         self.ind_use = ind_use
#         self.n_stations = len(locs)

#         # ---------------------------------------------------------------------
#         # 1. Sort P globally once by pick time (Column 0)
#         # ---------------------------------------------------------------------
#         sta_mask = np.isin(P[:, 1].astype(int), self.ind_use)
#         P_filtered = P[sta_mask]

#         if len(P_filtered) == 0:
#             raise ValueError("No picks found in P corresponding to stations in ind_use.")

#         sort_idx = np.argsort(P_filtered[:, 0])
#         self.P = P_filtered[sort_idx]  # Stored pre-sorted globally

#         # ---------------------------------------------------------------------
#         # 2. Setup Time References
#         # ---------------------------------------------------------------------
#         raw_start = self.P[0, 0] - self.t_pad
#         self.T_start = float(np.floor(raw_start / self.dt) * self.dt)
#         self.T_end = float(np.max(self.P[:, 0]) + self.t_pad)
#         self.n_time_series = int(np.round((self.T_end - self.T_start) / self.dt)) + 1

#         # Precalculated global tensors
#         self.embed = None
#         self.embed_p = None
#         self.embed_s = None
#         self.slope_embed = None
#         self.slope_embed_p = None
#         self.slope_embed_s = None

#         if precompute:
#             self._build_global_embedding()

#     def _build_global_embedding(self):
#         """Internal helper: builds global embedding tensors on startup."""
#         abs_time_ref = self.T_start + np.arange(self.n_time_series) * self.dt

#         ifind_p = np.where(self.P[:, 4] == 0)[0]
#         ifind_s = np.where(self.P[:, 4] == 1)[0]

#         nearest_index_p = np.round((self.P[ifind_p, 0] - self.T_start) / self.dt).astype(int)
#         nearest_index_s = np.round((self.P[ifind_s, 0] - self.T_start) / self.dt).astype(int)

#         num_index_extra = int(np.ceil(3.0 * self.kernel_sig_t / self.dt))
#         vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

#         indices_p = nearest_index_p.reshape(-1, 1) + vec_repeat.reshape(1, -1)
#         indices_s = nearest_index_s.reshape(-1, 1) + vec_repeat.reshape(1, -1)

#         imask_p = (indices_p >= 0) & (indices_p < self.n_time_series)
#         imask_s = (indices_s >= 0) & (indices_s < self.n_time_series)

#         indices_p_clamped = np.clip(indices_p, 0, self.n_time_series - 1)
#         indices_s_clamped = np.clip(indices_s, 0, self.n_time_series - 1)

#         time_vals_p = self.P[ifind_p, 0].reshape(-1, 1) - abs_time_ref[indices_p_clamped]
#         time_vals_s = self.P[ifind_s, 0].reshape(-1, 1) - abs_time_ref[indices_s_clamped]

#         vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (self.kernel_sig_t**2))).reshape(-1)
#         vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (self.kernel_sig_t**2))).reshape(-1)

#         sta_ids_p = self.P[ifind_p, 1].astype(int)
#         sta_ids_s = self.P[ifind_s, 1].astype(int)

#         write_indices_p = (indices_p_clamped + sta_ids_p.reshape(-1, 1) * self.n_time_series).reshape(-1)
#         write_indices_s = (indices_s_clamped + sta_ids_s.reshape(-1, 1) * self.n_time_series).reshape(-1)

#         total_size = self.n_stations * self.n_time_series

#         embed_p_1d = scatter(
#             torch.Tensor(vals_p).to(self.device),
#             torch.Tensor(write_indices_p).long().to(self.device),
#             dim=0, dim_size=total_size, reduce="max"
#         )
#         embed_s_1d = scatter(
#             torch.Tensor(vals_s).to(self.device),
#             torch.Tensor(write_indices_s).long().to(self.device),
#             dim=0, dim_size=total_size, reduce="max"
#         )

#         self.embed_p = embed_p_1d.view(self.n_stations, self.n_time_series)
#         self.embed_s = embed_s_1d.view(self.n_stations, self.n_time_series)

#         self.embed_p[:, 0] = 0.0
#         self.embed_s[:, 0] = 0.0
#         self.embed_p[:, -1] = 0.0
#         self.embed_s[:, -1] = 0.0

#         self.embed = torch.maximum(self.embed_p, self.embed_s)

#         if self.use_sign_input:
#             self.slope_embed = torch.sign(-1.0 * torch.diff(self.embed, append=self.embed[:, [-1]], dim=1))
#             self.slope_embed_p = torch.sign(-1.0 * torch.diff(self.embed_p, append=self.embed_p[:, [-1]], dim=1))
#             self.slope_embed_s = torch.sign(-1.0 * torch.diff(self.embed_s, append=self.embed_s[:, [-1]], dim=1))

#     def extract_inputs(
#         self,
#         t0,
#         x_grid,
#         A_src_in_sta,
#         trv_pairwise=None,
#         trv_times=None,
#         max_t=300.0,
#         min_t=0.0,
#         t_win=10.0,
#     ):
#         """
#         Extract model input tensors and picks for a given time sample t0.
#         Uses fast O(1) GPU lookups if precomputed, or dynamic extraction if not.
#         """
#         t0_val = float(np.squeeze(t0))
#         min_t_val = float(np.squeeze(min_t))
#         max_t_val = float(np.squeeze(max_t))

#         t_min_bound = t0_val + min_t_val - 2.0 * self.kernel_sig_t
#         t_max_bound = t0_val + max_t_val + 2.0 * self.kernel_sig_t

#         # ---------------------------------------------------------------------
#         # 1. Fast O(log N) Slice of Pre-sorted P
#         # ---------------------------------------------------------------------
#         idx_start = np.searchsorted(self.P[:, 0], t_min_bound, side="left")
#         idx_end = np.searchsorted(self.P[:, 0], t_max_bound, side="right")
#         P_slice = self.P[idx_start:idx_end]

#         edge_global_sta = self.ind_use[A_src_in_sta[0]].astype(int)
#         ifind = np.arange(len(A_src_in_sta[0]))

#         # ---------------------------------------------------------------------
#         # 2. Extract Embedding Features (Precomputed Path)
#         # ---------------------------------------------------------------------
#         if self.embed is not None:
#             if len(ifind) == 0:
#                 Inpts = [torch.zeros((len(A_src_in_sta[0]), 4), device=self.device)]
#                 Masks = [torch.zeros((len(A_src_in_sta[0]), 4), device=self.device)]
#             else:
#                 if trv_times is None:
#                     trv_calc = trv_pairwise(
#                         torch.Tensor(self.locs[self.ind_use]).to(self.device)[A_src_in_sta[0][ifind]],
#                         torch.Tensor(x_grid).to(self.device)[A_src_in_sta[1][ifind]],
#                     ).cpu().detach().numpy()
#                     arrival_time_p = trv_calc[:, 0] + t0_val
#                     arrival_time_s = trv_calc[:, 1] + t0_val
#                 else:
#                     trv_val = trv_times[A_src_in_sta[1][ifind], self.ind_use[A_src_in_sta[0][ifind]], :]
#                     arrival_time_p = trv_val[:, 0] + t0_val
#                     arrival_time_s = trv_val[:, 1] + t0_val

#                 trv_out_ind_p = np.round((arrival_time_p - self.T_start) / self.dt).astype(int)
#                 trv_out_ind_s = np.round((arrival_time_s - self.T_start) / self.dt).astype(int)

#                 valid_p = (trv_out_ind_p >= 0) & (trv_out_ind_p < self.n_time_series)
#                 valid_s = (trv_out_ind_s >= 0) & (trv_out_ind_s < self.n_time_series)

#                 clamp_p = np.clip(trv_out_ind_p, 0, self.n_time_series - 1)
#                 clamp_s = np.clip(trv_out_ind_s, 0, self.n_time_series - 1)

#                 sta_ids = torch.as_tensor(edge_global_sta[ifind], device=self.device).long()
#                 idx_p = torch.as_tensor(clamp_p, device=self.device).long()
#                 idx_s = torch.as_tensor(clamp_s, device=self.device).long()

#                 val_embed_p = self.embed[sta_ids, idx_p] * torch.as_tensor(valid_p, device=self.device)
#                 val_embed_s = self.embed[sta_ids, idx_s] * torch.as_tensor(valid_s, device=self.device)
#                 val_embed_p1 = self.embed_p[sta_ids, idx_p] * torch.as_tensor(valid_p, device=self.device)
#                 val_embed_s1 = self.embed_s[sta_ids, idx_s] * torch.as_tensor(valid_s, device=self.device)

#                 if self.use_sign_input:
#                     val_embed_p *= self.slope_embed[sta_ids, idx_p]
#                     val_embed_s *= self.slope_embed[sta_ids, idx_s]
#                     val_embed_p1 *= self.slope_embed_p[sta_ids, idx_p]
#                     val_embed_s1 *= self.slope_embed_s[sta_ids, idx_s]

#                 val_embed = torch.cat(
#                     (val_embed_p.reshape(-1, 1), val_embed_s.reshape(-1, 1),
#                      val_embed_p1.reshape(-1, 1), val_embed_s1.reshape(-1, 1)),
#                     dim=1
#                 )
#                 write_indices = torch.Tensor(ifind).long().to(self.device)

#                 Inpts = [scatter(val_embed, write_indices, dim=0, dim_size=len(A_src_in_sta[0]), reduce="sum")]
#                 Masks = [1.0 * (torch.abs(Inpts[-1]) > 0.01)]

#         # ---------------------------------------------------------------------
#         # 3. Extract Picks Using Pre-sorted Fast Bounds
#         # ---------------------------------------------------------------------
#         t_center = t0_val + min_t_val + (max_t_val - min_t_val) / 2.0
#         r = t_win + (max_t_val - min_t_val) / 2.0

#         p_start = np.searchsorted(P_slice[:, 0], t_center - r, side="left")
#         p_end = np.searchsorted(P_slice[:, 0], t_center + r, side="right")
#         meta = P_slice[p_start:p_end]

#         perm_vec = -1 * np.ones(self.n_stations, dtype=int)
#         perm_vec[self.ind_use] = np.arange(len(self.ind_use))

#         indices = perm_vec[meta[:, 1].astype(int)]
#         ineed = np.where(indices > -1)[0]

#         times = meta[ineed, 0]
#         indices = indices[ineed]
#         phase_vals = meta[ineed, 4]
#         meta_filtered = meta[ineed]

#         lex_sort = np.lexsort((times, indices))

#         picks = [
#             [times[lex_sort] - t0_val],
#             [indices[lex_sort]],
#             [phase_vals[lex_sort]],
#             [meta_filtered[lex_sort]],
#         ]

#         return [Inpts, Masks], picks


import numpy as np
import torch
from torch_scatter import scatter


# class SeismicEmbeddingEngine:
#     """
#     Unified manager for seismic embeddings and pick extraction.
#     Supports both precomputed global grids and fast dynamic local generation.
#     """

#     def __init__(
#         self,
#         P,
#         locs,
#         ind_use,
#         dt=0.19,
#         kernel_sig_t=2.84730416,
#         t_pad=100.0,
#         use_sign_input=True,
#         precompute=True,
#         device="cpu",
#     ):
#         self.device = device
#         self.dt = float(dt)
#         self.kernel_sig_t = float(kernel_sig_t)
#         self.t_pad = float(t_pad)
#         self.t_offset = 3.0 * self.kernel_sig_t
#         self.use_sign_input = use_sign_input
#         self.locs = locs
#         self.ind_use = ind_use
#         self.n_stations = len(locs)

#         # Global precomputed placeholders
#         self.embed = None
#         self.embed_p = None
#         self.embed_s = None
#         self.slope_embed = None
#         self.slope_embed_p = None
#         self.slope_embed_s = None

#         # Sort and store picks
#         self.update_picks(P)

#         if precompute:
#             self._build_global_embedding()

#     def update_picks(self, P_new):
#         """Allows swapping or updating P with new dataset arrivals dynamically."""
#         sta_mask = np.isin(P_new[:, 1].astype(int), self.ind_use)
#         P_filtered = P_new[sta_mask]

#         if len(P_filtered) == 0:
#             self.P = np.empty((0, P_new.shape[1] if P_new.ndim > 1 else 5))
#             return

#         # Sort globally once upon ingestion
#         sort_idx = np.argsort(P_filtered[:, 0])
#         self.P = P_filtered[sort_idx]

#         # Reset time references
#         raw_start = self.P[0, 0] - self.t_pad
#         self.T_start = float(np.floor(raw_start / self.dt) * self.dt)
#         self.T_end = float(np.max(self.P[:, 0]) + self.t_pad)
#         self.n_time_series = int(np.round((self.T_end - self.T_start) / self.dt)) + 1

#     def _build_global_embedding(self):
#         """Internal helper: precomputes global GPU embedding grid."""
#         abs_time_ref = self.T_start + np.arange(self.n_time_series) * self.dt

#         ifind_p = np.where(self.P[:, 4] == 0)[0]
#         ifind_s = np.where(self.P[:, 4] == 1)[0]

#         nearest_index_p = np.round((self.P[ifind_p, 0] - self.T_start) / self.dt).astype(int)
#         nearest_index_s = np.round((self.P[ifind_s, 0] - self.T_start) / self.dt).astype(int)

#         num_index_extra = int(np.ceil(3.0 * self.kernel_sig_t / self.dt))
#         vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

#         indices_p = nearest_index_p.reshape(-1, 1) + vec_repeat.reshape(1, -1)
#         indices_s = nearest_index_s.reshape(-1, 1) + vec_repeat.reshape(1, -1)

#         imask_p = (indices_p >= 0) & (indices_p < self.n_time_series)
#         imask_s = (indices_s >= 0) & (indices_s < self.n_time_series)

#         indices_p_clamped = np.clip(indices_p, 0, self.n_time_series - 1)
#         indices_s_clamped = np.clip(indices_s, 0, self.n_time_series - 1)

#         time_vals_p = self.P[ifind_p, 0].reshape(-1, 1) - abs_time_ref[indices_p_clamped]
#         time_vals_s = self.P[ifind_s, 0].reshape(-1, 1) - abs_time_ref[indices_s_clamped]

#         vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (self.kernel_sig_t**2))).reshape(-1)
#         vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (self.kernel_sig_t**2))).reshape(-1)

#         sta_ids_p = self.P[ifind_p, 1].astype(int)
#         sta_ids_s = self.P[ifind_s, 1].astype(int)

#         write_indices_p = (indices_p_clamped + sta_ids_p.reshape(-1, 1) * self.n_time_series).reshape(-1)
#         write_indices_s = (indices_s_clamped + sta_ids_s.reshape(-1, 1) * self.n_time_series).reshape(-1)

#         total_size = self.n_stations * self.n_time_series

#         embed_p_1d = scatter(
#             torch.Tensor(vals_p).to(self.device),
#             torch.Tensor(write_indices_p).long().to(self.device),
#             dim=0, dim_size=total_size, reduce="max"
#         )
#         embed_s_1d = scatter(
#             torch.Tensor(vals_s).to(self.device),
#             torch.Tensor(write_indices_s).long().to(self.device),
#             dim=0, dim_size=total_size, reduce="max"
#         )

#         self.embed_p = embed_p_1d.view(self.n_stations, self.n_time_series)
#         self.embed_s = embed_s_1d.view(self.n_stations, self.n_time_series)

#         self.embed_p[:, 0], self.embed_p[:, -1] = 0.0, 0.0
#         self.embed_s[:, 0], self.embed_s[:, -1] = 0.0, 0.0

#         self.embed = torch.maximum(self.embed_p, self.embed_s)

#         if self.use_sign_input:
#             self.slope_embed = torch.sign(-1.0 * torch.diff(self.embed, append=self.embed[:, [-1]], dim=1))
#             self.slope_embed_p = torch.sign(-1.0 * torch.diff(self.embed_p, append=self.embed_p[:, [-1]], dim=1))
#             self.slope_embed_s = torch.sign(-1.0 * torch.diff(self.embed_s, append=self.embed_s[:, [-1]], dim=1))

#     def extract_inputs(
#         self,
#         t0,
#         x_grid,
#         A_src_in_sta,
#         trv_pairwise=None,
#         trv_times=None,
#         max_t=300.0,
#         min_t=0.0,
#         t_win=10.0,
#     ):
#         t0_val = float(np.squeeze(t0))
#         min_t_val = float(np.squeeze(min_t))
#         max_t_val = float(np.squeeze(max_t))

#         t_min_bound = t0_val + min_t_val - 2.0 * self.kernel_sig_t
#         t_max_bound = t0_val + max_t_val + 2.0 * self.kernel_sig_t

#         # 1. Fast O(log N) slice of pre-sorted P
#         idx_start = np.searchsorted(self.P[:, 0], t_min_bound, side="left")
#         idx_end = np.searchsorted(self.P[:, 0], t_max_bound, side="right")
#         P_slice = self.P[idx_start:idx_end]

#         edge_global_sta = self.ind_use[A_src_in_sta[0]].astype(int)
#         ifind = np.arange(len(A_src_in_sta[0]))

#         if len(ifind) == 0:
#             Inpts = [torch.zeros((len(A_src_in_sta[0]), 4), device=self.device)]
#             Masks = [torch.zeros((len(A_src_in_sta[0]), 4), device=self.device)]
#         else:
#             # Travel time evaluation
#             if trv_times is None:
#                 trv_calc = trv_pairwise(
#                     torch.Tensor(self.locs[self.ind_use]).to(self.device)[A_src_in_sta[0][ifind]],
#                     torch.Tensor(x_grid).to(self.device)[A_src_in_sta[1][ifind]],
#                 ).cpu().detach().numpy()
#                 arrival_time_p = trv_calc[:, 0] + t0_val
#                 arrival_time_s = trv_calc[:, 1] + t0_val
#             else:
#                 trv_val = trv_times[A_src_in_sta[1][ifind], self.ind_use[A_src_in_sta[0][ifind]], :]
#                 arrival_time_p = trv_val[:, 0] + t0_val
#                 arrival_time_s = trv_val[:, 1] + t0_val

#             # =================================================================
#             # MODE A: Precomputed Lookup
#             # =================================================================
#             if self.embed is not None:
#                 trv_out_ind_p = np.round((arrival_time_p - self.T_start) / self.dt).astype(int)
#                 trv_out_ind_s = np.round((arrival_time_s - self.T_start) / self.dt).astype(int)

#                 valid_p = (trv_out_ind_p >= 0) & (trv_out_ind_p < self.n_time_series)
#                 valid_s = (trv_out_ind_s >= 0) & (trv_out_ind_s < self.n_time_series)

#                 clamp_p = np.clip(trv_out_ind_p, 0, self.n_time_series - 1)
#                 clamp_s = np.clip(trv_out_ind_s, 0, self.n_time_series - 1)

#                 sta_ids = torch.as_tensor(edge_global_sta[ifind], device=self.device).long()
#                 idx_p = torch.as_tensor(clamp_p, device=self.device).long()
#                 idx_s = torch.as_tensor(clamp_s, device=self.device).long()

#                 val_embed_p = self.embed[sta_ids, idx_p] * torch.as_tensor(valid_p, device=self.device)
#                 val_embed_s = self.embed[sta_ids, idx_s] * torch.as_tensor(valid_s, device=self.device)
#                 val_embed_p1 = self.embed_p[sta_ids, idx_p] * torch.as_tensor(valid_p, device=self.device)
#                 val_embed_s1 = self.embed_s[sta_ids, idx_s] * torch.as_tensor(valid_s, device=self.device)

#                 if self.use_sign_input:
#                     val_embed_p *= self.slope_embed[sta_ids, idx_p]
#                     val_embed_s *= self.slope_embed[sta_ids, idx_s]
#                     val_embed_p1 *= self.slope_embed_p[sta_ids, idx_p]
#                     val_embed_s1 *= self.slope_embed_s[sta_ids, idx_s]

#             # =================================================================
#             # MODE B: Dynamic On-The-Fly Generation
#             # =================================================================
#             else:
#                 raw_start_b = t0_val + min_t_val - self.t_offset
#                 t_start_b = float(np.floor(raw_start_b / self.dt) * self.dt)
#                 t_end_b = t0_val + max_t_val + self.t_offset
#                 n_time_series = int(np.round((t_end_b - t_start_b) / self.dt)) + 1
#                 abs_time_ref = t_start_b + np.arange(n_time_series) * self.dt

#                 ind_unique = np.sort(np.unique(P_slice[:, 1]).astype(int))
#                 n_sta_unique = len(ind_unique)

#                 global_to_unique_map = -1 * np.ones(self.n_stations, dtype=int)
#                 if n_sta_unique > 0:
#                     global_to_unique_map[ind_unique] = np.arange(n_sta_unique)

#                 edge_unique_sta = global_to_unique_map[edge_global_sta]

#                 ifind_p = np.where(P_slice[:, 4] == 0)[0]
#                 ifind_s = np.where(P_slice[:, 4] == 1)[0]

#                 if n_sta_unique > 0:
#                     P_ind_perm = global_to_unique_map[P_slice[:, 1].astype(int)]

#                     nearest_index_p = np.round((P_slice[ifind_p, 0] - abs_time_ref[0]) / self.dt).astype(int)
#                     nearest_index_s = np.round((P_slice[ifind_s, 0] - abs_time_ref[0]) / self.dt).astype(int)

#                     num_index_extra = int(np.ceil(3.0 * self.kernel_sig_t / self.dt))
#                     vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

#                     indices_p = nearest_index_p.reshape(-1, 1) + vec_repeat.reshape(1, -1)
#                     indices_s = nearest_index_s.reshape(-1, 1) + vec_repeat.reshape(1, -1)

#                     imask_p = (indices_p >= 0) & (indices_p < n_time_series)
#                     imask_s = (indices_s >= 0) & (indices_s < n_time_series)

#                     indices_p_clamped = np.clip(indices_p, 0, n_time_series - 1)
#                     indices_s_clamped = np.clip(indices_s, 0, n_time_series - 1)

#                     time_vals_p = P_slice[ifind_p, 0].reshape(-1, 1) - abs_time_ref[indices_p_clamped]
#                     time_vals_s = P_slice[ifind_s, 0].reshape(-1, 1) - abs_time_ref[indices_s_clamped]

#                     vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (self.kernel_sig_t**2))).reshape(-1)
#                     vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (self.kernel_sig_t**2))).reshape(-1)

#                     write_indices_p = (indices_p_clamped + P_ind_perm[ifind_p].reshape(-1, 1) * n_time_series).reshape(-1)
#                     write_indices_s = (indices_s_clamped + P_ind_perm[ifind_s].reshape(-1, 1) * n_time_series).reshape(-1)

#                     embed_p = scatter(
#                         torch.Tensor(vals_p).to(self.device),
#                         torch.Tensor(write_indices_p).long().to(self.device),
#                         dim=0, dim_size=n_time_series * n_sta_unique, reduce="max"
#                     ).view(n_sta_unique, n_time_series)

#                     embed_s = scatter(
#                         torch.Tensor(vals_s).to(self.device),
#                         torch.Tensor(write_indices_s).long().to(self.device),
#                         dim=0, dim_size=n_time_series * n_sta_unique, reduce="max"
#                     ).view(n_sta_unique, n_time_series)

#                     embed_p[:, 0], embed_p[:, -1] = 0.0, 0.0
#                     embed_s[:, 0], embed_s[:, -1] = 0.0, 0.0

#                     embed = torch.maximum(embed_p, embed_s)
#                 else:
#                     embed_p = torch.zeros((0, n_time_series), device=self.device)
#                     embed_s = torch.zeros((0, n_time_series), device=self.device)
#                     embed = torch.zeros((0, n_time_series), device=self.device)

#                 trv_out_ind_p = np.round((arrival_time_p - abs_time_ref[0]) / self.dt).astype(int)
#                 trv_out_ind_s = np.round((arrival_time_s - abs_time_ref[0]) / self.dt).astype(int)

#                 valid_p = (trv_out_ind_p >= 0) & (trv_out_ind_p < n_time_series)
#                 valid_s = (trv_out_ind_s >= 0) & (trv_out_ind_s < n_time_series)

#                 clamp_p = np.clip(trv_out_ind_p, 0, n_time_series - 1)
#                 clamp_s = np.clip(trv_out_ind_s, 0, n_time_series - 1)

#                 sta_ids = torch.as_tensor(edge_unique_sta[ifind], device=self.device).long()
#                 idx_p = torch.as_tensor(clamp_p, device=self.device).long()
#                 idx_s = torch.as_tensor(clamp_s, device=self.device).long()

#                 val_embed_p = embed[sta_ids, idx_p] * torch.as_tensor(valid_p, device=self.device)
#                 val_embed_s = embed[sta_ids, idx_s] * torch.as_tensor(valid_s, device=self.device)
#                 val_embed_p1 = embed_p[sta_ids, idx_p] * torch.as_tensor(valid_p, device=self.device)
#                 val_embed_s1 = embed_s[sta_ids, idx_s] * torch.as_tensor(valid_s, device=self.device)

#                 if self.use_sign_input:
#                     diff_embed = torch.sign(-1.0 * torch.diff(embed, append=embed[:, [-1]], dim=1))
#                     diff_embed_p = torch.sign(-1.0 * torch.diff(embed_p, append=embed_p[:, [-1]], dim=1))
#                     diff_embed_s = torch.sign(-1.0 * torch.diff(embed_s, append=embed_s[:, [-1]], dim=1))

#                     val_embed_p *= diff_embed[sta_ids, idx_p]
#                     val_embed_s *= diff_embed[sta_ids, idx_s]
#                     val_embed_p1 *= diff_embed_p[sta_ids, idx_p]
#                     val_embed_s1 *= diff_embed_s[sta_ids, idx_s]

#             # Common scatter reduction
#             val_embed = torch.cat(
#                 (val_embed_p.reshape(-1, 1), val_embed_s.reshape(-1, 1),
#                  val_embed_p1.reshape(-1, 1), val_embed_s1.reshape(-1, 1)),
#                 dim=1
#             )
#             write_indices = torch.Tensor(ifind).long().to(self.device)

#             Inpts = [scatter(val_embed, write_indices, dim=0, dim_size=len(A_src_in_sta[0]), reduce="sum")]
#             Masks = [1.0 * (torch.abs(Inpts[-1]) > 0.01)]

#         # 2. Extract Picks
#         t_center = t0_val + min_t_val + (max_t_val - min_t_val) / 2.0
#         r = t_win + (max_t_val - min_t_val) / 2.0

#         p_start = np.searchsorted(P_slice[:, 0], t_center - r, side="left")
#         p_end = np.searchsorted(P_slice[:, 0], t_center + r, side="right")
#         meta = P_slice[p_start:p_end]

#         perm_vec = -1 * np.ones(self.n_stations, dtype=int)
#         perm_vec[self.ind_use] = np.arange(len(self.ind_use))

#         indices = perm_vec[meta[:, 1].astype(int)]
#         ineed = np.where(indices > -1)[0]

#         times = meta[ineed, 0]
#         indices = indices[ineed]
#         phase_vals = meta[ineed, 4]
#         meta_filtered = meta[ineed]

#         lex_sort = np.lexsort((times, indices))

#         picks = [
#             [times[lex_sort] - t0_val],
#             [indices[lex_sort]],
#             [phase_vals[lex_sort]],
#             [meta_filtered[lex_sort]],
#         ]

#         return [Inpts, Masks], picks



# import numpy as np
# import torch
# from torch_scatter import scatter


# import numpy as np
# import torch
# from torch_scatter import scatter


# import numpy as np
# import torch
# from torch_scatter import scatter


class SeismicEmbeddingEngine:
    def __init__(
        self,
        P,
        locs,
        ind_use,
        A_src_in_sta=None,
        trv_times=None,
        x_grid=None,
        dt=0.19,
        kernel_sig_t=2.84730416,
        t_pad=100.0,
        use_sign_input=False,
        precompute=True,
        device="cpu",
    ):
        self.device = device
        self.dt = float(dt)
        self.kernel_sig_t = float(kernel_sig_t)
        self.t_pad = float(t_pad)
        self.use_sign_input = use_sign_input
        self.locs = locs
        self.ind_use = np.asanyarray(ind_use)
        self.n_stations = len(locs)

        # ---------------------------------------------------------------------
        # 1. Setup Graph Edges & Travel Times
        # ---------------------------------------------------------------------
        self.x_grid = x_grid
        if A_src_in_sta is not None:
            self.A_src_in_sta = A_src_in_sta
            self.n_edges = len(A_src_in_sta[0])

            sta_idx_local = A_src_in_sta[0]
            edge_global_sta = self.ind_use[sta_idx_local].astype(int)
            self.sta_ids_gpu = torch.as_tensor(edge_global_sta, device=self.device).long()

            src_indices = A_src_in_sta[1]
            self.src_ids_gpu = torch.as_tensor(src_indices, device=self.device).long()

            if trv_times is not None:
                self.trv_times_raw = trv_times
                trv_sliced = trv_times[src_indices, edge_global_sta, :]
                self.trv_edges_gpu = torch.as_tensor(trv_sliced, device=self.device, dtype=torch.float32)
            else:
                self.trv_edges_gpu = None
        else:
            self.A_src_in_sta = None
            self.n_edges = 0
            self.sta_ids_gpu = None
            self.src_ids_gpu = None
            self.trv_edges_gpu = None

        # ---------------------------------------------------------------------
        # 2. Update Picks Matrix
        # ---------------------------------------------------------------------
        self.update_picks(P)

        # ---------------------------------------------------------------------
        # 3. Precompute Global Envelopes
        # ---------------------------------------------------------------------
        if precompute and len(self.P) > 0:
            self._build_global_embedding()

    def update_picks(self, P_new):
        """Swaps or updates the pick matrix P."""
        sta_mask = np.isin(P_new[:, 1].astype(int), self.ind_use)
        P_filtered = P_new[sta_mask]

        if len(P_filtered) == 0:
            self.P = np.empty((0, 5))
            return

        sort_idx = np.argsort(P_filtered[:, 0])
        self.P = P_filtered[sort_idx]

        raw_start = self.P[0, 0] - self.t_pad
        self.T_start = float(np.floor(raw_start / self.dt) * self.dt)
        self.T_end = float(np.max(self.P[:, 0]) + self.t_pad)
        self.n_time_series = int(np.round((self.T_end - self.T_start) / self.dt)) + 1

    def _build_global_embedding(self):
        """Precomputes station-level continuous embedding matrices."""
        abs_time_ref = self.T_start + np.arange(self.n_time_series) * self.dt

        ifind_p = np.where(self.P[:, 4] == 0)[0]
        ifind_s = np.where(self.P[:, 4] == 1)[0]

        num_index_extra = int(np.ceil(3.0 * self.kernel_sig_t / self.dt))
        vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

        total_size = self.n_stations * self.n_time_series

        def build_channel_embed(ifind):
            if len(ifind) == 0:
                return torch.zeros((self.n_stations, self.n_time_series), device=self.device)

            nearest_index = np.round((self.P[ifind, 0] - self.T_start) / self.dt).astype(int)
            indices = nearest_index.reshape(-1, 1) + vec_repeat.reshape(1, -1)

            imask = (indices >= 0) & (indices < self.n_time_series)
            indices_clamped = np.clip(indices, 0, self.n_time_series - 1)

            time_vals = self.P[ifind, 0].reshape(-1, 1) - abs_time_ref[indices_clamped]
            vals = (imask * np.exp(-0.5 * (time_vals**2) / (self.kernel_sig_t**2))).reshape(-1)

            sta_ids = self.P[ifind, 1].astype(int)
            write_indices = (indices_clamped + sta_ids.reshape(-1, 1) * self.n_time_series).reshape(-1)

            embed_1d = scatter(
                torch.as_tensor(vals, dtype=torch.float32, device=self.device),
                torch.as_tensor(write_indices, dtype=torch.long, device=self.device),
                dim=0,
                dim_size=total_size,
                reduce="max",
            )
            return embed_1d.view(self.n_stations, self.n_time_series)

        # Separate phase envelopes
        self.embed_p = build_channel_embed(ifind_p)
        self.embed_s = build_channel_embed(ifind_s)

        self.embed_p[:, 0], self.embed_p[:, -1] = 0.0, 0.0
        self.embed_s[:, 0], self.embed_s[:, -1] = 0.0, 0.0

        # Combined envelope (all phase types regardless of phase ID)
        self.embed_all = torch.maximum(self.embed_p, self.embed_s)

        if self.use_sign_input:
            self.slope_embed_p = torch.sign(-1.0 * torch.diff(self.embed_p, append=self.embed_p[:, [-1]], dim=1))
            self.slope_embed_s = torch.sign(-1.0 * torch.diff(self.embed_s, append=self.embed_s[:, [-1]], dim=1))

    def extract_inputs(self, t0, min_t=0.0, max_t=300.0, t_win=10.0):
        t0_val = float(np.squeeze(t0))

        if self.n_edges == 0:
            Inpts = [torch.zeros((0, 4), device=self.device)]
            Masks = [torch.zeros((0, 4), device=self.device)]
            return [Inpts, Masks], [[], [], [], []]

        # 1. Expected travel time arrivals per edge
        arrival_time_p = self.trv_edges_gpu[:, 0] + t0_val
        arrival_time_s = self.trv_edges_gpu[:, 1] + t0_val

        trv_out_ind_p = torch.round((arrival_time_p - self.T_start) / self.dt).long()
        trv_out_ind_s = torch.round((arrival_time_s - self.T_start) / self.dt).long()

        valid_p = (trv_out_ind_p >= 0) & (trv_out_ind_p < self.n_time_series)
        valid_s = (trv_out_ind_s >= 0) & (trv_out_ind_s < self.n_time_series)

        clamp_p = torch.clamp(trv_out_ind_p, 0, self.n_time_series - 1)
        clamp_s = torch.clamp(trv_out_ind_s, 0, self.n_time_series - 1)

        # 2. Extract Channels:
        # Col 0: P moveout checked against ALL picks (Phase type ignored)
        col0 = self.embed_all[self.sta_ids_gpu, clamp_p] * valid_p
        # Col 1: S moveout checked against ALL picks (Phase type ignored)
        col1 = self.embed_all[self.sta_ids_gpu, clamp_s] * valid_s

        # Col 2: P moveout checked against P picks ONLY
        col2 = self.embed_p[self.sta_ids_gpu, clamp_p] * valid_p
        # Col 3: S moveout checked against S picks ONLY
        col3 = self.embed_s[self.sta_ids_gpu, clamp_s] * valid_s

        val_embed = torch.stack((col0, col1, col2, col3), dim=1)

        Inpts = [val_embed]
        Masks = [1.0 * (torch.abs(val_embed) > 0.01)]

        # 3. Pick Extraction Window
        t_center = t0_val + min_t + (max_t - min_t) / 2.0
        r = float(t_win) + (max_t - min_t) / 2.0

        p_start = np.searchsorted(self.P[:, 0], t_center - r, side="left")
        p_end = np.searchsorted(self.P[:, 0], t_center + r, side="right")
        P_slice = self.P[p_start:p_end]

        perm_vec = -1 * np.ones(self.n_stations, dtype=int)
        perm_vec[self.ind_use] = np.arange(len(self.ind_use))

        indices = perm_vec[P_slice[:, 1].astype(int)]
        ineed = np.where(indices > -1)[0]

        times = P_slice[ineed, 0]
        indices = indices[ineed]
        phase_vals = P_slice[ineed, 4]
        meta_filtered = P_slice[ineed]

        lex_sort = np.lexsort((times, indices))

        picks = [
            [times[lex_sort] - t0_val],
            [indices[lex_sort]],
            [phase_vals[lex_sort]],
            [meta_filtered[lex_sort]],
        ]

        return [Inpts, Masks], picks



# import numpy as np
# import torch


# class TopKSeismicEmbeddingEngine:
#     def __init__(
#         self,
#         P,
#         locs,
#         ind_use,
#         A_src_in_sta=None,
#         trv_times=None,
#         x_grid=None,
#         dt=0.19,
#         kernel_sig_t=2.84730416,
#         t_pad=100.0,
#         k_nearest=2,
#         precompute=True,
#         device="cpu",
#     ):
#         self.device = device
#         self.dt = float(dt)
#         self.kernel_sig_t = float(kernel_sig_t)
#         self.t_pad = float(t_pad)
#         self.k = k_nearest
#         self.locs = locs
#         self.ind_use = np.asanyarray(ind_use)
#         self.n_stations = len(locs)

#         # 1. Graph Edges & Travel Times
#         self.x_grid = x_grid
#         if A_src_in_sta is not None:
#             self.A_src_in_sta = A_src_in_sta
#             self.n_edges = len(A_src_in_sta[0])

#             sta_idx_local = A_src_in_sta[0]
#             edge_global_sta = self.ind_use[sta_idx_local].astype(int)
#             self.sta_ids_gpu = torch.as_tensor(edge_global_sta, device=self.device).long()

#             src_indices = A_src_in_sta[1]
#             self.src_ids_gpu = torch.as_tensor(src_indices, device=self.device).long()

#             if trv_times is not None:
#                 trv_sliced = trv_times[src_indices, edge_global_sta, :]
#                 self.trv_edges_gpu = torch.as_tensor(trv_sliced, device=self.device, dtype=torch.float32)
#             else:
#                 self.trv_edges_gpu = None
#         else:
#             self.n_edges = 0
#             self.sta_ids_gpu = None
#             self.src_ids_gpu = None
#             self.trv_edges_gpu = None

#         # 2. Setup Picks & Build
#         self.update_picks(P)
#         if precompute and len(self.P) > 0:
#             self._build_topk_global_embedding()

#     def update_picks(self, P_new):
#         """Swaps or updates the pick matrix P."""
#         sta_mask = np.isin(P_new[:, 1].astype(int), self.ind_use)
#         P_filtered = P_new[sta_mask]

#         if len(P_filtered) == 0:
#             self.P = np.empty((0, 5))
#             return

#         sort_idx = np.argsort(P_filtered[:, 0])
#         self.P = P_filtered[sort_idx]

#         raw_start = self.P[0, 0] - self.t_pad
#         self.T_start = float(np.floor(raw_start / self.dt) * self.dt)
#         self.T_end = float(np.max(self.P[:, 0]) + self.t_pad)
#         self.n_time_series = int(np.round((self.T_end - self.T_start) / self.dt)) + 1

#     def _build_topk_global_embedding(self):
#         """Precomputes global grids storing Top-K arrivals per time bin."""
#         abs_time_ref = self.T_start + np.arange(self.n_time_series) * self.dt

#         ifind_p = np.where(self.P[:, 4] == 0)[0]
#         ifind_s = np.where(self.P[:, 4] == 1)[0]

#         num_index_extra = int(np.ceil(3.0 * self.kernel_sig_t / self.dt))
#         vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

#         def build_channel_topk(ifind):
#             # Shape: (N_stations, K, N_time_series)
#             grid = torch.zeros((self.n_stations, self.k, self.n_time_series), device=self.device)
#             if len(ifind) == 0:
#                 return grid

#             nearest_index = np.round((self.P[ifind, 0] - self.T_start) / self.dt).astype(int)
#             indices = nearest_index.reshape(-1, 1) + vec_repeat.reshape(1, -1)

#             imask = (indices >= 0) & (indices < self.n_time_series)
#             indices_clamped = np.clip(indices, 0, self.n_time_series - 1)

#             time_vals = self.P[ifind, 0].reshape(-1, 1) - abs_time_ref[indices_clamped]
#             vals = imask * np.exp(-0.5 * (time_vals**2) / (self.kernel_sig_t**2))

#             sta_ids = self.P[ifind, 1].astype(int)

#             # Insert pick responses into station grids and maintain top-k values
#             for idx, sta_id in enumerate(sta_ids):
#                 t_idx = indices_clamped[idx]
#                 v_slice = torch.as_tensor(vals[idx], dtype=torch.float32, device=self.device)
                
#                 # Stack incoming values with current grid state and extract top-k
#                 combined = torch.cat([grid[sta_id, :, t_idx], v_slice.unsqueeze(0)], dim=0)
#                 grid[sta_id, :, t_idx] = torch.topk(combined, k=self.k, dim=0).values

#             return grid

#         self.embed_p = build_channel_topk(ifind_p)
#         self.embed_s = build_channel_topk(ifind_s)

#         # Combined phase envelope across top-k
#         combined_all = torch.cat([self.embed_p, self.embed_s], dim=1)
#         self.embed_all = torch.topk(combined_all, k=self.k, dim=1).values

#     def extract_inputs(self, t0, min_t=0.0, max_t=300.0, t_win=10.0):
#         t0_val = float(np.squeeze(t0))

#         if self.n_edges == 0:
#             Inpts = [torch.zeros((0, 4 * self.k), device=self.device)]
#             Masks = [torch.zeros((0, 4 * self.k), device=self.device)]
#             return [Inpts, Masks], [[], [], [], []]

#         # Expected arrival times
#         arrival_time_p = self.trv_edges_gpu[:, 0] + t0_val
#         arrival_time_s = self.trv_edges_gpu[:, 1] + t0_val

#         trv_out_ind_p = torch.round((arrival_time_p - self.T_start) / self.dt).long()
#         trv_out_ind_s = torch.round((arrival_time_s - self.T_start) / self.dt).long()

#         valid_p = ((trv_out_ind_p >= 0) & (trv_out_ind_p < self.n_time_series)).unsqueeze(-1)
#         valid_s = ((trv_out_ind_s >= 0) & (trv_out_ind_s < self.n_time_series)).unsqueeze(-1)

#         clamp_p = torch.clamp(trv_out_ind_p, 0, self.n_time_series - 1)
#         clamp_s = torch.clamp(trv_out_ind_s, 0, self.n_time_series - 1)

#         # Sample Top-K values per edge -> output shape: (n_edges, K)
#         col0 = self.embed_all[self.sta_ids_gpu, :, clamp_p] * valid_p  # P-moveout against ALL
#         col1 = self.embed_all[self.sta_ids_gpu, :, clamp_s] * valid_s  # S-moveout against ALL
#         col2 = self.embed_p[self.sta_ids_gpu, :, clamp_p] * valid_p    # P-moveout against P
#         col3 = self.embed_s[self.sta_ids_gpu, :, clamp_s] * valid_s    # S-moveout against S

#         # Concatenate channels along feature dimension: shape -> (n_edges, 4 * K)
#         val_embed = torch.cat((col0, col1, col2, col3), dim=-1)

#         Inpts = [val_embed]
#         Masks = [1.0 * (torch.abs(val_embed) > 0.01)]

#         # Pick extraction window
#         t_center = t0_val + min_t + (max_t - min_t) / 2.0
#         r = float(t_win) + (max_t - min_t) / 2.0

#         p_start = np.searchsorted(self.P[:, 0], t_center - r, side="left")
#         p_end = np.searchsorted(self.P[:, 0], t_center + r, side="right")
#         P_slice = self.P[p_start:p_end]

#         perm_vec = -1 * np.ones(self.n_stations, dtype=int)
#         perm_vec[self.ind_use] = np.arange(len(self.ind_use))

#         indices = perm_vec[P_slice[:, 1].astype(int)]
#         ineed = np.where(indices > -1)[0]

#         times = P_slice[ineed, 0]
#         indices = indices[ineed]
#         phase_vals = P_slice[ineed, 4]
#         meta_filtered = P_slice[ineed]

#         lex_sort = np.lexsort((times, indices))

#         picks = [
#             [times[lex_sort] - t0_val],
#             [indices[lex_sort]],
#             [phase_vals[lex_sort]],
#             [meta_filtered[lex_sort]],
#         ]

#         return [Inpts, Masks], picks


# class ExactTopKSeismicEngine:
#     """Calculates exact sub-grid Top-K nearest arrivals directly on GPU edges."""

#     def __init__(
#         self,
#         P,
#         locs,
#         ind_use,
#         A_src_in_sta=None,
#         trv_times=None,
#         kernel_sig_t=2.84730416,
#         k_nearest=2,
#         device="cpu",
#     ):
#         self.device = device
#         self.kernel_sig_t = float(kernel_sig_t)
#         self.k = k_nearest
#         self.locs = locs
#         self.ind_use = np.asanyarray(ind_use)
#         self.n_stations = len(locs)

#         if A_src_in_sta is not None:
#             self.n_edges = len(A_src_in_sta[0])
#             sta_idx_local = A_src_in_sta[0]
#             edge_global_sta = self.ind_use[sta_idx_local].astype(int)
#             self.sta_ids_gpu = torch.as_tensor(edge_global_sta, device=self.device).long()

#             src_indices = A_src_in_sta[1]
#             if trv_times is not None:
#                 trv_sliced = trv_times[src_indices, edge_global_sta, :]
#                 self.trv_edges_gpu = torch.as_tensor(trv_sliced, device=self.device, dtype=torch.float32)
#         else:
#             self.n_edges = 0

#         self.update_picks(P)

#     def update_picks(self, P_new):
#         sta_mask = np.isin(P_new[:, 1].astype(int), self.ind_use)
#         self.P = P_new[sta_mask]
#         self.P_times_gpu = torch.as_tensor(self.P[:, 0], device=self.device, dtype=torch.float32)
#         self.P_sta_gpu = torch.as_tensor(self.P[:, 1], device=self.device, dtype=torch.long)
#         self.P_phase_gpu = torch.as_tensor(self.P[:, 4], device=self.device, dtype=torch.long)

#     def _get_topk_gaussian_for_arrival(self, arrival_times, phase_filter=None):
#         """Finds top-K nearest picks to arrival times on each station edge."""
#         # Matrix of time differences: (N_edges, N_picks)
#         time_diffs = torch.abs(arrival_times.unsqueeze(1) - self.P_times_gpu.unsqueeze(0))

#         # Station match mask
#         sta_match = self.sta_ids_gpu.unsqueeze(1) == self.P_sta_gpu.unsqueeze(0)

#         if phase_filter is not None:
#             phase_match = self.P_phase_gpu.unsqueeze(0) == phase_filter
#             valid_mask = sta_match & phase_match
#         else:
#             valid_mask = sta_match

#         # Mask out mismatched station picks with infinity
#         time_diffs = torch.where(valid_mask, time_diffs, torch.tensor(float("inf"), device=self.device))

#         # Smallest K time offsets
#         topk_diffs, _ = torch.topk(time_diffs, k=self.k, dim=1, largest=False)

#         # Convert to Gaussian misfits
#         gaussians = torch.exp(-0.5 * (topk_diffs / self.kernel_sig_t) ** 2)
#         return torch.nan_to_num(gaussians, nan=0.0)

#     def extract_inputs(self, t0, min_t=0.0, max_t=300.0, t_win=10.0):
#         t0_val = float(np.squeeze(t0))

#         arrival_p = self.trv_edges_gpu[:, 0] + t0_val
#         arrival_s = self.trv_edges_gpu[:, 1] + t0_val

#         col0 = self._get_topk_gaussian_for_arrival(arrival_p, phase_filter=None)
#         col1 = self._get_topk_gaussian_for_arrival(arrival_s, phase_filter=None)
#         col2 = self._get_topk_gaussian_for_arrival(arrival_p, phase_filter=0)
#         col3 = self._get_topk_gaussian_for_arrival(arrival_s, phase_filter=1)

#         val_embed = torch.cat((col0, col1, col2, col3), dim=-1)
#         Masks = [1.0 * (val_embed > 0.01)]

#         return [val_embed, Masks]


import numpy as np
import torch






class TopKEmbeddingEngine:
    """
    Day-scale engine: rasterize Top-K + signed residuals onto a time grid once,
    then extract_inputs(t0) is a gather (same complexity as the original class).

    val_embed shape: (n_edges, 4 * 3k)
    layout per block (all@P, all@S, P@P, S@S):
        [gauss_0..k-1 | tanh(z)_0..k-1 | valid_0..k-1]
    original 4 channels == columns [0, 3k, 6k, 9k]
    """

    def __init__(
        self,
        P,
        locs,
        ind_use,
        A_src_in_sta=None,
        trv_times=None,
        dt=0.19,
        kernel_sig_t=2.84730416,
        t_pad=100.0,
        k_top=2,
        device="cpu",
    ):
        self.device = device
        self.dt = float(dt)
        self.sig_t = float(kernel_sig_t)
        self.t_pad = float(t_pad)
        self.k = int(k_top)
        self.locs = locs
        self.ind_use = np.asarray(ind_use)
        self.n_stations = len(locs)
        self.n_used = len(self.ind_use)

        max_sta = int(self.ind_use.max()) if self.n_used else 0
        self.sta_id_to_local = torch.full(
            (max_sta + 1,), -1, device=device, dtype=torch.long
        )
        if self.n_used:
            self.sta_id_to_local[
                torch.as_tensor(self.ind_use, device=device, dtype=torch.long)
            ] = torch.arange(self.n_used, device=device, dtype=torch.long)

        if A_src_in_sta is not None:
            self.n_edges = len(A_src_in_sta[0])
            self.edge_sta_local = torch.as_tensor(
                A_src_in_sta[0], device=device, dtype=torch.long
            )
            edge_global = self.ind_use[np.asarray(A_src_in_sta[0])]
            src_idx = np.asarray(A_src_in_sta[1])
            self.trv_edges_gpu = (
                torch.as_tensor(
                    np.asarray(trv_times)[src_idx, edge_global, :],
                    device=device,
                    dtype=torch.float32,
                )
                if trv_times is not None
                else None
            )
        else:
            self.n_edges = 0
            self.edge_sta_local = None
            self.trv_edges_gpu = None

        self.grids = None  # (3, n_used, n_bins, 3k)
        self.T_start = 0.0
        self.n_bins = 1
        self.P = np.empty((0, 5))
        self.update_picks(P)

    def update_picks(self, P_new):
        """Call when the day's pick set changes — not inside the t0 loop."""
        P_new = np.asarray(P_new)
        if P_new.size == 0:
            self.P = np.empty((0, 5))
            self.T_start, self.n_bins = 0.0, 1
            self.grids = torch.zeros(
                (3, self.n_used, 1, 3 * self.k), device=self.device
            )
            return

        P_f = P_new[np.isin(P_new[:, 1].astype(int), self.ind_use)]
        if len(P_f) == 0:
            self.P = np.empty((0, 5))
            self.T_start, self.n_bins = 0.0, 1
            self.grids = torch.zeros(
                (3, self.n_used, 1, 3 * self.k), device=self.device
            )
            return

        self.P = P_f[np.argsort(P_f[:, 0])]
        raw_start = self.P[0, 0] - self.t_pad
        self.T_start = float(np.floor(raw_start / self.dt) * self.dt)
        T_end = float(self.P[-1, 0] + self.t_pad)
        self.n_bins = int(np.round((T_end - self.T_start) / self.dt)) + 1
        self._rasterize_grid()

    def _rasterize_grid(self):
        """Vectorized Top-K raster, same splat pattern as SeismicEmbeddingEngine."""
        k = self.k
        n_bins = self.n_bins
        n_used = self.n_used
        device = self.device
        dim_size = n_used * n_bins

        times = torch.as_tensor(self.P[:, 0], device=device, dtype=torch.float32)
        abs_sta = torch.as_tensor(self.P[:, 1], device=device, dtype=torch.long)
        phases = torch.as_tensor(self.P[:, 4], device=device, dtype=torch.long)
        local = self.sta_id_to_local[abs_sta.clamp(0, self.sta_id_to_local.numel() - 1)]
        ok = local >= 0
        times, local, phases = times[ok], local[ok], phases[ok]

        scale_window = 1.0
        # t_keep = 40.0   # seconds; 2nd/3rd picks stored out to ±t_keep
        num_extra = int(np.ceil(scale_window * 3.0 * self.sig_t / self.dt))

        # num_extra = int(np.ceil(3.0 * self.sig_t / self.dt))
        vec = torch.arange(-num_extra, num_extra + 1, device=device)
        grids = torch.zeros((3, n_used, n_bins, 3 * k), device=device)

        def splat_target(t_pick, sta_local):
            if t_pick.numel() == 0:
                return torch.zeros(n_used, n_bins, 3 * k, device=device)

            nearest = torch.round((t_pick - self.T_start) / self.dt).long()
            idx = nearest.unsqueeze(1) + vec.unsqueeze(0)          # (N, W)
            inb = (idx >= 0) & (idx < n_bins)
            icl = idx.clamp(0, n_bins - 1)
            grid_t = self.T_start + icl.to(torch.float32) * self.dt
            signed = grid_t - t_pick.unsqueeze(1)                  # pred - pick
            abs_dt = signed.abs()

            write = (icl + sta_local.unsqueeze(1) * n_bins).reshape(-1)
            signed_f = signed.reshape(-1)
            abs_f = torch.where(inb.reshape(-1), abs_dt.reshape(-1), abs_dt.new_tensor(1e30))
            valid_f = inb.reshape(-1)

            gauss_ch, sign_ch, val_ch = [], [], []
            abs_work = abs_f.clone()
            inf = abs_work.new_tensor(1e30)

            for rank in range(k):
                min_abs = torch.full((dim_size,), 1e30, device=device)
                min_abs.scatter_reduce_(0, write, abs_work, reduce="amin")

                won = valid_f & (abs_work <= min_abs[write] + 1e-6) & (min_abs[write] < 1e29)
                signed_acc = torch.zeros(dim_size, device=device)
                cnt = torch.zeros(dim_size, device=device)
                signed_acc.scatter_add_(0, write, torch.where(won, signed_f, signed_f.new_zeros(())))
                cnt.scatter_add_(0, write, won.float())
                signed_win = signed_acc / cnt.clamp(min=1.0)
                good = (cnt > 0) & (min_abs < 1e29)

                sig_rank = self.sig_t * (1.0 if rank == 0 else scale_window)
                z = signed_win / sig_rank

                # z = signed_win / self.sig_t
                gauss_ch.append(torch.exp(-0.5 * z * z) * good.float())
                sign_ch.append(torch.tanh(z) * good.float())
                val_ch.append(good.float())

                abs_work = torch.where(won, inf, abs_work)         # peel winner, next k

            feat = torch.cat(
                [torch.stack(gauss_ch, 1), torch.stack(sign_ch, 1), torch.stack(val_ch, 1)],
                dim=1,
            )  # (dim_size, 3k)
            return feat.view(n_used, n_bins, 3 * k)

        masks = (
            torch.ones_like(phases, dtype=torch.bool),
            phases == 0,
            phases == 1,
        )
        for tgt, m in enumerate(masks):
            grids[tgt] = splat_target(times[m], local[m])

        grids[:, :, 0, :] = 0
        grids[:, :, -1, :] = 0
        self.grids = grids


    def extract_inputs(self, t0, min_t=0.0, max_t=300.0, t_win=10.0, skip_picks = False):
        t0_val = float(np.squeeze(t0))

        if self.n_edges == 0 or self.trv_edges_gpu is None:
            z = torch.zeros((0, 4 * 3 * self.k), device=self.device)
            empty_picks = [[], [], [], []]
            return [z], [(z.abs() > 0.01).float()], empty_picks

        p_arr = self.trv_edges_gpu[:, 0] + t0_val
        s_arr = self.trv_edges_gpu[:, 1] + t0_val
        p_bin = torch.round((p_arr - self.T_start) / self.dt).long()
        s_bin = torch.round((s_arr - self.T_start) / self.dt).long()
        valid_p = (p_bin >= 0) & (p_bin < self.n_bins)
        valid_s = (s_bin >= 0) & (s_bin < self.n_bins)
        p_bin = p_bin.clamp(0, self.n_bins - 1)
        s_bin = s_bin.clamp(0, self.n_bins - 1)
        sta = self.edge_sta_local

        g0 = self.grids[0, sta, p_bin] * valid_p.unsqueeze(1)
        g1 = self.grids[0, sta, s_bin] * valid_s.unsqueeze(1)
        g2 = self.grids[1, sta, p_bin] * valid_p.unsqueeze(1)
        g3 = self.grids[2, sta, s_bin] * valid_s.unsqueeze(1)
        val = torch.cat((g0, g1, g2, g3), dim=-1)

        k = self.k
        nearest = val[:, [0, 3 * k, 6 * k, 9 * k]]
        masks = (nearest.abs() > 0.01).float()

        picks = self._slice_picks(t0_val, min_t, max_t, t_win) if skip_picks == False else [[], [], [], []]

        return [[val], [masks]], picks

    def _slice_picks(self, t0_val, min_t, max_t, t_win):
        if len(self.P) == 0:
            return [[], [], [], []]

        t_center = t0_val + min_t + (max_t - min_t) / 2.0
        r = float(t_win) + (max_t - min_t) / 2.0
        p0 = np.searchsorted(self.P[:, 0], t_center - r, side="left")
        p1 = np.searchsorted(self.P[:, 0], t_center + r, side="right")
        sl = self.P[p0:p1]
        if len(sl) == 0:
            return [[], [], [], []]

        perm = -np.ones(self.n_stations, dtype=int)
        perm[self.ind_use] = np.arange(self.n_used)
        idx = perm[sl[:, 1].astype(int)]
        keep = idx >= 0
        times = sl[keep, 0]
        indices = idx[keep]
        phases = sl[keep, 4]
        meta = sl[keep]
        order = np.lexsort((times, indices))
        return [
            [times[order] - t0_val],
            [indices[order]],
            [phases[order]],
            [meta[order]]]



class TopKEmbeddingEngine1:
    """
    Day-scale engine: rasterize Top-K + signed residuals once, extract_inputs is a gather.
    val shape (n_edges, 4 * 3k); blocks all@P, all@S, P@P, S@S
    each block [gauss_0..k-1 | tanh_0..k-1 | valid_0..k-1]
    original 4 channels == columns [0, 3k, 6k, 9k]
    """

    def __init__(
        self,
        P,
        locs,
        ind_use,
        A_src_in_sta=None,
        trv_times=None,
        dt=0.19,
        kernel_sig_t=2.84730416,
        t_pad=100.0,
        k_top=2,
        device="cpu",
        compute_device=None,
        store_on_cpu=None,
        sta_chunk=32,
        scale_window=1.0,
    ):
        self.device = torch.device(device)
        self.compute_device = torch.device(
            compute_device if compute_device is not None else device
        )
        self.store_on_cpu = store_on_cpu
        self.sta_chunk = int(sta_chunk)
        self.scale_window = float(scale_window)
        self.dt = float(dt)
        self.sig_t = float(kernel_sig_t)
        self.t_pad = float(t_pad)
        self.k = int(k_top)
        self.locs = locs
        self.ind_use = np.asarray(ind_use)
        self.n_stations = len(locs)
        self.n_used = len(self.ind_use)
        max_sta = int(self.ind_use.max()) if self.n_used else 0
        self.sta_id_to_local = torch.full(
            (max_sta + 1,), -1, device=self.compute_device, dtype=torch.long
        )
        if self.n_used:
            self.sta_id_to_local[
                torch.as_tensor(self.ind_use, device=self.compute_device, dtype=torch.long)
            ] = torch.arange(self.n_used, device=self.compute_device, dtype=torch.long)
        if A_src_in_sta is not None:
            self.n_edges = len(A_src_in_sta[0])
            self.edge_sta_local = torch.as_tensor(
                A_src_in_sta[0], device=self.compute_device, dtype=torch.long
            )
            edge_global = self.ind_use[np.asarray(A_src_in_sta[0])]
            src_idx = np.asarray(A_src_in_sta[1])
            self.trv_edges_gpu = (
                torch.as_tensor(
                    np.asarray(trv_times)[src_idx, edge_global, :],
                    device=self.compute_device,
                    dtype=torch.float32,
                )
                if trv_times is not None
                else None
            )
        else:
            self.n_edges = 0
            self.edge_sta_local = None
            self.trv_edges_gpu = None
        self.grids = None
        self._store_device = self.compute_device
        self.T_start = 0.0
        self.n_bins = 1
        self.P = np.empty((0, 5))
        self.update_picks(P)

    def _grid_nbytes(self, n_bins):
        return 3 * self.n_used * n_bins * (3 * self.k) * 4

    def _choose_store_cpu(self, n_bins):
        if self.store_on_cpu is not None:
            return bool(self.store_on_cpu)
        return self._grid_nbytes(n_bins) > int(1.5e9) or (self.n_used * n_bins > 2_000_000)

    def update_picks(self, P_new):
        P_new = np.asarray(P_new)
        empty = (
            (3, self.n_used, 1, 3 * self.k)
        )
        if P_new.size == 0:
            self.P = np.empty((0, 5))
            self.T_start, self.n_bins = 0.0, 1
            self.grids = torch.zeros(empty, device=self.compute_device)
            return
        P_f = P_new[np.isin(P_new[:, 1].astype(int), self.ind_use)]
        if len(P_f) == 0:
            self.P = np.empty((0, 5))
            self.T_start, self.n_bins = 0.0, 1
            self.grids = torch.zeros(empty, device=self.compute_device)
            return
        self.P = P_f[np.argsort(P_f[:, 0])]
        raw_start = self.P[0, 0] - self.t_pad
        self.T_start = float(np.floor(raw_start / self.dt) * self.dt)
        T_end = float(self.P[-1, 0] + self.t_pad)
        self.n_bins = int(np.round((T_end - self.T_start) / self.dt)) + 1
        self._rasterize_grid()

    def _splat_block(self, t_pick, sta_local, n_block, n_bins, vec, device):
        k = self.k
        dim_size = n_block * n_bins
        if t_pick.numel() == 0:
            return torch.zeros(n_block, n_bins, 3 * k, device=device)
        nearest = torch.round((t_pick - self.T_start) / self.dt).long()
        idx = nearest.unsqueeze(1) + vec.unsqueeze(0)
        inb = (idx >= 0) & (idx < n_bins)
        icl = idx.clamp(0, n_bins - 1)
        grid_t = self.T_start + icl.to(torch.float32) * self.dt
        signed = grid_t - t_pick.unsqueeze(1)
        write = (icl + sta_local.unsqueeze(1) * n_bins).reshape(-1)
        signed_f = signed.reshape(-1)
        abs_work = torch.where(
            inb.reshape(-1), signed.abs().reshape(-1), signed.new_tensor(1e30)
        )
        valid_f = inb.reshape(-1)
        inf = abs_work.new_tensor(1e30)
        gauss_ch, sign_ch, val_ch = [], [], []
        sw = self.scale_window
        for rank in range(k):
            min_abs = torch.full((dim_size,), 1e30, device=device)
            min_abs.scatter_reduce_(0, write, abs_work, reduce="amin")
            won = (
                valid_f
                & (abs_work <= min_abs[write] + 1e-6)
                & (min_abs[write] < 1e29)
            )
            signed_acc = torch.zeros(dim_size, device=device)
            cnt = torch.zeros(dim_size, device=device)
            signed_acc.scatter_add_(
                0, write, torch.where(won, signed_f, signed_f.new_zeros(()))
            )
            cnt.scatter_add_(0, write, won.float())
            signed_win = signed_acc / cnt.clamp(min=1.0)
            good = (cnt > 0) & (min_abs < 1e29)
            z = signed_win / (self.sig_t * (1.0 if rank == 0 else sw))
            gauss_ch.append(torch.exp(-0.5 * z * z) * good.float())
            sign_ch.append(torch.tanh(z) * good.float())
            val_ch.append(good.float())
            abs_work = torch.where(won, inf, abs_work)
        feat = torch.cat(
            [torch.stack(gauss_ch, 1), torch.stack(sign_ch, 1), torch.stack(val_ch, 1)],
            dim=1,
        )
        return feat.view(n_block, n_bins, 3 * k)

    def _rasterize_grid(self):
        k, n_bins, n_used = self.k, self.n_bins, self.n_used
        dev = self.compute_device
        store_cpu = self._choose_store_cpu(n_bins)
        out_dev = torch.device("cpu") if store_cpu else dev
        num_extra = int(np.ceil(3.0 * self.scale_window * self.sig_t / self.dt))
        vec = torch.arange(-num_extra, num_extra + 1, device=dev)

        times = torch.as_tensor(self.P[:, 0], device=dev, dtype=torch.float32)
        abs_sta = torch.as_tensor(self.P[:, 1], device=dev, dtype=torch.long)
        phases = torch.as_tensor(self.P[:, 4], device=dev, dtype=torch.long)
        local = self.sta_id_to_local[abs_sta.clamp(0, self.sta_id_to_local.numel() - 1)]
        ok = local >= 0
        times, local, phases = times[ok], local[ok], phases[ok]

        grids = torch.zeros((3, n_used, n_bins, 3 * k), device=out_dev)
        phase_masks = (
            torch.ones_like(phases, dtype=torch.bool),
            phases == 0,
            phases == 1,
        )

        if store_cpu:
            for tgt, m in enumerate(phase_masks):
                t_all, s_all = times[m], local[m]
                for s0 in range(0, n_used, self.sta_chunk):
                    s1 = min(s0 + self.sta_chunk, n_used)
                    sel = (s_all >= s0) & (s_all < s1)
                    feat = self._splat_block(
                        t_all[sel], s_all[sel] - s0, s1 - s0, n_bins, vec, dev
                    )
                    grids[tgt, s0:s1].copy_(feat.to(out_dev, non_blocking=False))
                    del feat
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        else:
            for tgt, m in enumerate(phase_masks):
                grids[tgt] = self._splat_block(
                    times[m], local[m], n_used, n_bins, vec, dev
                )

        grids[:, :, 0, :] = 0
        grids[:, :, -1, :] = 0
        self.grids = grids
        self._store_device = out_dev
        if self.edge_sta_local is not None:
            self.edge_sta_local = self.edge_sta_local.to(out_dev)
        if self.trv_edges_gpu is not None:
            self.trv_edges_gpu = self.trv_edges_gpu.to(out_dev)

    def extract_inputs(
        self, t0, min_t=0.0, max_t=300.0, t_win=10.0, skip_picks=False, out_device=None
    ):
        t0_val = float(np.squeeze(t0))
        dev = self._store_device
        if self.n_edges == 0 or self.trv_edges_gpu is None:
            z = torch.zeros((0, 4 * 3 * self.k), device=dev)
            return [[z], [(z.abs() > 0.01).float()]], [[], [], [], []]
        p_arr = self.trv_edges_gpu[:, 0] + t0_val
        s_arr = self.trv_edges_gpu[:, 1] + t0_val
        p_bin = torch.round((p_arr - self.T_start) / self.dt).long()
        s_bin = torch.round((s_arr - self.T_start) / self.dt).long()
        valid_p = (p_bin >= 0) & (p_bin < self.n_bins)
        valid_s = (s_bin >= 0) & (s_bin < self.n_bins)
        p_bin = p_bin.clamp(0, self.n_bins - 1)
        s_bin = s_bin.clamp(0, self.n_bins - 1)
        sta = self.edge_sta_local
        g0 = self.grids[0, sta, p_bin] * valid_p.unsqueeze(1)
        g1 = self.grids[0, sta, s_bin] * valid_s.unsqueeze(1)
        g2 = self.grids[1, sta, p_bin] * valid_p.unsqueeze(1)
        g3 = self.grids[2, sta, s_bin] * valid_s.unsqueeze(1)
        val = torch.cat((g0, g1, g2, g3), dim=-1)
        k = self.k
        nearest = val[:, [0, 3 * k, 6 * k, 9 * k]]
        masks = (nearest.abs() > 0.01).float()
        if out_device is not None:
            val = val.to(out_device, non_blocking=True)
            masks = masks.to(out_device, non_blocking=True)
        picks = (
            self._slice_picks(t0_val, min_t, max_t, t_win)
            if not skip_picks
            else [[], [], [], []]
        )
        return [[val], [masks]], picks

    def _slice_picks(self, t0_val, min_t, max_t, t_win):
        if len(self.P) == 0:
            return [[], [], [], []]
        t_center = t0_val + min_t + (max_t - min_t) / 2.0
        r = float(t_win) + (max_t - min_t) / 2.0
        p0 = np.searchsorted(self.P[:, 0], t_center - r, side="left")
        p1 = np.searchsorted(self.P[:, 0], t_center + r, side="right")
        sl = self.P[p0:p1]
        if len(sl) == 0:
            return [[], [], [], []]
        perm = -np.ones(self.n_stations, dtype=int)
        perm[self.ind_use] = np.arange(self.n_used)
        idx = perm[sl[:, 1].astype(int)]
        keep = idx >= 0
        times, indices = sl[keep, 0], idx[keep]
        phases, meta = sl[keep, 4], sl[keep]
        order = np.lexsort((times, indices))
        return [
            [times[order] - t0_val],
            [indices[order]],
            [phases[order]],
            [meta[order]],
        ]

# # full day
# engine = TopKEmbeddingEngine(..., device="cuda", store_on_cpu=True, sta_chunk=32)
# [Inpts, Masks], picks = engine.extract_inputs(t0, ..., out_device="cuda")

# # small training window, stay on GPU
# engine = TopKEmbeddingEngine(..., device="cuda", store_on_cpu=False)





		# assert A_src_in_sta[0].max() == len(ind_use) - 1
		# assert ind_use.max() < len(locs)
		# assert engine_topk.grids.shape[1] == len(ind_use)
		# assert engine_topk.edge_sta_local.max() < len(ind_use)


# 4. Summary Matrix: Which Mode Should You Use?Parameter / Featureprecompute=Trueprecompute=FalseStartup / Init TimeSeveral seconds (allocates GPU matrices)$< 0.001$ seconds
# GPU RAM UsageConstant fixed allocation for whole datasetDynamic / minimal (frees per step)Per-Step Execution SpeedFastest ($O(1)$ GPU matrix slicing)
# Moderate ($O(T_{\text{local}})$ scatter)Best ForStatic offline datasets, long training runsReal-time streaming, massive datasets, rapid prototyping


def extract_input_from_data1(
    trv_pairwise, P, t0, ind_use, locs, x_grid, A_src_in_sta,
    precomputed_embedding=None, trv_times=None, max_t=300.0, min_t=0.0,
    kernel_sig_t=2.84730416, dt=0.19, batch_grids=False, use_asserts=True,
    verbose=False, use_sign_input=False, return_embedding=False, device='cpu'
):
    if verbose:
        st_start = time.time()

    t0_val = float(np.squeeze(t0))
    min_t_val = float(np.squeeze(min_t))
    max_t_val = float(np.squeeze(max_t))
    kernel_sig_t = float(kernel_sig_t)
    dt = float(dt)

    t_offset = 3.0 * kernel_sig_t
    t_min_bound = t0_val + min_t_val - 2.0 * kernel_sig_t
    t_max_bound = t0_val + max_t_val + 2.0 * kernel_sig_t

    # Filter picks in time window
    p_mask = (P[:, 0] > t_min_bound) & (P[:, 0] < t_max_bound)
    P_slice = np.copy(P[p_mask])

    # Filter picks to active stations
    if len(P_slice) > 0:
        tree = cKDTree(ind_use.reshape(-1, 1))
        dist = tree.query(P_slice[:, [1]])[0]
        P_slice = P_slice[np.where(dist == 0)[0]]

    ind_unique = np.sort(np.unique(P_slice[:, 1]).astype(int))
    n_sta_unique = len(ind_unique)

    edge_global_sta = ind_use[A_src_in_sta[0]].astype(int)

    global_to_unique_map = -1 * np.ones(locs.shape[0], dtype=int)
    if n_sta_unique > 0:
        global_to_unique_map[ind_unique] = np.arange(n_sta_unique)

    edge_unique_sta = global_to_unique_map[edge_global_sta]
    ifind = np.where(edge_unique_sta > -1)[0]

    # =========================================================================
    # PATH A: Precomputed Global Embedding
    # =========================================================================
    if precomputed_embedding is not None:
        emb = precomputed_embedding

        if len(ifind) == 0 or n_sta_unique == 0:
            Inpts = [torch.zeros((len(A_src_in_sta[0]), 4), device=device)]
            Masks = [torch.zeros((len(A_src_in_sta[0]), 4), device=device)]
        else:
            if trv_times is None:
                trv_calc = trv_pairwise(
                    torch.Tensor(locs[ind_use]).to(device)[A_src_in_sta[0][ifind]],
                    torch.Tensor(x_grid).to(device)[A_src_in_sta[1][ifind]]
                ).cpu().detach().numpy()
                arrival_time_p = trv_calc[:, 0] + t0_val
                arrival_time_s = trv_calc[:, 1] + t0_val
            else:
                trv_val = trv_times[A_src_in_sta[1][ifind], ind_use[A_src_in_sta[0][ifind]], :]
                arrival_time_p = trv_val[:, 0] + t0_val
                arrival_time_s = trv_val[:, 1] + t0_val

            trv_out_ind_p = np.round((arrival_time_p - emb.T_start) / emb.dt).astype(int)
            trv_out_ind_s = np.round((arrival_time_s - emb.T_start) / emb.dt).astype(int)

            valid_p = (trv_out_ind_p >= 0) & (trv_out_ind_p < emb.n_time_series)
            valid_s = (trv_out_ind_s >= 0) & (trv_out_ind_s < emb.n_time_series)

            clamp_p = np.clip(trv_out_ind_p, 0, emb.n_time_series - 1)
            clamp_s = np.clip(trv_out_ind_s, 0, emb.n_time_series - 1)

            embed_2d = emb.embed.view(emb.n_stations, emb.n_time_series) if emb.embed.ndim == 1 else emb.embed
            embed_p_2d = emb.embed_p.view(emb.n_stations, emb.n_time_series) if emb.embed_p.ndim == 1 else emb.embed_p
            embed_s_2d = emb.embed_s.view(emb.n_stations, emb.n_time_series) if emb.embed_s.ndim == 1 else emb.embed_s

            sta_ids = torch.as_tensor(edge_global_sta[ifind], device=device).long()
            idx_p = torch.as_tensor(clamp_p, device=device).long()
            idx_s = torch.as_tensor(clamp_s, device=device).long()

            # Align indexing strictly: embed_2d sampled at P-index (ch 0) and S-index (ch 1)
            val_embed_p = embed_2d[sta_ids, idx_p] * torch.as_tensor(valid_p, device=device)
            val_embed_s = embed_2d[sta_ids, idx_s] * torch.as_tensor(valid_s, device=device)
            val_embed_p1 = embed_p_2d[sta_ids, idx_p] * torch.as_tensor(valid_p, device=device)
            val_embed_s1 = embed_s_2d[sta_ids, idx_s] * torch.as_tensor(valid_s, device=device)

            if use_sign_input:
                slope_2d = emb.slope_embed.view(emb.n_stations, emb.n_time_series) if emb.slope_embed.ndim == 1 else emb.slope_embed
                slope_p_2d = emb.slope_embed_p.view(emb.n_stations, emb.n_time_series) if emb.slope_embed_p.ndim == 1 else emb.slope_embed_p
                slope_s_2d = emb.slope_embed_s.view(emb.n_stations, emb.n_time_series) if emb.slope_embed_s.ndim == 1 else emb.slope_embed_s

                val_embed_p = val_embed_p * slope_2d[sta_ids, idx_p]
                val_embed_s = val_embed_s * slope_2d[sta_ids, idx_s]
                val_embed_p1 = val_embed_p1 * slope_p_2d[sta_ids, idx_p]
                val_embed_s1 = val_embed_s1 * slope_s_2d[sta_ids, idx_s]

            val_embed = torch.cat((val_embed_p.reshape(-1, 1), val_embed_s.reshape(-1, 1), val_embed_p1.reshape(-1, 1), val_embed_s1.reshape(-1, 1)), dim=1)
            write_indices = torch.Tensor(ifind).long().to(device)

            Inpts = [scatter(val_embed, write_indices, dim=0, dim_size=len(A_src_in_sta[0]), reduce='sum')]
            Masks = [1.0 * (torch.abs(Inpts[-1]) > 0.01)]

    # =========================================================================
    # PATH B: Dynamic On-the-fly Embedding
    # =========================================================================
    else:
        raw_start_b = t0_val + min_t_val - t_offset
        t_start_b = float(np.floor(raw_start_b / dt) * dt)
        t_end_b = t0_val + max_t_val + t_offset
        n_time_series = int(np.round((t_end_b - t_start_b) / dt)) + 1
        abs_time_ref = t_start_b + np.arange(n_time_series) * dt

        ifind_p = np.where(P_slice[:, 4] == 0)[0]
        ifind_s = np.where(P_slice[:, 4] == 1)[0]

        if use_asserts:
            assert (len(ifind_p) + len(ifind_s)) == len(P_slice)

        if n_sta_unique > 0:
            P_ind_perm = global_to_unique_map[P_slice[:, 1].astype(int)]

            nearest_index_p = np.round((P_slice[ifind_p, 0] - abs_time_ref[0]) / dt).astype(int)
            nearest_index_s = np.round((P_slice[ifind_s, 0] - abs_time_ref[0]) / dt).astype(int)

            num_index_extra = int(np.ceil(3.0 * kernel_sig_t / dt))
            vec_repeat = np.arange(-num_index_extra, num_index_extra + 1, dtype=int)

            indices_p = nearest_index_p.reshape(-1, 1) + vec_repeat.reshape(1, -1)
            indices_s = nearest_index_s.reshape(-1, 1) + vec_repeat.reshape(1, -1)

            imask_p = (indices_p >= 0) * (indices_p < n_time_series)
            imask_s = (indices_s >= 0) * (indices_s < n_time_series)

            indices_p_clamped = np.clip(indices_p, 0, n_time_series - 1)
            indices_s_clamped = np.clip(indices_s, 0, n_time_series - 1)

            time_vals_p = P_slice[ifind_p, 0].reshape(-1, 1) - abs_time_ref[indices_p_clamped]
            time_vals_s = P_slice[ifind_s, 0].reshape(-1, 1) - abs_time_ref[indices_s_clamped]

            vals_p = (imask_p * np.exp(-0.5 * (time_vals_p**2) / (kernel_sig_t**2))).reshape(-1)
            vals_s = (imask_s * np.exp(-0.5 * (time_vals_s**2) / (kernel_sig_t**2))).reshape(-1)

            write_indices_p = (indices_p_clamped + P_ind_perm[ifind_p].reshape(-1, 1) * n_time_series).reshape(-1)
            write_indices_s = (indices_s_clamped + P_ind_perm[ifind_s].reshape(-1, 1) * n_time_series).reshape(-1)

            embed_p = scatter(torch.Tensor(vals_p).to(device), torch.Tensor(write_indices_p).long().to(device), dim=0, dim_size=n_time_series * n_sta_unique, reduce='max')
            embed_s = scatter(torch.Tensor(vals_s).to(device), torch.Tensor(write_indices_s).long().to(device), dim=0, dim_size=n_time_series * n_sta_unique, reduce='max')

            embed_p = embed_p.view(n_sta_unique, n_time_series)
            embed_s = embed_s.view(n_sta_unique, n_time_series)

            embed_p[:, 0] = 0.0
            embed_s[:, 0] = 0.0
            embed_p[:, -1] = 0.0
            embed_s[:, -1] = 0.0

            embed = torch.maximum(embed_p, embed_s)
        else:
            embed_p = torch.zeros((0, n_time_series), device=device)
            embed_s = torch.zeros((0, n_time_series), device=device)
            embed = torch.zeros((0, n_time_series), device=device)

        if return_embedding:
            return embed_p, embed_s, ind_unique, abs_time_ref, n_time_series, n_sta_unique

        if len(ifind) == 0 or n_sta_unique == 0:
            Inpts = [torch.zeros((len(A_src_in_sta[0]), 4), device=device)]
            Masks = [torch.zeros((len(A_src_in_sta[0]), 4), device=device)]
        else:
            if trv_times is None:
                trv_calc = trv_pairwise(
                    torch.Tensor(locs[ind_use]).to(device)[A_src_in_sta[0][ifind]],
                    torch.Tensor(x_grid).to(device)[A_src_in_sta[1][ifind]]
                ).cpu().detach().numpy()
                arrival_time_p = trv_calc[:, 0] + t0_val
                arrival_time_s = trv_calc[:, 1] + t0_val
            else:
                trv_val = trv_times[A_src_in_sta[1][ifind], ind_use[A_src_in_sta[0][ifind]], :]
                arrival_time_p = trv_val[:, 0] + t0_val
                arrival_time_s = trv_val[:, 1] + t0_val

            trv_out_ind_p = np.round((arrival_time_p - abs_time_ref[0]) / dt).astype(int)
            trv_out_ind_s = np.round((arrival_time_s - abs_time_ref[0]) / dt).astype(int)

            valid_p = (trv_out_ind_p >= 0) & (trv_out_ind_p < n_time_series)
            valid_s = (trv_out_ind_s >= 0) & (trv_out_ind_s < n_time_series)

            clamp_p = np.clip(trv_out_ind_p, 0, n_time_series - 1)
            clamp_s = np.clip(trv_out_ind_s, 0, n_time_series - 1)

            sta_ids = torch.as_tensor(edge_unique_sta[ifind], device=device).long()
            idx_p = torch.as_tensor(clamp_p, device=device).long()
            idx_s = torch.as_tensor(clamp_s, device=device).long()

            val_embed_p = embed[sta_ids, idx_p] * torch.as_tensor(valid_p, device=device)
            val_embed_s = embed[sta_ids, idx_s] * torch.as_tensor(valid_s, device=device)
            val_embed_p1 = embed_p[sta_ids, idx_p] * torch.as_tensor(valid_p, device=device)
            val_embed_s1 = embed_s[sta_ids, idx_s] * torch.as_tensor(valid_s, device=device)

            if use_sign_input:
                diff_embed = torch.sign(-1.0 * torch.diff(embed, append=embed[:, [-1]], dim=1))
                diff_embed_p = torch.sign(-1.0 * torch.diff(embed_p, append=embed_p[:, [-1]], dim=1))
                diff_embed_s = torch.sign(-1.0 * torch.diff(embed_s, append=embed_s[:, [-1]], dim=1))

                val_embed_p = val_embed_p * diff_embed[sta_ids, idx_p]
                val_embed_s = val_embed_s * diff_embed[sta_ids, idx_s]
                val_embed_p1 = val_embed_p1 * diff_embed_p[sta_ids, idx_p]
                val_embed_s1 = val_embed_s1 * diff_embed_s[sta_ids, idx_s]

            write_indices = torch.Tensor(ifind).long().to(device)
            val_embed = torch.cat((val_embed_p.reshape(-1, 1), val_embed_s.reshape(-1, 1), val_embed_p1.reshape(-1, 1), val_embed_s1.reshape(-1, 1)), dim=1)

            Inpts = [scatter(val_embed, write_indices, dim=0, dim_size=len(A_src_in_sta[0]), reduce='sum')]
            Masks = [1.0 * (torch.abs(Inpts[-1]) > 0.01)]

    # Extract picks
    lp_times, lp_stations, lp_phases, lp_meta = extract_pick_inputs_from_data(
        P_slice, locs, ind_use, np.array([t0_val]), max_t_val, min_t=min_t_val, use_batch=False, verbose=False
    )

    if verbose:
        print(f"batch gen time took {time.time() - st_start:.2f}s")

    return [Inpts, Masks], [lp_times, lp_stations, lp_phases, lp_meta]

	

def build_src_src_product(Ac_src_src, A_src_in_sta, locs, x_grid, device = 'cpu'):

	n_sta = len(locs)

	# A_src_in_sta = torch.Tensor(np.concatenate((np.tile(np.arange(locs.shape[0]), len(x_grid)).reshape(1,-1), np.arange(len(x_grid)).repeat(len(locs), axis = 0).reshape(1,-1)), axis = 0)).long().to(device)
	tree_src_in_sta = cKDTree(A_src_in_sta[0].reshape(-1,1).cpu().detach().numpy())
	lp_fixed_stas = tree_src_in_sta.query_ball_point(np.arange(locs.shape[0]).reshape(-1,1), r = 0)

	degree_of_src_nodes = degree(A_src_in_sta[1])
	cum_count_degree_of_src_nodes = np.concatenate((np.array([0]), np.cumsum(degree_of_src_nodes.cpu().detach().numpy())), axis = 0).astype('int')

	sta_ind_lists = []
	for i in range(x_grid.shape[0]):
		ind_list = -1*np.ones(locs.shape[0])
		ind_list[A_src_in_sta[0,cum_count_degree_of_src_nodes[i]:cum_count_degree_of_src_nodes[i+1]].cpu().detach().numpy()] = np.arange(degree_of_src_nodes[i].item())
		sta_ind_lists.append(ind_list)
	sta_ind_lists = np.hstack(sta_ind_lists).astype('int')

	Ac_prod_src_src = []
	for i in range(locs.shape[0]):
	
		slice_edges = subgraph(A_src_in_sta[1,np.array(lp_fixed_stas[i])], Ac_src_src, relabel_nodes = False)[0].cpu().detach().numpy()

		## This can happen when a station is only linked to one source
		if slice_edges.shape[1] == 0:
			continue

		shift_ind = sta_ind_lists[slice_edges*n_sta + i]
		assert(shift_ind.min() >= 0)
		## For each source, need to find where that station index is in the "order" of the subgraph Cartesian product
		Ac_prod_src_src.append(torch.Tensor(cum_count_degree_of_src_nodes[slice_edges] + shift_ind).to(device))

	Ac_prod_src_src = torch.Tensor(torch.hstack(Ac_prod_src_src)).long().to(device)

	return Ac_prod_src_src

def extract_inputs_adjacencies(trv, locs, ind_use, x_grid, x_grid_trv, x_grid_trv_ref, x_grid_trv_pointers_p, x_grid_trv_pointers_s, ftrns1, graph_params, scale_time = None, device = 'cpu', Ac = False, verbose = False):

	if verbose == True:
		st = time.time()

	k_sta_edges, k_spc_edges, k_time_edges = graph_params

	n_sta = locs.shape[0]
	n_spc = x_grid.shape[0]
	n_sta_slice = len(ind_use)

	k_sta_edges = np.minimum(k_sta_edges, len(ind_use) - 2)

	perm_vec = -1*np.ones(locs.shape[0])
	perm_vec[ind_use] = np.arange(len(ind_use))

	
	A_sta_sta = remove_self_loops(knn(torch.Tensor(ftrns1(locs[ind_use])/1000.0).to(device), torch.Tensor(ftrns1(locs[ind_use])/1000.0).to(device), k = k_sta_edges + 1).flip(0).contiguous())[0]

	if scale_time is None:
		A_src_src = remove_self_loops(knn(torch.Tensor(ftrns1(x_grid)/1000.0).to(device), torch.Tensor(ftrns1(x_grid)/1000.0).to(device), k = k_spc_edges + 1).flip(0).contiguous())[0]
	else:
		A_src_src = remove_self_loops(knn(torch.cat((torch.Tensor(ftrns1(x_grid)/1000.0).to(device), scale_time*torch.Tensor(x_grid[:,3].reshape(-1,1)).to(device)), dim = 1), torch.cat((torch.Tensor(ftrns1(x_grid)/1000.0).to(device), scale_time*torch.Tensor(x_grid[:,3].reshape(-1,1)).to(device)), dim = 1), k = k_spc_edges + 1).flip(0).contiguous())[0]


	if Ac is not False:

		A_src_in_sta = torch.Tensor(np.concatenate((np.tile(np.arange(locs[ind_use].shape[0]), len(x_grid)).reshape(1,-1), np.arange(len(x_grid)).repeat(len(locs[ind_use]), axis = 0).reshape(1,-1)), axis = 0)).long().to(device)

		use_perm_expand = True
		if use_perm_expand == True:
			perm_vec_expand = np.random.permutation(np.arange(x_grid.shape[0])).astype('int')
			Ac_src_src = torch.Tensor(perm_vec_expand[Ac]).long().to(device)
		else:
			perm_vec_expand = np.arange(x_grid.shape[0]).astype('int')
			Ac_src_src = torch.Tensor(perm_vec_expand[Ac]).long().to(device)

		Ac_prod_src_src = build_src_src_product(Ac_src_src, A_src_in_sta, locs[ind_use], x_grid, device = device)

	
	A_prod_sta_sta = (A_sta_sta.repeat(1, n_spc) + n_sta_slice*torch.arange(n_spc).repeat_interleave(n_sta_slice*k_sta_edges).view(1,-1).to(device)).contiguous()
	A_prod_src_src = (n_sta_slice*A_src_src.repeat(1, n_sta_slice) + torch.arange(n_sta_slice).repeat_interleave(n_spc*k_spc_edges).view(1,-1).to(device)).contiguous()	
	A_src_in_prod = torch.cat((torch.arange(n_sta_slice*n_spc).view(1,-1).to(device), torch.arange(n_spc).repeat_interleave(n_sta_slice).view(1,-1).to(device)), dim = 0).contiguous()
	len_dt = len(x_grid_trv_ref)
	A_edges_time_p = x_grid_trv_pointers_p[np.tile(np.arange(k_time_edges*len_dt), n_sta_slice) + (len_dt*k_time_edges)*ind_use.repeat(k_time_edges*len_dt)]
	A_edges_time_s = x_grid_trv_pointers_s[np.tile(np.arange(k_time_edges*len_dt), n_sta_slice) + (len_dt*k_time_edges)*ind_use.repeat(k_time_edges*len_dt)]
	one_vec = np.repeat(ind_use*np.ones(n_sta_slice), k_time_edges*len_dt).astype('int') # also used elsewhere

	## Note: is there an issue in this code? Why is n_sta used here when only locs_use (based on locs[ind_use] is used to define A_edges_time_p and A_edges_time_s?)
	## is it because x_grid_trv_pointers_p and x_grid_trv_pointers_s is based on all of locs? Can check by seeing if for each arrival, A_edges_time_p references the k nearest
	## sources with moveouts nearby that arrival, for any choice of locs_use and picks.
	
	A_edges_time_p = (n_sta_slice*(A_edges_time_p - one_vec)/n_sta) + perm_vec[one_vec] # transform indices, based on subsetting of stations.
	A_edges_time_s = (n_sta_slice*(A_edges_time_s - one_vec)/n_sta) + perm_vec[one_vec] # transform indices, based on subsetting of stations.
	A_edges_ref = x_grid_trv_ref*1 + 0

	assert(A_edges_time_p.max() < n_spc*n_sta_slice) ## Can remove these, after a bit of testing.
	assert(A_edges_time_s.max() < n_spc*n_sta_slice)

	if verbose == True:
		print('batch gen time took %0.2f'%(time.time() - st))

	if Ac is False:

		return [A_sta_sta, A_src_src, A_prod_sta_sta, A_prod_src_src, A_src_in_prod, A_edges_time_p, A_edges_time_s, A_edges_ref] ## Can return data, or, merge this with the update-loss compute, itself (to save read-write time into arrays..)

	else:

		return [A_sta_sta, [A_src_src, Ac_src_src], A_prod_sta_sta, [A_prod_src_src, Ac_prod_src_src], A_src_in_prod, A_edges_time_p, A_edges_time_s, A_edges_ref] ## Can return data, or, merge this with the update-loss compute, itself (to save read-write time into arrays..)


def extract_inputs_adjacencies_subgraph(locs, x_grid, ftrns1, ftrns2, max_deg_offset = 5.0, k_nearest_pairs = 30, k_sta_edges = 10, k_spc_edges = 15, verbose = False, scale_pairwise_sta_in_src_distances = 100e3, scale_deg = 110e3, scale_time = None, Ac = False, A_sta_sta = None, A_src_src = None, A_src_in_sta = None, device = 'cpu'):

	## Connect all source-reciever pairs to their k_nearest_pairs, and those connections within max_deg_offset.
	## By using the K-nn neighbors as well as epsilon-pairs, this ensures all source nodes are at least
	## linked to some stations.
	## Note: can also make the src-src and sta-sta graphs as a combination of k-nn and epsilon-distance graphs

	if verbose == True:
		st = time.time()

	ind_use = np.arange(locs.shape[0])
	locs_use = locs[ind_use]
	n_sta = locs_use.shape[0]

	n_spc = x_grid.shape[0]
	n_sta_slice = len(ind_use)

	# assert(np.max(abs(ind_use - np.arange(locs.shape[0]))) == 0) ## For now, assume ind_use is all of locs

	k_sta_edges = np.minimum(k_sta_edges, len(ind_use) - 2)

	perm_vec = -1*np.ones(locs.shape[0])
	perm_vec[ind_use] = np.arange(len(ind_use))

	## This will put more edges on the longitude or latitude axis, due to the shape of the Earth?

	if A_sta_sta is None:
		A_sta_sta = remove_self_loops(knn(torch.Tensor(ftrns1(locs[ind_use])/1000.0).to(device), torch.Tensor(ftrns1(locs[ind_use])/1000.0).to(device), k = k_sta_edges + 1).flip(0).long().contiguous())[0]

	# A_src_src = remove_self_loops(knn(torch.Tensor(ftrns1(x_grid)/1000.0).to(device), torch.Tensor(ftrns1(x_grid)/1000.0).to(device), k = k_spc_edges + 1).flip(0).long().contiguous())[0]

	if A_src_src is None:
		
		if scale_time is None:
			A_src_src = remove_self_loops(knn(torch.Tensor(ftrns1(x_grid)/1000.0).to(device), torch.Tensor(ftrns1(x_grid)/1000.0).to(device), k = k_spc_edges + 1).flip(0).contiguous())[0]
		else:
			A_src_src = remove_self_loops(knn(torch.cat((torch.Tensor(ftrns1(x_grid)/1000.0).to(device), scale_time*torch.Tensor(x_grid[:,3].reshape(-1,1)).to(device)), dim = 1), torch.cat((torch.Tensor(ftrns1(x_grid)/1000.0).to(device), scale_time*torch.Tensor(x_grid[:,3].reshape(-1,1)).to(device)), dim = 1), k = k_spc_edges + 1).flip(0).contiguous())[0]

	
	## Make "incoming" edges for all sources based on epsilon-distance graphs, since these are the nodes that need nearest stations
	# dist_pairwise_src_locs = np.expand_dims(x_grid[:,0:2], axis = 1) - np.expand_dims(locs[:,0:2], axis = 0)
	dist_pairwise_src_locs = np.expand_dims(ftrns1(x_grid), axis = 1) - np.expand_dims(ftrns1(locs), axis = 0)
	# dist_pairwise_src_locs[:,:,1] = np.mod(dist_pairwise_src_locs[:,:,1], 360.0) ## Modulus on longitude distance
	pairwise_src_locs_distances = np.linalg.norm(dist_pairwise_src_locs, axis = 2)
	ind_src_keep, ind_sta_keep = np.where(pairwise_src_locs_distances < scale_deg*max_deg_offset)

	if A_src_in_sta is None:
		A_src_in_sta_epsilon = torch.cat((torch.Tensor(ind_sta_keep.reshape(1,-1)).to(device), torch.Tensor(ind_src_keep.reshape(1,-1)).to(device)), dim = 0).long()

		## Make "incoming" edges for all sources based on knn, since these are the nodes that need nearest stations
		A_src_in_sta_knn = knn(torch.Tensor(ftrns1(locs[ind_use])/1000.0).to(device), torch.Tensor(ftrns1(x_grid)/1000.0).to(device), k = k_nearest_pairs).flip(0).long().contiguous()

		## Combine edges to a single source-station pairwise set of edges
		A_src_in_sta = torch.cat((A_src_in_sta_epsilon, A_src_in_sta_knn), dim = 1)
		A_src_in_sta = np.unique(A_src_in_sta.cpu().detach().numpy(), axis = 1)
		isort = np.argsort(A_src_in_sta[1,:]) ## Don't need this sort, if using the one below
		A_src_in_sta = A_src_in_sta[:,isort]
		isort = np.lexsort((A_src_in_sta[0], A_src_in_sta[1]))
		A_src_in_sta = torch.Tensor(A_src_in_sta[:,isort]).long().to(device)

	## Create "subgraph" Cartesian product graph edges
	## E.g., the "subgraph" Cartesian product is only "nodes" of pairs of sources-recievers in A_src_in_sta, rather than all pairs locs*x_grid.

	degree_of_src_nodes = degree(A_src_in_sta[1])
	cum_count_degree_of_src_nodes = np.concatenate((np.array([0]), np.cumsum(degree_of_src_nodes.cpu().detach().numpy())), axis = 0).astype('int')

	sta_ind_lists = []
	for i in range(x_grid.shape[0]):
		ind_list = -1*np.ones(locs.shape[0])
		ind_list[A_src_in_sta[0,cum_count_degree_of_src_nodes[i]:cum_count_degree_of_src_nodes[i+1]].cpu().detach().numpy()] = np.arange(degree_of_src_nodes[i].item())
		sta_ind_lists.append(ind_list)
	sta_ind_lists = np.hstack(sta_ind_lists).astype('int')


	## A_src_in_prod : For each entry in A_src, need to determine which subset of A_src_in_sta is incoming.
	## E.g., which set of incoming stations for each pair of (source-station); so, all point source_1 == source_2
	## for source_1 in Source graph and source_2 in Cartesian product graph
	tree_srcs_in_prod = cKDTree(A_src_in_sta[1].cpu().detach().numpy()[:,None])
	lp_src_in_prod = tree_srcs_in_prod.query_ball_point(np.arange(x_grid.shape[0])[:,None], r = 0)
	A_src_in_prod = torch.Tensor(np.hstack([np.concatenate((np.array(lp_src_in_prod[j]).reshape(1,-1), j*np.ones(len(lp_src_in_prod[j])).reshape(1,-1)), axis = 0) for j in range(x_grid.shape[0])])).long().to(device)
	# spatial_vals = torch.Tensor(x_grid[A_src_in_sta[1]] - locs_use[A_src_in_sta[0]] ## This approach assumes all station indices are ordered
	# spatial_vals = torch.Tensor((ftrns1(x_grid[A_src_in_prod[1]]) - ftrns1(locs_use[A_src_in_sta[0][A_src_in_prod[0]]]))/110e3*scale_src_in_prod)
	# spatial_vals = torch.Tensor((ftrns1(x_grid[A_src_in_prod[1].cpu().detach().numpy()]) - ftrns1(locs_use[A_src_in_sta[0][A_src_in_prod[0]].cpu().detach().numpy()]))/scale_pairwise_sta_in_src_distances).to(device)
	# A_src_in_prod = Data(x = spatial_vals, edge_index = A_src_in_prod)

	# spatial_vals = torch.Tensor(x_grid[A_src_in_prod[1].cpu().detach().numpy()] - locs_use[A_src_in_sta[0][A_src_in_prod[0]].cpu().detach().numpy()]).to(device)

	
	A_prod_sta_sta = []
	A_prod_src_src = []

	tree_src_in_sta = cKDTree(A_src_in_sta[0].reshape(-1,1).cpu().detach().numpy())
	lp_fixed_stas = tree_src_in_sta.query_ball_point(np.arange(locs.shape[0]).reshape(-1,1), r = 0)

	for i in range(x_grid.shape[0]):
		# slice_edges = subgraph(A_src_in_sta[0,cum_count_degree_of_src_nodes[i]:cum_count_degree_of_src_nodes[i+1]], A_sta_sta, relabel_nodes = False)[0]
		slice_edges = subgraph(A_src_in_sta[0,cum_count_degree_of_src_nodes[i]:cum_count_degree_of_src_nodes[i+1]], A_sta_sta, relabel_nodes = True)[0]
		A_prod_sta_sta.append(slice_edges + cum_count_degree_of_src_nodes[i])

	for i in range(locs.shape[0]):
	
		slice_edges = subgraph(A_src_in_sta[1,np.array(lp_fixed_stas[i])], A_src_src, relabel_nodes = False)[0].cpu().detach().numpy()

		## This can happen when a station is only linked to one source
		if slice_edges.shape[1] == 0:
			continue

		shift_ind = sta_ind_lists[slice_edges*n_sta + i]
		assert(shift_ind.min() >= 0)
		## For each source, need to find where that station index is in the "order" of the subgraph Cartesian product
		A_prod_src_src.append(torch.Tensor(cum_count_degree_of_src_nodes[slice_edges] + shift_ind).to(device))

	## Make cartesian product graphs
	A_prod_sta_sta = torch.hstack(A_prod_sta_sta).long()
	A_prod_src_src = torch.hstack(A_prod_src_src).long()
	isort = np.lexsort((A_prod_src_src[0].cpu().detach().numpy(), A_prod_src_src[1].cpu().detach().numpy())) # Likely not actually necessary
	A_prod_src_src = A_prod_src_src[:,isort]


	if Ac is not False:
		use_perm_expand = True
		if use_perm_expand == True:
			perm_vec_expand = np.random.permutation(np.arange(x_grid.shape[0])).astype('int')
			Ac_src_src = torch.Tensor(perm_vec_expand[Ac]).long().to(device)
		else:
			perm_vec_expand = np.arange(x_grid.shape[0]).astype('int')
			Ac_src_src = torch.Tensor(perm_vec_expand[Ac]).long().to(device)
		Ac_prod_src_src = build_src_src_product(Ac_src_src, A_src_in_sta, locs[ind_use], x_grid, device = device)

	if Ac is False:

		return [A_sta_sta, A_src_src, A_prod_sta_sta, A_prod_src_src, A_src_in_prod, A_src_in_sta] ## Can return data, or, merge this with the update-loss compute, itself (to save read-write time into arrays..)

	else:

		return [A_sta_sta, [A_src_src, Ac_src_src], A_prod_sta_sta, [A_prod_src_src, Ac_prod_src_src], A_src_in_prod, A_src_in_sta] ## Can return data, or, merge this with the update-loss compute, itself (to save read-write time into arrays..)


def compute_time_embedding_vectors(trv_pairwise, locs, x_grid, A_src_in_sta, max_t, min_t = None, time_shift = None, dt_res = float(eps/15.0), k_times = 10, t_win = 10, device = 'cpu'): ## Note: now calling dt_res and t_win from inside scripts

	## Find sparse set of arrival embedding indices for each station into the subgraph
	trv_out = trv_pairwise(torch.Tensor(locs).to(device)[A_src_in_sta[0]], torch.Tensor(x_grid).to(device)[A_src_in_sta[1]])
	if time_shift is not None: trv_out = trv_out + torch.Tensor(time_shift).to(device)[A_src_in_sta[1]].reshape(-1,1)
	if min_t is None: min_t = 0.0
	
	## Make tree and find look up
	scale_sta_ind = 2.0*(max_t + t_win + dt_res) ## max_t*2.0 ## Note updated scale_sta_ind
	tree_p = cKDTree(np.concatenate((scale_sta_ind*A_src_in_sta[0].cpu().detach().numpy().reshape(-1,1), trv_out[:,0].cpu().detach().numpy().reshape(-1,1)), axis = 1))
	tree_s = cKDTree(np.concatenate((scale_sta_ind*A_src_in_sta[0].cpu().detach().numpy().reshape(-1,1), trv_out[:,1].cpu().detach().numpy().reshape(-1,1)), axis = 1))

	dt_partition = np.arange(-t_win + min_t, max_t + t_win + dt_res, dt_res) ## Note: removing + eps
	sta_ind_range = np.arange(0, len(locs))
	x11, x12 = np.meshgrid(dt_partition, sta_ind_range)
	query_points = np.concatenate((scale_sta_ind*x12.reshape(-1,1), x11.reshape(-1,1)), axis = 1)
	l_dt = len(dt_partition)
	## Query points is ordered by each station, all time steps

	edges_time_p = tree_p.query(query_points, k = k_times)
	edges_time_s = tree_s.query(query_points, k = k_times)
	# assert(edges_time_p[0].max() < 10*max_t)
	# assert(edges_time_s[0].max() < 10*max_t)
	edges_time_p = edges_time_p[1].reshape(-1)
	edges_time_s = edges_time_s[1].reshape(-1)
	assert(edges_time_p.shape[0]/(locs.shape[0]*k_times*len(dt_partition)) == 1)
	assert(edges_time_s.shape[0]/(locs.shape[0]*k_times*len(dt_partition)) == 1)

	return edges_time_p, edges_time_s, dt_partition

def competitive_assignment(w, sta_inds, cost, min_val = 0.02, restrict = None, force_n_sources = None, verbose = False):

	# w is the edges, or weight matrix between sources and arrivals.
	# It's a list of 2d numpy arrays, w = [w1, w2, w3...], where each wi is the
	# weight matrix for phase type i. So usually, w = [wp, ws] (actually, algorithm will probably not work unless it is exactly this!)
	# and wp and ws are shape n_srcs, n_arvs = w[0].shape

	# sta_inds, is the list of station indices, for each of the arrivals, corresponding to entries in the w matrices.
	# E.g., each row of w[0] is the set of all arrivals edge weights to the source for that row of w[0] (using P-wave moveouts)
	# Hence, each row is always referencing the same set of picks (which have arbitrary ordering). But, we need to know which arrivals
	# of this list are associated with each station. So sta_inds just records the index for each arrival. (You could group all arrivals
	# of a given station to be sequential, or not, it doesn't make a difference as long as sta_inds is correct). 

	# The supplemental of Earthquake Arrival Association with Backprojection and Graph Theory explains the
	# pseudocode for making all of the constraint matrices.

	if verbose == True:
		start_time = time()

	n_unique_stations = len(np.unique(sta_inds))
	unique_stations = np.unique(sta_inds)
	n_phases = len(w)

	# Create cost vector c by concatenating all (arrival-source-phase) fitness weight matrices together

	np.random.seed(0)

	for i in range(n_phases):

		w[i][w[i] < min_val] = -1.0*min_val

	n_srcs, n_arvs = w[0].shape

	c = np.concatenate(((-1.0*np.concatenate(w, axis = 0).T).reshape(-1), cost*np.ones(n_srcs)), axis = 0)

	# Initilize constraints A1 - A3, b1 - b3
	# Constraint (1) force each arrival assigned to <= one phase
	# Constraint (2) force each station to have <= 1 phase to each source
	# Constraint (3) force source to be activates if has >= 1 assignment

	A1 = np.zeros((n_arvs, n_phases*n_srcs*n_arvs + n_srcs))
	A2 = np.zeros((n_unique_stations*n_phases*n_srcs, n_phases*n_srcs*n_arvs + n_srcs))
	A3 = np.zeros((n_srcs, n_phases*n_srcs*n_arvs + n_srcs))

	b1 = np.ones((n_arvs, 1))
	b2 = np.ones((n_unique_stations*n_phases*n_srcs, 1))
	b3 = np.zeros((n_srcs, 1))

	# Constraint A1

	for j in range(n_arvs):

		A1[j, j*n_phases*n_srcs:(j + 1)*n_phases*n_srcs] = 1

	# Constraint A2

	sc = 0
	step = n_phases*n_srcs

	for j in range(n_unique_stations):

		ip = np.where(sta_inds == unique_stations[j])[0]
		vec = ip*n_srcs*n_phases

		for k in range(n_srcs):

			for l in range(n_phases):

				for n in range(len(ip)):

					A2[sc, ip[n]*n_srcs*n_phases + k + l*n_srcs] = 1

				sc += 1

	# Constraint A3

	activation_term = -n_phases*n_unique_stations

	vec = np.arange(0, n_phases*n_srcs*n_arvs, n_srcs)

	for j in range(n_srcs):

		A3[j, vec + j] = 1
		A3[j, n_phases*n_srcs*n_arvs + j] = activation_term

	# Concatenate Constraints together

	A = np.concatenate((A1, A2, A3), axis = 0)
	b = np.concatenate((b1, b2, b3), axis = 0)

	# Optional constraints:
	# (1) Restrict activations between pairs of source to <= 1 (this can be used to force a spatio-temporal seperation between active sources)
	# (2) Force a certain number of sources to be active simultaneously

	# Optional Constraint 1

	if restrict is not None:

		O1 = []

		for j in range(len(restrict)):

			vec = np.zeros((1, n_phases*n_srcs*n_arvs + n_srcs))
			vec[0, restrict[j] + n_phases*n_srcs*n_arvs] = 1
			O1.append(vec)

		O1 = np.vstack(O1)
		b1 = np.ones((len(restrict),1))

		A = np.concatenate((A, O1), axis = 0)
		b = np.concatenate((b, b1), axis = 0)

	# Optional Constraint 2

	if force_n_sources is not None:

		O1 = np.zeros((1,n_phases*n_srcs*n_arvs + n_srcs))
		O1[0, n_phases*n_srcs*n_arvs::] = -1
		b1 = -force_n_sources*np.ones((1,1))

		A = np.concatenate((A, O1), axis = 0)
		b = np.concatenate((b, b1), axis = 0)

	# Solve ILP

	x = cp.Variable(n_phases*n_srcs*n_arvs + n_srcs, integer = True)

	prob = cp.Problem(cp.Minimize(c.T@x), constraints = [A@x <= b.reshape(-1), 0 <= x, x <= 1])

	prob.solve()

	assert prob.status == 'optimal', 'competitive assignment solution is not optimal'

	# read result
	# (1) find active sources
	# (2) find arrivals assigned to each source
	# (3) determine arrival phase types

	solution = np.round(x.value)
	
	# (1) find active sources
	
	sources_active = np.where(solution[n_phases*n_srcs*n_arvs::])[0]

	# (2,3) find arrival assignments and phase types

	assignments = solution[0:n_phases*n_srcs*n_arvs].reshape(n_arvs,-1)
	lists = [[] for j in range(len(sources_active))]

	for j in range(len(sources_active)):

		for k in range(n_phases):

			ip = np.where(assignments[:,sources_active[j] + n_srcs*k])[0]

			lists[j].append(ip)

	assignments = lists

	if verbose == True:
		print('competitive assignment took: %0.2f'%(time() - start_time))
		print('CA inferred number of sources: %d'%(len(sources_active)))
		print('CA took: %f seconds \n'%(time() - start_time))

	return assignments, sources_active


import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
# from time import time
from scipy.optimize import milp, LinearConstraint, Bounds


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


def competitive_assignment_split(w, sta_inds, cost, min_val = 0.02, restrict = None, force_n_sources = None, verbose = False):

	# w is the edges, or weight matrix between sources and arrivals.
	# It's a list of 2d numpy arrays, w = [w1, w2, w3...], where each wi is the
	# weight matrix for phase type i. So usually, w = [wp, ws] (actually, algorithm will probably not work unless it is exactly this!)
	# and wp and ws are shape n_srcs, n_arvs = w[0].shape

	# sta_inds, is the list of station indices, for each of the arrivals, corresponding to entries in the w matrices.
	# E.g., each row of w[0] is the set of all arrivals edge weights to the source for that row of w[0] (using P-wave moveouts)
	# Hence, each row is always referencing the same set of picks (which have arbitrary ordering). But, we need to know which arrivals
	# of this list are associated with each station. So sta_inds just records the index for each arrival. (You could group all arrivals
	# of a given station to be sequential, or not, it doesn't make a difference as long as sta_inds is correct). 

	# The supplemental of Earthquake Arrival Association with Backprojection and Graph Theory explains the
	# pseudocode for making all of the constraint matrices.

	if verbose == True:
		start_time = time()

	n_unique_stations = len(np.unique(sta_inds))
	unique_stations = np.unique(sta_inds)
	n_phases = len(w)

	# Create cost vector c by concatenating all (arrival-source-phase) fitness weight matrices together

	np.random.seed(0)

	for i in range(n_phases):

		w[i][w[i] < min_val] = -1.0*min_val

	n_srcs, n_arvs = w[0].shape

	c = np.concatenate(((-1.0*np.concatenate(w, axis = 0).T).reshape(-1), cost*np.ones(n_srcs)), axis = 0)

	# Initilize constraints A1 - A3, b1 - b3
	# Constraint (1) force each arrival assigned to <= one phase
	# Constraint (2) force each station to have <= 1 phase to each source
	# Constraint (3) force source to be activates if has >= 1 assignment

	A1 = np.zeros((n_arvs, n_phases*n_srcs*n_arvs + n_srcs))
	A2 = np.zeros((n_unique_stations*n_phases*n_srcs, n_phases*n_srcs*n_arvs + n_srcs))
	A3 = np.zeros((n_srcs, n_phases*n_srcs*n_arvs + n_srcs))

	b1 = np.ones((n_arvs, 1))
	b2 = 1e5*np.ones((n_unique_stations*n_phases*n_srcs, 1)) ## Allow muliple picks per station, in split phase
	b3 = np.zeros((n_srcs, 1))

	# Constraint A1

	for j in range(n_arvs):

		A1[j, j*n_phases*n_srcs:(j + 1)*n_phases*n_srcs] = 1

	# Constraint A2

	sc = 0
	step = n_phases*n_srcs

	for j in range(n_unique_stations):

		ip = np.where(sta_inds == unique_stations[j])[0]
		vec = ip*n_srcs*n_phases

		for k in range(n_srcs):

			for l in range(n_phases):

				for n in range(len(ip)):

					A2[sc, ip[n]*n_srcs*n_phases + k + l*n_srcs] = 1

				sc += 1

	# Constraint A3

	activation_term = -n_phases*n_unique_stations

	vec = np.arange(0, n_phases*n_srcs*n_arvs, n_srcs)

	for j in range(n_srcs):

		A3[j, vec + j] = 1
		A3[j, n_phases*n_srcs*n_arvs + j] = activation_term

	# Concatenate Constraints together

	A = np.concatenate((A1, A2, A3), axis = 0)
	b = np.concatenate((b1, b2, b3), axis = 0)

	# Optional constraints:
	# (1) Restrict activations between pairs of source to <= 1 (this can be used to force a spatio-temporal seperation between active sources)
	# (2) Force a certain number of sources to be active simultaneously

	# Optional Constraint 1

	if restrict is not None:

		O1 = []

		for j in range(len(restrict)):

			vec = np.zeros((1, n_phases*n_srcs*n_arvs + n_srcs))
			vec[0, restrict[j] + n_phases*n_srcs*n_arvs] = 1
			O1.append(vec)

		O1 = np.vstack(O1)
		b1 = np.ones((len(restrict),1))

		A = np.concatenate((A, O1), axis = 0)
		b = np.concatenate((b, b1), axis = 0)

	# Optional Constraint 2

	if force_n_sources is not None:

		O1 = np.zeros((1,n_phases*n_srcs*n_arvs + n_srcs))
		O1[0, n_phases*n_srcs*n_arvs::] = -1
		b1 = -force_n_sources*np.ones((1,1))

		A = np.concatenate((A, O1), axis = 0)
		b = np.concatenate((b, b1), axis = 0)

	# Solve ILP

	x = cp.Variable(n_phases*n_srcs*n_arvs + n_srcs, integer = True)

	prob = cp.Problem(cp.Minimize(c.T@x), constraints = [A@x <= b.reshape(-1), 0 <= x, x <= 1])

	prob.solve()

	assert prob.status == 'optimal', 'competitive assignment solution is not optimal'

	# read result
	# (1) find active sources
	# (2) find arrivals assigned to each source
	# (3) determine arrival phase types

	solution = np.round(x.value)
	
	# (1) find active sources
	
	sources_active = np.where(solution[n_phases*n_srcs*n_arvs::])[0]

	# (2,3) find arrival assignments and phase types

	assignments = solution[0:n_phases*n_srcs*n_arvs].reshape(n_arvs,-1)
	lists = [[] for j in range(len(sources_active))]

	for j in range(len(sources_active)):

		for k in range(n_phases):

			ip = np.where(assignments[:,sources_active[j] + n_srcs*k])[0]

			lists[j].append(ip)

	assignments = lists

	if verbose == True:
		print('competitive assignment took: %0.2f'%(time() - start_time))
		print('CA inferred number of sources: %d'%(len(sources_active)))
		print('CA took: %f seconds \n'%(time() - start_time))

	return assignments, sources_active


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
	

def differential_evolution_location(trv, locs_use, arv_p, ind_p, arv_s, ind_s, lat_range, lon_range, depth_range, sig_t = 1.5, weight = [1.0,1.0], popsize = 75, maxiter = 1000, device = 'cpu', surface_profile = None, disp = True, vectorized = True):

	if (len(arv_p) + len(arv_s)) == 0:
		return np.nan*np.ones((1,3)), np.nan

	if surface_profile is None:

		def likelihood_estimate(x):

			# x = x.reshape(-1,3)
			if x.ndim == 1:
				x = x.reshape(-1,1)
	
			pred = trv(torch.Tensor(locs_use).to(device), torch.Tensor(x.T).to(device)).cpu().detach().numpy()
			# sig_arv = np.concatenate((f_linear(pred[:,ind_p,0]), f_linear(pred[:,ind_s,1])), axis = 1)
			# det_vals = np.prod(sig_arv, axis = 1) # *np.prod(sig_s, axis = 1)
			# det_vals = 0.0 # np.prod(sig_p, axis = 1) # *np.prod(sig_s, axis = 1)
			pred_vals = remove_mean(np.concatenate((pred[:,ind_p,0], pred[:,ind_s,1]), axis = 1), 1)
			logprob = -0.5*np.sum(((trgt - pred_vals)**2)*weight_vec/(f_linear(pred_vals)**2), axis = 1)/n_picks
	
			return -1.0*logprob
	
	else:

		## Use surface to zero out probabilities in air
		x1_dim = np.unique(surface_profile[:,0])
		x2_dim = np.unique(surface_profile[:,1])
		nlen1, nlen2 = len(x1_dim), len(x2_dim)
		dx1, dx2 = np.diff(x1_dim)[0], np.diff(x2_dim)[0]

		def likelihood_estimate(x):
	
			# x = x.reshape(-1,3)
			if x.ndim == 1:
				x = x.reshape(-1,1)

			ind1 = np.maximum(np.minimum(np.floor((x[0,:] - x1_dim[0])/dx1).astype('int'), nlen1 - 1), 0)
			ind2 = np.maximum(np.minimum(np.floor((x[1,:] - x2_dim[0])/dx2).astype('int'), nlen2 - 1), 0)
			surf_elev = surface_profile[ind1 + ind2*nlen1, 2]
			prob_mask = np.ones(x.shape[1])
			prob_mask[x[2,:] > surf_elev] = 1e5
	
			pred = trv(torch.Tensor(locs_use).to(device), torch.Tensor(x.T).to(device)).cpu().detach().numpy()
			# sig_arv = np.concatenate((f_linear(pred[:,ind_p,0]), f_linear(pred[:,ind_s,1])), axis = 1)
			# det_vals = np.prod(sig_arv, axis = 1) # *np.prod(sig_s, axis = 1)
			# det_vals = 0.0 # np.prod(sig_p, axis = 1) # *np.prod(sig_s, axis = 1)
			pred_vals = remove_mean(np.concatenate((pred[:,ind_p,0], pred[:,ind_s,1]), axis = 1), 1)
			logprob = -0.5*np.sum(((trgt - pred_vals)**2)*weight_vec/(f_linear(pred_vals)**2), axis = 1)/n_picks
	
			return -1.0*(logprob*prob_mask)
	
	n_loc = locs_use.shape[1]
	n_picks = len(arv_p) + len(arv_s)
	trgt = remove_mean(np.concatenate((arv_p, arv_s), axis = 0).reshape(1, -1), 1)
	if len(weight) == n_picks:
		weight_vec = np.copy(np.array(weight)).reshape(1,-1)
	else:
		weight_vec = np.concatenate((weight[0]*np.ones(len(ind_p)), weight[1]*np.ones(len(ind_s))), axis = 0).reshape(1,-1)

	## Make sig_t adaptive to average distance of stations..
	f_linear = lambda t: sig_t*np.ones(t.shape)

	bounds = [(lat_range[0], lat_range[1]), (lon_range[0], lon_range[1]), (depth_range[0], depth_range[1])]
	optim = scipy.optimize.differential_evolution(likelihood_estimate, bounds, popsize = popsize, maxiter = maxiter, disp = disp, vectorized = vectorized)

	return optim.x.reshape(1,-1), likelihood_estimate(optim.x.reshape(-1,1))

def differential_evolution_location_trim3(trv, locs_use, arv_p, ind_p, arv_s, ind_s, lat_range, lon_range, depth_range, time_range, sig_t = 1.5, weight = [1.0, 0.85], popsize = 75, maxiter = 1000, trim = 0.2, min_picks = 5, device = 'cpu', surface_profile = None, disp = True, vectorized = True):

	if (len(arv_p) + len(arv_s)) == 0:
		return np.nan*np.ones((1,3)), np.nan

	if surface_profile is None:

		def likelihood_estimate(x):

			# x = x.reshape(-1,3)
			if x.ndim == 1:
				x = x.reshape(-1,1)
	
			# pdb.set_trace()
			n_picks = len(ind_p) + len(ind_s)
			num_trim = int(np.floor(trim*n_picks))
			if n_picks - num_trim < min_picks: num_trim = n_picks - min_picks
			pred = trv(torch.Tensor(locs_use).to(device), torch.Tensor(x.T[:,0:3]).to(device)).cpu().detach().numpy() + x[3,:].reshape(-1,1,1)
			pred_vals = np.concatenate((pred[:,ind_p,0], pred[:,ind_s,1]), axis = 1) # , 1)
			logprob = ((trgt - pred_vals)**2)*weight_vec/(f_linear(pred_vals)**2) # , axis = 1)/n_picks
			irank = np.ones(logprob.shape)
			if (trim > 0)*(num_trim > 0)*(trim is not None)*(trim is not False):
				irank[np.arange(len(irank)).reshape(-1,1), np.argsort(logprob, axis = 1)[:,-num_trim::]] = 0.0
			logprob = -0.5*(irank*logprob).sum(1)/(n_picks - num_trim)

			return -1.0*logprob
	
	else:

		## Use surface to zero out probabilities in air
		x1_dim = np.unique(surface_profile[:,0])
		x2_dim = np.unique(surface_profile[:,1])
		nlen1, nlen2 = len(x1_dim), len(x2_dim)
		dx1, dx2 = np.diff(x1_dim)[0], np.diff(x2_dim)[0]

		def likelihood_estimate(x):
	
			# x = x.reshape(-1,3)
			if x.ndim == 1:
				x = x.reshape(-1,1)

			ind1 = np.maximum(np.minimum(np.floor((x[0,:] - x1_dim[0])/dx1).astype('int'), nlen1 - 1), 0)
			ind2 = np.maximum(np.minimum(np.floor((x[1,:] - x2_dim[0])/dx2).astype('int'), nlen2 - 1), 0)
			surf_elev = surface_profile[ind1 + ind2*nlen1, 2]
			prob_mask = np.ones(x.shape[1])
			prob_mask[x[2,:] > surf_elev] = 1e5
	

			n_picks = len(ind_p) + len(ind_s)
			num_trim = int(np.floor(0.2*n_picks))
			if n_picks - num_trim < min_picks: num_trim = n_picks - min_picks
			pred = trv(torch.Tensor(locs_use).to(device), torch.Tensor(x.T[:,0:3]).to(device)).cpu().detach().numpy() + x[3,:].reshape(-1,1,1)
			pred_vals = np.concatenate((pred[:,ind_p,0], pred[:,ind_s,1]), axis = 1) # , 1)
			logprob = ((trgt - pred_vals)**2)*weight_vec/(f_linear(pred_vals)**2) # , axis = 1)/n_picks
			irank = np.ones(logprob.shape)
			if (trim > 0)*(num_trim > 0)*(trim is not None)*(trim is not False):
				irank[np.arange(len(irank)).reshape(-1,1), np.argsort(logprob, axis = 1)[:,-num_trim::]] = 0.0
			logprob = -0.5*(irank*logprob).sum(1)/(n_picks - num_trim)
	

			return -1.0*(logprob*prob_mask)
	
	n_loc = locs_use.shape[1]
	n_picks = len(arv_p) + len(arv_s)
	trgt = np.concatenate((arv_p, arv_s), axis = 0).reshape(1, -1) # , 1)
	if len(weight) == n_picks:
		weight_vec = np.copy(np.array(weight)).reshape(1,-1)
	else:
		weight_vec = np.concatenate((weight[0]*np.ones(len(ind_p)), weight[1]*np.ones(len(ind_s))), axis = 0).reshape(1,-1)

	## Make sig_t adaptive to average distance of stations..
	f_linear = lambda t: sig_t*np.ones(t.shape)

	# pdb.set_trace()
	bounds = [(lat_range[0], lat_range[1]), (lon_range[0], lon_range[1]), (depth_range[0], depth_range[1]), (time_range[0], time_range[1])]
	optim = scipy.optimize.differential_evolution(likelihood_estimate, bounds, popsize = popsize, maxiter = maxiter, disp = disp, vectorized = vectorized)

	return optim.x[0:3].reshape(1,-1), optim.x[3].reshape(-1), likelihood_estimate(optim.x.reshape(-1,1))


def differential_evolution_location_trim2(trv, locs_use, arv_p, ind_p, arv_s, ind_s, 
                                        lat_range, lon_range, depth_range, time_range, 
                                        x0=None, sig_t=1.5, weight=[1.0, 0.85], 
                                        popsize=75, maxiter=1000, trim=0.2, mutation = (0.4, 0.9),
                                        min_picks=5, tol=0.001, device='cpu', surface_profile=None, 
                                        disp=True, vectorized=True): # mutation = (0.3, 0.8)

    if (len(arv_p) + len(arv_s)) == 0:
        return np.nan * np.ones((1, 3)), np.nan, np.nan

    # --- 1. Pre-processing & Device Transfer ---
    dev = torch.device(device)
    n_picks = len(ind_p) + len(ind_s)
    num_trim = int(np.floor(trim * n_picks))
    if n_picks - num_trim < min_picks: 
        num_trim = max(0, n_picks - min_picks)

    # Prepare targets and weights once
    trgt = np.concatenate((arv_p, arv_s), axis=0).reshape(1, -1)
    if len(weight) == n_picks:
        weight_vec = np.array(weight).reshape(1, -1)
    else:
        weight_vec = np.concatenate((weight[0] * np.ones(len(ind_p)), 
                                     weight[1] * np.ones(len(ind_s))), axis=0).reshape(1, -1)

    trgt_gpu = torch.as_tensor(trgt, dtype=torch.float32, device=dev)
    weight_gpu = torch.as_tensor(weight_vec, dtype=torch.float32, device=dev)
    locs_gpu = torch.as_tensor(locs_use, dtype=torch.float32, device=dev)
    
    # Pre-calculate surface constants if they exist
    surf_data = None
    if surface_profile is not None:
        x1_dim = np.unique(surface_profile[:, 0])
        x2_dim = np.unique(surface_profile[:, 1])
        surf_data = {
            'x1_min': x1_dim[0], 'x2_min': x2_dim[0],
            'dx1': np.diff(x1_dim)[0], 'dx2': np.diff(x2_dim)[0],
            'n1': len(x1_dim), 'n2': len(x2_dim),
            'elev': torch.as_tensor(surface_profile[:, 2], dtype=torch.float32, device=dev)
        }

    # --- 2. Objective Function (Vectorized) ---
    def likelihood_estimate(x):
        # x arrives as (4, PopSize)

        if x.ndim == 1:
            x = x.reshape(-1,1)

        x_gpu = torch.as_tensor(x, dtype=torch.float32, device=dev)
        coords = x_gpu[0:3, :].T  # (PopSize, 3)
        t0 = x_gpu[3, :].reshape(-1, 1, 1) # (PopSize, 1, 1)

        # Predict travel times
        # Expected trv output: (PopSize, Stations, 2)
        pred = trv(locs_gpu, coords) + t0
        
        # Select P and S phases
        p_vals = pred[:, ind_p, 0]
        s_vals = pred[:, ind_s, 1]
        pred_vals = torch.cat((p_vals, s_vals), dim=1) # (PopSize, n_picks)

        sq_err = ((trgt_gpu - pred_vals)**2) * weight_gpu / (sig_t**2)

        # Trimming logic on GPU
        if num_trim > 0:
            # Sort residuals for each population member
            sorted_err, _ = torch.sort(sq_err, dim=1)
            keep_count = n_picks - num_trim
            logprob = -0.5 * sorted_err[:, :keep_count].sum(dim=1) / keep_count
        else:
            logprob = -0.5 * sq_err.mean(dim=1)

        # Surface Constraint
        if surf_data:
            # Map lat/lon to grid indices
            i1 = torch.clamp(((x_gpu[0, :] - surf_data['x1_min']) / surf_data['dx1']).long(), 0, surf_data['n1'] - 1)
            i2 = torch.clamp(((x_gpu[1, :] - surf_data['x2_min']) / surf_data['dx2']).long(), 0, surf_data['n2'] - 1)
            surf_elev = surf_data['elev'][i1 + i2 * surf_data['n1']]
            
            air_mask = (x_gpu[2, :] < surf_elev) 
            logprob[air_mask] -= 1e5 

        return -1.0 * logprob.detach().cpu().numpy()

    # --- 3. Optimization Setup ---
    bounds = [lat_range, lon_range, depth_range, time_range]

    # --- 4. Execute ---
    optim = scipy.optimize.differential_evolution(
        likelihood_estimate, 
        bounds, 
        popsize=popsize, 
        maxiter=maxiter, 
        disp=disp, 
        vectorized=True,
        mutation = mutation,
        tol = tol,
        x0 = x0,
        polish=True # Snaps to the local peak after DE finishes
    )

    final_coords = optim.x[0:3].reshape(1, -1)
    final_time = optim.x[3]
    final_prob = -optim.fun # optim.fun is the minimized value (negative logprob)

    # --- 4. Identify SKIPPED Indices ---
    skipped_indices = []
    skipped_p, skipped_s = [], []
    if num_trim > 0:
        best_x = torch.as_tensor(optim.x, dtype=torch.float32, device=dev).reshape(-1, 1)
        with torch.no_grad():
            coords_f = best_x[0:3, :].T
            t0_f = best_x[3, :].reshape(-1, 1, 1)
            pred_f = trv(locs_gpu, coords_f) + t0_f
            pred_v_f = torch.cat((pred_f[:, ind_p, 0], pred_f[:, ind_s, 1]), dim=1)
            
            # Find which indices had the highest error
            sq_err_f = ((trgt_gpu - pred_v_f)**2) * weight_gpu / (sig_t**2)
            sort_idx = torch.argsort(sq_err_f, dim=1)
            
            # The "skipped" ones are at the end of the sorted index list
            skipped_indices = sort_idx[0, -num_trim:].cpu().numpy().tolist()
            # Map global indices back to P and S subsets

            n_p = len(ind_p)
            skipped_p = np.array([idx for idx in skipped_indices if idx < n_p])
            skipped_s = np.array([idx - n_p for idx in skipped_indices if idx >= n_p])


    return final_coords, final_time, final_prob, skipped_p, skipped_s


def differential_evolution_location_trim1(trv, locs_use, arv_p, ind_p, arv_s, ind_s, 
                                        lat_range, lon_range, depth_range, time_range, 
                                        x0=None, sig_t=1.5, weight=[1.0, 0.85], 
                                        popsize=75, maxiter=1000, trim=0.2, mutation=(0.4, 0.9),
                                        min_picks=5, z_ratio = 2.5, tol=0.001, device='cpu', surface_profile=None, 
                                        disp=True, vectorized=True):

    if (len(arv_p) + len(arv_s)) == 0:
        return np.nan * np.ones((1, 3)), np.nan, np.nan, np.array([]), np.array([])

    # --- 1. Pre-processing & Device Transfer ---
    dev = torch.device(device)
    n_picks = len(ind_p) + len(ind_s)
    num_trim = int(np.floor(trim * n_picks))
    
    # Ensure we don't trim so much that we fall below the minimum required picks
    if n_picks - num_trim < min_picks: 
        num_trim = max(0, n_picks - min_picks)

    # Prepare targets and weights
    trgt = np.concatenate((arv_p, arv_s), axis=0).reshape(1, -1)
    if len(weight) == n_picks:
        weight_vec = np.array(weight).reshape(1, -1)
    else:
        weight_vec = np.concatenate((weight[0] * np.ones(len(ind_p)), 
                                     weight[1] * np.ones(len(ind_s))), axis=0).reshape(1, -1)

    trgt_gpu = torch.as_tensor(trgt, dtype=torch.float32, device=dev)
    weight_gpu = torch.as_tensor(weight_vec, dtype=torch.float32, device=dev)
    locs_gpu = torch.as_tensor(locs_use, dtype=torch.float32, device=dev)
    
    # Surface Constraint setup
    surf_data = None
    if surface_profile is not None:
        x1_dim = np.unique(surface_profile[:, 0])
        x2_dim = np.unique(surface_profile[:, 1])
        surf_data = {
            'x1_min': x1_dim[0], 'x2_min': x2_dim[0],
            'dx1': np.diff(x1_dim)[0], 'dx2': np.diff(x2_dim)[0],
            'n1': len(x1_dim), 'n2': len(x2_dim),
            'elev': torch.as_tensor(surface_profile[:, 2], dtype=torch.float32, device=dev)
        }

    # --- 2. Objective Function (Vectorized) ---
    def likelihood_estimate(x):
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        x_gpu = torch.as_tensor(x, dtype=torch.float32, device=dev)
        coords = x_gpu[0:3, :].T 
        t0 = x_gpu[3, :].reshape(-1, 1, 1)

        # Vectorized Travel Time Prediction
        pred = trv(locs_gpu, coords) + t0
        pred_vals = torch.cat((pred[:, ind_p, 0], pred[:, ind_s, 1]), dim=1)

        # Weighted residuals normalize P and S phase uncertainties
        # res_weighted = (abs_error * sqrt(weight)) / sig_t
        res_abs = torch.abs(trgt_gpu - pred_vals)
        res_weighted = res_abs * torch.sqrt(weight_gpu) / sig_t
        sq_err = res_weighted**2 

        if num_trim > 0:
            # GATE 1: Statistical Outlier (Modified Z-score > 3.0)
            med = torch.median(res_weighted, dim=1, keepdim=True).values
            mad = torch.median(torch.abs(res_weighted - med), dim=1, keepdim=True).values
            mad = torch.clamp(mad, min=1e-4)
            outlier_mask = (0.6745 * (res_weighted - med) / mad) > z_ratio
            
            # GATE 2: Ordinal Outlier (Top N% worst residuals)
            cutoff_idx = max(0, n_picks - num_trim - 1)
            sorted_res, _ = torch.sort(res_weighted, dim=1)
            worst_thresholds = sorted_res[:, cutoff_idx].view(-1, 1)
            worst_n_mask = res_weighted >= worst_thresholds

            # Double-Gate: Only trim if it is BOTH a statistical outlier AND in worst N%
            trim_mask = outlier_mask & worst_n_mask
            
            masked_sq_err = torch.where(trim_mask, torch.tensor(0.0, device=dev), sq_err)
            remaining_counts = torch.clamp((~trim_mask).sum(dim=1), min=min_picks)
            logprob = -0.5 * masked_sq_err.sum(dim=1) / remaining_counts
        else:
            logprob = -0.5 * sq_err.mean(dim=1)

        # Topographic constraint
        if surf_data:
            i1 = torch.clamp(((x_gpu[0, :] - surf_data['x1_min']) / surf_data['dx1']).long(), 0, surf_data['n1'] - 1)
            i2 = torch.clamp(((x_gpu[1, :] - surf_data['x2_min']) / surf_data['dx2']).long(), 0, surf_data['n2'] - 1)
            surf_elev = surf_data['elev'][i1 + i2 * surf_data['n1']]
            air_mask = (x_gpu[2, :] < surf_elev) 
            logprob[air_mask] -= 1e5 

        return -1.0 * logprob.detach().cpu().numpy()

    # --- 3. Optimization ---
    bounds = [(lat_range[0], lat_range[1]), (lon_range[0], lon_range[1]), 
              (depth_range[0], depth_range[1]), (time_range[0], time_range[1])]

    optim = scipy.optimize.differential_evolution(
        likelihood_estimate, 
        bounds, 
        popsize=popsize, 
        maxiter=maxiter, 
        disp=disp, 
        vectorized=True,
        mutation=mutation,
        tol=tol,
        x0=x0,
        polish=True 
    )

    final_coords = optim.x[0:3].reshape(1, -1)
    final_time = optim.x[3]
    final_prob = -optim.fun 

    # --- 4. Identify SKIPPED Indices for the Final Best Location ---
    skipped_p, skipped_s = np.array([], dtype=int), np.array([], dtype=int)
    
    if num_trim > 0:
        best_x = torch.as_tensor(optim.x, dtype=torch.float32, device=dev).reshape(-1, 1)
        with torch.no_grad():
            coords_f = best_x[0:3, :].T
            t0_f = best_x[3, :].reshape(-1, 1, 1)
            pred_f = trv(locs_gpu, coords_f) + t0_f
            pred_v_f = torch.cat((pred_f[:, ind_p, 0], pred_f[:, ind_s, 1]), dim=1)
            
            res_w_f = torch.abs(trgt_gpu - pred_v_f) * torch.sqrt(weight_gpu) / sig_t
            
            med_f = torch.median(res_w_f, dim=1, keepdim=True).values
            mad_f = torch.median(torch.abs(res_w_f - med_f), dim=1, keepdim=True).values
            mad_f = torch.clamp(mad_f, min=1e-4)
            outlier_f = (0.6745 * (res_w_f - med_f) / mad_f) > 3.0
            
            cutoff_val = sorted(res_w_f[0].cpu().numpy())[max(0, n_picks - num_trim - 1)]
            worst_n_f = res_w_f >= cutoff_val
            
            final_trim_f = outlier_f & worst_n_f
            skipped_indices = torch.where(final_trim_f[0])[0].cpu().numpy().tolist()

            n_p = len(ind_p)
            skipped_p = np.array([idx for idx in skipped_indices if idx < n_p])
            skipped_s = np.array([idx - n_p for idx in skipped_indices if idx >= n_p])

    return final_coords, final_time, final_prob, skipped_p, skipped_s





def differential_evolution_location_trim4(trv, locs_use, arv_p, ind_p, arv_s, ind_s, 
                                        lat_range, lon_range, depth_range, time_range, 
                                        x0=None, sig_rel = 0.05, sig_min = 0.2, sig_max = 2.0, weight=[1.0, 0.85], 
                                        popsize=75, maxiter=1000, trim=0.2, mutation=(0.4, 0.9),
                                        min_picks=5, tol=0.001, z_score=2.5, z_thresh = 3.5, use_constant_sigma = False, device='cpu', 
                                        surface_profile=None, disp=True, vectorized=True):

    if (len(arv_p) + len(arv_s)) == 0:
        return np.nan * np.ones((1, 3)), np.nan, np.nan, np.array([]), np.array([]), np.array([]), np.array([])

    # --- 1. Pre-processing ---
    dev = torch.device(device)
    n_p, n_s = len(ind_p), len(ind_s)
    n_picks = n_p + n_s
    num_trim = max(0, min(int(np.floor(trim * n_picks)), n_picks - min_picks))

    trgt = np.concatenate((arv_p, arv_s)).reshape(1, -1)
    w_vec = np.array(weight) if len(weight) == n_picks else np.concatenate((weight[0]*np.ones(n_p), weight[1]*np.ones(n_s)))
    

    sig_t = np.clip(np.abs(trgt) * sig_rel, sig_min, sig_max)
    if use_constant_sigma == True:
    	sig_t = np.median(sig_t)*np.ones((1, n_picks))


    trgt_gpu = torch.as_tensor(trgt, dtype=torch.float32, device=dev)
    weight_gpu = torch.as_tensor(w_vec, dtype=torch.float32, device=dev).reshape(1, -1)
    locs_gpu = torch.as_tensor(locs_use, dtype=torch.float32, device=dev)
    sig_t_gpu = torch.as_tensor(sig_t, dtype=torch.float32, device=dev).reshape(1, -1)


    surf_data = None
    if surface_profile is not None:
        x1, x2 = np.unique(surface_profile[:,0]), np.unique(surface_profile[:,1])
        surf_data = {'x1_min': x1[0], 'x2_min': x2[0], 'dx1': np.diff(x1)[0], 'dx2': np.diff(x2)[0],
                     'n1': len(x1), 'elev': torch.as_tensor(surface_profile[:,2], dtype=torch.float32, device=dev)}

    # sig_t = np.clip(trgt * 0.05, 0.1, 1.5)


    # --- 2. Objective Function ---
    def likelihood_estimate(x):
        x_gpu = torch.as_tensor(x, dtype=torch.float32, device=dev).reshape(-1, x.shape[-1])
        coords, t0 = x_gpu[0:3, :].T, x_gpu[3, :].reshape(-1, 1, 1)

        pred = trv(locs_gpu, coords) + t0
        pred_vals = torch.cat((pred[:, ind_p, 0], pred[:, ind_s, 1]), dim=1)
        res_w = torch.abs(trgt_gpu - pred_vals) * torch.sqrt(weight_gpu) / sig_t_gpu

        if num_trim > 0:
            med = torch.median(res_w, dim=1, keepdim=True).values
            mad = torch.clamp(torch.median(torch.abs(res_w - med), dim=1, keepdim=True).values, min=1e-4)
            
            outlier_mask = (0.6745 * (res_w - med) / mad) > z_score
            cutoff = torch.sort(res_w, dim=1)[0][:, max(0, n_picks - num_trim - 1)].view(-1, 1)
            trim_mask = outlier_mask & (res_w >= cutoff)
            
            sq_err = torch.where(trim_mask, torch.tensor(0.0, device=dev), res_w**2)
            logprob = -0.5 * sq_err.sum(dim=1) / torch.clamp((~trim_mask).sum(dim=1), min=min_picks)
        else:
            logprob = -0.5 * (res_w**2).mean(dim=1)

        if surf_data:
            i1 = torch.clamp(((x_gpu[0,:] - surf_data['x1_min'])/surf_data['dx1']).long(), 0, surf_data['n1']-1)
            i2 = torch.clamp(((x_gpu[1,:] - surf_data['x2_min'])/surf_data['dx2']).long(), 0, (len(surface_profile)//surf_data['n1'])-1)
            logprob[x_gpu[2,:] < surf_data['elev'][i1 + i2*surf_data['n1']]] -= 1e5

        return -1.0 * logprob.detach().cpu().numpy()

    # --- 3. Optimization ---
    bounds = [lat_range, lon_range, depth_range, time_range]
    optim = scipy.optimize.differential_evolution(likelihood_estimate, bounds, popsize=popsize, 
                                                 maxiter=maxiter, disp=disp, vectorized=True, 
                                                 mutation=mutation, tol=tol, x0=x0, polish=True)

    # --- 4. Identify Trimmed (Search) and Deleted (QC) Indices ---
    with torch.no_grad():
        best_x = torch.as_tensor(optim.x, dtype=torch.float32, device=dev).view(-1, 1)
        pred_f = trv(locs_gpu, best_x[0:3].T) + best_x[3].view(-1, 1, 1)
        pred_v_f = torch.cat((pred_f[:, ind_p, 0], pred_f[:, ind_s, 1]), dim=1)
        res_w_f = torch.abs(trgt_gpu - pred_v_f) * torch.sqrt(weight_gpu) / sig_t_gpu
        
        med_f = torch.median(res_w_f)
        mad_f = torch.clamp(torch.median(torch.abs(res_w_f - med_f)), min=1e-4)
        z_f = 0.6745 * (res_w_f - med_f) / mad_f
        
        cutoff_f = np.partition(res_w_f[0].cpu().numpy(), max(0, n_picks - num_trim - 1))[max(0, n_picks - num_trim - 1)]
        
        # Binary masks
        trim_idx = torch.where((z_f[0] > z_score) & (res_w_f[0] >= cutoff_f))[0].cpu().numpy()
        del_idx = torch.where(z_f[0] > z_thresh)[0].cpu().numpy()

        # Split directly
        skipped_p, skipped_s = trim_idx[trim_idx < n_p], trim_idx[trim_idx >= n_p] - n_p
        idel_p, idel_s = del_idx[del_idx < n_p], del_idx[del_idx >= n_p] - n_p

    return optim.x[0:3].reshape(1,-1), optim.x[3], -optim.fun, skipped_p, skipped_s, idel_p, idel_s





def differential_evolution_location_trim(trv, locs_use, arv_p, ind_p, arv_s, ind_s, 
                                        lat_range, lon_range, depth_range, time_range, 
                                        x0=None, sig_t=1.5, weight=[1.0, 0.85], 
                                        popsize=75, maxiter=1000, trim=0.2, mutation=(0.5, 1.0),
                                        min_picks=5, device='cpu', surface_profile=None, 
                                        disp=True, vectorized=True, untrim_factor=1.25):

    if (len(arv_p) + len(arv_s)) == 0:
        return np.nan * np.ones((1, 3)), np.nan, np.nan, np.array([]), np.array([])

    # --- 1. Pre-processing & Device Transfer ---
    dev = torch.device(device)
    n_picks = len(ind_p) + len(ind_s)
    num_trim = int(np.floor(trim * n_picks))
    if n_picks - num_trim < min_picks: 
        num_trim = max(0, n_picks - min_picks)

    # Prepare targets and weights once
    trgt = np.concatenate((arv_p, arv_s), axis=0).reshape(1, -1)
    if len(weight) == n_picks:
        weight_vec = np.array(weight).reshape(1, -1)
    else:
        weight_vec = np.concatenate((weight[0] * np.ones(len(ind_p)), 
                                     weight[1] * np.ones(len(ind_s))), axis=0).reshape(1, -1)

    trgt_gpu = torch.as_tensor(trgt, dtype=torch.float32, device=dev)
    weight_gpu = torch.as_tensor(weight_vec, dtype=torch.float32, device=dev)
    locs_gpu = torch.as_tensor(locs_use, dtype=torch.float32, device=dev)
    
    # Pre-calculate surface constants if they exist
    surf_data = None
    if surface_profile is not None:
        x1_dim = np.unique(surface_profile[:, 0])
        x2_dim = np.unique(surface_profile[:, 1])
        surf_data = {
            'x1_min': x1_dim[0], 'x2_min': x2_dim[0],
            'dx1': np.diff(x1_dim)[0], 'dx2': np.diff(x2_dim)[0],
            'n1': len(x1_dim), 'n2': len(x2_dim),
            'elev': torch.as_tensor(surface_profile[:, 2], dtype=torch.float32, device=dev)
        }

    # --- 2. Objective Function (Vectorized) ---
    def likelihood_estimate(x):
        if x.ndim == 1:
            x = x.reshape(-1, 1)

        x_gpu = torch.as_tensor(x, dtype=torch.float32, device=dev)
        coords = x_gpu[0:3, :].T  # (PopSize, 3)
        t0 = x_gpu[3, :].reshape(-1, 1, 1)  # (PopSize, 1, 1)

        # Predict travel times (PopSize, Stations, 2)
        pred = trv(locs_gpu, coords) + t0
        
        # Select P and S phases
        p_vals = pred[:, ind_p, 0]
        s_vals = pred[:, ind_s, 1]
        pred_vals = torch.cat((p_vals, s_vals), dim=1)  # (PopSize, n_picks)

        sq_err = ((trgt_gpu - pred_vals)**2) * weight_gpu / (sig_t**2)

        # Trimming logic on GPU
        if num_trim > 0:
            sorted_err, _ = torch.sort(sq_err, dim=1)
            keep_count = n_picks - num_trim
            logprob = -0.5 * sorted_err[:, :keep_count].sum(dim=1) / keep_count
        else:
            logprob = -0.5 * sq_err.mean(dim=1)

        # Surface Constraint
        if surf_data:
            i1 = torch.clamp(((x_gpu[0, :] - surf_data['x1_min']) / surf_data['dx1']).long(), 0, surf_data['n1'] - 1)
            i2 = torch.clamp(((x_gpu[1, :] - surf_data['x2_min']) / surf_data['dx2']).long(), 0, surf_data['n2'] - 1)
            surf_elev = surf_data['elev'][i1 + i2 * surf_data['n1']]
            
            air_mask = (x_gpu[2, :] < surf_elev) 
            logprob[air_mask] -= 1e5 

        return -1.0 * logprob.detach().cpu().numpy()

    # --- 3. Optimization Setup ---
    bounds = [lat_range, lon_range, depth_range, time_range]

    # --- 4. Execute Optimization ---
    optim = scipy.optimize.differential_evolution(
        likelihood_estimate, 
        bounds, 
        popsize=popsize, 
        maxiter=maxiter, 
        disp=disp, 
        vectorized=True,
        x0=x0,
        mutation=mutation,
        polish=True
    )

    final_coords = optim.x[0:3].reshape(1, -1)
    final_time = optim.x[3]
    final_prob = -optim.fun

    # --- 5. Identify SKIPPED Indices with Multiplicative Un-Trimming ---
    skipped_p, skipped_s = np.array([]), np.array([])
    
    if num_trim > 0:
        best_x = torch.as_tensor(optim.x, dtype=torch.float32, device=dev).reshape(-1, 1)
        with torch.no_grad():
            coords_f = best_x[0:3, :].T
            t0_f = best_x[3, :].reshape(-1, 1, 1)
            pred_f = trv(locs_gpu, coords_f) + t0_f
            pred_v_f = torch.cat((pred_f[:, ind_p, 0], pred_f[:, ind_s, 1]), dim=1)
            
            # CRITICAL FIX: Extract weighted absolute residuals to mirror section 2
            # Units are now effectively normalized deviation units, not raw seconds.
            weighted_abs_res = (torch.abs(trgt_gpu - pred_v_f) * torch.sqrt(weight_gpu) / sig_t).cpu().numpy().flatten()
            
            # Rank based on the exact metric the optimizer used
            sort_idx = np.argsort(weighted_abs_res)
            keep_count = n_picks - num_trim
            
            # Find the max weighted error inside the trusted core group
            kept_indices = sort_idx[:keep_count]
            max_kept_weighted_res = weighted_abs_res[kept_indices].max()
            
            # Isolate the trimmed candidates
            candidate_skipped_indices = sort_idx[keep_count:]
            
            # Dynamic Un-trim Threshold based on weighted multiples.
            # A baseline floor of (0.10s * sqrt(weight) / sig_t) prevents over-flagging.
            # For P-waves (weight=1, sig_t=1.5), 0.10s translates to ~0.066 deviation units.
            floor_buffer = 0.10 / sig_t
            untrim_tolerance = max(max_kept_weighted_res * untrim_factor, max_kept_weighted_res + floor_buffer)
            
            # Keep as skipped ONLY if the weighted residual blows past the allowed multiple
            final_skipped_indices = [
                idx for idx in candidate_skipped_indices 
                if weighted_abs_res[idx] > untrim_tolerance
            ]
            
            # Map linear array indexes back into P and S identity subsets
            n_p = len(ind_p)
            skipped_p = np.array([idx for idx in final_skipped_indices if idx < n_p], dtype=int)
            skipped_s = np.array([idx - n_p for idx in final_skipped_indices if idx >= n_p], dtype=int)

        if disp:
            print('Error: %0.3f' % (final_prob))
            if len(ind_p) > 0: 
                print(f"DEBUG: pred_total[P_min]: {pred_f.cpu().detach().numpy()[:, ind_p, 0].min():.2f}")
            if len(ind_s) > 0: 
                print(f"DEBUG: pred_total[S_max]: {pred_f.cpu().detach().numpy()[:, ind_s, 1].max():.2f}")
            print(f"DEBUG: current origin: {optim.x[3]:.2f}")

    return final_coords, final_time, final_prob, skipped_p, skipped_s




# def batched_differential_evolution_location_with_trim(
#     trv_pairwise,
#     flat_stations,      # (N_total_picks, 3)
#     flat_arrivals,      # (N_total_picks,)
#     flat_phases,        # (N_total_picks,) 0 for P, 1 for S
#     flat_event_idx,     # (N_total_picks,) event index in [0, B-1]
#     flat_weights,       # (N_total_picks,)
#     bounds_min, bounds_max,  # [x_min, y_min, z_min, t_min], [x_max, ...]
#     popsize=75, maxiter=400, trim=0.2, mutation=(0.5, 1.0),
#     min_picks=5, sig_t=1.5, device='cuda', surface_profile=None,
#     untrim_factor=1.25, polish=True, polish_iters=15):
    
#     dev = torch.device(device)
#     B = int(np.max(flat_event_idx) + 1)
#     N_total = flat_stations.shape[0]
#     D = 4

#     sta_gpu = torch.as_tensor(flat_stations, dtype=torch.float32, device=dev)
#     arr_gpu = torch.as_tensor(flat_arrivals, dtype=torch.float32, device=dev)
#     pha_gpu = torch.as_tensor(flat_phases, dtype=torch.long, device=dev)
#     evt_gpu = torch.as_tensor(flat_event_idx, dtype=torch.long, device=dev)
#     w_gpu   = torch.as_tensor(flat_weights, dtype=torch.float32, device=dev)

#     # Pre-allocate expanded tensors for DE evaluation
#     sta_expanded_p = sta_gpu.repeat_interleave(popsize, dim=0)
#     arr_expanded_p = arr_gpu.repeat_interleave(popsize)
#     w_expanded_p   = w_gpu.repeat_interleave(popsize)
#     pha_expanded_p = pha_gpu.repeat_interleave(popsize).unsqueeze(1)

#     # --- 1. Pre-calculate Pick Counts & Local Pick Indices ---
#     ones = torch.ones(N_total, device=dev, dtype=torch.long)
#     picks_per_event = torch.zeros(B, dtype=torch.long, device=dev)
#     picks_per_event.scatter_add_(0, evt_gpu, ones)
    
#     num_trim_per_event = torch.floor(trim * picks_per_event.float()).long()
#     keep_counts = picks_per_event - num_trim_per_event

#     too_few = keep_counts < min_picks
#     num_trim_per_event[too_few] = torch.clamp(picks_per_event[too_few] - min_picks, min=0)
#     keep_counts = picks_per_event - num_trim_per_event

#     # Order-agnostic calculation of local rank per event
#     sorted_evt_init, perm_init = torch.sort(evt_gpu)
#     local_pick_idx = torch.zeros(N_total, dtype=torch.long, device=dev)
    
#     event_starts = torch.zeros(B, dtype=torch.long, device=dev)
#     if B > 1:
#         event_starts[1:] = torch.cumsum(picks_per_event, dim=0)[:-1]
    
#     local_pick_idx[perm_init] = torch.arange(N_total, device=dev) - event_starts[sorted_evt_init]
#     local_pick_idx = local_pick_idx.unsqueeze(1)

#     # --- Surface Elevation Pre-processing ---
#     surf_data = None
#     if surface_profile is not None:
#         x1_u = np.unique(surface_profile[:, 0])
#         x2_u = np.unique(surface_profile[:, 1])
#         n1, n2 = len(x1_u), len(x2_u)
        
#         # Grid layout: reshape to (n1, n2) matching unique sorted axes
#         grid_z = surface_profile[:, 2].reshape(n1, n2)
#         surf_grid_tensor = torch.as_tensor(grid_z, dtype=torch.float32, device=dev).unsqueeze(0).unsqueeze(0)
        
#         surf_data = {
#             'x1_min': x1_u[0], 'x1_max': x1_u[-1],
#             'x2_min': x2_u[0], 'x2_max': x2_u[-1],
#             'grid': surf_grid_tensor
#         }

#     b_min = torch.as_tensor(bounds_min, dtype=torch.float32, device=dev).view(1, 1, D)
#     b_max = torch.as_tensor(bounds_max, dtype=torch.float32, device=dev).view(1, 1, D)
#     b_range = b_max - b_min

#     def get_surface_elevation(x1, x2):
#         if surf_data is None:
#             return torch.zeros_like(x1)
        
#         orig_shape = x1.shape
#         x1_flat = x1.reshape(-1)
#         x2_flat = x2.reshape(-1)

#         span_x1 = max(surf_data['x1_max'] - surf_data['x1_min'], 1e-5)
#         span_x2 = max(surf_data['x2_max'] - surf_data['x2_min'], 1e-5)
        
#         norm_x1 = torch.clamp(2.0 * (x1_flat - surf_data['x1_min']) / span_x1 - 1.0, -1.0, 1.0)
#         norm_x2 = torch.clamp(2.0 * (x2_flat - surf_data['x2_min']) / span_x2 - 1.0, -1.0, 1.0)
        
#         # F.grid_sample expects (X, Y) -> (norm_x2, norm_x1)
#         grid_coords = torch.stack([norm_x2, norm_x1], dim=-1).unsqueeze(0).unsqueeze(2)
#         sampled = F.grid_sample(surf_data['grid'], grid_coords, mode='bilinear', padding_mode='border', align_corners=True)
        
#         return sampled.view(-1).reshape(orig_shape)

#     # --- 2. Loss Function ---
#     def compute_de_loss(coords_phys, t0_phys):
#         P = coords_phys.shape[1]
        
#         if P == popsize:
#             sta_expanded = sta_expanded_p
#             arr_expanded = arr_expanded_p
#             w_expanded   = w_expanded_p
#             pha_expanded = pha_expanded_p
#         else:
#             sta_expanded = sta_gpu.repeat_interleave(P, dim=0)
#             arr_expanded = arr_gpu.repeat_interleave(P)
#             w_expanded   = w_gpu.repeat_interleave(P)
#             pha_expanded = pha_gpu.repeat_interleave(P).unsqueeze(1)

#         src_coords_expanded = coords_phys[evt_gpu].view(-1, 3)
#         t0_expanded = t0_phys[evt_gpu].view(-1)

#         pred_times_pair = trv_pairwise(sta_expanded, src_coords_expanded)
#         pred_travel_times = torch.gather(pred_times_pair, 1, pha_expanded).squeeze(1)
#         pred_arrivals = pred_travel_times + t0_expanded

#         sq_err = ((arr_expanded - pred_arrivals) ** 2) * w_expanded / (sig_t ** 2)
#         sq_err = sq_err.view(N_total, P)

#         if trim > 0:
#             encoded_keys = evt_gpu.unsqueeze(1).double() * 1e12 + sq_err.double()
#             _, sort_indices = torch.sort(encoded_keys, dim=0)
            
#             sorted_sq_err = torch.gather(sq_err, 0, sort_indices)
#             sorted_evt = torch.gather(evt_gpu.unsqueeze(1).expand(-1, P), 0, sort_indices)
#             local_ranks = torch.gather(local_pick_idx.expand(-1, P), 0, sort_indices)

#             keep_thresholds = keep_counts[sorted_evt]
#             keep_mask = (local_ranks < keep_thresholds)

#             kept_sq_err = torch.where(keep_mask, sorted_sq_err, 0.0)
            
#             loss_matrix = torch.zeros((B, P), device=dev)
#             loss_matrix.scatter_add_(0, sorted_evt, kept_sq_err)
#             loss_matrix = 0.5 * (loss_matrix / torch.clamp(keep_counts, min=1).unsqueeze(1).float())
#         else:
#             loss_matrix = torch.zeros((B, P), device=dev)
#             evt_gpu_expanded = evt_gpu.unsqueeze(1).expand(-1, P)
#             loss_matrix.scatter_add_(0, evt_gpu_expanded, sq_err)
#             loss_matrix = 0.5 * (loss_matrix / torch.clamp(picks_per_event, min=1).float().unsqueeze(1))

#         if surf_data:
#             x1, x2, z = coords_phys[:, :, 0], coords_phys[:, :, 1], coords_phys[:, :, 2]
#             surf_elev = get_surface_elevation(x1, x2)
#             air_mask = (z < surf_elev)
#             loss_matrix = torch.where(air_mask, loss_matrix + 1e5, loss_matrix)

#         return loss_matrix

#     # --- 3. DE Optimization Loop ---
#     pop_norm = torch.rand((B, popsize, D), device=dev)

#     with torch.no_grad():
#         c_phys = b_min[:, :, 0:3] + pop_norm[:, :, 0:3] * b_range[:, :, 0:3]
#         t_phys = b_min[:, :, 3:4] + pop_norm[:, :, 3:4] * b_range[:, :, 3:4]
#         loss = compute_de_loss(c_phys, t_phys)

#     for g in range(maxiter):
#         F_val = mutation[0] + torch.rand(1, device=dev).item() * (mutation[1] - mutation[0])
#         CR = 0.9

#         best_idx = torch.argmin(loss, dim=1)
#         best_pop = torch.gather(pop_norm, 1, best_idx.view(B, 1, 1).expand(B, 1, D))

#         target = torch.arange(popsize, device=dev).expand(B, popsize)
        
#         r1 = (target + torch.randint(1, popsize, (B, popsize), device=dev)) % popsize
#         r2 = (r1 + torch.randint(1, popsize - 1, (B, popsize), device=dev)) % popsize
#         r2 = torch.where(r2 == target, (r2 + 1) % popsize, r2)

#         x_r1 = torch.gather(pop_norm, 1, r1.unsqueeze(-1).expand(-1, -1, D))
#         x_r2 = torch.gather(pop_norm, 1, r2.unsqueeze(-1).expand(-1, -1, D))

#         mutant = torch.clamp(best_pop + F_val * (x_r1 - x_r2), 0.0, 1.0)

#         cross_mask = torch.rand((B, popsize, D), device=dev) < CR
#         j_rand = torch.randint(0, D, (B, popsize, 1), device=dev)
#         cross_mask.scatter_(2, j_rand, True)

#         trial_pop_norm = torch.where(cross_mask, mutant, pop_norm)

#         with torch.no_grad():
#             c_trial = b_min[:, :, 0:3] + trial_pop_norm[:, :, 0:3] * b_range[:, :, 0:3]
#             t_trial = b_min[:, :, 3:4] + trial_pop_norm[:, :, 3:4] * b_range[:, :, 3:4]
#             trial_loss = compute_de_loss(c_trial, t_trial)

#         improved = trial_loss < loss
#         pop_norm = torch.where(improved.unsqueeze(-1), trial_pop_norm, pop_norm)
#         loss = torch.where(improved, trial_loss, loss)

#     best_idx = torch.argmin(loss, dim=1)
#     best_sol_norm = torch.gather(pop_norm, 1, best_idx.view(B, 1, 1).expand(B, 1, D)).view(B, D)
#     de_sol_phys = b_min.view(B, D) + best_sol_norm * b_range.view(B, D)

#     # --- 4. Compute Residuals & Build Active Mask ---
#     active_pick_mask = torch.ones(N_total, dtype=torch.bool, device=dev)
#     batch_skipped_indices = []

#     with torch.no_grad():
#         c_de = de_sol_phys[:, 0:3].unsqueeze(1)
#         t_de = de_sol_phys[:, 3].view(B, 1, 1)

#         src_coords_expanded = c_de[evt_gpu].view(-1, 3)
#         t0_expanded = t_de[evt_gpu].view(-1)

#         pred_times_pair = trv_pairwise(sta_gpu, src_coords_expanded)
#         pred_travel_times = torch.gather(pred_times_pair, 1, pha_gpu.unsqueeze(1)).squeeze(1)
#         pred_arrivals = pred_travel_times + t0_expanded

#         weighted_abs_res = torch.abs(arr_gpu - pred_arrivals) * torch.sqrt(w_gpu) / sig_t

#         encoded_res = evt_gpu.double() * 1e12 + weighted_abs_res.double()
#         _, sort_idx = torch.sort(encoded_res)
        
#         sorted_res = weighted_abs_res[sort_idx]
#         sorted_evt = evt_gpu[sort_idx]
#         local_ranks = local_pick_idx.squeeze(1)[sort_idx]

#         keep_cnts = keep_counts[sorted_evt]
#         is_candidate = (local_ranks >= keep_cnts) & (num_trim_per_event[sorted_evt] > 0)

#         kept_res_masked = torch.where(local_ranks < keep_cnts, sorted_res, torch.tensor(-1e9, device=dev))
#         max_kept_res = torch.full((B,), -1e9, device=dev)
#         max_kept_res.scatter_reduce_(0, sorted_evt, kept_res_masked, reduce='amax', include_self=True)

#         floor_buffer = 0.10 / sig_t
#         event_tolerances = torch.max(max_kept_res * untrim_factor, max_kept_res + floor_buffer)

#         is_skipped = is_candidate & (sorted_res > event_tolerances[sorted_evt])
#         active_pick_mask[sort_idx[is_skipped]] = False

#         skipped_globals = sort_idx[is_skipped].cpu().numpy()
#         skipped_events = sorted_evt[is_skipped].cpu().numpy()
#         for b in range(B):
#             batch_skipped_indices.append(skipped_globals[skipped_events == b])

#     active_counts = torch.zeros(B, device=dev)
#     active_counts.scatter_add_(0, evt_gpu, active_pick_mask.float())
#     active_counts = torch.clamp(active_counts, min=1.0)

#     # --- 5. L-BFGS Polish with Smooth Penalties ---
#     best_sol_phys = de_sol_phys.detach().clone()
    
#     if polish:
#         best_sol_phys.requires_grad_(True)
#         optimizer = torch.optim.LBFGS(
#             [best_sol_phys],
#             lr=1.0,
#             max_iter=polish_iters,
#             history_size=10,
#             line_search_fn='strong_wolfe'
#         )

#         b_min_flat = b_min.view(1, D)
#         b_max_flat = b_max.view(1, D)
#         b_range_flat = b_range.view(1, D)

#         def closure():
#             optimizer.zero_grad()
            
#             src_coords_expanded = best_sol_phys[:, 0:3][evt_gpu].view(-1, 3)
#             t0_expanded = best_sol_phys[:, 3][evt_gpu].view(-1)

#             pred_times_pair = trv_pairwise(sta_gpu, src_coords_expanded)
#             pred_travel_times = torch.gather(pred_times_pair, 1, pha_gpu.unsqueeze(1)).squeeze(1)
#             pred_arrivals = pred_travel_times + t0_expanded

#             sq_err = ((arr_gpu - pred_arrivals) ** 2) * w_gpu / (sig_t ** 2)
#             masked_sq_err = sq_err * active_pick_mask.float()
            
#             event_losses = torch.zeros(B, device=dev)
#             event_losses.scatter_add_(0, evt_gpu, masked_sq_err)
            
#             p_loss = 0.5 * torch.mean(event_losses / active_counts)

#             # Smooth scale-normalized boundary penalty
#             norm_viol_min = torch.relu(b_min_flat - best_sol_phys) / b_range_flat
#             norm_viol_max = torch.relu(best_sol_phys - b_max_flat) / b_range_flat
#             bound_penalty = 1e4 * torch.sum(norm_viol_min ** 2 + norm_viol_max ** 2)
#             p_loss = p_loss + bound_penalty

#             if surf_data:
#                 x1 = best_sol_phys[:, 0].unsqueeze(1)
#                 x2 = best_sol_phys[:, 1].unsqueeze(1)
#                 z  = best_sol_phys[:, 2].unsqueeze(1)
                
#                 surf_elev = get_surface_elevation(x1, x2)
                
#                 penetration = torch.relu(surf_elev - z)
#                 penalty = 1e3 * torch.sum((penetration / b_range_flat[0, 2]) ** 2)
#                 p_loss = p_loss + penalty

#             p_loss.backward()
#             return p_loss

#         optimizer.step(closure)

#     with torch.no_grad():
#         final_sol_phys = torch.clamp(best_sol_phys, b_min.view(1, D), b_max.view(1, D))
#         final_coords = final_sol_phys[:, 0:3]
#         final_time = final_sol_phys[:, 3]

#         c_f = final_coords.unsqueeze(1)          # Shape: (B, 1, 3)
#         t_f = final_time.view(B, 1, 1)           # Shape: (B, 1, 1)
#         final_loss = compute_de_loss(c_f, t_f)
#         final_prob = -final_loss.view(B).cpu().numpy()

#     return (
#         final_coords.cpu().numpy(),
#         final_time.cpu().numpy(),
#         final_prob,
#         batch_skipped_indices
#     )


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
    if not torch.cuda.is_available() or next(model.parameters()).device.type == 'cpu':
        # CPU Memory Fallback: Stick to smaller batch size to prevent CPU thread thrashing
        return 100

    device = next(model.parameters()).device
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


def batched_differential_evolution_location_with_trim(
    trv_pairwise,
    flat_stations,      # (N_total_picks, 3)
    flat_arrivals,      # (N_total_picks,)
    flat_phases,        # (N_total_picks,) 0 for P, 1 for S
    flat_event_idx,     # (N_total_picks,) event index in [0, B-1]
    flat_weights,       # (N_total_picks,)
    bounds_min, bounds_max,  # [x_min, y_min, z_min, t_min], [x_max, ...]
    popsize=75, maxiter=400, trim=0.2, mutation=(0.5, 1.0),
    min_picks=5, sig_t=1.5, device='cuda', surface_profile=None,
    untrim_factor=1.25, polish=True, polish_iters=15,
    # --- Path-Dependent Physical Noise Parameters ---
    use_path_sigma=False,
    sigma_pick=0.08,
    gamma_path=0.12,
    s_wave_multiplier=2.2):
    
    dev = torch.device(device)
    B = int(np.max(flat_event_idx) + 1)
    N_total = flat_stations.shape[0]
    D = 4

    sta_gpu = torch.as_tensor(flat_stations, dtype=torch.float32, device=dev)
    arr_gpu = torch.as_tensor(flat_arrivals, dtype=torch.float32, device=dev)
    pha_gpu = torch.as_tensor(flat_phases, dtype=torch.long, device=dev)
    evt_gpu = torch.as_tensor(flat_event_idx, dtype=torch.long, device=dev)
    w_gpu   = torch.as_tensor(flat_weights, dtype=torch.float32, device=dev)

    # Pre-allocate expanded tensors for DE evaluation
    sta_expanded_p = sta_gpu.repeat_interleave(popsize, dim=0)
    arr_expanded_p = arr_gpu.repeat_interleave(popsize)
    w_expanded_p   = w_gpu.repeat_interleave(popsize)
    pha_expanded_p = pha_gpu.repeat_interleave(popsize).unsqueeze(1)

    # Phase Multipliers for S-waves (used when use_path_sigma=True)
    s_mult_gpu = torch.where(pha_gpu == 1, s_wave_multiplier, 1.0)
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

    # Order-agnostic calculation of local rank per event
    sorted_evt_init, perm_init = torch.sort(evt_gpu)
    local_pick_idx = torch.zeros(N_total, dtype=torch.long, device=dev)
    
    event_starts = torch.zeros(B, dtype=torch.long, device=dev)
    if B > 1:
        event_starts[1:] = torch.cumsum(picks_per_event, dim=0)[:-1]
    
    local_pick_idx[perm_init] = torch.arange(N_total, device=dev) - event_starts[sorted_evt_init]
    local_pick_idx = local_pick_idx.unsqueeze(1)

    # --- Surface Elevation Pre-processing ---
    surf_data = None
    if surface_profile is not None:
        x1_u = np.unique(surface_profile[:, 0])
        x2_u = np.unique(surface_profile[:, 1])
        n1, n2 = len(x1_u), len(x2_u)
        
        grid_z = surface_profile[:, 2].reshape(n1, n2)
        surf_grid_tensor = torch.as_tensor(grid_z, dtype=torch.float32, device=dev).unsqueeze(0).unsqueeze(0)
        
        surf_data = {
            'x1_min': x1_u[0], 'x1_max': x1_u[-1],
            'x2_min': x2_u[0], 'x2_max': x2_u[-1],
            'grid': surf_grid_tensor
        }

    b_min = torch.as_tensor(bounds_min, dtype=torch.float32, device=dev).view(1, 1, D)
    b_max = torch.as_tensor(bounds_max, dtype=torch.float32, device=dev).view(1, 1, D)
    b_range = b_max - b_min

    def get_surface_elevation(x1, x2):
        if surf_data is None:
            return torch.zeros_like(x1)
        
        orig_shape = x1.shape
        x1_flat = x1.reshape(-1)
        x2_flat = x2.reshape(-1)

        span_x1 = max(surf_data['x1_max'] - surf_data['x1_min'], 1e-5)
        span_x2 = max(surf_data['x2_max'] - surf_data['x2_min'], 1e-5)
        
        norm_x1 = torch.clamp(2.0 * (x1_flat - surf_data['x1_min']) / span_x1 - 1.0, -1.0, 1.0)
        norm_x2 = torch.clamp(2.0 * (x2_flat - surf_data['x2_min']) / span_x2 - 1.0, -1.0, 1.0)
        
        grid_coords = torch.stack([norm_x2, norm_x1], dim=-1).unsqueeze(0).unsqueeze(2)
        sampled = F.grid_sample(surf_data['grid'], grid_coords, mode='bilinear', padding_mode='border', align_corners=True)
        
        return sampled.view(-1).reshape(orig_shape)

    # --- Vectorized Physical Noise Helper ---
    def compute_sigma_sec_torch(pred_travel_times, phase_mult):
        """Computes expected physical sigma based on ray travel times."""
        t_clamp = torch.clamp(pred_travel_times, min=0.0)
        return (sigma_pick + gamma_path * torch.sqrt(t_clamp)) * phase_mult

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

        src_coords_expanded = coords_phys[evt_gpu].view(-1, 3)
        t0_expanded = t0_phys[evt_gpu].view(-1)

        pred_times_pair = trv_pairwise(sta_expanded, src_coords_expanded)
        pred_travel_times = torch.gather(pred_times_pair, 1, pha_expanded).squeeze(1)
        pred_arrivals = pred_travel_times + t0_expanded

        # Evaluate path-dependent dynamic sigma or fallback to constant sig_t
        if use_path_sigma:
            sigma_sec_flat = compute_sigma_sec_torch(pred_travel_times, s_mult_exp)
            sq_err = ((arr_expanded - pred_arrivals) ** 2) * w_expanded / (sigma_sec_flat ** 2)
        else:
            sq_err = ((arr_expanded - pred_arrivals) ** 2) * w_expanded / (sig_t ** 2)

        sq_err = sq_err.view(N_total, P)

        if trim > 0:
            encoded_keys = evt_gpu.unsqueeze(1).double() * 1e12 + sq_err.double()
            _, sort_indices = torch.sort(encoded_keys, dim=0)
            
            sorted_sq_err = torch.gather(sq_err, 0, sort_indices)
            sorted_evt = torch.gather(evt_gpu.unsqueeze(1).expand(-1, P), 0, sort_indices)
            local_ranks = torch.gather(local_pick_idx.expand(-1, P), 0, sort_indices)

            keep_thresholds = keep_counts[sorted_evt]
            keep_mask = (local_ranks < keep_thresholds)

            kept_sq_err = torch.where(keep_mask, sorted_sq_err, 0.0)
            
            loss_matrix = torch.zeros((B, P), device=dev)
            loss_matrix.scatter_add_(0, sorted_evt, kept_sq_err)
            loss_matrix = 0.5 * (loss_matrix / torch.clamp(keep_counts, min=1).unsqueeze(1).float())
        else:
            loss_matrix = torch.zeros((B, P), device=dev)
            evt_gpu_expanded = evt_gpu.unsqueeze(1).expand(-1, P)
            loss_matrix.scatter_add_(0, evt_gpu_expanded, sq_err)
            loss_matrix = 0.5 * (loss_matrix / torch.clamp(picks_per_event, min=1).float().unsqueeze(1))

        if surf_data:
            x1, x2, z = coords_phys[:, :, 0], coords_phys[:, :, 1], coords_phys[:, :, 2]
            surf_elev = get_surface_elevation(x1, x2)
            penetration = torch.relu(surf_elev - z)
            # Continuous smooth penalty matching L-BFGS to prevent optimization gaps
            air_penalty = 1e3 * (penetration / b_range[:, :, 2]) ** 2
            loss_matrix = loss_matrix + air_penalty

        return loss_matrix

    # --- 3. DE Optimization Loop ---
    pop_norm = torch.rand((B, popsize, D), device=dev)

    with torch.no_grad():
        c_phys = b_min[:, :, 0:3] + pop_norm[:, :, 0:3] * b_range[:, :, 0:3]
        t_phys = b_min[:, :, 3:4] + pop_norm[:, :, 3:4] * b_range[:, :, 3:4]
        loss = compute_de_loss(c_phys, t_phys)

    for g in range(maxiter):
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

        mutant = torch.clamp(best_pop + F_val * (x_r1 - x_r2), 0.0, 1.0)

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
    # de_sol_phys = b_min.view(B, D) + best_sol_norm * b_range.view(B, D)
    de_sol_phys = b_min.view(1, -1) + best_sol_norm * b_range.view(1, -1)

    # --- 4. Compute Residuals & Build Active Mask ---
    active_pick_mask = torch.ones(N_total, dtype=torch.bool, device=dev)
    batch_skipped_indices = []

    with torch.no_grad():
        c_de = de_sol_phys[:, 0:3].unsqueeze(1)
        t_de = de_sol_phys[:, 3].view(B, 1, 1)

        src_coords_expanded = c_de[evt_gpu].view(-1, 3)
        t0_expanded = t_de[evt_gpu].view(-1)

        pred_times_pair = trv_pairwise(sta_gpu, src_coords_expanded)
        pred_travel_times = torch.gather(pred_times_pair, 1, pha_gpu.unsqueeze(1)).squeeze(1)
        pred_arrivals = pred_travel_times + t0_expanded

        # Compute standardized residual (Z-score) or normalized time residual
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

        # Scale-invariant tolerance floor
        floor_buffer = 0.10 if use_path_sigma else (0.10 / sig_t)
        event_tolerances = torch.max(max_kept_res * untrim_factor, max_kept_res + floor_buffer)

        is_skipped = is_candidate & (sorted_res > event_tolerances[sorted_evt])
        active_pick_mask[sort_idx[is_skipped]] = False

        skipped_globals = sort_idx[is_skipped].cpu().numpy()
        skipped_events = sorted_evt[is_skipped].cpu().numpy()
        for b in range(B):
            batch_skipped_indices.append(skipped_globals[skipped_events == b])

    active_counts = torch.zeros(B, device=dev)
    active_counts.scatter_add_(0, evt_gpu, active_pick_mask.float())
    active_counts = torch.clamp(active_counts, min=1.0)

    # --- 5. L-BFGS Polish with Smooth Penalties ---
    best_sol_phys = de_sol_phys.detach().clone()
    
    if polish:
        best_sol_phys.requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [best_sol_phys],
            lr=1.0,
            max_iter=polish_iters,
            history_size=10,
            line_search_fn='strong_wolfe'
        )

        b_min_flat = b_min.view(1, D)
        b_max_flat = b_max.view(1, D)
        b_range_flat = b_range.view(1, D)

        def closure():
            optimizer.zero_grad()
            
            src_coords_expanded = best_sol_phys[:, 0:3][evt_gpu].view(-1, 3)
            t0_expanded = best_sol_phys[:, 3][evt_gpu].view(-1)

            pred_times_pair = trv_pairwise(sta_gpu, src_coords_expanded)
            pred_travel_times = torch.gather(pred_times_pair, 1, pha_gpu.unsqueeze(1)).squeeze(1)
            pred_arrivals = pred_travel_times + t0_expanded

            if use_path_sigma:
                sigma_sec_p = compute_sigma_sec_torch(pred_travel_times, s_mult_gpu)
                sq_err = ((arr_gpu - pred_arrivals) ** 2) * w_gpu / (sigma_sec_p ** 2)
            else:
                sq_err = ((arr_gpu - pred_arrivals) ** 2) * w_gpu / (sig_t ** 2)

            masked_sq_err = sq_err * active_pick_mask.float()
            
            event_losses = torch.zeros(B, device=dev)
            event_losses.scatter_add_(0, evt_gpu, masked_sq_err)
            
            p_loss = 0.5 * torch.mean(event_losses / active_counts)

            # Smooth scale-normalized boundary penalty
            norm_viol_min = torch.relu(b_min_flat - best_sol_phys) / b_range_flat
            norm_viol_max = torch.relu(best_sol_phys - b_max_flat) / b_range_flat
            bound_penalty = 1e4 * torch.sum(norm_viol_min ** 2 + norm_viol_max ** 2)
            p_loss = p_loss + bound_penalty

            if surf_data:
                x1 = best_sol_phys[:, 0].unsqueeze(1)
                x2 = best_sol_phys[:, 1].unsqueeze(1)
                z  = best_sol_phys[:, 2].unsqueeze(1)
                
                surf_elev = get_surface_elevation(x1, x2)
                
                penetration = torch.relu(surf_elev - z)
                penalty = 1e3 * torch.sum((penetration / b_range_flat[0, 2]) ** 2)
                p_loss = p_loss + penalty

            p_loss.backward()
            return p_loss

        optimizer.step(closure)

    with torch.no_grad():
        final_sol_phys = torch.clamp(best_sol_phys, b_min.view(1, D), b_max.view(1, D))
        final_coords = final_sol_phys[:, 0:3]
        final_time = final_sol_phys[:, 3]

        c_f = final_coords.unsqueeze(1)          # Shape: (B, 1, 3)
        t_f = final_time.view(B, 1, 1)           # Shape: (B, 1, 1)
        final_loss = compute_de_loss(c_f, t_f)
        final_prob = -final_loss.view(B).cpu().numpy()

    return (
        final_coords.cpu().numpy(),
        final_time.cpu().numpy(),
        final_prob,
        batch_skipped_indices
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



def MLE_particle_swarm_location_with_hull(trv, locs_use, arv_p, ind_p, arv_s, ind_s, lat_range, lon_range, depth_range, dx_depth, hull, ftrns1, ftrns2, sig_t = 3.0, n = 300, eps_thresh = 100, eps_steps = 5, init_vel = 1000, max_steps = 300, save_swarm = False, device = 'cpu'):

	if (len(arv_p) + len(arv_s)) == 0:
		return np.nan*np.ones((1,3)), np.nan, []

	def likelihood_estimate(x):

		## Assumes constant diagonal covariance matrix and 
		pred = trv(locs_use_cuda, torch.Tensor(x).to(device)).cpu().detach().numpy()
		sig_arv = np.concatenate((f_linear(pred[:,ind_p,0]), f_linear(pred[:,ind_s,1])), axis = 1)
		det_vals = np.prod(sig_arv, axis = 1) # *np.prod(sig_s, axis = 1)
		det_vals = 0.0 # np.prod(sig_p, axis = 1) # *np.prod(sig_s, axis = 1)
		pred_vals = remove_mean(np.concatenate((pred[:,ind_p,0], pred[:,ind_s,1]), axis = 1), 1)
		logprob = (-(len(ind_p) + len(ind_s))/2.0)*(2*np.pi) - 0.5*det_vals - 0.5*np.sum(((trgt - pred_vals)/sig_arv)**2, axis = 1)

		return logprob

	scale_x = np.array([lat_range[1] - lat_range[0], lon_range[1] - lon_range[0], depth_range[1] - depth_range[0]]).reshape(1,-1)
	offset_x = np.array([lat_range[0], lon_range[0], depth_range[0]]).reshape(1,-1)
	x0 = np.random.rand(n, 3)*scale_x + offset_x
	locs_use_cuda = torch.Tensor(locs_use).to(device)

	trgt = remove_mean(np.concatenate((arv_p, arv_s), axis = 0).reshape(1, -1), 1)

	## Make sig_t adaptive to average distance of stations..
	f_linear = lambda t: sig_t*np.ones(t.shape)

	logprob_init = likelihood_estimate(x0)
	# logprob_sample = np.copy()
	x0_argmax = np.argmax(logprob_init)
	x0_max = x0[x0_argmax].reshape(1,-1)
	x0_max_val = logprob_init.max()
	x0cart_max = ftrns1(x0_max)
	# val_global_best = logprob_init.max()

	xcart = ftrns1(np.copy(x0)) ## Need to do momentum, in Cartesian domain.
	xcart_best = np.copy(xcart) ## List of best positions for each particle.
	xcart_best_val = np.copy(logprob_init)
	xvel = np.random.randn(n,3)
	xvel = init_vel*xvel/np.linalg.norm(xvel, axis = 1, keepdims = True)

	w, c1, c2 = 0.4, 0.4, 0.4 ## Check this parameters!
	## Run particle-swarm.
	diffs = np.inf*np.ones(eps_steps) ## Save update increments in here. (roll, and overwrite).
	## If triangle distance of diff vector is less than threshold, then can terminate updates.
	Swarm = []

	converged_val, ninc = np.inf, 0
	while (converged_val > eps_thresh)*(ninc < max_steps):

		# find new positions, and velocities
		xvel_new = w*xvel + c1*np.random.rand(n,1)*(xcart_best - xcart) + c2*np.random.rand(n,1)*(x0cart_max - xcart)
		xcart_new = xcart + xvel_new ## New X is updated with "new" velocity

		## Check if points outside hull; if so, re-initilize.
		in_hull_val = in_hull(ftrns2(xcart_new), hull) # Double check this
		ioutside = np.where(in_hull_val == False)[0]
		if len(ioutside) > 0:
			xcart_new[ioutside] = ftrns1(np.random.rand(len(ioutside), 3)*scale_x + offset_x)
			xvel_new[ioutside] = np.random.randn(len(ioutside),3)
			xvel_new[ioutside] = init_vel*xvel_new[ioutside]/np.linalg.norm(xvel_new[ioutside], axis = 1, keepdims = True)

		# comput new likelihoods.
		logprob_sample = likelihood_estimate(ftrns2(xcart_new))
		max_sample = logprob_sample.max()
		max_sample_argmax = np.argmax(logprob_sample)

		## Increment, and update differential position measure
		## of best coordinate.
		diffs = np.roll(diffs, 1) ## Roll array one increment.
		diffs[0] = np.linalg.norm(x0cart_max - xcart_new[max_sample_argmax].reshape(1,-1))

		if max_sample > x0_max_val: ## Update global maximum
			x0_argmax = np.argmax(logprob_sample)
			x0_max = ftrns2(xcart_new[x0_argmax].reshape(1,-1))
			x0_max_val = max_sample*1.0
			x0cart_max = xcart_new[x0_argmax].reshape(1,-1)
		ineed_update = np.where(logprob_sample > xcart_best_val)[0]
		if len(ineed_update) > 0: ## Update individual particle maxima
			xcart_best[ineed_update] = xcart_new[ineed_update]
			xcart_best_val[ineed_update] = logprob_sample[ineed_update]
		xcart = np.copy(xcart_new) ## Update positions and velocities
		xvel = np.copy(xvel_new)

		## Update converged val
		converged_val = np.sqrt(np.sum(diffs**2)) ## Triangle sum, to bound max update over a sequence.
		ninc += 1

		if save_swarm == True:
			Swarm.append(np.concatenate((ftrns2(xcart), logprob_sample.reshape(-1,1)), axis = 1))

	# dx_depth = 50.0
	max_elev = float(depth_range[1])
	xdepth_query = np.arange(depth_range[0]*1.0, max_elev, dx_depth)
	xdepth_query = np.sort(np.minimum(np.maximum(xdepth_query + dx_depth*np.random.randn(len(xdepth_query)), float(depth_range[0])), max_elev))

	x0_max_query = np.copy(x0_max).repeat(len(xdepth_query), axis = 0)
	x0_max_query[:,2] = xdepth_query
	logprob_depths = likelihood_estimate(x0_max_query)
	iargmax = np.argmax(logprob_depths)
	x0_max = x0_max_query[iargmax].reshape(1,-1)
	x0_max_val = logprob_depths[iargmax]

	return x0_max, x0_max_val

def merge_nearby_stations(P, locs, ftrns1, spatial_win = 250.0, merge_picks = True, merge_ratio = 0.5, use_depths = True, merge_window = 1.5, verbose = True):

	ind_unique = np.unique(P[:,1].astype('int'))
	locs_use = locs[ind_unique]
	perm_vec = (-1*np.ones(len(locs))).astype('int')
	perm_vec[ind_unique] = np.arange(len(ind_unique))
	P_perm = np.copy(P)
	P_perm[:,1] = perm_vec[P[:,1].astype('int')]


	cnt = np.bincount(P_perm[:,1].astype('int'), minlength = len(locs_use))
	mask_vec = np.ones((1,3)) if use_depths == True else np.array([1.0, 1.0, 0.0]).reshape(1, -1)
	# tree_t = cKDTree(srcs[:,3].reshape(-1,1))

	tree_s = cKDTree(ftrns1(mask_vec*locs_use[:,0:3]))

	# lp_t = tree_t.query_ball_point(cat[:,3].reshape(-1,1), r = temporal_win)
	lp_s = tree_s.query_ball_point(ftrns1(mask_vec*locs_use[:,0:3]), r = spatial_win)
	inot_zero = np.where([len(lp_s[j]) > 0 for j in range(len(locs_use))])[0]
	edges_locs = np.hstack([np.concatenate((j*np.ones(len(lp_s[j])).reshape(1,-1), np.array(lp_s[j]).reshape(1,-1)), axis = 0) for j in inot_zero]).astype('int')

	## Optimization variable : The "active" or "inactive" of each station (weights: number of picks; maximize)
	weights = np.copy(cnt)
	weights[weights <= 0.0] = -0.1

	## Constraint [1] : At most one of each "pairwise similar" entry > 0
	A = []
	for i in range(edges_locs.shape[1]):
		vec = np.zeros(len(locs_use))
		vec[edges_locs[0,i]] = 1
		vec[edges_locs[1,i]] = 1
		A.append(vec.reshape(1,-1))
	A = np.vstack(A)
	b = np.ones((A.shape[0],1))


	## Solve optimization
	x = cp.Variable(A.shape[1], integer = True)
	prob = cp.Problem(cp.Minimize(-weights.T@x), constraints = [A@x <= b.reshape(-1), 0 <= x, x <= 1])
	prob.solve()
	assert prob.status == 'optimal', 'competitive assignment solution is not optimal'
	solution = np.round(x.value)

	## Assign picks and stations
	ind_keep = np.where(solution == 1)[0]
	ind_remove = np.delete(np.arange(len(locs_use)), ind_keep, axis = 0)
	locs_keep = locs_use[ind_keep]
	locs_remove = locs_use[ind_remove]

	tree = cKDTree(ind_keep.reshape(-1,1))
	ikeep_picks = np.where(tree.query(P_perm[:,1].reshape(-1,1))[0] == 0)[0]
	iremove_picks = np.delete(np.arange(len(P_perm)), ikeep_picks, axis = 0)

	if verbose == True:
		print('Merged %d stations into %d (%0.3f)'%(len(locs_use), len(ind_keep), len(ind_keep)/len(locs_use)))
		print('Retained %d picks of %d (%0.3f)'%(len(ikeep_picks), len(P), len(ikeep_picks)/len(P)))


	P_keep = P_perm[ikeep_picks]
	P_remove = P_perm[iremove_picks]

	assert(merge_picks == False)
	if (merge_picks == False) or (len(ind_remove) == 0):

		## Convert back to absolute list
		P_perm[:,1] = ind_unique[P_perm[:,1].astype('int')]
		P_keep[:,1] = ind_unique[P_keep[:,1].astype('int')]
		P_remove[:,1] = ind_unique[P_remove[:,1].astype('int')]
		ind_keep = ind_unique[ind_keep]
		assert(np.abs(locs_keep - locs[ind_keep]).max() < 1e-2)
		assert(len(set(np.unique(P_keep[:,1])).intersection(np.unique(P_remove[:,1]))) == 0)
		# assert(cKDTree(np.unique(P_keep[:,1]).reshape(-1,1)).query(P_remove[:,1].reshape(-1,1))[0].min() > 0)
		# assert(cKDTree(np.unique(P_remove[:,1]).reshape(-1,1)).query(P_keep[:,1].reshape(-1,1))[0].min() > 0)

		return P_keep, P_remove, ind_keep, locs_keep

	else:

		## Not implemented
		## If merge, then for all "removed" stations, map these stations picks to their 
		## assigned station based on a majority voting stratgey within a time window
		tree_subset = cKDTree(ftrns1(mask_vec*locs_keep))
		ip_match = tree_subset.query(ftrns1(mask_vec*locs_remove))
		ip_assign = np.where(ip_match[0] <= spatial_win)[0]
		ip_remove, ip_assign = ind_remove[ip_assign], ind_keep[ind_match[1][ip_assign]]
		## Absolute station indices of removed, and of their matched station

		## Now for each disjoint group (use disjoint graphs)

		return P_keep, ind_keep, locs_keep

def maximize_bipartite_assignment(cat, srcs, ftrns1, ftrns2, temporal_win = 10.0, spatial_win = 75e3, verbose = True):

	tree_t = cKDTree(srcs[:,3].reshape(-1,1))
	tree_s = cKDTree(ftrns1(srcs[:,0:3]))

	lp_t = tree_t.query_ball_point(cat[:,3].reshape(-1,1), r = temporal_win)
	lp_s = tree_s.query_ball_point(ftrns1(cat[:,0:3]), r = spatial_win)

	edges_cat_to_srcs = [np.array(list(set(lp_t[j]).intersection(lp_s[j]))) for j in range(cat.shape[0])]
	edges_cat_non_zero = np.where(np.array([len(edges_cat_to_srcs[j]) for j in range(cat.shape[0])]) > 0)[0]

	if sum([len(edges_cat_to_srcs[j]) for j in range(cat.shape[0])]) == 0:
		return np.array([]), [], [], [], []

	edges_cat_to_srcs = np.hstack([np.concatenate((j*np.ones(len(edges_cat_to_srcs[j])).reshape(1,-1), edges_cat_to_srcs[j].reshape(1,-1)), axis = 0) for j in edges_cat_non_zero]).astype('int')

	unique_cat_ind = np.sort(np.unique(edges_cat_to_srcs[0,:]))
	unique_src_ind = np.sort(np.unique(edges_cat_to_srcs[1,:]))

	nunique_cat = len(unique_cat_ind)
	nunique_src = len(unique_src_ind)

	temporal_diffs = cat[unique_cat_ind,3].reshape(-1,1) - srcs[unique_src_ind,3].reshape(1,-1)
	spatial_diffs = np.linalg.norm(ftrns1(cat[unique_cat_ind,0:3]).reshape(-1,1,3) - ftrns1(srcs[unique_src_ind,0:3]).reshape(1,-1,3), axis = 2)

	temporal_diffs[abs(temporal_diffs) > temporal_win] = np.inf
	spatial_diffs[abs(spatial_diffs) > spatial_win] = np.inf

	weights = np.exp(-0.5*(temporal_diffs**2)/(temporal_win**2))*np.exp(-0.5*(spatial_diffs**2)/(spatial_win**2))

	weights_unravel = weights.reshape(-1)
	weights_unravel[weights_unravel < 0.01] = -0.01 # This way, non-matches, are left unassigned

	## Make constraint matrix.
	# Each cat, assignment vector to at most one other sources.
	A1 = np.zeros((nunique_cat, len(weights_unravel)))
	for i in range(nunique_cat):
		A1[i,np.arange(nunique_src) + nunique_src*i] = 1.0

	## Make constraint matrix.
	# Each src, assignment vector to at most one other cat.
	A2 = np.zeros((nunique_src, len(weights_unravel)))
	for i in range(nunique_src):
		A2[i,np.arange(nunique_cat)*nunique_src + i] = 1.0

	A = np.concatenate((A1, A2), axis = 0)
	b = np.ones((A.shape[0],1))

	x = cp.Variable(A.shape[1], integer = True)
	prob = cp.Problem(cp.Minimize(-weights_unravel.T@x), constraints = [A@x <= b.reshape(-1), 0 <= x, x <= 1])
	prob.solve()
	assert prob.status == 'optimal', 'competitive assignment solution is not optimal'
	solution = np.round(x.value)

	assignment_vectors = solution.reshape(nunique_cat, nunique_src)
	assert(abs(assignment_vectors.sum(1) <= 1).min() == 1)
	assert(abs(assignment_vectors.sum(0) <= 1).min() == 1)

	results = []
	res = []
	for i in range(nunique_cat):
		i1 = np.where(assignment_vectors[i,:] > 0)[0]

		# print('temporal diff %0.4f'%temporal_diffs[i, i1[0]])
		# print('spatial diff %0.4f'%spatial_diffs[i, i1[0]])

		if len(i1) > 0:
			results.append(np.array([unique_cat_ind[i], unique_src_ind[i1[0]]]).reshape(1,-1))
			res.append((cat[unique_cat_ind[i],0:4] - srcs[unique_src_ind[i1[0]],0:4]).reshape(1,-1))

			if verbose == True:
				print('temporal diff %0.4f'%temporal_diffs[i, i1[0]])
				print('spatial diff %0.4f'%spatial_diffs[i, i1[0]])

	results = np.vstack(results)
	res = np.vstack(res)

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


import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

def maximize_bipartite_assignment_fast(cat, srcs, ftrns1, ftrns2, temporal_win=10.0, spatial_win=75e3, verbose=True):
    # 1. Spatial/Temporal KDTree Query to find candidate edges only
    tree_t = cKDTree(srcs[:, 3].reshape(-1, 1))
    tree_s = cKDTree(ftrns1(srcs[:, 0:3]))

    lp_t = tree_t.query_ball_point(cat[:, 3].reshape(-1, 1), r=temporal_win)
    lp_s = tree_s.query_ball_point(ftrns1(cat[:, 0:3]), r=spatial_win)

    # Intersection of spatial & temporal candidates per catalog event
    cat_indices = []
    src_indices = []
    
    for j in range(cat.shape[0]):
        cand = list(set(lp_t[j]).intersection(lp_s[j]))
        if cand:
            cat_indices.extend([j] * len(cand))
            src_indices.extend(cand)

    if not cat_indices:
        return np.array([]), np.array([])

    cat_indices = np.array(cat_indices)
    src_indices = np.array(src_indices)

    # 2. Extract unique participating nodes
    unique_cat_ind, cat_rev = np.unique(cat_indices, return_inverse=True)
    unique_src_ind, src_rev = np.unique(src_indices, return_inverse=True)

    nunique_cat = len(unique_cat_ind)
    nunique_src = len(unique_src_ind)

    # 3. Vectorized coordinate differences ONLY for valid spatial/temporal edges
    cat_coords = ftrns1(cat[unique_cat_ind, 0:3])
    src_coords = ftrns1(srcs[unique_src_ind, 0:3])
    cat_times = cat[unique_cat_ind, 3]
    src_times = srcs[unique_src_ind, 3]

    # Compute dense differences only within the compact sub-matrix
    t_diff = cat_times[:, None] - src_times[None, :]
    s_diff = np.linalg.norm(cat_coords[:, None, :] - src_coords[None, :, :], axis=2)

    # Calculate Gaussian weights
    weights = np.exp(-0.5 * (t_diff**2) / (temporal_win**2)) * np.exp(-0.5 * (s_diff**2) / (spatial_win**2))
    
    # Filter out weak couplings below 0.01 threshold
    weights[abs(t_diff) > temporal_win] = 0
    weights[abs(s_diff) > spatial_win] = 0
    weights[weights < 0.01] = 0

    # 4. Global Maximum Bipartite Matching via Scipy
    # (Negate weights to turn maximization into cost minimization)
    row_ind, col_ind = linear_sum_assignment(-weights)

    # Filter out zero-weight assignments
    valid_matches = weights[row_ind, col_ind] > 0
    row_ind = row_ind[valid_matches]
    col_ind = col_ind[valid_matches]

    # 5. Build global index output map
    matched_cat_global = unique_cat_ind[row_ind]
    matched_src_global = unique_src_ind[col_ind]

    results = np.column_stack([matched_cat_global, matched_src_global])
    res = cat[matched_cat_global, 0:4] - srcs[matched_src_global, 0:4]

    if verbose:
        print(f"Matched {len(results)} source-to-source pairs.")

    return results, res





## Interpolation class
class NNInterp(nn.Module):
	def __init__(self, pos, ftrns1, ftrns1_diff, device = 'cpu', n_res = 11, dx = None, scale_x = 1000.0):
		super(NNInterp, self).__init__()

		## Increase n_res for more accuracy

		## pos is reference nodes (nodes with pre-defined values)
		## grid is the "sampling grid", used to compute mass weights
		## and determine reference nodes in pos for each veroinal cell

		# self.pos = torch.Tensor(np.copy(pos)).to(device)
		# self.grid = torch.Tensor(np.copy(grid)).to(device)


		self.scale_x = scale_x
		self.device = device
		self.ftrns1 = ftrns1
		self.ftrns1_diff = ftrns1_diff
		self.tree = cKDTree(ftrns1(pos)/self.scale_x)
		self.pos_cuda = torch.Tensor(ftrns1(pos)/self.scale_x).to(device)
		self.n_pos = len(pos)

		## Find average nearest neighbor distance
		if dx is None:
			irand_query = np.random.choice(len(pos), size = 1000)
			dx = np.quantile(self.tree.query(ftrns1(pos[irand_query])/self.scale_x, k = 5)[0][:,1::].mean(1), 0.8)*self.scale_x/n_res # /2.0


		x1 = np.linspace(0, n_res*dx, n_res) - n_res*dx/2.0
		x11, x12, x13 = np.meshgrid(x1, x1, x1)
		self.xx = np.concatenate((x11.reshape(-1,1), x12.reshape(-1,1), x13.reshape(-1,1)), axis = 1)
		self.x_grid = x1
		self.n_axis = len(x1)
		self.n_grid = len(self.xx)
		# self.batch = torch.zeros(self.n_grid).to(device)
		self.batch = np.zeros(self.n_grid) # .to(device)
		print('Dimension length: %0.4f'%(x1.max() - x1.min()))
		print('Grid size: %d'%(len(pos)))
		print('Query size: %d'%(self.n_grid))

	def forward(self, vals, x_query):

		st1 = time.time()
		if np.ndim(vals) == 1:
			vals = vals.reshape(-1,1)

		assert(len(vals) == self.n_pos) ## Input field measured on reference grid, and query points
		query_points = (ftrns1(x_query).repeat(self.n_grid, axis = 0) + np.tile(self.xx, (len(x_query), 1)))/self.scale_x


		edges_ref = self.tree.query(query_points) ## Nearest reference node to all grid


		dist_query = np.linalg.norm(query_points - ftrns1(x_query).repeat(self.n_grid, axis = 0)/self.scale_x, axis = 1)


		batch = np.hstack([self.batch + i for i in range(len(x_query))])

		## Find points assigned to query
		iwhere = np.where(dist_query <= edges_ref[0])[0] ## Points which are nearest to the query (These are only points relevent to each query)
		print('Ratio used %0.4f'%(len(iwhere)/len(dist_query)))
		batch_slice = batch[iwhere] ## Query indices
		neighbor_slice = edges_ref[1][iwhere]


		# pdb.set_trace()
		neighbor_slice_batched = (neighbor_slice + batch_slice*self.n_pos).astype('int')
		vals_slice = vals[neighbor_slice]


		## Stack for each query
		vals_query = scatter(torch.ones(len(batch_slice),1).to(self.device), torch.Tensor(batch_slice).long().to(self.device), dim = 0, dim_size = len(x_query), reduce = 'sum')

		## Find unique query points (in batched indicy representation)
		iunique = np.unique(neighbor_slice_batched).astype('int')

		iunique_vals = torch.Tensor(vals[np.mod(iunique, self.n_pos).astype('int')]).to(device)

		tree_perm = cKDTree(iunique.reshape(-1,1))
		neighbor_slice_batched_perm = tree_perm.query(neighbor_slice_batched.reshape(-1,1))[1]

		vals_per_slice = scatter(torch.ones(len(neighbor_slice_batched_perm),1).to(self.device), torch.Tensor(neighbor_slice_batched_perm).long().to(self.device), dim = 0, dim_size = len(iunique), reduce = 'sum')
		query_ind = np.floor(iunique/self.n_pos).astype('int')

		vals_pred = scatter(iunique_vals*(vals_per_slice/vals_query[query_ind]), torch.Tensor(query_ind).long().to(self.device), dim = 0, dim_size = len(x_query), reduce = 'sum')

		return vals_pred






















