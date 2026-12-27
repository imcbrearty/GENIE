# common_imports.py

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from collections import defaultdict
import glob
import heapq
import math
import pathlib
import random
import copy
import re
import sys
import time

import networkx as nx
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
# from scipy.sparse.csgraph import connected_components as sp_cc
from scipy.sparse.csgraph import minimum_spanning_tree as sp_mst
from scipy.spatial import Delaunay, cKDTree
from scipy.optimize import linear_sum_assignment
from scipy.optimize import milp, LinearConstraint, Bounds
from typing import Optional
import torch
import torch.nn as nn
from torch import optim
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.utils.checkpoint import checkpoint
from scipy.stats import gamma, beta
import cvxpy as cp
import yaml
from obspy.taup import TauPyModel
from sklearn.metrics import r2_score
from torch_cluster import knn
from collections import OrderedDict
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.pool import radius
from torch_geometric.utils import (
	add_self_loops,
	degree,
	remove_self_loops,
	scatter,
	softmax,
	subgraph,
)

## Module imports
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import remove_self_loops
from torch.profiler import profile, ProfilerActivity
from torch_geometric.utils import add_self_loops
from torch_geometric.utils import subgraph
from torch_geometric.utils import degree
from torch.nn import functional as F
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax
from torch_geometric.nn.pool import radius
from torch_cluster import knn
from obspy.taup import TauPyModel

try:
	from joblib import Parallel, delayed
	HAS_JOBLIB = True
except ImportError:
	HAS_JOBLIB = False
