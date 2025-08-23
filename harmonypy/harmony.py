# harmonypy - A data alignment algorithm.
# Copyright (C) 2018  Ilya Korsunsky
#               2019  Kamil Slowikowski <kslowikowski@gmail.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from functools import partial
import math
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import logging

from ._xp import get_xp, is_cupy, asnumpy

# create logger
logger = logging.getLogger('harmonypy')
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)

# from IPython.core.debugger import set_trace

def run_harmony(
    data_mat: np.ndarray,
    meta_data: pd.DataFrame,
    vars_use,
    theta = None,
    lamb = None,
    sigma = 0.1,
    nclust = None,
    tau = 0,
    block_size = 0.05,
    max_iter_harmony = 10,
    max_iter_kmeans = 20,
    epsilon_cluster = 1e-5,
    epsilon_harmony = 1e-4,
    plot_convergence = False,
    verbose = True,
    reference_values = None,
    cluster_prior = None,
    random_state = 0,
    cluster_fn = 'kmeans',
    use_cupy: bool = False,
    cupy_device: int = None,
    return_numpy: bool = True,
    dtype = None,  # e.g. "float32" for GPU speed
):
    """Run Harmony.
    """

    # Pick the backend (numpy or cupy)
    xp = get_xp(use_cupy)
    if is_cupy(xp) and cupy_device is not None:
        import cupy as cp
        cp.cuda.Device(cupy_device).use()

    N = meta_data.shape[0]
    if data_mat.shape[1] != N:
        data_mat = data_mat.T

    assert data_mat.shape[1] == N, \
       "data_mat and meta_data do not have the same number of cells"

    if nclust is None:
        nclust = np.min([np.round(N / 30.0), 100]).astype(int)

    if type(sigma) is float and nclust > 1:
        sigma = np.repeat(sigma, nclust)

    if isinstance(vars_use, str):
        vars_use = [vars_use]

    # Keep metadata processing on CPU
    phi = pd.get_dummies(meta_data[vars_use]).to_numpy().T
    phi_n = meta_data[vars_use].describe().loc['unique'].to_numpy().astype(int)

    if theta is None:
        theta = np.repeat([1] * len(phi_n), phi_n)
    elif isinstance(theta, float) or isinstance(theta, int):
        theta = np.repeat([theta] * len(phi_n), phi_n)
    elif len(theta) == len(phi_n):
        theta = np.repeat([theta], phi_n)

    assert len(theta) == np.sum(phi_n), \
        "each batch variable must have a theta"

    if lamb is None:
        lamb = np.repeat([1] * len(phi_n), phi_n)
    elif isinstance(lamb, float) or isinstance(lamb, int):
        lamb = np.repeat([lamb] * len(phi_n), phi_n)
    elif len(lamb) == len(phi_n):
        lamb = np.repeat([lamb], phi_n)

    assert len(lamb) == np.sum(phi_n), \
        "each batch variable must have a lambda"

    # Number of items in each category.
    N_b = phi.sum(axis = 1)
    # Proportion of items in each category.
    Pr_b = N_b / N

    if tau > 0:
        theta = theta * (1 - np.exp(-(N_b / (nclust * tau)) ** 2))

    # Default dtype for GPU
    if dtype is None:
        if is_cupy(xp):
            dtype = xp.float32
        else:
            dtype = None  # Let numpy use default float64
    elif isinstance(dtype, str):
        dtype = xp.dtype(dtype)

    # Convert arrays to xp backend
    Z_xp = xp.asarray(data_mat, dtype=dtype)  # (d, N)
    Phi_xp = xp.asarray(phi, dtype=dtype)  # (B, N)
    Phi_moe_xp = xp.vstack((xp.ones(N, dtype=dtype), Phi_xp))  # (B+1, N)
    Pr_b_xp = xp.asarray(Pr_b, dtype=dtype)  # (B,)

    # lamb_mat in xp
    lamb_vec = xp.concatenate([xp.array([0], dtype=dtype), xp.asarray(lamb, dtype=dtype)])
    lamb_mat_xp = xp.diag(lamb_vec)

    # Seed both RNGs for reproducibility
    if random_state is not None:
        np.random.seed(random_state)
        if is_cupy(xp):
            import cupy as cp
            cp.random.seed(random_state)

    # Convert sigma and theta to xp backend
    sigma_xp = xp.asarray(sigma, dtype=dtype)
    theta_xp = xp.asarray(theta, dtype=dtype)

    ho = Harmony(
        Z_xp, Phi_xp, Phi_moe_xp, Pr_b_xp, sigma_xp, theta_xp, max_iter_harmony, max_iter_kmeans,
        epsilon_cluster, epsilon_harmony, nclust, block_size, lamb_mat_xp, verbose,
        random_state, cluster_fn, xp=xp
    )

    # Convert back to numpy if requested
    if return_numpy and is_cupy(xp):
        ho.Z_corr = asnumpy(ho.Z_corr)
        ho.Z_cos = asnumpy(ho.Z_cos)
        ho.W = asnumpy(ho.W)

    return ho

class Harmony(object):
    def __init__(
            self, Z, Phi, Phi_moe, Pr_b, sigma,
            theta, max_iter_harmony, max_iter_kmeans,
            epsilon_kmeans, epsilon_harmony, K, block_size,
            lamb, verbose, random_state=None, cluster_fn='kmeans', xp=np
    ):
        self.xp = xp
        self.Z_corr = self.xp.asarray(Z)
        self.Z_orig = self.xp.asarray(Z)

        self.Z_cos = self.Z_orig / self.Z_orig.max(axis=0)
        self.Z_cos = self.Z_cos / self.xp.linalg.norm(self.Z_cos, ord=2, axis=0)

        self.Phi             = Phi
        self.Phi_moe         = Phi_moe
        self.N               = self.Z_corr.shape[1]
        self.Pr_b            = Pr_b
        self.B               = self.Phi.shape[0] # number of batch variables
        self.d               = self.Z_corr.shape[0]
        self.window_size     = 3
        self.epsilon_kmeans  = epsilon_kmeans
        self.epsilon_harmony = epsilon_harmony

        self.lamb            = lamb
        self.sigma           = sigma
        self.sigma_prior     = sigma
        self.block_size      = block_size
        self.K               = K                # number of clusters
        self.max_iter_harmony = max_iter_harmony
        self.max_iter_kmeans = max_iter_kmeans
        self.verbose         = verbose
        self.theta           = theta

        self.objective_harmony        = []
        self.objective_kmeans         = []
        self.objective_kmeans_dist    = []
        self.objective_kmeans_entropy = []
        self.objective_kmeans_cross   = []
        self.kmeans_rounds  = []

        self.allocate_buffers()
        if cluster_fn == 'kmeans':
            cluster_fn = partial(Harmony._cluster_kmeans, random_state=random_state)
        self.init_cluster(cluster_fn)
        self.harmonize(self.max_iter_harmony, self.verbose)

    def result(self):
        return self.Z_corr

    def allocate_buffers(self):
        self._scale_dist = self.xp.zeros((self.K, self.N))
        self.dist_mat    = self.xp.zeros((self.K, self.N))
        self.O           = self.xp.zeros((self.K, self.B))
        self.E           = self.xp.zeros((self.K, self.B))
        self.W           = self.xp.zeros((self.B + 1, self.d))
        self.Phi_Rk      = self.xp.zeros((self.B + 1, self.N))

    @staticmethod
    def _cluster_kmeans(data, K, random_state):
        # Start with cluster centroids
        logger.info("Computing initial centroids with sklearn.KMeans...")
        model = KMeans(n_clusters=K, init='k-means++',
                       n_init=10, max_iter=25, random_state=random_state)
        model.fit(data)
        km_centroids, km_labels = model.cluster_centers_, model.labels_
        logger.info("sklearn.KMeans initialization complete.")
        return km_centroids

    def init_cluster(self, cluster_fn):
        # Convert to CPU for sklearn KMeans
        Z_cos_cpu = asnumpy(self.Z_cos).T
        Y_cpu = cluster_fn(Z_cos_cpu, self.K).T  # CPU centroids
        self.Y = self.xp.asarray(Y_cpu)  # back to xp

        # (1) Normalize
        self.Y = self.Y / self.xp.linalg.norm(self.Y, ord=2, axis=0)
        # (2) Assign cluster probabilities
        self.dist_mat = 2 * (1 - self.xp.dot(self.Y.T, self.Z_cos))
        self.R = -self.dist_mat
        self.R = self.R / self.sigma[:,None]
        self.R -= self.xp.max(self.R, axis = 0)
        self.R = self.xp.exp(self.R)
        self.R = self.R / self.xp.sum(self.R, axis = 0)
        # (3) Batch diversity statistics
        self.E = self.xp.outer(self.xp.sum(self.R, axis=1), self.Pr_b)
        self.O = self.xp.inner(self.R , self.Phi)
        self.compute_objective()
        # Save results
        self.objective_harmony.append(self.objective_kmeans[-1])

    def compute_objective(self):
        kmeans_error = self.xp.sum(self.xp.multiply(self.R, self.dist_mat))
        # Entropy
        _entropy = self.xp.sum(safe_entropy(self.R, self.xp) * self.sigma[:,self.xp.newaxis])
        # Cross Entropy
        x = (self.R * self.sigma[:,self.xp.newaxis])
        y = self.xp.tile(self.theta[:,self.xp.newaxis], self.K).T
        z = self.xp.log((self.O + 1) / (self.E + 1))
        w = self.xp.dot(y * z, self.Phi)
        _cross_entropy = self.xp.sum(x * w)
        # Save results
        self.objective_kmeans.append(kmeans_error + _entropy + _cross_entropy)
        self.objective_kmeans_dist.append(kmeans_error)
        self.objective_kmeans_entropy.append(_entropy)
        self.objective_kmeans_cross.append(_cross_entropy)

    def harmonize(self, iter_harmony=10, verbose=True):
        converged = False
        for i in range(1, iter_harmony + 1):
            if verbose:
                logger.info("Iteration {} of {}".format(i, iter_harmony))
            # STEP 1: Clustering
            self.cluster()
            # STEP 2: Regress out covariates
            # self.moe_correct_ridge()
            self.Z_cos, self.Z_corr, self.W, self.Phi_Rk = moe_correct_ridge(
                self.Z_orig, self.Z_cos, self.Z_corr, self.R, self.W, self.K,
                self.Phi_Rk, self.Phi_moe, self.lamb, self.xp
            )
            # STEP 3: Check for convergence
            converged = self.check_convergence(1)
            if converged:
                if verbose:
                    logger.info(
                        "Converged after {} iteration{}"
                        .format(i, 's' if i > 1 else '')
                    )
                break
        if verbose and not converged:
            logger.info("Stopped before convergence")
        return 0

    def cluster(self):
        # Z_cos has changed
        # R is assumed to not have changed
        # Update Y to match new integrated data
        self.dist_mat = 2 * (1 - self.xp.dot(self.Y.T, self.Z_cos))
        for i in range(self.max_iter_kmeans):
            # print("kmeans {}".format(i))
            # STEP 1: Update Y
            self.Y = self.xp.dot(self.Z_cos, self.R.T)
            self.Y = self.Y / self.xp.linalg.norm(self.Y, ord=2, axis=0)
            # STEP 2: Update dist_mat
            self.dist_mat = 2 * (1 - self.xp.dot(self.Y.T, self.Z_cos))
            # STEP 3: Update R
            self.update_R()
            # STEP 4: Check for convergence
            self.compute_objective()
            if i > self.window_size:
                converged = self.check_convergence(0)
                if converged:
                    break
        self.kmeans_rounds.append(i)
        self.objective_harmony.append(self.objective_kmeans[-1])
        return 0

    def update_R(self):
        self._scale_dist = -self.dist_mat
        self._scale_dist = self._scale_dist / self.sigma[:,None]
        self._scale_dist -= self.xp.max(self._scale_dist, axis=0)
        self._scale_dist = self.xp.exp(self._scale_dist)
        # Update cells in blocks
        update_order = self.xp.arange(self.N)
        self.xp.random.shuffle(update_order)
        n_blocks = max(1, math.ceil(1 / self.block_size))
        blocks = self.xp.array_split(update_order, n_blocks)
        for b in blocks:
            # STEP 1: Remove cells
            self.E -= self.xp.outer(self.xp.sum(self.R[:,b], axis=1), self.Pr_b)
            self.O -= self.xp.dot(self.R[:,b], self.Phi[:,b].T)
            # STEP 2: Recompute R for removed cells
            self.R[:,b] = self._scale_dist[:,b]
            self.R[:,b] = self.xp.multiply(
                self.R[:,b],
                self.xp.dot(
                    self.xp.power((self.E + 1) / (self.O + 1), self.theta),
                    self.Phi[:,b]
                )
            )
            self.R[:,b] = self.R[:,b] / self.xp.linalg.norm(self.R[:,b], ord=1, axis=0)
            # STEP 3: Put cells back
            self.E += self.xp.outer(self.xp.sum(self.R[:,b], axis=1), self.Pr_b)
            self.O += self.xp.dot(self.R[:,b], self.Phi[:,b].T)
        return 0

    def check_convergence(self, i_type):
        obj_old = 0.0
        obj_new = 0.0
        # Clustering, compute new window mean
        if i_type == 0:
            okl = len(self.objective_kmeans)
            for i in range(self.window_size):
                obj_old += self.objective_kmeans[okl - 2 - i]
                obj_new += self.objective_kmeans[okl - 1 - i]
            if abs(obj_old - obj_new) / abs(obj_old) < self.epsilon_kmeans:
                return True
            return False
        # Harmony
        if i_type == 1:
            obj_old = self.objective_harmony[-2]
            obj_new = self.objective_harmony[-1]
            if (obj_old - obj_new) / abs(obj_old) < self.epsilon_harmony:
                return True
            return False
        return True


def safe_entropy(x, xp):
    y = xp.multiply(x, xp.log(x))
    y[~xp.isfinite(y)] = 0.0
    return y

def moe_correct_ridge(Z_orig, Z_cos, Z_corr, R, W, K, Phi_Rk, Phi_moe, lamb, xp):
    Z_corr = Z_orig.copy()
    for i in range(K):
        Phi_Rk = xp.multiply(Phi_moe, R[i,:])
        x = xp.dot(Phi_Rk, Phi_moe.T) + lamb
        W = xp.dot(xp.dot(xp.linalg.inv(x), Phi_Rk), Z_orig.T)
        W[0,:] = 0 # do not remove the intercept
        Z_corr -= xp.dot(W.T, Phi_Rk)
    Z_cos = Z_corr / xp.linalg.norm(Z_corr, ord=2, axis=0)
    return Z_cos, Z_corr, W, Phi_Rk

