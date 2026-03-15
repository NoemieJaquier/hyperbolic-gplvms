from itertools import accumulate
import torch
from geoopt.manifolds import Lorentz
from geoopt import ManifoldParameter
from geoopt.optim import RiemannianAdam

from HyperbolicEmbeddings.hyperbolic_distributions.hyperbolic_wrapped_normal import LorentzWrappedNormal
from HyperbolicEmbeddings.hyperbolic_manifold.lorentz_functions_torch import exp_map_mu0, log_map_mu0, exp_map
from HyperbolicEmbeddings.losses.graph_based_loss import HyperbolicStressLossTermExactMLL
from HyperbolicEmbeddings.gplvm.gplvm_initializations import euclidean_stress_loss_initialization, get_Euclidean_noisy_line, get_circular_vectors


def hyperbolic_tangent_pca_initialization(data, latent_dim):
    """
    Compute the initialization of the latent variables using PCA. The initial latent variables obtained with Euclidean
    PCA are transformed to elements on the tangent space at the origin and then projected on the hyperbolic manifold
    with the exponential map.

    Parameters
    ----------
    :param data: observations  [nb_data x dimension]
    :param latent_dim: dimension of the latent space

    Return
    ------
    :return initial latent variables [nb_data x latent dimension]
    """
    U, S, V = torch.pca_lowrank(data, q=latent_dim)
    reduced_data = 0.1 * torch.matmul(data, V[:, :latent_dim])
    augmented_reduced_data = torch.hstack((torch.zeros_like(reduced_data[:, 0])[:, None], reduced_data))
    return torch.nn.Parameter(exp_map_mu0(augmented_reduced_data))


def hyperbolic_stress_loss_initialization(data: torch.Tensor, latent_dim: int, graph_distances: torch.Tensor,
                                          n_steps=1000, verbose: bool = True, preinit_type: str = 'Euclidean') \
        -> torch.Tensor:
    """
    Initialize hyperbolic latent variables to minimize the stress with respect to associated graph distances by
    minimizing the stress loss (Eq. 10 in [1])

    [1] C. Cruceru. "Computationally Tractable Riemannian Manifolds for Graph Embeddings." AAAI, 2021


    Parameters
    ----------
    data: observations in the original space
    latent_dim: dimension of the latent space
    graph_distances: Graph distance matrix for all pairs of data points
    n_steps: number of steps for carrying the optimization
    verbose: If True, print the evolution of the stress loss during the optimization
    preinit_type: pre-initialization approach (based on Euclidean stress loss or random)

    Returns
    -------
    Hyperbolic latent variables minimizing the stress loss

    """

    if preinit_type == 'Euclidean':
        X_eucl = euclidean_stress_loss_initialization(data, latent_dim, graph_distances, verbose=False)
        X_eucl = torch.hstack((torch.zeros_like(X_eucl[:, 0])[:, None], X_eucl))
        X_eucl = X_eucl - X_eucl.mean(dim=0)
        X = exp_map_mu0(X_eucl)
    else:
        sample_mean = torch.zeros(latent_dim + 1)  # Mean on the Lorentz model -> Q+1
        sample_mean[0] = 1.
        sample_scale = 0.1 * torch.ones(latent_dim)  # On the tangent space of the mean on the Lorentz model -> Q
        sample_distribution = LorentzWrappedNormal(sample_mean, sample_scale)
        X = torch.nn.Parameter(sample_distribution.sample((1, data.shape[0])).squeeze())

    X = ManifoldParameter(X, manifold=Lorentz())

    stress = HyperbolicStressLossTermExactMLL(graph_distances)

    optim = RiemannianAdam([{"params": X}], lr=0.01)

    for step in range(n_steps):
        optim.zero_grad()
        loss = -stress.loss(X)
        loss.backward()
        optim.step()
        if verbose and not step % 100:
            print(f"Iter {step + 1}/{n_steps}: {loss.item()}")
    if verbose:
        print(f"Iter {step + 1}/{n_steps}: {loss.item()}")

    return X


def hyperbolic_stress_loss_trajectories_initialization(data: torch.Tensor, grasp_groups: list[int], latent_dim: int, graph_distances: torch.Tensor, trajectory_indices: list[tuple[int, int]], origin_indices: list, non_nan_indices: list, n_steps=2000, verbose: bool = True) \
        -> torch.Tensor:
    """
    Initialize hyperbolic latent variables to minimize the stress with respect to associated graph distances by
    minimizing the stress loss (Eq. 10 in [1])

    [1] C. Cruceru. "Computationally Tractable Riemannian Manifolds for Graph Embeddings." AAAI, 2021


    Parameters
    ----------
    data: observations in the original space
    latent_dim: dimension of the latent space
    graph_distances: Graph distance matrix for all pairs of data points
    n_steps: number of steps for carrying the optimization
    verbose: If True, print the evolution of the stress loss during the optimization
    preinit_type: pre-initialization approach (based on Euclidean stress loss or random)

    Returns
    -------
    Hyperbolic latent variables minimizing the stress loss

    """
    sample_mean = torch.zeros(latent_dim + 1)  # Mean on the Lorentz model -> Q+1
    sample_mean[0] = 1.
    # sample_scale = 0.01 * torch.ones(latent_dim)  # On the tangent space of the mean on the Lorentz model -> Q
    # sample_distribution = LorentzWrappedNormal(sample_mean, sample_scale)
    # X = sample_distribution.sample((1, data.shape[0])).squeeze()

    X = hyperbolic_random_groups_initialization(grasp_groups, latent_dim, trajectory_indices, scaling_factor=1.5)
    X[origin_indices] = sample_mean
    X = torch.nn.Parameter(X)

    X = ManifoldParameter(X, manifold=Lorentz())

    stress = HyperbolicStressLossTermExactMLL(graph_distances)

    optim = RiemannianAdam([{"params": X}], lr=0.01)

    for step in range(n_steps):
        optim.zero_grad()
        loss = -stress.loss(X[non_nan_indices])
        loss.backward()
        optim.step()
        if verbose and not step % 100:
            print(f"Iter {step + 1}/{n_steps}: {loss.item()}")
    if verbose:
        print(f"Iter {step + 1}/{n_steps}: {loss.item()}")

    end_indices = [end-1 for _, end in trajectory_indices]

    X_traj = torch.nn.Parameter(hyperbolic_end_points_initialization(X[end_indices], trajectory_indices))
    return ManifoldParameter(X_traj, manifold=Lorentz())


def hyperbolic_end_points_initialization(X_end_points: torch.Tensor, trajectory_indices: list[tuple[int, int]]) -> torch.Tensor:
    """
    maps end points to full trajectories starting from the origin.

    Parameters
    -
    X_end_points: [P, D]        P manifold points each representing the end point of a trajectory
    trajectory_indices: [P, 2]  list of start and end indices of each trajectory 

    Returns
    -
    X_init: [N, D]  P trajectories where X_init[trajectory_indices[i,1]] = X_end_points[i]
    """
    N, D = trajectory_indices[-1][1], X_end_points.shape[1]  # end index of last trajectory equals sum of points of all trajectories
    X_end_points_tangent = log_map_mu0(X_end_points)  # [P, D]
    X_init_tangent = torch.zeros(N, D)  # [N, D]
    for i, (start, end) in enumerate(trajectory_indices):
        origin_tangent = torch.zeros(D)  # [D]
        X_init_tangent[start:end, 1:] = get_Euclidean_noisy_line(origin_tangent[1:], X_end_points_tangent[i, 1:], end-start, stddev=0.1)
    return exp_map_mu0(X_init_tangent)  # [N, D]


def hyperbolic_random_groups_initialization(groups: list[int], latent_dim: int, start_end_indices: list[tuple[int, int]], scaling_factor=1.) -> torch.Tensor:
    """
    groups:                              list of number of trajectories in each group
    start_end_indices: [(start, end)]    list of indices that determine the start and end of the stacked trajectories.
    """
    n_groups, n_trajectories = len(groups), len(start_end_indices)
    circular_tangent_space_vectors = get_circular_tangent_space_vectors(n_groups, latent_dim, scaling_factor)  # [n_groups, D]
    group_centers = exp_map_mu0(circular_tangent_space_vectors)  # [n_groups, D]
    X_end_points = torch.zeros(n_trajectories, latent_dim+1)
    for i, (start, end) in enumerate(zip(accumulate([0, *groups]), accumulate(groups))):
        trajectory_offsets_tangents = get_circular_tangent_space_vectors(end-start, latent_dim, scaling_factor/10)
        group_center = group_centers[i].repeat(end-start, 1)  # [end-start, D]
        X_end_points[start:end] = exp_map(trajectory_offsets_tangents, group_center)
    return hyperbolic_end_points_initialization(X_end_points, start_end_indices)


def get_circular_tangent_space_vectors(N: int, latent_dim: int, distance_from_origin: float) -> torch.Tensor:
    """
    returns circular evenly spaced tangent space vectors in the origins tangent space of the manifold.

    Returns
    -
    tangent_space_vectors: [N, D]  N tangent space vectors
    """
    U = get_circular_vectors(N, latent_dim, distance_from_origin)
    U = torch.concatenate([torch.zeros(N, 1), U], dim=1)
    return U  # [N, D]
