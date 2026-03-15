from itertools import accumulate
import torch
from torch.optim.adam import Adam

from HyperbolicEmbeddings.losses.graph_based_loss import EuclideanStressLossTermExactMLL


def pca_initialization(data: torch.Tensor, latent_dim: int):
    """
    Compute the initialization of the latent variables using PCA.

    Parameters
    ----------
    :param data: observations  [nb_data x dimension]
    :param latent_dim: dimension of the latent space

    Return
    ------
    :return initial latent variables [nb_data x latent dimension]
    """
    U, S, V = torch.pca_lowrank(data, q=latent_dim)
    return torch.nn.Parameter(torch.matmul(data, V[:, :latent_dim]))


def euclidean_stress_loss_initialization(data: torch.Tensor, latent_dim: int, graph_distances: torch.Tensor,
                               n_steps=1000, verbose: bool = True, preinit_type: str = 'PCA') -> torch.Tensor:
    """
    Initialize Euclidean latent variables to minimize the stress with respect to associated graph distances by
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
    Euclidean latent variables minimizing the stress loss

    """

    if preinit_type == 'PCA':
        X = pca_initialization(data, latent_dim)
    else:
        X = torch.nn.Parameter(torch.randn(data.shape[0], latent_dim))

    stress = EuclideanStressLossTermExactMLL(graph_distances)

    optim = Adam([{"params": X}], lr=0.01)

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


def euclidean_stress_loss_trajectories_initialization(data: torch.Tensor, grasp_groups: list[int], latent_dim: int, graph_distances: torch.Tensor, trajectory_indices: list[tuple[int, int]], origin_indices: list, non_nan_indices: list, n_steps=2000, verbose: bool = True) \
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
    Euclidean latent variables minimizing the stress loss

    """
    X = euclidean_random_groups_initialization(grasp_groups, latent_dim, trajectory_indices, scaling_factor=1.5)
    X[origin_indices] = torch.zeros(latent_dim)
    X = torch.nn.Parameter(X)

    stress = EuclideanStressLossTermExactMLL(graph_distances)

    optim = Adam([{"params": X}], lr=0.01)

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

    X_traj = torch.nn.Parameter(euclidean_end_points_initialization(X[end_indices], trajectory_indices))
    return X_traj


def get_Euclidean_noisy_line(start_point: torch.Tensor, end_point: torch.Tensor, n_points: int, stddev: float) -> torch.Tensor:
    """
    creates a trajectory between the start_point and end_point consisting of N equally spaced points.
    The trajectory is based on a geodesic where a noise vector is added to the intermediate points.

    Parameters
    -
    start_point: [D]  manifold point
    end_point:   [D]  manifold point
    n_points:    length of the trajectory to create
    stddev:      standard deviation used for the noise vector

    Returns
    -
    random_offset_trajectory: [n_points, D]     
    """
    D = start_point.shape[0]
    t = torch.linspace(0, 1, n_points)  # [n_points]
    X_init = torch.zeros(n_points, D)  # [n_points, D]
    v = end_point - start_point  # [D]
    noise_vector = stddev * torch.randn(D)  # [D]
    random_orthogonal_vector_to_v = noise_vector - torch.inner(noise_vector, v) / torch.norm(v)**2 * v

    for i in range(n_points):
        random_offset = torch.sin(torch.pi*t[i]) * random_orthogonal_vector_to_v
        X_init[i] = start_point + t[i]*v + random_offset
    return X_init


def euclidean_random_groups_initialization(groups: list[int], latent_dim: int, start_end_indices: list[tuple[int, int]], scaling_factor=1.) -> torch.Tensor:
    """
    groups:                              list of number of trajectories in each group
    start_end_indices: [(start, end)]    list of indices that determine the start and end of the stacked trajectories.
    """
    n_groups, n_trajectories = len(groups), len(start_end_indices)
    circular_tangent_space_vectors = get_circular_vectors(n_groups, latent_dim, scaling_factor)  # [n_groups, D]
    group_centers = circular_tangent_space_vectors  # [n_groups, D]
    X_end_points = torch.zeros(n_trajectories, latent_dim)
    for i, (start, end) in enumerate(zip(accumulate([0, *groups]), accumulate(groups))):
        trajectory_offsets_tangents = get_circular_vectors(end-start, latent_dim, scaling_factor/10)
        group_center = group_centers[i].repeat(end-start, 1)  # [end-start, D]
        X_end_points[start:end] = trajectory_offsets_tangents + group_center
    return euclidean_end_points_initialization(X_end_points, start_end_indices)


def euclidean_end_points_initialization(X_end_points: torch.Tensor, trajectory_indices: list[tuple[int, int]]) -> torch.Tensor:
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
    X_init_tangent = torch.zeros(N, D)  # [N, D]
    for i, (start, end) in enumerate(trajectory_indices):
        X_init_tangent[start:end] = get_Euclidean_noisy_line(torch.zeros(D), X_end_points[i], end-start, stddev=0.2)
    return X_init_tangent  # [N, D]


def get_circular_vectors(N: int, latent_dim: int, distance_from_origin: float) -> torch.Tensor:
    """
    returns circular evenly spaced vectors.

    Returns
    -
    tangent_space_vectors: [N, D]  N tangent space vectors
    """
    U = torch.randn(N, latent_dim)  # [N, dim]

    angles = torch.linspace(0, 2*torch.pi, N+1)[0:N]
    U[:, 0] = torch.cos(angles)
    U[:, 1] = torch.sin(angles)

    U = U / torch.norm(U, dim=1, keepdim=True) * distance_from_origin
    return U  # [N, D]