import torch
import gpytorch
from gpytorch.kernels import ScaleKernel, RBFKernel
from torch.nn import Module as TModule
from gpytorch.distributions import MultivariateNormal
from HyperbolicEmbeddings.hyperbolic_distributions.hyperbolic_wrapped_normal import LorentzWrappedNormal_GPHDM
from gpytorch.likelihoods import GaussianLikelihood

from HyperbolicEmbeddings.priors.gpdm_prior import GPDMPrior
from HyperbolicEmbeddings.kernels.kernels_hyperbolic import HyperbolicRiemannianGaussianKernel, LorentzGaussianKernel
from HyperbolicEmbeddings.likelihoods.riemannian_gaussian_likelihood import RiemannianGaussianLikelihood

import geometric_kernels.torch
from geometric_kernels.spaces import Hyperbolic
from geometric_kernels.kernels.feature_map import MaternFeatureMapKernel
from geometric_kernels.feature_maps.rejection_sampling import RejectionSamplingFeatureMapHyperbolic
from geometric_kernels.frontends.gpytorch import GPyTorchGeometricKernel


class GPHDMPrior(GPDMPrior):
    def __init__(self, trajectory_indices: list[tuple[int, int]], latent_dim: int, weighting_factor=1.0, shared_kernel=True, kernel_type="FastHyperbolic"):
        """
        Initialization.

        Parameters
        ----------
        :param data: observations  [n x dimension]
        :param latent_dim: dimension of the latent space

        Optional parameters
        -------------------
        :param kernel_lengthscale_prior: prior on the lengthscale parameter of the hyperbolic kernel
        :param kernel_outputscale_prior: prior on the scale parameter of the hyperbolic kernel
        :param batch_params: batch dimension, either dimension of the Euclidean observations space R^D or torch.Size()
        :kernel_type: 
            "FastHyperbolic": use LorentzGaussianKernel. This is our new implementation, which we use to compute pullback metric and to train our models faster.
            "SlowHyperbolic": use HyperbolicRiemannianGaussianKernel. This is our old implementation, with which we trained the model of our ICML paper.
            "GeometricKernel": only with latent_dim=2, use the rejection sampling kernel from geometric_kernels
        """
        batch_shape = torch.Size() if shared_kernel else torch.Size([latent_dim])

        if kernel_type == "FastHyperbolic":
            gphdm_kernel = ScaleKernel(LorentzGaussianKernel(dim=latent_dim, 
                                                             nb_points_integral=3000,
                                                             batch_shape=batch_shape))
            
        elif kernel_type == "SlowHyperbolic":
            gphdm_kernel = ScaleKernel(HyperbolicRiemannianGaussianKernel(latent_dim, nb_points_integral=3000, batch_shape=batch_shape))
        
        elif kernel_type == "GeometricKernel":
            if latent_dim==2:
                print('Using rejection sampling hyperbolic kernel')
                hyperboloid = Hyperbolic(dim=latent_dim)
                feature_map_rs = RejectionSamplingFeatureMapHyperbolic(hyperboloid, num_random_phases=3000, shifted_laplacian=False)
                kernel_rs = MaternFeatureMapKernel(hyperboloid, feature_map_rs, torch.Generator())  # torch.Generator('cuda' if cuda else None)
                base_kernel = GPyTorchGeometricKernel(kernel_rs)
                base_kernel.nu = torch.inf
                gphdm_kernel = ScaleKernel(base_kernel=base_kernel)
                # base_kernel.raw_nu_constraint = Positive()
            else:
                raise NotImplementedError

        else:
            raise NotImplementedError

        likelihood = RiemannianGaussianLikelihood(batch_shape)

        normal_distribution = LorentzWrappedNormal_GPHDM
        mean, covariance_matrix = torch.zeros(latent_dim+1), torch.eye(latent_dim)
        mean[0] = 1.
        first_point_distribution = normal_distribution(mean, covariance_matrix)

        super().__init__(gphdm_kernel, likelihood, normal_distribution, first_point_distribution, trajectory_indices, weighting_factor)