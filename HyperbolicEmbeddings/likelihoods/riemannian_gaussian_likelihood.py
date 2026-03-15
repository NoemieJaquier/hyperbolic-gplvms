import torch
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.distributions import MultivariateNormal
from HyperbolicEmbeddings.hyperbolic_distributions.hyperbolic_wrapped_normal import LorentzWrappedNormal, LorentzWrappedNormal_GPHDM


class RiemannianGaussianLikelihood(GaussianLikelihood):
    """
    This class is not really thought through. It is just a quick fix to get the code running for the Lorentz manifold
    and only contains exactly the things that are needed in the current code. 
    """

    def __init__(self, batch_shape: torch.Size) -> None:
        super(RiemannianGaussianLikelihood, self).__init__(batch_shape=batch_shape)
        self.batch_shape = batch_shape

    def marginal(self, function_dist: MultivariateNormal) -> MultivariateNormal:
        """
        Parameters:
        -
        function_dist: mean: torch.Shape(*), cov: torch.Shape(*)
        *Supported shapes
        mean, cov
        [latent_dim,N], [N,N]
        [latent_dim,N], [latent_dim,N,N]
        """
        mean = function_dist.mean
        if isinstance(function_dist, LorentzWrappedNormal) or isinstance(function_dist, LorentzWrappedNormal_GPHDM):
            mean = function_dist.lorentz_mean
        covar = function_dist.lazy_covariance_matrix
        base_shape = self.batch_shape
        base_shape = self.batch_shape + (mean.shape[0] if len(mean.shape) == 1 else mean.shape[1],)
        noise_covar = self._shaped_noise_covar(base_shape)
        full_covar = covar + noise_covar
        return function_dist.__class__(mean, full_covar)
