from pathlib import Path

import os
import numpy as np
import torch
from argparse import ArgumentParser

import gpytorch.priors.torch_priors as torch_priors
from gpytorch.kernels import ScaleKernel, RBFKernel

from geoopt.optim.radam import RiemannianAdam

from HyperbolicEmbeddings.taxonomy_utils.data_loaders import load_taxonomy_trajectory_data
from HyperbolicEmbeddings.hyperbolic_gplvm.hyperbolic_gplvm_initializations import hyperbolic_stress_loss_trajectories_initialization
from HyperbolicEmbeddings.hyperbolic_gplvm.hyperbolic_gplvm_models import MapExactHyperbolicGPLVM, \
    BackConstrainedHyperbolicExactGPLVM
from HyperbolicEmbeddings.priors.gphdm_prior import GPHDMPrior
from HyperbolicEmbeddings.gplvm.gplvm_exact_marginal_log_likelihood import GPLVMExactMarginalLogLikelihood
from HyperbolicEmbeddings.gplvm.gplvm_optimization import fit_gplvm_torch, fit_gplvm_torch_with_logger
from HyperbolicEmbeddings.kernels.kernels_graph import GraphMaternKernel
from HyperbolicEmbeddings.hyperbolic_manifold.lorentz_functions_torch import lorentz_to_poincare, \
    lorentz_distance_torch, lorentz_geodesic
from HyperbolicEmbeddings.losses.graph_based_loss import ZeroAddedLossTermExactMLL, HyperbolicStressLossTermExactMLL
from HyperbolicEmbeddings.plot_utils.plots_hyperbolic_gplvms import plot_hyperbolic_gplvm_2d, plot_hyperbolic_gplvm_3d
from HyperbolicEmbeddings.utils.logger import compose_loggers, ConsoleLogger, MemoryLogger

torch.set_default_dtype(torch.float64)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = Path(CURRENT_DIR).parent.parent.resolve()


def main(latent_dim, model_type, loss_type='Zero', loss_scale=0.0, plot_on=True, load_on=True,
         outputscale_prior=None, lengthscale_prior=None):

    # Setting manual seed for reproducibility
    seed = 73
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Select dataset
    dataset = "grasps"

    # Paths
    MODEL_PATH = ROOT_DIR / (dataset + '_saved_models_gpdm')
    MODEL_PATH.mkdir(exist_ok=True)

    # Load training data
    training_data, data_mean, adjacency_matrix, graph_distances, nodes_names, indices_in_graph, nodes_legend_for_plot, \
    color_function, max_manifold_distance, joint_names, trajectory_indices, origin_indices, non_nan_indices = load_taxonomy_trajectory_data(dataset="grasps")
    N, D_y = training_data.shape[0], training_data.shape[1]

    # Model name
    model_name = 'gphdm_' + model_type + '_dim' + str(latent_dim) + '_' + dataset + '_'
    model_name += loss_type
    if loss_type != 'Zero':
        model_name += str(loss_scale)

    # Initialization
    print('Initialization ...')
    # manually defined grasp groups only valid if all 19 grasps of the quantitative taxonomy are used, i.e., 3 flat grasps (green), 2 (white), 4 distal grasps (orange), ...
    # 2 is the number of grasps per category
    grasp_groups = [2 * n_grasps for n_grasps in [3, 2, 4, 4, 3, 3]]
    X_init = hyperbolic_stress_loss_trajectories_initialization(training_data, grasp_groups, latent_dim, graph_distances, trajectory_indices, origin_indices, non_nan_indices)

    # GPHDM prior
    prior_weighting_factor=2.0 * D_y / (latent_dim+1.0)
    gphdm_prior = GPHDMPrior(trajectory_indices=trajectory_indices, latent_dim=latent_dim, weighting_factor=prior_weighting_factor)
    
    # Model definition
    if model_type == 'MAP':
        # Kernel priors
        if outputscale_prior is not None:
            hyperbolic_kernel_outputscale_prior = torch_priors.GammaPrior(*outputscale_prior)
        else:
            hyperbolic_kernel_outputscale_prior = None
        if lengthscale_prior is not None:
            hyperbolic_kernel_lengthscale_prior = torch_priors.GammaPrior(*lengthscale_prior)
        else:
            hyperbolic_kernel_lengthscale_prior = None

        # GPHDM Model
        model = MapExactHyperbolicGPLVM(training_data, latent_dim, X_init=X_init, batch_params=False,
                                        latent_prior=gphdm_prior, kernel_type="FastHyperbolic",
                                        kernel_lengthscale_prior=hyperbolic_kernel_lengthscale_prior,
                                        kernel_outputscale_prior=hyperbolic_kernel_outputscale_prior)

    elif model_type == 'BC':
        return NotImplementedError

    # Add an extra loss term for the model (can be seen as an additional prior on the latent variable)
    if loss_type == 'Zero' or None:
        print("Loss_type = Zero")
        added_loss = ZeroAddedLossTermExactMLL()
    elif loss_type == 'Stress':
        print("Loss_type = Stress")
        added_loss = HyperbolicStressLossTermExactMLL(graph_distances, loss_scale, distance_indices=non_nan_indices)
    else:
        raise NotImplementedError

    model.add_loss_term(added_loss)

    # Declaring the objective to be optimised along with optimiser, set loggers
    maxiter = 1000
    lr = 0.05
    model_path = MODEL_PATH / model_name
    model_path.mkdir(exist_ok=True)

    logger = compose_loggers(ConsoleLogger(n_logs=maxiter), MemoryLogger(model_path))
    mll = GPLVMExactMarginalLogLikelihood(model.likelihood, model)
    mll.train()

    # If the model exists, load it
    if load_on and os.path.isfile(MODEL_PATH / model_name / "model_best_state_dict.pth"):
        print('Model loading ...')
        mll.load_state_dict(torch.load(MODEL_PATH / model_name / "model_best_state_dict.pth")) 
        print("Loaded saved model.")
    # Otherwise train the model in a single batch with automatic convergence checks 
    else:
            fit_gplvm_torch_with_logger(mll, optimizer_cls=RiemannianAdam, logger=logger, options={"maxiter": maxiter, "lr": lr}, stop_crit_options={"maxiter": maxiter})

            logger.print_full_iteration('Best Iteration', logger.best_step, logger.best_loss, logger.best_parameters)
            mll.load_state_dict(logger.best_state_dict)
            print("Best iteration was achieved at step " + str(logger.best_step) + " with the best loss at " + str(logger.best_loss))
    
    if load_on:
        print('Model loading ...')
        # Load parameters from file
        mll.load_state_dict(torch.load(MODEL_PATH / model_name))
    else:
        # Train the model in a single batch
        print('Optimization ...')
        fit_gplvm_torch(mll, optimizer_cls=RiemannianAdam, model_path=MODEL_PATH / model_name,
                        options={"maxiter": 1000, "lr": 0.05})

    mll.eval()

    # Test evaluation
    model.eval()

        # Plot results
    if plot_on:
        # From Lorentz to Poincaré
        x_latent = model.X()
        x_poincare = lorentz_to_poincare(x_latent).detach().numpy()

        # Get colors
        x_colors = []
        for n in range(N):
            x_colors.append(color_function(nodes_names[n]))

        # If the latent space is H2, we plot the embedding in the Poincaré disk
        if latent_dim == 2:
            # Plot hyperbolic latent space
            plot_hyperbolic_gplvm_2d(x_poincare, x_colors, show=True, s=80)

        # If the latent space is H3, we plot the embedding in the Poincaré ball
        elif latent_dim == 3:
            # Plot hyperbolic latent space
            plot_hyperbolic_gplvm_3d(x_poincare, x_colors, show=True)




if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--latent_dim", dest="latent_dim", type=int, default=2,
                        help="Set the latent dim (H2 -> 2, H3 -> 3).")
    parser.add_argument("--model_type", dest="model_type", default="MAP",
                        help="Set the model type. Options: MAP, BC.")
    parser.add_argument("--loss_type", dest="loss_type", default="Stress",
                        help="Set the loss type. Options: Zero, Stress.")
    parser.add_argument("--loss_scale", dest="loss_scale", type=float, default=2000.0,
                        help="Set the loss scale.")
    parser.add_argument("--load_on", dest="load_on", type=bool, default=False,
                        help="If True, load existing model.")
    parser.add_argument("--plot_on", dest="plot_on", type=bool, default=True,
                        help="If True, generate plots.")

    args = parser.parse_args()

    latent_dim = args.latent_dim
    model_type = args.model_type
    loss_type = args.loss_type
    loss_scale = args.loss_scale
    load_on = args.load_on
    plot_on = args.plot_on

    main(latent_dim, model_type, loss_type, loss_scale, plot_on, load_on)
