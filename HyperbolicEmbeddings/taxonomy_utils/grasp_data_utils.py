from __future__ import division

from pathlib import Path

import numpy as np
import pandas
import torch
from typing import Optional, Union, Literal
from xml.etree import ElementTree
import os
from operator import itemgetter
from dataclasses import dataclass
from itertools import accumulate

from HyperbolicEmbeddings.graph_utils.graph_functions import get_indices_nodes_graph, nodes_distance_mapping, adjacency_from_edges, load_edge_list

# Hand grasp types as defined in [1]
# [1] F. Stival, et al. "A quantitative taxonomy of human hand grasps". 2019
HAND_GRASPS_NAMES = ["Lateral", "ExtensionType", "Quadpod", "ParallelExtension", "IndexFingerExtension", "Stick",
                     "WritingTripod", "PrismaticFourFingers", "PowerDisk", "LargeDiameter", "MediumWrap",
                     "SmallDiameter", "FixedHook", "Tripod", "PowerSphere", "PrecisionSphere", "ThreeFingersSphere",
                     "PrismaticPinch", "TipPinch", "Ring"]

ordered_hand_grasps_names = ["Lateral", "LateralAdded",
                             "ExtensionType", "ExtensionTypeAdded",
                             "Quadpod", "QuadpodAdded",
                             "ParallelExtension", "ParallelExtensionAdded",
                             "IndexFingerExtension", "IndexFingerExtensionAdded",
                             "Stick", "StickAdded",
                             "WritingTripod", "WritingTripodAdded",
                             "PrismaticFourFingers", "PrismaticFourFingersAdded",
                             "PowerDisk", "PowerDiskAdded",
                             "LargeDiameter", "LargeDiameterAdded",
                             "MediumWrap", "MediumWrapAdded",
                             "SmallDiameter", "SmallDiameterAdded",
                             "FixedHook", "FixedHookAdded",
                             "Tripod", "TripodAdded",
                             "PowerSphere", "PowerSphereAdded",
                             "PrecisionSphere", "PrecisionSphereAdded",
                             "ThreeFingersSphere", "ThreeFingersSphereAdded",
                             "PrismaticPinch", "PrismaticPinchAdded",
                             "TipPinch", "TipPinchAdded",
                             "Ring", "RingAdded"]
# Prismatic Pinch == Palmar Pinch
# ThreeFingersSphere missing in the data

ALL_JOINT_GROUPS = {
    'wrist': ['RWx_joint', 'RWy_joint'],
    'thumb': ['RightFingerJoint11z_joint', 'RightFingerJoint11y_joint', 'RightFingerJoint12y_joint', 'RightFingerJoint13y_joint'],
    'index': ['RightFingerJoint21x_joint', 'RightFingerJoint21y_joint', 'RightFingerJoint22y_joint', 'RightFingerJoint23y_joint'],
    'middle': ['RightFingerJoint31x_joint', 'RightFingerJoint31y_joint', 'RightFingerJoint32y_joint', 'RightFingerJoint33y_joint'],
    'ring': ['RightFingerJoint40y_joint', 'RightFingerJoint41x_joint', 'RightFingerJoint41y_joint', 'RightFingerJoint42y_joint', 'RightFingerJoint43y_joint'],
    'pinky': ['RightFingerJoint50y_joint', 'RightFingerJoint51x_joint', 'RightFingerJoint51y_joint', 'RightFingerJoint52y_joint', 'RightFingerJoint53y_joint']
}


def load_grasps_data(data_folder_path):
    # Load data
    data_folder_path = data_folder_path / "hand_grasps"
    dataset_path = data_folder_path / "grasp_dataset.npz"
    data = np.load(dataset_path)
    hand_joint_data = data['joint_data']
    grasp_names = data['grasp_names']
    joint_names = data['joint_names']
    grasp_names = list(grasp_names)

    # Mapping grasps labels to short labels associated to the tree leaves (for each grasp datapoint)
    hand_grasp_labels = hand_grasp_name_to_grasp_labels(grasp_names)

    # Adjacency matrix
    adjacency_file_path = data_folder_path / 'hand_grasps_closure.csv'
    adjacency_matrix, grasps_indices_in_tree = get_indices_nodes_graph(adjacency_file_path, hand_grasp_labels)

    # Distances
    # graph_file_path = data_folder_path / 'hand_grasps_taxonomy.csv'
    grasps_graph_distances = nodes_distance_mapping(adjacency_file_path, hand_grasp_labels)

    # Legend
    grasps_legend_for_plot = hand_grasp_name_to_grasp_labels(grasp_names)

    # Set training data
    training_data = torch.from_numpy(hand_joint_data)
    grasps_indices_in_tree = torch.from_numpy(grasps_indices_in_tree)

    return training_data, adjacency_matrix, grasps_graph_distances, grasp_names, grasps_indices_in_tree, \
           grasps_legend_for_plot, simple_color_function_grasp, joint_names


def load_grasps_trajectory_data(data_folder_path):
    # Load data
    data_folder_path = data_folder_path / "hand_grasps"
    dataset_path = data_folder_path / "grasp_trajectories_dataset.npz"
    data = np.load(dataset_path, allow_pickle=True)
    trajectory_indices = data['trajectory_indices']
    training_data = torch.from_numpy(data['training_data'])
    ind_grasps_names = data['ind_grasps_names']
    root_classes = data['root_classes']

    # Adjacency matrix
    adjacency_file_path = data_folder_path / 'hand_grasps_closure.csv'
    edges, node_labels, edge_weights = load_edge_list(adjacency_file_path, symmetrize=True)
    adjacency_matrix = adjacency_from_edges(edges, len(node_labels), edge_weights, symmetrize=True)
    
    # Train classes and relevant indices
    hand_grasp_labels = hand_grasp_name_to_grasp_labels(ind_grasps_names)
    _, grasps_indices_in_tree = get_indices_nodes_graph(adjacency_file_path, hand_grasp_labels)
    grasp_classes = map_grasp_names_to_grasp_classes(ind_grasps_names, node_labels)
    train_classes = assign_classes(grasp_classes, trajectory_indices, ('last-k', 1))
    train_classes = assign_classes(root_classes, trajectory_indices, ('first-k', 1), train_classes)
    origin_indices = [i for i in range(len(train_classes)) if train_classes[i] == node_labels.index('pCSG')]
    non_nan_indices = torch.nonzero(~torch.isnan(train_classes)).squeeze()

    # Compute graph distances for start and end trajectory points
    train_labels = []
    for n in range(training_data.shape[0]):
        if ~torch.isnan(train_classes[n]):
            train_labels.append(node_labels[int(train_classes[n])])
    grasps_graph_distances = nodes_distance_mapping(adjacency_file_path, train_labels)

    # Get grasps name, same name along the entire trajectory
    grasp_names = []
    for grasp, indx in zip(ind_grasps_names, trajectory_indices):
        grasp_names += [grasp] * (indx[1] - indx[0])
    
    # Legend
    grasps_legend_for_plot = hand_grasp_name_to_grasp_labels(grasp_names)

    return training_data, adjacency_matrix, grasps_graph_distances, grasp_names, grasps_indices_in_tree, \
           grasps_legend_for_plot, simple_color_function_grasp, _, trajectory_indices, origin_indices, non_nan_indices


def hand_grasp_name_to_grasp_labels(hand_grasp_names):
    """
    This function maps the hand grasps names presented in [1] to names of nodes of the grasping taxonomy.
    """
    grasp_labels = [''] * len(hand_grasp_names)

    # For loop to map pose labels to support pose nodes
    for grasp_id, grasp_name in enumerate(hand_grasp_names):
        if grasp_name == 'Lateral':
            grasp_labels[grasp_id] = 'La'
        elif grasp_name == 'ExtensionType':
            grasp_labels[grasp_id] = 'ET'
        elif grasp_name == 'Quadpod':
            grasp_labels[grasp_id] = 'Qu'
        elif grasp_name == 'ParallelExtension':
            grasp_labels[grasp_id] = 'PE'
        elif grasp_name == 'IndexFingerExtension':
            grasp_labels[grasp_id] = 'IE'
        elif grasp_name == 'Stick':
            grasp_labels[grasp_id] = 'St'
        elif grasp_name == 'WritingTripod':
            grasp_labels[grasp_id] = 'WT'
        elif grasp_name == 'PrismaticFourFingers':
            grasp_labels[grasp_id] = 'PF'
        elif grasp_name == 'PowerDisk':
            grasp_labels[grasp_id] = 'PD'
        elif grasp_name == 'LargeDiameter':
            grasp_labels[grasp_id] = 'LD'
        elif grasp_name == 'MediumWrap':
            grasp_labels[grasp_id] = 'MW'
        elif grasp_name == 'SmallDiameter':
            grasp_labels[grasp_id] = 'SD'
        elif grasp_name == 'FixedHook':
            grasp_labels[grasp_id] = 'FH'
        elif grasp_name == 'Tripod':
            grasp_labels[grasp_id] = 'Tr'
        elif grasp_name == 'PowerSphere':
            grasp_labels[grasp_id] = 'PS'
        elif grasp_name == 'PrecisionSphere':
            grasp_labels[grasp_id] = 'RS'
        elif grasp_name == 'ThreeFingersSphere':
            grasp_labels[grasp_id] = 'TS'
        elif grasp_name == 'PrismaticPinch':  # = Palmar pinch
            grasp_labels[grasp_id] = 'PP'
        elif grasp_name == 'TipPinch':
            grasp_labels[grasp_id] = 'TP'
        elif grasp_name == 'Ring':
            grasp_labels[grasp_id] = 'Ri'

    return grasp_labels


def simple_color_function_grasp(grasp_name):
    if grasp_name == 'Lateral':
        color = "darkgreen"  # (0.0, 0.39215686274509803, 0.0)
    elif grasp_name == 'ExtensionType':
        color = (0.0, 0.1, 0.0)  # "darkgreen"
    elif grasp_name == 'Quadpod':
        color = (0.0, 0.7, 0.0)  # "darkgreen"
    elif grasp_name == 'ParallelExtension':
        color = "aquamarine"
    elif grasp_name == 'IndexFingerExtension':
        color = "gray"
    elif grasp_name == 'Stick':
        color = (0.8, 0.5, 0.0)  # "darkorange"
    elif grasp_name == 'WritingTripod':
        color = (1.0, 0.4, 0.0)  # "darkorange"  # (1.0, 0.5490196078431373, 0.0)
    elif grasp_name == 'PrismaticFourFingers':
        color = (1.0, 0.7, 0.0)  # "orange"  # (1.0, 0.6470588235294118, 0.0)
    elif grasp_name == 'PowerDisk':
        color = (0.6, 0.3, 0.0)  # "darkorange"
    elif grasp_name == 'LargeDiameter':
        color = "royalblue"
    elif grasp_name == 'MediumWrap':
        color = (0.5, 0.7, 1.0)  # "royalblue"
    elif grasp_name == 'SmallDiameter':
        color = "mediumblue"
    elif grasp_name == 'FixedHook':
        color = (0.0, 0.0, 0.3)
    elif grasp_name == 'Tripod':
        color = (0.8, 0.8, 0.0)  # "gold"
    elif grasp_name == 'PowerSphere':
        color = "gold"  # (1.0, 0.8431372549019608, 0.0)
    elif grasp_name == 'PrecisionSphere':
        color = (1.0, 0.9, 0.7)  # "gold"
    elif grasp_name == 'ThreeFingersSphere':
        color = (0.65, 0.0, 0.1)  # "crimson"
    elif grasp_name == 'PrismaticPinch':  # = Palmar pinch
        color = (1.0, 0.6, 0.6)  # "crimson"
    elif grasp_name == 'TipPinch':
        color = "crimson"
    elif grasp_name == 'Ring':
        color = (0.6, 0.0, 0.)  # "crimson"

    return color


def map_grasp_names_to_grasp_classes(grasp_names: list[str], node_labels: list[str]) -> torch.Tensor:
    """
    Example for grasp_names = ["PrecisionSphere"] and node_labels = ["La", "ET", "RS"]
    grasp name  "PrecisionSphere"
    grasp label "RS"
    grasp class 2 (index of "RS" in node_labels)
    """
    grasp_labels = hand_grasp_name_to_grasp_labels(grasp_names)
    grasp_classes = list(map(lambda grasp_label: node_labels.index(grasp_label), grasp_labels))
    return torch.Tensor(grasp_classes)


def assign_classes(grasp_classes: torch.Tensor,
                   trajectory_indices: list[tuple[int, int]],
                   assignment_strategy: Union[
                       Literal['all'],
                       tuple[Literal['last-k'], int],
                       tuple[Literal['first-k'], int]] = 'all',
                   train_classes: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    assigns the i-th grasp class to the datapoints of the i-th trajectory and None to the rest according to the assignment strategy
    If train_classes is given as a parameter it is used as a starting point.

    Parameters
    trajectory_indices: (start, end) len=P  list of start and end indices of the trajectories
    grasp_classes:      torch.shape([P])    one taxonomy node index for each trajectory
    assignment_strategy
                        'all'               assigns the grasp to all datapoints of the trajectory
                        ('last-k', k)       assigns the grasp to the last k datapoints of the trajectory
                        ('first-k', k)      assigns the grasp to the first k datapoints of the trajectory

    train_classes: torch.shape([N])         train_classes to update

    Return
    train_classes torch.shape([N])          contains the grasp class or None for each datapoint
    """
    N = trajectory_indices[-1][1]
    if train_classes is None:
        train_classes = torch.full([N], torch.nan)

    for (start, end), grasp_class in zip(trajectory_indices, grasp_classes):
        if assignment_strategy == 'all':
            train_classes[start:end] = grasp_class

        k = assignment_strategy[1]
        if assignment_strategy[0] == 'first-k':
            train_classes[start:start+k] = grasp_class
        elif assignment_strategy[0] == 'last-k':
            train_classes[end-k:end] = grasp_class
    return train_classes



