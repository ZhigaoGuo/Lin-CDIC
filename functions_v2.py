import time
import random
import lingam
import graphviz
import matplotlib
import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt
import matplotlib.pyplot as plt
from IPython.display import Image
from lingam.utils import make_dot
from scipy.special import expit as sigmoid


def sign_consistency(W_est, W_true):
    """Calculate the proportion of matrix elements with consistent sign (both positive or both negative)"""
    sign_est = np.sign(W_est)
    sign_true = np.sign(W_true)
    consistent_elements = np.sum(sign_est == sign_true)
    total_elements = np.size(W_true)
    return consistent_elements



def visualize_matrix(W, title="Weight Matrix"):
    """ Helper function to visualize a matrix """
    plt.figure(figsize=(6, 5))
    plt.title(title)
    plt.imshow(W, cmap='viridis', interpolation='nearest')
    plt.colorbar()
    plt.show()


def causal_effect(W):
    """ Compute the total causal effect based on Leontief inverse. """
    I = np.eye(W.shape[0])
    try:
        # More robust handling with regularization
        leontief_inverse = np.linalg.inv(I - W)
        # leontief_inverse = np.linalg.inv(I - W)
    except LinAlgError:
        raise ValueError("The weight matrix is not invertible.")
    return leontief_inverse - I

    total_effect_matrix = leontief_inverse - I

    return total_effect_matrix


def select_causal_pairs(W, m):
    """
    Select m pairs of variables, where each pair consists of a cause variable and a target variable.
    The cause variable has a positive causal effect on the target variable.
    """
    I = np.eye(W.shape[0])
    leontief_inverse = np.linalg.inv(I - W)
    total_effect_matrix = leontief_inverse - I

    all_nodes = list(range(W.shape[0]))
    pairs = []

    # Flatten the matrix to get all (cause, target) pairs with positive effects
    positive_effect_pairs = [(i, j) for i in range(W.shape[0]) for j in range(W.shape[0])
                             if total_effect_matrix[i, j] > 0.1 and i != j]

    if len(positive_effect_pairs) < m:
        raise ValueError("Not enough pairs with positive causal effects were found.")

    # Shuffle and select m pairs randomly
    random.shuffle(positive_effect_pairs)
    selected_pairs = positive_effect_pairs[:m]

    causes = [pair[0] for pair in selected_pairs]
    targets = [pair[1] for pair in selected_pairs]

    return causes, targets



def generate_constraints(W, m):

    num_nodes = W.shape[0]
    all_nodes = list(range(num_nodes))
    selected_pairs = set()
    selected_nodes = []
    ancestors = []
    signs = []
    # Compute total effect matrix
    I = np.eye(num_nodes)
    leontief_inverse = np.linalg.inv(I - W)
    total_effect_matrix = leontief_inverse - I

    # Find all valid (node, ancestor) pairs
    eligible_pairs = [
        (node, ancestor)
        for node in all_nodes
        for ancestor in all_nodes
        if node != ancestor and total_effect_matrix[ancestor, node] > 0.3
    ]

    if len(eligible_pairs) < m:
        raise ValueError(f"Not enough eligible (node, ancestor) pairs with effect > 0.3. Only {len(eligible_pairs)} available.")

    random.shuffle(eligible_pairs)

    for node, ancestor in eligible_pairs:
        if len(selected_nodes) >= m:
            break
        if (node, ancestor) not in selected_pairs:
            effect = total_effect_matrix[ancestor, node]
            selected_pairs.add((node, ancestor))
            selected_nodes.append(node)
            ancestors.append(ancestor)
            signs.append(1 if effect > 0 else 0)

    print("Selected (node, ancestor) pairs with causal effect > 0.3:")
    for node, ancestor, sign in zip(selected_nodes, ancestors, signs):
        effect = total_effect_matrix[ancestor, node]
        sign_str = "positive" if sign == 1 else "negative"
        print(f"  Ancestor {ancestor} -> Node {node} |  Effect: {effect:.4f} ({sign_str})")

    return selected_nodes, ancestors, signs



def random_ancestors(W, m):
    """
    Identify nodes with ancestors having the strongest positive effects, aiming for a collection of 2*m ancestors.
    Ancestors for each node are selected in pairs and are ensured not to repeat for the same node or be the same as the node itself.
    """
    # print(f"True weight matrix is: {W}")
    I = np.eye(W.shape[0])
    leontief_inverse = np.linalg.inv(I - W)
    total_effect_matrix = leontief_inverse - I
    # print("Total effect matrix:", total_effect_matrix)

    all_nodes = list(range(W.shape[0]))
    selected_nodes = []
    ancestors = []
    node_ancestors = {} # Dictionary to keep track of ancestors already assigned to each node

    while len(selected_nodes) < m and all_nodes:
        random.shuffle(all_nodes) # Shuffle nodes for random selection
        found = False
        for node in all_nodes:
            # Exclude the node itself from being its own ancestor
            positive_effect_indices = np.where((total_effect_matrix[:, node] > 0.1) & (np.arange(W.shape[0]) != node))[0]
            if positive_effect_indices.size >= 2:
                # Exclude any ancestors already assigned to this node
                current_assigned = node_ancestors.get(node, [])
                filtered_indices = [idx for idx in positive_effect_indices if idx not in current_assigned]

                if len(filtered_indices) >= 2:
                    # Sort indices by the magnitude of their effects, descending
                    sorted_indices = sorted(filtered_indices, key=lambda x: total_effect_matrix[x, node], reverse=True)

                    # Select the top two ancestors with the strongest positive effects
                    selected_ancestors = sorted_indices[:2]
                    ancestors.extend(selected_ancestors)
                    selected_nodes.append(node)

                    # Update node_ancestors dictionary to avoid reusing these ancestors for the same node
                    if node in node_ancestors:
                        node_ancestors[node].extend(selected_ancestors)
                    else:
                        node_ancestors[node] = selected_ancestors

                    found = True
                    break
        if not found:
            break

    if len(selected_nodes) < m:
        raise ValueError("Not enough nodes with two strong positive-effect ancestors were found.")

    return selected_nodes, ancestors



def compute_loss(X, W, loss_type):
    """Evaluate the value and gradient of the loss."""
    M = X @ W
    if loss_type == 'l2':
        R = X - M
        loss = 0.5 / X.shape[0] * (R ** 2).sum()
        G_loss = -1.0 / X.shape[0] * X.T @ R
    elif loss_type == 'logistic':
        loss = 1.0 / X.shape[0] * (np.logaddexp(0, M) - X * M).sum()
        G_loss = 1.0 / X.shape[0] * X.T @ (sigmoid(M) - X)
    elif loss_type == 'poisson':
        S = np.exp(M)
        loss = 1.0 / X.shape[0] * (S - X * M).sum()
        G_loss = 1.0 / X.shape[0] * X.T @ (S - X)
    else:
        raise ValueError('Unknown loss type')
    return loss, G_loss



def compute_acyclicity_constraint(W):
    """ Evaluate the value and gradient of the acyclicity constraint. """
    E = slin.expm(W * W)  # Robust handling for larger matrices
    d = W.shape[0]
    h = np.trace(E) - d
    G_h = E.T * W * 2
    return h, G_h


def compute_causal_effect(W, cause1, cause2, target, epsilon=1e-6):
    """ Compute the causal effect and gradients for the specified causes. """
    I = np.eye(W.shape[0])
    try:
        leontief_inverse = np.linalg.inv(I - W + epsilon * np.eye(W.shape[0]))
        # leontief_inverse = np.linalg.inv(I - W)
    except LinAlgError:
        raise ValueError("The weight matrix is not invertible.")
    total_effect_matrix = leontief_inverse - I
    ACE_1 = total_effect_matrix[cause1, target]
    ACE_2 = total_effect_matrix[cause2, target]
    G_1 = np.zeros(W.shape)
    G_2 = np.zeros(W.shape)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            if i != j:
                delta_W = np.zeros(W.shape)
                delta_W[i, j] = epsilon
                try:
                    perturbed_leontief_inverse = np.linalg.inv(I - (W - delta_W) + epsilon * np.eye(W.shape[0]))
                    perturbed_total_effect_matrix = perturbed_leontief_inverse - I
                    G_1[i, j] = perturbed_total_effect_matrix[cause1, target] - ACE_1
                    G_2[i, j] = perturbed_total_effect_matrix[cause2, target] - ACE_2
                except LinAlgError:
                    continue
    return ACE_1, ACE_2, G_1, G_2



def adj(w, d):
    """Convert doubled variables back to original variables."""
    return (w[:d * d] - w[d * d:]).reshape([d, d])


def compute_function_1(w, X, d, lambda1, rho, alpha, loss_type):
    """ Evaluate the value and gradient of augmented Lagrangian. """
    W = adj(w, d)
    loss, G_loss = compute_loss(X, W, loss_type)
    h, G_h = compute_acyclicity_constraint(W)
    obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
    G_smooth = G_loss + (rho * h + alpha) * G_h
    g_obj = np.concatenate([G_smooth + lambda1, -G_smooth + lambda1], axis=None)
    return obj, g_obj



def compute_func(w, X, d, cause1, cause2, target, lambda1, rho, rho_1, alpha, loss_type):
    """ Evaluate the value and gradient of augmented Lagrangian. """
    W = adj(w, d)
    loss, G_loss = compute_loss(X, W, loss_type)
    h, G_h = compute_acyclicity_constraint(W)
    ACE_1, ACE_2, G_1, G_2 = compute_causal_effect(W, cause1, cause2, target)
    P = max(0, -ACE_1)**2 + max(0, -ACE_2)**2 + max(0, -(ACE_1 - ACE_2))**2
    # print("P is:", P)
    obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum() + rho_1 * P
    grad_P = np.zeros(W.shape)
    if ACE_1 < 0:
        grad_P += 2 * np.abs(ACE_1) * G_1
    if ACE_2 < 0:
        grad_P += 2 * np.abs(ACE_2) * G_2
    if ACE_1 < ACE_2:
        grad_P += 2 * (ACE_2 - ACE_1) * (G_1 - G_2)

    G_smooth = G_loss + (rho * h + alpha) * G_h + rho_1 * grad_P
    g_obj = np.concatenate([G_smooth + lambda1, -G_smooth + lambda1], axis=None)
    return obj, g_obj


