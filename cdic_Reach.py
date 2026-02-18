import time
import utils
import numpy as np
from pyDOE import lhs
import scipy.linalg as slin
from scipy.linalg import expm, norm
from scipy.optimize import minimize
from scipy.optimize import approx_fprime
from notears_linear import notears_linear
from scipy.linalg import fractional_matrix_power
from scipy.optimize import differential_evolution


import lingam
import graphviz
import matplotlib
import seaborn as sns
import matplotlib.pyplot as plt
from IPython.display import Image
from lingam.utils import make_dot
from PIL import Image as PILImage


def objective_test(W, X, lambda1):
    loss = 0.5 / X.shape[0] * np.sum((X - X @ W) ** 2)
    regularization = lambda1 * np.sum(np.abs(W))
    return loss, regularization


def objective(W_flat, X, lambda1):
    d = X.shape[1]
    W = W_flat.reshape(d, d)
    loss = 0.5 / X.shape[0] * np.sum((X - X @ W) ** 2)
    regularization = lambda1 * np.sum(np.abs(W))
    return loss + regularization


def h_constraint(W, d):
    W = W.reshape(d, d)
    E = slin.expm(W * W)
    h = np.trace(E) - d
    return h


# def r_constraints(W, d):
#     W = W.reshape(d, d)
#     I = np.eye(d)
#     R = fractional_matrix_power(I + np.tanh(W) / d, d)
#     return abs(R)

def r_constraints(W, d, order=3):
    W = W.reshape(d, d)
    I = np.eye(d)
    A = np.tanh(W) / d
    R = I.copy()
    term = I.copy()
    for k in range(1, order + 1):
        term = term @ A
        R += term
    return abs(R)

def construct_constraints(causes, targets):
    constraints = []
    for cause, target in zip(causes, targets):
        constraints.append((cause, target, 'individual'))
    return constraints

def check_constraints(W, d, deltas, current_constraints, signs):
    R = r_constraints(W, d)
    updated_deltas = deltas.copy()
    all_constraints_satisfied = True

    for i, constraint in enumerate(current_constraints):
        cause, target, _ = constraint
        if R[cause, target] <= 0:
            all_constraints_satisfied = False
            updated_deltas[f'{cause},{target}'] += 0.01
            print(f"R[{cause}, {target}]: {R[cause, target]}")
            print(f"Constraint R[{cause}, {target}] > 0 is not satisfied.")
        else:
            print(f"R[{cause}, {target}]: {R[cause, target]}")
            print(f"Constraint R[{cause}, {target}] > 0 is successfully satisfied.")

    return all_constraints_satisfied, updated_deltas



def constraint_func_individual(W, d, cause, target, delta, signs):
    R = r_constraints(W, d)
    if isinstance(cause, int): cause = [cause]
    if isinstance(target, int): target = [target]
    if isinstance(signs, int): signs = [signs]

    value = []
    for c, t, s in zip(cause, target, signs):
        value.append(R[c, t] - delta)

    return value


def initialize_deltas(causes, targets):
    """
    Initialize deltas for the selected cause and target pairs.
    Each delta is initialized to 0 and stored in a dictionary.
    """
    deltas = {}
    for cause, target in zip(causes, targets):
        deltas[f'{cause},{target}'] = 0
    return deltas


def generate_constraints(current_constraints, d, deltas, h_tol, signs):
    constraint_list = []

    for c in current_constraints:
        cause, target, _ = c
        constraint_list.append({
            'type': 'ineq',
            'fun': lambda W, cause=cause, target=target, delta=deltas[f'{cause},{target}']: constraint_func_individual(
                W, d, cause, target, delta, signs)
        })
    constraint_list.append({'type': 'ineq', 'fun': lambda W: h_tol - h_constraint(W, d)})
    return constraint_list


def Notears_path(W_est_notears, W_est_unthreshold, W_true, X, lambda1, targets, causes, signs):

    h_tol = 1e-8
    d = X.shape[1]
    X = X - np.mean(X, axis=0, keepdims=True)
    deltas = initialize_deltas(causes, targets)
    bounds = [(None, None)] * (d * d)
    for i in range(d):
        bounds[i * d + i] = (0, 0)

    W0 = W_est_unthreshold
    all_constraints = construct_constraints(causes, targets)
    current_constraints = []

    for i, constraint in enumerate(all_constraints):
        current_constraints.append(constraint)
        print(f"Adding constraint {i + 1}/{len(all_constraints)}: {constraint}")

        while True:
            constraints = generate_constraints(current_constraints, d, deltas, h_tol, signs)
            time.sleep(5)
            result = minimize(
                objective,
                W0.flatten(),
                args=(X, lambda1),
                constraints=constraints,
                method='SLSQP',
                bounds=bounds,
                options={'disp': True, 'maxiter': 10000}
            )
            print("Hello!")

            if result.success:
                W_opt = result.x.reshape(d, d)

                W_opt_unthreshold = np.copy(W_opt)
                W_opt[np.abs(W_opt) < 0.3] = 0
                print(f"Is DAG?: {utils.is_dag(W_opt)}")
                if utils.is_dag(W_opt):
                    satisfied, deltas = check_constraints(W_opt, d, deltas, current_constraints, signs)
                    if satisfied:
                        W0 = W_opt_unthreshold
                        deltas = initialize_deltas(causes, targets)
                        break
                else:
                    h_tol *= 0.25
            else:
                h_tol *= 2

    W_est = W_opt
    satisfied, deltas = check_constraints(W_est, d, deltas, current_constraints, signs)
    print(f"Final deltas: {deltas}")
    return W_est, satisfied


   # plt.figure(figsize=(8, 6))
    # sns.heatmap(W_true, annot=True, cmap="viridis", cbar=True)
    # plt.title("True causal model")
    # plt.show()
    #
    # dot = make_dot(W_true.T)
    # dot.render('True causal model', format='png', cleanup=True)
    # print('True causal model')
    # display(Image(filename='True causal model.png'))
    #
    # dot = make_dot(W_est_notears.T)
    # dot.render('Causal model learnt without interventional constraints', format='png', cleanup=True)
    # print('Causal graph learnt without interventional constraints')
    # display(Image(filename='Notears_graph.png'))
    #
    # dot = make_dot(W_est.T)
    # dot.render('Causal model learnt with interventional constraints', format='png', cleanup=True)
    # print('Causal graph learnt with interventional constraints')
    # display(Image(filename='learnt_graph.png'))
    #
    # image1 = PILImage.open('True causal model.png')
    # image2 = PILImage.open('Causal graph learnt without interventional constraints.png')
    # image3 = PILImage.open('Causal graph learnt with interventional constraints.png')
    #
    # # Combine images horizontally
    # combined_width = image1.width + image2.width + image3.width
    # max_height = max(image1.height, image2.height, image3.height)
    #
    # combined_image = PILImage.new('RGB', (combined_width, max_height))
    #
    # # Paste images into the combined image
    # combined_image.paste(image1, (0, 0))
    # combined_image.paste(image2, (image1.width, 0))
    # combined_image.paste(image3, (image1.width + image2.width, 0))
    #
    # # Save and display the combined image
    # combined_image.save('Combined_causal_graphs.png')
    # display(combined_image)
    #
    # # Optionally show using matplotlib (if in an environment where display might not work)
    # plt.figure(figsize=(12, 8))
    # plt.imshow(combined_image)
    # plt.axis('off')
    # plt.show()

    # dot = make_dot(W_true.T)
    # dot.render('True_causal_model', format='png', cleanup=True)
    # print('True causal model')
    # display(Image(filename='True_causal_model.png'))
    #
    # dot = make_dot(W_est_notears.T)
    # dot.render('Notears_graph', format='png', cleanup=True)
    # print('Causal graph learnt without interventional constraints')
    # display(Image(filename='Notears_graph.png'))
    #
    # dot = make_dot(W_est.T)
    # dot.render('Learnt_graph', format='png', cleanup=True)
    # print('Causal graph learnt with interventional constraints')
    # display(Image(filename='Learnt_graph.png'))

    # Load the images
    # image1 = PILImage.open('True_causal_model.png')
    # image2 = PILImage.open('Notears_graph.png')
    # image3 = PILImage.open('Learnt_graph.png')

    # Get the dimensions of the images to calculate the correct size for the combined image
    # widths, heights = zip(*(img.size for img in [image1, image2, image3]))

    # Total width is the sum of individual widths, and max height is the height of the tallest image
    # combined_width = sum(widths)
    # max_height = max(heights)

    # Create a new blank image with the calculated dimensions
    # combined_image = PILImage.new('RGB', (combined_width, max_height), (255, 255, 255))

    # Paste the individual images into the combined image
    # x_offset = 0
    # for img in [image1, image2, image3]:
    #     combined_image.paste(img, (x_offset, 0))
    #     x_offset += img.width

    # Save and display the combined image
    # combined_image.save('Combined_causal_graphs.png')
    # display(combined_image)

    # Optionally show using matplotlib (if in an environment where display might not work)
    # plt.figure(figsize=(12, 8))
    # plt.imshow(combined_image)
    # plt.axis('off')
    # plt.show()