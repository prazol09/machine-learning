# Module6.py
import sys
from sklearn.neural_network import MLPClassifier


def perceptron(weights, inputs):
    """
    Computes the output of a perceptron given weights and inputs.
    """
    if len(weights) != len(inputs):
        raise ValueError("Weights and inputs must have the same length.")

    # Compute weighted sum
    weighted_sum = sum(w * x for w, x in zip(weights, inputs))

    # Step activation function
    return 1 if weighted_sum > 0 else 0


def train_perceptron(training_data, learning_rate=0.1, epochs=100):
    """
    Trains a perceptron using the perceptron learning rule.
    """
    if not training_data:
        raise ValueError("Training data cannot be empty.")

    num_inputs = len(training_data[0][0])
    weights = [0.0] * num_inputs

    for epoch in range(epochs):
        for inputs, expected in training_data:

            output = perceptron(weights, inputs)

            # Calculate error
            error = expected - output

            # Update weights using perceptron rule
            for i in range(num_inputs):
                weights[i] += learning_rate * error * inputs[i]

    return weights


#------------------------------------------------------------------------
# Training Data
#------------------------------------------------------------------------
function1_training_data = [
        ([1, 0, 1], 0),
        ([0, 1, 1], 0),
        ([0, 0, 1], 0),
        ([1, 1, 1], 1)
    ]

function2_training_data = [
        ([1, 0, 1], 1),
        ([0, 1, 1], 1),
        ([0, 0, 1], 0),
        ([1, 1, 1], 1)
    ]

function3_training_data = [
        ([1, 0, 1], 1),
        ([0, 1, 1], 1),
        ([0, 0, 1], 0),
        ([1, 1, 1], 0)
    ]


#------------------------------------------------------------------------
# Create a MLP and train to solve function 3
#------------------------------------------------------------------------
def test_function3_on_mlp(p_verbose, p_solver, p_hidden_layer_nodes, p_activation):

    inputs = [data[0] for data in function3_training_data]
    outputs = [data[1] for data in function3_training_data]

    mlp = MLPClassifier(
        verbose=p_verbose,
        solver=p_solver,
        hidden_layer_sizes=(p_hidden_layer_nodes,),
        activation=p_activation,
        max_iter=10000
    )

    mlp.fit(inputs, outputs)

    if p_verbose:
        print("Number of layers:", mlp.n_layers_)
        print("Hidden layer size:", mlp.hidden_layer_sizes)

        print("Weights:", [coef.shape for coef in mlp.coefs_])
        print("Biases:", [bias.shape for bias in mlp.intercepts_])

    passed = True

    for inputs, expected in function3_training_data:
        output = mlp.predict([inputs])[0]

        if output != expected:
            passed = False

        if p_verbose:
            print(f"Input {inputs} -> {output} (Expected {expected})")

    return passed


#------------------------------------------------------------------------
# Manual perceptron testing from command line
#------------------------------------------------------------------------
weights = list(map(float, sys.argv[1:]))

if 0:
    for inputs, expected in function1_training_data:
        output = perceptron(weights, inputs)
        print(f"Function 1: Input {inputs} -> {output} (Expected {expected})")

if 0:
    for inputs, expected in function2_training_data:
        output = perceptron(weights, inputs)
        print(f"Function 2: Input {inputs} -> {output} (Expected {expected})")

if 0:
    for inputs, expected in function3_training_data:
        output = perceptron(weights, inputs)
        print(f"Function 3: Input {inputs} -> {output} (Expected {expected})")


#------------------------------------------------------------------------
# Test algorithm training
#------------------------------------------------------------------------
if 1:

    function1_weights = train_perceptron(function1_training_data)
    function2_weights = train_perceptron(function2_training_data)
    function3_weights = train_perceptron(function3_training_data)

    print("Trained Weights")
    print("Function1:", function1_weights)
    print("Function2:", function2_weights)
    print("Function3:", function3_weights)

    print("\nTesting trained perceptrons")

    for inputs, expected in function1_training_data:
        print("Function1:", inputs, perceptron(function1_weights, inputs))

    for inputs, expected in function2_training_data:
        print("Function2:", inputs, perceptron(function2_weights, inputs))

    for inputs, expected in function3_training_data:
        print("Function3:", inputs, perceptron(function3_weights, inputs))


#------------------------------------------------------------------------
# MLP Experiments for Function 3
#------------------------------------------------------------------------

solvers = ["lbfgs", "sgd", "adam"]
activations = ["relu", "identity", "logistic", "tanh"]

print("\nMLP Experiments for Function 3\n")

for solver in solvers:
    for activation in activations:

        success = test_function3_on_mlp(
            p_verbose=False,
            p_solver=solver,
            p_hidden_layer_nodes=2,
            p_activation=activation
        )

        print(f"Solver={solver}, Activation={activation}, Passed={success}")