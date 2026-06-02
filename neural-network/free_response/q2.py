import datetime
import numpy as np

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src import load_data, plt
from src import Model, FullyConnected, Regularizer
from src import SigmoidActivation, ReluActivation
from src import BinaryCrossEntropyLoss

from free_response.visualize import plot_decision_regions


def main():
    """
    Load the spiral dataset and classify it with a MLP.
    This will show a plot and save it to your `free_reponse/` folder.
    With the initial hyperparameters below, this takes ~15s to run on Zach's laptop.
    """

    # ========= 
    # Try changing the layer structure and hyperparameters
    # You can use anything from `src/`
    # ========= 
    n_iters = 1000
    learning_rate = 0.01
    n_hidden_nodes = 32
    reg = Regularizer(alpha=0.01, penalty="l2")
    layers = [
        FullyConnected(2, n_hidden_nodes, regularizer=reg),
        SigmoidActivation(),
        FullyConnected(n_hidden_nodes, n_hidden_nodes, regularizer=reg),
        SigmoidActivation(),
        FullyConnected(n_hidden_nodes, 1, regularizer=reg),
        SigmoidActivation()
    ]

    # ========= 
    # Don't change the code below
    # ========= 
    X, y, _ = load_data("data/spiral.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    model = Model(layers, BinaryCrossEntropyLoss(), learning_rate)
    model.fit(X_train, y_train, n_iters)

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6),
                             sharex=True, sharey=True)
    train_acc = 100 * accuracy_score(model.predict(X_train) > 0.5, y_train)
    plot_decision_regions(
        X_train, y_train, model, title=f"Train accuracy {train_acc:.1f}%", axis=axes[0])

    test_acc = 100 * accuracy_score(model.predict(X_test) > 0.5, y_test)
    plot_decision_regions(
        X_test, y_test, model, title=f"Test accuracy {test_acc:.1f}%", axis=axes[1])
    fn = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S.png")
    print(f"Saving model with {train_acc:.1f}% train acc and "
          f"{test_acc:.1f}% test acc to free_response/q2_{fn}")
    plt.savefig(f"free_response/q2_{fn}")
    plt.show()


if __name__ == "__main__":
    main()
