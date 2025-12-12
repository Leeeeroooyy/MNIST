import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def load_mnist(n_samples=10000, random_state=42):
    print("Loading MNIST from OpenML...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(int)

    print("Original shape:", X.shape)

    if n_samples is not None and n_samples < X.shape[0]:
        rng = np.random.RandomState(random_state)
        indices = rng.choice(X.shape[0], n_samples, replace=False)
        X = X[indices]
        y = y[indices]
        print(f"Using random subset: {X.shape}")
    else:
        print("Using all data.")

    return X, y


def plot_embedding(X_2d, y, title):
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=y,
        s=10,
        alpha=0.6,
        cmap="tab10",
    )
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title(title)

    cbar = plt.colorbar(scatter)
    cbar.set_label("Digit class")
    cbar.set_ticks(range(10))
    cbar.set_ticklabels(range(10))

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def evaluate_knn(X_train, X_test, y_train, y_test, ks, title=""):
    if title:
        print(title)

    results = {}

    for k in ks:
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        knn.fit(X_train, y_train)

        train_acc = knn.score(X_train, y_train)
        test_acc = knn.score(X_test, y_test)

        results[k] = (train_acc, test_acc)
        print(
            f"k = {k:2d} | "
            f"train acc = {train_acc:.4f} | "
            f"test acc = {test_acc:.4f}"
        )

    best_k = max(results, key=lambda k: results[k][1])
    best_train, best_test = results[best_k]
    print(
        f"\nBest k = {best_k} | "
        f"train = {best_train:.4f} | "
        f"test = {best_test:.4f}"
    )

    return results, best_k


def main():
    X, y = load_mnist(n_samples=10000, random_state=42)
    print("\nStandardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("\nRunning PCA to 2 components...")
    pca = PCA(n_components=2)
    X_pca2 = pca.fit_transform(X_scaled)
    print("Shape after PCA:", X_pca2.shape)

    plot_embedding(X_pca2, y, "PCA of MNIST (2D)")

    print("\nRunning t-SNE to 2 components...")
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=42,
    )
    X_tsne2 = tsne.fit_transform(X_scaled)
    print("Shape after t-SNE:", X_tsne2.shape)

    plot_embedding(X_tsne2, y, "t-SNE of MNIST (2D)")
    indices = np.arange(X.shape[0])
    idx_train, idx_test = train_test_split(
        indices,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    y = np.asarray(y)
    X_train_orig = X_scaled[idx_train]
    X_test_orig = X_scaled[idx_test]
    X_train_pca2 = X_pca2[idx_train]
    X_test_pca2 = X_pca2[idx_test]
    X_train_tsne2 = X_tsne2[idx_train]
    X_test_tsne2 = X_tsne2[idx_test]

    y_train = y[idx_train]
    y_test = y[idx_test]
    ks = [1, 3, 5, 7, 9, 11, 13, 15]

    orig_results, orig_best_k = evaluate_knn(
        X_train_orig,
        X_test_orig,
        y_train,
        y_test,
        ks,
        title="k-NN on original (784D) standardized data",
    )

    pca_results, pca_best_k = evaluate_knn(
        X_train_pca2,
        X_test_pca2,
        y_train,
        y_test,
        ks,
        title="k-NN on PCA (2D)",
    )

    tsne_results, tsne_best_k = evaluate_knn(
        X_train_tsne2,
        X_test_tsne2,
        y_train,
        y_test,
        ks,
        title="k-NN on t-SNE (2D)",
    )
    print("Summary of best results:")
    print(
        f"Original data: best k = {orig_best_k}, "
        f"test acc = {orig_results[orig_best_k][1]:.4f}"
    )
    print(
        f"PCA 2D:       best k = {pca_best_k}, "
        f"test acc = {pca_results[pca_best_k][1]:.4f}"
    )
    print(
        f"t-SNE 2D:     best k = {tsne_best_k}, "
        f"test acc = {tsne_results[tsne_best_k][1]:.4f}"
    )


if __name__ == "__main__":
    main()
