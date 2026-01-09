# Author: Emrullah Erce Dutkan

import argparse
import math
from dataclasses import dataclass

import numpy as np


def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos_mask = z >= 0
    neg_mask = ~pos_mask
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
    exp_z = np.exp(z[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    return out


def nll_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, reg_lambda: float) -> float:
    z = X @ w
    # logaddexp provides stable log(1 + exp(z)) for all z
    loss = np.sum(np.logaddexp(0.0, z) - y * z)
    if reg_lambda > 0.0:
        loss += 0.5 * reg_lambda * np.dot(w, w)
    return float(loss)


def gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray, reg_lambda: float) -> np.ndarray:
    p = stable_sigmoid(X @ w)
    grad = X.T @ (p - y)
    if reg_lambda > 0.0:
        grad = grad + reg_lambda * w
    return grad


def hessian(w: np.ndarray, X: np.ndarray, y: np.ndarray, reg_lambda: float) -> np.ndarray:
    p = stable_sigmoid(X @ w)
    r = p * (1.0 - p)
    XR = X * r[:, None]
    H = X.T @ XR
    if reg_lambda > 0.0:
        H = H + reg_lambda * np.eye(X.shape[1])
    return H


@dataclass
class NewtonResult:
    w: np.ndarray
    loss: float
    iterations: int
    converged: bool


def newton_optimize(
    X: np.ndarray,
    y: np.ndarray,
    reg_lambda: float = 0.0,
    max_iter: int = 50,
    tol: float = 1e-6,
    step_tol: float = 1e-8,
    max_backtrack: int = 20,
) -> NewtonResult:
    w = np.zeros(X.shape[1], dtype=float)
    prev_loss = nll_loss(w, X, y, reg_lambda)

    for it in range(1, max_iter + 1):
        g = gradient(w, X, y, reg_lambda)
        grad_norm = np.linalg.norm(g, ord=2)
        if grad_norm < tol:
            return NewtonResult(w=w, loss=prev_loss, iterations=it - 1, converged=True)

        H = hessian(w, X, y, reg_lambda)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            jitter = 1e-6 * np.eye(H.shape[0])
            step = np.linalg.solve(H + jitter, g)

        step_norm = np.linalg.norm(step, ord=2)
        if step_norm < step_tol:
            return NewtonResult(w=w, loss=prev_loss, iterations=it - 1, converged=True)

        alpha = 1.0
        c = 1e-4
        descent = g @ step
        new_loss = math.inf
        for _ in range(max_backtrack):
            w_new = w - alpha * step
            new_loss = nll_loss(w_new, X, y, reg_lambda)
            if new_loss <= prev_loss - c * alpha * descent:
                w = w_new
                prev_loss = new_loss
                break
            alpha *= 0.5

        if new_loss == math.inf:
            return NewtonResult(w=w, loss=prev_loss, iterations=it - 1, converged=False)

    return NewtonResult(w=w, loss=prev_loss, iterations=max_iter, converged=False)


def predict_proba(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return stable_sigmoid(X @ w)


def predict(w: np.ndarray, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (predict_proba(w, X) >= threshold).astype(int)


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    X_std = (X - mean) / safe_std
    return X_std, mean, safe_std


def generate_synthetic_data(
    n_samples: int,
    n_features: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    w_true = rng.normal(scale=1.5, size=n_features)
    logits = X @ w_true + rng.normal(scale=0.5, size=n_samples)
    p = stable_sigmoid(logits)
    y = rng.binomial(1, p, size=n_samples)
    return X, y, w_true


def add_intercept(X: np.ndarray) -> np.ndarray:
    ones = np.ones((X.shape[0], 1), dtype=float)
    return np.hstack([ones, X])


def plot_decision_boundary(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot")
        return

    if X.shape[1] != 3:
        print("plotting requires 2 features")
        return

    x_min, x_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    y_min, y_max = X[:, 2].min() - 0.5, X[:, 2].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    grid = np.c_[np.ones(xx.size), xx.ravel(), yy.ravel()]
    probs = predict_proba(w, grid).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.6)
    plt.scatter(X[y == 0, 1], X[y == 0, 2], c="blue", s=20, label="class 0")
    plt.scatter(X[y == 1, 1], X[y == 1, 2], c="red", s=20, label="class 1")
    plt.title("Logistic Regression Decision Boundary")
    plt.xlabel("feature 1")
    plt.ylabel("feature 2")
    plt.legend()
    plt.tight_layout()
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Logistic regression with Newton's method")
    parser.add_argument("--n_samples", type=int, default=400)
    parser.add_argument("--n_features", type=int, default=2)
    parser.add_argument("--reg_lambda", type=float, default=0.0)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X_raw, y, _ = generate_synthetic_data(args.n_samples, args.n_features, args.seed)
    X_std, _, _ = standardize(X_raw)
    X = add_intercept(X_std)

    result = newton_optimize(
        X,
        y,
        reg_lambda=args.reg_lambda,
        max_iter=args.max_iter,
        tol=args.tol,
    )

    y_pred = predict(result.w, X)
    acc = accuracy_score(y, y_pred)

    print(f"Final loss: {result.loss:.6f}")
    print(f"Iterations: {result.iterations}")
    print(f"Converged: {result.converged}")
    print(f"Accuracy: {acc:.4f}")

    if args.plot:
        plot_decision_boundary(X, y, result.w)


if __name__ == "__main__":
    main()
