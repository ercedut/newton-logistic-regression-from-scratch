# Logistic Regression Derivation + Newton's Method Optimization

## Overview
This project derives logistic regression from first principles and implements training with Newton's method (IRLS) from scratch in Python. The implementation includes numerically stable computations, L2 regularization, and a damped Newton step with backtracking line search.

## Mathematical derivation
Model definition:

```
p_i = sigmoid(x_i^T w) = 1 / (1 + exp(-x_i^T w))
```

Negative log-likelihood with L2 regularization:

```
J(w) = sum_i [ log(1 + exp(x_i^T w)) - y_i (x_i^T w) ] + (lambda / 2) ||w||^2
```

Gradient:

```
∇J(w) = X^T (p - y) + lambda w
```

Hessian:

```
H(w) = X^T R X + lambda I
R = diag(p_i (1 - p_i))
```

Newton update with damping or line search:

```
w_{t+1} = w_t - H(w_t)^{-1} ∇J(w_t)
```

## Algorithm (Newton/IRLS)
1. Initialize w = 0
2. Compute probabilities p = sigmoid(X w)
3. Compute gradient and Hessian
4. Solve H step = ∇J and update w using a damped step and backtracking line search
5. Stop when gradient norm or step norm is below tolerance, or when max_iter is reached

## How to run
Install dependencies and run the demo:

```
pip install -r requirements.txt
python -m src.main
```

## CLI options
The entry point uses argparse and supports:

```
--n_samples    number of samples (default: 400)
--n_features   number of features (default: 2)
--reg_lambda   L2 regularization strength (default: 0.0)
--max_iter     maximum Newton iterations (default: 50)
--tol          gradient norm tolerance (default: 1e-6)
--seed         random seed (default: 42)
--plot         show decision boundary plot if matplotlib is available
```

## Notes on stability and regularization
- The sigmoid and log-loss are computed with numerically stable formulas to avoid overflow and underflow.
- The loss uses logaddexp for stable evaluation of log(1 + exp(z)).
- L2 regularization is included in both the gradient and Hessian and also stabilizes the Newton step.
- A backtracking line search damps the Newton update to prevent divergence on difficult datasets.
