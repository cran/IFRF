# Feature construction, random forest fitting and prediction helpers.
#
# For a target y[t] and lag order L the inputs are
#   * the lagged values y[t-1], ..., y[t-L], and
#   * the IFCM membership and non-membership degrees of each lagged value.
# Only past values enter the inputs, and the IFCM centres are estimated from
# the fitting part of the series, so no information from the period being
# predicted leaks into the model.


# Everything estimated from the fitting window y_fit: the IFCM centres
.prepare <- function(y_fit, Class, m, alpha, max_iter, tol) {
  cl <- .ifcm(y_fit, Class = Class, m = m, alpha = alpha,
              max_iter = max_iter, tol = tol)
  list(centers = cl$centers, m = m, alpha = alpha, ifcm = cl)
}


# Feature matrix for the targets y[idx] using lag order L
.feature_matrix <- function(y, idx, L, prep) {
  n <- length(idx)
  lag_idx <- outer(idx, seq_len(L), "-")
  lagmat <- matrix(y[lag_idx], nrow = n, ncol = L)

  d <- .if_degrees(as.vector(lagmat), prep$centers, prep$m, prep$alpha)
  K <- length(prep$centers)

  mu_blocks <- vector("list", L)
  nu_blocks <- vector("list", L)
  for (k in seq_len(L)) {
    rows <- ((k - 1L) * n + 1L):(k * n)
    mu_blocks[[k]] <- d$mu[rows, , drop = FALSE]
    nu_blocks[[k]] <- d$nu[rows, , drop = FALSE]
  }

  X <- cbind(lagmat, do.call(cbind, mu_blocks), do.call(cbind, nu_blocks))
  colnames(X) <- c(
    paste0("Lag", seq_len(L)),
    paste0("Mu_L", rep(seq_len(L), each = K), "_C", rep(seq_len(K), L)),
    paste0("Nu_L", rep(seq_len(L), each = K), "_C", rep(seq_len(K), L))
  )
  X
}


# Number of inputs for lag order L and K clusters
.n_inputs <- function(L, K) L * (1L + 2L * K)

# mtry (variables tried at each split) from a proportion of the inputs
.mtry_from_prop <- function(prop, p) {
  as.integer(max(1, min(p, floor(prop * p))))
}


# Fit a regression random forest on the targets y[idx]
.fit_rf <- function(y, idx, L, prep, params) {
  X <- .feature_matrix(y, idx, L, prep)
  randomForest::randomForest(
    x = X, y = y[idx],
    ntree = as.integer(params$Ntree),
    mtry = .mtry_from_prop(params$Mtry, ncol(X)),
    nodesize = as.integer(params$Nodesize),
    importance = FALSE
  )
}


# Predict the targets y[idx] (idx increasing and contiguous for "recursive").
#   "one-step"  : every prediction uses the observed past values
#   "recursive" : predictions inside idx replace the observations as lags
.predict_rf <- function(fit, y, idx, L, prep, type = "one-step") {
  if (type == "one-step") {
    X <- .feature_matrix(y, idx, L, prep)
    return(as.numeric(stats::predict(fit, X)))
  }
  yy <- y
  out <- numeric(length(idx))
  for (i in seq_along(idx)) {
    t <- idx[i]
    X <- .feature_matrix(yy, t, L, prep)
    p <- as.numeric(stats::predict(fit, X))
    yy[t] <- p
    out[i] <- p
  }
  out
}


.metrics <- function(actual, pred) {
  e <- actual - pred
  c(
    RMSE = sqrt(mean(e^2)),
    MAE = mean(abs(e)),
    MAPE = if (any(actual == 0)) NA_real_ else mean(abs(e / actual)) * 100
  )
}
