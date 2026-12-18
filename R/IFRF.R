#' Intuitionistic Fuzzy Random Forest for Time Series
#'
#' Fits an intuitionistic fuzzy random forest (IFRF) model to a univariate
#' time series. The lagged values of the series and their intuitionistic
#' fuzzy membership and non-membership degrees (from intuitionistic fuzzy
#' c-means clustering) are used as inputs of a regression random forest. The
#' lag order and the random forest hyper-parameters can each be set manually
#' or tuned automatically by grid search.
#'
#' @details
#' \strong{Model.} The first \code{round(length(Data) * Split)} observations
#' form the training set and the rest the test set. Intuitionistic fuzzy
#' c-means clustering (Chaira, 2011) with \code{Class} clusters is fitted to
#' the training observations only. Non-membership degrees come from the
#' Yager-type generator \eqn{\nu = (1 - \mu^\alpha)^{1/\alpha}}, so the
#' hesitation degree \eqn{\pi = 1 - \mu - \nu} is non-negative for
#' \eqn{0 < \alpha \le 1}; \code{Alpha = 1} gives ordinary fuzzy sets. For a
#' target \eqn{y_t} and lag order \eqn{L} the inputs are
#' \eqn{y_{t-1}, \dots, y_{t-L}} and the membership and non-membership
#' degrees of each lagged value in every cluster, i.e.
#' \eqn{p = L(1 + 2\,Class)} inputs. Only past values enter the inputs, so
#' the test-set forecasts use no information from the values being forecast.
#' The forest is fitted with \code{\link[randomForest]{randomForest}}.
#'
#' \strong{Random forest parameters.} \code{Ntree} is the number of trees,
#' \code{Nodesize} the minimum size of terminal nodes, and \code{Mtry} the
#' \emph{proportion} of the \eqn{p} inputs tried at each split; the number
#' used is \code{max(1, floor(Mtry * p))}. A proportion is used because
#' \eqn{p} changes with the lag order. \code{Mtry = NULL} means 1/3, the
#' usual default for regression forests.
#'
#' \strong{Tuning.} \code{Lag_Tuning} and \code{RF_Tuning} are set
#' independently:
#' \itemize{
#'   \item \code{"manual"}: the single values \code{Lag} and / or
#'     \code{Ntree}, \code{Mtry}, \code{Nodesize} are used as given.
#'   \item \code{"auto"}: the parameters are tuned by grid search. Each
#'     search range is given as \code{c(min, max, step)} and expands to
#'     \code{seq(min, max, by = step)}; for example
#'     \code{Lag_Range = c(1, 12, 1)} gives the lags 1 to 12 and
#'     \code{Ntree_Range = c(100, 500, 200)} gives 100, 300, 500. If
#'     \code{max} is not reached exactly by the steps, the last value is the
#'     largest one below \code{max}. Use \code{min = max} for a single value.
#' }
#' When both are \code{"auto"} every combination of lag and random forest
#' parameters is evaluated. With \code{Verbose = TRUE} (default) the search
#' prints the values of every parameter, the number of combinations, and a
#' progress bar with the best score so far, the elapsed time and the
#' estimated time remaining.
#'
#' \strong{Validation.} Candidates are compared on the last
#' \code{Val_Split} share of the training set. With \code{"holdout"} the
#' model is fitted on the observations before that block and evaluated on
#' the block. With \code{"tscv"} the block is divided into \code{Folds}
#' consecutive parts and each part is predicted from a model fitted on all
#' earlier observations (expanding window). The clustering is re-estimated
#' on each fitting window. After tuning, the model is refitted on the whole
#' training set with the best parameters.
#'
#' \strong{Output.} With \code{Verbose = TRUE} a summary of the selected
#' parameters and the accuracy is shown as a message at the end (silence it
#' with \code{Verbose = FALSE} or \code{suppressMessages()}), and the result is
#' returned invisibly; assign it (e.g. \code{Model <- IFRF(...)}) to keep it.
#' Random forest fitted values on the training data are optimistic, so the
#' out-of-bag (OOB) predictions and their accuracy are also reported.
#'
#' \strong{Reproducibility.} The clustering starts from a random membership
#' matrix and the forest is random, so call \code{set.seed()} before
#' \code{IFRF()} to obtain reproducible results.
#'
#' @param Data Numeric time series (vector or \code{ts}) without missing
#'   values.
#' @param Class Number of intuitionistic fuzzy clusters (at least 2).
#' @param Split Proportion of the data used for training, strictly between 0
#'   and 1.
#' @param Lag_Tuning \code{"auto"} (default) to tune the lag order over
#'   \code{Lag_Range}, or \code{"manual"} to use \code{Lag}.
#' @param Lag Lag order used when \code{Lag_Tuning = "manual"} (a single
#'   positive integer).
#' @param Lag_Range Lag search range \code{c(min, max, step)} for
#'   \code{Lag_Tuning = "auto"} (positive integers). Lags too large for the
#'   data are dropped with a warning.
#' @param RF_Tuning \code{"auto"} (default) to tune \code{Ntree},
#'   \code{Mtry} and \code{Nodesize}, or \code{"manual"} to use the single
#'   values given.
#' @param Ntree,Mtry,Nodesize Number of trees, proportion of inputs tried at
#'   each split (in (0, 1]; \code{NULL} means 1/3) and minimum terminal node
#'   size, used when \code{RF_Tuning = "manual"}.
#' @param Ntree_Range,Mtry_Range,Nodesize_Range Search ranges
#'   \code{c(min, max, step)} for \code{RF_Tuning = "auto"}. \code{Ntree}
#'   and \code{Nodesize} values must be positive integers and \code{Mtry}
#'   values must lie in (0, 1].
#' @param Validation \code{"holdout"} (default) or \code{"tscv"}
#'   (expanding-window time-series cross-validation).
#' @param Val_Split Share of the training set used for validation, strictly
#'   between 0 and 1.
#' @param Folds Number of folds for \code{Validation = "tscv"}.
#' @param Metric Criterion minimised during tuning: \code{"RMSE"} (default),
#'   \code{"MAE"} or \code{"MAPE"}.
#' @param Forecast_Type \code{"one-step"} (default): every test value is
#'   predicted from the observed previous values. \code{"recursive"}: the
#'   test period is forecast multi-step ahead, feeding predictions back as
#'   lags. The same type is used during validation.
#' @param m Fuzzifier of the clustering (greater than 1).
#' @param Alpha Exponent of the Yager non-membership generator, in (0, 1].
#' @param Max_Iter,Tol Maximum number of iterations and convergence
#'   tolerance of the clustering.
#' @param Verbose Logical; show the grid-search progress and the result
#'   summary as messages (default \code{TRUE}).
#'
#' @return A list (returned invisibly) with components
#' \describe{
#'   \item{\code{Accuracy}}{Matrix of RMSE, MAE and MAPE (\%) for the
#'     training set (fitted values), the training set (out-of-bag
#'     predictions) and the test set.}
#'   \item{\code{Train_Fitted}}{Fitted values for the training targets
#'     (the first \code{Lag} training observations have no fitted value).}
#'   \item{\code{Train_OOB}}{Out-of-bag predictions for the training
#'     targets.}
#'   \item{\code{Test_Prediction}}{Predictions for the test set.}
#'   \item{\code{Train_Actual}, \code{Test_Actual}}{The corresponding
#'     observed values.}
#'   \item{\code{Best_Params}}{List with \code{Lag}, \code{Ntree},
#'     \code{Mtry} (proportion), \code{Mtry_Used} (number of inputs tried
#'     at each split) and \code{Nodesize} of the final model.}
#'   \item{\code{Importance}}{Variable importance (increase in node
#'     purity) of the inputs of the final model, largest first.}
#'   \item{\code{Tuning}}{\code{NULL} when nothing was tuned; otherwise a
#'     list with the validation scheme, metric, number of combinations,
#'     best validation score, elapsed time and \code{History} (a data frame
#'     with the score of every combination).}
#'   \item{\code{Model}}{The fitted \code{\link[randomForest]{randomForest}}
#'     object.}
#'   \item{\code{IFCM}}{The intuitionistic fuzzy clustering of the training
#'     set (centres, membership, non-membership and hesitation degrees).}
#'   \item{\code{Settings}}{Other settings used.}
#' }
#'
#' @references
#' Yolcu, O.C. and Yolcu, U. (2023). A novel intuitionistic fuzzy time
#' series prediction model with cascaded structure for financial time
#' series. \emph{Expert Systems with Applications}, 215, 119336.
#' \doi{10.1016/j.eswa.2022.119336}
#'
#' Chaira, T. (2011). A novel intuitionistic fuzzy C means clustering
#' algorithm and its application to medical images. \emph{Applied Soft
#' Computing}, 11(2), 1711--1717.
#'
#' Breiman, L. (2001). Random forests. \emph{Machine Learning}, 45(1),
#' 5--32. \doi{10.1023/A:1010933404324}
#'
#' @examples
#' set.seed(123)
#' dat <- 50 + 10 * sin(2 * pi * (1:120) / 12) + rnorm(120)
#'
#' # Everything manual: lag 12, fixed random forest parameters
#' Model1 <- IFRF(dat, Class = 3, Split = 0.8,
#'                Lag_Tuning = "manual", Lag = 12,
#'                RF_Tuning = "manual", Ntree = 100, Mtry = 0.5, Nodesize = 5)
#' Model1$Accuracy
#'
#' # Manual lag, random forest parameters tuned on a very small grid
#' Model2 <- IFRF(dat, Class = 3, Split = 0.8,
#'                Lag_Tuning = "manual", Lag = 12,
#'                Ntree_Range = c(50, 50, 0),       # 50
#'                Mtry_Range = c(0.2, 1, 0.8),      # 0.2, 1
#'                Nodesize_Range = c(1, 9, 8),      # 1, 9
#'                Verbose = FALSE)
#' Model2$Best_Params
#'
#' \donttest{
#' # Lag and random forest parameters tuned jointly (small grid)
#' Model3 <- IFRF(dat, Class = 3, Split = 0.8,
#'                Lag_Range = c(2, 6, 4),           # 2, 6
#'                Ntree_Range = c(50, 50, 0),       # 50
#'                Mtry_Range = c(0.3, 0.9, 0.6),    # 0.3, 0.9
#'                Nodesize_Range = c(5, 5, 0),      # 5
#'                Verbose = FALSE)
#' head(Model3$Tuning$History)
#' }
#'
#' @importFrom randomForest randomForest
#' @importFrom stats predict runif
#' @importFrom utils modifyList
#' @export
IFRF <- function(Data, Class = 3, Split = 0.8,
                 Lag_Tuning = c("auto", "manual"),
                 Lag = 1,
                 Lag_Range = c(min = 1, max = 12, step = 1),
                 RF_Tuning = c("auto", "manual"),
                 Ntree = 500, Mtry = NULL, Nodesize = 5,
                 Ntree_Range = c(min = 100, max = 500, step = 200),
                 Mtry_Range = c(min = 0.2, max = 1, step = 0.4),
                 Nodesize_Range = c(min = 1, max = 9, step = 4),
                 Validation = c("holdout", "tscv"),
                 Val_Split = 0.2, Folds = 3,
                 Metric = c("RMSE", "MAE", "MAPE"),
                 Forecast_Type = c("one-step", "recursive"),
                 m = 2, Alpha = 0.85, Max_Iter = 100, Tol = 1e-5,
                 Verbose = TRUE) {

  call <- match.call()

  # ---- argument checks ---------------------------------------------------
  Lag_Tuning <- match.arg(Lag_Tuning)
  RF_Tuning <- match.arg(RF_Tuning)
  Validation <- match.arg(Validation)
  Metric <- match.arg(Metric)
  Forecast_Type <- match.arg(Forecast_Type)

  if (!is.numeric(Data)) stop("Data must be numeric")
  if (anyNA(Data)) stop("Data must not contain missing values")
  y <- as.numeric(Data)
  n <- length(y)

  .is_count <- function(x, min = 1) {
    is.numeric(x) && length(x) == 1L && !is.na(x) && x >= min && x == round(x)
  }

  if (!.is_count(Class, 2)) stop("Class must be an integer >= 2")
  Class <- as.integer(Class)
  if (!is.numeric(Split) || length(Split) != 1L || Split <= 0 || Split >= 1) {
    stop("Split must be between 0 and 1")
  }
  if (!is.numeric(m) || length(m) != 1L || m <= 1) stop("m must be greater than 1")
  if (!is.numeric(Alpha) || length(Alpha) != 1L || Alpha <= 0 || Alpha > 1) {
    stop("Alpha must be in (0, 1]")
  }
  if (!is.numeric(Val_Split) || length(Val_Split) != 1L || Val_Split <= 0 || Val_Split >= 1) {
    stop("Val_Split must be between 0 and 1")
  }
  if (!.is_count(Folds, 1)) stop("Folds must be a positive integer")
  if (!is.logical(Verbose) || length(Verbose) != 1L || is.na(Verbose)) {
    stop("Verbose must be TRUE or FALSE")
  }

  ntrain <- as.integer(round(n * Split))
  if (ntrain < 1 || ntrain >= n) {
    stop("Data is too short: training and test sets must both be non-empty")
  }

  if (Lag_Tuning == "manual") {
    if (!.is_count(Lag, 1)) stop("Lag must be a single positive integer")
    Lag <- as.integer(Lag)
  } else {
    lag_values <- .range_values(Lag_Range, "Lag_Range", integer = TRUE)
  }

  if (is.null(Mtry)) Mtry <- 1 / 3
  if (RF_Tuning == "manual") {
    if (!.is_count(Ntree, 1)) stop("Ntree must be a single positive integer")
    if (!.is_count(Nodesize, 1)) stop("Nodesize must be a single positive integer")
    if (!is.numeric(Mtry) || length(Mtry) != 1L || !(Mtry > 0) || Mtry > 1) {
      stop("Mtry must be NULL or a single proportion in (0, 1]")
    }
    Ntree <- as.integer(Ntree)
    Nodesize <- as.integer(Nodesize)
  } else {
    ntree_values <- .range_values(Ntree_Range, "Ntree_Range", integer = TRUE)
    mtry_values <- .range_values(Mtry_Range, "Mtry_Range", proportion = TRUE)
    node_values <- .range_values(Nodesize_Range, "Nodesize_Range", integer = TRUE)
  }

  if (Metric == "MAPE" && any(y[seq_len(ntrain)] == 0)) {
    stop("Metric = \"MAPE\" cannot be used when the training data contain zeros")
  }

  tuning_needed <- Lag_Tuning == "auto" || RF_Tuning == "auto"
  min_rows <- 5L

  # ---- grid-search tuning ------------------------------------------------
  tuning <- NULL
  best <- list(
    Lag = if (Lag_Tuning == "manual") Lag else NA_integer_,
    Ntree = Ntree,
    Mtry = Mtry,
    Nodesize = Nodesize
  )

  if (tuning_needed) {
    folds <- .make_folds(ntrain, Validation, Val_Split, Folds)
    first_end <- min(vapply(folds, `[[`, integer(1), "fit_end"))
    max_lag <- first_end - min_rows

    if (Lag_Tuning == "auto") {
      keep <- lag_values[lag_values <= max_lag]
      if (length(keep) == 0L) {
        stop("The training set is too short for tuning even with lag ",
             min(lag_values), "; use more data, a larger Split or a smaller Val_Split")
      }
      if (length(keep) < length(lag_values)) {
        warning("Lags larger than ", max_lag,
                " are too long for the validation window and were dropped from Lag_Range")
      }
      lag_values <- keep
    } else if (Lag > max_lag) {
      stop("Lag = ", Lag, " is too large for tuning on this training set (maximum ",
           max(max_lag, 0), ")")
    }

    preps <- lapply(folds, function(fo) {
      .prepare(y[seq_len(fo$fit_end)], Class, m, Alpha, Max_Iter, Tol)
    })

    fixed <- list()
    if (Lag_Tuning == "manual") fixed$Lag <- Lag
    if (RF_Tuning == "manual") {
      fixed$Ntree <- Ntree
      fixed$Mtry <- Mtry
      fixed$Nodesize <- Nodesize
    }

    gv <- list()
    if (Lag_Tuning == "auto") gv$Lag <- lag_values
    if (RF_Tuning == "auto") {
      gv$Ntree <- ntree_values
      gv$Mtry <- mtry_values
      gv$Nodesize <- node_values
    }

    objective <- .make_objective(y, folds, preps, fixed, Metric, Forecast_Type)
    header <- function() .grid_header(gv, fixed, folds, ntrain, Validation, Metric)

    t0 <- Sys.time()
    history <- .grid_search(gv, objective, Verbose, Metric, header)
    elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

    if (!any(is.finite(history$Score))) {
      stop("Every combination failed during tuning; check the search ranges")
    }
    b <- which.min(history$Score)
    for (nm in names(gv)) best[[nm]] <- history[[nm]][b]
    for (nm in names(fixed)) best[[nm]] <- fixed[[nm]]

    tuning <- list(
      Method = "grid",
      Validation = Validation,
      Metric = Metric,
      Combinations = nrow(history),
      Best_Score = history$Score[b],
      Elapsed_Seconds = elapsed,
      History = history
    )
  }

  best$Lag <- as.integer(best$Lag)
  best$Ntree <- as.integer(best$Ntree)
  best$Nodesize <- as.integer(best$Nodesize)
  L <- best$Lag
  if (ntrain - L < min_rows) {
    stop("Lag = ", L, " leaves fewer than ", min_rows,
         " training observations; use a smaller lag or more data")
  }

  # ---- final model -------------------------------------------------------
  prep <- .prepare(y[seq_len(ntrain)], Class, m, Alpha, Max_Iter, Tol)
  train_idx <- (L + 1L):ntrain
  test_idx <- (ntrain + 1L):n

  fit <- .fit_rf(y, train_idx, L, prep, best)
  best$Mtry_Used <- as.integer(fit$mtry)

  train_fitted <- .predict_rf(fit, y, train_idx, L, prep, "one-step")
  train_oob <- as.numeric(fit$predicted)
  test_pred <- .predict_rf(fit, y, test_idx, L, prep, Forecast_Type)

  acc <- rbind(
    "Training set" = .metrics(y[train_idx], train_fitted),
    "Training OOB" = .metrics(y[train_idx], train_oob),
    "Test set" = .metrics(y[test_idx], test_pred)
  )

  imp <- fit$importance[, 1]
  imp <- sort(imp, decreasing = TRUE)

  result <- list(
    Accuracy = acc,
    Train_Fitted = train_fitted,
    Train_OOB = train_oob,
    Test_Prediction = test_pred,
    Train_Actual = y[train_idx],
    Test_Actual = y[test_idx],
    Best_Params = best[c("Lag", "Ntree", "Mtry", "Mtry_Used", "Nodesize")],
    Importance = imp,
    Tuning = tuning,
    Model = fit,
    IFCM = prep$ifcm,
    Settings = list(
      Class = Class, Split = Split,
      Lag_Tuning = Lag_Tuning, RF_Tuning = RF_Tuning,
      Forecast_Type = Forecast_Type, m = m, Alpha = Alpha,
      n_train = ntrain, n_test = n - ntrain, n_inputs = ncol(fit$importance)
    ),
    Call = call
  )

  if (Verbose) .show_summary(result)

  invisible(result)
}


# Summary shown at the end of IFRF() when Verbose = TRUE (internal).
# It is sent as a message, so it can be silenced with suppressMessages().
.show_summary <- function(x) {
  s <- x$Settings
  bp <- x$Best_Params
  lines <- c(
    "Intuitionistic Fuzzy Random Forest (IFRF)",
    "",
    paste0("Clusters: ", s$Class, "   Train/Test: ", s$n_train, " / ", s$n_test,
           "   Inputs: ", length(x$Importance),
           "   Forecast: ", s$Forecast_Type),
    paste0("Lag tuning: ", s$Lag_Tuning, "   RF tuning: ", s$RF_Tuning)
  )
  if (!is.null(x$Tuning)) {
    lines <- c(lines, paste0(
      "Grid search: ", format(x$Tuning$Combinations, big.mark = ","),
      " combinations   Validation: ", x$Tuning$Validation, "   ",
      x$Tuning$Metric, " = ", format(x$Tuning$Best_Score, digits = 5)))
  }
  lines <- c(
    lines, "", "Selected parameters:",
    paste0("  Lag      = ", bp$Lag),
    paste0("  Ntree    = ", bp$Ntree),
    paste0("  Mtry     = ", format(bp$Mtry, digits = 4),
           sprintf(" (%d of %d inputs per split)", bp$Mtry_Used,
                   length(x$Importance))),
    paste0("  Nodesize = ", bp$Nodesize),
    "", "Accuracy:",
    utils::capture.output(print(round(x$Accuracy, 4))),
    "",
    paste0("Most important inputs: ",
           paste0(names(utils::head(x$Importance, 5)), collapse = ", "))
  )
  message(paste(lines, collapse = "\n"))
  invisible(NULL)
}
