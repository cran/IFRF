sim <- function(n = 100, seed = 1) {
  set.seed(seed)
  50 + 10 * sin(2 * pi * seq_len(n) / 12) + rnorm(n)
}

# small, fast forests for the tests
fast <- list(Ntree_Range = c(50, 50, 0), Mtry_Range = c(0.5, 0.5, 0),
             Nodesize_Range = c(5, 5, 0))

# ---- exports ---------------------------------------------------------------

test_that("IFRF is the only exported function and no print method is registered", {
  expect_identical(getNamespaceExports("IFRF"), "IFRF")
  expect_null(getS3method("print", "IFRF", optional = TRUE))
})

# ---- input validation ------------------------------------------------------

test_that("IFRF validates its inputs", {
  x <- sim()
  expect_error(IFRF(letters[1:20]), "Data must be numeric")
  expect_error(IFRF(c(x[1:49], NA)), "missing values")
  expect_error(IFRF(x, Class = 1), "Class must be")
  expect_error(IFRF(x, Split = 1), "Split must be between 0 and 1")
  expect_error(IFRF(x, Split = 0), "Split must be between 0 and 1")
  expect_error(IFRF(c(1, 2, 3), Class = 2, Split = 0.99), "too short")
  expect_error(IFRF(x, Lag_Tuning = "manual", Lag = 0), "Lag must be")
  expect_error(IFRF(x, Lag_Tuning = "manual", Lag = 2.5), "Lag must be")
  expect_error(IFRF(x, RF_Tuning = "manual", Ntree = 0), "Ntree must be")
  expect_error(IFRF(x, RF_Tuning = "manual", Nodesize = 1.5), "Nodesize must be")
  expect_error(IFRF(x, RF_Tuning = "manual", Mtry = 1.2), "Mtry must be")
  expect_error(IFRF(x, Alpha = 1.5), "Alpha must be")
  expect_error(IFRF(x, m = 1), "m must be")
  expect_error(IFRF(c(0, x), Metric = "MAPE"), "zeros")
  expect_error(IFRF(x, Verbose = NA), "Verbose")
})

test_that("search ranges must be c(min, max, step)", {
  x <- sim()
  expect_error(IFRF(x, Lag_Range = 1:12), "c\\(min, max, step\\)")
  expect_error(IFRF(x, Lag_Range = c(0, 5, 1)), "positive integers")
  expect_error(IFRF(x, Ntree_Range = c(100, 500, 0.5)), "positive integers")
  expect_error(IFRF(x, Nodesize_Range = c(9, 1, 1)), "max must be")
  expect_error(IFRF(x, Ntree_Range = c(100, 500, 0)), "step must be positive")
  expect_error(IFRF(x, Mtry_Range = c(0, 1, 0.5)), "\\(0, 1\\]")
  expect_error(IFRF(x, Mtry_Range = c(0.5, 1.5, 0.5)), "\\(0, 1\\]")
})

test_that("ranges expand like seq(min, max, by = step)", {
  rv <- IFRF:::.range_values
  expect_equal(rv(c(1, 12, 1), "L", integer = TRUE), 1:12)
  expect_equal(rv(c(100, 500, 200), "N", integer = TRUE), c(100L, 300L, 500L))
  expect_equal(rv(c(1, 10, 4), "N", integer = TRUE), c(1L, 5L, 9L))   # max not hit
  expect_equal(rv(c(0.2, 1, 0.4), "M", proportion = TRUE), c(0.2, 0.6, 1))
  expect_equal(rv(c(5, 5, 0), "N", integer = TRUE), 5L)              # single value
  expect_equal(rv(c(step = 2, min = 1, max = 5), "N", integer = TRUE), c(1L, 3L, 5L))
})

# ---- clustering ------------------------------------------------------------

test_that("IFCM returns valid intuitionistic fuzzy degrees", {
  set.seed(42)
  res <- IFRF:::.ifcm(rnorm(60, 60, 10), Class = 3, alpha = 0.85)
  expect_equal(dim(res$membership), c(60L, 3L))
  expect_equal(unname(rowSums(res$membership)), rep(1, 60), tolerance = 1e-8)
  expect_true(all(res$hesitation >= -1e-12))
  expect_true(any(res$hesitation > 1e-3))
  expect_false(is.unsorted(res$centers))
  expect_true(res$converged)
})

test_that("Alpha = 1 gives ordinary fuzzy sets", {
  set.seed(3)
  res <- IFRF:::.ifcm(rnorm(40), Class = 2, alpha = 1)
  expect_equal(res$nonmembership, 1 - res$membership)
})

# ---- features: no look-ahead -----------------------------------------------

test_that("features of a target use only past values", {
  set.seed(9)
  y <- rnorm(40, 10)
  prep <- IFRF:::.prepare(y[1:30], 2, 2, 0.85, 100, 1e-5)
  X1 <- IFRF:::.feature_matrix(y, 31:35, 3, prep)
  y2 <- y
  y2[31:35] <- 999
  X2 <- IFRF:::.feature_matrix(y2, 31, 3, prep)
  expect_equal(X1[1, ], X2[1, ])
  expect_equal(ncol(X1), IFRF:::.n_inputs(3, 2))
})

test_that("Mtry proportion maps to a valid number of inputs", {
  f <- IFRF:::.mtry_from_prop
  expect_equal(f(1 / 3, 84), 28L)
  expect_equal(f(0.01, 7), 1L)
  expect_equal(f(1, 7), 7L)
})

# ---- model fitting ---------------------------------------------------------

test_that("fully manual model: shapes, invisible return, silent when Verbose = FALSE", {
  x <- sim(100)
  set.seed(7)
  expect_silent(
    res <- IFRF(x, Class = 2, Split = 0.8,
                Lag_Tuning = "manual", Lag = 4,
                RF_Tuning = "manual", Ntree = 60, Mtry = 0.5, Nodesize = 3,
                Verbose = FALSE)
  )
  expect_type(res, "list")
  expect_null(attr(res, "class"))
  expect_null(res$Tuning)
  expect_length(res$Train_Fitted, 80 - 4)
  expect_length(res$Train_OOB, 80 - 4)
  expect_length(res$Test_Prediction, 20)
  expect_equal(res$Test_Actual, x[81:100])
  expect_true(all(is.finite(res$Test_Prediction)))
  expect_equal(dim(res$Accuracy), c(3L, 3L))
  expect_equal(rownames(res$Accuracy), c("Training set", "Training OOB", "Test set"))
  expect_equal(res$Best_Params,
               list(Lag = 4L, Ntree = 60L, Mtry = 0.5, Mtry_Used = 10L, Nodesize = 3L))
  expect_length(res$Importance, 4 * (1 + 2 * 2))
  expect_false(is.unsorted(rev(res$Importance)))
  expect_equal(res$Model$ntree, 60)

  expect_invisible(IFRF(x, Class = 2, Lag_Tuning = "manual", Lag = 2,
                        RF_Tuning = "manual", Ntree = 20, Verbose = FALSE))
})

test_that("the summary is shown as a message when Verbose = TRUE", {
  x <- sim(100)
  set.seed(8)
  msgs <- testthat::capture_messages(
    IFRF(x, Class = 2, Lag_Tuning = "manual", Lag = 3,
         RF_Tuning = "manual", Ntree = 30)
  )
  txt <- paste(msgs, collapse = "")
  expect_match(txt, "Intuitionistic Fuzzy Random Forest")
  expect_match(txt, "Selected parameters")
  expect_match(txt, "Training OOB")
  expect_match(txt, "Most important inputs")
})

test_that("default Mtry is one third of the inputs", {
  x <- sim(80)
  set.seed(1)
  res <- IFRF(x, Class = 3, Lag_Tuning = "manual", Lag = 3,
              RF_Tuning = "manual", Ntree = 30, Verbose = FALSE)
  expect_equal(res$Best_Params$Mtry_Used, as.integer(floor(3 * 7 / 3)))
})

test_that("grid search tunes lag and RF parameters jointly", {
  x <- sim(100)
  set.seed(2)
  res <- IFRF(x, Class = 2,
              Lag_Range = c(1, 11, 5),          # 1, 6, 11
              Ntree_Range = c(30, 60, 30),      # 30, 60
              Mtry_Range = c(0.5, 1, 0.5),      # 0.5, 1
              Nodesize_Range = c(5, 5, 0),      # 5
              Verbose = FALSE)
  h <- res$Tuning$History
  expect_equal(nrow(h), 3 * 2 * 2 * 1)
  expect_equal(res$Tuning$Combinations, 12)
  expect_equal(sort(unique(h$Lag)), c(1L, 6L, 11L))
  expect_equal(res$Tuning$Best_Score, min(h$Score))
  b <- h[which.min(h$Score), ]
  expect_equal(res$Best_Params$Lag, as.integer(b$Lag))
  expect_equal(res$Best_Params$Ntree, as.integer(b$Ntree))
  expect_equal(res$Best_Params$Mtry, b$Mtry)
})

test_that("the progress display shows the grid and the number of combinations", {
  x <- sim(100)
  set.seed(2)
  msgs <- testthat::capture_messages(
    res <- do.call(IFRF, c(list(Data = x, Class = 2, Lag_Range = c(1, 3, 1)), fast))
  )
  txt <- paste(msgs, collapse = "")
  expect_match(txt, "IFRF grid search")
  expect_match(txt, "3 x 1 x 1 x 1 = 3 combinations")
  expect_match(txt, "3/3")
  expect_match(txt, "100%")
  expect_match(txt, "Done: 3 combinations")
  # messages can be silenced and nothing goes to standard output
  expect_silent(suppressMessages(
    do.call(IFRF, c(list(Data = x, Class = 2, Lag_Range = c(1, 3, 1)), fast))))
})

test_that("manual lag with tuned RF, and tuned lag with manual RF", {
  x <- sim(100)
  set.seed(3)
  r1 <- IFRF(x, Class = 2, Lag_Tuning = "manual", Lag = 12,
             Ntree_Range = c(30, 30, 0), Mtry_Range = c(0.3, 0.9, 0.6),
             Nodesize_Range = c(5, 5, 0), Verbose = FALSE)
  expect_equal(r1$Best_Params$Lag, 12L)
  expect_false("Lag" %in% names(r1$Tuning$History))

  r2 <- IFRF(x, Class = 2, RF_Tuning = "manual", Ntree = 30, Nodesize = 3,
             Lag_Range = c(1, 4, 1), Verbose = FALSE)
  expect_equal(r2$Best_Params$Ntree, 30L)
  expect_equal(r2$Best_Params$Nodesize, 3L)
  expect_equal(names(r2$Tuning$History), c("Combination", "Lag", "Score"))
})

test_that("results are reproducible after set.seed()", {
  skip_on_cran()
  x <- sim(90)
  args <- c(list(Data = x, Class = 2, Lag_Range = c(1, 4, 1), Verbose = FALSE), fast)
  set.seed(99)
  r1 <- do.call(IFRF, args)
  set.seed(99)
  r2 <- do.call(IFRF, args)
  expect_equal(r1$Test_Prediction, r2$Test_Prediction)
  expect_equal(r1$Tuning$History, r2$Tuning$History)
})

test_that("time-series cross-validation and recursive forecasts", {
  skip_on_cran()
  x <- sim(100)
  set.seed(5)
  res <- do.call(IFRF, c(list(Data = x, Class = 2, Validation = "tscv", Folds = 3,
                              Forecast_Type = "recursive",
                              Lag_Range = c(2, 12, 10), Verbose = FALSE), fast))
  expect_length(res$Test_Prediction, 20)
  expect_true(all(is.finite(res$Test_Prediction)))
  expect_equal(res$Tuning$Validation, "tscv")
})

test_that("too long lags are dropped with a warning", {
  x <- sim(40)
  set.seed(6)
  expect_warning(
    res <- IFRF(x, Class = 2, RF_Tuning = "manual", Ntree = 30,
                Lag_Range = c(2, 30, 28), Verbose = FALSE),
    "dropped"
  )
  expect_equal(res$Best_Params$Lag, 2L)
})
