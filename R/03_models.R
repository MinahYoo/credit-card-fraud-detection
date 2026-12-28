library(MASS, exclude = "select")
library(glmnet)
library(ranger)
library(xgboost)
library(lightgbm)
source("R/functions.R")

read_part <- function(name) readr::read_csv(file.path("data", paste0(name, ".csv")), show_col_types = FALSE)
as_x <- function(d) as.matrix(d[FEATURES])
is_fraud <- function(d) d$Class == "fraud"

train <- read_part("train")
test <- read_part("test")
rest <- read_part("rest")
params <- jsonlite::read_json("data/params.json")

smote <- function(d) {
  set.seed(SEED)
  d <- mutate(d[c(FEATURES, "Class")], Class = factor(Class, CLASS_LEVELS))
  themis::smote(as.data.frame(d), var = "Class", k = 5)
}

# 각 모델은 학습 데이터를 받아 점수 함수를 돌려준다.
models <- list(
  Logistic = function(d) {
    d <- smote(d)
    m <- suppressWarnings(glm(Class ~ ., data = d, family = binomial()))
    function(new) unname(predict(m, new))
  },
  LDA = function(d) {
    m <- lda(Class ~ ., data = smote(d))
    function(new) unname(predict(m, new)$posterior[, "fraud"])
  },
  glmnet = function(d) {
    d <- smote(d)
    set.seed(SEED)
    m <- cv.glmnet(as_x(d), d$Class, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 5)
    function(new) drop(predict(m, as_x(new), s = "lambda.1se"))
  },
  RF = function(d) {
    d <- smote(d)
    m <- ranger(x = d[FEATURES], y = d$Class, num.trees = 500, probability = TRUE, seed = SEED)
    function(new) predict(m, new[FEATURES])$predictions[, "fraud"]
  },
  XGBoost = function(d) {
    d <- smote(d)
    m <- xgb.train(
      xgb.params(objective = "binary:logistic", eta = 0.1, max_depth = 6, subsample = 0.8,
                 colsample_bytree = 0.8, seed = SEED, nthread = 4),
      xgb.DMatrix(as_x(d), label = as.integer(is_fraud(d))), nrounds = 200
    )
    function(new) predict(m, as_x(new))
  },
  LightGBM = function(d) {
    # 사기 40건에 큰 가중치를 주면 학습이 불안정해져 L2 규제를 더했다.
    m <- lgb.train(
      list(objective = "binary", learning_rate = 0.05, num_leaves = 31, feature_fraction = 0.8,
           bagging_fraction = 0.8, bagging_freq = 1, lambda_l2 = 10,
           scale_pos_weight = params$scale_pos_weight, seed = SEED, deterministic = TRUE,
           force_row_wise = TRUE, num_threads = 4, verbosity = -1),
      lgb.Dataset(as_x(d), label = as.integer(is_fraud(d))), nrounds = 500
    )
    function(new) predict(m, as_x(new))
  },
  NeuralNet = function(d) {
    d <- smote(d)
    set.seed(SEED)
    m <- nnet::nnet(as_x(d), as.integer(is_fraud(d)), size = 5, decay = 0.01, maxit = 300, entropy = TRUE, trace = FALSE)
    function(new) drop(predict(m, as_x(new)))
  }
)

# 임계값은 학습 데이터 5겹 교차검증 점수에서 Youden 지수로 정한다.
set.seed(SEED)
folds <- caret::createFolds(factor(train$Class), k = 5)

results <- list()
timing <- list()
add <- function(name, score_test, score_rest, cutoff) {
  results[[name]] <<- bind_rows(
    test = evaluate(is_fraud(test), score_test, cutoff),
    rest = evaluate(is_fraud(rest), score_rest, cutoff),
    .id = "data"
  ) |> mutate(model = name, .before = 1)
}

rule <- function(d) as.numeric(d$high_amount == 1 | d$night == 1)
add("Rule", rule(test), rule(rest), 1)

for (name in names(models)) {
  oof <- numeric(nrow(train))
  for (k in folds) oof[k] <- models[[name]](train[-k, ])(train[k, ])
  cutoff <- youden_cutoff(is_fraud(train), oof)

  seconds <- system.time(score <- models[[name]](train))[["elapsed"]]
  timing[[name]] <- tibble(model = name, train_seconds = seconds)
  add(name, score(test), score(rest), cutoff)
  message(name, " ", round(seconds, 1), "초")
}

results <- bind_rows(results)
params$lgbm_cutoff <- results$cutoff[results$model == "LightGBM"][1]
print(results, n = Inf, width = Inf)

results <- mutate(results, across(where(is.numeric), \(x) signif(x, 4)))
readr::write_csv(filter(results, data == "test") |> dplyr::select(-data), "results/metrics_test.csv")
readr::write_csv(filter(results, data == "rest") |> dplyr::select(-data), "results/metrics_rest.csv")
readr::write_csv(bind_rows(timing) |> mutate(train_seconds = round(train_seconds, 2)), "results/training_time.csv")
jsonlite::write_json(params, "data/params.json", auto_unbox = TRUE, digits = NA, pretty = TRUE)
