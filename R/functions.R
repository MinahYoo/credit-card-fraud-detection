library(dplyr)

SEED <- 123
CLASS_LEVELS <- c("normal", "fraud")
FEATURES <- c(paste0("V", 1:28), "Amount", "hour", "hour_sin", "hour_cos", "high_amount", "night")

# amount: 학습 데이터에서 구한 list(mean, sd, cut)
make_features <- function(df, amount) {
  df |>
    mutate(
      hour = floor(Time / 3600) %% 24,
      hour_sin = sin(2 * pi * hour / 24),
      hour_cos = cos(2 * pi * hour / 24),
      high_amount = as.integer(Amount > amount$cut),
      night = as.integer(hour >= 1 & hour < 3),
      Amount = (Amount - amount$mean) / amount$sd
    ) |>
    select(all_of(FEATURES), Class)
}

roc_auc <- function(is_fraud, score) {
  r <- rank(score)
  n1 <- sum(is_fraud)
  n0 <- sum(!is_fraud)
  (sum(r[is_fraud]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

pr_auc <- function(is_fraud, score) {
  PRROC::pr.curve(score[is_fraud], score[!is_fraud])$auc.integral
}

# Youden J = 민감도 + 특이도 - 1 이 가장 큰 임계값
youden_cutoff <- function(is_fraud, score) {
  o <- order(score, decreasing = TRUE)
  s <- score[o]
  j <- cumsum(is_fraud[o]) / sum(is_fraud) - cumsum(!is_fraud[o]) / sum(!is_fraud)
  j[c(s[-1] == s[-length(s)], FALSE)] <- -Inf
  s[which.max(j)]
}

evaluate <- function(is_fraud, score, cutoff) {
  pred <- score >= cutoff
  tibble(
    accuracy = mean(pred == is_fraud),
    sensitivity = mean(pred[is_fraud]),
    specificity = mean(!pred[!is_fraud]),
    precision = sum(pred & is_fraud) / sum(pred),
    roc_auc = roc_auc(is_fraud, score),
    pr_auc = pr_auc(is_fraud, score),
    cutoff = cutoff
  )
}
