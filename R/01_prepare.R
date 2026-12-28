source("R/functions.R")

raw <- readr::read_csv("data/creditcard.csv", show_col_types = FALSE) |>
  mutate(Class = factor(Class, 0:1, CLASS_LEVELS))
stopifnot(!anyNA(raw))
print(count(raw, Class))

# 사기 비율을 유지한 10% 표본을 뽑고, 다시 8:2로 나눈다.
set.seed(SEED)
in_sample <- caret::createDataPartition(raw$Class, p = 0.1, list = FALSE)[, 1]
sampled <- raw[in_sample, ]
in_train <- caret::createDataPartition(sampled$Class, p = 0.8, list = FALSE)[, 1]
train <- sampled[in_train, ]
test <- sampled[-in_train, ]
rest <- raw[-in_sample, ]

amount <- list(mean = mean(train$Amount), sd = sd(train$Amount), cut = unname(quantile(train$Amount, 0.9)))
scale_pos_weight <- sum(train$Class == "normal") / sum(train$Class == "fraud")

for (part in c("train", "test", "rest")) {
  d <- make_features(get(part), amount)
  message(part, ": ", nrow(d), "건 (사기 ", sum(d$Class == "fraud"), "건)")
  readr::write_csv(d, file.path("data", paste0(part, ".csv")))
}
jsonlite::write_json(
  list(amount_mean = amount$mean, amount_sd = amount$sd, amount_cut = amount$cut,
       scale_pos_weight = scale_pos_weight),
  "data/params.json", auto_unbox = TRUE, digits = NA, pretty = TRUE
)
