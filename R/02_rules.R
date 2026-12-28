library(ggplot2)
source("R/functions.R")

raw <- readr::read_csv("data/creditcard.csv", show_col_types = FALSE) |>
  mutate(Class = factor(Class, 0:1, CLASS_LEVELS), hour = floor(Time / 3600) %% 24)

p <- ggplot(raw, aes(fill = Class)) +
  geom_histogram(aes(x = (Time / 3600) %% 24), binwidth = 0.5, boundary = 0) +
  facet_wrap(~Class, ncol = 1, scales = "free_y") +
  scale_fill_manual(values = c(normal = "#9AA5B1", fraud = "#C8472F"), guide = "none") +
  scale_x_continuous(breaks = seq(0, 24, 3)) +
  labs(x = "Hour", y = "Transactions") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank())
ggsave("results/transactions_by_hour.png", p, width = 7, height = 4.5, dpi = 200, bg = "white")

# 1시~3시에 사기가 몰리는지
hours <- with(raw, table(night = hour >= 1 & hour < 3, Class))
print(hours)
print(100 * prop.table(hours, 1))
print(fisher.test(hours))

# 규칙: 거래금액 상위 10%이거나 1시~3시 거래
test <- readr::read_csv("data/test.csv", show_col_types = FALSE)
flag <- test$high_amount == 1 | test$night == 1
print(evaluate(test$Class == "fraud", as.numeric(flag), 1))
