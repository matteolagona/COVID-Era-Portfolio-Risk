set.seed(317)
pdf(NULL)

suppressMessages({
    library(quantmod); library(xts); library(zoo); library(tseries)
    library(moments); library(MASS); library(ggplot2); library(gridExtra); library(reshape2)
})

out_fig <- "output/figures"; out_tab <- "output/tables"
dir.create(out_fig, recursive = TRUE, showWarnings = FALSE)
dir.create(out_tab, recursive = TRUE, showWarnings = FALSE)

# Section 2 -- Data
tickers <- c("JPM", "GS", "XOM", "CVX", "AAPL", "MSFT", "PG", "KO", "JNJ", "DIS")
sectors <- c("Financials", "Financials", "Energy", "Energy", "Technology", "Technology",
  "Consumer Staples", "Consumer Staples", "Healthcare", "Consumer Discretionary")
names(sectors) <- tickers

in_sample_start <- as.Date("2016-01-01"); in_sample_end <- as.Date("2021-12-31")
oos_start <- as.Date("2022-01-01"); oos_end <- as.Date("2023-12-31")
data_from <- in_sample_start - 10; data_to <- oos_end

price_list <- list()
for (tk in tickers) {
  getSymbols(tk, src = "yahoo", from = data_from, to = data_to, auto.assign = TRUE, verbose = FALSE)
  price_list[[tk]] <- Ad(get(tk))
}
prices <- do.call(merge, price_list)
colnames(prices) <- tickers

if (sum(is.na(prices)) > 0) { prices <- na.locf(prices); prices <- na.omit(prices) }

log_returns <- na.omit(diff(log(prices)))
ret_in <- log_returns[paste0(in_sample_start, "/", in_sample_end)]
ret_oos <- log_returns[paste0(oos_start, "/", oos_end)]

table1 <- data.frame(Ticker = tickers, Sector = sectors[tickers], Frequency = "Daily",
  InSample_Obs = nrow(ret_in), OutOfSample_Obs = nrow(ret_oos))
write.csv(table1, file.path(out_tab, "table1_universe.csv"), row.names = FALSE)

# Section 3.1 -- Price and return dynamics
df_ret <- data.frame(Date = index(ret_in), coredata(ret_in), check.names = FALSE)
df_ret_long <- melt(df_ret, id.vars = "Date", variable.name = "Stock", value.name = "Return")
fig1 <- ggplot(df_ret_long, aes(x = Date, y = Return)) +
  geom_line(color = "darkred", linewidth = 0.2) +
  facet_wrap(~Stock, ncol = 5, scales = "free_y") +
  labs(x = NULL, y = "Log-return") +
  theme_minimal(base_size = 9)
ggsave(file.path(out_fig, "fig1_returns.png"), fig1, width = 10, height = 4.5, dpi = 300)

# Section 3.2 -- Skewness, kurtosis, Jarque-Bera, QQ-plots
ret_in_df <- as.data.frame(ret_in)
table2 <- data.frame(
  Stock = names(ret_in_df),
  Skewness = sapply(ret_in_df, skewness),
  Kurtosis = sapply(ret_in_df, kurtosis),
  JB_stat = sapply(ret_in_df, function(x) unname(jarque.bera.test(x)$statistic)),
  JB_pvalue = sapply(ret_in_df, function(x) unname(jarque.bera.test(x)$p.value))
)
write.csv(table2, file.path(out_tab, "table2_normality.csv"), row.names = FALSE)

qq_list <- lapply(tickers, function(tk) {
    ggplot(data.frame(x = as.numeric(ret_in[, tk])), aes(sample = x)) +
    stat_qq(size = 0.5, alpha = 0.6) + stat_qq_line(color = "red") +
    labs(title = tk, x = "Theoretical", y = "Sample") + theme_minimal(base_size = 8)
})
fig2 <- do.call(grid.arrange, c(qq_list, ncol = 5))
ggsave(file.path(out_fig, "fig2_qqplots.png"), fig2, width = 10, height = 4.5, dpi = 300)

# Section 3.3 -- Joint normality: Mardia's test
mardia_test <- function(X) {
  X <- as.matrix(X); n <- nrow(X); dd <- ncol(X)
  Xc <- sweep(X, 2, colMeans(X), "-")
  S <- (t(Xc) %*% Xc) / n
  D2mat <- Xc %*% solve(S) %*% t(Xc)
  b_d <- sum(D2mat^3) / n^2
  k_d <- sum(diag(D2mat)^2) / n
  df_b <- dd * (dd + 1) * (dd + 2) / 6
  pval_b <- 1 - pchisq(n * b_d / 6, df = df_b)
  z_k <- (k_d - dd * (dd + 2)) / sqrt(8 * dd * (dd + 2) / n)
  pval_k <- 2 * (1 - pnorm(abs(z_k)))
  list(b_d = b_d, skew_df = df_b, skew_pvalue = pval_b, k_d = k_d, kurt_pvalue = pval_k)
}
mardia_result <- mardia_test(ret_in)

# Section 4.1 -- Portfolio construction and loss estimation
initial_investment <- 1000
prices_full <- prices[paste0(in_sample_start, "/", oos_end)]
p0 <- as.numeric(prices_full[1, tickers])
shares <- initial_investment / p0
names(shares) <- tickers

V <- xts(as.numeric(coredata(prices_full) %*% shares), order.by = index(prices_full))
pct_loss <- na.omit(-diff(log(V)))
loss_in <- as.numeric(pct_loss[paste0(in_sample_start, "/", in_sample_end)])
loss_oos <- as.numeric(pct_loss[paste0(oos_start, "/", oos_end)])

alphas <- c(0.95, 0.99)

var_es_empirical <- function(losses, alpha) {
  VaR <- as.numeric(quantile(losses, probs = alpha, type = 7))
  c(VaR = VaR, ES = mean(losses[losses >= VaR]))
}
var_es_normal <- function(mu, sigma, alpha) {
  q <- qnorm(alpha)
  c(VaR = mu + sigma * q, ES = mu + sigma * dnorm(q) / (1 - alpha))
}
fit_t_mle <- function(x) {
  nll <- function(par) {
    mu <- par[1]; sigma <- exp(par[2]); nu <- exp(par[3]) + 2.01
    -sum(dt((x - mu) / sigma, df = nu, log = TRUE) - log(sigma))
  }
  opt <- optim(c(mu = mean(x), log_sigma = log(sd(x)), log_nu_shift = log(6 - 2.01)), nll, method = "BFGS")
  list(mu = unname(opt$par[1]), sigma = unname(exp(opt$par[2])), nu = unname(exp(opt$par[3]) + 2.01))
}
var_es_t <- function(fit, alpha, n_sim = 2e6) {
  VaR <- fit$mu + fit$sigma * qt(alpha, df = fit$nu)
  sim <- fit$mu + fit$sigma * rt(n_sim, df = fit$nu)
  c(VaR = VaR, ES = mean(sim[sim >= VaR]))
}

fit_normal <- list(mu = mean(loss_in), sigma = sd(loss_in))
fit_t <- fit_t_mle(loss_in)

var_es_long <- do.call(rbind, lapply(alphas, function(a) {
      emp <- var_es_empirical(loss_in, a); nor <- var_es_normal(fit_normal$mu, fit_normal$sigma, a); tmod <- var_es_t(fit_t, a)
      data.frame(Alpha = a, Method = c("Empirical", "Normal", "Student-t"),
        VaR = c(emp["VaR"], nor["VaR"], tmod["VaR"]), ES = c(emp["ES"], nor["ES"], tmod["ES"]))
}))
table3 <- data.frame(
  Method = c("Empirical", "Normal", "Student-t"),
  VaR_095_pct = 100 * sapply(c("Empirical","Normal","Student-t"), function(m) var_es_long$VaR[var_es_long$Alpha==0.95 & var_es_long$Method==m]),
  ES_095_pct = 100 * sapply(c("Empirical","Normal","Student-t"), function(m) var_es_long$ES[var_es_long$Alpha==0.95 & var_es_long$Method==m]),
  VaR_099_pct = 100 * sapply(c("Empirical","Normal","Student-t"), function(m) var_es_long$VaR[var_es_long$Alpha==0.99 & var_es_long$Method==m]),
  ES_099_pct = 100 * sapply(c("Empirical","Normal","Student-t"), function(m) var_es_long$ES[var_es_long$Alpha==0.99 & var_es_long$Method==m])
)
write.csv(table3, file.path(out_tab, "table3_var_es.csv"), row.names = FALSE)

x_grid <- seq(min(loss_in), max(loss_in), length.out = 400)
dens_df <- data.frame(x = rep(100 * x_grid, 2),
  y = c(dnorm(x_grid, fit_normal$mu, fit_normal$sigma),
    dt((x_grid - fit_t$mu) / fit_t$sigma, df = fit_t$nu) / fit_t$sigma) / 100,
  Model = rep(c("Normal", "Student-t"), each = length(x_grid)))
method_colors <- c(Empirical = "black", Normal = "#1b9e77", `Student-t` = "#d95f02")
VaR99 <- 100 * c(Empirical = var_es_empirical(loss_in, 0.99)["VaR"],
  Normal = var_es_normal(fit_normal$mu, fit_normal$sigma, 0.99)["VaR"],
  `Student-t` = var_es_t(fit_t, 0.99)["VaR"])
fig3 <- ggplot() +
  geom_histogram(data = data.frame(loss = 100 * loss_in), aes(x = loss, y = after_stat(density)),
  bins = 40, fill = "gray80", color = "white") +
  geom_line(data = dens_df, aes(x = x, y = y, color = Model), linewidth = 0.8) +
  geom_vline(xintercept = VaR99, linetype = "dashed",
  color = method_colors[c("Empirical", "Normal", "Student-t")], linewidth = 0.6) +
  scale_color_manual(values = method_colors[c("Normal", "Student-t")]) +
  labs(subtitle = "Dashed lines: 99% VaR", x = "Loss (% of portfolio value)", y = "Density", color = "Model") +
  theme_minimal(base_size = 10)
ggsave(file.path(out_fig, "fig3_lossdist.png"), fig3, width = 7, height = 4, dpi = 300)

# Section 4.2 -- Backtesting
kupiec_test <- function(violations, alpha) {
  Tn <- length(violations); N <- sum(violations); p <- 1 - alpha; phat <- N / Tn
  term1 <- if (N == 0) 0 else N * log(phat / p)
  term2 <- if (N == Tn) 0 else (Tn - N) * log((1 - phat) / (1 - p))
  LR <- 2 * (term1 + term2)
  list(N = N, expected_N = p * Tn, LR = LR, p_value = 1 - pchisq(LR, df = 1))
}
safe_term <- function(count, prob) { if (count == 0) return(0); if (prob <= 0) return(-Inf); count * log(prob) }
independence_test <- function(violations) {
  I <- as.numeric(violations); n <- length(I); I_lag <- I[-n]; I_cur <- I[-1]
  N00 <- sum(I_lag==0 & I_cur==0); N01 <- sum(I_lag==0 & I_cur==1)
  N10 <- sum(I_lag==1 & I_cur==0); N11 <- sum(I_lag==1 & I_cur==1)
  if ((N10+N11)==0 || (N00+N01)==0) return(list(LR_ind = NA, p_value = NA))
  pi01 <- N01/(N00+N01); pi11 <- N11/(N10+N11); pi <- (N01+N11)/(N00+N01+N10+N11)
  ll_u <- safe_term(N00,1-pi01)+safe_term(N01,pi01)+safe_term(N10,1-pi11)+safe_term(N11,pi11)
  ll_r <- safe_term(N00+N10,1-pi)+safe_term(N01+N11,pi)
  LR <- -2*(ll_r-ll_u)
  list(LR_ind = LR, p_value = 1 - pchisq(LR, df = 1))
}

backtest_rows <- list()
for (a in alphas) {
  VaR_emp <- var_es_empirical(loss_in, a)["VaR"]
  VaR_nor <- var_es_normal(fit_normal$mu, fit_normal$sigma, a)["VaR"]
  VaR_t <- fit_t$mu + fit_t$sigma * qt(a, df = fit_t$nu)
  for (r in list(list("Empirical", VaR_emp), list("Normal", VaR_nor), list("Student-t", VaR_t))) {
    VaR_val <- as.numeric(r[[2]])
    viol <- as.numeric(loss_oos >= VaR_val)
    kt <- kupiec_test(viol, a); it <- independence_test(viol)
    backtest_rows[[length(backtest_rows)+1]] <- data.frame(
      Method = r[[1]], Alpha = a, VaR_pct = round(100*VaR_val,3),
      Observed_N = kt$N, Expected_N = round(kt$expected_N,1),
      Kupiec_LR = round(kt$LR,3), Kupiec_p = round(kt$p_value,4),
      Indep_LR = round(it$LR_ind,3), Indep_p = round(it$p_value,4),
      Pass = ifelse(kt$p_value>0.05 & (is.na(it$p_value)|it$p_value>0.05), "Pass", "Fail"))
  }
}
table4 <- do.call(rbind, backtest_rows)
write.csv(table4, file.path(out_tab, "table4_backtest.csv"), row.names = FALSE)

# Section 5.1 -- Setup and fitting
pseudo_obs <- function(Xmat) apply(Xmat, 2, function(col) rank(col, ties.method = "average") / (length(col) + 1))
U <- pseudo_obs(as.matrix(ret_in))
d <- ncol(U)
pairs_idx <- combn(d, 2)

cor(ret_in[, "JPM"], ret_in[, "GS"], method = "pearson")
cor(ret_in[, "JPM"], ret_in[, "GS"], method = "kendall")
cor(ret_in[, "JPM"], ret_in[, "AAPL"], method = "pearson")
cor(ret_in[, "JPM"], ret_in[, "AAPL"], method = "kendall")

gauss_copula_logdens <- function(rho, U2) {
  z <- qnorm(U2); P <- matrix(rho,2,2); diag(P) <- 1
  Pinv <- solve(P); logdetP <- as.numeric(determinant(P, logarithm=TRUE)$modulus)
  -0.5*logdetP - 0.5*rowSums((z %*% (Pinv - diag(2))) * z)
}
gauss_copula_loglik <- function(rho, U2) sum(gauss_copula_logdens(rho, U2))
gauss_copula_dens <- function(rho, U2) exp(gauss_copula_logdens(rho, U2))

dmvt2_log <- function(Zmat, rho, nu) {
  P <- matrix(rho,2,2); diag(P) <- 1
  Pinv <- solve(P); logdetP <- as.numeric(determinant(P, logarithm=TRUE)$modulus)
  quad <- rowSums((Zmat %*% Pinv) * Zmat)
  lgamma((nu+2)/2) - lgamma(nu/2) - log(nu*pi) - 0.5*logdetP - ((nu+2)/2)*log(1+quad/nu)
}
t_copula_logdens <- function(rho, nu, U2) {
  x <- qt(U2, df = nu)
  dmvt2_log(x, rho, nu) - rowSums(dt(x, df = nu, log = TRUE))
}
t_copula_loglik <- function(rho, nu, U2) sum(t_copula_logdens(rho, nu, U2))
t_copula_dens <- function(rho, nu, U2) exp(t_copula_logdens(rho, nu, U2))

gumbel_cdf <- function(u1, u2, theta) exp(-((-log(u1))^theta + (-log(u2))^theta)^(1/theta))
clayton_cdf <- function(u1, u2, theta) pmax(u1^(-theta) + u2^(-theta) -1, 1e-12)^(-1/theta)
archimedean_dens <- function(cdf_fun, theta, U2, h = 1e-4) {
  u1 <- U2[,1]; u2 <- U2[,2]
  (cdf_fun(u1+h,u2+h,theta) - cdf_fun(u1+h,u2-h,theta) - cdf_fun(u1-h,u2+h,theta) + cdf_fun(u1-h,u2-h,theta)) / (4*h^2)
}
archimedean_loglik <- function(cdf_fun, theta, U2, h = 1e-4) sum(log(pmax(archimedean_dens(cdf_fun,theta,U2,h), 1e-300)))

composite_loglik_gauss <- function(rho) sum(apply(pairs_idx, 2, function(ix) gauss_copula_loglik(rho, U[,ix])))
composite_loglik_t <- function(par) sum(apply(pairs_idx, 2, function(ix)t_copula_loglik(par[1], par[2], U[,ix])))
composite_loglik_arch <- function(theta, cdf_fun) sum(apply(pairs_idx, 2, function(ix) archimedean_loglik(cdf_fun, theta, U[,ix])))

opt_gauss <- optimize(composite_loglik_gauss, interval = c(-0.99, 0.99), maximum = TRUE)
opt_t <- optim(c(rho = opt_gauss$maximum, nu = 8), function(p) -composite_loglik_t(p),
  method = "L-BFGS-B", lower = c(-0.99, 2.1), upper = c(0.99, 60))
opt_gumbel <- optimize(function(th) composite_loglik_arch(th, gumbel_cdf), interval = c(1.01, 10), maximum = TRUE)
opt_clayton <- optimize(function(th) composite_loglik_arch(th, clayton_cdf), interval = c(0.01, 10), maximum = TRUE)

table5 <- data.frame(
  Copula = c("Gauss", "t", "Gumbel", "Clayton"),
  Parameters = c(sprintf("rho=%.3f", opt_gauss$maximum),
    sprintf("rho=%.3f, df=%.2f", opt_t$par[1], opt_t$par[2]),
    sprintf("theta=%.3f", opt_gumbel$maximum), sprintf("theta=%.3f", opt_clayton$maximum)),
  LogLik = c(opt_gauss$objective, -opt_t$value, opt_gumbel$objective, opt_clayton$objective),
  NumPar = c(1, 2, 1, 1)
)
write.csv(table5, file.path(out_tab, "table5_copulas.csv"), row.names = FALSE)
best_copula <- table5$Copula[which.max(table5$LogLik)]

# Section 5.2 -- Tail dependence
lambda_gumbel_u <- 2 - 2^(1 / opt_gumbel$maximum)
lambda_clayton_l <- 2^(-1 / opt_clayton$maximum)

simulate_t_copula <- function(n_sim, rho, nu, dd = 2) {
  P <- matrix(rho, dd, dd); diag(P) <- 1; Lc <- chol(P)
  Zs <- matrix(rnorm(n_sim*dd), n_sim, dd) %*% Lc
  Wt <- nu / rchisq(n_sim, df = nu)
  pt(sqrt(Wt) * Zs, df = nu)
}
empirical_tail_dependence <- function(u1, u2, q_upper = 0.99, q_lower = 0.01) {
  c(lambda_u = sum(u1>q_upper & u2>q_upper)/sum(u1>q_upper),
    lambda_l = sum(u1<q_lower & u2<q_lower)/sum(u1<q_lower))
}
if (best_copula == "t") {
  Usim <- simulate_t_copula(1e6, opt_t$par[1], opt_t$par[2])
  sim_tail <- empirical_tail_dependence(Usim[,1], Usim[,2])
} else {
  sim_tail <- switch(best_copula, "Gauss" = c(lambda_u=0, lambda_l=0),
    "Gumbel" = c(lambda_u=lambda_gumbel_u, lambda_l=0),
    "Clayton" = c(lambda_u=0, lambda_l=lambda_clayton_l))
}

grid_seq <- seq(0.01, 0.99, length.out = 70)
grid_pts <- as.matrix(expand.grid(u1 = grid_seq, u2 = grid_seq))
copula_grid_df <- rbind(
  data.frame(grid_pts, density = gauss_copula_dens(opt_gauss$maximum, grid_pts), Copula = "Gauss"),
  data.frame(grid_pts, density = t_copula_dens(opt_t$par[1], opt_t$par[2], grid_pts), Copula = "t"),
  data.frame(grid_pts, density = archimedean_dens(gumbel_cdf, opt_gumbel$maximum, grid_pts), Copula = "Gumbel"),
  data.frame(grid_pts, density = archimedean_dens(clayton_cdf, opt_clayton$maximum, grid_pts), Copula = "Clayton")
)
copula_grid_df$Copula <- factor(copula_grid_df$Copula, levels = c("Gauss","t","Gumbel","Clayton"))
copula_grid_df$density <- pmin(copula_grid_df$density, quantile(copula_grid_df$density, 0.99, na.rm = TRUE))
real_pts <- data.frame(u1 = U[,1], u2 = U[,2])

fig4 <- ggplot(copula_grid_df, aes(u1, u2)) +
  geom_raster(aes(fill = density)) +
  geom_contour(aes(z = density), color = "white", alpha = 0.4, linewidth = 0.2) +
  geom_point(data = real_pts, aes(u1, u2), inherit.aes = FALSE, color = "black", alpha = 0.3, size = 0.4) +
  facet_wrap(~Copula, nrow = 2) +
  scale_fill_viridis_c() +
  labs(x = "U1", y = "U2", fill = "Density") +
  theme_minimal(base_size = 9)
ggsave(file.path(out_fig, "fig4_copulas.png"), fig4, width = 7.5, height = 7, dpi = 300)
