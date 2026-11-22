# CPU implementation of the two-sided ridge baseline in Ahlmann-Eltze et al.
# profiles.tsv contains mean log-expression with genes in rows and the control
# followed by training perturbations in columns. No held-out expression is used.
profiles <- as.matrix(read.delim(
  "profiles.tsv", row.names = 1, check.names = FALSE, na.strings = NULL,
  colClasses = "character"
))
storage.mode(profiles) <- "double"
hvg <- readLines("hvg.txt")
targets <- readLines("targets.txt")
train <- colnames(profiles)[-1L]
response <- profiles[hvg, , drop = FALSE]

rank <- min(10L, length(hvg) - 1L, ncol(response))
if (rank < 1L) stop("Linear needs at least two measured genes")
pca <- prcomp(response, center = TRUE, scale. = FALSE, rank. = rank)
genes <- pca$x
target_scores <- predict(pca, newdata = profiles[c(train, targets), , drop = FALSE])
# The control is a training condition with an all-zero perturbation embedding.
design <- rbind(rep(0, rank), target_scores[train, , drop = FALSE])
intercept <- rowMeans(response)
centered <- response - intercept
penalty <- diag(0.1, rank)
left <- solve(crossprod(genes) + penalty, crossprod(genes, centered))
weights <- t(solve(crossprod(design) + penalty, crossprod(design, t(left))))
pred <- genes %*% weights %*% t(target_scores[targets, , drop = FALSE]) + intercept

write.table(pred, "predictions.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
saveRDS(list(pca = pca, weights = weights, intercept = intercept,
             target_scores = target_scores, train = train, ridge = 0.1),
        "model.rds")
