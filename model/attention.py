"""The scRelate mapping operator, shared by the three applications."""
import torch


def attention(Q, K, tau, scale=1.0, mask=None, antisymmetric=False, top_k=None):
    """Row-stochastic map between sources and targets:  A = softmax(Q K^T / (scale * tau)).

    Q      (n_sources, d)  queries, one per source element
    K      (n_targets, d)  keys, one per target element
    tau                    temperature: how broadly a source spreads its attention over targets
    scale                  sqrt(d) for free-length queries and keys (gene-to-grid map);
                           1 for unit-length queries and keys (the other two maps)
    Row i of A is a probability distribution over the targets of source i.

    The applications differ in what Q and K encode and in three small options:
      mask           (n_sources, n_targets) bool; a source may attend only to targets where it is True
                     (trajectory: adjacent populations)
      antisymmetric  score of i -> j minus score of j -> i, for maps of a set onto itself
                     (trajectory: net lead-lag between two populations)
      top_k          each source keeps only its k best-scoring targets
                     (deconvolution: the ten most similar reference mixtures)
    """
    scores = Q @ K.T / scale
    if antisymmetric:
        scores = scores - scores.T
    scores = scores / tau
    if top_k is not None and top_k < scores.shape[1]:
        kth_best = scores.topk(top_k, dim=1).values[:, -1:]
        scores = scores.masked_fill(scores < kth_best, float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=1)
