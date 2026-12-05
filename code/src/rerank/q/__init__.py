"""LayaRanker-Q: a frozen reranker plus a candidate-aware hurdle decision head (proposal.md).

    store     cached pair vectors + raw scores, grouped into pools (training pools, eval pools, subpools)
    head      QHead: projection -> candidate attention / pooled FFN -> hurdle outputs (alpha, beta, a)
    losses    labels-only, distillation and RLCD objectives
    train     training, seldev selection, export of head outputs
    teachers  Laya / Laya Typed Decisions scored in their native typed-question format
    decide    probabilities, post-hoc intercepts, return policies (CPU, shared by Torch and the Mac)
    report    metrics, pre-registered tests, tables and figures (CPU)
"""
