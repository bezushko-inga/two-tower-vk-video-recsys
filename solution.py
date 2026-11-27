from typing import Optional

import torch
import torch.nn.functional as F


def full_softmax_loss(
    user_emb: torch.Tensor, item_emb: torch.Tensor, pos_ids: torch.Tensor
) -> torch.Tensor:
    """Full softmax по всему каталогу.

    user_emb: [B, d], item_emb: [N, d] — эмбеддинги всех айтемов каталога, pos_ids: [B] — индекс позитива.

    L = mean_u [ -r(u, i+) + log sum_{j in I} exp r(u, j) ]
    """
    scores = user_emb @ item_emb.T
    pos_scores = scores[torch.arange(user_emb.shape[0], device=scores.device), pos_ids]

    loss = (-pos_scores + torch.logsumexp(scores, dim=1)).mean()

    return loss


def bce_loss(
    user_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor
) -> torch.Tensor:
    """Binary cross-entropy: позитив против K негативов пользователя.

    user_emb: [B, d], pos_emb: [B, d], neg_emb: [B, K, d] — свои K негативов у каждого пользователя.

    L = mean_u [ -log sigma(r(u, i+)) - sum_{k=1..K} log(1 - sigma(r(u, i_k-))) ]
    (по негативам — сумма, по пользователям — среднее)
    """
    pos_scores = (user_emb * pos_emb).sum(dim=1)
    neg_scores = (user_emb.unsqueeze(1) * neg_emb).sum(dim=2)

    loss = -(F.logsigmoid(pos_scores) + F.logsigmoid(-neg_scores).sum(dim=1)).mean()

    return loss


def bpr_loss(
    user_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor
) -> torch.Tensor:
    """Bayesian Personalized Ranking: каждая пара (позитив, негатив) пользователя.

    user_emb: [B, d], pos_emb: [B, d], neg_emb: [B, K, d].

    L = mean_u mean_k [ -log sigma(r(u, i+) - r(u, i_k-)) ]
    """
    pos_scores = (user_emb * pos_emb).sum(dim=1)
    neg_scores = (user_emb.unsqueeze(1) * neg_emb).sum(dim=2)

    loss = -(F.logsigmoid(pos_scores.unsqueeze(1) - neg_scores)).mean(dim=1).mean()

    return loss


def sampled_softmax_uniform_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_ids: torch.Tensor,
    neg_emb: torch.Tensor,
    neg_ids: torch.Tensor,
    negative_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sampled softmax с общими для всего батча негативами, просемплированными равномерно из каталога.

    user_emb: [B, d], pos_emb: [B, d], pos_ids: [B], neg_emb: [K, d], neg_ids: [K].

    L = mean_u [ -r(u, i+) + log( exp r(u, i+) + sum_{k: neg_ids[k] != pos_ids[u]} exp r(u, i_k-) ) ]

    Важно: негатив, совпавший с позитивом пользователя (accidental hit), из знаменателя исключается.
    """
    pos_scores = (user_emb * pos_emb).sum(dim=1)
    neg_scores = user_emb @ neg_emb.T

    mask = pos_ids.unsqueeze(1) == neg_ids
    neg_scores = neg_scores.masked_fill(mask, -torch.inf)

    loss = (
        -pos_scores
        + torch.logsumexp(
            torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1), dim=1
        )
    ).mean()

    return loss


def in_batch_softmax_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_ids: torch.Tensor,
    negative_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sampled softmax с in-batch негативами: негативы пользователя u — позитивы остальных пользователей батча.

    user_emb: [B, d], pos_emb: [B, d] (строка b — эмбеддинг позитива пользователя b), pos_ids: [B].

    L = mean_u [ -r(u, p_u) + log( exp r(u, p_u) + sum_{v != u, pos_ids[v] != pos_ids[u]} exp r(u, p_v) ) ]

    Важно: если в батче встречается тот же айтем, что и позитив пользователя u (в другой строке),
    он не считается негативом для u.
    """
    scores = user_emb @ pos_emb.T
    pos_scores = scores.diagonal()

    mask = pos_ids.unsqueeze(1) == pos_ids
    mask &= ~torch.eye(len(pos_ids), dtype=torch.bool, device=scores.device)
    scores = scores.masked_fill(mask, -torch.inf)

    loss = (-pos_scores + torch.logsumexp(scores, dim=1)).mean()

    return loss


def in_batch_logq_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_ids: torch.Tensor,
    log_q: torch.Tensor,
    negative_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-batch sampled softmax со стандартной logQ-коррекцией (Yi et al., 2019).

    log_q: [B] — log q(p_v), логарифм вероятности айтема p_v попасть в батч
    (доля айтема среди всех обучающих взаимодействий).

    Скорректированный логит: s(u, v) = r(u, p_v) - log q(p_v) — для ВСЕХ столбцов, включая позитив.
    L = mean_u [ -s(u, u) + log( exp s(u, u) + sum_{v != u, pos_ids[v] != pos_ids[u]} exp s(u, v) ) ]
    """
    scores = user_emb @ pos_emb.T - log_q
    pos_scores = scores.diagonal()

    mask = pos_ids.unsqueeze(1) == pos_ids
    mask &= ~torch.eye(len(pos_ids), dtype=torch.bool, device=scores.device)
    scores = scores.masked_fill(mask, -torch.inf)

    loss = (-pos_scores + torch.logsumexp(scores, dim=1)).mean()

    return loss


def corrected_logq_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    pos_ids: torch.Tensor,
    log_q: torch.Tensor,
    negative_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-batch sampled softmax с исправленной logQ-коррекцией.

    Khrylchenko et al. Correcting the LogQ Correction: Revisiting Sampled Softmax for Large-Scale Retrieval.
    RecSys 2025. https://arxiv.org/abs/2507.09331

    Негативы пользователя u: N(u) = {v : pos_ids[v] != pos_ids[u]}, n_u = |N(u)|.
    Позитив в знаменатель НЕ входит, логиты негативов корректируются на -log q:

        lse_u   = log sum_{v in N(u)} exp( r(u, p_v) - log q(p_v) )
        loss_u  = lse_u - r(u, p_u)
        P_u     = exp r(u, p_u) / ( exp r(u, p_u) + exp(lse_u) / n_u )
        w_u     = stop_gradient(1 - P_u)

        L = mean_{u: n_u > 0} [ w_u * loss_u ]

    Пользователи без негативов (n_u = 0) в среднее не входят.
    """
    scores = user_emb @ pos_emb.T
    pos_scores = scores.diagonal()
    neg_scores = scores - log_q

    mask = pos_ids.unsqueeze(1) == pos_ids
    neg_scores = neg_scores.masked_fill(mask, -torch.inf)

    n_u = (~mask).sum(dim=1)
    valid = n_u > 0

    if not valid.any():
        return 0 * scores.sum()

    lse_u = torch.logsumexp(neg_scores[valid], dim=1)

    loss_u = lse_u - pos_scores[valid]
    P_u = torch.sigmoid(-loss_u + torch.log(n_u[valid]))
    w_u = (1 - P_u).detach()

    loss = (w_u * loss_u).mean()

    return loss
