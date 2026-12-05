import torch
import torch.nn as nn
import torch.nn.functional as F


class Criterion(nn.Module):
    def __init__(
            self,
            tau=0.2,
            pos_jaccard_thr=0.0,
            eps=1e-8,
    ):
        super(Criterion, self).__init__()
        self.tau = float(tau)
        self.pos_jaccard_thr = float(pos_jaccard_thr)
        self.eps = float(eps)

    def _jaccard_similarity(
            self,
            labels: torch.Tensor,
            labels2: torch.Tensor = None,
    ) -> torch.Tensor:
        labels = (labels > 0).float()
        labels2 = labels if labels2 is None else (labels2 > 0).float()

        inter = labels @ labels2.t()
        card1 = labels.sum(dim=1, keepdim=True)
        card2 = labels2.sum(dim=1, keepdim=True).t()
        union = card1 + card2 - inter

        return inter / union.clamp_min(self.eps)

    def _loss_from_logits(
            self,
            logits,
            labels,
            labels2=None,
            label_sim=None,
            remove_diag=False,
            negative_relax=None,
            negative_relax_gamma=0.0,
    ):
        if logits.size(0) == 0:
            return logits.sum() * 0.0

        if labels2 is None:
            labels2 = labels

        if label_sim is not None:
            weights = label_sim.to(device=logits.device, dtype=logits.dtype)
        else:
            weights = self._jaccard_similarity(labels, labels2).to(
                device=logits.device,
                dtype=logits.dtype,
            )

        pos_mask = weights > self.pos_jaccard_thr

        if remove_diag and logits.size(0) == logits.size(1):
            eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
            pos_mask = pos_mask & (~eye)
            weights = weights.masked_fill(eye, 0.0)
            logits = logits.masked_fill(eye, -1e4)

        gamma = float(negative_relax_gamma)
        if negative_relax is not None and gamma > 0.0:
            pair_rel = negative_relax.to(device=logits.device, dtype=logits.dtype).clamp(
                min=self.eps, max=1.0
            )
            neg_mask = ~pos_mask
            if remove_diag and logits.size(0) == logits.size(1):
                eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
                neg_mask = neg_mask & (~eye)
            logits = torch.where(
                neg_mask,
                logits + gamma * torch.log(pair_rel),
                logits,
            )

        valid = pos_mask.any(dim=1)
        if not valid.any():
            return logits.sum() * 0.0

        base_weights = weights * pos_mask.to(weights.dtype)

        base_weights = base_weights / base_weights.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(self.eps)

        weights = base_weights
        weights = weights * pos_mask.to(weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(self.eps)

        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        row_loss = -(weights * log_prob).sum(dim=1)

        return row_loss[valid].mean()

    def forward_from_logits(
            self,
            logits,
            labels,
            labels2=None,
            label_sim=None,
            remove_diag=False,
            negative_relax=None,
            negative_relax_gamma=0.0,
    ):
        return self._loss_from_logits(
            logits=logits,
            labels=labels,
            labels2=labels2,
            label_sim=label_sim,
            remove_diag=remove_diag,
            negative_relax=negative_relax,
            negative_relax_gamma=negative_relax_gamma,
        )

    def forward(
            self,
            feats,
            labels,
            feat2=None,
            label_sim=None,
            labels2=None,
    ):
        if feats.size(0) == 0:
            return feats.sum() * 0.0

        if feat2 is None:
            feat2 = feats
            labels2 = labels
            remove_diag = True
        else:
            if labels2 is None:
                labels2 = labels
            remove_diag = False

        q = F.normalize(feats, p=2, dim=1)
        k = F.normalize(feat2, p=2, dim=1)

        sim = q @ k.t()
        logits = sim / max(self.tau, self.eps)

        return self._loss_from_logits(
            logits=logits,
            labels=labels,
            labels2=labels2,
            label_sim=label_sim,
            remove_diag=remove_diag,
        )
