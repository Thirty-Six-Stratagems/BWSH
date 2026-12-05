from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CompletePairMemoryBank(nn.Module):
    def __init__(self, bank_size: int, feat_dim: int, num_classes: int):
        super().__init__()
        self.bank_size = int(bank_size)
        self.feat_dim = int(feat_dim)
        self.num_classes = int(num_classes)

        self.register_buffer("u_bank", torch.zeros(self.bank_size, self.feat_dim))
        self.register_buffer("g_bank", torch.zeros(self.bank_size, self.feat_dim))
        self.register_buffer("gap_bank", torch.zeros(self.bank_size))
        self.register_buffer("y_bank", torch.zeros(self.bank_size, self.num_classes))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("size", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def reset(self) -> None:
        self.ptr.zero_()
        self.size.zero_()

    @torch.no_grad()
    def enqueue(
            self,
            u: torch.Tensor,
            g: torch.Tensor,
            gap: torch.Tensor,
            y: torch.Tensor,
    ) -> None:
        if u is None or u.numel() == 0:
            return

        u = F.normalize(u.detach(), dim=-1)
        g = F.normalize(g.detach(), dim=-1)
        gap = gap.detach().reshape(-1)
        y = y.detach().float()

        n = int(u.size(0))
        if n <= 0:
            return

        if n >= self.bank_size:
            self.u_bank.copy_(u[-self.bank_size:])
            self.g_bank.copy_(g[-self.bank_size:])
            self.gap_bank.copy_(gap[-self.bank_size:])
            self.y_bank.copy_(y[-self.bank_size:])
            self.ptr.zero_()
            self.size.fill_(self.bank_size)
            return

        ptr = int(self.ptr.item())
        end = ptr + n
        if end <= self.bank_size:
            self.u_bank[ptr:end] = u
            self.g_bank[ptr:end] = g
            self.gap_bank[ptr:end] = gap
            self.y_bank[ptr:end] = y
        else:
            first = self.bank_size - ptr
            self.u_bank[ptr:] = u[:first]
            self.g_bank[ptr:] = g[:first]
            self.gap_bank[ptr:] = gap[:first]
            self.y_bank[ptr:] = y[:first]
            tail = end - self.bank_size
            self.u_bank[:tail] = u[first:]
            self.g_bank[:tail] = g[first:]
            self.gap_bank[:tail] = gap[first:]
            self.y_bank[:tail] = y[first:]

        self.ptr[0] = end % self.bank_size
        self.size[0] = min(self.bank_size, int(self.size.item()) + n)

    def get(
            self,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        n = int(self.size.item())
        if n == 0:
            return None, None, None, None
        return self.u_bank[:n], self.g_bank[:n], self.gap_bank[:n], self.y_bank[:n]


def agreement_discrepancy(
        image_feat: torch.Tensor,
        text_feat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image_feat = F.normalize(image_feat, dim=-1)
    text_feat = F.normalize(text_feat, dim=-1)
    difference = image_feat - text_feat
    agreement = F.normalize(image_feat + text_feat, dim=-1)
    discrepancy = F.normalize(difference, dim=-1)
    gap = difference.norm(dim=-1)
    return agreement, discrepancy, gap


def label_jaccard(y_a: torch.Tensor, y_b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y_a = (y_a > 0).float()
    y_b = (y_b > 0).float()
    inter = y_a @ y_b.t()
    union = y_a.sum(dim=1, keepdim=True) + y_b.sum(dim=1).unsqueeze(0) - inter
    return inter / union.clamp_min(eps)


def geodesic_rbf(
        a: torch.Tensor,
        b: torch.Tensor,
        sigma: float = 0.5,
        eps: float = 1e-6,
) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    cos = (a @ b.t()).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos)
    sigma = max(float(sigma), eps)
    return torch.exp(-(theta * theta) / (2.0 * sigma * sigma))


def scalar_rbf(a: torch.Tensor, b: torch.Tensor, sigma: float = 0.25, eps: float = 1e-8) -> torch.Tensor:
    a = a.reshape(-1, 1)
    b = b.reshape(1, -1)
    sigma = max(float(sigma), eps)
    return torch.exp(-((a - b) ** 2) / (2.0 * sigma * sigma))


def semantic_kernel(
        y_a: torch.Tensor,
        y_b: torch.Tensor,
        label_weight: float,
        eps: float = 1e-6,
) -> torch.Tensor:
    weight = min(max(float(label_weight), 0.0), 1.0)
    if weight <= 0.0:
        return y_a.new_ones((y_a.size(0), y_b.size(0)))
    similarity = label_jaccard(y_a, y_b, eps=eps)
    return (1.0 - weight) + weight * similarity


def _normalize_weights(
        weights: Optional[torch.Tensor],
        size: int,
        like: torch.Tensor,
        eps: float,
) -> torch.Tensor:
    if weights is None:
        return like.new_full((size,), 1.0 / max(size, 1))
    weights = weights.to(device=like.device, dtype=like.dtype).reshape(-1).clamp_min(0.0)
    return weights / weights.sum().clamp_min(eps)


def _kernel_expectation(
        kernel: torch.Tensor,
        row_weights: torch.Tensor,
        col_weights: torch.Tensor,
) -> torch.Tensor:
    return (kernel * row_weights[:, None] * col_weights[None, :]).sum()


def mdm_gke_from_kernels(
        k_ss: torch.Tensor,
        k_rr: torch.Tensor,
        k_sr: torch.Tensor,
        src_weights: Optional[torch.Tensor] = None,
        ref_weights: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
) -> torch.Tensor:
    """Biased geodesic kernel energy from MDM Eq. 9.

    Diagonal terms are intentionally retained. Besides matching the paper, the
    biased estimator is non-negative up to floating-point error, which avoids
    zero-gradient regions caused by clamping a negative unbiased estimate
    before the square root.
    """
    src_w = _normalize_weights(src_weights, k_ss.size(0), k_ss, eps)
    ref_w = _normalize_weights(ref_weights, k_rr.size(0), k_rr, eps)
    mmd2 = (
            _kernel_expectation(k_ss, src_w, src_w)
            + _kernel_expectation(k_rr, ref_w, ref_w)
            - 2.0 * _kernel_expectation(k_sr, src_w, ref_w)
    )
    return torch.sqrt(mmd2.clamp_min(0.0) + eps)


def conditional_geodesic_gke(
        src: torch.Tensor,
        ref: torch.Tensor,
        src_labels: torch.Tensor,
        ref_labels: torch.Tensor,
        sigma: float = 0.5,
        label_weight: float = 0.5,
        src_weights: Optional[torch.Tensor] = None,
        ref_weights: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
) -> torch.Tensor:
    k_ss = geodesic_rbf(src, src, sigma=sigma) * semantic_kernel(
        src_labels, src_labels, label_weight
    )
    k_rr = geodesic_rbf(ref, ref, sigma=sigma) * semantic_kernel(
        ref_labels, ref_labels, label_weight
    )
    k_sr = geodesic_rbf(src, ref, sigma=sigma) * semantic_kernel(
        src_labels, ref_labels, label_weight
    )
    return mdm_gke_from_kernels(
        k_ss,
        k_rr,
        k_sr,
        src_weights=src_weights,
        ref_weights=ref_weights,
        eps=eps,
    )


def conditional_scalar_gke(
        src: torch.Tensor,
        ref: torch.Tensor,
        src_labels: torch.Tensor,
        ref_labels: torch.Tensor,
        sigma: float = 0.25,
        label_weight: float = 0.5,
        eps: float = 1e-8,
) -> torch.Tensor:
    k_ss = scalar_rbf(src, src, sigma=sigma) * semantic_kernel(
        src_labels, src_labels, label_weight
    )
    k_rr = scalar_rbf(ref, ref, sigma=sigma) * semantic_kernel(
        ref_labels, ref_labels, label_weight
    )
    k_sr = scalar_rbf(src, ref, sigma=sigma) * semantic_kernel(
        src_labels, ref_labels, label_weight
    )
    return mdm_gke_from_kernels(k_ss, k_rr, k_sr, eps=eps)


class SDCLoss(nn.Module):
    def __init__(
            self,
            feat_dim: int,
            num_classes: int,
            bank_size: int = 1024,
            min_bank_size: int = 64,
            reference_size: int = 256,
            sigma_u: float = 0.5,
            sigma_g: float = 0.5,
            sigma_gap: float = 0.25,
            lambda_g: float = 1.0,
            lambda_gap: float = 0.25,
            label_weight: float = 0.5,
            detach_observed: bool = True,
            eps: float = 1e-8,
    ):
        super().__init__()
        self.bank = CompletePairMemoryBank(
            bank_size=bank_size,
            feat_dim=feat_dim,
            num_classes=num_classes,
        )
        self.feat_dim = int(feat_dim)
        self.num_classes = int(num_classes)
        self.min_bank_size = int(min_bank_size)
        self.reference_size = max(0, int(reference_size))
        self.sigma_u = float(sigma_u)
        self.sigma_g = float(sigma_g)
        self.sigma_gap = float(sigma_gap)
        self.lambda_g = float(lambda_g)
        self.lambda_gap = float(lambda_gap)
        self.label_weight = float(label_weight)
        self.detach_observed = bool(detach_observed)
        self.eps = float(eps)

    @torch.no_grad()
    def reset_bank(self) -> None:
        self.bank.reset()

    def _sample_reference(
            self,
            u_bank: torch.Tensor,
            g_bank: torch.Tensor,
            gap_bank: torch.Tensor,
            y_bank: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bank_n = int(u_bank.size(0))
        if self.reference_size <= 0 or bank_n <= self.reference_size:
            return u_bank, g_bank, gap_bank, y_bank

        idx = torch.randperm(bank_n, device=u_bank.device)[:self.reference_size]
        return u_bank[idx], g_bank[idx], gap_bank[idx], y_bank[idx]

    def _completion_pair_from_image(
            self,
            image_feat: torch.Tensor,
            completer,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = image_feat.detach() if self.detach_observed else image_feat
        beta, _ = completer.infer_posterior({"image": obs, "text": None})
        text_hat = completer.reconstruct(beta, "text")
        return obs, text_hat

    def _completion_pair_from_text(
            self,
            text_feat: torch.Tensor,
            completer,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = text_feat.detach() if self.detach_observed else text_feat
        beta, _ = completer.infer_posterior({"image": None, "text": obs})
        image_hat = completer.reconstruct(beta, "image")
        return image_hat, obs

    def _direction_loss(
            self,
            comp_image: torch.Tensor,
            comp_text: torch.Tensor,
            query_labels: torch.Tensor,
            u_ref: torch.Tensor,
            g_ref: torch.Tensor,
            gap_ref: torch.Tensor,
            y_ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_comp, g_comp, gap_comp = agreement_discrepancy(comp_image, comp_text)

        loss_u = conditional_geodesic_gke(
            u_comp,
            u_ref,
            query_labels,
            y_ref,
            sigma=self.sigma_u,
            label_weight=self.label_weight,
            eps=self.eps,
        )

        # A tiny normalized difference has an unstable direction. Downweight it
        # for directional GKE while the separate gap loss still penalizes
        # cross-modal collapse.
        gap_confidence = (gap_comp.detach() / (gap_comp.detach() + 0.1)).clamp_min(0.05)
        ref_gap_confidence = (gap_ref.detach() / (gap_ref.detach() + 0.1)).clamp_min(0.05)
        loss_g = conditional_geodesic_gke(
            g_comp,
            g_ref,
            query_labels,
            y_ref,
            sigma=self.sigma_g,
            label_weight=self.label_weight,
            src_weights=gap_confidence,
            ref_weights=ref_gap_confidence,
            eps=self.eps,
        )
        loss_gap = conditional_scalar_gke(
            gap_comp,
            gap_ref,
            query_labels,
            y_ref,
            sigma=self.sigma_gap,
            label_weight=self.label_weight,
            eps=self.eps,
        )
        total = loss_u + loss_g
        # total = loss_u + loss_g + self.lambda_gap * loss_gap
        return total, loss_u, loss_g, loss_gap

    def forward(
            self,
            image_feat: torch.Tensor,
            text_feat: torch.Tensor,
            labels: torch.Tensor,
            image_exists: torch.Tensor,
            text_exists: torch.Tensor,
            completer,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zero = image_feat.new_tensor(0.0)
        stats: Dict[str, torch.Tensor] = {}

        if completer is None:
            stats["sda_bank_size"] = image_feat.new_tensor(float(int(self.bank.size.item())))
            return zero, stats

        image_exists = image_exists.bool()
        text_exists = text_exists.bool()
        labels = labels.float()

        complete_mask = image_exists & text_exists
        i2t_mask = image_exists & (~text_exists)
        t2i_mask = (~image_exists) & text_exists

        if complete_mask.any():
            with torch.no_grad():
                image_complete = image_feat[complete_mask].detach()
                text_complete = text_feat[complete_mask].detach()
                label_complete = labels[complete_mask].detach()
                u_complete, g_complete, gap_complete = agreement_discrepancy(
                    image_complete,
                    text_complete,
                )
                self.bank.enqueue(u_complete, g_complete, gap_complete, label_complete)

        u_bank, g_bank, gap_bank, y_bank = self.bank.get()
        bank_size = 0 if u_bank is None else int(u_bank.size(0))
        stats["sda_bank_size"] = image_feat.new_tensor(float(bank_size))
        if u_bank is None or bank_size < self.min_bank_size:
            stats["sda_loss"] = zero.detach()
            return zero, stats

        u_ref, g_ref, gap_ref, y_ref = self._sample_reference(
            u_bank,
            g_bank,
            gap_bank,
            y_bank,
        )
        stats["sda_reference_size"] = image_feat.new_tensor(float(int(u_ref.size(0))))
        stats["sda_reference_gap_mean"] = gap_ref.mean().detach()

        total = zero
        terms = 0

        if i2t_mask.any():
            comp_image, comp_text = self._completion_pair_from_image(
                image_feat[i2t_mask],
                completer,
            )
            direction_total, loss_u, loss_g, loss_gap = self._direction_loss(
                comp_image,
                comp_text,
                labels[i2t_mask],
                u_ref,
                g_ref,
                gap_ref,
                y_ref,
            )
            total = total + direction_total
            terms += 1
            stats["sda_i2t_u"] = loss_u.detach()
            stats["sda_i2t_g"] = loss_g.detach()
            stats["sda_i2t_gap"] = loss_gap.detach()
            stats["sda_i2t_count"] = image_feat.new_tensor(float(int(i2t_mask.sum().item())))

        if t2i_mask.any():
            comp_image, comp_text = self._completion_pair_from_text(
                text_feat[t2i_mask],
                completer,
            )
            direction_total, loss_u, loss_g, loss_gap = self._direction_loss(
                comp_image,
                comp_text,
                labels[t2i_mask],
                u_ref,
                g_ref,
                gap_ref,
                y_ref,
            )
            total = total + direction_total
            terms += 1
            stats["sda_t2i_u"] = loss_u.detach()
            stats["sda_t2i_g"] = loss_g.detach()
            stats["sda_t2i_gap"] = loss_gap.detach()
            stats["sda_t2i_count"] = image_feat.new_tensor(float(int(t2i_mask.sum().item())))

        if terms == 0:
            stats["sda_loss"] = zero.detach()
            return zero, stats

        loss = total / float(terms)
        stats["sda_loss"] = loss.detach()
        return loss, stats
