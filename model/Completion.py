import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageTextCompleter(nn.Module):
    def __init__(
            self,
            feature_dim: int,
            latent_dim: Optional[int] = None,
            init_scale: float = 0.02,
            log_sigma_init: float = 0.0,
            log_sigma_min: float = -6.0,
            log_sigma_max: float = 2.0,
            output_normalize: bool = False,
            eps: float = 1e-6,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim or max(1, feature_dim // 2))
        self.log_sigma_min = float(log_sigma_min)
        self.log_sigma_max = float(log_sigma_max)
        self.output_normalize = bool(output_normalize)
        self.eps = float(eps)

        self.W = nn.ParameterDict({
            "image": nn.Parameter(torch.randn(self.feature_dim, self.latent_dim) * init_scale),
            "text": nn.Parameter(torch.randn(self.feature_dim, self.latent_dim) * init_scale),
        })
        self.mu = nn.ParameterDict({
            "image": nn.Parameter(torch.zeros(self.feature_dim)),
            "text": nn.Parameter(torch.zeros(self.feature_dim)),
        })
        self.log_sigma = nn.ParameterDict({
            "image": nn.Parameter(torch.full((1,), float(log_sigma_init))),
            "text": nn.Parameter(torch.full((1,), float(log_sigma_init))),
        })

    @property
    def modality_keys(self):
        return ("image", "text")

    def _clamped_log_sigma(self, key: str) -> torch.Tensor:
        return self.log_sigma[key].clamp(self.log_sigma_min, self.log_sigma_max)

    def _sigma2(self, key: str) -> torch.Tensor:
        return torch.exp(2.0 * self._clamped_log_sigma(key)).clamp_min(self.eps)

    def infer_posterior(self, z_obs: Dict[str, Optional[torch.Tensor]], return_cov: bool = False) -> Tuple[
        torch.Tensor, Optional[torch.Tensor]]:
        first = next(v for v in z_obs.values() if v is not None)
        batch_size = first.size(0)
        device = first.device
        dtype = first.dtype

        eye = torch.eye(self.latent_dim, device=device, dtype=dtype)
        v_inv = eye.clone()
        for key in self.modality_keys:
            z = z_obs.get(key, None)
            if z is None:
                continue
            W = self.W[key].to(device=device, dtype=dtype)
            v_inv = v_inv + (W.t() @ W) / self._sigma2(key).to(device=device, dtype=dtype)

        jitter = self.eps * eye
        system = v_inv + jitter

        rhs = torch.zeros(batch_size, self.latent_dim, device=device, dtype=dtype)
        for key in self.modality_keys:
            z = z_obs.get(key, None)
            if z is None:
                continue
            W = self.W[key].to(device=device, dtype=dtype)
            mu = self.mu[key].to(device=device, dtype=dtype)
            residual = z - mu.unsqueeze(0)
            rhs = rhs + (residual @ W) / self._sigma2(key).to(device=device, dtype=dtype)

        try:
            chol = torch.linalg.cholesky(system)
            mean = torch.cholesky_solve(rhs.t(), chol).t()
            V = torch.cholesky_inverse(chol) if return_cov else None
        except RuntimeError:
            V_full = torch.linalg.pinv(system)
            mean = rhs @ V_full.t()
            V = V_full if return_cov else None
        return mean, V

    def reconstruct(self, beta_mean: torch.Tensor, key: str) -> torch.Tensor:
        out = beta_mean @ self.W[key].t() + self.mu[key].unsqueeze(0)
        if self.output_normalize:
            out = F.normalize(out, dim=-1)
        return out

    def sample_reconstruct(
            self,
            z_obs: Dict[str, Optional[torch.Tensor]],
            target_key: str,
            num_samples: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if target_key not in self.modality_keys:
            raise ValueError(f"Unknown target_key: {target_key}")
        if int(num_samples) <= 0:
            raise ValueError("num_samples must be positive")

        beta_mean, V = self.infer_posterior(z_obs, return_cov=True)
        if V is None:
            raise RuntimeError("infer_posterior(return_cov=True) did not return covariance")

        device = beta_mean.device
        dtype = beta_mean.dtype
        eye = torch.eye(V.size(0), device=device, dtype=dtype)
        V = V.to(device=device, dtype=dtype)

        try:
            chol = torch.linalg.cholesky(V + self.eps * eye)
        except RuntimeError:
            eigvals, eigvecs = torch.linalg.eigh(V)
            eigvals = eigvals.clamp_min(self.eps)
            chol = eigvecs @ torch.diag(torch.sqrt(eigvals))

        eps = torch.randn(
            int(num_samples),
            beta_mean.size(0),
            beta_mean.size(1),
            device=device,
            dtype=dtype,
        )
        beta_samples = beta_mean.unsqueeze(0) + torch.matmul(eps, chol.t())
        feat_samples = beta_samples @ self.W[target_key].t() + self.mu[target_key].view(1, 1, -1)
        if self.output_normalize:
            feat_samples = F.normalize(feat_samples, dim=-1)
        return feat_samples, beta_mean, V

    def impute_pair(
            self,
            image_feat: torch.Tensor,
            text_feat: torch.Tensor,
            image_exists: torch.Tensor,
            text_exists: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        image_final = image_feat.clone()
        text_final = text_feat.clone()
        info: Dict[str, torch.Tensor] = {}

        only_text = (~image_exists) & text_exists
        only_image = image_exists & (~text_exists)

        if only_text.any():
            beta, _ = self.infer_posterior({"image": None, "text": text_feat[only_text]})
            image_final[only_text] = self.reconstruct(beta, "image")
            info["real_t2i_count"] = only_text.sum().detach()
            info["real_t2i_beta_norm"] = beta.norm(dim=-1).mean().detach()

        if only_image.any():
            beta, _ = self.infer_posterior({"image": image_feat[only_image], "text": None})
            text_final[only_image] = self.reconstruct(beta, "text")
            info["real_i2t_count"] = only_image.sum().detach()
            info["real_i2t_beta_norm"] = beta.norm(dim=-1).mean().detach()

        return image_final, text_final, info

    def nll_loss(
            self,
            full_feats: Dict[str, torch.Tensor],
            beta_mean: torch.Tensor,
            modality_keys=("image", "text"),
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = beta_mean.new_tensor(0.0)
        loss_dict: Dict[str, float] = {}
        for key in modality_keys:
            target = full_feats[key]
            recon = self.reconstruct(beta_mean, key)
            sigma2 = self._sigma2(key).to(device=target.device, dtype=target.dtype)
            nll = ((target - recon).pow(2) / (2.0 * sigma2)) + 0.5 * torch.log(2.0 * math.pi * sigma2)
            loss = nll.mean()
            total = total + loss
            loss_dict[key] = float(loss.detach().item())
        return total, loss_dict

    def synthetic_completion_nll(
            self,
            image_feat: torch.Tensor,
            text_feat: torch.Tensor,
            complete_mask: torch.Tensor,
            detach_features: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if (complete_mask is None) or (not complete_mask.any()):
            zero = image_feat.new_tensor(0.0)
            return zero, {}

        img = image_feat[complete_mask]
        txt = text_feat[complete_mask]
        if detach_features:
            img = img.detach()
            txt = txt.detach()

        n = img.size(0)
        hide_image = torch.rand(n, device=img.device) < 0.5
        total_nll = img.new_tensor(0.0)
        stats: Dict[str, float] = {}

        if hide_image.any():
            beta, _ = self.infer_posterior({"image": None, "text": txt[hide_image]})
            full = {"image": img[hide_image], "text": txt[hide_image]}
            nll, _ = self.nll_loss(full, beta, self.modality_keys)
            total_nll = total_nll + nll
            stats["syn_t2i_nll"] = float(nll.detach().item())
            stats["syn_t2i_count"] = float(hide_image.sum().detach().item())

        hide_text = ~hide_image
        if hide_text.any():
            beta, _ = self.infer_posterior({"image": img[hide_text], "text": None})
            full = {"image": img[hide_text], "text": txt[hide_text]}
            nll, _ = self.nll_loss(full, beta, self.modality_keys)
            total_nll = total_nll + nll
            stats["syn_i2t_nll"] = float(nll.detach().item())
            stats["syn_i2t_count"] = float(hide_text.sum().detach().item())

        return total_nll, stats

    def synthetic_completion_losses(
            self,
            image_feat: torch.Tensor,
            text_feat: torch.Tensor,
            complete_mask: torch.Tensor,
            detach_features: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        nll, stats = self.synthetic_completion_nll(
            image_feat=image_feat,
            text_feat=text_feat,
            complete_mask=complete_mask,
            detach_features=detach_features,
        )
        return nll, image_feat.new_tensor(0.0), stats

    def observed_nll_loss(
            self,
            image_feat: torch.Tensor,
            text_feat: torch.Tensor,
            image_exists: torch.Tensor,
            text_exists: torch.Tensor,
            detach_features: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = image_feat.new_tensor(0.0)
        stats: Dict[str, float] = {}

        only_text = (~image_exists) & text_exists
        only_image = image_exists & (~text_exists)

        if only_text.any():
            txt = text_feat[only_text].detach() if detach_features else text_feat[only_text]
            beta, _ = self.infer_posterior({"image": None, "text": txt})
            nll, _ = self.nll_loss({"text": txt}, beta, ("text",))
            total = total + nll
            stats["real_text_nll"] = float(nll.detach().item())

        if only_image.any():
            img = image_feat[only_image].detach() if detach_features else image_feat[only_image]
            beta, _ = self.infer_posterior({"image": img, "text": None})
            nll, _ = self.nll_loss({"image": img}, beta, ("image",))
            total = total + nll
            stats["real_image_nll"] = float(nll.detach().item())

        return total, stats
