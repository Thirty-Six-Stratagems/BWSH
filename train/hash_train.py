import os
import time
import scipy.io as scio
import torch
from prefetch_generator import BackgroundGenerator
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset.dataloader import dataloader
from model.Completion import ImageTextCompleter
from model.hash_model import BWSH
from model.Alignment import SDCLoss
from model.clip.optimization import BertAdam
from train.base import TrainBase
from utils.Loss import Criterion
from utils.calc_utils import calc_map_k_matrix as calc_map_k

CLIP_WEIGHT_DECAY = 0.2
HASH_WEIGHT_DECAY = 0.01
COMP_WEIGHT_DECAY = 0.0
COMP_LR = 5e-4
COMP_WARMUP_EPOCHS = 5
COMP_WARMUP_LR = 1e-3
COMP_LOG_SIGMA_INIT = 0.0
COMP_LOG_SIGMA_MIN = -2.0
COMP_LOG_SIGMA_MAX = 2.0
COMP_INIT_SCALE = 0.02
LAMBDA_QUANT = 0.05
SDA_MIN_BANK_SIZE = 512
SDA_SIGMA_U = 0.5
SDA_SIGMA_G = 0.5
SDA_SIGMA_GAP = 0.25
SDA_LAMBDA_G = 1.0
SDA_LAMBDA_GAP = 0.25
SDA_LABEL_WEIGHT = 0.8
SDA_WARMUP_EPOCHS = 3
PRH_FIXED = {
    "prh_samples": 4,
    "prh_reliability_tau": 0.07,
    "prh_reliability_floor": 0.3,
    "prh_warmup_epochs": 3,
    "prh_negative_relax_gamma": 0.5,
    "prh_mean_quant_weight": 1.0,
    "prh_consensus_weight": 1.0,
    "prh_logit_scale": 1.0,
}


class DataLoaderX(DataLoader):
    def __iter__(self):
        return BackgroundGenerator(super().__iter__())


class Trainer(TrainBase):
    def __init__(self, args, rank):
        super(Trainer, self).__init__(args, args.device)
        self.logger.info("dataset len: {}".format(len(self.train_loader.dataset)))
        self.rank = rank
        self.run()

    def _build_optimizer_groups(self, module, lr, weight_decay, name_prefix=""):
        decay_params = []
        no_decay_params = []

        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue

            lname = name.lower()
            no_decay = (
                    param.ndim <= 1
                    or name.endswith(".bias")
                    or lname.endswith("bias")
                    or "norm" in lname
                    or "layernorm" in lname
                    or "ln_" in lname
                    or "log_sigma" in lname
                    or "sigma" in lname
                    or "contra_temp" in lname
                    or "temp" in lname
                    or lname.endswith("mu")
                    or ".mu." in lname
            )

            if no_decay:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        groups = []
        if len(decay_params) > 0:
            groups.append({
                "params": decay_params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": f"{name_prefix}_decay",
            })
        if len(no_decay_params) > 0:
            groups.append({
                "params": no_decay_params,
                "lr": float(lr),
                "weight_decay": 0.0,
                "name": f"{name_prefix}_no_decay",
            })

        return groups

    def _log_optimizer_groups(self, optim_params):
        seen = set()
        total_params = 0
        duplicate_params = 0
        for group in optim_params:
            for param in group["params"]:
                pid = id(param)
                if pid in seen:
                    duplicate_params += param.numel()
                else:
                    seen.add(pid)
                    total_params += param.numel()
        if duplicate_params > 0:
            raise RuntimeError(f"Duplicate optimizer parameters detected: {duplicate_params}")
        self.logger.info(f"trainable params: {total_params}")

    def _resolve_prh_config(self):
        bit = max(1, int(getattr(self.args, "output_dim", 16)))
        if bool(getattr(self.args, "prh_auto_config", False)):
            bit_ratio = float(bit) / 16.0
            sqrt_ratio = bit_ratio ** 0.5
            config = {
                "prh_samples": 4,
                "prh_reliability_tau": 0.07,
                "prh_reliability_floor": max(0.20, min(0.30, 0.30 / sqrt_ratio)),
                "prh_warmup_epochs": 3,
                "prh_negative_relax_gamma": 0.5,
                "prh_mean_quant_weight": 1.0,
                "prh_consensus_weight": min(1.0, 1.0 / bit_ratio),
                "prh_logit_scale": sqrt_ratio,
            }
        else:
            config = dict(PRH_FIXED)

        explicit_prh_samples = getattr(self.args, "prh_samples", None)
        if explicit_prh_samples is not None:
            config["prh_samples"] = int(explicit_prh_samples)

        for name, value in config.items():
            setattr(self.args, name, value)

    def _init_model(self):
        self.logger.info("model: CLIP encoder -> Posterior Completion -> SDC Calibration -> Bit-Wise Stable Hashing")

        self.model = BWSH(
            outputDim=self.args.output_dim,
            clipPath=self.args.clip_path,
            writer=self.writer,
            logger=self.logger,
            is_train=self.args.is_train,
            device=self.args.device,
            dropout=getattr(self.args, "dropout", 0.1),
        ).to(self.rank)
        self.model.float()

        self._resolve_prh_config()

        self.model.completion = ImageTextCompleter(
            feature_dim=self.model.embedDim,
            latent_dim=None,
            init_scale=COMP_INIT_SCALE,
            log_sigma_init=COMP_LOG_SIGMA_INIT,
            log_sigma_min=COMP_LOG_SIGMA_MIN,
            log_sigma_max=COMP_LOG_SIGMA_MAX,
            output_normalize=False,
        ).to(self.rank)
        self.completer = self.model.completion

        self.sda_alignment = SDCLoss(
            feat_dim=self.model.embedDim,
            num_classes=getattr(self.args, "numclass"),
            bank_size=getattr(self.args, "sda_bank_size", 1024),
            min_bank_size=getattr(self.args, "sda_min_bank_size", SDA_MIN_BANK_SIZE),
            reference_size=getattr(self.args, "sda_reference_size", 256),
            sigma_u=SDA_SIGMA_U,
            sigma_g=SDA_SIGMA_G,
            sigma_gap=SDA_SIGMA_GAP,
            lambda_g=SDA_LAMBDA_G,
            lambda_gap=SDA_LAMBDA_GAP,
            label_weight=getattr(self.args, "sda_label_weight", 0.8),
            detach_observed=True,
        ).to(self.rank)

        self.logger.info(
            f"modules ready: comp_lambda={getattr(self.args, 'lambda_comp', 1.0)}, "
            f"sda_lambda={getattr(self.args, 'lambda_sda', 0.02)}, "
            f"sda_ref={getattr(self.args, 'sda_reference_size', 512)}, "
            f"prh_samples={getattr(self.args, 'prh_samples', 4)}, "
            f"prh_auto={getattr(self.args, 'prh_auto_config', False)}"
        )

        if self.args.pretrained != "" and os.path.exists(self.args.pretrained):
            self.logger.info("load pretrained model.")
            state = torch.load(self.args.pretrained, map_location=f"cuda:{self.rank}")
            incompatible = self.model.load_state_dict(state, strict=False)
            if len(incompatible.missing_keys) > 0:
                self.logger.info("pretrained missing keys: %s", ", ".join(incompatible.missing_keys))
            if len(incompatible.unexpected_keys) > 0:
                self.logger.info("pretrained unexpected keys: %s", ", ".join(incompatible.unexpected_keys))

        clip_wd = CLIP_WEIGHT_DECAY
        hash_wd = HASH_WEIGHT_DECAY
        comp_wd = COMP_WEIGHT_DECAY

        optim_params = []
        optim_params += self._build_optimizer_groups(
            self.model.clip,
            lr=self.args.clip_lr,
            weight_decay=clip_wd,
            name_prefix="clip",
        )
        optim_params += self._build_optimizer_groups(
            self.model.image_hash,
            lr=self.args.lr,
            weight_decay=hash_wd,
            name_prefix="image_hash",
        )
        optim_params += self._build_optimizer_groups(
            self.model.text_hash,
            lr=self.args.lr,
            weight_decay=hash_wd,
            name_prefix="text_hash",
        )
        optim_params += self._build_optimizer_groups(
            self.completer,
            lr=COMP_LR,
            weight_decay=comp_wd,
            name_prefix="comp",
        )
        self._log_optimizer_groups(optim_params)

        self.optimizer = BertAdam(
            optim_params,
            lr=self.args.lr,
            warmup=0.1,
            schedule="warmup_cosine",
            b1=0.9,
            b2=0.98,
            e=1e-6,
            t_total=len(self.train_loader) * self.args.epochs,
            weight_decay=0.0,
            max_grad_norm=1.0,
        )

        self.criterion = Criterion(
            tau=getattr(self.args, "pos_temp", 0.2),
            pos_jaccard_thr=0.0,
        ).to(self.rank)

        self.total_time = 0.0

    def _init_dataset(self):
        self.logger.info(f"dataset: {self.args.dataset}")

        self.args.index_file = os.path.join("/home/data/CMR_Data/", self.args.dataset, self.args.index_file)
        self.args.caption_file = os.path.join("/home/data/CMR_Data/", self.args.dataset, self.args.caption_file)
        self.args.label_file = os.path.join("/home/data/CMR_Data/", self.args.dataset, self.args.label_file)

        train_data, query_data, retrieval_data = dataloader(
            captionFile=self.args.caption_file,
            indexFile=self.args.index_file,
            labelFile=self.args.label_file,
            maxWords=self.args.max_words,
            imageResolution=self.args.resolution,
            query_num=self.args.query_num,
            train_num=self.args.train_num,
            seed=self.args.seed,
            train_missing_rate=self.args.train_missing_rate,
            retrieval_missing_rate=self.args.retrieval_missing_rate,
            query_missing_rate=self.args.query_missing_rate,
            only_img_ratio=self.args.only_img_ratio,
            missing_seed=self.args.missing_seed,
        )

        self.train_labels = train_data.get_all_label().to(self.args.device)
        self.query_labels = query_data.get_all_label()
        self.retrieval_labels = retrieval_data.get_all_label()
        self.args.retrieval_num = len(self.retrieval_labels)

        train_m1 = torch.as_tensor(
            train_data.m1 if train_data.m1 is not None else torch.ones(len(train_data)),
            dtype=torch.bool,
        )
        train_m2 = torch.as_tensor(
            train_data.m2 if train_data.m2 is not None else torch.ones(len(train_data)),
            dtype=torch.bool,
        )
        self.args.train_complete_pairs = int((train_m1 & train_m2).sum().item())
        self.args.sda_bank_size = max(1, self.args.train_complete_pairs)
        self.args.sda_min_bank_size = min(SDA_MIN_BANK_SIZE, self.args.sda_bank_size)

        self.d_m1 = torch.as_tensor(retrieval_data.m1, dtype=torch.bool)
        self.d_m2 = torch.as_tensor(retrieval_data.m2, dtype=torch.bool)

        self.logger.info(
            f"split: query={len(query_data)}, train={len(train_data)}, retrieval={len(retrieval_data)}, "
            f"missing(train/retrieval/query)={self.args.train_missing_rate}/{self.args.retrieval_missing_rate}/{self.args.query_missing_rate}"
        )

        loader_kwargs = dict(batch_size=self.args.batch_size, num_workers=self.args.num_workers, pin_memory=True)
        if self.args.num_workers > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=4)

        self.train_loader = DataLoaderX(dataset=train_data, shuffle=True, **loader_kwargs)
        self.query_loader = DataLoaderX(dataset=query_data, shuffle=False, **loader_kwargs)
        self.retrieval_loader = DataLoaderX(dataset=retrieval_data, shuffle=False, **loader_kwargs)

    def _format_comp_stats(self, stats):
        if not stats:
            return "none"
        parts = []
        for key in sorted(stats.keys()):
            value = stats[key]
            if isinstance(value, (int, float)):
                parts.append(f"{key}={value:.6f}")
        return ", ".join(parts) if parts else "none"

    def _complete_missing_features(self, image_feature, text_feature, image_exists, text_exists,
                                   sample_ids=None, return_completion_stats=False):
        image_final, text_final, info = self.completer.impute_pair(
            image_feature, text_feature, image_exists, text_exists
        )
        valid_mask = image_exists | text_exists
        if return_completion_stats:
            return image_final, text_final, valid_mask, info
        return image_final, text_final, valid_mask

    def _comp_auxiliary_losses(self, image_feature, text_feature, image_exists, text_exists):
        complete_mask = image_exists & text_exists
        aux_nll, syn_stats = self.completer.synthetic_completion_nll(
            image_feature, text_feature, complete_mask, detach_features=True
        )
        aux_loss = float(getattr(self.args, "lambda_comp", 1.0)) * aux_nll
        aux_recon = image_feature.new_tensor(0.0)

        stats = dict(syn_stats)
        stats["aux_nll"] = float(aux_nll.detach().item())
        stats["aux_loss"] = float(aux_loss.detach().item())
        return aux_loss, aux_nll, aux_recon, stats

    def _main_hash_loss(self, image_hash, text_hash, label):
        it_loss = self.criterion(
            image_hash,
            label,
            text_hash,
        )
        ti_loss = self.criterion(
            text_hash,
            label,
            image_hash,
        )
        return it_loss + ti_loss

    def _quantization_loss(self, image_hash, text_hash):
        """Ordinary quantization loss, used when PRH is disabled."""
        h = torch.cat([image_hash, text_hash], dim=0)
        return (h.abs() - 1.0).pow(2).mean()

    def _prh_expected_hamming_logits(self, q_code, k_code, q_rel, k_rel):
        eps = 1e-8
        q_rel = q_rel.clamp_min(eps)
        k_rel = k_rel.clamp_min(eps)
        bit_rel = torch.sqrt(q_rel[:, None, :] * k_rel[None, :, :])
        sim = (bit_rel * q_code[:, None, :] * k_code[None, :, :]).mean(dim=-1)
        pair_rel = bit_rel.mean(dim=-1).detach()
        logit_scale = float(getattr(self.args, "prh_logit_scale", 1.0))
        logits = (sim * logit_scale) / max(float(getattr(self.args, "pos_temp", 0.2)), eps)
        return logits, pair_rel

    def _main_prh_hash_loss(
            self,
            image_code,
            text_code,
            label,
            image_rel,
            text_rel,
            image_sem_feat=None,
            text_sem_feat=None,
    ):
        neg_gamma = float(getattr(self.args, "prh_negative_relax_gamma", 0.5))

        it_logits, it_rel = self._prh_expected_hamming_logits(
            image_code, text_code, image_rel, text_rel
        )
        ti_logits, ti_rel = self._prh_expected_hamming_logits(
            text_code, image_code, text_rel, image_rel
        )

        it_loss = self.criterion.forward_from_logits(
            it_logits,
            label,
            labels2=label,
            negative_relax=it_rel,
            negative_relax_gamma=neg_gamma,
        )

        ti_loss = self.criterion.forward_from_logits(
            ti_logits,
            label,
            labels2=label,
            negative_relax=ti_rel,
            negative_relax_gamma=neg_gamma,
        )

        return it_loss + ti_loss

    def _prh_quantization_loss(
            self,
            image_code,
            text_code,
            image_var=None,
            text_var=None,
            image_completed_mask=None,
            text_completed_mask=None,
    ):
        mean_quant = self._quantization_loss(image_code, text_code)
        var_consistency = image_code.new_tensor(0.0)
        used = 0

        if image_var is not None and image_completed_mask is not None and image_completed_mask.any():
            var_consistency = var_consistency + image_var[image_completed_mask].mean()
            used += 1
        if text_var is not None and text_completed_mask is not None and text_completed_mask.any():
            var_consistency = var_consistency + text_var[text_completed_mask].mean()
            used += 1
        if used > 0:
            var_consistency = var_consistency / float(used)

        mean_w = float(getattr(self.args, "prh_mean_quant_weight", 1.0))
        var_w = float(getattr(self.args, "prh_consensus_weight", 1.0))
        return mean_w * mean_quant + var_w * var_consistency, {
            "prh_mean_quant": float(mean_quant.detach().item()),
            "prh_var_consistency": float(var_consistency.detach().item()),
        }

    def _prh_is_active(self, epoch: int):
        if int(getattr(self.args, "prh_samples", 4)) <= 1:
            return False
        warmup_epochs = int(getattr(self.args, "prh_warmup_epochs", 0))
        return epoch + 1 >= warmup_epochs

    def _prh_reliability_from_samples(self, feat_samples, hash_head):
        num_samples, batch_size, feat_dim = feat_samples.shape
        flat = feat_samples.reshape(num_samples * batch_size, feat_dim)
        hash_samples = hash_head(flat).reshape(num_samples, batch_size, -1)

        mean_code = hash_samples.mean(dim=0)
        var_code = hash_samples.var(dim=0, unbiased=False)
        tau = float(getattr(self.args, "prh_reliability_tau", 0.10))
        floor = float(getattr(self.args, "prh_reliability_floor", 0.5))
        tau = max(tau, 1e-8)
        floor = min(max(floor, 0.0), 1.0)
        reliability = floor + (1.0 - floor) * torch.exp(-var_code / tau)
        reliability = reliability.clamp(min=floor, max=1.0)
        reliability = reliability.detach()
        return mean_code, var_code, reliability

    def _build_prh_hashes(
            self,
            image_hash,
            text_hash,
            image_feature,
            text_feature,
            image_exists,
            text_exists,
            epoch: int,
    ):
        image_mean = image_hash
        text_mean = text_hash
        image_rel = torch.ones_like(image_hash)
        text_rel = torch.ones_like(text_hash)
        image_var = torch.zeros_like(image_hash)
        text_var = torch.zeros_like(text_hash)
        image_completed_mask = torch.zeros_like(image_exists, dtype=torch.bool)
        text_completed_mask = torch.zeros_like(text_exists, dtype=torch.bool)
        stats = {"prh_active": 0.0}

        if not self._prh_is_active(epoch):
            return (
                image_mean, text_mean,
                image_rel, text_rel,
                image_var, text_var,
                image_completed_mask, text_completed_mask,
                stats,
            )

        only_text = (~image_exists) & text_exists
        only_image = image_exists & (~text_exists)
        if (not only_text.any()) and (not only_image.any()):
            return (
                image_mean, text_mean,
                image_rel, text_rel,
                image_var, text_var,
                image_completed_mask, text_completed_mask,
                stats,
            )

        image_mean = image_hash.clone()
        text_mean = text_hash.clone()
        image_rel = image_rel.clone()
        text_rel = text_rel.clone()
        image_var = image_var.clone()
        text_var = text_var.clone()
        image_completed_mask = only_text.clone()
        text_completed_mask = only_image.clone()

        num_samples = int(getattr(self.args, "prh_samples", 4))
        stats.update({
            "prh_active": 1.0,
            "prh_samples": float(num_samples),
            "completed_image_count": float(only_text.sum().detach().item()),
            "completed_text_count": float(only_image.sum().detach().item()),
        })

        image_hash_was_training = self.model.image_hash.training
        text_hash_was_training = self.model.text_hash.training
        self.model.image_hash.eval()
        self.model.text_hash.eval()

        try:
            if only_text.any():
                image_samples, _, V_img = self.completer.sample_reconstruct(
                    {"image": None, "text": text_feature[only_text]},
                    target_key="image",
                    num_samples=num_samples,
                )
                image_code, sampled_image_var, image_r = self._prh_reliability_from_samples(
                    image_samples, self.model.image_hash
                )
                image_mean[only_text] = image_code
                image_var[only_text] = sampled_image_var
                image_rel[only_text] = image_r
                stats.update(self._summarize_prh_tensor(image_r, prefix="completed_image_reliability"))
                stats.update(self._summarize_prh_tensor(sampled_image_var, prefix="completed_image_hash_var"))
                stats["completed_image_latent_cov_trace"] = float(torch.diagonal(V_img).sum().detach().item())
                stats["completed_image_latent_cov_diag_mean"] = float(torch.diagonal(V_img).mean().detach().item())

            if only_image.any():
                text_samples, _, V_txt = self.completer.sample_reconstruct(
                    {"image": image_feature[only_image], "text": None},
                    target_key="text",
                    num_samples=num_samples,
                )
                text_code, sampled_text_var, text_r = self._prh_reliability_from_samples(
                    text_samples, self.model.text_hash
                )
                text_mean[only_image] = text_code
                text_var[only_image] = sampled_text_var
                text_rel[only_image] = text_r
                stats.update(self._summarize_prh_tensor(text_r, prefix="completed_text_reliability"))
                stats.update(self._summarize_prh_tensor(sampled_text_var, prefix="completed_text_hash_var"))
                stats["completed_text_latent_cov_trace"] = float(torch.diagonal(V_txt).sum().detach().item())
                stats["completed_text_latent_cov_diag_mean"] = float(torch.diagonal(V_txt).mean().detach().item())
        finally:
            self.model.image_hash.train(image_hash_was_training)
            self.model.text_hash.train(text_hash_was_training)

        return (
            image_mean, text_mean,
            image_rel, text_rel,
            image_var, text_var,
            image_completed_mask, text_completed_mask,
            stats,
        )

    def _summarize_prh_tensor(self, tensor, prefix: str):
        flat = tensor.detach().reshape(-1).float()
        if flat.numel() == 0:
            return {}
        q = torch.quantile(flat, torch.tensor([0.25, 0.50, 0.75], device=flat.device, dtype=flat.dtype))
        return {
            f"{prefix}_mean": float(flat.mean().item()),
            f"{prefix}_std": float(flat.std(unbiased=False).item()),
            f"{prefix}_min": float(flat.min().item()),
            f"{prefix}_p25": float(q[0].item()),
            f"{prefix}_p50": float(q[1].item()),
            f"{prefix}_p75": float(q[2].item()),
            f"{prefix}_max": float(flat.max().item()),
        }

    def _sda_alignment_loss(self, image_sem_feat, text_sem_feat, label, image_exists, text_exists):
        return self.sda_alignment(
            image_feat=image_sem_feat,
            text_feat=text_sem_feat,
            labels=label,
            image_exists=image_exists,
            text_exists=text_exists,
            completer=self.completer,
        )

    def _sda_lambda(self, epoch: int):
        base = float(getattr(self.args, "lambda_sda", 0.02))
        warmup_epochs = SDA_WARMUP_EPOCHS
        if warmup_epochs <= 0:
            return base
        return base * min(1.0, float(epoch + 1) / float(warmup_epochs))

    def _set_requires_grad(self, module, enabled: bool):
        for param in module.parameters():
            param.requires_grad_(enabled)

    def _warmup_completion_module(self):
        warmup_epochs = COMP_WARMUP_EPOCHS
        if warmup_epochs <= 0:
            self.logger.info("Posterior Completion warm-up skipped")
            return

        self.logger.info(f"Posterior Completion: {warmup_epochs} epoch(s)")
        self.model.eval()
        self.completer.train()
        self._set_requires_grad(self.model.clip, False)
        self._set_requires_grad(self.model.image_hash, False)
        self._set_requires_grad(self.model.text_hash, False)
        self._set_requires_grad(self.completer, True)

        warmup_optimizer = torch.optim.AdamW(
            self.completer.parameters(),
            lr=COMP_WARMUP_LR,
            weight_decay=0.0,
        )
        lambda_nll = float(getattr(self.args, "lambda_comp", 1.0))
        for warm_epoch in range(warmup_epochs):
            nll_sum = 0.0
            loss_sum = 0.0
            used_batches = 0
            used_pairs = 0
            last_stats = {}
            for batch in self.train_loader:
                image, text, label, m1, m2, index = batch
                image = image.to(self.rank, non_blocking=True).float()
                text = self._to_device(text, self.rank)
                image_exists = m1.to(self.rank, non_blocking=True).bool()
                text_exists = m2.to(self.rank, non_blocking=True).bool()

                complete_mask = image_exists & text_exists
                if not complete_mask.any():
                    continue

                with torch.no_grad():
                    out = self.model.encoding(
                        image,
                        text,
                        m1=torch.ones_like(image_exists, dtype=torch.bool),
                        m2=torch.ones_like(text_exists, dtype=torch.bool),
                        return_local=True,
                    )
                    _, _, aux = out
                    image_feature = aux["image_global_feat"].detach()
                    text_feature = aux["text_global_feat"].detach()

                aux_nll, stats = self.completer.synthetic_completion_nll(
                    image_feature,
                    text_feature,
                    complete_mask,
                    detach_features=True,
                )
                loss = lambda_nll * aux_nll

                warmup_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.completer.parameters(), 1.0)
                warmup_optimizer.step()

                nll_sum += float(aux_nll.detach().item())
                loss_sum += float(loss.detach().item())
                used_pairs += int(complete_mask.sum().detach().item())
                used_batches += 1
                if stats:
                    last_stats = stats

            denom = max(1, used_batches)
            self.logger.info(
                f"warm-up [{warm_epoch + 1}/{warmup_epochs}] "
                f"loss={loss_sum / denom:.6f}, nll={nll_sum / denom:.6f}, pairs={used_pairs}"
            )

        # Restore trainability for the main joint-training phase.
        self._set_requires_grad(self.model.clip, True)
        self._set_requires_grad(self.model.image_hash, True)
        self._set_requires_grad(self.model.text_hash, True)
        self._set_requires_grad(self.completer, True)
        self.model.train()

    def train_epoch(self, epoch: int):
        self.change_state(mode="train")
        self.sda_alignment.reset_bank()

        total_loss_sum = 0.0
        hash_loss_sum = 0.0
        aux_loss_sum = 0.0
        aux_nll_sum = 0.0
        aux_recon_sum = 0.0
        sda_loss_sum = 0.0
        quant_loss_sum = 0.0
        last_aux_stats = {}
        last_sda_stats = {}
        prh_stat_sums = {}
        prh_stat_batches = 0
        real_t2i_count = 0
        real_i2t_count = 0

        for batch in self.train_loader:
            image, text, label, m1, m2, index = batch
            start_time = time.time()
            self.global_step += 1

            image = image.to(self.rank, non_blocking=True).float()
            text = self._to_device(text, self.rank)
            label = label.to(self.rank, non_blocking=True).float()
            image_exists = m1.to(self.rank, non_blocking=True).bool()
            text_exists = m2.to(self.rank, non_blocking=True).bool()
            sample_ids = index.to(self.rank, non_blocking=True).long()

            missing_image, missing_text = self._apply_input_missing(
                image.clone(),
                self._clone_input(text),
                image_exists,
                text_exists,
            )
            out = self.model(
                missing_image,
                missing_text,
                m1=image_exists,
                m2=text_exists,
                return_local=True,
            )
            if not (isinstance(out, tuple) and len(out) == 3):
                raise RuntimeError("model must return aux when return_local=True")
            _, _, aux = out

            image_feature = aux["image_global_feat"]
            text_feature = aux["text_global_feat"]
            image_final, text_final, valid_mask, completion_stats = self._complete_missing_features(
                image_feature,
                text_feature,
                image_exists,
                text_exists,
                sample_ids=sample_ids,
                return_completion_stats=True,
            )
            t2i_count = completion_stats.get("real_t2i_count", 0)
            i2t_count = completion_stats.get("real_i2t_count", 0)
            if hasattr(t2i_count, "item"):
                t2i_count = t2i_count.item()
            if hasattr(i2t_count, "item"):
                i2t_count = i2t_count.item()
            real_t2i_count += int(t2i_count)
            real_i2t_count += int(i2t_count)

            aux_loss, aux_nll, aux_recon, aux_stats = self._comp_auxiliary_losses(
                image_feature, text_feature, image_exists, text_exists
            )
            if aux_stats:
                last_aux_stats = aux_stats

            if not valid_mask.all():
                image_final = image_final[valid_mask]
                text_final = text_final[valid_mask]
                image_feature_for_loss = image_feature[valid_mask]
                text_feature_for_loss = text_feature[valid_mask]
                label_for_loss = label[valid_mask]
                image_exists_for_loss = image_exists[valid_mask]
                text_exists_for_loss = text_exists[valid_mask]
            else:
                image_feature_for_loss = image_feature
                text_feature_for_loss = text_feature
                label_for_loss = label
                image_exists_for_loss = image_exists
                text_exists_for_loss = text_exists

            sda_loss, sda_stats = self._sda_alignment_loss(
                image_feature,
                text_feature,
                label,
                image_exists,
                text_exists,
            )
            if sda_stats:
                last_sda_stats = sda_stats
            lambda_sda = self._sda_lambda(epoch)

            image_hash = self.model.image_hash(image_final)
            text_hash = self.model.text_hash(text_final)

            (
                image_hash_mean,
                text_hash_mean,
                image_reliability,
                text_reliability,
                image_hash_var,
                text_hash_var,
                image_completed_mask,
                text_completed_mask,
                prh_stats,
            ) = self._build_prh_hashes(
                image_hash=image_hash,
                text_hash=text_hash,
                image_feature=image_feature_for_loss,
                text_feature=text_feature_for_loss,
                image_exists=image_exists_for_loss,
                text_exists=text_exists_for_loss,
                epoch=epoch,
            )

            prh_active = bool(prh_stats.get("prh_active", 0.0) > 0.0) if prh_stats else False

            if prh_active:
                hash_loss = self._main_prh_hash_loss(
                    image_hash_mean,
                    text_hash_mean,
                    label_for_loss,
                    image_reliability,
                    text_reliability,
                    image_sem_feat=image_final,
                    text_sem_feat=text_final,
                )
                quant_loss, prh_q_stats = self._prh_quantization_loss(
                    image_hash_mean,
                    text_hash_mean,
                    image_var=image_hash_var,
                    text_var=text_hash_var,
                    image_completed_mask=image_completed_mask,
                    text_completed_mask=text_completed_mask,
                )
                prh_stats.update(prh_q_stats)
            else:
                hash_loss = self._main_hash_loss(
                    image_hash,
                    text_hash,
                    label_for_loss,
                )
                quant_loss = self._quantization_loss(image_hash, text_hash)

            if prh_stats:
                prh_stat_batches += 1
                for key, value in prh_stats.items():
                    if isinstance(value, (int, float)):
                        prh_stat_sums[key] = prh_stat_sums.get(key, 0.0) + float(value)

            total_loss = (
                    hash_loss
                    + LAMBDA_QUANT * quant_loss
                    + lambda_sda * sda_loss
                    + aux_loss
            )

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            total_loss_sum += float(total_loss.item())
            hash_loss_sum += float(hash_loss.item())
            sda_loss_sum += float(sda_loss.item())
            quant_loss_sum += float(quant_loss.item())
            aux_loss_sum += float(aux_loss.item())
            aux_nll_sum += float(aux_nll.item())
            aux_recon_sum += float(aux_recon.item())
            self.total_time += time.time() - start_time

        n = len(self.train_loader)

        lr = "-".join(str("%.9f" % lr) for lr in sorted(set(self.optimizer.get_lr())))
        self.logger.info(
            f"epoch [{epoch + 1}/{self.args.epochs}] "
            f"loss={total_loss_sum / n:.6f}, "
            f"hash={hash_loss_sum / n:.6f}, "
            f"comp={aux_loss_sum / n:.6f}, "
            f"sda={sda_loss_sum / n:.6f}, "
            f"quant={quant_loss_sum / n:.6f}, "
            f"lr={lr}, time={self.total_time:.2f}s"
        )

    def train(self):
        self.logger.info("Start train.")
        self._warmup_completion_module()
        eval_interval = int(getattr(self.args, "eval_interval", 4))
        for epoch in range(self.args.epochs):
            self.train_epoch(epoch)
            if ((epoch + 1) % eval_interval == 0) or (epoch == self.args.epochs - 1):
                self.valid(epoch)
        self._save_best_map_to_csv()
        self.logger.info(
            f">>>>>>> FINISHED >>>>>> Best epoch, I-T: {self.best_epoch_i}, mAP: {self.max_mapi2t}, "
            f"T-I: {self.best_epoch_t}, mAP: {self.max_mapt2i}"
        )

    @torch.no_grad()
    def get_code(self, data_loader, length: int):
        img_buffer = torch.empty(length, self.args.output_dim, dtype=torch.float).to(self.rank)
        text_buffer = torch.empty(length, self.args.output_dim, dtype=torch.float).to(self.rank)
        encoder_time = 0.0

        for batch in tqdm(data_loader):
            image, text, label, m1, m2, index = batch
            t0 = time.time()
            image = image.to(self.rank, non_blocking=True).float()
            text = self._to_device(text, self.rank)
            m1 = m1.to(self.rank, non_blocking=True).bool()
            m2 = m2.to(self.rank, non_blocking=True).bool()
            index_np = index.numpy()

            missing_image, missing_text = self._apply_input_missing(image.clone(), self._clone_input(text), m1, m2)
            image_hash, text_hash = self.model.encoding(
                missing_image,
                missing_text,
                m1=m1,
                m2=m2,
                return_local=False,
            )
            encoder_time += time.time() - t0

            img_buffer[index_np, :] = torch.sign(image_hash).data
            text_buffer[index_np, :] = torch.sign(text_hash).data

        return img_buffer, text_buffer, encoder_time

    def valid(self, epoch: int):
        self.logger.info("validation")
        self.change_state(mode="valid")

        query_img, query_txt, q_time = self.get_code(self.query_loader, self.args.query_num)
        retrieval_img, retrieval_txt, r_time = self.get_code(self.retrieval_loader, self.args.retrieval_num)

        m1_bool = self.d_m1.cpu()
        m2_bool = self.d_m2.cpu()

        mAPi2t = calc_map_k(
            query_img.to(self.args.device),
            retrieval_txt[m2_bool].to(self.args.device),
            self.query_labels.to(self.args.device),
            self.retrieval_labels[m2_bool].to(self.args.device),
            None,
            self.rank,
        )
        mAPt2i = calc_map_k(
            query_txt.to(self.args.device),
            retrieval_img[m1_bool].to(self.args.device),
            self.query_labels.to(self.args.device),
            self.retrieval_labels[m1_bool].to(self.args.device),
            None,
            self.rank,
        )

        if isinstance(mAPi2t, torch.Tensor):
            mAPi2t = mAPi2t.item()
        if isinstance(mAPt2i, torch.Tensor):
            mAPt2i = mAPt2i.item()

        improved_i2t = improved_t2i = False
        if mAPi2t > self.max_mapi2t:
            self.max_mapi2t = mAPi2t
            self.best_epoch_i = epoch + 1
            improved_i2t = True
        if mAPt2i > self.max_mapt2i:
            self.max_mapt2i = mAPt2i
            self.best_epoch_t = epoch + 1
            improved_t2i = True

        self._save_best_map_to_csv()
        self.logger.info(
            f"valid [{epoch + 1}/{self.args.epochs}] "
            f"mAP_i2t={mAPi2t:.6f}, mAP_t2i={mAPt2i:.6f}, "
            f"best_i2t={self.max_mapi2t:.6f}@{self.best_epoch_i}, "
            f"best_t2i={self.max_mapt2i:.6f}@{self.best_epoch_t}"
        )
        if bool(getattr(self.args, "save_pr_curve_mat", True)):
            if improved_i2t:
                self.save_pr_curve_mat(
                    direction="i2t",
                    query_code=query_img,
                    retrieval_code=retrieval_txt[m2_bool],
                    query_labels=self.query_labels,
                    retrieval_labels=self.retrieval_labels[m2_bool],
                    retrieval_mask=m2_bool,
                    epoch=epoch + 1,
                    map_score=mAPi2t,
                )
            if improved_t2i:
                self.save_pr_curve_mat(
                    direction="t2i",
                    query_code=query_txt,
                    retrieval_code=retrieval_img[m1_bool],
                    query_labels=self.query_labels,
                    retrieval_labels=self.retrieval_labels[m1_bool],
                    retrieval_mask=m1_bool,
                    epoch=epoch + 1,
                    map_score=mAPt2i,
                )

    def test(self, mode_name="i2t"):
        if self.args.pretrained == "":
            raise RuntimeError("test step must load a model! please set --pretrained.")

        self.change_state(mode="valid")
        query_img, query_txt, q_time = self.get_code(self.query_loader, self.args.query_num)
        retrieval_img, retrieval_txt, r_time = self.get_code(self.retrieval_loader, self.args.retrieval_num)

        m1_bool = self.d_m1.cpu()
        m2_bool = self.d_m2.cpu()
        query_img_dev = query_img.to(self.args.device)
        query_txt_dev = query_txt.to(self.args.device)
        query_labels_dev = self.query_labels.to(self.args.device)
        retrieval_txt_sel = retrieval_txt.detach().cpu()[m2_bool].to(self.args.device)
        retrieval_img_sel = retrieval_img.detach().cpu()[m1_bool].to(self.args.device)
        retrieval_labels_txt = self.retrieval_labels[m2_bool].to(self.args.device)
        retrieval_labels_img = self.retrieval_labels[m1_bool].to(self.args.device)

        mAPi2t = calc_map_k(query_img_dev, retrieval_txt_sel, query_labels_dev, retrieval_labels_txt, None, self.rank)
        mAPt2i = calc_map_k(query_txt_dev, retrieval_img_sel, query_labels_dev, retrieval_labels_img, None, self.rank)
        if isinstance(mAPi2t, torch.Tensor):
            mAPi2t = mAPi2t.item()
        if isinstance(mAPt2i, torch.Tensor):
            mAPt2i = mAPt2i.item()
        self.logger.info(
            f">>>>>> test MAP(i->t): {mAPi2t:.6f}, MAP(t->i): {mAPt2i:.6f}, "
            f"query_encoder_time: {q_time:.4f}, retrieval_encoder_time: {r_time:.4f}"
        )

    @torch.no_grad()
    def _calc_pr_curve(self, qB, rB, query_L, retrieval_L, num_points=101):
        qB = qB.detach().cpu().float()
        rB = rB.detach().cpu().float()
        query_L = query_L.detach().cpu().float()
        retrieval_L = retrieval_L.detach().cpu().float()

        recall_levels = torch.linspace(0.0, 1.0, steps=num_points)
        precision_sum = torch.zeros(num_points, dtype=torch.float64)
        valid_queries = 0

        for i in range(query_L.shape[0]):
            gnd = (query_L[i].unsqueeze(0).mm(retrieval_L.t()) > 0).float().squeeze(0)
            total_rel = int(gnd.sum().item())
            if total_rel == 0:
                continue

            hamm = 0.5 * (rB.shape[1] - qB[i].unsqueeze(0).mm(rB.t())).squeeze(0)
            order = torch.argsort(hamm)
            sorted_gnd = gnd[order]
            tp = torch.cumsum(sorted_gnd, dim=0)
            ranks = torch.arange(1, sorted_gnd.numel() + 1, dtype=torch.float32)
            precision = tp / ranks
            recall = tp / float(total_rel)

            interp = []
            for level in recall_levels:
                mask = recall >= level
                interp.append(precision[mask].max() if mask.any() else precision.new_tensor(0.0))
            precision_sum += torch.stack(interp).double()
            valid_queries += 1

        if valid_queries > 0:
            precision_mean = precision_sum / float(valid_queries)
        else:
            precision_mean = precision_sum
        return recall_levels.numpy(), precision_mean.numpy(), valid_queries

    def save_pr_curve_mat(
            self,
            direction,
            query_code,
            retrieval_code,
            query_labels,
            retrieval_labels,
            retrieval_mask,
            epoch=None,
            map_score=None,
    ):
        save_dir = self.args.save_dir
        os.makedirs(save_dir, exist_ok=True)

        recall, precision, valid_queries = self._calc_pr_curve(
            query_code, retrieval_code, query_labels, retrieval_labels
        )
        save_path = os.path.join(save_dir, f"best_{direction}_pr_curve.mat")
        scio.savemat(save_path, {
            "direction": direction,
            "epoch": -1 if epoch is None else int(epoch),
            "mAP": -1.0 if map_score is None else float(map_score),
            "recall": recall,
            "precision": precision,
            "valid_queries": int(valid_queries),
            "q_code": query_code.detach().cpu().numpy(),
            "r_code": retrieval_code.detach().cpu().numpy(),
            "q_l": query_labels.detach().cpu().numpy(),
            "r_l": retrieval_labels.detach().cpu().numpy(),
            "r_mask": retrieval_mask.detach().cpu().numpy(),
        })
        self.logger.info(f"best {direction} PR curve mat saved: {save_path}")

    def save_mat(self, query_img, query_txt, retrieval_img, retrieval_txt, mode_name="i2t"):
        save_dir = self.args.save_dir
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{mode_name}_codes.mat")
        scio.savemat(save_path, {
            "q_img": query_img.detach().cpu().numpy(),
            "q_txt": query_txt.detach().cpu().numpy(),
            "r_img": retrieval_img.detach().cpu().numpy(),
            "r_txt": retrieval_txt.detach().cpu().numpy(),
            "q_l": self.query_labels.detach().cpu().numpy(),
            "r_l": self.retrieval_labels.detach().cpu().numpy(),
            "r_m1": self.d_m1.detach().cpu().numpy(),
            "r_m2": self.d_m2.detach().cpu().numpy(),
        })
        self.logger.info(f"save {mode_name} mat to {save_path}")

    def save_best_model(self, mode_name="i2t"):
        save_dir = self.args.save_dir
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"best_{mode_name}.pth")
        torch.save(self.model.state_dict(), save_path)
        self.logger.info(f"save best {mode_name} model to {save_path}")

    def _save_best_map_to_csv(self):
        save_dir = self.args.save_dir
        os.makedirs(save_dir, exist_ok=True)
        csv_path = os.path.join(save_dir, "best_map.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("direction,best_epoch,best_map\n")
            f.write(f"i2t,{self.best_epoch_i},{self.max_mapi2t:.6f}\n")
            f.write(f"t2i,{self.best_epoch_t},{self.max_mapt2i:.6f}\n")
