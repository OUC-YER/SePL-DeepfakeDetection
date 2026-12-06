import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from metrics.base_metrics_class import calculate_metrics_for_train

from .base_detector import AbstractDetector
from detectors import DETECTOR
from networks import BACKBONE
from loss import LOSSFUNC

from transformers import CLIPModel

from networks.svd_linear import apply_svd_residual_to_self_attn, SVDResidualLinear
from loss.sepl_loss import (
    SupConLoss,
    CrossModalityAlignmentLoss,
    GeometricSeparationLoss,
    PromptDiversityLoss,
)
from detectors.sepl_modules import SeparablePromptModule

logger = logging.getLogger(__name__)


@DETECTOR.register_module(module_name='sepl')
class SePLDetector(nn.Module):
    """Separable Prompt Learning (SePL) detector.

    Pipeline (see paper Fig. 2):
      1. CLIP visual encoder h gives f = h(x).
      2. SeparablePromptModule builds the forgery-oriented prompt P^A and the
         auxiliary prompt P^B, runs the CLIP text encoder g to get T^A and T^B,
         and cross-modality-aligns them with f to produce f^A and f^B.
      3. A linear classifier on f^A yields the Real/Fake logits.
    """

    def __init__(self, config=None):
        super(SePLDetector, self).__init__()
        self.config = config

        self.gate_init_bias = self._get_cfg_float('gate_init_bias', 3.0)

        self.backbone_dim = int(self._get_cfg_float('backbone_dim', 1024))
        self.auxiliary_dim = int(self._get_cfg_float('auxiliary_dim', 512))
        self.forgery_oriented_dim = int(self._get_cfg_float('forgery_oriented_dim', 512))
        self.n_ctx = int(self._get_cfg_float('n_ctx', 16))
        self.meta_net_hidden_dim = int(self._get_cfg_float('meta_net_hidden_dim', 256))

        # Loss weights in Eq. (7): L_cls + lambda_gs L_gs + lambda_div L_div
        #                          + lambda_align L_align + lambda_con L_con.
        # The alignment loss is kept split per branch (auxiliary / forgery-oriented)
        # so that the two sides can be weighted independently.
        self.lambda_con = self._get_cfg_float('lambda_con', 0.1)
        self.lambda_gs = self._get_cfg_float('lambda_gs', 0.05)
        self.lambda_auxiliary_align = self._get_cfg_float('lambda_auxiliary_align', 0.08)
        self.lambda_forgery_oriented_align = self._get_cfg_float('lambda_forgery_oriented_align', 0.12)
        self.lambda_div = self._get_cfg_float('lambda_div', 0.01)

        # Second-stage freezing switches: keep the auxiliary text embedding T^B
        # constant by freezing the three ingredients on its path -- the
        # auxiliary meta-network + C^B, the shared CLIP text encoder, and the
        # visual features fed into the auxiliary meta-network.
        self.freeze_auxiliary_prompt = self._get_cfg_bool('freeze_auxiliary_prompt', True)
        self.freeze_text_encoder = self._get_cfg_bool('freeze_text_encoder', True)
        self.detach_auxiliary_text = self._get_cfg_bool('detach_auxiliary_text', True)
        self.auxiliary_prompt_use_frozen_backbone = self._get_cfg_bool(
            'auxiliary_prompt_use_frozen_backbone', False)
        self.pretrain_include_ctx_auxiliary = self._get_cfg_bool('pretrain_include_ctx_auxiliary', False)

        self.clip_path = "/data/disk2/yer/ASOTA/DeepfakeBench/training/config/vit/models--openai--clip-vit-large-patch14"

        self.clip_model = CLIPModel.from_pretrained(self.clip_path)
        r = int(self._get_cfg_float('svd_r', 1023))
        self.clip_model.vision_model = apply_svd_residual_to_self_attn(
            self.clip_model.vision_model, r=r, gate_init_bias=self.gate_init_bias
        )
        self.backbone = self.clip_model.vision_model

        if self.auxiliary_prompt_use_frozen_backbone:
            frozen_vision = CLIPModel.from_pretrained(self.clip_path).vision_model
            for p in frozen_vision.parameters():
                p.requires_grad = False
            frozen_vision.eval()
            self.frozen_vision = frozen_vision
            logger.info("[Freeze] Loaded a frozen CLIP vision tower for auxiliary-prompt features.")

        self.sepl_module = SeparablePromptModule(
            clip_model=self.clip_model,
            image_dim=self.backbone_dim,
            auxiliary_dim=self.auxiliary_dim,
            forgery_oriented_dim=self.forgery_oriented_dim,
            n_ctx=self.n_ctx,
            use_cross_attention=True,
            meta_net_hidden_dim=self.meta_net_hidden_dim
        )

        self.head = nn.Linear(self.forgery_oriented_dim, 2)

        # One instance per paper loss term.
        self.con_loss_fn = SupConLoss(temperature=0.07)
        self.align_loss_fn = CrossModalityAlignmentLoss(temperature=0.07, projection_dim=self.auxiliary_dim)
        self.gs_loss_fn = GeometricSeparationLoss()
        self.div_loss_fn = PromptDiversityLoss()
        self.loss_func = nn.CrossEntropyLoss()

        self._train_step = 0
        self.total_steps = self._get_cfg_float('total_steps', 20000)

        self.best_video_auc = 0.0
        self.patience_counter = 0
        self.patience = int(self._get_cfg_float('patience', 15))

        self._apply_freeze_policy(verbose=True)

    def _get_cfg_float(self, key, default):
        if self.config is None:
            return default
        if hasattr(self.config, key):
            try:
                return getattr(self.config, key)
            except Exception:
                return default
        if isinstance(self.config, dict) and key in self.config:
            return self.config[key]
        return default

    def _get_cfg_bool(self, key, default):
        val = self._get_cfg_float(key, default)
        if isinstance(val, str):
            return val.strip().lower() in ('1', 'true', 'yes', 'y', 'on')
        return bool(val)

    # -------- freezing policy --------

    def _apply_freeze_policy(self, verbose=False):
        """Freeze every parameter on the T^B path so that T^B is a constant
        during second-stage training."""
        n_text, n_meta, n_ctx_p = 0, 0, 0

        if self.freeze_text_encoder:
            for p in self.clip_model.text_model.parameters():
                p.requires_grad = False
                n_text += p.numel()
            self.clip_model.text_model.eval()

        if self.freeze_auxiliary_prompt:
            pl = self.sepl_module.prompt_learner
            if hasattr(pl, 'meta_net_auxiliary'):
                for p in pl.meta_net_auxiliary.parameters():
                    p.requires_grad = False
                    n_meta += p.numel()
            if hasattr(pl, 'ctx_auxiliary'):
                pl.ctx_auxiliary.requires_grad = False
                n_ctx_p += pl.ctx_auxiliary.numel()

        if hasattr(self, 'frozen_vision'):
            for p in self.frozen_vision.parameters():
                p.requires_grad = False
            self.frozen_vision.eval()

        if verbose:
            logger.info(
                f"[Freeze] text_model={self.freeze_text_encoder} ({n_text:,} params), "
                f"auxiliary_prompt={self.freeze_auxiliary_prompt} "
                f"(meta_net_auxiliary {n_meta:,} + ctx_auxiliary {n_ctx_p:,}), "
                f"detach_auxiliary_text={self.detach_auxiliary_text}, "
                f"frozen_backbone_for_auxiliary={self.auxiliary_prompt_use_frozen_backbone}"
            )

    def train(self, mode: bool = True):
        super(SePLDetector, self).train(mode)
        if mode and getattr(self, 'freeze_text_encoder', False):
            self.clip_model.text_model.eval()
        if mode and hasattr(self, 'frozen_vision'):
            self.frozen_vision.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def verify_freeze_status(self, log_fn=None):
        log_fn = log_fn or logger.info
        leaked = [n for n, p in self.named_parameters()
                  if p.requires_grad and (
                      'text_model' in n or
                      'meta_net_auxiliary' in n or
                      n.endswith('ctx_auxiliary'))]
        if leaked:
            log_fn(f"[Freeze][WARNING] T^B pathway still trainable: {leaked}")
        else:
            log_fn("[Freeze] OK - T^B pathway fully frozen (text_model / meta_net_auxiliary / ctx_auxiliary).")

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        log_fn(f"[Freeze] Trainable: {trainable:,} / {total:,} ({100.0 * trainable / max(total, 1):.2f}%)")
        return len(leaked) == 0

    # -------- auxiliary meta-net pretraining (L_pre, Eq. 3) --------

    def setup_pretrain(self):
        device = next(self.parameters()).device

        self._saved_requires_grad = {}
        for name, p in self.named_parameters():
            self._saved_requires_grad[name] = p.requires_grad

        logger.info("[Pretrain] Loading frozen CLIP model for auxiliary meta-net pretraining...")
        self.pretrain_clip = CLIPModel.from_pretrained(self.clip_path).to(device)
        self.pretrain_clip.eval()
        for p in self.pretrain_clip.parameters():
            p.requires_grad = False

        for p in self.parameters():
            p.requires_grad = False

        for p in self.sepl_module.prompt_learner.meta_net_auxiliary.parameters():
            p.requires_grad = True
        if self.pretrain_include_ctx_auxiliary:
            self.sepl_module.prompt_learner.ctx_auxiliary.requires_grad = True
            logger.info("[Pretrain] ctx_auxiliary is also trainable in stage 1.")

        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"[Pretrain] Trainable params: {trainable_params:,} / {total_params:,}")

    def pretrain_auxiliary_step(self, data_dict):
        """One L_pre step (Eq. 3): bidirectional InfoNCE between frozen CLIP's
        image embedding and the text embedding T^B produced from the auxiliary
        prompt, so that the auxiliary branch aligns with CLIP's semantic prior."""
        img = data_dict['image']
        batch_size = img.size(0)
        device = img.device

        with torch.no_grad():
            vision_outputs = self.pretrain_clip.vision_model(img)
            image_features = vision_outputs.pooler_output

        q_aux = self.sepl_module.prompt_learner.meta_net_auxiliary(image_features)
        q_aux = q_aux.unsqueeze(1)

        ctx = self.sepl_module.prompt_learner.ctx_auxiliary.unsqueeze(0).expand(batch_size, -1, -1)

        auxiliary_prompts = torch.cat([q_aux, ctx], dim=1)

        text_features = self.sepl_module.encode_text_prompts(auxiliary_prompts)

        with torch.no_grad():
            image_embeds = self.pretrain_clip.visual_projection(image_features)
            image_embeds = F.normalize(image_embeds, dim=-1)

        text_embeds = self.pretrain_clip.text_projection(text_features)
        text_embeds = F.normalize(text_embeds, dim=-1)

        logit_scale = self.pretrain_clip.logit_scale.exp()
        logits = image_embeds @ text_embeds.T * logit_scale

        labels = torch.arange(batch_size, device=device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        loss = (loss_i2t + loss_t2i) / 2.0

        return loss

    def cleanup_pretrain(self):
        if hasattr(self, 'pretrain_clip'):
            del self.pretrain_clip
            torch.cuda.empty_cache()
            logger.info("[Pretrain] Freed pretrain CLIP model memory.")

        if hasattr(self, '_saved_requires_grad'):
            for name, p in self.named_parameters():
                if name in self._saved_requires_grad:
                    p.requires_grad = self._saved_requires_grad[name]
            del self._saved_requires_grad
            logger.info("[Pretrain] Restored all parameter requires_grad states.")

        self._apply_freeze_policy(verbose=True)
        self.verify_freeze_status()

    # -------- forward / losses --------

    def features(self, data_dict: dict) -> torch.Tensor:
        """Return the CLIP visual feature f = h(x) from the (LoRA-adapted)
        backbone."""
        img = data_dict['image']
        outputs = self.backbone(img)
        if isinstance(outputs, dict) or hasattr(outputs, 'get'):
            feat_backbone = outputs['pooler_output']
        else:
            feat_backbone = outputs.pooler_output
        return feat_backbone

    def _auxiliary_prompt_image_feat(self, data_dict, feat_backbone):
        """Image feature fed into meta_net_auxiliary: either the adapted
        backbone output or, when enabled, a strictly frozen CLIP vision tower
        so that T^B is reproducible sample-by-sample."""
        if self.auxiliary_prompt_use_frozen_backbone and hasattr(self, 'frozen_vision'):
            with torch.no_grad():
                out = self.frozen_vision(data_dict['image'])
                feat = out['pooler_output'] if (isinstance(out, dict) or hasattr(out, 'get')) else out.pooler_output
            return feat.detach()
        return feat_backbone

    def classifier(self, forgery_oriented_feat: torch.Tensor) -> torch.Tensor:
        return self.head(forgery_oriented_feat)

    def _auxiliary_text_is_frozen(self):
        return bool(self.freeze_auxiliary_prompt and self.freeze_text_encoder and self.detach_auxiliary_text)

    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)

        mask_real = label == 0
        mask_fake = label == 1
        loss_real = self.loss_func(pred[mask_real], label[mask_real]) if mask_real.sum() > 0 else torch.tensor(
            0.0, device=pred.device)
        loss_fake = self.loss_func(pred[mask_fake], label[mask_fake]) if mask_fake.sum() > 0 else torch.tensor(
            0.0, device=pred.device)

        if self.training:
            self._train_step += 1
            lambdas = self._get_dynamic_lambdas(self._train_step, self.total_steps)

            # SVD-side regularizers on the adapted CLIP backbone.
            orth_loss = 0.0
            ksv_loss = 0.0
            num_reg = 0
            for module in self.backbone.modules():
                if isinstance(module, SVDResidualLinear):
                    orth_loss += module.compute_orthogonal_loss()
                    ksv_loss += module.compute_keepsv_loss()
                    num_reg += 1
            if num_reg > 0:
                orth_loss /= num_reg
                ksv_loss /= num_reg

            feat_backbone = pred_dict['feat_backbone']
            con_loss = self.con_loss_fn(feat_backbone, label)

            auxiliary_feat = pred_dict['auxiliary_feat']
            forgery_oriented_feat = pred_dict['forgery_oriented_feat']
            gs_loss = self.gs_loss_fn(forgery_oriented_feat, auxiliary_feat)

            auxiliary_text_feat = pred_dict['auxiliary_text_feat']
            forgery_oriented_text_feat = pred_dict['forgery_oriented_text_feat']

            auxiliary_align_loss = self.align_loss_fn(
                auxiliary_feat, auxiliary_text_feat, mode='auxiliary')
            forgery_oriented_align_loss = self.align_loss_fn(
                forgery_oriented_feat, forgery_oriented_text_feat, labels=label, mode='forgery_oriented')

            # When T^B is frozen it is a constant and carries no gradient,
            # so only the forgery-oriented branch contributes to L_div.
            if self._auxiliary_text_is_frozen():
                div_loss = self.div_loss_fn(forgery_oriented_text_feat)
            else:
                div_loss = (
                    self.div_loss_fn(auxiliary_text_feat) +
                    self.div_loss_fn(forgery_oriented_text_feat)
                ) / 2.0

            overall_loss = (
                loss +
                lambdas['lambda_orth'] * orth_loss +
                lambdas['lambda_ksv'] * ksv_loss +
                lambdas['lambda_con'] * con_loss +
                lambdas['lambda_gs'] * gs_loss +
                lambdas['lambda_auxiliary_align'] * auxiliary_align_loss +
                lambdas['lambda_forgery_oriented_align'] * forgery_oriented_align_loss +
                self.lambda_div * div_loss
            )
        else:
            overall_loss = loss
            orth_loss = torch.tensor(0.0, device=pred.device)
            ksv_loss = torch.tensor(0.0, device=pred.device)
            con_loss = torch.tensor(0.0, device=pred.device)
            gs_loss = torch.tensor(0.0, device=pred.device)
            auxiliary_align_loss = torch.tensor(0.0, device=pred.device)
            forgery_oriented_align_loss = torch.tensor(0.0, device=pred.device)
            div_loss = torch.tensor(0.0, device=pred.device)

        loss_dict = {
            'overall': overall_loss,
            'cls_loss': loss,
            'real_loss': loss_real,
            'fake_loss': loss_fake,
            'orth_loss': orth_loss,
            'ksv_loss': ksv_loss,
            'con_loss': con_loss,
            'gs_loss': gs_loss,
            'auxiliary_align_loss': auxiliary_align_loss,
            'forgery_oriented_align_loss': forgery_oriented_align_loss,
            'div_loss': div_loss,
        }
        return loss_dict

    def _get_dynamic_lambdas(self, current_step, total_steps):
        warmup_ratio = 0.1
        warmup_steps = int(total_steps * warmup_ratio)

        if current_step < warmup_steps:
            factor = current_step / warmup_steps
            lambda_orth = 0.02 * factor
            lambda_ksv = 0.03 * factor
            lambda_con = self.lambda_con * factor
            lambda_gs = self.lambda_gs * factor
            lambda_auxiliary_align = self.lambda_auxiliary_align * factor
            lambda_forgery_oriented_align = self.lambda_forgery_oriented_align * factor
        else:
            progress = (current_step - warmup_steps) / (total_steps - warmup_steps)

            if progress < 0.5:
                decay_factor = 1.0
            else:
                decay_factor = 1.0 - 0.3 * (progress - 0.5) / 0.5

            lambda_orth = 0.02 * decay_factor
            lambda_ksv = 0.03 * decay_factor

            lambda_con = self.lambda_con
            lambda_gs = self.lambda_gs
            lambda_auxiliary_align = self.lambda_auxiliary_align
            lambda_forgery_oriented_align = self.lambda_forgery_oriented_align

        return {
            'lambda_orth': lambda_orth,
            'lambda_ksv': lambda_ksv,
            'lambda_con': lambda_con,
            'lambda_gs': lambda_gs,
            'lambda_auxiliary_align': lambda_auxiliary_align,
            'lambda_forgery_oriented_align': lambda_forgery_oriented_align,
        }

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        label = data_dict['label']
        pred = pred_dict['cls']
        auc, eer, acc, ap = calculate_metrics_for_train(label.detach(), pred.detach())
        return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}

    def forward(self, data_dict: dict, inference=False) -> dict:
        feat_backbone = self.features(data_dict)
        auxiliary_image_feat = self._auxiliary_prompt_image_feat(data_dict, feat_backbone)

        (auxiliary_feat, forgery_oriented_feat,
         auxiliary_text_feat, forgery_oriented_text_feat) = self.sepl_module(
            feat_backbone,
            auxiliary_image_feat=auxiliary_image_feat,
            freeze_auxiliary_text=self._auxiliary_text_is_frozen()
        )

        pred = self.classifier(forgery_oriented_feat)
        prob = torch.softmax(pred, dim=1)[:, 1]

        pred_dict = {
            'cls': pred,
            'prob': prob,
            'feat': forgery_oriented_feat,
            'feat_backbone': feat_backbone,
            'auxiliary_feat': auxiliary_feat,
            'forgery_oriented_feat': forgery_oriented_feat,
            'auxiliary_text_feat': auxiliary_text_feat,
            'forgery_oriented_text_feat': forgery_oriented_text_feat,
        }
        return pred_dict
