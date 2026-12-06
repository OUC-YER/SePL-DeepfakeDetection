import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalPromptLearner(nn.Module):
    """Builds the two separable prompts described in Eq. (1):

        P^A = [ q^A, C^A ]   (forgery-oriented)
        P^B = [ q^B, C^B ]   (auxiliary)

    - C^A, C^B are the global base contexts (``ctx_forgery_oriented`` and
      ``ctx_auxiliary``), each a set of n_ctx learnable token vectors.
    - q^A, q^B are the instance-level conditional context tokens produced by
      the meta-networks phi^A and phi^B (``meta_net_forgery_oriented`` and
      ``meta_net_auxiliary``) from the CLIP visual feature f.
    """

    def __init__(self, clip_model, image_encoder_dim=1024, n_ctx=16,
                 class_specific=True, meta_net_hidden_dim=256):
        super(ConditionalPromptLearner, self).__init__()
        self.n_ctx = n_ctx
        self.class_specific = class_specific

        dtype = clip_model.text_model.embeddings.token_embedding.weight.dtype
        self.dtype = dtype
        ctx_dim = clip_model.text_model.config.hidden_size

        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)

        if class_specific:
            self.ctx_auxiliary = nn.Parameter(ctx_vectors.clone())
            self.ctx_forgery_oriented = nn.Parameter(ctx_vectors.clone())
            print(f"Initialized class-specific static contexts: {n_ctx} tokens")
        else:
            self.ctx = nn.Parameter(ctx_vectors)
            print(f" Initialized shared static contexts: {n_ctx} tokens")

        if class_specific:
            self.meta_net_auxiliary = nn.Sequential(
                nn.Linear(image_encoder_dim, meta_net_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(meta_net_hidden_dim, ctx_dim)
            )
            self.meta_net_forgery_oriented = nn.Sequential(
                nn.Linear(image_encoder_dim, meta_net_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(meta_net_hidden_dim, ctx_dim)
            )
            print(f"[] Built class-specific meta-networks: {image_encoder_dim} -> {ctx_dim}")
        else:
            self.meta_net = nn.Sequential(
                nn.Linear(image_encoder_dim, meta_net_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(meta_net_hidden_dim, ctx_dim)
            )

        self.clip_model = clip_model

    def forward(self, image_features, auxiliary_image_features=None, detach_auxiliary=False):
        batch_size = image_features.size(0)
        if auxiliary_image_features is None:
            auxiliary_image_features = image_features

        if self.class_specific:
            ctx_aux = self.ctx_auxiliary.unsqueeze(0).expand(batch_size, -1, -1)
            ctx_fo = self.ctx_forgery_oriented.unsqueeze(0).expand(batch_size, -1, -1)

            if detach_auxiliary:
                with torch.no_grad():
                    q_aux = self.meta_net_auxiliary(auxiliary_image_features.detach())
                q_aux = q_aux.detach()
            else:
                q_aux = self.meta_net_auxiliary(auxiliary_image_features)

            q_fo = self.meta_net_forgery_oriented(image_features)

            q_aux = q_aux.unsqueeze(1)
            q_fo = q_fo.unsqueeze(1)
        else:
            ctx = self.ctx.unsqueeze(0).expand(batch_size, -1, -1)
            q = self.meta_net(image_features).unsqueeze(1)
            ctx_aux = ctx
            ctx_fo = ctx
            q_aux = q
            q_fo = q

        auxiliary_prompts = torch.cat([q_aux, ctx_aux], dim=1)
        forgery_oriented_prompts = torch.cat([q_fo, ctx_fo], dim=1)

        return auxiliary_prompts, forgery_oriented_prompts


class CrossModalityAlignment(nn.Module):
    """Cross-modality alignment block (Eq. 2 in the paper):

        Q = f W_Q,  K = T W_K,  V = T W_V
        out = FFN( LN( f + CrossAttention(Q, K, V) ) )

    The visual feature f serves as query and the textual embedding T serves as
    key / value; the aligned feature returned here is f^A (resp. f^B) when T is
    T^A (resp. T^B).
    """

    def __init__(self, image_dim=1024, text_dim=768, output_dim=512, use_cross_attention=True):
        super(CrossModalityAlignment, self).__init__()
        self.use_cross_attention = use_cross_attention

        if use_cross_attention:
            self.text_dim_proj = nn.Linear(text_dim, image_dim) if text_dim != image_dim else nn.Identity()

            self.cross_attn = nn.MultiheadAttention(
                embed_dim=image_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )
            self.norm1 = nn.LayerNorm(image_dim)

            self.ffn = nn.Sequential(
                nn.Linear(image_dim, image_dim * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(image_dim * 2, output_dim),
                nn.LayerNorm(output_dim)
            )
        else:
            self.image_proj = nn.Linear(image_dim, output_dim)
            self.text_proj = nn.Linear(text_dim, output_dim)
            self.fusion = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.GELU(),
                nn.LayerNorm(output_dim)
            )

    def forward(self, image_feat, text_feat):
        if self.use_cross_attention:
            image_feat_expanded = image_feat.unsqueeze(1)
            text_feat_expanded = self.text_dim_proj(text_feat).unsqueeze(1)

            attn_out, _ = self.cross_attn(
                query=image_feat_expanded,
                key=text_feat_expanded,
                value=text_feat_expanded
            )
            attn_out = self.norm1(attn_out + image_feat_expanded)
            aligned_feat = self.ffn(attn_out.squeeze(1))
        else:
            img_proj = self.image_proj(image_feat)
            txt_proj = self.text_proj(text_feat)
            aligned_feat = self.fusion(torch.cat([img_proj, txt_proj], dim=-1))

        return aligned_feat


class SeparablePromptModule(nn.Module):
    """The SePL head: it owns the two separable prompts (via ConditionalPromptLearner)
    and the two CrossModalityAlignment blocks that produce the aligned features
    f^A (forgery-oriented, used for detection) and f^B (auxiliary, used to
    regularize the forgery-oriented branch)."""

    def __init__(self, clip_model, image_dim=1024, auxiliary_dim=512, forgery_oriented_dim=512,
                 n_ctx=16, use_cross_attention=True, meta_net_hidden_dim=256):
        super(SeparablePromptModule, self).__init__()

        self.clip_model = clip_model
        text_dim = clip_model.text_model.config.hidden_size

        self.prompt_learner = ConditionalPromptLearner(
            clip_model=clip_model,
            image_encoder_dim=image_dim,
            n_ctx=n_ctx,
            class_specific=True,
            meta_net_hidden_dim=meta_net_hidden_dim
        )

        self.auxiliary_encoder = CrossModalityAlignment(
            image_dim=image_dim,
            text_dim=text_dim,
            output_dim=auxiliary_dim,
            use_cross_attention=use_cross_attention
        )

        self.forgery_oriented_encoder = CrossModalityAlignment(
            image_dim=image_dim,
            text_dim=text_dim,
            output_dim=forgery_oriented_dim,
            use_cross_attention=use_cross_attention
        )

    def encode_text_prompts(self, prompt_embeddings):
        """Run the CLIP text encoder g over a prompt embedding sequence and
        return the pooled last-token feature (T^A or T^B)."""
        text_model = self.clip_model.text_model
        device = prompt_embeddings.device
        batch_size = prompt_embeddings.size(0)
        seq_len = prompt_embeddings.size(1)

        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, -1)
        position_embeddings = text_model.embeddings.position_embedding(position_ids)

        embeddings = prompt_embeddings + position_embeddings

        attention_mask = torch.zeros(
            (batch_size, 1, seq_len, seq_len),
            dtype=embeddings.dtype,
            device=device
        )
        causal_mask = torch.zeros(
            (batch_size, 1, seq_len, seq_len),
            dtype=embeddings.dtype,
            device=device
        )

        hidden_states = embeddings
        for layer in text_model.encoder.layers:
            layer_output = layer(hidden_states, attention_mask, causal_mask)
            hidden_states = layer_output[0] if isinstance(layer_output, tuple) else layer_output

        hidden_states = text_model.final_layer_norm(hidden_states)
        text_features = hidden_states[:, -1, :]

        return text_features

    def forward(self, image_feat, auxiliary_image_feat=None, freeze_auxiliary_text=False):
        """freeze_auxiliary_text: if True the auxiliary-side prompt generation
        and text encoding are run under no_grad, i.e. T^B is treated as a
        constant and receives no gradient."""
        auxiliary_prompts, forgery_oriented_prompts = self.prompt_learner(
            image_feat,
            auxiliary_image_features=auxiliary_image_feat,
            detach_auxiliary=freeze_auxiliary_text
        )

        if freeze_auxiliary_text:
            with torch.no_grad():
                auxiliary_text_feat = self.encode_text_prompts(auxiliary_prompts)
            auxiliary_text_feat = auxiliary_text_feat.detach()
        else:
            auxiliary_text_feat = self.encode_text_prompts(auxiliary_prompts)

        forgery_oriented_text_feat = self.encode_text_prompts(forgery_oriented_prompts)

        auxiliary_feat = self.auxiliary_encoder(image_feat, auxiliary_text_feat)
        forgery_oriented_feat = self.forgery_oriented_encoder(image_feat, forgery_oriented_text_feat)

        return (auxiliary_feat, forgery_oriented_feat,
                auxiliary_text_feat, forgery_oriented_text_feat)
