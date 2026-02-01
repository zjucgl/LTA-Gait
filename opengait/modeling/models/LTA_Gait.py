# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import torch
import torch.nn as nn
import torch.utils.checkpoint
from einops import rearrange
from torch.nn import functional as F
from functools import partial
import math

# 适配引用
from ..base_model import BaseModel
from .BigGait_utils import Baseline_Share  

# =========================================================================
#  SECTION 1: VideoMamba Adapter (AATA / HSTA Module)
# =========================================================================

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False
    print("\n[Warning] 'mamba_ssm' not installed. Switching to Pure PyTorch implementation.")

class PurePyTorchMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # d_conv is dynamic based on layer depth (Multi-scale support)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner, out_channels=self.d_inner,
            kernel_size=d_conv, bias=True, 
            groups=self.d_inner, padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, S, C = x.shape
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)
        x_inner = x_inner.transpose(1, 2)
        x_inner = self.conv1d(x_inner)[:, :, :S]
        x_inner = x_inner.transpose(1, 2)
        x_inner = F.silu(x_inner)
        dt = F.softplus(self.dt_proj(self.x_proj(x_inner)[:, :, :self.dt_rank]))
        gate = torch.sigmoid(dt) 
        y = x_inner * gate 
        y = y * F.silu(z)
        out = self.out_proj(y)
        return self.dropout(out)

class VideoMambaAdapter(nn.Module):
    """
    Hierarchical Spatiotemporal Adapter (HSTA).
    Supports dynamic temporal receptive fields via 'd_conv'.
    """
    def __init__(self, d_model, d_state=8, d_conv=4, expand=2, dropout=0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        
        # Mamba with Dynamic Kernel Size (d_conv)
        # Shallow layers -> small d_conv (Micro-motion)
        # Deep layers -> large d_conv (Gait Cycle)
        if HAS_MAMBA:
            self.mamba = Mamba(
                d_model=d_model, d_state=d_state, d_conv=d_conv, 
                expand=expand, use_fast_path=True
            )
        else:
            self.mamba = PurePyTorchMambaBlock(
                d_model=d_model, d_state=d_state, d_conv=d_conv, 
                expand=expand, dropout=dropout
            )
        
        # Dual-Gating Mechanism: Part 2 (Soft Semantic Gating)
        self.gamma = nn.Linear(d_model, d_model)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

        # Zero-initialization for stability
        # Ensures the adapter acts as an identity function initially
        nn.init.constant_(self.gamma.bias, -6.0) 
        nn.init.zeros_(self.gamma.weight)

    def forward(self, x, seq_len):
        n_s, c, h, w = x.size()
        n = n_s // seq_len
        
        # 1. Spatial Squeeze
        x_gap = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        x_seq = x_gap.view(n, seq_len, c)
        
        # 2. Temporal Modeling (Mask-Free State Evolution happens here)
        # Input 'x_seq' is already masked (cleaned) before entering this module
        residual = x_seq
        x_norm = self.norm(x_seq)
        x_mamba = self.mamba(x_norm)
        x_seq_out = residual + self.dropout(x_mamba)
        
        # 3. Dynamic Temporal Excitation (Soft Gating)
        gates = self.sigmoid(self.gamma(x_seq_out)) # [N, S, C]
        
        # 4. Injection
        gates_reshaped = gates.view(n, seq_len, c, 1, 1)
        x_reshaped = x.view(n, seq_len, c, h, w)
        out = x_reshaped * (1 + gates_reshaped)
        out = out.view(n_s, c, h, w)
        
        return out, gates

# =========================================================================
#  SECTION 2: Original Components
# =========================================================================

class infoDistillation(nn.Module):
    def __init__(self, source_dim, target_dim, p, softmax):
        super(infoDistillation, self).__init__()
        self.dropout = nn.Dropout(p=p)
        self.bn_s = nn.BatchNorm1d(source_dim, affine=False)
        self.bn_t = nn.BatchNorm1d(target_dim, affine=False)
        self.down_sampling = nn.Linear(source_dim, target_dim)
        self.up_sampling = nn.Linear(target_dim, source_dim)
        self.softmax = softmax
        self.mse = nn.MSELoss()

    def forward(self, x, mse=True):
        d_x = self.down_sampling(self.bn_s(self.dropout(x)))
        d_x = F.softmax(d_x, dim=1)
        if mse:
            u_x = self.up_sampling(d_x)
            return d_x, torch.mean(self.mse(u_x, x))
        else:
            return d_x, None

class ResizeToHW(torch.nn.Module):
    def __init__(self, target_size):
        super().__init__()
        self.target_size = target_size

    def forward(self, x):
        return F.interpolate(x, size=self.target_size, mode='bilinear', align_corners=False)

# =========================================================================
#  SECTION 3: Main Model Class (Framework)
# =========================================================================

class MyBiggerGait_Temporal_Mamba_more(BaseModel): 
    def build_network(self, model_cfg):
        self.pretrained_lvm = model_cfg["pretrained_lvm"]
        self.pretrained_mask_branch = model_cfg["pretrained_mask_branch"]
        self.image_size = model_cfg["image_size"]
        self.sils_size = model_cfg["sils_size"]
        self.f4_dim = model_cfg['source_dim']
        self.num_unknown = model_cfg["num_unknown"]
        self.total_layer_num = model_cfg["total_layer_num"] 
        self.group_layer_num = model_cfg["group_layer_num"] 
        self.head_num = model_cfg["head_num"] 
        
        self.num_FPN = self.total_layer_num // self.group_layer_num
        self.Gait_Net = Baseline_Share(model_cfg)  

        # -----------------------------------------------------------
        # Implementation of Hierarchical Temporal Adaptation (HTA)
        # -----------------------------------------------------------
        self.Temporal_Adapter = nn.ModuleList()
        
        # Calculate split point for hierarchical design
        # Divide the network depth into two stages
        split_point = self.num_FPN // 2
        
        for i in range(self.num_FPN):
            # Principle: Granularity-Match
            # Shallow groups (Texture/Edges) -> Small Kernel (3)
            # Deep groups (Semantics/Pose)   -> Large Kernel (5)
            current_kernel = 4 if i < split_point else 4
            
            self.Temporal_Adapter.append(
                VideoMambaAdapter(
                    d_model=self.f4_dim * self.group_layer_num,
                    d_conv=current_kernel  # Inject Multi-scale Receptive Field
                )
            )

        self.HumanSpace_Conv = nn.ModuleList([ 
                nn.Sequential(
                    nn.BatchNorm2d(self.f4_dim*self.group_layer_num, affine=False),
                    nn.Conv2d(self.f4_dim*self.group_layer_num, self.f4_dim//2, kernel_size=1),
                    nn.BatchNorm2d(self.f4_dim//2, affine=False),
                    nn.GELU(),
                    nn.Conv2d(self.f4_dim//2, self.num_unknown, kernel_size=1),
                    ResizeToHW((self.sils_size*2, self.sils_size)),
                    nn.BatchNorm2d(self.num_unknown, affine=False),
                    nn.Sigmoid()
                ) for _ in range(self.num_FPN)
            ])
        self.Mask_Branch = infoDistillation(**model_cfg["Mask_Branch"])

    def init_DINOv2(self):
        from transformers import Dinov2Config, Dinov2Model
        config = Dinov2Config.from_pretrained(self.pretrained_lvm + "/config.json")
        self.Backbone = Dinov2Model.from_pretrained(
            self.pretrained_lvm, 
            config=config,
        )
        self.Backbone.cpu()
        self.msg_mgr.log_info(f'load model from: {self.pretrained_lvm}')

    def init_Mask_Branch(self):
        self.msg_mgr.log_info(f'load model from: {self.pretrained_mask_branch}')
        load_dict = torch.load(self.pretrained_mask_branch, map_location=torch.device("cpu"))['model']
        msg = self.Mask_Branch.load_state_dict(load_dict, strict=True)
        self.msg_mgr.log_info(f"=> loaded successfully '{self.pretrained_mask_branch}'")

    def init_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.affine:
                    nn.init.normal_(m.weight.data, 1.0, 0.02)
                    nn.init.constant_(m.bias.data, 0.0)
        self.init_DINOv2()
        self.init_Mask_Branch()
        self.Backbone.eval()
        self.Backbone.requires_grad_(False)
        self.Mask_Branch.eval()
        self.Mask_Branch.requires_grad_(False)
        self.msg_mgr.log_info("=> init successfully")

    def preprocess(self, sils, image_size, mode='bilinear'):
        return F.interpolate(sils, (image_size*2, image_size), mode=mode, align_corners=False)

    def min_max_norm(self, x):
        return (x - x.min())/(x.max() - x.min())

    # =======================================================
    # Helper for Checkpointing: Wraps the trainable layer logic
    # =======================================================
    @staticmethod
    def _forward_layer_impl(feat, mask, adapter_module, conv_module, seq_len_val):
        """
        Implementation of Anatomy-Informed Dual-Gating:
        1. Hard Spatial Gating (Topology Constraint): Mask * Feat -> Prevents noise propagation into Mamba.
        2. Soft Temporal Gating (Quality Awareness): Mamba -> Sigmoid Gate -> Suppresses occlusion.
        """
        # --- Dual-Gating Part 1: Anatomy-Aware Masking (Pre-Mamba) ---
        # "Topology-Constraint": Force input to zero outside human manifold.
        # This ensures Mamba's state transition (h_t) is not corrupted by background noise.
        # [修改确认]：Mask 必须在 Adapter 之前应用
        feat = feat * mask
        
        # --- Temporal Modeling & Part 2: Soft Gating ---
        # Adapter 接收的是已经纯化（无背景）的特征
        feat, gates = adapter_module(feat, seq_len=seq_len_val)
        
        # HumanSpace Conv
        feat = conv_module(feat)
        
        return feat, gates

    def forward(self, inputs):
        ipts, labs, ty, vi, seqL = inputs
        rgb = ipts[0]
        del ipts

        rgb_chunks = torch.chunk(rgb, (rgb.size(1)//96)+1, dim=1)
        all_outs = []
        
        all_layer_gates = [] 

        for chunk_idx, rgb_img in enumerate(rgb_chunks):
            # ************************************************************************
            # Part 1: Frozen Backbone (No Gradient Needed)
            # ************************************************************************
            with torch.no_grad():
                n,s,c,h,w = rgb_img.size()
                rgb_img = rearrange(rgb_img, 'n s c h w -> (n s) c h w').contiguous()
                outs = self.preprocess(rgb_img, self.image_size)
                outs = self.Backbone(outs,output_hidden_states=True).hidden_states[1:] 

                intermediates = partial(nn.LayerNorm, eps=1e-6)(self.f4_dim*len(outs), elementwise_affine=False)(torch.concat(outs, dim=-1))[:,1:]
                intermediates = rearrange(intermediates.view(n, s, self.image_size//7, self.image_size//14, -1), 'n s h w c -> (n s) c h w').contiguous()
                intermediates = list(torch.chunk(intermediates, self.total_layer_num, dim=1))

                # Mask Generation
                human_mask = partial(nn.LayerNorm, eps=1e-6)(self.f4_dim, elementwise_affine=False)(outs[-1])[:,1:].contiguous()
                human_mask, _ = self.Mask_Branch(human_mask.view(-1, self.f4_dim), mse=False)
                human_mask = (human_mask[:,1] > 0.5).float() 
                
                # Masks
                human_mask_feat = human_mask.view(n*s, 1, self.image_size//7, self.image_size//14)
                human_mask_vis = self.preprocess(human_mask_feat, self.sils_size).detach().clone()

            # Grouping
            intermediates = [torch.cat(intermediates[i:i+self.group_layer_num], dim=1).contiguous() for i in range(0, self.total_layer_num, self.group_layer_num)]
            
            # ************************************************************************
            # Part 2: Trainable Layers with Gradient Checkpointing
            # ************************************************************************
            processed_intermediates = []
            current_chunk_gates = []

            for i in range(self.num_FPN):
                # Checkpoint wrapper logic
                if self.training:
                    # 使用 checkpoint 运行 _forward_layer_impl
                    # 注意：intermediates[i] 来自 frozen backbone，没有梯度
                    # 但 adapter 和 conv 模块有梯度。
                    # use_reentrant=False (PyTorch 1.11+) 可以安全处理这种情况。
                    feat, gates = torch.utils.checkpoint.checkpoint(
                        self._forward_layer_impl,
                        intermediates[i],           # input
                        human_mask_feat.detach(),   # mask
                        self.Temporal_Adapter[i],   # module 1 - contains Mamba
                        self.HumanSpace_Conv[i],    # module 2
                        s,                          # int arg
                        use_reentrant=False
                    )
                else:
                    # 推理模式直接调用
                    feat, gates = self._forward_layer_impl(
                        intermediates[i],
                        human_mask_feat.detach(),
                        self.Temporal_Adapter[i],
                        self.HumanSpace_Conv[i],
                        s
                    )

                if chunk_idx == 0:
                    current_chunk_gates.append(gates)

                processed_intermediates.append(feat)
            
            if chunk_idx == 0:
                all_layer_gates = current_chunk_gates

            intermediates = processed_intermediates
            intermediates = torch.concat(intermediates, dim=1)
            
            # Double Check Masking (Post-processing safeguard)
            intermediates = intermediates * (human_mask_vis > 0.5).to(intermediates)
            intermediates = rearrange(intermediates.view(n, s, -1, self.sils_size*2, self.sils_size), 'n s c h w -> n c s h w').contiguous()

            # --- Checkpointing for Gait_Net (3D CNN) ---
            if self.training:
                # intermediates 此时带有来自 Adapter/Conv 的梯度，符合 Checkpoint 要求
                outs = torch.utils.checkpoint.checkpoint(
                    self.Gait_Net.test_1, 
                    intermediates, 
                    use_reentrant=False
                )
            else:
                outs = self.Gait_Net.test_1(intermediates)
                
            all_outs.append(outs)

        embed_list, log_list = self.Gait_Net.test_2(torch.cat(all_outs, dim=2), seqL)
        
        if self.training:
            vis_dict = {
                'image/rgb_img': rgb_img.view(n*s, c, h, w)[:5].float(),
                'image/human_mask': self.min_max_norm(human_mask_vis.view(n*s, -1, self.sils_size*2, self.sils_size)[:5].float()),
            }

            if len(all_layer_gates) > 0:
                for i, gates_tensor in enumerate(all_layer_gates):
                    g = gates_tensor[:1] 
                    vis_gate = g.permute(0, 2, 1).unsqueeze(1).float()
                    vis_dict[f'image/gates_layer_{i}'] = vis_gate

            retval = {
                'training_feat': {
                    'triplet': {'embeddings': torch.concat(embed_list, dim=-1), 'labels': labs},
                    'softmax': {'logits': torch.concat(log_list, dim=-1), 'labels': labs},
                },
                'visual_summary': vis_dict,
                'inference_feat': {
                    'embeddings': torch.concat(embed_list, dim=-1),
                }
            }
        else:
            retval = {
                'training_feat': {},
                'visual_summary': {},
                'inference_feat': {
                    'embeddings': torch.concat(embed_list, dim=-1),
                }
            }
        return retval