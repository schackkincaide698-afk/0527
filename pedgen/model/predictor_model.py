"""Lightning wrapper for standalone Predictor training."""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from torch.optim.lr_scheduler import MultiStepLR


class PredictorModel(LightningModule):
    """Lightning model for standalone global planning predictor."""

    def __init__(
            self,
            gpus: int,
            batch_size_per_device: int,
            latent_dim: int,
            optimizer_conf: Dict,
            lr_scheduler_conf: Dict,
            loss_weights: Dict,
            use_image: bool = True,
    ) -> None:
        super().__init__()
        self.use_image = use_image
        self.num_semantic_classes = 19
        self.num_plan_steps = 3
        self.max_scene_tokens = 1024
        self.scene_voxel_points = [16, 12, 16]# 场景体素划分
        sem_dim = latent_dim // 2
        xyz_dim = latent_dim - sem_dim

        self.scene_xyz_embed = nn.Sequential(
            nn.Linear(3, xyz_dim),
            nn.ReLU(inplace=True),
            nn.Linear(xyz_dim, xyz_dim),
        )# 场景 token 的前三维坐标通过 MLP 编码

        self.scene_semantic_embed = nn.Embedding(self.num_semantic_classes, sem_dim)# 语义类别通过 embedding 编码
        self.scene_token_embed = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
        )# 坐标和语义拼接后，经过 scene_token_embed 融合

        self.scene_memory_norm = nn.LayerNorm(latent_dim)
        self.scene_memory_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=4,
                dim_feedforward=latent_dim * 4,
                dropout=0.1,
                batch_first=True,
                activation="gelu",
            ),
            num_layers=2,
        )# 用2层 Transformer Encoder 得到 scene_memory。

        self.autoreg_pos_embed = nn.Parameter(
            torch.randn(1, self.num_plan_steps, latent_dim) * 0.02)
        self.autoreg_input_embed = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=latent_dim,
            nhead=4,
            dim_feedforward=latent_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.autoreg_decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)
        self.autoreg_out_norm = nn.LayerNorm(latent_dim)
        self.autoreg_out_head = nn.Linear(latent_dim, 3)

        self.gpus = gpus
        self.batch_size_per_device = batch_size_per_device
        self.optimizer_conf = optimizer_conf
        self.lr_scheduler_conf = lr_scheduler_conf

        self.loss_goal_seq_weight = float(loss_weights.get("goal_seq", 1.0))
        self.loss_full_traj_weight = float(loss_weights.get("full_traj", 0.02))
        self.loss_env_weight = float(loss_weights.get("env", 0.05))

    def build_pred_traj_150(self, gt_init_pos: torch.Tensor,
                            pred_goal_rel_seq: torch.Tensor,
                            horizon: int = 150,
                            gt_traj_150_mask: torch.Tensor = None) -> torch.Tensor:
        '''输入：
            gt_init_pos:        [B, 3]
            pred_goal_rel_seq: [B, 3, 3]
            gt_traj_150_mask:  [B, 150]，可选，表示 gt_traj_150 中哪些点是有效的'''
        seg_pairs = [(0, 60), (60, 120), (120, 149)]
        traj = torch.zeros(
            (pred_goal_rel_seq.shape[0], horizon, 3),
            device=pred_goal_rel_seq.device,
            dtype=pred_goal_rel_seq.dtype,
        )
        traj[:, 0, :] = gt_init_pos
        if gt_traj_150_mask is not None:# 如果样本的GT轨迹<150帧，就只在有效长度内生成轨迹，超过有效帧之后保持不动。
            valid_counts = gt_traj_150_mask.to(pred_goal_rel_seq.device).sum(dim=1).long()
            last_valid = torch.clamp(valid_counts - 1, min=0, max=horizon - 1)
        else:
            last_valid = torch.full(
                (pred_goal_rel_seq.shape[0],),
                horizon - 1,
                dtype=torch.long,
                device=pred_goal_rel_seq.device,
            )

        for seg_idx, (start_idx, end_idx) in enumerate(seg_pairs):
            seg_goal = pred_goal_rel_seq[:, seg_idx, :]
            end_actual = torch.clamp(last_valid, min=start_idx, max=end_idx)
            seg_len = torch.clamp(end_actual - start_idx, min=1).float().unsqueeze(-1)
            step = seg_goal / seg_len# 每帧增量 step = 这一段总位移 / 这一段有效帧数
            for t in range(start_idx + 1, end_idx + 1):# 线性插值
                active = (end_actual >= t).unsqueeze(-1)
                traj[:, t, :] = torch.where(
                    active,
                    traj[:, t - 1, :] + step,
                    traj[:, t - 1, :],
                )
        return traj

    def compute_walkability_loss(self, pred_goal_rel_seq: torch.Tensor, gt_init_pos: torch.Tensor, batch: Dict) -> torch.Tensor:
        '''输入：
            pred_goal_rel_seq: [B, 3, 3]
            gt_init_pos:       [B, 3]
            batch["walkable_sdf"]
            batch["walkable_mask_meta"]'''
        pred_init_pos_seq = [gt_init_pos]
        for step_idx in range(pred_goal_rel_seq.shape[1] - 1):# 构造每一段的预测起点
            pred_init_pos_seq.append(
                pred_init_pos_seq[-1] + pred_goal_rel_seq[:, step_idx, :]
            )
        pred_init_pos_seq = torch.stack(pred_init_pos_seq, dim=1)
        seg_end_pos_seq = pred_init_pos_seq + pred_goal_rel_seq# 每一段终点

        num_interp = 20   # 每段取20个插值点
        interp = torch.linspace(
            0.0, 1.0, num_interp, device=pred_goal_rel_seq.device
        ).view(1, 1, num_interp, 1)

        traj_points = (
            pred_init_pos_seq.unsqueeze(2) * (1.0 - interp) +
            seg_end_pos_seq.unsqueeze(2) * interp
        )
        # 可行走区域SDF是二维平面上的，只取水平平面的x,z坐标，不用y轴高度
        # traj_xz = traj_points[..., [0, 2]].reshape(pred_goal_rel_seq.shape[0], -1, 2)
        traj_xz = traj_points[..., [0, 2]]

        init_xz = gt_init_pos[:, [0, 2]].unsqueeze(1).unsqueeze(2)
        traj_xz_local = traj_xz - init_xz# 将轨迹点转换到以初始位置为原点的局部坐标系，和walkable_sdf的坐标系对齐

        walkable_sdf = batch["walkable_sdf"].to(pred_goal_rel_seq.device)
        # 所在坐标系和网格参数的元信息  grid_size: [-8, 8, -2, 2, -2, 16]   grid_points: [40, 40, 40]
        walkable_mask_meta = batch["walkable_mask_meta"].to(pred_goal_rel_seq.device)

        x_min = walkable_mask_meta[:, 0:1]
        x_max = walkable_mask_meta[:, 1:2]
        z_min = walkable_mask_meta[:, 2:3]
        z_max = walkable_mask_meta[:, 3:4]

        if walkable_mask_meta.shape[1] >= 8:
            valid_mask = walkable_mask_meta[:, 7] > 0.5
        else:
            valid_mask = torch.ones(
                walkable_mask_meta.shape[0],
                dtype=torch.bool,
                device=walkable_mask_meta.device,
            )

        seg_mask = batch.get("gt_goal_rel_seq_mask", None)
        if seg_mask is not None:
            seg_mask = seg_mask.to(pred_goal_rel_seq.device) > 0.5
        else:
            seg_mask = torch.ones(
                pred_goal_rel_seq.shape[0],
                pred_goal_rel_seq.shape[1],
                dtype=torch.bool,
                device=pred_goal_rel_seq.device,
            )

        point_mask = seg_mask.unsqueeze(-1).expand(-1, -1, num_interp).reshape(pred_goal_rel_seq.shape[0], -1)
        traj_xz_local = traj_xz_local.reshape(pred_goal_rel_seq.shape[0], -1, 2)

        # grid_sample要求将真实世界坐标归一化到[-1, 1]
        u = (traj_xz_local[..., 0] - x_min) / (x_max - x_min + 1e-6) * 2.0 - 1.0
        v = (traj_xz_local[..., 1] - z_min) / (z_max - z_min + 1e-6) * 2.0 - 1.0
        uv = torch.stack([u, v], dim=-1).unsqueeze(2)  # [B, N, 1, 2]

        # 对轨迹点位置进行双线性采样，得到每个预测轨迹点对应的SDF值(在场景上查询)
        # SDF = dist_in - dist_out
        sampled_sdf = F.grid_sample(
            walkable_sdf,
            uv,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1).squeeze(-1)

        sampled_sdf = torch.nan_to_num(sampled_sdf, nan=0.0, posinf=0.0, neginf=-100.0)

        # 公式：L_env = mean[max(0, 0.2 - sdf)]
        # 0.2是安全距离：不仅要落在可行走区域内，还要尽量距离边界至少0.2个场景单位
        # 如果轨迹点在可行走区域内部，并且 SDF >= 0.2，则loss = 0
        # 如果在可行走区域内部，但 SDF < 0.2，loss = 0.2 - SDF
        # 如果在不可行走区域内部，loss = 0.2 + |SDF|
        clearance = 0.2
        point_loss = torch.relu(clearance - sampled_sdf)
        point_loss = point_loss * point_mask.float()
        denom = torch.clamp(point_mask.float().sum(dim=1), min=1.0)#仅对有效段插值点计算
        loss_per_sample = point_loss.sum(dim=1) / denom

        valid_samples = valid_mask & (point_mask.sum(dim=1) > 0)
        if valid_samples.any():
            return loss_per_sample[valid_samples].mean()
        return pred_goal_rel_seq.new_tensor(0.0)

    def compute_goal_seq_loss(self, pred_goal_rel_seq: torch.Tensor,
                              batch: Dict) -> torch.Tensor:
        '''输入：
            pred_goal_rel_seq: [B, 3, 3]
            gt_goal_rel_seq:   [B, 3, 3]
            gt_goal_rel_seq_mask: [B, 3]'''
        if "gt_goal_rel_seq" not in batch:
            return torch.tensor(0.0, device=pred_goal_rel_seq.device)

        gt_goal_rel_seq = batch["gt_goal_rel_seq"].to(pred_goal_rel_seq.device)
        gt_goal_rel_seq_mask = batch.get("gt_goal_rel_seq_mask", None)

        if gt_goal_rel_seq_mask is None:
            return F.l1_loss(pred_goal_rel_seq, gt_goal_rel_seq)

        # mask = 1 时计算有效段的 loss
        seq_mask = gt_goal_rel_seq_mask.to(pred_goal_rel_seq.device).unsqueeze(-1)
        seq_diff = torch.abs(pred_goal_rel_seq - gt_goal_rel_seq)
        denom = torch.clamp(seq_mask.sum() * pred_goal_rel_seq.shape[-1], min=1.0)# 有效帧数量 × 3维坐标 = 有效坐标数量
        return (seq_diff * seq_mask).sum() / denom# 分子是所有有效坐标误差的总和，分母是有效坐标数量，得到平均 L1 误差

    def get_scheduled_sampling_prob(self) -> float:
        # 第1段：一定从 gt_init_pos 开始预测 pred_goal_rel_1
        # 第1段之后：按概率选择 GT终点 或 预测终点 作为第2段输入
        # 第2段之后：按概率选择 GT终点 或 预测终点 作为第3段输入
        # 第3段：只输出预测位移，不再做下一步反馈
        current_epoch = getattr(self, "current_epoch", 0)
        max_epochs = getattr(getattr(self, "trainer", None), "max_epochs", 1) or 1
        epoch_ratio = float(current_epoch) / float(max_epochs)
        if epoch_ratio < 0.2:
            return 1.0
        if epoch_ratio < 0.8:
            return (0.8 - epoch_ratio) / 0.6
        return 0.0

    def predict_goal_rel_seq(self, batch: Dict) -> torch.Tensor:
        if "scene_tokens" not in batch:
            raise RuntimeError("scene_tokens is required for predictor")
        scene_points = batch["scene_tokens"].to(self.autoreg_pos_embed.device)
        if "gt_init_pos" not in batch:
            raise RuntimeError("gt_init_pos is required for predictor")
        gt_init_pos = batch["gt_init_pos"].to(scene_points.device)
        gt_goal_rel_seq = batch.get("gt_goal_rel_seq", None)
        gt_goal_rel_seq_mask = batch.get("gt_goal_rel_seq_mask", None)
        scheduled_sampling_prob = float(batch.get("scheduled_sampling_prob", 0.0))
        if gt_goal_rel_seq is not None:
            gt_goal_rel_seq = gt_goal_rel_seq.to(scene_points.device)
        if gt_goal_rel_seq_mask is not None:
            gt_goal_rel_seq_mask = gt_goal_rel_seq_mask.to(scene_points.device)

        scene_xyz = scene_points[..., :3]
        scene_semantic_idx = scene_points[..., 3].long().clamp(
            min=0, max=self.num_semantic_classes - 1)

        scene_xyz_feat = self.scene_xyz_embed(scene_xyz)
        scene_sem_feat = self.scene_semantic_embed(scene_semantic_idx)
        scene_tokens = self.scene_token_embed(
            torch.cat([scene_xyz_feat, scene_sem_feat], dim=-1))
        scene_memory = self.scene_memory_encoder(
            self.scene_memory_norm(scene_tokens))

        feedback_history_list = [gt_init_pos]
        pred_goal_rel_seq = []

        for step_idx in range(self.num_plan_steps):
            history_pos = torch.stack(feedback_history_list, dim=1)
            decoder_input = self.autoreg_input_embed(history_pos)
            decoder_input = decoder_input + self.autoreg_pos_embed[:, :decoder_input.shape[1], :]

            seq_len = decoder_input.shape[1]
            tgt_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=decoder_input.device, dtype=torch.bool),
                diagonal=1
            )

            decoded = self.autoreg_decoder(
                tgt=decoder_input,
                memory=scene_memory,
                tgt_mask=tgt_mask,
            )# decoder_input之间做self-attention, decoder_input对scene_memory做cross-attention
            pred_goal_rel = self.autoreg_out_head(self.autoreg_out_norm(decoded[:, -1, :]))# 输出当前段位移
            pred_goal_rel_seq.append(pred_goal_rel)

            next_pred_pos = feedback_history_list[-1] + pred_goal_rel
            if step_idx < self.num_plan_steps - 1:
                next_input_pos = next_pred_pos
                if self.training and gt_goal_rel_seq is not None and gt_goal_rel_seq_mask is not None:
                    gt_rel = gt_goal_rel_seq[:, step_idx, :]
                    next_gt_pos = feedback_history_list[-1] + gt_rel
                    use_gt_rand = (
                        torch.rand(gt_goal_rel_seq_mask.shape[0], device=scene_points.device) <
                        scheduled_sampling_prob
                    )
                    use_gt_valid = gt_goal_rel_seq_mask[:, step_idx] > 0.5
                    use_gt = (use_gt_rand & use_gt_valid).unsqueeze(-1)
                    next_input_pos = torch.where(use_gt, next_gt_pos, next_pred_pos)
                feedback_history_list.append(next_input_pos)

        return torch.stack(pred_goal_rel_seq, dim=1)

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        gt_init_pos = batch["gt_init_pos"].to(self.autoreg_pos_embed.device)
        pred_goal_rel_seq = self.predict_goal_rel_seq(batch)

        output = {"pred_goal_rel_seq": pred_goal_rel_seq}
        if "gt_traj_150" in batch:
            gt_traj_150 = batch["gt_traj_150"].to(pred_goal_rel_seq.device)
            gt_traj_150_mask = batch.get("gt_traj_150_mask", None)
            if gt_traj_150_mask is not None:
                gt_traj_150_mask = gt_traj_150_mask.to(pred_goal_rel_seq.device)
            pred_traj_150 = self.build_pred_traj_150(
                gt_init_pos,
                pred_goal_rel_seq,
                horizon=gt_traj_150.shape[1],
                gt_traj_150_mask=gt_traj_150_mask,
            )
            if gt_traj_150_mask is not None:
                traj_mask = gt_traj_150_mask.unsqueeze(-1)
                traj_diff = torch.abs(pred_traj_150 - gt_traj_150)
                traj_denom = torch.clamp(traj_mask.sum() * traj_diff.shape[-1], min=1.0)
                loss_full_traj = (traj_diff * traj_mask).sum() / traj_denom
            else:
                loss_full_traj = F.l1_loss(pred_traj_150, gt_traj_150)
        else:
            loss_full_traj = torch.tensor(0.0, device=pred_goal_rel_seq.device)

        loss_env = self.compute_walkability_loss(pred_goal_rel_seq, gt_init_pos, batch)
        loss_goal_seq = self.compute_goal_seq_loss(pred_goal_rel_seq, batch)
        output["loss_goal_seq"] = loss_goal_seq
        output["loss_full_traj"] = loss_full_traj
        output["loss_env"] = loss_env
        output["gt_init_pos"] = gt_init_pos
        return output
    
    def training_step(self, batch: Dict) -> torch.Tensor:
        predictor_batch = dict(batch)
        scheduled_sampling_prob = self.get_scheduled_sampling_prob()
        predictor_batch["scheduled_sampling_prob"] = scheduled_sampling_prob
        predictor_out = self(predictor_batch)
        loss_goal_seq = predictor_out["loss_goal_seq"]
        loss_full_traj = predictor_out["loss_full_traj"]
        loss_env = predictor_out["loss_env"]

        loss = (
            self.loss_goal_seq_weight * loss_goal_seq +
            self.loss_full_traj_weight * loss_full_traj +
            self.loss_env_weight * loss_env
        )

        self.log("train/loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/loss_goal_seq", loss_goal_seq, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/loss_full_traj", loss_full_traj, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/loss_env", loss_env, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/scheduled_sampling_prob", scheduled_sampling_prob, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        return loss

    def eval_step(self, batch: Dict) -> Dict[str, torch.Tensor]:
        pred_goal_rel_seq = self.predict_goal_rel_seq(batch)
        out_dict = {"pred_goal_rel_seq": pred_goal_rel_seq}
        if "meta" in batch:
            out_dict["meta"] = batch["meta"]
        return out_dict

    def validation_step(self, batch: Dict) -> Dict[str, torch.Tensor]:
        predictor_out = self(batch)
        loss_goal_seq = predictor_out["loss_goal_seq"]
        loss_full_traj = predictor_out["loss_full_traj"]
        loss_env = predictor_out["loss_env"]

        loss = (
            self.loss_goal_seq_weight * loss_goal_seq +
            self.loss_full_traj_weight * loss_full_traj +
            self.loss_env_weight * loss_env
        )

        self.log("val/loss", loss, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        self.log("val/loss_goal_seq", loss_goal_seq, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        self.log("val/loss_full_traj", loss_full_traj, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        self.log("val/loss_env", loss_env, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        return self.eval_step(batch)

    def test_step(self, batch: Dict) -> Dict[str, torch.Tensor]:
        return self.eval_step(batch)

    def configure_optimizers(self):
        lr = self.optimizer_conf["basic_lr_per_img"] * self.batch_size_per_device * self.gpus
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-7)
        scheduler = MultiStepLR(
            optimizer,
            milestones=self.lr_scheduler_conf["milestones"],
            gamma=self.lr_scheduler_conf["gamma"],
        )
        return [[optimizer], [scheduler]]