import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GAM(nn.Module):
    """
    GAM: 全局注意力機制 (Global Attention Mechanism)
    透過保留 3D 空間與通道資訊，進行跨維度特徵強化，有效抑制 PCB 背景雜訊。
    """

    # YOLO 官方習慣用 c1 代表輸入通道，c2 代表輸出通道
    def __init__(self, c1, c2, rate=4):
        super(GAM, self).__init__()

        # 注意力機制通常不改變通道數，所以 c1 必須等於 c2
        assert c1 == c2, "GAM 作為即插即用模組，輸入與輸出通道數應保持一致"
        c = c1

        # === 1. 通道注意力子模組 (Channel Attention) ===
        # 使用 MLP (多層感知機) 來學習通道之間的關係
        # rate=4 代表先將通道數壓縮成 1/4，再還原，這叫「瓶頸結構」，能強迫模型提煉精華並減少運算量
        self.channel_attention = nn.Sequential(
            nn.Linear(c, c // rate), nn.ReLU(inplace=True), nn.Linear(c // rate, c)
        )

        # === 2. 空間注意力子模組 (Spatial Attention) ===
        # 使用兩層 7x7 的大卷積核來感受空間上的關係
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(c, c // rate, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(c // rate),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // rate, c, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):
        # 獲取輸入的形狀 [Batch, Channel, Height, Width]
        b, c, h, w = x.shape

        # ==========================================
        #   第一階段：通道注意力 (Channel Attention)
        # ==========================================
        # 傳統注意力會用 Pooling 把 H 和 W 變成 1，但 GAM 為了保留全局資訊，不使用 Pooling！
        # 我們把 Channel 維度換到最後面: [B, C, H, W] -> [B, H, W, C]
        x_permute = x.permute(0, 2, 3, 1).contiguous()

        # 將資料送入 Linear 層。PyTorch 的 Linear 層只會對「最後一個維度(C)」進行運算。
        # 也就是說，它會在每一個 (x, y) 像素點上，針對所有的通道進行權重評分。
        x_out_c = self.channel_attention(x_permute)

        # 算完權重後，再把通道換回原本的位置: [B, H, W, C] -> [B, C, H, W]
        x_out_c = x_out_c.permute(0, 3, 1, 2).contiguous()

        # 透過 Sigmoid 把分數壓縮到 0 ~ 1 之間 (變成百分比)
        weight_c = torch.sigmoid(x_out_c)

        # 將原始特徵乘上通道權重 (重要的特徵保留，不重要的特徵被削弱)
        x_c = x * weight_c

        # ==========================================
        #   第二階段：空間注意力 (Spatial Attention)
        # ==========================================
        # 把剛才處理好的特徵 x_c 丟入 7x7 卷積層，評估「空間上哪個位置最重要」
        x_out_s = self.spatial_attention(x_c)

        # 一樣透過 Sigmoid 變成 0 ~ 1 的權重圖
        weight_s = torch.sigmoid(x_out_s)

        # 將特徵再次乘上空間權重
        out = x_c * weight_s

        return out


class Dysample(nn.Module):
    """利用一個極輕量的卷積層來計算「偏移量 (Offsets)」，取代傳統的放大（如最近鄰插值）。"""

    def __init__(self, in_channels, scale_factor=2, groups=4):
        """
        初始化參數：
        :param in_channels: 輸入的特徵圖通道數 (例如 256, 512)
        :param scale: 上採樣的放大倍率，YOLO 預設為 2 倍
        :param groups: 為了減少參數量，將通道分組共享偏移量，預設為 4 組
        """
        super(Dysample, self).__init__()
        self.scale_factor = scale_factor
        self.in_channels = in_channels
        self.groups = groups

        # 確保輸入通道能被組數整除，否則後續 reshape 會報錯
        assert in_channels % groups == 0, "in_channels 必須能被 groups 整除"

        # 核心：使用 1x1 卷積來生成「偏移量」
        # 為什麼輸出通道是 2 * groups * scale^2？
        # 因為放大後的每個像素都需要 (x, y) 兩個方向的偏移，所以乘 2
        # 分成 groups 組，每組放大 scale * scale 倍
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * groups * (scale**2), kernel_size=1, padding=0, bias=False
        )
        # 初始化權重極小化，保證訓練初期模型能穩定收斂
        nn.init.normal_(self.offset_conv.weight, std=1e-5)

    def forward(self, x):
        # 獲取輸入的 Batch Size (B), 通道數 (C), 高度 (H), 寬度 (W)
        B, C, H, W = x.size()

        # 計算放大後的目標尺寸，每個像素都需要一個 (x,y) 座標來定位，並乘上放大面積scale^2
        O_H, O_W = H * self.scale, W * self.scale

        # === 步驟 1：生成偏移量 (Offsets) ===
        # offset 輸出形狀: [B, 2 * groups * scale^2, H, W]
        offset = self.offset_conv(x)

        # === 步驟 2：重塑偏移量以匹配座標格式 ===
        # 將 offset 拆解成 [B, groups, 2(x/y), scale_y, scale_x, H, W]
        # C通道(2 * groups * scale^2)拆成（self.groups, 2, self.scale, self.scale）
        offset = offset.view(B, self.groups, 2, self.scale, self.scale, H, W)

        # 重新排列維度，讓像素在空間上能正確對齊
        # 目標排列順序: (Batch, groups, Height, scale_y, Width, scale_x, 2)
        offset = offset.permute(0, 1, 5, 3, 6, 4, 2).contiguous()

        # 攤平合併，變成 F.grid_sample 所需的形狀: [B * groups, 放大後的高, 放大後的寬, 2]
        offset = offset.view(B * self.groups, O_H, O_W, 2)

        # === 步驟 3：生成基礎網格 (Base Grid) ===
        # 建立與放大後尺寸一樣的標準座標網格
        y_grid, x_grid = torch.meshgrid(
            torch.arange(O_H, device=x.device),
            torch.arange(O_W, device=x.device),
            indexing="ij",
        )

        #  PyTorch 的 grid_sample 規定座標必須正規化到 [-1, 1] 的範圍內
        x_grid = (x_grid + 0.5) / O_W * 2.0 - 1.0
        y_grid = (y_grid + 0.5) / O_H * 2.0 - 1.0

        # 將 x 和 y 座標疊合，形狀: [1, O_H, O_W, 2]
        base_grid = torch.stack([x_grid, y_grid], dim=-1).unsqueeze(0)

        # 將基礎網格加上我們學到的偏移量 -> 得到「動態採樣網格」
        sample_grid = base_grid + offset

        # === 步驟 4：執行分組重採樣 (Group-wise Resampling) ===
        # 為了分組採樣，我們要把輸入 x 也 reshape 一下
        # [B, C, H, W] -> [B * groups, 每一組的通道數, H, W]
        x_grouped = x.view(B * self.groups, C // self.groups, H, W)

        # 使用 F.grid_sample 將像素根據 sample_grid「抓」過來
        # align_corners=False 是目標檢測任務中保持幾何一致性的最佳設定
        out = F.grid_sample(
            x_grouped,
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        # === 步驟 5：恢復原始維度 ===
        # [B * groups, 每一組的通道數, O_H, O_W] -> [B, C, O_H, O_W]
        out = out.view(B, C, O_H, O_W)

        return out


class SimAM(nn.Module):
    """
    SimAM: 無參數注意力模組 (Simple, Parameter-Free Attention Module)
    基於神經科學中的空間抑制理論，透過計算能量函數來評估特徵的重要性。
    不會增加任何參數量，極其適合部署於輕量化 YOLO 模型。
    """

    # 為了配合 YOLO 的 YAML 解析器，必須保留 c1, c2 參數，即使這裡用不到
    def __init__(self, c1, c2, e_lambda=1e-4):
        super(SimAM, self).__init__()
        assert c1 == c2, "SimAM 不改變通道數，輸入與輸出通道必須相同"
        # lambda 是一個平滑常數，防止分母為零
        self.e_lambda = e_lambda

    def forward(self, x):
        # x shape: [Batch, Channel, Height, Width]
        b, c, h, w = x.shape

        # 取得空間維度上的像素總數 (扣除當前像素本身，所以減 1)
        n = w * h - 1

        # 步驟 1：計算每個通道在空間上的平均值 (mu)
        # mean shape: [B, C, 1, 1]
        x_mean = x.mean(dim=[2, 3], keepdim=True)

        # 步驟 2：計算每個像素與平均值的差的平方 (t - mu)^2
        x_minus_mu_square = (x - x_mean).pow(2)

        # 步驟 3：計算變異數 (variance)
        # var shape: [B, C, 1, 1]
        var = x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n

        # 步驟 4：核心能量函數的反比 (評估重要性)
        # 數學推導簡化後的結果：與平均值差異越大的像素，重要性越高
        y = x_minus_mu_square / (4 * (var + self.e_lambda)) + 0.5

        # 步驟 5：將重要性轉換為 0~1 的注意力權重，並與原圖相乘
        out = x * torch.sigmoid(y)

        return out
