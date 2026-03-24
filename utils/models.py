# models.py for method_graph_diffpool

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from utils.bbox_utils import compute_node_boxes
from torch_geometric.nn import DenseGCNConv
from torch_geometric.nn.dense.diff_pool import dense_diff_pool

from collections import OrderedDict
from torchvision.ops import FeaturePyramidNetwork as FPN
import timm



######## BEST VERSION begins ########
# class UNetFeatureExtractor(nn.Module):
#     def __init__(self, encoder_name='resnet34', pretrained=True, in_channels=1, out_channels=32, feature_size=(256, 256)):
#         super().__init__()
#         self.unet = smp.Unet(
#             encoder_name=encoder_name,
#             encoder_weights='imagenet' if pretrained else None,
#             in_channels=in_channels,
#             classes=out_channels
#         )
#         self.feature_size = feature_size

#     def forward(self, x):
#         feats = self.unet(x)
#         feats = F.interpolate(feats, size=self.feature_size, mode='bilinear', align_corners=False)
#         return feats


# class UNetIntermediateFeatureExtractor(nn.Module):
#     def __init__(self, encoder_name='resnet34', pretrained=True, in_channels=1, out_channels=32, output_size=None):
#         super().__init__()
#         self.encoder = smp.encoders.get_encoder(
#             name=encoder_name,
#             in_channels=in_channels,
#             depth=5,
#             weights='imagenet' if pretrained else None
#         )
#         self.stage_idx = 2  # Etapa intermedia (1/4 resolución)
#         self.conv = nn.Conv2d(self.encoder.out_channels[self.stage_idx], out_channels, kernel_size=1)
#         self.output_size = output_size  # Puede ser (256, 256) o None
#         self.relu = nn.ReLU()

#     def forward(self, x):
#         features = self.encoder(x)
#         num_nans = torch.isnan(features[2]).sum().item()
#         total_vals = features[2].numel()
#         ratio = num_nans / total_vals
#         x_feat = features[self.stage_idx]  # Etapa intermedia

#         out = self.relu(self.conv(x_feat))
        
#         if self.output_size is not None:
#             out = F.interpolate(out, size=self.output_size, mode='bilinear', align_corners=False)
#         return out
######## BEST VERSION ends ########




class DarknetFPNx3(nn.Module):
    """
    Backbone: (CSP)Darknet de timm (pretrained) -> FPN de torchvision
    Mantiene SOLO las escalas con stride {2, 8, 16}.
    - Entrada típica:  [B, C, 512, 512]
    - Salidas clave:   reduction_2  -> [B, out_ch, 256, 256]
                       reduction_8  -> [B, out_ch,  64,  64]
                       reduction_16 -> [B, out_ch,  32,  32]
    """
    def __init__(self,
                 model_name='cspdarknet53',  # o 'darknet53'
                 in_channels=1,
                 pretrained=False,
                 out_channels=128,
                 keep_reductions=(2, 8, 16),
                 return_level='reduction_2',  # por defecto devuelvo el 256x256
                 trainable_backbone=True,
                 return_dict=False):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            features_only=True,
            pretrained=pretrained,
            in_chans=in_channels
        )
        info = self.backbone.feature_info
        reductions = info.reduction()   # p.ej. [1, 2, 4, 8, 16, 32]
        channels   = info.channels()    # p.ej. [32, 64, 128, 256, 512, 1024]

        # Índices de las escalas que queremos conservar (2, 8, 16)
        keep_idx = [i for i, r in enumerate(reductions) if r in keep_reductions]
        assert len(keep_idx) == len(keep_reductions), f"No encontré todas las escalas {keep_reductions} en {reductions}"

        self.level_names = [f"reduction_{reductions[i]}" for i in keep_idx]
        in_channels_list = [channels[i] for i in keep_idx]

        # FPN: lateral 1x1 + 3x3; fusion top-down con suma; salidas uniformadas a out_channels
        self.fpn = FPN(in_channels_list=in_channels_list, out_channels=out_channels)

        # Congelar o entrenar backbone
        if not trainable_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.return_level = return_level
        self.return_dict  = return_dict

    def forward(self, x):
        # Backone -> lista de features en el mismo orden que feature_info
        feats_all = self.backbone(x)
        # Filtramos a los niveles elegidos y armamos el dict que espera FPN
        feats_kept = OrderedDict((name, feats_all[i])
                                 for name, i in zip(self.level_names,
                                                    [self.backbone.feature_info.reduction().index(int(name.split('_')[1]))
                                                     for name in self.level_names]))
        # OJO: lo de arriba usa index() cada vez; más eficiente:
        # feats_kept = OrderedDict((name, feats_all[idx]) for name, idx in zip(self.level_names, keep_idx))

        pyramid = self.fpn(feats_kept)  # dict con keys = self.level_names (2, 8, 16)

        if self.return_dict:
            return pyramid  # {'reduction_2': ..., 'reduction_8': ..., 'reduction_16': ...}

        return pyramid[self.return_level]







# class UNetIntermediateFeatureExtractor(nn.Module):
#     def __init__(
#         self,
#         encoder_name='efficientnet-b4',
#         pretrained=True,
#         in_channels=1,
#         out_channels=32,
#         output_size=(256, 256),
#         stage_idx=2,
#         use_dilated_context=True,
#         check_nans=False
#     ):
#         super().__init__()

#         self.encoder = smp.encoders.get_encoder(
#             name=encoder_name,
#             in_channels=in_channels,
#             depth=5,
#             weights='imagenet' if pretrained else None
#         )

#         self.stage_idx = stage_idx  # Usualmente 2 para 1/4 resolución
#         self.output_size = output_size
#         self.check_nans = check_nans

#         # Proyección de canales
#         self.proj_conv = nn.Conv2d(
#             self.encoder.out_channels[self.stage_idx],
#             out_channels,
#             kernel_size=1
#         )
#         self.relu = nn.ReLU()

#         # Bloque contextual con convoluciones dilatadas
#         self.use_dilated_context = use_dilated_context
#         if self.use_dilated_context:
#             self.context_block = nn.Sequential(
#                 nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2),
#                 nn.ReLU(),
#                 nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=4, dilation=4),
#                 nn.ReLU()
#             )

#     def forward(self, x):
#         features = self.encoder(x)
#         x_feat = features[self.stage_idx]  # e.g., 1/4 resolution

#         if self.check_nans:
#             num_nans = torch.isnan(x_feat).sum().item()
#             total_vals = x_feat.numel()
#             print(f"[Debug] NaNs in feature map: {num_nans}/{total_vals} ({num_nans / total_vals:.4f})")

#         out = self.relu(self.proj_conv(x_feat))

#         if self.use_dilated_context:
#             out = self.context_block(out)

#         if self.output_size is not None:
#             out = F.interpolate(out, size=self.output_size, mode='bilinear', align_corners=False)

#         return out






class GCNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, X, A):
        A_hat = A + torch.eye(A.size(0), device=A.device)
        D_hat = torch.diag(A_hat.sum(1).pow(-0.5))
        A_norm = D_hat @ A_hat @ D_hat
        out = self.linear(A_norm @ X)
        out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
        return F.relu(out)


# Agosto 2025
class DiffPoolLayer(nn.Module):
    def __init__(self, input_dim, assign_dim):
        super().__init__()
        self.assign_net = GCNLayer(input_dim, assign_dim)  # Ahora depende de A
        self.feat_net = nn.Linear(input_dim, input_dim)    # Opcional: puedes usar otra GCN si deseas

    def forward(self, X, A):
        logits = self.assign_net(X, A)                     # Usa A como entrada
        logits = logits.clamp(min=-30, max=30)             # Para estabilidad numérica
        S = torch.softmax(logits, dim=-1)                  # Asignación suave

        X_new = S.T @ self.feat_net(X)                     # Pooling de características
        A_new = S.T @ A @ S                                 # Pooling estructural

        return X_new, A_new, S





class GraphSAGELayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim * 2, output_dim)

    def forward(self, X, adj):
        """
        X: [N, F]
        adj: [N, N] binaria (0/1) sin normalizar
        """
        neighbor_mean = torch.matmul(adj, X) / adj.sum(1, keepdim=True).clamp(min=1)
        h = torch.cat([X, neighbor_mean], dim=1)
        return F.relu(self.linear(h))



class GATLayer(nn.Module):
    def __init__(self, input_dim, output_dim, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(input_dim, output_dim, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * output_dim, 1)))
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, X, A):
        # 1. Proyección lineal
        h = self.W(X)  # [N, F']
        N = h.size(0)

        # 2. Construcción de pares (i, j) para atención
        h_repeat_i = h.unsqueeze(1).repeat(1, N, 1)  # [N, N, F']
        h_repeat_j = h.unsqueeze(0).repeat(N, 1, 1)  # [N, N, F']
        a_input = torch.cat([h_repeat_i, h_repeat_j], dim=-1)  # [N, N, 2F']

        # 3. Calcular coeficientes de atención e_ij
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(-1))  # [N, N]

        # 4. Enmascarar conexiones no existentes
        mask = (A > 0)
        e_masked = torch.where(mask, e, torch.full_like(e, -1e9))


        # 5. Softmax para obtener α_ij
        attention = F.softmax(e_masked, dim=1)
        attention = F.dropout(attention, p=0.6, training=self.training)

        # 6. Agregación ponderada por atención
        out = torch.matmul(attention, h)

        # 7. Activación
        return F.elu(out)


class GraphProcessor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.gcn1 = GCNLayer(input_dim, input_dim)
        self.diffpool1 = DiffPoolLayer(input_dim, assign_dim=16) #64
        
        self.gcn2 = GCNLayer(input_dim, input_dim)
        self.diffpool2 = DiffPoolLayer(input_dim, assign_dim=2)  # CAMBIAR NUMERO DE NODOS DE SALIDA

    def forward(self, node_features_0, adj_matrix_0):
        
        node_features_1 = self.gcn1(node_features_0, adj_matrix_0)        
        node_features_1, adj_matrix_1, S1 = self.diffpool1(node_features_1, adj_matrix_0)
        node_features_1 = torch.nan_to_num(node_features_1, nan=0.0, posinf=1e4, neginf=-1e4)
        node_features_1 = F.normalize(node_features_1, p=2, dim=1)
        
        node_features_2 = self.gcn2(node_features_1, adj_matrix_1)                
        node_features_2, adj_matrix_2, S2 = self.diffpool2(node_features_2, adj_matrix_1)
        node_features_2 = torch.nan_to_num(node_features_2, nan=0.0, posinf=1e4, neginf=-1e4)
        node_features_2 = F.normalize(node_features_2, p=2, dim=1)
        
        Sp = S1 @ S2
        Sp = torch.softmax(Sp, dim=1) 
        node_features = [node_features_1, node_features_2]
        adj_matrix = [adj_matrix_1, adj_matrix_2]
        Ss = [S1, S2]
        return node_features, adj_matrix, Sp, Ss


    
        
        

class GraphNoduleDetector(nn.Module):
    def __init__(self, feature_extractor, d=32):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.d = d
        self.graph_net = GraphProcessor(input_dim=d)

    def get_superpixel_features(self, spx_mapped, features):
        H, W, d = features.shape
    
        unique_ids = torch.unique(spx_mapped)
        num_spx = unique_ids.numel()

        spx_mapped_remapped = spx_mapped
        superpixel_volume = F.one_hot(spx_mapped_remapped, num_classes=num_spx).float().permute(2, 0, 1)

        features_flat = features.view(-1, d)
                
        superpixel_flat = superpixel_volume.view(num_spx, -1)  # shape: [N_spx, H*W]
        sum_feat = superpixel_flat @ features_flat             # shape: [N_spx, C]
        
        counts = superpixel_flat.sum(dim=1, keepdim=True)      # shape: [N_spx, 1]
        

        counts = counts.clamp(min=1e-6)
        mean_feat = sum_feat / counts  # shape: [N_spx, C]
        
        return mean_feat, superpixel_volume



    def forward(self, image, lung_mask, super_pixels, adj_matrix):
        feats = self.feature_extractor(image)[0]        # (C, Hf, Wf)
        feats = feats.permute(1, 2, 0)                   # (Hf, Wf, C)
    
        Hs, Ws = super_pixels.shape                     # Tamaño original del mapa de superpixeles

        feats_resized = F.interpolate(
            feats.permute(2, 0, 1).unsqueeze(0),         # (1, C, Hf, Wf)
            size=(Hs, Ws),
            mode='bilinear',
            align_corners=False
        ).squeeze(0).permute(1, 2, 0)                    # (Hs, Ws, C)

        spx_mapped = super_pixels.long()                          # Ya viene remapeado correctamente
        node_features, spx_volume = self.get_superpixel_features(spx_mapped, feats_resized)
    
        node_features, adj_matrix_pooled, Sp = self.graph_net(node_features, adj_matrix)

        return node_features, adj_matrix_pooled, spx_mapped, Sp, adj_matrix



# 09/07/2025
# PREDICE DESFACES Y NO BBOXES DIRECTAMENTE

def get_anchor_grid(grid_size):
    lin = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size)
    yv, xv = torch.meshgrid(lin, lin, indexing="ij")
    return xv.flatten(), yv.flatten()  # (M,), (M,)

def get_soft_cluster_map_vizualization(spx_mapped, Sp):
    H, W = spx_mapped.shape
    device = Sp.device
    spx_ids = spx_mapped.view(-1)
    weights = Sp[spx_ids]
    cluster_ids = torch.arange(Sp.shape[1], device=device).float()
    expected_cluster = (weights * cluster_ids).sum(dim=1)
    cluster_map = expected_cluster.view(H, W) / (Sp.shape[1] - 1)
    # corrige la sigiuente linea de ser necesario:
    #print(f"cluster_map {cluster_map}")
    #print(f"torch.mean(cluster_map[0:10, 0:10]) {torch.mean(cluster_map[0:10, 0:10])}")
    cluster_map = torch.abs(cluster_map - torch.mean(cluster_map[0:10, 0:10]))
    cluster_map = (cluster_map - cluster_map.min()) / (cluster_map.max() - cluster_map.min() + 1e-8)
    return cluster_map




######### BEST VERSION begins ##########
# FUSION DE LOCAL Y GLOBAL CON CONCATENACION
# class GraphNoduleDetector_bbox(nn.Module):
#     def __init__(self, feature_extractor, d=32, B=1, num_classes=2):
#         super().__init__()
#         self.feature_extractor = feature_extractor
#         self.d = d
#         self.B = B
#         self.num_classes = num_classes
#         self.graph_net = GraphProcessor(input_dim=d)

#         self.det_head = nn.Sequential(
#             nn.Linear(d + d, d),
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(d, d),
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(d, 5 * B)
#         )

#         self.cls_head = nn.Sequential(
#             nn.Linear(d, d),
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(d, num_classes)
#         )

#     def get_superpixel_features(self, spx_mapped, features):
#         H, W, d = features.shape
#         unique_ids = torch.unique(spx_mapped)
#         num_spx = unique_ids.numel()

#         superpixel_volume = F.one_hot(spx_mapped, num_classes=num_spx).float().permute(2, 0, 1)
#         features_flat = features.view(-1, d)
#         superpixel_flat = superpixel_volume.view(num_spx, -1)
#         sum_feat = superpixel_flat @ features_flat
#         counts = superpixel_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
#         mean_feat = sum_feat / counts

#         return mean_feat, superpixel_volume

#     def get_cluster_features(self, Sp, node_features, px, py, spx_mapped):
#         """
#         Retorna una característica por cada anchor point, basada en
#         la pertenencia de su superpíxel a los nodos finales.
    
#         Inputs:
#         - Sp: (N, K) matriz de asignación superpíxeles → nodos
#         - node_features: (K, d) características de nodos finales
#         - px, py: coordenadas (1D) de anchor points
#         - spx_mapped: (H, W) IDs de superpíxeles por píxel
    
#         Output:
#         - cluster_feat: (M, d) características interpoladas por punto
#         """
#         device = node_features.device
#         s_ids = spx_mapped[py, px]        # (M,) IDs de superpíxeles por punto
#         weights = Sp[s_ids]               # (M, K) pesos hacia nodos finales
#         cluster_feat = weights @ node_features  # (M, d)
#         return cluster_feat


#     def forward(self, image, lung_mask, super_pixels, adj_matrix):
#         # --- features a la resolución de superpixels ---
#         feats = self.feature_extractor(image)[0]              # (C, Hf, Wf)
#         feats = feats.permute(1, 2, 0)                        # (Hf, Wf, C)
    
#         Hs, Ws = super_pixels.shape
    
#         feats_resized = F.interpolate(
#             feats.permute(2, 0, 1).unsqueeze(0),
#             size=(Hs, Ws),
#             mode='bilinear',
#             align_corners=False
#         ).squeeze(0).permute(1, 2, 0)                         # (Hs, Ws, C)
    
#         spx_mapped = super_pixels.long()
#         node_features_0, spx_volume = self.get_superpixel_features(spx_mapped, feats_resized)
#         node_features, adj_matrix_pooled, Sp, Ss = self.graph_net(node_features_0, adj_matrix)
#         node_features_last = node_features[-1]
    
#         # =========================
#         # Anchors en rejilla + filtro por pulmón
#         # =========================
#         grid_size = 32
#         xc_a, yc_a = get_anchor_grid(grid_size)               # en [0,1], shape (M0,)
#         device = feats_resized.device
#         xc_a = xc_a.to(device)
#         yc_a = yc_a.to(device)
    
#         # 1) Evitar límites exactos y valores inválidos
#         tiny = 1e-6
#         xc_a = torch.nan_to_num(xc_a, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0 - tiny)
#         yc_a = torch.nan_to_num(yc_a, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0 - tiny)
    
#         # 2) Índices de píxel seguros
#         px = torch.floor(xc_a * Ws).to(torch.int64).clamp_(0, Ws - 1)
#         py = torch.floor(yc_a * Hs).to(torch.int64).clamp_(0, Hs - 1)
    
#         # 3) Redimensionar lung_mask a (Hs, Ws) y binarizar
#         lm = lung_mask.float()
#         if lm.dim() == 2:                         # (H,W)
#             lm = lm.unsqueeze(0).unsqueeze(0)     # (1,1,H,W)
#         elif lm.dim() == 3:                       # (C,H,W) o (1,H,W)
#             if lm.shape[0] != 1:
#                 lm = lm[:1]
#             lm = lm.unsqueeze(0)                  # (1,1,H,W)
#         elif lm.dim() == 4:                       # (B,1,H,W) o (B,C,H,W)
#             if lm.shape[1] != 1:
#                 lm = lm[:, :1]
#         else:
#             raise ValueError(f"lung_mask dims inesperadas: {lung_mask.shape}")
    
#         lm = F.interpolate(lm.to(device), size=(Hs, Ws), mode="nearest")  # (1,1,Hs,Ws)
#         mask_bin = (lm[0, 0] > 0.5)                                       # (Hs, Ws) bool
    
#         # 4) Filtra anchors fuera del pulmón (por centro)
#         valid = mask_bin[py, px]                    # (M0,) bool
#         keep_idx = valid.nonzero(as_tuple=False).squeeze(1)
#         if keep_idx.numel() > 0:
#             px   = px[keep_idx]
#             py   = py[keep_idx]
#             xc_a = xc_a[keep_idx]
#             yc_a = yc_a[keep_idx]
#         # else: deja todos (fallback para no vaciar anchors)
    
#         # M final tras el filtrado
#         M = xc_a.shape[0]
    
#         # =========================
#         # Features por anchor y head de detección
#         # =========================
#         soft_cluster_map = get_soft_cluster_map_vizualization(spx_mapped, Sp)
#         pseudoconf = soft_cluster_map[py, px].unsqueeze(-1)               # (M, 1)
    
#         local_feat   = feats_resized[py, px, :]                           # (M, d)
#         cluster_feat = self.get_cluster_features(Sp, node_features_last, px, py, spx_mapped)  # (M, d)
#         if cluster_feat.dim() > 2:
#             cluster_feat = cluster_feat.squeeze(0)                         # [1,M,d] -> [M,d]
    
#         final_feat  = torch.cat([local_feat, cluster_feat], dim=1)         # (M, 2d)
#         raw_offsets = self.det_head(final_feat).view(M, self.B, 5)         # (M, B, 5)
    
#         tx = raw_offsets[..., 0]
#         ty = raw_offsets[..., 1]
#         tw = raw_offsets[..., 2]
#         th = raw_offsets[..., 3]
#         conf = torch.sigmoid(raw_offsets[..., 4])                          # (M, B)
    
#         # =========================
#         # Decodificación de cajas
#         # =========================
#         base_w, base_h = 0.0625, 0.0625
#         xc_pred = (xc_a.view(M, 1) + tx * base_w).clamp(0, 1)              # (M, B)
#         yc_pred = (yc_a.view(M, 1) + ty * base_h).clamp(0, 1)
#         w_pred  = (base_w * torch.exp(tw)).clamp(min=1e-2)                 # (M, B)
#         h_pred  = (base_h * torch.exp(th)).clamp(min=1e-2)
    
#         if pseudoconf.shape[1] == 1:
#             pseudoconf = pseudoconf.expand(-1, self.B)                     # (M, B)
    
#         # (M, B, 6): [cx, cy, w, h, conf, pseudoconf]
#         bboxes = torch.stack([xc_pred, yc_pred, w_pred, h_pred, conf, pseudoconf], dim=-1)
    
#         # (opcional) clasificación de nodos no se usa ahora
#         logits = [
#             [t.cpu().detach() for t in node_features],
#             [t.cpu().detach() for t in adj_matrix_pooled],
#             [t.cpu().detach() for t in Ss]
#         ]
    
#         return spx_mapped, Sp, bboxes, logits






# FUSION DE LOCAL Y GLOBAL CON ATENCION
class GraphNoduleDetector_bbox(nn.Module):
    def __init__(self, feature_extractor, d=32, B=1, num_classes=2):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.d = d
        self.B = B
        self.num_classes = num_classes

        # === NUEVO: dimensión del descriptor de covarianza (vech con diagonal) ===
        self.cov_dim = d * (d + 1) // 2

        # === NUEVO: proyector cov_dim -> d para mantener toda tu arquitectura igual ===
        self.cov_proj = nn.Linear(self.cov_dim, d)

        # === NUEVO: eps para regularización SPD ===
        self.cov_eps = 1e-3

        self.graph_net = GraphProcessor(input_dim=d)

        # ---- Proyecciones para Cross-Attn (Local→Nodos) ----
        self.q_local   = nn.Linear(d, d)
        self.k_nodes   = nn.Linear(d, d)
        self.v_nodes   = nn.Linear(d, d)
        self.out_local = nn.Linear(d, d)

        # ---- Proyecciones para Cross-Attn (Global→Vecindario local) ----
        self.q_global  = nn.Linear(d, d)
        self.k_patch   = nn.Linear(d, d)
        self.v_patch   = nn.Linear(d, d)
        self.out_global= nn.Linear(d, d)

        self.dropout_attn = nn.Dropout(0.1)
        self.scale = d ** -0.5
        self.patch_r = 3

        self.det_head = nn.Sequential(
            nn.Linear(d + d, d),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d, 5 * B)
        )

        self.cls_head = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d, num_classes)
        )

    def get_superpixel_features(self, spx_mapped, features):
        """
        spx_mapped: (H, W) long, ids ya remapeados a [0..num_spx-1] (asumido por ti)
        features:   (H, W, d)
        Retorna:
          cov_vec: (num_spx, cov_dim=d(d+1)/2)  [vech(tril) con diagonal]
          superpixel_volume: igual que antes (si lo sigues usando en otro lado)
        """
        H, W, d = features.shape
        num_spx = int(spx_mapped.max().item()) + 1  # asumiendo ids contiguos

        # (num_spx, H, W)
        superpixel_volume = F.one_hot(spx_mapped, num_classes=num_spx).float().permute(2, 0, 1)

        # Flat
        feats_flat = features.view(-1, d)                 # (HW, d)
        spx_flat   = spx_mapped.view(-1)                  # (HW,)

        # Conteos por superpíxel
        counts = torch.bincount(spx_flat, minlength=num_spx).float().unsqueeze(1).clamp_min(1.0)  # (num_spx,1)

        # Media: sum_feat / counts
        # sum_feat: (num_spx, d)
        sum_feat = torch.zeros(num_spx, d, device=features.device, dtype=features.dtype)
        sum_feat.index_add_(0, spx_flat, feats_flat)
        mu = sum_feat / counts  # (num_spx, d)

        # Centrado
        mu_per_pix = mu[spx_flat]                         # (HW, d)
        Xc = feats_flat - mu_per_pix                      # (HW, d)

        # Suma de segundo momento por superpíxel: Σ_i x_i x_i^T
        # Construimos por pixel el outer y acumulamos (memoria O(HW*d*d)).
        # d=64 -> outer 4096 por pixel, esto puede ser pesado si H*W es grande.
        # Si te queda muy pesado, en el siguiente paso lo optimizamos por chunks sin cambiar la lógica.
        outer = Xc.unsqueeze(2) * Xc.unsqueeze(1)          # (HW, d, d)

        cov_sum = torch.zeros(num_spx, d, d, device=features.device, dtype=features.dtype)
        cov_sum.index_add_(0, spx_flat, outer)             # (num_spx, d, d)

        # Normalización por (N-1) (evita dividir por 0)
        denom = (counts - 1.0).clamp_min(1.0).view(num_spx, 1, 1)
        cov = cov_sum / denom                              # (num_spx, d, d)

        # Regularización SPD: cov + eps*I
        eps = self.cov_eps
        cov = cov + eps * torch.eye(d, device=cov.device, dtype=cov.dtype).unsqueeze(0)

        # Vectorización vech: triángulo inferior incluyendo diagonal
        tril_i, tril_j = torch.tril_indices(d, d, device=cov.device)
        cov_vec = cov[:, tril_i, tril_j]                   # (num_spx, cov_dim)

        # (Opcional futuro) ponderar off-diagonals por sqrt(2)
        # mask_off = (tril_i != tril_j)
        # cov_vec[:, mask_off] *= (2.0 ** 0.5)

        return cov_vec, superpixel_volume


    def get_cluster_features(self, Sp, node_features, px, py, spx_mapped):
        """
        Retorna una característica por cada anchor point, basada en
        la pertenencia de su superpíxel a los nodos finales.
    
        Inputs:
        - Sp: (N, K) matriz de asignación superpíxeles → nodos
        - node_features: (K, d) características de nodos finales
        - px, py: coordenadas (1D) de anchor points
        - spx_mapped: (H, W) IDs de superpíxeles por píxel
    
        Output:
        - cluster_feat: (M, d) características interpoladas por punto
        """
        device = node_features.device
        s_ids = spx_mapped[py, px]        # (M,) IDs de superpíxeles por punto
        weights = Sp[s_ids]               # (M, K) pesos hacia nodos finales
        cluster_feat = weights @ node_features  # (M, d)
        return cluster_feat

    def forward(self, image, lung_mask, super_pixels, adj_matrix):
        # --- features a la resolución de superpixels ---
        feats = self.feature_extractor(image)[0]              # (C, Hf, Wf)
        feats = feats.permute(1, 2, 0)                        # (Hf, Wf, C)
    
        Hs, Ws = super_pixels.shape
    
        feats_resized = F.interpolate(
            feats.permute(2, 0, 1).unsqueeze(0),
            size=(Hs, Ws),
            mode='bilinear',
            align_corners=False
        ).squeeze(0).permute(1, 2, 0)                         # (Hs, Ws, C)
    
        spx_mapped = super_pixels.long()
        cov_features, spx_volume = self.get_superpixel_features(spx_mapped, feats_resized)
        node_features_0 = self.cov_proj(cov_features)  # (num_spx, d)
        node_features, adj_matrix_pooled, Sp, Ss = self.graph_net(node_features_0, adj_matrix)

        node_features_last = node_features[-1]                # (K, d)
    
        # =========================
        # Anchors en rejilla + filtro por pulmón
        # =========================
        grid_size = 32
        xc_a, yc_a = get_anchor_grid(grid_size)               # en [0,1], shape (M0,)
        device = feats_resized.device
        xc_a = xc_a.to(device)
        yc_a = yc_a.to(device)
    
        # 1) Evitar límites exactos y valores inválidos
        tiny = 1e-6
        xc_a = torch.nan_to_num(xc_a, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0 - tiny)
        yc_a = torch.nan_to_num(yc_a, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0 - tiny)
    
        # 2) Índices de píxel seguros
        px = torch.floor(xc_a * Ws).to(torch.int64).clamp_(0, Ws - 1)
        py = torch.floor(yc_a * Hs).to(torch.int64).clamp_(0, Hs - 1)
    
        # 3) Redimensionar lung_mask a (Hs, Ws) y binarizar
        lm = lung_mask.float()
        if lm.dim() == 2:                         # (H,W)
            lm = lm.unsqueeze(0).unsqueeze(0)     # (1,1,H,W)
        elif lm.dim() == 3:                       # (C,H,W) o (1,H,W)
            if lm.shape[0] != 1:
                lm = lm[:1]
            lm = lm.unsqueeze(0)                  # (1,1,H,W)
        elif lm.dim() == 4:                       # (B,1,H,W) o (B,C,H,W)
            if lm.shape[1] != 1:
                lm = lm[:, :1]
        else:
            raise ValueError(f"lung_mask dims inesperadas: {lung_mask.shape}")
    
        lm = F.interpolate(lm.to(device), size=(Hs, Ws), mode="nearest")  # (1,1,Hs,Ws)
        mask_bin = (lm[0, 0] > 0.5)                                       # (Hs, Ws) bool
    
        # 4) Filtra anchors fuera del pulmón (por centro)
        valid = mask_bin[py, px]                    # (M0,) bool
        keep_idx = valid.nonzero(as_tuple=False).squeeze(1)
        if keep_idx.numel() > 0:
            px   = px[keep_idx]
            py   = py[keep_idx]
            xc_a = xc_a[keep_idx]
            yc_a = yc_a[keep_idx]
        # else: deja todos (fallback para no vaciar anchors)
    
        # M final tras el filtrado
        M = xc_a.shape[0]
    
        # =========================
        # Features por anchor y head de detección
        # =========================
        soft_cluster_map = get_soft_cluster_map_vizualization(spx_mapped, Sp)
        pseudoconf = soft_cluster_map[py, px].unsqueeze(-1)               # (M, 1)
    
        local_feat   = feats_resized[py, px, :]                           # (M, d)
        cluster_feat = self.get_cluster_features(Sp, node_features_last, px, py, spx_mapped)  # (M, d)
        if cluster_feat.dim() > 2:
            cluster_feat = cluster_feat.squeeze(0)                         # [1,M,d] -> [M,d]

        # =========================
        # FUSIÓN: Concat + Cross-Attn resumen (salida 2d)
        # =========================

        # ---- Atención 1: Local→Nodos (Q=local, K/V=nodos) con prior de Sp ----
        # Q: (M,d), K,V: (K,d)
        Q_loc = self.q_local(local_feat)                                   # (M, d)
        K_n   = self.k_nodes(node_features_last)                           # (K, d)
        V_n   = self.v_nodes(node_features_last)                           # (K, d)

        # logits: (M,K) = Q @ K^T / sqrt(d) + log(Sp[s_id] + eps)
        s_ids = spx_mapped[py, px]                                         # (M,)
        prior = torch.log(Sp[s_ids].clamp_min(1e-6))                        # (M, K)
        attn_logits_loc = (Q_loc @ K_n.transpose(0, 1)) * self.scale + prior
        attn_weights_loc = F.softmax(attn_logits_loc, dim=-1)              # (M, K)
        attn_weights_loc = self.dropout_attn(attn_weights_loc)

        l_star = attn_weights_loc @ V_n                                    # (M, d)
        l_star = self.out_local(l_star)                                    # (M, d)

        # ---- Atención 2: Global→Vecindario local (Q=cluster, K/V=patch r×r) ----
        # Extraer vecindario r×r de feats_resized alrededor de cada anchor
        # feats_resized: (Hs,Ws,d) -> (1,d,Hs,Ws) para unfold
        r = self.patch_r
        feat_chw = feats_resized.permute(2, 0, 1).unsqueeze(0)             # (1, d, Hs, Ws)
        patches = F.unfold(feat_chw, kernel_size=r, padding=r//2, stride=1)  # (1, d*r*r, Hs*Ws)
        idx = (py * Ws + px).long()                                        # (M,)
        patch_M = patches[0, :, idx]                                       # (d*r*r, M)
        patch_M = patch_M.transpose(0, 1).contiguous()                     # (M, d*r*r)
        L = r * r
        patch_M = patch_M.view(M, self.d, L).permute(0, 2, 1).contiguous() # (M, L, d)

        Q_glo = self.q_global(cluster_feat)                                # (M, d)
        K_p   = self.k_patch(patch_M)                                      # (M, L, d)
        V_p   = self.v_patch(patch_M)                                      # (M, L, d)

        # logits: (M,L) = (Q_glo ⋅ K_p) / sqrt(d)
        attn_logits_g = torch.einsum('md,mld->ml', Q_glo, K_p) * self.scale
        attn_weights_g = F.softmax(attn_logits_g, dim=-1)                  # (M, L)
        attn_weights_g = self.dropout_attn(attn_weights_g)

        # g_star = sum_l a_l * V_p_l
        g_star = torch.einsum('ml,mld->md', attn_weights_g, V_p)           # (M, d)
        g_star = self.out_global(g_star)                                   # (M, d)

        # Concat 2d (igual que antes, pero con embeddings atencionales)
        final_feat = torch.cat([l_star, g_star], dim=1)                    # (M, 2d)

        raw_offsets = self.det_head(final_feat).view(M, self.B, 5)         # (M, B, 5)
    
        tx = raw_offsets[..., 0]
        ty = raw_offsets[..., 1]
        tw = raw_offsets[..., 2]
        th = raw_offsets[..., 3]
        conf = torch.sigmoid(raw_offsets[..., 4])                          # (M, B)
    
        # =========================
        # Decodificación de cajas
        # =========================
        base_w, base_h = 0.0625, 0.0625
        xc_pred = (xc_a.view(M, 1) + tx * base_w).clamp(0, 1)              # (M, B)
        yc_pred = (yc_a.view(M, 1) + ty * base_h).clamp(0, 1)
        w_pred  = (base_w * torch.exp(tw)).clamp(min=1e-2)                 # (M, B)
        h_pred  = (base_h * torch.exp(th)).clamp(min=1e-2)
    
        if pseudoconf.shape[1] == 1:
            pseudoconf = pseudoconf.expand(-1, self.B)                     # (M, B)
    
        # (M, B, 6): [cx, cy, w, h, conf, pseudoconf]
        bboxes = torch.stack([xc_pred, yc_pred, w_pred, h_pred, conf, pseudoconf], dim=-1)
    
        # (opcional) clasificación de nodos no se usa ahora
        logits = [
            [t.cpu().detach() for t in node_features],
            [t.cpu().detach() for t in adj_matrix_pooled],
            [t.cpu().detach() for t in Ss]
        ]
    
        return spx_mapped, Sp, bboxes, logits
