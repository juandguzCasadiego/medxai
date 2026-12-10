"""Grad-CAM (Selvaraju et al., ICCV 2017) implementado desde cero + métricas de fidelidad.

Grad-CAM para la clase c sobre activaciones A^k (C×h×w) de la última capa convolucional:
    alpha_k^c = (1/hw) * sum_ij  d y^c / d A^k_ij          (importancia del canal k)
    L^c       = ReLU( sum_k alpha_k^c * A^k )               (mapa h×w, se reescala a H×W)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None):
        self.model = model.eval()
        layer = target_layer if target_layer is not None else model.backbone
        self._acts = self._grads = None
        self._h = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, target: int | list[int] | None = None):
        """x: (B,3,H,W). target: índice de clase (o lista por imagen); None = clase predicha.
        Devuelve (cams (B,H,W) en [0,1], logits (B,K), targets)."""
        x = x.requires_grad_(False)
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                tgt = logits.argmax(1)
            elif isinstance(target, int):
                tgt = torch.full((len(x),), target, device=x.device)
            else:
                tgt = torch.as_tensor(target, device=x.device)
            self.model.zero_grad(set_to_none=True)
            # El logit (antes de softmax/sigmoid), como en el paper original.
            logits.gather(1, tgt.view(-1, 1)).sum().backward()
        A, G = self._acts.detach(), self._grads.detach()
        alpha = G.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((alpha * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        return cam.cpu().numpy(), logits.detach(), tgt.cpu().numpy()


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """img (H,W,3) en [0,1], cam (H,W) en [0,1] -> superposición RGB en [0,1]."""
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)


# ----------------------------------------------------------------------------
# Métricas de fidelidad / confiabilidad de la explicación
# ----------------------------------------------------------------------------

@torch.no_grad()
def deletion_curve(model, x: torch.Tensor, cam: np.ndarray, target: int, multilabel: bool,
                   steps: int = 20, baseline: str = "blur", rng: np.random.Generator | None = None):
    """Métrica de borrado (Petsiuk et al., RISE 2018): se van reemplazando los píxeles más
    importantes según el mapa y se mide la probabilidad de la clase. Un mapa fiel hace que la
    probabilidad caiga rápido -> AUC baja. Si cam es None se usa un orden aleatorio (línea base).
    x: (1,3,H,W). Devuelve (fracciones, probabilidades, AUC)."""
    H, W = x.shape[-2:]
    if baseline == "blur":
        k = max(3, (H // 8) | 1)
        base = torch.from_numpy(
            __import__("cv2").GaussianBlur(x[0].permute(1, 2, 0).cpu().numpy(), (k, k), 0)
        ).permute(2, 0, 1)[None].to(x.device)
    else:
        base = torch.zeros_like(x)
    if cam is None:
        rng = rng or np.random.default_rng(0)
        order = rng.permutation(H * W)
    else:
        order = np.argsort(-cam.reshape(-1), kind="stable")
    fracs = np.linspace(0, 1, steps + 1)
    batch = []
    for f in fracs:
        m = torch.zeros(H * W, device=x.device)
        m[torch.as_tensor(order[: int(f * H * W)], device=x.device)] = 1
        m = m.view(1, 1, H, W)
        batch.append(x * (1 - m) + base * m)
    logits = model(torch.cat(batch)).float()
    p = (torch.sigmoid(logits) if multilabel else logits.softmax(1))[:, target].cpu().numpy()
    return fracs, p, float(np.trapezoid(p, fracs) if hasattr(np, "trapezoid") else np.trapz(p, fracs))


def randomization_sanity_check(model, x: torch.Tensor, target: int | None = None, seed: int = 0):
    """Prueba de aleatorización de parámetros (Adebayo et al., NeurIPS 2018).
    Re-inicializa los pesos de la cabeza y del último bloque del backbone; si el mapa
    de Grad-CAM NO cambia (Spearman alto), la explicación no depende de lo aprendido.
    Devuelve la correlación de Spearman (promedio sobre el batch) entre mapas."""
    g0 = GradCAM(model)
    cam_tr, _, tgt = g0(x, target)
    g0.remove()
    # Copia limpia (deepcopy fallaría por los hooks activos en el modelo original).
    dev = next(model.parameters()).device
    rnd = type(model)(model.arch, model.head[-1].out_features, pretrained=False).to(dev).eval()
    rnd.load_state_dict(model.state_dict())
    torch.manual_seed(seed)
    for mod in list(rnd.head.modules()) + list(list(rnd.backbone.children())[-1].modules()):
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    gc = GradCAM(rnd)
    cam_rd, _, _ = gc(x, tgt.tolist())
    gc.remove()
    rhos = [spearmanr(a.ravel(), b.ravel()).statistic if a.std() > 0 and b.std() > 0 else np.nan
            for a, b in zip(cam_tr, cam_rd)]
    return float(np.nanmean(rhos))


def pointing_game(cam: np.ndarray, mask: np.ndarray) -> bool:
    """Acierto si el máximo del mapa cae dentro de la máscara de la lesión (Zhang et al. 2018)."""
    i = np.unravel_index(np.argmax(cam), cam.shape)
    return bool(mask[i] > 0)


def energy_in_mask(cam: np.ndarray, mask: np.ndarray) -> float:
    """Fracción de la 'energía' del mapa que cae dentro de la máscara (energy-based pointing game)."""
    return float((cam * (mask > 0)).sum() / max(cam.sum(), 1e-8))
