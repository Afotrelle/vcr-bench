from __future__ import annotations

import torch

from vcr_bench.attacks.base import BaseVideoAttack
from vcr_bench.models.base import BaseVideoClassifier


class SparsePGDAttack(BaseVideoAttack):
    """Sparse projected-gradient attack for sampled videos.

    The sparsity budget is applied independently to each sampled clip. Inputs
    use the repository's raw sampled-video convention (float values in
    ``[0, 255]``); optimization is performed in the equivalent ``[0, 1]``
    range, matching the original sparse_pgd.py step-size convention.
    """

    attack_name = "sparse_pgd"

    def __init__(
        self,
        alpha: float = 0.1,
        steps: int = 10,
        k_ratio: float = 0.01,
        norm: str = "l0",
        lr_decay: float = 0.8,
        early_stop: bool = False,
        budget_per_frame: bool = True,
        frame_budget: int | float | None = None,
        sample_chunk_size: int | None = None,
    ) -> None:
        super().__init__(
            eps=0.0,
            alpha=alpha,
            steps=steps,
            random_start=False,
            clip_min=0.0,
            clip_max=255.0,
            sample_chunk_size=sample_chunk_size,
        )
        norm = str(norm).lower()
        if norm not in {"l0", "l1"}:
            raise ValueError("norm must be either 'l0' or 'l1'")
        if not 0.0 <= float(k_ratio) <= 1.0:
            raise ValueError("k_ratio must be between 0 and 1")
        if float(lr_decay) < 0.0:
            raise ValueError("lr_decay must be non-negative")
        if frame_budget is not None and float(frame_budget) <= 0.0:
            raise ValueError("frame_budget must be positive when provided")

        self.k_ratio = float(k_ratio)
        self.norm = norm
        self.lr_decay = float(lr_decay)
        self.early_stop = bool(early_stop)
        self.budget_per_frame = bool(budget_per_frame)
        self.frame_budget = frame_budget

    @staticmethod
    def _project_l1_ball(values: torch.Tensor, radius: int) -> torch.Tensor:
        """Project rows of ``values`` onto an L1 ball of the given radius."""
        if radius <= 0:
            return torch.zeros_like(values)
        abs_values = values.abs()
        sorted_values, _ = torch.sort(abs_values, dim=-1, descending=True)
        cumulative = sorted_values.cumsum(dim=-1) - float(radius)
        indices = torch.arange(
            1, values.shape[-1] + 1, device=values.device, dtype=values.dtype
        )
        support = sorted_values - cumulative / indices > 0
        rho = support.sum(dim=-1, keepdim=True).clamp_min(1) - 1
        theta = cumulative.gather(-1, rho) / (rho.to(values.dtype) + 1.0)
        return values.sign() * torch.clamp(abs_values - theta, min=0.0)

    def _select_frames(self, perturbation: torch.Tensor) -> torch.Tensor:
        """Keep only the highest-energy frames, independently per clip."""
        if self.frame_budget is None:
            return perturbation

        _, num_frames, height, width, channels = perturbation.shape
        budget = float(self.frame_budget)
        if budget < 1.0:
            num_selected = max(1, int(round(budget * num_frames)))
        else:
            num_selected = max(1, int(budget))
        num_selected = min(num_frames, num_selected)

        scores = perturbation.abs().sum(dim=(2, 3, 4))
        selected = scores.topk(num_selected, dim=1).indices
        frame_mask = torch.zeros_like(scores, dtype=torch.bool)
        frame_mask.scatter_(1, selected, True)
        return perturbation * frame_mask[:, :, None, None, None].to(perturbation.dtype)

    def _project_sparse(self, perturbation: torch.Tensor) -> torch.Tensor:
        """Apply the configured L0 or L1 sparsity budget."""
        num_clips, num_frames, height, width, channels = perturbation.shape
        pixels_per_frame = channels * height * width

        if self.budget_per_frame:
            k = int(self.k_ratio * pixels_per_frame)
            flat = perturbation.reshape(num_clips, num_frames, pixels_per_frame)
            if self.norm == "l0":
                if k == 0:
                    flat = torch.zeros_like(flat)
                else:
                    indices = flat.abs().topk(k, dim=-1).indices
                    mask = torch.zeros_like(flat).scatter_(-1, indices, 1.0)
                    flat = flat * mask
            else:
                flat = self._project_l1_ball(flat, k)
            return flat.reshape_as(perturbation)

        k = int(self.k_ratio * pixels_per_frame * num_frames)
        flat = perturbation.reshape(num_clips, -1)
        if self.norm == "l0":
            if k == 0:
                flat = torch.zeros_like(flat)
            else:
                indices = flat.abs().topk(k, dim=-1).indices
                mask = torch.zeros_like(flat).scatter_(-1, indices, 1.0)
                flat = flat * mask
        else:
            flat = self._project_l1_ball(flat, k)
        return flat.reshape_as(perturbation)

    def attack_sampled(
        self,
        model: BaseVideoClassifier,
        x: torch.Tensor,
        *,
        input_format: str = "NTHWC",
        y: torch.Tensor | int | None = None,
        targeted: bool = False,
    ) -> torch.Tensor:
        # Pipeline input is sampled, un-preprocessed video in [0, 255], laid
        # out as [num_clips, T, H, W, C]. Work in [0, 1] to retain the original
        # sparse_pgd.py meaning of alpha, then convert back before returning.
        device = getattr(model, "device", x.device)
        x_ref = self._ensure_float_attack_tensor(x.detach().clone()).to(device)
        if x_ref.ndim != 5 or x_ref.shape[-1] not in (1, 3):
            raise ValueError(
                "SparsePGDAttack expects sampled NTHWC input with shape [clips, T, H, W, C]"
            )
        if not torch.isfinite(x_ref).all():
            raise ValueError("Input video contains non-finite values")

        x_ref_unit = (x_ref / 255.0).clamp(0.0, 1.0)
        x_adv = x_ref_unit.clone()
        target = self._coerce_target(
            model, x_ref, input_format=input_format, y=y, targeted=targeted
        )
        target_label = int(target.item())
        actual_iters = 0
        final_pred = -1

        for step in range(self.steps):
            x_adv = x_adv.detach().requires_grad_(True)
            # Model preprocessing expects raw sampled pixel values.
            grad = self._compute_attack_grad(
                model,
                x_adv * 255.0,
                input_format=input_format,
                target=target,
            )

            # Match sparse_pgd.py: normalize the gradient, decay the learning
            # rate each iteration, then sparsify the accumulated perturbation.
            grad = grad / grad.abs().mean().clamp_min(1e-8)
            direction = self.gradient_direction(grad, targeted=targeted)
            candidate = (x_adv.detach() + (self.lr_decay**step) * self.alpha * direction)
            candidate = candidate.clamp(0.0, 1.0)

            perturbation = candidate - x_ref_unit
            perturbation = self._select_frames(perturbation)
            perturbation = self._project_sparse(perturbation)
            x_adv = (x_ref_unit + perturbation).clamp(0.0, 1.0)
            actual_iters = step + 1

            # Check success on the updated iterate. The pipeline API returns
            # only the adversarial tensor, so per-call diagnostics live in
            # last_result.
            with torch.no_grad():
                probs = self._preprocess_for_attack(
                    model,
                    x_adv * 255.0,
                    input_format=input_format,
                    enable_grad=False,
                )
                final_pred = int(probs.mean(dim=0).argmax().item())
                succeeded = final_pred == target_label if targeted else final_pred != target_label
            if self.early_stop and succeeded:
                break

        self.last_result = {
            "iter_count": actual_iters,
            "target_label": target_label if targeted else -1,
            "final_pred": final_pred,
            "norm": self.norm,
            "k_ratio": self.k_ratio,
            "frame_budget": self.frame_budget,
        }
        return (x_adv.detach() * 255.0).clamp(0.0, 255.0)


ATTACK_CLASS = SparsePGDAttack


def create(**kwargs) -> SparsePGDAttack:
    return SparsePGDAttack(**kwargs)
