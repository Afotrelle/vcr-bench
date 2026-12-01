# vcr_bench/attacks/myattack/attack.py
from __future__ import annotations

import torch

from ..base import BaseVideoAttack
from vcr_bench.models.base import BaseVideoClassifier


class MyAttack(BaseVideoAttack):
    attack_name = "myattack"

    def __init__(
        self,
        eps: float = 8.0,
        alpha: float = 1.0,
        steps: int = 20,
        random_start: bool = False,
        # add any attack-specific parameters here
        momentum: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(eps=eps, alpha=alpha, steps=steps, random_start=random_start, **kwargs)
        self.momentum = float(momentum)

    def attack_sampled(
        self,
        model: BaseVideoClassifier,
        x: torch.Tensor,
        *,
        input_format: str = "NTHWC",
        y: torch.Tensor | int | None = None,
        targeted: bool = False,
    ) -> torch.Tensor:
        # x: [num_clips, T, H, W, C] float32 in [0, 255]  — already sampled, NOT preprocessed
        # Returns adversarial x of the same shape and value range.

        device = getattr(model, "device", x.device)
        x_ref = self._ensure_float_attack_tensor(x.detach().clone()).to(device)
        x_adv = self.clip_tensor(self._random_start(x_ref))  # initialise (random or clean)

        # Resolve target label (uses clean prediction if y is None)
        target = self._coerce_target(
            model, x_ref, input_format=input_format, y=y, targeted=targeted
        )

        grad_accum = torch.zeros_like(x_ref)

        for step in range(self.steps):
            x_adv = x_adv.detach().requires_grad_(True)

            # _compute_attack_grad handles: preprocess → forward → loss → autograd
            grad = self._compute_attack_grad(
                model, x_adv, input_format=input_format, target=target
            )

            # Example: MI-FGSM style momentum accumulation
            grad_accum = self.momentum * grad_accum + grad / (grad.abs().mean() + 1e-8)

            direction = self.gradient_direction(grad_accum, targeted=targeted)
            x_adv = x_adv.detach() + self.alpha * direction
            x_adv = self.project_linf(x_adv, x_ref)   # clip to eps ball
            x_adv = self.clip_tensor(x_adv)            # clip to valid range

        return x_adv.detach()


ATTACK_CLASS = MyAttack


def create(**kwargs) -> MyAttack:
    return MyAttack(**kwargs)
