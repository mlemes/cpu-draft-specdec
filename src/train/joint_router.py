"""Joint router: frozen prompt-router features with a linear head."""
import math
import numbers

from .prompt_router import _similarity


def _vector(values, k):
    if not isinstance(values, (list, tuple)) or len(values) != k:
        raise ValueError("incorrect router dimension")
    if any(isinstance(x, bool) or not isinstance(x, numbers.Real) for x in values):
        raise ValueError("expected real router parameters")
    try:
        vector = tuple(map(float, values))
    except OverflowError as exc:
        raise ValueError("router parameter out of range") from exc
    if not all(map(math.isfinite, vector)):
        raise ValueError("expected finite router parameters")
    return vector


class JointRouter:
    def __init__(self, base, weight, bias):
        if not hasattr(base, "centers") or not hasattr(base, "_vector"):
            raise ValueError("expected a prompt router base")
        k = len(base.centers)
        if k == 0:
            raise ValueError("base router has no centers")
        self.base = base
        if not isinstance(weight, (list, tuple)) or len(weight) != k:
            raise ValueError("expected a KxK weight matrix")
        self.weight = tuple(_vector(row, k) for row in weight)
        self.bias = _vector(bias, k)

    def scores(self, prompt):
        point = self.base._vector(prompt)
        return [_similarity(point, center) for center in self.base.centers]

    def predict(self, prompts):
        if not isinstance(prompts, (list, tuple)):
            raise ValueError("expected prompt list")
        predictions = []
        for prompt in prompts:
            scores = self.scores(prompt)
            try:
                logits = [math.fsum([bias, *(w*x for w, x in zip(row, scores, strict=True))])
                          for row, bias in zip(self.weight, self.bias, strict=True)]
            except OverflowError as exc:
                raise ValueError("router logit overflow") from exc
            if not all(map(math.isfinite, logits)):
                raise ValueError("nonfinite router logit")
            predictions.append(max(range(len(logits)), key=logits.__getitem__))
        return predictions
