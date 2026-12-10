"""PLACEHOLDER (see sandbox_common.py): a linear schedule, used only by the implicit model."""


class SimpleLinearScheduler:
    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = float(x0), float(y0), float(x1), float(y1)

    def get_value(self, x):
        if self.x1 == self.x0:
            return self.y1
        f = min(max((float(x) - self.x0) / (self.x1 - self.x0), 0.0), 1.0)
        return self.y0 + f * (self.y1 - self.y0)
