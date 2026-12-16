import numpy as np


class _Evaluator:
    """Учёт NFE и лучшего решения."""

    def __init__(self, f, max_nfe):
        self.f = f
        self.max_nfe = max_nfe
        self.nfe = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        self.trajectory = []

    def evaluate(self, x):
        if self.nfe >= self.max_nfe:
            raise RuntimeError("Бюджет вычислений исчерпан")
        value = float(self.f(x.copy()))
        self.nfe += 1
        if not np.isfinite(value):
            raise ValueError("Целевая функция должна возвращать конечное число")
        if value < self.best_f:
            self.best_f = value
            self.best_x = x.copy()
            self.trajectory.append([self.nfe, *x, value])
        self.history.append(self.best_f)
        return value

    def result(self, switches, snapshots):
        return dict(x=self.best_x.copy(), f=self.best_f, nfe=self.nfe,
                    history=np.asarray(self.history), switches=switches,
                    snapshots=snapshots, trajectory=np.asarray(self.trajectory))


def _prepare(bounds, max_nfe, seed, constraints):
    if constraints is not None and len(constraints) != 0:
        raise ValueError("Вариант 9 не содержит дополнительных ограничений")
    if (not isinstance(max_nfe, (int, np.integer))
            or isinstance(max_nfe, bool) or not 1 <= max_nfe <= 10000):
        raise ValueError("max_nfe должен быть целым числом от 1 до 10 000")
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (2, 2) or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("bounds: две пары конечных чисел a < b")
    return bounds[:, 0], bounds[:, 1], np.random.default_rng(seed)


def _reflect(x, lower, upper):
    """Отражение от границ сохраняет точку внутри прямоугольника."""
    width = upper - lower
    remainder = (x - lower) % (2 * width)
    return lower + np.minimum(remainder, 2 * width - remainder)


def _temperature(step, total, t_start, t_end):
    fraction = step / max(total - 1, 1)
    return t_start * (t_end / t_start) ** fraction


def _metropolis(delta, temperature, rng):
    return delta <= 0 or rng.random() < np.exp(-delta / temperature)


def _colony(f, bounds, max_nfe, seed, constraints, hybrid,
            archive_size=40, q=0.5, xi=0.85, xi_hot=1.2,
            t_start=0.2, t_end=1e-7):
    lower, upper, rng = _prepare(bounds, max_nfe, seed, constraints)
    if (not isinstance(archive_size, (int, np.integer))
            or archive_size < 2):
        raise ValueError("archive_size должен быть целым числом не меньше 2")
    if not (np.isfinite(q) and q > 0 and np.isfinite(xi) and xi > 0):
        raise ValueError("q и xi должны быть положительными")
    if not (np.isfinite(xi_hot) and xi_hot >= xi
            and np.isfinite(t_start) and np.isfinite(t_end)
            and 0 < t_end <= t_start):
        raise ValueError("Нужны xi_hot >= xi и 0 < t_end <= t_start")

    evaluator = _Evaluator(f, max_nfe)
    k = min(archive_size, max_nfe)
    archive = rng.uniform(lower, upper, size=(k, 2))
    values = np.array([evaluator.evaluate(x) for x in archive])
    order = np.argsort(values, kind="stable")
    archive, values = archive[order], values[order]
    snapshots = [archive.copy()]
    remaining = max_nfe - k
    weights = np.exp(-np.arange(k, dtype=float) ** 2 / (2 * (q * k) ** 2))
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    min_sigma = 1e-12 * (upper - lower)

    for step in range(remaining):
        parent = cumulative.searchsorted(rng.random(), side="right")
        if hybrid:
            temperature = _temperature(step, remaining, t_start, t_end)
            # В ACO_R xi регулирует рассеивание, аналогичное испарению.
            evaporation = xi + (xi_hot - xi) * temperature / t_start
        else:
            evaporation = xi
        sigma = evaporation * np.abs(archive - archive[parent]).sum(axis=0) / (k - 1)
        sigma = np.maximum(sigma, min_sigma)
        candidate = _reflect(rng.normal(archive[parent], sigma), lower, upper)
        candidate_f = evaluator.evaluate(candidate)
        # Архив отсортирован по возрастанию f, последняя точка — худшая.
        delta = candidate_f - values[-1]
        accepted = _metropolis(delta, temperature, rng) if hybrid else delta < 0
        if not accepted:
            continue
        archive[-1] = candidate
        values[-1] = candidate_f
        order = np.argsort(values, kind="stable")
        archive, values = archive[order], values[order]
    snapshots.append(archive.copy())
    return evaluator.result([], snapshots)


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """ACO_R + SA. Возвращает x, f, nfe и данные для визуализации."""
    return _colony(f, bounds, max_nfe, seed, constraints, True, **params)


def optimize_acor(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Самостоятельный ACO_R с постоянным xi и отбором лучших k решений."""
    return _colony(f, bounds, max_nfe, seed, constraints, False, **params)


def optimize_sa(f, bounds, max_nfe=10000, seed=None, constraints=None,
                t_start=0.2, t_end=1e-7, step_scale=0.2):
    """Самостоятельный SA: гауссов шаг и критерий Метрополиса."""
    lower, upper, rng = _prepare(bounds, max_nfe, seed, constraints)
    if not (np.isfinite(t_start) and np.isfinite(t_end)
            and 0 < t_end <= t_start and np.isfinite(step_scale) and step_scale > 0):
        raise ValueError("Нужны 0 < t_end <= t_start и step_scale > 0")
    evaluator = _Evaluator(f, max_nfe)
    current = rng.uniform(lower, upper)
    current_f = evaluator.evaluate(current)
    snapshots = [current[None, :].copy()]
    initial_sigma = step_scale * (upper - lower)
    for step in range(max_nfe - 1):
        temperature = _temperature(step, max_nfe - 1, t_start, t_end)
        sigma = initial_sigma * np.sqrt(temperature / t_start)
        candidate = _reflect(rng.normal(current, sigma), lower, upper)
        candidate_f = evaluator.evaluate(candidate)
        if _metropolis(candidate_f - current_f, temperature, rng):
            current, current_f = candidate, candidate_f
    snapshots.append(current[None, :].copy())
    return evaluator.result([], snapshots)
