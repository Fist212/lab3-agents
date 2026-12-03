"""Тесты оператора LayerNorm (src/ops/layernorm.py).

Эталон — torch.nn.LayerNorm с теми же weight/bias/eps.
Все числовые константы вынесены в фикстуры.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Корень репозитория на sys.path, чтобы импорт src.ops.layernorm работал
# при запуске pytest из любой директории.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ops.layernorm import LayerNorm  # noqa: E402


# ---------------------------------------------------------------------------
# Фикстуры: размеры, допуски и прочие константы.
# ---------------------------------------------------------------------------

@pytest.fixture
def d_model() -> int:
    """Размерность последнего измерения (каналов)."""
    return 16


@pytest.fixture
def seq_len() -> int:
    """Длина последовательности для 3D-входа."""
    return 5


@pytest.fixture
def batch_size() -> int:
    """Размер батча для «обычного» входа."""
    return 4


@pytest.fixture
def single_batch_size() -> int:
    """Размер батча для граничного случая batch=1."""
    return 1


@pytest.fixture
def pair_rows() -> int:
    """Две строки для граничных тестов."""
    return 2


@pytest.fixture
def num_rows() -> int:
    """Число строк для тестов без явного батча."""
    return 3


@pytest.fixture
def rtol() -> float:
    """Относительный допуск численного сравнения."""
    return 1e-2


@pytest.fixture
def atol() -> float:
    """Абсолютный допуск численного сравнения."""
    return 1e-3


@pytest.fixture
def stat_atol() -> float:
    """Допуск для проверки статистик (среднее/дисперсия)."""
    return 1e-3


@pytest.fixture
def eps() -> float:
    """Значение eps по умолчанию (как в реализации)."""
    return 1e-5


@pytest.fixture
def custom_eps() -> float:
    """Нестандартное eps для проверки проброса параметра."""
    return 1e-2


@pytest.fixture
def large_value() -> float:
    """Очень большое значение для граничного теста."""
    return 1e6


@pytest.fixture
def constant_value() -> float:
    """Ненулевая константа: строка без разброса значений."""
    return 7.0


@pytest.fixture
def weight_min() -> float:
    """Минимальное значение неоднородного weight."""
    return 0.5


@pytest.fixture
def weight_max() -> float:
    """Максимальное значение неоднородного weight."""
    return 1.5


@pytest.fixture
def bias_min() -> float:
    """Минимальное значение неоднородного bias."""
    return -0.5


@pytest.fixture
def bias_max() -> float:
    """Максимальное значение неоднородного bias."""
    return 0.5


@pytest.fixture
def generator() -> torch.Generator:
    """Детерминированный генератор случайных чисел."""
    gen = torch.Generator()
    gen.manual_seed(0)
    return gen


def _reference(x: torch.Tensor, layer: LayerNorm) -> torch.Tensor:
    """Эталон: torch.nn.LayerNorm с weight/bias/eps тестируемого слоя."""
    ref = nn.LayerNorm(x.shape[-1], eps=layer.eps)
    with torch.no_grad():
        ref.weight.copy_(layer.weight)
        ref.bias.copy_(layer.bias)
    return ref(x)


# ---------------------------------------------------------------------------
# 1. Инициализация и форма выходного тензора.
# ---------------------------------------------------------------------------

def test_default_parameters(d_model: int) -> None:
    """weight инициализируется единицами, bias — нулями."""
    layer = LayerNorm(d_model)
    torch.testing.assert_close(layer.weight, torch.ones(d_model))
    torch.testing.assert_close(layer.bias, torch.zeros(d_model))


def test_output_shape_single_row(d_model: int) -> None:
    x = torch.randn(1, d_model)
    out = LayerNorm(d_model)(x)
    assert out.shape == (1, d_model)


def test_output_shape_batch(d_model: int, batch_size: int) -> None:
    x = torch.randn(batch_size, d_model)
    out = LayerNorm(d_model)(x)
    assert out.shape == (batch_size, d_model)


def test_output_shape_three_dimensional(
    d_model: int, batch_size: int, seq_len: int
) -> None:
    """Нормализация идёт по последнему измерению, форма сохраняется."""
    x = torch.randn(batch_size, seq_len, d_model)
    out = LayerNorm(d_model)(x)
    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# 2. Численное сравнение с эталоном torch.nn.LayerNorm.
# ---------------------------------------------------------------------------

def test_matches_torch_nn_single_row(
    d_model: int, eps: float, rtol: float, atol: float, generator: torch.Generator
) -> None:
    x = torch.randn(1, d_model, generator=generator)
    layer = LayerNorm(d_model, eps=eps)
    torch.testing.assert_close(
        layer(x), _reference(x, layer), rtol=rtol, atol=atol
    )


def test_matches_torch_nn_batch(
    d_model: int,
    batch_size: int,
    eps: float,
    rtol: float,
    atol: float,
    generator: torch.Generator,
) -> None:
    x = torch.randn(batch_size, d_model, generator=generator)
    layer = LayerNorm(d_model, eps=eps)
    torch.testing.assert_close(
        layer(x), _reference(x, layer), rtol=rtol, atol=atol
    )


def test_matches_manual_calculation(
    d_model: int, batch_size: int, eps: float, rtol: float, atol: float
) -> None:
    """Ручной эталон: (x - mean) / sqrt(var + eps) при weight=1, bias=0."""
    x = torch.randn(batch_size, d_model)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    expected = (x - mean) / torch.sqrt(var + eps)

    torch.testing.assert_close(
        LayerNorm(d_model, eps=eps)(x), expected, rtol=rtol, atol=atol
    )


def test_uses_default_eps(d_model: int, eps: float) -> None:
    """Вызов без eps использует значение по умолчанию."""
    assert LayerNorm(d_model).eps == eps


def test_custom_eps(
    d_model: int,
    batch_size: int,
    custom_eps: float,
    rtol: float,
    atol: float,
    generator: torch.Generator,
) -> None:
    """Нестандартное eps действительно влияет на результат."""
    x = torch.randn(batch_size, d_model, generator=generator)
    layer = LayerNorm(d_model, eps=custom_eps)
    torch.testing.assert_close(
        layer(x), _reference(x, layer), rtol=rtol, atol=atol
    )


# ---------------------------------------------------------------------------
# 3. Affine-параметры.
# ---------------------------------------------------------------------------

def test_affine_parameters_applied(
    d_model: int,
    batch_size: int,
    eps: float,
    rtol: float,
    atol: float,
    weight_min: float,
    weight_max: float,
    bias_min: float,
    bias_max: float,
    generator: torch.Generator,
) -> None:
    """Неоднородные weight/bias применяются к нормализованному входу."""
    x = torch.randn(batch_size, d_model, generator=generator)
    layer = LayerNorm(d_model, eps=eps)
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(weight_min, weight_max, d_model))
        layer.bias.copy_(torch.linspace(bias_min, bias_max, d_model))

    torch.testing.assert_close(
        layer(x), _reference(x, layer), rtol=rtol, atol=atol
    )


# ---------------------------------------------------------------------------
# 4. Граничные случаи.
# ---------------------------------------------------------------------------

def test_zero_tensor(
    d_model: int, pair_rows: int, eps: float, rtol: float, atol: float
) -> None:
    """Нулевой вход: выход должен совпасть с эталоном и быть нулевым."""
    x = torch.zeros(pair_rows, d_model)
    layer = LayerNorm(d_model, eps=eps)
    out = layer(x)
    torch.testing.assert_close(out, _reference(x, layer), rtol=rtol, atol=atol)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=rtol, atol=atol)


def test_constant_nonzero_input(
    d_model: int,
    pair_rows: int,
    constant_value: float,
    rtol: float,
    atol: float,
) -> None:
    """Строка без разброса нормализуется в ноль (bias=0)."""
    x = torch.full((pair_rows, d_model), constant_value)
    out = LayerNorm(d_model)(x)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=rtol, atol=atol)


def test_very_large_values(
    d_model: int,
    pair_rows: int,
    large_value: float,
    eps: float,
    rtol: float,
    atol: float,
) -> None:
    """Очень большие значения не дают NaN/Inf и совпадают с эталоном."""
    x = torch.full((pair_rows, d_model), large_value)
    layer = LayerNorm(d_model, eps=eps)
    out = layer(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, _reference(x, layer), rtol=rtol, atol=atol)


def test_batch_size_one(
    d_model: int, single_batch_size: int, rtol: float, atol: float
) -> None:
    """batch=1 без явного указания eps."""
    x = torch.randn(single_batch_size, d_model)
    layer = LayerNorm(d_model)
    torch.testing.assert_close(
        layer(x), _reference(x, layer), rtol=rtol, atol=atol
    )


def test_default_optional_args(
    d_model: int, num_rows: int, rtol: float, atol: float
) -> None:
    """Вызов LayerNorm(d_model) без необязательных аргументов."""
    x = torch.randn(num_rows, d_model)
    layer = LayerNorm(d_model)
    out = layer(x)
    assert out.shape == (num_rows, d_model)
    torch.testing.assert_close(out, _reference(x, layer), rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 5. Свойства нормализации и автодифференцирование.
# ---------------------------------------------------------------------------

def test_normalizes_over_last_dimension(
    d_model: int,
    batch_size: int,
    seq_len: int,
    rtol: float,
    stat_atol: float,
) -> None:
    """После нормализации mean≈0 и var≈1 по последнему измерению."""
    x = torch.randn(batch_size, seq_len, d_model)
    out = LayerNorm(d_model)(x)

    mean = out.mean(dim=-1)
    var = out.var(dim=-1, unbiased=False)
    torch.testing.assert_close(
        mean, torch.zeros_like(mean), rtol=rtol, atol=stat_atol
    )
    torch.testing.assert_close(
        var, torch.ones_like(var), rtol=rtol, atol=stat_atol
    )


def test_gradients_flow(
    d_model: int, batch_size: int, rtol: float, atol: float
) -> None:
    """Градиенты доходят до входа, weight и bias и конечны."""
    x = torch.randn(batch_size, d_model, requires_grad=True)
    layer = LayerNorm(d_model)
    out = layer(x)
    out.sum().backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None
    assert x.grad.shape == x.shape
    assert layer.weight.grad.shape == layer.weight.shape
    assert layer.bias.grad.shape == layer.bias.shape
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.weight.grad).all()
    assert torch.isfinite(layer.bias.grad).all()
    torch.testing.assert_close(
        layer.bias.grad,
        torch.full_like(layer.bias.grad, batch_size),
        rtol=rtol,
        atol=atol,
    )
