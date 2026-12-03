"""Тесты оператора LayerNorm (src/ops/layernorm.py)."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Корень репозитория на sys.path, чтобы импорт src.ops.layernorm работал
# при запуске pytest из любой директории (стандартная библиотека + pytest).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ops.layernorm import LayerNorm  # noqa: E402


# ---------------------------------------------------------------------------
# Фикстуры: все константы вынесены сюда, без магических чисел в тестах.
# ---------------------------------------------------------------------------

@pytest.fixture
def d_model() -> int:
    """Размерность последнего измерения (каналов)."""
    return 16


@pytest.fixture
def batch_size() -> int:
    """Размер батча для «обычного» входа."""
    return 4


@pytest.fixture
def single_batch_size() -> int:
    """Размер батча для граничного случая batch=1."""
    return 1


@pytest.fixture
def rtol() -> float:
    """Относительный допуск численного сравнения."""
    return 1e-2


@pytest.fixture
def atol() -> float:
    """Абсолютный допуск численного сравнения."""
    return 1e-3


@pytest.fixture
def eps() -> float:
    """Необязательный параметр eps по умолчанию (как в реализации)."""
    return 1e-5


@pytest.fixture
def large_value() -> float:
    """Очень большое значение для граничного теста."""
    return 1e6


@pytest.fixture
def generator() -> torch.Generator:
    """Детерминированный генератор случайных чисел."""
    gen = torch.Generator()
    gen.manual_seed(0)
    return gen


def _reference(x: torch.Tensor, d: int, e: float) -> torch.Tensor:
    """Эталон: torch.nn.LayerNorm с теми же параметрами и дефолтным affine."""
    ref = nn.LayerNorm(d, eps=e)
    with torch.no_grad():
        ref.weight.fill_(1.0)
        ref.bias.fill_(0.0)
    return ref(x)


# ---------------------------------------------------------------------------
# 1. Проверка формы выходного тензора: (1, D) и (B, D).
# ---------------------------------------------------------------------------

def test_output_shape_single_row(d_model: int) -> None:
    x = torch.randn(1, d_model)
    out = LayerNorm(d_model)(x)
    assert out.shape == (1, d_model)


def test_output_shape_batch(d_model: int, batch_size: int) -> None:
    x = torch.randn(batch_size, d_model)
    out = LayerNorm(d_model)(x)
    assert out.shape == (batch_size, d_model)


# ---------------------------------------------------------------------------
# 2. Численное сравнение с эталоном torch.nn.LayerNorm.
# ---------------------------------------------------------------------------

def test_matches_torch_nn_single_row(
    d_model: int, eps: float, rtol: float, atol: float, generator: torch.Generator
) -> None:
    x = torch.randn(1, d_model, generator=generator)
    out = LayerNorm(d_model, eps=eps)(x)
    ref = _reference(x, d_model, eps)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_matches_torch_nn_batch(
    d_model: int,
    batch_size: int,
    eps: float,
    rtol: float,
    atol: float,
    generator: torch.Generator,
) -> None:
    x = torch.randn(batch_size, d_model, generator=generator)
    out = LayerNorm(d_model, eps=eps)(x)
    ref = _reference(x, d_model, eps)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_matches_manual_calculation(
    d_model: int, batch_size: int, eps: float, rtol: float, atol: float
) -> None:
    """Ручной эталон: нормализация + affine weight=1, bias=0."""
    x = torch.randn(batch_size, d_model)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    expected = (x - mean) / torch.sqrt(var + eps)

    out = LayerNorm(d_model, eps=eps)(x)
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 3. Граничные случаи: ноль, очень большие значения, batch=1,
#    отсутствие необязательных аргументов.
# ---------------------------------------------------------------------------

def test_zero_tensor(
    d_model: int, eps: float, rtol: float, atol: float
) -> None:
    """Нулевой вход: выход должен совпасть с эталоном (≈ bias = 0)."""
    x = torch.zeros(2, d_model)
    out = LayerNorm(d_model, eps=eps)(x)
    ref = _reference(x, d_model, eps)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        out, torch.zeros_like(out), rtol=rtol, atol=atol
    )


def test_very_large_values(
    d_model: int, large_value: float, eps: float, rtol: float, atol: float
) -> None:
    """Очень большие значения: результат нормализации ≈ O(1)."""
    x = torch.full((2, d_model), large_value)
    out = LayerNorm(d_model, eps=eps)(x)
    ref = _reference(x, d_model, eps)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_batch_size_one(
    d_model: int, single_batch_size: int, rtol: float, atol: float
) -> None:
    """batch=1 без явного указания необязательных аргументов (eps по умолчанию)."""
    x = torch.randn(single_batch_size, d_model)
    out = LayerNorm(d_model)(x)
    ref = _reference(x, d_model, 1e-5)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_default_optional_args(d_model: int, rtol: float, atol: float) -> None:
    """Вызов без необязательных аргументов: LayerNorm(d_model)."""
    x = torch.randn(3, d_model)
    layer = LayerNorm(d_model)  # eps не передаём — используется значение по умолчанию
    out = layer(x)
    assert out.shape == (3, d_model)
    ref = _reference(x, d_model, 1e-5)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
