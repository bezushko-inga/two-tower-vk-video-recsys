"""Локальная проверка решения перед отправкой на AllCups.

Запуск (из папки, где лежат solution.py и public_cases.pt):
    python check_solution.py

На AllCups публичная часть проверяется на тех же входах, приватная — на других.
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
VALUE_RTOL, VALUE_ATOL = 1e-4, 1e-5
GRAD_RTOL, GRAD_ATOL = 1e-3, 1e-6


def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_case(fn, inputs, expected):
    inputs = {k: v.clone().requires_grad_(v.is_floating_point()) for k, v in inputs.items()}
    loss = fn(**inputs)
    if not isinstance(loss, torch.Tensor) or loss.dim() != 0:
        return "функция должна возвращать скаляр torch.Tensor"
    if not torch.isfinite(loss):
        return "лосс равен nan/inf (проверьте численную устойчивость)"
    if abs(loss.item() - expected["value"]) > VALUE_ATOL + VALUE_RTOL * abs(expected["value"]):
        return f"значение лосса {loss.item():.6f}, ожидается {expected['value']:.6f}"
    loss.backward()
    for name, ref_grad in expected["grads"].items():
        grad = inputs[name].grad
        if grad is None:
            return f"нет градиента по {name}"
        scale = ref_grad.abs().max().item()
        if not torch.allclose(grad.double(), ref_grad, rtol=GRAD_RTOL, atol=GRAD_ATOL + GRAD_RTOL * scale):
            return f"градиент по {name} не совпадает с ожидаемым"
    return ""


def main():
    solution = load_solution(os.path.join(HERE, "solution.py"))
    cases = torch.load(os.path.join(HERE, "public_cases.pt"))
    status = {}
    for fn_name, case_name, inputs, expected in cases:
        if status.get(fn_name):
            continue
        fn = getattr(solution, fn_name, None)
        if fn is None:
            status[fn_name] = "функция не найдена"
            continue
        try:
            reason = check_case(fn, inputs, expected)
        except NotImplementedError:
            reason = "не реализована"
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
        status[fn_name] = f"[тест {case_name}] {reason}" if reason else ""

    for fn_name, reason in status.items():
        print(f"{'OK  ' if not reason else 'FAIL'} {fn_name}" + (f": {reason}" if reason else ""))
    passed = sum(not r for r in status.values())
    print(f"\nВерно: {passed} из {len(status)}")
    sys.exit(0 if passed == len(status) else 1)


if __name__ == "__main__":
    main()
