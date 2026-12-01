"""update 소실과 대안: fp32 / bf16 / bf16 + Kahan / bf16 + stochastic rounding

w = 1.0에 Δ = -1e-3을 100번 더할 때, 저장 형식과 반올림 방식에 따라
최종 w가 어떻게 달라지는지 비교한다. 수도코드는 pseudo.md 참고.

실행: python simulate_update.py   (CPU, 수 초)
"""
import os

import torch

STEPS = 100        # update 횟수
W0 = 1.0           # 시작 weight
DELTA = -1e-3      # 매 step 더할 update (실제 optimizer처럼 fp32로 계산)
SEEDS = 100        # stochastic rounding 반복 횟수
C_DTYPE = torch.bfloat16   # Kahan 보정 버퍼 c의 저장 형식


def bf16_neighbor(v: torch.Tensor, direction: int) -> torch.Tensor:
    """bf16 격자에서 한 칸 위(+1) 또는 아래(-1)의 값 (양수만 가정).

    bf16 비트를 int16으로 보고 1을 더하거나 빼면 바로 옆 표현값이 된다.
    2의 거듭제곱 경계(예: 1.0 바로 아래는 칸 크기가 2^-8)도 자동으로 처리된다.
    """
    assert v.dtype == torch.bfloat16 and v.item() > 0
    return (v.view(torch.int16) + direction).view(torch.bfloat16)


def update_round(value: torch.Tensor, update: torch.Tensor, method: str = "basic", gen=None):
    """bf16 값 value에 update를 더한 결과를 bf16 격자로 반올림한다 (|update| < 한 칸 가정)."""
    target = value.float() + update            # 반올림 전의 정확한 값 (fp32)
    if update < 0:
        lower, upper = bf16_neighbor(value, -1), value
    else:
        lower, upper = value, bf16_neighbor(value, +1)
    lo, up = lower.float(), upper.float()
    assert lo <= target <= up, "update가 한 칸보다 크다"

    if method == "basic":          # 가까운 쪽으로 반올림
        return upper if target >= (lo + up) / 2 else lower
    if method == "stochastic":     # 거리에 비례한 확률로 반올림: P(upper) = (target - lo) / (up - lo)
        r = torch.rand((), generator=gen)
        return upper if r >= (up - target) / (up - lo) else lower
    raise ValueError(method)


def update(w: float, delta: float, method: str, gen=None):
    """STEPS번 update한 뒤 (최종 w, Kahan 버퍼 c)를 돌려준다."""
    y = torch.tensor(delta, dtype=torch.float32)

    if method == "fp32":
        x = torch.tensor(w, dtype=torch.float32)
        for _ in range(STEPS):
            x = x + y
        return x.item(), None

    x = torch.tensor(w, dtype=torch.bfloat16)
    c = torch.tensor(0.0, dtype=C_DTYPE)           # 아직 반영되지 않은 update의 누적 (미반영분)
    for _ in range(STEPS):
        if method == "SR":
            x = update_round(x, y, "stochastic", gen)
        elif method == "Kahan":
            c = (c.float() + y).to(C_DTYPE)         # 이번 update를 미반영분에 더함
            bef = x
            aft = update_round(x, c.float(), "basic")   # 쌓인 미반영분을 반영 시도
            c = (c.float() - (aft.float() - bef.float())).to(C_DTYPE)  # 실제로 반영된 만큼 뺌
            x = aft
        else:  # "bf16": 가까운 쪽 반올림
            x = update_round(x, y, "basic")
    return x.item(), (c.item() if method == "Kahan" else None)


if __name__ == "__main__":
    expected = W0 + STEPS * DELTA
    print(f"목표값 (정확한 계산): {expected:.6f}\n")

    w_fp32, _ = update(W0, DELTA, "fp32")
    w_bf16, _ = update(W0, DELTA, "bf16")
    w_kahan, c = update(W0, DELTA, "Kahan")
    print(f"fp32         : {w_fp32:.6f}")
    print(f"bf16         : {w_bf16:.6f}")
    print(f"bf16 + Kahan : w = {w_kahan:.6f}, c(미반영분) = {c:+.6f}, w + c = {w_kahan + c:.6f}")

    finals = torch.tensor([update(W0, DELTA, "SR", torch.Generator().manual_seed(s))[0]
                           for s in range(SEEDS)])
    print(f"bf16 + SR    : 평균 = {finals.mean():.6f}, 표준편차 = {finals.std():.6f} (seed {SEEDS}개)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs("results", exist_ok=True)
        plt.figure(figsize=(6, 3.5))
        plt.hist(finals.numpy(), bins=20)
        for v, name in [(expected, "target"), (w_bf16, "bf16"), (w_kahan, "Kahan w")]:
            plt.axvline(v, linestyle="--", label=f"{name} = {v:.4f}")
        plt.xlabel("final w (stochastic rounding, 100 seeds)")
        plt.legend()
        plt.tight_layout()
        plt.savefig("results/simulate_update_sr_hist.png", dpi=150)
        print("\n그래프 저장: results/simulate_update_sr_hist.png")
    except ImportError:
        print("\nmatplotlib이 없어 그래프는 건너뜀")