# 02-mixed-precision 수도코드

## update 시뮬레이션 (simulate_update.py)

```text
# value: 저장 형식의 격자 위에 있는 값, update: 더할 양 (|update| < 한 칸)
def update_round(value, update, method="basic"):
    if update < 0:
        lower = value의 이전 칸
        upper = value
    else:
        lower = value
        upper = value의 다음 칸
    target = value + update                    # 반올림 전의 정확한 값

    if method == "basic":                      # 가까운 쪽으로
        if target >= (lower + upper) / 2: return upper
        else: return lower
    if method == "stochastic":                 # P(upper) = (target - lower) / (upper - lower)
        r = [0, 1) 균등 난수
        if r >= (upper - target) / (upper - lower): return upper
        else: return lower


def update(w, delta, precision, method):
    x = w를 precision으로 저장
    y = delta (fp32)
    c = 0                                      # 아직 반영되지 않은 update의 누적 (미반영분)
    100번 반복:
        if method == "SR":
            x = update_round(x, y, "stochastic")
        elif method == "Kahan":
            c += y
            bef = x
            aft = update_round(x, c, "basic")  # 쌓인 미반영분을 반영 시도
            c -= aft - bef                     # 실제로 반영된 만큼 뺌
            x = aft
        else:
            x = update_round(x, y, "basic")
    return x
```

## 수동 혼합 정밀도 학습 루프 (train_manual_amp.py)

```text
master = fp32 weight                           # optimizer는 master만 update
for step:
    w16 = master를 fp16으로 복사 (gradient를 받도록)    # master → 16비트 동기화
    loss = loss_fn(X16 @ w16)                  # forward fp16, loss fp32
    (loss * S).backward()                      # w16.grad (fp16)에 S배 된 gradient
    g32 = w16.grad를 fp32로 옮긴 뒤 / S
    if g32에 inf 또는 NaN: 이번 step 건너뜀
    master.grad = g32
    optimizer.step()                           # fp32 master update
```