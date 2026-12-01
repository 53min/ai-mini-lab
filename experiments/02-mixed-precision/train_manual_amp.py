"""학습 루프 속 loss scaling과 master weight: 수동 구현 vs PyTorch AMP

선형 회귀를 네 가지 설정으로 100 step 학습하고, fp16 gradient underflow와
loss scaling의 효과를 비교한다.

설정
  1  fp32 기준선                        run_fp32()
  2  fp16 + fp32 master, S = 1          run_manual(S=1)        범위 문제만 떼어 보기
  3  fp16 + fp32 master, S = 2^k        run_manual(S=2**k)     수동 혼합 정밀도
  4  PyTorch AMP (autocast + GradScaler) run_amp()

실행: python train_manual_amp.py --s-exp 10   (설정 3의 S = 2^10, 기본값)
      python train_manual_amp.py --s-exp 16   (설정 3의 S = 2^16)
CPU로 1분 이내. CPU에서 fp16 행렬곱이 안 되는 구버전 PyTorch라면 업그레이드가 필요하다.
"""
import argparse
import os

import torch
import torch.nn.functional as F

CFG = dict(
    steps=100,
    n=4096,            # 평균 내는 행 수 (배치 × 토큰에 해당)
    d_in=64,
    d_out=16,
    lr=1e-2,
    data_scale=3e-4,   # fp32 gradient가 fp16 하한(2^-24) 아래로 오도록 고른 입력 크기
    seed=0,
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_data():
    """선형 회귀: Y = X @ W_true. 모든 설정이 같은 데이터와 초기값(0)을 쓴다."""
    g = torch.Generator().manual_seed(CFG["seed"])
    X = torch.randn(CFG["n"], CFG["d_in"], generator=g) * CFG["data_scale"]
    W_true = torch.randn(CFG["d_in"], CFG["d_out"], generator=g)
    Y = X @ W_true
    W_init = torch.zeros(CFG["d_in"], CFG["d_out"])
    return X.to(DEVICE), Y.to(DEVICE), W_init.to(DEVICE)


def make_opt(params):
    # gradient 자체가 1e-8 근처라, 기본 eps(1e-8)가 update를 누르지 않도록 eps를 작게 둔다
    return torch.optim.Adam(params, lr=CFG["lr"], eps=1e-16)


def eval_loss(W, X, Y):
    """비교용 loss: 어느 설정이든 fp32로 계산"""
    with torch.no_grad():
        return F.mse_loss(X @ W.float(), Y).item()


def zero_ratio(g):
    """g에서 정확히 0인 원소의 비율"""
    return (g == 0).float().mean().item()


def run_fp32(X, Y, W_init):
    W = W_init.clone().requires_grad_()
    opt = make_opt([W])
    log = dict(loss=[], zero=[])
    for _ in range(CFG["steps"]):
        opt.zero_grad()
        loss = F.mse_loss(X @ W, Y)
        loss.backward()
        log["zero"].append(zero_ratio(W.grad))
        opt.step()
        log["loss"].append(eval_loss(W, X, Y))
    return W.detach(), log


def run_manual(X, Y, W_init, S):
    master = W_init.clone().requires_grad_()   # fp32 master weight: optimizer는 이것만 update
    opt = make_opt([master])
    X16 = X.half()                             # 입력 activation은 fp16
    log = dict(loss=[], zero=[], skipped=0)

    for _ in range(CFG["steps"]):
        opt.zero_grad()
        # 1. master → fp16 사본 (매 step 새로 만드는 것이 동기화). requires_grad_는 마지막에 붙여 leaf로 만든다
        w16 = master.half().detach().requires_grad_()
        # 2. fp16 forward, loss는 fp32
        pred = X16 @ w16
        loss = F.mse_loss(pred.float(), Y)
        # 3. loss scaling 후 backward → w16.grad (fp16)
        loss = loss * S
        loss.backward()
        # 4. fp32로 옮긴 뒤 ÷S
        g32 = w16.grad.float() / S
        log["zero"].append(zero_ratio(g32))
        # 5. inf/NaN이면 이번 step 건너뜀
        if not torch.isfinite(g32).all():
            log["skipped"] += 1
            log["loss"].append(eval_loss(master, X, Y))
            continue
        # 6. fp32 gradient를 master에 넘겨 update
        master.grad = g32
        opt.step()
        log["loss"].append(eval_loss(master, X, Y))
    return master.detach(), log


def run_amp(X, Y, W_init):
    W = W_init.clone().requires_grad_()        # weight는 fp32 그대로 (= master)
    opt = make_opt([W])
    scaler = torch.amp.GradScaler(DEVICE)      # 기본: S = 2^16에서 시작하는 동적 loss scaling
    log = dict(loss=[], zero=[], scale=[])
    for _ in range(CFG["steps"]):
        opt.zero_grad()
        with torch.autocast(device_type=DEVICE, dtype=torch.float16):
            loss = F.mse_loss(X @ W, Y)        # matmul은 fp16, mse_loss는 autocast가 fp32로 계산
        scaler.scale(loss).backward()          # (loss × S).backward()
        scaler.unscale_(opt)                   # W.grad ÷ S (fp32)
        log["zero"].append(zero_ratio(W.grad))
        log["scale"].append(scaler.get_scale())
        scaler.step(opt)                       # inf/NaN이 있으면 내부에서 건너뜀
        scaler.update()                        # 동적 규칙으로 S 조정
        log["loss"].append(eval_loss(W, X, Y))
    return W.detach(), log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-exp", type=int, default=10, help="설정 3의 loss scale 지수 k (S = 2^k)")
    args = parser.parse_args()
    s_manual = 2 ** args.s_exp

    torch.manual_seed(CFG["seed"])
    X, Y, W_init = make_data()

    # fp32 gradient가 fp16 하한(2^-24) 근처인지 확인
    W0 = W_init.clone().requires_grad_()
    F.mse_loss(X @ W0, Y).backward()
    g = W0.grad.abs()
    print(f"[준비] fp32 gradient |g|: min {g.min():.2e}, median {g.median():.2e}, max {g.max():.2e}, "
          f"2^-24 미만 비율 {(g < 2 ** -24).float().mean():.2f}\n")

    results = {
        "1 fp32": run_fp32(X, Y, W_init),
        "2 fp16, S=1": run_manual(X, Y, W_init, S=1),
        f"3 manual, S=2^{args.s_exp}": run_manual(X, Y, W_init, S=s_manual),
        "4 AMP": run_amp(X, Y, W_init),
    }

    W_ref = results["1 fp32"][0]
    print(f"{'설정':22s} {'최종 loss':>10s} {'평균 0 비율':>10s} {'weight 상대 차이':>14s}")
    for name, (W, log) in results.items():
        rel = ((W - W_ref).norm() / W_ref.norm()).item()
        zr = sum(log["zero"]) / len(log["zero"])
        print(f"{name:22s} {log['loss'][-1]:10.3e} {zr:10.3f} {rel:14.2e}")
    amp_scale = results["4 AMP"][1]["scale"]
    print(f"\nAMP의 S: 처음 {amp_scale[0]:.0f} → 마지막 {amp_scale[-1]:.0f}")
    for name, (_, log) in results.items():
        if "skipped" in log:
            print(f"{name}: 건너뛴 step {log['skipped']}개")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs("results", exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for name, (_, log) in results.items():
            ax[0].plot(log["loss"], label=name)
            ax[1].plot(log["zero"], label=name)
        ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("loss (fp32 eval)")
        ax[1].set_xlabel("step"); ax[1].set_ylabel("zero-gradient ratio")
        ax[0].legend(); fig.tight_layout()
        out = f"results/train_manual_amp_s{args.s_exp}.png"
        fig.savefig(out, dpi=150)
        print(f"\n그래프 저장: {out}")
    except ImportError:
        print("\nmatplotlib이 없어 그래프는 건너뜀")