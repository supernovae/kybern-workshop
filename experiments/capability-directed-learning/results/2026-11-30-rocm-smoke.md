# WSL2 ROCm workflow check, 2026-11-30

Try `try-20261130T192429Z-7b931bbd` completed on one AMD Radeon RX 7900 XTX
(`gfx1100`). The registered interpreter used CPython 3.14.4 and PyTorch
2.15.0+rocm10.0. The [CPU record](2026-11-30-cpu-smoke.md) identifies the
source patch, dataset, and seed. Each arm completed one optimizer update
and 16 supervised targets. The paired try took 37.8 seconds including
startup and both runs. Treat that time as workflow elapsed time.

| Arm | Step | Supervised targets | Lexical Engram | Correct / items | Checkpoint digest |
| --- | ---: | ---: | --- | ---: | --- |
| Dense | 0 | 0 | Absent | 0 / 30 | `24095af520f994e3a5d8f27253f5c4ec00ee2c3703b5c26db3af1f8ba89c286c` |
| Dense | 1 | 16 | Absent | 0 / 30 | `62d1c6f837388e9a06d33e58d71def56e5c5ef7d6412cb25cfcfaa42427c4d32` |
| Hybrid | 0 | 0 | Enabled | 0 / 30 | `3b19139f33cf937623b06041352317c635ae964eff7741bcbe32c6ea7fea0a0c` |
| Hybrid | 0 | 0 | Bypassed | 0 / 30 | `3b19139f33cf937623b06041352317c635ae964eff7741bcbe32c6ea7fea0a0c` |
| Hybrid | 1 | 16 | Enabled | 0 / 30 | `3d84e5d8eee03e3e63a4d6521d981c6466318d980f8e79f0959899b644d8a22b` |
| Hybrid | 1 | 16 | Bypassed | 0 / 30 | `3d84e5d8eee03e3e63a4d6521d981c6466318d980f8e79f0959899b644d8a22b` |

The run IDs are `lab-base-7e4181ea6881a1da-try-20261130T192429Z-7b931bbd`
and `lab-try-20261130T192429Z-7b931bbd`. The paired losses both round to
5.4414. This verifies ROCm training and checkpoint inference. Energy and
FLOPs were unmeasured. The policy recipe's proposed 984,000-parameter
instruction parent derived, validated, and inspected separately. It has yet
to train.
