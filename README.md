# Ten Dots: a physics-informed neural network from first principles

A damped spring is measured ten times in its first 0.3 seconds, with noise. What does it do for the next 0.7?

This repository trains two identical neural networks on those ten dots. One sees only the dots. The other also has to obey `m x'' + c x' + k x = 0` at 60 times where nothing was measured.

**Read the guide: https://pinn.runs-on.dev**. It has interactive figures, including both networks training live in the page.

![Two networks trained on the same ten dots: the plain one wanders off, the PINN follows the true spring](docs/assets/cover.svg)

## Results

Mean squared error on 0.3 to 1 s, over ten seeds (each with its own noise and starting weights).

| Method | Median | Worst seed |
|---|---|---|
| Plain network | 1.6 | 3.4 |
| Always answer zero | 0.078 | 0.078 |
| **PINN** | **3.8e-6** | **3.3e-5** |
| Least squares with the exact formula | 2.6e-6 | 2.7e-5 |

- The PINN's error is about **21,000 times lower than always answering zero**, and about 440,000 times lower than the plain network's. The second ratio is larger and means less, because the plain network's error is nearly arbitrary.
- It is **1.4 times the error of least squares**, the best linear unbiased method for this data. On this problem least squares is also much faster. The guide says when a PINN is worth it and when it isn't.
- On a spring four times faster, the same setup reports a physics loss near `1e-7` and is wrong. The network obeys the equation at the points where it is checked and breaks it between them. [Chapter 8](https://pinn.runs-on.dev/breaks.html) measures this and fixes it.

## A spring with no formula

Add a cube to the law, `m x'' + c x' + k x + beta x^3 = 0` with `beta = 300`, and the formula behind least squares is gone. The truth now comes from Runge-Kutta, and the fair yardstick becomes a **shooting method**: integrate from a guessed start and correct the guess by Gauss-Newton. The PINN changes by one term in its residual. Nothing else was retuned.

| Method | Median | Worst seed |
|---|---|---|
| Plain network | 0.46 | 1.6 |
| Linear formula, least squares | 0.12 | 0.12 |
| Always answer zero | 0.11 | 0.11 |
| PINN told the linear law | 0.099 | 0.10 |
| **PINN** | **5.6e-6** | **2.7e-5** |
| Shooting with the true law | 5.4e-6 | 2.1e-5 |

- The old shortcut is now **worse than answering zero**. The best linear spring through the dots is the wrong spring.
- The PINN and shooting are **level**: a median ratio of 1.03, and the PINN ahead on 5 seeds of 10. On the linear spring it was 1.4 times behind least squares. Shooting is still about 60 times faster.
- One PINN run reports a physics loss of `2e-6` and a dense residual of `0.03`. It bends between two collocation points in the first 17 ms to reach a noisy first dot. The dense check from chapter 8 caught it unchanged. [Chapter 10](https://pinn.runs-on.dev/nonlinear.html) has the details.
- Turn the cube up and the PINN holds until `beta = 1000`. There it falls behind until the residual is divided by `k + beta` instead of `k`. At `beta = 3000` the swing is as fast as chapter 8's spring, and the PINN fails the same way.
- Asked to find `beta` as well, the PINN pins `k + 0.51 beta` to within a few units and not the two numbers separately. At 1% noise the best possible spread is about ±46 for `k` and ±89 for `beta`, so a classical five-parameter fit scatters along the same line. With perfect dots the classical fit recovers both exactly and the PINN doesn't.

## What is inside

| Path | What it is |
|---|---|
| `pinn/physics.py` | the oscillator and its exact solution |
| `pinn/derivatives.py`, `pinn/losses.py` | x' and x'' by autograd, the residual |
| `pinn/train.py`, `pinn/models.py` | Adam then L-BFGS; the plain net and the PINN |
| `pinn/inverse.py` | recover c and k from the dots |
| `pinn/classical.py` | least squares and the noise floor |
| `pinn/nonlinear.py` | the stiffening spring: Runge-Kutta, shooting, and its noise floor |
| `pinn/scratch.py` | the PINN in NumPy, every gradient derived by hand |
| `docs/assets/engine.js` | the same again in JavaScript, for the live figures |
| `experiments/`, `results/` | every experiment and its recorded numbers |
| `docs/`, `tools/guide/` | the field guide and the script that builds it |

## How this was built

I started from Ben Moseley's damped-oscillator tutorial (see References). The code, tests, experiments and the guide were then developed with Claude, Anthropic's AI assistant, working from that starting point. The first 30 commits were made in one sitting from the finished work, which is why many are seconds apart and why their timestamps say nothing about how long each step took. Commits after that are made as the work happens.

<!-- Add in your own words: what you wrote or derived yourself, what you changed after reading the generated code, and one thing that went wrong. -->

## Limitations

- One dimension and one equation. Nothing here shows the method working on turbulence or shocks.
- The PINN gives a curve and no error bar. Least squares and the shooting method both give a covariance.
- The recorded results were made with versions that may differ from `requirements.lock`, which records the versions used for the last verification. Older results files carry no environment record (new runs write one to `results/meta/`), and last digits change across PyTorch versions.
- Reproducing the tables takes hours (`python -m experiments.*`). The test suite takes about 40 s in CI and a few minutes on a laptop.
- It is a worked example, not a library. The API is shaped around this one experiment, and there are no type hints.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only, much smaller
pip install -r requirements-dev.txt

python -m pytest -q             # about 40 s in CI, a few minutes on a laptop
node --test tests/engine.test.mjs

python -m experiments.headline  # ten seeds, five methods
python -m experiments.ablations # one change at a time
python -m experiments.frequency
python -m experiments.inverse
python -m experiments.nonlinear # the spring with no formula

python -m tools.guide.build     # rebuild docs/ from pages and results
python -m http.server -d docs 8000
```

## References

- Lagaris, Likas, Fotiadis. *Artificial neural networks for solving ordinary and partial differential equations.* IEEE Transactions on Neural Networks, 1998.
- Raissi, Perdikaris, Karniadakis. *Physics-informed neural networks.* Journal of Computational Physics, 2019.
- Krishnapriyan et al. *Characterizing possible failure modes in physics-informed neural networks.* NeurIPS, 2021.
- Wang, Teng, Perdikaris. *Understanding and mitigating gradient flow pathologies in physics-informed neural networks.* SIAM Journal on Scientific Computing, 2021.
- Moseley. *So, what is a physics-informed neural network?* 2021. The damped oscillator as a teaching example.

## License

MIT. See [LICENSE](LICENSE).
