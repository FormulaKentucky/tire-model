# Hierarchical R20 Pacejka PINN

Jointly training the tire-level and sweep-level coefficients reduced held-out force error most for combined slip. With a whole size omitted, the Huber hierarchy lowered mean RMSE by 8 N for combined Fx and 15 N for combined Fy. Pure longitudinal improved by 3 N and lateral stayed within 1 N of the current model. First-pass labels improved agreement with the individual sweep coefficients, particularly for Gx.

## Model structure

- The **tire-level head** starts from the current regularized RBF PINN, then learns a bounded update to its geometry-conditioned P or R vector. Those parameters imply local shape coefficients through the deployed Pacejka equations.
- The **sweep-level head** uses load, camber and, for combined slip, slip angle to predict bounded adjustments to those local coefficients. It exposes (B, C, D, E, S_h, S_v) for pure slip and the corresponding BCES terms for Gx and Gy. The G corrections retain their normalized pure-slip limits. The sweep head is shared across geometries for each force family.
- The **first pass** fits compact shape vectors to each measured sweep with bounded NLLS and a weak seed penalty. A Gy sweep uses a slip-dependent lateral offset that vanishes at zero slip ratio. Those labels supervise the sweep head. For each family, PyTorch L-BFGS fits both heads together against measured force, with a second force loss on the tire-only path and a penalty on the size of the local adjustments. Gx and Gy use the corresponding pure-slip model trained earlier in the same fold.

Huber is quadratic for small force errors and linear for large errors. The transition is 4.5% of each training configuration’s 95th percentile absolute force, about 70–157 N across these data. Both hierarchy variants use the same robust penalty on coefficient-label error. The Huber ablation also drops those labels while keeping the same architecture and congruence penalty.

## Held-out force results

Values are means of per-configuration RMSE in N on the same Round 9 rows as the previous benchmark. Each fold fits both heads on the training configurations only. First-pass fits on omitted configurations are used to score coefficient agreement. Combined-slip scores include the error of predicting their pure-slip inputs.

### Whole tire size omitted

| Model | Lateral | Longitudinal | Combined Fx | Combined Fy |
|---|---:|---:|---:|---:|
| Current regularized RBF | 198.3 | 193.9 | 178.9 | 253.1 |
| Tire level only, squared force loss | 200.0 | 194.2 | 176.7 | 248.9 |
| Tire level only, Huber force loss | 197.9 | 193.5 | 177.5 | 246.3 |
| Joint hierarchy, squared force loss | 204.6 | 192.3 | **169.7** | 246.7 |
| Joint Huber, without sweep labels | 199.3 | 191.1 | 173.9 | 238.7 |
| Joint Huber, with sweep labels | 199.0 | **191.1** | 170.9 | **237.6** |

### One rim configuration omitted

| Model | Lateral | Longitudinal | Combined Fx | Combined Fy |
|---|---:|---:|---:|---:|
| Current regularized RBF | 113.8 | 188.7 | 175.2 | 161.8 |
| Tire level only, squared force loss | 113.1 | 189.6 | 170.4 | 160.7 |
| Tire level only, Huber force loss | 112.3 | 187.4 | 171.5 | 160.6 |
| Joint hierarchy, squared force loss | 113.6 | 184.2 | **163.5** | **153.9** |
| Joint Huber, without sweep labels | 112.3 | 182.3 | 166.0 | 154.7 |
| Joint Huber, with sweep labels | **112.2** | **182.2** | 166.1 | 154.4 |

The whole-size comparison shows where the first-pass loss helps. For Gx, the scale-normalized coefficient error fell from 0.353 to 0.230 when the Huber hierarchy used the sweep labels, and force RMSE fell from 173.9 to 170.9 N. The coefficient error also fell for the other three families, with smaller changes in force RMSE. The Huber hierarchy’s average whole-size p95 absolute combined Fy error was 530 N, down from 562 N with squared force loss.

With all configurations fitted, the Huber hierarchy gave 87.9 N lateral, 174.5 N longitudinal, 151.0 N combined Fx, and 132.3 N combined Fy. The corresponding direct NLLS controls were 83.8, 175.3, 142.2, and 123.4 N. These fit-set results describe calibration. In the whole-size fold for the 16-inch tire, lateral RMSE increased from 113.5 to 124.0 N on the 7-inch rim and from 99.0 to 109.1 N on the 8-inch rim. Both 16-inch rims still lack straight-line and combined-slip measurements. The small number of sizes with straight-line data leaves one measured size in each longitudinal and combined-slip whole-size training fold.

[Holdout error figure](geometry_holdouts.png) · [Example coefficient curves](coefficient_layers.png) · [Whole-size CSV](holdout_size.csv) · [Rim-configuration CSV](holdout_configuration.csv) · [Fit-set CSV](all_fit.csv)

## Use and reproduce

The experimental Huber hierarchy is available through the NumPy API in `code/r20_hierarchical.py`. The predictor loads `hierarchical_model.npz` by default. Pass `tire_only=True` to inspect force or coefficients implied by the tire-level path. The previous RBF predictor remains available through its existing entry point.

```python
from r20_hierarchical import R20HierarchicalModel

model = R20HierarchicalModel()
geometry = (20.5, 7.0, 13.0, 7.0)
terms = model.coefficients("lateral", geometry, 900, slip_angle_deg=4, camber_deg=2)
fy = model.predict("gy", geometry, 900, slip_angle_deg=4, camber_deg=2, slip_ratio=0.08)
```

Run from `code/` or add it to `PYTHONPATH` for inference. To reproduce from the repository root, use the existing NLLS controls and fitting dependencies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for protocol in holdout_size holdout_configuration all_fit; do
    python code/analysis/r20_hierarchical_benchmark.py \
      --data-dir ../tire_model_old/data --protocol "$protocol" --workers 4
done
python code/analysis/plot_r20_hierarchy.py
```

Numerical checks reproduced the RBF prediction when the local correction was zero, recovered the pure-slip limits for Gx and Gy, and verified finite vectorized forces across the measured geometries and an intermediate geometry.
