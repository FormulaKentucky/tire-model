# Pressure-Stratified R20 Force Benchmark

**Parameter-sharing correction.** The separate-band and continuous-coefficient fits in this report allowed latent Pacejka parameters to change with pressure. Treat those results as a flexibility comparison. The follow-up separates operating pressure from the shared latent vector. [Shared-parameter rerun](../r20_shared_pressure/REPORT.md)

Separating pressure bands reduced measured-specimen force error with ordinary NLLS, even on sweeps omitted from the fit. The largest held-out gain was in lateral force. For a new rim width on a measured size, the pressure-stratified hierarchy performed best. For an entirely new size, the compact pressure-aware hierarchy retained the lowest aggregate error, and the continuous pressure-aware pooled NLLS fit was the strongest non-neural control.

## How the data were split

Each tire-size and rim-width configuration was subdivided into nominal **8, 10, 12, and 14 psi** bands. Each complete TTC sweep was assigned using its median measured pressure. The boundaries are 9, 11, and 13 psi. Every force row that passed the previous selection also had a valid pressure reading. Pressure within a sweep can drift, and the lowest two bands overlap slightly in pointwise pressure near their boundary.

For the same-specimen tests, three folds withheld whole sweeps within each pressure band and configuration. Scores were computed from the combined out-of-fold predictions. For the geometry tests, each fold withholds the entire size or rim configuration across all pressure bands. For the pressure-band tests, an entire pressure band is withheld from every specimen. Combined forces use the corresponding pure-slip model for the same validation split.

The tables report means of RMSE over specimen and pressure-band cases. Normalized RMSE divides each case’s RMSE by its own 95th-percentile absolute measured force, then averages the four family means equally. This aggregation differs from the earlier studies that scored a single case per specimen across all pressures.

## Can pressure be quantified without a PINN?

Yes. The four controls below fit the same Pacejka force equations with NLLS. The pressure-blind control fits one vector per specimen. The band controls fit a separate vector in each pressure band, starting from that specimen’s pooled vector. One applies a weak penalty on deviations and the other shrinks more strongly toward the pooled fit. The continuous control fits regularized linear pressure slopes on selected stiffness, friction, reduction, or offset coefficients. It uses the measured pressure in each row and can evaluate pressures between band centers.

| Model on held-out sweeps | Lateral | Longitudinal | Combined Fx | Combined Fy | Mean normalized RMSE |
|---|---:|---:|---:|---:|---:|
| NLLS across all pressures | 94.4 N | 185.3 N | 168.0 N | 144.7 N | 6.087% |
| Separate NLLS by pressure band | **64.8 N** | 152.8 N | 146.5 N | **126.4 N** | **5.037%** |
| Separate NLLS with stronger pooling | 78.1 N | **146.5 N** | 149.9 N | 133.4 N | 5.205% |
| Continuous linear-pressure NLLS | 81.0 N | 148.3 N | **145.8 N** | 130.4 N | 5.188% |

Separate fits reduced the aggregate error by **17% relative**. Lateral RMSE fell about **31%**. Their full-data fit-set errors were 57.2 N lateral, 130.0 N longitudinal, 127.1 N combined Fx, and 120.1 N combined Fy. The held-out values above are the relevant estimates for new sweeps on a measured specimen.

| Nominal band | Lateral, blind → separate | Longitudinal, blind → separate | Combined Fx, blind → separate | Combined Fy, blind → separate |
|---|---:|---:|---:|---:|
| 8 psi | 127.4 → 73.9 N | 238.2 → 185.0 N | 166.5 → 158.6 N | 143.6 → 130.5 N |
| 10 psi | 90.0 → 68.3 N | 128.0 → 112.4 N | 151.9 → 133.3 N | 125.4 → 123.8 N |
| 12 psi | 71.9 → 64.1 N | 167.2 → 185.4 N | 155.2 → 148.7 N | 137.0 → 126.1 N |
| 14 psi | 88.2 → 52.9 N | 207.8 → 128.2 N | 198.3 → 145.3 N | 172.7 → 125.2 N |

When an **entire pressure band** was unavailable for fitting, the continuous NLLS control lowered normalized RMSE from **6.478% to 5.643%**. Lateral improved from 104.1 to 94.4 N, longitudinal from 200.2 to 157.6 N, combined Fx from 174.8 to 153.6 N, and combined Fy from 150.6 to 142.9 N. The compact PINN’s prior benchmark on those same cases was 5.341%. A band lookup requires observations in the target band.

The continuous NLLS fits also quantify the size of the pressure response without a network. At an illustrative operating point of 900 N, zero camber, −4° slip angle for lateral and combined slip, and 0.08 slip ratio for longitudinal and combined slip, raising pressure from 55 to 96 kPa changed the median **force magnitude** by +19 N lateral, −380 N longitudinal, −234 N combined Fx, and −32 N combined Fy. The lateral changes ranged from −166 to +235 N across specimens. This is a model-based comparison at a common operating point. Other test conditions may covary with pressure. The results support fitting pressure explicitly and give limited evidence for a universal lateral correction across specimens.

[NLLS pressure-band figure](nlls_pressure_band_errors.png) · [Fit-set and held-out sweep results](nlls_accuracy.csv) · [Omitted-pressure results](nlls_holdout_pressure.csv) · [Operating-point response by specimen](pressure_response.csv)

## Geometry reruns with pressure subdivision

For each geometry fold, the per-band models see only that band and the permitted training geometries. They use the regularized band NLLS coefficients as teachers. The all-pressure alternatives share information across pressure bands. The tuned hierarchy retains the previously tested 1.25% whole-size and 14% rim-configuration settings.

| Model | Whole size omitted, mean normalized RMSE | Rim configuration omitted, mean normalized RMSE |
|---|---:|---:|
| Regularized pooled NLLS across pressures | 8.889% | 7.529% |
| Regularized pooled NLLS by band | 8.458% | 6.859% |
| Regularized pooled NLLS with continuous pressure slopes | **8.200%** | **6.737%** |
| Regularized RBF with NLLS distillation across pressures | 8.604% | 6.687% |
| Regularized RBF with NLLS distillation by band | 8.168% | 5.992% |
| Regularized force-only RBF by band | 8.146% | 5.882% |
| Joint hierarchy across pressures, 4.5% Huber | 8.300% | 6.483% |
| Joint hierarchy by band, squared loss | 7.961% | 5.620% |
| Joint hierarchy by band, 4.5% Huber | 7.964% | 5.663% |
| Joint hierarchy by band, previous tuned settings | 7.885% | **5.577%** |
| Compact pressure-aware hierarchy across bands | **7.809%** | 5.797% |

Bold NLLS entries identify the best pooled non-neural controls. The tuned per-band hierarchy was best for a **new rim on a measured size**. Relative to the matched pressure-blind hierarchy, its lateral RMSE fell from **114.6 to 98.0 N**, longitudinal from 181.2 to 139.7 N, combined Fx from 168.5 to 150.8 N, and combined Fy from 156.6 to 146.0 N.

For an **entirely new size**, the compact continuous-pressure hierarchy achieved **198.9 N lateral**, 157.7 N longitudinal, 158.3 N combined Fx, and 238.2 N combined Fy. The tuned per-band hierarchy was stronger longitudinally at 151.6 N, with higher lateral and combined errors. For a non-neural estimate of a new size, use the regularized pooled continuous-pressure NLLS fit as the benchmark. The 16-inch tires still lack straight-line and combined-slip measurements.

[Whole-size rerun CSV](holdout_size.csv) · [Rim-configuration rerun CSV](holdout_configuration.csv) · [Previous compact pressure study](../r20_pressure/REPORT.md)

## Reproduce

The [NLLS control archive](nlls_controls.npz) contains fit vectors and reference loads for each configuration, plus pressure slopes for the continuous fit. In that archive the slope is per 25 kPa relative to 82.7 kPa. The experiments can be reproduced from the repository root with the existing fitting dependencies, NLLS controls, and TTC data.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/analysis/r20_pressure_strata.py --data-dir ../tire_model_old/data
for protocol in holdout_size holdout_configuration holdout_pressure; do
    python code/analysis/r20_pressure_strata.py \
      --data-dir ../tire_model_old/data --protocol "$protocol"
done
python code/analysis/plot_r20_pressure_strata.py
```
