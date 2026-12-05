"""Train the PINN for longitudinal, G_x and G_y, and export what ships.

The two 16.0X7.5-10 specs have no straight-line data, so they have no
longitudinal, G_x or G_y fit. Requested: a PINN option for those, alongside
the pooled one, so combined loading can be computed for the tire the car runs.

Trains on the four tires that DO have each family, then evaluates the network
at the 16.0X7.5-10 geometry. Writes two things:

  outputs/pinn_predicted.json   the predicted parameter vectors, which is what
                                gets embedded in tire_predict
  outputs/pinn_weights.npz      the full network weights plus the input
                                standardisation and output affine, so an
                                arbitrary new geometry can be evaluated later

WHAT THE EVIDENCE SAYS, so the choice is informed rather than blind:
leave-one-tire-out held-out RMSE was null 194 N / linear 190 N / mlp 201 N on
longitudinal, and the 16.0X7.5-10 is outside the training range on both axes
(diameter 16.0 vs 18.0-20.5, section width 7.5 vs 6.0-7.0). A linear-in-
geometry fit at that point returns PDX1 = -0.928, a negative friction
coefficient. The MLP is better behaved than the linear model because tanh
saturates, but it is still extrapolating.

  python train_pinn_export.py
"""
import json
import os

import numpy as np
import torch

import dataset
import fit_pipeline as fp
import train as T

FAMILIES = ("longitudinal", "gx", "gy")
TARGETS = ("lat_160X75_R20_70", "lat_160X75_R20_80")
CFG = {"hidden": (32, 32), "lr": 1e-2, "steps": 1500, "seed": 0,
       "max_rows": 4000, "loss": "l2", "huber_delta": None}


def main():
    try:
        import progress
        progress.keep_hot()
    except Exception:
        pass

    out_pred, out_w = {}, {}
    for family in FAMILIES:
        recs = T.load_family(family)
        names, mean, spread = T.baseline_stats(family)
        n_params = T.FAMILY[family]["n_params"]

        G = np.stack([r["geom"] for r in recs])
        g_mu, g_sd = G.mean(0), np.maximum(G.std(0), 1e-9)
        G_std = torch.tensor(np.ascontiguousarray((G - g_mu) / g_sd),
                             dtype=T.DTYPE)

        model = T.ParamNet(G.shape[1], n_params, mean, spread,
                           hidden=CFG["hidden"], seed=CFG["seed"])
        opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
        rng = np.random.default_rng(CFG["seed"])
        idxs = {r["spec_id"]: T.subsample(np.arange(len(r["F_z"])),
                                          CFG["max_rows"], rng) for r in recs}

        print("\n%s: training on %d tires, %d params"
              % (family, len(recs), n_params), flush=True)
        for step in range(CFG["steps"]):
            opt.zero_grad()
            total = torch.zeros((), dtype=T.DTYPE)
            params_all = model(G_std)
            for j, rec in enumerate(recs):
                idx = idxs[rec["spec_id"]]
                if idx.size == 0:
                    continue
                pred = T.predict_force(family, params_all[j], rec, idx)
                targ = T.target_force(family, rec, idx)
                total = total + ((pred - targ) ** 2).mean()
            total.backward()
            opt.step()
            if (step + 1) % 300 == 0:
                print("   step %4d  loss %.6e" % (step + 1, float(total)),
                      flush=True)

        # Evaluate at the target geometries.
        for sid in TARGETS:
            geo = dataset.geometry_for_spec(fp.ALL_SPECS[sid])
            g = (dataset.feature_vector(geo) - g_mu) / g_sd
            with torch.no_grad():
                v = model(torch.tensor(g[None, :], dtype=T.DTYPE))[0].numpy()
            tag = sid.replace("lat_", "")
            out_pred.setdefault(family, {})[tag] = [float(x) for x in v]
            print("   %s -> %s[:3] = %s"
                  % (tag, family, np.round(v[:3], 5)), flush=True)

        # Full weights, for evaluating an arbitrary geometry later.
        sd = {k: t.detach().numpy() for k, t in model.state_dict().items()}
        for k, a in sd.items():
            out_w["%s/%s" % (family, k)] = a
        out_w["%s/g_mu" % family] = g_mu
        out_w["%s/g_sd" % family] = g_sd

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/pinn_predicted.json", "w") as fh:
        json.dump(out_pred, fh, indent=2)
    np.savez("outputs/pinn_weights.npz", **out_w)
    print("\nwrote outputs/pinn_predicted.json and outputs/pinn_weights.npz")
    print("features (in order): %s" % (dataset.FEATURES,))


if __name__ == "__main__":
    main()
