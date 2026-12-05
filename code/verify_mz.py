"""Transcribe a FORWARD MZ model and prove it against magic.py.

magic.py has no forward MZ -- only the residual form inside second_pass_MZ. So
tire_predict needs a transcription, and this is what makes it trustworthy.

The gate: second_pass_MZ's residual is (fitted low-level param - model of it).
So for the fitted Q-vector,

    model_of_param  ==  fitted_low_level_param - residual

must hold elementwise for all nine. If my forward code computes the same nine
quantities, the transcription is exact. Checked per tire, per segment.

  python verify_mz.py
"""
import sys

import numpy as np

import fit_pipeline as fp
import magic
import pandas as pd

TIRES = ("205X70_R20_70", "205X70_R20_80", "180X60_R20_60", "180X60_R20_70")
MZ_ORDER = ("D_t", "C_t", "B_t", "E_t", "D_r", "C_r", "B_r", "S_arm", "S_ht")
Q = (["QDZ%d" % i for i in range(1, 12)] + ["QCZ1"]
     + ["QBZ%d" % i for i in range(1, 12)]
     + ["QEZ%d" % i for i in range(1, 6)]
     + ["QHZ%d" % i for i in range(1, 5)]
     + ["QSZ%d" % i for i in range(1, 5)])
TOL = 1e-9


def mz_coefficients(F_z, alpha, gamma, s, q, lat, lng, gy, sign_Vc=1.0):
    """The nine MZ low-level coefficients, forward. Transcribed from
    second_pass_MZ:1969-1977."""
    (QDZ1, QDZ2, QDZ3, QDZ4, QDZ5, QDZ6, QDZ7, QDZ8, QDZ9, QDZ10, QDZ11,
     QCZ1, QBZ1, QBZ2, QBZ3, QBZ4, QBZ5, QBZ6, QBZ7, QBZ8, QBZ9, QBZ10,
     QBZ11, QEZ1, QEZ2, QEZ3, QEZ4, QEZ5, QHZ1, QHZ2, QHZ3, QHZ4,
     QSZ1, QSZ2, QSZ3, QSZ4) = q

    F_z0 = lat[-1]
    R_0 = lng[-2] * 0.5 * 0.0254
    df_z = (F_z - F_z0) / F_z0

    G_y, S_vgy = magic.GY(F_z, lat[-1], s, alpha, gamma, gy, lat)
    F_y, BCD_y, D_y, S_hy, S_vy, mu_y = magic.tm_lat(F_z, alpha, gamma, 1, lat)
    F_y = F_y * G_y + S_vgy
    _, BCD_x = magic.tm_long(F_z, s, 1, lng)

    S_ht = QHZ1 + QHZ2 * df_z + (QHZ3 + QHZ4 * df_z) * gamma
    alpha_t = (np.sqrt((alpha + S_ht) ** 2
                       + (BCD_x / (BCD_y + 1e-8)) ** 2 * s ** 2)
               * np.sign(alpha + S_ht))

    B_t = ((QBZ1 + QBZ2 * df_z + QBZ3 * df_z ** 2)
           * (1 + QBZ5 * np.abs(gamma) + QBZ6 * gamma ** 2)
           * BCD_y / (mu_y + 1e-8))
    D_t = ((F_z * (R_0 / F_z0) * (QDZ1 + QDZ2 * df_z) * np.sign(sign_Vc))
           * (1 + QDZ3 * np.abs(gamma) + QDZ4 * gamma ** 2))
    C_t = QCZ1 * np.ones_like(np.asarray(F_z, dtype=float))
    E_t = ((QEZ1 + QEZ2 * df_z + QEZ3 * df_z ** 2)
           * (1 + (QEZ4 + QEZ5 * gamma) * 2
              * np.arctan(B_t * QCZ1 * alpha_t) / np.pi))
    D_r = (F_z * R_0 * ((QDZ6 + QDZ7 * df_z)
                        + (QDZ8 + QDZ9 * df_z) * gamma
                        + (QDZ10 + QDZ11 * df_z) * gamma * np.abs(gamma))
           * np.cos(np.tan(alpha)) * np.sign(sign_Vc))
    C_r = np.ones_like(np.asarray(F_z, dtype=float))
    B_r = QBZ9 * BCD_y / mu_y + QBZ10 * BCD_y / D_y
    S_arm = R_0 * (QSZ1 + QSZ2 * (F_y / F_z0) + (QSZ3 + QSZ4 * df_z) * gamma)

    return dict(D_t=D_t, C_t=C_t, B_t=B_t, E_t=E_t, D_r=D_r, C_r=C_r,
                B_r=B_r, S_arm=S_arm, S_ht=S_ht,
                _F_y=F_y, _BCD_y=BCD_y, _BCD_x=BCD_x, _S_hy=S_hy, _S_vy=S_vy)


def aligning_moment(F_z, alpha, gamma, s, q, lat, lng, gx, gy,
                    neglect_fx=False):
    """M_z, forward. Composition transcribed from first_pass_MX:1884-1893."""
    c = mz_coefficients(F_z, alpha, gamma, s, q, lat, lng, gy)
    F_y, BCD_y, BCD_x = c["_F_y"], c["_BCD_y"], c["_BCD_x"]

    S_hf = c["_S_hy"] + c["_S_vy"] / (BCD_y + 1e-8)
    alpha_t = (np.sqrt((alpha + c["S_ht"]) ** 2
                       + (BCD_x / (BCD_y + 1e-8)) ** 2 * s ** 2)
               * np.sign(alpha + c["S_ht"]))
    alpha_r = (np.sqrt((alpha + S_hf) ** 2
                       + (BCD_x / (BCD_y + 1e-8)) ** 2 * s ** 2)
               * np.sign(alpha + S_hf))

    Bt_at = c["B_t"] * alpha_t
    t = (c["D_t"] * np.cos(c["C_t"] * np.arctan(
        Bt_at - c["E_t"] * (Bt_at - np.arctan(Bt_at))))
        * np.cos(np.tan(alpha)))
    M_zr = c["D_r"] * np.cos(c["C_r"] * np.arctan(c["B_r"] * alpha_r))

    if neglect_fx:
        F_x = 0.0
    else:
        Y, _ = magic.tm_long(F_z, s, 1, lng)
        F_x = Y * magic.GX(F_z, lng[-1], s, alpha, gamma, gx)

    return -1.0 * t * F_y + c["S_arm"] * F_x + M_zr


def main():
    mz = pd.read_parquet("outputs/mz_first_pass.parquet")
    second = pd.read_parquet("outputs/mz_second_pass.parquet")
    fail = 0
    print("%-16s %10s %12s" % ("tire", "segments", "max|delta|"))
    print("-" * 42)
    for tire in TIRES:
        lat = np.load("outputs/specs/lat_%s.npy" % tire)
        lng = np.load("outputs/specs/long_%s.npy" % tire)
        gx = np.load("outputs/specs/GX_%s.npy" % tire)
        gy = np.load("outputs/specs/GY_%s.npy" % tire)
        cases = fp.build_cases_lateral(fp.ALL_SPECS["lat_%s" % tire])
        g = mz[mz.tire == tire].sort_values("segment")
        BCDE = np.vstack([g[p].to_numpy(float) for p in MZ_ORDER])
        row = second[second.tire == tire].iloc[0]
        q = np.array([row[n] for n in Q], dtype=float)

        resid = np.asarray(magic.second_pass_MZ(cases, lat[-1], 1, BCDE, q,
                                                lat, lng, gx, gy))
        # residual is 9 blocks per segment, stacked; rebuild the model side
        worst = 0.0
        off = 0
        for i, c in enumerate(cases):
            F_z = -np.asarray(c["FZ"]).ravel()
            s = np.asarray(c["SL"]).ravel()
            gam = np.sin(np.asarray(c["IA"]) * np.pi / 180).mean()
            al = np.tan(np.asarray(c["SA"]).ravel() * np.pi / 180)
            V = np.asarray(c["V"]).ravel() * 0.277778
            mine = mz_coefficients(F_z, al, gam, s, q, lat, lng, gy,
                                   sign_Vc=np.sign(V))
            n = len(F_z)
            # Block sizes are NOT uniform: C_t and C_r reduce to scalars
            # (C_t[0] - QCZ1, C_r[0] - 1), everything else is per-sample.
            for j, name in enumerate(MZ_ORDER):
                bn = 1 if name in ("C_t", "C_r") else n
                block = resid[off:off + bn]
                off += bn
                expect = BCDE[j, i] - block          # model side per magic
                got = np.asarray(mine[name], dtype=float).ravel()
                if got.size != expect.size:
                    got = np.broadcast_to(got, expect.shape) if got.size == 1 \
                        else got[:expect.size]
                worst = max(worst, float(np.abs(got - expect).max()))
        print("%-16s %10d %12.3e%s"
              % (tire, len(cases), worst, "" if worst < TOL else "  <-- FAIL"))
        if worst >= TOL:
            fail += 1

    print()
    if fail:
        print("FAILED on %d tire(s)" % fail)
        return 1
    print("Forward MZ transcription matches magic.py's model side exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
