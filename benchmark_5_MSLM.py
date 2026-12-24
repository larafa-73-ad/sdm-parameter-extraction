print("DÉMARRAGE...", flush=True)
import os, glob, time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import mannwhitneyu

# ===== CHEMINS : laissez "" pour une recherche automatique =====
ANONDB   = ""    # ex. r"C:\Users\ThinkPad\Downloads\AnonDB.csv"
IV_DIR   = ""    # ex. r"C:\Users\ThinkPad\Downloads\IV"
RUNS_CSV = ""    # ex. r"C:\Users\ThinkPad\Downloads\sdm_results_logRsh\runs.csv"

MOD_IDS = "3903,4482,3602,4173"
RUNS, MAXEVAL = 30, 5000
R_SH_MIN, R_SH_MAX = 10.0, 1e6
OUTDIR = "sdm_results_logRsh"

def chercher(nom, dossier=False):
    home = os.path.expanduser("~")
    for base in [os.getcwd(), os.path.join(home, "Downloads"), os.path.join(home, "Desktop"), os.path.join(home, "Documents")]:
        for motif in (os.path.join(base, nom), os.path.join(base, "*", nom), os.path.join(base, "*", "*", nom)):
            for p in glob.glob(motif):
                if os.path.isdir(p) == dossier:
                    return p
    return ""

ANONDB   = ANONDB or chercher("AnonDB.csv")
IV_DIR   = IV_DIR or chercher("IV", dossier=True)
RUNS_CSV = RUNS_CSV or chercher("runs.csv")
print("Dossier courant :", os.getcwd())
print("AnonDB.csv      :", ANONDB or "INTROUVABLE")
print("Dossier IV      :", IV_DIR or "INTROUVABLE")
print("runs.csv        :", RUNS_CSV or "introuvable (MS-LM seul)", flush=True)
if not (os.path.isfile(ANONDB) and os.path.isdir(IV_DIR)):
    raise FileNotFoundError("Écrivez les chemins complets de AnonDB.csv et du dossier IV en haut de la cellule.")

KB, QE = 1.380649e-23, 1.602176634e-19
LB0 = np.array([0.0, -12.0, 0.01, np.log10(R_SH_MIN), 1.0])
UB0 = np.array([10.0, -3.0, 5.0, np.log10(R_SH_MAX), 2.5])
NS_STANDARD = [36, 48, 54, 60, 72, 96, 120]
os.makedirs(OUTDIR, exist_ok=True)

def model_current(P, V, Vt):
    Iph, I0, Rs, Rsh, n = (P[:, k:k+1] for k in range(5))
    nVt = n * Vt
    den = nVt * (Rs + Rsh)
    t = np.log(Rs * I0 * Rsh / den) + Rsh * (Rs * (Iph + I0) + V[None, :]) / den
    y = np.where(t >= 1.0, np.log(np.maximum(t, 1e-300)), np.maximum(t, 0.0))
    for _ in range(12):
        ey = np.exp(y)
        y = y - (y + ey - t) / (1.0 + ey)
    return (Rsh * (Iph + I0) - V[None, :]) / (Rs + Rsh) - (nVt / Rs) * np.exp(y)

class Objective:
    def __init__(self, V, I, Vt, lb, ub):
        self.V, self.I, self.Vt, self.lb, self.ub = V, I, Vt, lb, ub
        self.ev, self.best, self.bx, self.hist = 0, np.inf, None, []

    def decode(self, X):
        P = self.lb + X * (self.ub - self.lb)
        P[:, 1] = 10.0 ** P[:, 1]      # I0   : log10 -> A
        P[:, 3] = 10.0 ** P[:, 3]      # Rsh  : log10 -> ohm
        return P

    def __call__(self, X):
        X = np.atleast_2d(X)
        P = self.decode(X.copy())
        r = model_current(P, self.V, self.Vt) - self.I[None, :]
        f = np.sqrt(np.mean(r * r, axis=1))
        # Pénalité de borne (2 % de chaque plage normalisée) pour éviter les divergences.
        # Rsh étant en log10, la zone pénalisée ne couvre plus les valeurs usuelles (~100-1000 ohm).
        pen = 10.0 * (np.sum(np.clip(0.02 - X, 0, None)**2, axis=1) +
                      np.sum(np.clip(X - 0.98, 0, None)**2, axis=1))
        f = np.where(np.isfinite(f), f + pen, 1e6)
        self.ev += len(f)
        i = int(np.argmin(f))
        if f[i] < self.best:
            self.best, self.bx = float(f[i]), X[i].copy()
        self.hist.append((self.ev, self.best))
        return f

def ns_from_voc(voc):
    return min(NS_STANDARD, key=lambda ns: abs(voc/ns - 0.63))

def load_trace(ivpath, ivdir):
    name = os.path.basename(str(ivpath))
    c = glob.glob(os.path.join(ivdir, "**", name), recursive=True)
    if not c: raise FileNotFoundError(f"I-V file not found: {name} under {ivdir}")
    T = pd.read_csv(c[0]); cols = {c_.lower(): c_ for c_ in T.columns}
    cv = next(v for k, v in cols.items() if "volt" in k or k == "v")
    ci = next(v for k, v in cols.items() if "curr" in k or k == "i")
    V, I = T[cv].to_numpy(float), T[ci].to_numpy(float)
    m = (I > 0) & np.isfinite(V) & np.isfinite(I); V, I = V[m], I[m]
    o = np.argsort(V, kind="stable"); return V[o], I[o]

def select_modules(meta, ivdir, n_modules, mod_ids):
    out = []
    if mod_ids:
        for mid in mod_ids:
            out.append(meta[meta["Mod_ID"].astype(str) == str(mid)].iloc[0])
        return out
    seen, quota = set(), {"mono-si module": (n_modules + 1)//2, "multi-si module": n_modules//2}
    got = {k: 0 for k in quota}
    for _, r in meta.iterrows():
        t = str(r["Cell_Wafer_Type"]).lower(); key = (r["Make"], r["Model"], t)
        if t not in quota or got[t] >= quota[t] or key in seen: continue
        if not (np.isfinite(r["Isc_(A)"]) and np.isfinite(r["Voc_(V)"])): continue
        try: load_trace(r["IVPath"], ivdir)
        except Exception: continue
        seen.add(key); got[t] += 1; out.append(r)
    return out

def make_module(row, ivdir):
    V, I = load_trace(row["IVPath"], ivdir)
    voc_np = row.get("Nameplate_Voc_(V)", np.nan)
    voc_np = voc_np if np.isfinite(voc_np) else row["Voc_(V)"]
    return dict(id=str(row["Mod_ID"]), type=str(row["Cell_Wafer_Type"]),
                make=row["Make"], model=row["Model"],
                T=float(row["Measured_Temperature_(C)"]),
                Ns=ns_from_voc(float(voc_np)), V=V, I=I,
                meas=dict(Isc=float(row["Isc_(A)"]), Voc=float(row["Voc_(V)"]),
                          Imp=float(row["Imp_(A)"]), Vmp=float(row["Vmp_(V)"]),
                          Pmp=float(row["Pmp_(W)"])),
                nameplate=dict(Isc=float(row["Nameplate_Isc_(A)"]),
                               Voc=float(row["Nameplate_Voc_(V)"])))

def bounds_for(mod, rsh_max):
    lb, ub = LB0.copy(), UB0.copy()
    ub[0] = max(10.0, 1.2*mod["I"].max()); ub[3] = np.log10(rsh_max)
    return lb, ub

class _Stop(Exception):
    pass

def mslm(obj, rng, maxeval, D=5):
    """Retourne le nombre de départs."""
    def fun(x):
        if obj.ev >= maxeval:
            raise _Stop
        r = model_current(obj.decode(x[None, :].copy()), obj.V, obj.Vt)[0] - obj.I
        r = np.where(np.isfinite(r), r, 1e3)
        lo, hi = np.clip(0.02 - x, 0, None), np.clip(x - 0.98, 0, None)
        f = float(np.sqrt(np.mean(r*r)) + 10.0*np.sum(lo**2 + hi**2))
        obj.ev += 1
        if f < obj.best:
            obj.best, obj.bx = f, x.copy()
        # résidus + termes de pénalité (pondération approchée pour RMSE ~ 0,025 A)
        return np.concatenate([r/np.sqrt(r.size), np.sqrt(0.5)*lo, np.sqrt(0.5)*hi])

    starts = 0
    while obj.ev < maxeval:
        starts += 1
        try:
            least_squares(fun, rng.random(D), bounds=(0, 1), method="trf")
        except _Stop:
            break
    return starts

print("Lecture des courbes...", flush=True)

meta = pd.read_csv(ANONDB)
mods = [make_module(r, IV_DIR) for r in select_modules(meta, IV_DIR, 4, MOD_IDS.split(","))]
for m in mods:
    print(m["id"], m["type"], "Ns =", m["Ns"], "N =", len(m["V"]), "T =", m["T"])

print("Calcul MS-LM en cours...", flush=True)

rows = []
for m in mods:
    lb, ub = bounds_for(m, R_SH_MAX)
    Vt = m["Ns"]*KB*(m["T"] + 273.15)/QE
    for seed in range(1, RUNS + 1):
        obj = Objective(m["V"], m["I"], Vt, lb, ub)
        t0 = time.time()
        starts = mslm(obj, np.random.default_rng(seed), MAXEVAL)
        th = obj.decode(obj.bx[None, :].copy())[0]
        print(f"  module {m['id']}  run {seed:2d}/{RUNS}  RMSE = {obj.best:.6f} A", flush=True)
        rows.append(dict(mod=m["id"], algo="MSLM", seed=seed, rmse=obj.best, evals=obj.ev,
                         time=time.time() - t0, starts=starts,
                         Iph=th[0], I0=th[1], Rs=th[2], Rsh=th[3], n=th[4]))
    print("module", m["id"], "terminé")
df_lm = pd.DataFrame(rows)
df_lm.to_csv(os.path.join(OUTDIR, "runs_mslm.csv"), index=False)

all_runs = df_lm.copy()
if os.path.exists(RUNS_CSV):
    old = pd.read_csv(RUNS_CSV)
    old["mod"] = old["mod"].astype(str)
    all_runs = pd.concat([old, df_lm], ignore_index=True)
else:
    print("runs.csv introuvable : résultats MS-LM seuls")

best = all_runs.groupby("mod").rmse.min()
all_runs["rho"] = all_runs.rmse / all_runs["mod"].map(best)
summary = all_runs.groupby(["mod", "algo"]).agg(
    min=("rmse", "min"), median=("rmse", "median"), max=("rmse", "max"),
    success_pct=("rho", lambda x: 100*(x <= 1.01).mean()),
    poor_runs=("rho", lambda x: int((x > 2).sum())))
summary.to_csv(os.path.join(OUTDIR, "summary_with_mslm.csv"))

for mid, g in all_runs.groupby("mod"):
    if (g.algo == "CMAES").any():
        p = mannwhitneyu(g[g.algo == "CMAES"].rmse, g[g.algo == "MSLM"].rmse).pvalue
        print(f"module {mid} : CMA-ES vs MS-LM, p = {p:.2e}")
print("\n===== RÉSULTATS (RMSE en A) =====")
print(summary.to_string())
print("\nTERMINÉ. Fichiers créés dans :", os.path.abspath(OUTDIR))
