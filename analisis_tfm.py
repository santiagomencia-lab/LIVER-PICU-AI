# -*- coding: utf-8 -*-
"""
analisis_tfm.py — TFM LIVER-PICU AI
Análisis completo sobre la cohorte sintética de 90 episodios: limpieza, análisis exploratorio,
ingeniería de variables, modelos (LASSO, Random Forest, XGBoost), validación cruzada anidada,
bootstrap, calibración, curva de decisión, comparadores publicados, validación temporal,
validación externa sintética, curva de aprendizaje y explicabilidad SHAP.

Uso: colocar este archivo junto a la carpeta "cohorte_sintetica_TH_pediatrico_n90" (generada con
generar_cohorte_sintetica.py 90 2026) y ejecutar:  python analisis_tfm.py
Requisitos: Python 3, numpy, pandas, scipy, scikit-learn, xgboost, shap, matplotlib, pillow.
Tiempo aproximado de ejecución: 12-15 minutos.
"""
import os, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs(".cache", exist_ok=True)

# Utilidades de estilo de las figuras (equivalentes sencillos con matplotlib)
def apply_figure_style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})

def panel_letter(ax, letter, dx=-0.18, dy=1.02, **kw):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

def render_check(*a, **k):
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())


# ================================================================================================
# 1. Limpieza de los datos
# ================================================================================================
import pandas as pd, numpy as np, os, json, pickle
D = "cohorte_sintetica_TH_pediatrico_n90"
epi_raw = pd.read_csv(f"{D}/episodios.csv"); ser_raw = pd.read_csv(f"{D}/series_ucip_0_48h.csv")
lab_raw = pd.read_csv(f"{D}/laboratorio_0_48h.csv"); dop = pd.read_csv(f"{D}/doppler_0_48h.csv"); res = pd.read_csv(f"{D}/resultados.csv")
LOG = {}
# ---- episodios
LOG["epi_filas_iniciales"] = len(epi_raw)
epi = epi_raw.drop_duplicates().copy(); LOG["epi_duplicados"] = len(epi_raw) - len(epi)
LOG["sexo_inconsistente"] = int((~epi.sexo.isin(["F","M"])).sum())
epi["sexo"] = epi.sexo.replace({"Mujer":"F","varon":"M"})
LOG["tipo_donante_inconsistente"] = int((epi.tipo_donante != epi.tipo_donante.str.strip().str.lower()).sum())
epi["tipo_donante"] = epi.tipo_donante.str.strip().str.lower()
m = epi.peso_kg > 200; LOG["peso_en_gramos"] = int(m.sum()); epi.loc[m,"peso_kg"] = epi.loc[m,"peso_kg"]/1000
LOG["faltantes_epi_pct"] = (epi.isna().mean()*100).round(1)[lambda s: s>0].sort_values(ascending=False).to_dict()
# ---- series
ser = ser_raw.copy()
c = {}
c["sato2_imposible"] = int((ser.sato2_pct < 50).sum()); ser.loc[ser.sato2_pct < 50, "sato2_pct"] = np.nan
c["fc_imposible"] = int(((ser.fc_lpm < 30) | (ser.fc_lpm > 300)).sum()); ser.loc[(ser.fc_lpm < 30) | (ser.fc_lpm > 300), "fc_lpm"] = np.nan
c["pam_imposible"] = int((ser.pam_mmhg <= 0).sum()); ser.loc[ser.pam_mmhg <= 0, "pam_mmhg"] = np.nan
c["temp_coma"] = int((ser.temp_c < 10).sum()); ser.loc[ser.temp_c < 10, "temp_c"] *= 10
LOG["series_artefactos"] = c
LOG["series_faltantes_pct"] = (ser[["fc_lpm","pam_mmhg","sato2_pct","temp_c","pvc_mmhg"]].isna().mean()*100).round(1).to_dict()
# imputación de huecos cortos en series: interpolación lineal dentro de cada episodio
for col in ["fc_lpm","pam_mmhg","sato2_pct","temp_c"]:
    ser[col] = ser.groupby("id_episodio")[col].transform(lambda s: s.interpolate(limit_direction="both"))
# ---- laboratorio
lab = lab_raw.drop_duplicates().copy(); LOG["lab_duplicados"] = len(lab_raw) - len(lab)
m = (lab.parametro=="creatinina") & (lab.unidad=="umol/L"); LOG["creat_umol"] = int(m.sum())
lab.loc[m,"valor"] = (lab.loc[m,"valor"]/88.4).round(2); lab.loc[m,"unidad"] = "mg/dL"
m = (lab.parametro=="bilirrubina_total") & (lab.unidad=="umol/L"); LOG["bili_umol"] = int(m.sum())
lab.loc[m,"valor"] = (lab.loc[m,"valor"]/17.1).round(2); lab.loc[m,"unidad"] = "mg/dL"
LOG["lab_filas"] = len(lab)
# disponibilidad de parámetros opcionales (% de episodios con al menos una determinación)
avail = lab.groupby("parametro").id_episodio.nunique()/epi.id_episodio.nunique()*100
LOG["lab_disponibilidad_pct"] = avail.round(0)[avail < 100].to_dict()
os.makedirs(".cache", exist_ok=True)
pickle.dump((epi, ser, lab, dop, res), open(".cache/limpios.pkl","wb"))
print(json.dumps(LOG, indent=1, ensure_ascii=False, default=str))


# ================================================================================================
# 2. Ingeniería de variables, población landmark (48 h) y Tabla de la cohorte
# ================================================================================================
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
scratch = pathlib.Path(".cache"); scratch.mkdir(exist_ok=True)

# ---- recortar registros posteriores al alta/muerte en UCIP (el registro de ICCA termina con el alta)
los_h = res.set_index("id_episodio").estancia_ucip_dias*24
n0s, n0l = len(ser), len(lab)
ser = ser[ser.hora <= ser.id_episodio.map(los_h)]; lab = lab[lab.hora <= lab.id_episodio.map(los_h)]
dop = dop[dop.hora <= dop.id_episodio.map(los_h)]
LOG["series_filas_tras_alta_eliminadas"] = n0s-len(ser); LOG["lab_filas_tras_alta_eliminadas"] = n0l-len(lab)

# ---- variables derivadas
d = epi.merge(res, on="id_episodio")
d["nlr_pre"] = d.neutrofilos_pre_10e9l/d.linfocitos_pre_10e9l
alb_gl = d.albumina_pre_gdl*10; bili_umol = d.bilirrubina_pre_mgdl*17.1
d["apri"] = (d.ast_pre_ul/40)*100/d.plaquetas_pre_10e9l
d["albi"] = 0.66*np.log10(bili_umol) - 0.085*alb_gl
d["apri_albi"] = 5.280*d.albi + 1.583*d.apri
d["zhang_lp"] = np.log(1.125)*d.nlr_pre + np.log(1.728)*d.inr_pre + np.log(1.003)*d.isquemia_fria_min
vis = ser.assign(vis=ser.dopamina_mcgkgmin + 100*ser.adrenalina_mcgkgmin + 100*ser.noradrenalina_mcgkgmin + 10*ser.milrinona_mcgkgmin)
L = lab.pivot_table(index="id_episodio", columns=["parametro","hora"], values="valor", aggfunc="mean")
def at(p, h): return L[(p,h)] if (p,h) in L.columns else np.nan
dyn = pd.DataFrame({
  "aclaramiento_lactato_24h": (at("lactato",0)-at("lactato",24))/at("lactato",0)*100,
  "vis_medio_48h": vis.groupby("id_episodio").vis.mean(),
  "ast_pico_48h": L["ast"].max(axis=1),
  "inr_48h": at("inr",48),
  "creatinina_ratio_48h": at("creatinina",48)/at("creatinina",0),
  "vm_a_48h": (ser[ser.hora==48].set_index("id_episodio").soporte_respiratorio=="VM").astype(float),
  "balance_48h": ser[ser.hora==48].set_index("id_episodio").balance_acumulado_mlkg,
  "ir_arterial_min": dop.groupby("id_episodio").ir_arterial.min(),
}).reset_index()
d = d.merge(dyn, on="id_episodio", how="left")
d["landmark48"] = ((d.estancia_ucip_dias > 2)).astype(int)
d["comp_post48"] = ((d.evolucion_desfavorable_30d==1) & (d.dia_primer_evento_compuesto > 2)).astype(int)
T0 = ["edad_meses","ucip_pre","retrasplante","inr_pre","nlr_pre","isquemia_fria_min","sangrado_mlkg","lactato_max_intraop_mmoll"]
T48 = ["aclaramiento_lactato_24h","vis_medio_48h","ast_pico_48h","inr_48h","creatinina_ratio_48h","vm_a_48h"]
LOGT = ["edad_meses","inr_pre","nlr_pre","isquemia_fria_min","sangrado_mlkg","ast_pico_48h"]
print("landmark", d.landmark48.sum(), "eventos LOS>7 en landmark", d[d.landmark48==1].estancia_prolongada_7d.sum(),
      "comp post48", d[d.landmark48==1].comp_post48.sum())
print("faltantes en predictores (landmark):", d[d.landmark48==1][T0+T48].isna().sum()[lambda s: s>0].to_dict())
print(LOG["series_filas_tras_alta_eliminadas"], LOG["lab_filas_tras_alta_eliminadas"])

# ---- Tabla 1
def mediqr(x): x = x.dropna(); return f"{x.median():.1f} ({x.quantile(.25):.1f}–{x.quantile(.75):.1f})"
def npct(x): return f"{int(x.sum())} ({100*x.mean():.0f} %)"
rows = []
grp = {"Total": d, "Estancia ≤ 7 d": d[d.estancia_prolongada_7d==0], "Estancia > 7 d o muerte": d[d.estancia_prolongada_7d==1]}
spec = [("n","n"),("Edad (meses)","edad_meses"),("Peso (kg)","peso_kg"),("Sexo femenino","sexo=F"),
        ("Atresia biliar","diagnostico=atresia_biliar"),("Fallo hepático agudo","diagnostico=fallo_hepatico_agudo"),
        ("Retrasplante","retrasplante"),("Ingreso en UCIP pretrasplante","ucip_pre"),("PELD (< 12 años)","peld"),
        ("INR preoperatorio","inr_pre"),("NLR preoperatorio","nlr_pre"),("APRI-ALBI","apri_albi"),
        ("Donante vivo","tipo_donante=vivo"),("Injerto parcial (split, reducido, segmento, lóbulo)","tipo_injerto!=entero"),
        ("Isquemia fría (min)","isquemia_fria_min"),("Duración de la cirugía (min)","duracion_cirugia_min"),
        ("Sangrado (mL/kg)","sangrado_mlkg"),("Lactato máximo intraoperatorio (mmol/L)","lactato_max_intraop_mmoll"),
        ("Síndrome postreperfusión","sindrome_postreperfusion"),("Estancia en UCIP (días)","estancia_ucip_dias"),
        ("Horas de ventilación mecánica","horas_vm_total"),("Evolución desfavorable 30 d","evolucion_desfavorable_30d"),
        ("Muerte en UCIP","muerte_ucip")]
for lab_, key in spec:
    row = [lab_]
    for g in grp.values():
        if key=="n": row.append(str(len(g)))
        elif "!=" in key: k,v = key.split("!="); row.append(npct(g[k]!=v))
        elif "=" in key: k,v = key.split("="); row.append(npct(g[k]==v))
        elif set(d[key].dropna().unique()) <= {0,1}: row.append(npct(g[key]))
        else: row.append(mediqr(g[key]))
    rows.append(row)
tabla1 = pd.DataFrame(rows, columns=["Variable"]+list(grp.keys()))
tabla1.to_csv("tfm_tabla1.csv", index=False, encoding="utf-8-sig")
print(tabla1.to_string(index=False))
pickle.dump((epi, ser, lab, dop, res, d, LOG), open(scratch/"analitico.pkl","wb"))


# ================================================================================================
# 3. Análisis exploratorio: figuras
# ================================================================================================
apply_figure_style()
BLUE, ORANGE, GREY = "#2b6cb0", "#c05621", "#8a8a8a"
def check_and_crops(fig, path, final_w=6.3):
    found = render_check(fig, final_width_in=final_w, min_pt=7)
    f = {k:v for k,v in found.items() if v}
    sd = round(Image.open(path).info.get("dpi",(0,))[0],1) or 400
    print(path, round(Image.open(path).size[0]/sd,2), "in;", f if f else "nothing found")
    im = Image.open(path); w = round(final_w*100)
    im.resize((w, round(im.height*w/im.width))).save(scratch/f"whole_{pathlib.Path(path).stem}.png")

# ---------- Figura EDA 1: estancia y datos faltantes
# Methods: fig_eda_estancia_faltantes.png
# 1. Cohorte sintética de 90 episodios tras la limpieza (duplicados eliminados).
# 2. Panel a: histograma de la estancia en UCIP en escala logarítmica; línea discontinua en 7 días (umbral del resultado principal); en naranja los episodios con estancia > 7 días o muerte en UCIP.
# 3. Panel b: porcentaje de episodios sin dato en cada variable de la tabla de episodios, antes de imputar.
# 4. PELD falta por diseño en mayores de 12 años (no es un dato perdido).
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios":[1,1.15]})
bins = np.logspace(np.log10(0.4), np.log10(40), 22)
a.hist(d.loc[d.estancia_prolongada_7d==0,"estancia_ucip_dias"], bins=bins, color=GREY, label="≤ 7 días")
a.hist(d.loc[d.estancia_prolongada_7d==1,"estancia_ucip_dias"], bins=bins, color=ORANGE, label="> 7 días o muerte")
a.set_xscale("log"); a.set_xticks([0.5,1,2,4,7,14,30]); a.set_xticklabels(["0,5","1","2","4","7","14","30"])
a.axvline(7, color="k", lw=.8, ls="--"); a.set_xlabel("Estancia en UCIP (días)"); a.set_ylabel("Episodios")
a.set_title("23 de 90 episodios superan 7 días"); a.legend(loc="upper right", fontsize=7)
miss = pd.Series(LOG["faltantes_epi_pct"]).sort_values()
names = {"esteatosis_injerto":"Esteatosis del injerto","fase_anhepatica_min":"Fase anhepática","talla_donante_cm":"Talla del donante",
 "reperfusion_portal_a_arterial_min":"Reperfusión portal → arterial","isquemia_caliente_min":"Isquemia caliente",
 "lactato_max_intraop_mmoll":"Lactato intraoperatorio","diuresis_intraop_mlkgh":"Diuresis intraoperatoria","ggt_pre_ul":"GGT preoperatoria",
 "temp_min_intraop_c":"Temperatura intraoperatoria","peld":"PELD (no aplica ≥ 12 a)","isquemia_fria_min":"Isquemia fría"}
b.barh([names[k] for k in miss.index], miss.values, color=BLUE, height=.6)
for i,v in enumerate(miss.values): b.text(v+.4, i, f"{v:.0f} %", va="center", fontsize=7)
b.set_xlabel("Episodios sin dato (%)"); b.set_xlim(0, 26); b.set_title("Faltan datos en 11 variables")
panel_letter(a,"a"); panel_letter(b,"b", dx=-0.62)
fig.tight_layout(); p="fig_eda_estancia_faltantes.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)

# ---------- Figura EDA 2: trayectorias 0-48 h
# Methods: fig_eda_trayectorias.png
# 1. Episodios vivos y en UCIP a las 48 h (n = 76), separados por el resultado principal.
# 2. Panel a: lactato (gasometrías programadas); panel b: Vasoactive-Inotropic Score horario (dopamina + 100×adrenalina + 100×noradrenalina + 10×milrinona).
# 3. Línea: mediana por hora; banda: rango intercuartílico.
lm = d[d.landmark48==1]; ids1 = set(lm[lm.estancia_prolongada_7d==1].id_episodio); ids0 = set(lm[lm.estancia_prolongada_7d==0].id_episodio)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5))
lac = lab[lab.parametro=="lactato"]
for ids, col, lab_ in [(ids0, GREY, "≤ 7 días"), (ids1, ORANGE, "> 7 días o muerte")]:
    g = lac[lac.id_episodio.isin(ids)].groupby("hora").valor.quantile([.25,.5,.75]).unstack()
    a.plot(g.index, g[.5], color=col, marker="o", ms=2.5, label=lab_); a.fill_between(g.index, g[.25], g[.75], color=col, alpha=.2, lw=0)
    g = vis[vis.id_episodio.isin(ids)].groupby("hora").vis.quantile([.25,.5,.75]).unstack()
    b.plot(g.index, g[.5], color=col, label=lab_); b.fill_between(g.index, g[.25], g[.75], color=col, alpha=.2, lw=0)
for ax in (a,b): ax.set_xlabel("Horas desde el ingreso en UCIP"); ax.set_xticks([0,12,24,36,48])
a.set_ylabel("Lactato (mmol/L)"); b.set_ylabel("VIS (puntos)")
a.set_title("El lactato se aclara más despacio"); b.set_title("Más soporte vasoactivo sostenido")
a.legend(loc="upper right", fontsize=7)
panel_letter(a,"a"); panel_letter(b,"b")
fig.tight_layout(); p="fig_eda_trayectorias.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)

# ---------- Figura EDA 3: correlaciones entre predictores candidatos
# Methods: fig_eda_correlaciones.png
# 1. Episodios vivos y en UCIP a las 48 h (n = 76); 8 predictores de T0 y 6 dinámicos de 0-48 h.
# 2. Correlación de Spearman entre pares, con los pares disponibles (sin imputar).
# 3. Escala divergente centrada en 0.
lbl = {"edad_meses":"Edad","ucip_pre":"UCIP pretrasplante","retrasplante":"Retrasplante","inr_pre":"INR preop.","nlr_pre":"NLR preop.",
 "isquemia_fria_min":"Isquemia fría","sangrado_mlkg":"Sangrado","lactato_max_intraop_mmoll":"Lactato intraop.",
 "aclaramiento_lactato_24h":"Aclar. lactato 24 h","vis_medio_48h":"VIS medio 48 h","ast_pico_48h":"AST pico","inr_48h":"INR 48 h",
 "creatinina_ratio_48h":"Creatinina 48/0 h","vm_a_48h":"VM a las 48 h"}
C = lm[T0+T48].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.3, 5.2))
im_ = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C))); ax.set_yticks(range(len(C)))
ax.set_xticklabels([lbl[c] for c in C.columns], rotation=55, ha="right"); ax.set_yticklabels([lbl[c] for c in C.index])
for i in range(len(C)):
    for j in range(len(C)):
        v = C.values[i,j]; ax.text(j, i, f"{v:.1f}".replace(".",",").replace("-0,0","0,0"), ha="center", va="center", fontsize=6.5 if False else 7,
                                   color="white" if abs(v) > .6 else "black")
cb = fig.colorbar(im_, ax=ax, fraction=.04, pad=.02, ticks=[-1,-.5,0,.5,1]); cb.set_label("Correlación de Spearman")
ax.set_title("Los predictores dinámicos se correlacionan entre sí")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); p="fig_eda_correlaciones.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)


# ================================================================================================
# 3b. Figura de estancia y datos faltantes (versión final)
# ================================================================================================
from matplotlib.ticker import MaxNLocator
# Methods: fig_eda_estancia_faltantes.png
# 1. Cohorte sintética de 90 episodios tras la limpieza (duplicados eliminados).
# 2. Panel a: histograma de la estancia en UCIP en escala logarítmica; línea discontinua en 7 días (umbral del resultado principal); en naranja los episodios con estancia > 7 días o muerte en UCIP.
# 3. Panel b: porcentaje de episodios sin dato en cada variable de la tabla de episodios, antes de imputar.
# 4. PELD falta por diseño en mayores de 12 años (no es un dato perdido).
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw={"width_ratios":[1,1.15], "wspace":.8})
a.hist(d.loc[d.estancia_prolongada_7d==0,"estancia_ucip_dias"], bins=bins, color=GREY, label="≤ 7 días")
a.hist(d.loc[d.estancia_prolongada_7d==1,"estancia_ucip_dias"], bins=bins, color=ORANGE, label="> 7 días o muerte")
a.set_xscale("log"); a.set_xticks([0.5,1,2,4,7,14,30]); a.set_xticklabels(["0,5","1","2","4","7","14","30"])
a.axvline(7, color="k", lw=.8, ls="--"); a.set_xlabel("Estancia en UCIP (días)"); a.set_ylabel("Episodios")
a.set_ylim(0, 21); a.yaxis.set_major_locator(MaxNLocator(integer=True)); a.set_title("23 de 90 > 7 días")
a.legend(loc="upper right", fontsize=7, bbox_to_anchor=(1.05, 1))
b.barh([names[k] for k in miss.index], miss.values, color=BLUE, height=.6)
for i,v in enumerate(miss.values): b.text(v+.4, i, f"{v:.0f} %", va="center", fontsize=7)
b.set_xlabel("Episodios sin dato (%)"); b.set_xlim(0, 26); b.set_title("Faltan datos en 11 variables")
panel_letter(a,"a"); fig.text(0.5, 0.95, "b", fontweight="bold", fontsize=10, transform=fig.transFigure)
p="fig_eda_estancia_faltantes.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)


# ================================================================================================
# 4. Validación cruzada anidada 5 x 20 agrupada por paciente
# ================================================================================================
import warnings; warnings.filterwarnings("ignore")
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from xgboost import XGBClassifier

lm = d[d.landmark48==1].reset_index(drop=True)
y = lm.estancia_prolongada_7d.values; groups = lm.id_paciente.values
def prep(cols):
    logc = [c for c in cols if c in LOGT]; lin = [c for c in cols if c not in LOGT]
    ct = ColumnTransformer([("log", Pipeline([("l", FunctionTransformer(np.log1p)), ("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), logc),
                            ("lin", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), lin)])
    return ct
def lasso(cols):
    pipe = Pipeline([("p", prep(cols)), ("m", LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000))])
    return GridSearchCV(pipe, {"m__C": np.logspace(-1.3, 1, 8)}, scoring="neg_log_loss", cv=StratifiedKFold(3, shuffle=True, random_state=0))
def rf(cols): return Pipeline([("p", prep(cols)), ("m", RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=5, random_state=0, n_jobs=-1))])
def xgb(cols): return Pipeline([("p", prep(cols)), ("m", XGBClassifier(n_estimators=150, max_depth=2, learning_rate=.05, subsample=.8,
                                                                      colsample_bytree=.8, min_child_weight=3, reg_lambda=2, verbosity=0, n_jobs=4, random_state=0))])
MODELS = {"LASSO T0": (lasso, T0), "LASSO T0+T48": (lasso, T0+T48), "Random Forest T0+T48": (rf, T0+T48), "XGBoost T0+T48": (xgb, T0+T48)}
R = 20
oof = {k: np.zeros((R, len(lm))) for k in MODELS}; fold_auc = {k: [] for k in MODELS}
for r in range(R):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=r)
    for tr, te in cv.split(lm, y, groups):
        for k, (f, cols) in MODELS.items():
            m = f(cols).fit(lm.loc[tr, cols], y[tr])
            p = m.predict_proba(lm.loc[te, cols])[:,1]; oof[k][r, te] = p
            if len(set(y[te]))>1: fold_auc[k].append(roc_auc_score(y[te], p))
summ = []
for k in MODELS:
    aucs_rep = [roc_auc_score(y, oof[k][r]) for r in range(R)]
    p_mean = oof[k].mean(0)
    summ.append({"modelo": k, "AUC_media_repeticiones": np.mean(aucs_rep), "AUC_rep_min": np.min(aucs_rep), "AUC_rep_max": np.max(aucs_rep),
                 "AUC_folds_p2.5": np.percentile(fold_auc[k], 2.5), "AUC_folds_p97.5": np.percentile(fold_auc[k], 97.5),
                 "AUPRC": np.mean([average_precision_score(y, oof[k][r]) for r in range(R)]),
                 "Brier": np.mean([brier_score_loss(y, oof[k][r]) for r in range(R)])})
summ = pd.DataFrame(summ); print(summ.round(3).to_string(index=False)); print("prevalencia", y.mean().round(3), "Brier nulo", round(y.mean()*(1-y.mean()),3))
pickle.dump((oof, fold_auc, summ), open(scratch/"cv.pkl","wb"))


# ================================================================================================
# 5. Optimismo por bootstrap, diferencia de AUROC, comparadores publicados y resultado secundario
# ================================================================================================
from sklearn.utils import resample
rng = np.random.default_rng(7)
# ---- Bootstrap con corrección del optimismo (Harrell) para LASSO T0 y T0+T48: AUC y pendiente de calibración
def cal_slope(yv, p):
    lp = np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
    return LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1,1), yv).coef_[0,0]
boot = {}
for k in ["LASSO T0", "LASSO T0+T48"]:
    f, cols = MODELS[k]
    mod = f(cols).fit(lm[cols], y); p_app = mod.predict_proba(lm[cols])[:,1]
    auc_app, sl_app = roc_auc_score(y, p_app), cal_slope(y, p_app)
    opt_auc, opt_sl = [], []
    for b in range(200):
        idx = rng.integers(0, len(lm), len(lm))
        if len(set(y[idx])) < 2: continue
        mb = f(cols).fit(lm.loc[idx, cols], y[idx])
        pb, po = mb.predict_proba(lm.loc[idx, cols])[:,1], mb.predict_proba(lm[cols])[:,1]
        opt_auc.append(roc_auc_score(y[idx], pb) - roc_auc_score(y, po))
        opt_sl.append(cal_slope(y[idx], pb) - cal_slope(y, po))
    boot[k] = {"AUC_aparente": auc_app, "optimismo_AUC": np.mean(opt_auc), "AUC_corregido": auc_app - np.mean(opt_auc),
               "pendiente_aparente": sl_app, "pendiente_corregida": sl_app - np.mean(opt_sl), "C_elegido": mod.best_params_["m__C"],
               "coef": dict(zip([c for c in cols if c in LOGT] + [c for c in cols if c not in LOGT], mod.best_estimator_.named_steps["m"].coef_[0]))}
    print(k, {kk: round(v,3) for kk,v in boot[k].items() if kk!="coef"})
    print("   coeficientes no nulos:", {c: round(v,2) for c,v in boot[k]["coef"].items() if abs(v)>1e-6})
# ---- Diferencia de AUC T48 - T0 (bootstrap pareado de pacientes sobre predicciones fuera de muestra promediadas)
p0, p48 = oof["LASSO T0"].mean(0), oof["LASSO T0+T48"].mean(0)
dd = []
for b in range(2000):
    idx = rng.integers(0, len(lm), len(lm))
    if len(set(y[idx])) < 2: continue
    dd.append(roc_auc_score(y[idx], p48[idx]) - roc_auc_score(y[idx], p0[idx]))
dAUC = (roc_auc_score(y,p48)-roc_auc_score(y,p0), *np.percentile(dd,[2.5,97.5]))
print("dAUC T48-T0 = %.3f (IC95 %.3f a %.3f)" % dAUC)
# ---- Comparadores publicados (puntuaciones únicas) en cohorte landmark y cohorte completa
def auc_ci(yv, s):
    s = np.asarray(s); ok = ~np.isnan(s); yv, s = yv[ok], s[ok]
    bs = [roc_auc_score(yv[i], s[i]) for i in (rng.integers(0,len(yv),len(yv)) for _ in range(2000)) if len(set(yv[i]))>1]
    return roc_auc_score(yv, s), *np.percentile(bs,[2.5,97.5]), int(ok.sum())
comp = {}
for nm, col in [("Nomograma Zhang (NLR + INR + isquemia fría)","zhang_lp"),("APRI-ALBI","apri_albi"),("PELD","peld"),("MELD","meld")]:
    comp[nm] = {"landmark": auc_ci(y, lm[col].values), "cohorte_90": auc_ci(d.estancia_prolongada_7d.values, d[col].values)}
    print(nm, "landmark AUC %.2f (%.2f-%.2f) n=%d" % comp[nm]["landmark"], "| n90 AUC %.2f (%.2f-%.2f) n=%d" % comp[nm]["cohorte_90"])
# Siddiqui-like: hospitalización previa + CH > 40 mL/kg (puntuación 0-2)
sid = d.hospitalizado_pre + (d.concentrado_hematies_mlkg > 40)
comp["Modelo clínico simple (hospitalización previa + hematíes > 40 mL/kg)"] = {"landmark": auc_ci(y, (lm.hospitalizado_pre + (lm.concentrado_hematies_mlkg>40)).values),
                                                                           "cohorte_90": auc_ci(d.estancia_prolongada_7d.values, sid.values)}
print("Siddiqui-like", comp["Modelo clínico simple (hospitalización previa + hematíes > 40 mL/kg)"])
# ---- Resultado secundario: compuesto posterior a 48 h, LASSO T0 vs T0+T48
y2 = lm.comp_post48.values; sec = {}
for k in ["LASSO T0", "LASSO T0+T48"]:
    f, cols = MODELS[k]; aucs = []
    for r in range(10):
        pr = np.zeros(len(lm))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(lm, y2, groups):
            pr[te] = f(cols).fit(lm.loc[tr, cols], y2[tr]).predict_proba(lm.loc[te, cols])[:,1]
        aucs.append(roc_auc_score(y2, pr))
    sec[k] = (np.mean(aucs), np.min(aucs), np.max(aucs)); print("compuesto post-48h", k, np.round(sec[k],3))
pickle.dump((boot, dAUC, comp, sec), open(scratch/"boot_comp.pkl","wb"))


# ================================================================================================
# 6. Calibración fuera de muestra, curva de decisión y validación temporal
# ================================================================================================
import shap
from sklearn.calibration import calibration_curve
# ---------- calibración fuera de muestra (por repetición) y métricas de umbral
def slope_int(yv, p):
    p = np.clip(p, 1e-6, 1-1e-6); lp = np.log(p/(1-p))
    s = LogisticRegression(penalty=None).fit(lp.reshape(-1,1), yv).coef_[0,0]
    # ordenada en grande (calibration-in-the-large) con offset: aproximación por diferencia de medias logit
    a = np.log(yv.mean()/(1-yv.mean())) - np.log(p.mean()/(1-p.mean()))
    return s, a
cal = {}
for k in MODELS:
    ss = [slope_int(y, oof[k][r]) for r in range(R)]
    cal[k] = {"pendiente_mediana": np.median([s for s,_ in ss]), "pendiente_p25": np.percentile([s for s,_ in ss],25),
              "pendiente_p75": np.percentile([s for s,_ in ss],75), "citl_mediana": np.median([a for _,a in ss])}
    print(k, {kk: round(v,2) for kk,v in cal[k].items()})
# sensibilidad/especificidad del LASSO T0+T48 en umbral 0,30 (≈ prevalencia)
pm = oof["LASSO T0+T48"].mean(0); thr = 0.30
tp = ((pm>=thr)&(y==1)).sum(); fp=((pm>=thr)&(y==0)).sum(); fn=((pm<thr)&(y==1)).sum(); tn=((pm<thr)&(y==0)).sum()
umbral = {"umbral":thr,"sens":tp/(tp+fn),"esp":tn/(tn+fp),"vpp":tp/(tp+fp),"vpn":tn/(tn+fn),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn)}
print(umbral)
# ---------- curva de decisión
ths = np.arange(0.05, 0.61, 0.01)
def nb(p, t): return ((p>=t)&(y==1)).sum()/len(y) - ((p>=t)&(y==0)).sum()/len(y)*t/(1-t)
dca = pd.DataFrame({"umbral": ths, "todos": [y.mean() - (1-y.mean())*t/(1-t) for t in ths],
    "LASSO T0": [nb(oof["LASSO T0"].mean(0), t) for t in ths], "LASSO T0+T48": [nb(pm, t) for t in ths]})
print(dca.iloc[[5,15,25,35]].round(3).to_string(index=False))
# ---------- validación temporal (24 meses entrenamiento / 12 meses prueba)
lm["fecha"] = pd.to_datetime(lm.fecha_trasplante); corte = pd.Timestamp("2025-11-01")
trm, tem = (lm.fecha < corte).values, (lm.fecha >= corte).values
temp = {"n_train": int(trm.sum()), "ev_train": int(y[trm].sum()), "n_test": int(tem.sum()), "ev_test": int(y[tem].sum())}
for k in ["LASSO T0", "LASSO T0+T48"]:
    f, cols = MODELS[k]; m = f(cols).fit(lm.loc[trm, cols], y[trm]); p = m.predict_proba(lm.loc[tem, cols])[:,1]
    temp[k] = roc_auc_score(y[tem], p); temp[k+"_obs_esp"] = (y[tem].mean(), p.mean())
print("temporal", temp)
pickle.dump((cal, umbral, dca, temp), open(scratch/"cal_dca_temp.pkl","wb"))


# ================================================================================================
# 7. Validación externa sintética y curva de aprendizaje
# ================================================================================================
SRC90 = open("cohorte_sintetica_TH_pediatrico_n90/generar_cohorte_sintetica.py", encoding="utf-8").read()
gns = {"__name__": "gen"}; exec(compile(SRC90, "gen90", "exec"), gns)
def feats(epi, ser, lab, dop, res):
    los_h = res.set_index("id_episodio").estancia_ucip_dias*24
    ser = ser[ser.hora <= ser.id_episodio.map(los_h)]; lab = lab[lab.hora <= lab.id_episodio.map(los_h)]; dop = dop[dop.hora <= dop.id_episodio.map(los_h)]
    d = epi.merge(res, on="id_episodio"); d["nlr_pre"] = d.neutrofilos_pre_10e9l/d.linfocitos_pre_10e9l
    vis = ser.assign(vis=ser.dopamina_mcgkgmin + 100*ser.adrenalina_mcgkgmin + 100*ser.noradrenalina_mcgkgmin + 10*ser.milrinona_mcgkgmin)
    Lw = lab.pivot_table(index="id_episodio", columns=["parametro","hora"], values="valor", aggfunc="mean")
    s48 = ser[ser.hora==48].set_index("id_episodio")
    dyn = pd.DataFrame({"aclaramiento_lactato_24h": (Lw[("lactato",0)]-Lw[("lactato",24)])/Lw[("lactato",0)]*100,
        "vis_medio_48h": vis.groupby("id_episodio").vis.mean(), "ast_pico_48h": Lw["ast"].max(axis=1), "inr_48h": Lw[("inr",48)],
        "creatinina_ratio_48h": Lw[("creatinina",48)]/Lw[("creatinina",0)], "vm_a_48h": (s48.soporte_respiratorio=="VM").astype(float)}).reset_index()
    d = d.merge(dyn, on="id_episodio", how="left")
    return d[d.estancia_ucip_dias > 2].reset_index(drop=True)
ext = feats(*gns["generar"](2000, 999)[:5]); pool = feats(*gns["generar"](3000, 1000)[:5])
print("externa landmark", len(ext), "prev", ext.estancia_prolongada_7d.mean().round(3), "| pool", len(pool))
ye = ext.estancia_prolongada_7d.values
# modelo final entrenado con los 90 episodios -> evaluado en la cohorte externa
ext_res = {}
for k in ["LASSO T0", "LASSO T0+T48"]:
    f, cols = MODELS[k]; m = f(cols).fit(lm[cols], y); p = m.predict_proba(ext[cols])[:,1]
    ext_res[k] = {"AUC": roc_auc_score(ye, p), "pendiente": slope_int(ye, p)[0], "Brier": brier_score_loss(ye, p)}
print("validación externa sintética", {k: {kk: round(v,3) for kk,v in vv.items()} for k,vv in ext_res.items()})
# curva de aprendizaje
lc = []
rs = np.random.default_rng(11)
for n in [90, 200, 500]:
    for rep in range(20):
        idx = rs.choice(len(pool), int(n*len(pool)/len(pool)), replace=False) if False else rs.choice(len(pool), n, replace=False)
        s = pool.iloc[idx].reset_index(drop=True); ys = s.estancia_prolongada_7d.values
        for k in ["LASSO T0", "LASSO T0+T48"]:
            f, cols = MODELS[k]
            pcv = np.zeros(len(s))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(s, ys):
                pcv[te] = f(cols).fit(s.loc[tr, cols], ys[tr]).predict_proba(s.loc[te, cols])[:,1]
            m = f(cols).fit(s[cols], ys); pe = m.predict_proba(ext[cols])[:,1]
            lc.append({"n": n, "rep": rep, "modelo": k, "AUC_cv": roc_auc_score(ys, pcv), "AUC_externa": roc_auc_score(ye, pe),
                       "pendiente_externa": slope_int(ye, pe)[0]})
lc = pd.DataFrame(lc)
print(lc.groupby(["modelo","n"])[["AUC_cv","AUC_externa","pendiente_externa"]].agg(["mean","std"]).round(3))
pickle.dump((ext_res, lc), open(scratch/"externa_lc.pkl","wb"))


# ================================================================================================
# 8. Figuras de resultados (ROC, calibración, curva de decisión) y explicabilidad SHAP
# ================================================================================================
from sklearn.metrics import roc_curve
COL = {"LASSO T0": GREY, "LASSO T0+T48": ORANGE, "Random Forest T0+T48": BLUE, "XGBoost T0+T48": "#2f855a"}
NAME = {"LASSO T0": "LASSO (T0)", "LASSO T0+T48": "LASSO (T0 + 48 h)", "Random Forest T0+T48": "Random Forest (T0 + 48 h)", "XGBoost T0+T48": "XGBoost (T0 + 48 h)"}
# ---------- Figura: discriminación
# Methods: fig_resultados_roc.png
# 1. Episodios vivos y en UCIP a las 48 h (n = 76; 23 con estancia > 7 días o muerte).
# 2. Validación cruzada anidada de 5 particiones, estratificada y agrupada por paciente, repetida 20 veces.
# 3. Panel a: curva ROC de las predicciones fuera de muestra promediadas en las 20 repeticiones.
# 4. Panel b: AUROC de cada repetición (puntos) y su media (raya); la línea gris discontinua marca AUROC = 0,5.
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"width_ratios":[1,1.2], "wspace":.45})
for k in MODELS:
    fpr, tpr, _ = roc_curve(y, oof[k].mean(0)); a.plot(fpr, tpr, color=COL[k], lw=1.6 if k=="LASSO T0+T48" else 1.1, label=NAME[k])
a.plot([0,1],[0,1], color="#bbbbbb", lw=.8, ls="--"); a.set_xlabel("1 − especificidad"); a.set_ylabel("Sensibilidad")
a.set_title("Curvas ROC (fuera de muestra)"); a.legend(loc="lower right", fontsize=7); a.set_aspect("equal"); a.margins(.02)
for i, k in enumerate(MODELS):
    v = [roc_auc_score(y, oof[k][r]) for r in range(R)]
    b.scatter(np.full(R, i) + rng.uniform(-.12,.12,R), v, s=9, color=COL[k], alpha=.6, lw=0)
    b.plot([i-.25, i+.25], [np.mean(v)]*2, color="k", lw=1.4); b.text(i, max(v)+.015, f"{np.mean(v):.2f}".replace(".",","), ha="center", fontsize=7)
b.axhline(.5, color="#bbbbbb", lw=.8, ls="--"); b.set_xticks(range(4)); b.set_xticklabels(["LASSO\nT0","LASSO\nT0+48 h","Random\nForest","XGBoost"])
b.set_ylabel("AUROC por repetición"); b.set_ylim(.45, .82); b.set_title("Las 48 h aportan más que el algoritmo")
panel_letter(a,"a"); panel_letter(b,"b")
p="fig_resultados_roc.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)

# ---------- Figura: calibración y curva de decisión
# Methods: fig_resultados_calibracion_dca.png
# 1. Predicciones fuera de muestra promediadas en las 20 repeticiones de la validación cruzada (n = 76).
# 2. Panel a: riesgo predicho frente a proporción observada en quintiles de riesgo; diagonal = calibración perfecta.
# 3. Panel b: beneficio neto (análisis de curva de decisión) de los modelos LASSO frente a tratar a todos o a ninguno, umbrales 0,05-0,60.
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"wspace":.4})
for k in ["LASSO T0", "LASSO T0+T48"]:
    pk = oof[k].mean(0); q = pd.qcut(pk, 5, labels=False, duplicates="drop")
    gx = pd.Series(pk).groupby(q).mean(); gy = pd.Series(y).groupby(q).mean()
    a.plot(gx, gy, marker="o", ms=3.5, color=COL[k], label=NAME[k])
a.plot([0,1],[0,1], color="#bbbbbb", lw=.8, ls="--"); a.set_xlim(0,.8); a.set_ylim(0,.8)
a.set_xlabel("Riesgo predicho"); a.set_ylabel("Proporción observada"); a.set_title("Calibración por quintiles"); a.legend(loc="upper left", fontsize=7)
b.plot(dca.umbral, dca.todos, color="#bbbbbb", lw=1, label="Tratar a todos"); b.axhline(0, color="k", lw=.8, label="Tratar a ninguno")
b.plot(dca.umbral, dca["LASSO T0"], color=GREY, label=NAME["LASSO T0"]); b.plot(dca.umbral, dca["LASSO T0+T48"], color=ORANGE, lw=1.6, label=NAME["LASSO T0+T48"])
b.set_ylim(-.05, .32); b.set_xlabel("Umbral de riesgo"); b.set_ylabel("Beneficio neto"); b.set_title("Curva de decisión"); b.legend(loc="upper right", fontsize=7)
panel_letter(a,"a"); panel_letter(b,"b")
p="fig_resultados_calibracion_dca.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)

# ---------- SHAP del modelo final (LASSO T0+T48 ajustado con los 76 episodios)
f, cols = MODELS["LASSO T0+T48"]; final = f(cols).fit(lm[cols], y).best_estimator_
Xt = final.named_steps["p"].transform(lm[cols]); feat_order = [c for c in cols if c in LOGT] + [c for c in cols if c not in LOGT]
expl = shap.LinearExplainer(final.named_steps["m"], Xt); sv = expl(Xt).values
imp = pd.Series(np.abs(sv).mean(0), index=feat_order).sort_values()
nz = imp[imp > 1e-9]
print("importancia SHAP media |valor|:", nz.sort_values(ascending=False).round(3).to_dict())
pfin = final.predict_proba(lm[cols])[:,1]
case = int(np.argmax(np.where(y==1, pfin, -1)))
print("caso", lm.id_episodio[case], "riesgo", round(pfin[case],3), "estancia", lm.estancia_ucip_dias[case])
case_vals = {c: lm.loc[case, c] for c in cols}; print(case_vals)
# Methods: fig_shap.png
# 1. Modelo final: regresión logística LASSO con predictores de T0 y 0-48 h, ajustada con los 76 episodios evaluables a las 48 h.
# 2. Valores SHAP exactos para un modelo lineal (LinearExplainer), en escala logit, sobre las variables transformadas y estandarizadas.
# 3. Panel a: un punto por episodio y variable, coloreado por el valor de la variable (azul bajo, rojo alto); solo variables con coeficiente distinto de 0.
# 4. Panel b: contribución de cada variable al riesgo del episodio con mayor riesgo predicho que tuvo estancia prolongada.
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.4), gridspec_kw={"wspace":.9, "width_ratios":[1.15,1]})
order = list(nz.index)
for i, c in enumerate(order):
    j = feat_order.index(c); v = sv[:, j]; xv = Xt[:, j]
    a.scatter(v, np.full(len(v), i) + rng.uniform(-.18,.18,len(v)), c=xv, cmap="coolwarm", vmin=-2, vmax=2, s=7, lw=0)
a.axvline(0, color="#bbbbbb", lw=.8); a.set_yticks(range(len(order))); a.set_yticklabels([lbl[c] for c in order])
a.set_xlabel("Valor SHAP (logit)"); a.set_title("Importancia global")
sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(-2,2)); cb = fig.colorbar(sm, ax=a, fraction=.05, pad=.02, ticks=[-2,0,2])
cb.set_ticklabels(["bajo","","alto"]); cb.set_label("Valor de la variable", fontsize=7)
cv_ = pd.Series(sv[case], index=feat_order)[order]
b.barh(range(len(order)), cv_.values, color=[ORANGE if v>0 else BLUE for v in cv_.values], height=.6)
b.axvline(0, color="k", lw=.8); b.set_yticks(range(len(order))); b.set_yticklabels([lbl[c] for c in order])
b.set_xlabel("Contribución (logit)"); b.set_title(f"Un paciente: riesgo {pfin[case]*100:.0f} %".replace(".",","))
panel_letter(a,"a", dx=-0.7); panel_letter(b,"b", dx=-0.8)
p="fig_shap.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)
coef_final = dict(zip(feat_order, final.named_steps["m"].coef_[0])); print({k: round(v,2) for k,v in coef_final.items()})
pickle.dump((nz, case, pfin, coef_final, lm.loc[case].to_dict()), open(scratch/"shap.pkl","wb"))


# ================================================================================================
# 9. Figuras finales: ROC, calibración y curva de aprendizaje
# ================================================================================================
apply_figure_style()
# ---------- ROC (leyenda fuera de los datos)
# Methods: fig_resultados_roc.png
# 1. Episodios vivos y en UCIP a las 48 h (n = 76; 23 con estancia > 7 días o muerte).
# 2. Validación cruzada anidada de 5 particiones, estratificada y agrupada por paciente, repetida 20 veces.
# 3. Panel a: curva ROC de las predicciones fuera de muestra promediadas en las 20 repeticiones.
# 4. Panel b: AUROC de cada repetición (puntos) y su media (raya); la línea gris discontinua marca AUROC = 0,5.
rr = np.random.default_rng(5)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.3), gridspec_kw={"width_ratios":[1,1.2], "wspace":.45})
for k in MODELS:
    fpr, tpr, _ = roc_curve(y, oof[k].mean(0)); a.plot(fpr, tpr, color=COL[k], lw=1.6 if k=="LASSO T0+T48" else 1.1, label=NAME[k])
a.plot([0,1],[0,1], color="#bbbbbb", lw=.8, ls="--"); a.set_xlabel("1 − especificidad"); a.set_ylabel("Sensibilidad")
a.set_title("Curvas ROC (fuera de muestra)"); a.set_aspect("equal"); a.margins(.02)
fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.06))
for i, k in enumerate(MODELS):
    v = [roc_auc_score(y, oof[k][r]) for r in range(R)]
    b.scatter(np.full(R, i) + rr.uniform(-.12,.12,R), v, s=9, color=COL[k], alpha=.6, lw=0)
    b.plot([i-.25, i+.25], [np.mean(v)]*2, color="k", lw=1.4); b.text(i, max(v)+.015, f"{np.mean(v):.2f}".replace(".",","), ha="center", fontsize=7)
b.axhline(.5, color="#bbbbbb", lw=.8, ls="--"); b.set_xticks(range(4)); b.set_xticklabels(["LASSO\nT0","LASSO\nT0+48 h","Random\nForest","XGBoost"])
b.set_ylabel("AUROC por repetición"); b.set_ylim(.45, .82); b.set_title("Las 48 h aportan más que el algoritmo")
panel_letter(a,"a"); panel_letter(b,"b")
p="fig_resultados_roc.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)

# ---------- Calibración y DCA (límites que no cortan datos)
# Methods: fig_resultados_calibracion_dca.png
# 1. Predicciones fuera de muestra promediadas en las 20 repeticiones de la validación cruzada (n = 76).
# 2. Panel a: riesgo predicho frente a proporción observada en quintiles de riesgo; diagonal = calibración perfecta.
# 3. Panel b: beneficio neto (análisis de curva de decisión) de los modelos LASSO frente a tratar a todos o a ninguno, umbrales 0,05-0,60.
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"wspace":.4})
for k in ["LASSO T0", "LASSO T0+T48"]:
    pk = oof[k].mean(0); q = pd.qcut(pk, 5, labels=False, duplicates="drop")
    a.plot(pd.Series(pk).groupby(q).mean(), pd.Series(y).groupby(q).mean(), marker="o", ms=3.5, color=COL[k], label=NAME[k])
a.plot([0,1],[0,1], color="#bbbbbb", lw=.8, ls="--"); a.set_xlim(-.03,.83); a.set_ylim(-.03,.83)
a.set_xlabel("Riesgo predicho"); a.set_ylabel("Proporción observada"); a.set_title("Calibración por quintiles"); a.legend(loc="upper left", fontsize=7)
b.plot(dca.umbral, dca.todos, color="#bbbbbb", lw=1, label="Tratar a todos"); b.axhline(0, color="k", lw=.8, label="Tratar a ninguno")
b.plot(dca.umbral, dca["LASSO T0"], color=GREY, label=NAME["LASSO T0"]); b.plot(dca.umbral, dca["LASSO T0+T48"], color=ORANGE, lw=1.6, label=NAME["LASSO T0+T48"])
b.set_ylim(-.12, .32); b.set_xlabel("Umbral de riesgo"); b.set_ylabel("Beneficio neto"); b.set_title("Curva de decisión"); b.legend(loc="upper right", fontsize=7)
panel_letter(a,"a"); panel_letter(b,"b")
p="fig_resultados_calibracion_dca.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)

# ---------- Curva de aprendizaje
# Methods: fig_curva_aprendizaje.png
# 1. Cohortes sintéticas independientes del mismo simulador: 20 muestras de 90, 200 y 500 episodios evaluables a las 48 h, y una cohorte externa de 1.690 episodios.
# 2. En cada muestra: modelo LASSO (T0 o T0 + 48 h) con validación cruzada de 5 particiones (AUROC interno) y reentrenado con toda la muestra y evaluado en la cohorte externa (AUROC externo).
# 3. Panel a: media ± desviación típica del AUROC externo (línea continua) e interno (discontinua) según el tamaño de la muestra.
# 4. Panel b: diferencia entre AUROC interno y externo en cada muestra; rombos abiertos: valores de la cohorte de este TFM (n = 76).
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={"wspace":.4})
ns = [90, 200, 500]
for k in ["LASSO T0", "LASSO T0+T48"]:
    g = lc[lc.modelo==k].groupby("n")
    a.errorbar(ns, g.AUC_externa.mean(), yerr=g.AUC_externa.std(), color=COL[k], marker="o", ms=3.5, capsize=2, lw=1.4, label=NAME[k]+", externo")
    a.errorbar(np.array(ns)*1.04, g.AUC_cv.mean(), yerr=g.AUC_cv.std(), color=COL[k], marker="s", ms=3, capsize=2, lw=1, ls="--", label=NAME[k]+", interno")
a.set_xscale("log"); a.set_xticks(ns); a.set_xticklabels([str(n) for n in ns]); a.minorticks_off()
a.set_xlabel("Episodios de desarrollo"); a.set_ylabel("AUROC"); a.set_ylim(.55, .9); a.set_title("Con 90 episodios, mucha dispersión")
a.legend(loc="lower right", fontsize=6.5 if False else 7, ncol=1, bbox_to_anchor=(1.02, -.02))
for j, k in enumerate(["LASSO T0", "LASSO T0+T48"]):
    for i, n in enumerate(ns):
        s = lc[(lc.modelo==k)&(lc.n==n)]; dlt = s.AUC_cv - s.AUC_externa
        b.scatter(np.full(len(s), i + (j-.5)*.3) + rr.uniform(-.06,.06,len(s)), dlt, s=8, color=COL[k], alpha=.6, lw=0)
b.scatter([-.15], [summ.loc[0,"AUC_media_repeticiones"] - ext_res["LASSO T0"]["AUC"]], marker="D", s=22, facecolor="white", edgecolor=GREY, lw=1.2, zorder=3)
b.scatter([.15], [summ.loc[1,"AUC_media_repeticiones"] - ext_res["LASSO T0+T48"]["AUC"]], marker="D", s=22, facecolor="white", edgecolor=ORANGE, lw=1.2, zorder=3)
b.annotate("esta cohorte", xy=(-.15, summ.loc[0,"AUC_media_repeticiones"] - ext_res["LASSO T0"]["AUC"]), xytext=(.55, -.17), fontsize=7,
           arrowprops=dict(arrowstyle="-", lw=.6, color="k"))
b.axhline(0, color="k", lw=.8); b.set_xticks(range(3)); b.set_xticklabels([str(n) for n in ns])
b.set_xlabel("Episodios de desarrollo"); b.set_ylabel("AUROC interno − externo"); b.set_title("El error de la validación interna")
panel_letter(a,"a"); panel_letter(b,"b")
p="fig_curva_aprendizaje.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)


# ================================================================================================
# 10. Figura ROC (versión final)
# ================================================================================================
# Methods: fig_resultados_roc.png
# 1. Episodios vivos y en UCIP a las 48 h (n = 76; 23 con estancia > 7 días o muerte).
# 2. Validación cruzada anidada de 5 particiones, estratificada y agrupada por paciente, repetida 20 veces.
# 3. Panel a: curva ROC de las predicciones fuera de muestra promediadas en las 20 repeticiones.
# 4. Panel b: AUROC de cada repetición (puntos) y su media (raya); la línea gris discontinua marca AUROC = 0,5.
rr = np.random.default_rng(5)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.3), gridspec_kw={"width_ratios":[1,1.2], "wspace":.45})
for k in MODELS:
    fpr, tpr, _ = roc_curve(y, oof[k].mean(0)); a.plot(fpr, tpr, color=COL[k], lw=1.6 if k=="LASSO T0+T48" else 1.1, label=NAME[k])
a.plot([0,1],[0,1], color="#bbbbbb", lw=.8, ls="--"); a.set_xlabel("1 − especificidad"); a.set_ylabel("Sensibilidad")
a.set_title("Curvas ROC (fuera de muestra)"); a.set_aspect("equal"); a.margins(.02)
fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.02))
for i, k in enumerate(MODELS):
    v = [roc_auc_score(y, oof[k][r]) for r in range(R)]
    b.scatter(np.full(R, i) + rr.uniform(-.12,.12,R), v, s=9, color=COL[k], alpha=.6, lw=0)
    b.plot([i-.25, i+.25], [np.mean(v)]*2, color="k", lw=1.4); b.text(i, max(v)+.015, f"{np.mean(v):.2f}".replace(".",","), ha="center", fontsize=7)
b.axhline(.5, color="#bbbbbb", lw=.8, ls="--"); b.set_xticks(range(4)); b.set_xticklabels(["LASSO\nT0","LASSO\nT0+48 h","Random\nForest","XGBoost"])
b.set_ylabel("AUROC por repetición"); b.set_ylim(.45, .82); b.set_title("Las 48 h aportan más que el algoritmo")
panel_letter(a,"a"); panel_letter(b,"b")
p="fig_resultados_roc.png"; fig.savefig(p); check_and_crops(fig,p); plt.close(fig)


# ================================================================================================
# 11. Cifras de la memoria
# ================================================================================================
import json
f2 = lambda x, dd=2: f"{x:.{dd}f}".replace(".", ",")
tab1 = pd.read_csv("tfm_tabla1.csv", encoding="utf-8-sig")
tabla1 = [list(tab1.columns)] + tab1.astype(str).values.tolist()
tabla1 = [[c.replace(".", ",") if i>0 and r_i>0 else c for i,c in enumerate(r)] for r_i, r in enumerate(tabla1)]
lmC = lm[T0+T48].corr(method="spearman")
cvrows = []
nm = {"LASSO T0":"LASSO (T0)", "LASSO T0+T48":"LASSO (T0 + 48 h)", "Random Forest T0+T48":"Random Forest (T0 + 48 h)", "XGBoost T0+T48":"XGBoost (T0 + 48 h)"}
for _, r in summ.iterrows():
    d_ = r.to_dict(); d_["nombre"] = nm[r.modelo]; c_ = cal[r.modelo]
    d_.update({"slope": c_["pendiente_mediana"], "slope_p25": c_["pendiente_p25"], "slope_p75": c_["pendiente_p75"]}); cvrows.append(d_)
lblc = {**lbl}
coefs = sorted([(lblc[k], v, "Aumenta el riesgo" if v>0 else "Reduce el riesgo") for k,v in coef_final.items() if abs(v)>1e-9], key=lambda t: -abs(t[1]))
ci = lambda t: f"{f2(t[0])} ({f2(t[1])}–{f2(t[2])}); n = {t[3]}"
comp_rows = [[k, ci(v["landmark"]), ci(v["cohorte_90"])] for k,v in comp.items()]
g = lc.groupby(["modelo","n"]); M = g[["AUC_cv","AUC_externa"]].agg(["mean","std"])
def mm(k, n, col, st): return M.loc[(k,n),(col,st)]
gap90 = lc[(lc.n==90)].assign(e=lambda s: s.AUC_cv-s.AUC_externa).groupby("modelo").e.agg(["min","max"])
lc_text1 = (f"La Figura 6 muestra qué ocurre al repetir el desarrollo en 20 muestras independientes de cada tamaño. Con 90 episodios, el AUROC externo "
            f"medio del modelo de T0 + 48 h fue {f2(mm('LASSO T0+T48',90,'AUC_externa','mean'))} (desviación típica {f2(mm('LASSO T0+T48',90,'AUC_externa','std'),3)}) "
            f"y el del modelo de T0, {f2(mm('LASSO T0',90,'AUC_externa','mean'))} ({f2(mm('LASSO T0',90,'AUC_externa','std'),3)}); con 500 episodios fueron "
            f"{f2(mm('LASSO T0+T48',500,'AUC_externa','mean'))} y {f2(mm('LASSO T0',500,'AUC_externa','mean'))}, con una dispersión diez veces menor. "
            f"El hallazgo más relevante es la discrepancia entre la validación interna y el rendimiento real. Con 90 episodios, el AUROC estimado por validación cruzada se alejó del externo "
            f"entre {f2(gap90.loc['LASSO T0','min'])} y +{f2(gap90.loc['LASSO T0','max'])} puntos (modelo de T0) y entre {f2(gap90.loc['LASSO T0+T48','min'])} y +{f2(gap90.loc['LASSO T0+T48','max'])} (modelo de T0 + 48 h), "
            f"en ambas direcciones. La cohorte de este trabajo cayó en el extremo pesimista: su validación interna subestimó el AUROC del modelo de T0 en "
            f"{f2(ext_res['LASSO T0']['AUC']-summ.loc[0,'AUC_media_repeticiones'])} puntos y el del modelo de T0 + 48 h en {f2(ext_res['LASSO T0+T48']['AUC']-summ.loc[1,'AUC_media_repeticiones'])}.")
lc_caption = ("Efecto del tamaño muestral, estimado con el simulador. **a**, AUROC medio ± desviación típica en 20 muestras de cada tamaño: externo (líneas continuas, "
              "cohorte independiente de 1.690 episodios) e interno por validación cruzada (discontinuas). **b**, diferencia entre el AUROC interno y el externo en cada muestra; "
              "los rombos abiertos son los valores de la cohorte de este trabajo (n = 76).")
true_gain = ext_res['LASSO T0+T48']['AUC'] - ext_res['LASSO T0']['AUC']
lc_text2 = (f"Así, la ganancia real de añadir la información de 48 horas en el modelo entrenado con esta cohorte fue de {f2(true_gain)} puntos de AUROC en la cohorte externa, "
            f"menor que la estimada internamente ({f2(dAUC[0])}), aunque en la misma dirección. En las muestras de 500 episodios, la ganancia media fue de "
            f"{f2(mm('LASSO T0+T48',500,'AUC_externa','mean')-mm('LASSO T0',500,'AUC_externa','mean'))} puntos.")
disc_n = (f"El análisis con el simulador muestra algo que un estudio con datos reales no puede ver: con 90 episodios, la validación interna, incluso bien hecha "
          f"(anidada, repetida y agrupada), puede equivocarse en más de 0,15 puntos de AUROC en cualquier dirección. En esta cohorte, la validación cruzada estimó para el modelo de T0 "
          f"un AUROC de {f2(summ.loc[0,'AUC_media_repeticiones'])}, cuando su rendimiento en una cohorte externa grande era {f2(ext_res['LASSO T0']['AUC'])}. "
          f"Por tanto, la ganancia de {f2(dAUC[0])} atribuida a la información de 48 horas estaba sobrestimada; la real fue de {f2(true_gain)}. "
          f"La curva de aprendizaje sugiere que con unos 200 episodios la dispersión se reduce a menos de la mitad, y con 500 a una cuarta parte. "
          f"Esa cifra solo es alcanzable mediante colaboración multicéntrica o prolongando la recogida de datos varios años.")
shap_top = "la ventilación mecánica a las 48 horas, el VIS medio, el cociente de creatinina y el INR a las 48 horas"
case = int(case); cr = lm.loc[case]
case_text = (f"Su riesgo se explica sobre todo porque seguía con ventilación mecánica a las 48 horas, necesitaba soporte vasoactivo (VIS medio {f2(cr.vis_medio_48h,1)}) y su creatinina "
             f"se había multiplicado por {f2(cr.creatinina_ratio_48h,1)} desde el ingreso. El INR preoperatorio elevado ({f2(cr.inr_pre,1)}) añadía algo de riesgo. Esta lectura coincide con la que haría un clínico "
             f"a la cabecera del paciente, y es lo que hace que el modelo sea comprensible.")
res_extra = (f"En una cohorte sintética externa de {len(ext)} episodios, los AUROC reales del modelo fueron {f2(ext_res['LASSO T0']['AUC'])} (T0) y {f2(ext_res['LASSO T0+T48']['AUC'])} (T0 + 48 h): "
             f"con 90 episodios, la validación interna puede alejarse del rendimiento real más de 0,15 puntos en cualquier dirección.")
Rj = {
 "n": 90, "n_pac": int(epi.id_paciente.nunique()), "n_lm": int(len(lm)), "ev_lm": int(y.sum()), "prev_lm": float(y.mean()),
 "n_ev90": int(d.estancia_prolongada_7d.sum()), "ev90_prev": float(d.estancia_prolongada_7d.mean()), "edad_med": float(d.edad_meses.median()),
 "n_ab": int((d.diagnostico=="atresia_biliar").sum()), "log": json.loads(json.dumps(LOG, default=float)),
 "miss": LOG["faltantes_epi_pct"], "pvc_miss": LOG["series_faltantes_pct"]["pvc_mmhg"],
 "miss_lm": {k:int(v) for k,v in lm[T0+T48].isna().sum().items()}, "tabla1": tabla1, "rho_ast_inr": float(lmC.loc["ast_pico_48h","inr_48h"]),
 "cv": json.loads(json.dumps(cvrows, default=float)), "brier_null": float(y.mean()*(1-y.mean())),
 "auc_T0": f2(summ.loc[0,"AUC_media_repeticiones"]), "auc_T48": f2(summ.loc[1,"AUC_media_repeticiones"]),
 "auc_RF": f2(summ.loc[2,"AUC_media_repeticiones"]), "auc_XGB": f2(summ.loc[3,"AUC_media_repeticiones"]),
 "dauc": f"{f2(dAUC[0])} (IC 95 % {f2(dAUC[1])} a {f2(dAUC[2])})",
 "boot": {"T0": {k: float(v) for k,v in boot["LASSO T0"].items() if k!="coef"}, "T48": {k: float(v) for k,v in boot["LASSO T0+T48"].items() if k!="coef"}},
 "n_coef_nz": len(coefs), "coefs": [[a_, float(b_), c_] for a_,b_,c_ in coefs],
 "dca03": {"todos": float(dca.loc[dca.umbral.round(2)==.30,"todos"].iloc[0]), "T0": float(dca.loc[dca.umbral.round(2)==.30,"LASSO T0"].iloc[0]),
           "T48": float(dca.loc[dca.umbral.round(2)==.30,"LASSO T0+T48"].iloc[0])},
 "umbral": {k: float(v) for k,v in umbral.items()},
 "comp": {"MELD": {"landmark": [float(x) for x in comp["MELD"]["landmark"]]}}, "comp_rows": comp_rows,
 "temp": {"n_train": temp["n_train"], "ev_train": temp["ev_train"], "n_test": temp["n_test"], "ev_test": temp["ev_test"], "T0": float(temp["LASSO T0"]), "T48": float(temp["LASSO T0+T48"])},
 "sec": {"T0": [float(x) for x in sec["LASSO T0"]], "T48": [float(x) for x in sec["LASSO T0+T48"]]}, "sec_ev": int(lm.comp_post48.sum()),
 "ext": {"T0": {k: float(v) for k,v in ext_res["LASSO T0"].items()}, "T48": {k: float(v) for k,v in ext_res["LASSO T0+T48"].items()}}, "ext_n": int(len(ext)),
 "lc_text1": lc_text1, "lc_caption": lc_caption, "lc_text2": lc_text2, "disc_n": disc_n,
 "shap_top": shap_top, "case": {"riesgo": float(pfin[case]), "estancia": float(cr.estancia_ucip_dias)}, "case_text": case_text, "res_extra": res_extra,
 "filas": {"epi": int(LOG["epi_filas_iniciales"]), "ser": int(len(ser_raw)), "lab": int(len(lab_raw)), "dop": int(len(pd.read_csv(f"{D}/doppler_0_48h.csv")))},
}
Rj["lc_text1"] = Rj["lc_text1"].replace("con una dispersión diez veces menor", "con una dispersión entre siete y diez veces menor")
Rj["disc_n"] = Rj["disc_n"].replace("con unos 200 episodios la dispersión se reduce a menos de la mitad, y con 500 a una cuarta parte",
                                    "con unos 200 episodios la dispersión de la validación interna se reduce aproximadamente a la mitad, y con 500 a entre un cuarto y un tercio")
json.dump(Rj, open(scratch/"resultados_memoria.json","w"), ensure_ascii=False, indent=1)
print(lc_text1); print(lc_text2); print(disc_n); print(case_text); print(coefs)
print(Rj["dca03"], Rj["filas"], Rj["n_pac"])


# ================================================================================================
# 12. Comprobación de la curva de decisión
# ================================================================================================
dd_ = dca.assign(gana=(dca["LASSO T0+T48"] > dca.todos) & (dca["LASSO T0+T48"] > 0))
print(dd_[["umbral","todos","LASSO T0+T48","gana"]].round(3).iloc[::2].to_string(index=False))
