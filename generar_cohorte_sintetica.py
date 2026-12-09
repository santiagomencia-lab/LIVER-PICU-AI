
# -*- coding: utf-8 -*-
"""
generar_cohorte_sintetica.py
Cohorte SINTÉTICA de trasplante hepático pediátrico en UCIP (TFM LIVER-PICU AI).
Ningún registro corresponde a un paciente real. Los parámetros se han fijado a partir
de rangos clínicos plausibles y de la literatura (serie de La Paz en Pediatr Integral 2025;
Siddiqui 2023; Zhang 2026a, 2026b). Reproducible con la semilla SEED.
Uso:  python generar_cohorte_sintetica.py  [N]  [SEED]   (por defecto 90 episodios, semilla 2026)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

N = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 90
SEED = int(sys.argv[2]) if len(sys.argv) > 2 and __name__ == "__main__" else 2026
OUT = Path("cohorte_sintetica_TH_pediatrico")

def expit(x): return 1.0 / (1.0 + np.exp(-x))
def zs(x):
    x = np.asarray(x, float); return (x - np.nanmean(x)) / np.nanstd(x)
def softplus(x): return np.log1p(np.exp(x))

W_TAB = [(0,3.3),(6,7.6),(12,9.6),(24,12.2),(36,14.3),(60,18.3),(96,25.4),(120,31),(144,39),(180,55),(216,62)]
H_TAB = [(0,50),(6,66),(12,75),(24,87),(36,96),(60,110),(96,128),(120,138),(144,149),(180,168),(216,172)]
def interp(age_m, tab):
    xs, ys = zip(*tab); return np.interp(age_m, xs, ys)

def generar(N=90, SEED=2026):
    rng = np.random.default_rng(SEED)
    ln = lambda med, sd, size=None: med * np.exp(rng.normal(0, sd, size if size is not None else N))
    B = lambda p: (rng.random(N) < p).astype(int)

    # ------------------------------------------------------------ receptor
    dx_names = np.array(["atresia_biliar","colestasis_genetica","metabolopatia","fallo_hepatico_agudo",
                         "tumor_hepatico","otra_hepatopatia_cronica","retrasplante"])
    dx = rng.choice(dx_names, N, p=[.45,.12,.09,.09,.09,.10,.06])
    P = lambda d: {k: v for k, v in zip(dx_names, d)}
    def by_dx(dct): return np.array([dct[d] for d in dx], float)

    age_med = by_dx(P([11,40,30,50,30,90,70])); age_sd = by_dx(P([.45,.7,.9,1.0,.6,.7,.8]))
    edad = np.clip(age_med * np.exp(rng.normal(0,1,N) * age_sd), 2, 215).round(1)
    fecha0 = np.datetime64("2023-11-01"); span = (np.datetime64("2026-10-31") - fecha0).astype(int)
    fecha = np.sort(fecha0 + rng.integers(0, span, N).astype("timedelta64[D]"))
    sexo = np.where(rng.random(N) < np.where(dx=="atresia_biliar", .55, .50), "F", "M")
    cronica = np.isin(dx, ["atresia_biliar","colestasis_genetica","otra_hepatopatia_cronica","retrasplante"])
    fha = (dx=="fallo_hepatico_agudo").astype(int); retx = (dx=="retrasplante").astype(int)
    zp = np.where(cronica, rng.normal(-1.2,1,N), np.where(dx=="metabolopatia", rng.normal(-.5,1,N),
         np.where(fha==1, rng.normal(0,.8,N), rng.normal(-.3,.9,N))))
    zp = np.clip(zp, -4, 3)
    peso = np.maximum(interp(edad, W_TAB) * (1 + .11*zp), .6*interp(edad, W_TAB)).round(2)
    zt = .6*zp + rng.normal(0,.7,N)
    talla = (interp(edad, H_TAB) * (1 + .045*zt)).round(1)
    desnutricion = (zp < -2).astype(int)
    kasai = ((dx=="atresia_biliar") & (rng.random(N) < .9)).astype(int)

    bili = ln(1,1)*0 + by_dx(P([11,7,1.5,14,.7,4,5])) * np.exp(rng.normal(0,.6,N))
    alb = np.clip(by_dx(P([3.1,3.4,3.6,2.9,3.9,3.1,3.2])) + rng.normal(0,.45,N), 1.6, 5.0)
    inr = by_dx(P([1.35,1.2,1.3,3.0,1.05,1.5,1.4])) * np.exp(rng.normal(0,1,N)*np.where(fha==1,.35,.25))
    inr = np.maximum(inr, .85)
    plt_ = by_dx(P([140,220,200,110,380,110,120])) * np.exp(rng.normal(0,.45,N))
    ast = by_dx(P([230,150,120,1800,55,110,140])) * np.exp(rng.normal(0,.6,N))
    alt = ast * np.exp(rng.normal(np.where(fha==1,.15,-.15),.3,N))
    ggt = by_dx(P([450,80,90,120,70,200,250])) * np.exp(rng.normal(0,.7,N))
    neut = np.where(fha==1,6,4.0) * np.exp(rng.normal(0,.45,N))
    linf = np.select([edad<12, edad<36, edad<96],[6.5,4.5,3.0],2.2) * np.exp(rng.normal(0,.4,N)) * np.where(fha==1,.7,1)
    hrs = (fha==1) & (rng.random(N) < .25)
    creat = (0.20 + 0.0035*edad) * np.exp(rng.normal(0,.2,N)) * np.where(hrs,1.8,1) * np.where(retx==1,1.15,1)
    hb = np.clip(rng.normal(10.2,1.4,N), 6.5, 15); na = np.round(rng.normal(np.where(fha==1,134,137),4,N))
    hosp = B(by_dx(P([.25,.15,.15,.95,.15,.35,.40])))
    ucip_pre = np.where(fha==1, B(.65), B(.03 + .08*hosp))
    vm_pre = np.where(fha==1, B(.30), B(.02)) * np.where(fha==1, 1, 1)
    vm_pre = np.where(vm_pre==1, 1, 0); ucip_pre = np.maximum(ucip_pre, vm_pre)
    vaso_pre = np.where(fha==1, B(.12), B(.01)) * ucip_pre
    dial_pre = np.where(fha==1, B(.08), B(.005))
    ascitis = np.where(cronica, rng.choice(["no","leve","moderada"], N, p=[.5,.35,.15]),
              np.where(fha==1, rng.choice(["no","leve","moderada"], N, p=[.8,.15,.05]), "no"))
    enceph = np.where(fha==1, rng.choice([0,1,2,3,4], N, p=[.3,.25,.25,.15,.05]),
             rng.choice([0,1], N, p=[.95,.05]))
    peld = 10*(.480*np.log(np.maximum(bili,1)) + 1.857*np.log(np.maximum(inr,1)) - .687*np.log(alb)
               + .436*(edad<12) + .667*(zp<-2))
    peld = np.where(edad < 144, peld, np.nan)
    meld = 10*(.957*np.log(np.maximum(creat,1)) + .378*np.log(np.maximum(bili,1)) + 1.12*np.log(np.maximum(inr,1))) + 6.43

    # ------------------------------------------------------------ donante / injerto
    p_vivo = np.where(edad < 24, .32, .12) * np.where(fha==1, .5, 1)
    u = rng.random(N)
    tipo_don = np.where(u < p_vivo, "vivo", np.where(rng.random(N) < .15, "cadaver_asistolia", "cadaver_muerte_encefalica"))
    vivo = tipo_don=="vivo"
    tipo_inj = np.empty(N, object)
    for i in range(N):
        w = peso[i]
        if vivo[i]:
            tipo_inj[i] = ("segmento_lateral_izq" if rng.random()<.85 else "lobulo_izq") if w < 20 else \
                          ("lobulo_izq" if rng.random()<.6 else "lobulo_der")
        else:
            r = rng.random()
            if w < 15:   tipo_inj[i] = "split" if r<.55 else ("reducido" if r<.80 else "entero")
            elif w < 30: tipo_inj[i] = "split" if r<.30 else "entero"
            else:        tipo_inj[i] = "entero" if r<.95 else "split"
    edad_rec_y = edad/12
    edad_don = np.where(vivo, np.clip(rng.normal(33,6,N),20,55),
               np.where((tipo_inj=="entero") & (peso<40), np.clip(edad_rec_y + rng.normal(1,3,N), .3, 18),
               np.where(tipo_don=="cadaver_asistolia", np.clip(rng.normal(40,12,N),15,65), np.clip(rng.normal(26,10,N),12,60))))
    sexo_don = np.where(rng.random(N)<.5,"M","F")
    peso_don = np.where(edad_don<18, interp(edad_don*12, W_TAB)*np.exp(rng.normal(0,.12,N)), np.clip(rng.normal(72,12,N),45,115))
    talla_don = np.where(edad_don<18, interp(edad_don*12, H_TAB)*(1+.04*rng.normal(0,1,N)), rng.normal(np.where(sexo_don=="M",176,164),7,N))
    peso_inj = np.select([tipo_inj=="entero", np.isin(tipo_inj,["segmento_lateral_izq","split"]), tipo_inj=="reducido",
                          tipo_inj=="lobulo_izq"],
                         [peso_don*1000*.025*np.exp(rng.normal(0,.12,N)), 260*np.exp(rng.normal(0,.2,N)),
                          320*np.exp(rng.normal(0,.2,N)), 420*np.exp(rng.normal(0,.18,N))], 800*np.exp(rng.normal(0,.15,N)))
    grwr = peso_inj / (peso*1000) * 100
    p_macro = expit(-3.2 + .05*(edad_don-30))
    def p_est(pm):
        p = np.array([.62 - 2*pm, .25, .10 + pm, pm]); p = np.clip(p, .01, None); return p / p.sum()
    est = np.array([rng.choice(["ninguna","microvesicular","macro_<30%","macro_>=30%"], p=p_est(pm)) for pm in p_macro])
    macro = np.isin(est, ["macro_<30%","macro_>=30%"]).astype(int) + (est=="macro_>=30%")
    abo_inc = ((vivo & (edad<24) & (rng.random(N)<.08)) | (rng.random(N)<.01)).astype(int)
    cmv_d = rng.random(N)<.55; cmv_r = rng.random(N)<np.where(edad<12,.25,.40)
    ebv_d = rng.random(N)<np.where(edad_don<18,.5,.9); ebv_r = rng.random(N)<np.where(edad<24,.2,.55)
    def sero(d, r): return np.where(d, "D+", "D-").astype(object) + "/" + np.where(r, "R+", "R-")

    # ------------------------------------------------------------ intraoperatorio
    cit = np.where(vivo, ln(75,.3), np.where(tipo_don=="cadaver_asistolia", ln(380,.25), ln(450,.25)))
    cit = cit + np.where(np.isin(tipo_inj,["split","reducido"]) & ~vivo, 60, 0)
    wit = np.clip(rng.normal(42,10,N),20,90); anhep = np.clip(rng.normal(62,15,N),25,150)
    rep_art = np.clip(rng.normal(70,20,N),20,180)
    dif_oculta = rng.normal(0,1,N)
    sd_tot = .8*retx + .4*kasai + .3*zs(-np.log(plt_)) + .3*zs(np.log(inr)) + .6*dif_oculta
    duracion = np.clip(400 + 50*retx + 40*kasai + 20*vivo + 35*sd_tot + rng.normal(0,55,N), 240, 900)
    sangrado = np.clip(np.exp(np.log(35) + .35*sd_tot + rng.normal(0,.45,N)), 3, 600)
    ch = sangrado*.6*np.exp(rng.normal(0,.25,N))
    pfc = .4*sangrado*np.exp(rng.normal(0,.4,N))*np.where(inr>2,1.5,1)
    plq_tx = np.where(rng.random(N) < expit(-1 + 1.2*(plt_<80)), 10*np.exp(rng.normal(0,.3,N)), 0)
    fib_tx = np.where(rng.random(N)<.4, 50*np.exp(rng.normal(0,.3,N)), 0)
    crist = np.clip(rng.normal(60,20,N) + .2*sangrado, 10, 250); alb5 = np.clip(rng.normal(20,10,N),0,80)
    F_raw = (.9*fha + .5*ucip_pre + .6*vm_pre + .3*hosp + .25*zs(np.nan_to_num(meld)) + .4*desnutricion
             + .4*(edad<6) + .3*zs(np.log(creat)) + .5*retx + .5*dial_pre + rng.normal(0,.5,N))
    F = zs(F_raw)
    diur_iq = np.exp(np.log(1.5) - .3*F + rng.normal(0,.4,N))
    balance_iq = crist + alb5 + ch + pfc - sangrado - diur_iq*duracion/60
    prs = (rng.random(N) < expit(-1.8 + .6*zs(np.log(cit)) + .5*macro + .4*(tipo_don=="cadaver_asistolia"))).astype(int)
    S = zs(.5*zs(np.log(sangrado)) + .3*zs(duracion) + .4*retx + rng.normal(0,.6,N))
    G = zs(.45*zs(np.log(cit)) + .3*zs(edad_don) + .4*macro + .3*(tipo_don=="cadaver_asistolia") + .35*prs
           + .3*(grwr<.8) + .25*(grwr>4.5) + rng.normal(0,.85,N))
    lact_iq = np.exp(np.log(3.0) + .15*zs(np.log(cit)) + .2*prs + .15*zs(np.log(sangrado)) + .15*F + .2*G + rng.normal(0,.3,N))
    vis_iq = np.maximum(0, 8 + 6*prs + 3*zs(np.log(sangrado)) + 3*F + rng.normal(0,5,N)).round()
    temp_iq = np.clip(rng.normal(35.8,.55,N) - .25*zs(np.log(sangrado)), 33.5, 37.5)
    H = rng.normal(0,1,N)   # factor latente NO observable (complicaciones tardías)

    # ------------------------------------------------------------ eventos precoces
    small_inj = np.isin(tipo_inj, ["segmento_lateral_izq","split","reducido"])
    pnf = (rng.random(N) < expit(-5.6 + 1.6*G)).astype(int)
    hat = (rng.random(N) < expit(-4.3 + .9*(peso<10) + .5*small_inj + .4*G)).astype(int)
    hat_h = np.where(rng.random(N)<.45, rng.uniform(6,48,N), rng.uniform(52,14*24,N))
    pvt = (rng.random(N) < expit(-3.9 + .8*((dx=="atresia_biliar")&(peso<10)) + .3*S)).astype(int)
    pvt_h = np.where(rng.random(N)<.35, rng.uniform(6,48,N), rng.uniform(52,14*24,N))
    A = .5*F + .4*S + .3*G + .25*zs(np.log(creat)) + rng.normal(0,.7,N)

    # ------------------------------------------------------------ series horarias 0-48 h
    hours = np.arange(0, 49)
    hr_norm = np.select([edad<6, edad<12, edad<36, edad<96],[140,130,115,100],85)
    map_norm = np.select([edad<6, edad<12, edad<36, edad<96],[50,55,62,70],78)
    sev0 = .55*F + .5*G + .45*S + 1.5*pnf + rng.normal(0,.4,N)
    s0 = softplus(sev0 + .5)
    k = np.clip(.07 - .025*G - .015*F, .01, .15)
    extub_h = np.exp(np.log(12) + .55*(s0-s0.mean()) + .35*F + .3*S + rng.normal(0,.7,N))
    extub_h = np.where(extub_h < 2.5, 0, extub_h)  # extubación en quirófano
    extub_h = np.where(pnf==1, np.maximum(extub_h, 72), extub_h)
    pvc_disp = rng.random(N) < .7
    series = []; vis_mean48 = np.zeros(N)
    for i in range(N):
        early_hat = hat[i] and hat_h[i] <= 48
        sev = s0[i]*np.exp(-k[i]*hours) + 1.2*pnf[i]*hours/48 + 1.0*early_hat*(hours>=hat_h[i])
        ar = np.zeros(len(hours)); e = rng.normal(0,1,len(hours))
        for t in range(1,len(hours)): ar[t] = .7*ar[t-1] + e[t]
        vis = np.maximum(0, (2 + 6*s0[i] + 5*prs[i] + 3*rng.normal())*np.exp(-np.clip(.06-.02*G[i]-.01*F[i],.008,.12)*hours)
                         + 10*pnf[i]*hours/48 + 6*early_hat*(hours>=hat_h[i]))
        vis = np.where(vis < 2.5, 0, vis)
        dop = np.minimum(vis, 7.5); r = vis - dop
        use_nor = rng.random() < .35
        adr = np.where(use_nor, 0, r/100); nor = np.where(use_nor, r/100, 0)
        milr = np.where((rng.random() < .08) & (vis > 0), .4, 0) * np.ones_like(hours)
        vm = (hours < extub_h[i]).astype(int)
        post = np.where(vm==1, "VM", np.where(hours - extub_h[i] < (12 if rng.random()<.5 else 0), "OAF", "gafas_nasales"))
        post = np.where((vm==0) & (hours - extub_h[i] > 30) & (rng.random(len(hours)) < .5), "aire_ambiente", post)
        fio2 = np.where(vm==1, np.clip(.30 + .06*sev + rng.normal(0,.03,len(hours)), .21, 1),
               np.where(post=="OAF", .35, np.where(post=="gafas_nasales", .28, .21)))
        diur = np.clip(np.exp(np.log(2.2) - .35*sev - .25*max(A[i],0)*hours/48 + rng.normal(0,.35,len(hours))), .05, 8)
        aporte = np.clip(4 + 1*sev + rng.normal(0,.5,len(hours)), 1.5, 12)
        dren = np.exp(np.log(1.0) + .3*S[i] + rng.normal(0,.4,len(hours)))
        bal = np.cumsum(aporte - diur - dren)
        vis_mean48[i] = vis.mean()
        series.append(pd.DataFrame({
            "id_episodio": i, "hora": hours,
            "fc_lpm": np.round(hr_norm[i] + 8*sev + 6*ar),
            "pam_mmhg": np.round(map_norm[i] - 4*sev + 4*ar*.8 + rng.normal(0,2,len(hours))),
            "sato2_pct": np.round(np.clip(98 - 1.2*sev + rng.normal(0,1.2,len(hours)), 80, 100)),
            "temp_c": np.round(36.7 + .25*sev + rng.normal(0,.3,len(hours)), 1),
            "pvc_mmhg": np.round(8 + 1.5*sev + rng.normal(0,2,len(hours))) if pvc_disp[i] else np.nan,
            "dopamina_mcgkgmin": np.round(dop,1), "adrenalina_mcgkgmin": np.round(adr,3),
            "noradrenalina_mcgkgmin": np.round(nor,3), "milrinona_mcgkgmin": milr,
            "soporte_respiratorio": post, "fio2": np.round(fio2,2),
            "peep_cmh2o": np.where(vm==1, np.round(5 + (sev>1.2)*1 + (sev>2.2)*1), np.nan),
            "pip_cmh2o": np.where(vm==1, np.round(18 + 2*sev + rng.normal(0,1.5,len(hours))), np.nan),
            "pmedia_cmh2o": np.where(vm==1, np.round(9 + 1.5*sev + rng.normal(0,1,len(hours)),1), np.nan),
            "vt_mlkg": np.where(vm==1, np.round(np.clip(rng.normal(7,1,len(hours)),4,10),1), np.nan),
            "diuresis_mlkgh": np.round(diur,2), "aporte_liquidos_mlkgh": np.round(aporte,2),
            "drenajes_mlkgh": np.round(dren,2), "balance_acumulado_mlkg": np.round(bal,1),
        }))
    series = pd.concat(series, ignore_index=True)

    # ------------------------------------------------------------ laboratorio 0-48 h (formato largo)
    labs = []
    def add(i, h, p, v, u):
        labs.append((i, h, p, v, u))
    gas_h = [0,2,4,6,9,12,18,24,30,36,42,48]; liver_h = [0,6,12,24,36,48]
    for i in range(N):
        early_hat = hat[i] and hat_h[i] <= 48
        kl = np.clip(.12 - .05*G[i], .02, .3)
        ast_pk = np.exp(np.log(450) + .9*G[i] + 1.8*pnf[i] + rng.normal(0,.45))
        inr0 = 1.7 + .25*G[i] + .15*(inr[i]-1.3) + rng.normal(0,.12)
        kinr = np.clip(.04 - .02*G[i], 0, .1)
        bil0 = max(.5*bili[i], .8) + .5*max(G[i],0)
        cr_base = creat[i]*np.exp(rng.normal(0,.1)); aki_amp = max(0, .6*A[i])
        for h in gas_h:
            if s0[i] < np.median(s0) and h in (30,42) and rng.random() < .6:  # MNAR: menos analíticas en estables
                continue
            sev = s0[i]*np.exp(-k[i]*h) + 1.2*pnf[i]*h/48 + 1.0*early_hat*(h>=hat_h[i])
            lac = (1.0 + (.8 + 1.2*s0[i] + .6*max(G[i],0))*np.exp(-kl*h) + 2.5*pnf[i]*h/48 + 1.5*early_hat*(h>=hat_h[i])) * np.exp(rng.normal(0,.1))
            add(i,h,"lactato",round(lac,1),"mmol/L")
            add(i,h,"ph",round(7.40 - .03*(lac-1.5) + rng.normal(0,.03),2),"")
            add(i,h,"exceso_bases",round(-.9*(lac-1.5) + rng.normal(0,1.5),1),"mmol/L")
            add(i,h,"glucosa",round(max(35, 125 + 15*sev - 50*pnf[i]*h/48 + rng.normal(0,25))),"mg/dL")
            if h < extub_h[i]:
                add(i,h,"pao2_fio2",round(np.clip(380 - 55*sev + rng.normal(0,40), 70, 520)),"mmHg")
            if h in (0,6,12,24,36,48):
                add(i,h,"sodio",round(rng.normal(138,3.5)),"mmol/L"); add(i,h,"potasio",round(rng.normal(3.9,.5),1),"mmol/L")
                add(i,h,"calcio_ionico",round(rng.normal(1.15,.09),2),"mmol/L")
        for h in liver_h:
            f = (.6 + .4*h/12) if h <= 12 else (np.exp(-(h-12)*np.log(2)/18) if not pnf[i] else 1.1)
            astv = ast_pk*f*np.exp(rng.normal(0,.08)); altv = .8*ast_pk*((.4+.6*h/24) if h<=24 else np.exp(-(h-24)*np.log(2)/36))*np.exp(rng.normal(0,.08))
            inrv = 1.15 + (inr0-1.15)*np.exp(-kinr*h) + .9*pnf[i]*h/48 + rng.normal(0,.05)
            add(i,h,"ast",round(astv),"U/L"); add(i,h,"alt",round(altv),"U/L")
            add(i,h,"bilirrubina_total",round(bil0*(1 + .004*h*max(G[i],0)) * np.exp(rng.normal(0,.08)),2),"mg/dL")
            add(i,h,"inr",round(max(inrv,.9),2),"")
            add(i,h,"fibrinogeno",round(max(60, 180 - 20*G[i] + 2*h + rng.normal(0,30))),"mg/dL")
            add(i,h,"albumina",round(np.clip(rng.normal(3.0,.4),1.8,4.5),1),"g/dL")
            add(i,h,"plaquetas",round(max(15, .6*plt_[i] - .3*h + rng.normal(0,15))),"x10^9/L")
            add(i,h,"hemoglobina",round(np.clip(rng.normal(10,1),6.5,14),1),"g/dL")
            add(i,h,"leucocitos",round(max(1, rng.normal(11,3.5) + 1.5*S[i]),1),"x10^9/L")
            add(i,h,"neutrofilos",round(max(.5, rng.normal(8.5,2.8) + 1.2*S[i]),1),"x10^9/L")
            add(i,h,"linfocitos",round(max(.1, .3*linf[i]*np.exp(rng.normal(0,.3))),2),"x10^9/L")
            add(i,h,"pcr",round(max(1, (15 + 1.3*h)*np.exp(.25*S[i] + rng.normal(0,.3)))),"mg/L")
            add(i,h,"creatinina",round(cr_base*(1 + aki_amp*h/48)*np.exp(rng.normal(0,.06)),2),"mg/dL")
            add(i,h,"urea",round(max(5, rng.normal(30,8) + 10*aki_amp*h/48)),"mg/dL")
            add(i,h,"magnesio",round(rng.normal(1.9,.25),2),"mg/dL"); add(i,h,"fosforo",round(rng.normal(4.2,1.0),1),"mg/dL")
            if rng.random() < .30: add(i,h,"factor_v",round(np.clip(60 - 15*G[i] + rng.normal(0,15),5,150)),"%")
            if rng.random() < .40: add(i,h,"amonio",round(max(10, 40 + 50*pnf[i] + rng.normal(0,12))),"umol/L")
            if h in (12,36) and rng.random() < .6: add(i,h,"procalcitonina",round(2*np.exp(.4*S[i] + rng.normal(0,.6)),2),"ng/mL")
            if rng.random() < .15: add(i,h,"cistatina_c",round(.9*(1+aki_amp*h/48)*np.exp(rng.normal(0,.1)),2),"mg/L")
        for h in (24,48):
            if rng.random() < .75: add(i,h,"tacrolimus_valle",round(max(1, rng.normal(6,3) + 1.5*max(A[i],0))),"ng/mL")
    labs = pd.DataFrame(labs, columns=["id_episodio","hora","parametro","valor","unidad"])

    # ------------------------------------------------------------ Doppler (6, 24 y a veces 48 h)
    dop_rows = []
    for i in range(N):
        for h in ([6,24,48] if rng.random()<.5 else [6,24]):
            hat_now = hat[i] and hat_h[i] <= h; pvt_now = pvt[i] and pvt_h[i] <= h
            hat_late = hat[i] and hat_h[i] > 48
            ir = np.nan if hat_now else np.clip(rng.normal(.48 if hat_late else .66, .08), .3, .95)
            vpa = np.nan if hat_now else round(np.clip(rng.normal(55 if hat_late else 75, 20), 15, 180))
            vport = 0 if pvt_now else round(np.clip(rng.normal(28 if (pvt[i] and not pvt_now) else 38, 10), 8, 90))
            flujo_a = "ausente" if hat_now else ("disminuido" if ir < .5 else "normal")
            flujo_p = "ausente" if pvt_now else "hepatopeto"
            coleccion = int(rng.random() < .08 + .05*S[i])
            concl = "sospecha_trombosis_arterial" if hat_now else ("sospecha_trombosis_portal" if pvt_now else
                    ("alterado_no_concluyente" if (ir < .5 or coleccion) else "normal"))
            dop_rows.append((i,h,flujo_a, round(ir,2) if ir==ir else np.nan, vpa, flujo_p, vport, coleccion, concl))
    doppler = pd.DataFrame(dop_rows, columns=["id_episodio","hora","flujo_arterial","ir_arterial","vel_pico_arterial_cms",
                                              "flujo_portal","vel_portal_cms","coleccion_perihepatica","conclusion"])

    # ------------------------------------------------------------ resultados (después del ingreso)
    fuga = (rng.random(N) < expit(-2.7 + .5*small_inj + .3*S)).astype(int); fuga_d = rng.uniform(4,12,N)
    sepsis = (rng.random(N) < expit(-3.5 + .5*F + .4*S + .3*H + .8*fuga)).astype(int); sepsis_d = rng.uniform(3,20,N)
    sangr_reint = (rng.random(N) < expit(-2.9 + .5*S + .3*G)).astype(int); sangr_d = rng.uniform(.3,3,N)
    reint = ((sangr_reint==1) | (hat & (rng.random(N)<.8)) | (pvt & (rng.random(N)<.6)) | (fuga & (rng.random(N)<.9))).astype(int)
    reint_d = np.vstack([np.where(sangr_reint==1, sangr_d, np.nan), np.where(hat==1, hat_h/24 + .2, np.nan),
                                   np.where(pvt==1, pvt_h/24 + .3, np.nan), np.where(fuga==1, fuga_d + .5, np.nan)])
    reint_d = np.min(np.where(np.isnan(reint_d), np.inf, reint_d), axis=0)
    reint_d = np.where(reint==1, reint_d, np.nan)
    A_tot = A + .5*H + 1.0*sepsis
    kdigo = np.digitize(A_tot + rng.normal(0,.3,N), [0.2, 1.0, 1.9])
    trrc = ((kdigo==3) & (rng.random(N) < .55)).astype(int)
    retx_30 = ((pnf==1) & (rng.random(N)<.7)) | ((hat==1) & (rng.random(N)<.35))
    retx_30 = retx_30.astype(int)
    p_death = expit(-4.5 + .9*F + 1.4*sepsis + 2.6*pnf*(1-retx_30) + .8*hat + .5*H)
    muerte_ucip = (rng.random(N) < p_death).astype(int)
    reintub = (rng.random(N) < expit(-2.6 + .4*F + 1.2*sepsis)).astype(int)
    vm_h = extub_h + reintub*np.exp(np.log(72) + rng.normal(0,.6,N)) + 96*sepsis*(rng.random(N)<.5)
    los = np.exp(np.log(3.2) + .28*F + .30*G + .20*S + .35*np.log(vm_h/24 + 1) + .5*hat + .3*pvt + .45*fuga + .7*sepsis
                 + .5*(kdigo==3) + .25*reint + .8*pnf + .25*H + rng.normal(0,.3,N))
    los = np.clip(np.maximum(los, vm_h/24 + .5), .5, 120)
    vm_h = np.minimum(vm_h, los*24)
    death_d = np.where(muerte_ucip==1, np.clip(los*rng.uniform(.4,1,N), .5, None), np.nan)
    los = np.where(muerte_ucip==1, death_d, los)
    vm_h = np.where(muerte_ucip==1, np.maximum(np.minimum(vm_h, death_d*24), np.minimum(death_d*24, 48)), vm_h)
    retx_d = np.where(retx_30==1, np.where(pnf==1, rng.uniform(1.5,4,N), hat_h/24 + rng.uniform(.5,3,N)), np.nan)
    gf90 = ((retx_30==1) | (muerte_ucip==1)&((pnf==1)|(hat==1)) | (rng.random(N)<.01)).astype(int)
    los_hosp = los + np.exp(np.log(16) + .2*F + .3*fuga + .3*sepsis + rng.normal(0,.35,N))
    muerte_hosp = np.maximum(muerte_ucip, (rng.random(N) < expit(-5.5 + .6*F + .8*sepsis)).astype(int))
    reingreso = ((muerte_ucip==0) & (rng.random(N) < expit(-2.9 + .3*F + .5*fuga))).astype(int)
    rechazo = (rng.random(N) < expit(-1.4 - .02*edad/12)).astype(int)
    aki_d = np.where(kdigo>=3, rng.uniform(1,6,N), np.nan)

    # ------------------------------------------------------------ montar tablas
    ids = np.array([f"EP{j+1:04d}" for j in range(N)])
    pid = np.array([f"PAC{j+1:04d}" for j in range(N)])
    # retrasplantes de pacientes ya trasplantados dentro de la cohorte (mismo id_paciente)
    for j in np.where(retx==1)[0]:
        cand = [c for c in range(j) if sexo[c]==sexo[j] and retx[c]==0 and
                edad[c] + (fecha[j]-fecha[c]).astype(int)/30.44 <= edad[j] + 1 and pid[c]==f"PAC{c+1:04d}"]
        if cand and rng.random() < .5:
            pid[j] = pid[rng.choice(cand)]
    epi = pd.DataFrame({
        "id_episodio": ids, "id_paciente": pid, "fecha_trasplante": fecha.astype(str),
        "edad_meses": edad, "sexo": sexo, "peso_kg": peso, "talla_cm": talla,
        "diagnostico": dx, "kasai_previo": kasai, "retrasplante": retx,
        "hospitalizado_pre": hosp, "ucip_pre": ucip_pre, "vm_pre": vm_pre, "vasoactivos_pre": vaso_pre,
        "dialisis_pre": dial_pre, "ascitis": ascitis, "encefalopatia_grado": enceph,
        "bilirrubina_pre_mgdl": bili.round(2), "albumina_pre_gdl": alb.round(1), "inr_pre": inr.round(2),
        "creatinina_pre_mgdl": creat.round(2), "ast_pre_ul": ast.round(), "alt_pre_ul": alt.round(), "ggt_pre_ul": ggt.round(),
        "plaquetas_pre_10e9l": plt_.round(), "neutrofilos_pre_10e9l": neut.round(2), "linfocitos_pre_10e9l": linf.round(2),
        "hemoglobina_pre_gdl": hb.round(1), "sodio_pre_mmoll": na,
        "peld": np.round(peld,1), "meld": np.round(meld,1),
        "tipo_donante": tipo_don, "tipo_injerto": tipo_inj, "edad_donante_anos": edad_don.round(1), "sexo_donante": sexo_don,
        "peso_donante_kg": peso_don.round(1), "talla_donante_cm": talla_don.round(), "peso_injerto_g": peso_inj.round(),
        "grwr_pct": grwr.round(2), "esteatosis_injerto": est, "abo_incompatible": abo_inc,
        "serologia_cmv": sero(cmv_d, cmv_r), "serologia_veb": sero(ebv_d, ebv_r),
        "isquemia_fria_min": cit.round(), "isquemia_caliente_min": wit.round(), "fase_anhepatica_min": anhep.round(),
        "reperfusion_portal_a_arterial_min": rep_art.round(), "duracion_cirugia_min": duracion.round(),
        "sangrado_mlkg": sangrado.round(1), "concentrado_hematies_mlkg": ch.round(1), "plasma_mlkg": pfc.round(1),
        "plaquetas_tx_mlkg": plq_tx.round(1), "fibrinogeno_tx_mgkg": fib_tx.round(), "cristaloides_mlkg": crist.round(1),
        "albumina5_mlkg": alb5.round(1), "balance_intraop_mlkg": balance_iq.round(1), "diuresis_intraop_mlkgh": diur_iq.round(2),
        "lactato_max_intraop_mmoll": lact_iq.round(1), "vis_max_intraop": vis_iq, "sindrome_postreperfusion": prs,
        "temp_min_intraop_c": temp_iq.round(1), "extubacion_en_quirofano": (extub_h==0).astype(int),
    })
    res = pd.DataFrame({
        "id_episodio": ids,
        "estancia_ucip_dias": np.round(los,1), "estancia_hospital_dias": np.round(np.maximum(los_hosp, los),1),
        "horas_vm_total": np.round(vm_h), "reintubacion": reintub,
        "muerte_ucip": muerte_ucip, "dia_muerte_ucip": np.round(death_d,1), "muerte_hospitalaria": muerte_hosp,
        "disfuncion_primaria_injerto": pnf,
        "trombosis_arteria_hepatica": hat, "dia_trombosis_arterial": np.where(hat==1, np.round(hat_h/24,1), np.nan),
        "trombosis_portal": pvt, "dia_trombosis_portal": np.where(pvt==1, np.round(pvt_h/24,1), np.nan),
        "fuga_biliar": fuga, "dia_fuga_biliar": np.where(fuga==1, np.round(fuga_d,1), np.nan),
        "shock_septico": sepsis, "dia_shock_septico": np.where(sepsis==1, np.round(sepsis_d,1), np.nan),
        "reintervencion_no_programada": reint, "dia_reintervencion": np.round(reint_d,1),
        "kdigo_max": kdigo, "dia_kdigo3": np.round(aki_d,1), "trrc": trrc,
        "retrasplante_30d": retx_30, "dia_retrasplante": np.round(retx_d,1),
        "perdida_injerto_90d": gf90, "rechazo_agudo_30d": rechazo, "reingreso_ucip_30d": reingreso,
    })
    # Las complicaciones que ocurrirían tras la muerte o el alta de UCIP no se registran en UCIP
    for ev, d in [("trombosis_arteria_hepatica","dia_trombosis_arterial"),("trombosis_portal","dia_trombosis_portal"),
                  ("fuga_biliar","dia_fuga_biliar"),("shock_septico","dia_shock_septico"),
                  ("reintervencion_no_programada","dia_reintervencion")]:
        post_death = (res["muerte_ucip"]==1) & (res[d] > res["dia_muerte_ucip"])
        res.loc[post_death, [ev]] = 0; res.loc[post_death, [d]] = np.nan
    res["estancia_prolongada_7d"] = ((res.estancia_ucip_dias > 7) | (res.muerte_ucip==1)).astype(int)
    comp_days = np.vstack([
        res.dia_muerte_ucip, res.dia_retrasplante, res.dia_reintervencion, res.dia_trombosis_arterial,
        res.dia_trombosis_portal, res.dia_shock_septico, res.dia_kdigo3,
        np.where(res.horas_vm_total > 168, 7.0, np.nan)]).astype(float)
    comp_days = np.where(comp_days <= 30, comp_days, np.nan)
    res["evolucion_desfavorable_30d"] = (~np.all(np.isnan(comp_days), axis=0)).astype(int)
    res["dia_primer_evento_compuesto"] = np.round(np.min(np.where(np.isnan(comp_days), np.inf, comp_days), axis=0), 1)
    res.loc[res.evolucion_desfavorable_30d==0, "dia_primer_evento_compuesto"] = np.nan

    series.insert(0, "id_episodio", ids[series.pop("id_episodio")])
    labs["id_episodio"] = ids[labs["id_episodio"]]; doppler["id_episodio"] = ids[doppler["id_episodio"]]
    latentes = pd.DataFrame({"id_episodio": ids, "F_fragilidad": F, "G_lesion_injerto": G, "S_complejidad_quirurgica": S,
                             "A_riesgo_renal": A, "H_no_observable": H})
    return epi, series, labs, doppler, res, latentes, rng

def ensuciar(epi, series, labs, doppler, rng):
    """Introduce problemas de calidad realistas para la fase de limpieza (documentados en el README)."""
    epi = epi.copy(); series = series.copy(); labs = labs.copy()
    n = len(epi)
    # 1) Datos faltantes
    for col, p in [("talla_donante_cm",.15),("esteatosis_injerto",.20),("isquemia_fria_min",.04),("isquemia_caliente_min",.10),
                   ("fase_anhepatica_min",.12),("reperfusion_portal_a_arterial_min",.18),("ggt_pre_ul",.06),
                   ("lactato_max_intraop_mmoll",.07),("diuresis_intraop_mlkgh",.10),("temp_min_intraop_c",.08)]:
        epi.loc[rng.random(n) < p, col] = np.nan
    mask = rng.random(len(series)) < .03
    series.loc[mask, ["fc_lpm","pam_mmhg","sato2_pct","temp_c"]] = np.nan
    # 2) Artefactos de monitorización y errores de registro
    k_ = lambda f: max(2, int(round(f*len(series))))
    idx = rng.choice(len(series), k_(.0025), replace=False); series.loc[idx, "sato2_pct"] = 0
    idx = rng.choice(len(series), k_(.001), replace=False); series.loc[idx, "fc_lpm"] = rng.choice([0, 400, 999], len(idx))
    idx = rng.choice(len(series), k_(.0012), replace=False); series.loc[idx, "temp_c"] = (series.loc[idx, "temp_c"]/10).round(2)
    idx = rng.choice(len(series), k_(.0008), replace=False); series.loc[idx, "pam_mmhg"] = -1
    # 3) Unidades mezcladas
    m = (labs.parametro=="creatinina") & (rng.random(len(labs)) < .04)
    labs.loc[m, "valor"] = (labs.loc[m, "valor"]*88.4).round(0); labs.loc[m, "unidad"] = "umol/L"
    m = (labs.parametro=="bilirrubina_total") & (rng.random(len(labs)) < .03)
    labs.loc[m, "valor"] = (labs.loc[m, "valor"]*17.1).round(0); labs.loc[m, "unidad"] = "umol/L"
    idx = rng.choice(n, max(2, round(.012*n)), replace=False); epi.loc[idx, "peso_kg"] = (epi.loc[idx, "peso_kg"]*1000).round()
    # 4) Categorías inconsistentes
    idx = rng.choice(n, max(2, round(.024*n)), replace=False); epi.loc[idx, "sexo"] = epi.loc[idx, "sexo"].map({"F":"Mujer","M":"varon"})
    idx = rng.choice(n, max(2, round(.02*n)), replace=False); epi.loc[idx, "tipo_donante"] = epi.loc[idx, "tipo_donante"].str.upper() + " "
    # 5) Duplicados
    epi = pd.concat([epi, epi.sample(max(2, round(.01*n)), random_state=int(rng.integers(1e9)))], ignore_index=True)
    labs = pd.concat([labs, labs.sample(frac=.01, random_state=int(rng.integers(1e9)))], ignore_index=True)
    labs = labs.sort_values(["id_episodio","hora","parametro"], kind="stable").reset_index(drop=True)
    return epi, series, labs, doppler

def guardar(out=OUT, N=N, SEED=SEED):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    epi, series, labs, doppler, res, lat, rng = generar(N, SEED)
    epi_s, series_s, labs_s, dop_s = ensuciar(epi, series, labs, doppler, rng)
    epi_s.to_csv(out/"episodios.csv", index=False)
    series_s.to_csv(out/"series_ucip_0_48h.csv", index=False)
    labs_s.to_csv(out/"laboratorio_0_48h.csv", index=False)
    dop_s.to_csv(out/"doppler_0_48h.csv", index=False)
    res.to_csv(out/"resultados.csv", index=False)
    return epi, series, labs, doppler, res, lat, epi_s, series_s, labs_s

if __name__ == "__main__":
    guardar()
    print("Cohorte sintética guardada en", OUT.resolve())
