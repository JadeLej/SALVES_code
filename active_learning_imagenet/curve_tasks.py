import os
import sys

D = os.environ.get("SALVES_DATA", ".")
F = {"vits14": f"{D}/imagenet_features",
     **{k: f"{D}/imagenet_features_{k}" for k in ("dinov2_vitb14", "dinov2_vitl14", "dino_resnet50")}}
MAIN = "--pool-per-class 100 --per-class 1 2 3 4 5 6 7 8 9 10 --C 1"
CD = "--classes 500 1000"
AL = "python3 inet_curve_al.py"


def al(method, seeds, tag, bb="vits14", extra=""):
    return [f"{AL} --method {method} --seed {s} --tag {tag} --features {F[bb]} {extra}".strip()
            for s in seeds]


T = [("corpus classes 0-499", [f"{AL} --method corpus_v2 --classes 0 500 --corpus "
                               f"results/inet_corpus_v2_c0.npz --features {F['vits14']}"]),
     ("corpus classes 500-999", [f"{AL} --method corpus_v2 {CD} --corpus "
                                 f"results/inet_corpus_v2_c500.npz --features {F['vits14']}"]),
     ("disjoint trl, value model from classes 0-499",
      al("trl_mlp", range(10), "main_c500_xfer", extra=f"{MAIN} {CD} --corpus results/inet_corpus_v2_c0.npz")),
     ("disjoint trl, value model from classes 500-999",
      al("trl_mlp", range(10), "main_c500_own", extra=f"{MAIN} {CD} --corpus results/inet_corpus_v2_c500.npz"))]
for m in ["random", "typiclust", "probcover"]:
    T.append((f"disjoint {m}", al(m, range(10), "main_c500", extra=f"{MAIN} {CD}")))
for m in ["random", "margin", "badge", "typiclust", "trl_mlp", "least_conf", "probcover",
          "cluster_margin", "trl_mlp7", "trl_settf", "trl_gnn", "trl_tf", "trl_cnn"]:
    T.append((f"full curve seeds 2-4: {m}",
              al(m, [2, 3, 4], "vits14", extra=f"--thumbs {D}/imagenet_thumbs32")))
T.append(("full curve seeds 2-4: trl without SA", al("trl_mlp", [2, 3, 4], "vits14_nosa", extra="--sa-iters 0")))
for m in ["entropy", "kcenter"]:
    T.append((f"main {m}", al(m, range(20), "main_vits14", extra=MAIN)))
    T.append((f"full curve {m}", al(m, range(5), "vits14")))
for m in ["comp_random", "comp_margin", "comp_typ", "trl_top"]:
    T.append((f"ablation main {m}", al(m, range(20), "main_vits14", extra=MAIN)))
    T.append((f"ablation full curve {m}", al(m, range(2), "vits14")))
for m in ["random", "typiclust", "margin", "probcover", "trl_mlp", "strat_random"]:
    T.append((f"balanced judge main {m}", al(m, range(10), "main_vits14_bal", extra=f"{MAIN} --balanced-judge")))
    T.append((f"balanced judge full curve {m}", al(m, range(2), "vits14_bal", extra="--balanced-judge")))
T.append(("class-balanced random main", al("strat_random", range(20), "main_vits14", extra=MAIN)))
T.append(("class-balanced random full curve", al("strat_random", range(5), "vits14")))
for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]:
    T.append((f"transfer ViT-S value model -> {bb}",
              al("trl_mlp", range(5), f"main_xfer_{bb}", bb, f"{MAIN} --corpus results/inet_corpus_v2.npz")))
    T.append((f"own value model {bb}",
              al("trl_mlp", range(5), f"main_own_{bb}", bb, f"{MAIN} --corpus results/inet_corpus_v2_{bb}.npz")))

CURVE = ["random", "margin", "badge", "typiclust", "trl_mlp", "probcover", "least_conf", "cluster_margin"]
for bb in ["dinov2_vitb14", "dinov2_vitl14"]:
    for m in CURVE:
        T.append((f"full curve {bb} seeds 0-1: {m}",
                  al(m, [0, 1], bb, bb, f"--corpus results/inet_corpus_v2_{bb}.npz")))
for m in CURVE:
    T.append((f"full curve dino_resnet50 seeds 2-4: {m}",
              al(m, [2, 3, 4], "dino_resnet50", "dino_resnet50",
                 "--corpus results/inet_corpus_v2_dino_resnet50.npz")))

BUD = "--corpus results/inet_corpus_v2_budget.npz --log-budget"
T.append(("budget corpus (1 to 200 labels per class, pool 300 per class)",
          [f"{AL} --method corpus_sched --corpus-pool 300 --corpus results/inet_corpus_v2_budget.npz "
           f"--features {F['vits14']}"]))
T.append(("budget switch: trl composer", al("trl_mlp", [0, 1, 2], "vits14_bud", extra=BUD)))
T.append(("budget switch: value model alone", al("trl_top", [0, 1, 2], "vits14_bud", extra=BUD)))
T.append(("budget switch: SA without coverage", al("trl_mlp", [0, 1, 2], "vits14_bud_lam0",
                                                   extra=f"{BUD} --lam2 0")))

for m in ["comp_random", "comp_margin", "comp_typ"]:
    T.append((f"ablation main {m}, no SA (review fix)",
              al(m, range(20), "main_vits14_nosa", extra=f"{MAIN} --sa-iters 0")))
T.append(("budget corpus v2, Hessian with judge C (review fix)",
          [f"{AL} --method corpus_sched --corpus-pool 300 --corpus results/inet_corpus_v2_budget_fixC.npz "
           f"--features {F['vits14']}"]))
BUDF = "--corpus results/inet_corpus_v2_budget_fixC.npz --log-budget"
T.append(("budget switch fixed: trl composer", al("trl_mlp", [0, 1, 2], "vits14_budfix", extra=BUDF)))
T.append(("budget switch fixed: value model alone", al("trl_top", [0, 1, 2], "vits14_budfix", extra=BUDF)))
T.append(("budget switch fixed: SA without coverage", al("trl_mlp", [0, 1, 2], "vits14_budfix_lam0",
                                                         extra=f"{BUDF} --lam2 0")))
T.append(("full curve dino_resnet50 seeds 2-4: trl_mlp (rerun of failed task 73)",
          al("trl_mlp", [2, 3, 4], "dino_resnet50", "dino_resnet50",
             "--corpus results/inet_corpus_v2_dino_resnet50.npz")))

HA, B16, NOSA = "--select-half-a", "--value-cfg best16", "--sa-iters 0"
FIX = "--composer fixed --sa-iters 0"
CB = {lam: f"--lam3 {lam} --sa-per-item 50" for lam in (0.1, 0.5, 2)}
T += [("halfA main: tuned, cluster", al("trl_mlp", range(4), "hA_main_tuned", extra=f"{MAIN} {HA} {NOSA}")),
      ("halfA main: tuned, fixed 1000 clusters", al("trl_mlp", range(4), "hA_main_tunedfixed", extra=f"{MAIN} {HA} {FIX}")),
      ("halfA main: best16, cluster", al("trl_mlp", range(4), "hA_main_best16", extra=f"{MAIN} {HA} {B16} {NOSA}")),
      ("halfA main: best16, fixed", al("trl_mlp", range(4), "hA_main_best16fixed", extra=f"{MAIN} {HA} {B16} {FIX}"))]
T += [(f"halfA main: class-balance SA lam3={lam}", al("trl_mlp", range(4), f"hA_main_cb{lam}", extra=f"{MAIN} {HA} {CB[lam]}"))
      for lam in CB]
T += [("halfA main: typiclust", al("typiclust", range(4), "hA_main", extra=f"{MAIN} {HA}")),
      ("halfA main: coverage SA, no class balance", al("trl_mlp", range(4), "hA_main_sa", extra=f"{MAIN} {HA} --sa-per-item 50")),
      ("halfA full: tuned, cluster", al("trl_mlp", [0, 1], "hA_full_tuned", extra=f"{HA} {NOSA}"))]
T += [(f"halfA full: switch to margin at {t}", al("trl_mlp", [0, 1], f"hA_full_sw{t}", extra=f"{HA} {NOSA} --switch-at {t}"))
      for t in (20, 50, 100)]
T += [("halfA full: switch to value top at 50", al("trl_mlp", [0, 1], "hA_full_swv50",
                                                    extra=f"{HA} {NOSA} --switch-at 50 --switch-to value")),
      ("halfA full: fixed 1000 clusters", al("trl_mlp", [0, 1], "hA_full_fixed", extra=f"{HA} {FIX}")),
      ("halfA full: margin", al("margin", [0, 1], "hA_full", extra=HA)),
      ("test main: tuned, fixed", al("trl_mlp", range(20), "main_vits14_tunedfixed", extra=f"{MAIN} {FIX}")),
      ("test main: best16, fixed", al("trl_mlp", range(20), "main_vits14_best16fixed", extra=f"{MAIN} {B16} {FIX}"))]
T += [(f"test main: class-balance SA lam3={lam}", al("trl_mlp", range(20), f"main_vits14_cb{lam}", extra=f"{MAIN} {CB[lam]}"))
      for lam in CB]
T += [("test main: tuned, value model per seed", al("trl_mlp", range(20), "main_vits14_perseed",
                                                     extra=f"{MAIN} {NOSA} --per-seed-model")),
      ("test main: best16, value model per seed", al("trl_mlp", range(20), "main_vits14_best16perseed",
                                                      extra=f"{MAIN} {B16} {NOSA} --per-seed-model")),
      ("test main: best16, cluster (reproduces next_confirm)", al("trl_mlp", range(5), "main_vits14_best16",
                                                                  extra=f"{MAIN} {B16} {NOSA}"))]
T += [(f"test full: switch to margin at {t}", al("trl_mlp", [0, 1, 2], f"vits14_sw{t}", extra=f"{NOSA} --switch-at {t}"))
      for t in (20, 50, 100)]
T += [("test full: switch to value top at 50", al("trl_mlp", [0, 1, 2], "vits14_swv50",
                                                  extra=f"{NOSA} --switch-at 50 --switch-to value")),
      ("test full: fixed 1000 clusters", al("trl_mlp", [0, 1, 2], "vits14_fixed", extra=FIX))]
RC = "--corpus results/inet_corpus_v2_dino_resnet50.npz"
T += [("test full ResNet-50: switch to margin at 50 (hopper only)",
       al("trl_mlp", [0, 1, 2], "dino_resnet50_sw50", "dino_resnet50", f"{RC} {NOSA} --switch-at 50")),
      ("test full ResNet-50: fixed 1000 clusters (hopper only)",
       al("trl_mlp", [0, 1, 2], "dino_resnet50_fixed", "dino_resnet50", f"{RC} {FIX}"))]
for kind, extra in [("best16", f"{B16} {NOSA}"), ("best16fixed", f"{B16} {FIX}")]:
    T += [(f"test main {bb}: {kind}, own value model",
           al("trl_mlp", range(5), f"main_{kind}_{bb}", bb, f"{MAIN} {extra} --corpus results/inet_corpus_v2_{bb}.npz"))
          for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]]
T += [(f"test main {bb}: best16, ViT-S value model",
       al("trl_mlp", range(5), f"main_best16xfer_{bb}", bb, f"{MAIN} {B16} {NOSA} --corpus results/inet_corpus_v2.npz"))
      for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]]
T += [("class-disjoint: best16 trained on classes 500-999",
       al("trl_mlp", range(10), "main_c500_best16own", extra=f"{MAIN} {CD} {B16} {NOSA} --corpus results/inet_corpus_v2_c500.npz")),
      ("class-disjoint: best16 trained on classes 0-499",
       al("trl_mlp", range(10), "main_c500_best16xfer", extra=f"{MAIN} {CD} {B16} {NOSA} --corpus results/inet_corpus_v2_c0.npz"))]
for bb in ["dinov2_vitb14", "dinov2_vitl14"]:
    T += [(f"full curve {bb} seeds 2-4: {m}", al(m, [2, 3, 4], bb, bb, f"--corpus results/inet_corpus_v2_{bb}.npz"))
          for m in CURVE]

for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]:
    T.append((f"test main {bb}: tuned + fixed, own value model",
              al("trl_mlp", range(5), f"main_tunedfixed_{bb}", bb, f"{MAIN} {FIX} --corpus results/inet_corpus_v2_{bb}.npz")))
for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]:
    T.append((f"test main {bb}: tuned + fixed, ViT-S value model",
              al("trl_mlp", range(5), f"main_tunedfixedxfer_{bb}", bb, f"{MAIN} {FIX} --corpus results/inet_corpus_v2.npz")))
T += [("class-disjoint: tuned + fixed, trained on classes 500-999",
       al("trl_mlp", range(10), "main_c500_tunedfixedown", extra=f"{MAIN} {CD} {FIX} --corpus results/inet_corpus_v2_c500.npz")),
      ("class-disjoint: tuned + fixed, trained on classes 0-499",
       al("trl_mlp", range(10), "main_c500_tunedfixedxfer", extra=f"{MAIN} {CD} {FIX} --corpus results/inet_corpus_v2_c0.npz"))]
FB = "--composer fixed --fixed-k 0 --sa-iters 0"
T += [("halfA full: clusters = batch size", al("trl_mlp", [0, 1], "hA_full_fixedB", extra=f"{HA} {FB}")),
      ("halfA full: clusters = batch size + switch to margin at 50",
       al("trl_mlp", [0, 1], "hA_full_fixedBsw50", extra=f"{HA} {FB} --switch-at 50")),
      ("test full ViT-S: clusters = batch size", al("trl_mlp", [0, 1, 2], "vits14_fixedB", extra=FB)),
      ("test full ViT-S: clusters = batch size + switch at 50",
       al("trl_mlp", [0, 1, 2], "vits14_fixedBsw50", extra=f"{FB} --switch-at 50")),
      ("test full ResNet-50: clusters = batch size + switch at 50 (hopper only)",
       al("trl_mlp", [0, 1, 2], "dino_resnet50_fixedBsw50", "dino_resnet50", f"{RC} {FB} --switch-at 50")),
      ("test full ResNet-50: clusters = batch size (hopper only)",
       al("trl_mlp", [0, 1, 2], "dino_resnet50_fixedB", "dino_resnet50", f"{RC} {FB}"))]

HV = "--select-half-a --val-set new"
SEL_MAIN = [("trl_mlp", "tuned", NOSA), ("trl_mlp", "tunedfixed", FIX), ("trl_mlp", "best16", f"{B16} {NOSA}"),
            ("trl_mlp", "best16fixed", f"{B16} {FIX}"), ("trl_mlp", "sa", "--sa-per-item 50"),
            ("trl_mlp", "cb0.1", CB[0.1]), ("trl_mlp", "cb0.5", CB[0.5]), ("trl_mlp", "cb2", CB[2]),
            ("typiclust", "typiclust", "")]
for m, name, extra in SEL_MAIN:
    T.append((f"new-val halfA main: {name}", al(m, range(6), f"hV_main_{name}", extra=f"{MAIN} {HV} {extra}")))
SEL_FULL = [("trl_mlp", "tuned", NOSA), ("trl_mlp", "sw20", f"{NOSA} --switch-at 20"),
            ("trl_mlp", "sw50", f"{NOSA} --switch-at 50"), ("trl_mlp", "sw100", f"{NOSA} --switch-at 100"),
            ("trl_mlp", "swv50", f"{NOSA} --switch-at 50 --switch-to value"), ("trl_mlp", "fixed", FIX),
            ("trl_mlp", "fixedB", FB), ("trl_mlp", "fixedBsw50", f"{FB} --switch-at 50"), ("margin", "margin", "")]
for m, name, extra in SEL_FULL:
    T.append((f"new-val halfA full: {name}", al(m, [0, 1, 2], f"hV_full_{name}", extra=f"{HV} {extra}")))

SAC = {"sa1": "--composer fixed_sa --fixed-k 0 --sa-iters 0 --sa-per-item 300",
       **{f"fl{lam}": f"--composer fl_sa --fixed-k 0 --sa-iters 0 --sa-per-item 50 --lam-fl {lam}" for lam in (1, 4, 16)}}
for name, c in SAC.items():
    T.append((f"new-val halfA main: {name}", al("trl_mlp", range(6), f"hV_main_{name}", extra=f"{MAIN} {HV} {c}")))
for name, c in SAC.items():
    T.append((f"new-val halfA full: {name} + switch 50",
              al("trl_mlp", [0, 1, 2], f"hV_full_{name}sw50", extra=f"{HV} {c} --switch-at 50")))
for name, c in SAC.items():
    T.append((f"test main ViT-S: {name}", al("trl_mlp", range(20), f"main_vits14_{name}", extra=f"{MAIN} {c}")))
for name, c in SAC.items():
    for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]:
        T.append((f"test main {bb}: {name}", al("trl_mlp", range(5), f"main_{name}_{bb}", bb,
                                                f"{MAIN} {c} --corpus results/inet_corpus_v2_{bb}.npz")))
    T.append((f"class-disjoint: {name}, trained on classes 0-499",
              al("trl_mlp", range(10), f"main_c500_{name}xfer", extra=f"{MAIN} {CD} {c} --corpus results/inet_corpus_v2_c0.npz")))
for name, c in SAC.items():
    T.append((f"test full ViT-S: {name} + switch 50", al("trl_mlp", [0, 1, 2], f"vits14_{name}sw50", extra=f"{c} --switch-at 50")))
for name in ("sa1", "fl4"):
    T.append((f"test full ResNet-50: {name} + switch 50 (hopper only)",
              al("trl_mlp", [0, 1, 2], f"dino_resnet50_{name}sw50", "dino_resnet50", f"{RC} {SAC[name]} --switch-at 50")))

def SAM(m):
    return f"--composer fixed_sa --fixed-k 0 --fixed-mult {m} --sa-iters 0 --sa-per-item 300 --sa-per-pool 3"


for m in (1.5, 2, 3):
    T.append((f"new-val halfA main: SA, clusters = {m} x batch", al("trl_mlp", range(6), f"hV_main_sa1m{m}", extra=f"{MAIN} {HV} {SAM(m)}")))
for m in (1, 2):
    T.append((f"new-val halfA full: SA m={m} + switch 50", al("trl_mlp", [0, 1, 2], f"hV_full_sa1m{m}sw50", extra=f"{HV} {SAM(m)} --switch-at 50")))
for m in (1.5, 2, 3):
    T.append((f"test main ViT-S: SA m={m}", al("trl_mlp", range(20), f"main_vits14_sa1m{m}", extra=f"{MAIN} {SAM(m)}")))
    for bb in ["dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"]:
        T.append((f"test main {bb}: SA m={m}", al("trl_mlp", range(5), f"main_sa1m{m}_{bb}", bb,
                                                  f"{MAIN} {SAM(m)} --corpus results/inet_corpus_v2_{bb}.npz")))
for m in (1, 1.5, 2, 3):
    for who, corp in (("xfer", "c0"), ("own", "c500")):
        if m == 1 and who == "xfer":
            continue
        T.append((f"unseen classes: SA m={m}, value model {who}",
                  al("trl_mlp", range(10), f"main_c500_sa1m{m}{who}", extra=f"{MAIN} {CD} {SAM(m)} --corpus results/inet_corpus_v2_{corp}.npz")))
for m in (1, 2):
    T.append((f"test full ViT-S: SA m={m} + switch 50", al("trl_mlp", range(5), f"vits14_sa1m{m}sw50", extra=f"{SAM(m)} --switch-at 50")))
for m in (1, 2):
    T.append((f"test full ResNet-50: SA m={m} + switch 50 (hopper only)",
              al("trl_mlp", range(5), f"dino_resnet50_sa1m{m}sw50", "dino_resnet50", f"{RC} {SAM(m)} --switch-at 50")))
for m in (1, 2):
    for meth in ("comp_random", "comp_typ", "comp_margin", "trl_oracle"):
        T.append((f"ablation, final composer m={m}: {meth}", al(meth, range(20), f"main_vits14_ablm{m}", extra=f"{MAIN} {SAM(m)}")))

for m in (1, 2):
    for fam in ("trl_mlp7", "trl_settf", "trl_gnn", "trl_tf", "trl_cnn"):
        T.append((f"value-model family, final composer m={m}: {fam} (hopper only)",
                  al(fam, range(10), f"main_vits14_famm{m}", extra=f"{MAIN} {SAM(m)} --thumbs {D}/imagenet_thumbs32")))
    T.append((f"value model best16 (38 signals), final composer m={m}",
              al("trl_mlp", range(20), f"main_vits14_best16sa1m{m}", extra=f"{MAIN} {SAM(m)} --value-cfg best16")))
    T.append((f"value model tuned, final composer m={m}, with value_rho column",
              al("trl_mlp", range(20), f"main_vits14_tunedsa1m{m}", extra=f"{MAIN} {SAM(m)}")))

XJ = "--extra-judges"
XJ_MAIN = [("random", ""), ("margin", ""), ("badge", ""), ("typiclust", ""), ("probcover", ""), ("trl_mlp", SAM(1))]
for meth, extra in XJ_MAIN:
    T.append((f"other classifiers, main ViT-S: {meth}", al(meth, range(10), "main_vits14_xj", extra=f"{MAIN} {XJ} {extra}")))
for meth, extra in [("random", ""), ("margin", ""), ("typiclust", ""), ("trl_mlp", f"{SAM(1)} --switch-at 50")]:
    T.append((f"other classifiers, whole pool ViT-S: {meth}", al(meth, [0, 1, 2], "vits14_xj", extra=f"{XJ} {extra}")))
for meth, extra in [("random", ""), ("typiclust", ""), ("probcover", ""), ("trl_mlp", SAM(1))]:
    T.append((f"other classifiers, main ResNet-50: {meth}",
              al(meth, range(5), "main_dino_resnet50_xj", "dino_resnet50",
                 f"{MAIN} {XJ} {extra} --corpus results/inet_corpus_v2_dino_resnet50.npz")))

M15 = SAM(1.5)
T.append(("new-val halfA full: SA m=1.5 + switch 50", al("trl_mlp", [0, 1, 2], "hV_full_sa1m1.5sw50", extra=f"{HV} {M15} --switch-at 50")))
T.append(("test full ViT-S: SA m=1.5 + switch 50", al("trl_mlp", range(5), "vits14_sa1m1.5sw50", extra=f"{M15} --switch-at 50")))
T.append(("test full ResNet-50: SA m=1.5 + switch 50 (hopper only)",
          al("trl_mlp", range(5), "dino_resnet50_sa1m1.5sw50", "dino_resnet50", f"{RC} {M15} --switch-at 50")))
for meth in ("comp_random", "comp_typ", "comp_margin", "trl_oracle"):
    T.append((f"ablation, final composer m=1.5: {meth}", al(meth, range(20), "main_vits14_ablm1.5", extra=f"{MAIN} {M15}")))
T.append(("value model best16 (38 signals), final composer m=1.5",
          al("trl_mlp", range(20), "main_vits14_best16sa1m1.5", extra=f"{MAIN} {M15} --value-cfg best16")))
for fam in ("trl_mlp7", "trl_settf", "trl_gnn", "trl_tf", "trl_cnn"):
    T.append((f"value-model family, final composer m=1.5: {fam} (hopper only)",
              al(fam, range(10), "main_vits14_famm1.5", extra=f"{MAIN} {M15} --thumbs {D}/imagenet_thumbs32")))
T.append(("other classifiers, main ViT-S: trl_mlp m=1.5", al("trl_mlp", range(10), "main_vits14_xj15", extra=f"{MAIN} {XJ} {M15}")))
T.append(("other classifiers, main ResNet-50: trl_mlp m=1.5",
          al("trl_mlp", range(5), "main_dino_resnet50_xj15", "dino_resnet50",
             f"{MAIN} {XJ} {M15} --corpus results/inet_corpus_v2_dino_resnet50.npz")))

FAM_FULL = [(f"value-model family, whole pool, final composer m=1.5 + switch 50: {fam} (hopper only)",
             al(fam, range(5), "vits14_famm1.5sw50", extra=f"{M15} --switch-at 50 --thumbs {D}/imagenet_thumbs32"))
            for fam in ("trl_mlp7", "trl_settf", "trl_gnn", "trl_tf", "trl_cnn")]

NEWBB = ["dino_vits16", "dino_vitb16", "dinov2_vits14_reg", "swav_resnet50", "vicreg_resnet50", "barlowtwins_resnet50"]
for kind in NEWBB:
    feat = f"--features {D}/imagenet_features_{kind}"
    own = f"--corpus results/inet_corpus_v2_{kind}.npz"
    cmds = [f"{AL} --method corpus_v2 {feat} {own}"]
    for sd in range(5):
        for meth in ("random", "margin", "badge", "typiclust", "probcover"):
            cmds.append(f"{AL} --method {meth} --seed {sd} --tag main_{kind} {feat} {MAIN}")
        cmds.append(f"{AL} --method trl_mlp --seed {sd} --tag main_sa1m1.5_{kind} {feat} {MAIN} {M15} {own}")
        cmds.append(f"{AL} --method trl_mlp --seed {sd} --tag main_sa1m1.5xfer_{kind} {feat} {MAIN} {M15} "
                    f"--corpus results/inet_corpus_v2.npz")
    T.append((f"new feature network {kind}: training data, baselines, SALVES (own and ViT-S value model)", cmds))
T += FAM_FULL

for ep, cand in [(1, 100), (1, 1000), (1, 10000), (2, 10000), (4, 10000), (6, 10000)]:
    T.append((f"value-model training data: {ep} episode(s) x {cand} candidates per state",
              al("trl_mlp", range(10), f"main_vits14_data{ep}x{cand}",
                 extra=f"{MAIN} {M15} --train-episodes {ep} --train-candidates {cand} --max-epochs 400 --patience 20")))

LT = "--per-class 1 2 3 4 5 6 7 8 9 10 --C 1 --lt-ratio 100 --lt-max 600 --start random"
T.append(("long-tailed: corpus for the own value model",
          [f"{AL} --method corpus_v2 --lt-ratio 100 --lt-max 600 --start random "
           f"--corpus results/inet_corpus_v2_lt100.npz --features {F['vits14']}"]))
for m in ("random", "margin", "entropy", "least_conf", "kcenter", "badge", "typiclust",
          "probcover", "cluster_margin", "balanced_margin"):
    T.append((f"long-tailed: {m}", al(m, range(10), "lt100", extra=LT)))
T.append(("long-tailed: SALVES, value model transferred from balanced tasks",
          al("trl_mlp", range(10), "lt100_xfer", extra=f"{LT} {M15}")))
T.append(("long-tailed: SALVES, value model trained on long-tailed tasks",
          al("trl_mlp", range(10), "lt100_own", extra=f"{LT} {M15} --corpus results/inet_corpus_v2_lt100.npz")))

T.append(("full pool ViT-S: SA m=1.5, no handover", al("trl_mlp", range(5), "vits14_sa1m1.5", extra=M15)))
T.append(("full pool ResNet-50: SA m=1.5, no handover (hopper only)",
          al("trl_mlp", range(5), "dino_resnet50_sa1m1.5", "dino_resnet50", f"{RC} {M15}")))
T.append(("class-weighted classifier, main ViT-S: SALVES m=1.5",
          al("trl_mlp", range(10), "main_vits14_bal15", extra=f"{MAIN} {M15} --balanced-judge")))
for w in (0, 0.25, 1, 2):
    T.append((f"typicality weight {w}, main ViT-S, final composer",
              al("trl_mlp", range(20), f"main_vits14_typ{w}", extra=f"{MAIN} {M15} --typ-weight {w}")))
for lam in (1, 4, 16):
    T.append((f"coverage term, weight {lam}, main ViT-S, start from the final composer",
              al("trl_mlp", range(20), f"main_vits14_fl{lam}m1.5",
                 extra=f"{MAIN} --composer fl_sa --fixed-k 0 --fixed-mult 1.5 --sa-iters 0 --sa-per-item 50 "
                       f"--lam-fl {lam}")))

T.append(("ablation, final composer m=1.5: comp_eqw (equal weights of the signals)",
          al("comp_eqw", range(20), "main_vits14_ablm1.5", extra=f"{MAIN} {M15}")))
for meth in ("maxherding", "uherding"):
    T.append((f"main ViT-S: {meth}", al(meth, range(20), "main_vits14", extra=MAIN)))
for meth in ("maxherding", "uherding"):
    for bb in ("dinov2_vitb14", "dinov2_vitl14", "dino_resnet50"):
        T.append((f"main {bb}: {meth}", al(meth, range(5), f"main_{bb}", bb, MAIN)))
for meth in ("maxherding", "uherding"):
    for bb in ("vits14", "dino_resnet50"):
        for sd in range(5):
            T.append((f"full pool {bb}: {meth}, seed {sd}", al(meth, [sd], bb, bb)))
T.append(("corpus of the main experiments", [f"{AL} --method corpus_v2 --features {F['vits14']}"]))
for m in ["least_conf", "probcover", "cluster_margin"]:
    T.append((f"main {m}", al(m, range(20), "main_vits14", extra=MAIN)))
for m in ["random", "margin", "badge", "typiclust", "least_conf", "probcover", "cluster_margin"]:
    T.append((f"full curve seeds 0-1: {m}", al(m, [0, 1], "vits14")))
for meth in ("maxherding", "uherding"):
    T.append((f"unseen classes: {meth}", al(meth, range(10), "main_c500", extra=f"{MAIN} {CD}")))
for meth in ("maxherding", "uherding"):
    T.append((f"long-tailed: {meth}", al(meth, range(10), "lt100", extra=LT)))
for kind in NEWBB:
    feat = f"--features {D}/imagenet_features_{kind}"
    T.append((f"new feature network {kind}: maxherding and uherding",
              [f"{AL} --method {meth} --seed {sd} --tag main_{kind} {feat} {MAIN}"
               for meth in ("maxherding", "uherding") for sd in range(5)]))
for meth in ("maxherding", "uherding"):
    T.append((f"balanced judge main {meth}", al(meth, range(10), "main_vits14_bal", extra=f"{MAIN} --balanced-judge")))
for meth in ("maxherding", "uherding"):
    T.append((f"other classifiers, main ViT-S: {meth}", al(meth, range(10), "main_vits14_xj", extra=f"{MAIN} {XJ}")))

if __name__ == "__main__":
    if sys.argv[1] == "list":
        for i, (name, cmds) in enumerate(T):
            print(f"{i:3d}  {len(cmds):2d} runs  {name}")
    else:
        print("\n".join(T[int(sys.argv[1])][1]))
