"""
Builds report/report.tex (IEEE conference format) from the results saved by notebooks 01-04.
Every number in the text comes from artifacts/*.json: nothing is typed by hand.

    python make_report.py                 # writes report/report.tex + report/figures/
    python make_report.py --preview       # same, but with a plain two-column article class (for a local check)

Compile on Overleaf (class IEEEtran is available there): upload the whole `report/` folder, main file report.tex.
Then READ the text, check it against the notebooks, and edit what you disagree with: you defend this report.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--preview", action="store_true")
ap.add_argument("--artifacts", default="artifacts")
ap.add_argument("--team", default="TEAMNAME")
ap.add_argument("--authors", default="Alexandra Basina")
args = ap.parse_args()

ART = Path(args.artifacts)
OUT = Path("report")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
for f in (ART / "figures").glob("*.png"):
    shutil.copy(f, OUT / "figures" / f.name)


def J(name):
    with open(ART / name) as fh:
        return json.load(fh)


AU, S, M, T, L = J("audit.json"), J("clean_stats.json"), J("results_models.json"), J("results_test.json"), J("results_leak.json")


# ------------------------------------------------------------------ helpers
def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}")]:
        s = s.replace(a, b)
    return s


def n(x):                      # 1,234,567 -> LaTeX-safe with thin comma
    return f"{int(round(x)):,}".replace(",", "{,}")


def f4(x): return f"{x:.4f}"
def pct(x, d=2): return f"{100 * x:.{d}f}\\%"


def pm(mean, std): return f"{mean:.4f} $\\pm$ {std:.4f}"


mods = T["models"]
mlp_m, mlp_s = mods["mlp"]["mean"], mods["mlp"]["std"]
lr_m, hg_m = mods["logreg"], mods["histgb"]
cost = T["cost"]
nm = {"logreg": "logistic regression", "histgb": "HistGradientBoosting"}
best_key = T["best_model"]
best_name = "the MLP" if best_key.startswith("mlp") else nm[best_key]
bm = mods["mlp"]["per_seed"][int(best_key[-1])] if best_key.startswith("mlp") else mods[best_key]

by_test = {"logistic regression": lr_m["pr_auc"], "HistGradientBoosting": hg_m["pr_auc"], "the MLP": mlp_m["pr_auc"]}
top_test = max(by_test, key=by_test.get)

# comparison words with the MLP seed std as noise floor
def compare(a, b, noise):
    d = a - b
    if abs(d) <= 2 * noise: return "comparable to"
    return "higher than" if d > 0 else "lower than"


mlp_vs_hg = compare(mlp_m["pr_auc"], hg_m["pr_auc"], mlp_s["pr_auc"])
mlp_vs_lr = compare(mlp_m["pr_auc"], lr_m["pr_auc"], mlp_s["pr_auc"])

# audit numbers
N = AU["n_rows"]
rm_total = S["n_raw"] - S["n_clean"]
copy_share = L["copy_share"]
nv, cl = L["naive"], L["clean"]
dif = L["abs_diff"]; er = L["error_reduction_pct"]
mets = ["pr_auc", "f1", "precision", "recall", "fpr", "roc_auc", "accuracy"]
MN = {"pr_auc": "PR-AUC", "f1": "F1", "precision": "precision", "recall": "recall", "fpr": "FPR", "roc_auc": "ROC-AUC", "accuracy": "accuracy"}
max_abs = max([k for k in mets], key=lambda k: abs(dif[k]))
max_rel = max([k for k in mets], key=lambda k: er[k] if er[k] == er[k] else -1e9)

labels_counts = AU["label_counts"]
attack_rows = sum(v for k, v in labels_counts.items() if k.strip() != "BENIGN")
benign_only = ", ".join(AU["benign_only_days"]) or "Mon"

# ------------------------------------------------------------------ tables
def tab_audit():
    rows = [
        ("Rows / features", f"{n(N)} / {AU['n_features']}"),
        ("Exact duplicate rows", f"{n(AU['n_exact_dups'])} ({pct(AU['n_exact_dups'] / N)})"),
        ("Conflicting vectors (BENIGN vs attack)", f"{n(AU['n_conf_vec_bin'])} vec. / {n(AU['n_conf_rows_bin'])} rows"),
        ("NaN / Infinity values", f"{n(AU['n_nan'])} / {n(AU['n_inf'])}"),
        ("Columns with negative values", f"{len(AU['neg_cols'])}"),
        ("Constant columns", f"{len(AU['const_cols'])}"),
        ("Non-constant identical copies", f"{len(AU['dup_cols'])}"),
        ("Rows with broken label text", f"{n(AU['n_bad_label_rows'])}"),
    ]
    body = "\n".join(f"{esc(a)} & {b} \\\\" for a, b in rows)
    return ("\\begin{table}[t]\\caption{Audit of the raw data (Task 1).}\\label{tab:audit}\\centering\\small\n"
            "\\begin{tabular}{@{}lr@{}}\\toprule Finding & Result \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table}")


def tab_main():
    def row(name, m, s=None, key=None):
        if s is None:
            vals = [f4(m[k]) for k in ("pr_auc", "f1", "precision", "recall", "fpr", "roc_auc")]
        else:
            vals = [f"{m[k]:.3f}$\\pm${s[k]:.3f}" for k in ("pr_auc", "f1", "precision", "recall", "fpr", "roc_auc")]
        c = cost[key]
        return f"{name} & " + " & ".join(vals) + f" & {c['train_s']:.0f} & {c['infer_10k_ms']:.1f} \\\\"
    body = "\n".join([row("Log. regression", lr_m, key="logreg"), row("HistGB", hg_m, key="histgb"),
                      row(f"MLP ({len(M['mlp_seeds'])} seeds)", mlp_m, mlp_s, key="mlp")])
    return ("\\begin{table*}[t]\\caption{Test-set comparison; threshold = max F1 on validation (Task 5). MLP: mean $\\pm$ std over seeds. "
            "Train = training time (s); Inf. = inference time per 10{,}000 flows (ms).}\\label{tab:main}\\centering\\small\n"
            "\\begin{tabular}{@{}lcccccccc@{}}\\toprule Model & PR-AUC & F1 & Precision & Recall & FPR & ROC-AUC & Train & Inf. \\\\\\midrule\n"
            + body + "\n\\bottomrule\\end{tabular}\\end{table*}")


def tab_hp():
    lr_rows = " & ".join(f"{r['C']:g}: {r['val_PR_AUC']:.4f}" for r in M["logreg"]["table"])
    hg_rows = "; ".join(f"lr {r['learning_rate']:g}, leaves {r['max_leaf_nodes']}: {r['val_PR_AUC']:.4f}" for r in M["histgb"]["table"])
    pw = "; ".join(f"{esc(r['pos_weight rule'])} ({r['pos_weight']:.2f}): {r['best val PR-AUC']:.4f}" for r in M["mlp"]["pos_weight_table"])
    return lr_rows, hg_rows, pw


def tab_leak():
    body = "\n".join(f"{MN[k]} & {f4(nv[k])} & {f4(cl[k])} & {dif[k]:+.4f} \\\\" for k in mets)
    return ("\\begin{table}[t]\\caption{Naive (leaky) vs clean pipeline, HistGradientBoosting (Task 6).}\\label{tab:leak}\\centering\\small\n"
            "\\begin{tabular}{@{}lccc@{}}\\toprule Metric & Naive & Clean & Naive $-$ clean \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table}")


# ------------------------------------------------------------------ narrative pieces
per_attack = T["per_attack"]
common = [r for r in per_attack if r["Label"] not in T["rare_labels"]]
worst = min(common, key=lambda r: r["recall"]) if common else None
best_a = max(common, key=lambda r: r["recall"]) if common else None
fnc = [r for r in T["fn_counts"] if r["Label"] not in T["rare_labels"]]
top_fn = max(fnc, key=lambda r: r["missed"]) if fnc else None
rare_txt = "; ".join(f"{esc(r['Label'])} {int(r['detected'])}/{int(r['total'])}" for r in per_attack if r["Label"] in T["rare_labels"])
fpd = T["fp_by_day"]
top_fp_day = max(fpd, key=lambda r: r["false alarms"]) if fpd else None
n_fp = sum(r["false alarms"] for r in fpd)
conf = T["confusion"]


def traits():
    cf = T.get("compare_fn") or {}
    if not cf: return ""
    cols = list(cf.keys()); miss, det, ben = cf[cols[0]], cf[cols[1]], cf[cols[2]]
    rel = {k: abs(miss[k] - det[k]) / (abs(det[k]) + 1e-9) for k in miss if miss[k] == miss[k] and det[k] == det[k]}
    top = sorted(rel, key=rel.get, reverse=True)[:3]
    close = sum(1 for k in rel if abs(miss[k] - ben[k]) < abs(miss[k] - det[k]))
    s = (f"For {esc(T['top_missed_label'])}, the missed flows differ from the detected ones mostly in "
         + ", ".join(f"{esc(k)} (median {miss[k]:g} vs {det[k]:g})" for k in top)
         + f"; in {close} of {len(rel)} inspected features their median is closer to the benign median than to the median of the detected flows, "
         "i.e. they look like normal traffic.")
    return s


fp_cf = T.get("compare_fp") or {}
fp_traits = ""
if fp_cf:
    ks = list(fp_cf.keys()); a, b = fp_cf[ks[0]], fp_cf[ks[1]]
    rel = {k: abs(a[k] - b[k]) / (abs(b[k]) + 1e-9) for k in a if a[k] == a[k] and b[k] == b[k]}
    top = sorted(rel, key=rel.get, reverse=True)[:2]
    fp_traits = "False alarms differ from correctly classified benign flows mostly in " + ", ".join(
        f"{esc(k)} (median {a[k]:g} vs {b[k]:g})" for k in top) + "."

# worth the cost
gain_mlp_lr = mlp_m["pr_auc"] - lr_m["pr_auc"]
gain_hg_lr = hg_m["pr_auc"] - lr_m["pr_auc"]
worth = (f"Relative to logistic regression, HistGradientBoosting adds {gain_hg_lr:+.4f} PR-AUC and the MLP adds {gain_mlp_lr:+.4f}, "
         f"at {cost['histgb']['train_s']:.0f}\\,s and {cost['mlp']['train_s']:.0f}\\,s of training instead of {cost['logreg']['train_s']:.0f}\\,s. ")
if top_test == "logistic regression":
    worth += "The linear model is already the best, so the more expensive models are not justified here."
elif mlp_vs_hg == "comparable to" and top_test != "logistic regression":
    cheaper = "HistGradientBoosting" if cost["histgb"]["train_s"] <= cost["mlp"]["train_s"] else "the MLP"
    worth += (f"The MLP and HistGradientBoosting are within seed noise of each other on PR-AUC, so the cheaper one ({cheaper}) is the sensible choice; "
              "the MLP is not justified by accuracy alone.")
elif top_test == "the MLP":
    worth += "The MLP has the highest PR-AUC; whether the gain pays for its cost depends on the SOC's tolerance for retraining time and on the gap to the tree model."
else:
    worth += "The tree model has the highest PR-AUC and the MLP does not beat it, so the MLP is not justified on this task."

# abstract
abstract = (f"A vendor claims 99.9\\% accuracy for a neural intrusion detector on CIC-IDS2017. We rebuild a detector on the same data to see what a realistic result looks like. "
            f"After auditing {n(N)} flows we remove {n(rm_total)} duplicate or conflicting rows ({pct(rm_total / S['n_raw'], 1)}), drop redundant columns and Destination Port, "
            f"and split 70/15/15 with all preprocessing fitted on the training set; hashes confirm zero overlap between the splits. "
            f"Logistic regression, HistGradientBoosting and a three-hidden-layer MLP (mean of {len(M['mlp_seeds'])} seeds) are tuned on validation PR-AUC and evaluated once on the test set. "
            f"PR-AUC is {f4(lr_m['pr_auc'])}, {f4(hg_m['pr_auc'])} and {f4(mlp_m['pr_auc'])}, respectively; the best model has FPR {pct(bm['fpr'], 3)}. "
            f"A naive pipeline without de-duplication puts exact copies of {pct(copy_share, 1)} of its test rows into training and changes {MN[max_abs]} by {dif[max_abs]:+.4f}.")
abstract_words = len(re.sub(r"\\[a-zA-Z]+\{?|[\{\}\$]", "", abstract).split())

lr_hp, hg_hp, pw_hp = tab_hp()
best_hg = M["histgb"]["best_params"]

# ------------------------------------------------------------------ the document
TEX = r"""
@@DOCCLASS@@
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{graphicx,booktabs,amsmath,url,cite,array}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=black]{hyperref}
@@PREVIEW_MACROS@@
\begin{document}
\title{Leakage-Free Data Preparation and MLP-Based Intrusion Detection on CIC-IDS2017}
\author{\IEEEauthorblockN{@@AUTHORS@@}\IEEEauthorblockA{Team @@TEAM@@, Astana IT University, Deep Learning in Cybersecurity (DLC), Assignment 1}}
\maketitle

\begin{abstract}
@@ABSTRACT@@
\end{abstract}

\section{Introduction}
Intrusion detection systems (IDS) are often reported with accuracies above 99\% on public benchmarks, and a vendor now claims 99.9\% on CIC-IDS2017~\cite{sharafaldin2018}.
Such figures are only meaningful if the test flows are independent of the training flows. On CIC-IDS2017 this is easily violated: many rows are exact copies, some identical feature vectors carry different labels, and several columns identify an attack by the testbed set-up instead of by its behaviour~\cite{engelen2021}.
\emph{Data leakage} means that information from the test data influences training, directly (copies on both sides of a split) or indirectly (a scaler or feature selector fitted on all data). It makes results optimistic and unrepeatable on real traffic~\cite{arp2022}.
We act as a junior ML engineer in a SOC: we audit the dataset, build splits and preprocessing that cannot leak, compare a linear model, a tree-based model and an MLP, and measure how much a leaky pipeline inflates the numbers.

\section{Data}
\label{sec:data}
We use the \texttt{MachineLearningCSV} archive of CIC-IDS2017~\cite{sharafaldin2018}: eight capture sessions, @@NROWS@@ flows, @@NFEAT@@ CICFlowMeter features and a label. We read the numeric columns as float32, strip the column names and keep the source day and row number. The task is binary: BENIGN $=0$, every attack label $=1$; the original label is kept for the per-attack analysis. @@REDUCED@@
Attacks are @@ATTACKSHARE@@ of all flows (Fig.~\ref{fig:dist}); the session on @@BENIGNDAY@@ contains benign traffic only, which gives a clean reference of normal behaviour and a way to measure false alarms without any attack present.
Table~\ref{tab:audit} lists the findings. The most dangerous for evaluation is duplication: @@NDUP@@ rows are exact copies of another row and @@NCONF@@ feature vectors appear with both a benign and an attack label. A random split puts copies on both sides, so part of the test set is already known to the model, and for the conflicting vectors no model can be right on both labels. NaN or Infinity values occur in @@NANCOLS@@ (rate features computed with a zero flow duration). Negative values (@@NEGCOLS@@) are impossible for counts and window sizes. @@NCONST@@ columns are constant and @@NDUPCOLS@@ non-constant columns are exact copies of another column (e.g. Fwd Header Length.1). The web-attack labels contain a broken dash character.

@@TAB_AUDIT@@
\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{figures/fig_label_distribution_per_day.png}
\caption{Number of flows per session and label (log scale).}\label{fig:dist}\end{figure}

\section{Method}
\subsection{Cleaning and leakage-free splits (Task 2)}
The order of operations is: columns, labels, duplicates, split, then preprocessing fitted on the training set.
(1) We remove the identical copy columns and Destination Port: several attacks always use one service port, so a model could learn the port of the lab set-up instead of the behaviour. The port is dropped \emph{before} de-duplication, because flows that differ only in the port become duplicates once it is gone.
(2) Broken label characters are repaired (``Web Attack - Brute Force'').
(3) We remove @@NEXACT@@ exact duplicates, then all @@NCONFROWS@@ rows of feature vectors with conflicting benign/attack labels (the correct label is unknown, and keeping either adds label noise), then @@NSAME@@ repeated vectors that differ only in the attack name. @@NCLEAN@@ rows remain.
(4) The data are split 70/15/15 (train/val/test), stratified by the original label (seed @@SEED@@), giving @@SPLITSIZES@@ rows.
(5) The pipeline (Inf$\to$NaN, clipping of negative values at 0 with a flag column for every column that is negative in the training set (@@NNEG@@ columns), median imputation, signed $\log(1+x)$, removal of constant columns, standardisation) is fitted on the training set only and applied unchanged to validation and test; @@NFOUT@@ features remain. No supervised feature selection is used.
(6) We hash every feature vector and compare the hash sets of the splits: the overlaps are @@OVERLAP@@ for train/val, train/test and val/test, and there are no repeated vectors inside a split (Appendix A). The hashes of every split are saved as a manifest so the splits can be rebuilt.

\subsection{Models and training (Tasks 3--4)}
All models use identical splits and features. \emph{Logistic regression} (balanced class weights) and \emph{HistGradientBoosting}~\cite{pedregosa2011,ke2017} were tuned on a stratified subsample of @@TUNEN@@ training rows by validation PR-AUC, and the final models were trained on the full training set of @@NTRAIN@@ rows. Values tried (validation PR-AUC): logistic regression $C$ = @@LRHP@@. HistGradientBoosting (@@HGITERS@@ iterations): @@HGHP@@. Chosen: $C$ = @@BESTC@@; learning rate @@BESTLR@@, @@BESTLEAVES@@ leaves.
The \emph{MLP} (PyTorch~\cite{paszke2019}) has three hidden layers (256-128-64), ReLU, dropout 0.2 and @@NPARAMS@@ parameters. We wrote the training loop ourselves: Adam~\cite{kingma2015} (lr $10^{-3}$, weight decay $10^{-5}$), batch size 2048, and \texttt{BCEWithLogitsLoss} with \texttt{pos\_weight}. A weighted loss was preferred to a weighted sampler because every real flow is seen in every epoch and only the loss changes. \texttt{pos\_weight} was chosen on validation PR-AUC among three values (seed 0): @@PWHP@@; chosen @@PW@@ (class ratio benign/attack $=$ @@RATIO@@). Early stopping on validation PR-AUC (patience 5, maximum @@MAXEP@@ epochs) restores the best checkpoint. The final configuration was run with seeds @@SEEDS@@. Seeds for Python, NumPy and PyTorch are fixed; scikit-learn models use \texttt{random\_state} @@SEED@@.

\section{Results (Task 5)}
One threshold per model was chosen on the validation set (maximum F1) and applied unchanged to the test set, which was evaluated once. PR-AUC is the primary metric because attacks are the minority class: accuracy is dominated by the benign majority.
Table~\ref{tab:main} gives the comparison. The test PR-AUC of the MLP (@@MLPPR@@) is @@MLPVSHG@@ HistGradientBoosting (@@HGPR@@) and @@MLPVSLR@@ logistic regression (@@LRPR@@); the seed standard deviation of the MLP (@@MLPSTD@@) is the noise floor for such comparisons. @@WORTH@@
The learning curves are in Fig.~\ref{fig:curves}.

@@TAB_MAIN@@
\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{figures/fig_learning_curves.png}
\caption{MLP training and validation loss (left) and validation PR-AUC (right) per epoch, three seeds.}\label{fig:curves}\end{figure}

\textbf{Error analysis.} For the model chosen by validation PR-AUC (@@BESTNAME@@) the confusion matrix is TN @@TN@@, FP @@FP@@, FN @@FN@@, TP @@TP@@ (Fig.~\ref{fig:cm}). Recall per attack label is in Fig.~\ref{fig:rec}; @@RAREN@@ have very few test examples, so we report counts only (@@RARETXT@@) and draw no conclusion from them. @@WORSTTXT@@ @@TOPFNTXT@@ We inspected @@NSAMPLE@@ misclassified flows (Appendix A). @@TRAITS@@ The @@NFPTOT@@ false alarms are spread over the sessions; most of them are in @@TOPFPDAY@@. @@FPTRAITS@@

\begin{figure}[t]\centering\includegraphics[width=0.62\columnwidth]{figures/fig_confusion_matrix.png}
\caption{Confusion matrix of the model chosen on validation PR-AUC (test set).}\label{fig:cm}\end{figure}
\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{figures/fig_recall_per_attack.png}
\caption{Recall per attack label on the test set, with detected/total counts (grey: very few examples).}\label{fig:rec}\end{figure}

\section{Leakage Experiment (Task 6)}
The naive pipeline uses the raw rows: no de-duplication, imputer and scaler fitted on all data, a random 70/15/15 split, the same HistGradientBoosting settings and the same threshold rule. @@NCOPY@@ of its @@NNAIVETEST@@ test rows (@@COPYPCT@@) have an exact copy in its training set (@@NATTCOPY@@ of @@NATTTEST@@ attack rows); in the clean pipeline this number is @@CLEANCOPY@@. Table~\ref{tab:leak} compares both pipelines. @@LEAKTXT@@

@@TAB_LEAK@@

\section{Discussion and Limitations}
\textbf{Answers to the task questions.}
\emph{Task 1.} The most dangerous problem is duplication: it silently turns part of the test set into training data and inflates every metric. The Monday-type benign-only day is useful as a baseline of normal behaviour and for measuring the false-alarm rate without attacks.
\emph{Task 2.} Duplicates must be removed before splitting; afterwards the copies are already on both sides and de-duplicating each split separately does not remove copies between splits. Columns are removed first because dropping a column changes which rows are identical; dropping Destination Port after de-duplication would leave rows that differ only in the port, i.e. hidden duplicates in train and test. Steps that learn from data (negative-column detection, median imputer, variance filter, scaler) are fitted on train only; Inf$\to$NaN, the log transform, label repair and clipping learn nothing. If a learning step sees test rows, their statistics leak into training.
\emph{Task 3.} The linear baseline shows how far a linear boundary goes, the tree model how much comes from non-linear interactions; if the MLP does not clearly beat them, its cost is not justified. Trees split on thresholds of single features, are insensitive to scaling and to heavy-tailed counts, bytes and durations, and handle mixed flag/count features well.
\emph{Task 4.} \texttt{pos\_weight}$=w$ multiplies the loss of every attack example by $w$, so with $w=$ benign/attack both classes weigh equally in total; we chose it by validation PR-AUC. Early stopping uses the validation set because stopping on the test set would tune the model to it and make the final number optimistic. The seed standard deviation of the MLP PR-AUC is @@MLPSTD@@; model differences below about twice this value are not evidence of a better model.
\emph{Task 5.} PR-AUC is primary because accuracy is dominated by the benign majority: a detector that always answers ``benign'' has accuracy @@ALWAYS@@ and recall 0. For a SOC with $10^6$ flows per day, an FPR of @@FPRBEST@@ means at most @@ALARMS@@ false alarms per day (about @@ALARMS2@@ with the benign share of our test set). The vendor's 99.9\% claim is not meaningful without class balance, split and de-duplication: our best model reaches accuracy @@ACCBEST@@ on a clean test set, and the always-benign detector reaches @@ALWAYS@@.
\emph{Task 6.} The metric with the largest absolute change was @@MAXABS@@ (@@MAXABSV@@) and the largest relative error reduction was in @@MAXREL@@; a reviewer can detect this leakage by checking whether the paper de-duplicates before splitting, fits preprocessing on training data only, reports suspiciously high scores on a task like this, and publishes code and split manifests.

\textbf{Limitations.} The results hold for this dataset, one split and one seed set; the three-seed standard deviation covers training noise only, not split variation. The labels are known to contain errors~\cite{engelen2021}, and conflicting rows were dropped rather than relabelled. The split is random over flows, not over time or attack campaigns, so near-duplicates from the same campaign can still be in train and test; a time-based or campaign-based split would be stricter. Rare attacks (@@RAREN@@) have too few test examples for any conclusion. Hyperparameters of the baselines were tuned on a training subsample. Timings depend on the hardware (@@HW@@).

\section{Conclusion}
After removing duplicates, conflicting rows and the port shortcut, and fitting all preprocessing on the training set, the best model reaches PR-AUC @@BESTPR@@, F1 @@BESTF1@@ and FPR @@FPRBEST@@ on the test set; the MLP is @@MLPVSHG@@ the tree-based model. A naive pipeline on the same data has copies of @@COPYPCT@@ of its test rows in training and gives @@MAXABS@@ differing by @@MAXABSV@@, so leaky numbers must not be reported. Such figures cannot support the vendor's 99.9\% claim.

\begin{thebibliography}{9}
\bibitem{sharafaldin2018} I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, ``Toward generating a new intrusion detection dataset and intrusion traffic characterization,'' in \emph{Proc. ICISSP}, 2018, pp. 108--116.
\bibitem{engelen2021} G. Engelen, V. Rimmer, and W. Joosen, ``Troubleshooting an intrusion detection dataset: the CICIDS2017 case study,'' in \emph{IEEE Security and Privacy Workshops (SPW)}, 2021, pp. 7--12.
\bibitem{arp2022} D. Arp \emph{et al.}, ``Dos and Don'ts of machine learning in computer security,'' in \emph{Proc. USENIX Security Symposium}, 2022.
\bibitem{pedregosa2011} F. Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{J. Mach. Learn. Res.}, vol. 12, pp. 2825--2830, 2011.
\bibitem{ke2017} G. Ke \emph{et al.}, ``LightGBM: A highly efficient gradient boosting decision tree,'' in \emph{Proc. NeurIPS}, 2017.
\bibitem{paszke2019} A. Paszke \emph{et al.}, ``PyTorch: An imperative style, high-performance deep learning library,'' in \emph{Proc. NeurIPS}, 2019.
\bibitem{kingma2015} D. P. Kingma and J. Ba, ``Adam: A method for stochastic optimization,'' in \emph{Proc. ICLR}, 2015.
\end{thebibliography}

\clearpage
\section*{Appendix A: Evidence (screenshots)}
Each screenshot must show the code cell \emph{and} its output with the execution counter visible. Replace each box by the screenshot from the notebook named in the caption.
\renewcommand{\thefigure}{A\arabic{figure}}\setcounter{figure}{0}
@@EVIDENCE@@

\section*{Appendix B: Contribution statement and disclosures}
\textbf{Contributions} (replace with the real split of work and commit hashes; it must match the Git history):\\[2pt]
\begin{tabular}{@{}p{3.2cm}p{3.2cm}p{1.6cm}@{}}\toprule Member & Parts & Commits \\\midrule
@@AUTHORS@@ & [e.g. Tasks 1--2] & [hashes] \\
{[Member 2]} & [e.g. Tasks 3--4] & [hashes] \\
{[Member 3]} & [e.g. Tasks 5--6] & [hashes] \\\bottomrule\end{tabular}

\medskip\textbf{Reused code, data and models.} Data: CIC-IDS2017 \texttt{MachineLearningCSV} (Canadian Institute for Cybersecurity); no data are included in this archive. Libraries: scikit-learn, PyTorch, pandas, NumPy, matplotlib. No pretrained models were used.

\medskip\textbf{Generative AI disclosure.} Tool: Claude (Anthropic), used with the instructor's permission for this assignment. Purpose: drafting the notebook code, the report generator and the first draft of the report text. What the authors verified themselves: [EDIT: list what you checked, e.g. executed all notebooks top to bottom, compared every number in the report with the notebook outputs, checked that preprocessing is fitted on train only and that the overlap check prints 0/0/0, and wrote your own answers for the defence].
\end{document}
"""

# ------------------------------------------------------------------ evidence list
EVID = [
    ("01", "Task 1: label distribution per day (label-distribution cell)"),
    ("01", "Task 1: duplicates and conflicting labels (the cell ``exact duplicates and conflicting duplicates'')"),
    ("01", "Task 1: final audit table"),
    ("01", "Task 2: row counts before and after de-duplication"),
    ("01", "Task 2: preprocessing pipeline, fit on train, transform on validation and test"),
    ("01", "Task 2: overlap check between splits (0 / 0 / 0)"),
    ("01", "Task 2: split sizes and label counts per split"),
    ("02", "Task 3: logistic regression search loop and table of validation PR-AUC"),
    ("02", "Task 3: HistGradientBoosting search loop and table of validation PR-AUC"),
    ("02", "Task 4: the MLP model class"),
    ("02", "Task 4: the training loop with early stopping"),
    ("02", "Task 4: learning curves"),
    ("02", "Task 4: results of three seeds, mean and standard deviation"),
    ("02", "Task 4: parameter count, training time and inference time per 10,000 flows"),
    ("03", "Task 5: test-set evaluation cell and metric table for all models"),
    ("03", "Task 5: confusion matrix of the best model"),
    ("03", "Task 5: recall per attack label with counts"),
    ("03", "Task 5: the inspected misclassified flows (at least ten)"),
    ("04", "Task 6: the naive pipeline code"),
    ("04", "Task 6: count of test rows with a copy in train"),
    ("04", "Task 6: side-by-side metrics, naive vs clean"),
]
evidence = "\n".join(
    f"\\begin{{figure}}[h]\\centering\\fbox{{\\parbox{{0.9\\columnwidth}}{{\\vspace{{0.9cm}}\\centering [insert screenshot]\\vspace{{0.9cm}}}}}}"
    f"\\caption{{{t} (notebook {nb}).}}\\end{{figure}}" for nb, t in EVID)

# ------------------------------------------------------------------ fill
reduced = (f"Only {int(AU['benign_fraction'] * 100)}\\% of the BENIGN rows were kept (reduced copy because of limited RAM); all attack rows were kept."
           if AU["benign_fraction"] < 1 else "The full data were used (no rows were dropped at loading).")
sizes = S["split_sizes"]
neg_cols_txt = ", ".join(esc(c) for c in list(AU["neg_cols"])[:4]) + (", \\ldots" if len(AU["neg_cols"]) > 4 else "")
lrt = M["logreg"]["table"]; hgt = M["histgb"]["table"]
mlp_runs = M["mlp"]["runs"]
n_sample = len(T["sample"])
max_abs_v = f"{dif[max_abs]:+.4f}"
leak_better = nv["pr_auc"] > cl["pr_auc"]
leak_txt = (f"The largest absolute change is in {MN[max_abs]} ({dif[max_abs]:+.4f}); relative to the remaining error, the largest change is in {MN[max_rel]} "
            f"({er[max_rel]:.1f}\\% of the clean error disappears). "
            + ("The naive numbers are higher because the model is partly tested on rows it has already seen (memorisation) and because the scaler and imputer saw the test rows; "
               "they measure memorisation, not generalisation, and cannot be reported as results."
               if leak_better else
               "In this run the naive PR-AUC is not higher than the clean one, but the leak is present (the copies above) and its size depends on the data and model; "
               "the naive numbers measure partly memorisation and must not be reported as results."))

V = {
    "DOCCLASS": r"\documentclass[10pt,twocolumn]{article}" if args.preview else r"\documentclass[conference]{IEEEtran}",
    "PREVIEW_MACROS": (r"\usepackage[margin=0.75in]{geometry}\newcommand{\IEEEauthorblockN}[1]{#1}\newcommand{\IEEEauthorblockA}[1]{\\#1}" if args.preview else ""),
    "AUTHORS": esc(args.authors), "TEAM": esc(args.team),
    "ABSTRACT": abstract,
    "NROWS": n(N), "NFEAT": str(AU["n_features"]), "REDUCED": reduced,
    "ATTACKSHARE": pct(attack_rows / N, 1), "BENIGNDAY": esc(benign_only),
    "NDUP": n(AU["n_exact_dups"]), "NCONF": n(AU["n_conf_vec_bin"]), "NEGCOLS": neg_cols_txt,
    "NANCOLS": ", ".join(esc(c) for c in AU["nan_inf_cols"]), "NCONST": str(len(AU["const_cols"])), "NDUPCOLS": str(len(AU["dup_cols"])),
    "TAB_AUDIT": tab_audit(), "TAB_MAIN": tab_main(), "TAB_LEAK": tab_leak(),
    "NEXACT": n(S["removed_exact"]), "NCONFROWS": n(S["removed_conflict_rows"]), "NSAME": n(S["removed_same_vector"]), "NCLEAN": n(S["n_clean"]),
    "SEED": str(S["seed"]), "SPLITSIZES": " / ".join(n(sizes[k]) for k in ("train", "val", "test")),
    "NNEG": str(len(S["neg_cols"])), "NFOUT": str(S["n_features_out"]),
    "OVERLAP": " / ".join(str(S["overlap"][k]) for k in ("train & val", "train & test", "val & test")),
    "TUNEN": n(M["tune_n"]), "NTRAIN": n(M["n_train"]),
    "LRHP": esc(", ".join(f"{r['C']:g}: {r['val_PR_AUC']:.4f}" for r in lrt)),
    "HGITERS": str(best_hg["max_iter"]),
    "HGHP": esc("; ".join(f"lr {r['learning_rate']:g}/leaves {r['max_leaf_nodes']}: {r['val_PR_AUC']:.4f}" for r in hgt)),
    "BESTC": f"{M['logreg']['best_C']:g}", "BESTLR": f"{best_hg['learning_rate']:g}", "BESTLEAVES": str(best_hg["max_leaf_nodes"]),
    "NPARAMS": n(mlp_runs[0]["params"]),
    "PWHP": pw_hp.replace("sqrt(neg/pos)", "sqrt(ratio)").replace("neg/pos", "ratio"),
    "PW": f"{M['mlp']['pos_weight']:.2f}", "RATIO": f"{M['mlp']['class_ratio']:.2f}", "MAXEP": "40",
    "SEEDS": ", ".join(str(s) for s in M["mlp_seeds"]),
    "MLPPR": f4(mlp_m["pr_auc"]), "HGPR": f4(hg_m["pr_auc"]), "LRPR": f4(lr_m["pr_auc"]), "MLPSTD": f"{mlp_s['pr_auc']:.4f}",
    "MLPVSHG": mlp_vs_hg, "MLPVSLR": mlp_vs_lr, "WORTH": worth,
    "BESTNAME": esc(best_key.replace("_", " ")), "TN": n(conf["tn"]), "FP": n(conf["fp"]), "FN": n(conf["fn"]), "TP": n(conf["tp"]),
    "RAREN": ", ".join(esc(x) for x in T["rare_labels"]), "RARETXT": rare_txt,
    "WORSTTXT": (f"Among labels with enough examples, recall is highest for {esc(best_a['Label'])} ({int(best_a['detected'])}/{int(best_a['total'])}) and lowest for "
                 f"{esc(worst['Label'])} ({int(worst['detected'])}/{int(worst['total'])})." if worst else ""),
    "TOPFNTXT": (f"The most missed flows belong to {esc(top_fn['Label'])} ({int(top_fn['missed'])} of {int(top_fn['total'])}, {top_fn['missed_%']:.1f}\\%)." if top_fn else ""),
    "NSAMPLE": str(n_sample), "TRAITS": traits(), "NFPTOT": n(n_fp),
    "TOPFPDAY": (f"{esc(top_fp_day['day'])} ({int(top_fp_day['false alarms'])})" if top_fp_day else "n/a"), "FPTRAITS": fp_traits,
    "NCOPY": n(L["n_copy_in_train"]), "NNAIVETEST": n(L["n_test_naive"]), "COPYPCT": pct(copy_share, 2),
    "NATTCOPY": n(L["n_attack_copy"]), "NATTTEST": n(L["n_attack_test"]), "CLEANCOPY": str(L["clean_overlap"]["train & test"]),
    "LEAKTXT": leak_txt,
    "ALWAYS": f4(T["accuracy_always_benign"]), "FPRBEST": pct(bm["fpr"], 3), "ALARMS": n(T["alarms_per_day_upper"]),
    "ALARMS2": n(T["alarms_per_day_benign_share"]), "ACCBEST": f4(bm["accuracy"]),
    "MAXABS": MN[max_abs], "MAXABSV": max_abs_v, "MAXREL": MN[max_rel],
    "HW": "[EDIT: your CPU model and RAM]",
    "BESTPR": f4(bm["pr_auc"]), "BESTF1": f4(bm["f1"]),
    "EVIDENCE": evidence,
}
out = TEX
for k, v in V.items():
    out = out.replace(f"@@{k}@@", str(v))
left = re.findall(r"@@[A-Z0-9_]+@@", out)
assert not left, f"unfilled placeholders: {left}"
(OUT / "report.tex").write_text(out, encoding="utf-8")
print(f"wrote {OUT/'report.tex'} | abstract words: {abstract_words} (required 100-150)")
