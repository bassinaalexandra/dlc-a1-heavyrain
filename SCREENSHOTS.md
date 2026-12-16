# Screenshots for Appendix A (what to take, from which cell)

Rules from the assignment: every screenshot shows **both the code cell and its output**, with the **execution counter** `[n]` visible,
and gets a caption `Fig. A<n>. Task <k>: <what>`. A result in the report without a matching screenshot is treated as unverified.

Before you start: run each notebook once with "Restart Kernel and Run All Cells" so the counters go 1, 2, 3 ...
On a Mac: `Cmd + Shift + 4`, then drag a rectangle around the cell (code and output together); a long cell can be shown in two images or scrolled.
The numbering below matches the placeholders in `report.tex` (A1 ... A21).

| Fig. | Task | Notebook | Cell to capture (look for the markdown heading above it) |
|---|---|---|---|
| A1 | 1 | 01 | Step 2: label distribution per day (table and bar chart) |
| A2 | 1 | 01 | Step 3b: exact duplicates and conflicting labels |
| A3 | 1 | 01 | Step 4: the final audit table |
| A4 | 2 | 01 | De-duplication cell: row counts before and after |
| A5 | 2 | 01 | Step 5: pipeline, `fit_transform` on train and `transform` on val/test |
| A6 | 2 | 01 | Step 6: overlap check, `0 / 0 / 0` |
| A7 | 2 | 01 | Step 4: split sizes and label counts per split |
| A8 | 3 | 02 | Logistic regression search loop and its table |
| A9 | 3 | 02 | HistGradientBoosting search loop and its table |
| A10 | 4 | 02 | `class MLP` |
| A11 | 4 | 02 | `train_mlp` with early stopping |
| A12 | 4 | 02 | Learning curves |
| A13 | 4 | 02 | Three seeds: table, mean and standard deviation |
| A14 | 4 | 02 | Parameter count, training time, inference time per 10,000 flows (same cell as A13 shows them; the model printout cell shows the parameter count) |
| A15 | 5 | 03 | Step 1-2: the evaluation cell and the metric table |
| A16 | 5 | 03 | Confusion matrix of the best model |
| A17 | 5 | 03 | Recall per attack label with counts |
| A18 | 5 | 03 | Step 4: the inspected misclassified flows (12 flows shown) |
| A19 | 6 | 04 | The naive pipeline code |
| A20 | 6 | 04 | Count of test rows with a copy in train |
| A21 | 6 | 04 | Side-by-side metrics, naive vs clean |

After the screenshots are in, replace each `[insert screenshot]` box in `report.tex` with
`\includegraphics[width=\columnwidth]{figures/A1.png}` (put the files into `report/figures/`).

## Things you must fill in by hand (search `[EDIT` and `TEAMNAME` in report.tex and README.md)

- team name and authors, contribution table with commit hashes (Appendix B);
- the AI-use disclosure: list what you personally verified;
- your hardware (CPU model, RAM) in the Limitations paragraph and in the README.







