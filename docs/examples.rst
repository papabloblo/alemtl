Examples
========

To check the revised SoftwareX results without training a model, start with
`Rebuild the tables from saved results`_. To run a small example of the API,
start with `Short examples`_. The table below maps each manuscript result to
the experiment that produces it.

.. list-table:: SoftwareX experiments
   :header-rows: 1
   :widths: 23 43 34

   * - Manuscript
     - Experiment
     - Main output
   * - Section 3.1, Figures 2 and 3
     - `Inspect learned task relationships`_
     - ALE profiles and similarity graph
   * - Section 3.2
     - `Change the curve comparison`_
     - Peers and feature scores for two metrics
   * - Section 3.3, Table 4
     - `Compare sharing strategies`_
     - ``performance.csv``
   * - Section 3.3, Table 5
     - `Compare errors on the same splits`_
     - ``paired.csv`` and ``prediction_sensitivity.csv``
   * - Section 3.4, Table 6
     - `Measure stability and partner recovery`_
     - ``stability.csv`` and ``partner_recovery.csv``
   * - Section 3.4, checkpoint selection
     - `Check whether sharing could affect the restored weights`_
     - ``checkpoint_sensitivity.csv``
   * - Section 3.5
     - `Measure the cost of updates`_
     - ``timing_summary.csv``

.. contents:: On this page
   :local:
   :depth: 2

Where to run the commands
-------------------------

The **source root** contains ``pyproject.toml``, ``examples/`` and ``src/``.
Use the `v0.1.0 release <https://doi.org/10.5281/zenodo.23011704>`_
(commit ``c7bbbb80226da6fe00c341aff324d5caea5ac4c5``) or the
``alemtl-0.1.0/`` directory included in the supplement.

The **supplement root** contains ``reproduce.py``, ``summarize.py``,
``results/``, ``summary/``, ``verification/`` and the source directory.
The two analysis scripts and the new results accompany the revision and
are distributed separately from the release. To use the supplement, start
in the directory containing the ZIP file.

.. code-block:: bash

   python3 -m zipfile -e alemtl-revision.zip alemtl-revision
   cd alemtl-revision
   sha256sum --quiet -c SHA256SUMS

The commands below use a Linux shell. The summary script needs only Python
3.10 or later. For training and plotting, run the following commands at the
**source root**. From the supplement root, first run ``cd alemtl-0.1.0``.

.. code-block:: bash

   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install -r requirements/softwarex.txt
   python -m pip install -e . --no-deps

Keep the environment active when changing directories. Use a new output
directory or filename for each training run. Commands with ``--smoke``
check that the workflow runs on a reduced budget. Their scores should be
excluded from comparisons with the manuscript.

Short examples
--------------

Run these eight independent commands at the **source root**. They generate
their own inputs. The first axis of a multitask batch indexes tasks.

.. code-block:: bash

   python -m examples.quickstart_synthetic
   python -m examples.quickstart_multisine
   python -m examples.multitask_model_layout
   python -m examples.compute_ale_profiles
   python -m examples.compute_task_similarity
   python -m examples.ale_similarity
   python -m examples.train_alefrechet
   python -m examples.compare_baselines

.. list-table:: What to look for in the output
   :header-rows: 1
   :widths: 35 65

   * - Module
     - Check
   * - ``quickstart_synthetic``
     - Tasks with 80, 120 and 50 observations give an input batch of shape
       ``(3, 16, 2)`` and a target batch of shape ``(3, 16, 1)``.
   * - ``quickstart_multisine``
     - Three tasks with 96 observations each produce inputs of shape
       ``(3, 16, 3)``.
   * - ``multitask_model_layout``
     - A shared encoder and separate heads map ``(3, 8, 4)`` to
       ``(3, 8, 1)``. A single task returns ``(8, 1)``.
   * - ``compute_ale_profiles``
     - The accumulated local effects (ALE) tensor has shape ``(3, 2, 10, 2)``.
       The last axis stores the input coordinate and its effect.
   * - ``compute_task_similarity``
     - The three-by-three matrix yields zero-based nearest peers ``[1, 0, 1]``.
   * - ``ale_similarity``
     - Three specified linear heads and 12 intervals give feature-level
       similarities of shape ``(3, 3, 2)``.
   * - ``train_alefrechet``
     - Two epochs with at most two batches each demonstrate scheduled updates.
       This demo updates ALE on validation inputs every epoch. The article
       uses training inputs.
   * - ``compare_baselines``
     - Single-task, Hard, Soft, MMoE, Cross-Stitch, PLE and MTAN each return
       ``(3, 8, 1)``. This checks forward passes without fitting the models.

See :doc:`notebooks` for interactive examples.

SoftwareX figures and prediction
--------------------------------

Inspect learned task relationships
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the following command at the **source root** to generate Figures 2 and 3.

.. code-block:: bash

   python examples/reproduce_nonlinear_figures.py --output results/nonlinear_figures

The script generates six nonlinear regression tasks with five features and
80 observations per task. The known pairs are (1, 2), (3, 4) and (5, 6).
On split 1101 it evaluates five strengths with seed 1201 and selects 1.
It then trains with seed 1301 and restores epoch 71 (index 70 in the
manifest). It recomputes ALE on training inputs at this checkpoint, so
the plots describe the restored model. Test data play no part in this step.

Open the following files in ``results/nonlinear_figures/``.

* ``nonlinear_ale_profiles.pdf`` shows the five features on task-specific
  standardized input scales. Centered, unit-variance curves emphasize shape.
* ``nonlinear_similarity_structure.pdf`` shows the matrix, the distribution
  of pair scores and a directed nearest-peer graph. The display averages the
  five feature similarities. Training sums them, which preserves the ranking.
* ``figure_manifest.json`` records validation scores, the selected checkpoint,
  peer IDs, versions and script hashes. ``checkpoint.pt`` stores the model
  weights and ``explanations.npz`` contains the plotted arrays.

In the reference run the three pair scores round to 0.59, 0.70 and 0.63.
The one-based peer list is ``[2, 1, 4, 3, 6, 5]``. The model learned with
similarity-guided sharing. To see how often these choices recur across
fits, see `Measure stability and partner recovery`_.

Change the curve comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reuse the previous checkpoint at the **source root**. This command holds
the fitted weights, split, ALE intervals and normalization fixed.

.. code-block:: bash

   python examples/custom_similarity.py \
       --checkpoint results/nonlinear_figures/checkpoint.pt

The example passes ``similarity_func=nearest_point_similarity`` to
``MultitaskSimilarity``. The callback takes two tensors of shape
``(batch, intervals, 2)`` and returns one similarity per pair. For each
point on one curve, it finds the closest point on the other curve in
the coordinate–effect plane. It averages these distances in each direction
and returns the exponential of the negative mean of the two averages.
This comparison ignores traversal order. The default Fréchet comparison
preserves it.

The script prints both peer lists, changes and feature scores for Tasks 1
and 2. Both rules give the same six peers here. Feature 4 is the most
similar and feature 1 the least similar for this pair. The two score
scales differ, so larger numbers across metrics need not imply better
prediction.

Compare sharing strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~

ALEMTL implements the soft parameter sharing method that
`Hidalgo, Rodriguez and Domínguez-Díaz <https://doi.org/10.1016/j.knosys.2026.117325>`_
developed for multi-task time-series prediction. The SoftwareX example
below applies the method to five regression datasets.

To produce Table 4 alone, run the release script at the **source root**.
It writes a LaTeX table for use with ``booktabs``. For all three tables,
use `Repeat the complete experiment`_ instead. Both routes run the same
prediction protocol, so only one run is needed.

.. code-block:: bash

   python examples/reproduce_revised_table.py --workers 2 --output results/table.tex

For a quick check on Linear 80 and Wine with two splits and six epochs,
use a separate file.

.. code-block:: bash

   python examples/reproduce_revised_table.py --smoke --workers 1 \
       --output results/table-smoke.tex

All five datasets are generated locally or supplied with scikit-learn.
The synthetic data use seed 271829, five features and three task pairs.
The linear dataset names distinguish sample sizes.

.. list-table:: Regression tasks
   :header-rows: 1
   :widths: 29 24 47

   * - Dataset ID
     - Manuscript label
     - Task definition
   * - ``clustered_sparse``
     - Linear 80
     - Six linear tasks with 80 observations each
   * - ``clustered_dense``
     - Linear 240
     - Six linear tasks with 240 observations each
   * - ``clustered_nonlinear``
     - Nonlinear
     - Six nonlinear tasks with 80 observations each
   * - ``wine_malic_acid``
     - Wine
     - Predict malic acid from 12 other measurements in three cultivars
   * - ``breast_radius``
     - Breast radius
     - Predict mean radius from seven other mean measurements in two
       diagnosis groups

The last two examples assume that the cultivar or diagnosis is known at
prediction time. Both are regression tasks. The experiment proceeds as follows.

1. For split seeds 1101–1105, randomly assign each task's observations
   to training, validation and test partitions in proportions 60/20/20.
   Within each partition truncate tasks to equal sizes. Fit each task's
   predictor and target standardization on its training data.
2. Fit independent networks (ST, ``single``), a shared encoder with separate
   heads (Hard, ``hard``), all-pairs soft sharing (Soft, ``soft``) and
   ALE–Fréchet sharing (AF, ``ale_frechet``). Use a 32-unit tanh layer, a
   linear head, Adam at 0.003, batch size 64 and 120 epochs. Restore the
   checkpoint with the lowest validation MSE on standardized targets.
3. For each dataset and split, use seed 1201 to fit ST and Hard once each.
   Fit Soft and AF at strengths 0, 0.01, 0.1, 1 and 10. For each of these two,
   select the strength minimizing validation macro-RMSE in original units.
   This gives 5 datasets × 5 splits × 12 fits = 300 selection fits.
4. Refit all four selected configurations with seeds 1301 and 1302. Each
   seed controls initialization and training-data order. Task-specific
   copies of a layer start with identical weights (``same_parameters=True``).
   Linear 80, Nonlinear and Wine fit in one training batch per epoch.
   For each of the 200 final fits, compute test RMSE in original units
   separately for each task and take the unweighted mean over tasks.
5. Average the two final scores per split. Table 4 reports the mean and
   sample standard deviation of these five split means. Lower is better.

AF recomputes ALE from training inputs every five epochs with eight intervals
and unit-variance curves. See `Choose an update interval and penalty`_ for
the conversion from a grid strength to the coefficient in the loss.

As a check, the Nonlinear row gives 0.60947 ± 0.03396 for AF and
0.61615 ± 0.02990 for Soft. For Breast radius, Hard has the lowest
mean (1.16355) and AF gives 1.16937. Use the paired results below to
see how these differences vary across splits.

Revision analyses
-----------------

Rebuild the tables from saved results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At the **supplement root**, run the following commands to reconstruct all
eight CSV files and compare them with the archived summaries. An empty
``diff`` output indicates identical files.

.. code-block:: bash

   python3 summarize.py results recalculated
   diff -r summary recalculated

The inputs are ``results/fits.json`` (200 final results, including the 50
AF matrices and peer lists) and ``results/timings.json`` (40 measured
fits). Inspect ``results/strengths.json`` for the selected strengths and
``results/environment.json`` for the machine and library versions.
``split_means.csv`` contains the intermediate scores for Tables 4 and 5.
``performance.csv`` gives the Table 4 means and sample standard deviations.

Repeat the complete experiment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At the **supplement root**, with the training environment active, choose a
new or empty directory for ``rerun``. The first argument is the source root.
The script checks the SHA-256 digest of ``examples/reproduce_revised_table.py``
and imports that source tree directly.

.. code-block:: bash

   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
   python reproduce.py alemtl-0.1.0 rerun --workers 4
   python summarize.py rerun rerun_summary

The prediction workers finish before the serial timing runs begin.
Compare ``rerun_summary/`` with ``summary/``. Numerical results can vary
with the environment, and elapsed times vary between runs. In the archived
repeat, all selected strengths and all 200 prediction records, including
the AF matrices, matched the first run byte for byte.

Compare errors on the same splits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Table 5 uses the same fits as Table 4. In ``paired.csv`` each split
contributes the AF split mean minus the corresponding comparator mean
before rounding. A negative difference favors AF. The CSV includes ST
alongside the Hard and Soft comparisons. ``lower``, ``equal`` and ``higher``
count the exact signs across the five splits. The relative change is
100 times the mean difference divided by the comparator mean.

In ``prediction_sensitivity.csv``, the run counts use the ten matched
split and seed combinations before averaging. A split has opposite signs
only when one seed favors each method. For Linear 80, AF improved on
Soft in all ten runs (mean paired difference −0.0154, SD 0.0068, −2.8%).
For Linear 240, AF improved on Hard on all five split averages but in
only six runs. The seeds favored different methods on four splits.

Each ``without_*`` column omits both seeds of the named split and averages
the other four paired differences. Wine is the only dataset where omitting
one split reverses the mean AF minus Soft difference. The five-split mean
was −0.0140 (SD 0.0536, two wins, one tie and two losses). The difference
on split 1104 was −0.1072. The mean without it was +0.0093.

The splits overlap, and earlier exploration informed dataset and model
choices. Treat these summaries as descriptive evidence for this workflow.

Measure stability and partner recovery
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For Table 6, the analysis recomputes the feature-mean similarity matrix
on training inputs after restoring each AF checkpoint, including fits
with selected strength zero. In ``fits.json`` checkpoint epochs and peer
IDs are one-based. Each task picks one other task. The diagonal is excluded.

* **Vary the seed.** Compare seeds 1301 and 1302 within each of the five
  splits. For T tasks, there are 5T directed peer comparisons.
* **Vary the split.** Hold the final seed fixed and compare the ten unordered
  pairs of splits for each seed. The 20T peer comparisons include the effect
  of retuning on each split.

In ``stability.csv``, agreement counts how often a task chooses the same
peer in two fits. The mean absolute score change uses the upper triangle
of each matrix, once per unordered pair. For Nonlinear, 28/30 peer choices
agree across seeds and 102/120 across splits. The respective mean absolute
changes are 0.031 and 0.082. For Wine the counts are 9/15 and 30/60.
Breast radius has only two tasks, so each has just one possible peer.
The agreement fields are blank, but the pair score can still change.

``partner_recovery.csv`` compares the selected peer with the known generating
partner on each synthetic dataset. In Nonlinear the correct partner was
selected 53 times in 60 choices. Task 2 selected Task 1 in 4 of 10 fits,
while Tasks 3–6 selected their partners in every fit. Comparing the complete
``peers`` lists in ``results/fits.json``, all six choices agreed in 5 of
20 split comparisons at fixed seed. Four of ten fits recovered all six
generating relationships. Two fits can agree on the same incorrect partner.

Check whether sharing could affect the restored weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Table 6 includes all 50 AF checkpoints. The trainer first forms groups
**after** epoch 5, so the penalty can first affect weights in epoch 6.
Eight fits used zero strength. One more fit (Wine, split 1101, seed 1302)
selected strength 10 but restored epoch 1. Its peer choices describe
the restored model before any similarity update could affect its weights.

In ``checkpoint_sensitivity.csv``, ``eligible_fits`` counts checkpoints with
``strength > 0`` and ``epoch > 5``. Both members of each split comparison
must meet these conditions and have the same seed. The 41 eligible
checkpoints gave similar agreement across splits on Nonlinear (61/72,
compared with 102/120 overall) and Wine (14/27, compared with 30/60).
Excluding checkpoints changes which splits contribute. This check assesses
sensitivity to that restriction and cannot isolate the effect of sharing.

Measure the cost of updates
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Section 3.5 times the Nonlinear example on one PyTorch CPU thread. The
script discards eight warm-up fits on split 1101, then rotates the order
of four configurations over five splits and two seeds. There are ten
measured fits per setting. AF keeps the strength selected at period 5 for
each split. Timing runs use validation data for final scoring. Test accuracy
at periods 10 and 20 was not evaluated.

.. list-table:: Reference timings from timing_summary.csv
   :header-rows: 1

   * - Method
     - Epochs between updates
     - Updates in 120 epochs
     - Median seconds per fit
   * - Soft
     - 0 (disabled)
     - 0
     - 0.84
   * - AF
     - 5
     - 24
     - 1.12
   * - AF
     - 10
     - 12
     - 0.85
   * - AF
     - 20
     - 6
     - 0.70

Wall time covers model construction, training, validation, checkpoint
restoration and scoring. It excludes data preparation, tuning and diagnostic
recomputation. At period 5 the median cumulative times were 0.22 s for ALE
and 0.31 s for similarity estimation and grouping. The median of their
combined share of each AF fit was 48%.

For each matched split and seed the overhead is
``100 * (AF_seconds / Soft_seconds - 1)``. The median was 34.0% with an
interquartile range of 32–36%. The update share measures time within AF.
Overhead compares the complete fits. The penalty calculations also differ,
with six directed pairs for AF and 15 unordered pairs for Soft. The timing
experiment does not isolate the effect of pair count.

On this same nonlinear example, the separate prediction runs gave AF
1.1% lower mean test macro-RMSE than Soft. Consider this gain alongside
the 34.0% median increase in fit time at a five-epoch interval.

To verify the second timing run (median overhead 32.7%), use its timing
records with the shared prediction results at the **supplement root**.

.. code-block:: bash

   mkdir -p repeated
   cp results/fits.json verification/timings.json repeated/
   python3 summarize.py repeated repeated_summary
   diff verification/timing_summary.csv repeated_summary/timing_summary.csv

Choose an update interval and penalty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a new dataset, start with ``ale_each_epochs``, ``similarity_each_epochs``
and ``keep_similarity_epochs`` all set to 5. This keeps groups active
between updates. For a lower update cost, try 10 or 20 for all three
settings and reassess validation error and peer stability at each interval.
Compare the one-based checkpoint epoch with the interval. If the checkpoint
falls at or before the first update, consider a shorter interval and
validate again. For inspection alone, compute ALE once at the restored
checkpoint.

For each interval, tune the grid strength ``alpha`` on validation data.
With ``T`` tasks and ``F`` features, pass the coefficient to
``MultiTaskLoss`` as ``l2_penalty``. Use ``alpha / (T * F)`` for AF or
``2 * alpha / (T * (T - 1))`` for Soft. A strength of zero removes the
penalty. The penalty uses the weights of explicitly soft-shared modules
and excludes biases.

To check the AF coefficient for the nonlinear example, run this Python
snippet from the **source root**. It builds the model and loss without
training.

.. code-block:: python

   from torch import nn
   from examples.reproduce_revised_table import build_model
   from alemtl.training import MultiTaskLoss

   alpha, T, F = 1.0, 6, 5
   model = build_model("ale_frechet", T, F)
   loss = MultiTaskLoss(
       model, nn.MSELoss(reduction="none"), l2_penalty=alpha / (T * F)
   )
   assert loss.l2_penalty == 1 / 30

Pass this loss to ``MultiTaskTrainer`` as ``loss=loss``. In v0.1.0, the
trainer's ``l2penalty`` argument only sets the value shown in the training
banner. To display the coefficient used for optimization, pass
``l2penalty=loss.l2_penalty`` to the trainer as well.

Validation selected zero for AF in four of 25 dataset and split
combinations. On Wine it selected the upper limit of 10 on three of five
splits. If validation repeatedly favors the upper limit on new data,
consider extending the grid before testing. We did not evaluate a wider
grid in the reported experiments.

Additional experiments
----------------------

Run these commands at the **source root**. The compact comparison and
the forecasting experiments use different data and training budgets
from Tables 4–6. Keep their results in separate directories.

Compact regression comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This offline CPU experiment compares ST, Hard, Soft and AF on two datasets.

* **Multi-Sine interpolation** has five synthetic tasks, each with 512
  randomly sampled inputs and Gaussian noise. The forecasting example
  below uses chronological data.
* **Diabetes** uses 442 observations from ``load_diabetes(scaled=False)``.
  The two sex codes and age below 50 or at least 50 define four cohorts.
  Sex is excluded from the predictors. These tasks illustrate data handling
  and have no clinical validation.

Data seed 1729 fixes a 60/20/20 split per task. Each partition is truncated
to the smallest task size and training rows determine the scalers. Methods
and seeds share the retained rows. The reported sample SD therefore measures
variation across model seeds at a fixed split.

**Release defaults (40 fits).** Run the comparison, then check every saved
prediction archive and rebuild the tables without retraining.

.. code-block:: bash

   python -m examples.reproduce_compact_table --out-dir results/compact_default
   python -m examples.reproduce_compact_table --summarize-only \
       --out-dir results/compact_default

The release uses seeds 0–4, 100 epochs, learning rate 0.0001, strength 1,
30 ALE intervals, an update every 10 epochs and group retention for 3 epochs.

**Alternative configuration (24 fits).** Specify all changed settings
explicitly to run the earlier three-seed protocol with the release script.

.. code-block:: bash

   python -m examples.reproduce_compact_table --out-dir results/compact_24 \
       --seeds 11 22 33 --epochs 60 --intervals 8 \
       --update-every 5 --keep-similarity 5 \
       --learning-rate 0.003 --regularization 0.01
   python -m examples.reproduce_compact_table --summarize-only \
       --out-dir results/compact_24

Both configurations use a width-16 tanh network, Adam, batch size 64 and
one CPU thread. There is no strength search. Validation MSE selects the
checkpoint. ``table.csv`` and ``table.tex`` report macro-RMSE in original
units, its sample SD over seeds and mean training time. Timing includes
validation, scheduled updates and the trainer's final test pass. The
separate prediction audit and file writing fall outside the timer.

Keep ``manifest.json``, ``runs.csv``, ``runs.json``, dataset arrays, row IDs,
scalers, checkpoints, training logs and predictions together. To check the
installation with two epochs and one seed, use a fresh directory.

.. code-block:: bash

   python -m examples.reproduce_compact_table --smoke \
       --out-dir results/compact_smoke

Multi-Sine and Electricity figures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The earlier forecasting examples train AF and export ALE profiles, similarity
matrices, plots and training summaries. Multi-Sine uses seed 9, updates every
five epochs and keeps groups for three. Electricity uses seed 0, updates
every ten epochs and keeps groups for ten. The default Electricity plot
shows the first 50 tasks while training uses all available meters.

.. code-block:: bash

   python examples/reproduce_softwarex_illustrative_examples.py \
       --section figures --example all --prepare-electricity \
       --data-root data/interim --out-dir results/forecast_figures

Use ``--example multisine`` and omit ``--prepare-electricity`` for a
synthetic-only run. For Electricity, use the preparation flag to fetch
missing data or point ``--electricity-data-dir`` to existing processed files.
Look for ``multisine_interpretability`` and ``electricity_similarity_structure``
in the figure outputs. The revised manuscript uses the nonlinear figures above.

Six-dataset forecasting benchmark
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The full benchmark uses Multi-Sine, Polynomial, Exchange, METR-LA, NN5
and Electricity. It reruns previously selected configurations for AF, Soft,
Cross-Stitch, Hard, single-task MLP, PLE and MTAN. Training allows up to
1,000 epochs with early-stopping patience 25. The usual seeds are 0–9.
METR-LA and Electricity use 0–4, except for Electricity Cross-Stitch (0–3).

For a small offline check, isolate the reduced synthetic data from the
full data directory.

.. code-block:: bash

   python examples/reproduce_softwarex_illustrative_examples.py \
       --section benchmark --benchmark-datasets multisine polynomial \
       --benchmark-methods ale_frechet soft hard --smoke --max-batches 1 \
       --data-root results/forecast_smoke/data \
       --out-dir results/forecast_smoke/output --device cpu

The full command below can download missing real datasets and can require
substantial time and memory. See :doc:`datasets` for source details, caching
and preprocessing. To prepare Exchange, METR-LA and NN5 separately, run
``python scripts/prepare_real_datasets.py --dataset all --data-root data``.

.. code-block:: bash

   python examples/reproduce_softwarex_illustrative_examples.py \
       --section benchmark --prepare-real-datasets --prepare-electricity \
       --data-root data/interim --out-dir results/forecast_benchmark

The output root contains ``reproduction_manifest.json``. Inside ``benchmark/``,
``benchmark_runs.csv`` records individual runs, ``benchmark_mean_std.csv``
aggregates scores, ``illustrative_rmse_table.csv`` and
``illustrative_rmse_table.tex`` give the formatted comparison, and
``illustrative_average_ranks.csv`` gives the ranks.

Exploratory Exchange variant
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An earlier draft compared ST, Hard, Soft and AF on seven ECB currency
series in place of Breast radius. It used one chronological 80/10/10
split and initializations 1301–1310. Its SD describes variation across
initializations on that single split. The release includes the data
preparation step below. The draft comparison script is outside v0.1.0,
and the seven-method forecasting benchmark uses its own seed schedule.

.. code-block:: bash

   python scripts/prepare_real_datasets.py --dataset exchange --data-root data

Reference environments and data
--------------------------------

The release CPU reference used Linux, Python 3.12.14, PyTorch 2.14.0+cpu,
NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 2.2.3 and
Matplotlib 3.11.2. The release table command uses two workers with one
CPU thread each. The revision ran on an Intel Core i7-8700 under Linux with
Python 3.12.3, the CPU device of PyTorch 2.14.0+cu130, NumPy 2.5.3,
pandas 3.0.6, SciPy 1.18.1 and scikit-learn 1.9.1. All 20 Table 4 entries
matched the release reference to five decimal places for both mean and SD.

See :doc:`reproducibility` for distribution checks. The wheel verification
workflow tests an installed package in a clean environment, runs the table
smoke test, regenerates the nonlinear figures, checks the custom similarity
example and builds the documentation with warnings treated as errors.

* Pedregosa et al. (2011), `Scikit-learn: Machine Learning in Python
  <https://jmlr.org/papers/v12/pedregosa11a.html>`_.
* Aeberhard and Forina (1992), `Wine <https://doi.org/10.24432/C5PC7J>`_,
  UCI Machine Learning Repository.
* Wolberg et al. (1993), `Breast Cancer Wisconsin (Diagnostic)
  <https://doi.org/10.24432/C5DW2B>`_, UCI Machine Learning Repository.
* Scikit-learn, `Diabetes dataset
  <https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset>`_.
