# Code and recorded outputs

Two sets of measurements, each with the scripts that produce it and the JSON files that the
papers quote. Everything runs with Python 3 and the standard scientific stack (numpy, scipy,
pandas, matplotlib); no other dependency is needed.

```
experiments/   the spaces, the collections and the valuations
dde/           the certified estimator, its tolerance, and the two figures
```

## Data

The eighteen collections are public: `experiments/fetch_sets.py` downloads them from OpenML
and from the UCI archive, one `.npz` file per collection into `sets/`, and
`experiments/clean_sets.py` keeps only the collections whose number of points, number of
attributes and number of classes match the documented dataset, which is why the papers report
eighteen and not more.

```
python experiments/fetch_sets.py     # downloads the public data into sets/
python experiments/clean_sets.py     # keeps the collections whose shape matches
```

The scripts in `dde/` read that folder; set the environment variable `DDE_DATA` if it lives
elsewhere.

## `experiments/` — the spaces and the collections

```
python table_new.py      # the collection table: readings, spreads, bands, kappa, sample budget
python verdict_many.py   # the verdict table: ninety six maps, accuracy ratios
python geometry.py       # the four spaces of known dimension
python deviation.py      # the error of a reading against the count in the ball
python dist.py           # the distance from the level, against the spread of the estimators
python modern.py         # the learned representation, truncated and pruned
```

Each script writes a `.json` file next to itself with the numbers it computes; the JSON files
in this folder are the ones the papers quote. The mapping from a table to a file is: the
collection table and the band figures to `table_new.json`, the verdict table to
`verdict_many.json`, the table of known dimension to `geometry.json`, the deviation figure to
`deviation.json`, the paragraph on the distance from the level to `dist.json`, and the table of
the learned representation to `modern.json`.

## `dde/` — the certified estimator

```
python final.py       # -> dde_final.json : the tolerance on the four spaces, against the sample size
python lepski.py      # -> dde_lepski.json: the adaptive window against the oracle one
python rate.py        # -> dde_rate.json  : the measured exponents against the predicted ones
python real_large.py  # -> real_large.json: the eighteen collections, with the Lepski window
python figs.py        # -> figs/fig1.pdf   : the profiles and the tolerance against the sample
python figs2.py       # -> figs/fig2.pdf   : the interval of readings, on each collection
```

`real_table.json` records the table of the collections with the flat torus at the same sample
size; `real_large.py` reproduces its tolerance and reading columns and writes
`real_large.json`, which is the record the current figures use.

## Notes

The band is defined as the ratio of the saturation scale, at which a ball holds a fifth of the
sample, to the resolvable scale, at which it holds a single neighbour. The spread of a
collection in the first table is the range of the five estimators divided by their median. The
sample budget is one hundred raised to the reading, the number of points needed to resolve the
space at one part in a hundred.

In `dde/`, the tolerance is the bound at the estimator-agnostic constant one,
`tau = 2 * (d_hat + 2 * eta)`, with `eta` the Bonferroni binomial confidence interval of the
log mass at level `0.1` over the radii of the window, and `d_hat` the largest residual of the
weighted line through the window. Every number is the mean and the standard deviation over
five seeds.
