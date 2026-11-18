# Measurement code and outputs

This is the code and the recorded outputs of the measurements reported in the paper. Everything below runs with Python 3
and the standard scientific stack (numpy, pandas); no other dependency is needed.

## Data

The eighteen collections are public: they are fetched from OpenML and from the UCI archive by `fetch_sets.py`, which
writes one `.npz` file per collection into `sets/`. `clean_sets.py` then keeps only the collections whose number of
points, number of attributes and number of classes match the documented dataset, which is why the paper reports eighteen
and not more.

```
python fetch_sets.py     # downloads the public data into sets/
python clean_sets.py     # keeps the collections whose shape matches the documented dataset
```

## Experiments

```
python table_new.py      # the collection table: readings, spreads, bands, kappa, sample budget
python verdict_many.py   # the verdict table: ninety six maps, accuracy ratios
python geometry.py       # the four spaces of known dimension
python deviation.py      # the error of a reading against the count in the ball
python dist.py           # the distance from the level, against the spread of the estimators
python modern.py         # the learned representation, truncated and pruned
```

Each script writes a `.json` file with the numbers it computes; the JSON files in this folder are the ones the paper
quotes. The mapping from a table in the paper to a file is: the collection table and the band figures to `table_new.json`,
the verdict table to `verdict_many.json`, the table of known dimension to `geometry.json`, the deviation figure to
`deviation.json`, the paragraph on the distance from the level to `dist.json`, and the table of the learned
representation to `modern.json`.

## Notes

The band is defined as the ratio of the saturation scale, at which a ball holds a fifth of the sample, to the resolvable
scale, at which it holds a single neighbour. The spread of a collection in the first table is the range of the five
estimators divided by their median. The sample budget is one hundred raised to the reading, the number of points needed to
resolve the space at one part in a hundred.
