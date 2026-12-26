# Smart Form Generation (יצירת טפסים חכמה)

## What smart generation does

Statistiloto can generate lottery forms (six-number combinations) using the
lottery-tree algorithm. The generation considers historical frequency patterns
to produce combinations.

## How it works

1. The lottery-tree algorithm builds a frequency tree from the selected archive.
2. It ranks numbers and groups by historical frequency.
3. It generates combinations that are **non-winning** — i.e. combinations that
   have not appeared as a winning draw in the historical archive.
4. You can include "lucky numbers" that must appear in every generated
   form.

## What you can choose

- How many forms to generate.
- The form size (6 numbers is a regular lotto form; larger sizes are systematic forms).
- Lucky numbers that must appear in every generated form.
- Whether to lean toward frequent (hot) or infrequent (cold) numbers.
- An optional archive window: the range of past draws the frequencies are taken from.

## Important note

Generated forms are based on historical patterns but, like all statistics in
Statistiloto, they do **not** have a higher probability of winning. Each draw is
independent and random. The generation feature is an exploration tool, not a
prediction.

## Strong number

Generated forms include a separate strong number (מספר חזק) when applicable.
The strong number is not part of the six-number group frequency analysis.
