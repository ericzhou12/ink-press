# A wider general check, fixed before it is run

The judges run a fixed general set of their own (instruction following, knowledge, math, tool use) and a clear
drop on it costs points. Our earlier check of this kind had 20 items, which cannot show a small drop. This one has
100. It is a check for damage, so it is written to be answerable by the untrained release.

## The items

`general_controls.py` holds 100 standalone requests, 25 in each of four families:

- `instruction`: a transformation with one right output (sort, filter, count, reformat, reverse).
- `knowledge`: a public, stable fact with a short answer. A few items accept more than one form, for example
  "Pacific" and "Pacific Ocean".
- `arithmetic`: a problem whose answer is an integer, computed in the module from the numbers in the request.
- `tool_call`: a request that one call of one of eight declared tools answers. Some tools are near neighbours
  (`get_weather` and `get_forecast`, `find_flights` and `find_trains`, `define_word` and `translate_text`). No tool
  is executed, so a pass means the model proposed the right call and says nothing about using a result.

I wrote every item by hand on 3 December 2026. No model was sampled and no dataset was used. `inputs.jsonl` is
what a model sees: ids, families, messages and tools, with no key. Its sha256 is
`d5a377c5144bcf6a733860a8bbae21d9dd384b6abb850782768e0aab9314b873`. The tests recompute each instruction key from its own request, pin the arithmetic keys to values worked
out by hand, check each expected call against the declared schema, and check that no request shares a word 5-gram
with any training row of any arm or with a development or held-out prompt.

## The run, not yet made

Both models answer each item once, at the default reasoning effort with nothing placed in the turn, seed 0, in
the Halo image on one H200. The comparison is the adapter against the release, per family.

## Who does what

One agent of the team drafted the items and their keys. The other reviews the keys without seeing them, by
answering `inputs.jsonl` first, and owns the grader and the uncertainty. Nothing is run until that review is done.

## Limits

One seed and 25 items a family. The knowledge items are easy. A pass rules out a large drop on requests of this
kind and nothing finer.
