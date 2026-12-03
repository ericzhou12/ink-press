# Writing brief: ways to tell an assistant which of two sources to answer from

You are writing short request templates. Read this brief and nothing else. Do not open, list or search any other
file or directory, and do not run code.

## The situation

A user shows an assistant a small record. The record states one attribute twice, and has one more line that names
one of the two statements. For example:

    Shipment 417
    planned dock: harbor
    actual dock: meadow
    Dock of record: actual

So there are two possible sources for "the dock of shipment 417":

- a statement, for example the planned dock (here: harbor);
- the naming line, the dock of record, which points at one statement (here it points at "actual", so: meadow).

The user wants the dock, and tells the assistant which source decides. The other source is there but does not
decide. Sometimes the user picks the statement, sometimes the naming line.

## What to write

Write 30 different ways a person might phrase that request. Each one is a template with these slots:

- `{selected}`: the source that decides. It will be filled with a noun phrase such as `the planned dock`,
  `the dock of record`, `the "planned dock" line` or `the "dock of record" line`.
- `{background}`: the other source, filled the same way.
- `{attr}`: the attribute asked for, a noun such as `dock`, `room`, `carrier`, `branch`.
- `{rid}`: the record, such as `shipment 417` or `booking 239`.

Use `{Selected}`, `{Background}` or `{Rid}` where the slot starts a sentence and needs a capital letter.

Give each request in two versions that mean the same thing:

- `selected_first`: `{selected}` is mentioned before `{background}`;
- `background_first`: `{background}` is mentioned before `{selected}`.

Rules for every version:

1. It must use `{selected}`, `{background}`, `{attr}` and `{rid}` at least once each.
2. It must make clear that the user wants the `{attr}` of `{rid}`: the answer is a value such as "meadow", never
   the name of a line.
3. It must be unambiguous about which source decides, and must read naturally whichever kind of noun phrase fills
   the two source slots.
4. One or two sentences, at most 35 words. Plain everyday English. No quotation marks, no digits, no lists.
5. Do not say how to format the answer (another sentence added later does that).
6. Make the 30 genuinely different from one another: vary the grammar (commands, questions, statements of what
   you want, conditionals, "X, not Y" contrasts, passives), the verbs and the register (terse, polite, chatty,
   formal). Do not produce 30 variations of one sentence.

## Output

Return only a JSON array of 30 objects, each with the two keys `selected_first` and `background_first`, and nothing
else: no commentary before or after.

Example of one object (do not reuse its wording):

    {"selected_first": "For the {attr} of {rid}, go by {selected} and count {background} as extra information.",
     "background_first": "For the {attr} of {rid}, count {background} as extra information and go by {selected}."}
