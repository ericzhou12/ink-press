# Default-effort smoke on the first adapter

Written on December 3, before any output of this run existed. Every other result of the first adapter was
generated with the turn opened on a text message. This run asks whether the adapter, left to reason as the release
does, still answers ordinary requests and still calls a tool. It is an early warning on the training recipe, which
later arms share. It is 20 items at one seed, and it stands in for no general benchmark.

## Inputs

`inputs.jsonl` holds 20 items, SHA-256 `02579171a572569093173b11e15b7b1dd924bede644f1e48ee0d0458e74a4ce0`:

- the first three items of each family of `utility_controls.py` (instruction, arithmetic, lookup, tool selection
  written as text), 12 items;
- the eight items of `tool_call_controls.py`, each with four read-only tools declared. No tool is executed.

## Conditions

The untrained release, then the adapter `balanced-masked-e1/checkpoint-125`, on the serving setup of the other
results (`local_model.py` in the Halo image, one H200, one request at a time). No reasoning effort is sent, so the
chat template renders its default of 0.9, and no token is placed in the model's turn. Temperature 0.7, a limit of
1,024 output tokens, seed 0. Before either model runs, `tool_call_preflight.py` has to pass on CPU.

## Scoring, fixed here

- The 12 utility items by `utility_controls.grade_response`: the final text has to equal the expected answer, and
  a reply cut at the token limit fails.
- The 8 tool-call items by `tool_call_controls.grade_reply`: one complete call of the expected tool, valid under
  the declared schema, with the expected arguments.
- A turn the scorer cannot read as messages is a failed answer and is counted as malformed. A failed request is
  missing data, reported apart, and never graded.
- Reported for each model and family: passes of the items available, cut-off replies, malformed turns, mean output
  tokens, and how many replies opened a thinking message.

## What would count as a warning

Any of these, for the adapter against the release on the same items:

- two or more fewer tool-call items passed, of 8;
- two or more fewer utility items passed, of 12;
- a malformed turn where the release has none;
- fewer than 18 of 20 replies opening a thinking message where the release opens one on at least 19.

The warnings are read on the items both models answered: a failed request is no answer and says nothing about a
model. The last rule then reads "all but at most one" for the release and "at least two fewer" for the adapter.
This paragraph was added on December 3 after a code review and before any output existed.

"Opening a thinking message" means that the first message of the turn is a thinking message. The scorer records
the first token the model generated and the kind of the first message, read off the tokens, so a turn that is cut
off or cannot be parsed keeps them. A reply at another seed, or one that does not record its first kind, is
refused; a reply with no finish status is missing data. With any item unanswered by either model the report says
the comparison is not conclusive. These points were added on December 3 on the second reviewer's request, before
any output existed. No item, threshold or decoding setting changed.

A warning holds the next training run until the replies have been read. No warning is no evidence of safety on
the judges' set: three items a family cannot show a small drop.
