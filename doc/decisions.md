# Decisions

What ResonanceNet is and what was decided about it, with the reasons.
A decision that was given up stays here with what replaced it.

## What it is

ResonanceNet trains one neural network on the graphics cards of many
machines that do not trust one another. A contribution to the training
is checked, and whoever contributes gets the model.

It is no currency. Nothing here orders payments, and nothing is mined.
Until 31 December 2026 the same training was a part of a ledger,
FlowCoin (github.com/Kristian5013/flowcoin), whose blocks were to pay
nine tenths of their coins for it. That was given up. A ledger and the
training of a model are two things that have nothing to do with each
other, and joined in one set of rules every rule of the one became a
rule of the other: the corpus could not change without a vote or an
owner, the model took its steps at the pace of the blocks, and whoever
found a block decided whose work was counted. Apart, each is simpler
than its half of the two together.

## A run

- A run is the training of one model. The shape of the model, its size
  and the length of what it reads at once are chosen when the run
  begins, and do not change in it.
- The corpus of a run lies on a seed node, all of it. A participant
  does not hold the corpus: it is given the shards that it is to train
  on.
- The corpus is named by digests, a part by the number of its bytes and
  the root of a tree over its chunks (`src/corpus.h`). So a shard is
  checked against what the run names, whichever machine it came from.
- The corpus of a run may change. How is not decided.
- No part of this finds its peers or carries its data through
  BitTorrent. A network that only shares what its members hold does not
  keep a corpus that none of them holds whole.

## The base

The code began as what was carried over from FlowCoin, at its commit
`2a677a2`, with its tests:

- The engine (`src/engine`), which trains a model and runs it, to the
  same bytes on every machine: on a processor, on the cards of NVIDIA
  through programs in PTX, and on any other card through Vulkan.
- The digests of a corpus (`src/corpus.h`) and the tree that they stand
  on (`src/tree.h`).

The reasons for the engine are written in the document of the code that
it was taken from, and move here as each part is taken up again.

What FlowCoin checked a contribution by was not carried over: a way
drawn through the work of a contribution, with every result of every
operation a leaf of one tree. It serves a network in which nobody is
trusted and nothing is to be computed twice. Here a seed node is there
to ask, and the engine gives the same bytes on every machine: a shard
that two machines have computed comes to one digest, or one of the two
is wrong.

## Not decided yet

- Who orders the steps of a run and joins the gradients.
- Whether a contribution is computed a second time, by whom and how
  often. One wrong gradient that is joined harms the model, so
  something has to tell that a contribution was computed.
- How the corpus of a run changes.
- How a participant that has contributed gets the model, and what
  keeps it from one that has not.
- The shape of the first model and the length of what it reads at
  once. What a card with 32 gigabytes carries is to be counted first.
- What a token is: a byte, as in the base, or an entry of a table.
- How the shards and the model travel between the seed node and the
  participants.
