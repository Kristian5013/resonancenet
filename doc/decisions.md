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
# From the document of FlowCoin

The reasons that FlowCoin wrote for the training, the corpus and
the model, at its commit `2a677a2` of 31 December 2026. They move
here as each part is taken up again.

One graphics card cannot train a large model in a useful time; thousands
of them can. Work that secures a ledger and leaves a trained model behind
is worth more than work that leaves nothing.

The model has no fixed size. It starts small, with 3 million parameters,
and grows with the training that went into it, up to 30 billion: the
number of its parameters follows the number of training tokens that the
blocks record as verified, so a model is never larger than the work
behind it. It grows in small steps, a layer or 64 of width at a time,
and the weights that a step adds are zero: the model computes after a
step what it computed before it, and the training goes on from there.


The model takes its steps with the blocks. A block names a model: its
weights, and the two means that Adam keeps for each of them. Whoever
takes part computes with that model, on its own cards, the gradient of
the weights over the stretch of the corpus that the block gives it, and
publishes the gradient. The gradients are joined, every node that
trains makes one step of Adam with them, to the same bytes on every
machine, and a later block names the model that comes of it. So the
chain of the model is the chain of blocks, and no step of the training
starts from anything but a model that the chain names.

What a block names of a model is one digest: the root of a tree over
four roots, of the weights, of the first of the two means, of the
second, and of the matrices of the format that are made of the weights.
Each of the first three is a tree over the floats of every matrix, and
the fourth a tree over the vectors of every matrix: it is the root that
a way is held against, so a node that holds ways needs no weight and no
mean, and two digests bring that root to what the block names.

A stretch is many batches. A participant computes them one after
another, each with the same model, and the gradient that it publishes is
the sum of theirs, as matrices of the format of the engine: for each
matrix of the model the one nearest to the sum, at four and a half bits
for a weight. It makes no step of its own.

Until 31 December 2026 it did. The training went in rounds of 144
blocks: a participant took the model of the round, made hundreds of
steps with it, each from the weights that the step before had left, and
published how the weights had changed, and the changes of a round were
joined into the model of the next. Training in which the participants
meet only after hundreds of steps of their own came to the quality of
training in one place where it was tried (DiLoCo, arXiv 2311.08105),
and nothing as large as the model travels for every step then. It was
given up for the check. A contribution is checked by a way through one
of its steps, as below, and a way checks a step against what the step
starts from. From its second step on, such a contribution started from
what it had computed itself.

- Tried as the ways were, on the small model: with every matrix of the
  model made zero before a step, a thousand ways of a thousand through
  that step hold, the step leaves every weight as it was, and every one
  of its multiplications stands behind a result that is all zeros. With
  the matrices of the blocks alone made zero it is 95 in a hundred of
  them, and only the embedding and the output matrix go on learning.
- So one wrong result, in the one step that puts the model there, saves
  the work of every step after it, and only the way that falls into
  that step meets it: one way in as many as the contribution has steps.
- A rule against zeros does not close that. A half of a block is dead
  as well where its first matrix keeps every number between the two
  matrices below zero, with no zero in the model, and a model that was
  trained has dead numbers too. A check of Adam from step to step holds
  Adam, and not the gradients that it is given. And ways enough to meet
  the one step are as many as the steps.
- Computing a contribution again in full was weighed, twice. Where
  every node does it the check is exact and trusts nobody, but then all
  compute the same, and a network of a thousand cards trains at the
  speed of one. Where one participant does it, drawn by lot, the work
  is done twice and no more, but a key costs nothing: whoever has many
  keys checks its own contribution as often as its share of the keys,
  and a rule on who may check is seats that are earned and lost, or a
  deposit.

A step that starts from a model of the chain starts from what every
node has, and nothing can be put there in the place of the work.

A token is a byte. The model reads and writes the 256 values of a byte,
so nothing enters the rules but the data. A table of tokens would be a
file that somebody made, which every node has to hold to the same
bytes. A byte says about a quarter of what a token of such a table
says: the same text takes four times the places of a model.

How the model is to take its steps was measured before a rule was
written, with the small model of bytes that the choices of the engine
were measured with, 128 numbers wide with three blocks, trained by the
engine on a card. A batch is 64 sequences of 64 tokens, of text of
four kinds from one machine, and the measure is the loss on text of
all four that the model was not trained on. Every participant computes
the gradient of one batch with the model as it stands, the gradients
are joined by their mean, and the model takes a step. A number is of
one run.

- For the same tokens, steps from one model teach more than steps of
  one's own that are joined afterwards. Eight participants with 16 000
  batches between them came to 1.484 where the gradients of eight
  batches were joined at each of 2000 steps, and to 1.573 where each
  made fifty steps of its own between two joins. Sixty-four came to
  1.894 with 250 steps of the model, and to 2.223 where they met five
  times.
- What decides is how many steps the model takes, and not how many
  tokens stand behind a step. 144 steps came to 2.335 with eight
  batches a step, to 2.229 with 64 and to 2.199 with 512. With 64
  batches a step, 336 steps came to 1.758, 504 to 1.654 and 1008 to
  1.535. One participant alone, with a step after every batch, came to
  1.445 with the 16 000 batches.
- A gradient is joined into the model that it was computed with. One
  that is joined into a later model does harm. With 64 batches a step,
  1008 steps came to 1.678 where the model had taken one step in
  between, to 1.895 with two, to 2.133 with three, to 2.656 with six
  and to 3.000 with twelve. So a step every second block with nothing
  late, the 504 steps above, teaches more than a step at every block
  with every gradient one step late; and a step every third block more
  than a step at every block two late.
- Rubbish does harm by its share, and the rule of joining decides how
  much. Measured on changes of fifty steps, of eight participants with
  two of them trained on noise: the mean of the changes came to 1.705,
  a mean in which no change counts for more than the middle one of them
  in size to 1.660, and the middle one of the eight changes of each
  weight to 1.638. With nobody on noise the middle one costs 0.005.
- Computed twice, a batch gives two gradients that differ only in how
  they were rounded, and the middle one of each weight costs nothing
  there. With a step after every batch and 2000 steps, in three runs of
  each kind: one computation came to 1.633, 1.660 and 1.637, and the
  middle one of three computations to 1.630, 1.643 and 1.638. Of an even
  number the middle one is the mean of the two in the middle: of four it
  came to 1.630.
- A number that was changed on purpose moves the middle one nowhere.
  With one of three gradients turned round and made ten times as large,
  the middle one came to 1.631, as with nobody lying, and the mean of
  the three left nothing of the model; so did the mean of two. With two
  of five turned so it came to 1.631. A gradient that was computed as
  the engine computes it, but of noise in the place of text, harms
  little either way: with one such of three the middle one came to 1.659
  and the mean to 1.633.
- For an even number the one of the two in the middle that is nearer to
  zero was weighed, as what a liar moves least. It fails where half of
  them lie: with one of two computed on noise the model learned nothing,
  where the mean of the two came to 1.653, and with two of four it came
  to 3.42 against 1.651. A weight goes as far as the rate says whatever
  the size of its gradient, so a gradient that is smaller is not a
  smaller harm.
- A gradient travels as matrices of the format, each the nearest to it,
  at no cost that was measured. One computation came to 1.627 and 1.655
  so, where floats came to 1.633 and 1.660, and the middle one of three
  to 1.633 and 1.650. Rounded at random it was no better, 1.641 and
  1.663. In two bits for a weight it came to 1.683, and as a sign with
  the mean size of sixteen weights to 1.714.

So the steps of the model are counted by the blocks, however many cards
there are. That is the price, and the small model pays it: what one
card alone teaches it in a minute takes weeks of blocks. At the sizes
that the model has for most of its time a step is no small thing. By a
count, with ten million million tokens read in all, a block of the
first four years stands for 24 million tokens: one batch, which 34
cards of 2026 compute in ten minutes at thirty billion parameters, and
a model of that size is trained in steps of that kind wherever one is
trained.

A step has a portion of the corpus, the tokens that the coins of its
blocks stand for, and the cards of a network may be many more than the
portion needs. Then they all compute it.

- The portion is cut into stretches, each what one card computes in the
  time that a step leaves it: one stretch while the model is small,
  more as it grows. The gradient over the portion is the sum of the
  gradients over its stretches, so nothing is lost by the cut, and with
  stretches that large the records of a step are few.
- A contribution is known by the digest of the program that it is paid
  to, and by nothing else: it has no key of its own, and its record no
  signature. The numbers that decide how its gradients are rounded come
  from that digest, from the identifier of the block that names the
  model and from the number of the step. So no two contributions compute
  the same, and a tree of results that was computed for one program is
  none for another: whoever wants to be paid for more computes as many
  times.
- A stretch is computed by as many participants as come to it. Cards
  beyond what the portion needs read no further into the corpus: they
  compute the same stretches again, as more miners find no more blocks.
- The coins of a portion are divided equally among the contributions
  that the checks leave standing, each being the same work. More cards
  make the share of each smaller. A stretch that nobody computed
  creates no coins, and waits for a later step.
- The gradients of a stretch are joined by the middle one of each
  weight, the rule that rubbish harmed least, and the stretches are
  added. Of an even number of them the middle one is the mean of the two
  in the middle. With three computations of a stretch or more, a number
  that one of them changed on purpose moves nothing, which no drawing of
  places would find.

Two other ways were weighed. As many stretches as there are cards, so
that nothing is computed twice: the coins go to whoever has the most
keys and not the most work, and every node carries a record and what
is shown for every card. And the portion of a block computed by whoever
found the block: then the nine tenths go to those who find blocks, only
who has the cards for a whole portion can mine, and there is one
computation with nothing to hold it against.

A step of the model takes two blocks: the block with the records of the
contributions that are joined, and the block that marks which of them
hold and names the next model. So the model takes 72 steps a day. The
time of a block is left to chance, and one block in ten follows the one
before it within a minute: a step whose block of records came before its
contributions were computed is thin or empty, the model stays as it is,
and what was not computed waits for a later step. Three blocks a step
were weighed, with the records in two of them: almost no step would be
thin, and the model would take 48 steps a day. The steps were chosen,
since what decides is how many of them the model takes.

- The block that names a model gives the step a number that nobody knew
  before it, its identifier. A contribution comes to its stretch by that
  number and by the digest of its program. Who has many programs to be
  paid to has as many stretches to choose from: the number holds nobody
  to a stretch, it spreads those who do not choose.
- The record of a contribution is the digest of its program, the root of
  what it computed and the root of its gradient, 192 bytes. It stands in
  one of the three blocks after the one that names the model, and once:
  standing twice it would be given two ways, and who left work out would
  be held by the better of two draws.
- The identifier of the block with the record, which nobody knew when
  the record was made, draws the way: its seed is a digest of that
  identifier and of the record. The way is shown, and whoever's gradient
  is to be joined gives it to the nodes.
- A record is marked in one of the three blocks after its own, by a
  block whose finder has checked its way, and once.
- The second block after the one that names a model names the next: the
  model that comes of the gradients whose records stand in the block
  between the two and are marked by this one. A node that trains takes
  that block when it has those gradients and comes to the same model. A
  contribution whose record came later, or was marked later, is paid and
  joined nowhere.
- The coins of a step are divided when nothing of it can be marked any
  more, in the sixth block after the one that named its model: among the
  contributions that were marked, whichever block their records stand
  in.

Until 31 December 2026 a record stood in the one block after that of the
model and was marked in the one after it. But whoever finds a block
chooses what stands in it, and the coins of a step are divided among the
contributions that are marked: a finder who has cards gains by leaving
the records of others out, and by not marking them. By a count over 400
thousand steps, with a pool that finds one block in ten and has 100 of
1000 cards: it came to 24.4 coins a step where its share is 9, and the
other 900 cards to 65.6 where theirs is 81. With three blocks in ten it
came to 50.3, and they to 39.7. Where every finder does so the nine
tenths go to those who find blocks, which was weighed above and not
taken.

In a window a record is left out only by finders that follow one
another. With two blocks for a record and two for a mark the pool came
to 10.6 coins, and to 22.9 with three blocks in ten; with three blocks
to 9.16 and 13.3. Three were chosen. The model takes its steps as
before. The price is that the coins of a step are paid six blocks after
its model was named, and that the cards compute between the blocks that
close a step as well, for contributions that are paid and teach nothing.
What a quick block cut off is paid so.

Paying a contribution by the number of them that a step usually has,
where the coins are divided equally now, was weighed. Who leaves others
out gains nothing in that step then, but the number follows what the
blocks hold, and it is lower for the steps after: the pool came to 10.8
coins with one block in ten, and the chain would follow one number more.

A contribution is not checked by computing it again in full. If every
contribution were, the network would compute everything twice, and a node
that joins would have to repeat the training from the first block.

- A contributor publishes one digest of everything that its steps
  computed: every result of every operation is a leaf of one tree, and
  so is every sum by which the gradients of its steps come to the
  gradient that it publishes. The root of the tree stands in its record.
- After that one way through its work is drawn, by the identifier of a
  block that nobody knew when the digest was made: a weight of the
  gradient that was published, and a step. The way goes from the weight
  down through the sums to the gradient of that step, and from there
  back through every operation of the step, down to tokens of the corpus
  and to weights of the model that the chain names.
- One place alone would not do. Zeros in the place of one result make
  everything after it cheap to compute and right in itself, and a place
  drawn anywhere would meet the one wrong result as seldom as there are
  results. A way that crosses every operation of a step crosses that
  one.
- The contributor shows the way: each operation on it with what the
  operation was given, and the digests beside each leaf. A node checks
  it on a processor, by the code that defines the result, one operation
  at a time. Every node computes an operation to the same bytes, so no
  node has to trust another's check.
- Who left out a part of the work fails as often as the part is large:
  every step starts from a model of the chain, so there is nothing to
  leave out but steps and parts of steps. So nobody is paid for more
  than it computed, taken over many blocks.
- What is shown does not lie in the blocks. It travels beside them as
  signatures do: every node checks it, and may drop it afterwards. A
  block only marks which records stand, and a node takes a block when
  it has itself checked what the block marks.
- A node that joins takes the model by its digest and repeats nothing.

A check on a call was weighed. There whoever wishes looks at what is
shown, and who finds an operation wrong, or gets no answer, calls the
contributor in a block, which has to answer in a block. Nodes carry
almost nothing then. But a chain that is built in secret calls nobody:
it could record training that never was and come heavier than the
honest chain, and the weight of a chain would not count what it is
said to count.

The price is that a card hashes what it computes, and that every node
carries what is shown for every contribution of a step.

How a way is drawn and what it opens was tried before any of it was
written here, outside the repository: on a step of the small model that
the engine computed on a processor, 64 sequences of 64 tokens, with
every result of the step kept. That is 12 884 results and 448
megabytes. A leaf of the tree was 64 floats, or one vector of a matrix.

- A way follows the gradient wherever an operation was given one, takes
  either side of an addition and of a product of two results, and checks
  once the operation behind whatever it does not follow. So it crosses
  54 operations and checks 76.
- Of a thousand ways through a step that was computed, every one held,
  each operation to the bit.
- A result that was zero where the engine computes something made the
  ways fail as often as they cross it, and in the measure of the part
  that was zero. What one half of a block is given: 57 ways of a hundred
  with all of it zero, 29 with half and 6 with a tenth. The gradient of
  the scores: 96 and 48. The queries of one block: 10 and 5.
- A way opens 0.12 megabytes, and 0.22 more for the floats around each
  number that is quantized both ways, whose scale is set by 64 vectors.
  With twice the blocks it opens twice as much, and with the width it
  grows slowly: 0.16 and 0.28 megabytes at a width of 512.

At thirty billion parameters that comes, by a count and no measurement,
to some fifteen megabytes, and about ten more for the floats around.

As the code draws it, a way is known from the step's shape, its tokens
and a seed of 64 bytes, before anything is computed. Every choice on it
is a number that cSHAKE256 gives under a name of its own for the seed
and the count of the numbers before it. The first number is one of all
weights of the model, each as likely as another, and the way starts at
the gradient of that weight. It ends at the vectors of the tokens. A
matrix of the model is where the step starts from, and nothing of this
step stands behind it.

For that the gradient of every matrix is a result of a step. That of
the vectors of the tokens is gathered from the sums at the last place
of each token, with zeros for a token that stands at no place of the
step, and a way that starts at a weight of such a token ends there: no
other weight is drawn in its place, so that every weight of what is
published is checked as often as another.

What shows a way has one form. It is, one after another: for every check
of what is quantized the float that asks for the exponent, as its place;
the leaves that the checks read, each once, those of the results in the
order of their numbers and then the vectors of the model; and the
digests beside them, of each result up to its root and of the results up
to the root of the step, then of each matrix of the model up to its root
and of the matrices up to the root of the model. Nothing in it says how
long a part is or which leaf comes next: the shape of the step, its
tokens, the seed and those places say which leaves a way reads, and the
leaves how many digests stand beside them. A node holds it against two
digests, the root of the step and the root of the model. Of the step it
has to know the tokens, the tokens that follow them and the key, and
nothing of what the step computed.

The root of the model, for this, is the root of a tree over the roots of
its matrices in the order of their numbers, and the root of a matrix
that of a tree over its vectors. A vector is a leaf as a vector of a
result is.

Shown so by the code, with every digest: a way through a step of the
small model is 74 checks that read 781 leaves, in 0.31 megabytes, and a
hundred ways of a hundred held. With six blocks it is 0.64 megabytes,
and at a width of 256 it is 0.38. A step that was not computed as the
engine computes it does not hold, whatever its maker says of it: with a
result that is another in one bit at a place which the way checks, and
the root of the step made of the results as they then stand, the leaves
come to that root and the check of the place fails.

The gradient that a contribution publishes is held to its steps by the
way as well. The gradients of the steps are added two at a time, in the
pairs in which the tree of a block joins digests: the sum of the first
steps, as many as the largest power of two below their number, and the
sum of the rest, each of the two made in the same way. Every such sum is
a result of the contribution, with its leaves in the tree. What is
published is the last of them, each of its matrices as the matrix of the
format nearest to it. A way starts in what was published: it checks the
group of its weight against the floats of the last sum, then every sum
on the way down to the step that was drawn, at the leaf of the weight,
against the two that it was made of, and then the step, from the
gradient of that weight on. Every step is drawn as often as another. So
a gradient that is not the sum of what the steps computed fails as a
step does that was not computed, and nothing but the way is needed for
it.

A contribution that a check refutes is not paid, and that is all its
maker loses. Nobody locks coins before a step, so whoever has a card
begins without owning any; a wrong block of Bitcoin costs its finder
the same, the work. A deposit that is lost was weighed. It holds better
against whoever spoils the model on purpose, but nobody has coins when
a chain starts, and a newcomer would have to buy some first.

Not decided yet:

- How long a gradient may take to arrive. In the format of the engine it
  is as large as the model, 17 gigabytes at thirty billion parameters,
  which a line of 100 megabits a second carries in 23 minutes. So at the
  last sizes a step takes as many blocks as the gradients need to
  arrive, or a node that trains needs a faster line. In fewer bits a
  gradient teaches less, as was measured.
- The numbers of Adam at each step, and how they follow the growth of
  the model.
- The order of the results in the tree, and whether the largest
  magnitude of every sixteen vectors is a result of its own, which
  would spare a way the floats around a number that is quantized both
  ways.
- Whether an exponent that is given too small is held by more than the
  middle one of each weight. An exponent or a scale that is given too
  large makes every element zero, as zeros in a result do: so a check
  of what is quantized is shown one float of what was quantized that
  asks for the exponent of the matrix, and it computes the scales
  itself, from the floats around. With an exponent that is too small
  the large numbers are cut off: that saves no work, and is a changed
  number.
- How much work a stretch is, and so how many stretches a portion has
  at each size of the model.
- How many gradients of a step are shown and joined, where a step has
  more of them than the nodes can carry.
- How a node that does not train knows that the model which a block
  names is the right one.
- What a finder goes by where more records reach it than a block holds.
  A record costs nothing to write, and nothing shows that it was
  computed before its way is drawn.
- How a node that does not hold the corpus is shown the tokens of a
  step. A check takes them as given.
- How many tokens stand for a parameter, and which sizes the model
  passes through on its way from 3 million parameters to 30 billion.
- The first block of the chain, and its target.

## The corpus

The model is trained on one corpus, and the first block names it: for
every part of it, the number of its bytes and one digest. A step of the
training reads bytes of the corpus and no others. So what the model
learned from is known to everyone, to the byte.

Data that every participant brings of its own were decided before, and
stood for a day. They are possible here: every machine computes the
same bytes, so one operation is checked with what it was given, and a
check needs no data that all have. But then nobody knows what the model
was taught, and every participant teaches it what it wants, by the
share of its work. Little is enough for that. In a study of 2025, 250
documents written for the purpose put a hidden behaviour into models
of 600 million to 13 billion parameters, however large the model and
the rest of its data were (arXiv 2510.07192). A check says that a step
was computed, not that its data were worth learning: rubbish is paid as
good text is, and whatever would sort the one from the other is data
that all have, under another name. A model that anyone is to trust is
one whose data anyone can read.

A part is named by the number of its bytes and by one digest. It is
cut into chunks of 1024 bytes, and its digest is the root of a tree
over the digests of the chunks, joined as the transactions of a block
are. A chunk is small so that a block can show one: a chunk of a part
of eight terabytes is shown to be of it by the 33 digests beside its
way to the root, three kilobytes with the chunk itself. That is what a
block carries where it has to say which bytes a step of the training
read. A chunk that is not of the corpus proves a contribution wrong,
as an operation does that was not computed as the engine defines it.

16 384 chunks in a row are a piece, 16 MiB, and a node takes a part
piece by piece. The digest of a piece is a node of the tree of its
part. So a node holds the digests of the pieces of a part, 64
bytes for 16 MiB, checks them against the root once, and after that
every piece that reaches it against its own, in whatever order they
come. As the code stands, one core checks a piece in 23 milliseconds,
the digests of the pieces of eight terabytes against their root in
0.15 seconds, and a chunk that is shown with its 33 digests in 12
microseconds.

The corpus is common to all who train, and it lies in no one place.
Every node that trains holds it whole, as every node holds the chain,
and none holds it for the others. The first copy is on the first node.
Whoever is new takes the pieces from the nodes that it is connected to,
checks each against the digest in the chain, keeps it and gives it on.
A participant gathers no data and sets nothing up: it starts the
program. A node has every piece, so whatever a step reads of the
corpus is on its own disk, and no machine has to answer for the
training to go on.

The corpus is not renewed. One corpus teaches the model from its first
size to its last, and no rule of the chain replaces it or adds to it:
nobody votes on it, and nobody is asked. Its digests are constants of
the network, as the number of the coins is, and a constant changes in
one way: the nodes move to a program that has another. So another
corpus is for all who run nodes to agree on, and nobody brings one
alone, the authors of this code included.

What the corpus holds follows from that. It is not replaced, so it
holds nothing that a year makes old: no news, no prices, nothing that
is true only of its day. It is not chosen for the facts in it, nor to
be a store of what is generally known: it is chosen for what does not
change with time and needs no renewing. It is a base. The model learns
from it the language, how to reason, which it is to do as well as the
best models do, and how to read an image, which it is to do as it
reads text. A fact that the corpus does not hold, the model asks for
where it runs: the program around a model gives it tools, by the
protocol that tools are offered to models with (MCP), and shows it
images, and a model that reasons well and reads what it is shown finds
with them what it was never taught. And the corpus is to be without
fault. It is everything that the model learns from, so nothing is
taken into it for its amount: a smaller corpus that is right is chosen
over a larger one that is partly so.

The corpus is enough for all the coins. The training earns nine tenths
of what every block creates, down to the last of the 21 million, so it
is not to end while coins are still created. The size of the corpus
cannot see to that: a network reads as fast as it has cards, and nobody
knows beforehand how many it will have. So the chain measures the
corpus out. A coin of the training is paid for the same number of
verified tokens in every block: the tokens of the corpus, counted as
often as they are read in all, divided by the coins that the training
earns in all. A block takes no more of the corpus than its coins stand
for. Half of the reading is done in the first four years, as half of
the coins are created in them, and the last token is read with the last
coin. There is no time in which the corpus is learned and the chain
goes on without the training: the tenth and the nine tenths hold in
every block, and in the sum of them.

The price is that what a block takes is set by the corpus and not by
the cards that are there. A network with more cards than the portion of
a block needs gets no further into the corpus for them, as more miners
find no more blocks. The same portion for every block was weighed: it
is simpler, and half of the reading would take 66 years where half of
the coins take four.

How often a corpus is worth reading was measured on the small model,
one run for a number. With 21 bytes of text for a weight, a second
reading brought the loss from 1.667 to 1.622, a fourth to 1.580 and an
eighth to 1.536, and a sixteenth brought nothing. With 85 bytes for a
weight, the second and the fourth brought 0.01 each. So how often the
corpus is read and how many bytes stand for a parameter are one
decision, and it waits for a measurement on a larger model.

The pieces go from node to node over the connections of this network,
the same that carry the blocks and the transactions, encrypted as they
are. Nothing of another network carries them.

The nodes find each other in the distributed table of BitTorrent
(BEP 5), which the clients of BitTorrent hold together and no one
machine is needed for. A node enters the table through any machine
that is in it, says there under a name of this network that it is a
node of it, and finds the others under the same name. So no address of
this project has to answer for a node to start.

The chain knows nothing of this. It names bytes by digests, and a
piece is right by its digest, whichever way it came. So the way that
the pieces go can be changed, or a second way added, and no rule of
the chain changes with it.

The code that speaks to the table is written here, all of it. It is a
library by itself, two files of `src`, `torrent.c` and its header, and
it is a whole node of the table: it answers those who ask it, as it
asks them. It serves one need, how a node comes to its first peers,
and it carries no piece.

Code of other authors was taken for it twice, and neither stays. For a
day this repository held the table that Transmission finds its peers
with (github.com/jech/dht). For an hour it held a library that has all
of BitTorrent (libtorrent): that is C++ and brings signatures of
Ed25519, while this tree is C and has no cryptography that a quantum
computer breaks. This code hears from every machine on the Internet. It
is written to the rules of the code around it, which asks the system
for no memory and has a bound for everything that it keeps, and it is
tested as that code is.

- A piece is right when its digest is the one that the chain names, a
  digest of SHAKE256 as every digest here.
- The messages of the table are in the encoding of BitTorrent (BEP 3).
  A value is taken only as BEP 3 words it: a number with no zero before
  its digits, the keys of a dictionary strings, in their order, each
  once. The length of a string is held to the same, which BEP 3 does
  not say. So every value is written in one way, and what a node takes
  it writes back to the same bytes. Lists and dictionaries lie in one
  another 32 deep at most; the messages of the table go three deep. How
  many machines of the table write a dictionary out of order was not
  measured: a node takes nothing from them.
- A node speaks to the table as BEP 5 words it, with the nodes and the
  peers of IPv6 (BEP 32). A datagram is taken only as a message in the
  form that the BEPs give it. A key that they do not have is passed
  over, as they ask of a node, and a key that they have, in another
  form than they give it, makes the datagram no message. What the
  machines of the table as they are write beyond this is to be measured
  against the table before the chain starts.
- A node does not say what program it is: the key by which clients
  name themselves is not written. An answer tells its asker the address
  that the query came from (BEP 42), by which a node behind a router
  learns its own. A node that says it answers no queries (BEP 43) is
  answered and not put into the table. A datagram that a node sends
  has 1024 bytes at most (BEP 32).
- A node of the table takes its id from its address, as BEP 42 words it:
  the first 21 bits are those of the CRC32C of the address under a mask,
  with three bits that the node draws. So whoever has one address has
  eight places in the table to stand at, and whoever wants to stand near
  a name needs many addresses. Of an address of IPv4 four bytes are
  hashed. One sentence of the BEP says eight; its formula, its code, its
  reasons and its five examples say four, and the examples are made here
  again. A node does not hold others to the rule, as the BEP asks for the
  time in which clients change over. And it takes any id for one of an
  address that is not of the Internet, where the BEP names such networks
  of IPv4 alone.
- A node sends a datagram to an address that another node named only
  where the address is of the Internet, or of the same kind of network as
  the node that named it: a network behind a router, an address that a
  machine gave itself, or the machine itself. Else any node of the
  Internet could have a node send datagrams into the network behind its
  own router. An address that is nobody's is never asked: one of no
  machine or of many at once, one of the ranges that only documents use
  (RFC 6890), one of IPv4 written as one of IPv6, or any with the port
  zero.
- A node keeps the nodes that it knows as BEP 5 words it, in buckets by
  how many first bits their ids have in common with its own, eight to a
  bucket. The table is split all the way from the beginning, a bucket for
  each number of bits, where BEP 5 begins with one bucket and splits the
  one that holds the node's own id as it fills. It keeps the same nodes,
  and its memory has one size, 83 kilobytes for a kind of address.
- A node enters the table when it has answered a query of this node, and
  not because it asked one: its address is then one that answers, and
  whoever only asks could fill a table with addresses that are not its
  own. A node that asks and is not known is asked in turn, where the
  table has a place that it would take: so a node that is new to the
  table is known to those whom it asks, and a table that is full of good
  nodes asks nobody for it. A machine has one place in a table, whatever
  ids it says. And a node that answers at the very address of a node of
  the table, under another id, is that node with a new id: the old id
  goes at once. A node gets a new id when it learns its address, and a
  table that kept it by the old one would name a node that is not there
  to whoever asks.
- A node of the table is good while it was heard within fifteen minutes,
  by an answer or by a query of its own, and is asked again after that.
  One that leaves two queries in a row unanswered is taken out: BEP 5
  says several, and to try once more before a node is given up. Where a
  bucket is full and a node of it is in doubt, a newcomer waits, one for
  a bucket, and has the place of a node that goes.
- A bucket from which nothing was heard in fifteen minutes is searched in
  again, for an id of its range, and so is the neighbourhood of the
  node's own id. Only the buckets count that are no deeper than the
  deepest one with a node in it: below it the table is empty. As the code
  stands, with 176 nodes in a table, as a node among millions has them, a
  node that is known is heard in 7 ns, and a node that is not taken costs
  a look at every machine of the table, half a microsecond, as the eight
  nodes nearest to a target do.
- A node keeps no tokens. The token that it gives with an answer about
  the peers of a torrent, and asks back of whoever then announces one, is
  eight bytes of KMAC256 of the address and of the number of the five
  minutes in which it is made, under a secret of the node. It holds in
  those five minutes and in the five after them, as with the node that
  BEP 5 describes, which changes its secret every five minutes and takes
  the tokens of the secret before. The port is no part of a token: BEP 5
  asks for the same address. The secret is kept as a key is: no jump
  depends on it, bytes are held against a token as a whole, and the stack
  is cleared before a function returns. As the code stands, a token is
  made in half a microsecond and bytes are held against two in one.
- A peer that is announced to a node is kept for half an hour, and
  whoever is still a peer then says so again: BEP 5 gives no time. A
  machine is one peer of a torrent, at the port that it said last. The
  peers lie in a fixed number of places, and where none is free a new
  peer has the place of the one that was announced longest ago, of
  whatever torrent: nobody keeps a place by having come first, and
  whoever fills the places with peers of its own is passed by those who
  announce after it. Whoever asks for the peers of a torrent is given
  those of its own kind of address (BEP 32), from one that a lot counts
  to and round, so that every peer has its turn where a torrent has more
  than a datagram holds. As the code stands, every place is looked at:
  with 4096 of them a peer is put in 2.6 microseconds, and fifty peers of
  a torrent are given in 25.
- A search for the nodes nearest to a target keeps the 32 nearest nodes
  that it has heard of, has three queries under way at a time, and waits
  two seconds for an answer: BEP 5 gives no numbers. It is over when, of
  the nodes that have not been silent, the eight nearest have answered:
  nobody then names a nearer one. A node is one machine in a search,
  whatever ids are said for it, and a node that answers with another id
  than it was named by is the one that answered. The numbers are set, not
  measured: against the table as it is they are to be measured before the
  chain starts. As the code stands, a node that an answer names is set
  against the 32 of a search in a tenth of a microsecond.
- A node of the table is of one kind of address. An id is made of an
  address, so a machine with an address of IPv4 and one of IPv6 is two
  nodes, each with its id and its table, and a node names nodes of its own
  kind alone. What BEP 32 lets a query ask for beyond that, nodes of the
  other kind, is neither asked nor given.
- The node reads no socket and no clock and asks the system for no number:
  the caller gives the datagrams that arrive, takes those that are to be
  sent, and counts the time. Whatever is drawn comes of a seed of 32 bytes
  that the caller gives once, as SHAKE256 of the seed, of a byte for what
  is drawn, and of the number of the draw. The secret of the tokens is
  drawn apart from all else, so that nothing that a node says, its id
  among it, is a part of that secret. With the seed the answers of other
  nodes can be forged, and it is kept as a key is: the stack is cleared
  after it is computed with.
- A query of a node has a name of four bytes that are drawn, and an answer
  is taken only by that name and from the address that the query went to:
  nobody answers a query that it did not see. A query is waited for two
  seconds, whatever it asks. Thirty-two queries wait at most, eight
  searches are under way, and sixteen addresses wait to be asked. The
  numbers are set, not measured.
- A node of the table that does not answer as the node that it is known as
  has been silent: one that gives nothing in two seconds, one that gives
  an error, and one that answers under another id than it was asked by,
  where the table still has the id that was asked. Else a node that
  answers every question with an error would be asked without end, and
  those in doubt behind it never. An answer under the id of the node
  itself is none: nobody else has that id. And a node does not ask itself:
  one that an answer names by the node's own id, or at the address that
  the node is seen at, is not asked. Others name a node whenever they are
  asked for its neighbourhood, which it asks them for every fifteen
  minutes.
- A node answers 64 queries in a row and a hundred a second, whoever asks:
  what it can be made to send to an address that never asked is bounded by
  that. An answer names fifty peers at most, and 24 with addresses of
  IPv6. With the eight nodes, the token and the longest name that a query
  has, that is 736 bytes, and 950, of the 1024 that a datagram takes. A
  query by a name that is none of the four is answered with the error that
  BEP 5 has for it, and a peer that is announced without the token of its
  address with the error for that.
- The id of a node is drawn at first. When eight machines in a row have
  said in their answers that they see the node at one address of the
  Internet, it is seen there, and where its id is not one of that address
  already, it becomes one. The table begins anew then, and the sixteen
  nodes of it that were nearest are asked again. A machine has one vote,
  so eight ports of one machine are not eight voices; and an id that was
  made of an address stays for fifteen minutes, so that eight machines
  cannot move a node about faster than that, and take its table from it
  each time. BEP 42 does not say how a node learns its address. The
  numbers are set, not measured.
- What keeps the table comes before what adds to it, so that those who ask
  a node cannot keep it from looking after its own. First come the queries
  of the searches that are under way; then the node in doubt that was
  heard longest ago, one node at a time; then a search in a part of the
  table that is to be searched again, one such search at a time; and last
  an address that waits to be asked. A node that knows fewer nodes than a
  bucket holds searches the neighbourhood of its own id every five
  seconds: it has not found its place. Without that, in the network of the
  tests, a node that searched while it knew one other stayed alone for
  fifteen minutes.
- A search for the peers of a torrent, when it is over, tells the nodes
  that answered it and gave a token, of the eight nearest, that the node
  is a peer at its port. The peers that are found wait for the caller in a
  line of 64, each once while it waits; what is found beyond that is lost,
  and a later answer names it again. A node that answers a search with an
  error is there and has said nothing. A node that goes from a search
  while it is asked, because an answer named 32 that are nearer, is waited
  for as any other is, and its answer is nothing to a search that is over,
  or to a later one that has the place of its own: a peer of one torrent
  is never found as one of another.
- As the code stands, a node takes 122 kilobytes for a kind of address,
  beside the places for peers. It says whether it is there in 0.3
  microseconds, names the eight nodes nearest to a target of 177 in one,
  and gives fifty peers of a torrent in 28, with 4096 places of which
  every one is looked at; a peer is announced in two, and a call that has
  nothing to say takes a fifth of a microsecond. At a hundred answers a
  second that is under a third of a percent of a core. In the tests 24
  nodes that are told one address between them meet in twenty seconds:
  each has the id of its address and knows 17 of the 23 others, after a
  thousand datagrams in all.
- The nodes of the table speak in datagrams, UDP over IPv4 and over
  IPv6, through the sockets of POSIX, and a node waits on none of them:
  a datagram is handed to the system now or it is not, and one that has
  arrived is taken or none is there. A socket of IPv6
  takes no datagram of IPv4, so a node has one of each. Nobody says
  whether a datagram that was sent arrives, and the table is made for
  that. A node takes datagrams of 1472 bytes at most, the longest that
  crosses the Internet in one packet, and passes over one that is
  longer; whether the clients of BitTorrent send any that is cut into
  pieces on its way was not measured. As the code stands, a datagram of
  300 bytes is sent and taken on one machine in a microsecond.
- A node is a node of the table at each of its addresses, with a socket
  of datagrams there. The caller looks in the table for the peers of a
  name, and says that it is one at a port: so the nodes of this network
  find each other, under a name of their own. The nodes of the table
  keep a peer for half an hour, so the caller looks and says anew every
  fifteen minutes. Sixty-four peers that a node found wait for the
  caller, and a node finds itself among them. The nodes of the table
  that it knows and has heard of late are given to the caller, 32 of a
  kind of address at most, to be kept and entered by when it starts
  again.
- A node takes 64 datagrams of the table at an address in one turn, so
  that whoever sends it datagrams does not keep it from the rest of its
  work. The memory of a node of the table is the caller's, given as
  bytes, as many as the library says.
- As the code stands, in the tests three nodes at three addresses of
  one machine, of which two are told where the first is in the table
  and no more, come to know each other, and then find each other under
  a name. A turn of a node of the table that has nothing to do takes
  0.4 microseconds.
- A name in the table is twenty bytes, which among the clients of
  BitTorrent are a hash of SHA-1. To a node it is an address under
  which peers are found, and it is shown nothing by it: no code here
  computes SHA-1.
- The datagrams of the table are not encrypted: whoever watches a line
  sees under which name a node looks for its peers. What a node learns
  there is addresses, and whoever answers at one is held to what the
  connections of this network ask of a peer.

Other ways stood for hours or for days, and each was given up. Two of
them were ways for the pieces to travel, and the rest answers to what
the model is trained on.

- The pieces by the peer protocol of BitTorrent, through a whole client
  written here, so that any client could hold the corpus beside the
  nodes. It stood for two days, and nodes passed pieces to each other
  with it. A torrent keeps nothing: the bytes lie on the disks of those
  who hold them, and at the start those are the nodes of this network
  either way. What a whole client needs beyond that, to hold its own
  among the clients that are there, is weeks of code that bring no
  block nearer, with names of SHA-1 and connections that are not
  encrypted.
- No carriage at all: a participant brings the corpus by any means that
  carries files, and the program only checks the pieces. The engine was
  out of the tree for some hours for it. It leaves every participant to
  find the corpus before anything else, and the nodes of the ledger
  without the table in which they find each other.
- Data of every participant's own, with nothing asked of them. Nobody
  knows then what the model was taught, as is said above.
- Data of every participant's own with something that judges them: a
  measure of the use of a contribution on the data of others, or a
  judging model fixed in the first block. Each puts a mechanism of its
  own into the consensus.
- A share of the corpus for each participant by lot, shown in the
  blocks and paid. A share is a terabyte on the disk of every
  participant, and the showing of a share is a mechanism of its own.
- The corpus whole on seed nodes, from which a participant fetches the
  shard that it reads and deletes it afterwards. The training stops
  when the seed nodes fall.
- A corpus that the network renews. First as parts that a published
  recipe makes of a public source, taken in by the vote of those who
  train, with pay for whoever brings a part: three mechanisms for one
  need. Then as requests that those who find the blocks mark, or those
  who train, a part standing with 95 marks of a hundred in a period. A
  chain takes what a machine checks, and no machine checks that data
  are worth learning from: whatever lets data in counts the yes of
  somebody, under any name. And the proof of work earns a tenth of the
  coins, so a majority of it costs what that tenth is worth, and would
  say what the nine tenths are paid for: it could take in a part that
  it alone holds, and train on it alone.
- Data that an algorithm makes, the same for every node from a number.
  Nothing is kept and nothing is chosen, and every example is right by
  the way it is made. The model then knows what the algorithm can make,
  which is not the language of people.

Not decided yet:

- Which data the first corpus is made of, and the procedure by which
  anyone makes it again from its sources to the same digests.
- How an image enters the model, and which images the corpus holds. As
  the engine stands, it reads tokens only.
- How the corpus shows the use of tools, which the model has to learn
  from it as it learns the language.
- Whether a contribution says which pieces it read, and whether the
  same pieces may be read again.
- How a node that starts for the first time comes to its first machine
  of the table.
- The messages by which nodes ask for the pieces and give them over
  the connections of this network. The code that puts a piece together
  from its blocks, takes the rarest piece first and keeps the pieces in
  files was written for the exchange by BitTorrent, and is in the
  history of this repository, not in its tree.
- How often the corpus is read in all, which with its size says how
  many tokens stand for a coin, and how the reading follows the growth
  of the model: a model that starts small needs little data at first
  and much later, and what is learned is not worth training on again.

## Training and inference

Training and inference run on FlowCoin's own engine: code in this
repository, as every primitive is, and not llama.cpp, vLLM or another
one. What the network computes is part of what the nodes agree on, and
that is not left to a project that others maintain.

Every machine computes the same bytes. Whether a part of a contribution
to the training is right is settled by computing that part again, on any
machine, and the nodes agree on a model only if each of them arrives at
the same one. A result that differed in its last bit from one graphics
card to the next would divide them. So every operation of the engine has
one result, defined to the bit, and whatever runs it returns that result.

- The weights, and what they are multiplied with, are numbers in NVFP4:
  elements of four bits in blocks of sixteen, each block with a scale of
  one byte. It is the format that the tensor cores of the RTX 50 graphics
  cards multiply, and at four and a half bits for a weight it is what
  lets the memory of such a card hold a large model.
- A product of matrices is a sum of integers. Every NVFP4 value is an
  integer times a power of two, so the products of values add up exactly.
  Nothing is rounded until a sum is complete, there is no order of
  additions in which two machines could differ, and a card may add in
  whatever order is fastest for it. A sum of floats offers none of this:
  its result depends on the order, and on whether a multiplication is
  fused with the addition that follows it, which no standard for graphics
  cards settles.
- A tensor core returns the exact sum of the 64 products of one
  instruction only while the scales of their four blocks lie close
  together. Beyond that it cuts the sum off in a way that is documented
  nowhere and was found by measurement. So a matrix keeps the scales of
  every four blocks within one exponent of each other, and the
  instruction is never asked for a sum that it would not return exactly.
- A card adds the results of its tensor cores as floats for as long as
  that is exact, and it knows when it is not: it adds twice, rounding
  down and rounding up, and the two sums are the same float only if the
  exact sum is one. Where they differ it goes on in integers. To take
  every result to an integer makes a product take about half as long
  again, and what is exact has no rounding to differ in.
- Whatever else the engine computes is defined in the same way: by
  integer arithmetic on the bits of the numbers, floats among them, so
  that a result is the same bits wherever it is computed. A card computes
  with its own floats only where those give these bits. Vulkan obliges a
  card to round an addition or a multiplication of floats correctly, but
  not to keep a result that is too small to be a normal float: of the
  four devices that this was tried with, three promise nothing about such
  a result. Division, square roots and exponentials are rounded
  differently from card to card.
- Between one product and the next the numbers are floats of 32 bits. A
  product ends in a sum that is rounded to one, and two mantissas of 24
  bits are multiplied exactly in integers of 64 bits, which are the
  widest that every card has. A float too small to have a whole mantissa
  counts as zero, and one that is not finite as the largest: so every
  result is a number, and none depends on what a card makes of the floats
  at the two ends.
- A sum and a square of floats are the floats nearest to the exact
  numbers. A square root, a cosine and an exponential are not asked to
  be: which float is nearest to such a number can take any number of its
  digits to tell. Each is what a few fixed steps in integers come to,
  which is the same on every machine, and the steps are chosen to end
  within about the last bit of a float from the true number: what is
  divided by a root mean square within 2^-23 of it, a cosine and a sine
  within 2^-28, and shares that come to one within 2^-23. For every angle
  and every power that the steps can be given, 2^32 of each, the result
  was compared with that of the C library.
- What training brings back through these functions is defined in the
  same way. A product and a difference of two floats are the nearest
  floats. The sum of the products of two vectors of floats, which the way
  back through a root mean square and through shares takes, is not asked
  to be: the exact sum has no room in integers of 64 bits. Every product
  is brought to the exponent of the largest and cut off 36 bits below it,
  and what is left is added up in integers. No order of the additions
  changes that sum, and it is within 2^-36 of the largest product for
  each product that it adds.
- What training brings back to a layer, the gradients, is rounded to the
  format at random: a number becomes one of the two values that it lies
  between, the nearer of them the more often, and so is right on average.
  Rounded to the nearest value, what is small in a gradient is lost in
  every step alike: a small model of bytes that came to a loss of 1.61 in
  floats and of 1.68 with random rounding stayed at 1.91. The numbers
  that decide come from ChaCha20 under a key, so every machine rounds in
  the same way, and a step is computed again to the same bytes.
- The weights of a layer are multiplied from both sides: with what the
  layer is given, and with what training brings back to it. So a scale of
  the weights is shared by a tile of sixteen elements in each of sixteen
  vectors, and the matrix the other way round is a matrix of the format
  with the same numbers. The way back then differentiates what the way
  forward computed. In the same model the tiles cost nothing that was
  measurable: it came to 1.68 with them and without.
- What a layer is given is quantized in the same way on the way forward,
  with its scales shared by tiles, and so is everything that attention
  multiplies. The way back then multiplies with the very matrices of the
  way forward, the other way round, and what a layer was given is kept in
  the format and not as floats, at a seventh of the memory. A tile holds
  sixteen places of a sequence, and the format keeps the scales of four
  tiles close together: so a sequence is a multiple of 64 tokens, and the
  numbers of a place depend a little on the places that share its tiles,
  later ones among them. The model does not come to rely on that. Six
  runs of the small model, in the form that the engine has, came to 1.660
  on average so, where two runs without such tiles came to 1.647 and
  1.654. The six models came to 1.663 when they were run without the
  tiles that they were trained with, every vector quantized by itself: a
  single one up to 0.02 more or less than with them, about as far as two
  runs of one kind are apart.
- The way back of a product takes the gradient of the product twice,
  each time rounded by numbers of its own: as it is, to multiply with the
  weights the other way round, and the other way round, to multiply with
  what the layer was given. A scale of the format lies along a vector, so
  the two are two matrices. The numbers that decide the rounding are
  named by the block, the sequence and the head, and the matrix, under
  the key of the step: no two gradients are rounded by the same.
- What a block computed on the way forward is computed again on the way
  back, from the vectors that went into the block. Those are all that is
  kept between the two ways, four bytes for a number of a place and a
  block: about a tenth of what the way back takes from the way forward,
  at a third more products for a step. A machine with the memory may keep
  it all and compute the same bytes.
- The loss of a step is the sum over its places and not their mean. The
  gradients of two sets of sequences then add up to those of both, and
  the rule of the step does not ask how large gradients are.
- The code for the processor is the definition. It is portable C that
  computes in integers, and what a graphics card computes is right if it
  is what that code computes.
- No vendor is assumed. The cards of the RTX 50 series are driven through
  NVIDIA's driver, by code in its assembly language that is kept in this
  repository, since their tensor cores are reached in no other way. Every
  other card is driven through Vulkan, which the drivers of all vendors
  implement.
- A card that is driven through Vulkan has version 1.3 of it and integers
  of 64 bits. That version obliges every driver to what the engine builds
  on: memory that a program reaches by its address, and an instruction
  for the sum of the products of the four bytes of two words. With that
  instruction a product of matrices is computed in integers from end to
  end, twice an element being a byte.
- A program for such a card is built by code in this repository,
  instruction by instruction, when a card first runs it. It is not
  written in a shading language: that would take the compiler of another
  project to build FlowCoin, or leave its output here as numbers that
  nobody reads.
- Such a program computes the place of a number in the memory of its
  card itself, in integers of 64 bits, and asks the driver for no more
  than the number at an address. What a driver makes of an index into
  memory is its own. NVIDIA's counts the bytes that an index comes to in
  32 bits, also where the index has 64: on two RTX 5090 through Vulkan,
  a number more than 4 GiB after the address that a program was given
  was read and written less than 4 GiB after it, and the results of a
  product that take more than 4 GiB came out wrong.
- A program that needs nothing of a card but its integers is written
  once, for every card, in the language of none: as a list of steps,
  each an operation on integers, a number of the card's memory that is
  read or written, a loop or a condition. Each way of driving a card has
  code of its own that writes the list out, the one in the assembly
  language of NVIDIA's driver and the other as a module for Vulkan, and
  neither reads what the other wrote. Only what the driver's language
  alone reaches, the tensor cores, is written in it by hand. Two
  descriptions of a computation agree as far as the tests of that
  computation go. One agrees with itself, and what has to be right
  beside it is the writing out, which every program shares. At first the
  list was the module for Vulkan itself, which the code for NVIDIA's
  cards put into their language: the one way of driving a card then
  depended on the code and on the language of the other, and so would a
  third have. A sum of floats that is written so takes 8 ps a float on
  an RTX 5090 in the driver's language, and 10 to 11 through Vulkan.
- The tensor cores are not used through Vulkan. What Vulkan offers of
  them multiplies matrices of bytes and of floats, not of NVFP4 with its
  scale for every sixteen elements. A product of NVFP4 takes three of
  its multiplications of bytes, and on an RTX 5090, where one of them was
  measured, the three come to more time than the product in integers.
- A matrix lies in the memory of every card in one form, at four and a
  half bits for an element, whichever way the card is driven.
- A step of training runs on a card from end to end. The matrices that
  are made of floats, their products, what is computed between two
  products and what training brings back lie in the memory of the card,
  and nothing passes through the processor on the way but the tokens: a
  card that handed its numbers to the processor between two products
  would wait for it. What the heads of attention compute is computed
  for all heads of all sequences by one program at a time, and the
  exponent of a matrix that a card makes stays on the card, where the
  next program reads it. To start a program costs a card more than a
  head does: the products of 256 heads, 256 vectors by 256 of 64
  numbers each, take an RTX 5090 43 fs a multiplication by one program
  and 2.7 ps one head at a time. A step of a model of two blocks, 256
  numbers wide, on four sequences of 256 tokens takes that card 2.6 ms,
  and one core of the processor 365.
- The library of a driver is opened while the program runs, on a machine
  that has it. Nothing of a vendor is needed to build FlowCoin, and a
  machine without a card computes the same bytes on its processor.

## The model

What the engine trains is a model of text: from the tokens before a place
it says which token is likely to follow. It is built of blocks, each with
two halves. The first half is attention, by which a place reads from the
places before it, in heads of 64 numbers. The second half computes on
what was read, with two matrices. What goes into either half is first
divided by its root mean square, and so is what the last matrix turns
into the scores of the tokens.

The choices below were measured with a small model of bytes outside the
repository, 128 numbers wide with three blocks, by its loss on text that
it was not trained on after 2000 steps. Two runs of one kind differ by
up to 0.015.

- Between the two matrices of a block stands the square of what is above
  zero. A square is an exact multiplication: the function needs no table
  and no exponential, and on a card it is a comparison and a
  multiplication for an element. The small model learned as well with it
  as with the gated form of three matrices that current models have,
  1.65 either way with every product in the format and 1.58 in floats,
  and better than with the plain forms of two that are in use, 1.68.
- A token knows its place by a turn of the numbers that attention
  compares, by angles of the place. No table of places is learned, so
  the length of what a model reads is not fixed by one and can grow with
  the model. At the 64 tokens of the small model a table did as well.
- A number takes one term of the format wherever the engine multiplies,
  four and a half bits. The small model came to 1.68 so, where floats
  came to 1.61. With a second term for every number, which holds what
  the first left over, it came to 1.61 as well, at twice the memory of
  the weights and four times the products; a second term for the weights
  alone, or for what they are multiplied with alone, gained 0.01. So the
  number of terms of each place of a model is a parameter of the engine,
  one to begin with, and whether a place gets a second is decided by
  measurements on a larger model. A second term is a matrix of what the
  first left of the numbers. A product of two places is then the products
  of their terms, each rounded to a float as a product is, added up in a
  fixed order.
- While a model is trained its weights are kept exactly, beside the
  matrices of the format that are made of them for every step. A model
  that had the matrices alone, and rounded every change of a weight into
  them at random, did not learn at all.
- The weights that are kept, and the two means that training keeps for
  each of them, are floats of 32 bits. A step changes them by the rule
  that is known as Adam, in twelve operations for a weight, each the
  float nearest to the exact number: sums, products, a quotient and a
  square root. The quotient and the root of floats are found exactly in
  integers of 64 bits, so nothing in a step is left to steps of some
  accuracy. Three runs of the small model came to 1.657, 1.662 and 1.673
  so, and three with doubles in their place to 1.649, 1.660 and 1.660:
  no further apart than runs of one kind are.
