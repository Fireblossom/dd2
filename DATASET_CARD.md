# Dataset Card

## Task

Localness Evidence Modeling asks whether a social-media text uses some feature
as evidence for being local, and if so which evidence type it invokes. The task
separates localness-related mention from criterion-bearing evidence.

## Labels

The benchmark uses 27 fine-grained evidence labels grouped into four analysis
tiers:

- A: ascribed evidence, such as birth, upbringing, lineage, district origin, or
  generational residence.
- B: durable evidence, such as legal/civic status, long residence, speech, or
  family residence.
- C: learnable evidence, such as localized naming, local geography, cultural
  customs, transport knowledge, or mindset.
- D: practice-based evidence, such as living here now, food practice, conduct,
  daily habits, transport behavior, or belonging claims.

## Included Data

`sample_data/` contains a 200-row stratified random sample, with 10 examples for
each benchmark city. These examples preserve the public schema and task boundary,
but they are not intended for training, evaluation, or population-level claims.

## Privacy And Use

The source discussions are public online texts, but the topic concerns identity,
migration, and belonging. Public availability does not imply low reuse risk.
Release artifacts therefore avoid usernames, profile links, and direct source
URLs, and the sample replaces URLs with `[URL]`.

Allowed use: research on discourse analysis, annotation methods, and model
evaluation.

Not intended use: identifying users, profiling people or communities, training
identity-verification systems, access control, moderation decisions, or automated
judgments about who belongs.
