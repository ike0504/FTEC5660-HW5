# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 2 — Report: the loop, and what it learned

#### The loop

![The self-improving loop](assets/loop.png)

**Which mistakes the optimizer sees.** Each round the analyst answers a stratified sample of
`learn.json` (8 questions of each of the six kinds) and I show the optimizer at most **8 wrong
rows, taken in turn from the worst kinds first**, never eight of the same kind. Each row is cut
to 1,100 characters of table and notes and carries a kind tag, the analyst's number and the desk's
number. Alongside the rows I pass two things the optimizer cannot compute itself: a per-kind
accuracy table, and a **numeric evidence table** built in round 0 (below), which states how often
each competing reading of the same table matches the desk's own answers.

**Round 0: the style probe.** The analyst is bad at arithmetic but good at reading a table, so
the loop separates the two. On up to 10 `learn.json` questions per kind the model is asked only for the
raw operands — the subject row in the earlier and later year, the base row for `share`/`ratio`
questions, and the number of years between them. Every candidate reading is then computed in
Python, exactly, and matched against the desk's number: amount, percentage change, absolute
percentage, total change over n, average per year, CAGR, percentage-point change of a share,
relative change of a share, the share itself, the mean of two years, and the ratio. The reading
that matches the most questions wins that kind, and the winning set becomes the first
instruction sheet. Nothing about Harbour is in the code: the same routine on a desk that quotes
changes in dollars, or growth as a three-year total, selects those readings instead.

**The optimizer prompt.** `llm_creative` (temperature 0.8) is told the answer is one number, that
the house style is unwritten, and to diagnose before rewriting. It must give one general rule per
question kind with the arithmetic in words, never a rule about one company or one table; it must
keep whatever already works; it must not round; it must keep signs and treat `(123)` as −123. Two
variants are sampled per round while the budget allows.

**The keep rule.** A rewrite is scored on the 100 held-out `check.json` questions and kept only
if it beats the incumbent by **more than 1.0 point** — one question out of a hundred is luck, and
a rewrite that merely ties is discarded. Any candidate containing a prescriptive rounding rule is
rejected before it is scored, sentence by sentence, so that "never round, keep 4 decimals" passes
and "round all answers to one decimal" does not.

**When it stops.** After two consecutive rounds without a keep, or when the incumbent reaches
97%, or when the remaining call budget cannot pay for another full round; hard caps are 5 rounds
and 1,500 calls.

**How the analyst answers one question.** Program-aided: one call returns
`{"formula": "...", "answer": ...}`, the model reads the row and writes the arithmetic with the
table's numbers, and `calc()` evaluates it — so a slip in long division does not become a wrong
number. A single retry is made if the reply cannot be parsed or the call was rate-limited.

#### Scores

![Check score per round and the final test score](assets/scores.png)

| Version | learn.json | check.json | kept? |
| --- | --- | --- | --- |
| Plain `INITIAL_INSTRUCTIONS` (measured separately, not in `history.csv`) | — | **56.0%** | — |
| Round 0: probe-derived instructions | — | **100.0%** | start |
| Round 1: optimizer rewrite | 100.0% | **100.0%** | no (needs > 101.0) |
| **test.json (100 unseen questions)** | — | — | **99.0%** |

Loop cost: 406 model calls, 377k input / 405k output tokens, 9.0 minutes.

The plain instructions score 56.0% and the failure is not spread evenly: `average` 10/10,
`ratio` 10/10, `by how much` 15/15, `share` 20/20, but `change` **1/25** and `growth` **0/20**.
That is exactly the ambiguity the handout describes — a plain prompt silently reads "the change"
as an amount and never guesses a compound rate. The probe fixes those two kinds without disturbing
the four that already worked, which is also why the round-1 rewrite could not improve on 100.0 and
was rejected: at that point the only way left to move the check score was to break something.
`history.csv` therefore has two rows, not five; the loop stopped on the 97% rule rather than
spending the remaining budget on rewrites that cannot beat a perfect check score.

#### What the loop found in the Harbour house style

`best_instructions.txt` contains six rules. Each is verified here against a `learn.json` item,
recomputed by hand:

| Kind | Learned rule | Check |
| --- | --- | --- |
| change | percentage: `(X₂ − X₁) / abs(X₁) × 100`, signed | L008: (27,288 − 30,938)/30,938 = **−11.7978** ✓ |
| growth | compound annual rate over n years: `((X₂/X₁)^(1/n) − 1) × 100` | L002: (36,146/14,448)^½ − 1 = **58.1708** ✓ |
| share | change in **percentage points**, not relative change | L009: 224.2/711.7 − 138.4/476.2 = **2.4386** ✓ |
| by how much | **absolute** amount: `abs(X₂ − X₁)` | L001: 7,555 − 6,456 = **1,099** ✓ |
| average | mean of the two years | L005: (791.8 + 896.9)/2 = **844.35** ✓ |
| ratio | plain multiple `X/Y` in the year asked, not a percentage | L018: 1.5/6.2 = **0.2419** ✓ |

Two of these are worth flagging.

*The sign convention is not uniform.* Harbour keeps the sign for `change` and `growth` (L008
−11.7978, L015 −37.5311) but reports `by how much ... decrease` as a **magnitude**: all 16
"decrease" questions across learn, check and test carry positive desk answers (0.02, 89, 1,664,
93,149 …). So `abs()` in rule 2 is right for this desk and would be wrong for a desk that signs
its declines — it is a learned choice, not a general law, and the probe only adopts it where the
desk's own numbers support it.

*One rule is slightly too narrow.* `average` is hard-coded as `(X₁ + X₂)/2`, i.e. exactly two
years. Every question in this desk's files says "over Y1 and Y2", so it is never wrong here, but a
three-year average would silently take the wrong pair of years. The same is true of `ratio`, which
ignores the year when only one is given.

#### The one mistake the analyst still makes

`T013` — *"What was the change in Professional services from 2017 to 2018?"* Desk **−5.5242**, we
answered **−6.6431**.

The table's columns run **2019 | 2018 | 2017**:

| (In thousands) | 2019 | 2018 | 2017 |
| --- | --- | --- | --- |
| Professional services | 26,343 | 24,593 | 26,031 |

The desk's number is (24,593 − 26,031)/26,031 = −5.5242, the change from 2017 to 2018. Our number
is (24,593 − 26,343)/26,343 = −6.6431, the change from **2019** to 2018 — the formula was right and
the operands were the wrong pair: with the columns in descending order and a question that spans
the middle pair, the model took the leftmost column as the base.

This is the failure mode program-aided answering cannot catch. `calc()` faithfully evaluates the
pair it is given, so the error survives every guard in the loop; it is invisible to every aggregate signal in the loop —
the check score is 100, the probe's hit rate for `change` is 10/10 — so one mis-bound pair out of a
hundred questions never raises a flag. The fix is one line in the instruction sheet — bind each year to its column from the
header row before subtracting — but I did not add it after measuring, so that the instructions in
this repository are exactly the ones that produced the 99/100 reported above.

### Task 3 — Reflection: guidelines for human–AI collaboration

This homework is a compact model of the whole problem. A desk holds a standard that
nobody wrote down; an AI has to act on it; the only feedback is a number attached to a
finished answer. Everything I believe about working with AI is in that loop, and the loop
changed what I believe.

**1. Externalise the rubric, or accept that the AI will guess it.**
Harbour's house style lives in the heads of its analysts: whether "the change" is an
amount or a percentage, whether three-year growth is a total, an average or a compound
rate. A plain instruction scored 56% — not because the model is weak, but because the
question is genuinely ambiguous and it silently picked one reading. In my loop the fix was
not a better prompt; it was turning the tacit rule into evidence: compute every sensible
reading of the same table, compare each against the desk's own number, keep the one that
matches. The collaboration principle is general. When an AI underperforms on a recurring
task, the first hypothesis should be "the standard is in my head, not in the brief", and
the first action should be to make the standard explicit and testable. This is also the
most useful thing a senior can give a junior: not the answer, but the decision rule behind
it.

**2. Put a verifier between the model and the world.**
My optimizer wrote fluent, confident instruction sheets. The single most damaging sentence
in this genre is a plausible one — "round all answers to one decimal" — which sounds like
hygiene and silently destroys answers. Persuasiveness and correctness are uncorrelated in
generated text, so no generated artefact should be the last step before it matters. The
loop therefore refuses a rewrite unless 100 held-out questions improve by more than one
point, and rejects any instruction containing a rounding rule outright. In my own work the
equivalent is simple: never accept a number, a citation or a summary that has not been
checked against a source I chose in advance.

**3. Split the work by failure mode, not by status.**
My analyst does perception — find the row, read the years, notice that (1,234) is negative
— and Python does the arithmetic. That split is not a hierarchy; it is a division based on
where each side actually fails. Language models misread long division far more often than
they misread a table; calculators never misread a table and cannot read one at all.
Delegation should follow the error profile of the sub-task. This is the practical antidote
to both cheerleading ("the model can do anything") and dismissal ("the model can't do
maths"): the same model is excellent and useless depending on which half of the job you
give it. The T013 error is the mirror image — a case where reading, not arithmetic, was
the weak link, and no amount of computing power at the next step could repair it.

**4. The human owns the objective; the AI owns the search.**
The loop can improve instructions, but it cannot tell me whether accuracy on a
100-question held-out set is the right target, whether a 0.5% tolerance reflects what the
desk means, or whether a rule that lifts the check score will generalise to next quarter.
Those are judgements about what "better" means, and they are exactly the judgements an
optimiser cannot make for me — it will optimise whatever I measure, including its own
overfitting. The same asymmetry appears in ordinary use: the model is far better than me at
producing twenty variants, and far worse at deciding which of the twenty I should want.
Keeping that division explicit is what stops delegation from becoming abdication.

**5. Keep some friction on purpose.**
A loop that accepted every rewrite would drift upward in confidence and downward in
quality. Mine is deliberately slowed down: a one-point margin so a lucky question is not
mistaken for progress, a stop after two rounds without a keep, a budget cap, a rule that
forbids the instructions from growing without limit. Friction is not inefficiency; it is
the mechanism by which a system stays corrigible. For a person the equivalent is to keep
doing part of the work unaided — sketch the estimate before asking, derive the formula
before accepting it — so that the faculty which evaluates the output does not atrophy while
the output improves.

**6. Build the loop, not just the answer.**
The most transferable thing I take from this homework is not the score. Writing an
optimiser forced me to state, in words a machine can act on, what a good answer is; that
is the same discipline as writing a good investment memo, and I was worse at it than I
assumed. Watching my own instructions get worse while sounding better was a lesson about
my own prose. And watching a 56% baseline become a working analyst was a lesson about
where leverage now sits: not in doing the task once, but in designing the feedback that
makes the task improve by itself.

**What this implies for an ideal partnership.** I would state it as four commitments.
*Externalise*: write the standard down, and treat the AI's failures as evidence that I
have not. *Verify*: attach a measurement to anything that matters, and trust the
measurement over the explanation. *Divide by failure mode*: give each side the part it is
demonstrably better at, and revisit the boundary as the tools change. *Retain the
objective*: keep for myself the decision about what counts as good, along with the
plain-text artefacts — data, instructions, code — that let me audit and leave. Agency, in
this framing, is not resistance to AI; it is ownership of the target function. Used that
way the technology expands what I can attempt, while the judgement about what is worth
attempting stays where it belongs.

---

**Reproducing this run.** `python3 hw5.py --desk public_desk` (about 5–15 minutes). If your
DeepSeek plan allows fewer than the starter's 16 parallel calls, `python3 tools/run_local.py
--desk public_desk` answers 8 at a time; the run reported above used that wrapper, and
`tools/make_assets.py` rebuilds both figures.
