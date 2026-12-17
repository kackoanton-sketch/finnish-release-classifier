# Finnish release classifier

A system that reads stock exchange releases from listed Finnish and Swedish companies and labels what each one
says happened: a profit warning, raised guidance, a new CEO, an order, an acquisition, and about 300 other event
types. It works in Finnish, Swedish and English.

This repository holds the self-contained parts of a larger private project, plus the training code for reference.

## The labels

There are 315 labels in 22 groups. Each one names something a release can say happened, and each comes with an example
sentence in English and Finnish.

| Label | Group | Example sentence |
| --- | --- | --- |
| Profit warning | Guidance | "Profit warning: the company's result will be clearly weaker than previously estimated." |
| Guidance raised | Guidance | "The company raises its guidance and now expects full-year operating profit to grow clearly." |
| Major order | Orders | "The company has received a significant order worth EUR 50 million." |
| Acquisition agreed | Mergers and acquisitions | "The company has agreed to acquire a competitor." |
| New CEO appointed | Management | "The board has appointed a new CEO, who will start in March." |
| Change negotiations | Workforce | "The company starts change negotiations concerning its personnel in Finland." |

![The 12 largest label groups](docs/img/label_groups_dark.png)

A release is labelled sentence by sentence, and one release can carry several labels. The hard part is the boundary
between similar labels: an acquisition that is agreed or completed, a CEO of the company or of a subsidiary, profit
that rose or fell. The [rubric](docs/LABELLING_RUBRIC.md) settles these cases in writing, so that every labeller
decides them the same way.

## How it works

1. **Label taxonomy and rubric.** The labels above ([`label_taxonomy.csv`](release_labels/data/label_taxonomy.csv))
   and the written rules for the boundaries between them ([`docs/LABELLING_RUBRIC.md`](docs/LABELLING_RUBRIC.md)).
2. **Training labels from LLM labellers.** Language models label releases against the rubric. Every label must quote
   its evidence word for word from the release, and a label that fails this check is rejected
   ([`label_validation.py`](release_labels/label_validation.py)).
3. **Fine-tuned BGE-M3.** The top layers of [BGE-M3](https://huggingface.co/BAAI/bge-m3) and a label head are
   fine-tuned on the labelled sentences, with grouped cross-validation so that a release never appears in both
   training and evaluation ([`reference/label_encoder.py`](reference/label_encoder.py)).
4. **Abstaining.** Each label has its own confidence line. Below the line the model gives no label, so an unsure
   release goes to a person instead of getting a wrong label.
5. **Rules on top.** Title patterns ([`title_tags.py`](release_labels/title_tags.py)) and rubric boundaries
   ([`precision_rules.py`](release_labels/precision_rules.py)) remove calls the text rules out. For example, a
   "major order" needs a stated value of at least 20 million, and a profit warning never stands on a routine report.

## Results

Measured on releases the model had not seen, against labels checked under the rubric:

| Evaluation set | Releases | Precision | Recall |
| --- | ---: | ---: | ---: |
| Random draw | 700 | 0.816 | 0.809 |

Six in ten of the labels the model gives (798 of 1,313) come with a confidence of 0.99 or above, and those were
right 94% of the time.

![How often a label is right, by the model's confidence](docs/img/confidence_bands_dark.png)

This is why the model abstains: a label it is only half sure of is usually wrong, so those are left for a person.

## Ongoing work: archetypes

Labels say what a single release reports. The next step looks at longer share-price moves and asks what came with
them. Every rise or decline of a Helsinki-listed share against the market, from 2000 to mid-2025, is an episode:
6,811 in all (3,765 rises and 3,046 declines). Rules sort each episode into one of 16 rise or 16 decline archetypes.

![The 10 most common rise archetypes](docs/img/rise_archetypes_dark.png)

Some examples, with the median move against the market and the median length in trading days:

| Archetype | Episodes | Median move | Median length |
| --- | ---: | ---: | ---: |
| Rise: rebound after a crash or profit warning | 1,011 | +24% | 14 days |
| Rise: single company news | 261 | +21% | 14 days |
| Rise: series of positive news | 409 | +63% | 106 days |
| Rise: guidance raise | 61 | +85% | 190 days |
| Decline: reversal after a run-up | 529 | -21% | 29 days |
| Decline: earnings miss | 146 | -18% | 34 days |
| Decline: series of negative news | 362 | -49% | 250 days |
| Decline: profit warning or guidance cut | 154 | -49% | 297 days |

One company as an example. Its share went through five long episodes between 2006 and 2014, each sorted into a
different archetype:

![One company, five archetypes, 2006 to 2014](docs/img/example_archetypes_dark.png)

The line is the share price against the market, so a flat line means the share moved with the market. Blue bands are
rises and orange bands are declines.

First findings:

- **The most common rise has no news behind it.** It is a rebound after a crash or a profit warning, and days with a
  release made only 2% of the move.
- **Moves driven by releases are larger and slower.** A series of positive news or a guidance raise runs for months,
  while a single piece of news is over in about three weeks.
- **Many moves stay unexplained.** No release accounts for 32% of the rises and 45% of the declines.

The aim is to tell the archetypes apart early, from the releases a company publishes.

## What is in this repository

| Path | What it is | Runs on its own |
| --- | --- | --- |
| `release_labels/` | Title tags, label validation, precision rules, the label taxonomy | Yes |
| `tests/` | 44 tests for the above | Yes |
| `docs/` | The rules the labellers follow, and the charts on this page | n/a |
| `reference/` | The fine-tuning code, as written in the private pipeline | No |

The file in `reference/` imports other parts of the private pipeline and is here to be read, not run.

## Running the tests

```
pip install -r requirements.txt
python -m pytest
```

## How it was built

I designed the system, wrote the specifications and reviewed the work; most of the code was written by AI coding
agents under those specifications, with tests and review steps for each change.

## Licence

The code is released under the MIT licence. BGE-M3 is published by BAAI under its own licence.
