# The corpus: one paper, one file

This directory is the model's reading list, kept as files. **Pulse** is a
differentiable model of human physiology (glucose, insulin, heart rate, blood
pressure, hormones, energy expenditure, and the organs that move them). It is
trained to agree with the medical literature. Each paper that reaches it
becomes one file here, and `python -m pulse.admit` decides whether the file may
enter.

You are handed one paper. You do not need to know how the model works inside.
You need to know three things: what the model can be told, how to write it
down, and when to say "it cannot be told this".

```
corpus/queue/<paper>.json      a paper waiting to be read: where its numbers are, no numbers
corpus/findings/<paper>.json   a paper the model can express: its numbers, as findings
corpus/refusals/<paper>.json   a paper it cannot yet express, and the one piece it is missing
```

**A paper is in exactly one of the three piles.** You are handed a paper from the
queue. When you file its finding or its refusal, **delete its `queue/` file in the same
commit**; the gate refuses a finding or a refusal whose paper is still queued, and a
test refuses a paper in two piles. `python -m pulse.admit --piles` counts them.

### The queue

One file per paper, so many readers can each take one without touching the same file.
It holds what a reader needs to start and nothing the reader must derive: no numbers,
and no `sealed` field (that follows from the slug and would go stale).

```json
{"paper": "horie-2018", "citation": "Horie I, et al. ... 2018.",
 "doi": "10.1111/jdi.12829", "pmid": "29489067", "pmcid": "PMC6215950",
 "licence": "CC BY-NC 4.0", "licence_url": "http://creativecommons.org/licenses/by-nc/4.0/",
 "protocol": "75 g OGTT after overnight fast; samples 0, 30, 60, 90, 120 min",
 "protocol_kinds": ["OGTT"], "population": "n=63 ... healthy Japanese adults",
 "population_class": "healthy",
 "reports": [{"marker": "glucose", "where": "Table 1 (0-120 min, by sex)", "form": "table"}],
 "uncertainty": "sd", "figure_only": false, "note": "free text"}
```

`doi`, `pmid`, `pmcid` and `licence_url` are always present, `null` when unknown, with at
least one identifier. `protocol_kinds` come from `OGTT, mixed meal, clamp, 24 h profile,
IVGTT, exercise, prolonged fast, other`; `population_class` is `healthy`, `nonhealthy` or
`mixed`; `reports[].form` is `table`, `text` or `figure`; `uncertainty` is `sd`, `sem`,
`ci`, `range` or `unlabelled`. `reports[].marker` is free text (a queued paper may report
what the model has no series for). The same DOI, PMID or PMCID in two files, or a slug
already in a Python registry, is refused. Full texts are not committed: the PMCID fetches
them again, and the licences differ.

`<paper>` is a lowercase slug, `firstauthor-year`: `schulla-2003`, `defronzo-1979`.
Where there is no author (a guideline, a reference range) use what it is:
`who-1999`. It is the file's name and the `paper` field, and the registry uses it
to decide, by a hash, whether this paper is **held out** of training and used
only to test the model. Nobody chooses that, and you cannot influence it except
by naming the paper truthfully. A slug ending in four digits must end in the
paper's year.

## What a finding is

A finding is one reported number, in a protocol, with a place in the paper and a
stated uncertainty. The model is a simulator: you describe what the subjects
did (the **protocol**: when they ate, slept, were infused), and what was
measured (the **marker**, over a **window** of minutes, summarised by a
**statistic**). The model rolls virtual people through the protocol and is
pulled toward the paper's number, as hard as the paper's uncertainty justifies.

Write only what the paper prints. Never fill a number from memory, never take
a "typical" value, never write a range as if it were a measurement. If the paper
gives a number only in a figure, write it only if you can read it off with a
stated uncertainty; otherwise leave it out. A number with no place in a paper is
not a finding.

### A complete example

This file is parsed by the test suite, so it cannot go stale. It is made up.

```json
{
  "paper": "example-2099",
  "citation": {
    "authors": "Example A, Example B",
    "title": "A made-up study used as the worked example",
    "journal": "Journal of Made-Up Examples",
    "year": 2099,
    "doi": "10.0000/example.2099"
  },
  "population": {
    "n": 12,
    "sex": "male",
    "age_years": {
      "mean": 25.0,
      "sd": 3.0,
      "min": 20.0,
      "max": 31.0
    },
    "bmi": null,
    "status": "healthy",
    "description": "Twelve made-up healthy young men."
  },
  "protocols": [
    {
      "name": "ogtt",
      "description": "75 g oral glucose after an overnight fast, two hours observed",
      "duration_min": 121,
      "start_hour": 8.0,
      "meals": [
        {
          "t_min": 0,
          "carbs_g": 75.0,
          "fat_g": 0.0,
          "protein_g": 0.0
        }
      ],
      "assumed": ["start_hour"]
    },
    {
      "name": "fasting",
      "description": "the same morning with water only",
      "duration_min": 120,
      "start_hour": 8.0,
      "meals": [],
      "assumed": ["start_hour"]
    }
  ],
  "findings": [
    {
      "id": "ogtt_glucose_peak",
      "description": "Peak plasma glucose in the first two hours of the OGTT",
      "marker": "glucose",
      "statistic": "peak_value",
      "protocols": [
        "ogtt"
      ],
      "window": {
        "start_min": 0,
        "end_min": 120
      },
      "value": 8.0,
      "unit": "mmol/L",
      "uncertainty": {
        "kind": "sd",
        "value": 1.2,
        "n": 12
      },
      "location": {
        "where": "Table 2, row 'peak'",
        "quote": "Peak glucose was 8.0 (SD 1.2) mmol/L (n = 12)."
      }
    },
    {
      "id": "ogtt_insulin_curve",
      "description": "Plasma insulin through the OGTT, mean and standard error",
      "marker": "insulin",
      "statistic": "curve",
      "protocols": [
        "ogtt"
      ],
      "unit": "pmol/L",
      "points": [
        {
          "t_min": 0,
          "value": 60.0,
          "uncertainty": {
            "kind": "sem",
            "value": 6.0,
            "n": 12
          }
        },
        {
          "t_min": 30,
          "value": 420.0,
          "uncertainty": {
            "kind": "sem",
            "value": 60.0,
            "n": 12
          }
        },
        {
          "t_min": 60,
          "value": 480.0,
          "uncertainty": {
            "kind": "sem",
            "value": 72.0,
            "n": 12
          }
        },
        {
          "t_min": 90,
          "value": 300.0,
          "uncertainty": {
            "kind": "sem",
            "value": 48.0,
            "n": 12
          }
        }
      ],
      "location": {
        "where": "Figure 1B",
        "quote": "Insulin (pmol/L) at 0, 30, 60 and 90 min: 60, 420, 480, 300 (mean +/- SEM)."
      }
    },
    {
      "id": "ogtt_minus_fasting_glucose",
      "description": "Mean glucose over the second hour, OGTT minus the water-only morning",
      "marker": "glucose",
      "statistic": "delta_means",
      "protocols": [
        "fasting",
        "ogtt"
      ],
      "window": {
        "start_min": 60,
        "end_min": 120
      },
      "value": 1.1,
      "unit": "mmol/L",
      "uncertainty": {
        "kind": "ci",
        "low": 0.5,
        "high": 1.7,
        "level": 95,
        "n": 12
      },
      "location": {
        "where": "Results, paragraph 3",
        "quote": "The second-hour difference was 1.1 mmol/L (95% CI 0.5 to 1.7)."
      }
    },
    {
      "id": "ogtt_glucose_second_hour_rise",
      "description": "Glucose over the second hour of the OGTT minus the fasting sample at minute 0",
      "marker": "glucose",
      "statistic": "change_from_baseline",
      "protocols": [
        "ogtt"
      ],
      "window": {
        "start_min": 60,
        "end_min": 121
      },
      "baseline_window": {
        "start_min": 0,
        "end_min": 1
      },
      "value": 1.4,
      "unit": "mmol/L",
      "uncertainty": {
        "kind": "sem",
        "value": 0.2,
        "n": 12
      },
      "location": {
        "where": "Results, paragraph 4",
        "quote": "From fasting to the second hour glucose rose by 1.4 (SEM 0.2) mmol/L."
      }
    },
    {
      "id": "ogtt_glucose_auc",
      "description": "Area under the glucose curve, 0 to 120 min, trapezoid on the five samples",
      "marker": "glucose",
      "statistic": "area_under_curve",
      "protocols": [
        "ogtt"
      ],
      "times": [0, 30, 60, 90, 120],
      "value": 900.0,
      "unit": "mmol/L",
      "time_unit": "min",
      "uncertainty": {
        "kind": "sd",
        "value": 100.0,
        "n": 12
      },
      "location": {
        "where": "Table 3, row 'AUC'",
        "quote": "Glucose AUC 0-120 min (mmol/L x min) | 900 (SD 100)"
      }
    },
    {
      "id": "ogtt_glucose_iauc",
      "description": "Positive incremental area under the glucose curve, 0 to 120 min, over the fasting sample",
      "marker": "glucose",
      "statistic": "incremental_area",
      "protocols": [
        "ogtt"
      ],
      "times": [0, 30, 60, 90, 120],
      "below_baseline": "ignored",
      "value": 210.0,
      "unit": "mmol/L",
      "time_unit": "min",
      "uncertainty": {
        "kind": "sem",
        "value": 25.0,
        "n": 12
      },
      "location": {
        "where": "Table 3, row 'iAUC'",
        "quote": "Glucose iAUC 0-120 min (mmol/L x min) | 210 (SEM 25); only the area above fasting is counted"
      }
    }
  ],
  "left_out": [
    {
      "what": "serum total cholesterol at each sampling time (Table 2)",
      "missing": {"kind": "marker", "name": "cholesterol"}
    },
    {
      "what": "glucagon time course (Figure 3 only)",
      "missing": {"kind": "source", "name": "figure_only"}
    }
  ]
}
```

### The top level

| key | what it is |
|---|---|
| `paper` | the slug; also the file name |
| `citation` | `authors`, `title`, `journal`, `year`, and **at least one** of `doi`, `pmid`, `pmcid` (DOI as `10.xxxx/...`, PMID digits, PMCID `PMC123`). The same identifier under two slugs is refused: it is one paper. |
| `population` | who was measured, below |
| `protocols` | what they did, below |
| `findings` | the numbers, below |
| `left_out` | what the paper reports that you could not enter, and the piece that was missing; `[]` if nothing. Below. |

Every object is strict. An unknown key, a missing key, a wrong type, an unknown
marker or an unlisted unit is an error, and the gate lists **all** of a file's
errors together. Do not add keys; do not state `sigma`, `n_arm`, `weight`,
`shape` or `sealed`. They are computed or decided elsewhere.

### `population`

```json
{"n": 12, "sex": "male", "age_years": {"mean": 25.0, "sd": 3.0, "min": 20.0, "max": 31.0},
 "bmi": null, "status": "healthy", "description": "..."}
```

* `n` is the number of subjects the paper studied.
* `sex` is `female`, `male` or `mixed`.
* `age_years` and `bmi`: `null` if the paper does not report it. Otherwise all
  four of `mean`, `sd`, `min`, `max`, each a number or `null`, not all `null`.
  The virtual people are drawn from `[min, max]` if both are given, otherwise from
  `mean +/- 2 sd`.
  * `min` and `max` are the youngest and oldest (leanest and heaviest) subject
    **observed**. Enrolment criteria ("aged 18 to 40") are not that: put them in
    `description` and leave `min` and `max` `null`, unless the paper gives nothing
    else about age or BMI.
  * A median with an interquartile range is not a mean and an SD: `null`.
  * If the paper gives mean and standard error, `sd` is `SE x sqrt(n)`; say in
    `description` that you computed it. (This is the one place you convert. It
    only shapes who the virtual people are; no finding is scored against it.)
  * If the paper gives age or BMI for a larger or pooled group and not for the
    group the findings are about, use it and say so in `description`.
* `vo2max` (optional; leave the key out if the paper does not print it): the group's
  maximal or peak oxygen uptake in **mL/kg/min as printed**, written like `age_years`
  (`mean`, `sd`, `min`, `max`; the same rules, the same SE conversion, a median with an IQR
  is `null`). Take the maximal test's value for the group the findings are about, from the
  paper's own table or text. Do not convert: L/min or mL/min is not this field (do not divide by
  a body mass the paper printed for another group), `% predicted` is not, and neither is
  a value estimated from a field test or a formula, nor `VO2 at a stage` (that is the activity,
  not the person). It is an input about who the people are, never a score, and puts no
  finding in or out of the corpus. Say in `description` which test it is from, with a quote
  (`Methods, Participants: 'VO2peak of 39.8 +/- 4.1 ml/kg/min'`). A frozen model ignores it
  (`training.factors.FITNESS_FROM_VO2MAX`); a run that learns the heart-rate fitness gain
  sets the fitness code from it.
* `status` is `healthy` or `unselected` (no screening was reported). **Nothing
  else.** `healthy` is what the paper calls healthy, or has screened as such:
  a group classed as normal glucose tolerance by an oral glucose test is
  screened. To the model it means insulin sensitivity and beta-cell function on
  the good side of the median, so do not give it to a group the paper only
  calls "without diabetes". Diabetes, hypertension, pregnancy, an illness, a birth weight, a
  genotype, a drug the model has no input for: **name the trait**, never refuse the paper for
  it and never give the group the wrong status (see `traits` below). Obesity is not a
  condition here; it is a
  `bmi` range with `unselected`, also where the paper calls the group healthy
  (`healthy` would tell the model that the group's insulin sensitivity is better
  than the median whatever its BMI), unless its glucose tolerance was screened
  by a test.
* `traits` (optional) names what is true of these people beyond sex, age, BMI and fitness. There is
  no standard person: a paper's group is entered as the group it is. Each trait is
  `{"name": "birth_weight_class", "what": "born under 1500 g", "location": {"where": "Methods,
  Participants", "quote": "born with very low birth weight (<1500 g)"}}`: `name` is lowercase
  with underscores (**reuse a name in use**; `python -m pulse.admit --traits` lists them), `what`
  is the value as the paper prints it, `location` is checked like any quote. A trait never
  changes `status` (a group with a trait is `unselected` unless the paper screened it as healthy).
  `traits: []` or no `traits` is "no trait to name". A person model that does not read a trait yet
  files the finding at weight 0 and keeps it out of the board score, so enter it exactly as
  you would a finding the model could use: nothing is lost, and it switches on, with no
  re-reading, the day the model reads that trait. Name a trait when it is a property of
  the people (a condition, a genotype, a birth weight, a medication taken as usual). Do not
  name as a trait a group chosen by the measurement the finding is about (below), or the
  same people as another paper.
* **One name per property.** Papers word one property several ways ("PCOS", "polycystic ovary
  syndrome", "prior" and "a history of" gestational diabetes, "sedentary" and "physically inactive");
  the gate refuses the second spelling and asks for the name already in use. It refuses `pcos` and asks
  for `polycystic_ovary_syndrome`; `first_degree_relative_of_type_2_diabetes` for
  `first_degree_relative_type_2_diabetes`; `prior_gestational_diabetes`, `previous_gestational_diabetes`,
  `history_of_gestational_diabetes` and `recent_gestational_diabetes` for `gestational_diabetes_history`;
  `oral_antidiabetic_treatment` for `oral_antidiabetic_medication`; `diabetes_medication` for
  `glucose_lowering_medication`; `type_2_diabetes_risk` for `increased_type_2_diabetes_risk`;
  `insulin_resistant` for `insulin_resistance`; and `physically_inactive` for `sedentary`. Put the paper's own words in `what`
  and the quote, which stay as printed. The names in use are listed by `python -m pulse.admit --traits`
  (**reuse one**). A narrower group, the opposite, or a different diagnosis is its own name.
* **Ancestry is a trait too, and it trains.** When the paper states who the people are by descent or
  community (an Old Order Amish cohort, a named national cohort, an ethnic group the paper reports),
  name it: `{"name": "old_order_amish", "what": "Old Order Amish volunteers", "location": {...}}`. These traits
  are recorded on the finding and the finding trains as it would without them: they never hold an item
  at weight 0. The names in use are listed by `python -m pulse.admit --traits` (**reuse one**); for a
  new group write `ancestry_<group>` in lowercase with underscores (`ancestry_japanese_national_cohort`), which
  is recorded the same way. **Take it from the paper's own words about its participants, never from the country the
  authors work in or the journal.** A trait the paper states about condition rather than descent
  (diabetes, a birth weight) is not an ancestry: it waits, as above.
  **One name per descent.** Papers word one group several ways ("Caucasian", "white", "European American",
  "a European cohort"); the gate refuses the variants `ancestry_caucasian`, `ancestry_caucasian_american`,
  `ancestry_european` and `ancestry_european_american` and asks for `ancestry_white`; likewise
  `ancestry_african_american_and_european_american` and `ancestry_black_and_white_american` for
  `ancestry_african_american_and_white`. Put the paper's own
  words in `what` and the quote, which stay as printed. Names in use, to reuse before making one:
  `ancestry_white`, `ancestry_non_hispanic_white` (a narrower group, its own name), `ancestry_african_american`,
  `ancestry_sub_saharan_african`, `ancestry_chinese`, `ancestry_japanese`, `ancestry_east_asian`, `ancestry_indian`,
  `ancestry_african_american_and_white`, `ancestry_native_american`, `ancestry_danish`, `ancestry_east_german`, `ancestry_swedish_twin_registry`,
  `old_order_amish`. A group of two or more descents is named as the mix the paper states
  (`ancestry_african_american_and_white`), and a different mix is a name of its own; a paper that gives each group its own
  arm names each arm's ancestry on that arm.
* A protocol's `population` can carry its own `traits` for one arm (`type_2_diabetes` for the
  patients, `[]` for the controls); an arm that gives none has the population's. An arm's list **replaces**
  the population's, so repeat an ancestry that holds for the arm.
* A protocol can override `sex`, `age_years`, `bmi`, `vo2max` or `status` for one arm, when
  the paper compares groups (lean against obese, young against old). `age_years`,
  `bmi` and `vo2max` are written as at the top level, with that group's printed numbers
  (`{"mean": 57.0, "sd": 7.0, "min": null, "max": null}`), and must give a
  range: `min` and `max`, or `mean` and `sd`.
* Sex, age, BMI and VO2max are all the model can be told about a group. Groups the paper
  separates by anything else (insulin-sensitive against insulin-resistant, high
  against low responders, trained against untrained) cannot be entered as two
  arms: the model would be asked for two different numbers from the same
  people. Enter the pooled group if the paper reports it, or the one group that
  is plainly the healthy reference, and leave the other out.
* A group chosen by a measurement cannot give a finding about that measurement.
  The clamp glucose uptake of people enrolled for an uptake above
  5 mg/kg/min, or the fasting insulin of people enrolled for a low HOMA-IR,
  says who was let in, not what the body does: leave it out (`population`,
  `group_split_by_measurement`). Screening at a diagnostic threshold does not
  count: a cohort from which diabetes or impaired glucose tolerance was
  excluded is what `healthy` means, and its two-hour glucose can be entered.

### `protocols`

One entry per distinct arm of the paper's design that a finding uses. Every
protocol must be used by at least one finding.

| key | |
|---|---|
| `name` | lowercase letters, digits, underscore |
| `description` | one line |
| `duration_min` | minutes simulated: the arm has a state at minutes 0 to `duration_min - 1`. A test sampled at 0 and 120 minutes needs 121. |
| `start_hour` | clock hour at minute 0 (8.0 is 08:00); the model has a circadian clock |
| `meals` | list of `{"t_min", "carbs_g", "fat_g", "protein_g"}`, each with the optional details of "What a meal says" below; `[]` for none. `carbs_g` is available (digestible) carbohydrate. An oral glucose load is carbs only. |
| `assumed` | the keys of this protocol whose values **the paper does not state**; `[]` if it states them all. Below. |
| `prefast_hours` | optional: hours since the last meal when the arm starts (overnight is about 10); the nights in it are slept, 23:00 to 07:00 |
| `init` | optional: `cold` (default; the person is spun up through a normal fed day, then fasted `prefast_hours`) or `norm_center` (start from typical values; use when the paper's subjects were not in a clean fasted state) |
| `population` | optional override, above |

**`assumed`.** A paper rarely states everything a simulation needs. "In the
morning after an overnight fast" gives neither a clock hour nor a number of
hours, and a fasting sample has no duration at all. You still have to enter a
value: use 8.0 for a morning and 10 for an overnight fast, and a short run-in
for a single sample. Then name every key you filled in that way:

```json
"start_hour": 8.0, "prefast_hours": 10, "assumed": ["start_hour", "prefast_hours"]
```

A key is stated when the paper gives its value in words or numbers ("a 10-hour
fast", "at 08:00", "samples were drawn for 240 min"). Anything else is assumed,
however reasonable: a lower bound ("at least 12 h") is not a value. The second
reader checks this list against the paper as closely as the numbers, and the
gate prints it.

Do not assume a meal, a dose or an intensity: if the paper does not report what
the subjects ate or were given, the protocol cannot be written (leave those
findings out, or refuse with kind `input`). What you may do is **derive** an
input from numbers the paper prints, by the arithmetic below and no other. Then
the key goes in `assumed`, and the protocol's `description` gives the arithmetic
with the printed numbers it used, so that the second reader can redo it.

* **A meal given as energy and percentages of energy**: grams are
  `kcal x fraction / 4` for carbohydrate and protein and `/ 9` for fat.
* **A meal or a load given per kilogram**: times the group's mean body weight, if
  the paper prints it.
* **Total carbohydrate and fibre**: a paper that prints total carbohydrate and
  dietary fibre (as food labels outside Europe do) gives `carbs_g` = total minus
  fibre, and `fibre_g` is the printed fibre. A paper that prints available
  carbohydrate (or "carbohydrate" in a European nutrient table, which excludes
  fibre) gives `carbs_g` as printed; no arithmetic, nothing assumed.
* **Exercise.** `activity` is the model's own scale, defined by oxygen uptake:
  `level = (VO2 - 3.7) / 31.7`, with VO2 in mL/kg/min. (Rest is 3.7; level 0.7
  is 25.9 mL/kg/min, which is 130 W on a cycle ergometer for a 70 kg man.) Use
  the oxygen uptake the paper reports for the bout: measured, or a stated
  percentage of the group's measured maximum times that maximum, or METs
  times 3.5. For a cycle ergometer work rate with no oxygen uptake,
  `level = watts / 186`. "70% of VO2max" with no VO2max printed, a heart-rate
  target, or a perceived exertion is not an intensity the model can be given:
  leave the bout out. The scale runs to 2.0 (VO2 67 mL/kg/min). An all-out
  sprint (a Wingate, or any bout whose power in seconds-long efforts puts it
  above 2.0) is left out as `exercise_above_activity_scale`; above 1.0 the
  model is extrapolating, so say in the protocol description that it is.

### What a meal says

The model is given a meal as three numbers: grams of carbohydrate, fat and
protein. Many papers say more, and some compare meals that the three numbers
cannot tell apart (butter against coconut oil at the same grams). A meal may
carry what the paper prints beyond its grams, in these optional keys, **each
entered only when the paper states it**:

| key | what it is | rule |
|---|---|---|
| `fibre_g` | dietary fibre, g | not part of `carbs_g` (see the derivation above) |
| `sugars_g` | total sugars, g | part of `carbs_g`, so not above it |
| `fat_g_by_type` | `{"saturated": g, "monounsaturated": g, "polyunsaturated": g}`, any of the three | each part of `fat_g`; together not above it |
| `fat_source` | the added fat, as printed: `"butter"`, `"coconut oil"`, `"safflower and olive oil"` | text, 80 characters at most; only with `fat_g` above 0 |
| `protein_source` | one of `whey`, `casein`, `dairy` (milk, yogurt, cheese: the whole milk protein), `soy`, `plant` (cereal, legume, nut, other than soy), `egg`, `meat`, `fish`, `mixed` (several of these, none dominant), `other` | only with `protein_g` above 0; the printed name goes in the protocol's `description` |
| `form` | `liquid` (a drink), `solid`, or `mixed` (a solid meal with a drink that carries a real part of its grams) | |
| `food` | the meal as printed, briefly: `"white bread and turkey"` | text, 80 characters at most |

Printed parts are rounded, so a sum of parts may pass the printed total by half a
gram per part; more than that is refused as a slip. A value, not a range: "about
5 g fibre" is stated, "less than 1 g" is not. Never fill a detail from a food
table or from what a food usually contains: the same rule as for the grams.

**The model reads these keys only when it is trained with `--meal-details`**
(`pulse/modules/food.py`: fibre, sugars, fat types, protein source and form; not
`food` or `fat_source`, which are free text). Without the flag an arm with them
rolls exactly as the same arm without them. Enter them whenever the paper states
them; the second reader checks them as closely as the grams.
They do one thing now: two arms with equal grams whose meals differ in a detail
**both** state are two protocols, and the gate does not hold them against each
other (check 5). A detail only one of them states does not separate them, and
`food` never does (it is a name, and two readers word one meal differently).

So a paper that compares meals differing only in what the grams do not say can
now be entered. Butter against coconut oil, at the printed 50 g of fat in each:

```json
{"protocols": [
  {"name": "butter_meal", "description": "Breakfast with 50 g butter (Table 1: 60 g carbohydrate, 50 g fat, 20 g protein)",
   "duration_min": 241, "start_hour": 8.0,
   "meals": [{"t_min": 0, "carbs_g": 60.0, "fat_g": 50.0, "protein_g": 20.0,
              "fat_g_by_type": {"saturated": 31.0, "monounsaturated": 13.0, "polyunsaturated": 2.0},
              "fat_source": "butter", "form": "solid", "food": "toast, jam and butter"}],
   "assumed": ["start_hour"]},
  {"name": "coconut_meal", "description": "The same breakfast with 50 g coconut oil in place of the butter",
   "duration_min": 241, "start_hour": 8.0,
   "meals": [{"t_min": 0, "carbs_g": 60.0, "fat_g": 50.0, "protein_g": 20.0,
              "fat_g_by_type": {"saturated": 43.0, "monounsaturated": 3.0, "polyunsaturated": 1.0},
              "fat_source": "coconut oil", "form": "solid", "food": "toast, jam and coconut oil"}],
   "assumed": ["start_hour"]}
]}
```

The two arms are one arm to the model today, so a finding that compares them (a
`delta_means` from butter to coconut oil) is a difference the model cannot yet
move: it fails check 4 and stays out (`input`, `meal_details_not_read`). Each
arm's own numbers can be entered.

What a meal still cannot say, as `left_out` names (kind `input`):
`fatty_acid_detail` (a single fatty acid or chain length, such as medium-chain
or punicic acid, beyond the three types; the oil itself goes in `fat_source`),
`fibre_type` (soluble against insoluble, an added fibre such as scFOS, beyond
its grams), `sugar_type` (fructose, sucrose, lactose or glucose at equal grams),
`starch_structure` (rice against pasta, a glycaemic index, cooking or particle
size at equal grams), `amino_acid_composition` (beyond `protein_source`),
`eating_rate`, and `meal_details_not_read` (a number that differs only through a
detail the model does not read yet). `meal_fat_composition` and `dietary_fibre`,
used before these keys, are now what the keys say: a paper left out for them can
be read again.

A protocol holds what its findings need and no more. For a sample drawn before
the first meal of a study day, end the arm after the sample: do not enter the
day's meals and sleep for a number that does not depend on them. It follows
that a fasting value needs no meal: when the paper's meal cannot be written (no
grams, no body weight), its fasting values still can, in a short fasted arm.

An arm that runs through a night needs the night. Awake is the baseline, so an
arm with no `sleep_wake` is a person who never slept. Enter the hours in bed
the paper gives; if it gives none, enter 23:00 to 07:00 (the night of the
model's own ordinary day) and put `sleep_wake` in `assumed`.

Optional inputs, each `{"segments": [{"from_min", "to_min", "level"}, ...]}` (and
`"unit"` where shown). A segment covers the whole minutes `from_min <= t <
to_min`: an input that must still be on for a sample at minute 120 runs to 121.
Outside the segments an input is at its baseline.

| input | baseline | level |
|---|---|---|
| `sleep_wake` | 1 (awake) | 0 asleep to 1 awake |
| `activity` | 0 (rest) | 0 to 2, intensity (0.7 is a hard cycling bout, 2.0 is VO2 67 mL/kg/min) |
| `glucose_infusion` | 0 | `unit`: `mg/dL/min` or `mg/kg/min` |
| `glucose_clamp` | 0 | target plasma glucose; `unit` is a glucose unit; 0 means no clamp that minute |
| `insulin_clamp` | 0 | plasma insulin plateau; `unit` is an insulin unit |
| `sglt2` | 0 | 1 is the steady state of empagliflozin 25 mg/day |
| `bile_fistula` | 0 | 1 drains bile completely |
| `glucose_bolus` | | `{"dose_g_per_kg", "start_min", "over_min"}`: an IV glucose bolus, as the IVGTT is run |

**A clamp** is entered at the plasma levels it held, because that is what
`insulin_clamp` and `glucose_clamp` are. Use the insulin and the glucose the
paper measured during the clamp, in the group and the arm you enter: then they
are stated. For glucose, use the paper's target if it prints no measurement. A
level taken from an approximate or pooled figure ("about 90 µU/mL", a mean over
both study conditions) goes in `assumed`. An insulin infusion rate
(40 mU/m²/min) is not a plasma level: with no measured insulin the clamp cannot
be entered (`input`, `insulin_infusion_rate`). What you enter as an input is
not also a finding.

If the paper's protocol needs an input that is not in this list (a drug, an
infusion of another hormone, hypoxia, cold, a posture change), write a refusal
of kind `input`. Do not approximate it with something else.

### `findings`

```json
{"id": "ogtt_glucose_peak", "description": "...", "marker": "glucose",
 "statistic": "peak_value", "protocols": ["ogtt"],
 "window": {"start_min": 0, "end_min": 120},
 "value": 8.0, "unit": "mmol/L",
 "uncertainty": {"kind": "sd", "value": 1.2, "n": 12},
 "location": {"where": "Table 2, row 'peak'", "quote": "Peak glucose was 8.0 (SD 1.2) mmol/L"}}
```

* `id` is unique in the file; the model sees it as `<paper>.<id>`.
* `marker` is a name from the marker table below.
* `value`, `unit`: the number **as the paper prints it, in the paper's unit.** The
  loader converts. Do not convert by hand; do not round.
* `location.where` names the table, figure or section; `location.quote` is the
  reported text with the number in it, copied. A second reader will check every
  number against this quote. For a table, quote the row's label and the cell,
  separated by ` | ` (`"Glucose, mg/dL | 85.1 ± 2.8"`), and name the column in
  `where`.
* `window` is minutes from the start of the arm, `start_min <= t < end_min`, and must
  lie inside `duration_min`.
* An optional `unusual_value_ok: "<reason>"` waives the check that a level lies in a
  plausible range for its marker (a value outside it is almost always a unit slip).
  Use it only when the paper really reports such a value.
* An optional `acknowledged_conflicts: ["<paper>.<id>"]` is explained under the gate.

### `left_out`

Almost every paper reports more than the model can take. Each thing you leave
out is recorded with the piece that was missing, so that the missing pieces can
be counted over all papers (`python -m pulse.admit --missing`): the count is
what the model and this format should learn next.

```json
{"what": "glucose median and interquartile range 0-120 min, by fast length (Tables 1 and 2)",
 "missing": {"kind": "operator", "name": "median_with_iqr"}}
```

* `what`: one line, with where it is in the paper. One entry for a family of
  numbers (all the C-peptide values), not one per number. No values: this is a
  list of gaps, not of findings.
* `missing.kind` is one of the refusal kinds (`marker`, `input`, `population`,
  `timescale`, `operator`, or `source` when the gap is in the paper and not in
  the model; see "When to write a refusal instead").
* `missing.name` is lowercase with underscores. **Reuse a name that is already
  in use** (run `--missing` to see them) before making one: two names for one
  gap are counted as two gaps. Names in use for `source`: `figure_only`,
  `unlabelled_uncertainty`, `uncertainty_not_printed`, `zero_uncertainty`,
  `unit_not_printed`, `unit_implausible`, `value_not_printed`,
  `time_not_printed`, `not_yet_entered` (the paper has it and the model has the series now; a reader has not entered it), `input_not_printed` (a meal, a dose, an infusion or an
  exercise intensity the paper does not give), `table_ambiguous`,
  `assay_not_comparable`.
* Leave out of `left_out` what nobody would enter: numbers about markers far
  from physiology the model covers (liver enzymes, questionnaire scores), a
  duplicate of a number you did enter, and statistics of the authors' own
  model fits.

#### The statistics

| `statistic` | the paper reports | protocols | `value` | uncertainty kinds |
|---|---|---|---|---|
| `mean_in_window` | the mean of the marker over the window | 1 | a level | `sd`, `sem`, `ci`, `range` |
| `peak_value` | the highest value in the window | 1 | a level | `sd`, `sem`, `ci`, `range` |
| `time_to_peak` | when the peak occurred | 1 | a time (`min`, `h`, `s`) on the **paper's clock from the start of the arm** | `sd`, `sem`, `ci`, `range` |
| `delta_means` | mean(second protocol) minus mean(first), over the window | 2, in the order *first*, *second* | a difference | `sd`, `sem`, `ci`, `range` |
| `delta_peaks` | peak(second) minus peak(first) | 2 | a difference | `sd`, `sem`, `ci`, `range` |
| `ratio_means` | mean(second) divided by mean(first) | 2 | unit `ratio` | `sem`, `ci` |
| `ratio_increments` | area above each arm's own baseline, second over first | 2 | unit `ratio` | `sem`, `ci` |
| `change_from_baseline` | the mean of the marker over `window` minus its mean over `baseline_window`, in one arm | 1 | a difference | `sd`, `sem`, `ci`, `range` |
| `ratio_to_baseline` | the mean of the marker over `window` divided by its mean over `baseline_window`, in one arm | 1 | unit `ratio` | `sem`, `ci` |
| `area_under_curve` | the trapezoidal area of one arm, over the sampling minutes `times` | 1 | an area: `unit` is the concentration, `time_unit` is `min` or `h`; or `per_span: true` for an area printed divided by its span | `sd`, `sem`, `ci`, `range` |
| `incremental_area` | the trapezoidal area of the marker above (or net of) the person's own baseline, over `times` | 1 | an area, as above | `sd`, `sem`, `ci`, `range` |
| `spread` | the between-person standard deviation of the person's window mean | 1 | an SD, in the marker's unit | `n_only`, `sem`, `ci` |
| `correlation` | Pearson r, across people, of the window mean with `partner` | 1 | unit `r` | `n_only`, `sem`, `ci` |
| `geometric_mean` | the geometric mean of the marker over the window: exp(mean over people of ln of each person's window mean) | 1 | a level | `ci`, `sd_log` |
| `geometric_area` | the geometric mean of each person's trapezoidal area over `times` | 1 | an area, as `area_under_curve` | `ci`, `sd_log` |
| `curve` | the marker at several timepoints | 1 | per point | per point: `sd`, `sem`, `ci`, `range` |

* Every statistic is taken **per person and then averaged over people**. So
  `peak_value` is the mean of each subject's own highest value (what papers call
  the peak or Cmax), wherever in the window it fell. The highest point of the
  mean curve is a different and smaller number: enter the mean curve as a `curve`.
* `ratio_increments` also takes `baseline_window` (the run-in, ending before `window`
  starts). It is for "incremental area under the curve" comparisons between two arms, where
  the fasting level must cancel. One arm's own incremental area is `incremental_area`.
* `ratio_to_baseline` is the mean of the marker over `window` divided by its mean over
  `baseline_window`, one arm, as a ratio of the two population means (the published
  number, not a mean of each person's ratio). It takes both windows, each inside the arm.
  The uncertainty is the standard error of the ratio, used whole. A paper that prints
  the level and its baseline gives you both numbers: divide, and propagate
  `se = r * sqrt((se_level / level)^2 + (se_base / base)^2)`; say in the description
  that the two are taken as independent, which overstates the error of a paired design.
* `change_from_baseline` is the mean of the marker over `window` minus its mean over
  `baseline_window`, one arm, one person at a time. It takes both windows, each inside the
  arm and nowhere else constrained (the baseline need not come first). The value is a
  difference: it converts by the unit's factor alone, never the offset.
* `area_under_curve` is the **trapezoidal** area of the marker over `times`, the minutes
  from the start of the arm at which the paper drew its samples (whole minutes, strictly
  increasing, at least two, inside the arm; an arm sampled at minute 120 needs
  `duration_min` 121). Papers compute an area from the samples they drew, so the model is
  read at those minutes and no others, and a dense integral of the model's curve is a
  different number. It takes no `window`. `unit` is the concentration as the paper prints
  it and `time_unit` is `min` or `h`: split "mmol/L x min" into `"unit": "mmol/L"` and
  `"time_unit": "min"`, and leave the printed form in the quote. A unit printed as one
  product (`mg*min/dL`, `mmol*h/L`) is split the same way.
* **An area printed divided by its span.** Some papers divide an area by the minutes it
  spans and print "a weighted average value over the time interval", in the marker's own
  unit. That is already the time-weighted mean the loader carries an area as, so write
  `"per_span": true` in place of `time_unit`, the `unit` the paper prints for it (mU/L,
  not mU/L x min), and the number exactly as printed: it is not divided again. `per_span`
  and `time_unit` are never both given. It applies to `area_under_curve` and
  `incremental_area` alike, only where the paper says it divided by the span (a net
  incremental area of 12.5 mU/L over 0 to 180 min is 12.5 uU/mL, where the same area in
  mU/L x min would be 2250). `incremental_area_per_minute`, used in `left_out` before, is
  now expressible: a paper left out for it can be read again. A paper that prints an "area
  under the curve" and names no rule is read as the trapezoid over its samples, and one
  that says nothing of a baseline as the total area: say either in the description. An
  area the paper says it got another way (the integral of a fitted curve) is left out.
* `incremental_area` is the trapezoidal area, over `times`, of the marker minus that
  person's baseline. The baseline is the person's value at the first of `times`, or, when
  the paper defines it as the mean of several samples, their mean over `baseline_window`
  (inside the arm; it may overlap `times`). `below_baseline` is **required**, one of
  three words:
  * `"subtracted"`: a net incremental area; stretches below baseline count negative.
  * `"ignored"`: only the area above baseline counts (a segment of two samples that
    crosses the baseline is cut where the straight line between them does: the
    "positive incremental area"). It cannot be negative.
  * `"unstated"`: the paper does not say, as most do not. The model then answers for
    both readings of its own curves: the paper's value is right if it lies between
    them and is held to the nearer one otherwise. The finding is as sharp as any other
    where the marker never goes under its baseline, and looser where it does.

  Write `subtracted` or `ignored` only on the paper's own words about what lies under
  baseline ("net", "negative areas were subtracted"; "only values above baseline",
  "negative areas were ignored"), or on a printed negative mean, which only a net area
  can have. "Incremental", "suprabasal" or "above baseline" alone do not say: one paper
  here defines its area as the "AUC above baseline" and prints a negative one.
* An area is a mean over people of one number per person, like every statistic here. Its
  value, unit and uncertainty are the paper's, and the SD and n it carries are those of the
  per-person areas. If the paper does not print the sampling minutes, leave the number out
  (`source`, `time_not_printed`).
* `geometric_mean` and `geometric_area` are for a paper that **log-transformed** the marker
  (or area) and prints geometric means with a 95% CI ("geometric mean (95% CI)", "back-transformed
  means", "analysed after log transformation", insulin, C-peptide, NEFA, GLP-1 and areas of
  them are the usual cases). Use them **only when the paper says so**, and **never turn a
  geometric mean into an arithmetic one**: it is smaller than the arithmetic mean, by
  about exp(s^2 / 2) for a log-SD s, and entering it as a `mean_in_window` pulls the model
  low. The paper's own arithmetic mean, where it prints one, is a different finding. They
  take the same fields as `mean_in_window` (`window`) and `area_under_curve` (`times`, and
  `time_unit` or `per_span`). The value must be positive and the marker strictly positive
  (a marker that can reach zero or go negative has no log). The uncertainty is the paper's
  `ci` **on the geometric mean**, `low` and `high` positive with the value inside them:
  the loader takes the log-scale width `ln(high) - ln(low)`, a standard error of ln GM from
  it as for any `ci`, and scores the model's prediction `exp(mean of ln x)` against
  `ln(value)`, so a residual is a ratio, not a difference. Where the paper prints
  instead the mean and SD of the **natural log** ("log mean", "SD of ln x"; the geometric mean
  is exp(log mean), which is the value you enter), give `sd_log` with that SD: it is the
  between-person SD of ln x, taken as sigma directly. Only a natural-log SD is accepted: a
  log10 SD is not entered as printed (convert it x ln 10 yourself only when the paper says
  log10, and say so in the note). A geometric mean printed with neither an interval nor an
  SD of the logs, or with a range, is not entered (left out:
  `source`, `uncertainty_not_printed`). A plain `sd` (of the raw values) is rejected. An area is a geometric mean of per-person areas
  only when the paper says the areas were log-transformed.
* `correlation` takes `partner`: another marker's name, or one of the person factors
  `insulin_resistance`, `beta_cell`, `adiposity`, `fitness`, `chronotype`,
  `hpa_reactivity`, `gastric_emptying`, `sex`, `age`.
* `delta_*` and `ratio_*` order matters: `protocols: ["fasting", "ogtt"]` is OGTT minus
  fasting.
* `curve` replaces `window`, `value` and `uncertainty` with `points`: a list of
  `{"t_min", "value", "uncertainty"}`; `unit` is shared. Times are minutes from the
  start of the arm and must fall inside it.
* If the paper reports a statistic that is not in this table (a median with an
  interquartile range, a slope, a threshold crossing), that is a refusal of kind `operator`.

## Units

Write each number in the paper's unit, spelled the way the paper spells it. The
loader converts to the model's unit through the table below and nowhere else.
Case, spaces and the micro sign are not significant (`µU/mL`, `uU/mL`, `uu/ml` are one unit).
A factor raised to minus one is read as a division (`mmol L-1` is `mmol/L`), `M` as
mol/L (`pM` is `pmol/L`), and the order of the divisors does not count
(`µmol/min/kg` is `µmol/kg/min`).
**A unit that is not in the table is refused, never guessed.** If the paper
uses one (cholecystokinin in pg/mL, VO2 in mL/kg/min, glucose infusion per kg of
fat-free mass), the number cannot be converted without knowing something the
loader does not: write a refusal of kind `input` or `marker` naming the unit, or
find the paper's own conversion and say so in the quote. Do not convert by hand
and enter the model's unit unless the paper itself states the converted number.

The gate also refuses a level (a mean, a peak, a curve point, an area under the
curve) that lies outside a plausible range for its marker, and a difference,
spread, change from baseline or incremental area wider than that whole range.
An area is checked as its time-weighted mean, the area divided by the span of
`times` (or the number as printed, with `per_span`). That is how the commonest slip is caught: 5.5 read as mg/dL when it
was mmol/L.

Differences (a change from baseline and an incremental area among them),
spreads and uncertainties convert by the factor alone; levels (an area under
the curve among them) by the factor and, for temperature only, an offset
(98.6 degF is 37 degC; a 1.8 degF difference is 1 degC).

Molar conversions use the molecular weights in `pulse/knowledge/corpus_units.py`.
Insulin uses 6.0 pmol/L per uU/mL (SI).

* **Insulin in U/L** is 1000 mU/L, so 1000 uU/mL: write `"unit": "U/L"` as printed
  (an area in U·min/L is `"U/L"` with `"time_unit": "min"`; 28.4 U·min/L is
  28,400 uU/mL x min). Some papers print "U/l" for what is really uU/mL; read as
  printed, a fasting insulin of 6.6 U/l is 6,600 uU/mL and the range check refuses
  it. Leave such a number out (`source`, `unit_implausible`); do not correct it.
* **Peptide hormones by mass** (insulin, GIP, GLP-1 in pg/mL, ng/L, ng/mL or ug/L)
  convert through the hormone's molar mass, stated once in the code: insulin
  5808 g/mol, GIP(1-42) 4983.5, GLP-1(7-36) amide 3297.7. pg/mL is ng/L and ng/mL
  is ug/L. 1 ug/L of insulin is 172.2 pmol/L, 28.70 uU/mL; 1 ug/L of GIP is
  200.7 pmol/L; 1 ug/L of GLP-1 is 303.2 pmol/L. An area in ug/L x min is
  `"unit": "ug/L"` with its `time_unit`, as any other.
* `insulin_in_u_per_l`, `insulin_in_pg_per_ml`, `gip_in_ng_per_l`,
  `gip_in_ug_per_l` and `glp1_in_ug_per_l`, used in `left_out` before these units
  were listed, are now expressible: a paper left out for them can be read again.

| marker | name | model unit | plausible level | accepted units (multiply by) |
|---|---|---|---|---|
| `glucose` | Blood Glucose | mg/dL | 40 to 400 | mg/dl (x1), mg/100ml (x1), mmol/l (x18.016), g/l (x100), mg/l (x0.1) |
| `insulin` | Insulin | μU/mL | 0 to 200 | uu/ml (x1), uiu/ml (x1), miu/l (x1), mu/l (x1), u/l (x1000), pmol/l (x0.166667), nmol/l (x166.667), pg/ml (x0.0286961), ng/l (x0.0286961), ng/ml (x28.6961), ug/l (x28.6961) |
| `glucagon` | Glucagon | pg/mL | 0 to 500 | pg/ml (x1), ng/l (x1), pmol/l (x3.4828) |
| `ffa` | Free Fatty Acids | mmol/L | 0 to 3 | mmol/l (x1), meq/l (x1), umol/l (x0.001), ueq/l (x0.001) |
| `bhb` | β-Hydroxybutyrate | mmol/L | 0 to 10 | mmol/l (x1), umol/l (x0.001), mg/dl (x0.0960615) |
| `lactate` | Lactate | mmol/L | 0 to 20 | mmol/l (x1), umol/l (x0.001), mg/dl (x0.111012) |
| `hepatic_output` | Hepatic glucose output | mg/kg/min | 0 to 12 | mg/kg/min (x1), umol/kg/min (x0.18016), mmol/kg/min (x180.16) |
| `ghrelin` | Ghrelin | pg/mL | 20 to 300 | pg/ml (x1), ng/l (x1), ng/ml (x1000), pmol/l (x3.37) |
| `leptin` | Leptin | ng/mL | 1 to 50 | ng/ml (x1), ug/l (x1), pg/ml (x0.001), pmol/l (x0.016) |
| `glp1` | GLP-1 | pmol/L | 2 to 100 | pmol/l (x1), pg/ml (x0.303242), ng/l (x0.303242), ng/ml (x303.242), ug/l (x303.242), nmol/l (x1000) |
| `cortisol` | Cortisol | μg/dL | 1 to 40 | ug/dl (x1), ug/l (x0.1), ng/ml (x0.1), nmol/l (x0.036246) |
| `acth` | ACTH | pg/mL | 5 to 120 | pg/ml (x1), ng/l (x1), pmol/l (x4.541) |
| `hr` | Heart Rate | bpm | 30 to 220 | bpm (x1), beats/min (x1), b/min (x1), beats/minute (x1), /min (x1), 1/min (x1) |
| `hrv` | HRV (RMSSD) | ms | 0 to 300 | ms (x1), s (x1000) |
| `sbp` | Systolic BP | mmHg | 60 to 250 | mmhg (x1), mm/hg (x1), kpa (x7.50062) |
| `dbp` | Diastolic BP | mmHg | 30 to 150 | mmhg (x1), mm/hg (x1), kpa (x7.50062) |
| `temp` | Core Temperature | °C | 35 to 42 | °c (x1), degc (x1), °f (x0.555556 -17.7778), degf (x0.555556 -17.7778), k (x1 -273.15) |
| `rr` | Respiratory Rate | /min | 4 to 40 | /min (x1), 1/min (x1), breaths/min (x1) |
| `spo2` | SpO₂ | % | 70 to 100 | % (x1), fraction (x100) |
| `liver_glycogen` | Liver glycogen | g | 0 to 150 | g (x1) |
| `muscle_glycogen` | Muscle glycogen | g | 0 to 600 | g (x1) |
| `mitochondrial_capacity` | Mitochondrial capacity | × pop. mean | 0 to 3 | ×pop.mean (x1), x_pop_mean (x1) |
| `crh` | CRH | pg/mL | 0 to 500 | pg/ml (x1), ng/l (x1), pmol/l (x4.758) |
| `insulin_action` | Insulin action (remote) | a.u. | -5 to 5 | a.u. (x1) |
| `cck` | Cholecystokinin | pmol/L | 0 to 30 | pmol/l (x1) |
| `gallbladder_bile` | Gallbladder bile acids | mmol | 0 to 12 | mmol (x1), umol (x0.001) |
| `intestinal_bile` | Intestinal bile acids | mmol | 0 to 10 | mmol (x1), umol (x0.001) |
| `bile_acids` | Serum total bile acids | µmol/L | 0 to 100 | umol/l (x1), nmol/ml (x1), nmol/l (x0.001), mmol/l (x1000) |
| `fat_mass` | Fat mass | kg | 4 to 60 | kg (x1), g (x0.001), lb (x0.453592) |
| `insulin_slow` | Insulin (slow) | μU/mL | 0 to 80 | uu/ml (x1), uiu/ml (x1), miu/l (x1), mu/l (x1), u/l (x1000), pmol/l (x0.166667), nmol/l (x166.667), pg/ml (x0.0286961), ng/l (x0.0286961), ng/ml (x28.6961), ug/l (x28.6961) |
| `insulin_potentiator` | Insulin potentiator | mg/dL | 0 to 200 | mg/dl (x1) |
| `sns_tone` | Sympathetic tone | fraction | 0 to 1 | fraction (x1), % (x0.01) |
| `epinephrine` | Epinephrine | pg/mL | 0 to 1500 | pg/ml (x1), ng/l (x1), ng/ml (x1000), pmol/l (x0.1832), nmol/l (x183.2) |
| `gastric_carb` | Gastric carbohydrate | g | 0 to 200 | g (x1) |
| `gastric_protein` | Gastric protein | g | 0 to 150 | g (x1) |
| `gastric_fat` | Gastric fat | g | 0 to 150 | g (x1) |
| `circ_phase_offset` | Circadian phase | h | -6 to 6 | h (x1), min (x0.0166667) |
| `sleep_debt` | Sleep debt | h | -16 to 16 | h (x1), min (x0.0166667) |
| `hr_slow` | Post-exercise heart-rate drive | activity | 0 to 2 | activity (x1) |
| `gip` | GIP | pmol/L | 0 to 150 | pmol/l (x1), pg/ml (x0.200662), ng/l (x0.200662), ng/ml (x200.662), ug/l (x200.662), nmol/l (x1000) |
| `c_peptide` | C-peptide | pmol/L | 0 to 5000 | pmol/l (x1), nmol/l (x1000), ng/ml (x331.093), ug/l (x331.093), ng/dl (x3.31093), pg/ml (x0.331093), ng/l (x0.331093) |
| `chylomicron_tg` | Chylomicron triglyceride pool | g | 0 to 150 | g (x1) |
| `triglycerides` | Triglycerides | mmol/L | 0 to 15 | mmol/l (x1), mg/dl (x0.011294), mg/100ml (x0.011294), g/l (x1.1294), umol/l (x0.001) |
| `beta_rrp` | Beta-cell readily releasable pool | fraction | 0 to 2 | fraction (x1), % (x0.01) |
| `glycerol` | Glycerol | mmol/L | 0 to 2 | mmol/l (x1), umol/l (x0.001), mg/dl (x0.108589), mg/l (x0.0108589), ug/ml (x0.0108589) |
| `norepinephrine` | Norepinephrine | pg/mL | 0 to 6000 | pg/ml (x1), ng/l (x1), ng/ml (x1000), pmol/l (x0.16918), nmol/l (x169.18) |
| `glucose_infusion_rate` | Glucose infusion rate | mg/kg/min | 0 to 20 | mg/kg/min (x1), umol/kg/min (x0.18016), mmol/kg/min (x180.16) |
| `glucose_disposal` | Glucose disposal | mg/kg/min | 0 to 30 | mg/kg/min (x1), umol/kg/min (x0.18016), mmol/kg/min (x180.16) |
| `oral_glucose_appearance` | Oral glucose appearance | mg/kg/min | 0 to 20 | mg/kg/min (x1), umol/kg/min (x0.18016), mmol/kg/min (x180.16) |
| `glucose_appearance` | Total glucose appearance | mg/kg/min | 0 to 30 | mg/kg/min (x1), umol/kg/min (x0.18016), mmol/kg/min (x180.16) |
| `insulin_secretion_rate` | Insulin secretion rate | pmol/kg/min | 0 to 40 | pmol/kg/min (x1), nmol/kg/min (x1000) |
| `insulin_clearance` | Insulin clearance | mL/kg/min | 1 to 50 | ml/kg/min (x1), l/kg/min (x1000), ml/h/kg (x0.0166667), l/h/kg (x16.6667) |
| `carbohydrate_oxidation_rate` | Carbohydrate oxidation rate | g/min | 0 to 10 | g/min (x1), mg/min (x0.001), g/h (x0.0166667), g/day (x0.000694444), g/24h (x0.000694444) |
| `fat_oxidation_rate` | Fat oxidation rate | g/min | 0 to 3 | g/min (x1), mg/min (x0.001), g/h (x0.0166667), g/day (x0.000694444), g/24h (x0.000694444) |
| `mean_arterial_pressure` | Mean arterial pressure | mmHg | 40 to 180 | mmhg (x1), mm/hg (x1), kpa (x7.50062) |
| `pulse_pressure` | Pulse pressure | mmHg | 10 to 150 | mmhg (x1), mm/hg (x1), kpa (x7.50062) |
| `stroke_volume` | Stroke volume | mL | 20 to 220 | ml (x1), l (x1000) |
| `cardiac_output` | Cardiac output | L/min | 1.5 to 35 | l/min (x1), ml/min (x0.001) |
| `salivary_cortisol` | Salivary cortisol | nmol/L | 0.1 to 150 | nmol/l (x1), ug/dl (x27.5893), ng/ml (x2.75893), ug/l (x2.75893), ng/dl (x0.0275893), pg/ml (x0.00275893) |
| `minute_ventilation` | Minute ventilation | L/min | 2 to 220 | l/min (x1), ml/min (x0.001), l/s (x60) |
| `tidal_volume` | Tidal volume | L | 0.15 to 5 | l (x1), ml (x0.001) |
| `urinary_glucose` | Urinary glucose | mg/min | 0 to 1000 | mg/min (x1), mg/h (x0.0166667), g/h (x16.6667), g/day (x0.694444), g/24h (x0.694444), mmol/min (x180.16), mmol/day (x0.125111), mmol/24h (x0.125111) |
| `vo2` | Oxygen uptake | mL/min | 50 to 6000 | ml/min (x1), l/min (x1000) |
| `vco2` | Carbon dioxide output | mL/min | 50 to 6000 | ml/min (x1), l/min (x1000) |
| `rq` | Respiratory quotient | ratio | 0.5 to 1.5 | ratio (x1), rq (x1) |
| `energy_expenditure` | Energy expenditure | kcal/min | 0.2 to 40 | kcal/min (x1), kcal/h (x0.0166667), kcal/day (x0.000694444), kcal/24h (x0.000694444), kj/min (x0.239006), w (x0.0143403), kj/day (x0.000165976), mj/day (x0.165976) |
| `lipolysis` | Lipolysis | mmol/L/min | 0 to 5 | mmol/l/min (x1), umol/l/min (x0.001) |
| `gng_fraction` | Gluconeogenic fraction of glucose production | fraction | 0 to 1 | fraction (x1), % (x0.01) |
| `fat_absorption` | Fat absorption | fraction | 0 to 1 | fraction (x1), % (x0.01) |

The peak-time units are `min`, `h`, `s`. Ratios are `ratio`; correlations `r`.

## Stating uncertainty

Every number carries an `uncertainty` of a stated kind **and its n**. You report
what the paper printed; the loader works out how hard the model should be pulled.
Do not compute a standard error yourself and do not choose a sigma.

| `kind` | fields | when |
|---|---|---|
| `sd` | `value`, `n` | "mean (SD)" or "mean +/- SD": the spread between people |
| `sem` | `value`, `n` | "mean +/- SEM", error bars labelled standard error |
| `ci` | `low`, `high`, `level` (90, 95 or 99), `n` | a confidence interval **of the reported statistic** (for a geometric mean, the interval of the geometric mean: it is symmetric on the log scale, and only `ci` is accepted) |
| `range` | `low`, `high`, `n` | the smallest and largest individual |
| `sd_log` | `value`, `n` | only for `geometric_mean` and `geometric_area`: the SD of the natural log across people (paper's "SD of the log values", with GM = exp(log mean)) |
| `n_only` | `n` | only for `spread` and `correlation`, when the paper gives the statistic and its n and nothing else |

`n` is the number of **people** behind the number, not of tests or samples: twelve
subjects each tested three times are 12. If the paper says its standard error or
interval was computed over more measurements than people ("n = 36: 12 subjects x
3 repeated tests"), add `"observations": 36` beside `"n": 12`. The loader then
recovers the spread with the count the paper used and holds the mean only to what
twelve people support. If error bars are not labelled
(SD or SEM?) in text, caption or methods, do not guess: the finding cannot be
entered; leave the number out (`left_out`, kind `source`, name
`unlabelled_uncertainty`), or refuse the paper with that if nothing else is left. The statistic has to lie inside its own `ci` or `range`.

What the loader does (`pulse/knowledge/corpus_uncertainty.py`): the model scores the
mean of its virtual people against the paper's mean at a standard error
`sigma / sqrt(n_arm)`, where `sigma` is the **between-person SD** and `n_arm` the
paper's n. From an `sd` those are the SD and n. From an `sem` or a `ci` the SD is
recovered (`sem * sqrt(n)`; the t quantile for a CI; Wan et al. 2014 for a range).
An area (`area_under_curve`, `incremental_area`) and a change from baseline are means over
people of one number per person, and are treated as a mean is. An area is carried as its
time-weighted mean (the area in unit-minutes, divided by the minutes from the first to the
last of `times`), so it stays in the marker's unit; its value and its sigma are scaled
together by the same factor.
For a curve, a ratio of increments, a spread or a correlation the sigma is the
standard error itself. **n is capped at 25**: a paper with 200 subjects
is held to the standard error 25 would give, because one cohort's mean does not pin
the population's mean to 7% of its spread. A sigma tighter than the study supports
can wrongly exclude the truth, and that is the one mistake the format is built to
prevent.

A one-sided claim ("below 140 mg/dL", a diagnostic threshold, "rises", "is higher
than") has no reported number with an uncertainty and does not belong in a finding.

## When to write a refusal instead

Write a refusal when the paper is about something the model cannot be told. It is
not a failure: the pile of refusals is the specification for the model's next
change, and it is counted by kind.

```json
{
  "paper": "example-2098",
  "citation": {
    "authors": "Example C",
    "title": "A made-up study of a marker the model does not carry",
    "journal": "Journal of Made-Up Examples",
    "year": 2098,
    "pmid": "99999996"
  },
  "reported": [
    {
      "what": "plasma adiponectin fell 20% after the meal",
      "location": {
        "where": "Figure 2",
        "quote": "Adiponectin fell by 20% at 120 min."
      }
    }
  ],
  "missing": {
    "kind": "marker",
    "name": "adiponectin"
  },
  "detail": "The finding is about adiponectin, which the model has no state for."
}
```

`missing.kind` is exactly one of:

| kind | the missing piece | `name` examples |
|---|---|---|
| `marker` | something measured that the model has no series for. If the name is already a marker or observable, the file is refused. | `adiponectin`, `free_testosterone` |
| `input` | something done to the subjects that the protocol cannot express, or a unit that cannot be converted | `hypoxia`, `metformin`, `growth_hormone_infusion`, `cck_in_pg_per_ml` |
| `population` | people who cannot be entered even with a trait named: a group chosen by the measurement itself, or the same people as another paper | `group_split_by_measurement`, `shares_people_with_sealed_paper` |
| `timescale` | a duration or resolution the model does not simulate | `weeks_of_training`, `sub_minute_pulsatility` |
| `operator` | a kind of number the statistics do not cover | `median_with_iqr`, `slope`, `threshold_crossing` |
| `source` | not a gap in the model: the paper does not give what is needed | `figure_only`, `unlabelled_uncertainty`, `input_not_printed` |

`missing.name` is lowercase with underscores; reuse a name already in use
(`python -m pulse.admit --missing`) before making one.

`reported` lists what the paper reported that you could not enter: each with
`what`, and a `location` (`where`, `quote`) as for a finding. `detail` is one
sentence saying why the model cannot hold it. Use one refusal per paper, naming
the **one** piece that, if added, would let you write the file. If a paper has some
findings the model can express and some it cannot, write the finding file for the
first and no refusal: a paper is either a finding or a refusal, never both.

`python -m pulse.admit --refusals` counts the pile by kind and by name, and
`--missing` counts it together with what the finding files left out.

## Running the gate

```
uv run python -m pulse.admit corpus/findings/<paper>.json --paper <the paper's full text>
uv run python -m pulse.admit corpus/refusals/<paper>.json --paper <the paper's full text>
```

Run it with the paper. The full text (PubMed Central's or the publisher's XML or HTML,
or plain text) is not kept in this repository, and a test refuses one that is; without
`--paper` the gate runs every check but the one that needs it.

Exit 0 means admitted. The gate checks, and names the check that failed:

1. **the file parses**: strict; protocols well formed; units listed and values
   plausible; every number has a place in the paper (`where` and a `quote` containing
   the number); every uncertainty is of a stated kind;
2. **the paper is filed once**: the file is named for its paper; no other file or
   Python registry holds it; no other slug carries its DOI, PMID or PMCID; it is not
   also a refusal;
3. **each protocol runs** on the untrained student;
4. **each finding's number moves when the model's parameters move**: otherwise the
   model could not move the number whatever it learned. The gate rolls every protocol
   of the file once, nudges all the parameters along two random directions, rolls
   again from the same start, and compares each finding's predicted statistic. It
   proves that the number depends on some parameter, as training would see it. It
   does not say which parameter, or that the dependence is strong enough to learn
   from;
5. **no finding silently contradicts one already admitted**: on one protocol, marker,
   statistic and window, with targets further apart than their standard errors allow.
   If the disagreement is real, name the other item in `acknowledged_conflicts` so it
   is recorded, not hidden: a real conflict is the signal to change the model's
   structure, never to widen a sigma. Acknowledging a conflict that does not exist is
   refused.

With `--paper` it also checks that **each quote is in the paper**: word for word once
markup and typography are stripped, or, for a table row quoted as its label and its
cells, by all of its numbers standing together in the paper. A number the paper nowhere
prints is named, and the model is not run until the quotes pass. This catches the
number nobody printed. It does not show that a number was taken from the right row or
the right group: that is the second reader's work.

It also checks that the paper **shares no people with a sealed paper** (a finding file
only; refusals and queue items skip it). A paper that trains is compared with every
sealed file, a sealed paper with every training file, never with itself. The evidence is
a `value ± spread` pair printed by both: the committed files' finding values with their
uncertainty, curve points, and population means and SDs, and the pairs written in their
quotes and descriptions, against the new file's own, plus every `a ± b` or `a (±b)` in
the paper's text with `--paper` (so a paper whose findings left out the shared rows is
still caught). A pair counts only if distinctive: at least 5 significant digits across
the pair and at least 2 in each (129.43 ± 12.12 counts; 5.0 ± 0.4 and 120 ± 15 never).
Two shared pairs fail; one is printed as a note. The same evidence against a paper on
the **same** side of the seal (both train, or both sealed) is a warning, not a failure:
nothing leaks, but the same people's numbers would count twice, so the reader enters
each of their measures in one paper only and says which in `left_out` (`population`,
`same_people_as_other_paper`). A shared trial registration (NCT, ISRCTN,
ACTRN, DRKS, NTR, ChiCTR, UMIN, CTRI, EudraCT number, found in the committed files'
text and the paper's) fails too; a reference list that cites a sealed paper's trial can
therefore trip it, and the reader judges. Authors are not compared: the citation's
`authors` is usually "First A, et al.", too thin. A paper that fails is filed as a
refusal with `missing: {"kind": "population", "name": "shares_people_with_sealed_paper"}`,
as `refusals/garces-2020.json` is.

It then lists what each protocol `assumed`, and says whether the paper is
**sealed** (held out of training) or trains.

The gate uses only the untrained model and never prints how well any model fits a
finding. A finding is not better for agreeing with the model, and a paper is never to be
dropped because the model scores badly on it. Write what the paper says. The
second reader checks each number against its quote; the gate checks that it can be
used.

## Things that bite

* A meal is `{"t_min", "carbs_g", "fat_g", "protein_g"}`. Name all three. `carbs_g`
  is available carbohydrate: a total that includes fibre is not it (subtract the
  printed fibre).
* A 75 g OGTT is `carbs_g: 75`. Sugar in a drink is carbohydrate.
* Report the window the paper used. A "2-hour glucose" is a single time, not a mean
  of the second hour: use `mean_in_window` with a window of one minute
  (`end_min = start_min + 1`).
* IV glucose in g/kg is a `glucose_bolus`; per minute is a `glucose_infusion`.
* The clamp's glucose infusion rate is the marker `glucose_infusion_rate` (mg/kg/min).
* A tracer study's **oral (exogenous, meal) glucose appearance**, RaO, is the series
  `oral_glucose_appearance` (mg/kg/min): the rate at which glucose from the meal reaches the
  plasma, after the share the liver and muscle keep as glycogen. **Total Ra** (RaT, which
  includes endogenous production as well as oral appearance, excluding IV infusion) is the
  series `glucose_appearance` (mg/kg/min). Do not conflate the two: enter RaO under
  `oral_glucose_appearance` and RaT under `glucose_appearance`.
  A rate at a time is a `mean_in_window` or `curve_point`. A **cumulative amount** is the
  area of the rate: "RaO AUC 0-2 h, 723 mg/kg" is `area_under_curve` with `unit` `mg/kg/min`,
  `time_unit` `min` (or `h` with the number in mg/kg/min x h) and `times` the minutes the
  paper sampled, not a new series; the area of a rate in mg/kg/min over minutes is mg/kg.
  Grams need the body mass of the group, so a total printed only as grams (or as a percent of
  the load) is left out (`input`, `unit_per_body_mass`) unless the paper also prints mg/kg.
* Fasting studies: set `prefast_hours`. A "morning after an overnight fast" is about 10.
  A sample after 72 hours without food is a short arm with `prefast_hours: 72`, not
  a three-day arm: the person is spun up through a normal fed day and then fasted
  that long.
* `glucose` is blood (plasma) glucose. A glucose sensor reads interstitial fluid:
  leave its numbers out.
* An uncertainty printed as zero (`0.1 ± 0.0`) is a rounded number, not a
  measurement without error. Leave that number out.
* `ghrelin` in the model is a nominal level that rests near 100 pg/mL. It does not
  say active or total ghrelin, whose assays differ several-fold. Leave absolute
  ghrelin levels out.
* `glp1` and `gip` are the total hormone. The active (intact) forms run several-fold
  lower and are a different measurement: leave them out (`marker`, `active_glp1` or
  `active_gip`). If the paper does not say which form its assay reads, say so in
  the finding's description.
* A `glp1` level is entered as a **ratio to the same arm's own baseline** (`ratio_to_baseline`,
  or `ratio_increments` between two arms), never as an absolute level or area. Assays
  differ multiplicatively: fasting total GLP-1 in healthy adults runs from 3.4 pmol/L
  (`hjorth-2022`) to 48 pmol/L (`schwander-2014`) across the corpus, a spread no one
  body can fit. A lone fasting level, with no change from it printed, goes to `left_out`
  (kind `source`, name `assay_dependent_level`). A baseline that is not printed for the
  arm may be borrowed from the same subjects' other visit; say so in the description.
* A unit the paper does not print is not to be supplied from convention (RMSSD "in
  ms"): leave the number out.
* If the unit as printed converts to an absurd value (adrenaline in ng/mL), the paper
  has probably misprinted it. Leave the number out; do not correct the paper.
* When a table does not say when a baseline value was drawn, enter it on a fasted
  morning and put `duration_min` in `assumed`. That holds for a resting blood
  pressure or a fat mass from the participants' table as for a fasting glucose.
  It does not hold where the paper describes several occasions on which the
  value was measured (a meter read three times a day) and the table does not say
  which of them it prints: leave that out (`source`, `time_not_printed`). Whether
  the number looks like a fasting value is not a reason either way.
* A sample drawn a few hours after food the paper does not describe (subjects who
  "abstained for at least four hours") is not a fasting sample, and the state it
  was drawn in cannot be written: leave it out (`source`, `input_not_printed`).
* A "fasting" or "baseline" value that the paper defines as the mean of several
  samples (-20, -10 and 0 min) is a `mean_in_window` over the minutes those samples
  span, in a run-in before the load.
* A curve's `quote` joins its table rows with ` ; `, one row per time point, when
  the table has a row for each time.
* A number read only at minute 0 fails check 4: minute 0 is the state the protocol
  starts from, and training does not differentiate through how it got there. Give a
  baseline as the mean over a run-in (start the protocol 30 minutes before the load
  and put the meal at `t_min: 30`), or keep it as the first point of a curve, where
  the later points carry it.
* An area under the curve is only the paper's own number if it is computed over the
  paper's own samples. A table that gives the area and the sampling times separately
  (0, 30, 60, 90, 120 min) is a finding; an area over "the first two hours" of a curve
  drawn at times the paper does not list is not (`source`, `time_not_printed`).
* "AUC" and "iAUC" are not interchangeable: `area_under_curve` includes the fasting level
  (a glucose AUC of 16,000 mg/dL x min), `incremental_area` removes it. A paper's "AUC"
  that subtracts the baseline is an `incremental_area`; read its methods for `below_baseline`,
  and write `"unstated"` if they do not say what happens under baseline.
* When the paper's area starts at the load ("0 to 180 min") and the fasting samples were
  drawn before it, the first of `times` is the minute of the load and the fasting samples
  are the `baseline_window` (for an incremental area) or simply the run-in (for a total
  one): the model is still fasted at the minute the load is given.
* An area printed without saying which of the samples it spans (a test sampled from -15 to
  180 min, and an "AUC") is left out (`source`, `time_not_printed`), and so is one whose
  time unit is not printed (`source`, `unit_not_printed`).
* A power of ten in a column header ("x 10^3") is part of how the table prints the number,
  not a unit to convert: enter the number multiplied out, with its uncertainty, say so in
  the description, and keep the printed form in the quote. A header can mean either
  direction; if the gate's range check admits both, leave the number out
  (`source`, `table_ambiguous`).
* When a table prints parts and their total (an early and a late area and the whole one),
  add them up. Parts that miss the printed total by more than a unit or so in the last
  printed digit hold a misprint, and the paper does not show which cell it is: leave the
  parts out (`source`, `table_ambiguous`) and give the sums in the entry. One paper here
  prints two arms' totals in each other's columns.
* The sampling `times` are the minutes the paper drew blood, from the start of the arm:
  put the arm's load at the minute the paper's clock says, and the first sample at the
  first of `times`. An incremental area's baseline at the first sample is the start state
  of the arm when that sample is minute 0; the later samples still move with the model, so
  the finding passes check 4.
* One paper, many arms: declare each arm once, and let findings share it.
* Do not copy numbers from the abstract of a paper you have not read; do not copy
  from a review.
