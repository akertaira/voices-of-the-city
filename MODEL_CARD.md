# Model Card: voices-router v2

*Citizen-message router, project "Voices of the City" (Machine Learning II, RK2). Author: Tairabek Akerke Talgatkyzy.
Generated from `results/*.json` by `report/build_report.py`; every number below is reproduced by `python run_all.py`.*

**Model.** Multinomial logistic regression (C = 1) on L2-normalised 384-d sentence embeddings from
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (revision `e8f8c21122`), with language-mean centring
(alpha = 2.0). The language is identified from the text by a character-n-gram classifier.
Messages with confidence below 0.59 go to a human. Version v2
(package 1.0.0); previous version v1 (no centring) is kept for rollback.

**Intended use.** Suggest one of seven city-department queues for a short written message in Kazakh, Russian,
English, Turkish, Uzbek or Uyghur, so that an operator can confirm or correct it. **Out of scope:** emergencies
(call 112), any automatic reply or decision about a citizen, ranking or prioritising people, languages outside
the six, speech, images.

**Data.** SIB-200 (FLORES-200 sentences, professional translations; CC BY-SA 4.0), 7 topics mapped to
illustrative departments. Training: train + dev splits (4800 messages); evaluation:
the untouched test split (204 sentences x 6 languages). The text is encyclopaedic and news-like, **not real
citizen messages**; performance on real hotline traffic is unknown until audited.

**Performance (test split).**

| | English | Russian | Turkish | Kazakh | Uzbek | Uyghur | all |
|---|---|---|---|---|---|---|---|
| accuracy v1 (no centring) | 0.873 | 0.873 | 0.882 | 0.652 | 0.662 | 0.500 | 0.740 |
| accuracy v2 (production) | 0.873 | 0.873 | 0.873 | 0.740 | 0.686 | 0.574 | 0.770 |
| sent to human review, v2 | 21% | 18% | 16% | 51% | 39% | 71% | 36% |

Automatically routed messages are correct 91.8% of the time; language
identification is correct for 100.0% of test messages.

**Fairness** (out-of-fold over all 1,004 sentences, 5 seeds, 95% paired-bootstrap CI):

| metric | baseline | with centring (alpha = 2.0) |
|---|---|---|
| accuracy parity gap (max - min over languages) | 0.336 [0.308, 0.370] | 0.273 [0.245, 0.307] |
| equal-opportunity gap (recall, mean over departments) | 0.417 [0.395, 0.459] | 0.334 [0.311, 0.380] |
| routing-rate gap (max over departments) | 0.165 [0.150, 0.192] | 0.142 [0.119, 0.167] |
| all six translations routed identically | 0.361 [0.333, 0.389] | 0.404 [0.376, 0.433] |

Worst intersectional subgroup: **Uyghur, short
messages**, accuracy 0.516 [0.474,
0.554]. The gap follows the encoder's training languages: English, Russian
and Turkish were in its multilingual distillation data; Kazakh, Uzbek and Uyghur were not.

**Ethical considerations.** The router is markedly less accurate for Kazakh, Uzbek and Uyghur than for English, Russian and Turkish (out-of-fold accuracy 0.525–0.688 vs 0.852–0.861), so these communities wait longer (more messages go to human review) and are misrouted more often. Removing the language from the input does not
remove it: the language can be read from the embedding (proxy). Logs store no message text (only confidence,
department, detected language and 5 PCA scores), but embeddings can be partly inverted, so raw vectors are not
retained. Kazakhstan's AI law (in force since January 2026) requires telling people that AI is involved: the
API returns a disclaimer with every prediction.

**Caveats and monitoring.** Informal Latin spelling of Kazakh and Russian, new topics and changes in how
departments are organised are not covered by the training data. A weekly job computes PSI and KS on prediction
logs (`python -m voices.monitor`); in simulation it flagged new script/slang by
week 5 and a new topic by week 2, but **not** a
department merger, which only a labelled audit sample reveals. Rollback to v1 takes one setting
(`VOICES_MODEL_VERSION=v1`) and is described in the README.