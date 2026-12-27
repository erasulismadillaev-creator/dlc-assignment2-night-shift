## 1. Abstract

We built two detectors for a security operations centre: a character-level CNN that flags phishing URLs (PhiUSIIL, {{n(t1['rows'])}} URLs) and an LSTM that flags anomalous HDFS blocks (Loghub, 150,000 blocks). All settings were chosen on validation data and the test split was evaluated once, after all choices were fixed. The CNN reaches a test PR-AUC of {{f4(cnn['PR-AUC'])}}, but this number is misleading. Every legitimate URL in the dataset has the form `https://www.<host>` with nothing after it, and a one-line rule that checks this form already finds {{pc(t1['rule_recall'])}} of phishing with no false alarms. When we add only a slash to legitimate URLs, the CNN flags all of them. The LSTM reaches {{f4(ls['PR-AUC'])}} on all test blocks and {{f4(lsu['PR-AUC'])}} on blocks whose event sequence never occurs in training. We recommend deploying the log detector and not letting the URL detector block email yet.

## 2. Introduction

**Case 1, the phishing wave:** staff receive links to fake login pages, and the CISO wants our own URL detector, an explanation of what it learns, and an attempt to fool it. **Case 2, the silent cluster:** some HDFS storage blocks fail silently, and the infrastructure team wants a model that reads the event sequence of each block.

**Objectives.** We measure (1) how well each deep model works on data that shares no domain or block with training, (2) whether it beats a simple baseline, (3) which shortcut it relies on, and (4) what to expect on new data.

**Libraries and frameworks.** Python 3.15, PyTorch 2.15 (CNN, LSTM), scikit-learn 1.10 (TF-IDF, logistic regression, splits, metrics), pandas 3.1, NumPy 2.5, matplotlib 3.11, Jupyter. Everything ran on an Apple M1 laptop (8 GB RAM, CPU only) with seed 42. In all code 1 = phishing / anomaly and 0 = legitimate / normal. Labels such as (T1.2) refer to the screenshots in Appendix A.

## 3. URL detection (Tasks 1 and 2)

**Data and shortcut.** The dataset has {{n(t1['rows'])}} URLs from {{n(t1['domains'])}} domains; {{pc(t1['phishing']/t1['rows'])}} are phishing (T1.1). Figure 1 shows the class comparison (T1.2). All legitimate URLs start with `https://www.` and none has a path, a query or even a final slash. Only 2.4 % of phishing URLs start with `https://www.`, and 59.9 % have something after the host. This **format is the shortcut**: the rule "not exactly `https://www.<host>`" has a recall of {{pc(t1['rule_recall'])}} and a false-positive rate of 0 %.

![](../figures/t1_classes.png)
<p class="cap">Figure 1. URL length and format by class. Legitimate URLs all share one format.</p>

**Split.** `GroupShuffleSplit` with groups = Domain gives 165,452 / 35,380 / 34,963 URLs for train / validation / test, with 0 shared domains (T1.3). *Why by domain and not by URL?* URLs from one domain share most of their characters. If they were in both train and test, the model could recognise the domain instead of phishing, and the score would be too high. Our split has two weak points. `Domain` is the full host name, so 207 test hosts differ from a training host only by `www.`. Also, 52.6 % of test phishing URLs share their last two host labels with a training URL, for example the hosting platform `firebaseapp.com`.

**Baseline and format check.** The baseline is TF-IDF on character 3- to 5-grams, fitted on train only, with balanced logistic regression. C = 10 is best on validation (PR-AUC {{f4(t1['val_ap_raw'])}}, T1.4). After we removed the scheme, `www.`, the final slash and capital letters, validation PR-AUC fell to {{f4(t1['val_ap_norm'])}} (T1.5). *What does this tell us?* Much of the near-perfect score comes from how the two classes were collected and written down, not from phishing content. Paths stay in the normalised URLs, so even {{f4(t1['val_ap_norm'])}} is too optimistic.

**CNN.** The vocabulary has 71 training characters plus padding and unknown. L = {{t2['L']}} is the 95th percentile of training lengths; it cuts no legitimate URL. The model is Embedding(73, 32), Conv1d (kernel 5, 128 filters), ReLU, global max pooling, dropout 0.3 and one linear output, with **{{n(t2['params'])}} trainable parameters** (T2.1, T2.2). Training used weighted BCE (`pos_weight` = 1.33), Adam with learning rate 10⁻³ and batch size 256. It stopped after epoch {{t2['epochs_run']}} and restored epoch {{t2['best_epoch']}} (T2.3, Figure 2).

*What does a kernel of size 5 see?* Five neighbouring characters, such as `login`, `://ww` or `.com/`. Each filter learns one such pattern. Global max pooling keeps only the strongest response of each filter, so it does not matter where in the URL the pattern occurs, and the output has the same size for every URL.

<div class="two"><img src="../figures/t2_curves.png"><img src="../figures/t4_curves.png"></div>
<p class="cap">Figure 2. Learning curves of the CNN (top) and the LSTM (bottom). Dotted line: restored epoch.</p>

| URL test split ({{n(t2['n_test'])}} URLs) | PR-AUC | F1 | Precision | Recall | FPR | False alarms | Missed |
|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | {{row(tf)}} |
| Character CNN | {{row(cnn)}} |

<p class="cap">Table 1. One evaluation on test; thresholds with maximum F1 on validation (CNN {{f3(t2['threshold'])}}) (T2.5, T2.6).</p>

The confusion matrix of the CNN has {{n(20138-6)}} true negatives, 6 false positives, 47 false negatives and {{n(14825-47)}} true positives. All 47 missed phishing URLs have the legitimate format; the CNN finds only 44 % of the 84 test phishing URLs with that format. *Is the CNN worth it?* Not on this dataset. The two models are tied, the baseline trains in seconds, and the one-line rule alone reaches F1 = 0.997 on test. A CNN could pay off only on data without the format shortcut.

## 4. Red team (Task 3)

We wrote ten URLs with invented domains before scoring them and did not change them afterwards. None was ever opened. In Table 2 `https` is written `hxxps` so that no link is clickable.

{{redteam()}}

<p class="cap">Table 2. Red-team URLs at the validation threshold {{f3(t2['threshold'])}} (T3.1). 4 of 5 evasions and 5 of 5 false alarms worked.</p>

To check that this is not luck, we applied the same edits to the whole validation split (T3.2). Adding a slash, adding `/about/contact` or writing `http://` makes the CNN flag **100 %** of the {{n(20286)}} legitimate URLs, and removing `www.` flags 99.98 %. Rewriting phishing URLs as `https://www.<host>` cuts recall from 99.6 % to {{pc(probe.loc[('phishing','rewritten as https://www.<host>'),'CNN alerts'])}}.

**Weakness and fix.** The CNN relies on the format `https://www.<host>` and not on the words in the URL: `paypal-verify` in the right format passes, while a museum page with `http://` is flagged. The fix is better training data: legitimate links with paths, subdomains and both schemes. Normalising the URL removes only part of the shortcut. *Could a real attacker control these features?* Yes, completely. The attacker chooses the domain, gets a free certificate for `https://`, adds a `www.` host name and puts the page at the root.

## 5. Log detection (Task 4)

**Data and split.** From 575,061 blocks we took a stratified sample of 150,000: 145,608 normal and {{n(t4['anomalies'])}} anomalies (2.93 %). The sequence length has a median of {{int(t4['median'])}}, a 95th percentile of {{int(t4['p95'])}} and a maximum of {{t4['max']}}. There are {{t4['events']}} event types but only {{n(t4['distinct_seqs'])}} distinct sequences (T4.1). The split by block is 105,000 / 22,500 / 22,500. In test, {{n(t4['test_seen'])}} blocks have a sequence that also occurs in train (**seen**) and {{t4['test_unseen']}} do not (**unseen**); the unseen blocks contain {{t4['unseen_anomalies']}} of the {{t4['test_anomalies']}} test anomalies (T4.2).

*Why keep repeated sequences, and why report unseen ones separately?* In Assignment 1, duplicates were copies that inflated the score. Here, each repeated sequence is a different block that behaved in the same way, and the frequency of normal behaviour is real information: the ten most frequent sequences cover 54.8 % of the training blocks. But a model can simply remember a seen sequence. Only the unseen blocks show whether it generalises.

**Models.** The baseline counts each of the 29 events per block and uses balanced logistic regression (C = 10 from {0.1, 1, 10}, T4.3). The LSTM has Embedding(31, 16), one layer with 64 hidden units over packed sequences, and a linear output on the last hidden state: **{{n(t4['params'])}} parameters** (T4.4). We set L = {{t4['L']}} instead of the 95th percentile, because 14.6 % of anomalies are longer than 28 events and only 0.16 % are longer than 50. Training is the same as for the CNN (`pos_weight` = 33.2); epoch {{t4['best_epoch']}} of {{t4['epochs_run']}} was restored (T4.5, T4.6).

| HDFS test split | Blocks | PR-AUC | F1 | Precision | Recall | FPR | False alarms | Missed |
|---|---|---|---|---|---|---|---|---|
| Event counts + LR | all 22,500 | {{row(co)}} |
| LSTM | all 22,500 | {{row(ls)}} |
| Event counts + LR | unseen {{t4['test_unseen']}} | {{row(cou)}} |
| LSTM | unseen {{t4['test_unseen']}} | {{row(lsu)}} |

<p class="cap">Table 3. One evaluation on test; thresholds with maximum F1 on validation (T4.7, T4.8). Random scores would give a PR-AUC of 0.029 (all) and 0.195 (unseen).</p>

The LSTM ranks blocks better, above all on unseen sequences, and raises fewer false alarms (4 against 18). The count baseline misses fewer anomalies (5 against 14). A check on validation data after the test evaluation showed that a larger C would bring the baseline close to the LSTM (0.990 against 0.993), so part of the gap comes from our small grid for C.

**Order test.** We shuffled the events inside every test sequence. The counts stay the same, but the PR-AUC of the LSTM falls from {{f4(order.loc['original order','PR-AUC'])}} to {{f4(order.loc['shuffled','PR-AUC'])}} and its false-positive rate rises to {{pc(order.loc['shuffled','FPR'])}} (T4.9). *Does the RNN use the order?* Yes, strongly: it has learned what a normal block looks like step by step, and shuffled normal blocks look abnormal. This does not mean that order is necessary to find most anomalies, because the baseline ignores order and still reaches {{f4(co['PR-AUC'])}}.

**Three examples** (T4.10 to T4.12), chosen by a fixed rule:

- **Detected, most frequent** (`blk_-1906484319097298067`, score 0.9997): only `E5 E22`. The block is allocated and one node starts to receive it, then the log stops. A normal block continues with three "Received block" (E9) and three "blockMap updated" (E26) events. The write never finished.
- **Detected, unseen sequence** (`blk_-6923828844778678459`, 0.9995): the write finishes, but "Receiving empty packet" (E13) appears three times. In train, E13 occurs only in anomalous blocks.
- **Missed** (`blk_-8692505341300910301`, 0.0013): the block has the complete normal life cycle from allocation to deletion. The only clue is one "Redundant addStoredBlock" (E27) near the start, an event that never occurs in normal training blocks. The LSTM ignored it in this new sequence; the count baseline catches the block.

## 6. Forecast, case files and CISO brief (Task 5)

**Tool.** `predict.py` reads a CSV with a column `url` or `events` and adds `score` and `alert`. On the red-team file it raises 6 alerts for 10 URLs, and on 20 random test blocks 0 alerts; all 20 are normal (T5.1, T5.2). Its scores equal the evaluated ones on both full test splits. We had no case files when we wrote this report; the tool is ready for them.

| Forecast for new data | PR-AUC | Alerts per 10,000 | of them false | Based on |
|---|---|---|---|---|
| URLs from unseen domains, same source | {{f4(fu['PR-AUC'])}} ({{f4(fu['PR-AUC low'])}} to {{f4(fu['PR-AUC high'])}}) | {{n(round(fu['alerts per 10,000'],-1))}} at 42 % phishing; about 100 at 1 % | 2 to 3 | test recall {{pc(fu['recall'])}}, FPR 0.03 % |
| New HDFS blocks, same cluster | {{f4(fl['PR-AUC'])}} ({{f4(fl['PR-AUC low'])}} to {{f4(fl['PR-AUC high'])}}) | {{n(round(fl['alerts per 10,000'],-1))}} ({{n(fl['alerts low'])}} to {{n(fl['alerts high'])}}) | about 2 | test recall {{pc(fl['recall'])}}, FPR 0.02 % |

<p class="cap">Table 4. Forecast with 95 % intervals from resampling the test split (T5.3).</p>

Recall is the same for phishing URLs whose last two host labels are new (99.7 %, T5.4), so the URL forecast should hold for new domains **written in the same format**. It will not hold for real links: legitimate links have paths, and almost all of them would be flagged. If all new log blocks had unseen sequences, we would expect a PR-AUC near {{f2(lsu['PR-AUC'])}} (at 19.5 % anomalies).

<div class="brief"><b>CISO brief ({{len(brief.split())}} words, T5.5).</b> {{brief}}</div>

## 7. Discussion, limitations and conclusion

*Why could the detectors do worse on real traffic, even with a correct split?* The split only guarantees that test items are new. They still come from the same source, the same time and the same collection method. Real legitimate links look different from the dataset, attackers adapt, and a new Hadoop version or another cluster writes other events and orders.

**Limitations.** (1) The URL result measures the format of PhiUSIIL more than phishing. (2) We trained with one seed, so small differences such as 47 against 51 missed URLs are not meaningful. (3) The grid for the count baseline was small. (4) L = 75 cuts 11.4 % of phishing URLs. (5) HDFS is one cluster from one period, and its labels come from the dataset authors.

**Conclusion.** Both models score above 0.998 PR-AUC, but only one score can be trusted. The LSTM learned the normal life cycle of a block and keeps most of its quality on unseen sequences. The CNN learned how the dataset writes addresses. The red team and the format check found this; the test score alone did not.

## 8. Reference List

1. A. Prasad, S. Chandra. PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. *Computers & Security* 136, 103545, 2024. Dataset: UCI ML Repository, id 967.
2. J. Zhu, S. He, P. He, J. Liu, M. R. Lyu. Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. *ISSRE* 2023. Dataset: zenodo.org/records/8196385.
3. W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. Detecting Large-Scale System Problems by Mining Console Logs. *SOSP* 2009.
4. M. Du, F. Li, G. Zheng, V. Srikumar. DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning. *CCS* 2017.
5. X. Zhang, J. Zhao, Y. LeCun. Character-level Convolutional Networks for Text Classification. *NeurIPS* 2015.
6. S. Hochreiter, J. Schmidhuber. Long Short-Term Memory. *Neural Computation* 9(8), 1997.
7. D. Arp et al. Dos and Don'ts of Machine Learning in Computer Security. *USENIX Security* 2022.
8. A. Paszke et al. PyTorch. *NeurIPS* 2019; F. Pedregosa et al. Scikit-learn. *JMLR* 12, 2011.
