# H-Net KDA + Gated MLA 比較実験計画

作成日: 2026-08-11

## 1. 目的

本実験の目的は、日本語を中心としたH-Netにおいて **Kimi Delta Attention（KDA）とGated MLAを組み合わせたmain network** を検証し、将来的な約200Mパラメータ規模のモデル構成を決めるための判断材料を得ることである。

最終的には、

* 約200M parameters
* 日本語中心
* 英語・コードを含む
* Agent的な利用を想定
* `hnet/training/dataset_template.py` の `SOURCES_JA8_EN1_CODE1_200` 相当のデータ量

で学習することを目標とする。

ただし、本計画では長時間の本学習を直接行わない。

小規模・短時間のプレ実験によって、

1. Gated MLA実装のcorrectnessを確認する
2. KDA + Gated MLAの基本的な混合パターンを比較する
3. main networkの違いがH-Netの動的chunkへ与える影響を調べる
4. 約200Mモデルで採用する構成候補を絞る

ことを目標とする。

細かなハイパーパラメータや実験本数は事前に固定しない。

各Roundでレポートを作成し、その結果から次の実験を決める。

---

# 2. 背景

## 2.1 これまでのH-Net実験

KDA導入前のH-Net実験では、約220M parametersのTransformer main networkを中心に、

* stage圧縮率
* stage learning rate
* ratio loss
* データ構成
* main network

などを比較した。

その結果、

* stage-0 target 3が日本語では扱いやすい
* `(3,3)` が本学習候補として扱いやすい
* UTF-8 soft constraintは有効だが、文字途中分割を完全には防げない
* 同じ「笑っている」でも文脈によって異なるchunk境界が生成される

ことなどが確認されている。

特に、

```text
[笑って] [いる]
[笑っ] [ている]
[笑っている]
```

のように同一文字列が文脈によって異なる単位となる現象は、固定tokenizerにはない動的chunkの重要な特徴と考える。

一方、人間にとって自然なchunkとBPBの良さが必ずしも一致しないことも確認されている。

したがって本実験でも、

> 人間から見た自然さだけでchunkを評価しない

ことを基本方針とする。

---

## 2.2 これまでのKDA実験

KDAについてはすでに、

* correctness
* trainer smoke
* Transformer T26
* K3T1
* K1T1

の比較まで実施している。

主要runは以下である。

```text
Correctness
/content/drive/MyDrive/hnet_agent_kda/runs/r0_tiny_k3t1_correctness_seed42_shape_stable

Trainer smoke
/content/drive/MyDrive/hnet_agent_kda/runs/r0_trainer_k3t1_seed42

Transformer
/content/drive/MyDrive/hnet_agent_kda/runs/r1_transformer_t26_d0_comp3-3_s42_220

K3T1
/content/drive/MyDrive/hnet_agent_kda/runs/r1_k3t1_d0_comp3-3_s42_sched220_shape_a4c

K1T1
/content/drive/MyDrive/hnet_agent_kda/runs/r1_k1t1_d0_comp3-3_s42_sched220_c3a
```

step 55時点では、

| 構成              | Val BPB | Transformer比 | L2/L0 |
| --------------- | ------: | -----------: | ----: |
| Transformer T26 |  2.4569 |     baseline |  9.88 |
| KDA K3T1        |  2.4929 |       +1.46% | 21.66 |
| KDA K1T1        |  2.4381 |       -0.77% | 13.05 |

となった。

この結果は短い学習による参考値だが、少なくとも

> KDAを多く入れれば良いとは限らない

ことを示唆している。

K1T1はK3T1よりも良いBPBを示し、stage-1の圧縮もK3T1ほど極端ではなかった。

そのため、今回のGated MLA実験ではKimi K3に近い比率だけではなく、KDA比率を下げた構成も重要な比較対象とする。

---

# 3. 今回の中心仮説

今回の実験では、以下の仮説を中心に検証する。

## 仮説A: KDA + Gated MLAはKDA + 通常Transformerより適した組み合わせである

これまでのK3T1/K1T1では、KDAの間に通常Transformerを配置している。

一方、Kimi系の設計ではKDAとMLA系attentionを組み合わせている。

Kimi LinearでもKDAとMLAをlayerwiseに混合したhybrid architectureが中心となっており、KDA単体ではなくglobal attentionとの組み合わせが重要な設計要素になっている。

そこで、

```text
K3T1 → K3G1
K1T1 → K1G1
```

と置き換えたときに、

* BPB
* chunking
* 学習安定性
* throughput
* memory

がどのように変化するかを見る。

---

## 仮説B: 約200MのH-NetではK3G1よりK1G1が適している可能性がある

Kimi K3のような大規模モデルで有効な混合比率が、そのまま約200Mモデルでも最適とは限らない。

既存プレ実験ではK1T1の方がK3T1より良い結果を示している。

したがって、

```text
K3G1
K1G1
```

を主要な2候補とする。

最初からK2G1、K4G1、K7G1など多数の比率を探索することはしない。

K3G1とK1G1で明確な傾向が見つかった場合のみ、その間または外側を追加探索する。

---

## 仮説C: main networkのarchitectureはchunk boundaryそのものを変える

既存実験ではTransformer、K3T1、K1T1でstage-1のchunkingが大きく異なった。

したがって、

> Gated MLAを導入した結果、BPBだけではなくstage-1が後続networkにとって扱いやすい情報単位へ変化する

可能性を検証する。

特に、

* 過度に巨大なchunk
* 不自然に細かいchunk
* UTF-8途中分割
* 語幹と活用語尾
* 助動詞
* 句
* コードやJSONなどの構造

を見る。

---

## 仮説D: 動的chunkの価値は「自然な分割」そのものではなく文脈依存性にある

以下のような固定形態素分割を再現すること自体を目標にはしない。

```text
笑 / って / いる
```

重要なのは、

```text
文脈A → [笑] [っている]
文脈B → [笑って] [いる]
文脈C → [笑っている]
```

のように、同一文字列でも必要な情報粒度を変えられることである。

そのため、日本語chunk評価では **同一表現を異なる文脈に置いたcontrastiveな検証文** を重視する。

---

# 4. 実験全体の進め方

実験を以下のRoundに分ける。

```text
Round 0
Gated MLA correctness
        ↓
Round 1
Gated MLA trainer smoke
        ↓
Round 2
KDA + Gated MLA 基本比較
        ↓
Round 3
chunk特性の比較
        ↓
Round 4
必要な追加比較のみ実施
        ↓
約200M本学習候補を決定
```

Round 4以降はRound 2/3の結果によって動的に変更する。

---

# 5. Round 0 — Gated MLA correctness

## 目的

まずGated MLAそのものがH-Net内で正しく動作することを確認する。

この段階ではモデル性能を評価しない。

極端に小さいモデルを使用する。

## 確認するもの

最低限、

* forward
* backward
* finite loss
* packed sequence
* right padding
* causal性
* checkpoint save
* checkpoint resume
* generation / recurrent decode
* H-Net 2-stageとの接続

を確認する。

既存KDA correctness testを可能な限り再利用し、

```text
KDA correctness
        ↓
Gated MLA correctness
        ↓
KDA + Gated MLA correctness
```

という形で検証する。

## 対象構成

最初は例えば、

```text
G1
K1G1
```

程度でよい。

K3G1を最初からテストする必要はない。

### Round 0終了条件

* backwardまでfinite
* packed sequenceが相互干渉しない
* paddingによって実データ部分が変化しない
* checkpoint resume可能
* tiny overfit可能
* H-Netのstageを通して学習可能

であること。

問題がある場合は性能比較へ進まない。

---

# 6. Round 1 — Trainer smoke test

Round 0を通過した構成を実際のtrainerへ接続する。

数optimizer stepだけ学習する。

主要候補は、

```text
K1G1
```

とする。

確認するものは、

* packed dataset読み込み
* training
* validation
* checkpoint
* resume
* validation chunk出力
* generation
* metrics保存

である。

ここまでを **Gated MLA導入の動作確認フェーズ** とする。

---

# 7. Round 2 — main network基本比較

ここから性能比較を開始する。

むやみにarchitectureの組み合わせを増やさず、まず以下を中心とする。

## 主要比較

```text
Transformer-only
K1T1
K3T1

K1G1
K3G1
```

既存runと条件を揃えられる場合、

```text
Transformer
K1T1
K3T1
```

は既存結果をbaselineとして再利用してよい。

コード変更などによって公平な比較ができなくなった場合のみ再実行する。

---

## 比較の意味

### Transformer-only

H-Netにおける通常attention baseline。

### K1T1

既存KDA実験で最も有望だったhybrid baseline。

### K3T1

KDA比率を高くした既存baseline。

### K1G1

今回特に重要な候補。

```text
KDA
Gated MLA
KDA
Gated MLA
...
```

のようにglobal attentionを比較的頻繁に配置する。

### K3G1

Kimi K3の構成思想に近い主要候補。

```text
KDA
KDA
KDA
Gated MLA
...
```

---

# 8. Gated MLA-onlyの扱い

必要であれば、

```text
Gated MLA only
```

も比較する。

ただし、最初から必須とはしない。

例えば、

```text
K1G1 > K1T1
```

となった場合、

> Gated MLA自体が良いのか、KDAとの組み合わせが良いのか

を判断するためにGated MLA-onlyを追加する。

逆にK1G1/K3G1が明確に悪い場合は、この実験を優先しない。

---

# 9. パラメータ数の扱い

architecture比較では、可能な限り総parameter数を近づける。

完全に一致させる必要はないが、

```text
200M vs 300M
```

のような比較にはしない。

各runについて必ず、

```text
total parameters
trainable parameters
main network parameters
```

を記録する。

必要であればhidden sizeやlayer数を微調整する。

ただし、

> parameter数を完全に一致させるためにarchitecture自体を大きく変える

ことは避ける。

---

# 10. 学習量

プレ実験では短時間の比較を優先する。

既存実験と同様に、

* 同じpacked dataset
* 同じinput bytes
* 同じvalidation
* 同じseed
* 同じoptimizer schedule

をできるだけ維持する。

最初から220 stepすべてを実行せず、

```text
短いcheckpoint
    ↓
明確に悪い構成を停止
    ↓
有望構成のみ延長
```

としてよい。

例えば既存runと同じようにstep 55程度を最初の比較点として利用できる。

重要なのはoptimizer stepそのものではなく、

```text
実際に処理したinput bytes
```

を揃えることである。

---

# 11. Dataset方針

基本datasetは既存KDA実験と同じものを使用する。

日本語 : 英語 : CODE

```text
8 : 1 : 1
```

を基本とする。

本学習では最終的に、

```python
SOURCES_JA8_EN1_CODE1_200
```

を使用する予定だが、プレ実験ではより小さなdatasetを使用する。

## dataset変更の原則

architecture比較中はdatasetを不用意に変更しない。

dataset変更とarchitecture変更を同時に行うと原因を切り分けられないためである。

一方、chunking評価用validation datasetについては追加してよい。

---

# 12. 日本語chunk評価datasetの追加

通常validationとは別に、chunk観察専用の小さなvalidation setを作成する。

学習には使用しない。

## 12.1 活用

例:

```text
彼は笑う。
昨日、彼は笑った。
彼女はいま笑っている。
彼は思わず笑ってしまった。
```

対象:

```text
笑う
笑った
笑っている
笑ってしまった
```

---

## 12.2 同一表現・異なる文脈

特に重要な評価である。

例えば「笑っている」を複数文脈で使用する。

```text
子供がこちらを見て笑っている。
彼は失敗をごまかすように笑っている。
写真の中で赤ちゃんが笑っている。
遠くから友人が笑っているのが見えた。
```

同一byte sequenceに対して境界がどのように変わるかを見る。

---

## 12.3 送り仮名

```text
書く
書いた
書いている
書かれる
書かせる
```

などを含める。

---

## 12.4 漢字複合語

```text
高性能計算機
機械学習モデル
自然言語処理
動的チャンク
```

などを見る。

---

## 12.5 Agent用途

将来の用途を考え、

```text
JSON
tool call
function name
file path
shell command
Python
TypeScript
Markdown
```

も少量含める。

例:

```json
{"tool":"search","query":"東京の天気"}
```

```python
result = search_documents(query)
```

```text
/content/drive/MyDrive/hnet_agent_kda/runs/
```

これらについてもchunkがどの単位を作るか観察する。

---

# 13. 記録するmetrics

従来metricsを維持する。

最低限、

```text
train CE / BPB
validation CE / BPB

L1/L0
L2/L1
L2/L0

sec / optimizer step
bytes / sec
peak GPU memory

total parameters
```

を保存する。

さらに以下を追加する。

---

## 13.1 chunk length distribution

平均値だけではなく、

```text
mean
median
p50
p90
p95
max
```

などを記録する。

K3T1のように一部の巨大chunkが平均値を押し上げている可能性を確認するためである。

---

## 13.2 UTF-8途中境界率

stageごとに、

```text
mid_utf8_boundary_rate
```

を記録する。

最終的には0を目指す。

---

## 13.3 同一文字列のboundary variation

「笑っている」などについて、

```text
context A
笑って | いる

context B
笑っ | ている

context C
笑っている
```

のような変化を記録する。

可能であれば簡単な集計metricも追加する。

ただし、この値を直接最大化することは目的としない。

変化が存在するか、その変化が意味のある場所で起きているかを観察する。

---

# 14. UTF-8 hard constraint

既存実験ではsoft constraintでも少数のUTF-8途中分割が残っている。

今回もまず既存条件との比較可能性を優先する。

その後、有望なarchitectureが決まった段階で、

```text
utf8-soft
vs
utf8-hard
```

を比較する。

hard constraintでは、

> UTF-8 continuation byteの途中をboundary候補にしない

ものとする。

これは単語境界をモデルへ教えるものではない。

あくまで、

```text
漢字1文字を構成するbyte列
```

を途中で破壊しないための構造的制約である。

そのため、動的chunkの自由度とは原則として両立すると考える。

---

# 15. Round 3 — chunk品質比較

Round 2で有望だった2〜3構成だけを対象とする。

例えば、

```text
Transformer
K1G1
K3G1
```

または、

```text
K1T1
K1G1
K3G1
```

などになる。

ここではBPBランキングだけを見るのではなく、

```text
architecture
       ↓
chunk boundary
       ↓
main networkへの入力粒度
       ↓
BPB
```

という関係を見る。

特に、

### A. 過結合

```text
[猫が机の下で眠っている。]
```

のように、ほぼ全文を1chunkにしていないか。

### B. 不自然な断片化

```text
[分割の結] [果は人] [が]
```

のような境界が大量に発生していないか。

### C. 活用

```text
[笑] [っている]
[笑って] [いる]
[笑っている]
```

などが存在するか。

### D. UTF-8

文字途中境界が存在しないか。

### E. CODE / Agent形式

```text
function_name
JSON key/value
file path
```

などが極端に壊されていないか。

を見る。

---

# 16. 「自然なchunk」の評価について

人間による自然さを直接objectiveにはしない。

例えば、

```text
[笑って] [いる]
```

が人間には自然でも、

```text
[笑っている]
```

の方がmain networkにとって有用な場合がある。

したがってchunk観察は、

```text
異常検出
仮説形成
architecture間の違いの説明
```

に使用する。

最終判断は、

```text
BPB
+
実効圧縮率
+
chunk distribution
+
UTF-8安全性
+
throughput
+
memory
```

と合わせて行う。

---

# 17. Round 4 — 結果依存の追加実験

このRoundは事前に固定しない。

Round 2/3の結果から必要なものだけを行う。

例えば以下である。

## ケースA

```text
K1G1 >> K3G1
```

なら、

KDA比率を下げる方向が有望。

必要なら、

```text
K1G2
```

などglobal attentionをさらに増やす比較を検討する。

---

## ケースB

```text
K3G1 >> K1G1
```

なら、

Kimi K3に近い高KDA比率が有望。

必要ならK3G1を長く学習する。

---

## ケースC

```text
K1G1 ≈ K1T1
```

なら、

Gated MLA導入による利点が小さい可能性がある。

Gated MLA-onlyなどを追加して原因を分離する。

---

## ケースD

```text
BPBは良いがchunkが極端
```

なら、

architecture探索を増やす前に、

```text
ratio loss
stage LR
compression target
```

の影響を調べる。

---

## ケースE

```text
短文では差がない
```

場合、

KDAの特徴が出やすい長文contextを限定的に追加する。

ただし、プレ実験段階では本格的なlong-context benchmarkを大量に実行しない。

---

# 18. Agent用途の評価

約200M本学習候補が1〜2個まで絞れた後に行う。

KDAの固定サイズstateを利用する構造は長いcontextで意味を持つため、短い2048-byte contextだけで最終判断しない。

Kimi LinearもKDAを含むhybrid architectureをlong-context用途まで評価している。

候補選定後、

```text
長い会話履歴
tool call履歴
JSON
コード
retrieval
```

を含む簡易評価を追加する。

ただし、この評価は **architectureを絞った後** に行う。

---

# 19. 実験を増やす基準

新しいrunは、

> そのrunによって何を判断できるか

を説明できる場合のみ追加する。

例えば、

```text
K2G1も試してみる
K4G1も試してみる
K5G1も試してみる
```

という探索は行わない。

代わりに、

```text
K1G1 > K3G1だった
↓
KDA比率によるものか確認したい
↓
中間点K2G1を追加
```

のようにする。

---

# 20. Google Colab / Codexでの実行方針

CodexからGoogle Colab MCPを利用して実験する。

Colabローカル領域は永続保存場所として扱わない。

すべての重要な成果物を、

```text
/content/drive/MyDrive/hnet_agent_kda/
```

へ保存する。

---

# 21. ディレクトリ

既存構成を維持する。

```text
hnet_agent_kda/
├── paper/
├── runs/
│   ├── <run_name>/
│   │   ├── checkpoints/
│   │   ├── metrics/
│   │   └── validation_chunks/
│   └── ...
├── reports/
└── ...
```

最低限、

```text
config
metrics
checkpoint
validation chunks
実行ログ
```

をDriveへ残す。

---

# 22. Run naming

構成が分かる名前にする。

例:

```text
r2_k1g1_d0_comp3-3_s42
r2_k3g1_d0_comp3-3_s42

r3_k1g1_utf8hard_d0_comp3-3_s42
```

run名だけで、

```text
Round
architecture
dataset
compression
seed
```

が分かるようにする。

---

# 23. dataset作成からtrainingまで

各実験では原則として、

```text
dataset template
        ↓
packed dataset作成
        ↓
training
        ↓
validation
        ↓
chunk export
        ↓
追加metrics
        ↓
report
```

の順で進める。

同じpacked datasetを利用できる実験では再生成しない。

architecture比較では可能な限り同一packed datasetを共有する。

---

# 24. 各Roundでレポートを作る

複数Roundをまとめて最後に評価するのではなく、

```text
実験
↓
比較
↓
レポート
↓
次の仮説
↓
次の実験
```

というサイクルにする。

例えば、

```text
reports/
  202608xx_gated_mla_correctness_report.md
  202608xx_kda_gated_mla_round2_report.md
  202608xx_kda_gated_mla_chunk_report.md
```

のように保存する。

---

# 25. 当面の優先順位

現時点では以下の順番で進める。

## Priority 1

Gated MLA correctness。

極小モデルで、

```text
G1
K1G1
```

を動作させる。

---

## Priority 2

trainer smoke。

```text
K1G1
```

を数step学習させる。

---

## Priority 3

主要architecture比較。

```text
K1G1
K3G1
```

を既存、

```text
Transformer
K1T1
K3T1
```

と比較する。

---

## Priority 4

日本語chunk比較。

活用・送り仮名・同一文字列異文脈を中心に、

```text
K1T1
K1G1
K3G1
```

など有望構成のみ比較する。

---

## Priority 5

UTF-8 hard constraint。

architecture候補を絞ってから比較する。

---

## Priority 6

必要なarchitectureだけ学習を延長する。

---

## Priority 7

最終候補に対してAgent用途を想定した長めのcontextを評価する。

---

# 26. 最初に実行する実験

まず以下だけを実行する。

```text
Round 0-A
Tiny Gated MLA correctness

Round 0-B
Tiny K1G1 correctness

Round 1
K1G1 trainer smoke
```

これらが正常に完了するまでは、本格的なarchitecture比較へ進まない。

その後、

```text
Round 2-A
K1G1

Round 2-B
K3G1
```

を実行する。

この2本と既存の、

```text
Transformer
K1T1
K3T1
```

を比較して最初のレポートを作成する。

---

# 27. 最終的に決めたいもの

このプレ実験で最終的に決めたいのは細かなparameter値ではない。

約200M本学習へ向けた、

```text
main network architecture
KDA : Gated MLAのおおまかな比率
compressionの基本方針
UTF-8 constraint方針
```

である。

具体的には例えば、

```text
main network:
    K1G1

compression:
    (3,3)

UTF-8:
    hard constraint

dataset:
    JA8 : EN1 : CODE1
```

程度まで方針を絞ることを目標とする。

learning rateや細かなloss weightなどは、そのarchitectureが決まってから改めて調整する。

---

# 28. 実験計画の基本原則

今回の実験全体では以下を原則とする。

1. **最初にcorrectnessを確認する**
2. **1回の実験を小さくする**
3. **同時に複数の要因を変更しない**
4. **Kimi K3の構成をそのまま正解と仮定しない**
5. **K1G1とK3G1を最初の主要候補とする**
6. **無目的なarchitecture grid searchを行わない**
7. **BPBだけで判断しない**
8. **目標圧縮率への一致そのものを成功条件にしない**
9. **実効chunk長を見る**
10. **chunkの人間的自然さだけをobjectiveにしない**
11. **同一表現の文脈依存chunkを重要な観察対象とする**
12. **UTF-8途中分割は別問題として明示的に扱う**
13. **architecture候補を絞ってから長時間学習する**
14. **各Roundごとにレポートを作る**
15. **レポートから次の実験を決める**

この方針により、

> 「多数の組み合わせを総当たりして一番BPBが良いものを探す」

のではなく、

> 「KDA・Gated MLA・動的chunkがそれぞれどのように作用しているかを短い比較実験から理解し、その知見を約200Mモデルの設計へ反映する」

ことを本プレ実験の目的とする。
