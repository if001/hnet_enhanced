# 200M H-Net main network選定・tokenizer比較 実験計画

作成日：2026年8月15日

更新日：2026年8月15日

本計画では、200Mの本事前学習に1 run当たり約2週間から3週間かかることを制約として扱う。

200M本学習は、選定済みH-Net 1構成とtokenizer baseline 1構成の原則2 runに限定する。

候補比較、複数seed、圧縮率調整、長文動作確認は小規模・中規模実験で完了させ、200Mでは設計を選び直さない。

## 1. 目的

本実験の最終目的は、約200M parameterの言語モデルにおいて、tokenizerで入力を離散token列へ変換する通常モデルよりも、byte列を動的にchunk化するH-Netのほうが、一般的な言語性能とagent性能の双方で高い性能を示す条件を明らかにすることである。

そのために、H-Net内部で用いるmain networkの違いを比較し、学習済みrouterが作る境界を有効に利用でき、データ量を増やした事前学習とSFTへ進める構成を選定する。

ここでのmain network選定は、それ自体が最終結論ではない。

最終的に確認すべきことは、選定したH-Netが、同等規模・同等データ・同等計算量のtokenizerモデルに対して、事前学習lossだけでなく、一般評価、tool use、複数stepのagent task、計算効率まで含めて優位になるかである。

## 2. 研究課題

本実験では、次の問いに順番に答える。

1. どのmain networkが、動的chunk境界を予測に最も有効に利用できるか。
2. 小規模から中規模へ拡大したとき、main networkの順位と学習傾向は安定するか。
3. H-Netの改善は、圧縮率や計算量の差ではなく、動的chunk化そのものに由来するか。
4. 事前学習時のBPB改善は、一般言語性能とagent性能の改善につながるか。
5. H-Netは、総parameter数を合わせた比較と計算量を合わせた比較の双方でtokenizerモデルを上回るか。

## 3. 現時点の候補と位置づけ

既存の220 step比較では、T26、M3T1、K1T1の最終BPB差は小さく、lossだけでは強い順位づけができなかった。

一方、学習済み境界をRandomまたはFixedへ交換する介入では、T26が最も一貫して悪化し、K1T1がそれに続いた。

M3T1は境界交換への感度が弱く、Morph境界で改善したため、現時点では動的chunkの利点を引き出す主候補とはしにくい。

K1G1は境界位置への感度が強い可能性を示したが、長い学習とseed再現が不足している。

以上を踏まえ、候補を次のように扱う。

| 構成 | 役割 | 次段階へ進める条件 |
|---|---|---|
| T26 | H-Netの第一基準構成 | 中規模までは必ず残し、本学習候補選定の基準にする |
| K1T1 | KDAの主対抗 | matched compressionでT26と同等以上の品質、またはagent・構造化入力で優位 |
| K1G1 | Gated MLAの挑戦候補 | 220 step相当を複数seedで再現し、強い境界感度が単なる脆弱性でないことを確認 |
| M3T1 | recurrent系の診断候補 | 長文、速度、memory、agent評価のいずれかで明確なPareto優位を示す場合のみ残す |
| K3T1 / K3G1 | 参考構成 | step数と境界条件を揃えた追加証拠が得られるまで本番候補から除外 |

## 4. 検証仮説

### H1：main networkによって学習される境界の有用性が異なる

T26またはKDA系は、Mamba主体構成よりも、学習済み境界をRandom、Fixed、Morphへ交換したときのBPB悪化が大きいと予想する。

ただし、介入感度が大きいだけでは優位と判定しない。

通常評価での品質、seed再現性、圧縮率、計算効率を同時に満たす必要がある。

### H2：適切なmain networkを用いたH-Netはtokenizerモデルを上回る

同じ学習文書を使い、総parameter数を約200Mに合わせたとき、最良H-Netはtokenizerモデルより低いheld-out BPBと高い一般評価scoreを示すと予想する。

### H3：H-Netの利点は構造化入力とagent taskで大きくなる

JSON、tool schema、code、複数言語が混在する入力では、固定語彙のtokenizerよりbyte-level dynamic chunkingの適応性が有利に働き、tool-call妥当率やtask成功率が改善すると予想する。

### H4：事前学習の優位だけではagent性能を保証しない

事前学習BPBが近い構成でも、SFT後の形式追従、tool選択、引数生成、複数step回復能力には差が生じる可能性がある。

したがって、main networkは事前学習とSFT後の両方で評価する。

## 5. 公平な比較条件

### 5.1 二つの公平性を分ける

比較は、次の二系列で行う。

| 比較系列 | 固定するもの | 確認すること |
|---|---|---|
| parameter-matched | embedding、router、encoder、main network、decoder、出力headを含む総parameter数を約200Mに揃える | 同じモデル容量でどちらが高性能か |
| compute-matched | 学習に使う総FLOPsとraw byte量を揃える | 同じ計算予算でどちらが高性能か |

tokenizerモデルは語彙embeddingと出力headが大きいため、総parameter数だけを合わせるとmain networkへ配分できるparameterが減る。

この差はtokenizer方式の実際のコストとしてparameter-matched比較に含める一方、compute-matched比較も併記し、単一の条件だけで結論を出さない。

compute-matched比較のために別の200Mモデルを追加学習しない。

H-Netとtokenizer baselineを同じ総parameter数、同じraw byte予算で学習し、累積FLOPsが一致する途中checkpoint同士も比較する。

### 5.2 tokenizer baseline

主baselineには、学習データだけから構築した100kから200k語彙のsubword tokenizerを用いる。

本比較では128k語彙を主条件とし、語彙規模への依存性を確認する必要がある場合のみ200k語彙を追加する。

入力文書、正規化、特殊token、chat template、学習・検証分割はH-Netと共通にする。

tokenizerをまたぐloss比較にはperplexityを使わず、raw byteで正規化したBPBを用いる。

\[
\mathrm{BPB}=\frac{\sum_i \mathrm{NLL}_i}{N_{\mathrm{bytes}}\ln 2}
\]

### 5.3 データ条件

tokenizerの学習を含め、すべての構成で同一のtraining splitだけを使用する。

文書単位でdeduplicationを行い、validation、一般評価、agent評価との重複を除く。

比較の主軸となる一般事前学習データは、日本語、英語、codeの比率を固定し、既存の8:1:1を初期基準とする。

agent用のtool traceや構造化対話は一般事前学習へ無制限に混ぜず、共通のcontinued pretrainingまたはSFT段階として分離する。

この分離により、main networkの差とagentデータ量の差を混同しないようにする。

### 5.4 学習条件

optimizer、WSD schedule、weight decay、gradient clipping、precision、checkpoint間隔を共通化する。

WSDの初期基準はwarmup 10%、stable 70%、decay 20%とし、全構成で同じ定義を使う。

context lengthは最終的に16kを対象とするが、いきなり全runを16kで行わず、短いcontextで候補を絞った後に16kへ移行する。

H-NetではUTF-8 codepoint途中に境界を置かない制約を維持する。

## 6. 実験フェーズ

### Phase 0：比較基盤の固定

目的は、以後の差がモデル構成以外から生じない状態を作ることである。

実施項目は次のとおりである。

- データsnapshot、deduplication規則、split、混合比を固定する。
- 128k tokenizerをtraining splitだけで学習する。
- 各モデルの総parameter数、main network parameter数、embedding・headのparameter数を記録する。
- raw bytes、tokenizer token数、L1/L2 chunk数、FLOPs、wall-clockの共通loggerを実装する。
- validationを日本語、英語、code、JSON・tool形式、長文へ分割する。
- seed、設定、commit、データsnapshot IDをmanifestへ保存する。

完了条件は、同じ文書列を各モデルへ供給でき、BPB、FLOPs/byte、memory、圧縮率を同一形式で集計できることである。

### Phase 1：main network再確認

T26、K1T1、K1G1、M3T1を、200M未満の小型モデル、最終データ量の1%から3%、context length 1kを初期条件として学習する。

この段階は構成の異常、学習安定性、stage-wise LR、圧縮target、ratio-lossの校正を目的とし、最終順位は決めない。

各構成についてL2/L0が近い条件を作り、単に圧縮量が違うためにloss差が生じる状態を避ける。

校正後の主要条件はseed 42、43、44の3 seedで短く再実行し、K1G1を含む全候補の分散を見積もる。

評価項目は、BPB、圧縮率分布、UTF-8違反数、gradient異常、境界介入、処理速度、peak memoryである。

Phase 1の除外条件は、学習不安定、圧縮率を揃えられない、UTF-8違反、または品質と効率の双方で他構成に支配されることである。

小型モデルの最良値は採用理由にしない。

小型モデルは、失敗する構成と不安定な設定を本番候補から外すために使う。

### Phase 2：中規模pretrainingによる候補選抜

Phase 1を通過した構成を、80Mから100M程度の中規模モデルと最終データ量の10%から20%を目安として、同じraw document列で学習する。

中規模データ量は、最終的なデータsnapshotが確定した時点でraw byte比率として固定する。

学習途中に少なくとも4点の共通checkpointを置き、BPB、圧縮率、FLOPs/byte、形式別評価のscaling curveを比較する。

ここではT26を必須とし、K1T1、K1G1、M3T1からPhase 1の上位1構成だけを追加する。

同じ規模のtokenizer baselineも加え、H-Net内部の選定とtokenizer比較が同じ方向を示すかを確認する。

最低2 seedを用い、単一seedの僅差で候補を決めない。

各構成の最終checkpointへ同じ小規模SFTを適用し、単一tool、JSON引数、2から5 stepのagent proxyを評価する。

このSFTでは個別のhyperparameter最適化を行わず、main networkの候補選定に必要な転移傾向だけを確認する。

各checkpointで、学習済み境界、Fixed、Random、Morph、1 byte shiftの共通probeを実行する。

さらに、あるmain networkで学習した境界を別のmain networkへ渡すcross-model boundary transferを行い、境界の一般的な良さとmain network固有の共適応を分離する。

Phase 2では次の優先順位で200Mへ進めるH-Netを1構成だけ選ぶ。

1. validation BPBとFLOPs/byteのPareto frontierに入ること。
2. 日本語、code、JSON・tool形式、長文のいずれかだけに重大な退行がないこと。
3. 学習済み境界の介入効果がseed間で再現すること。
4. 圧縮率と学習曲線が安定していること。
5. raw bytes/sec、peak memory、長文推論時memoryが実運用可能であること。

Phase 1で観測したseed分散を使い、実用上無視できる差の範囲をPhase 2の結果を見る前に定める。

候補間の差がその範囲内なら、構造が単純でthroughputが高く、既存実験で境界効果が安定していたT26を選ぶ。

K1T1またはK1G1を選ぶには、T26に対して一般性能、構造化入力、agent proxy、計算効率のいずれかで再現可能な利点を示し、他の主要指標で重大な退行がないことを要求する。

### Phase 3：200M preflight

Phase 2で選んだH-Net 1構成とtokenizer baselineについて、200Mの最終architecture、最終data loader、最終context length 16kを使った短時間runを行う。

preflightは最終step数の0.5%から1%、または事前に定めた短いwall-clock上限で停止する。

このrunは性能順位を決めるためではなく、OOM、throughput不足、checkpoint再開失敗、evaluation不整合、圧縮率の初期逸脱を検出するために使う。

本学習と同じ環境でcheckpointからのresumeを実際に試し、optimizer stateとdata positionが復元されることを確認する。

preflightで問題が見つかった場合はPhase 2以前へ戻り、本学習の途中でarchitectureや圧縮targetを変更しない。

### Phase 4：200M本事前学習

本学習へ進める構成は、選定済みH-Net 1構成とparameter-matched tokenizer baseline 1構成である。

本学習は各構成1 seedとし、合計2 runを原則とする。

学習データ量、raw byte数、context schedule、WSD schedule、評価間隔、終了条件を開始前に固定する。

byteモデルではtoken数だけを基準にせず、実raw byte数、FLOPs、更新回数を併記する。

両runに共通の評価checkpointを複数設け、同じ学習進行率と同じ累積FLOPsの二通りでscaling curveを比較する。

片方のrunだけを結果に応じて延長すると比較条件が変わるため、延長または早期終了は事前に定めた規則を両構成へ適用する。

### Phase 5：continued pretrainingとSFT

Phase 4の最終checkpointに対し、両モデルへ同一のagent・構造化データを用いたcontinued pretrainingを行う。

続いて、同じinstruction、同じ会話順、同じtool schema、同じ文字列を使ってSFTする。

H-Netには文字列をUTF-8 byte列として与え、tokenizer baselineには同じ文字列をtokenizeして与える。

比較の主条件はfull-parameter SFTとし、parameter-efficient tuningは補助実験とする。

SFTではraw byte数とexample数を合わせる主比較に加え、必要に応じて総FLOPsを合わせた比較を行う。

SFTは事前学習より低コストであるため、同じpretraining checkpointから最低3 seedに分岐し、SFT由来の分散を推定する。

### Phase 6：一般性能・agent性能評価

#### 一般性能

一般性能では、次のカテゴリを固定した評価suiteで測る。

- 日本語と英語の文章補完・言語理解。
- 常識、知識、読解、推論。
- code生成とcode理解。
- 長文検索、長文整合性、複数箇所参照。
- byte-level robustnessとして、未知語、混在言語、表記揺れ、絵文字、特殊記号。

選択式課題では選択肢log likelihood、生成課題ではexact match、F1、pass@1など、課題に適した指標を事前に固定する。

プロンプトはモデル別に最適化せず、意味的に同じtemplateを使う。

#### agent性能

200Mモデルでは難しい課題だけを置くと全モデルが0点に近づくため、難度を三段階に分ける。

| 段階 | 課題 | 主指標 |
|---|---|---|
| A | 単一toolの選択、JSON引数生成、形式追従 | tool選択accuracy、JSON妥当率、引数exact match |
| B | 2から5 stepのtool連鎖、観測結果を使った再計画 | task成功率、平均step数、不要call率 |
| C | code・terminal・検索を含む長いtask、失敗からの回復 | end-to-end成功率、回復率、時間、計算量 |

tool実行環境、timeout、利用可能tool、system prompt、sampling条件は共通にする。

最終scoreだけでなく、tool不選択、誤tool、引数誤り、形式破損、観測無視、無限loopのどこで失敗したかを分類する。

#### 効率

品質と同時に、次の効率指標を測る。

- training FLOPs/raw byte。
- raw bytes/secとwall-clock。
- peak training memory。
- prefill latencyと生成latency。
- 長文時のKV cacheまたはstate memory。
- 1 agent task当たりの生成byte数、推論時間、tool call数。

## 7. 最小実行matrix

計算量を抑えながら判断可能性を確保するため、次を最小構成とする。

Phase 1全体は200M本学習1 runの5%以下、Phase 2全体は30%から40%以下、Phase 3のpreflightは各モデルの本学習予定計算量の1%以下を上限の目安とする。

この上限を超える場合は学習stepを短縮し、candidate数やseed数を減らして判断の再現性を落とす方法は採らない。

| 段階 | 構成 | seed | 目的 |
|---|---:|---:|---|
| Phase 1 | T26、K1T1、K1G1、M3T1 | 校正各1、主要条件各3 | 設定校正、異常検出、分散推定 |
| Phase 2 | T26、T26以外のPhase 1上位H-Net、tokenizer | 各2 | 中規模でH-Netを1構成へ選抜 |
| Phase 3 | 選定H-Net、tokenizer | 各1 short run | 200M設定、16k context、resumeのpreflight |
| Phase 4 | 選定H-Net、tokenizer | 各1 | 200M本学習。合計2 run |
| Phase 5・6 | Phase 4の2 checkpoint | SFT各3 | 一般性能、agent性能、SFT分散の比較 |

Phase 2でT26と対抗候補が実用上同等なら、200Mへ進めるH-NetはT26とする。

M3T1は、長文効率またはagent proxyで明確な利点を示さない限りPhase 2へ進めない。

## 8. 200M本学習の開始条件

次の項目をすべて満たすまで、2週間から3週間の本学習を開始しない。

- H-Net候補が1構成に決まっている。
- model parameter内訳とtokenizer baselineとの差を確認済みである。
- stage-wise LR、L1/L2 target、ratio-loss、context scheduleが固定されている。
- 中規模2 seedで、候補の順位または実用上の同等性が再現している。
- 日本語、英語、code、JSON・tool形式、長文の評価scriptが凍結されている。
- SFTデータ、chat template、agent評価環境が準備済みである。
- 200M、context 16kでOOMせず、必要なthroughputが出ている。
- checkpoint保存とresumeを実機で確認済みである。
- 中断時の再開方針と、事前に定めた早期停止条件がある。
- 全期間のデータ供給量、disk容量、checkpoint保存先を確認済みである。

## 9. 採用判定

### main networkの採用条件

次の条件を総合してH-Netのmain networkを選ぶ。

- 小規模と中規模の2 seed以上でBPBと主要評価の傾向が再現する。
- matched compressionでも品質が落ちない。
- 学習済み境界がFixedまたはRandom境界より有用である。
- 一般性能とagent性能の少なくとも一方でT26を上回り、他方で重大な退行がない。
- FLOPs/byte、memory、latencyを含むPareto frontierに入る。

### H-Net成功条件

H-Netがtokenizer方式より有効と結論するための主条件は、次の三点である。

1. parameter-matched比較で、一般性能とagent性能の総合指標がtokenizer baselineを上回る。
2. compute-matched比較でも、少なくとも一方の性能群で優位を維持し、もう一方で重大な退行がない。
3. 中規模の複数seedと200Mの複数checkpointで方向が一致し、単一課題だけの差ではない。

BPBの僅かな改善、見た目に自然なchunk、または高い圧縮率だけでは成功と判定しない。

200M事前学習は各構成1 seedであるため、最終結果だけからarchitecture差の再現性を断定しない。

再現性は、中規模の複数seed、200Mの学習曲線、example単位のpaired評価、SFTの複数seedを合わせて判断する。

## 10. 追加ablation

次のablationは原則として小規模または中規模で行い、200M本学習を追加しない。

- learned boundaryとFixed boundaryを同じ圧縮率で比較する。
- router固定、main network固定、全parameter更新を比較する。
- learned boundaryを別main networkへ転送する。
- context lengthを1k、4k、16kで比較する。
- 日本語、英語、code、JSONで境界効果を分解する。
- 一般pretrainingのみ、agent continued pretraining後、SFT後の三時点を比較する。
- tokenizer語彙128kを主条件とし、必要な場合だけ200kへの感度を確認する。

これにより、改善がmain network、routerとの共適応、長文適性、agentデータのどこから生じたかを切り分ける。

## 11. 解析方法

小規模と中規模ではseedごとの値を残し、平均だけでなく範囲または信頼区間を示す。

200Mではpretraining seedを増やさず、共通checkpointによる学習曲線と同一exampleに対するpaired評価を重視する。

主要比較では、同じvalidation exampleに対するpaired bootstrapを用い、僅差を過大評価しない。

構成の順位を一つの恣意的な加重scoreだけで決めず、品質対FLOPs/byte、品質対memory、agent成功率対latencyのPareto frontierを示す。

agent評価は全体成功率に加えて難度別、tool別、失敗原因別に集計する。

## 12. 想定する結果の読み方

T26がBPB、境界介入、一般評価で安定して強い場合、単純なTransformer main networkが200Mでも動的chunkを最も活用しやすいと判断できる。

K1T1がBPBでは同等でもJSON、code、複数step agentで上回る場合、KDAの価値は平均lossではなく構造化・逐次処理能力にあると解釈できる。

K1G1が強い介入感度を示しても通常評価が伸びなければ、それは有用な境界利用ではなく境界摂動への脆弱性である可能性が高い。

M3T1が境界介入で弱くても、16k contextのmemoryやagent latencyで優位なら、品質単独ではなく効率を含む用途別候補として残せる。

H-Netがtokenizerより低いBPBを示してもagent性能が伸びない場合、chunk表現の利点がSFTまたはtool形式へ伝わっていないため、continued pretrainingデータ、chat template、decoder側の設計を次の検証対象とする。

## 13. 実験結果とディレクトリの対応表

| ディレクトリ | 保存する結果 |
|---|---|
| `configs/phase0/` | 共通データ、tokenizer、モデル規模、optimizer、scheduleの設定 |
| `data/manifests/` | corpus snapshot、split、deduplication、混合比、評価汚染検査 |
| `tokenizers/128k/` | tokenizer model、語彙、学習設定、coverage統計 |
| `runs/phase1_calibration/t26/` | T26の圧縮校正、安定性、短期学習結果 |
| `runs/phase1_calibration/k1t1/` | K1T1の圧縮校正、安定性、短期学習結果 |
| `runs/phase1_calibration/k1g1/` | K1G1の複数seed再現、境界感度、短期学習結果 |
| `runs/phase1_calibration/m3t1/` | M3T1の圧縮校正、長文効率、短期学習結果 |
| `runs/phase2_screening/<model>/<seed>/` | 中規模pretraining checkpoint、validation、効率指標 |
| `evals/phase2_boundary/<model>/<seed>/` | Learned、Fixed、Random、Morph、shift境界の共通probe |
| `evals/phase2_transfer/<source>_to_<target>/` | cross-model boundary transfer結果 |
| `runs/phase3_preflight/hnet_<model>/` | 200M H-Netの短時間動作、16k context、resume確認 |
| `runs/phase3_preflight/tokenizer/` | 200M tokenizer baselineの短時間動作、resume確認 |
| `runs/phase4_200m/hnet_<model>/` | 選定H-Net 1構成の200M本学習結果 |
| `runs/phase4_200m/tokenizer/` | parameter-matched tokenizer baselineの200M本学習結果 |
| `runs/phase5_cpt/<model>/` | agent・構造化データによるcontinued pretraining |
| `runs/phase5_sft/<model>/<sft_seed>/` | 共通SFTのcheckpointと学習log |
| `evals/general/<model>/` | 日本語、英語、推論、code、長文、robustness評価 |
| `evals/agent/<model>/` | 難度AからCのagent task、trajectory、失敗分類 |
| `evals/efficiency/<model>/` | FLOPs/byte、throughput、memory、latency |
| `reports/phase2_selection.md` | Phase 3へ進めるmain networkの選定根拠 |
| `reports/phase3_preflight.md` | 200M本学習開始条件の確認結果 |
| `reports/phase4_pretraining.md` | 200M事前学習とtokenizer比較 |
| `reports/phase6_final.md` | SFT後の一般性能・agent性能を含む最終結論 |

各run directory名には、モデル、parameter規模、データsnapshot、context length、seed、commitを含める。

例は `hnet_k1t1_200m_data-v3_ctx16k_s42_<commit>` とする。

## 14. 最初に実行する項目

最初の実行単位は、K1G1の未検証部分を埋めつつ、全候補をmatched compressionへ揃えるPhase 1とする。

同時にparameter accountantとFLOPs/byte loggerを確定し、200MモデルでH-Net側とtokenizer側のどこへparameterが配分されるかを表にする。

その後、Phase 1で対抗候補を1構成に絞る。

Phase 2ではT26、対抗H-Net、tokenizerを比較し、200Mへ進めるH-Netを1構成だけ決める。

200M本学習はpreflightと開始条件の確認が完了してから、選定H-Netとtokenizer baselineの2 runだけを実行する。
