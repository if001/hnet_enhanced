# Main network変更が動的chunkとlossに与える影響の実験計画

作成日: 2026-08-12

## 1. 目的

本実験の目的は、約200M規模の日本語中心H-Net型LLMにおいて、main networkの変更が動的chunk境界とlossに与える影響を切り分けることである。

比較対象はTransformer、Mamba、Kimi Delta Attention（KDA）、KDAとGated MLAの混合構成である。

目標圧縮率への到達そのものは成功条件としない。

重要なのは、各main networkがどのような分割を選び、その分割が後続networkの予測に有用かである。

人間に自然に見える分割は重要な観察軸だが、最終的な採用基準にはしない。

学習済み境界を固定幅、ランダム、形態素境界に置換したときのloss差により、分割の有用性を検証する。

小型モデルかつ学習データが限られるため、長文性能は参考値として扱う。

## 2. 検証仮説

### H1: main networkはrouterから独立した受動的な処理層ではない

main networkの系列処理特性に応じてrouterも共適応し、同じデータと圧縮設定でも異なる境界を学習すると予想する。

### H2: 実効圧縮率を揃えても境界の違いは残る

既存実験ではmain networkの変更と実効圧縮率の変化が同時に起きている。

L2/L0を揃えた条件でも境界位置、chunk長分布、lossが異なれば、その差はmain network固有の性質と解釈しやすい。

### H3: 学習済み境界は同じchunk数の代替境界よりlossを下げる

学習済み境界がmain networkにとって有用なら、固定幅境界やランダム境界に交換するとBPBが悪化するはずである。

### H4: 自然さと有用性は一致する場合と一致しない場合がある

形態素的に自然な分割が常に最小lossになるとは限らない。

自然さの人手評価と境界介入時のlossを別々に記録し、両者の関係を調べる。

### H5: 文脈依存の境界は再現性がある場合にのみ有用な挙動とみなせる

「笑っている」が文脈によって「笑｜っている」「笑って｜いる」「笑っている」と変化する現象を評価する。

ただし、checkpointやseedで無秩序に変わる境界は、文脈適応ではなく不安定性の可能性がある。

## 3. 比較対象

| 区分 | 構成 | 位置づけ |
|---|---|---|
| 主比較 | T26 | Transformer-only baseline |
| 主比較 | M3T1 | Mamba主体のbaseline |
| 主比較 | K1T1 | KDAとTransformerの研究候補 |
| 補助比較 | K1G1 | KDAとGated MLAの効果確認 |
| 既存weight診断 | K3T1 | KDA比率を高めた構成。過結合傾向の確認用 |
| 既存weight診断 | K3G1 | KDAとGated MLAの高比率構成。粒度の二極化確認用 |

追加学習の基本セットはT26、M3T1、K1T1とする。

K1G1は既存weight評価でK1T1と異なる有用な境界が確認できた場合に追加する。

K3T1とK3G1は、既存weightで明確な利点が確認されない限り長期候補には含めない。

## 4. 全実験で固定する条件

- packed datasetのファイル、サイズ、混合比、順序、hashを固定する。
- validation datasetとprobe文を固定する。
- 学習seed、初期化方法、optimizer、LR schedule、処理input bytesを固定する。
- context length、batch size、gradient accumulation、学習stepを固定する。
- stage構成、embedding幅、総parameter数を可能な範囲で揃える。
- stage-0はUTF-8 hardを使用し、文字途中の境界を0件にする。
- 比較用checkpointをstep 55、110、165、220で保存する。
- 実行速度は記録するが、採用判定の主要指標にはしない。
- lossはwall-clock時間ではなく、処理したinput bytesまたはstepに対して比較する。
- コードcommit、設定、dataset hash、checkpoint hashをmanifestに保存する。

総parameter数に差が残る場合は、parameter数を表に明記し、同一parameter比較とは表現しない。

## 5. Phase A: 学習済みweightによる共通probe評価

追加学習の前に、既存checkpointを同じ評価コードと同じ入力で再評価する。

ここでは、現在観測されている差を再現可能な形式に整える。

### 5.1 短文probe

次のカテゴリを各20文以上用意する。

1. 活用と送り仮名

   - 笑う、笑った、笑っている、笑わせる、笑わなかった
   - 書く、書いた、書いている、書かせる
   - 読む、読んだ、読ませられる

2. 同一表現の文脈差

   - 赤ちゃんが笑っている。
   - 彼女は冗談を聞いて笑っている。
   - 彼は失敗をごまかすように笑っている。
   - 「笑っている」という文字列を検索する。

3. 複合語と専門語

   - 高性能計算機資源を利用した。
   - 自然言語処理モデルを追加学習する。
   - 動的チャンク境界を可視化する。

4. 助詞、補助動詞、節境界

   - 猫が机の下で眠っている。
   - 雨が降っているので、今日は家で作業する。
   - 結果を確認したが、設定は変更しなかった。

5. 日本語とASCIIの混在

   - Pythonで学習スクリプトを書いた。
   - `validation_loss`をstep=110で確認する。
   - `/content/drive/MyDrive/hnet_agent_kda/runs/`を参照する。

6. agent形式

   - system、user、assistant、toolの短い履歴
   - JSON引数、ファイルパス、エラーメッセージを含む入力

### 5.2 対照文の作り方

一つの語だけを変更した最小対を用意する。

同一の部分文字列を異なる前後文脈に置き、境界が文脈に応じて変化するかを測る。

句読点の有無、引用内外、肯定と否定、現在と過去でも対を作る。

### 5.3 長文probe

同じ文書から256、512、1024、2048 bytesのprefixを切り出す。

素材は日本語の説明文、会話、技術文書、agent履歴、日本語とコードまたはJSONの混在文とする。

各長さで、先頭部分に存在する境界が後続文の追加によってどの程度変化するかを測る。

学習contextを超える長さを実行できる場合は、構造確認として8Kまたは32K bytesも出力する。

ただし、学習context外のlossはモデル選択の根拠にしない。

### 5.4 保存形式

各境界について、raw byte offset、Unicode文字offset、stage、境界確率、chunk長を保存する。

可視化用テキストだけでなく、機械比較できるJSONLまたはParquetを正本とする。

## 6. Phase B: 境界の反実仮想評価

このPhaseが、分割の見た目とmain networkへの有用性を分ける中心実験である。

同一weight、同一入力、同一chunk数を維持し、境界だけを交換してlossを再計算する。

### 6.1 境界条件

| 条件 | 内容 | 検証するもの |
|---|---|---|
| Learned | そのモデルが学習した境界 | 基準値 |
| Fixed | UTF-8安全な等間隔境界 | 動的境界の必要性 |
| Random | UTF-8安全で、同じchunk数またはchunk長分布を持つランダム境界 | 境界位置の情報量 |
| Morph | 形態素境界を優先し、同じchunk数へ調整した境界 | 人に自然な分割との比較 |
| Shifted | Learned境界を前後1 Unicode文字へ可能な範囲で移動 | 境界位置の局所感度 |

Randomは各入力につき5 seed以上で実行し、平均、標準偏差、95% bootstrap信頼区間を出す。

Fixed、Random、Morphはstageごとのchunk数をLearned条件と一致させる。

chunk数を揃えられない入力は除外せず、差分と調整方法を記録する。

### 6.2 判定

`ΔBPB = BPB(counterfactual) - BPB(learned)`を計算する。

ΔBPBが正で一貫していれば、学習済み境界がそのmain networkに有用だったと判断できる。

Morphの自然さが高くてもΔBPBが負なら、人間の自然さとモデルの効率が一致していない。

Randomとの差が小さい場合は、動的境界が有用な情報を十分に学習していない可能性がある。

### 6.3 任意の追加評価: 境界移植

実装可能なら、モデルAのweightへモデルBの境界を与える交差評価を行う。

行を評価対象weight、列を境界の生成元としたΔBPB行列を作る。

自分の境界で最もlossが低ければ、routerとmain networkの共適応を直接示せる。

ただし、境界注入が通常のforwardと同じ計算を保つことを単体試験で確認してから実施する。

## 7. Phase C: 実効圧縮率を揃える短期calibration

既存実験では構成によってL2/L0が異なるため、main network差と粒度差が混ざっている。

そこで、データセット規模を変えず、55 stepの短期学習で実効圧縮率を近づける。

目標圧縮率は評価対象ではなく、実効圧縮率を揃えるための制御ノブとして使う。

### 7.1 二つの比較track

| Track | 設定 | 目的 |
|---|---|---|
| Native | 全構成で共通の圧縮設定とratio-loss係数 | 通常設定で現れる構成全体の差を見る |
| Matched | 構成ごとに圧縮設定またはratio-loss係数を調整 | 実効圧縮率を揃えてmain network差を切り分ける |

Native trackは既存の`comp3-3`と共通ratio-loss係数を基本とする。

Matched trackでは、既存runが重なる範囲からL2/L0を10.5から11.0、L1/L0を3.6から3.8付近に置くことを第一候補とする。

この値は予備目標であり、全構成が安定して到達できない場合は、共通して到達可能な範囲へ変更する。

### 7.2 最小calibration grid

最初は圧縮targetを`(3,3)`に固定し、ratio-loss係数を`0.03 / 0.05 / 0.08`で比較する。

これで一致しない構成だけ、外側stageのtargetを`2.5 / 3.0 / 3.5`の範囲で追加調整する。

一度に複数のparameterを変更しない。

### 7.3 calibrationの選択条件

- UTF-8途中分割が0件である。
- NaN、loss spike、chunk collapseがない。
- L2/L0が共通値の±5%以内である。
- L1/L0が共通値の±0.15以内である。
- validation BPBだけを見て設定を選ばない。

構成ごとに異なるratio-loss係数を使った場合、その差を明記する。

## 8. Phase D: 220 stepのmatched-compression比較

Phase Cで選んだ設定を用い、T26、M3T1、K1T1を220 stepまで学習する。

K1G1はPhase AとBで独自の利点が確認された場合だけ追加する。

seed 42で全構成を実行し、上位2構成はseed 43で再現性を確認する。

計算資源に余裕がある場合は、3構成すべてを2 seedにする。

step 55、110、165、220でPhase AとBの共通probeを再実行する。

これにより、境界が学習初期の偶然から安定した構造へ変化するかを確認する。

## 9. Routerとmain networkの学習を分離する追加実験

Phase Bで差が見えた場合、次の短期追加学習を行う。

| 条件 | 更新対象 | 目的 |
|---|---|---|
| Full | routerとmain network | 通常の共適応 |
| Router freeze | main networkのみ | 既存境界へのbackbone適応 |
| Main freeze | routerのみ | 固定backboneに対する境界適応 |

同じcheckpointから分岐し、同じデータ順で20から55 stepだけ追加学習する。

Router freezeでlossが改善し、境界介入への耐性が増すなら、main networkが与えられた分割へ適応できることを示す。

Main freezeで境界とlossが改善するなら、router側の適応余地が大きい。

Fullだけが改善する場合は、両者の共適応が重要である。

## 10. 評価指標

### 10.1 Loss

- validation BPBまたはbyte-level cross entropy
- 日本語、英語、コード、agent形式ごとのBPB
- 文長bucket別BPB
- chunk長bucket別BPB
- chunk先頭、chunk内部、chunk末尾のloss
- 境界前後`-4`から`+8` bytesの局所loss profile
- Learned境界から各反実仮想境界へのΔBPB
- stepに対するloss curveとAUC

### 10.2 分割

- L1/L0、L2/L1、L2/L0
- chunk長の平均、中央値、p90、p95、p99、最大値
- byte長とUnicode文字数の両方によるchunk長
- 1文字chunk率
- 32 bytes超の長大chunk率
- 一文の50%以上を一chunkにする率
- UTF-8文字途中分割数と率
- 形態素内部、英数字identifier内部、数値内部の分割率
- 句読点、助詞、補助動詞、活用語尾の前後に置かれる境界率

### 10.3 文脈依存性と安定性

- 同一部分文字列の境界pattern数
- 文脈を変えたときの境界変化率
- prefixを延長したときの既存範囲の境界一致率
- checkpoint間の境界一致率
- seed間の境界一致率

境界一致率はraw byte offsetで計算し、UTF-8文字境界だけを候補集合とする。

### 10.4 人手評価

モデル名を隠したblind評価を行う。

各構成から同数の短文と長文区間を抽出し、次の4段階で記録する。

| 点 | 基準 |
|---:|---|
| 0 | UTF-8破壊、または明らかに読解不能 |
| 1 | 語幹、漢字語、英数字列の内部など、説明しにくい分割 |
| 2 | 活用、助詞、補助動詞の境界として妥当な分割 |
| 3 | 文脈上意味のある語、文節、句、節のまとまり |

この点数は自然さの記述に用いるが、単独では採用判定に使わない。

## 11. 推奨実行順序と規模

| 優先度 | Phase | 学習run数 | 内容 |
|---:|---|---:|---|
| 1 | A | 0 | 既存6構成の共通probeと長文分割 |
| 2 | B | 0 | 主4構成のLearned、Fixed、Random、Morph、Shifted評価 |
| 3 | C | 9 | T26、M3T1、K1T1 × ratio-loss 3条件、各55 step |
| 4 | D | 3 | matched設定で3構成をseed 42、220 step |
| 5 | D再現 | 2 | 上位2構成をseed 43、220 step |
| 6 | Freeze | 6 | 上位2構成 × Full、Router freeze、Main freeze |

最小構成ではPhase A、B、Cを先に実施し、その結果で長期runを絞る。

Phase AとBだけでも、既存weightの境界がmain networkに有用かを判断できる。

## 12. 採用判断

候補は次の順序で評価する。

1. UTF-8途中分割が0件である。
2. lossと学習が安定している。
3. matched-compression条件でvalidation BPBが良い。
4. Learned境界がRandomおよびFixed境界より一貫して低いBPBを示す。
5. 形態素、活用、句に関する境界が人手で説明可能である。
6. 文脈依存の境界がcheckpointまたはseedを越えて再現する。
7. 過分割と過結合の両方が許容範囲にある。
8. 長文とagent形式で構造的な破綻がない。

速度と目標圧縮率への近さは補助情報として併記する。

最終的には、自然な分割が多いモデルではなく、学習済み境界が反実仮想境界よりlossを下げ、その効果が再現するモデルを優先する。

## 13. 想定される解釈

### T26

句や節をまとめる傾向が再現し、Learned境界がMorphに近く、かつRandomより低lossなら、Transformerは比較的大きな意味単位を有効に利用していると解釈できる。

一文全体をまとめる率が高い場合は、自然さではなく過結合として別に扱う。

### M3T1

実効圧縮率を揃えても語や漢字列の内部分割が多い場合は、Mambaの逐次状態更新に適した粒度へrouterが適応している可能性がある。

ただし、Learned境界がRandomよりlossを下げない場合、その不規則さを有用な適応とは判断しない。

### K1T1

活用語尾で文脈依存の境界が再現し、境界介入によってlossが悪化するなら、KDAが動的chunkの利点を最も活用している可能性がある。

### K1G1

短い断片と長い述語の混在が、特定入力でloss改善につながるかを確認する。

混在がRandom境界との差を生まない場合は、Gated MLA追加による境界の複雑化と解釈する。

## 14. 出力ファイル

各評価またはrunで次を保存する。

- `config.yaml`
- `manifest.json`
- `validation_metrics.csv`
- `chunk_metrics.csv`
- `boundary_records.jsonl`
- `boundary_loss_profile.csv`
- `counterfactual_boundary_eval.csv`
- `validation_chunks/`
- `probe_predictions/`
- `training_curve.csv`

最終レポートには、構成別の代表分割、loss、実効圧縮率、反実仮想ΔBPB、境界安定性、人手評価を一つの表にまとめる。

## 15. run命名案

短期calibrationは次の形式とする。

`r5_cal_<main>_comp3-3_rw<ratio>_utf8hard_s42_step55_<commit>`

例:

- `r5_cal_t26_comp3-3_rw0p05_utf8hard_s42_step55_<commit>`
- `r5_cal_m3t1_comp3-3_rw0p05_utf8hard_s42_step55_<commit>`
- `r5_cal_k1t1_comp3-3_rw0p05_utf8hard_s42_step55_<commit>`

matched-compressionの長期runは次の形式とする。

`r5_match_<main>_l20<target>_utf8hard_s<seed>_step220_<commit>`

境界介入評価は学習runと分離する。

`eval/r5_boundary_cf_<checkpoint>_<boundary_mode>_<evalset>`

この命名により、main network、圧縮制御、UTF-8条件、seed、step、commitをディレクトリ名だけで追跡できる。
