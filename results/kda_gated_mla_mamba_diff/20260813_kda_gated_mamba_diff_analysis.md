# Main network変更が動的chunk境界へ与える影響

作成日：2026-08-13  
対象：`hnet_agent_kda_diff`  
参照概要：`reports/20260812_kda_gated_mamba_diff_report.md`

## 結論

約200M規模の日本語中心H-Net型LLMでは、Transformer、Mamba、KDAを切り替えても、220 step時点のvalidation BPBはほぼ同じ水準まで低下した。

一方、学習済みchunk境界を固定幅境界やランダム境界へ置き換えたときの損失増加には明確な差があった。

T26は代替境界への交換で最も大きく悪化し、K1T1が続いた。

M3T1は交換による悪化が小さく、形態素境界へ置き換えると一貫して改善した。

したがって、最終BPBが近いことは、各main networkが同じ境界を学んだことも、同じ程度に境界を活用したことも意味しない。

現時点の主比較では、動的chunk境界を学習する価値が最も明確なT26を第一候補、最終BPBが最良水準でKDAの検証を継続できるK1T1を第二候補とする。

K1G1は55 step時点で人間に自然に見えるchunk例を生成したが、220 step学習と境界介入による優位性の確認を行っていない。

Gated MLAの採用根拠は、この実験だけでは得られていない。

## 実験の目的

この実験は、main networkの系列処理特性がrouterと共適応し、動的chunk境界とlossに異なる影響を与えるかを調べた。

比較対象は次の四構成である。

| 構成 | main network | 役割 |
|---|---|---|
| T26 | Transformer-only | 主baseline |
| M3T1 | Mamba主体 | recurrent系baseline |
| K1T1 | KDAとTransformer | KDAの主比較 |
| K1G1 | KDAとGated MLA | Gated MLAの補助比較 |

目標圧縮率への到達自体は成功条件ではない。

評価対象は、同じデータと近い実効圧縮率のもとで各構成が選ぶ境界、その境界を変更したときのBPB差、学習中の境界の安定性である。

人間に自然に見える分割とmain networkに有用な分割は別の評価軸として扱った。

## 実施内容

### 55 stepのcalibration

最初に、圧縮targetを基本的に`comp3-3`へ固定し、ratio-loss係数を`0.03`、`0.05`、`0.08`で変えた。

この結果を受けて、T26、M3T1、K1T1、K1G1ごとに圧縮targetを追加調整した。

calibrationは、最良BPBを選ぶためではなく、main network比較で実効圧縮率の差を小さくするために用いた。

### 220 stepの本学習

T26、M3T1、K1T1をseed 42で220 stepまで学習した。

T26とK1T1はseed 43でも再学習し、最終BPB、圧縮率、境界介入効果の再現性を確認した。

step 55、110、165、220にcheckpointを保存し、学習に伴うBPBと境界介入感度の変化を追跡した。

K1G1はcalibrationまでに留め、220 stepの主比較には進めなかった。

### 境界の反実仮想評価

学習済み境界を次の境界へ交換し、同じ評価データに対するBPB差を測った。

- **Random**：同じchunk数を保ちながら境界位置をランダム化する。
- **Fixed**：固定幅の境界へ置き換える。
- **Morph**：形態素境界へ置き換える。
- **Shifted**：学習済み境界を左右へ1文字ずらす。

本レポートの`ΔBPB`は「代替境界のBPBから学習済み境界のBPBを引いた値」である。

正の値は学習済み境界が有利、負の値は代替境界が有利であることを示す。

### Routerとmain networkのfreeze実験

T26とK1T1のseed 42、step 165 checkpointから55 step分岐し、全parameter更新、router固定、main network固定を比較した。

optimizerは各分岐で再初期化したため、元の連続学習step 220とは直接比較せず、freeze分岐間だけを比較した。

## 220 step時点の比較結果

### 最終BPB

| 構成 | seed | BPB | L1/L0 | L2/L0 |
|---|---:|---:|---:|---:|
| T26 | 42 | 1.6816 | 3.957 | 9.521 |
| M3T1 | 42 | 1.6827 | 3.889 | 10.066 |
| K1T1 | 42 | **1.6770** | 3.953 | 11.312 |
| T26 | 43 | **1.6764** | 3.750 | 9.477 |
| K1T1 | 43 | 1.6767 | 3.820 | 11.810 |

seed 42ではK1T1が最良だったが、T26との差は0.0046 BPB、M3T1との差は0.0057 BPBに留まった。

seed 43ではT26とK1T1の差が0.0003 BPBまで縮まり、絶対的な言語モデリングlossから三構成を強く順位付けする根拠は得られなかった。

ただし、L2/L0はT26が約9.5、K1T1が約11.3から11.8であり、最終checkpointでも完全なmatched-compressionにはなっていない。

このため、最終BPB差をmain networkだけの因果効果として解釈することはできない。

### 学習済み境界の有用性

| 構成 | seed | Random ΔBPB | Fixed ΔBPB | Morph ΔBPB |
|---|---:|---:|---:|---:|
| T26 | 42 | +0.00837 | +0.00549 | -0.00009 |
| M3T1 | 42 | +0.00636 | +0.00279 | **-0.00977** |
| K1T1 | 42 | +0.00712 | +0.00311 | -0.00147 |
| T26 | 43 | **+0.01122** | **+0.00714** | -0.00152 |
| K1T1 | 43 | +0.00317 | +0.00352 | -0.00170 |

T26ではRandomとFixedの双方が2 seedで悪化した。

この結果は、T26のrouterが単にchunk数を決めたのではなく、Transformerに有用な位置を選んだことを支持する。

K1T1でも効果の符号は2 seedで再現したが、seed 43のRandom ΔBPBはT26の約28%に留まった。

K1T1の学習済み境界は有用だが、境界位置への依存はT26ほど強くない。

M3T1ではRandomとFixedの悪化が小さく、Morph境界へ交換すると0.00977 BPB改善した。

少なくとも今回の学習量では、M3T1のrouterが見つけた境界はMamba主体backboneに固有の最適境界へ到達していないか、M3T1自体が境界位置へ強く依存せずに系列を処理した可能性がある。

この二つは現在の評価だけでは切り分けられない。

### 学習中の変化

seed 42では、T26のRandom ΔBPBはstep 55の+0.04882からstep 220の+0.00837へ、K1T1は+0.03304から+0.00712へ低下した。

学習済み境界の絶対的な有用性が消えたわけではないが、学習初期ほど特定の境界に敏感ではなくなった。

backboneが複数の分割へ適応したこと、または学習後半に境界粒度が変化したことが候補となる。

K1T1のL2/L0はseed 42のstep 55で13.073、seed 43で16.516と大きく異なったが、step 220では11.312と11.810へ近づいた。

最終BPBは再現した一方、境界粒度の初期軌道はseed依存だった。

## 実際のchunkから見える差

以下はseed 42、step 220の`validation_chunks`に保存されたstage1の例である。

| 入力 | T26 | M3T1 | K1T1 |
|---|---|---|---|
| 彼女はいま笑っている。 | `[彼女] [はいま笑っている] [。]` | `[彼女] [は] [いま] [笑] [ってい] [る。]` | `[彼女] [は] [いま笑っ] [ている。]` |
| 彼は失敗をごまかすように笑っている。 | `[彼] [は失] [敗をごまかすように笑って] [いる] [。]` | `[彼] [は] [失] [敗] [を] [ごま] [かすように] [笑ってい] [る。]` | `[彼] [は失敗をごまか] [す] [ように] [笑っている。]` |
| 高性能計算機資源を利用した。 | `[高性能計] [算] [機資] [源を利] [用] [した。]` | `[高] [性能計算機資源を利用し] [た。]` | `[高性能計] [算機資源] [を利] [用した。]` |

T26は句に近い長い単位を作る例がある一方、`高性能計算機`を`高性能計｜算`で切るなど、形態素として不自然な境界も残した。

K1T1は二つ目の文で`笑っている。`を一単位にまとめたが、一つ目では`いま笑っ｜ている。`となった。

同じ部分文字列に対して文脈差が現れているものの、この二例だけでは有用な文脈適応とcheckpoint内の揺らぎを区別できない。

M3T1は日本語文で相対的に細かい単位を多く残した。

この観察は、Morph境界への交換でBPBが改善した結果と整合するが、細かい分割自体が改善原因だとは断定できない。

ASCIIとJSONの混在入力でも差があった。

K1T1は`{"tool":"search","query":"`を長いstage1 chunkへまとめたのに対し、T26とM3T1は英単語やJSON構造の途中を複数に分けた。

K1T1がagent形式の構造をよりよく捉えた可能性はあるが、このprobeのlossを形式別に集計していないため、現段階では定性的な観察に留める。

## Gated MLAを追加したK1G1

K1G1は55 stepのcalibrationで、`comp3-3`、ratio-loss係数0.05のときBPB 2.4495、L1/L0 4.141、L2/L0 13.609となった。

`comp3-2.5`、ratio-loss係数0.08ではBPB 2.4475、L1/L0 4.155、L2/L0 11.573だった。

同じ55 step近傍のK1T1と比べて、K1G1に明確なBPB優位はなかった。

chunk例では、`[彼女] [はいま] [笑っている。]`、`[高性能計算機] [資源] [を] [利用した。]`のように、人間に自然に見えるstage1分割が得られた。

しかし、人手blind評価も境界介入評価も実施しておらず、220 stepまで学習した場合の安定性も不明である。

K1G1の自然な見た目だけを根拠にGated MLAがrouterを改善したとは結論できない。

## Freeze実験が示す適応の所在

| 構成 | 更新対象 | BPB | L2/L0 | Random ΔBPB | Fixed ΔBPB |
|---|---|---:|---:|---:|---:|
| T26 | 全parameter | 1.7634 | 12.258 | +0.00968 | +0.00607 |
| T26 | main network側のみ | 1.7633 | 9.034 | +0.01035 | +0.00716 |
| T26 | routerのみ | **1.7445** | 9.449 | **+0.01313** | +0.00487 |
| K1T1 | 全parameter | 1.8096 | 14.529 | +0.00642 | +0.00393 |
| K1T1 | main network側のみ | 1.8089 | 16.591 | +0.00526 | +0.00341 |
| K1T1 | routerのみ | **1.7548** | 10.173 | **+0.01159** | **+0.00816** |

ここで「routerのみ」はmain networkをfreezeした条件、「main network側のみ」はrouterをfreezeした条件を指す。

routerのみを更新した条件は、全parameter更新に比べてT26で0.0189 BPB、K1T1で0.0547 BPB低かった。

同じ固定backboneでもrouterの更新によって境界と圧縮率が変わり、lossが改善したため、routerはmain networkから独立した受動的な前処理ではない。

一方、全parameter更新が劣ったことから「共適応が不要」とは結論できない。

optimizer再初期化直後の55 stepという条件では、全parameterを同時に再調整するより、固定backboneに合わせてrouterを調整する方が早く改善したと解釈するのが妥当である。

## 仮説の評価

| 仮説 | 判定 | 根拠と留保 |
|---|---|---|
| H1：main networkとrouterは共適応する | 支持 | 構成ごとに圧縮軌道、chunk例、境界介入感度が異なり、main freezeでもrouter更新によりlossが改善した。 |
| H2：実効圧縮率を近づけても境界差が残る | 部分支持 | calibration近傍でも構成差は残ったが、その後の学習で圧縮率が再び乖離した。完全統制ではない。 |
| H3：学習済み境界は代替境界より有用 | T26とK1T1で支持 | RandomとFixedのΔBPBが2 seedで正だった。M3T1は効果が弱く、Morphで改善した。 |
| H4：自然さと有用性は一致しない | 支持 | K1G1には自然に見える例がある一方、有用性は未検証だった。M3T1ではMorphが学習済み境界より低lossだった。 |
| H5：文脈依存境界には再現性が必要 | 部分支持 | 最終BPBと介入効果の符号は再現したが、K1T1の初期L2/L0はseed間で大きく揺れた。 |

## 考察

### T26が第一候補となる理由

T26を選ぶ根拠は、最終BPBが単独で最良だったからではない。

seed 42と43の双方で、学習済み境界をRandomまたはFixedへ交換すると一貫して悪化し、その差がK1T1より大きかったためである。

動的chunkを導入する目的を「後続networkの予測に有用な境界を学ぶこと」と置くなら、T26が最も直接的に目的を満たした。

### K1T1を残す理由

K1T1はseed 42で最良BPB、seed 43でT26とほぼ同じBPBとなり、RandomとFixedの介入効果も正だった。

一方、介入感度の大きさと初期圧縮軌道の再現性はT26に劣る。

KDA自体の研究価値を検証し続ける候補としては十分だが、「動的境界を最も活用できる構成」としてT26を置き換える証拠はまだない。

### M3T1でMorphが改善した理由の候補

M3T1は逐次的な状態更新によって局所的な並びを処理できるため、routerが学習した特殊な境界への依存がTransformerより弱い可能性がある。

別の可能性として、55から220 stepではrouterとMamba主体backboneの共適応が不十分であり、形態素境界という強い外部priorが学習済み境界を上回ったとも考えられる。

現在の結果は両方と整合する。

router freezeとmain freezeをM3T1にも適用し、Morph境界を固定した追加学習と比較しなければ区別できない。

### 圧縮率の統制

calibrationによって初期条件を近づけても、各構成は学習中に異なる圧縮軌道を取った。

これはmain networkとrouterが相互に影響するというH1の証拠である一方、main networkだけの因果効果を測る統制を崩す要因でもある。

次の比較では、特定checkpointの境界数を後処理で揃える評価、またはratio-loss係数を動的制御してL1/L0とL2/L0を狭い範囲へ保つ学習が必要となる。

## 制約

- 人手によるblind自然さ評価は未実施である。
- K1G1の220 step学習と反実仮想境界評価は未実施である。
- モデル間で境界を移植する評価は未実施である。
- 最終checkpointではL2/L0が構成間で異なるため、最終BPB差をmain networkだけへ帰属できない。
- GPU非決定性により、同じseedと設定でもcalibrationと長期runのstep 55は完全一致しなかった。
- 長文性能は小型モデルかつ短期学習の条件では参考値に留まり、本比較の主評価にはしていない。

## 学習結果とディレクトリの対応

### 220 stepの主学習

| ディレクトリ | 構成 | seed | 最終BPB | L1/L0 | L2/L0 | 位置づけ |
|---|---|---:|---:|---:|---:|---|
| `runs/r5_match_t26_comp3-2p5_rw0p08_utf8hard_s42_step220_f7725c4` | T26 | 42 | 1.6816 | 3.957 | 9.521 | 主比較 |
| `runs/r5_match_m3t1_comp3p5-3_rw0p05_utf8hard_s42_step220_f7725c4` | M3T1 | 42 | 1.6788 | 4.741 | 15.366 | 旧matched run。圧縮率の乖離が大きい |
| `runs/r5_match_m3t1_comp3-2p5_rw0p05_utf8hard_s42_step220_6363b23` | M3T1 | 42 | 1.6827 | 3.889 | 10.066 | 主比較に採用した追加run |
| `runs/r5_match_k1t1_comp3-3_rw0p05_utf8hard_s42_step220_f7725c4` | K1T1 | 42 | 1.6770 | 3.953 | 11.312 | 主比較 |
| `runs/r5_match_t26_comp3-2p5_rw0p08_utf8hard_s43_step220_6363b23` | T26 | 43 | 1.6764 | 3.750 | 9.477 | 再現性確認 |
| `runs/r5_match_k1t1_comp3-3_rw0p05_utf8hard_s43_step220_6363b23` | K1T1 | 43 | 1.6767 | 3.820 | 11.810 | 再現性確認 |

### 初期calibration grid

| ディレクトリ | 構成 | ratio-loss | BPB | L1/L0 | L2/L0 |
|---|---|---:|---:|---:|---:|
| `runs/r5_cal_t26_comp3-3_rw0p03_utf8hard_s42_step55_dd8a535` | T26 | 0.03 | 2.4790 | 4.211 | 9.519 |
| `runs/r5_cal_t26_comp3-3_rw0p05_utf8hard_s42_step55_dd8a535` | T26 | 0.05 | 2.4826 | 3.969 | 8.593 |
| `runs/r5_cal_t26_comp3-3_rw0p08_utf8hard_s42_step55_dd8a535` | T26 | 0.08 | 2.4866 | 3.670 | 12.730 |
| `runs/r5_cal_m3t1_comp3-3_rw0p03_utf8hard_s42_step55_dd8a535` | M3T1 | 0.03 | 2.5078 | 3.378 | 27.404 |
| `runs/r5_cal_m3t1_comp3-3_rw0p05_utf8hard_s42_step55_dd8a535` | M3T1 | 0.05 | 2.4748 | 3.284 | 11.072 |
| `runs/r5_cal_m3t1_comp3-3_rw0p08_utf8hard_s42_step55_dd8a535` | M3T1 | 0.08 | 2.5013 | 3.606 | 13.612 |
| `runs/r5_cal_k1t1_comp3-3_rw0p03_utf8hard_s42_step55_dd8a535` | K1T1 | 0.03 | 2.4332 | 3.967 | 12.515 |
| `runs/r5_cal_k1t1_comp3-3_rw0p05_utf8hard_s42_step55_dd8a535` | K1T1 | 0.05 | 2.4417 | 3.885 | 11.677 |
| `runs/r5_cal_k1t1_comp3-3_rw0p08_utf8hard_s42_step55_dd8a535` | K1T1 | 0.08 | 2.4163 | 4.013 | 15.979 |
| `runs/r5_cal_k1g1_comp3-3_rw0p03_utf8hard_s42_step55_dd8a535` | K1G1 | 0.03 | 2.4625 | 4.327 | 12.009 |
| `runs/r5_cal_k1g1_comp3-3_rw0p05_utf8hard_s42_step55_dd8a535` | K1G1 | 0.05 | 2.4495 | 4.141 | 13.609 |
| `runs/r5_cal_k1g1_comp3-3_rw0p08_utf8hard_s42_step55_dd8a535` | K1G1 | 0.08 | 2.4565 | 3.813 | 15.164 |

### 追加calibration

| ディレクトリ | 構成 | 調整 | BPB | L1/L0 | L2/L0 |
|---|---|---|---:|---:|---:|
| `runs/r5_cal_t26_comp3-2p5_rw0p08_utf8hard_s42_step55_a06e8a2` | T26 | L2 target 2.5 | 2.4873 | 3.733 | 11.788 |
| `runs/r5_cal_m3t1_comp3-2p5_rw0p08_utf8hard_s42_step55_a06e8a2` | M3T1 | L2 target 2.5 | 2.5160 | 3.800 | 15.826 |
| `runs/r5_cal_k1t1_comp3-2p5_rw0p05_utf8hard_s42_step55_a06e8a2` | K1T1 | L2 target 2.5 | 2.4424 | 3.913 | 9.605 |
| `runs/r5_cal_k1g1_comp3-2p5_rw0p08_utf8hard_s42_step55_a06e8a2` | K1G1 | L2 target 2.5 | 2.4475 | 4.155 | 11.573 |
| `runs/r5_cal_m3t1_comp3-3p5_rw0p08_utf8hard_s42_step55_a06e8a2` | M3T1 | L2 target 3.5 | 2.4732 | 3.293 | 16.445 |
| `runs/r5_cal_m3t1_comp3p5-3_rw0p05_utf8hard_s42_step55_f881bbd` | M3T1 | L1 target 3.5 | 2.5075 | 3.786 | 12.060 |
| `runs/r5_cal_m3t1_comp2p5-3_rw0p05_utf8hard_s42_step55_6363b23` | M3T1 | L1 target 2.5 | 2.4223 | 3.658 | 13.731 |
| `runs/r5_cal_m3t1_comp3-3_rw0p05_utf8hard_s42_step55_6363b23` | M3T1 | 再calibration | 2.4502 | 4.144 | 17.745 |
| `runs/r5_cal_m3t1_comp3-2p5_rw0p05_utf8hard_s42_step55_6363b23` | M3T1 | L2 target 2.5 | 2.4278 | 4.259 | 13.775 |

### Freeze分岐

| ディレクトリ | 構成 | freeze対象 | 更新対象 | BPB |
|---|---|---|---|---:|
| `freeze/r5_freeze_t26_none_s42_from165_to220_4080565` | T26 | なし | 全parameter | 1.7634 |
| `freeze/r5_freeze_t26_router_s42_from165_to220_4080565` | T26 | router | main network側 | 1.7633 |
| `freeze/r5_freeze_t26_main_s42_from165_to220_4080565` | T26 | main network | router | 1.7445 |
| `freeze/r5_freeze_k1t1_none_s42_from165_to220_4080565` | K1T1 | なし | 全parameter | 1.8096 |
| `freeze/r5_freeze_k1t1_router_s42_from165_to220_4080565` | K1T1 | router | main network側 | 1.8089 |
| `freeze/r5_freeze_k1t1_main_s42_from165_to220_4080565` | K1T1 | main network | router | 1.7548 |

各主学習runには`config.yaml`、`manifest.json`、`validation_metrics.csv`、`training_metrics.csv`、checkpoint、`validation_chunks/`が保存されている。

反実仮想境界評価は`eval/r5_boundary_cf_*`、集約値は`reports/matched_seed42_checkpoint_summary.*`、`reports/matched_seed43_checkpoint_summary.*`、`reports/freeze_ablation_summary.*`に対応する。
