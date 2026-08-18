# H-Net KDA 比較実験方針

作成日: 2026-08-01

## 目的

約 200M の日本語中心 H-Net に Kimi Delta Attention（KDA）を導入する前に、Colab で短い比較実験を反復し、次の二点を確認する。

1. 現在の KDA 実装が学習、packed input、validation、checkpoint resume、逐次生成まで正しく動くこと。
2. KDA と global attention を混ぜることで、日本語 BPB と動的 chunking の品質を保ちながら、main network の長文処理効率を改善できるか。

最終的には `SOURCES_JA8_EN1_CODE1_200` 規模へ進む候補を一つと、比較用の対照を一つに絞る。初期段階では全組合せを探索せず、一度に KDA の混合率または配置だけを変える。

## 論文から採用する前提

- Kimi Linear は head 内で attention 種を混ぜる方式ではなく、層単位で KDA と global attention を交互配置している。実装の単純さと学習安定性から、本実験も層単位の混合だけを対象とする。
- Kimi Linear の ablation では KDA : global attention が `3:1` のとき品質と効率のバランスが最もよく、`1:1` は validation 品質が近い一方で inference overhead が増え、`7:1` 以上では validation が悪化した。したがって `3:1` を本命、`1:1` を品質側の診断候補、`7:1` は明確な効率上の必要が生じた場合だけ扱う。
- Kimi K3 も各 block を `KDA × 3 → Gated MLA × 1` とし、backbone 最後を global attention にしている。H-Net でも main network の終端を Transformer にする。
- Kimi K3 は Kimi Linear に対して lower-bounded decay（`g_min=-5`）と full-rank output gate を採用している。現実装の `gate_lower_bound` と `use_full_rank_gate` でこの系を最初に確認する。元の Kimi Linear 型 gate は、K3 型が不安定または明確に劣る場合だけ切り分けに使う。
- KDA の有限状態は長い系列で有利だが、純 linear attention は global retrieval に制約がある。このため、純 KDA は実装確認用の極小モデルに限定し、性能候補にはしない。

## 固定する条件

- データは日本語 : 英語 : code の実 packed byte 数が概ね `8:1:1` になる縮小 template を作り、全 run で同じ manifest、shard、順序を使う。
- train / validation の重複を避け、JA / EN / CODE 別 validation を固定する。既存 packed dataset がこの条件を満たすなら再作成しない。
- 既存プレ実験の有力条件を基準にし、stage 0 の UTF-8 強制約、compression target、stage-wise learning rate、sequence length、optimizer、seed、input bytes を KDA 比較中は変えない。Drive 上のレポート確認後に基準値を確定し、実設定を各 run に保存する。
- primary comparison は同じ `d_model`、層数、MLP 幅の iso-shape 比較とし、実パラメータ数の差を併記する。差が 3% を超える場合だけ、最終候補について MLP 幅を調整した capacity-matched 対照を追加する。
- screening は原則 seed 42 の一回とする。差が小さい、学習曲線が交差する、または不安定な場合だけ finalist を別 seed で再確認する。
- 200M run の前には同じ input bytes で比較する。wall-clock 固定比較は、学習効率の違いを評価する finalist にだけ追加する。

## ラウンド 0: KDA 実装の動作確認

極端に小さい 1-stage と 2-stage config を用意し、KDA 単独および `K3T1` を含むモデルを数十〜数百 step だけ動かす。ここでは性能を比較せず、次を満たすまで通常のプレ実験へ進まない。

- config の load / save と model construction が通り、`d_model = num_heads × head_dim` を全 KDA stage で満たす。
- packed input の forward / backward、gradient accumulation、validation、checkpoint save / resume が通り、loss と gradient が finite で、短い overfit で CE loss が低下する。
- 複数 document を含む packed batch で KDA と short convolution の state が document 境界を越えて漏れないことを、分離実行との logits 比較で確認する。
- full forward と recurrent cache を使う 1-byte ずつの decode が許容誤差内で一致し、`generate.py` で複数文字の日本語を生成できる。
- Kimi Linear 型と Kimi K3 型の両方が kernel error なく動く。通常比較には K3 型（lower bound `-5`、full-rank output gate）を採用する。
- training metrics に step time、input bytes/s、CUDA peak memory が記録され、run config に `fla-core`、PyTorch、CUDA、GPU の版が残る。

NaN、resume 後の不連続、cache 不一致、packed document 間の state leakage があれば性能比較を止め、再現用の unit test または最小スクリプトを先に追加する。

## ラウンド 1: main network の短時間 screening

chunking network は既存基準のまま固定し、KDA は最も圧縮された系列を処理する main network だけに置く。これにより、KDA 自体の性能差と stage 0 / 1 の構成変更を混同しない。

最初の比較対象は次の三系統とする。

| 系統 | main network の概略 | 役割 |
|---|---|---|
| Transformer | 既存の pure Transformer | 品質基準 |
| Mamba hybrid | 既存プレ実験で使った Mamba : Transformer 混合 | recurrent mixer 同士の対照 |
| KDA hybrid | `K3T1` を反復し、最後を `T` にする | 本命 |

26 層の main network では、KDA hybrid は概ね `K3T1` を 6 回、続いて `K1T1` とし、19 KDA / 7 Transformer の `3:1` 近似かつ終端 global attention とする。実際の config 生成時に総層数と大文字・小文字による MLP 数が baseline と一致することを機械的に検査する。

既存 Transformer / Mamba run は、データ、学習量、制約、LR、コード revision が一致すると確認できた場合だけ再利用する。一致しなければ短い基準 run を取り直す。

`3:1` KDA が正常に学習しない場合は混合率を増やさず、Kimi Linear 型 gate、初期化、head dimension、kernel を切り分ける。正常に学習するが Transformer より品質が劣る場合は、global attention 不足かを判定するためにだけ `K1T1` の `1:1` 候補を追加する。`7:1` は `3:1` が品質を保ち、さらに長文効率を上げる価値が見えた場合の後続候補とする。

## ラウンド 2: 品質と動的 chunking の比較

ラウンド 1 の baseline と KDA 上位候補を、既存プレ実験と同程度の学習量まで進める。主指標は次の通りとする。

- JA validation BPB / CE。EN / CODE BPB は退行監視として併記する。
- `L1/L0`、`L2/L1`、`L2/L0`、各 stage の chunk 長分布。
- stage 0 の UTF-8 文字途中境界率。
- 固定 prompt suite における stage 1 chunk。活用、送り仮名、複合語、助詞を含む例を使う。
- 同じ表層形（例: `笑っている`）を複数文脈に置いた boundary variation。形態素境界との一致は参考値とし、一致しない分割を自動的に誤りとはしない。
- 学習安定性、loss spike、input bytes/s、step time、CUDA peak memory、checkpoint size。

KDA は main network の変更であるため、良否を「人に自然な chunk」だけで決めない。境界の変化が JA BPB、compression、再現性と対応しているかを見る。文字途中分割の増加、継続的な compression drift、生成破綻があれば退行とする。

候補は JA BPB と効率の Pareto front で選ぶ。目安として、JA BPB が baseline より 2% 以上悪く、throughput または memory に 10% 以上の改善もない候補は打ち切る。差が 1% 以内なら一回の run で優劣を決めず、別 seed または長めの学習へ送る。

## ラウンド 3: 長文・agent 利用向け確認

短い 2,048-byte 学習だけでは KDA の利点を判断しにくいため、finalist に限って長さを伸ばす。利用可能 GPU の範囲で 2K / 8K / 16K bytes の length sweep を行い、次を測る。

- training input bytes/s と peak memory。
- prefill time、逐次 decode bytes/s、cache memory。batch size と生成長を固定する。
- 日本語長文、code、複数 turn / tool log 形式での BPB。
- passkey / associative recall / stack などの小規模 synthetic 診断。これは一般能力スコアではなく、長距離 state tracking と global retrieval の失敗箇所を分けるために使う。
- recurrent decode を長く継続した際の数値安定性と、途中 checkpoint からの再現性。

KDA の recurrent state が定サイズでも、H-Net 全体には Transformer 層の KV cache が残るため、理論値ではなく end-to-end の実測を比較する。短文 BPB が同等でも、長文で品質または memory / throughput が改善する候補を優先する。

## ラウンド 4: 配置の追加検証と 200M への昇格

`3:1` main-only KDA が有望なら、次の順で必要最小限の追加検証を行う。

1. `3:1` と `1:1` の品質・効率差が未解決なら、同じ長め run で一度だけ比較する。
2. main-only で chunking 側が明確な bottleneck と判断できた場合だけ、stage 1 周辺にも KDA を置く配置を一つ追加する。根拠なく stage 0 / 1 / main の全配置を組み合わせない。
3. iso-shape でパラメータ差が大きかった場合だけ capacity-matched run を行う。
4. finalist を別 seed で再確認し、主候補と Transformer または Mamba 対照を `SOURCES_JA8_EN1_CODE1_200` 規模へ昇格する。

200M 昇格時には短い screening 用 hyperparameter をそのまま最適と仮定せず、learning rate と warmup の一回の確認を許す。ただし KDA の混合率、compression target、UTF-8 制約を同時に変更しない。

## 1 サイクルの進め方

1. Colab で Drive を `/content/drive/MyDrive/hnet_agent_kda/` にマウントし、repository revision、GPU、既存 dataset / checkpoint / report を監査する。
2. 欠落している比較レポートと `paper/2607.24653v1.pdf` が Drive にあれば保存し、今回の基準設定と論文前提を再確認する。
3. 必要な縮小 dataset template と packed dataset を作り、manifest と source 別実 byte 数を保存する。
4. ラウンド 0 の KDA smoke / correctness checks を完了する。
5. 同じ packed dataset で baseline と `3:1` KDA を実行し、自動集計と chunk report を作る。
6. 結果を短い比較レポートにし、次の一候補を実行するか、実装修正へ戻るかを決める。

各サイクルで計画を更新できるものとし、結果が十分に明確なら予定した追加 run を省略する。

## 保存物と Drive 構成

`/content/drive/MyDrive/hnet_agent_kda/` 以下を次のように分ける。

```text
hnet_agent_kda/
├── datasets/
│   └── <dataset_id>/
│       ├── mix_manifest.json
│       └── ...
├── runs/
│   └── <run_id>/
│       ├── config/
│       ├── metrics/
│       ├── validation_chunks/
│       ├── environment.json
│       └── checkpoints/
└── reports/
    └── <date>_<comparison>.md
```

各 run には commit hash、dirty diff の有無、完全な model / training config、seed、実パラメータ数、GPU、主要ライブラリ版、dataset manifest、input bytes、wall time、metrics、chunk report、必要な checkpoint を残す。Colab session 内だけに比較結果を残さず、checkpoint は比較点と最終点を優先して保存する。

## 最初に実行する比較

最初の実行単位は「極小 `K3T1` correctness run」とする。これが通った後、既存プレ実験で採用された compression / UTF-8 / LR 条件を固定し、縮小 8:1:1 dataset 上で pure Transformer と main-only `K3T1` を比較する。Mamba baseline と `K1T1` は、この最初の比較結果と Drive 上の既存 run の再利用可否を見て追加する。

## 参考

- `docs/kda_prompt.md`
- `paper/2507.07955v2.pdf`
- Kimi Linear: https://arxiv.org/abs/2510.26692
- Kimi K3: https://arxiv.org/abs/2607.24653
- `results/boundary_constraint/boundary_constraint_report.md`
- `docs/result_v2.md`
- `plan/20260729.md`
- `hnet/modules/kda.py`
- `hnet/training/dataset_template.py`
- `configs/hnet_2stage_200m_m3t1.json`
