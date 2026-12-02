# LLM2026 講座2 最終課題コンペティション 提出コード

2026年大規模言語モデル講座2 最終課題コンペティション（日本語 Wikipedia RAG タスク）の最終提出（`#49`、LB **0.7259**、無料版 Google Colab T4 コールド実行 **54.0分**）に使用した検索・推論コード、学習・統合コード、および公開データ評価コードをまとめたリポジトリです。

---

## 1. ファイル一覧と役割

| 区分 | 実行順 | ファイル名 | 役割 |
|---|---|---|---|
| **検索・推論** | 最終提出 | `rag_baseline_v5_ens_20261129_2335.ipynb` | **最終 `#49` の検索・推論コード**（2段階検索・`keep1_ruri`・`P2_yesno_comp_clear`・`FORCE_COLD_RETRIEVAL = True`） |
| **学習 Stage 1** | 1 | `sft_data_v8_20261126_2015.ipynb` | 第1段階 SFT v8 用教師データ作成 |
| **学習 Stage 1** | 2 | `train_sft_v8_20261126_1946.ipynb` | 第1段階 LoRA SFT v8 学習（境界/ID重み 1.5・NEFTune α=5） |
| **学習 Stage 1** | 3 | `sft_data_v9_20261127_0225.ipynb` | SFT v9 および 2段目検索語生成モデル `subq-v1` 用教師データ作成 |
| **学習 Stage 1** | 4 | `train_sft_v9_and_subq_20261127_1027.ipynb` | `v9_cont` 継続学習および検索用 `subq-v1` の学習 |
| **統合 Stage 2** | 5 | `merge_models_v2_20261126_1946.ipynb` | 第1次3モデル Soup（`5:3:2`、提出 `#46` モデル作成） |
| **学習 Stage 3** | 6 | `sft_data_v10_20261128_1322.ipynb` | 最終検索構成に同期させた SFT v10 用教師データ作成 |
| **学習 Stage 3** | 7 | `train_sft_v10_20261128_2238.ipynb` | 第1次 Soup からの継続学習 v10（0.5エポック） |
| **統合 Stage 4** | 8 | `merge_models_v3_20261128_2345.ipynb` | 最終2シード Soup（`0.50 : 0.50`、最終 `#49` 回答モデル作成） |
| **評価（参考）** | — | `local_cv_v10_20261130_0400.ipynb` | 公開データ451問（holdout 316問＋TyDi QA 135問）を用いた模擬評価（CV）コード |

---

## 2. 最終提出（`#49`）の構成と使用モデル

- **回答生成モデル**：`s-ds-hiro/qwen35-08b-matsuoken2-sft-v8-soup-blend`（revision: `5a27823ce305e25256dfaf16c6ed10485b5338e5`）
- **2段目検索用モデル**：`s-ds-hiro/qwen35-08b-matsuoken2-subq-v1`（revision: `1a93f74eb0cabd02a7198a5a719a656ac1c400f3`）
  - 検索工程（2段目の検索語生成）のみに使用し、回答生成モデル起動前に VRAM から解放します。
- **検索構成（`B_subq_ens`）**：
  - 1段目：BM25 ＋ `cl-nagoya/ruri-v3-310m` を RRF で統合し、`cl-nagoya/ruri-v3-reranker-310m` で上位100件を再順位付け
  - 文脈枠配分：文脈9件（保護枠4件 ＋ 2記事目専用枠5件、1記事1チャンク制限）
  - 2記事目候補追加：PRF（保護枠本文の固有名詞等）＋ 希少 Wikipedia 記事名の辞書照合（IDFリンク）＋ `subq-v1` による Sub-Query 再検索（最大2本）
  - 並べ替え：`keep1_ruri`（1位を先頭固定し、2〜9位を元質問×リランカースコア順に配置）
- **生成・プロンプト設定**：
  - `PROMPT_STYLE = "P2_yesno_comp_clear"`
  - `FORCE_COLD_RETRIEVAL = True`
- **設定・構成に関する補足**：
  - 提出用ノートブック名 `rag_baseline_v5_ens_20261129_2335.ipynb` の `_ens` は、検索段階における候補統合・リランカーアンサンブル機能を指します。最終提出 `#49` では1段目リランカーは `ruri` 単体（`SECOND_RERANKER_NAME = "none"`）を使用し、回答生成は `temperature = 0.0` で1問1回のみ推論しています（LLM アンサンブルや best-of-N は行っていません）。
  - `[step1.1 config]` セル上部に既定値（`FORCE_COLD_RETRIEVAL = False`、`PROMPT_STYLE = "robust_comp1"`）の記載がありますが、同セル後半で `#49` の最終設定（`FORCE_COLD_RETRIEVAL = True`、`PROMPT_STYLE = "P2_yesno_comp_clear"`）へ上書きして実行しています。

---

## 3. 学習・統合パラメータの再現補足

最終提出モデルを作成した実行の設定は、各ノートブックの設定セル（`[sft1.1 config]` / `[train1.1 config]` / `[blend1.1 config]`）に実行時の値のまま記載しています。1つのノートブックを2回実行して最終系譜のモデルを作成したもの（`train_sft_v8`・`train_sft_v9_and_subq`・`train_sft_v10`）は、設定セル後半の `FINAL_RUN` を切り替えるとそれぞれの実行の設定になります（既定値は1回目の実行）。LoRA は統合時にベース重みへマージしており、最終モデルは `Qwen/Qwen3.5-0.8B` と同一構造です。

1. **教師データ作成（`sft_data_v8` / `sft_data_v9` / `sft_data_v10`）**
   - `sft_data_v8_20261126_2015.ipynb`：既定値のまま実行（`sftdata8_20261126_202206`）
   - `sft_data_v9_20261127_0225.ipynb`：設定セル末尾の代入（`STAGE2_MODES_TO_RUN = ["B_idf_link"]`、文脈7件・2記事目枠3件、節見出しあり、各ソースの目標行数と `TOTAL_SEARCH_TARGET = 18000`、`TIME_BUDGET_HOURS = 3.5`）で実行（`sftdata9_20261127_141845`）。v9 用 SFT データと `subq-v1` 用データを同時に作成
   - `sft_data_v10_20261128_1322.ipynb`：既定値のまま実行（`sftdata10_20261128_133139`）。最終検索構成（`B_subq_ens`、文脈9件・2記事目枠5件）に合わせ、2記事目の検索語生成に `subq-v1` を使用
2. **Stage 1：SFT v8（`train_sft_v8_20261126_1946.ipynb`）**
   - 初期重み：`Qwen/Qwen3.5-0.8B`（`2fc06364715b967f1860aea9cf38778875588b17`）、教師データ：`sftdata8_20261126_202206`
   - LoRA：`r=32`, `alpha=64`, `dropout=0.05`（言語モデル全線形層、視覚層除外）
   - 学習率：`5e-5`（cosine、warmup 5%）、実効バッチサイズ `16`、最大長 `4096`、`weight_decay=0.01`
   - 損失の工夫：JSON 出力部のみ損失計算、回答の開始・終了境界および `chunk_id` トークン重み `1.5`、NEFTune α=5
   - 2エポックの学習（`NUM_EPOCHS = 2`、`SAVE_MID_EPOCH = True`）のうち、1.5エポック時点の保存点を採用
   - `FINAL_RUN = "s42"`（既定値のまま）：seed 42 → `sft_v8_s42_e1p5`（`472f34f9e653caae2ed84af4a3db4c26fb91e6ba`）
   - `FINAL_RUN = "s43"`：seed 43 → `sft_v8_s43_e1p5`（`37264f70d64e35f280c05f55e089747914203997`）
3. **Stage 1：v9 継続学習 / 検索用 `subq-v1`（`train_sft_v9_and_subq_20261127_1027.ipynb`）**
   - `FINAL_RUN = "subq_v1"`：`subq-v1` を `Qwen/Qwen3.5-0.8B` から LoRA `r=16`, `alpha=32`, `dropout=0.05`、`lr=5e-5`、1.5エポック、seed 42 で学習（教師データ `sftdata9_20261127_141845`、`1a93f74eb0cabd02a7198a5a719a656ac1c400f3`）。この設定では既定のレシピ `v9_cont`（継続元 `sft-v4v5-blend`）と `v9_clean_r32` も学習対象になりますが、それらの出力は最終系譜に入っていません。また、この実行は本ノートブックの以前の版で行っています。現行版との違いは、検証時の比較基準モデル（`sft-v4v5-blend` → `sft_v8_s42_e1p5`、`EVAL_INCLUDE_V7_REF`・`REF_V7_E1_*`・`REF_V8_E1P5_*` を追加）と合成スコアの重み、HF 用 README の生成、自動切断セルなどで、`subq-v1` の学習処理（データ混合・学習・マージ）は同じです
   - `FINAL_RUN = "v9_cont_s43"`：`sft_v8_s42_e1p5`（`472f34f9…`）を継続元とし、教師データ `sftdata9_20261127_141845`、LoRA `r=32`, `alpha=64`、`lr=1.0e-5`、1エポック、`REPLAY_CACHED_AWQ1_RATIO = 1.0`、`RANK2_REPEAT = 1`、`JEMHOP_REPEAT = 1`、seed 43 で学習し、1エポック時点を採用 → `sft_v9_cont_s43_e1`（`e4975c2e2946924ef062278c4a95179d2b012544`）
4. **Stage 2：第1次 Model Soup（`merge_models_v2_20261126_1946.ipynb`）**
   - 入力：`sft_v8_s42_e1p5`（`472f34f9…`）・`sft_v9_cont_s43_e1`（`e4975c2e…`）・`sft_v8_s43_e1p5`（`37264f70…`）
   - `soup` と `ties_d70`、重み3組（`0.50/0.30/0.20`・`0.60/0.25/0.15`・`0.65/0.00/0.35`）を検証データで比較し、`soup` の `0.50 : 0.30 : 0.20` の float32 線形平均を採用（`#46` @ `870f0da4abc5c2bc322e6f1973b1ca2c9b083ca4`）
5. **Stage 3：最終検索同期の継続学習 v10（`train_sft_v10_20261128_2238.ipynb`）**
   - 初期重み：第1次 Model Soup（`870f0da4abc5c2bc322e6f1973b1ca2c9b083ca4`）、教師データ：`sftdata10_20261128_133139`
   - LoRA `r=32`, `alpha=64`、`lr=1.0e-5`、コサイン減衰の総エポック数は `CONT_NUM_EPOCHS = 1.0` のまま途中で停止
   - `FINAL_RUN = "s45"`：seed 45、0.5エポックで停止（`CONT_STOP_AFTER_EPOCH = 0.5`）→ `sft_v10_cont_s45_e0p5`
   - `FINAL_RUN = "s46"`：seed 46、0.65エポックで停止（`CONT_STOP_AFTER_EPOCH = 0.65`、`CKPT_TAG_SUFFIX = "ep065"`）し、0.5エポック時点の保存点 `sft_v10_cont_ep065_s46_e0p5` を採用
   - いずれも `UPLOAD_MODE = "none"` で、LoRA アダプタを Hugging Face へは上げずに Google Drive に保存し、Stage 4 で統合
6. **Stage 4：最終 Model Soup（`merge_models_v3_20261128_2345.ipynb`）**
   - `s46_e0p5` と `s45_e0p5` を `0.50 : 0.50` で float32 線形平均（Drive の LoRA アダプタは継続元 `870f0da4…` にマージしてから平均）→ `#49` @ `5a27823ce305e25256dfaf16c6ed10485b5338e5`
   - `MODELS_SPEC` には5モデル（`sft_v10_cont_s42_e0p5`・`s46_e0p65`・`s46_e0p5`・`s45_e0p5`・`#46`）を並べ、`TIES_WEIGHT_SETS = [[0.00, 0.00, 0.50, 0.50, 0.00]]` で上記2モデルのみを統合しています。重み 0 の3モデルは統合重みに寄与しません（`sft_v10_cont_s42_e0p5` は比較採点の基準モデル）
   - 設定セル末尾には、1回目の実行（7通りの重みを比較、HF 保存なし）と2回目の実行（採用した1通りのみ HF 保存）の代入が順に並んでおり、後の代入が有効です。`#49` は2回目の実行で保存しました
7. **データセット生成時の補助モデル参照について**：
   - `sft_data_v9_20261127_0225.ipynb` および `sft_data_v10_20261128_1322.ipynb` では、配布チャンク由来の 2-hop 合成データ（`corpus_2hop_syn`、最終データ内 17 行）の可解性フィルタリングのみに自作モデル `s-ds-hiro/qwen35-08b-matsuoken2-sft-v4v5-blend` を参照しています。最終モデルの重み系譜自体は `v8 → v9_cont → merge_v2 → v10 → merge_v3` の範囲で完結しています。
   - `merge_models_v3` が自動生成する系譜情報には、重み 0 の入力とその README から辿った過去の自作モデル（`rl-v2` など）も機械的に列挙されますが、これらは統合重みには含まれません。

---

## 4. 実行方法とセキュリティ・ルール上の注意

- 全ノートブックは **Google Colab 上での実行**を前提としています。最終系譜の教師データ作成・学習・統合は Colab のクラウド GPU（A100）で実行し、`train_sft_v10` の seed 46 と `merge_models_v3` のみ Colab の「ローカル ランタイムに接続」機能（WSL2・RTX 5060 Laptop 8GB）で実行しました。最終提出 `#49` の検索・推論は無料版 Colab T4 で実行しています。
- Hugging Face のトークンはコード内にハードコードせず、Colab シークレット（`HF_READ_TOKEN` / `HF_WRITE_TOKEN`）または環境変数から読み込む設計です。
- ルール遵守のため、本番質問データ（`questions.json`）、提出用 JSON、キャッシュ・実行ログ、および全ノートブックの**出力セル・実行メタデータは一切含めていません**。

---

## 5. 使用モデル・データセットのライセンス表記

- **ベースモデル / 検索・リランカー**：
  - `Qwen/Qwen3.5-0.8B`（revision: `2fc06364715b967f1860aea9cf38778875588b17`）
  - `cl-nagoya/ruri-v3-310m`（revision: `18b60fb8c2b9df296fb4212bb7d23ef94e579cd3`）
  - `cl-nagoya/ruri-v3-reranker-310m`（revision: `2c23c61a90583f0348880a2ffb2d7fd29e2d14f1`）
- **学習・評価用データセット**：
  - **NIILC 質問応答**：`https://github.com/mynlp/niilc-qa`（CC BY-SA 4.0）
  - **cl-nagoya/auto-wiki-qa**：`https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa`（CC BY-SA 4.0）
  - **JaQuAD**：`https://github.com/SkelterLabsInc/JaQuAD`（CC BY-SA 3.0 Unported）
  - **JSQuAD (JGLUE)**：`https://github.com/yahoojapan/JGLUE`（CC BY-SA 4.0）
  - **JEMHopQA**：`https://github.com/aiishii/JEMHopQA`（CC BY-SA 4.0）
  - **TyDi QA（日本語・Primary Task のみ、評価専用）**：`https://huggingface.co/datasets/google-research-datasets/tydiqa`（Apache-2.0）
  - **配布チャンク集合（日本語 Wikipedia 由来）**：`bumbuboon/llm-course-final-2026`（CC BY-SA 4.0）
