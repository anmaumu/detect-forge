# Defect Forge

少数の実異常画像から、再現可能な合成異常データセットを作るCLIパッケージです。

## クイックスタート

```powershell
uv sync --extra dev
uv run defect-forge init demo
uv run defect-forge annotate anomaly --config demo/config.yaml
uv run defect-forge prepare --config demo/config.yaml
uv run defect-forge train --config demo/config.yaml
uv run defect-forge annotate generation --config demo/config.yaml
uv run defect-forge generate --config demo/config.yaml
uv run defect-forge validate --config demo/config.yaml
```

初期設定は外部モデル不要の `mock` バックエンドです。実際の異常生成時は `config.yaml` の学習・生成バックエンドを `diffusers` に変更します。

## 入力

- `data/anomaly`: 少数の実異常画像
- `data/anomaly_masks`: 実異常の白黒マスク
- `data/normal`: 生成元の正常画像
- `data/generation_masks`: 異常を生成する位置の白黒マスク

マスクはPNGで、異常または生成対象が255、保持領域が0です。

## 実SDXLバックエンド

`uv sync --extra ml` でML依存関係を導入します。学習にはDiffusers公式リポジトリのSDXL DreamBooth LoRAスクリプトが必要で、場所を `training.diffusers_script` に指定します。モデル利用条件への同意、Hugging Face認証、CUDA環境は利用者側で準備します。

## ライセンス上の注意

Defect Forge本体と、利用するSDXLモデル・学習したLoRAには、同じライセンスが自動的に適用されるわけではありません。

既定設定のSDXL Base 1.0およびSDXL Inpainting 0.1のモデルカードは、モデルライセンスを `CreativeML Open RAIL++-M License` としています。実際に使用するモデルのリビジョンに同梱されたライセンス全文を、ダウンロード・学習・配布の前に確認してください。

特に次の点に注意してください。

- モデルまたは派生LoRAを第三者へ配布・提供する場合、元ライセンスの同梱、表示、利用制限の継承などが必要になる場合があります。
- ライセンス記載の禁止用途や利用制限を守り、適法な目的にのみ使用してください。
- 入力画像の著作権、営業秘密、個人情報、商標、意匠その他の権利は、モデルライセンスとは別に確認してください。
- 生成物の権利成立や第三者権利の非侵害は保証されません。生成物の利用責任は利用者にあります。
- 外部販売、顧客提供、モデル公開、SaaS提供を行う場合は、組織の法務・知財担当者へ確認してください。

詳細と公式ライセンスへのリンクは [NOTICE.md](NOTICE.md) を参照してください。この説明は法的助言ではありません。

## テスト

```powershell
uv run --extra dev pytest
```
