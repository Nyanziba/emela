# Emela IR 設計案 — DRAFT 05.6（OptPolicy・Lowering 分離・ダイレクト引き渡し凍結候補版）

## 0. 位置づけ・前提・役割分担・`OptPolicy`・Non-Goals・将来拡張の境界

1. **SPEC 厳密準拠（`upstream/main` 基準）**：
   - 現行の Rust コンパイラ実装ではなく、**Emela SPEC（`emela-lang/emela` `upstream/main` コミット `79250b44`、`emela-lang/spec@7e07d6e` ミラー）**を厳密に遵守しつつ最適化できる単一 IR を定義する。
   - 未確定の仕様境界 5 点については `emela-lang/spec` に Issue 起票済み（[#152](https://github.com/emela-lang/spec/issues/152)・[#153](https://github.com/emela-lang/spec/issues/153)・[#154](https://github.com/emela-lang/spec/issues/154)・[#155](https://github.com/emela-lang/spec/issues/155)・[#175](https://github.com/emela-lang/spec/issues/175)）であり、本設計では**どちらの結論に決まっても差し替え可能かつ健全なパラメータ化契約**を採用する。
2. **対象ターゲット（4 ターゲット構成）**：
   - 公式 SPEC 準拠：**JS** / **WASM（WASI 0.3）** / **Native C11（`[target.native.cc]` / `[cmd.compiler]` 準拠）**
   - 実験的ターゲット：**Direct Assembly**（直接アセンブリ出力・非 SPEC 実験ターゲット）
   - **将来拡張（現行スコープ外）**：LLVM 直接出力（および Cranelift 等）は現行の 4 ターゲットに含めない。将来的に独立した別ターゲットとして追加される可能性はあるが、本設計案の対象外とする。
3. **Core IR / Opt-In / 撤去項目 / 明示的 Non-Goals / 将来 SPEC 拡張の厳密分離**：
   - **Core IR（必須・現行 SPEC 準拠）**：論理 `invoke` CFG・正常完了点支配、`guard` 証拠トークンと安全整数演算、`Array.set` O(1) MUST および全多相コンテナ（`Array` / `List` / `Map` / `Set` 等）の計算量・共有義務（新規割当共有禁止＋一般クロージャ環境消費規約＋`LayoutWitness` 直接操作）、`List` O(1) スタック保証（**標準ライブラリは TRMC 非依存で全ターゲット成立、`List`-TRMC は Native/WASM 高速化専用**）、**事実の 3 分類（① SPEC MUST 必須契約 vs ② 構造由来・③ 解析由来 `VerifiedFact`）と Lowering/最適化の厳密分離（Delayed Lowering ＋ `FactHarvest` ＋ `emit_facts: bool`、最適化 OFF ＝ `FactTable` 空 ＝ `canonical` 降下統一）**、**上位→下位ダイレクト引き渡し＆検証済み事実継承（`VerifiedFact` / `FastPathPlan` / `TargetFastPathTable` ＋ 証明付き高速化命令 ＋ 3 値フェイルクローズ Verifier ＋ SPEC 厳守の `canonical_fallback`）**、パターンマッチ決定木降下、連続 `String`/`Bytes` 連結 1 パス融合（`VerifiedStdContract` 前提）、非再帰 1 フィールド `type`（ニュータイプ）完全消去、非 `@external` レコードのフィールド自動並び替え＆拡張 Niche 圧縮、SSO（短い `String`/`Bytes` インライン化）、非逃避・短寿命 `Bytes.slice` ゼロコピー借用、`..expr` レコード更新の `Reuse` その場上書き、`State` 昇格、Perceus RC/Reuse/非再帰 `Drop`、Frame Packing、`C11KernelOutline`、Direct Assembly 低水準語彙。
   - **Opt-In 最適化パス（現行 SPEC 準拠・個別に有効化・検証可能）**：汎用 ADT TRMC（`List` 以外）、O(1)＋評価順/短絡省略分離ガード付きコレクション融合、`Json.decode`（および `decode_all`、`derive Decode` 限定）中間 `Dynamic` 消去。
   - **DRAFT 04 から撤去**：自動 `SoAArray` 化、`CandidateRepr → FinalRepr` の 2 段階分離、自動 `TakeSlot`/`PutSlot` 融合を撤去し、**`Array[A]` は AoS `FlatArray` 固定**とする。
   - **明示的 Non-Goals（コンパイラが自動変換しない領域）**：
     - 自動 `SoAArray` 化、自動 `TakeSlot`/`PutSlot`
     - `Map` 自動ハッシュ化（`Std.Map` は順序付き木で固定、`[api.std.map]`）
     - 暗黙の自動並列化（`[task.parallel]`）
     - 暗黙の FMA / FP 再結合（厳格 IEEE 754 binary64 を維持、`[target.number]`）
     - 長寿命・逃避する暗黙部分ビュー（巨大バッファ保持による空間リーク防止）
   - **将来の言語／std 拡張（現行 SPEC スコープ外、§6 に受け皿のみ定義）**：将来の `SoaArray[R]` / `Array.update` / `Array2D` / `HashMap` / `BytesSlice` を現行 SPEC と混同せず、Core IR 側に最小限の拡張余地だけ予約する。
4. **4 軸重みベクトル由来の `BuildProfile` / `OptPolicy`（非規範コンパイラ設定）**：
   - **位置づけ**：実行意味論を一切変えない非規範設定（`--profile` サンプリングプロファイリング `[cmd.profile]` とは別物）。
   - **4 軸重みベクトルと名前付きプリセット**：`CostWeights { time, runtime_mem, binary_size, compile_time }` を裏付けとする 5 プリセット（**`Speed` / `Balanced` / `Size` / `LowMemory` / `Dev`**）を提供し、ターゲット別既定を持つ（例：Native 既定 `Balanced`、WASM は `binary_size` 重視寄り、`LowMemory` は `runtime_mem` / Frame Packing 重視、`Dev` は `compile_time` 最優先・`emit_facts: false`）。
   - **決定的 1 回変換（`derive_opt_policy(CostWeights, Target) → OptPolicy`）**：各パスで生の重みをアドホック評価せず、コンパイル開始時に単一の不変 **`OptPolicy`** へ決定的に 1 回変換する。含まれるパラメータは、単相化予算・辞書フォールバック閾値・インライン／CPS スプライス閾値・小 `release` 複製閾値・`StaticConst` ステップ/サイズ予算・`C11KernelOutline` / `Core.SIMD` 閾値・`Frame Packing` 優先度（`frame_packing_level`）・Opt-In 採否・**`emit_facts: bool` / `enable_fact_harvest: bool`**・連結融合（Stage 1.5）・コード本体側パレート優位パスの採否・`List`-TRMC 有効化・`cc_opt_level`（`Speed: -O3` / `Balanced: -O2` / `Size: -Os` / `LowMemory:` [#175](https://github.com/emela-lang/spec/issues/175) で `-Oz` が必須化されれば `-Oz` 単一、`-Os` のみ必須化なら `-Os` 単一［両同時出力なし］ / `Dev: -O0`；**`[cmd.compiler]`・`[target.native.cc]` 整合のため `EMELA_CC` 実行時プローブは禁止し、`flags` はコンパイラ非依存に静的決定して `emela build` / `emela compiler emit` で共有する。現行最小要件下では未規定 `-O*`/`-ffp-contract=off` を既定 `flags` へ混入させず、[#175](https://github.com/emela-lang/spec/issues/175) 決着に対するパラメータ化契約とする**）。
   - **`derive_opt_policy` の必須事後条件**：**`emit_facts == false ⇒ enable_fact_harvest == false && Stage 1.5（連結融合）無効 && Stage 1.7（Opt-In）無効 && Stage 2.7（Core.SIMD）無効 && C11KernelOutline（補助経路含む）無効`**。
   - **局所判断（決定的固定小数／整数演算）**：局所コスト判定では **`time` 項のみ**に、① **静的ループ深度**（hotness 推定）、② **cold 経路（defect / panic / assert 失敗 / unwind cleanup）での強制サイズ優先**（`time` 倍率抑止に加え、**サイズ増加を伴う変形を明示拒否する別条件**を適用）、③ **前座パス（クロージャ／定数引数インライン等）の後続簡約ボーナス**を掛け合わせる。
   - **重み非依存の 3 つのハード境界（全プリセット共通の不変条件）**：
     1. **SPEC MUST 義務（ハード制約、`Dev` 含む全プリセット常時必須）**：`Array.set` O(1) MUST（`LayoutWitness` 適用不可時の強制単相化・`RETURNS_FRESH_ARRAY` 共有禁止・`RequiresO1Unshared`・一般クロージャ環境 `rc == 1` `Move`・`EnsureUnique` その場更新）、**`List`（`[api.list]` L63–74：O(1) `head`/`tail`/`[x, ..rest]`・`append` 尾部共有・全演算定数スタック）・`Map`/`Set`（`15-stdlib.md` L113：`get`/`insert`/`remove`/`update`/`contains` は O(log n)、`from_list`/`union` は O(n log n) 以下、その他は O(n)、木深さは O(log n)）**、自己末尾再帰 `Loop` 化、非再帰 `Drop`、安全整数/シフト/厳格 binary64/`guard` 意味論、`count`/`checked_mul`/容量包含/空長ガード実行、全 `with`/`release`/`Tasks`/`Background`/`Generator`/`HostPin`/外部境界契約。
     2. **実行意味論・計算量義務・外部/正規境界 ABI 不変性**：**全プリセット（`Dev` 含む）で不変とする対象は「実行結果（出力・エラー・defect・評価順・SPEC MUST 計算量義務）・外部 ABI・正規型レイアウト（同一具象型の `Repr`/`TypeLayout`・SSO 幅・`FlatArray`・`struct Hdr h`）・統一クロージャ ABI・共有境界 ABI」とする。** どの内部実体を単相化するか／辞書フォールバックするか（正規境界へのアダプタ経由で所有権と計算量義務を保存）のみ `OptPolicy` 予算に依存する。
     3. **パレート優位パスの区分**：レイアウト系パレートパス（ニュータイプ消去・フィールド並び替え・拡張 Niche 圧縮）は上記正規型レイアウト不変性のため **`Dev` 含む全プリセットで常時有効**とする。レイアウト／ABI 非依存のコード本体・解析側パレートパス（DCE、SPEC MUST 外の `..expr` レコード `Reuse`、非逃避 `Bytes.slice` ゼロコピー借用、`State`→SSA 昇格、`Frame Packing` 等）は `Speed` / `Balanced` / `Size` / `LowMemory` で常時有効とし、**`Dev` のみコンパイル時間短縮のため一部省略可**とする。
5. **現実的な性能目標・物理メモリ契約**：
   - **C 超え目標**：エイリアス非重複・反復間独立性が証明できる数値配列カーネル・融合可能パイプライン・非箱化 ADT / Perceus 再利用・`State` 昇格カーネルにおいて、同一意味論（厳格 binary64・整数ラップ・境界検査）の手書き C（`-O3`）と同等以上を狙う。Direct Assembly での `-O3` 超えには IR 外の下流バックエンド（命令選択・レジスタ割付・スケジューリング）が別途必要であり、IR 側の責務は意味論的情報の保存と ABI 最適化に限定する。
   - **物理メモリ契約**：層ごとの別 IR 変換・全再構築をしない（単一 IR・論理 ID 安定）。モジュール共用ページ供給器によるセグメント化アリーナで既発行ページの再確保コピーを排除し、不変スライス共有＋連鎖 cleanup pad により `unwind_args` の O(n²) 爆発を防ぐ。ピークメモリ式を §4.3 に明示する。

---

## 1. 物理データ構造とストレージ契約（Module-Shared Segmented Arena）

### 1.1 Module（共有テーブル群）

| テーブル | 役割と契約 |
|---|---|
| `TypeTable` / `ReprTable` | 論理型 `TypeId(u32)` と表現 `ReprId(u32)` を分離。**1 段階確定（`CandidateRepr → FinalRepr` 分離を廃止し、逃避・借用解析に非依存。同一具象型の正規 `Repr`/`TypeLayout` は `OptPolicy` に関わらず不変。再帰型のみ先にサイズ依存グラフの SCC で固定幅 `BoxedHeap` へ切断し、残る DAG 上で確定する）**。`Array[A]` は **AoS `FlatArray` 固定**。**型引数を含む全多相コンテナ（`Array` / `List` / `Map` / `Set` およびユーザー定義総称コンテナ）は辞書フォールバック時もコンテナ自体の `ReprId` を維持し `LayoutWitness` 経由で直接操作する。要素数比例の O(n) コンテナ再構築 `Coerce` を厳禁とし、裸の単一 `A` 値の O(1) 変換には `CoerceScalar(val, from_repr, to_repr)` を用いる（逃避 `BytesBorrowSlice` の O(len) 実体化は別語彙 `MaterializeBytesSlice(base, off, len)` を用いる）。** 表現種別は `Scalar` / `UnboxedValue`（同一 SCC 外の非再帰 1 フィールド `type` 消去・非 `@external` フィールド自動並び替え・単調縮小する拡張 Niche 圧縮含む）/ `MixedUnboxed` / `InlineSSO`（短い `String`/`Bytes`）/ `BoxedHeap` / `OpaqueBoxed` / `UniformClosure`。下位高速化引き渡し判定用の**表現性質述語**を次の 3 つに厳密分離する：<br>• **`TRIVIAL_BITWISE_COPY(ReprId)`**：同一 `ReprId` 間で、RC・`HostPin`・所有権操作（`Dup`/`Drop`）を一切持たず、対象バイト範囲が有効であること（`InlineSSO` は Heap arm に RC を持つため除外、`OpaqueBoxed` も既定除外）。<br>• **`BITWISE_EQ_SAFE(TypeId, EqImplId, ReprId, TargetABI)`**：裸の `ReprId` ではなく **`(TypeId, EqImplId, ReprId, TargetABI)` をキーとする名目＋ABI 述語**。「`TypeId` の全有効値について、意味論上の `Eq`（`EqImplId`）と比較対象バイト列の一致が**双方向に同値**である」と定義する。条件：① `EqImplId` が再帰的にコンパイラ所有または `derive Eq`（ユーザー定義 `impl Eq` を含むニュータイプ消去型 `type Mod7(n: Int)` や `type Ci(b: UInt8)` 等を確実に除外）、② 値によって内容が一意に定まらない**全バイト（初期化済みを含むパディング・`enum` の不活性バリアントペイロード・未使用領域）**、`Float`（NaN / ±0.0）、ヒープポインタ・RC ヘッダを完全除外、③ `OpaqueBoxed` / `InlineSSO` / `MixedUnboxed` は既定拒否（本文バイトのみの正規表現を個別証明した arm のみ別途許可）。<br>• **`ZERO_BIT_VALID(ReprId)`**：純粋に「全 0 バイト列が `ReprId` の有効な正規表現である」という型・表現のみの性質（**「充填値との一致」は含めず**、§2.4 `AllZeroFillConstant` で別途証明する）。 |
| `AllocClassTable` | `AllocationClass { size_class: u32, align: u16, rc_shape: RcShape, non_null: bool }` とターゲット別 `TypeLayout`（残余ニッチ集合 `NicheRange` を単調追跡；枯渇時は明示タグへフォールバック）を `Stage 2.1` で論理型とターゲット ABI のみから確定する。**`DeadButAllocated` 作業リスト用リンク欄を RC ヘッダ／`RcShape` 内に予約し、最小割当サイズはポインタ幅以上とする**。**`Option[Ptr]=null` Niche は `non_null == true` な Emela ヒープ参照のみ**（`@external type` の `void *` には適用禁止）。 |
| `ErrorTable` | 各 `error` 宣言に `ErrorDescriptor { nominal_id, canonical_payload_layout, dup, drop, inspect?, display_name }` を割り当てる（`Option.Missing` を他モジュールの `Missing` と名目区別）。`Cause` と `FailureRecord` が型消去・`Cause.raise` を跨いで保持する。 |
| `ConstTable` | `ConstDef`（`[data.const]`）：`state: Unevaluated \| Evaluating(owner_id) \| Ready(canonical_val, per_repr_cache) \| Failed(defect_record)`（**評価所有者と実行中評価系列を区別**）。多相 `const` は単一の `canonical_val` と `(ConstId, ReprId)` ごとの遅延実体化キャッシュを持ち、RHS を再実行しない。**`EvalConst` 命令＋`ConstEvalPolicy { interrupt: Propagate \| MaskOuter, unwind: Inherit \| Fresh }`** により [emela-lang/spec#154](https://github.com/emela-lang/spec/issues/154) の両結論へ対応する（`Fresh` は `unwind_depth` を退避して 0 にし全異常出口含む終了時に復元；`mask_bound` も同様）。自己参照は独立 `origin: ConstSelfRef(ConstId)` で識別。効果ビットは両結論の和集合（`MAY_INTERRUPT \| UNWIND_SENSITIVE \| MAY_DEFECT \| MAY_DIVERGE`）。<br>**全終了遷移**：① 正常終了 → `Ready`、② 通常 defect → `Failed`、③ `ConstSelfRef` 退出 → 当該退出フレームのみ `Unevaluated`、④ `#154` `Propagate` 中断退出 → `Unevaluated`（または採択仕様に対応する状態）、⑤ launch 終了 → 評価所有者の失効処理。<br>**`StaticConst` 昇格条件**：`effects == 0 && !UNWIND_SENSITIVE && !MAY_INTERRUPT && !HAS_INTERNAL_SUSPEND && !RETURNS_FRESH_ARRAY && ProvenTerminates` に加え、**評価ステップ数・結果サイズ予算（`OptPolicy` 連動、`Dev` は予算 0 で遅延評価）**を満たすこと（超過時は遅延評価へ戻す）。 |
| `FuncTable` | 関数定義・実体化グラフ・層別 SCC 固定点シグネチャ（`ValueSig`［**`RETURNS_FRESH_ARRAY`** 含む］/ `ResSig`［**`BorrowNoEscape`** 含む］/ `MachSig` を各段階で freeze）。直接呼出エントリと、関数値（`E`/`R` 部分型付けの和集合を受け入れ、引数所有権は既定 `Owned`）用の統一クロージャラッパを分離管理する。**`OpaqueBoxed`＋辞書フォールバック境界で多相コンテナ（`Array` / `List` / `Map` / `Set` 等）を扱う場合は `LayoutWitness { stride, align, move, dup, drop, ... }` を渡し、元のコンテナ表現を直接操作する**（O(n) `Coerce` 禁止；適用不可の実体は予算に関わらず強制単相化）。**一般クロージャ呼出規約**：callee がクロージャ自体を消費し、環境 `rc == 1` なら捕捉値を `Move` で取り出す（`RequiresO1Unshared` は捕捉変数にも伝播）。 |
| `SemanticMeta` vs `DebugMeta` | **`SemanticMeta`（消去不可）**：ハンドラ名、`with` 項目/効果名・待機開始順記録 ID・std 公開境界名（`Task.race` 等；`[dyn.defect]` **10 件制限は個々の枯渇の待機一覧のみ**、兄弟失敗や release defect の notes には適用しない）、`const` 名、`@external` 関数名、**`AssertSiteId`（ソース不変部：`expr_text`, `cmp_kind`, `file_path`, `line`, `col`、`[test.assert]` — 位置はテストランナーのみ表示し defect 本文へ混ぜない）**と**実体別 `AssertInstance(AssertSiteId, InstanceId)`（`Show` 解決結果＋辞書経路用 `Option[ShowWitness]`；[emela-lang/spec#152](https://github.com/emela-lang/spec/issues/152) の両結論に対応）**、`dbg` 用名目型/宣言順フィールド名。<br>**`DebugMeta`（消去可・非規範）**：プロファイリング・インライン履歴・**AI 支援向け構造化 Optimization Remarks（§5）**。 |

### 1.2 正確なノードレイアウトとモジュール共用ページ供給器

- **モジュール共用ページ供給器（Shared Page Pool）**：
  - 関数ごとに 6 枚の 16 KiB ページを確保する方式は廃止。小関数はモジュール共用ページから小チャンク（例：256B〜1 KiB）を切り出し、大関数のみ 16〜64 KiB ページを追加確保する。既発行ページの移動・コピーはゼロ。
  - **解放計算量**：関数終了時のページリスト切離しは論理 O(1)、モジュール freelist への返却は O(P_func)（ページ数に比例）、OS 返却はコンパイル終了時に一括。64-bit ホスト向けの仮想アドレス事前予約は同一インデックス API の裏の実装オプションとする。
- **検証済みレイアウト（`#[repr(C)]`・コンパイル時 `size_of` / `align_of` / offset アサート必須）**：
  - **`OpHeader` = 正確に 24 bytes**（`PoolSlice` を入れ子にせず平坦化）：
    ```text
    kind: u16, effects: u16, control: u16, flags: u16   // 0..8
    ops_off: u32, res_off: u32                          // 8..16
    ops_len: u16, res_len: u16                          // 16..20
    aux: u32                                            // 20..24
    ```
    - `flags` ビット：`SPECULATABLE`, `HAS_UNWIND`, **`HAS_FACT`**, `OPS_OVERFLOW`, `RES_OVERFLOW`, `SUSPENDS_OUTWARD`, `HAS_INTERNAL_SUSPEND` 等。**`OpHeader`（24B）・`BindNode`（32B）・`Operand`（4B）は 1 バイトも増やさない**。
  - **`ControlRegionHeader` = 正確に 16 bytes**（領域テーブル側に配置し、24B/32B ホットノード外に分離；`#[repr(C)]`・コンパイル時 `size_of` / `align_of` アサート必須）：
    ```text
    kind: u8, flags: u8 /* HAS_FACT 等 */, pad: u16     // 0..4
    parent: RegionId(u32)                               // 4..8
    entry_block: BlockId(u32), exit_block: BlockId(u32) // 8..16
    ```
  - **関数ヘッダ常設の整合性カウンタ（`emit_facts == false` で `FactTable` が 0 バイト割当のときも常時存在）**：
    ```text
    FuncFactCounters {
      pending_repr: u32, adopted_plan: u32,
      proof_required_lowered_op: u32, live_has_fact: u32
    }
    ```
  - **`FactTable`（`FuncPersistentAux` 内・`OptPolicy.emit_facts == false` 時は 0 書込み／0 バイト割当）**：
    `OpHeader.flags::HAS_FACT` または `ControlRegionHeader.flags::HAS_FACT` が立った `Bind` / 領域のみ適応密度の疎テーブル **`FactTable`** を引く（あるノード／領域に紐付く最後の生存事実・計画が失効［tombstone 化］または除去された時点で、**`HAS_FACT` フラグをクリアし関数ヘッダの `live_has_fact` を減算する**）：
    ```text
    FactTable {
      bind:     SparseMap<BindId, FactBundleId>
      region:   SparseMap<RegionId, FactBundleId>
      rev_fact_deps: SparseMap<FactId, Slice<FactId>>  // 前提事実から依存する事実への逆引き
      rev_deps: SparseMap<FactDepKey, Slice<FactId>>   // dep_ver 更新・逆引き開始は O(1)；k 件失効＋e 辺解除は O(k + e)（直接削除ハンドル時、スライス再構築は別計上）
      dep_ver:  SparseMap<FactDepKey, u32>             // 追跡対象キーの単調バージョン番号
    }
    FactDepKey = BindId | RegionId | BlockId | LoweredOpId | ValueId | GuardToken
               | AllocId | ReprId | AliasEpoch /* Stage 3+ 限定 */ | CallSummaryId | DeclId
    FactBundle {
      facts: Slice<FactId>
      plan:  Option<PlanId>
    }
    ```
    - **`FactTable.empty`** とは「生存中の `Valid` 事実・`FactBundle`・`FastPathPlan` が 0 件（未割当または tombstone のみ）」を指す。
  - **事実ストレージの寿命（SCC 解放・複数呼出元 `RetainedInlineAux` 共有）**：
    - 関数ローカルの `FactTable` / `FactBundle` / `FactContract` / `FastPathPlan` / 消費済み証明は Stage 1〜3 を貫通して **SCC 完了時に即座に解放される関数／SCC 単位の `FuncPersistentAux`** に格納する（層解放を跨いでも宙吊りゼロ・全関数累積ゼロ）。
    - クロス SCC インライン用に保持する関数本体 `F` は、依存閉包（関連する `FactBundle` / `FactContract` / `ProvenanceId`）ごと専用の **`RetainedInlineAux(F)`** へ昇格する。**複数呼出元 SCC から参照される場合、Phase A で確定した最終利用呼出元 SCC `last_caller_scc(F)` まで共有保持し、`last_caller_scc(F)` の完了直後に解放する。** インライン展開時は `FactBundle` / `FactContract` を呼出元の `FuncPersistentAux` へ複製し、内部 ID を一括写像する。
  - **`OPS_OVERFLOW` / `RES_OVERFLOW` の単一判定点と `aux` 衝突解消**：`Call` 等が `aux` を呼出先 ID 等に使うため、オーバーフロー時は `aux` を一切使わない。`OPS_OVERFLOW`（または `RES_OVERFLOW`）が立った場合、**`ops_off`（または `res_off`）自体を専用大スライス表の添字として読み替える**（`ops_len >= 65535` またはページ容量超の判定点をこの 1 つの仕組みに統一）。
  - **共通スライス取得 API と境界テスト**：通常スライス・大スライスの取得を単一デコーダ API へ統一し、`65534 / 65535 / 65536`、ページ容量前後、および **`ops`・`res` 両側同時 overflow** を境界テストに固定する。
  - `effects`（`u16`）および `control`（`u16`）は「該当効果／集合が空でない」ビットのみを保持し、具体的な `StorageSet` / `loop_set` は疎テーブルに置く。
  - **`BindNode` = 正確に 32 bytes**：`prev: u32`, `next: u32`, `op: OpHeader(24B)`。**チャンク先頭を 32B アライメント**することで 64B キャッシュライン跨ぎを防ぎ、1 ラインに 2 ノード収める。
  - **`Operand` = 4 bytes**：`val: ValueId(28bit, 上限 268,435,455 超過時は明示的コンパイル診断)` ＋ `mode: UseMode(4bit: Unassigned | Copy | Borrow | Move | UniqueMove | Hole | 拡張余白)`。
  - **ページ境界・検査付きオフセット**：1 ページ以下の小スライスでも現在ページの残容量に収まらない場合は次ページへ進める。全プール（`operand_pool` / `result_pool` / `unwind_args`）のオフセット加算は 64-bit または検査付き加算で行い、ID・オフセット・ページ数上限超過時は明示的コンパイル診断を出す。
- **ID・テーブル・順序管理の契約**：
  - ホット構造体は生 `u32` インデックスのみ（デバッグ検証ビルドのみ世代テーブルで stale 検査）。
  - **層別 `AuxArena` 分離**：`PersistentAux`（モジュール共有）/ **`FuncPersistentAux`（Stage 1〜3 生存・SCC 完了解放）** / **`RetainedInlineAux`（`last_caller_scc(F)` まで共有保持）** / `PolyAux` / `ValueAux` / `ResAux` / `MachAux`。**後層から前層 `Aux` への参照を禁止**し、跨ぐ必要のあるデータは `FuncPersistentAux`（または `RetainedInlineAux`）もしくは現層へ昇格する。層解放直前にデバッグ検証を行う。
  - **cleanup pad 連鎖化 ＋ 共有 `unwind_args` の不変（CoW）化**：
    - `pad_i` が直近所有値 `s_i` を解放して `pad_{i-1}` へ進む**連鎖構造**を既定とし、§2.1 の支配規則で直接参照できる値は `unwind_args` に載せない（逐次定義 `s_1..s_n` での O(n²) 爆発を回避）。
    - `unwind_args` は `operand_pool` 上に格納し、**共有スライスは不変（immutable）**とする。書換え時は copy-on-write（または `(ValueId, UseMode)` 確定後に再 intern）とし、他辺の `ValueId` / `UseMode` を破壊させない。
  - **`HAS_UNWIND`＋適応密度**：`flags::HAS_UNWIND` が立っている `Bind` のみ `UnwindEdgeTable` を引く。`SparseMap` ↔ 密 `IndexVec` の切替は**一方向昇格またはヒステリシス**（例：25% 超で密化／10% 未満で疎化）とし、再構築はバッチ単位に限定する。
  - **`ord` と支配木**：`ord: IndexVec<BindId, u32>` はブロック内前後判定専用。パスは「一括挿入フェーズ」と「順序照会フェーズ」を分離して変更ブロックだけ 1 回再採番する。ブロック間は論理 CFG の支配木で判定する。
  - **1→N / 1→0 展開（2 ステップ・不変スライス共有維持・型付き射影写像）**：① 全参照 ID（ブロック引数・後方辺・`UnwindEdge`・`Terminator`・**`guard` 証拠トークン**・**`BytesBorrowSlice`**・**`AssertInstance`**・**`FactTable`（`BindId` / `RegionId` / `BlockId` / `BodyId` / `LoweredOpId` / `ValueId` / `GuardToken` / `AllocId`［再証明時は現行 IR から再導出］ / `ProvenanceId` / `ReprId` / `AliasEpoch`［Stage 3+ 限定］ / `CallSummaryId` / `DeclId` / `FactId`・`FactBundleId`）**・`HostPin`・`ResSig`）の展開写像を事前確定する（`Invalidated` 事実は軽量 tombstone 化して全生存参照列から除去し、`Adopted` 後の `FastPathPlan` も削除済み ID を保持しないため参照切れゼロ）。**1→N 展開は型付き射影写像**（例：`InlineSSO` が `(tag, payload, len)` へ展開された場合、本文バイト事実は `(payload, len)` へ射影し `tag` への機械置換を禁止する）、**1→0 展開（ZST）**はバイトバッファ証明を消去または ZST 論理長規則で再証明し、写像不能な依存はフェイルクローズで tombstone 化する → ② 旧スライス→新スライス対応表で共有を維持しながら新プールへ 1 回で実データを書き出し、全疎テーブル（`rev_deps` / `dep_ver` 含む）を同時更新・検証後に旧プール破棄（RC 挿入で後続追加される辺は CoW 増分として別記し、実データ再構築を伴わない）。
  - **任意の RC 後線形化・`FlattenRegion`**：実施する場合は `BindId` / `RegionId` / `BlockId` / `LoweredOpId` 写像を保持し、全疎テーブル（`UnwindEdge`/`MemAttrs`/`AssertSite`/**`FactTable`［`bind`/`region`/`rev_deps`/`dep_ver`］**＋関数ヘッダの `FuncFactCounters`/`ord`）および消費済み高速化命令の必須 `FactId` 参照を原子的に張り替える（写像不能時は tombstone 化）。

---

## 2. 論理 CFG 支配・完了モデル・ファイバ状態・起動状態・効果格子

### 2.1 論理 `invoke` CFG と「正常完了点」支配関係（最重要不変条件）

- 物理ブロックは直列 `BindNode` 列のまま維持しつつ、**`ExitSet(op) \ {Normal} != ∅` なすべての `Bind` を解析上は論理的な `invoke` 終端として扱う**。
- **支配の定義**：`Bind b` の出力 `res(b)` は `b` の**正常完了点（`b` の直後の正常継続辺）**でのみ定義される。ある使用点 `u` を `res(b)` が支配するのは、`b` の正常完了点が論理 CFG 上で `u` を支配するときに限る。
- **landing pad の参照制約**：`UnwindEdge(b) → P` を通って到達する landing pad `P` は、`b` の結果 `res(b)` も `b` より後の同一ブロック内定義も参照できない。`P` が使えるのは「`P` に入る全辺の発生元より前に正常完了した値」と「各辺の `unwind_args` が渡す `P` のブロック引数」のみ。
- **全関数の暗黙 `propagate_pad`（連鎖 cleanup pad）**：`Protect`/`Escape`/`Attempt` を持たない関数にも暗黙のルート異常出口 `propagate_pad` を設け、所有値が生存するすべての `ExitSet \ {Normal}` 命令に連鎖 `UnwindEdge` を張る（`EMELA_LEAK_CHECK` 準拠）。`Owned` 引数は異常終了時も callee が消費し、`Borrow` 引数は caller の `UnwindEdge` で解放する。
- **`Escape` の転送**：`Fail` に対し上から順に腕を試し、タグ・パターン不一致またはガードが偽なら次へ進む。どの腕も選ばれなければ元の失敗記録を保ち、必要な cleanup を経て外側へ伝播する（07-errors.md L86–87、[dyn.error]）。
- **構造化出口向けの `DemoteUnwindArgs`（並列コピー規定）**：landing pad は構造化領域（`Function`/`Protect`/`Escape`/`Attempt`/`WithGroup`/`TasksGroup`/`BackgroundGroup`/`Loop`）の属性に限定する。JS・WASM 非中断・C11 非中断出口では `unwind_args` を可変ローカルへの書戻しへ降下させ、`P(x, y) ← (y, x)` のような循環代入では**一時変数を用いた並列コピー**を必須化する。

### 2.2 唯一の `Completion`・`FailureRecord`・`FiberState`・`LaunchState`

```text
FailureRecord {
  primary: TypedError(ErrorTagId, payload, ErrorDescriptor)
         | Defect(origin: Panic | Assert(AssertSiteId) | Trap | Exhaustion
                        | ConstSelfRef(ConstId) | Host, msg)
  notes:   OrderedNotes
  // [dyn.defect] 最大 10 件＋残数カウントは「個々の枯渇の待機一覧」のみに適用。
  // 兄弟タスク失敗 notes・release defect notes は上限で切り捨てない。
}

InterruptReason = Outer | GroupClose | Exhaustion
  // Exhaustion（局所枯渇閉鎖）は mask_bound（#153 の All を含む）を貫通する
  // （[task.interrupt] L167・L170、[dyn.suspend] L61）。

Completion =
    Normal(vals)
  | Fail(FailureRecord, target_boundary?)     // notes 保持（[task.group], [target.js.outcome]）
  | Defect(FailureRecord, target_boundary?)
  | Break(loop_id)                            // source `for` break（0 値）。内部 Loop 値脱出は Yield
  | Interrupt(target_scope_id, reason: InterruptReason)
      // target_scope_id は動的インスタンス ID
  | ReleaseCutOff(exhausted_with_id, target_release, resume_cleanup_cursor)
      // 枯渇 with 内の待機 release 打ち切り（Tasks/Background/Generator 除外）。
      // 元の deadlock defect を保持したまま外側 cleanup cursor へ進み、Exit.attempt に誤捕捉させない。
  | LaunchUnwind(reason)
      // 起動全体の中断巻き戻し（全ファイバ中断・release 実行；stdout 出力抑止は StdoutBrokenPipe のみ）。

WaitAnswer =
    Pending
  | Answered(Normal(val, tok) | Fail(FailureRecord) | Defect(FailureRecord))
  | Cancelled
  | Consumed

FiberState {
  pending_interrupts: OrderedSet<(DynamicScopeId, InterruptReason)>
  mask_bound:         None | Scope(DynamicScopeId) | All
      // 入れ子 release は進入時に前の mask_bound を Frame へ退避し退出時に復元。
      // `All` は emela-lang/spec#153 の全保留結論に対応（Exhaustion は All も貫通）。
  unwind_depth:       u32   // > 0 の間 Exit.attempt は Die を捕捉しない（[task.cause]）。
                            // release 内で開始した子ファイバは 0 で開始。
  wait_slot:          WaitAnswer  // 再開時は Answered 処理を中断検査より常に優先（[task.interrupt]）
}
```

**`LaunchState` と終了種別の対応表**：

| 種別 | 具体例 | 巻き戻し・出力・終了コード |
|---|---|---|
| `LaunchUnwind(StdoutBrokenPipe)` | stdout 切断書込（`[api.std.process]` L691、**Native & JS 対象、WASM は `[target.wasm.output]` L14 によりドロップで対象外**） | 書込ファイバと全ファイバを中断・release 実行・以降の stdout 出力抑止・stderr 無出力・**exit 141**。既存 defect より優先する。 |
| `ProcessAbort(ExportReentrant)` | Native 実行中 launch への `@export` 再入（`[target.native.export]`） | 巻き戻しなし・stderr に defect 文出力・**exit 101**。 |
| `ProcessAbort(HostApiViolation)` | `emela.h` 誤ハンドル／スレッド外呼出／**Emela 実行中（外部関数本体・`em_on_cancel`）の `em_run_ready` 呼出**（`[ext.c-host]` L190–193） | 巻き戻しなし・stderr に `emela: ...` 出力・abort。（**注**：timer / readable / writable コールバック内の `em_run_ready` 入れ子は合法） |
| `ProcessAbort(Signal(n))` | OS シグナルによる強制終了 | 巻き戻しなし・**128 + n**。 |
| `LaunchDefect(HostTaskLateDoubleComplete \| JsHostAsyncException)` | 別スレッド／コールバックでの後日二重完了（`[ext.c-host]` L173、`[cmd.test.outcome]`）、または JS の外部関数呼出し外で発生したホスト例外（呼出しが戻った後のタイマーコールバック内等を含む、`[ext.exception]` L138） | **全ファイバを巻き戻して `release` を実行**（各ファイバへは `LaunchUnwind(HostDefect)` で配送し、stdout 出力は抑止しない、`[dyn.with]` L23–26）した上で、launch 全体の defect とする（同期二重完了はその呼出の defect）。**`main` は stderr＋exit 101、`emela test` は当該テストの defect として報告し後続テストを継続**。 |

- **`em_run_ready` 呼出し文脈表（`[ext.c-host]` L190–193、`[target.native.event-loop]` L71–72）**：

  | 呼出し文脈 | 動作 |
  |---|---|
  | timer / readable / writable callback 内 | **入れ子再入を許可**（ready キューと launch 終了状態を共有） |
  | launch 終了後・未開始 | `false` を返す |
  | Emela 実行中・外部関数本体・`em_on_cancel` 内 | `ProcessAbort(HostApiViolation)` |
  | ランタイム外スレッド | `ProcessAbort(HostApiViolation)` |

- **統一異常辺生成規則**：**`ExitSet(op) \ {Normal} != ∅`**（`Fail`/`Defect`/`Break`/`Interrupt`/`ReleaseCutOff`/`LaunchUnwind` すべて）に該当する全命令へ cleanup / 連鎖 `UnwindEdge` を必須化する。
- **`release` 状態機械**：`NotEntered → Running → { Completed | Defected | CutOff | InterruptedByJoin | LaunchUnwind }`。全中断点・`join`・トラップ点に `release_abort_pad` を接続して所有値を漏れなく解放する。

### 2.3 効果・中断・制御・投機性の 4 軸 ＋ `guard` 証拠トークン ＋ 整数演算契約

| 軸 | 項目 | 意味と SPEC 根拠 |
|---|---|---|
| **`EffectBits`** | `MAY_FAIL`, `MAY_DEFECT`, `MAY_DIVERGE`, `MAY_INTERRUPT`, `READS_MUT`, `WRITES_MUT`, `HOST_IO`, `UNWIND_SENSITIVE`, `MAY_LAUNCH_UNWIND` | `MAY_DEFECT` と `MAY_DIVERGE` を独立管理。`MAY_INTERRUPT` は保留中断が発火し得る全命令・関数（`HAS_INTERNAL_SUSPEND` 含む）に付与。`pure @external` は既定で `MAY_DEFECT \| MAY_DIVERGE`。`READS_MUT`/`WRITES_MUT` の具体的な `StorageSet` は疎テーブル管理。`TestClock.sleep` には `READS_MUT \| WRITES_MUT(State[Instant])` を明示。 |
| **`SuspendKind`** | `SUSPENDS_OUTWARD`, `HAS_INTERNAL_SUSPEND` | `RunNested(scheduler_scope)` は `Immediate` 関数および `Immediate` な `with` 境界に付与（インライン化でも保持）。スケジューラ範囲ごとに実行可能集合と `TestClock` 単調進行・同時刻 FIFO・`sleep(0)` 非進行を管理。 |
| **`ControlSummary`** | `NORMAL_FALL_THROUGH`, `MAY_BREAK`, `MAY_RETURN` | `Break` を含む `If` 等の非局所脱出を明示。**正常完了保証**は `NORMAL_FALL_THROUGH` と厳密に区別し、**`ExitSet == {Normal} && !MAY_DIVERGE`** と定義する。 |
| **`SPECULATABLE`（`flags`）＋ `guard` 証拠トークン** | 事前条件付き命令の経路証明と投機移動禁止 | 旧 Bool 値 `guard: ValueId` を廃止。**`guard` は `Guard(cond)` 命令の正常完了結果、または `If`/`Switch` 分岐先ブロックの引数のみが生成できる証拠トークン**（複数証拠の束ね可）。対象オペランド・述語・有効領域（必要ならメモリバージョン）を保持し、使用点を厳密に支配しなければならず、支配範囲外への LICM・`Select` 化・SIMD if 変換を禁止する。 |

**整数演算・シフトの完全契約テーブル（`[target.number]` L20–28, `[api.int]` L150–158, `[api.int64]`, `[fn.operator]` L181）**：

| 命令 | 事前条件 / 意味論 | 降下先 |
|---|---|---|
| `SignedDiv(a, b)` | 符号付き専用（`Int`/`Int64`）。`b == 0` → Defect、`a == MIN && b == -1` → `MIN`（wrap）、それ以外 → 符号付き除算 | ガード未証明時の標準形 |
| `SignedRem(a, b)` | 符号付き専用（`Int`/`Int64`）。`b == 0` → Defect、`a == MIN && b == -1` → `0`、それ以外 → 符号付き剰余 | ガード未証明時の標準形 |
| `DivNonZero(a, b, guard)` | 符号付き専用。`guard` が `b != 0` のみ証明。`a == MIN && b == -1` の wrap 分岐を必ず保持 | C11 / WASM `div_s` の trap・UB 回避 |
| `DivUnchecked(a, b, guard)` | 符号付き専用。`guard` が **`b != 0 && !(a == MIN && b == -1)`** を両方証明しているときのみ合法 | 裸の符号付き除算命令 |
| `UnsignedDiv(a, b)` | 符号なし専用（`UInt8`/`UInt`/`UInt64`）。`b == 0` → Defect、それ以外 → 符号なし除算（`MIN / -1` wrap 規則なし） | ガード未証明時の標準形 |
| `UnsignedRem(a, b)` | 符号なし専用（`UInt8`/`UInt`/`UInt64`）。`b == 0` → Defect、それ以外 → 符号なし剰余 | ガード未証明時の標準形 |
| `UnsignedDivUnchecked(a, b, guard)` / `UnsignedRemUnchecked(a, b, guard)` | 符号なし専用。`guard` が **`b != 0`** を証明しているときのみ合法 | 裸の符号なし除算・剰余命令 |
| `ShiftChecked(kind, x, s)` | `kind = Left \| ArithRight \| LogicalRight`。`s < 0` → Defect、`s >= width` → `0`（`Left` / `LogicalRight`）または `0/-1`（`ArithRight`）、`0 <= s < width` → `ShiftInRange(kind, x, s, guard)`。`shift_right` は符号付き型（`Int`/`Int64`）で `ArithRight`、符号なし型（`UInt8`/`UInt`/`UInt64`）で `LogicalRight`。**`Int.shift_right_unsigned` / `Int64.shift_right_unsigned` は常に `LogicalRight` とし、結果を同幅の符号付き値として解釈する**（`[api.int]` L151–158、`[api.int64]` L171–172、`[fn.operator]` L183–184） | ガード未証明時の標準形 |
| `ShiftInRange(kind, x, s, guard)` | `kind = Left \| ArithRight \| LogicalRight`。`guard` が **`0 <= s < width`** を証明しているときのみ合法（結果符号は上記 `ShiftChecked` と同一） | 幅明示シフト命令 |

**操作別最適化許可条件**：
- **DCE**：`ExitSet == {Normal} && effects == 0 && !SUSPENDS_OUTWARD && !HAS_INTERNAL_SUSPEND`。
- **支配ベース CSE / GVN**：
  - 非可変読み取り＋**非割当命令**のみ（`!READS_MUT && !WRITES_MUT && !HOST_IO && !UNWIND_SENSITIVE && !MAY_INTERRUPT && !SUSPENDS_*`）：**第 1 評価の正常完了点が第 2 評価を厳密に支配**するときのみ許可。
  - **配列の新規割当（タプル・レコード・enum・`List`・クロージャ環境等に収めて返す場合も推移的に含む `RETURNS_FRESH_ARRAY` な命令・呼出し、およびソース上の `Array.set` O(1) 義務に到達する構築）は CSE / GVN / LICM / `StaticConst` など実体を共有させる全変換の対象外**（`[api.std.array]` L435）。
  - 可変読み取り（`READS_MUT(S)`）：**`MemorySSA`（`StorageId` ごとの `MemoryVersion`）導入までは CSE 禁止**。
- **LICM**：
  - 共通必須条件：**`LoopInvariantOperands && NoLoopCarriedMemoryDependence && PreservesDynamicAllocationFreshness && PreservesO1Obligations && PreservesEvaluationMultiplicity`**（`PreservesEvaluationMultiplicity` は「**観測可能な効果および新規割当の動的実行回数を変えない**」を意味し、純粋・非割当な LICM は妨げない）。
  - `MemorySSA` 導入前は `READS_MUT` の LICM を保守的に禁止する。また `!RETURNS_FRESH_ARRAY` かつ非投機 LICM でも `WRITES_MUT` / `HOST_IO` / 中断 / fresh allocation の動的実行回数を変えてはならない。
  - 投機的巻き上げ：上記共通条件 ＋ `SPECULATABLE && ExitSet == {Normal} && effects == 0 && 非中断`。
  - 必ず最初に実行される入口位置への非投機巻き上げ：上記共通条件 ＋ 先行する `MAY_DEFECT | MAY_DIVERGE | MAY_FAIL | MAY_INTERRUPT | WRITES_MUT | HOST_IO | Break` を一切越えず、かつ **`Attempt` / `Escape` / `Protect` / cleanup 捕捉境界および `UnwindEdge` の同値性を破らない**場合に限定。同一反復内でも、`WRITES_MUT` を先行する `READS_MUT` より前に移動してはならない（WAR）。
- **`PureNoInterruptRegion(region)`**：任意の構造化領域について、領域全体（入れ子を含む）が §2.4 の純粋性・非中断条件を満たすか判定する。ループへの適用時はループ全体を対象とする。
- **Opt-In コレクション融合**（順序交換条件と評価回数/短絡省略条件を厳密分離、`VerifiedStdContract` 必須）：
  - **順序交換のみ**：交差する関数のうち、少なくとも片側（前段すべて、または後段すべて）が `ExitSet == {Normal} && effects == 0 && !MAY_DIVERGE` を満たし、かつ `Array.set` O(1) 義務を損なわないこと。
  - **評価回数変更・短絡打切り**（`any` / `all` / `find` / `find_index` / `zip` 等）：省略・複製され得る処理（例：未消費要素が残る前段 `map`）**自身**が `ExitSet == {Normal} && effects == 0 && !MAY_DIVERGE` を満たすこと（証明できなければ融合しない、`[dyn.order]` L7–10）。
- **裸 ABI（`BareABI`）**：`escaping_exit_set ⊆ {Normal}` が**すべての動的文脈（`unwind_depth > 0`・`pending_interrupts != ∅` を含む）**で成立するときのみ。`UNWIND_SENSITIVE` な関数は保守的 ABI または通常用／巻き戻し用の 2 クローンに分ける。

### 2.4 Lowering と最適化の厳密分離 ＆ 上位→下位ダイレクト引き渡し（Zero-Loss Downward Handoff）

下位レイヤーが低水準ループやポインタ列から上位の意図を推測・再発見する手間と情報消失を解消しつつ、**必須 Lowering と任意最適化の境界を完全に分離**する。物理サイズは `OpHeader.flags::HAS_FACT` / `ControlRegionHeader.flags::HAS_FACT` ＋ 疎テーブル `FactTable` ＋ `FuncPersistentAux` 格納により **24B / 32B / 4B を一切増やさない**。

#### (0) 事実の 3 分類・Delayed Lowering・標準宣言認識の共通前提

| 分類 | 格納先・ON/OFF 可否 | 含まれる項目 |
|---|---|---|
| **① SPEC MUST 契約** | 必須メタデータ・必須 Lowering 側（**`FactTable` に混ぜない・`Dev` 含む全プリセット常時必須**） | `RequiresO1Unshared`、`RETURNS_FRESH_ARRAY`、`HostPin`、自己末尾再帰 `Loop` 化、使用時の `guard` 証拠トークン、`AssertSiteId`/`AssertInstance`、`LayoutWitness`（全多相コンテナ）、`SemanticMeta`、`WithGroup`/`TasksGroup`/`BackgroundGroup`/`GeneratorMachine` 制御境界、**および `count = max(0, count)`・`checked_mul(element_count, stride)`・容量包含検査・空長時のポインタ形成禁止／空長ガードの実行そのもの** |
| **② 構造由来の `VerifiedFact`（O(1) 採取）** | 任意 ON/OFF 可能な `FactTable`（`OptPolicy.emit_facts == false` 時は 0 書込み） | §2.4(1) 表で生成由来が `Structural` の全事実（`VerifiedStdContract`、`KernelOrigin`、`FreshOutputAlloc`［① `RETURNS_FRESH_ARRAY` 由来］、`FreshBufferAlloc`、`ShortCircuitOrder` 等） |
| **③ 解析／表現由来の `VerifiedFact`** | 任意 ON/OFF 可能な `FactTable`（`OptPolicy.emit_facts == false` 時は 0 書込み） | §2.4(1) 表で生成由来が `Analysis`（範囲・BCE・`State` 昇格・エイリアス）または `ReprMaterialized`（Stage 1 JS 表現確定直後／Stage 2.1 `Repr` 確定直後に生成）の全事実 |

- **Delayed Lowering ＋ `FactHarvest` ＋ `emit_facts: bool` 契約**：
  - 各 Stage では「高水準語彙（解決済み `core`/`std` 演算・連結列等）を保ったまま任意最適化フェーズを実行 → その後で必須 Lowering」の順を維持する。
  - 最適化 ON 時（`OptPolicy.emit_facts == true`）のみ、Lowering 直前の **`FactHarvest`** パス（Stage 1.4b）、解析後 2 回目付与パス（Stage 1.8b）、および **表現依存実体化ステップ（JS 表現確定直後・Stage 2.1a）** が `FactTable` を埋める。**Stage 1 では `ReprId`/`stride`/`alignment`/`AllocId` を仮埋めせず、要素数・論理添字・`guard` トークン・論理割当由来のみを `stage_scope: NeedsRepr` の未確定事実として記録する。**
  - `for` 展開（Stage 1.8a）など「必須 Lowering 自体が構造上タダで知っている事実」のみ、必須 Lowering へ **`emit_facts: bool`**（`OptPolicy` 由来）を渡し、`false` 時は `FactTable` 0 書込み、`true` 時のみその場で O(1) 出力する。
- **「最適化 OFF ＝ `FactTable` 空 ＝ `canonical` 降下」への統一**：
  - 必須 Lowering 自体は最適化 ON/OFF フラグを参照せず、**「`Valid` かつ `Adopted`（全必須証明が `Proved`）な `FastPathPlan` が存在すれば高速経路、存在しなければ（最適化 OFF 時・失効時・`Unknown`・`OptPolicy` 不採用すべて同一経路で）`canonical` 降下」**のみを行う（Stage 2.2 以降の降格は所有権同一のスカラーループ）。
- **標準宣言認識の共通前提（`EMELA_LIB_DIR` 差し替え安全）**：
  - 現行 SPEC 上、`Array.map` / `Array.repeat` / `Bytes.append` / `String.concat` / `Json.decode` 等の多くは **Emela 実装**であり、`EMELA_LIB_DIR`（`[cmd.lib-dir]` L234–240）により core / std ソースが差し替え可能である。
  - **解決済み標準宣言 ID ＋ 検証済み演算契約（`VerifiedStdContract`）**を、**Stage 1.4b `FactHarvest`・Stage 1.5 `String`/`Bytes` 連結融合・Stage 1.7 コレクション融合＆`Json.decode` 直接読込・直接 intrinsic 化を含むすべての標準演算置換の共通前提**とする。差し替え本体が契約を満たすことを検証できない場合は置換・計画付与を一切行わず通常経路で実行し、差し替え本体の変更時は依存証明も即 tombstone 化する（`@intrinsic` は引き続き固有の組込境界で識別する）。

#### (1) `VerifiedFact`（全 17 `FactKind`・生成由来軸分離）と有限・決定可能な局所証明規則

```text
FactContract =
    Valid {
      apply_site:   SiteId                    // 対象 BindId / RegionId / LoweredOpId
      scope_region: RegionId                  // 命題が成立する有効領域
      stage_scope:  ValueOnly | NeedsRepr | ReprReady | MachineOnly
        // NeedsRepr = Stage 1 未確定（PendingBufferRange 等の未確定ペイロードを保持、仮埋め禁止）
        // ReprReady = JS 表現確定直後 / Stage 2.1a で実体化成功、または Stage 2.1b 以降に新規生成された表現確定済み事実
        // MachineOnly = Stage 3 の AliasEpoch 等に依存する機械層事実
      provenance:   ProvenanceId              // ソース側不変識別子（宣言 ID・ソース span・パス種別のみ；IR ID 非保持）
      deps:         FactDepSet                // FactDepKey 集合（AliasEpoch は Stage 3+ 限定）
      dep_versions: Slice<(FactDepKey, u32)>  // FactTable.dep_ver と照合する依存バージョン
      depends_on_facts: Slice<FactId>          // 生存する前提事実への辺。自己参照を含む循環は禁止
      predicate:    FactKind
      payload:      FactPayload               // PendingBufferRange（NeedsRepr 時）/ BufferRange（ReprReady 時）・縮小種別等
    }
  | Invalidated {                             // 軽量 tombstone：生きた IR ID を一切保持しない
      reason_code:  ReasonCode
      provenance:   ProvenanceId              // 削除され得る IR ID を含まないソース側不変メタデータ識別子のみ
    }
```

| `FactKind` | 生成由来 | 有限・決定可能な局所証明規則（これ以外・予算超過は `Unknown`） |
|---|---|---|
| **`KernelOrigin(origin)`** | `Structural` | `origin = VerifiedStdContract(decl_id, contract_id) \| SourceLoop(RegionId)`（利用者記述 `loop` 式・自己末尾再帰・将来採用時の `StructuredFor` は `SourceLoop(RegionId)`） |
| **`VerifiedStdContract(decl_id, contract_id)`** | `Structural` | 解決済み標準宣言 ID（`EMELA_LIB_DIR` 差し替え考慮）が対象演算契約を満たすと検証済みであること |
| **`FreshOutputAlloc(alloc_id)`** | `Structural` | **配列専用**：① の `RETURNS_FRESH_ARRAY` に基づく支配された新規配列割当であり、入力との `Reuse` 共有や逃避別名が介入していないこと |
| **`FreshBufferAlloc(alloc_id)`** | `Structural` | **非配列バッファ専用（`Bytes` / `String`）**：支配された新規バッファ割当であり、入力バッファとの共有・別名書込がないこと |
| **`UniqueInPlaceOutput(array_phi)`** | `Analysis` *(Stage 2.5 後)* | ループ進入前に `EnsureUnique` が 1 回完了してループを支配し、全反復で同一 backing バッファをその場更新し、更新後の旧版参照が存在せず、同一バッファ上の全読み書きが同一アフィン添字式（単射 `step != 0`、単一 `restrict` ポインタ由来）に限られること |
| **`ShortCircuitOrder(exit_site)`** | `Structural` | 最初の一致・評価打切り位置と未評価要素の非投機性が元演算契約と一致すること |
| **`AffineTripCount(start, len_or_upper, step, width, non_wrap, iv_set)`** | `Structural` / `Analysis` | 正規化された帰納変数集合 `iv_set`、単調終了条件、定数 step、算術幅、非 wrap 証明（`for` 展開時は `Structural`、`loop` 解析時は `Analysis`；`OrderedScan` では最大反復数） |
| **`InBoundsAccess(guard_token, buffer_range)`** | `Analysis` | `guard_token` が対象アクセスを正常完了点支配し、バッファ長・アクセス幅・`byte_offset`・`byte_length` の包含が一致すること |
| **`CheckedBufferRange(buffer_range)`** | `Structural` / `Analysis` | ① 必須検査の結果記録：**`live(allocation_identity) && 0 <= byte_offset <= accessible_capacity && byte_length <= accessible_capacity - byte_offset && byte_length == checked_mul(element_count, stride)`**（`element_count = max(0, count)`）に加え、**実アクセス長と証明対象長の一致・読書き権限（`access_mode`）・アラインメント・SSO 本文範囲整合・空長時のポインタ形成禁止（`NULL + offset` 禁止）** |
| **`DisjointBuffers(dst_range, src_ranges)`** | `Analysis` | 異なる生存 `AllocId`（例：支配する新規割当と入力）、または同一 `AllocId` 内の非交差定数アフィンバイト区間のみ（**単なる論理 `ValueId` 相違は不可**） |
| **`NoLoopCarriedMemoryDep(region)`** | `Analysis` | ループ内の全ロード／ストア、捕捉値、呼出要約、および**暗黙 RC アクセス**を含めた有限のメモリ依存検査で反復間依存がないこと |
| **`NoLoopCarriedSsaDep(region, allowed_iv_set, allowed_unique_array_phi?, allowed_acc_phi?)`** | `Analysis` | `State→SSA` 昇格後の phi 依存を含め、**`AffineTripCount` 証明済みの帰納変数集合 `allowed_iv_set`（例：`i = phi(0, i + 1)`）・`UniqueInPlaceOutput` 証明済みの `allowed_unique_array_phi`・および `allowed_acc_phi`** 以外に反復間 SSA データ依存がないこと（要素間依存は引き続き `NoLoopCarriedMemoryDep` で拒否） |
| **`ReductionShape(kind, op, init, acc_phi)`** | `Analysis` | **`ReassociableReduction` 正規形**：`acc_next = op(acc, g(i, input, invariant_captures))`。`op` は同一幅の単一・同種演算 **`WrappingIntAdd \| BitAnd \| BitOr \| BitXor`** の有限許可リスト（混在禁止）。**`g` およびループ内制御条件は `acc` に一切依存せず、ループ内での `acc` の使用はこの単一縮約のみ**。初期値 `init` は全体で 1 回のみ適用、部分縮約レーンは対応する単位元（`WrappingIntAdd`/`BitOr`/`BitXor`=`0`、`BitAnd`=`~0`）から開始、空入力は `init` を返す。満たさないものはすべて `CustomOrdered`（Float は **`StrictBinary64Ordered`**）として `OrderedFold` へ降格する |
| **`PureNoInterruptRegion(region)`** | `Analysis` | `ExitSet(body) == {Normal} && effects(body) == 0 && !SUSPENDS_OUTWARD && !HAS_INTERNAL_SUSPEND`、かつ**対象領域全体（§2.3）に `InterruptPoint` を含まない**こと |
| **`ByteEqualityPredicate(pred, needle, range)`** | `Structural` / `Analysis` | 元述語が副作用・異常・中断・発散のない単一バイト等値 `x == needle`（`needle` ループ不変、`0..=255` または `String` 非空 ASCII `0..=127`）と同値であること（ビット演算等の非等値述語を拒否） |
| **`ReprPropertyProof(prop)`** | `ReprMaterialized` | `TRIVIAL_BITWISE_COPY(ReprId)` / `BITWISE_EQ_SAFE(TypeId, EqImplId, ReprId, TargetABI)` / `ZERO_BIT_VALID(ReprId)` のいずれかが §1.1 定義を満たすこと（**Stage 1 JS 表現確定直後／Stage 2.1 直後に `emit_facts == true` 時のみ生成**） |
| **`AllZeroFillConstant(const_val, repr)`** | `ReprMaterialized` | 充填値がコンパイル時定数かつ `repr` での**正規化格納ビット列が全 0** であること（Emela `==` による照合は禁止；`-0.0` や `Option[Bool]::None` を除外。**JS 表現確定直後／Stage 2.1 直後に `emit_facts == true` 時のみ生成**） |

#### (2) `FastPathPlan` 状態別ペイロード・共通 `BufferRange`・意味論同値性契約

```text
AdoptionPoint =
    JsExit            // Stage 1 JS 出口での PendingRepr 解消
  | ResourcePreFreeze // Stage 2.1b での PendingRepr 解消
  | ResourcePostRC    // Stage 2.7 (Core.SIMD) 補助経路の後段直接採用
  | MachineOutline    // Stage 3 (C11KernelOutline) 補助経路の後段直接採用

FastPathPlanState =
    PendingRepr { body_slot: Option<BodyId>, canonical_fallback: BlockOrCalleeId }
  | Adopted     { point: AdoptionPoint, provenance: ProvenanceId,
                  lowered_op: Option<LoweredOpId>, required_facts: Slice<FactId> }
  | Downgraded  { reason_code: ReasonCode, provenance: ProvenanceId }

FastPathPlan {
  state:            FastPathPlanState
  op_kind:          BulkFill | BulkCopy | BulkByteCompare(Eq | LexicographicUnsigned)
                  | BulkScan | StringConcatN | BytesConcatN
                  | DenseLoopKernel(IndependentMap | OrderedFold | ReassociableReduction
                                  | OrderedScan | StructuredFor /* 予約種別 */)
  verified_facts:   Slice<FactId>           // 生存 Valid 事実のみ（失効時は除去し tombstone 化）
  repr_constraints: ReprConstraintFlags
  effect_bounds:    EffectBoundSet
}

PendingBufferRange {                    // stage_scope == NeedsRepr 時の未確定ペイロード（仮埋め禁止）
  logical_alloc_origin: LogicalAllocOrigin
  element_count:        CountExpr           // max(0, count) 適用後
  logical_index:        Option<IndexExpr>
  guard_token:          Option<GuardToken>
}

BufferRange {                             // stage_scope == ReprReady | MachineOnly 時の確定済みペイロード
  allocation_identity: AllocId              // 生存 allocation の識別子（ValueId 相違だけでは不可）
  accessible_capacity: CapExpr              // 有効アクセス可能容量（byte_offset + byte_length <= capacity）
  byte_offset:         OffsetExpr
  byte_length:         LenExpr              // checked_mul(element_count, stride) 等の検査付き長
  element_count:       CountExpr            // max(0, count) 適用後
  stride:              u32
  alignment:           u16
  repr:                ReprId
  access_mode:         Read | Write | ReadWrite
  alias_epoch:         Option<AliasEpochId> // Stage 3 以降の事実のみ保持可
}
```

- **状態遷移と削除済み ID の根絶**：
  - `PendingRepr`：Stage 1 で `Repr`・表現性質述語が未確定の計画。`ValueVerifier` は Value 層で判定可能な事実のみ検証し、Value 層欄が `Proved` な `NeedsRepr` 事実および `PendingRepr` 計画を許容する。**`JSVerifier`（JS 出口）および `ResourceVerifier`（Stage 2.1b 以降）への `PendingRepr` 計画・`NeedsRepr` 事実の残存を禁止**する。
  - `Adopted`：`point` に応じた 4 時点で成立する状態。**`JsExit` / `ResourcePreFreeze`** は `PendingRepr` を解消し、不採用側（`canonical_fallback` / 展開済み `body_slot`）を IR から即削除・`rev_deps` 登録解除・失効事実の tombstone 化・`verified_facts` からの除去を同一トランザクションで行い、削除済み ID を構造上保持しない。**`ResourcePostRC`（Stage 2.7 `Core.SIMD` 補助経路）・`MachineOutline`（Stage 3 `C11KernelOutline` 補助経路）** は、`OptPolicy.emit_facts == true` 時のみ、既存スカラーループの **`ResSig`・所有権/`UseMode`・`ExitSet` を一切変更せず、すべての `required_facts` が `Proved` の場合に限り直接 `Adopted` を新規生成**する（1 件でも未達なら元ループを無変更維持；Stage 2.1b 以後に `PendingRepr` は生成しない）。
  - `Downgraded`：コンパイル時に不適合・失効した計画（§5 `OptRemark(FastPathDowngraded)` 記録対象）。
- **`RETURNS_FRESH_ARRAY` 必須（① SPEC MUST）**：配列割当を伴う全高速化語彙（配列向け `BulkFill`、配列割当を伴う `BulkCopy`、`DenseLoopKernel(IndependentMap)` 等）は、通常経路と同一に必ず ① の `RETURNS_FRESH_ARRAY` を持つ（非配列バッファ割当は `FreshBufferAlloc` で別途証明する）。
- **コンパイル時降格と実行時分岐・意味論同値性契約**：
  - **コンパイル時降格**：JS 出口または Stage 2.1b 以前は `canonical_fallback` を選択し不採用側を削除する。**Stage 2.2（`ResSig` freeze）以降の降格先は `canonical_fallback` ではなく、展開済み本体と同一オペランド・`UseMode`・所有権・`ExitSet` を持つスカラーループ**に限定する。
  - **実行時条件分岐**（動的 `rc == 1` / `count <= 0` / `len == 0` 等）：**ソース順評価済みの SSA 引数を受け取る共通入口**に配置し、引数の二重評価（例：`Array.repeat(dbg(0), dbg(3))`）を禁止する。状態変更・所有権消費・コールバック初回実行開始後の先頭再実行を禁止する。
  - **意味論同値性検証**：`canonical_fallback` および Stage 2.2 以降のスカラーループ降格の両方について、`ExitSet`・**観測可能な効果の順序と回数・短絡位置・発散・異常の種類と内容・中断点・コールバック呼出回数**・所有権/cleanup 境界・戻り値・`RETURNS_FRESH_ARRAY`・`Array.set` O(1) 義務の同値性を検証し、fallback 先と必要実体を **Phase A の到達可能性閉包**に含める。

#### (3) `TargetFastPathTable`（操作別 `required_facts(op_kind, target, stage)` ＋ 4 ターゲット引き渡し先）

| `op_kind` | `required_facts`（すべて `Proved` 必須；欠落自体は Verifier エラー） | ターゲット別の直接引き渡し先 | 非該当時・注意 |
|---|---|---|---|
| **`BulkFill`** | `{VerifiedStdContract, CheckedBufferRange, FreshOutputAlloc /* 配列 */ \| FreshBufferAlloc /* 非配列 */, ReprPropertyProof(TRIVIAL_BITWISE_COPY), ReprPropertyProof(ZERO_BIT_VALID), AllZeroFillConstant}` ＋ 配列時は `RETURNS_FRESH_ARRAY` | **C11**: `memset`（空長ガード）<br>**WASM**: `memory.fill`<br>**JS**（Stage 1 出口）: `Bytes`=`Uint8Array.fill`、`Array[A]` は JS `Array.fill`（`Int64`/`UInt64` は `0n` 厳守）<br>**Assembly**: ベクトルストア | 非 0 定数充填は全バイト同一証明なしの `memset` を禁止し通常経路。`stride == 0`（ZST）は有効な範囲だが、非空の 1 要素分の充填列を作れないため必ず降格する。これ自体は Verifier エラーではない。RC 要素・`-0.0`・`Option[Bool]::None` は通常経路 |
| **`BulkCopy`** | `{VerifiedStdContract, CheckedBufferRange(src), CheckedBufferRange(dst), ReprPropertyProof(TRIVIAL_BITWISE_COPY)}` ＋ C11 `memcpy` は `DisjointBuffers`、割当時は `FreshOutputAlloc`（配列、`RETURNS_FRESH_ARRAY`）/ `FreshBufferAlloc`（非配列）、同一 `Repr`、C11 実型/TBAA 整合 | **C11**: `memcpy`（重複は `memmove` または通常経路）、空長ガード<br>**WASM**: `memory.copy`（重複安全）<br>**JS**: `Uint8Array.set`（`byteOffset` から `byteLength` バイト＝**`[byteOffset, byteOffset + byteLength)`**）<br>**Assembly**: バルクコピー | 非重複未証明・RC 要素・異なる表現間は通常経路（TBAA 用通常 `Bitcast` `memcpy` は別命令種別） |
| **`BulkByteCompare`**（`Eq` / `LexicographicUnsigned`） | `{VerifiedStdContract, CheckedBufferRange(a), CheckedBufferRange(b)}` ＋ `FlatArray` `Eq` は `ReprPropertyProof(BITWISE_EQ_SAFE)` と左右の要素表現・`stride` の一致が必須。`element_count` が異なる計画も採用でき、不一致なら本文を読まず偽を返す。**`LexicographicUnsigned` の対象は `Bytes`、または正規 UTF-8 本文バイト列であると証明された `String`（`byte_length` 比較）のみ**（`[trait.builtin]` L206、`[target.string]` L36–44）。本文バイト列のみ（SSO タグ・ポインタ・RC ヘッダ・終端 NUL 除外）。`Eq` は論理長一致先判定（ZST `Array[()]` 要素数違い含む）、`Ord` は `common = min(len_a, len_b)` の符号なしバイト比較→長さ比較 | **C11**: `memcmp`（空長ガード）<br>**WASM**: WASI 0.3 外部インポートを増やさず**内部バイト比較ループまたは通常経路**<br>**JS**: `Bytes`（`Uint8Array`）の内部比較ループのみ（**UTF-16 `String` `Ord` 禁止**；U+E000/U+10000 順逆転回避）<br>**Assembly**: SIMD 比較 | `Float`・パディング/不活性 payload 含有型・ユーザー定義 `Eq`・`FlatArray` `Ord`・JS UTF-16 `String` `Ord` は自動拒否 |
| **`BulkScan`** | **`{VerifiedStdContract, CheckedBufferRange, InBoundsAccess, ByteEqualityPredicate, ShortCircuitOrder}`** ＋ **`FlatArray` 走査（`Array.find_index` 等）は `ReprPropertyProof(BITWISE_EQ_SAFE(TypeId, EqImplId, ReprId, TargetABI))` 必須**。1B 要素・探索値 `0..=255`（Bool 要素の探索値は `0 \| 1`）・`String` は非空 ASCII `0..=127` 限定（`""` 書記素分割禁止、`[api.string]` L126–127）。`find_index` は最初の一致 `Some(i)`／空列・不一致は `None`、`contains` は `Bool` | **C11**: `memchr`（空長ガード）<br>**WASM**: 内部走査ループまたは通常経路<br>**JS**: `Bytes`=`Uint8Array.indexOf`（空・未発見規則整合）<br>**Assembly**: SIMD スキャン | 独自 `impl Eq` ニュータイプ（例：`type Ci(b: UInt8)`）や非等値述語（例：`bit_and(x,1)==1`）・先行 defect 述語を完全排除。マルチバイト UTF-8 候補探索は候補後全バイト照合を行う別経路へ分離 |
| **`StringConcatN` / `BytesConcatN`** | `{VerifiedStdContract, CheckedBufferRange, FreshBufferAlloc}` ＋ 評価済み全片の本文バイト数の検査付き総和と出力本文バイト数が一致（双方とも終端 NUL を含めない、必要なヘッダ・終端 NUL は確保容量と途中長さの検査で別途加算）＋ 左→右評価完了＋元連結木の途中長さ検査位置（ヘッダ・NUL・`size_t`、`Bytes` 最大長 `2^31 - 1`［`[ext.boundary]` L130］） | 各ターゲットの単一確保高速連結 API | `EMELA_LIB_DIR` 差し替え未検証時は融合禁止。オーバーフロー不能証明時のみ検査統合 |
| **`DenseLoopKernel`**（5 種別） | **全種別共通必須**：`{KernelOrigin /* VerifiedStdContract \| SourceLoop(RegionId) */, PureNoInterruptRegion, AffineTripCount /* ④は最大反復数 */, InBoundsAccess, NoLoopCarriedMemoryDep}`<br>① **`IndependentMap`**：新規・その場更新とも各入力と出力の `element_count` が一致（新規出力の要素幅は変更可）＋ **`{ (FreshOutputAlloc ＋ RETURNS_FRESH_ARRAY ＋ DisjointBuffers(dst, srcs)) \| (UniqueInPlaceOutput(array_phi) ＋ DisjointBuffers(array_phi, other_srcs)), NoLoopCarriedSsaDep(iv_set, allowed_unique_array_phi?, None) }`**<br>② **`OrderedFold`**：＋ `{NoLoopCarriedSsaDep(iv_set, None, Some(acc_phi)), ReductionShape(StrictBinary64Ordered \| CustomOrdered)}`（順序固定スカラー実行限定）<br>③ **`ReassociableReduction`**：＋ `{NoLoopCarriedSsaDep(iv_set, None, Some(acc_phi)), ReductionShape(WrappingIntAdd \| BitAnd \| BitOr \| BitXor)}`（厳密正規形 `acc_next = op(acc, g(...))`・初期値 1 回・部分レーン単位元・空入力＝初期値）<br>④ **`OrderedScan`**：＋ `{ShortCircuitOrder, NoLoopCarriedSsaDep(iv_set, None, None)}`<br>⑤ **`StructuredFor`（予約種別）**：現行 `#155` 保守対応（`n+1` 箇所 `InterruptPoint`）下では**常時標準構造化 `Loop` へ降格**。`#155` の結論または正当な証明で `InterruptPoint` 除去かつ `break` なしの場合、または中断点保持外側ループと中断点なし内側カーネルを分離した場合のみ採用（根拠のない `InterruptPoint` 削除禁止） | Stage 2.1b で構造化 `Loop` へ展開後：<br>**C11**: Stage 3 で `C11KernelOutline`（`restrict` 付き `static` 関数；捕捉値・暗黙 RC 含む非重複必須）<br>**Assembly**: Stage 2.7 で `Core.SIMD` 化（閉ループ・末尾処理・証明保持）→ Stage 3 出力<br>**WASM**: インライン展開済みスカラーループ<br>**JS**: Stage 1 出口の JS 向け展開 | 辞書フォールバック・条件未達時は Stage 2.1b 以前に通常経路（Stage 2.2 以降は所有権同一かつ意味論同値のスカラーループ）。一般ループ補助経路も必ず `FastPathPlan`＋`required_facts` を生成 |

#### (4) 消費後まで閉じたフェイルクローズ失効 ＆ 証明付き高速化命令 ＆ 3 値 Verifier

- **依存先変更の即失効（`rev_deps` 逆引き ＋ `dep_ver`）**：`HAS_FACT` 付きノード／領域だけでなく、**`rev_deps` に登録された依存先（`HAS_FACT` のない割当ノードの `Reuse` 置換・領域外 `Guard` 条件・ループ上限・別名関係・呼出要約・差し替え標準宣言・`LoweredOpId` 変更を含む）**が書き換え・置換・削除された場合、**`dep_ver` 更新・逆引き開始は O(1)、失効事実 `k` 件および解除対象の依存辺・参照辺総数 `e` 本の即時失効（tombstone 化と参照解除）は直接削除可能な逆参照ハンドル導入時に O(k + e)（スライス再構築を伴う場合はその再構築費用を別途計上）**で実行する。ノード／領域の最後の生存事実・計画が失効または除去された時点で、**`HAS_FACT` フラグをクリアし関数ヘッダの `live_has_fact` を減算**する。失効・降格は §5 `OptRemark(kind: FastPathDowngraded)` に記録可能。各事実の `deps` に `apply_site` 自身のキーを必ず含め、現行版と逆引きを登録する。`depends_on_facts` の各辺を `rev_fact_deps` に逆向きに登録し、対象変更時は全表走査せず当該事実から逆引きして推移的に失効させる。この逆引きの辺も `e` に含める。
- **証明付き高速化命令（Proof-Carrying Lowered Ops）**：`FastPathPlan` を消費して生成した下位高速化命令（`memset`/`memcpy`/`memcmp`/`memchr`/`memory.fill`/`memory.copy`/`C11KernelOutline`/`Core.SIMD` 等；TBAA 用通常 `Bitcast` `memcpy` は別命令種別として除外）は、**`required_facts(op_kind, target, stage)` を漏れなく最終 `MachineVerifier` まで保持**する。必須集合の欠落・計画削除後の前提破壊・失効済み高速化命令はすべて Verifier ハードエラーとする。
- **3 値 Verifier（`Proved | Refuted | Unknown`）＋ 空テーブル整合不変条件**：
  - `ValueVerifier`・`JSVerifier`・`ResourceVerifier`・各 `MachineVerifier`（WASM / C11 / `Machine(Flat)`）は、`dep_ver` のみを盲信せず、残存するすべての `Valid` な `FactContract`・`FastPathPlan`・高速化命令の必須証明を §2.4(1) の有限規則で現行 IR に対して **`Proved | Refuted | Unknown`** 再判定する。変換パスは `Unknown` や予算超過を **`Invalidated`（tombstone）→ fallback** へ倒さねばならず、**Verifier は `Proved` 以外の `Valid`（`Refuted` および `Unknown`）をすべてハードエラーとする**。
  - **空 `FactTable` で省略してよいのは事実の再証明のみ**とし、**関数ヘッダ常設の `FuncFactCounters`**（IR ビルダー保守＋必須走査整合）により、次の不変条件を常時検証する（違反時はハードエラー）：
    ```text
    FactTable.empty ⇒ pending_repr == 0 && adopted_plan == 0
                      && proof_required_lowered_op == 0 && live_has_fact == 0
    ```
- **公開境界維持**：ユーザーコードへ未公開・危険な下位 API を直接露出させず、現行 SPEC の `@intrinsic` / `@external` 境界を維持する。

---

## 3. `with`・`dyn handler`・`Tasks`・`Background`・`Generator`・`HostTask`

1. **多項目 `with`・`WithGroup`・`OpenMember`**：
   - `WithGroup` 外で非上書き項目および「少なくとも 1 つの非上書き展開項目を持つレイヤ」の引数を記述順評価。
   - `OpenMember` は `cleanup_owner: DynamicScopeId` を保持（`init` 内 `with` 経由なら内側 `with`、それ以外は `init_cleanup_scope` → `Self` 返却時にハンドラ `Protect` へ移譲）。
2. **`TasksGroup` と `BackgroundGroup`**：
   - `TasksGroup`：子失敗時は `group.failure`（`FailureRecord`＋`notes`）を保持し兄弟中断＋本体へ `Interrupt(group_id, GroupClose)` を配送。
   - `BackgroundGroup`：`externally_interrupted` と `releasing` を独立管理する。本体終了・子失敗では子を中断せず、失敗子ファイバ内で巻き戻し後に `on_failure(cause)` を実行（`on_failure` の defect は `[dyn.defect]` / `[task.background]` 規則で `with` 結果へ結合）。一方、**この `BackgroundGroup` を動的に包含する外側スコープ宛ての全 `Interrupt(target, _)`（外側 `Tasks` の `GroupClose` および `Outer` を含む）・`LaunchUnwind`・およびこの `with` 自身または外側スコープ宛ての局所枯渇 `Interrupt(target, Exhaustion)` が到着したときは `Background.release` 待機中でも（`mask_bound`［`All` 含む］に関わらず）既存の子全員へ開始順転送**し、中断後に `bg.start` された子は実行開始前に中断する。中断だけで終了した子には `on_failure` を呼ばない（`[task.group]` L70、`[task.background]` L118–122、`[task.interrupt]` L167・L170、`[dyn.suspend]` L61）。
   - `on_failure` の defect `x` は release の失敗として扱う。`Normal`・`Fail`・`Interrupt`・`Break` なら `Defect(x, None)` に置き換え、既存の `Defect`（枯渇を含む）なら先の原因を保って発生順に note を追加する（[task.background] L121 の「otherwise」は既存の defect と解釈する。中断は [dyn.defect] L49 を優先）。LaunchUnwind 中に on_failure が defect になった場合は起動単位の結果を優先し、StdoutBrokenPipe では表示を抑止する。
3. **`dyn handler`（`[effect.dyn-handler]`）と `RunNested` の合成**：
   - Evidence 解決（`CapabilityIdentityId` と `StorageId` を分離）をあらゆるスプライスより先に完了。
   - 既定はトップレベル・メンバーとも **`DynBracketCall(handler_fn, args, body_cont)`**。一回限りの線形クロージャ **`body_cont`** は、**`InvokeOnce`（正常 `provide` 到達）と `DropWithoutInvoke`（setup 失敗・中断・異常終了による未呼出解放）の排他的 2 経路**を持つ。
   - `RunNested` の適用は setup 単体ではなく、**継続を含む動的範囲 `BracketSummary { setup, provided_body, release, enclosing_groups, outward_R }`** で判定する。
   - 条件付き CPS スプライスは非再帰・単一 `provide`（または `OptPolicy` 予算内の共有継続ブロック）＋明示的 `ExitTo(outer_boundary, completion)` 付きに限定。
4. **一般 `Generator` 機械と `for` 同期展開（[emela-lang/spec#155](https://github.com/emela-lang/spec/issues/155)）**：
   - 一般経路は `GeneratorMachine { pending_next_queue, yield_queue, last_producer, terminal_result, closing, yield_policy }` を持つ（多タスク `yield`・中断された `next` 後の入力破棄・`release` からの間接 `yield` による局所枯渇・最後の成功/失敗の再送を厳密表現、`[api.std.generator]`）。
   - 待ち行列内でまだ生成側を再開していない `next` の中断は、その呼出しだけを除き `last_producer` を保持する。これを消費・クリアするのは先頭の呼出しによる再開、close、終端結果の再送に限る。再開後に呼出しが中断されても生成側は動き続け、次の入力は破棄する。
   - 同期展開は単一ファイバ・内部 `Tasks` なし・間接 `yield` なし・**同じスケジューラ範囲に他の実行可能ファイバが存在し得ない（runnable queue が空であるだけでなく、開始済み未実行の子・ホスト完了待ちの兄弟ファイバも存在しないこと）**と証明できた場合に限定し（`#155` で非譲渡が確定すれば緩和）、**展開前の全 `next` 呼出位置（計 `n+1` か所）に `InterruptPoint`** を置き、`ExitTo(for_outer)` と `break` 時生産者 cleanup を保全する。
5. **Native FFI `HostTask` 管理表と `HostPin`（`[ext.boundary]`, `[ext.c-host]`）**：
   - `@external suspend fn` の `String`/`Bytes` 引数（SSO 値含む）は **Stage 2.2/2.3 でヒープ昇格＋`Owned`＋`HostPin`** と確定し、`Stack`/`FiberFrame` へ載せない。**`String` の U+0000 検査は呼出前かつ `HostTask` 登録前に行う（`Bytes` には適用しない）**。
   - `Frame` から独立した **`HostTask` 管理表** `{ record_id, generation (64-bit: 2^32 / 32-bit: 2^12), launch_id, expected_ret_tag, completion_state, cancel_state, pins, waiter? }` を保持する。
   - 世代照合と `completion_state` の一回限り遷移は **1 つのロックまたは C11 アトミック操作**で同期し、スレッド間完了キュー経由でランタイムスレッドへ配送する（`pins` 解放はランタイムスレッド限定）。
   - キャンセル時は状態更新を `em_on_cancel` 呼出より先に行い、**同期再入（`em_on_cancel` 内での即完了）中は物理 record 再利用を延期**する。起動終了後も未完了 `HostTask` と `pins` は保持し、後日の完了では旧 launch への配送を抑止して `pins` および**破棄される遅延完了が所有する host `malloc` 返却領域**を解放する。同期二重完了（呼出 defect）と遅延二重完了（`LaunchDefect`；`main` は exit 101、`test` は当該テスト defect で継続）を区別する。

---

## 4. 2 段階パイプライン・語彙マトリクス・現行 SPEC 自動最適化・4 ターゲット完了条件

### 4.1 語彙マトリクス（DRAFT 05.6 確定語彙）

| 命令群 | 主な語彙 | `Poly` | `Value` | `Resource` | `Machine` |
|---|---|---|---|---|---|
| **`Core`** | 定数・整数（`Wrap`/`NoWrap`, `SignedDiv`/`SignedRem`, `DivNonZero`/`DivUnchecked`, `UnsignedDiv`/`UnsignedRem`, `UnsignedDivUnchecked`/`UnsignedRemUnchecked`, `ShiftChecked(kind)`/`ShiftInRange(kind)`）・厳格 FP・ビット・`Select`・`Call`・**`Guard`（証拠トークン生成）**・**`EvalConst`**・`InterruptPoint`・`ExitTo`・`Break`・`ControlRegion`/`Block` | ✓ | ✓ | ✓ | ✓ |
| **`Poly`** | `TypeParam`・`TraitCall`・多相 `Match`・抽象 `Effect` | ✓ | — | — | — |
| **`High`** | `Record`・`Enum`・`Array`（AoS `FlatArray` 固定）・`Tuple`・`Closure`・`LinearClosure`・`Handler`・`WithGroup`・`Protect(release_abort_pad)`・`TasksGroup`・`BackgroundGroup`・`GeneratorMachine`・`DynBracketCall`・`RunNested`・`Escape`・`Attempt`・`Assert`・**`StringConcatN`/`BytesConcatN`**・**`DenseLoopKernel`（5 種別；`StructuredFor` は予約） / `BulkFill` / `BulkCopy` / `BulkByteCompare` / `BulkScan`（`FastPathPlan` 付き）**・コンビネータ / `Seq`・構造化 `If`/`Switch`/`Loop` | ✓ | ✓ | **構造＋型**（制御・保護・論理型＋`Repr`＋**`CoerceScalar`［裸の単一 `A` 値 O(1) 変換のみ；コンテナ O(n) `Coerce` 禁止］**；**Stage 2.1b で採否確定・`body_slot` 構造化 `Loop` 展開、Stage 2.5 で最終適合判定**） | — *(WASM 非中断・C11 非中断のみ構造化 `If`/`Switch`/`Loop` 維持)* |
| **`Res`** | オペランド 4bit モード・`Dup`・非再帰 **`Drop(kind)`（通常 `Drop` および空殻解放用 `DropRaw` を含む）**・`Unpack`・`Reuse(AllocClass)`・`EnsureUnique`→線形 **`Unique`**・`ResRegion(storage)`・**`BytesBorrowSlice`**・**`MaterializeBytesSlice(base, off, len)`** *(O(len))*・`ListHole`/`ListFill` *(Core 高速化)*・`Frame`（Packing 済）・`HostPin`・*(Opt-In: 汎用 ADT TRMC；**Stage 2.7 `Core.SIMD`［Assembly / 将来 WASM SIMD 向け］**)* | — | — | ✓ | — |
| **`Mach`** | `Ptr`・`Gep`・`Load`・`Store`（＋有効範囲付き `AliasEpoch` / `GlobalInvariant`）・`Align`・`Bitcast`（C11 は TBAA 用通常 `memcpy`；証明必須高速化命令と別種別）・**証明付き `TargetFastPathTable` 直接降下（C11 `memset`/`memcpy`/`memcmp`/`memchr`、WASM `memory.fill`/`memory.copy`・内部比較/走査・インライン展開スカラーループ、Assembly SIMD 比較/スキャン/ベクトルストア）**・`DemoteUnwindArgs`（並列コピー）・`goto` cleanup *(C11 非中断)*・`C11KernelOutline` *(C11)*・共通 **`StateMachine`** *(WASM `br_table` / C11 `switch` / Assembly 分岐表)*・`FlatBr` *(Assembly)*・`MustTail` *(Assembly)*・`Core.SIMD` *(Stage 3 最終出力：Assembly / 将来 WASM SIMD)* | — | — | — | ✓ |

*(注：DRAFT 04 の `TakeSlot`/`PutSlot`/`SoAArray` は撤去。制御入れ子 `ControlRegion` と割当領域 `ResRegion` を型レベルで分離。`Core.SIMD` は Stage 2.7 で生成（Assembly / 将来 WASM SIMD 向け）し Stage 3 で最終出力する。)*

### 4.2 Phase A（モジュール全体・軽量・本体複製なし）：`OptPolicy`・実体グラフ・寿命確定

- **コンパイル開始時に `derive_opt_policy(CostWeights, Target) → OptPolicy` を決定的に 1 回生成**（§0.4）。以降の全パスはこの不変 `OptPolicy` のみ参照する。
- **`ReachabilityRoots(build_mode, target, project_kind)`**（`[ext.decl]` L41–44）：
  - `emela build` / `emela run`（アプリ）：`main` / `@export` / `@entry`
  - **ライブラリ専用プロジェクト**：全 `pub fn`（E5001 検査対象）
  - `emela test`：`@test` 関数
  - 言語仕様上の診断対象グラフ（E5001 等）と、実際のコード生成グラフを明確に分離する。
- エントリから上から下へシグネチャ・呼出要約・効果/操作到達可能性を辿り、`InstantiatedGraph` を確定する。閉包には辞書、`ErrorDescriptor`、**`Show` / `AssertInstance` 証拠**、`dbg` 依存、クロージャラッパ、ABI クローン候補、**`LayoutWitness`**（全多相コンテナ向け）、および **`FastPathPlan` の `canonical_fallback` 呼出先と必要実体**を含める。
- **`OptPolicy`** に応じて単相化境界（コードサイズ予算超過時の `OpaqueBoxed`＋辞書フォールバック；ただし**全多相コンテナは `LayoutWitness` 経由で元 `ReprId` を直接操作し O(n) `Coerce` を禁止**。適用不可の実体は重み非依存の SPEC MUST として予算に関わらず強制単相化）・小規模インライン候補・`StaticConst` 予算を確定する。
- 複数呼出元 SCC を跨ぐ保持インライン候補 `F` について、**最終利用呼出元 SCC `last_caller_scc(F)`** を確定する（`RetainedInlineAux(F)` の共有保持・解放点）。
- `Poly` 構築時に不変ソース情報 **`AssertSiteId`** を確定保存する。

### 4.3 Phase B（`InstantiatedGraph` の下位 SCC からボトムアップでストリーミング処理）

各 SCC に Stage 1 → Stage 2 → Stage 3 を流し、完了後に本体アリーナおよび **`FuncPersistentAux`** を即座に解放／モジュール freelist へ返却する。また当該 SCC が `last_caller_scc(F)` である保持インライン候補 `F` の **`RetainedInlineAux(F)`** を解放する。Phase B 中に新規生成してよい補助関数は、**既存の freeze 済みシグネチャのみを参照する関数に限定**する（逆向き再エントリ禁止）。

**ピークメモリ式**：
- **厳密ピークメモリ** ＝ `max_t (同時刻 t における 共有モジュールテーブル + InstantiatedGraph + 処理中 SCC の生存 IR［関数ヘッダ常設の FuncFactCounters 含む］ + 生存 FuncPersistentAux［FactTable / FactBundle / rev_deps / dep_ver / 消費済み証明］ + 展開中の旧・新プールおよび置換一時領域 + 生存 RetainedInlineAux + 再証明一時領域 + 専用 OptRemark バッファ + 返却済み未使用プールページ)`。
- 各項目の高水位を単純加算した値は**保守的上界**（同一物理ページの重複計上を含む）とみなす。

#### Stage 1（`Poly` → `Value`、Delayed Lowering ＋ `FactHarvest` 構造）
1. **（必須）Evidence 解決**（`CapabilityIdentityId` と `StorageId` 分離）→ 自己末尾再帰 → 構造化 `Loop` 正規化（JS 含む全ターゲット・全プリセット保証）。
2. **（必須）`dyn handler` 降下**（既定 `DynBracketCall(LinearClosure)` の `InvokeOnce` / `DropWithoutInvoke` 2 経路、条件付き CPS スプライスは `OptPolicy` 閾値連動、`BracketSummary` による `RunNested` 確定）。
3. **（必須）パターンマッチ決定木降下**：**`CoverageExpansion`（網羅性・冗長性判定、`[data.const]` L105）と `RuntimeConstMatch` を厳密に分離**する。純構造・リテラルを決定木化し、ガード（`where`）および非展開 `const` を列障壁とする。**`const` を実行時に構造展開してよいのは、比較に関わる全型の `Eq` がコンパイラ所有・`derive`・core の構造的 impl、または `Eq` 未実装の場合に限る**。ユーザー定義 `Eq` を含む `const` は実行時に `Eq.eq` 呼出しの列障壁とする（`[fn.match]` L159）。また網羅判定を通過しても全腕が `False` を返し得るため、**最後の比較を省略せず、どの腕にも一致しなかった場合は defect へ落とす**（`[dyn.order]` L9）。Float パターンは IEEE `==`（`-0.0 == 0.0`、`NaN` 不一致）。
4. **SPEC MUST 記録と任意 `FactHarvest` の分離**：
   - **4a（必須・全プリセット常時実行）**：① SPEC MUST 契約記録（ソース上の `Array.set` O(1) 義務・`RETURNS_FRESH_ARRAY`・`RequiresO1Unshared`・長さ/容量/空長ガード検査を必須メタデータ側へ記録し、以降の共有変換を禁止）。
   - **4b（任意・`OptPolicy.enable_fact_harvest && OptPolicy.emit_facts` 時のみ）**：`FactHarvest` — **`VerifiedStdContract`**（`EMELA_LIB_DIR` 差し替え安全）に基づき、② 構造由来の `VerifiedFact`（`KernelOrigin` / `FreshOutputAlloc` / `FreshBufferAlloc` / `ShortCircuitOrder` 等）および `FastPathPlan(PendingRepr)` を `FactTable` へ O(1) 採取する。`OptPolicy.emit_facts == false`（`Dev`）時は `FactTable` 空・0 書込み。
5. **（任意最適化・`OptPolicy` 連動、`emit_facts == false` 時は無効、`VerifiedStdContract` 必須）連続 `String` / `Bytes` 連結の 1 パス融合**：`"#{...}"` 補間・`String.append` / `String.concat`・`Bytes.append` / `Bytes.concat` の連続列を、**検証済み標準宣言 ID ＋ 演算契約（`EMELA_LIB_DIR` 差し替え時に未検証の本体は融合禁止）**を確認の上で、全被演算子（`Show.show` 含む）を厳密に左→右評価し、**元の連結木に対応した途中長さ検査位置（ヘッダ・NUL 終端・`size_t` 変換オーバーフロー検査、および `Bytes` 最大長 `2^31 - 1`［`[ext.boundary]` L130］を含む）を維持したまま** 1 回確保の `StringConcatN` / `BytesConcatN` へ融合する（オーバーフロー不能が証明された場合のみ最終位置へ統合。通常 `Bytes.append` の上限超過時診断文言は SPEC 未規定のため固定仕様扱いしない）。
6. **（コード本体パレート・`Dev` のみ省略可）`State` → SSA 昇格**：`StorageId` 非共有・内部切替非書込・`TestClock` 除外・`UnwindEdge` 完備に加え、**`WritesStorage(call, S) && MayExitAbnormally(call) && LiveOnExceptionalEdge(S)` を満たす呼出し自身（caller に先行書込がない場合も含む）を跨ぐ昇格を禁止**する（または異常辺専用の `exceptional_state_out` 定義を使用）。非昇格理由は §5 `OptRemark` に記録可能。
7. **（Opt-In・`OptPolicy` 連動、`emit_facts == false` 時は無効、`VerifiedStdContract` 必須）**：
   - **`Json.decode`（および `decode_all`）中間 `Dynamic` 消去（`derive Decode` 限定、`VerifiedStdContract` 必須）**：対象型と全再帰フィールドが `derive Decode` または既知組込 `Decode`（`Option` / `Presence` / `List` / `Map[String, _]` 含む）のときのみ適用（ユーザ独自 `impl Decode`・独自 `ObjectKey`・非対応型は通常経路へフォールバック）。
     - 入力全体の RFC 8259 ＋ `Number.parse` 構文検証を完了させてから `DecodeError` / `DecodeErrors` を判定（未知キー・重複キー内の `1e2147483648`・`NaN`・`Infinity` 等でも `SyntaxError(message, code_point_offset)` が常に優先）。
     - オブジェクト重複キーは後勝ち（前の値と型エラー記録を破棄）、`enum` は最終 `tag` と `value` スライスを確定してから復号、`Map` は重複解決後キーの **code point 順**で復号・エラー整列。
     - `@key` / `@tag`・`Presence`（`Absent` / `Null` / `Present`）・`Option`（欠落は `None`）・`Number` 厳密精度（`Int64`・`1.0`/`1e3`→整数）・失敗時の宣言フィールド順エラー出力を一致させ、**`DecodeError.actual: Dynamic` は `ActualSource = ParsedSpan(owner, start, end) | SyntheticNull | Materialized(Dynamic)`** から冷経路で遅延構築する（`[trait.derive]` L122–124、`[api.std.json]`、`[api.std.dynamic]`、`[api.std.dynamic.presence]`、`[api.std.dynamic.number]` 完全一致）。
   - **O(1)＋評価順/短絡省略分離ガード付きコレクション融合**（§2.3 条件、`VerifiedStdContract` 必須）。
8. **必須 Lowering と解析後 2 回目付与の分離**：
   - **8a（必須 Lowering・`emit_facts: bool` 受け取り）**：衛生 `for` / `Generator` 展開（`n+1` 箇所 `InterruptPoint`・待機兄弟なし条件）。`emit_facts == false` 時は `FactTable` 0 書込み、`true` 時のみ構造上タダで判明する事実（`AffineTripCount` / `KernelOrigin(SourceLoop)` 等）を O(1) 出力する。
   - **8b（任意最適化・`OptPolicy` 連動）**：範囲解析・BCE・論理 CFG 正常完了支配 CSE・**`guard` 証拠トークン付き `DivUnchecked` / `DivNonZero` / `UnsignedDivUnchecked` / `UnsignedRemUnchecked` / `ShiftInRange` / `NoWrap`**（DCE は `Dev` のみ省略可）。`emit_facts == true` 時のみ、新たに可視化された ③ 解析由来 `VerifiedFact`（`InBoundsAccess` / `CheckedBufferRange` / `AffineTripCount` / `NoLoopCarriedMemoryDep` / `NoLoopCarriedSsaDep` 等）を 2 回目付与・再証明し、`rev_deps` / `dep_ver` を更新する。
9. **（必須、`StaticConst` 予算は `OptPolicy` 連動）`dbg[A]` 具象展開**（宣言順フィールド名保持）・**`Assert` 降下**（`AssertInstance(AssertSiteId, InstanceId)`、左→右 1 回評価、`False` 時のみ `inspect` 呼出）・**`StaticConst` 昇格**（`OptPolicy` ステップ/サイズ予算・`!RETURNS_FRESH_ARRAY`）・`ValueSig` SCC freeze。
10. **（必須）全ターゲット共通 `ValueVerifier`（JS 分岐前必須）**：能力非リーク（value/error/`R`/closure env/外側固定型）、論理 CFG 支配、**`guard` 証拠トークン支配**、**Value 層で判定可能な `Valid` 事実の 3 値 `Proved` 検証（`PendingRepr` は許容し、非 `Proved` な Value 層 `Valid` はエラー；`FactTable` 空時は再証明のみ省略し §2.4(4) の空テーブル整合カウンタ不変条件を検証）**、評価順、`AssertSiteId` / `AssertInstance`、自己末尾再帰 `Loop` 化、配列 O(1) 義務非破壊を検証。
- **ターゲット出口 ①：JS バックエンド** → `ValueVerifier` → **JS 表現確定 ＋ 全 `NeedsRepr` 事実の実体化（`OptPolicy.emit_facts == true` 時のみ `FreshOutputAlloc`・`FreshBufferAlloc`・`CheckedBufferRange`・`InBoundsAccess`・`DisjointBuffers`・`ReprPropertyProof`・`AllZeroFillConstant` の `PendingBufferRange` 等を確定して `stage_scope: NeedsRepr → ReprReady` へ遷移、`rev_deps`/`dep_ver` 更新；`false` 時は無生成、実体化・証明不能は tombstone 化＆降格）** → **JS 専用 `FastPathPlan` 適合判定（`AdoptionPoint = JsExit`）＆境界降下（JS 出口での `DenseLoopKernel` 展開で新規生成される事実も展開と同一トランザクションで初期状態 `ReprReady` として生成・登録する；最適化 ON/OFF フラグを参照せず、`FactTable` 空なら自動的に `canonical` 降下；`PendingRepr` / `NeedsRepr` を完全解消）** →
  - **JS 外部境界コピー契約（外部関数戻り値・非同期解決値・コールバック引数・`@export` 引数すべてに適用、`[target.js.value]` L41–60、`[ext.boundary]` L93–96）**：
    - **`Bytes` 受取**：`instanceof Uint8Array` を検証し、**`byteOffset` から正確に `byteLength` バイト（`[byteOffset, byteOffset + byteLength)`）を防御的コピー**（ホストの `ArrayBuffer` へのビュー保持禁止）。
    - **`Array[A]` 受取**：`Array.isArray` を検証し、**新規配列コピー＋各要素の再帰変換**（`String` サロゲート正規化・sparse Array hole → `undefined`・`UInt8`/`UInt`/`UInt64` 範囲 defect）。内部 TypedArray 最適化による境界検証迂回を禁止。
    - `Array[A]` は JS `Array`（`Int64`/`UInt64` は `bigint`［充填 `0n`］、`Bool`=`boolean`）、**`Array.set` は常時コピー**（Native/WASM の `Unique` 条件流用禁止）、UTF-16 `String` `Ord` 直接引き渡し禁止、`AbortSignal`、`emela.fail`＋notes、stdout 切断 141。
  - `DemoteUnwindArgs`（並列コピー）→ **`JSVerifier`（`PendingRepr` / `NeedsRepr` 残存禁止・空テーブル整合カウンタ検証・消費済み高速化命令の `required_facts` 欠落および 3 値 `Proved` 検証）**。標準ライブラリ `List` は TRMC 非依存（末尾再帰＋`reverse` 等）で全ターゲット O(1) スタックを保証する。

#### Stage 2（`Value` → `Resource`、SCC 単位）
1. **（必須・同一具象型の正規レイアウトは全プリセット完全不変）1 段階 `Repr`・`TypeLayout`・`AllocationClass`・表現性質述語確定**（論理型・Phase A 境界・ターゲット ABI のみから決定し逃避解析に非依存）：
   - **再帰型 SCC 切断**：最初に型サイズ依存グラフを構築し、**同一再帰 SCC に属する型（相互再帰の 1 フィールド `type` を含む）はすべて再帰型とみなして先に固定幅 `BoxedHeap` で切断**する。その後、残る非循環 DAG 上で以下を 1 段階確定する。
   - `Array[A]` は **AoS `FlatArray` 固定**（全多相コンテナで O(n) `Coerce` 禁止）。
   - **非再帰 1 フィールド `type`（ニュータイプ）完全消去**：`dbg` / `Show` / `Assert` は Stage 1 で論理型展開済みのため名目性保全（再帰 SCC・`@external type` 除外）。`BITWISE_EQ_SAFE` は `(TypeId, EqImplId, ReprId, TargetABI)` キーを維持。
   - **レコードのフィールド自動並び替え**：アライメント降順＋RC 参照グルーピングでパディング削減・GC/Drop 走査局所性向上（`@external` 除外、ヒープ型は `struct Hdr h;` 先頭固定、`dbg`/`Show`/`Eq`/`Ord` の宣言順は Stage 1 で分離済み）。
   - **拡張 Niche 圧縮**：`non_null == true` な Emela ヒープ参照・`Bool`・`Enum` タグ・`InlineSSO` 未使用タグの残余ニッチ集合 `NicheRange` を単調追跡し、`Option[Option[T]]` 等の多重ネストでも衝突しない（`@external type` の `void *` 除外、枯渇時は明示タグへフォールバック）。
   - **SSO（短い `String` / `Bytes` インライン化）**：ターゲット別の固定サイズ値表現（例：64-bit 24B 構造体でタグ＋インライン領域／ヒープ参照；C11 では `union`＋共通タグバイトで TBAA 準拠）。タグ別所有権は下表のとおり：

     | 表現 / arm | `Dup` | `Drop` |
     |---|---|---|
     | `InlineSSO.Inline` | ビットコピー | no-op |
     | `InlineSSO.Heap` | RC 増加 | RC 減少 |
     | `Niche`（非ペイロード） | 値コピー | no-op |

   - **1a. 全 `NeedsRepr` 事実の実体化（`OptPolicy.emit_facts == true` 時のみ）**：確定した `ReprId`・`stride`・`alignment`・`accessible_capacity`・`AllocId`・`TypeLayout`・`TargetABI` に基づき、**すべての `NeedsRepr` 事実（`FreshOutputAlloc`・`FreshBufferAlloc`・`CheckedBufferRange`・`InBoundsAccess`・`DisjointBuffers`・`ReprPropertyProof`・`AllZeroFillConstant`）の `PendingBufferRange` 等を実体化して `stage_scope: NeedsRepr → ReprReady` へ遷移**（`rev_deps` / `dep_ver` 更新）する。`emit_facts == false` 時は無生成、実体化・証明できない事実は即 tombstone 化し計画を次段で降格する。
- **1b. `FastPathPlan` 採否確定（`AdoptionPoint = ResourcePreFreeze`）＆ `DenseLoopKernel` `body_slot` 構造化 `Loop` 展開（Stage 2.2 共同固定点より前；`FactTable` 空なら O(1) no-op）**：
  - Stage 2.1 / 2.1a で確定した `Repr`・実体化済み全 `Valid` 事実（`ReprReady`）・効果許可リストのみを用いて、すべての `PendingRepr` 計画を **`Adopted { point: ResourcePreFreeze, ... }`** または **`Downgraded(reason_code)`**（`canonical_fallback` 選択）へ確定し、不採用側を即座に IR から削除・`rev_deps` 登録解除・失効事実の tombstone 化（削除済み ID を構造上保持しない）。**`body_slot` の構造化 `Loop` 展開で新規生成される領域・アクセス・帰納変数の事実（`AffineTripCount` / `InBoundsAccess` / `CheckedBufferRange` / `NoLoopCarriedMemoryDep` / `NoLoopCarriedSsaDep` 等）は展開と同一トランザクションで生成・登録する（初期状態 `ReprReady`、Stage 3 の `AliasEpoch` 依存事実は `MachineOnly`）。**
  - `DenseLoopKernel` のコールバック本体 `body_slot` を構造化 `Loop` へ展開し、捕捉値の所有権を次の 4 パターンで厳密処理する（0 反復・全異常出口を含む）：

    | 捕捉形態 | ループ内利用・終了時処理 |
    |---|---|
    | **共有クロージャ環境からの借用** | 借用終了後、**この呼出しが取得した環境ハンドル所有権のみ `Drop`**（環境フィールド自体の `Drop` 禁止） |
    | **一意環境（`rc == 1`）からの `Move`** | 取り出した所有値を各出口（0 反復・異常出口含む）で 1 回消費し、**空になったクロージャ環境殻自体は全出口で `DropRaw` 解放する**（`EMELA_LEAK_CHECK` exit 99 防止） |
    | **呼出元所有値からの借用** | 借用終了のみ（ループ出口での解放なし） |
    | **反復結果へ捕捉値を格納** | 必要な所有権を各反復で `Dup` または適法に移譲 |

  - ループ内新規割当（例：`Array.map(a, |_| Array.repeat(0, n))`）の動的割当回数・`RETURNS_FRESH_ARRAY`・効果境界をそのまま保全する。
2. **（必須）共同 SCC 固定点（逃避解析 ＋ 借用推論［`BorrowNoEscape` 含む］＋ `RequiresO1Unshared`［一般クロージャ捕捉変数・展開済みループ含む］＋ `HostPin` ヒープ逃避 ＋ 短寿命 `Bytes.slice` 非逃避判定）→ `ResSig` freeze**：
   - `Stack` 値は `Borrow` 引数にのみ渡せる。
   - `Array.set` に届く非共有仮引数（および捕捉変数）・自己末尾再帰で別値を受ける仮引数・`@external suspend fn` の `String`/`Bytes` 引数は `Owned` 強制（`HostPin` はヒープ昇格＋逃避強制）。
   - `State.get` / `Queue.take` 由来値は `SUSPENDS` / `WRITES_MUT(same StorageId)` 越しの `Borrow` 禁止。
3. **配置・局所洗練**：
   - （必須）SRA / `ResRegion(Stack | FiberFrame | HeapArena)`（中断跨ぎ `Stack` 禁止）。保持・逃避があれば中断の有無にかかわらず `HeapArena` を優先する。保持されずフレーム内で中断を跨ぐ値は `FiberFrame` に置き、所有する生存値を `Frame` の pc 別 `Drop` 表で追跡する。
   - （コード本体パレート・`Dev` のみ省略可）**非逃避・短寿命 `Bytes.slice` のゼロコピー借用化**：結果が関数外・ヒープ・`Owned` 引数・`@external suspend fn` へ逃避せず、生存区間全体で元 `Bytes` が `Borrow` 生存（かつ SSO 移動・中断跨ぎで無効化されない）場合に `BytesBorrowSlice(base: Borrow, clamped_off, clamped_len)` へ降下する。**両端を個別に `[0, size(b)]` へクランプ（`lo`, `hi`）してから `len = (hi > lo) ? (hi - lo) : 0` を求め、`len == 0` は `ptr = NULL`（`NULL` へのポインタ加算禁止、C11 `memcpy`/`memcmp` に `len == 0` を渡さない［C11 7.24.1］、`[api.std.bytes]` L385）**。`BytesBorrowSlice` を関数引数へ渡せるのは **`BorrowNoEscape`（`Dup`・格納・返却なし）な intrinsic・インライン展開・専用 `(ptr, len)` クローン**に限定し、それ以外（通常呼出・レコード格納・返却・所有権移譲）は **`MaterializeBytesSlice(base, off, len)`**（O(len) コピー、`[api.std.bytes]` L399）で実体化する。長寿命の暗黙部分ビューは禁止（Non-Goal）。
   - （必須）**`@external` 境界での共通 String/Bytes 処理**：`String` の **U+0000 検査（呼出前かつ `HostTask` 登録前に defect）と NUL 終端**を同期・`suspend`・`@export` 戻り値で共通化する（`Bytes` には適用しない、`[ext.boundary]` L118）。同期 `@external fn` の SSO 値は一時スタックバッファまたはヒープ渡し、`@external suspend fn`（`HostPin`）は必ずヒープ昇格して `HostTask.pins` へ所有移譲する。
4. **（必須）2 ステップ 1→N / 1→0 表現展開**（§1.2 の型付き射影写像・`guard` 証拠トークン・`BytesBorrowSlice`・`AssertInstance`・`FactTable` 全参照 ID 一括更新 → 不変スライス共有維持で新プールへ 1 回書出し＋疎テーブル同時更新 → 旧プール破棄；写像不能な事実はフェイルクローズで tombstone 化）。
5. **Core 所有権・RC・線形 `Unique`・`Reuse`・非再帰 `Drop`・`List`-TRMC・`TargetFastPathTable` 最終適合判定**：
   - （必須）線形 `Unique` トークン（動的 `rc == 1` かつ静的生存 `Borrow` 空、一般クロージャ消費規約による捕捉値 `Move` 含む、`RequiresO1Unshared` サイト直前の余剰 RC 消費）。
   - （コード本体パレート・`Dev` のみ省略可）**`..expr` レコード更新の `Reuse` その場上書き**（`type` / `error` / フィールド付き `handler` 共通）：明示フィールド式を左→右評価した後に `..expr` を最後評価（`[dyn.order]` L8）。**明示フィールドと `..expr` が正常完了するまで旧オブジェクトを変更しない**。`BoxedHeap` で **線形 `Unique<Record>`（フィールド由来の `BytesBorrowSlice` を含む全生存 `Borrow` 終了を、所有元 ID と静的な借用生存区間で追跡し、Stage 3 で `AliasEpoch` へ射影）**を取得でき、`ReprId`/`TypeLayout` 一致なら変更フィールドのみ上書きし旧値のみ `Drop`（継承フィールドの `Dup`/`Drop` ゼロ）；`AllocationClass` のみ一致（型引数変化等、`[data.type]` L59）なら同じ `Unique<Record>` 前提で通常 `Reuse`；不一致または非 `Unique` なら新規割当。`UnboxedValue` は 1→N 展開で既に無割当。明示フィールドの重複は型検査（E3104）で拒否し、IR に残れば Verifier エラーとする。BoxedHeap の旧オブジェクトは ..expr の正常完了時に生存（参照数 1 以上）していなければならず、違反は旧値の Drop・上書きより前に検出する IR 不変条件違反とする（言語の defect ではない）。`AllocationClass` のみ一致する `Reuse` でも、明示指定で上書きする旧値を各 1 回 `Drop` し、継承値は `Dup`・`Drop` なしで移す。
   - （必須）**非再帰 `Drop`**：`rc == 0` の `DeadButAllocated` ノードを RC ヘッダ／`RcShape` 予約リンク欄で作業リストへ連結 → 子の参照を処理 → 最後に物理 `free`（UAF ゼロ・O(1) スタック；`InlineSSO` は上記タグ別表に従う）。
   - （`OptPolicy` 連動）**Core `List`-TRMC（高速化専用）**：`ResSig` 維持ラッパ＋内部ワーカー、安全空センチネル初期化で全 `ExitSet \ {Normal}`（`InterruptPoint` 含む）に安全化。Opt-In 汎用 ADT TRMC。任意でブロック内 `BindNode` を 1 回線形化（`FactTable`・`rev_deps`・`dep_ver`・関数ヘッダ常設の `FuncFactCounters` 原子張り替え）。
   - **`TargetFastPathTable` 最終適合判定（`FactTable` 空なら O(1) no-op）**：Stage 2.1b で展開・固定点・RC 挿入済みの本体に対して、確定済み `Unique`・`BorrowNoEscape`・`rev_deps` を照合し、下位高速化 API 経路を確定する。**Stage 2.2 以降の不適合・失効時の降格先は `canonical_fallback` ではなく、同一オペランド・`UseMode`・所有権・`ExitSet` かつ意味論同値なスカラーループ**に限定し、§5 `OptRemark(FastPathDowngraded)` へ記録する。
6. **`Frame` 構築（必須）＋ Frame Packing（`OptPolicy.frame_packing_level` 連動、`Dev` 省略時も同一 `pc` 初期化/`Drop` 表は厳密維持）**：
   - `SUSPENDS_OUTWARD | HAS_INTERNAL_SUSPEND` のみ。全中断点・全 `UnwindEdge`・cleanup 経路を含む生存解析に基づき、生存期間の重ならない変数を同型スロットまたは C11 `union` 状態構造体へ重ね合わせる。`Completion`・`cleanup_cursor`・入れ子 `mask_bound` 退避・`release_pc`・`wait_slot` を収容する。
   - **初期化状態・active member 一致契約**：**同一 `pc` に合流する全経路で所有値・初期化済み集合・active member を一致させる**（異なる場合は `pc` を分割、または動的な初期化ビット＋active member 識別子を保持する）。`LaunchUnwind`・`ReleaseCutOff`・未完了 `wait_slot` も含めた `pc` ごとの厳密な所有値 `Drop` 表を生成する。
7. **（`OptPolicy` 連動、`emit_facts == false` 時は無効）ターゲット別ループベクトル化（`Core.SIMD`）**：Direct Assembly（および将来 WASM SIMD）向けのみ Stage 2.7 で実行し、Stage 3 で最終出力する（**C11 既定経路では実行しない**）。**主経路は上位から引き渡された検証済み `FastPathPlan`（`DenseLoopKernel` 等）＋ `VerifiedFact` の直接消費**。一般ループ補助経路（`UniqueInPlaceOutput` その場更新 `SourceLoop` 含む）は、**既存スカラーループの `ResSig`・所有権/`UseMode`・`ExitSet` を変更せず、すべての `required_facts` が `Proved` の場合に限り直接 `Adopted { point: ResourcePostRC, ... }` を新規生成**する（1 件でも未達なら元ループを無変更維持；証明なし SIMD 化禁止）。初期版は**中断・異常出口・cleanup 境界のない閉ループ**に限定（`Frame` 破壊防止）、反復間独立性（`IndependentMap` / 厳密正規形 `ReassociableReduction`）・厳格 binary64 非再結合（`StrictBinary64Ordered`）・**末尾（remainder）スカラー処理・`required_facts` 保持**を必須化する。
8. **（必須）`ResourceVerifier`**：`PendingRepr` / `NeedsRepr` 残存禁止、論理 CFG 支配、`guard` 証拠トークン支配、**残存 `Valid` 事実および高速化命令の `required_facts` 欠落チェック＋3 値 `Proved` 検証（`Refuted`/`Unknown` はエラー；`FactTable` 空時は再証明のみ省略し §2.4(4) の空テーブル整合カウンタ不変条件を検証）**、全 `ExitSet`（`propagate_pad`・`release_abort_pad`・連鎖 cleanup pad 含む）、線形トークン（`Unique`/`Reuse`/`ListHole`）、`Dup`/`Drop`/`DropRaw` 収支、`Borrow`/`BytesBorrowSlice`/`BorrowNoEscape` 非重複・寿命、一般クロージャ含む `RequiresO1Unshared`、`Frame` Packing 非干渉・同一 `pc` 初期化状態・`pc` 別 `Drop` 整合、`HostPin` ヒープ昇格・U+0000 検査を検証する。

#### Stage 3（`Resource` → `Machine` → コード生成、SCC `MachSig` freeze → 関数単位 in-place 降下）
- `GlobalInvariant` は `StaticConst` 等の永久不変領域のみ。`Borrow` 不変性・`Unique` 排他性は、Stage 2 の検証済み借用生存区間を射影して有効開始／終了点を持つ **`AliasEpoch`** として付与（**`AliasEpoch` 依存は Stage 3 以降の事実のみ使用可**）。
- **ターゲット出口 ②：WASM（WASI 0.3 準拠）**：
  - 非中断関数：構造化制御維持＋`DemoteUnwindArgs`（並列コピー）で直接出力。
  - 中断あり関数：共通 **`StateMachine`**（`br_table`）。
  - `BulkFill`/`BulkCopy` は証明付きのまま `memory.fill`/`memory.copy`（`count = max(0, count)`・検査付き `byte_len`）、`BulkByteCompare`/`BulkScan` は WASI 0.3 外部インポートを増やさず内部ループまたは通常経路、`DenseLoopKernel` はインライン展開済みスカラーループとして出力する（`FactTable` 空時は自動的に `canonical` 降下）。
  - CLI world / HTTP service world を分離し、HTTP は **`ResponseCommitted` と `LaunchFinished` を分離**（WASM インスタンス保持終了は `LaunchFinished` に紐付け、`[lib.http-service]` L238・`[target.wasm.output]` L11）。global exhaustion は発火させない。
  - **WASM `MachineVerifier`**：書戻し網羅、再開点ごとの `Frame` スロット初期化、`ExitSet` 全分岐、**`guard`（述語・対象・支配）・メモリバージョン・`Unique` 由来 `AliasEpoch`・空テーブル整合カウンタ検証・残存 `Valid` 事実および消費後の高速化命令に紐付く `required_facts` の欠落チェック＋3 値 `Proved` 検証**を行う。
- **ターゲット出口 ③：Native C11（`[target.native]` / `[target.native.cc]` / `[cmd.compiler]` 準拠）**：
  - 単一の C コンパイラ起動で `-std=c11` を含む**コンパイラ非依存の静的 `flags`** を `emela build` と `emela compiler emit` で完全共有する（`EMELA_CC` 実行時プローブ禁止）。`EMELA_CC_ARGS` は `[target.native.cc]` に従い**全ソースファイルおよびライブラリの後ろ（コマンドライン末尾）**へ配置する。
  - 厳格な binary64 演算では各演算の丸めを保存し、積和の暗黙の融合・再結合を禁止する。生成 C は処理系に依存せず同一とし、#pragma STDC FP_CONTRACT OFF は、これを無視する処理系（GCC 16 で確認）を除外するプリプロセッサ条件で囲む。非融合を保証できない処理系向けの volatile double 一時変数等も、同じくプリプロセッサ条件で選ぶ。末尾の `EMELA_CC_ARGS` による意味変更（例：`-std=gnu11` で融合が有効になる場合）は [target.native.cc] の保証除外に従う。`OptPolicy.cc_opt_level`（`Speed: -O3` / `Balanced: -O2` / `Size: -Os` / `LowMemory:` [#175](https://github.com/emela-lang/spec/issues/175) で `-Oz` が必須化されれば `-Oz` 単一、`-Os` のみ必須化なら `-Os` 単一［両同時出力なし］ / `Dev: -O0`）の `flags` 出力は **[#175](https://github.com/emela-lang/spec/issues/175) 決着に対するパラメータ化契約**とし、現行最小要件 `[target.native.cc]` 下では未規定 `-O*`/`-ffp-contract=off` を既定 `flags` へ混入させない（`--profile` 拡張 `-g`/`-fno-omit-frame-pointer`/asm ラベルは通常ビルドと分離）。
  - **C11 厳格エイリアス（TBAA）＋内部表現契約**：全ヒープ構造体は先頭メンバに `struct Hdr h;` を埋め込みヘッダは必ず `h` 経由でアクセス、`Bitcast` は TBAA 用通常 `memcpy`（証明必須高速化命令と別種別）、スタック領域・`Frame` Packing・SSO は実型宣言または C11 `union`（文字配列型パニング禁止）。**内部格納の `Bool` と `Enum` タグは `uint8_t` 等の固定幅符号なし整数とし、`_Bool` は `[ext.boundary]` 外部関数プロトタイプのみに使用する（C11 6.3.1.2）**。
  - **C11 制御・整数安全降下**：非中断関数は構造化制御＋`goto` cleanup、中断あり関数は共通 **`StateMachine`**（`switch`）。`SignedDiv`/`SignedRem`（`MIN/-1` wrap）、`UnsignedDiv`/`UnsignedRem`、`ShiftChecked(kind)`（`Left | ArithRight | LogicalRight`；`<0` defect / `>=width` 0 or -1、`shift_right_unsigned` は符号付き型でも `LogicalRight`）、幅明示符号なしラップ演算、`UInt8` 明示キャスト、`len == 0` 時の `memcpy`/`memcmp` 回避、`for (;;)` 無限ループ。
  - **`C11KernelOutline`（`emit_facts == false` 時は補助経路含め無効）**：**主経路は上位から引き渡された検証済み `FastPathPlan`（`DenseLoopKernel` 等）＋ `VerifiedFact` の直接消費**。一般ループ補助経路（`UniqueInPlaceOutput` その場更新 `SourceLoop` 含む）は、**既存スカラーループの `ResSig`・所有権/`UseMode`・`ExitSet` を変更せず、すべての `required_facts` が `Proved` の場合に限り直接 `Adopted { point: MachineOutline, ... }` を新規生成**する（1 件でも未達なら元ループを無変更維持；証明なしでの `restrict` 関数生成禁止）。`EnsureUnique`・境界検査・**アクセス範囲／由来による `restrict` 非重複（同一ベースは単一ポインタから派生し、捕捉値・暗黙 RC アクセスを含めて検査）**・**反復間依存＆厳格 FP 順序保存（`StrictBinary64Ordered`）**・外出しコスト閾値（`OptPolicy` 連動）をすべて満たす最内ループを `static` 関数へ外出しし、素直なループのまま自動ベクトル化を引き出す。`BulkFill`/`BulkCopy`/`BulkByteCompare`/`BulkScan` は証明付きのまま `TargetFastPathTable` で直接 `memset`/`memcpy`/`memcmp`/`memchr`（すべてポインタ形成前の空長ガード・検査付き `byte_len` 付き）へ降下する（`FactTable` 空時は `canonical` 降下）。
  - **C11 `MachineVerifier`**：`DemoteUnwindArgs`、`StateMachine`、`Frame` 初期化/Packing、`AliasEpoch`/`restrict`、TBAA、`ExitSet` 全分岐、**`guard`（述語・対象・支配）・メモリバージョン・空テーブル整合カウンタ検証・残存 `Valid` 事実および消費後の高速化命令に紐付く `required_facts` の欠落チェック＋3 値 `Proved` 検証**を行う。
- **ターゲット出口 ④：実験的 Direct Assembly（非 SPEC 実験ターゲット）**：
  - トランザクション **`FlattenRegion`**（全 `ExitSet` 収集 → `Completion` 値による共有 `release` ディスパッチまたは `OptPolicy` 閾値［cold 経路サイズ増加拒否含む］に応じた小 `release` 複製［`AssertSiteId`・ハンドラ名・1 回実行契約維持］→ 所属・エッジ張替え → `FactTable`・必須証明 ID 更新 → 支配木失効）。共有には全流入辺で（領域、`AssertSiteId`、ハンドラ名）が一致し、同一の `Completion` に対する転送先 pad が一意であることを要求する。満たさない共有は行わない。事実の再配置時も対象自身の版付き依存と前提事実の DAG を検証してから公開する。
  - **`Machine(Flat)` Verifier**：支配木・**`guard`（述語・対象・支配）・メモリバージョン・`Unique` 由来 `AliasEpoch`・空テーブル整合カウンタ検証・残存 `Valid` 事実および消費後の高速化命令に紐付く `required_facts` の欠落チェック＋3 値 `Proved` 検証**・`Frame` 生存・cleanup 1 回実行を再検証。
  - Stage 2.7 生成済みの `Core.SIMD`・`MustTail`（ABI 適合・未実行 cleanup なし・スタック引数寿命を検証；自己末尾再帰保証自体は Stage 1 `Loop` 化で完結）・`BareABI`・cold defect スタブをターゲット固有バックエンドへ渡す。

---

## 5. AI 支援向けの構造化最適化診断フック（Optimization Remarks、非規範 `DebugMeta`）

実行意味論に一切影響しない `DebugMeta` 側フック。オプション有効時のみ機械可読（JSONL 等）で出力し、最適化不適用・データ型変更候補・API 改善候補を AI や開発者へ正確に返す。

**決定性・非干渉契約**：診断 ON/OFF の切替によって、**論理 ID 発行順・ハッシュ走査順・最適化予算・パス選択・生成コードの意味論**がいっさい変化しないことを必須とする。**複数理由が存在する場合は固定優先順位で主理由を選択し、複数理由は安定整列して出力する。診断は既存 ID を読み取り専用で参照し、新規 `FactId` 等を発行せず専用の診断バッファへ書き出す。**

```text
OptRemark {
  stage:         Stage1 | Stage2 | Stage3
  pass:          String
  kind:          MissedOpt | CopyInserted | LayoutHint | ApiHint | KernelRejected | FastPathDowngraded
  span:          { file_path, line, col }
  fn_symbol:     String
  reason_code:   String
  cause_binding: Option<String>   // 例: rc > 1 を引き起こした変数・クロージャ捕捉・コンテナ名
  evidence:      StructuredJson   // 数値・型レイアウト・エイリアス原因、および OptPolicy 制約
                                  // （policy_preset / budget_key / estimated_cost / threshold / hotness_depth）
  action_hint:   CurrentSpec(suggestion) | FutureSpecCandidate(feature_name)
}
```

| 発生 Stage | 記録対象 | 出力例・`action_hint` の区分 |
|---|---|---|
| Stage 1 | **ループ内 `String.length`** | 書記素クラスタ走査（O(n)）がループ内で繰返し実行される。`CurrentSpec`: ループ外移動（**バイト数が目的の場合のみ** `String.byte_size` を検討、`[target.string]`）。 |
| Stage 1 | **`State` 非昇格** | `StorageId` 共有・異常終了し得る非インライン書込呼出し・`TestClock` 等。`CurrentSpec`: 局所分離または非共有化。 |
| Stage 2 | **`Array.set` / `..expr` 共有コピー** | `rc > 1` になった具体的 `cause_binding`（別名変数・クロージャ捕捉・コンテナ束縛）。`CurrentSpec`: 最終使用移動・不要束縛解消。 |
| Stage 2 | **`Array[Record]` 偏重フィールド参照** | 大レコードの一部フィールドのみ反復参照するループ（AoS キャッシュミス）。`CurrentSpec`: 手動並列配列分割 / `FutureSpecCandidate("SoaArray[R]")`。 |
| Stage 2 | **`Array[Array[T]]` 二重添字・入れ子更新** | 2 段間接参照・内側行コピー発生。`CurrentSpec`: 1 次元平坦化 / `FutureSpecCandidate("Array2D" \| "Array.update")`。 |
| Stage 1〜3 | **`FastPathPlan` 降格（`FastPathDowngraded`）** | 上位から引き渡された事実／計画が失効・`Unknown`・`OptPolicy` 閾値未達となり降格。狙った下位高速化 API 名（`target_api`: `memset`/`memcpy`/`memcmp`/`C11KernelOutline`/`Core.SIMD` 等）、失効 `reason_code`、`cause_binding`、`OptPolicy` 予算情報を記録。 |
| Stage 3 | **`C11KernelOutline` / `Core.SIMD` 非適用** | `restrict` 非重複未証明・反復間依存・厳格 FP 順序制約・ループ内異常/中断・`OptPolicy` コスト閾値未満。`CurrentSpec`: ループ構造分離・プリセット見直し等。 |

---

## 6. 将来の言語／std 拡張の受け皿（現行 SPEC スコープ外）

現行 `upstream/main` SPEC とは厳格に分離した上で、将来の言語／std 拡張を Core IR の破壊的変更なしに受け入れるための予約拡張点のみを以下に定義する。

1. **複数バッファ束 ＋ 列単位 `Unique` / `AliasEpoch`（将来の `SoaArray[R]` 等向け）**：
   - 単一論理値に複数の独立バッファポインタを束ね、列ごとに独立した線形 `Unique` トークンおよび `AliasEpoch`（C11 `restrict` ポインタ列・Assembly ベクトルロード対象）を発行できるよう、`Repr` と `AliasEpoch` の ID 空間を拡張可能に保つ。
2. **単独所有（`rc == 1`）前提の更新 intrinsic 受け皿（将来の `Array.update` / `Array2D` / `HashMap` / `BytesSlice` 向け）**：
   - 既存の線形 `Unique` トークン・`RequiresO1Unshared` 義務伝播・`Reuse` 基盤をそのまま流用し、単独所有保証の下で動作する高階更新（例：`Array.update(a, i, f)`）、連続 2D 配列（`Array2D`）、ハッシュベース更新系（`HashMap`）、およびユーザー明示型としてのサブスライス（`BytesSlice`）を追加できる余地を保持する。
   - これら将来の言語／std 拡張も、**同一の `VerifiedFact` ＋ `FastPathPlan` ＋ `TargetFastPathTable` ＋ 証明付き高速化命令契約**で下位高速化 API へ無損失引き渡しできる。
3. **再掲 — 現行 IR の Non-Goals**：自動 `SoAArray` 化、自動 `TakeSlot`/`PutSlot`、`Map` 自動ハッシュ化、暗黙自動並列化、暗黙 FMA / FP 再結合、長寿命の暗黙部分ビューは将来拡張の受け皿とは混同せず、自動最適化の非目標として固定する。
