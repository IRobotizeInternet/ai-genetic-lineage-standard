# AGLS Executable Proof-of-Concept (`poc/`)

A self-contained, deterministic PyTorch implementation of **The AI Genetic Lineage Standard (AGLS)** trained on **50 public-domain scientific, mathematical, and literary passages** (Newton, Euclid, Shakespeare, Emily Dickinson, Edgar Allan Poe, Walt Whitman, Shelley & Keats, and Herman Melville).

**Why This Prototype Matters (Constructive Disproof of the "Impossible" Claim):**
To prove an engineering claim is *possible* at scale requires a full cluster, but to **disprove an impossibility claim** ("neural superposition makes per-token creator metering and privacy-preserving attribution mathematically impossible") requires only one clean, deterministic counterexample.

This self-contained suite proves end-to-end that neural weights can remain unfrozen to generalize while discrete sparse feature circuits bind training provenance, meter per-token royalties inside a signed local enclave, survive synthetic laundering and KL logit distillation, resist RAG context-stuffing dilution, and fail-fast under enforced statutory audits when unlogged data is hidden.

---

## 1. Quick Start (Single-Command Verification)

### Pull & Run Directly from GitHub Container Registry (Zero Setup)
Run the pre-built multi-architecture image (`linux/amd64` & `linux/arm64`) with a single command:

```bash
docker run --rm ghcr.io/irobotizeinternet/agls-poc:latest
```

### Build & Run Locally from Source
```bash
docker build -t agls-poc ./poc && docker run --rm agls-poc
```

---

## 2. Module Architecture

```text
poc/
├── corpus.py      # 50-passage Pool X dataset (Tier-0 Commons vs. Tier-1+ Authored IP)
├── model.py       # 2-layer Causal Transformer (multi-head self-attention) + Top-k Sparse Feature Bottleneck
├── trainer.py     # Loss-triggered gradient attribution, misfire penalties, & SHA-256 manifest builder
├── metering.py    # Local Metering Enclave (sequential per-token payouts + virtual RAG features)
├── verify.py      # 6-step automated verification & falsification test suite
└── Dockerfile     # Reproducible CPU-only container definition
```

---

## 3. Mathematical Concepts Implemented

> **From Post-Hoc Mechanistic Interpretability to Training-Time Provenance:**
> Standard mechanistic interpretability trains Sparse Autoencoders (SAEs) or Transcoders *after* pre-training to untangle polysemantic superposition into human-interpretable features. AGLS operationalizes this exact primitive **during training**—binding verified `Pool X` creator identifiers directly to Top-k sparse feature circuits via error-triggered gradient attribution ( $\mathcal{L} > \varepsilon_{\text{loss}}$ ), and validating causal ownership via inference-time circuit ablation (`Step 3`).

### A. Sparse Feature Circuit Isolation (`model.py`)
Dense hidden representations $\mathbf{h}_t \in \mathbb{R}^{d}$ are projected into a higher-dimensional sparse feature space ( $N = 192$ ) and gated via a Top-k activation ( $k = 6$ ) so every generated token activates a discrete set of `feature_id` circuits:

$$
\mathbf{z}_t = \text{TopK}\!\left(\text{ReLU}(\mathbf{W}_{\text{enc}}\mathbf{h}_t + \mathbf{b}_{\text{enc}}),\; k\right)
$$

During surgical causal verification (`Step 3`), a binary ablation mask $\mathbf{m} \in \{0, 1\}^N$ zeroes out targeted circuits ( $\mathbf{z}_t \odot \mathbf{m}$ ) to prove that removing an author's specific circuits eliminates their specialized capability while leaving other authors intact.

### B. Loss-Triggered Gradient Attribution (`trainer.py`)
During backpropagation over shuffled multi-epoch cohorts:

1. **Zero Loss = Zero Claim:** If passage loss satisfies $\mathcal{L} \le \varepsilon_{\text{loss}}$ ( $\varepsilon_{\text{loss}} = 0.05$ ), no lineage update is recorded.
2. **Causal Gradient Credit:** When $\mathcal{L} > \varepsilon_{\text{loss}}$, AGLS reuses the backward gradient $\mathbf{g}_t = \nabla_{\mathbf{z}_t}\mathcal{L}$ to compute each active feature's causal contribution to reducing prediction error:

$$
c_f(d) = \sum_{t} \max\!\left(0,\; -z_{t,f} \cdot g_{t,f}\right)
$$

3. **Normalized Lineage Shares:** Accumulated scores normalize across all contributing documents $d \in \mathcal{D}$ into fractional author weights:

$$
s_{f,d} = \frac{\sum_{e=1}^{E} c_f^{(e)}(d)}{\sum_{d' \in \mathcal{D}} \sum_{e=1}^{E} c_f^{(e)}(d')}, \quad \sum_{d} s_{f,d} = 1
$$

### C. Misfire Penalty & Noise Suppression (`trainer.py`)
To prevent noisy or polysemantic features from draining Tier-1+ royalties, each Tier-1+ circuit is evaluated against held-out `TIER_0_COMMONS` baseline passages. Circuits that fire with rate $r_{\text{mis}}(f)$ on Tier-0 text receive a penalty factor $\gamma_f \in [0, 1]$ ( $\lambda_{\text{mis}} = 0.5$ ):

$$
\gamma_f = \max\!\left(0,\; 1 - \lambda_{\text{mis}} \cdot r_{\text{mis}}(f)\right)
$$

### D. Per-Token Local Enclave Metering & Runtime RAG (`metering.py`)
For each generated token $t$, effective activation energy $\tilde{z}_{t,f} = \gamma_f \cdot z_{t,f}$ is normalized across active trained circuits $\mathcal{A}_t$ and any external runtime RAG documents $\mathcal{C}_t$ (which enter as virtual features with share $1.0$, gated by lexical token overlap and capped at $\le 1.0\times$ parametric energy):

$$
w_f(t) = \frac{\tilde{z}_{t,f}}{\sum_{f' \in \mathcal{A}_t \cup \mathcal{C}_t} \tilde{z}_{t,f'}}
$$

Per-token royalty $R_{\text{token}}$ distributes deterministically to each author:

$$
\text{Payout}(\text{author}, t) = R_{\text{token}} \sum_{f \in \mathcal{A}_t \cup \mathcal{C}_t} w_f(t) \cdot s_{f,\text{author}}
$$

---

## 4. What to Expect When Running (`verify.py`)

Executing `verify.py` runs six automated technical and statutory checks and exits with status `0` only if all assertions pass:

1. **Step 1 — Training, Unbiased Misfire Decay & Spectral Manifest (`v1.1`):** Trains Model A on 50 passages (10 `TIER_0_COMMONS` + 40 across 5 literary authors), applies excess-rate misfire penalties above the random `k/N` baseline (`gamma_f`), and writes `agls-manifest.json` (`v1.1`) bound to both `weight_sha256` and normalized top-8 decoder SVD singular values (`spectral_fingerprint`).
2. **Step 2 — Live Enclave Metering, Signed Receipt & System-Prompt Wrapper Test:** Generates Edgar Allan Poe's *"The Raven"* both directly and wrapped inside a long Tier-0 Newton physics prefix, exports a canonical `HMAC-SHA256-ENCLAVE-V1` signed receipt (`sign_metering_receipt`), and confirms sequential per-token metering defeats prompt-prefix wrapping.
3. **Step 3 — Surgical Circuit Ablation & Counterfactual Retraining:**
   * **Ablation:** Zeroes out only Poe's active circuits in Model A. Poe's poetic completion collapses (`[CAPABILITY LOST]`), while Shakespeare and Walt Whitman completions remain verbatim (`[INTACT]`).
   * **Counterfactual Retraining:** Trains a fresh model on the corpus *excluding* Poe's 8 passages and confirms `$0.000000` owed to `author_poe`.
4. **Step 4 — Synthetic Data Laundering, SHA-256 DAG & KL Logit Distillation (`distill_with_lineage`):** Trains Child Model B on Model A's synthetic text (preserving parent manifest SHA-256 hashes) AND trains a student model via temperature-scaled KL-divergence (`distill_with_lineage`), verifying that upstream `author_poe` shares survive both synthetic rollouts and logit distillation.
5. **Step 5 — Relevance-Gated, Energy-Capped Runtime RAG Metering:** Injects Herman Melville's *Moby-Dick* (`MELVILLE_EXTERNAL_DOCS`) into the runtime context window without training updates, gating payouts by lexical overlap and capping total RAG energy at `<= 1.0x` parametric energy so context stuffing cannot crowd out trained model weights.
6. **Step 6 — The Provenance Trap (Enforced `assert` Gate, Section 3.3):** Simulates a rogue operator secretly training on *Moby-Dick* (`unlogged_docs`) without logging it in `Pool X`. Enforces explicit `assert` checks confirming that specialized literary output (`"call me ishmael some years ago..."`) with `$0.000000` recorded royalty triggers a statutory audit failure (exiting non-zero if the trap fails to fire).

---

## 5. Stress-Testing & Red-Team Playground

Researchers and critics are encouraged to mount local files into the container to try breaking the attribution, metering, or ablation mechanisms:

```bash
docker run --rm -v "\$(pwd)/poc:/app" ghcr.io/irobotizeinternet/agls-poc:latest
```

---

### What the 6-Stage Verification Proves
* **Step 1 (Training & Manifest Generation):** Trains a 2-layer Causal Transformer on 50 verified passages, binding 191/192 sparse feature circuits to their contributing authors with misfire penalties ($\gamma$) and a SHA-256 weight manifest.
* **Step 2 (Live Enclave Metering & System-Prompt Wrapper):** Meters per-token royalties sequentially in real time, proving that wrapping a prompt in a long Tier-0 prefix cannot mask Edgar Allan Poe's firing circuits or block his payout.
* **Step 3 (Surgical Circuit Ablation & Counterfactual Retraining):** Zeroing out Poe's 7 active circuits collapses his poetry while keeping Shakespeare and Whitman intact, and retraining without Poe's data confirms `$0.000000` owed to him.
* **Step 4 (Synthetic Data Laundering & DAG Inheritance):** Training a child model on Model A's synthetic outputs preserves upstream human creator shares via an inherited SHA-256 parent manifest hash.
* **Step 5 (Runtime RAG / Long-Context Metering):** Injecting Herman Melville's *Moby-Dick* into the runtime context window triggers virtual feature attribution and routes `$0.015` in royalties to Melville without training updates.
* **Step 6 (The Provenance Trap Audit):** Secretly training on *Moby-Dick* without logging it triggers an immediate statutory audit flag when public inference outputs Melville's prose with `$0.000000` recorded lineage.
<img width="1420" height="820" alt="image" src="https://github.com/user-attachments/assets/f12f6af0-c909-4405-baa3-fcbfcfb301ee" />


---

### Experiments You Can Run Immediately
* **Inject Your Own Author Data (`corpus.py`):** Add new passages under a custom `"author": "author_your_name"` tag in `POOL_X_CORPUS` (use lowercase words separated by spaces so the word tokenizer maps them cleanly) and verify that dedicated circuits bind to your ID and accrue payouts during inference.
* **Test Cross-Author Polysemantic Overlap (`trainer.py`):** Lower `n_features` from `192` down to `32` or `64` in `train_with_lineage()` to force heavy feature superposition across authors, then observe how `gamma_f` misfire penalties and fractional share splits (`s_{f,d}`) divide royalties proportionally across co-contributing authors.
* **Stress-Test Multi-Generation Synthetic Chains (`verify.py`):** Chain `Model A -> Model B -> Model C` in Step 4 by feeding Model B's synthetic outputs into a third-generation model to verify that upstream human creator shares never wash out to zero across recursive synthetic training.
* **Test Tier-0 Commons Classification Gaming (`corpus.py`):** Deliberately mislabel a literary author's passages as `"TIER_0_COMMONS"` during training and inspect how `agls-manifest.json` shifts payouts from `author_id` into the `TIER_0_COMMONS` Public Human Knowledge Fund—demonstrating why Section 3.1 places the strict evidentiary burden of proof on Tier-0 claims.
* **Swap in Any Prompt or Ablate Any Author (`verify.py`):** Call `get_author_dominant_circuits(manifest_a, "author_shakespeare")` or `"author_dickinson"`, assign the returned list to `model_a.ablated_features`, and verify that only that specific author's style collapses while all other authors remain intact.

> **Scope Note (Reference Prototype, Not Production Runtime):**
> This PoC is a deterministic, CPU-runnable reference implementation designed to prove the mathematical and causal validity of AGLS primitives (`Loss > ε` circuit binding, surgical ablation, enclave metering, KL logit distillation, and DAG inheritance) and invite peer review:
> - **Attestation (`metering.py`):** Uses canonical `HMAC-SHA256-ENCLAVE-V1` signed receipts bound to `weight_sha256` and `spectral_fingerprint`; hardware TEE quotes (e.g., AWS Nitro / Intel TDX) are production-scale frontier work.
> - **Spectral Fingerprint (`trainer.py`):** Embeds normalized top-8 decoder singular values (`spectral_fingerprint`) in `agls-manifest.json` (`v1.1`).
> - **Distillation (`trainer.py`):** `distill_with_lineage` trains via temperature-scaled KL-divergence and projects teacher active-feature shares onto student gradient-attributed circuits (`α_{S,j}`); full parameter-level feature correspondence at 70B+ scale remains future engineering.

