# AGLS Technical Protocol Specification (v1.1-Draft)

**The AI Genetic Lineage Standard (AGLS)** — Formal Engineering Specification for Training Attribution, Cryptographic Lineage DAGs, Spectral Fingerprinting, and Privacy-Preserving Local Metering.

---

## 1. Architectural Overview

AGLS separates **distributed parameter optimization** (standard gradient descent across dense or Mixture-of-Experts weights) from **discrete causal feature attribution** (sparse feature circuits). Model weights remain completely unfrozen and free to generalize out-of-distribution, while a lightweight observer layer records cryptographic lineage whenever prediction errors exceed a calibrated threshold ($\mathcal{L} > \varepsilon_{\text{loss}}$).

The protocol consists of four deterministic pipelines:
1. **Training-Time Causal Attribution:** Binding verified training data cohorts (`Pool X`) to sparse feature circuits during backpropagation.
2. **Genetic Transformation & Recombination:** Propagating SHA-256 lineage shares across fine-tuning, distillation, quantization, pruning, RLHF, and synthetic generation.
3. **Cryptographic & Spectral Binding:** Tying the Genetic Lineage Manifest to model weights via both file hashes and spectral/behavioral weight fingerprints.
4. **Local Enclave Inference Metering:** Computing per-author royalty splits inside the operator's local compute boundary while discarding prompts, outputs, and raw `feature_id` telemetry.

---

## 2. Training-Time Causal Attribution

### 2.1 Pool X Data Ingestion & Provenance Hashes
Every training document $d \in \mathcal{D}$ must carry a verifiable provenance record prior to batch ingestion:
* **Tier-0 (`TIER_0_COMMONS`):** Audited public-domain corpora (e.g., pre-1928 works, pure mathematical proofs, fundamental physical constants, foundational grammar datasets).
* **Tier-1+ (`TIER_1_AUTHORED`):** Creator-verified works bound to a cryptographic author identifier `author_id` (or multi-author split vector $\mathbf{a}_d$) and content digest $H(d) = \text{SHA-256}(d)$.

### 2.2 Sparse Feature Circuit Isolation
To resolve neural superposition without degrading model capability, AGLS tracks attribution across a **Sparse Feature Layer** (implemented natively via Top-$k$ Sparse Autoencoders, Transcoders, or MoE expert routing gates) mapped onto residual stream activations $\mathbf{x}_l \in \mathbb{R}^{d_{\text{model}}}$ at designated checkpoint layers $l \in \mathcal{L}_{\text{audit}}$:

$$\mathbf{z}_l = \text{TopK}\!\left(\mathbf{W}_{\text{enc}}(\mathbf{x}_l - \mathbf{b}_{\text{pre}}) + \mathbf{b}_{\text{enc}},\; k\right)$$

Each active coordinate $i \in \text{supp}(\mathbf{z}_l)$ defines a discrete `feature_id` $= (l, i)$.

### 2.3 Loss-Triggered Lineage Binding ($\mathcal{L} > \varepsilon_{\text{loss}}$)
During standard forward/backward passes over a training batch $B$:
1. **Zero Loss = Zero Claim:** If token cross-entropy loss satisfies $\mathcal{L}(x_t) \le \varepsilon_{\text{loss}}$, the model already possesses the underlying knowledge; zero lineage update is recorded.
2. **Gradient-Weighted Circuit Attribution:** When $\mathcal{L}(x_t) > \varepsilon_{\text{loss}}$, AGLS reuses the existing backward gradient $\mathbf{g}_l = \nabla_{\mathbf{z}_l} \mathcal{L}(x_t)$ already computed during backpropagation, avoiding extra forward/backward passes. The causal contribution $c_{l,i}(x_t)$ of feature $(l, i)$ to resolving the prediction error is:

$$c_{l,i}(x_t) = \max\!\left(0,\; -z_{l,i}(x_t) \cdot g_{l,i}(x_t)\right)$$

3. **Multi-Epoch Cohort Accumulation:** To eliminate batch-order lottery bias, raw causal scores $c_{l,i}$ accumulate across shuffled multi-epoch cohorts rather than single-pass updates. At convergence, each `feature_id` $f = (l, i)$ normalizes its accumulated shares across all contributing documents $d$:

$$s_{f,d} = \frac{\sum_{e=1}^{E} \sum_{x_t \in d} c_f^{(e)}(x_t)}{\sum_{d' \in \mathcal{D}} \sum_{e=1}^{E} \sum_{x_t \in d'} c_f^{(e)}(x_t)}, \quad \text{where } \sum_{d} s_{f,d} = 1$$

### 2.4 Misfire Penalties & Noise Suppression
To prevent noisy or polysemantic features from draining inference royalties:
* During held-out validation passes on verified Tier-0 baseline benchmarks, any Tier-1+ feature $f$ that fires with high activation magnitude ($z_f > \tau_{\text{fire}}$) without reducing target loss receives a **Misfire Penalty** $\gamma_f \in [0, 1]$:

$$
\gamma_f = \exp\!\left(-\lambda_{\text{mis}} \cdot \max\!\left(0,\; \frac{N_{\text{misfire}}(f)}{N_{\text{eval}}(f)} - \frac{k}{N}\right)\right)
$$

* Effective inference weight is scaled by $\tilde{z}_f = \gamma_f \cdot z_f$. Features firing above the random $k/N$ baseline decay exponentially toward zero effective weight ($\gamma_f \to 0$), suppressing non-royalty noise.

---

## 3. Genetic Transformation & Lineage Inheritance Rules

AGLS models lineage as an append-only **Directed Acyclic Graph (DAG)** of SHA-256 manifest hashes. No downstream transformation can reset upstream human shares to zero.

| Transformation Type | Inheritance & Recombination Rule |
| :--- | :--- |
| **Fine-Tuning / LoRA (`ΔW`)** | Base model manifest $M_{\text{base}}$ is preserved intact. Newly trained adapter features $f_{\text{new}}$ bind to fine-tuning Pool X data; modified base features blend shares proportionally to parameter delta magnitude $\|\Delta W_f\|_2$. |
| **Distillation (`Teacher → Student`)** | Student feature $f_S$ inherits the weighted lineage vector of the Teacher features $\sum_j \alpha_{S,j} M_T(f_j)$ weighted by KL-divergence alignment $\alpha_{S,j}$, plus any new Pool X distillation corpus shares. |
| **Quantization & Pruning (`Gene Editing`)** | Post-training compression (`FP16 → INT4`, structured/unstructured pruning) preserves the exact parent lineage shares $s_{f,d}$ for all surviving circuits and appends a signed transformation record to the manifest DAG. |
| **RLHF & Self-Play** | Policy optimization updates inherit 100% of the SFT/base model's genetic manifest unless the operator proves via audited training logs that initialization and rollouts operated exclusively on `TIER_0_COMMONS`. |
| **Synthetic Data Generation** | Every synthetic token sequence $y_{\text{syn}}$ generated by Model $A$ embeds a cryptographic lineage header $M_{\text{syn}}(y)$ equal to the inference-time feature activation distribution of Model $A$. Training Model $B$ on $y_{\text{syn}}$ treats $M_{\text{syn}}(y)$ as its upstream Pool X ancestor. |
| **Runtime RAG & Long-Context** | External documents $d_{\text{ctx}}$ injected into a commercial prompt context or vector retrieval window are treated as **virtual runtime features** ($f_{\text{ctx}}$) with $s_{f_{\text{ctx}}, d_{\text{ctx}}} = 1.0$, weighted by context lexical overlap and capped at $\le 1.0\times$ parametric circuit energy to prevent context-stuffing dilution unless covered by a verified direct runtime license flag. |

---

## 4. Genetic Lineage Manifest Schema & Weight Binding

### 4.1 Canonical Manifest Format (`agls-manifest.json`)
Every compliant model ships with a signed manifest containing:
* `manifest_version`: `"1.1"` (implemented in `poc/trainer.py` with top-8 decoder SVD `spectral_fingerprint`)
* `model_id` & `parent_manifest_hashes`: Array of upstream SHA-256 manifest digests (empty only for from-scratch base models).
* `weight_sha256`: SHA-256 digest of the serialized model checkpoint tensors.
* `spectral_fingerprint`: Compact singular-value decomposition (SVD) signature of core attention/MLP weight matrices + deterministic canary-prompt activation digest (ensuring `FP16 → INT4` quantization or minor noise perturbation cannot disguise lineage if the manifest file is stripped).
* `tier0_certification`: Merkle root of audited `TIER_0_COMMONS` datasets used.
* `feature_table`: Compact binary or JSON mapping of `feature_id` $\rightarrow$ `[(author_id, share_weight, misfire_factor), ...]`.
* `auditor_signature`: Cryptographic signature from an accredited AGLS verification node.

---

## 5. Privacy-Preserving Local Metering Protocol

To guarantee zero leakage of enterprise prompts, outputs, or internal business topics, inference metering executes strictly inside a **Local Metering Enclave** (e.g., NVIDIA H100/B200 Confidential Compute TEE or cryptographically attested on-premise daemon) inside the operator's firewall.

### 5.1 Per-Token Enclave Execution Flow
For each generated commercial token $t$ (external API, edge deployment, or internal enterprise workflow):
1. **Capture Sparse Activations:** Read active non-zero features $\mathcal{A}_t = \{f : \tilde{z}_f(x_t) > 0\}$ plus any active runtime RAG/context document references $\mathcal{C}_t$.
2. **Compute Local Attribution Weights:** Normalize activation energy across Tier-0 and Tier-1+ features:

$$w_f(t) = \frac{\tilde{z}_f(x_t)}{\sum_{f' \in \mathcal{A}_t \cup \mathcal{C}_t} \tilde{z}_{f'}(x_t)}$$

3. **Accumulate Author Payout Ledger in RAM:** Multiply token royalty rate $R_{\text{token}}$ by $w_f(t) \cdot s_{f,d}$ and increment the in-memory accumulator `payout_due[author_id]` (and `payout_due["TIER_0_COMMONS"]`).
4. **Immediate Telemetry Destruction:** Immediately discard prompt tokens, output tokens, and the `feature_id` vector $\mathcal{A}_t$ from enclave memory. Raw feature firing logs never touch persistent disk or external networks.

### 5.2 Signed Epoch Settlement Export
At the end of each billing epoch (e.g., every 24 hours or 100M tokens), the Local Metering Enclave outputs a minimal, signed settlement payload to the clearinghouse:

```json
{
  "operator_id": "op_98a7f6c2",
  "manifest_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "epoch_start_utc": "2026-01-01T00:00:00Z",
  "epoch_end_utc": "2026-01-02T00:00:00Z",
  "total_commercial_tokens": 482910400,
  "tier0_commons_payout_usd": 144.87,
  "author_payouts_usd": {
    "auth_0x41f9...": 12.40,
    "auth_0x88b2...": 4.18
  },
  "enclave_attestation_quote": "BASE64_HARDWARE_TEE_SIGNATURE"
}
*(Note: In `poc/metering.py`, `sign_metering_receipt()` includes `prompt` and `output_text` in the local debug receipt for verification auditing; production hardware TEE enclaves strip prompt/output fields prior to external clearinghouse export.)*
```

---

## 6. Verification & Compliance Audits

1. Pre-Deployment AI-BOM Check: Government procurement gateways and cloud hosting providers verify that manifest_sha256 matches both the model's weight_sha256 (or spectral_fingerprint for quantized variants) and a valid auditor_signature.
2. Canary-Probe Challenge: During unannounced compliance audits under Section 5.3 of the Act, inspectors submit standardized Pool X canary prompts to commercial endpoints and verify that reported epoch settlement distributions match expected feature circuit activations within calibrated statistical tolerance under deterministic greedy decoding ($\text{temperature} = 0$).


