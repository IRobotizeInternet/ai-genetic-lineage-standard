# AGLS Economics, Royalties & Shared Human Commons (`ECONOMICS_AND_COMMONS.md`)

This document specifies the economic architecture of the **AI Genetic Lineage Standard (AGLS)**—defining how per-token royalty rates are indexed, how payouts split between **Tier-1+ Authored IP** and the **Tier-0 Public Human Knowledge Fund**, and how escrow, anti-Sybil defenses, and orphan-work rollovers operate without bureaucratic overhead.

---

## 1. Core Economic Principles

1. **Real Input Pricing Over Subsidized Extraction:** Training and running commercial AI on uncompensated human work artificially depresses token prices at the expense of human discovery. AGLS internalizes human intellectual labor as a metered input cost—like electricity or cloud compute—naturally curbing low-value synthetic spam while funding living creators.
2. **Compound Volume Scales Micro-Rates:** Individual per-token royalties are fractions of a millicent, keeping AI affordable for legitimate businesses and startups while compounding into sustainable creator income across billions of API calls, enterprise workflows, and autonomous agent loops.
3. **Deterministic Settlement, Zero Political Discretion:** Tier-1+ payouts distribute 100% algorithmically from cryptographically signed enclave logs, and Tier-0 funds disburse via transparent statutory formulas.
4. **Zero Consumer Friction:** Everyday consumers, students, and non-commercial researchers never install meters or pay per-prompt micro-fees; obligations sit strictly on commercial operators.

---

## 2. Statutory Micro-Token Rate Schedule ($R_{\text{token}}$)

### 2.1 Revenue-Indexed Base Rate Formula
To prevent individual holdout pricing while scaling automatically with commercial AI productivity, the independent **Public Rate Board** sets a statutory base royalty rate $R_{\text{token}}$ (in USD per generated commercial token) indexed to commercial compute/API market tiers:

$$R_{\text{token}} = \max\!\left(R_{\text{floor}},\; \beta \cdot \bar{P}_{\text{tier}}\right)$$

* $\bar{P}_{\text{tier}}$: Benchmark commercial output token price for the model's compute class (e.g., lightweight edge/flash, standard frontier, or heavy reasoning).
* $\beta$: Statutory creator share coefficient (e.g., **15%–25%** of benchmark commercial token value).
* $R_{\text{floor}}$: Minimum statutory floor rate per token (e.g., **$\$0.0000003$** or **$\$0.30$ per 1M output tokens**) ensuring internal corporate deployments and loss-leader APIs cannot zero out royalties by artificially pricing external tokens at $\$0.00$.

### 2.2 Internal Enterprise & Edge Token Equivalence
* **Internal Corporate Tokens:** Tokens generated inside a company's firewall for internal automation, software engineering, customer support, or operational cost savings are metered at the exact same $R_{\text{token}}$ rate as external commercial APIs.
* **Commercial Edge & Offline Software:** Commercial applications running locally on consumer hardware (laptops, phones, vehicles) settle via periodic signed enclave batch uploads or a flat **per-seat/per-device statutory license** calibrated to average active token volume.

---

## 3. Two-Tier Payout Split: Authored IP vs. Human Commons

For every commercial token $t$ generated, the Local Metering Enclave partitions $R_{\text{token}}$ strictly according to normalized causal feature activation weights $w_f(t)$:

$$R_{\text{token}} = \underbrace{R_{\text{token}} \sum_{f \in \mathcal{A}_t^{\text{Tier-1+}} \cup \mathcal{C}_t} w_f(t)}_{\text{Tier-1+ Authored IP Pool}} + \underbrace{R_{\text{token}} \sum_{f \in \mathcal{A}_t^{\text{Tier-0}}} w_f(t)}_{\text{Tier-0 Shared Human Commons}}$$

### 3.1 Tier-1+ Authored IP Distribution
* **Direct Deterministic Routing:** Every verified human creator (`author_id`) receives:

$$\text{Payout}(\text{author\_id}, t) = R_{\text{token}} \sum_{f \in \mathcal{A}_t^{\text{Tier-1+}} \cup \mathcal{C}_t} w_f(t) \cdot s_{f,\text{author\_id}}$$

* **Co-Authored & Collaborative Works:** Multi-author papers, open-source repositories, and collaborative media split document share $s_{f,d}$ according to cryptographically signed contributor split vectors registered at Pool X ingestion (defaulting to equal splits if unspecified).
* **Foundational Citation & Dependency Multiplier:** Works explicitly cited or linked as upstream dependencies in verified Pool X graphs receive a proportional upstream lineage weight so original breakthroughs are never eclipsed by derivative summaries.

### 3.2 Tier-0 Shared Human Commons (`Public Human Knowledge Fund`)
* **What Triggers Tier-0:** Foundational grammar, basic arithmetic, pure mathematics, fundamental laws of physics, and audited pre-1928 public-domain texts.
* **Why Tier-0 Is Paid (Not Free):** Charging $R_{\text{token}}$ on Tier-0 activations prevents companies from evading royalties by inflating Tier-0 classifications, while reinvesting humanity's shared heritage into the next generation of human discoverers.
* **Statutory Disbursement Formula:** Funds deposited into the **Public Human Knowledge Fund** automatically allocate via fixed legislative percentages (zero political or partisan grant committees):
  * **45% — Public K–12 & Higher Education:** Direct per-pupil funding for public schools, community colleges, and state universities (prioritizing hands-on lab science, mathematics, humanities, and unassisted human problem-solving).
  * **35% — Open Basic Science & Public Research:** Formula grants for non-commercial open-access scientific research, public libraries, and open-data infrastructure.
  * **20% — Early-Career Human Discovery Fellowships:** Direct stipends for independent researchers, graduate students, and creators working on unsolved foundational problems.

---

## 4. Escrow Settlement, Minimum Thresholds & Orphan Works

### 4.1 Creator Escrow Ledgers (Eliminating Micropayment Dust)
* **Zero On-Chain Per-Token Gas Fees:** Epoch payouts accumulate in off-chain cryptographic **Creator Escrow Ledgers** maintained by accredited non-profit clearinghouses.
* **Disbursement Threshold:** Once an author's accrued balance reaches **$25.00 USD** (or at the close of an annual tax cycle for balances $\ge \$5.00$), funds disburse automatically via standard ACH/wire rails or accredited collective rights organizations.

### 4.2 Orphan Works & Unclaimed Escrow Rollover
* **5-Year Statutory Claim Window:** Royalties generated by verified historical works whose authors or estates are unreachable, anonymous, or unverified are held in a dedicated **Orphan Work Escrow** for **5 years** alongside a searchable public registry.
* **Automatic Commons Rollover:** Any escrow balance remaining unclaimed after 5 years automatically rolls over into the **Tier-0 Public Human Knowledge Fund**, preventing deadlocked capital and funding living students and researchers.

---

## 5. Anti-Sybil & Fraud Economics

To protect the Tier-1+ royalty pool from synthetic spam farms and corporate gaming:

| Attack Vector | Economic & Cryptographic Safeguard |
| :--- | :--- |
| **AI Spam & Sybil Farms** | Pool X registration requires cryptographic proof-of-personhood / verified creator identity (`author_id`) plus **Human Output Velocity Caps** (flagging accounts submitting superhuman token volumes for audit). |
| **Illicit Escrow Forfeiture** | Accounts caught submitting synthetic AI text as human-authored forfeit 100% of accrued escrow balances into the Tier-0 Public Human Knowledge Fund and face permanent banishment from Pool X. |
| **Operator Underreporting** | Under Section 5.3 of the Act, meter tampering or shadow cluster deployment triggers **3x treble statutory damages**, full commercial AI revenue disgorgement, and a **15%–25% whistleblower bounty** paid directly from recovered penalties. |
| **Grace-Period Legacy Safe Harbor** | During the 18–24 month transition window, operators of unlogged legacy models pay a flat **Legacy Safe Harbor Levy** (e.g., **20%** of commercial AI revenue) split 50/50 between a retroactive Pool X creator distribution pool and the Public Human Knowledge Fund. |

---

## 6. Illustrative Unit Economics (Example)

Consider a commercial frontier model generating **1 billion output tokens** in a single day at a standard commercial price of **$\$10.00$ per 1M tokens** ($\$10,000$ gross daily revenue):
* At a **20%** statutory creator coefficient ($\beta = 0.20$), $R_{\text{token}} = \$2.00$ per 1M tokens (**$\$2,000/day$** total AGLS obligation).
* Assume average token activation energy splits **65% Tier-1+ Authored IP** and **35% Tier-0 Shared Human Commons**:
  * **$\$1,300/day$** routes directly to verified human authors whose sparse feature circuits or runtime RAG documents drove the generated outputs.
  * **$\$700/day$** routes to the **Public Human Knowledge Fund** for public education and open scientific research.
  * **$\$8,000/day$** remains with the commercial AI provider to cover GPU inference, infrastructure, R&D, and profit margin.
