# The AI Genetic Lineage Standard (AGLS)

**Keeping human creators connected to AI—through verifiable feature provenance, local privacy-preserving metering, and enforceable law.**

> *"Walking into a bookstore and photographing every page of a magazine is not 'reading.' Scraping the internet with a machine to commercialize human work is extraction, not free speech."*

---

## Why This Repository Exists (Disproving the "Impossible" Myth)

Whenever creators, publishers, or lawmakers demand ongoing compensation for AI training and retrieval, labs push a single narrative: **"Once human work enters neural weights, it is mathematically impossible to trace or meter per token without breaking AI or spying on user prompts—so your only option is zero pay or a cheap one-time buyout."**

**AGLS is a constructive existence proof that this excuse is false.** You do not need a 70B-parameter cluster to disprove an impossibility claim—you need one clean, deterministic counterexample combining working math, local privacy-preserving metering, and enforceable law.

### Why One-Time Buyouts Are a Trap
* **Humans become a depreciating asset:** A lump-sum buyout pays creators once at depressed rates while labs compound on that work indefinitely across billions of tokens, distilled child models, and synthetic rollouts.
* **Discovery and talent dry up:** Humans build intuition by wrestling with unsolved problems. Black-box AI flattens problems into unattributed answers and breaks the human discovery chain—unless creators and foundational commons remain economically connected to ongoing usage.
* **The "Machine Reading" Fallacy:** Automated bulk scraping for commercial resale is **commercial extraction**, not First Amendment "reading"—and regulating commercial token royalties follows the same constitutional precedent as statutory music and broadcast licensing while keeping personal learning and academic research 100% free.

---

## The 4-Step Fix

1. **Training Birth Certificates:** Gradient descent stays distributed so the model generalizes, but when an error occurs ($\mathcal{L} > \varepsilon_{\text{loss}}$), the system binds verified human data (`Pool X`) to the discrete sparse feature circuits reshaped to fix it—preserving SHA-256 genetic lineage across fine-tuning, distillation, quantization, RLHF, synthetic rollouts, and runtime RAG.
2. **Built-In Self-Regulation:**
   * **Zero Loss = Zero Claim:** Known facts trigger no update and no royalty claim.
   * **Misfire Penalties:** Features that fire inappropriately on baseline validation lose credit weight—preventing noise from draining payouts.
3. **Local Privacy-Preserving Metering:** A cryptographically attested meter runs locally inside the operator's secure compute boundary. Prompts, outputs, and raw `feature_id` counts are destroyed in RAM—only signed per-author payout totals and aggregate token counts ever leave the firewall.
4. **Two-Tier Payouts + The Enforcement Lever:**
   * **Tier-1+ Authored IP:** Micro-token royalties route algorithmically to the verified human authors behind active feature circuits and runtime retrieval documents.
   * **Tier-0 Shared Human Commons:** Physics, pure math, basic grammar, and pre-1928 public-domain works fund a **Public Human Knowledge Fund** for public K–12/higher education, open basic science, and early-career discovery fellowships.
   * **The Lever:** After an 18–24 month transition grace period, unlogged models are banned from government procurement and domestic commercial market access—while personal learning and non-commercial university research remain completely free.

---

## Start Here: Guide by Role (Read in 60 Seconds)

* **Lawmakers, Legal Counsel & Policy Drafters:** Read [`LEGISLATIVE_PROPOSAL.md`](./LEGISLATIVE_PROPOSAL.md) (burden-shifting provenance, market-access enforcement, and First Amendment commercial-conduct framing) and [`SAFEGUARDS_FAQ.md`](./SAFEGUARDS_FAQ.md) (31 pre-answered lobbying objections).
* **Creators, Guilds & Advocacy Leaders:** Read [`ECONOMICS_AND_COMMONS.md`](./ECONOMICS_AND_COMMONS.md) (why ongoing per-token metering beats one-time buyouts, $25 escrow thresholds, and Tier-0 Public Human Knowledge Fund splits).
* **AI Researchers, Cryptographers & Auditors:** Run [`poc/`](./poc/README.md) in one command (`docker run --rm ghcr.io/irobotizeinternet/agls-poc:latest`) and inspect [`TECHNICAL_PROTOCOL.md`](./TECHNICAL_PROTOCOL.md) (loss-triggered sparse circuit binding, SVD spectral fingerprints, KL distillation inheritance, and local enclave receipts).

## Repository Deep Dives

* **[`LEGISLATIVE_PROPOSAL.md`](./LEGISLATIVE_PROPOSAL.md)** — Model statutory framework (*The AI Genetic Lineage & Human Authorship Act*), burden of proof, transformation chain-of-custody, market/procurement bans, whistleblower enforcement, and anti-capture governance.
* **[`TECHNICAL_PROTOCOL.md`](./TECHNICAL_PROTOCOL.md)** — Engineering specification for sparse feature circuit isolation, $\mathcal{L} > \varepsilon_{\text{loss}}$ gradient attribution, SHA-256 lineage DAG inheritance, spectral weight fingerprinting, and TEE local enclave metering.
* **[`ECONOMICS_AND_COMMONS.md`](./ECONOMICS_AND_COMMONS.md)** — Revenue-indexed micro-token rate formula ($R_{\text{token}}$), Tier-1+ vs. Tier-0 payout splits, $25 escrow thresholds, 5-year orphan-work rollovers, anti-Sybil velocity caps, and unit economics.
* **[`SAFEGUARDS_FAQ.md`](./SAFEGUARDS_FAQ.md)** — **31 addressed objections and edge cases** covering synthetic laundering, batch-order bias, distillation, quantization, RAG/long-context bypasses, First Amendment challenges, offshore defection, and the 6-part engineering threat model.
* **[`CONTRIBUTING.md`](./CONTRIBUTING.md)** — Contribution rules, independent-contributor policy, and open red-team challenges.

---

## Live Executable Proof (Run in One Command)

Verify all 6 technical and statutory mechanisms on a 50-passage dataset (Newton, Euclid, Shakespeare, Dickinson, Poe, Whitman, Shelley/Keats, and Melville) inside a reproducible CPU container:

```bash
docker run --rm ghcr.io/irobotizeinternet/agls-poc:latest
```

Or build locally from `poc/`:

```bash
docker build -t agls-poc ./poc && docker run --rm agls-poc
```

---

## Tell Me Where I'm Wrong (Contribute)

This is an open draft. Whether you think it is flawed or want to make it stronger, jump in:

* **Break it:** Open an Issue to point out technical loopholes, cryptographic bypasses, or legal weaknesses.
* **Improve it:** Open a Pull Request to sharpen the statutory language, mathematical formulas, or reference implementations.
* **Open Merit Review:** Open to everyone—all issues and pull requests are evaluated on technical, legal, and economic merit under CC BY-SA 4.0.

---

## Author & License

**Author:** T Sul (Independent Researchers)  
**License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — Credit the author(s) and keep all derivative standards open.
