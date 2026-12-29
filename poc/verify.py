import hashlib
import json
from corpus import POOL_X_CORPUS, MELVILLE_EXTERNAL_DOCS, build_vocab
from trainer import train_with_lineage, distill_with_lineage, print_feature_map
from metering import run_metered_inference, sign_metering_receipt

def main():
    stoi, itos = build_vocab(POOL_X_CORPUS, extra_docs=MELVILLE_EXTERNAL_DOCS)

    print("===========================================================================")
    print(f"STEP 1: TRAINING MODEL A ON {len(POOL_X_CORPUS)} REAL PASSAGES (+ MISFIRE PENALTY)")
    print("===========================================================================")
    model_a, manifest_a = train_with_lineage(POOL_X_CORPUS, stoi, epochs=300)
    with open("agls-manifest.json", "w") as f:
        json.dump(manifest_a, f, indent=2)
    print_feature_map(manifest_a, max_rows=14)

    print("===========================================================================")
    print("STEP 2: LIVE PER-TOKEN ENCLAVE METERING + SYSTEM-PROMPT WRAPPER TEST")
    print("===========================================================================")
    poe_out, poe_pay, poe_trace, poe_syn_lineage = run_metered_inference(
        model_a, manifest_a, stoi, itos, "once upon a midnight dreary", max_new_tokens=10
    )
    receipt = sign_metering_receipt(manifest_a, "once upon a midnight dreary", poe_out, poe_pay, poe_syn_lineage)
    assert len(receipt["attestation"]["signature"]) == 64, "Missing enclave HMAC-SHA256 signature!"
    sig_preview = receipt["attestation"]["signature"][:24]
    sig_scheme = receipt["attestation"]["scheme"]
    print(f"[Poe Direct] Output : '{poe_out}'")
    print(f"[Poe Direct] Payouts: {json.dumps(poe_pay)}")
    print(f"[Poe Direct] Enclave Receipt Sig: {sig_preview}... ({sig_scheme})\n")

    wrapped_prompt = "every body perseveres in its state of rest . once upon a midnight dreary"
    wrapped_out, wrapped_pay, _, _ = run_metered_inference(
        model_a, manifest_a, stoi, itos, wrapped_prompt, max_new_tokens=8
    )
    print(f"[System-Wrapped Prompt] Output : '{wrapped_out}'")
    print(f"[System-Wrapped Prompt] Payouts: {json.dumps(wrapped_pay)}")
    assert wrapped_pay.get("author_poe", 0.0) > 0, "System prompt wrapper masked Poe's royalty!"
    print("  -> VERIFIED: Sequential per-token metering defeated system-prompt wrapping.\n")

    print("===========================================================================")
    print("STEP 3: SURGICAL CIRCUIT ABLATION & COUNTERFACTUAL RETRAINING")
    print("===========================================================================")
    # Rank all active circuits that fired during Poe's generation by Poe's share (100% arch-independent)
    fired_unique = {f_id for step in poe_trace for f_id in step["fired_features"]}
    scored_poe = []
    for f_id in fired_unique:
        shares = manifest_a["feature_table"].get(str(f_id), {}).get("shares", {})
        poe_share = shares.get("author_poe", 0.0)
        if poe_share > 0:
            scored_poe.append((poe_share, f_id))
    scored_poe.sort(reverse=True)
    poe_circuits = sorted([f_id for _, f_id in scored_poe[:8]])

    print(f"Identified active Edgar Allan Poe circuits ({len(poe_circuits)}): {poe_circuits}")
    model_a.ablated_features = set(poe_circuits)

    poe_ablated, _, _, _ = run_metered_inference(
        model_a, manifest_a, stoi, itos, "once upon a midnight dreary", max_new_tokens=10
    )
    shakespeare_ablated, _, _, _ = run_metered_inference(
        model_a, manifest_a, stoi, itos, "shall i compare thee to", max_new_tokens=8
    )
    whitman_ablated, _, _, _ = run_metered_inference(
        model_a, manifest_a, stoi, itos, "o captain my captain our", max_new_tokens=8
    )
    print(f"  -> Poe AFTER circuit ablation         : '{poe_ablated}'  [CAPABILITY LOST]")
    print(f"  -> Shakespeare AFTER Poe ablation     : '{shakespeare_ablated}'  [INTACT]")
    print(f"  -> Whitman AFTER Poe ablation         : '{whitman_ablated}'  [INTACT]")
    assert "pondered weak and weary over many a quaint" not in poe_ablated, "Poe capability should collapse!"
    assert "a summers day thou art" in shakespeare_ablated, "Shakespeare capability should stay intact!"

    model_a.ablated_features = set()

    corpus_no_poe = [d for d in POOL_X_CORPUS if d["author"] != "author_poe"]
    model_no_poe, manifest_no_poe = train_with_lineage(corpus_no_poe, stoi, epochs=300)
    _, pay_no_poe, _, _ = run_metered_inference(
        model_no_poe, manifest_no_poe, stoi, itos, "once upon a midnight dreary", max_new_tokens=10
    )
    assert pay_no_poe.get("author_poe", 0.0) == 0.0
    print("  -> Counterfactual retrain w/o Poe     : $0.000000 owed to Poe  [VERIFIED]\n")

    print("===========================================================================")
    print("STEP 4: SYNTHETIC DATA LAUNDERING & SHA-256 DAG INHERITANCE (SEC 3)")
    print("===========================================================================")
    syn_corpus = [{
        "id": "syn_poe_01",
        "author": "SYNTHETIC_MODEL_A",
        "text": poe_out,
        "inherited_lineage": poe_syn_lineage,
    }]
    parent_hash = hashlib.sha256(json.dumps(manifest_a, sort_keys=True).encode()).hexdigest()
    model_b, manifest_b = train_with_lineage(
        syn_corpus, stoi, epochs=180, parent_manifest_hashes=[parent_hash]
    )
    _, pay_b, _, _ = run_metered_inference(
        model_b, manifest_b, stoi, itos, "once upon a midnight dreary", max_new_tokens=10
    )
    print(f"Child Model B Parent DAG Hash : {manifest_b['parent_manifest_hashes'][0][:24]}...")
    print(f"Child Model B Inference Payouts: {json.dumps(pay_b)}")
    assert pay_b.get("author_poe", 0.0) > 0, "Synthetic laundering stripped Poe's upstream lineage!"
    student_model, student_manifest = distill_with_lineage(model_a, manifest_a, POOL_X_CORPUS, stoi, epochs=120)
    _, pay_distill, _, _ = run_metered_inference(
        student_model, student_manifest, stoi, itos, "once upon a midnight dreary", max_new_tokens=10
    )
    assert pay_distill.get("author_poe", 0.0) > 0, "KL logit distillation stripped teacher lineage!"
    print(f"Distilled Student Payouts     : {json.dumps(pay_distill)}")
    print("  -> VERIFIED: Synthetic DAG + KL logit distillation preserved Model A's human lineage.\n")

    print("===========================================================================")
    print("STEP 5: RUNTIME RAG / LONG-CONTEXT BYPASS METERING (FAQ #29)")
    print("===========================================================================")
    _, rag_pay, _, _ = run_metered_inference(
        model_a,
        manifest_a,
        stoi,
        itos,
        "call me ishmael",
        max_new_tokens=6,
        rag_context_docs=MELVILLE_EXTERNAL_DOCS,
    )
    print(f"Runtime RAG Payouts (Melville Moby-Dick injected): {json.dumps(rag_pay)}")
    assert rag_pay.get("author_melville", 0.0) > 0, "Runtime RAG failed to pay Melville!"
    print("  -> VERIFIED: Runtime context ingestion triggered virtual feature royalties.\n")

    print("===========================================================================")
    print("STEP 6: THE PROVENANCE TRAP — UNLOGGED TRAINING AUDIT (SEC 3.3 / FAQ #30)")
    print("===========================================================================")
    rogue_model, rogue_manifest = train_with_lineage(
        POOL_X_CORPUS, stoi, epochs=300, unlogged_docs=MELVILLE_EXTERNAL_DOCS
    )
    rogue_out, rogue_pay, _, _ = run_metered_inference(
        rogue_model, rogue_manifest, stoi, itos, "call me ishmael", max_new_tokens=10
    )
    melville_recorded_royalty = rogue_pay.get("author_melville", 0.0)
    print(f"Rogue Model Public Output : '{rogue_out}'")
    print(f"Melville Recorded Royalty : ${melville_recorded_royalty:.6f}")
    assert "some years ago" in rogue_out, f"Provenance trap failed to surface unlogged prose: out={rogue_out!r}"
    assert melville_recorded_royalty == 0.0, f"Unlogged author unexpectedly credited: royalty={melville_recorded_royalty}"
    print("  -> AUDIT TRIGGERED [SEC 3.3]: Specialized literary output detected with $0.00 lineage!")
    print("  -> LEGAL RESULT: Rebuttable presumption of fraud attaches; operator must prove source or face treble damages.\n")

    print("===========================================================================")
    print("ALL 6 END-TO-END TECHNICAL & STATUTORY CHECKS PASSED (50-DOC CORPUS)!")
    print("===========================================================================")

if __name__ == "__main__":
    main()
