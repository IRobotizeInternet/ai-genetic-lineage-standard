import hashlib
import hmac
import json
import torch

DEFAULT_ENCLAVE_KEY = b"agls-local-enclave-dev-signing-key-v1"

def sign_metering_receipt(manifest, prompt, output_text, payout_ledger, session_lineage, signing_key=DEFAULT_ENCLAVE_KEY):
    payload = {
        "manifest_weight_sha256": manifest.get("weight_sha256"),
        "spectral_fingerprint": manifest.get("spectral_fingerprint", []),
        "prompt": prompt,
        "output_text": output_text,
        "payout_ledger": payout_ledger,
        "session_lineage": session_lineage,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
    return {
        "payload": payload,
        "attestation": {
            "scheme": "HMAC-SHA256-ENCLAVE-V1",
            "payload_sha256": hashlib.sha256(canonical).hexdigest(),
            "signature": sig,
        },
    }

def run_metered_inference(
    model,
    manifest,
    stoi,
    itos,
    prompt,
    max_new_tokens=9,
    r_token=0.01,
    rag_context_docs=None,
):
    model.eval()
    words = [w for w in prompt.split() if w in stoi]
    payout_ledger = {}
    token_trace = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            x = torch.tensor([[stoi[w] for w in words]])
            logits, z = model(x)
            next_id = torch.argmax(logits[0, -1]).item()
            next_word = itos[next_id]
            words.append(next_word)

            z_last = z[0, -1]
            active_ids = torch.nonzero(z_last > 0).flatten().tolist()

            effective_energies = {}
            for f_id in active_ids:
                entry = manifest["feature_table"].get(str(f_id))
                gamma_f = entry["misfire_factor"] if entry else 1.0
                effective_energies[f_id] = z_last[f_id].item() * gamma_f

            rag_docs = rag_context_docs or []
            parametric_energy = sum(effective_energies.values())
            mean_energy = (
                parametric_energy / max(len(effective_energies), 1)
                if effective_energies
                else 1.0
            )

            context_vocab = set(words)
            rag_weights = []
            for rdoc in rag_docs:
                doc_tokens = set(rdoc["text"].split())
                overlap = len(context_vocab & doc_tokens) / max(len(doc_tokens), 1)
                rag_weights.append(overlap * mean_energy)

            raw_rag_energy = sum(rag_weights)
            max_rag_energy = parametric_energy if parametric_energy > 0 else mean_energy
            scale = min(1.0, max_rag_energy / raw_rag_energy) if raw_rag_energy > 0 else 0.0
            scaled_rag_weights = [w * scale for w in rag_weights]
            total_energy = parametric_energy + sum(scaled_rag_weights)

            step_authors = {}
            if total_energy > 0:
                for f_id, eff_z in effective_energies.items():
                    w_f = eff_z / total_energy
                    entry = manifest["feature_table"].get(str(f_id))
                    shares = entry["shares"] if entry else {"TIER_0_COMMONS": 1.0}
                    for author, s_fd in shares.items():
                        royalty = r_token * w_f * s_fd
                        payout_ledger[author] = round(payout_ledger.get(author, 0.0) + royalty, 6)
                        step_authors[author] = round(step_authors.get(author, 0.0) + w_f * s_fd, 3)

                for rdoc, r_energy in zip(rag_docs, scaled_rag_weights):
                    if r_energy <= 0:
                        continue
                    w_rag = r_energy / total_energy
                    author = rdoc["author"]
                    payout_ledger[author] = round(payout_ledger.get(author, 0.0) + r_token * w_rag, 6)
                    step_authors[author] = round(step_authors.get(author, 0.0) + w_rag, 3)

            token_trace.append({
                "token": next_word,
                "fired_features": active_ids,
                "attribution_mix": step_authors,
            })

    total_paid = sum(payout_ledger.values())
    session_lineage = (
        {a: round(v / total_paid, 4) for a, v in payout_ledger.items()}
        if total_paid > 0
        else {"TIER_0_COMMONS": 1.0}
    )

    return " ".join(words), payout_ledger, token_trace, session_lineage
