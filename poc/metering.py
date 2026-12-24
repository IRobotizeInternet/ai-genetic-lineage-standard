import torch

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
            mean_energy = (
                sum(effective_energies.values()) / max(len(effective_energies), 1)
                if effective_energies
                else 1.0
            )
            rag_energy_total = len(rag_docs) * mean_energy
            total_energy = sum(effective_energies.values()) + rag_energy_total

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

                for rdoc in rag_docs:
                    w_rag = mean_energy / total_energy
                    author = rdoc["author"]
                    payout_ledger[author] = round(payout_ledger.get(author, 0.0) + r_token * w_rag * 1.0, 6)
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
